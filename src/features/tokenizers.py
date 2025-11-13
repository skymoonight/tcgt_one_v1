"""Tokenization and hashing utilities.

The production system relies on BPE and high-cardinality hashing features.  For
this reference implementation we provide lightweight approximations that are
fast, dependency-free and fully deterministic.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np

try:  # Optional dependency; pandas is available in the pipeline but guard for tests.
    import pandas as pd
except Exception:  # pragma: no cover - fallback when pandas is not installed.
    pd = None  # type: ignore

from .normalizer import normalize_cmdline, normalize_path


def _stable_hash(text: str, seed: int = 0) -> int:
    h = hashlib.blake2b(digest_size=8, person=seed.to_bytes(4, "little"))
    h.update(text.encode("utf-8"))
    return int.from_bytes(h.digest(), "little", signed=False)


@dataclass
class HashingVectorizer:
    buckets: int = 262_144
    dim: int = 32
    seed: int = 0
    num_hashes: int = 2
    signed: bool = True

    def __call__(self, tokens: Sequence[str]) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        if not tokens:
            return vec
        for idx, token in enumerate(tokens):
            for n in range(self.num_hashes):
                hv = _stable_hash(f"{token}:{n}", self.seed + idx * self.num_hashes + n) % self.buckets
                slot = hv % self.dim
                sign = 1.0
                if self.signed:
                    sign_hash = _stable_hash(
                        f"{token}:sign:{n}", self.seed + 97 + idx * self.num_hashes + n
                    )
                    sign = -1.0 if (sign_hash & 1) else 1.0
                vec[slot] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec


@dataclass(eq=False)
class SimpleSubwordTokenizer:
    vocab_size: int = 8192
    dim: int = 32

    def tokenize(self, text: str) -> Iterable[str]:
        text = text.replace("/", " ")
        for token in text.split():
            if len(token) <= 4:
                yield token
            else:
                step = max(1, math.ceil(len(token) / 4))
                for start in range(0, len(token), step):
                    yield token[start : start + step]

    @lru_cache(maxsize=65536)
    def _cached_vector(self, text: str) -> np.ndarray:
        tokens = list(self.tokenize(text))
        vec = np.zeros(self.dim, dtype=np.float32)
        if not tokens:
            return vec
        for idx, token in enumerate(tokens):
            hv = _stable_hash(token, idx) % self.dim
            vec[hv] += 1.0
        vec /= np.linalg.norm(vec) + 1e-6
        return vec

    def __call__(self, text: str) -> np.ndarray:
        return self._cached_vector(text)


class AttributeEmbedding:
    def __init__(self, num_buckets: int, dim: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.embedding = rng.standard_normal((num_buckets, dim), dtype=np.float32)

    def __call__(self, value: int | None) -> np.ndarray:
        if _is_missing(value):
            return np.zeros(self.embedding.shape[1], dtype=np.float32)
        try:
            idx = int(value)
        except (TypeError, ValueError):
            return np.zeros(self.embedding.shape[1], dtype=np.float32)
        if idx < 0:
            return np.zeros(self.embedding.shape[1], dtype=np.float32)
        idx %= self.embedding.shape[0]
        return self.embedding[idx]


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if pd is not None:
        try:
            if pd.isna(value):  # type: ignore[arg-type]
                return True
        except TypeError:
            pass
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, np.generic):  # Covers numpy scalar types.
        try:
            if np.isnan(value):
                return True
        except (TypeError, ValueError):
            pass
    return False


subword_tokenizer = SimpleSubwordTokenizer()
cmd_hashing = HashingVectorizer(seed=13)
path_hashing = HashingVectorizer(seed=29)

type_embedding = AttributeEmbedding(num_buckets=16, dim=16, seed=7)
uid_embedding = AttributeEmbedding(num_buckets=1024, dim=8, seed=3)
gid_embedding = AttributeEmbedding(num_buckets=1024, dim=8, seed=5)
ppid_embedding = AttributeEmbedding(num_buckets=4096, dim=8, seed=11)
port_embedding = AttributeEmbedding(num_buckets=4096, dim=8, seed=17)
proto_embedding = AttributeEmbedding(num_buckets=16, dim=8, seed=19)


@lru_cache(maxsize=131072)
def _process_text_cache(norm_path: str, norm_cmd: str) -> np.ndarray:
    pieces = [
        subword_tokenizer(norm_path),
        path_hashing(norm_path.split("/")),
        cmd_hashing(norm_cmd.split()),
    ]
    return np.concatenate(pieces, axis=0)


def process_text_features(path: str | None, cmdline: str | None) -> np.ndarray:
    norm_path = normalize_path(path)
    norm_cmd = normalize_cmdline(cmdline)
    return _process_text_cache(norm_path, norm_cmd).copy()


def embed_numeric_features(row) -> np.ndarray:
    attrs = [
        type_embedding(row.get("type")),
        uid_embedding(row.get("uid")),
        gid_embedding(row.get("gid")),
        ppid_embedding(row.get("ppid")),
        port_embedding(row.get("port")),
        proto_embedding(row.get("proto")),
    ]
    return np.concatenate(attrs, axis=0)