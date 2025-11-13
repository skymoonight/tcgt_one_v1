"""String normalization utilities used during feature extraction."""
from __future__ import annotations

import re
from functools import lru_cache

_MULTISLASH_RE = re.compile(r"/{2,}")
_DIGIT_RE = re.compile(r"\d+")
_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_HEX_RE = re.compile(r"0x[0-9a-fA-F]+")


def _mask(match: re.Match[str]) -> str:
    return "<NUM>"


@lru_cache(maxsize=2048)
def normalize_path(path: str | None) -> str:
    if not path:
        return "<UNK>"
    path = path.lower()
    path = _MULTISLASH_RE.sub("/", path)
    path = _UUID_RE.sub("<UUID>", path)
    path = _IP_RE.sub("<IP>", path)
    path = _HEX_RE.sub("<HEX>", path)
    path = _DIGIT_RE.sub(_mask, path)
    path = path.replace("/proc/<NUM>", "/proc/<PID>")
    path = path.replace("/tmp/<NUM>", "/tmp/<TMP>")
    return path


@lru_cache(maxsize=2048)
def normalize_cmdline(cmd: str | None) -> str:
    if not cmd:
        return "<UNK>"
    cmd = cmd.lower()
    cmd = _MULTISLASH_RE.sub("/", cmd)
    cmd = _UUID_RE.sub("<UUID>", cmd)
    cmd = _IP_RE.sub("<IP>", cmd)
    cmd = _HEX_RE.sub("<HEX>", cmd)
    cmd = _DIGIT_RE.sub(_mask, cmd)
    return cmd