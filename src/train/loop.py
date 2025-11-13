"""Training loop with AMP, compilation and checkpoint support."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable

import torch
from torch import optim

from ..model.tcgt_one import TCGTOne
from .losses import compute_total_loss


@dataclass
class LoopConfig:
    epochs: int = 100
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    gradient_accumulation_steps: int = 1
    precision: str = "bf16"
    compile: bool = True
    checkpoint_dir: str = "checkpoints"
    warmup_epochs: int = 5
    scheduler: str = "cosine"
    loss_weights: Dict[str, float] | None = None
    svdd_soft_boundary: bool = False
    svdd_nu: float = 0.1
    pretext_warmup_epochs: int = 0
    center_decay_beta: float = 0.0
    topk_clip_percent: float = 0.0
    topk_clip_epochs: int = 0
    memory_decay: float = 1.0


class Trainer:
    def __init__(self, model: TCGTOne, cfg: LoopConfig) -> None:
        self.model = model
        self.cfg = cfg
        self.optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scaler = torch.cuda.amp.GradScaler(enabled=cfg.precision in {"fp16", "bf16"})
        self.checkpoint_dir = Path(cfg.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.loss_weights = cfg.loss_weights or {
            "temp_consistency": 0.1,
            "causal_smoothness": 0.1,
            "node_aux": 0.2,
            "mtr": 0.0,
            "nbp": 0.0,
        }
        if cfg.scheduler == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=cfg.epochs)
        else:
            self.scheduler = None
        self._global_step = 0
        self._last_day: str | None = None
        if cfg.compile and hasattr(torch, "compile"):
            self._forward_model = torch.compile(self.model)  # type: ignore[attr-defined]
        else:
            self._forward_model = self.model

    def _amp_dtype(self) -> torch.dtype:
        if self.cfg.precision == "bf16":
            return torch.bfloat16
        if self.cfg.precision == "fp16":
            return torch.float16
        return torch.float32

    def train_epoch(self, dataloader: Iterable[Dict[str, torch.Tensor]], epoch: int) -> Dict[str, float]:
        self.model.train()
        metrics: Dict[str, float] = {"loss": 0.0}
        micro_steps = 0
        autocast_dtype = self._amp_dtype()

        device = next(self.model.parameters()).device
        accum_steps = max(1, self.cfg.gradient_accumulation_steps)
        try:
            batches = len(dataloader)
            steps_per_epoch = (batches + accum_steps - 1) // accum_steps if batches else 0
        except TypeError:
            steps_per_epoch = 0
        warmup_steps = self.cfg.warmup_epochs * steps_per_epoch

        self.optimizer.zero_grad(set_to_none=True)

        for batch in dataloader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.cuda.amp.autocast(enabled=self.cfg.precision != "fp32", dtype=autocast_dtype):
                outputs = self._forward_model(batch)
                loss_weights = dict(self.loss_weights)
                if self.cfg.pretext_warmup_epochs > 0:
                    ramp = min(1.0, float(epoch + 1) / float(self.cfg.pretext_warmup_epochs))
                    for key in ("mtr", "nbp"):
                        if key in loss_weights:
                            loss_weights[key] = loss_weights[key] * ramp
                outputs_for_loss = outputs.copy()
                if self.cfg.topk_clip_percent > 0 and epoch < self.cfg.topk_clip_epochs:
                    scores = outputs["window_score"].reshape(-1)
                    k = int(scores.numel() * (self.cfg.topk_clip_percent / 100.0))
                    if k > 0:
                        threshold = torch.topk(scores, k).values.min()
                        mask_flat = scores <= threshold
                        outputs_for_loss["window_score"] = scores[mask_flat]
                        radius = outputs.get("window_radius")
                        if radius is not None:
                            outputs_for_loss["window_radius"] = radius.reshape(-1)[mask_flat]
                loss, loss_dict = compute_total_loss(
                    outputs_for_loss,
                    batch["edge_index"],
                    loss_weights,
                    soft_boundary=self.cfg.svdd_soft_boundary,
                    nu=self.cfg.svdd_nu,
                )
            node_embedding = outputs.get("node_embedding")
            self.model.head.update_centers(
                outputs["window_embedding"].detach(),
                node_embedding.detach() if node_embedding is not None else None,
            )
            if self.cfg.center_decay_beta > 0:
                current_day = batch["window_id"][0][0] if batch.get("window_id") else None
                if current_day != self._last_day and current_day is not None:
                    self.model.head.decay_centers(self.cfg.center_decay_beta)
                    if hasattr(self.model, "memory") and self.model.memory is not None:
                        if self.cfg.memory_decay < 1.0:
                            self.model.memory.decay_(self.cfg.memory_decay)
                    self._last_day = current_day
            scaled_loss = loss / accum_steps
            self.scaler.scale(scaled_loss).backward()

            micro_steps += 1
            metrics["loss"] += loss.item()

            should_step = micro_steps % accum_steps == 0
            if should_step:
                if self.cfg.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

                self._global_step += 1
                if warmup_steps > 0 and self._global_step <= warmup_steps:
                    scale = self._global_step / warmup_steps
                    for group in self.optimizer.param_groups:
                        group["lr"] = self.cfg.lr * scale

        if micro_steps % accum_steps != 0 and micro_steps > 0:
            if self.cfg.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)

            self._global_step += 1
            if warmup_steps > 0 and self._global_step <= warmup_steps:
                scale = self._global_step / warmup_steps
                for group in self.optimizer.param_groups:
                    group["lr"] = self.cfg.lr * scale

        if micro_steps:
            metrics["loss"] /= micro_steps
        return metrics

    def save_checkpoint(self, epoch: int) -> None:
        path = self.checkpoint_dir / f"epoch_{epoch:03d}.pt"
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epoch": epoch,
        }
        torch.save(state, path)

    def finish_epoch(self) -> None:
        if self.scheduler is not None:
            self.scheduler.step()