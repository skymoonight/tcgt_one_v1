from __future__ import annotations

import argparse
import yaml

import torch
from torch.utils.data import DataLoader

from src.io.dataset import DatasetConfig, KairosWindowDataset, collate_batch
from src.model.tcgt_one import ModelConfig, TCGTOne
from src.train.loop import LoopConfig, Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TCGT-One on Kairos provenance graphs")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--days", type=str, default=None, help="Comma separated list of training days")
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    data_cfg = config["data"]
    train_cfg = config["train"]
    loss_cfg = config.get("loss", {})
    model_cfg = config["model"]

    days = args.days.split(",") if args.days else data_cfg.get("train_days", [])
    if not days:
        raise ValueError("No training days specified")

    if not train_cfg.get("sdpa", True):
        cuda_backends = getattr(torch.backends, "cuda", None)
        if cuda_backends is not None:
            # Disable Flash and memory-efficient SDPA kernels to avoid backend conflicts.
            for attr, enabled in (
                ("enable_flash_sdp", False),
                ("enable_mem_efficient_sdp", False),
            ):
                fn = getattr(cuda_backends, attr, None)
                if fn is not None:
                    fn(enabled)
            math_fn = getattr(cuda_backends, "enable_math_sdp", None)
            if math_fn is not None:
                math_fn(True)

    dataset_kwargs = {
        k: data_cfg.get(k)
        for k in DatasetConfig.__annotations__
        if k not in {"root", "idmap", "days", "split"}
    }
    include_key = "train_include"
    exclude_key = "train_exclude"
    if include_key in data_cfg:
        dataset_kwargs["include_ranges"] = data_cfg.get(include_key)
    if exclude_key in data_cfg:
        dataset_kwargs["exclude_ranges"] = data_cfg.get(exclude_key)
    dataset = KairosWindowDataset(
        DatasetConfig(
            root=data_cfg["root"],
            idmap=data_cfg["idmap"],
            days=days,
            split="train",
            **{k: v for k, v in dataset_kwargs.items() if v is not None},
        )
    )

    dataloader = DataLoader(
        dataset,
        batch_size=train_cfg.get("batch_size", 128),
        shuffle=train_cfg.get("shuffle", False),
        collate_fn=collate_batch,
    )

    model = TCGTOne(ModelConfig(**model_cfg))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    loop_kwargs = {k: v for k, v in train_cfg.items() if k in LoopConfig.__annotations__}
    svdd_cfg = train_cfg.get("svdd", {})
    if svdd_cfg:
        loop_kwargs["svdd_soft_boundary"] = svdd_cfg.get("soft_boundary", loop_kwargs.get("svdd_soft_boundary", False))
        loop_kwargs["svdd_nu"] = svdd_cfg.get("nu", loop_kwargs.get("svdd_nu", 0.1))
        loop_kwargs["center_decay_beta"] = svdd_cfg.get("center_decay_beta", loop_kwargs.get("center_decay_beta", 0.0))
        loop_kwargs["topk_clip_percent"] = svdd_cfg.get("topk_clip_percent", loop_kwargs.get("topk_clip_percent", 0.0))
        loop_kwargs["topk_clip_epochs"] = svdd_cfg.get("topk_clip_epochs", loop_kwargs.get("topk_clip_epochs", 0))
    pretext_cfg = train_cfg.get("pretext", {})
    if pretext_cfg:
        loop_kwargs["pretext_warmup_epochs"] = pretext_cfg.get(
            "warmup_epochs", loop_kwargs.get("pretext_warmup_epochs", 0)
        )
    loop_cfg = LoopConfig(**loop_kwargs)
    loop_cfg.loss_weights = {k: v for k, v in loss_cfg.items() if k != "main"}
    trainer = Trainer(model, loop_cfg)

    for epoch in range(loop_cfg.epochs):
        metrics = trainer.train_epoch(dataloader, epoch)
        trainer.save_checkpoint(epoch)
        trainer.finish_epoch()
        print(f"Epoch {epoch:03d}: loss={metrics['loss']:.4f}")


if __name__ == "__main__":
    main()