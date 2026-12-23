#!/usr/bin/env python3
"""Train and score the sensor ablation on nuScenes-mini with the official metrics.

Trains a lidar-only, a camera-only and a fused model, then also evaluates the fused model
with one sensor removed at test time. Writes ``results/nuscenes/summary.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fusedbev3d.config import Config, load_config  # noqa: E402
from fusedbev3d.data.registry import build_dataset, cache_path  # noqa: E402
from fusedbev3d.eval.nuscenes_official import (  # noqa: E402
    evaluate_detection_official,
    evaluate_tracking_official,
)
from fusedbev3d.inference import make_loader, predict_split, track_in_global_frame  # noqa: E402
from fusedbev3d.train import load_checkpoint, train  # noqa: E402

VARIANTS = {"lidar": ["lidar"], "camera": ["camera"], "fused": ["camera", "lidar"]}


def materialise(cfg: Config) -> None:
    """Read both splits once; reuse the cached frames only if they match the config."""
    for split in ("train", "val"):
        path = cache_path(split, cfg.data)
        if path.exists():
            cached = torch.load(path, weights_only=False)
            if cached["data"] == cfg.data and cached["grid"] == cfg.grid:
                continue
        build_dataset(split=split, cfg=cfg, use_cache=False).build().save_cache(path)


def main() -> int:
    """Train, predict and score every sensor condition."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/nuscenes.yaml")
    p.add_argument("--out", type=Path, default=Path("results/nuscenes"))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from nuscenes.nuscenes import NuScenes

    base = load_config(args.config)
    materialise(base)
    nusc = NuScenes(version=base.data.version, dataroot=base.data.dataroot, verbose=False)
    runs = []
    for seed in args.seeds:
        for variant in args.variants:
            name = f"nuscenes_{variant}_s{seed}"
            overrides = {"train.modalities": VARIANTS[variant], "train.seed": seed, "train.name": name}
            if args.epochs:
                overrides["train.epochs"] = args.epochs
            summary = train(load_config(args.config, **overrides), verbose=False)
            model, payload = load_checkpoint(summary["checkpoint"], device)
            cfg = payload["config_obj"]
            loader = make_loader(cfg, "val")
            dataset = loader.dataset
            for sensors in [VARIANTS[variant]] + ([["lidar"], ["camera"]] if variant == "fused" else []):
                out = predict_split(
                    model, cfg, loader, sensors, score_threshold=0.01, topk=300, device=device
                )
                where = Path(summary["out"]) / "+".join(sensors)
                tracks = track_in_global_frame(out["predictions"], dataset.frames)
                record = {
                    "trained_on": variant,
                    "tested_with": "+".join(sensors),
                    "seed": seed,
                    "params": summary["params"],
                    "steps": summary["steps"],
                    "train_s": round(summary["wall_clock_s"], 1),
                    "final_train_loss": summary["final_train_loss"],
                    "ms_per_frame": out["ms_per_frame"],
                    "detection": evaluate_detection_official(
                        out["predictions"], dataset, sensors, where / "detection", nusc
                    ),
                    "tracking": evaluate_tracking_official(
                        tracks, dataset, sensors, where / "tracking"
                    ),
                }
                runs.append(record)
                print(
                    f"seed {seed} trained on {variant:6} tested with {record['tested_with']:12} "
                    f"mAP {record['detection']['mAP']:.3f} NDS {record['detection']['NDS']:.3f} "
                    f"AMOTA {record['tracking']['amota']:.3f}",
                    flush=True,
                )
                payload_out = {
                    "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                    "config": cfg.to_dict(),
                    "train_frames": 323,
                    "val_frames": len(dataset.frames),
                    "gt_boxes_per_class": np.bincount(
                        np.concatenate([f["boxes"][:, 9] for f in dataset.frames]).astype(int),
                        minlength=10,
                    ).tolist(),
                    "runs": runs,
                }
                args.out.mkdir(parents=True, exist_ok=True)
                (args.out / "summary.json").write_text(json.dumps(payload_out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
