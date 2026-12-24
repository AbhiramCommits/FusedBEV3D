#!/usr/bin/env python3
"""Time inference of the trained nuScenes models. Run it with nothing else on the GPU.

Writes ``results/nuscenes/latency.json``: the median over ``--repeats`` passes of the time per
validation frame, for each sensor setup.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fusedbev3d.inference import make_loader, predict_split  # noqa: E402
from fusedbev3d.train import load_checkpoint  # noqa: E402

SETUPS = {"lidar": ["lidar"], "camera": ["camera"], "fused": ["camera", "lidar"]}


def main() -> int:
    """Time every setup on the validation split."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", type=Path, default=Path("results/nuscenes/latency.json"))
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    result = {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "repeats": args.repeats,
        "ms_per_frame": {},
    }
    for name, sensors in SETUPS.items():
        checkpoint = args.runs / f"nuscenes_{name}_s{args.seed}" / "ckpt.pt"
        model, payload = load_checkpoint(checkpoint, device)
        cfg = payload["config_obj"]
        loader = make_loader(cfg, "val")
        times = [
            predict_split(
                model, cfg, loader, sensors, score_threshold=0.01, topk=300, device=device
            )["ms_per_frame"]
            for _ in range(args.repeats + 1)
        ][1:]  # the first pass warms up
        result["ms_per_frame"][name] = {
            "median": round(statistics.median(times), 2),
            "min": round(min(times), 2),
            "max": round(max(times), 2),
        }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
