"""Score predictions with the official nuScenes detection and tracking evaluation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from fusedbev3d.data.nuscenes_adapter import DETECTION_NAMES

__all__ = ["detection_records", "evaluate_detection_official", "evaluate_tracking_official"]

#: Classes of the official tracking benchmark.
TRACKING_NAMES = ("bicycle", "bus", "car", "motorcycle", "pedestrian", "trailer", "truck")
MAX_BOXES = 500


def _attribute(name: str, speed: float) -> str:
    """Attribute from class and speed; the network does not predict attributes."""
    if name in ("car", "truck", "bus", "trailer", "construction_vehicle"):
        return "vehicle.moving" if speed > 0.5 else "vehicle.parked"
    if name == "pedestrian":
        return "pedestrian.moving" if speed > 0.5 else "pedestrian.standing"
    if name in ("motorcycle", "bicycle"):
        return "cycle.with_rider" if speed > 0.5 else "cycle.without_rider"
    return ""


def detection_records(
    prediction: dict[str, Any], token: str, global_from_ego: np.ndarray, tracking: bool = False
) -> list[dict[str, Any]]:
    """Convert one frame of ego-frame boxes to submission records in the global frame."""
    from pyquaternion import Quaternion

    rotation = Quaternion(matrix=global_from_ego[:3, :3], atol=1e-6, rtol=1e-6)
    order = np.argsort(-np.asarray(prediction["scores"]))[:MAX_BOXES]
    records = []
    for i in order:
        x, y, z, length, w, h, yaw, vx, vy = (float(v) for v in prediction["boxes"][i][:9])
        name = DETECTION_NAMES[int(prediction["classes"][i])]
        center = global_from_ego[:3, :3] @ [x, y, z] + global_from_ego[:3, 3]
        record = {
            "sample_token": token,
            "translation": center.tolist(),
            "size": [w, length, h],
            "rotation": (rotation * Quaternion(axis=[0, 0, 1], angle=yaw)).elements.tolist(),
            "velocity": (global_from_ego[:3, :3] @ [vx, vy, 0.0])[:2].tolist(),
        }
        score = float(prediction["scores"][i])
        if tracking:
            if name not in TRACKING_NAMES:
                continue
            record |= {
                "tracking_id": str(int(prediction["track_ids"][i])),
                "tracking_name": name,
                "tracking_score": score,
            }
        else:
            record |= {
                "detection_name": name,
                "detection_score": score,
                "attribute_name": _attribute(name, float(np.hypot(vx, vy))),
            }
        records.append(record)
    return records


def _write_submission(
    predictions: Sequence[dict[str, Any]],
    frames: Sequence[dict[str, Any]],
    modalities: Sequence[str],
    path: Path,
    tracking: bool,
) -> None:
    results = {
        frame["token"]: detection_records(p, frame["token"], frame["global_from_ego"], tracking)
        for p, frame in zip(predictions, frames, strict=True)
    }
    meta = {
        "use_camera": "camera" in modalities,
        "use_lidar": "lidar" in modalities,
        "use_radar": False,
        "use_map": False,
        "use_external": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "results": results}))


def evaluate_detection_official(
    predictions: Sequence[dict[str, Any]],
    dataset: Any,
    modalities: Sequence[str],
    out_dir: str | Path,
    nusc: Any,
) -> dict[str, Any]:
    """Official mAP, NDS and true-positive errors (``detection_cvpr_2019``)."""
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.detection.evaluate import DetectionEval

    out = Path(out_dir)
    _write_submission(predictions, dataset.frames, modalities, out / "detection.json", False)
    evaluation = DetectionEval(
        nusc,
        config=config_factory("detection_cvpr_2019"),
        result_path=str(out / "detection.json"),
        eval_set=dataset.official_split(),
        output_dir=str(out),
        verbose=False,
    )
    summary = evaluation.main(render_curves=False)
    return {
        "mAP": summary["mean_ap"],
        "NDS": summary["nd_score"],
        **{k: summary["tp_errors"][k] for k in summary["tp_errors"]},
        "AP_per_class": summary["mean_dist_aps"],
    }


def evaluate_tracking_official(
    predictions: Sequence[dict[str, Any]],
    dataset: Any,
    modalities: Sequence[str],
    out_dir: str | Path,
) -> dict[str, Any]:
    """Official AMOTA, AMOTP and CLEAR MOT counts (``tracking_nips_2019``)."""
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.tracking.evaluate import TrackingEval

    out = Path(out_dir)
    _write_submission(predictions, dataset.frames, modalities, out / "tracking.json", True)
    evaluation = TrackingEval(
        config=config_factory("tracking_nips_2019"),
        result_path=str(out / "tracking.json"),
        eval_set=dataset.official_split(),
        output_dir=str(out),
        nusc_version=dataset.cfg.version,
        nusc_dataroot=str(dataset.cfg.dataroot or "data/nuscenes"),
        verbose=False,
    )
    summary = evaluation.main(render_curves=False)
    keys = ("amota", "amotp", "recall", "mota", "motp", "ids", "frag", "tp", "fp", "fn")
    return {k: summary[k] for k in keys} | {"amota_per_class": summary["label_metrics"]["amota"]}
