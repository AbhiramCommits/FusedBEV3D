"""nuScenes adapter exposing the same sample contract as the synthetic generator.

``nuscenes-devkit`` is only imported when the dataset is instantiated, and a missing
package or ``dataroot`` raises an instructive error.

Conventions
-----------
* The reference frame of a sample is the **ego** frame at the lidar timestamp.
* Lidar points come from the keyframe plus the previous ``cfg.lidar_sweeps - 1`` sweeps,
  motion-compensated by the devkit. Columns are ``x y z intensity age``.
* Each camera fires at its own time, so ``camera_from_ego`` goes through the global frame:
  ``inv(camera calibration) @ inv(ego pose at camera time) @ ego pose at lidar time``.
* ``size`` ``[w, l, h]`` is re-ordered to ``(l, w, h)``. Velocity is the devkit's finite
  difference (0 where it is undefined), rotated into the ego frame.
* Splits are the official scene splits. Boxes without a lidar or radar point are dropped, as
  in the official evaluation.
* nuScenes has no occupancy ground truth. ``occupancy`` is derived from the keyframe sweep
  with the generator's visibility carve, so scores on it are not a benchmark result.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from fusedbev3d.config import DataConfig, GridConfig
from fusedbev3d.data.synth import SyntheticDrivingDataset, occupancy_from_points

__all__ = ["DETECTION_NAMES", "NuScenesMiniDataset"]

#: The ten classes of the official detection benchmark, in label order.
DETECTION_NAMES: tuple[str, ...] = (
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
    "pedestrian",
    "motorcycle",
    "bicycle",
    "traffic_cone",
    "barrier",
)

CAMERA_CHANNELS: tuple[str, ...] = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)

_MISSING_HELP = (
    "NuScenesMiniDataset requires the optional 'nuscenes-devkit' package.\n"
    "Install it with:  pip install -e '.[nuscenes]'\n"
    "and download the mini split with:  \n"
    "    mkdir -p data/nuscenes && cd data/nuscenes && \\\n"
    "    wget https://www.nuscenes.org/data/v1.0-mini.tgz && tar -xf v1.0-mini.tgz"
)


def _require_nuscenes():
    """Import and return the devkit entry points, or raise a helpful error."""
    try:
        from nuscenes.nuscenes import NuScenes
        from nuscenes.utils.data_classes import Box as NuScenesBox  # noqa: F401
        from nuscenes.utils.geometry_utils import view_points  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError(f"{_MISSING_HELP}\n\nOriginal error: {exc}") from exc
    return NuScenes


class NuScenesMiniDataset(SyntheticDrivingDataset):
    """nuScenes reader behind the synthetic dataset interface.

    Args:
        split: ``"train"`` or ``"val"``, mapped to the official ``mini_train`` / ``mini_val``
            scene splits (or ``train`` / ``val`` for a full release).
        num_scenes: Optional cap on the number of scenes.
        grid: Grid geometry.
        cfg: Data configuration; ``cfg.version`` and ``cfg.dataroot`` select the release.
        cache: Optional ``.pt`` cache path used exactly like the synthetic split.

    Raises:
        ImportError: If ``nuscenes-devkit`` is not installed.
        FileNotFoundError: If ``dataroot`` (or its version sub-folder) is absent.
    """

    def __init__(
        self,
        split: str = "train",
        num_scenes: int | None = None,
        grid: GridConfig | None = None,
        cfg: DataConfig | None = None,
        cache: str | Path | None = None,
    ) -> None:
        self.cfg = cfg or DataConfig(name="nuscenes-mini")
        self.grid = grid or GridConfig()
        self.split = split
        self.num_scenes = int(num_scenes) if num_scenes else 0
        self.frames: list[dict[str, Any]] | None = None
        self._scene_tokens: list[str] = []
        self.nusc: Any = None
        if cache is not None and Path(cache).exists():
            self.load_cache(cache)
            return

        nuscenes_cls = _require_nuscenes()
        from nuscenes.utils.splits import create_splits_scenes

        root = Path(self.cfg.dataroot or "data/nuscenes")
        if not (root / self.cfg.version).exists():
            raise FileNotFoundError(
                f"nuScenes version folder '{root / self.cfg.version}' not found.\n{_MISSING_HELP}"
            )
        self.nusc = nuscenes_cls(version=self.cfg.version, dataroot=str(root), verbose=False)
        names = set(create_splits_scenes()[self.official_split()])
        self._scene_tokens = [s["token"] for s in self.nusc.scene if s["name"] in names]
        if self.num_scenes:
            self._scene_tokens = self._scene_tokens[: self.num_scenes]
        self._instance_ids = {rec["token"]: i for i, rec in enumerate(self.nusc.instance)}

    def official_split(self) -> str:
        """Name of the devkit split behind ``self.split``."""
        return f"mini_{self.split}" if self.cfg.version.endswith("mini") else self.split

    # -- generation -------------------------------------------------------------------

    def _frames_of_scene(self, scene_token: str) -> list[dict[str, Any]]:
        """Read one nuScenes scene into the shared frame-record format."""
        token = self.nusc.get("scene", scene_token)["first_sample_token"]
        out: list[dict[str, Any]] = []
        while token:
            sample = self.nusc.get("sample", token)
            out.append(self._read_sample(sample, scene_token, len(out)))
            token = sample["next"]
        return out

    def _pose(self, table: str, token: str) -> np.ndarray:
        """``(4, 4)`` pose of a calibrated sensor (in ego) or an ego pose (in global)."""
        from nuscenes.utils.geometry_utils import transform_matrix
        from pyquaternion import Quaternion

        rec = self.nusc.get(table, token)
        return transform_matrix(rec["translation"], Quaternion(rec["rotation"]))

    def _read_sample(self, sample: dict[str, Any], scene_token: str, frame_id: int) -> dict[str, Any]:
        """Convert a single nuScenes sample into a frame record."""
        lidar_sd = self.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        ego_from_lidar = self._pose("calibrated_sensor", lidar_sd["calibrated_sensor_token"])
        global_from_ego = self._pose("ego_pose", lidar_sd["ego_pose_token"])
        points = self._read_points(sample, ego_from_lidar)
        images, ks, es = self._read_cameras(sample, global_from_ego)
        return {
            "points": points,
            "images": images,
            "intrinsics": ks,
            "extrinsics": es,
            "boxes": self._read_boxes(sample, global_from_ego),
            "occupancy": occupancy_from_points(
                points[points[:, 4] == 0], self.grid, self.cfg, origin=ego_from_lidar[:3, 3]
            ),
            "scene_id": self._scene_tokens.index(scene_token),
            "frame_id": frame_id,
            "token": sample["token"],
            "global_from_ego": global_from_ego,
        }

    def _read_points(self, sample: dict[str, Any], ego_from_lidar: np.ndarray) -> np.ndarray:
        """Aggregate sweeps into ``(N, 5)`` ego-frame points inside the grid."""
        from nuscenes.utils.data_classes import LidarPointCloud

        cloud, age = LidarPointCloud.from_file_multisweep(
            self.nusc,
            sample,
            "LIDAR_TOP",
            "LIDAR_TOP",
            nsweeps=self.cfg.lidar_sweeps,
            min_distance=1.0,
        )
        xyz = (ego_from_lidar[:3, :3] @ cloud.points[:3] + ego_from_lidar[:3, 3:]).T
        points = np.concatenate([xyz, cloud.points[3:4].T / 255.0, age.T], axis=1)
        g = self.grid
        keep = (
            (xyz[:, 0] >= g.x_range[0])
            & (xyz[:, 0] < g.x_range[1])
            & (xyz[:, 1] >= g.y_range[0])
            & (xyz[:, 1] < g.y_range[1])
            & (np.abs(xyz[:, 2]) <= 10)
        )
        return points[keep].astype(np.float32)

    def _read_cameras(
        self, sample: dict[str, Any], global_from_ego: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load and resize the cameras, returning images, intrinsics and camera-from-ego."""
        from PIL import Image

        h, w = self.cfg.image_height, self.cfg.image_width
        channels = CAMERA_CHANNELS[: self.cfg.num_cameras]
        images = np.zeros((len(channels), 3, h, w), dtype=np.uint8)
        ks = np.zeros((len(channels), 3, 3), dtype=np.float32)
        es = np.zeros((len(channels), 4, 4), dtype=np.float32)
        for ci, channel in enumerate(channels):
            sd = self.nusc.get("sample_data", sample["data"][channel])
            cam_pose = self._pose("ego_pose", sd["ego_pose_token"]) @ self._pose(
                "calibrated_sensor", sd["calibrated_sensor_token"]
            )
            es[ci] = np.linalg.inv(cam_pose) @ global_from_ego
            k = np.asarray(
                self.nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])["camera_intrinsic"]
            )
            with Image.open(Path(self.nusc.dataroot) / sd["filename"]) as img:
                ks[ci] = np.diag([w / img.width, h / img.height, 1.0]) @ k
                resized = img.convert("RGB").resize((w, h), Image.BILINEAR)
            images[ci] = np.asarray(resized, dtype=np.uint8).transpose(2, 0, 1)
        return images, ks, es

    def _read_boxes(self, sample: dict[str, Any], global_from_ego: np.ndarray) -> np.ndarray:
        """Convert annotated boxes into the shared ``(M, 11)`` ego layout."""
        from nuscenes.eval.common.utils import quaternion_yaw
        from nuscenes.eval.detection.utils import category_to_detection_name
        from pyquaternion import Quaternion

        ego_from_global = np.linalg.inv(global_from_ego)
        ego_yaw = quaternion_yaw(Quaternion(matrix=global_from_ego[:3, :3], atol=1e-6, rtol=1e-6))
        rows: list[list[float]] = []
        for token in sample["anns"]:
            ann = self.nusc.get("sample_annotation", token)
            name = category_to_detection_name(ann["category_name"])
            if name is None or ann["num_lidar_pts"] + ann["num_radar_pts"] == 0:
                continue
            center = ego_from_global[:3, :3] @ ann["translation"] + ego_from_global[:3, 3]
            velocity = ego_from_global[:3, :3] @ np.nan_to_num(self.nusc.box_velocity(token))
            yaw = quaternion_yaw(Quaternion(ann["rotation"])) - ego_yaw
            w, length, h = ann["size"]
            rows.append(
                [
                    *center,
                    length,
                    w,
                    h,
                    np.arctan2(np.sin(yaw), np.cos(yaw)),
                    velocity[0],
                    velocity[1],
                    DETECTION_NAMES.index(name),
                    self._instance_ids[ann["instance_token"]],
                ]
            )
        return np.asarray(rows, dtype=np.float32).reshape(-1, 11)

    def build(self, verbose: bool = False) -> "NuScenesMiniDataset":
        """Read every scene of the split into memory."""
        frames: list[dict[str, Any]] = []
        for i, tok in enumerate(self._scene_tokens):
            frames.extend(self._frames_of_scene(tok))
            if verbose:
                print(f"    read scene {i + 1}/{len(self._scene_tokens)}")
        self.frames = frames
        return self

    def __len__(self) -> int:
        """Number of samples in the split."""
        if self.frames is not None:
            return len(self.frames)
        return sum(self.nusc.get("scene", t)["nbr_samples"] for t in self._scene_tokens)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return the tensorised sample at ``index`` (building lazily if needed)."""
        if self.frames is None:
            self.build()
        assert self.frames is not None
        return self._to_tensors(self.frames[index])

    @staticmethod
    def _to_tensors(frame: dict[str, Any]) -> dict[str, Any]:
        """Tensorise a nuScenes frame record into the shared sample dict."""
        return SyntheticDrivingDataset._to_tensors(frame)

    def class_names(self) -> tuple[str, ...]:
        """Return the class-name tuple used by this adapter."""
        return DETECTION_NAMES


def smoke_check() -> str:
    """Return a short human-readable status string for the optional dependency."""
    try:
        _require_nuscenes()
    except ImportError as exc:
        return f"nuscenes-devkit unavailable: {str(exc).splitlines()[0]}"
    return "nuscenes-devkit available"
