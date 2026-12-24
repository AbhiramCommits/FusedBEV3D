"""Geometry and official-metric checks on nuScenes-mini; skipped without the data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from fusedbev3d.config import DataConfig, GridConfig, ModelConfig
from fusedbev3d.data.augment import augment_batch
from fusedbev3d.models.camera_encoder import ego_to_pixel_depth
from fusedbev3d.models.heads import CenterHead
from fusedbev3d.targets import build_center_targets

ROOT = Path(__file__).resolve().parents[1] / "data" / "nuscenes"
needs_data = pytest.mark.skipif(not (ROOT / "v1.0-mini").exists(), reason="nuScenes-mini not found")
GRID = GridConfig(x_range=(-51.2, 51.2), y_range=(-51.2, 51.2), z_range=(-1, 3), voxel_size=0.4)


def test_decoding_the_targets_returns_the_boxes():
    boxes = torch.tensor(
        [[3.3, -7.9, 0.8, 4.5, 1.9, 1.6, 0.7, 2.0, -1.0, 0, 1], [-20.0, 11.13, 0.5, 0.7, 0.6, 1.7, -2.9, 0, 1, 2, 2]]
    )
    target = build_center_targets([boxes], GRID, 3)
    head = CenterHead(ModelConfig(), 4)
    out = head.decode({"heatmap": torch.logit(target["heatmap"], 1e-4), "reg": target["reg"]}, GRID, k=2)
    order = out["classes"][0].argsort()
    torch.testing.assert_close(out["boxes"][0][order], boxes[:, :9], atol=1e-4, rtol=0)
    assert out["classes"][0][order].tolist() == [0, 2]


def test_augmentation_keeps_pixels_and_box_contents():
    torch.manual_seed(0)
    box = torch.tensor([[10.0, 3.0, 1.0, 4.0, 2.0, 1.5, 0.4, 1.0, 0.0, 0, 0]])
    inside = torch.tensor([[11.0, 3.6, 1.2, 0.5, 0.0]])
    extrinsics = torch.tensor([[0.0, -1, 0, 0.1], [0, 0, -1, 1.5], [1, 0, 0, -0.5], [0, 0, 0, 1]])
    k = torch.tensor([[100.0, 0, 50], [0, 100, 30], [0, 0, 1]])
    batch = {"points": inside, "point_batch": torch.zeros(1, dtype=torch.long), "boxes": [box], "extrinsics": extrinsics[None, None]}
    before = ego_to_pixel_depth(inside[:, :3], k, extrinsics)
    for _ in range(8):
        aug = augment_batch(batch)
        after = ego_to_pixel_depth(aug["points"][:, :3], k, aug["extrinsics"][0, 0])
        torch.testing.assert_close(after[0], before[0], atol=1e-3, rtol=0)
        torch.testing.assert_close(after[1], before[1], atol=1e-3, rtol=0)
        new = aug["boxes"][0][0]
        rel = aug["points"][0, :2] - new[:2]
        along = rel[0] * new[6].cos() + rel[1] * new[6].sin()
        ref = (inside[0, :2] - box[0, :2]) @ torch.stack([box[0, 6].cos(), box[0, 6].sin()])
        torch.testing.assert_close(along * box[0, 3] / new[3], ref, atol=1e-4, rtol=0)


@pytest.fixture(scope="module")
def scene():
    pytest.importorskip("nuscenes")
    from fusedbev3d.data.nuscenes_adapter import NuScenesMiniDataset

    cfg = DataConfig(name="nuscenes-mini", dataroot=str(ROOT), lidar_sweeps=1, image_height=225, image_width=400)
    return NuScenesMiniDataset("val", num_scenes=1, grid=GRID, cfg=cfg).build()


@needs_data
def test_boxes_contain_lidar_points(scene):
    """Points and boxes only line up when both are in the same frame."""
    filled = []
    for frame in scene.frames[::8]:
        for box in frame["boxes"]:
            if np.hypot(box[0], box[1]) > 25:
                continue
            rel = frame["points"][:, :3] - box[:3]
            c, s = np.cos(box[6]), np.sin(box[6])
            local = np.stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1], rel[:, 2]], 1)
            filled.append(bool((np.abs(local) <= box[3:6] / 2 + 0.1).all(1).any()))
    assert len(filled) > 30
    assert np.mean(filled) > 0.9


@needs_data
def test_boxes_project_to_the_devkit_pixels(scene):
    """Projected centres match the devkit's own global-to-camera chain."""
    from nuscenes.utils.geometry_utils import view_points

    frame = scene.frames[5]
    sample = scene.nusc.get("sample", frame["token"])
    ours = {}
    for ci in range(6):
        u, v, d = ego_to_pixel_depth(
            torch.tensor(frame["boxes"][:, :3]),
            torch.tensor(frame["intrinsics"][ci]),
            torch.tensor(frame["extrinsics"][ci]),
        )
        ours[ci] = torch.stack([u, v, d], 1).numpy()
    from fusedbev3d.data.nuscenes_adapter import CAMERA_CHANNELS

    checked = 0
    for ci, channel in enumerate(CAMERA_CHANNELS):
        _, boxes, k = scene.nusc.get_sample_data(sample["data"][channel])
        for box in boxes:
            instance = scene.nusc.get("sample_annotation", box.token)["instance_token"]
            row = np.flatnonzero(frame["boxes"][:, 10] == scene._instance_ids[instance])
            if len(row) == 0:
                continue
            u, v, _ = view_points(box.center[:, None], k, normalize=True)[:, 0]
            np.testing.assert_allclose(ours[ci][row[0]], [u / 4, v / 4, box.center[2]], atol=0.5)
            checked += 1
    assert checked > 10


@needs_data
def test_splits_do_not_share_scenes():
    pytest.importorskip("nuscenes")
    from fusedbev3d.data.nuscenes_adapter import NuScenesMiniDataset

    cfg = DataConfig(name="nuscenes-mini", dataroot=str(ROOT))
    train, val = (NuScenesMiniDataset(s, grid=GRID, cfg=cfg) for s in ("train", "val"))
    assert (len(train._scene_tokens), len(val._scene_tokens)) == (8, 2)
    assert not set(train._scene_tokens) & set(val._scene_tokens)
