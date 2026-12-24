"""Global scene augmentation for training."""

from __future__ import annotations

import math
from typing import Any

import torch

__all__ = ["augment_batch"]


def augment_batch(
    batch: dict[str, Any], max_angle: float = math.pi / 8, max_scale: float = 0.05
) -> dict[str, Any]:
    """Flip, rotate and scale every scene about the ego origin.

    Points and boxes move by the same transform and ``camera_from_ego`` absorbs its inverse,
    so the images still line up with the scene. Occupancy labels are not transformed, so this
    must not be used while training the occupancy head.
    """
    points = batch["points"].clone()
    extrinsics = batch["extrinsics"].clone()
    boxes = []
    for i, box in enumerate(batch["boxes"]):
        flip_x, flip_y = (1.0 if torch.rand(()) < 0.5 else -1.0 for _ in range(2))
        angle = float(torch.rand(()) * 2 - 1) * max_angle
        scale = 1.0 + float(torch.rand(()) * 2 - 1) * max_scale
        c, s = math.cos(angle), math.sin(angle)
        rotation = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        linear = rotation @ torch.diag(torch.tensor([flip_x, flip_y, 1.0]))

        mask = batch["point_batch"] == i
        points[mask, :3] = scale * points[mask, :3] @ linear.T
        box = box.clone()
        heading = torch.stack([box[:, 6].cos(), box[:, 6].sin()], 1) @ linear[:2, :2].T
        box[:, :3] = scale * box[:, :3] @ linear.T
        box[:, 3:6] *= scale
        box[:, 6] = torch.atan2(heading[:, 1], heading[:, 0])
        box[:, 7:9] = scale * box[:, 7:9] @ linear[:2, :2].T
        boxes.append(box)
        # Scaling a scene and its camera distances together leaves every pixel in place, so
        # the camera only needs the orthogonal part and a scaled translation.
        extrinsics[i, :, :3, :3] = extrinsics[i, :, :3, :3] @ linear.T
        extrinsics[i, :, :3, 3] *= scale
    return {**batch, "points": points, "boxes": boxes, "extrinsics": extrinsics}
