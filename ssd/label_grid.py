"""Box IoU and IoU-based assignment of anchors to ground-truth boxes."""

from typing import Sequence

import numpy as np

from .annotation import AnnotationRect


def iou(rect1: AnnotationRect, rect2: AnnotationRect) -> float:
    """Intersection over union of two boxes; 0.0 for disjoint or degenerate boxes."""
    inter_x1 = max(rect1.x1, rect2.x1)
    inter_y1 = max(rect1.y1, rect2.y1)
    inter_x2 = min(rect1.x2, rect2.x2)
    inter_y2 = min(rect1.y2, rect2.y2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    if intersection == 0.0:
        return 0.0

    union = rect1.area() + rect2.area() - intersection
    if union <= 0.0:
        return 0.0

    return intersection / union


def get_label_grid(
    anchor_grid: np.ndarray, gts: Sequence[AnnotationRect], min_iou: float
) -> tuple[np.ndarray, ...]:
    """Mark every anchor whose IoU with any ground-truth box reaches ``min_iou``.

    @param anchor_grid: anchors of shape (..., 4)
    @return: 1-tuple holding a boolean grid of shape anchor_grid.shape[:-1]
    """
    grid_shape = anchor_grid.shape[:-1]
    label_grid = np.zeros(grid_shape, dtype=bool)

    if len(gts) == 0:
        return (label_grid,)

    for index in np.ndindex(grid_shape):
        anchor = AnnotationRect.fromarray(anchor_grid[index])
        for gt in gts:
            if iou(anchor, gt) >= min_iou:
                label_grid[index] = 1
                break

    return (label_grid,)
