import numpy as np
import pytest
import torch

from ssd.anchors import get_anchor_grid
from ssd.annotation import AnnotationRect
from ssd.bbr import apply_bbr, get_bbr_loss
from ssd.label_grid import get_label_grid, iou
from ssd.nms import non_maximum_suppression


def test_anchor_grid_shape_and_geometry():
    grid = get_anchor_grid(
        num_rows=4, num_cols=3, scale_factor=16, anchor_widths=[8, 16], aspect_ratios=[2.0]
    )
    assert grid.shape == (4, 3, 1, 2, 4)
    x1, y1, x2, y2 = grid[1, 2, 0, 1]
    assert (x1 + x2) / 2 == pytest.approx(2.5 * 16)  # column 2 center
    assert (y1 + y2) / 2 == pytest.approx(1.5 * 16)  # row 1 center
    assert x2 - x1 == pytest.approx(16)
    assert y2 - y1 == pytest.approx(32)  # height = ratio * width


def test_iou():
    a = AnnotationRect(0, 0, 10, 10)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, AnnotationRect(5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert iou(a, AnnotationRect(20, 20, 30, 30)) == 0.0


def test_label_grid_marks_overlapping_anchors():
    grid = get_anchor_grid(2, 2, scale_factor=10, anchor_widths=[10], aspect_ratios=[1.0])
    (labels,) = get_label_grid(grid, [AnnotationRect(0, 0, 10, 10)], min_iou=0.5)
    assert labels.shape == (2, 2, 1, 1)
    assert labels[0, 0, 0, 0] and labels.sum() == 1


def test_nms_suppresses_duplicates_and_keeps_best():
    dets = [
        (AnnotationRect(0, 0, 10, 10), 0.6),
        (AnnotationRect(1, 1, 11, 11), 0.9),
        (AnnotationRect(50, 50, 60, 60), 0.3),
    ]
    kept = non_maximum_suppression(dets, threshold=0.3)
    assert [score for _, score in kept] == [0.9, 0.3]


def test_bbr_encoding_round_trip():
    anchor = np.array([10.0, 20.0, 30.0, 60.0])
    gt = torch.tensor([[12.0, 18.0, 36.0, 70.0]])
    w, h = 20.0, 40.0
    adj = torch.tensor([
        ((12 + 36) / 2 - 20) / w,
        ((18 + 70) / 2 - 40) / h,
        np.log(24 / w),
        np.log(52 / h),
    ], dtype=torch.float32)

    box = apply_bbr(anchor, adj)
    assert np.allclose(np.array(box), gt[0].numpy(), atol=1e-4)

    loss = get_bbr_loss(torch.tensor(anchor[None], dtype=torch.float32), adj[None], gt)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
