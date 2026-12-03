import numpy as np
import pytest

from ssd.annotation import AnnotationRect
from ssd.metrics import calculate_ap_pr


def box(x):
    return AnnotationRect(x, 0, x + 10, 20)


def test_perfect_detections():
    gt = {1: [box(0), box(50)], 2: [box(0)]}
    det = {1: [(box(0), 0.9), (box(50), 0.8)], 2: [(box(0), 0.7)]}
    ap, precision, recall = calculate_ap_pr(det, gt, interpolation="voc")
    assert ap == pytest.approx(1.0)
    assert np.allclose(precision, 1.0)
    assert recall[-1] == pytest.approx(1.0)


def test_duplicate_detection_counts_as_false_positive():
    gt = {1: [box(0)]}
    det = {1: [(box(0), 0.9), (box(1), 0.8)]}
    _, precision, recall = calculate_ap_pr(det, gt)
    assert precision.tolist() == [1.0, 0.5]
    assert recall.tolist() == [1.0, 1.0]


def test_ranking_matters():
    gt = {1: [box(0)], 2: [box(0)]}
    good_first = {1: [(box(0), 0.9), (box(100), 0.1)], 2: [(box(0), 0.8)]}
    bad_first = {1: [(box(0), 0.1), (box(100), 0.9)], 2: [(box(0), 0.8)]}
    for interpolation in ("trapezoid", "voc"):
        good = calculate_ap_pr(good_first, gt, interpolation=interpolation)[0]
        bad = calculate_ap_pr(bad_first, gt, interpolation=interpolation)[0]
        assert good > bad


def test_known_values():
    # ranked: TP, FP, TP  ->  P = [1, .5, .667], R = [.5, .5, 1]
    gt = {1: [box(0), box(50)]}
    det = {1: [(box(0), 0.9), (box(200), 0.8), (box(50), 0.7)]}
    trapezoid, _, _ = calculate_ap_pr(det, gt, interpolation="trapezoid")
    voc, _, _ = calculate_ap_pr(det, gt, interpolation="voc")
    assert trapezoid == pytest.approx(0.5 * (0.5 + 2 / 3) / 2)
    assert voc == pytest.approx(0.5 * 1.0 + 0.5 * 2 / 3)


def test_no_detections():
    ap, _, _ = calculate_ap_pr({}, {1: [box(0)]})
    assert ap == 0.0
