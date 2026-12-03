"""Average Precision (AP) at a fixed IoU threshold.

Matching follows the Pascal-VOC protocol: detections from all images are
ranked by score, and each one is compared with the ground-truth box it
overlaps most. It is a true positive if that IoU reaches ``min_iou`` and the
box has not already been claimed by a higher-scoring detection; otherwise it
is a false positive (a duplicate or a miss).

Two ways of turning the precision-recall curve into a single number are
supported:

- ``"trapezoid"`` integrates the raw curve with the trapezoidal rule. This is
  the protocol all AP values reported in this repository were measured with.
- ``"voc"`` is the all-point interpolated AP of VOC 2010+: precision is first
  made monotonically non-increasing, then summed over each recall step. It is
  usually slightly higher than ``"trapezoid"``.
"""

from typing import Dict, Hashable, List, Sequence, Tuple

import numpy as np

from .annotation import AnnotationRect
from .label_grid import iou

Detections = Dict[Hashable, Sequence[Tuple[AnnotationRect, float]]]
GroundTruth = Dict[Hashable, Sequence[AnnotationRect]]


def calculate_ap_pr(
    det_boxes_scores: Detections,
    gt_boxes: GroundTruth,
    min_iou: float = 0.5,
    interpolation: str = "trapezoid",
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute AP and the precision-recall curve over a whole split.

    @param det_boxes_scores: image id -> list of (box, score) detections
    @param gt_boxes: image id -> list of ground-truth boxes; only images listed
        here are evaluated
    @param min_iou: IoU a detection needs with a ground truth to count as a hit
    @param interpolation: "trapezoid" or "voc", see the module docstring
    @return: (average_precision, precision, recall), the curves ordered by
        descending detection score
    """
    assert interpolation in ("trapezoid", "voc")

    num_gt = sum(len(boxes) for boxes in gt_boxes.values())

    # (score, image id, index of the most-overlapping GT or -1 if below min_iou)
    ranked: List[Tuple[float, Hashable, int]] = []
    for image_id, gts in gt_boxes.items():
        for box, score in det_boxes_scores.get(image_id, []):
            best_iou, best_j = 0.0, -1
            for j, gt in enumerate(gts):
                overlap = iou(box, gt)
                if overlap > best_iou:
                    best_iou, best_j = overlap, j
            ranked.append((score, image_id, best_j if best_iou >= min_iou else -1))
    ranked.sort(key=lambda d: d[0], reverse=True)

    claimed = set()
    is_tp = np.zeros(len(ranked), dtype=bool)
    for k, (_, image_id, j) in enumerate(ranked):
        if j >= 0 and (image_id, j) not in claimed:
            claimed.add((image_id, j))
            is_tp[k] = True

    tp = np.cumsum(is_tp)
    fp = np.cumsum(~is_tp)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(num_gt, 1)

    if num_gt == 0 or len(ranked) == 0:
        return 0.0, precision, recall

    if interpolation == "trapezoid":
        ap = float(np.sum(np.diff(recall) * (precision[1:] + precision[:-1]) / 2.0))
    else:
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        ap = float(np.sum(np.diff(recall, prepend=0.0) * envelope))

    return ap, precision, recall
