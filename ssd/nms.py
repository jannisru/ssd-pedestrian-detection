"""Greedy non-maximum suppression over (box, score) detections."""

from typing import List, Sequence, Tuple

from .annotation import AnnotationRect
from .label_grid import iou


def non_maximum_suppression(
    boxes_scores: Sequence[Tuple[AnnotationRect, float]], threshold: float
) -> List[Tuple[AnnotationRect, float]]:
    """Greedy IoU-based non-maximum suppression.
    @param boxes_scores: Sequence of tuples of annotations and scores
    @param threshold: Threshold for NMS

    @return: A list of tuples of the remaining boxes after NMS together with their scores
    """
    available = sorted(boxes_scores, key=lambda x: x[1], reverse=True)

    result = []

    while available:
        best = available.pop(0)
        result.append(best)

        best_box = best[0]
        available = [
            (box, score)
            for box, score in available
            if iou(best_box, box) < threshold
        ]
    return result
