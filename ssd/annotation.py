"""Bounding-box abstraction and ground-truth file parsing."""

from typing import List

import numpy as np


class AnnotationRect:
    """Axis-aligned bounding box in pixel coordinates (x1, y1, x2, y2)."""

    def __init__(self, x1, y1, x2, y2):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2

    def area(self):
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def __array__(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2])

    @staticmethod
    def fromarray(arr: np.ndarray):
        return AnnotationRect(arr[0], arr[1], arr[2], arr[3])


def read_groundtruth_file(path: str) -> List[AnnotationRect]:
    """Read a ``*.gt_data.txt`` ground-truth file into a list of AnnotationRects."""
    rects = []

    with open(path, "r") as file:
        for line in file:
            values = line.strip().split()

            x1 = float(values[0])
            y1 = float(values[1])
            x2 = float(values[2])
            y2 = float(values[3])

            rects.append(AnnotationRect(x1, y1, x2, y2))

    return rects
