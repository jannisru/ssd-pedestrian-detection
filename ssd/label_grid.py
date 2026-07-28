from typing import Sequence
import numpy as np

from .annotation import AnnotationRect


def iou(rect1: AnnotationRect, rect2: AnnotationRect) -> float:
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


# Code for Exercise 4.2c; Runable in this file:
# following imports are only relevant for Exercise 4.2c
from pathlib import Path
from PIL import Image, ImageDraw
from .annotation import read_groundtruth_file
from .anchors import get_anchor_grid
from .paths import TRAIN_DIR


def main():
    SCRIPT_DIR = Path(__file__).resolve().parent          
    DATA_DIR   = TRAIN_DIR

    image_id    = "02242500"  
    image_path  = DATA_DIR / f"{image_id}.jpg"
    gt_path     = DATA_DIR / f"{image_id}.gt_data.txt"
    output_path = SCRIPT_DIR / f"label_grid_{image_id}.jpg"

    img = Image.open(image_path)
    img_width, img_height = img.size
    gts = read_groundtruth_file(str(gt_path))

    scale_factor = 8.0
    num_cols = int(img_width  / scale_factor)
    num_rows = int(img_height / scale_factor)

    anchor_widths = [16.0, 32.0, 48.0, 64.0, 96.0, 128.0, 160.0, 192.0]
    aspect_ratios = [1.5, 2.0, 2.5, 3.0]

    anchor_grid = get_anchor_grid(
        num_rows, num_cols, scale_factor, anchor_widths, aspect_ratios
    )
    (label_grid,) = get_label_grid(anchor_grid, gts, min_iou=0.7)

    draw = ImageDraw.Draw(img)

    for idx in np.argwhere(label_grid == 1):
        anchor = AnnotationRect.fromarray(anchor_grid[tuple(idx)])
        draw.rectangle(
            [anchor.x1, anchor.y1, anchor.x2, anchor.y2],
            outline="red",
            width=2,
        )

    for gt in gts:
        draw.rectangle(
            [gt.x1, gt.y1, gt.x2, gt.y2],
            outline="green",
            width=3,
        )

    img.save(output_path)
    img.show()
    print(f"Saved result to {output_path}")


if __name__ == "__main__":
    main()