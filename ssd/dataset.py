# copy your dataset.py code from assignment 6 here
# everything that you want points for has to be in this folder
#
# Assignment 8: Kopie des a7-Datasets, erweitert um ein BBR-Zielgitter. __getitem__ liefert nun
# zusätzlich pro Anker die Koordinaten der am besten passenden Ground-Truth-Box, damit im Training
# die Bounding-Box-Regression-Targets berechnet werden können.

from typing import Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader

# further imports:
import torch.utils.data # imported because Pylance had a problem with "torch.utils.data.Dataset"

import os
import numpy as np
from PIL import Image, ImageOps
from torchvision.transforms import v2
import torch.utils.data

from .annotation import read_groundtruth_file, AnnotationRect
from .label_grid import get_label_grid

# further imports for a7
import random
from pathlib import Path
from PIL import ImageDraw, ImageEnhance


"""
The four augmentation combinations are chosen to isolate and combine the two augmentation categories implemented above:

- "none": Serves as the baseline without any augmentation. This is necessary as a reference point. Without it, no meaningful statement can
  be made about whether augmentation helps or hurts performance.

- "color": Applies brightness jitter and random grayscale only. The motivation is robustness against illumination variance, which is realistic for
  pedestrian detection datasets captured under varying lighting conditions (e.g. indoor vs. outdoor). This combination isolates the effect of
  color augmentation from geometric changes.

- "geometric": Applies horizontal flip and small-angle rotation only. The motivation is position and orientation invariance. A detector should
  recognize persons regardless of whether they appear on the left or right side of the frame, or are slightly tilted.
  Vertical flip is intentionally excluded, as upside-down persons are unrealistic in pedestrian detection scenarios (see lecture).
  This combination isolates the effect of geometric augmentation from color changes and allows direct comparison with
  "color" to assess which augmentation type is more beneficial for this task.

- "both": Applies all four augmentations simultaneously. This tests whether the effects of color and geometric augmentation are
  complementary when combined. It also tests the boundary of "too much augmentation" (see lecture).
"""

class MMP_Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        path_to_data: str,
        image_size: int,
        anchor_grids: list,
        min_iou: float,
        is_test: bool,
        augmentation: str = "none"
    ):
        """
        @param anchor_grids: List of anchor grids, one per detection scale. Every grid is used
            for every image; __getitem__ returns one label grid and one BBR target grid per scale.
        @param min_iou: The minimum IoU that is required for an overlap for the label grid.
        @param is_test: Whether this is the test set (True) or the validation/training set (False)
        @augmentation: Which augmentations to apply of:
            "none": none augmentation
            "color": colour space transformations only
            "geometric": geometric transformation only
            "both: both color and geometric transformations
        """

        assert augmentation in ("none", "color", "geometric", "both")

        self.path_to_data = path_to_data
        self.image_size = image_size
        self.anchor_grids = anchor_grids
        self.min_iou = min_iou
        self.is_test = is_test
        self.augmentation = augmentation

        self.image_file_names = sorted([
            filename
            for filename in os.listdir(path_to_data)
            if filename.endswith(".jpg")
        ])

        self.annotations = []

        if not is_test:
            for image_filename in self.image_file_names:
                gt_file_name = image_filename.replace(".jpg", ".gt_data.txt")
                gt_path = os.path.join(path_to_data, gt_file_name)
                self.annotations.append(read_groundtruth_file(gt_path))

        self.color_transform = v2.Compose([
            v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            v2.RandomGrayscale(p=0.3)
        ])

        self.transform = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize((self.image_size, self.image_size)),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # same source as in the previous assignments
        ])


    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, list, list, int]:
        """
        @return: 4-tuple of image tensor, a list of label grids (one per scale), a list of BBR
        target grids (one per scale), and the image (file-)number. Each BBR target grid has shape
        (rows, cols, R, W, 4) and stores, for every anchor, the coordinates (x1, y1, x2, y2) of the
        ground truth with the highest IoU. Background anchors contain zeros and are masked out via
        the label grid when the BBR loss is computed. The lists follow the order of anchor_grids.
        """
        image_filename = self.image_file_names[idx]
        image_path = os.path.join(self.path_to_data, image_filename)

        img = Image.open(image_path)
        w, h = img.size

        size_square = max(w, h)
        padding_right = size_square - w
        padding_bottom = size_square - h
        img = ImageOps.expand(
            img,
            border=(0, 0, padding_right, padding_bottom),
            fill=0,
        )

        # new
        rects = [] if self.is_test else list(self.annotations[idx])

        if not self.is_test and self.augmentation in ("geometric", "both"):
            square_size = img.size[0]

            if random.random() < 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                rects = [
                    AnnotationRect(
                        square_size - rect.x2,
                        rect.y1,
                        square_size - rect.x1,
                        rect.y2
                    )
                    for rect in rects
                ]

            if random.random() < 0.5:
                angle = random.uniform(-15.0, 15.0)
                img = img.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)

                angle_rad = np.deg2rad(angle)
                cos_a = np.cos(angle_rad)
                sin_a = np.sin(angle_rad)
                cx = cy = square_size / 2.0

                new_rects = []
                for rect in rects:
                    corners = np.array([
                        [rect.x1, rect.y1],
                        [rect.x2, rect.y1],
                        [rect.x2, rect.y2],
                        [rect.x1, rect.y2]
                    ])
                    shifted = corners - np.array([cx, cy])
                    rot_matrix = np.array([
                        [cos_a, sin_a],
                        [-sin_a, cos_a]
                    ])
                    rotated = shifted @ rot_matrix.T
                    rotated += np.array([cx, cy])


                    new_x1 = float(np.clip(np.min(rotated[:, 0]), 0.0, square_size))
                    new_y1 = float(np.clip(np.min(rotated[:, 1]), 0.0, square_size))
                    new_x2 = float(np.clip(np.max(rotated[:, 0]), 0.0, square_size))
                    new_y2 = float(np.clip(np.max(rotated[:, 1]), 0.0, square_size))

                    if new_x2 > new_x1 and new_y2 > new_y1:
                        new_rects.append(AnnotationRect(new_x1, new_y1, new_x2, new_y2))
                rects = new_rects

            if random.random() < 0.5:
                crop_base = img.size[0]
                crop_size = int(crop_base * random.uniform(0.7, 1.0))
                left = random.randint(0, crop_base - crop_size)
                top = random.randint(0, crop_base - crop_size)
                img = img.crop((left, top, left + crop_size, top + crop_size))
                cropped_rects = []
                for rect in rects:
                    nx1 = float(np.clip(rect.x1 - left, 0.0, crop_size))
                    ny1 = float(np.clip(rect.y1 - top, 0.0, crop_size))
                    nx2 = float(np.clip(rect.x2 - left, 0.0, crop_size))
                    ny2 = float(np.clip(rect.y2 - top, 0.0, crop_size))
                    if nx2 > nx1 and ny2 > ny1:
                        cropped_rects.append(AnnotationRect(nx1, ny1, nx2, ny2))
                rects = cropped_rects

        if not self.is_test and self.augmentation in ("color", "both"):
            img = self.color_transform(img)

        tensor = self.transform(img)

        label_tensors = []
        bbr_target_tensors = []

        if self.is_test:
            for grid in self.anchor_grids:
                label_tensors.append(torch.zeros(grid.shape[:-1], dtype=torch.long))
                bbr_target_tensors.append(torch.zeros(grid.shape, dtype=torch.float32))
        else:
            scale = self.image_size / img.size[0]
            rects_scaled = [
                AnnotationRect(
                    rect.x1 * scale,
                    rect.y1 * scale,
                    rect.x2 * scale,
                    rect.y2 * scale,
                )
                for rect in rects
            ]
            gts = (
                np.array([[r.x1, r.y1, r.x2, r.y2] for r in rects_scaled], dtype=np.float64)
                if len(rects_scaled) > 0
                else None
            )

            for grid in self.anchor_grids:
                (label_grid,) = get_label_grid(grid, rects_scaled, self.min_iou)
                bbr_target_grid = np.zeros(grid.shape, dtype=np.float32)

                if gts is not None:
                    anchors_flat = grid.reshape(-1, 4).astype(np.float64)

                    inter_x1 = np.maximum(anchors_flat[:, None, 0], gts[None, :, 0])
                    inter_y1 = np.maximum(anchors_flat[:, None, 1], gts[None, :, 1])
                    inter_x2 = np.minimum(anchors_flat[:, None, 2], gts[None, :, 2])
                    inter_y2 = np.minimum(anchors_flat[:, None, 3], gts[None, :, 3])
                    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
                    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
                    intersection = inter_w * inter_h

                    anchor_area = (anchors_flat[:, 2] - anchors_flat[:, 0]) * (anchors_flat[:, 3] - anchors_flat[:, 1])
                    gt_area = (gts[:, 2] - gts[:, 0]) * (gts[:, 3] - gts[:, 1])
                    union = anchor_area[:, None] + gt_area[None, :] - intersection
                    iou_matrix = np.where(union > 0.0, intersection / union, 0.0)

                    best_anchor = np.argmax(iou_matrix, axis=0)
                    best_anchor_iou = iou_matrix[best_anchor, np.arange(iou_matrix.shape[1])]
                    best_anchor = best_anchor[best_anchor_iou >= 0.2]
                    label_flat = label_grid.reshape(-1)
                    label_flat[best_anchor] = True
                    label_grid = label_flat.reshape(label_grid.shape)

                    best_gt = np.argmax(iou_matrix, axis=1)
                    bbr_target_grid = gts[best_gt].reshape(grid.shape).astype(np.float32)
                    bbr_target_grid *= label_grid.astype(np.float32)[..., None]

                label_tensors.append(torch.from_numpy(label_grid).long())
                bbr_target_tensors.append(torch.from_numpy(bbr_target_grid).float())

        image_id = int(os.path.splitext(image_filename)[0])

        return tensor, label_tensors, bbr_target_tensors, image_id



    def __len__(self) -> int:
        return len(self.image_file_names)


def get_dataloader(
    path_to_data: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    anchor_grids: list,
    is_test: bool,
    augmentation: str = "none"
) -> DataLoader:

    dataset = MMP_Dataset(path_to_data=path_to_data, image_size=image_size, anchor_grids=anchor_grids, min_iou=0.5, is_test=is_test, augmentation=augmentation)

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=not is_test,
        num_workers=num_workers,
    )

    return dataloader


def calculate_max_coverage(loader: DataLoader, min_iou: float) -> float:
    """
    @param loader: A DataLoader object, generated with the get_dataloader function.
    @param min_iou: Minimum IoU overlap that is required to count a ground truth box as covered.
    @return: Ratio of how mamy ground truth boxes are covered by a label grid box. Must be a value between 0 and 1.
    """
    dataset = loader.dataset
    assert isinstance(dataset, MMP_Dataset) # inserted to avoid pylance warnings

    if dataset.is_test:
        return 0.0

    anchors = np.concatenate(
        [grid.reshape(-1, 4) for grid in dataset.anchor_grids], axis=0
    ).astype(np.float64)
    anchor_areas = (anchors[:, 2] - anchors[:, 0]) * (anchors[:, 3] - anchors[:, 1])

    total_gt   = 0
    covered_gt = 0

    for img_idx, image_filename in enumerate(dataset.image_file_names):
        img_path = os.path.join(dataset.path_to_data, image_filename)
        with Image.open(img_path) as img:
            w, h = img.size
        scale = dataset.image_size / max(w, h)

        for rect in dataset.annotations[img_idx]:
            total_gt += 1

            gt = np.array(
                [rect.x1 * scale, rect.y1 * scale,
                rect.x2 * scale, rect.y2 * scale],
                dtype=np.float64,
            )

            inter_x1 = np.maximum(anchors[:, 0], gt[0])
            inter_y1 = np.maximum(anchors[:, 1], gt[1])
            inter_x2 = np.minimum(anchors[:, 2], gt[2])
            inter_y2 = np.minimum(anchors[:, 3], gt[3])

            inter_w = np.maximum(0.0, inter_x2 - inter_x1)
            inter_h = np.maximum(0.0, inter_y2 - inter_y1)
            intersection = inter_w * inter_h

            gt_area  = (gt[2] - gt[0]) * (gt[3] - gt[1])
            union    = anchor_areas + gt_area - intersection
            iou_vals = np.where(union > 0.0, intersection / union, 0.0)

            if np.any(iou_vals >= min_iou):
                covered_gt += 1

    return covered_gt / total_gt if total_gt > 0 else 0.0