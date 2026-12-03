from typing import Sequence
import numpy as np


def get_anchor_grid(
    num_rows: int,
    num_cols: int,
    scale_factor: float,
    anchor_widths: Sequence[float],
    aspect_ratios: Sequence[float],
) -> np.ndarray:
    """Tile anchors over a feature map.

    Every cell of a ``num_rows x num_cols`` grid with stride ``scale_factor`` gets
    one anchor per (aspect ratio, width) pair, centered on the cell; height is
    ``aspect_ratio * width``.

    @return: float32 array of shape (num_rows, num_cols, len(aspect_ratios),
        len(anchor_widths), 4) holding x1, y1, x2, y2
    """
    widths = np.asarray(anchor_widths, dtype=np.float32)
    ratios = np.asarray(aspect_ratios, dtype=np.float32)

    widths_grid  = widths[None, None, None, :]
    ratios_grid  = ratios[None, None, :, None]
    heights_grid = ratios_grid * widths_grid

    center_y = (np.arange(num_rows, dtype=np.float32) + 0.5) * scale_factor
    center_x = (np.arange(num_cols, dtype=np.float32) + 0.5) * scale_factor
    center_y_grid = center_y[:, None, None, None]
    center_x_grid = center_x[None, :, None, None]

    half_w = widths_grid  / 2.0
    half_h = heights_grid / 2.0
    x1 = center_x_grid - half_w
    y1 = center_y_grid - half_h
    x2 = center_x_grid + half_w
    y2 = center_y_grid + half_h

    target_shape = (num_rows, num_cols, len(ratios), len(widths))
    x1 = np.broadcast_to(x1, target_shape)
    y1 = np.broadcast_to(y1, target_shape)
    x2 = np.broadcast_to(x2, target_shape)
    y2 = np.broadcast_to(y2, target_shape)

    return np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)
