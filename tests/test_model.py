import numpy as np
import torch

from ssd.anchors import get_anchor_grid
from ssd.model import MmpNetBBR
from ssd.train import batch_inference, step

IMAGE_SIZE = 128
RATIOS = [2.0, 3.0]
WIDTHS_P16 = [8.0, 16.0]
WIDTHS_P32 = [32.0, 64.0]


def make_grids():
    return [
        get_anchor_grid(IMAGE_SIZE // 16, IMAGE_SIZE // 16, 16, WIDTHS_P16, RATIOS),
        get_anchor_grid(IMAGE_SIZE // 32, IMAGE_SIZE // 32, 32, WIDTHS_P32, RATIOS),
    ]


def make_model():
    torch.manual_seed(0)
    return MmpNetBBR(len(WIDTHS_P16), len(RATIOS), pretrained=False)


def test_output_shapes_match_anchor_grids():
    model = make_model().eval()
    outputs = model(torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE))
    for (cls, bbr), grid in zip(outputs, make_grids()):
        assert cls.shape == (2, *grid.shape[:-1], 2)
        assert bbr.shape == (2, *grid.shape)


def test_training_step_and_inference_run():
    model = make_model()
    grids = make_grids()
    grids_t = [torch.from_numpy(g) for g in grids]
    images = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)

    labels, targets = [], []
    for g in grids:
        lbl = torch.zeros((2, *g.shape[:-1]), dtype=torch.long)
        lbl.view(-1)[:3] = 1
        tgt = torch.from_numpy(np.broadcast_to(g, (2, *g.shape)).copy())
        labels.append(lbl)
        targets.append(tgt * (lbl[..., None] == 1))

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss = step(model, optimizer, images, labels, targets, grids_t, bbr_lambda=1.0)
    assert np.isfinite(loss) and loss > 0

    detections = batch_inference(model, images, torch.device("cpu"), grids, use_bbr=True)
    assert len(detections) == 2
    for per_image in detections:
        scores = [s for _, s in per_image]
        assert scores == sorted(scores, reverse=True)
