# SSD Pedestrian Detection

[![CI](https://github.com/jannisru/ssd-pedestrian-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/jannisru/ssd-pedestrian-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A single-shot **person** detector (SSD-style, MobileNetV2 backbone) built from
scratch in PyTorch. Anchors, label assignment, CIoU regression, hard-negative
mining, cross-scale NMS and the AP evaluation are all implemented by hand rather
than pulled from a detection framework.

| | |
|---|---|
| **Best validation AP** | **0.8039** (AP@IoU 0.5, epoch 75/80) |
| **Course result** | ≈ 0.71 test AP for the graded submission, **best in the course** |
| **Grade** | 1.3 (German scale, 1.0 = best) |
| **Context** | Multimedia project, Universität Augsburg, summer semester 2026 |

The graded submission was an earlier iteration of this detector. Pushing the
same design past 0.80 was a personal continuation after the course.

> Terminology: the object class throughout is **person** (whole-body boxes);
> *"pedestrian detection"* is the overall task framing.

## Architecture

```mermaid
flowchart LR
    I["Image<br/>512×512"] --> B16["MobileNetV2<br/>features[0:14]<br/>stride 16 · 96 ch"]
    B16 --> B32["MobileNetV2<br/>features[14:19]<br/>stride 32 · 1280 ch"]
    B32 --> L32["1×1 lateral<br/>→ 256 ch"]
    B16 --> L16["1×1 lateral<br/>→ 256 ch"]
    L32 -- "2× upsample" --> ADD(("+"))
    L16 --> ADD
    ADD --> P16["P16 · 32×32"]
    L32 --> P32["P32 · 16×16"]
    P16 --> H["Shared heads<br/>cls (2) + box (4)<br/>per anchor"]
    P32 --> H
    H --> N["Score filter<br/>+ cross-scale NMS"]
    N --> O["Person boxes"]
```

## Highlights

- **Two-scale SSD head** on a MobileNetV2 backbone (stride-16 32×32 + stride-32
  16×16 maps) joined by an FPN-lite top-down neck, with **one weight-shared
  classification head and one weight-shared box-regression head** across both
  scales (RetinaNet-style).
- **Anchors designed for people**: tall aspect ratios 1.5–4.0; small widths on
  the fine map, large ones on the coarse map.
- **CIoU regression loss** implemented from scratch; **OHEM** hard-negative
  mining at a 3:1 negative-to-positive ratio.
- **Cross-scale IoU-NMS** pools detections from both scales and removes the same
  person detected twice.
- **Best-epoch checkpointing**: test detections come from the best validation
  epoch, not the last.
- **Honest experiment log**: ablations that did *not* help are documented too.

See [`docs/results.md`](docs/results.md) for the full metric breakdown,
progression table, and ablations, and [`docs/journey.md`](docs/journey.md) for
how the detector was built up across eight assignments (A1 → A8).

## Progression

| Stage | Key change | Val AP |
|-------|------------|-------:|
| Single-scale, classification only | stride-32 head | 0.60 |
| + box regression | shared BBR head | 0.65 |
| Tuned single-scale | CIoU, OHEM, 512² input, AdamW + warmup → cosine | 0.80 |
| **Multi-scale (final)** | **P16/P32 FPN-lite neck, shared heads** | **0.8039** |

Most of the gain came from loss, sampling, resolution and schedule; the
multi-scale architecture added a small final step.

## Repository layout

```
ssd/                 the package
  annotation.py      AnnotationRect box abstraction + ground-truth parsing
  anchors.py         anchor-grid generation
  label_grid.py      IoU and anchor-to-ground-truth label assignment
  dataset.py         dataset + dataloader (with augmentation)
  model.py           MmpNetBBR: backbone, FPN-lite neck, shared heads
  bbr.py             box encoding/decoding relative to anchors
  nms.py             greedy non-maximum suppression
  metrics.py         Average Precision + precision-recall curve
  train.py           training / validation / test-inference entry point
  paths.py           data-root resolution (MMP_DATA_ROOT)
tests/               unit tests (run without the dataset, CPU only)
docs/                results.md, journey.md
scripts/             get_data.sh (dataset layout check), visualize_detections.py
```

## Quickstart

```bash
pip install -r requirements-dev.txt
pytest                      # 12 tests, no dataset or GPU needed
```

Requires Python ≥ 3.10 and PyTorch ≥ 2.2 / torchvision ≥ 0.17. CUDA, Apple MPS
and CPU are selected automatically at runtime.

## Data

The dataset is **course-provided and not redistributed** with this repository,
because its licensing and redistribution terms are not established. You supply
your own images in the expected layout:

```
$MMP_DATA_ROOT/
├── train/   <id>.jpg  +  <id>.gt_data.txt
├── val/     <id>.jpg  +  <id>.gt_data.txt
└── test/    <id>.jpg               (images only, no ground truth)
```

Ground truth is one object per line, `x1 y1 x2 y2` in pixel coordinates.
`MMP_DATA_ROOT` defaults to `./data`; override it with an environment variable.
Validate your layout with:

```bash
bash scripts/get_data.sh
# or: MMP_DATA_ROOT=/path/to/data bash scripts/get_data.sh
```

## Training / reproducing

```bash
python -m ssd.train
```

This trains the multi-scale model (512² input, batch size 4, AdamW with LinearLR
warmup → cosine annealing, 80 epochs, seed 42), computes validation AP after
every epoch, restores the best-epoch weights, and exports test detections.
Configuration lives as constants at the top of `main()` in `ssd/train.py`.

> **No pretrained weights ship with this repo.** The original best checkpoint
> (0.8039) was not retained, so the model is reproduced from scratch. A fixed
> seed was added after the fact, so expect the same **~0.80 plateau** rather than
> a bit-for-bit 0.8039.

## Evaluation

`ssd/metrics.py` computes AP at IoU ≥ 0.5 with Pascal-VOC matching: detections
are ranked by score, each is matched to its most-overlapping ground-truth box,
and duplicates count as false positives. The reported numbers integrate the raw
precision-recall curve with the trapezoidal rule, the protocol of the course
grader. `calculate_ap_pr(..., interpolation="voc")` gives the standard
all-point interpolated VOC AP instead, which is usually slightly higher.

## Visualizing detections

No annotated images are bundled, since that would redistribute the course test
images. Render them locally from a detections file and your own copy of the
images:

```bash
# images from $MMP_DATA_ROOT/test, boxes with score >= 0.5, output ./demo/
python scripts/visualize_detections.py --dets ssd/test_detections_bbr.txt

# a few high-confidence examples, at most 5 boxes each
python scripts/visualize_detections.py \
    --dets ssd/test_detections_bbr.txt --score 0.7 --limit 6 --max-boxes 5
```

The detections file is the per-line `<id> <x1> <y1> <x2> <y2> <score>` format
`ssd/train.py` exports for the test split.

## License

[MIT](LICENSE). The dataset is course-provided and is **not** covered by this
license or included in the repository.
