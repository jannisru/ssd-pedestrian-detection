# SSD Pedestrian Detection

This project is the result of the multimedia project at the Universität Augsburg in the Sommersemester 2026. I finished this class with the best-in-class results and with an overall grade of 1.3 out of 5, where 1 is best. 

A single-shot **person** detector (SSD-style, MobileNetV2 backbone) built from
scratch in PyTorch — anchors, label assignment, CIoU regression, hard-negative
mining, and cross-scale NMS all implemented by hand rather than pulled from a
detection framework.

**Best validation AP = 0.8039** (Average Precision at IoU ≥ 0.5, multi-scale
model, best epoch 75/80). An earlier iteration of this detector was the **graded
course submission and scored ≈ 0.71 AP on the held-out test set — the best
result in the course** at the time; the stages after it pushed the same design
past 0.80 as a personal continuation.

> Terminology: the object class throughout is **person** (whole-body boxes);
> *"pedestrian detection"* is the overall task framing.

## Highlights

- **Two-scale SSD head** on a MobileNetV2 backbone (stride-16 32×32 + stride-32
  16×16 maps) joined by an FPN-lite top-down neck, with **one weight-shared
  classification head and one weight-shared box-regression head** across both
  scales (RetinaNet-style).
- **CIoU regression loss** implemented from scratch; **OHEM** hard-negative
  mining at a 3:1 negative-to-positive ratio.
- **Cross-scale IoU-NMS** pools detections from both scales and removes the same
  person detected twice.
- **Best-epoch checkpointing** — test detections come from the best validation
  epoch, not the last.

See [`docs/results.md`](docs/results.md) for the full metric breakdown,
progression table, and ablations, and [`docs/journey.md`](docs/journey.md) for
how the detector was built up across eight assignments (A1 → A8).

## Repository layout

```
ssd/                 the package (all original work)
  annotation.py      AnnotationRect box abstraction + ground-truth parsing
  anchors.py         anchor-grid generation
  label_grid.py      IoU-based anchor-to-ground-truth label assignment
  dataset.py         dataset + dataloader (with augmentation)
  model.py           MmpNetBBR — backbone, FPN-lite neck, shared heads
  bbr.py             bounding-box-regression encode/decode + CIoU loss
  nms.py             cross-scale non-maximum suppression
  train.py           training / validation / test-inference entry point
  paths.py           data-root resolution (MMP_DATA_ROOT)
docs/                results.md, journey.md
scripts/             get_data.sh (dataset layout check), visualize_detections.py
```

`ssd/evallib.py` (the AP/PR evaluation routine) is **course-provided and not
redistributed here** — see [Evaluation](#evaluation) for the interface you need
to supply.

## Installation

```bash
pip install -r requirements.txt
```

Requires PyTorch ≥ 2.2 / torchvision ≥ 0.17 (developed and verified against
those); CUDA, Apple MPS, and CPU are all selected automatically at runtime.

## Data

The dataset is **course-provided and not redistributed** with this repository —
its licensing and redistribution terms are not established. You supply your own
images in the expected layout:

```
$MMP_DATA_ROOT/
├── train/   <id>.jpg  +  <id>.gt_data.txt
├── val/     <id>.jpg  +  <id>.gt_data.txt
└── test/    <id>.jpg               (images only — no ground truth)
```

Ground truth is one object per line, `x1 y1 x2 y2` in pixel coordinates.
`MMP_DATA_ROOT` defaults to `./data`; override it with an environment variable.
Validate your layout with:

```bash
bash scripts/get_data.sh
# or: MMP_DATA_ROOT=/path/to/data bash scripts/get_data.sh
```

## Evaluation

AP and the precision–recall curve are computed by `calculate_ap_pr`, which lives
in `ssd/evallib.py`. That file is the **course grading script and is not included
here**, so you must **supply your own** with this interface:

```python
def calculate_ap_pr(det_boxes_scores, gt_boxes):
    """Return (average_precision, precision, recall) at IoU >= 0.5."""
    ...
```

`ssd/train.py` calls it as `ap, _, _ = calculate_ap_pr(det_boxes_scores, gt_boxes)`
for per-epoch validation AP and for the final test detections. Any correct
AP@0.5 implementation returning that 3-tuple will drop in.

## Training / reproducing

```bash
python -m ssd.train
```

This trains the multi-scale model (512² input, batch size 4, AdamW with LinearLR
warmup → cosine annealing, 80 epochs, seed 42), runs per-epoch validation AP,
restores the best-epoch weights, and exports test detections. Configuration lives
as constants at the top of `main()` in `ssd/train.py`.

> **No pretrained weights ship with this repo.** The original best checkpoint
> (0.8039) was not retained, so the model is reproduced from scratch. A fixed
> seed was added after the fact, so expect the same **~0.80 plateau** rather than
> a bit-for-bit 0.8039.

## Visualizing detections

No annotated images are bundled (that would redistribute the course test
images). Regenerate the demo visuals locally from a detections file and your own
copy of the images:

```bash
# images from $MMP_DATA_ROOT/test, boxes with score >= 0.5, output ./demo/
python scripts/visualize_detections.py --dets test_detections_bbr.txt

# a few high-confidence examples, at most 5 boxes each
python scripts/visualize_detections.py \
    --dets test_detections_bbr.txt --score 0.7 --limit 6 --max-boxes 5
```

The detections file is the per-line `<id> <x1> <y1> <x2> <y2> <score>` format
`ssd/train.py` exports for the test split.

## License

[MIT](LICENSE). Note that `ssd/evallib.py` and the dataset are course-provided
and are **not** covered by this license or included in the repository.
