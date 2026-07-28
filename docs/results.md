# Results

Single-shot **person** detector (SSD-style, MobileNetV2 backbone) trained and
evaluated on a course-provided pedestrian dataset. All metrics are **Average
Precision (AP) at IoU ≥ 0.5** on the validation split, computed over whole-body
person boxes.

> The object class throughout this project is **person** (whole-body boxes);
> "pedestrian detection" is used as the overall task framing.

## Dataset

| Split | Images | Ground truth |
|-------|-------:|--------------|
| train | 6000 | yes (`*.gt_data.txt`) |
| val   | 1000 | yes |
| test  | 3000 | none (held out) |

The dataset is **not** redistributed with this repo — see
[`scripts/get_data.sh`](../scripts/get_data.sh) for the expected layout.
Ground-truth boxes are one object per line, `x1 y1 x2 y2` in pixel coordinates.

## Headline

**Best validation AP = 0.8039** (multi-scale model, best epoch 75/80).

The graded course submission was an earlier iteration (a6) that reached **≈ 0.71
AP** — the **best result in the course** at submission. The stages that followed
(a7–a8) pushed the same detector past 0.80 as a personal continuation of the
project; those gains are documented in the progression below.

## Progression

The detector was developed in stages. The largest gain came from the loss
function, negative sampling, input resolution, and training schedule (single
scale, 0.65 → 0.80); the final multi-scale architecture added a small further
improvement.

| Stage | Key configuration | Val AP (best) |
|-------|-------------------|--------------:|
| Single-scale, classification only | stride-32 head, no box regression | 0.60 |
| Single-scale + box regression (BBR) | + shared BBR head | 0.65 |
| Tuned single-scale | CIoU loss, OHEM 3:1 negatives, 512² input, AdamW + warmup → cosine, best-epoch checkpoint, 40 epochs | 0.80 |
| **Multi-scale (final)** | **+ P16/P32 FPN-lite neck, weight-shared heads across scales** | **0.8039** |

## Final model — AP over training

Multi-scale model, 80 epochs, seed-independent single run. Selected milestones
from the per-epoch validation AP:

| Epoch | Val AP | Note |
|------:|-------:|------|
| 1  | 0.003 | initialization |
| 2  | 0.521 | crosses 0.50 |
| 3  | 0.602 | crosses 0.60 |
| 6  | 0.713 | crosses 0.70 |
| 21 | 0.772 | |
| 50 | 0.799 | |
| 68 | 0.801 | first ≥ 0.80 |
| **75** | **0.804** | **best — used for test detections** |
| 80 | 0.795 | last epoch (below best) |

Because validation AP is noisy on the plateau, the exported test detections come
from the **best epoch (75)**, not the last — the training loop keeps a CPU copy
of the best-AP state and restores it before running test inference.

## Architecture summary

- **Backbone:** MobileNetV2 `.features`, split into `backbone_p16 =
  features[0:14]` (96 ch, stride 16, 32×32 grid) and `backbone_p32 =
  features[14:19]` (1280 ch, stride 32, 16×16 grid). `p32` runs on the `p16`
  output, so the backbone is traversed once end-to-end.
- **Neck:** FPN-lite top-down path fusing the two scales.
- **Heads:** one weight-shared classification head and one weight-shared
  bounding-box-regression head applied to both scales (RetinaNet-style),
  keeping parameter count low and forcing scale-consistent features.
- **Anchors:** aspect ratios `[1.5, 2.0, 2.5, 3.0, 3.5, 4.0]` (tall shapes,
  matching upright people); widths split by scale — fine map `[8, 16, 24, 32,
  48]`, coarse map `[64, 96, 128, 160, 224]`.
- **Regression loss:** CIoU (implemented from scratch), which optimizes overlap
  directly and adds center-distance + aspect-ratio penalties.
- **Negative sampling:** OHEM, keeping the hardest negatives at a 3:1
  negative-to-positive ratio per scale.
- **Inference:** both scales run, detections above score 0.05 are pooled per
  image, and a single cross-scale IoU-NMS pass (threshold 0.3) removes
  duplicate detections of the same person across scales.
- **Optimization:** AdamW (lr 1e-4, weight decay 1e-4), LinearLR warmup (3
  epochs) → CosineAnnealingLR, 512×512 input, batch size 4.

## Ablations (documented, no AP gain)

Honest negative results from development — recorded so they aren't re-tried:

- **Input resolution 640 vs 512:** no lift above the ~0.80 plateau; 512 kept
  (same result, faster).
- **80 vs 40 epochs (single scale):** extending training gave no AP gain; the
  final multi-scale run used 80 epochs but peaked at epoch 75.
- **DIoU-NMS vs plain IoU-NMS (inference):** neutral on this validation set;
  plain IoU-NMS kept for the final model. (The loss-side CIoU/DIoU is separate
  and retained.)

## Plots

Per-epoch validation AP for the final model is tabulated above and available in
full in the training log the run writes to `ssd/results.txt`.

A precision–recall curve is **not** bundled: the PR values come from the
`calculate_ap_pr` evaluation routine, which is the course-provided grading
script and is not redistributed here (see the **Evaluation** section of the
README). Supplying your own `calculate_ap_pr` — it returns
`(average_precision, precision, recall)` — regenerates both the AP number and
the PR curve.

## Demo — visualizing detections

No annotated images are bundled: the demo would have to overlay boxes on the
course test images, which are not redistributed (see
[`scripts/get_data.sh`](../scripts/get_data.sh)). Instead,
[`scripts/visualize_detections.py`](../scripts/visualize_detections.py)
regenerates the demo visuals locally from a detections file and your own copy of
the images:

```bash
# images from $MMP_DATA_ROOT/test, boxes with score >= 0.5, output ./demo/
python scripts/visualize_detections.py --dets test_detections_bbr.txt

# a few high-confidence examples, at most 5 boxes each
python scripts/visualize_detections.py \
    --dets test_detections_bbr.txt --score 0.7 --limit 6 --max-boxes 5
```

The detections file is the per-line `<id> <x1> <y1> <x2> <y2> <score>` format
that `ssd/train.py` exports for the test split. At score ≥ 0.5 the model returns
a median of one person box per image (max seven), so the rendered overlays are
clean rather than cluttered.

## Reproducibility notes

- The original best checkpoint (0.8039) was not retained, so this repo ships
  without pretrained weights; `ssd/train.py` reproduces the training run from
  scratch. A fixed seed (42) was added, but the original run had no seed, so an
  exact bit-for-bit 0.8039 is not guaranteed — expect the same ~0.80 plateau.
- Evaluation (per-epoch AP and the test detections) requires a local
  `ssd/evallib.py`; see the README **Evaluation** section for the expected
  interface.

## References

- Liu et al., *SSD: Single Shot MultiBox Detector*, ECCV 2016 (arXiv:1512.02325)
- Lin et al., *Feature Pyramid Networks for Object Detection*, CVPR 2017
- Lin et al., *Focal Loss for Dense Object Detection* (RetinaNet), ICCV 2017
  (arXiv:1708.02002)
- Sandler et al., *MobileNetV2*, CVPR 2018 (arXiv:1801.04381)
- Rezatofighi et al., *Generalized Intersection over Union*, CVPR 2019
  (arXiv:1902.09630)
- Zheng et al., *Distance-IoU Loss* (DIoU/CIoU, DIoU-NMS), AAAI 2020
  (arXiv:1911.08287)
- Shrivastava et al., *Online Hard Example Mining*, CVPR 2016 (arXiv:1604.03540)
- Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (AdamW), ICLR 2019
