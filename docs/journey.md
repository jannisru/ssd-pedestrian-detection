# The journey — A1 → A8

This **person** detector was not built in one shot. It grew over eight
assignments of the course (MMP), each adding one capability on top of the last:
from loading a pretrained classifier, to a binary person classifier, to anchors
and a detection head, to a full single-shot detector, and finally to a tuned
multi-scale SSD reaching **0.8039** validation AP.

This page condenses that path so the design decisions read in the order they
were actually made. It is the "how we got here" companion to
[`results.md`](results.md), which reports the final numbers.

> **On the metrics.** Unless stated otherwise, an AP here is **Average Precision
> at IoU ≥ 0.5 on the validation split**. Two exceptions are called out inline:
> (1) A1–A2 use classification *accuracy*, not AP — there is no detection task
> yet. (2) The **a6 "best in course" figure (≈ 0.71) is a test-set score** from
> the course grading website, which is **not** directly comparable to the
> validation APs reported for the other stages. Early-stage validation APs
> (a6–a7) also come from a smaller/earlier configuration than the a8 numbers, so
> the progression is a story of *added capability*, not a single controlled
> metric curve.

---

## A1 — Foundations: tensors and a pretrained classifier

Loaded a pretrained **ResNet-18** and ran ImageNet inference over a batch of
images (building the input batch, normalizing, mapping logits to class names).
No training — the goal was the mechanics: tensors, batching, pretrained
backbones, and reading model output.

**Added:** the PyTorch/torchvision workflow the rest of the project stands on.

## A2 — Training a classifier from scratch

Trained an image classifier end-to-end and tracked per-epoch accuracy, reaching
**0.9276** final accuracy over 10 epochs.

**Added:** the training loop — optimizer, epochs, per-epoch validation — and the
plotting/interpretation habit that later docs rely on.

## A3 — The person dataset and a binary task

First contact with the course person dataset. The task was binary:
**one person vs. more than one person** in an image. Best final accuracy was
**0.812** (learning rate 3e-4), with a written justification for *why* accuracy
is a fair metric here — the validation split is almost balanced (524 single vs.
476 multi), so accuracy isn't hiding a majority-class shortcut.

**Added:** `annotation.py` (the `AnnotationRect` box abstraction) and the
dataset loader that parse the `*.gt_data.txt` ground truth still used today.

## A4 — Anchors: the detection scaffolding

No training this round — pure infrastructure for single-shot detection. Built
the **anchor grid** (a dense set of boxes tiled over the feature map) and the
**label grid** that assigns each anchor to a ground-truth box by IoU. This is
the machinery that turns "detection" into a per-anchor classification +
regression problem.

**Added:** `anchors.py` / `label_grid.py` (anchor generation and IoU-based label
assignment) and the detection-style dataset.

## A5 — The detection network and negative sampling

Introduced **`MmpNet`** — the MobileNetV2-backed detection network (`model.py`) —
and trained it with **random negative mining** at a 3:1 negative-to-positive
ratio. The key lesson was recorded honestly: raw detection loss collapses almost
immediately because the overwhelming majority of anchors are background, so the
model "wins" by predicting background everywhere. Sampling negatives makes the
loss *higher but informative* (0.0219 after 15 epochs of negative mining).

**Added:** the detection head and the negative-sampling idea later upgraded to
OHEM in a8.

## A6 — A full single-shot detector: NMS + AP

The first end-to-end detector. Added **non-maximum suppression** (`nms.py`) to
collapse overlapping detections and the **AP / PR-curve evaluation** used from
here on. The mid-assignment PR analysis (exercise 6.3) sat around **0.56
validation AP** — confident on its top detections but capping near 70% recall,
i.e. roughly 30% of ground-truth people were never found at any threshold.

Iterating within the assignment, the **graded a6 submission reached ≈ 0.71 AP on
the course test website — the best result in the course** at that point. (That
0.71 is a *test* score; the 0.56 above is the earlier *validation* PR-curve
figure — different splits, not a regression.)

**Added:** NMS, the AP evaluation pipeline, and — crucially — the first
*measured* detector to benchmark everything after it against.

## A7 — Data augmentation: finding the big lever

A controlled study of augmentation, all else held equal:

| Augmentation | Best val AP |
|--------------|------------:|
| none (baseline) | 0.604 |
| color only | 0.627 |
| geometric only | 0.659 |
| both | 0.664 |

**Geometric augmentation (flips, small rotations) was the big lever** — about
+0.055 AP over the baseline — because it directly attacks the position and
orientation variance that AP rewards; color jitter helped less (+0.023) since it
doesn't change object geometry. The `none` run was a textbook overfit: train
loss floored at 0.0003 while validation AP peaked at epoch 7 and then declined.
Augmentation raised the loss "floor" and kept the validation curve high and
flat — regularization visibly working.

**Added:** augmentation in the data pipeline and the empirical evidence for
keeping geometric transforms.

## A8 — The push past 0.80

The final assignment, and the largest jump. It ran in three model iterations.

### 8.1 — Bounding-box regression baseline

Added a dedicated **bounding-box-regression head** (`bbr.py`) so the detector
refines anchor boxes toward the ground truth instead of only classifying them.
This established the regression baseline the next two iterations tuned.

### 8.2 — Tuning a single-scale detector to 0.80

The iteration where most of the AP came from — a coordinated set of changes to a
single-scale (stride-32) detector, taken from ~0.64 to **0.8004** validation AP:

- **CIoU regression loss** (from scratch), replacing Smooth-L1 — optimizes
  overlap directly and adds center-distance + aspect-ratio penalties that suit
  upright people.
- **512² input** (16×16 grid) and an **anchor redesign**: wide aspect ratios
  (< 1) dropped in favor of tall ratios `[1.5 … 4.0]` that actually match
  standing people, cutting background clutter.
- **OHEM** hard-negative mining replacing random sampling (same 3:1 ratio, but
  the *hardest* negatives).
- **AdamW + LinearLR warmup → cosine annealing**, 40 epochs, with **best-epoch
  checkpointing** so test detections come from the best validation epoch, not
  the last.

### 8.3 — Multi-scale, the final model (0.8039)

Added a **second detection scale**. MobileNetV2 `.features` is split into a
stride-16 map (`features[0:14]`, 32×32 — fine, for smaller people) and a
stride-32 map (`features[14:19]`, 16×16 — coarse, for large people), joined by an
**FPN-lite top-down neck**. **One** classification head and **one** BBR head are
weight-shared across both scales (RetinaNet-style), keeping parameters low and
forcing scale-consistent features. Small anchor widths go on the fine map, large
ones on the coarse map. A single **cross-scale IoU-NMS** pass removes the same
person detected on both scales.

Final result: **0.8039 validation AP at epoch 75/80**, the number the portfolio
headlines. Multi-scale added only ~+0.0035 over the tuned single-scale model —
honest to say the 8.2 tuning, not the multi-scale architecture, did the heavy
lifting.

**Ablations that did *not* help** (recorded so they aren't re-tried): 640² input
over 512² (no lift above the ~0.80 plateau), 80 epochs over 40 (no gain), and
DIoU-NMS over plain IoU-NMS at inference (neutral on this validation set).

---

## The through-line

Read end to end, the project is a steady narrowing: a generic classifier (A1–A2)
→ the person dataset and a real metric (A3, A6) → the SSD scaffolding of anchors
and negative sampling (A4–A5) → an honest search for what actually moves AP
(A7's augmentation study, A8.2's loss/anchor/schedule tuning) → a final
architectural refinement (A8.3's multi-scale). The graded course peak was a6
(≈ 0.71, best in course); pushing the same detector past 0.80 was a personal
continuation of the project after the course.
