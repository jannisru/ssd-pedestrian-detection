# Assignment 8: Trainings- und Auswertungs-Treiber für die Bounding Box Regression.
# Hier wird das Modell mit und ohne BBR trainiert und die Average Precision verglichen.
# Geteilte Bausteine (Anchor Grid, NMS, AP-Berechnung, Negative-Sampling-Maske) werden aus den
# vorherigen Assignments importiert; nur die BBR-spezifische Logik liegt neu in a8.

from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import DataLoader
from PIL import Image as PILImage

from .annotation import AnnotationRect
from .anchors import get_anchor_grid
#                       
#      
from .nms import non_maximum_suppression
from .evallib import calculate_ap_pr
from .model import MmpNetBBR
from .dataset import get_dataloader, MMP_Dataset
from .bbr import get_bbr_loss, apply_bbr
from .paths import TRAIN_DIR, VAL_DIR, TEST_DIR


BBR_LOSS_TYPE = "ciou"
BBR_IMAGE_SIZE = 512


def giou_loss(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
    inter_x1 = torch.max(pred_boxes[:, 0], gt_boxes[:, 0])
    inter_y1 = torch.max(pred_boxes[:, 1], gt_boxes[:, 1])
    inter_x2 = torch.min(pred_boxes[:, 2], gt_boxes[:, 2])
    inter_y2 = torch.min(pred_boxes[:, 3], gt_boxes[:, 3])
    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    area_p = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
    area_g = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
    union = area_p + area_g - inter
    iou = inter / union.clamp(min=1e-7)
    enc_x1 = torch.min(pred_boxes[:, 0], gt_boxes[:, 0])
    enc_y1 = torch.min(pred_boxes[:, 1], gt_boxes[:, 1])
    enc_x2 = torch.max(pred_boxes[:, 2], gt_boxes[:, 2])
    enc_y2 = torch.max(pred_boxes[:, 3], gt_boxes[:, 3])
    enc_w = enc_x2 - enc_x1
    enc_h = enc_y2 - enc_y1
    enc = enc_w * enc_h
    if BBR_LOSS_TYPE in ("diou", "ciou"):
        p_cx = (pred_boxes[:, 0] + pred_boxes[:, 2]) * 0.5
        p_cy = (pred_boxes[:, 1] + pred_boxes[:, 3]) * 0.5
        g_cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) * 0.5
        g_cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) * 0.5
        rho2 = (p_cx - g_cx) ** 2 + (p_cy - g_cy) ** 2
        c2 = (enc_w ** 2 + enc_h ** 2).clamp(min=1e-7)
        diou = iou - rho2 / c2
        if BBR_LOSS_TYPE == "diou":
            return (1.0 - diou).mean()
        pw = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(min=1e-7)
        ph = (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp(min=1e-7)
        gw = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp(min=1e-7)
        gh = (gt_boxes[:, 3] - gt_boxes[:, 1]).clamp(min=1e-7)
        v = (4.0 / (torch.pi ** 2)) * (torch.atan(gw / gh) - torch.atan(pw / ph)) ** 2
        with torch.no_grad():
            alpha = v / (1.0 - iou + v).clamp(min=1e-7)
        ciou = diou - alpha * v
        return (1.0 - ciou).mean()
    giou = iou - (enc - union) / enc.clamp(min=1e-7)
    return (1.0 - giou).mean()


def step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    img_batch: torch.Tensor,
    lbl_batch: torch.Tensor,
    bbr_batch: torch.Tensor,
    anchor_grid_t: torch.Tensor,
    bbr_lambda: float,
) -> float:
    """Ein Trainingsschritt für das Multi-Scale-Modell. Das Modell liefert pro Detektionsskala ein
    Tupel (Klassifikation, BBR-Adjustments); Klassifikations- und BBR-Loss werden je Skala gebildet
    und aufsummiert. Der BBR-Loss läuft nur über die positiven Anker der jeweiligen Skala.

    @param lbl_batch: Liste der Label-Grids (ein Batch-Tensor pro Skala), Reihenfolge wie anchor_grid_t
    @param bbr_batch: Liste der BBR-Zielgitter (ein Batch-Tensor pro Skala)
    @param anchor_grid_t: Liste der Anchor-Grids als Tensor (H, W, R, Wd, 4) je Skala auf dem Device
    @param bbr_lambda: Gewichtung des BBR-Loss relativ zum Klassifikations-Loss
    @return: Der (skalare) Gesamt-Loss des Batches als float
    """
    model.train()
    optimizer.zero_grad()

    outputs = model(img_batch)
    B = img_batch.shape[0]
    loss = torch.zeros((), device=img_batch.device)

    for (cls_pred, bbr_pred), lbl, bbr_gt, anchors_t in zip(outputs, lbl_batch, bbr_batch, anchor_grid_t):
        cls_logits = cls_pred.permute(0, 5, 1, 2, 3, 4)
        ce = F.cross_entropy(cls_logits, lbl, reduction="none")
        pos = (lbl == 1)
        neg = (lbl == 0)
        n_pos = int(pos.sum().item())
        n_neg = int(neg.sum().item())
        n_neg_keep = min(n_neg, max(1, int(n_pos * 3.0)))
        mask = torch.zeros_like(ce)
        mask[pos] = 1.0
        if n_neg_keep > 0:
            neg_loss = torch.where(neg, ce, torch.full_like(ce, -1.0))
            topk_idx = torch.topk(neg_loss.reshape(-1), n_neg_keep).indices
            mask.reshape(-1)[topk_idx] = 1.0
        cls_loss = (ce * mask).sum() / mask.sum().clamp_min(1.0)

        scale_loss = cls_loss

        if bbr_pred is not None and pos.sum() > 0:
            anchors_b = anchors_t.unsqueeze(0).expand(B, *anchors_t.shape)
            anchor_pos = anchors_b[pos]
            adj_pos = bbr_pred[pos]
            gt_pos = bbr_gt[pos]
            if BBR_LOSS_TYPE == "smooth_l1":
                bbr_loss = get_bbr_loss(anchor_pos, adj_pos, gt_pos)
            else:
                aw = anchor_pos[:, 2] - anchor_pos[:, 0]
                ah = anchor_pos[:, 3] - anchor_pos[:, 1]
                acx = anchor_pos[:, 0] + 0.5 * aw
                acy = anchor_pos[:, 1] + 0.5 * ah
                pcx = acx + adj_pos[:, 0] * aw
                pcy = acy + adj_pos[:, 1] * ah
                pw = aw * torch.exp(adj_pos[:, 2])
                ph = ah * torch.exp(adj_pos[:, 3])
                pred_boxes = torch.stack(
                    [pcx - 0.5 * pw, pcy - 0.5 * ph, pcx + 0.5 * pw, pcy + 0.5 * ph],
                    dim=1,
                )
                bbr_loss = giou_loss(pred_boxes / BBR_IMAGE_SIZE, gt_pos / BBR_IMAGE_SIZE)
            scale_loss = cls_loss + bbr_lambda * bbr_loss

        loss = loss + scale_loss

    loss.backward()
    optimizer.step()

    return loss.item()


def batch_inference(
    model: nn.Module,
    images: torch.Tensor,
    device: torch.device,
    anchor_grid: np.ndarray,
    use_bbr: bool,
) -> List[List[Tuple[AnnotationRect, float]]]:
    model.eval()

    with torch.no_grad():
        images = images.to(device)
        outputs = model(images)

    batch_size = images.shape[0]
    score_threshold = 0.05
    topk_pre_nms = 1000

    per_image_boxes = [[] for _ in range(batch_size)]

    for (cls_out, bbr_out), grid in zip(outputs, anchor_grid):
        flat_anchors = grid.reshape(-1, 4)
        scores_all = torch.softmax(cls_out.reshape(batch_size, -1, 2), dim=-1)[:, :, 1]

        for i in range(batch_size):
            scores_i = scores_all[i]
            keep = (scores_i > score_threshold).nonzero(as_tuple=True)[0]
            if keep.numel() == 0:
                continue
            sel_scores = scores_i[keep]
            if keep.numel() > topk_pre_nms:
                sel_scores, top_idx = torch.topk(sel_scores, topk_pre_nms)
                keep = keep[top_idx]
            keep_np = keep.cpu().numpy()
            sel_scores_np = sel_scores.cpu().numpy()

            if use_bbr and bbr_out is not None:
                adj = bbr_out[i].reshape(-1, 4)[keep].cpu()
                boxes_scores = [
                    (apply_bbr(flat_anchors[j], adj[k]), float(sel_scores_np[k]))
                    for k, j in enumerate(keep_np)
                ]
            else:
                boxes_scores = [
                    (
                        AnnotationRect(
                            int(flat_anchors[j][0]), int(flat_anchors[j][1]),
                            int(flat_anchors[j][2]), int(flat_anchors[j][3]),
                        ),
                        float(sel_scores_np[k]),
                    )
                    for k, j in enumerate(keep_np)
                ]

            per_image_boxes[i].extend(boxes_scores)

    return [non_maximum_suppression(boxes, threshold=0.3) for boxes in per_image_boxes]


def evaluate(
    model: nn.Module,
    device: torch.device,
    anchor_grid: np.ndarray,
    val_loader: DataLoader,
    use_bbr: bool,
) -> float:
    dataset = val_loader.dataset
    assert isinstance(dataset, MMP_Dataset)

    gt_boxes = {}
    for filename, annotations in zip(dataset.image_file_names, dataset.annotations):
        image_id = int(os.path.splitext(filename)[0])
        img_path = os.path.join(dataset.path_to_data, filename)
        w, h = PILImage.open(img_path).size
        scale = dataset.image_size / max(w, h)
        gt_boxes[image_id] = [
            AnnotationRect(r.x1 * scale, r.y1 * scale, r.x2 * scale, r.y2 * scale)
            for r in annotations
        ]

    det_boxes_scores = {}
    for img_batch, _, _, image_ids in val_loader: 
        batch_results = batch_inference(model, img_batch, device, anchor_grid, use_bbr)
        for image_id, detections in zip(image_ids.tolist(), batch_results):
            det_boxes_scores[image_id] = detections

    ap, _, _ = calculate_ap_pr(det_boxes_scores, gt_boxes)
    return float(ap)


def evaluate_test(
    model: nn.Module,
    device: torch.device,
    anchor_grid: np.ndarray,
    image_size: int,
    use_bbr: bool,
    output_path: str,
) -> None:
    test_loader = get_dataloader(
        path_to_data=str(TEST_DIR),
        image_size=image_size,
        batch_size=8,
        num_workers=4,
        anchor_grids=anchor_grid,
        is_test=True,
    )
    dataset = test_loader.dataset
    assert isinstance(dataset, MMP_Dataset)

    img_sizes: dict[int, tuple[int, int]] = {}
    for filename in dataset.image_file_names:
        image_id = int(os.path.splitext(filename)[0])
        w, h = PILImage.open(os.path.join(dataset.path_to_data, filename)).size
        img_sizes[image_id] = (w, h)

    lines = []
    for img_batch, _, _, image_ids in test_loader:
        batch_results = batch_inference(model, img_batch, device, anchor_grid, use_bbr)
        for image_id, detections in zip(image_ids.tolist(), batch_results):
            w, h = img_sizes[image_id]
            scale = dataset.image_size / max(w, h)
            for box, score in detections:
                x1, y1 = box.x1 / scale, box.y1 / scale
                x2, y2 = box.x2 / scale, box.y2 / scale
                lines.append(f"{image_id:08d} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} {score:.6f}\n")

    with open(output_path, "w") as f:
        f.writelines(lines)
    print(f"Test detections written to {output_path}")


def main():
    IMAGE_SIZE    = 512
    SCALE_FACTOR  = 32
    BATCH_SIZE    = 4
    EPOCHS        = 80          # reproduces the 0.8039 run (best @ epoch 75/80)
    WARMUP_EPOCHS = 3
    BBR_LAMBDA    = 1.0
    AUGMENTATION  = "both"
    SEED          = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    # data paths come from ssd.paths (TRAIN_DIR / VAL_DIR / TEST_DIR)
    BASE_DIR     = Path(__file__).resolve().parent  # change path for gpu                

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"device: {device}", flush=True)

    aspect_ratios = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    anchor_widths_p16 = [8.0, 16.0, 24.0, 32.0, 48.0]
    anchor_widths_p32 = [64.0, 96.0, 128.0, 160.0, 224.0]
    assert len(anchor_widths_p16) == len(anchor_widths_p32)

    anchor_grid_p16 = get_anchor_grid(
        num_rows=IMAGE_SIZE // 16,
        num_cols=IMAGE_SIZE // 16,
        scale_factor=16,
        anchor_widths=anchor_widths_p16,
        aspect_ratios=aspect_ratios,
    )
    anchor_grid_p32 = get_anchor_grid(
        num_rows=IMAGE_SIZE // 32,
        num_cols=IMAGE_SIZE // 32,
        scale_factor=32,
        anchor_widths=anchor_widths_p32,
        aspect_ratios=aspect_ratios,
    )

    anchor_grids = [anchor_grid_p16, anchor_grid_p32]
    anchor_grids_t = [torch.from_numpy(g).float().to(device) for g in anchor_grids]

    val_loader = get_dataloader(
        path_to_data=str(VAL_DIR),
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=4,
        anchor_grids=anchor_grids,
        is_test=False,
        augmentation="none",
    )

    train_loader = get_dataloader(
        path_to_data=str(TRAIN_DIR),
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=4,
        anchor_grids=anchor_grids,
        is_test=False,
        augmentation=AUGMENTATION,
    )


    configs = ["bbr"]
    ap_scores = {}
    result_lines = []

    for config in configs:
        use_bbr = (config == "bbr")
        model = MmpNetBBR(len(anchor_widths_p16), len(aspect_ratios)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=WARMUP_EPOCHS,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, EPOCHS - WARMUP_EPOCHS),
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[WARMUP_EPOCHS],
        )
        ap_scores[config] = []
        best_ap = -1.0
        best_epoch = 0
        best_state = None

        for epoch in range(EPOCHS):
            epoch_loss = 0.0
            num_batches = len(train_loader)
            for batch_idx, (img_batch, lbl_batch, bbr_batch, _) in enumerate(train_loader):
                img_batch = img_batch.to(device)
                lbl_batch = [l.to(device) for l in lbl_batch]
                bbr_batch = [b.to(device) for b in bbr_batch]
                epoch_loss += step(
                    model, optimizer, img_batch, lbl_batch, bbr_batch,
                    anchor_grids_t, BBR_LAMBDA,
                )
                if batch_idx % 200 == 0:
                    print(f"  [{config}] epoch {epoch+1}/{EPOCHS}  train batch {batch_idx}/{num_batches}", flush=True)
            avg_loss = epoch_loss / len(train_loader)
            print(f"  [{config}] epoch {epoch+1}/{EPOCHS}  running validation...", flush=True)
            ap = evaluate(model, device, anchor_grids, val_loader, use_bbr)
            ap_scores[config].append(ap)
            if ap > best_ap:
                best_ap = ap
                best_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                # persist the best checkpoint immediately so this long,
                # unattended run never loses the best epoch on a crash
                torch.save(
                    {
                        "state_dict": best_state,
                        "ap": best_ap,
                        "epoch": best_epoch,
                        "config": {
                            "image_size": IMAGE_SIZE,
                            "aspect_ratios": aspect_ratios,
                            "anchor_widths_p16": anchor_widths_p16,
                            "anchor_widths_p32": anchor_widths_p32,
                            "seed": SEED,
                        },
                    },
                    BASE_DIR / "ssd_multiscale.pth",
                )
            scheduler.step()
            line = f"[{config}] epoch {epoch+1}/{EPOCHS}  loss={avg_loss:.4f}  AP={ap:.4f}"
            print(line)
            result_lines.append(line + "\n")
            with open(BASE_DIR / "results.txt", "w") as f:
                f.writelines(result_lines)

        if best_state is not None:
            model.load_state_dict(best_state)
        best_line = f"[{config}] best AP={best_ap:.4f} at epoch {best_epoch}/{EPOCHS} (used for test detections)"
        print(best_line)
        result_lines.append(best_line + "\n")

        evaluate_test(
            model, device, anchor_grids, IMAGE_SIZE, use_bbr,
            output_path=str(BASE_DIR / f"test_detections_{config}.txt"),
        )
        result_lines.append("\n")


    with open(BASE_DIR / "results.txt", "w") as f:
        f.writelines(result_lines)
    print(f"Results saved to {BASE_DIR / 'results.txt'}")


    fig, ax = plt.subplots()
    for config in configs:
        ax.plot(range(1, EPOCHS + 1), ap_scores[config], label=config)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Average Precision")
    ax.set_title("AP over Training — with vs. without BBR")
    ax.legend()
    fig.savefig(str(BASE_DIR / "ap_over_training.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"AP plot saved to {BASE_DIR / 'ap_over_training.png'}")


if __name__ == "__main__":
    main()
