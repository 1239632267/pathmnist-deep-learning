"""C5: Grad-CAM examples + predefined-region occlusion sensitivity for the CNN."""
from __future__ import annotations

import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from . import data as d
from .common import (
    CKPT_DIR,
    CLASS_NAMES_ZH,
    FIG_DIR,
    LOG_DIR,
    PRED_DIR,
    TAB_DIR,
    get_device,
    load_json,
    save_json,
    seed_everything,
    setup_matplotlib,
)
from .factory import build_model
from .visualize import compute_cam, denorm_for_display, preprocess_image


def load_cnn(cfg, device):
    model = build_model(cfg, n_classes=9).to(device)
    ckpt = torch.load(os.path.join(CKPT_DIR, cfg["checkpoint"]), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def region_masks():
    m_center = torch.zeros(1, 1, 28, 28)
    m_center[:, :, 10:18, 10:18] = 1.0
    m_border = torch.zeros(1, 1, 28, 28)
    m_border[:, :, :4, :] = 1.0
    m_border[:, :, 24:, :] = 1.0
    m_border[:, :, :, :4] = 1.0
    m_border[:, :, :, 24:] = 1.0
    # Equal-area controls: four 4x4 corners total 64 pixels, matching
    # center_8x8; four 8x8 corners total 256 pixels.  The 4px frame covers
    # 384 pixels, so comparing it directly with center_8x8 confounds
    # location with occluded area.
    m_corners4 = torch.zeros(1, 1, 28, 28)
    m_corners8 = torch.zeros(1, 1, 28, 28)
    for r, c in ((0, 0), (0, 24), (24, 0), (24, 24)):
        m_corners4[:, :, r:r + 4, c:c + 4] = 1.0
    for r, c in ((0, 0), (0, 20), (20, 0), (20, 20)):
        m_corners8[:, :, r:r + 8, c:c + 8] = 1.0
    return {
        "center_8x8": m_center,
        "border_4px": m_border,
        "corners_4x4x4": m_corners4,
        "corners_8x8x4": m_corners8,
    }


def apply_occ(x, mask):
    # normalized mean is 0.0, so "occluding with dataset mean" equals zero in normalized space
    return x * (1.0 - mask)


def denorm_tensor(x, mean, std):
    """Normalized (1,3,H,W) tensor -> HWC float image in [0,1] for display."""
    arr = x[0].detach().cpu().numpy().transpose(1, 2, 0)
    arr = arr * np.asarray(std, dtype=np.float32) + np.asarray(mean, dtype=np.float32)
    return np.clip(arr, 0.0, 1.0)


def main():
    cfg = load_json("configs/cnn_c5.json")
    run = cfg["run_name"]
    seed_everything(int(cfg["seed"]))
    plt = setup_matplotlib()
    device = get_device()
    info, splits = d.load_medmnist()
    stats = d.get_norm_stats()
    mean, std = stats["mean"], stats["std"]
    te_imgs, te_labels = splits["test"]["imgs"], splits["test"]["labels"]
    z = np.load(os.path.join(PRED_DIR, f"{run}_test.npz"))
    probs = z["probs"]
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = pred == te_labels
    model = load_cnn(cfg, device)

    right = np.where(correct)[0]
    wrong = np.where(~correct)[0]
    chosen = [
        int(right[np.argsort(-conf[right])][0]),          # easy correct
        int(right[np.argsort(conf[right])][0]),           # hard correct
        int(wrong[np.argsort(-conf[wrong])][0]),          # confident wrong
    ]
    fig, axes = plt.subplots(4, 3, figsize=(8.4, 10.5))
    for col, idx in enumerate(chosen):
        img = denorm_for_display(te_imgs[idx], mean, std)
        x = preprocess_image(te_imgs[idx], mean, std).to(device)
        cam = compute_cam(model, x, int(pred[idx]))
        cam_rgb = plt.get_cmap("jet")(cam)[:, :, :3]
        axes[0, col].imshow(img)
        axes[0, col].set_title(
            f"true={CLASS_NAMES_ZH[int(te_labels[idx])]}\npred={CLASS_NAMES_ZH[int(pred[idx])]} conf={conf[idx]:.2f}",
            fontsize=7, color=("#1B5E20" if correct[idx] else "#B71C1C"))
        axes[1, col].imshow(cam, cmap="jet")
        axes[2, col].imshow(np.clip(0.5 * img + 0.5 * cam_rgb, 0, 1))
        # center occlusion
        mask = region_masks()["center_8x8"].to(device)
        xo = apply_occ(x, mask)
        with torch.no_grad():
            po = torch.softmax(model(xo), dim=1)[0].cpu().numpy()
        # show the actual occluded input (center filled with the training mean)
        axes[3, col].imshow(denorm_tensor(xo, mean, std))
        axes[3, col].set_title(
            f"中心8×8遮挡→{CLASS_NAMES_ZH[int(po.argmax())]} ({po.max():.2f})\n原预测概率 {conf[idx]:.2f}",
            fontsize=6.5)
        for r in range(4):
            axes[r, col].axis("off")
    rows = ["原图", "Grad-CAM", "叠加", "中心遮挡"]
    for r, lab in enumerate(rows):
        axes[r, 0].set_ylabel(lab, fontsize=9)
    fig.suptitle(f"C5 / D3: CNN {run} 的 Grad-CAM（目标=预测类，最后一层卷积特征）", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "c5_gradcam.png"), bbox_inches="tight")
    plt.close(fig)

    # region occlusion statistics on 30 correctly classified test samples
    rng = np.random.default_rng(int(cfg["seed"]))
    sample_idx = np.sort(rng.choice(right, size=min(30, len(right)), replace=False))
    masks = region_masks()
    occ_rows = []
    for idx in sample_idx:
        x = preprocess_image(te_imgs[idx], mean, std).to(device)
        with torch.no_grad():
            p0 = torch.softmax(model(x), dim=1)[0].cpu().numpy()
        orig_cls = int(pred[idx])
        row = {"sample_index": int(idx), "true_label": int(te_labels[idx]), "pred_label": orig_cls,
               "orig_conf": float(p0.max()), "orig_prob_true": float(p0[int(te_labels[idx])])}
        for name, mask in masks.items():
            xo = apply_occ(x, mask.to(device))
            with torch.no_grad():
                po = torch.softmax(model(xo), dim=1)[0].cpu().numpy()
            row[f"{name}_pred"] = int(po.argmax())
            row[f"{name}_conf"] = float(po.max())
            row[f"{name}_prob_true"] = float(po[int(te_labels[idx])])
            row[f"{name}_flip"] = int(po.argmax() != orig_cls)
            row[f"{name}_prob_drop"] = float(p0[orig_cls] - po[orig_cls])
        occ_rows.append(row)
    csv_path = os.path.join(TAB_DIR, "c5_occlusion.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(occ_rows[0].keys()))
        w.writeheader()
        w.writerows(occ_rows)

    summary = {}
    for name in masks:
        mask = masks[name]
        area_px = int(mask.sum().item())
        flips = [r[f"{name}_flip"] for r in occ_rows]
        drops = [r[f"{name}_prob_drop"] for r in occ_rows]
        pts = [r[f"{name}_prob_true"] for r in occ_rows]
        summary[name] = {
            "n": len(occ_rows),
            "area_px": area_px,
            "area_fraction": float(area_px / (28 * 28)),
            "mean_orig_conf": float(np.mean([r["orig_conf"] for r in occ_rows])),
            "mean_occluded_prob_true": float(np.mean(pts)),
            "mean_prob_drop_of_predicted_class": float(np.mean(drops)),
            "flip_rate": float(np.mean(flips)),
            "n_flip": int(sum(flips)),
        }

    # Location scan with a fixed 8x8 patch over 25 positions (stride 5).
    # This separates patch location from patch area while keeping all other
    # settings identical to the region experiments above.
    spatial_rows = []
    for r in range(0, 21, 5):
        for c in range(0, 21, 5):
            mask = torch.zeros(1, 1, 28, 28)
            mask[:, :, r:r + 8, c:c + 8] = 1.0
            mask = mask.to(device)
            flips, drops = [], []
            for idx in sample_idx:
                x = preprocess_image(te_imgs[idx], mean, std).to(device)
                with torch.no_grad():
                    p0 = torch.softmax(model(x), dim=1)[0].cpu().numpy()
                    po = torch.softmax(model(apply_occ(x, mask)), dim=1)[0].cpu().numpy()
                orig_cls = int(pred[idx])
                flips.append(int(po.argmax() != orig_cls))
                drops.append(float(p0[orig_cls] - po[orig_cls]))
            spatial_rows.append({
                "row": r,
                "col": c,
                "n": len(sample_idx),
                "n_flip": int(sum(flips)),
                "flip_rate": float(np.mean(flips)),
                "mean_prob_drop_of_predicted_class": float(np.mean(drops)),
            })
    scan_flips = [row["n_flip"] for row in spatial_rows]
    spatial_scan = {
        "patch_size": 8,
        "stride": 5,
        "positions": 25,
        "n_flip_min": int(min(scan_flips)),
        "n_flip_max": int(max(scan_flips)),
        "rows": spatial_rows,
        "note": "same 30 correctly classified test samples; 8x8 patch slid over 25 positions",
    }
    out = {
        "run_name": run,
        "gradcam_examples": {
            "sample_indices": chosen,
            "true": [int(te_labels[i]) for i in chosen],
            "pred": [int(pred[i]) for i in chosen],
            "conf": [float(conf[i]) for i in chosen],
            "target_layer": "features[14] (last Conv2d 64->128, output 128x7x7)",
            "method": "Grad-CAM: 通道梯度平均权重 × 前向激活，ReLU，min-max 归一化，双线性上采样到 28×28",
            "note": "深色区域为模型对预测类别的关注区域；热力图不能证明模型定位到了真实病灶/结构。",
        },
        "occlusion": {
            "regions": {"center_8x8": "rows 10..17, cols 10..17", "border_4px": "outer 4 px frame"},
            "equal_area_controls": {
                "corners_4x4x4": "four 4x4 corner blocks, 64 pixels total",
                "corners_8x8x4": "four 8x8 corner blocks, 256 pixels total",
            },
            "fill_value": "normalized dataset mean (0.0)",
            "sample_indices": [int(i) for i in sample_idx],
            "summary": summary,
            "spatial_scan": spatial_scan,
            "table": csv_path,
        },
    }
    save_json(out, os.path.join(LOG_DIR, "c5_analysis.json"))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
