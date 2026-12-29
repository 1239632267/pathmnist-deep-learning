"""D3 showcase: Grad-CAM / saliency on four fixed CNN test images (correct + wrong)."""
from __future__ import annotations

import os

import numpy as np
import torch

from . import data as d
from .common import (
    CKPT_DIR,
    CLASS_NAMES_ZH,
    FIG_DIR,
    LOG_DIR,
    PRED_DIR,
    get_device,
    load_json,
    save_json,
    seed_everything,
    setup_matplotlib,
)
from .factory import build_model
from .visualize import compute_cam, denorm_for_display, preprocess_image


def main():
    cfg = load_json("configs/cnn_c5.json")
    run = cfg["run_name"]
    seed_everything(int(cfg["seed"]))
    plt = setup_matplotlib()
    device = get_device()
    _, splits = d.load_medmnist()
    stats = d.get_norm_stats()
    mean, std = stats["mean"], stats["std"]
    te_imgs, te_labels = splits["test"]["imgs"], splits["test"]["labels"]
    z = np.load(os.path.join(PRED_DIR, f"{run}_test.npz"))
    probs, pred, conf = z["probs"], z["pred"], z["conf"]
    correct = pred == te_labels
    right = np.where(correct)[0]
    wrong = np.where(~correct)[0]
    r_sorted = right[np.argsort(-conf[right])]
    w_sorted = wrong[np.argsort(-conf[wrong])]
    chosen = [int(r_sorted[0]), int(r_sorted[len(r_sorted) // 2]), int(w_sorted[0]), int(w_sorted[len(w_sorted) // 3])]

    model = build_model(cfg, n_classes=9).to(device)
    ckpt = torch.load(os.path.join(CKPT_DIR, cfg["checkpoint"]), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    fig, axes = plt.subplots(3, len(chosen), figsize=(3.0 * len(chosen), 8.6))
    records = []
    for col, idx in enumerate(chosen):
        img = denorm_for_display(te_imgs[idx], mean, std)
        x = preprocess_image(te_imgs[idx], mean, std).to(device)
        cam = compute_cam(model, x, int(pred[idx]))
        cam_rgb = plt.get_cmap("jet")(cam)[:, :, :3]
        axes[0, col].imshow(img)
        axes[0, col].set_title(
            f"真实: {CLASS_NAMES_ZH[int(te_labels[idx])]}\n预测: {CLASS_NAMES_ZH[int(pred[idx])]} ({conf[idx]:.3f})",
            fontsize=7, color=("#1B5E20" if correct[idx] else "#B71C1C"))
        axes[1, col].imshow(cam, cmap="jet")
        axes[2, col].imshow(np.clip(0.5 * img + 0.5 * cam_rgb, 0, 1))
        for r in range(3):
            axes[r, col].axis("off")
        records.append({
            "sample_index": int(idx), "true_label": int(te_labels[idx]),
            "pred_label": int(pred[idx]), "confidence": float(conf[idx]),
            "correct": bool(correct[idx]), "target_class": int(pred[idx]),
        })
    for r, lab in enumerate(["原图", "Grad-CAM", "叠加"]):
        axes[r, 0].set_ylabel(lab, fontsize=9)
    fig.suptitle("D3 输入梯度/Grad-CAM 显著性：目标类别=预测类别，层=最后一层卷积(128×7×7)，ReLU 后 min-max 归一化", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "d3_gradcam.png"), bbox_inches="tight")
    plt.close(fig)
    save_json(
        {
            "run_name": run,
            "method": "Grad-CAM",
            "target_layer": "features[14]",
            "normalization": "ReLU -> subtract min -> divide by max -> bilinear resize to 28x28",
            "limitations": "热力图仅反映模型对预测类的梯度加权激活，不代表真实病灶或因果依据；低分辨率 28×28 与 7×7 特征图会放大视觉块状感。",
            "samples": records,
        },
        os.path.join(LOG_DIR, "d3_showcase.json"),
    )
    print(f"D3 samples: {[r['sample_index'] for r in records]}")


if __name__ == "__main__":
    main()
