"""D1 showcase: single-image prediction with probability bars (MLP M5 + reject threshold)."""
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
from .visualize import denorm_for_display, predict_one, preprocess_image


def main():
    cfg = load_json("configs/mlp_m5.json")
    run = cfg["run_name"]
    seed_everything(int(cfg["seed"]))
    plt = setup_matplotlib()
    device = get_device()
    info, splits = d.load_medmnist()
    stats = d.get_norm_stats()
    mean, std = stats["mean"], stats["std"]
    te_imgs, te_labels = splits["test"]["imgs"], splits["test"]["labels"]
    z = np.load(os.path.join(PRED_DIR, f"{run}_test.npz"))
    probs, pred, conf = z["probs"], z["pred"], z["conf"]
    correct = pred == te_labels

    m5 = load_json(os.path.join(LOG_DIR, "m5_reject_analysis.json"))
    threshold = float(m5["primary"]["threshold_selected_on_val"])

    right = np.where(correct)[0]
    wrong = np.where(~correct)[0]
    chosen = [
        int(right[np.argsort(-conf[right])][0]),
        int(right[np.argsort(conf[right])][0]),
        int(wrong[np.argsort(-conf[wrong])][0]),
        int(wrong[np.argsort(conf[wrong])][0]),
    ]
    model = build_model(cfg, n_classes=9).to(device)
    ckpt = torch.load(os.path.join(CKPT_DIR, cfg["checkpoint"]), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    fig, axes = plt.subplots(2, len(chosen), figsize=(4.2 * len(chosen), 6.8))
    records = []
    for col, idx in enumerate(chosen):
        x = preprocess_image(te_imgs[idx], mean, std).to(device)
        with torch.no_grad():
            p = torch.softmax(model(x), dim=1)[0].cpu().numpy()
        p_pred = int(p.argmax())
        p_conf = float(p.max())
        decision = "保留" if p_conf >= threshold else "拒判→人工复核"
        axes[0, col].imshow(denorm_for_display(te_imgs[idx], mean, std))
        axes[0, col].set_title(
            f"真实: {CLASS_NAMES_ZH[int(te_labels[idx])]}\n预测: {CLASS_NAMES_ZH[p_pred]} ({p_conf:.3f})\n{decision}",
            fontsize=8, color=("#1B5E20" if p_pred == int(te_labels[idx]) else "#B71C1C"))
        axes[0, col].axis("off")
        ax = axes[1, col]
        order = np.argsort(-p)
        bars = ax.barh(range(9), p[order], color=["#C62828" if c == p_pred else "#607D8B" for c in order])
        ax.set_yticks(range(9))
        ax.set_yticklabels([CLASS_NAMES_ZH[c] for c in order], fontsize=6.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("softmax 概率")
        ax.axvline(threshold, color="#EF6C00", ls="--", lw=1)
        ax.text(threshold + 0.01, 8.2, f"拒判阈值={threshold:.3f}", fontsize=6.5, color="#EF6C00")
        ax.grid(axis="x", alpha=0.3)
        records.append({
            "sample_index": int(idx), "true_label": int(te_labels[idx]),
            "pred_label": p_pred, "confidence": p_conf,
            "probs": [float(v) for v in p],
            "decision": decision,
            "correct": bool(p_pred == int(te_labels[idx])),
            "saved_pred_matches": bool(p_pred == int(pred[idx]) and abs(p_conf - float(conf[idx])) < 1e-5),
        })
    fig.suptitle("D1 单幅图像预测：读取—训练集均值/方差归一化—加载 MLP 权重—推理—概率条形图（M5 拒判阈值）", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "d1_prediction_probabilities.png"), bbox_inches="tight")
    plt.close(fig)
    save_json(
        {"run_name": run, "threshold": threshold, "selection_rule": m5["selection_rule"], "samples": records,
         "model": "mlp", "checkpoint": os.path.join(CKPT_DIR, cfg["checkpoint"])},
        os.path.join(LOG_DIR, "d1_showcase.json"),
    )
    print(f"D1 samples: {[r['sample_index'] for r in records]} threshold={threshold:.4f}")


if __name__ == "__main__":
    main()
