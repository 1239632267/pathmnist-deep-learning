"""Build the unified model comparison table and training-curve figure."""
from __future__ import annotations

import csv
import os

import numpy as np

from . import data as d
from .common import (
    CLASS_NAMES_ZH,
    FIG_DIR,
    LOG_DIR,
    PRED_DIR,
    TAB_DIR,
    load_json,
    save_json,
    setup_matplotlib,
)

RUNS = [
    ("mlp_m5", "MLP", "M5", "完整训练集 (89,996)", "无"),
    ("cnn_c5", "CNN", "C5", "完整训练集 (89,996)", "无"),
    ("transformer_t5", "Transformer/ViT", "T5", "10% 训练集 (9,000)", "有：MAE 掩码块重建 20 epoch"),
    ("transformer_t5_scratch", "Transformer/ViT", "T5 对照", "10% 训练集 (9,000)", "无（同子集从零训练）"),
]


def main():
    rows = []
    for run, model_name, scene, train_desc, pretrain in RUNS:
        res_p = os.path.join(LOG_DIR, f"{run}_result.json")
        ev_p = os.path.join(LOG_DIR, f"{run}_eval.json")
        if not os.path.exists(res_p) or not os.path.exists(ev_p):
            print(f"[skip] {run}: missing result or eval")
            continue
        res = load_json(res_p)
        ev = load_json(ev_p)
        tm = ev["test"]["metrics"]
        rows.append({
            "run_name": run,
            "模型": model_name,
            "场景编号": scene,
            "输入条件": "28×28×3 RGB，图像级归一化",
            "训练数据": train_desc,
            "额外预训练": pretrain,
            "Accuracy": round(tm["accuracy"], 4),
            "macro-F1": round(tm["macro_f1"], 4),
            "macro ROC-AUC (OvR)": round(tm["macro_roc_auc_ovr"], 4),
            "参数量": res["params"],
            "训练耗时(s)": res["training_time_s"],
            "最佳epoch": res["best_epoch"],
            "训练/验证样本数": f"{res['n_train']}/{res['n_val']}",
            "验证集Accuracy": round(res["final_val_metrics"]["accuracy"], 4),
            "验证集macro-F1": round(res["final_val_metrics"]["macro_f1"], 4),
            "验证集macro-AUC": round(res["final_val_metrics"]["macro_roc_auc_ovr"], 4),
            "seed": res["config"]["seed"],
            "git_commit": res["git_commit"],
            "checkpoint": os.path.basename(res["checkpoint"]),
        })
    if not rows:
        raise SystemExit("no runs found")
    csv_path = os.path.join(TAB_DIR, "comparison.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    save_json(rows, os.path.join(TAB_DIR, "comparison.json"))
    print(f"saved {csv_path}")

    # curves: full version (all logged metrics) + compact 4-panel version for the report
    plt = setup_matplotlib()
    colors = {"mlp_m5": "#4C72B0", "cnn_c5": "#DD8452", "transformer_t5": "#55A868", "transformer_t5_scratch": "#C44E52"}
    labels = {"mlp_m5": "MLP (M5, 全量)", "cnn_c5": "CNN (C5, 全量)", "transformer_t5": "ViT (T5, 10%+MAE)", "transformer_t5_scratch": "ViT (T5对照, 10%从零)"}
    logs = {}
    for run, *_ in RUNS:
        p = os.path.join(LOG_DIR, f"{run}.csv")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            r = list(csv.DictReader(f))
        logs[run] = {
            "epoch": [int(x["epoch"]) for x in r],
            "train_loss": [float(x["train_loss"]) for x in r],
            "val_loss": [float(x["val_loss"]) for x in r],
            "train_acc": [float(x["train_acc"]) for x in r],
            "val_acc": [float(x["val_acc"]) for x in r],
            "val_macro_f1": [float(x["val_macro_f1"]) for x in r],
        }
    metrics = [
        ("train_loss", "训练集 loss"),
        ("val_loss", "验证集 loss"),
        ("train_acc", "训练集 Accuracy"),
        ("val_acc", "验证集 Accuracy"),
        ("val_macro_f1", "验证集 macro-F1"),
    ]

    # full figure: 2x3, incl. T5 self-supervised masked-MSE curve
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.8))
    for ax, (key, title) in zip(axes.ravel()[:5], metrics):
        for run, *_ in RUNS:
            if run not in logs:
                continue
            lg = logs[run]
            ax.plot(lg["epoch"], lg[key], marker="o", ms=2.5, lw=1.3, label=labels[run], color=colors[run])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("epoch", fontsize=8.5)
        ax.grid(alpha=0.3)
    ax_ssl = axes.ravel()[5]
    ssl_p = os.path.join(LOG_DIR, "t5_ssl.csv")
    if os.path.exists(ssl_p):
        with open(ssl_p, encoding="utf-8") as f:
            rs = list(csv.DictReader(f))
        ax_ssl.plot([int(x["epoch"]) for x in rs], [float(x["masked_mse"]) for x in rs],
                    marker="o", ms=2.5, lw=1.3, color="#8172B3", label="T5 预训练 (masked MSE)")
        ax_ssl.set_title("T5 预训练 masked MSE", fontsize=10)
        ax_ssl.set_xlabel("epoch", fontsize=8.5)
        ax_ssl.grid(alpha=0.3)
        ax_ssl.legend(fontsize=7, frameon=False)
    handles, labs = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("四组实验训练/验证曲线（官方 val 不参与训练；逐 epoch 日志见 outputs/logs/*.csv）", fontsize=11)
    fig.tight_layout(rect=(0, 0.055, 1, 0.97))
    fig.savefig(os.path.join(FIG_DIR, "training_curves_full.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # standalone T5 pretraining loss curve (for the package)
    if os.path.exists(ssl_p):
        with open(ssl_p, encoding="utf-8") as f:
            rs = list(csv.DictReader(f))
        fig_s, ax_s = plt.subplots(figsize=(5.2, 3.1))
        ax_s.plot([int(x["epoch"]) for x in rs], [float(x["masked_mse"]) for x in rs],
                  marker="o", ms=3, lw=1.4, color="#8172B3")
        ax_s.set_xlabel("epoch")
        ax_s.set_ylabel("masked MSE")
        ax_s.set_title("T5 / MaskedPatchAE 预训练损失（无标签训练集 89,996 幅）")
        ax_s.grid(alpha=0.3)
        fig_s.tight_layout()
        fig_s.savefig(os.path.join(FIG_DIR, "ssl_pretrain_curve.png"), bbox_inches="tight", facecolor="white")
        plt.close(fig_s)

    # compact multi-panel figure used in the report
    fig, axes = plt.subplots(1, 4, figsize=(13.4, 3.35))
    for ax, (key, title), letter in zip(axes, metrics[:4], "abcd"):
        for run, *_ in RUNS:
            if run not in logs:
                continue
            lg = logs[run]
            ax.plot(lg["epoch"], lg[key], marker="o", ms=2.2, lw=1.2, label=labels[run], color=colors[run])
        ax.set_title(f"({letter}) {title}", fontsize=8.5)
        ax.set_xlabel("epoch", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("loss / accuracy", fontsize=7)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=4, fontsize=6.6, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(os.path.join(FIG_DIR, "training_curves_compact.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved curves (full + compact + ssl)")

    # confusion matrices and per-class recall
    _, splits = d.load_medmnist()
    y_true = splits["test"]["labels"].reshape(-1)
    fig2, axes2 = plt.subplots(2, 2, figsize=(11.5, 9.5))
    recall_rows = []
    short = ["脂肪", "背景", "碎片", "淋巴", "黏液", "平滑肌", "正常黏膜", "基质", "腺癌上皮"]
    for ax, (run, *_rest) in zip(axes2.ravel(), RUNS):
        p = os.path.join(PRED_DIR, f"{run}_test.npz")
        if not os.path.exists(p):
            ax.axis("off")
            continue
        pred = np.load(p)["pred"]
        cm = np.zeros((9, 9), dtype=np.int64)
        for t, q in zip(y_true, pred):
            cm[int(t), int(q)] += 1
        row = cm.sum(axis=1, keepdims=True).clip(min=1)
        cmn = cm / row
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(9), short, rotation=45, ha="right", fontsize=6.5)
        ax.set_yticks(range(9), short, fontsize=6.5)
        ax.set_xlabel("预测类别", fontsize=8)
        ax.set_ylabel("真实类别", fontsize=8)
        ax.set_title(f"{run}  归一化混淆矩阵", fontsize=9)
        for t in range(9):
            for q in range(9):
                if cm[t, q]:
                    ax.text(q, t, f"{cm[t, q]}", ha="center", va="center", fontsize=5.2,
                            color="white" if cmn[t, q] > 0.55 else "black")
        for c in range(9):
            recall_rows.append({"run_name": run, "class_id": c, "class_zh": CLASS_NAMES_ZH[c],
                                "class_en": d.CLASS_NAMES_EN[c] if hasattr(d, "CLASS_NAMES_EN") else "",
                                "recall": round(float(cmn[c, c]), 4), "support": int(cm[c].sum())})
    fig2.tight_layout()
    fig2.savefig(os.path.join(FIG_DIR, "confusion_matrices.png"), bbox_inches="tight")
    plt.close(fig2)
    if recall_rows:
        rp = os.path.join(TAB_DIR, "per_class_recall.csv")
        with open(rp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(recall_rows[0].keys()))
            w.writeheader()
            w.writerows(recall_rows)
        print(f"saved {rp}")


if __name__ == "__main__":
    main()
