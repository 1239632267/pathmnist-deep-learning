"""Dataset draw record, split summary and EDA figures (samples, distribution, augmentation)."""
from __future__ import annotations

import csv
import os
import random

import numpy as np
import torch

from . import data as d
from .common import (
    CLASS_NAMES_EN,
    CLASS_NAMES_ZH,
    DATASET_FLAG,
    FIG_DIR,
    GRAPH_SEED,
    OUT_DIR,
    ROOT,
    TAB_DIR,
    load_json,
    save_json,
    seed_everything,
    setup_matplotlib,
)

CANDIDATES = [
    "pathmnist",
    "chestmnist",
    "dermamnist",
    "octmnist",
    "pneumoniamnist",
    "retinamnist",
    "breastmnist",
    "bloodmnist",
    "tissuemnist",
    "organamnist",
    "organcmnist",
    "organsmnist",
]


def main():
    os.makedirs(TAB_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    seed = GRAPH_SEED
    choice = random.Random(seed).choice(CANDIDATES)
    assert choice == DATASET_FLAG, (choice, DATASET_FLAG)
    info, splits = d.load_medmnist()
    stats = d.get_norm_stats()
    import medmnist

    record = {
        "seed": seed,
        "candidates": CANDIDATES,
        "code": "random.Random(seed).choice(candidates)",
        "choice": choice,
        "choice_index": CANDIDATES.index(choice),
        "medmnist_version": medmnist.__version__,
        "task": info["task"],
        "n_channels": int(info["n_channels"]),
        "python_class": info["python_class"],
        "labels": info["label"],
        "note": "with seed=2412805, random.Random(seed).choice returns the first candidate pathmnist",
    }
    save_json(record, os.path.join(TAB_DIR, "draw_record.json"))

    # split table
    n_total = sum(len(splits[s]["labels"]) for s in ("train", "val", "test"))
    usage = {
        "train": "参数更新（仅此划分用于训练、归一化统计与数据增强）",
        "val": "早停/选择最佳检查点（M5 拒判阈值也在此确定）",
        "test": "仅最终方案确定后做一次评估，不参与任何选择",
    }
    rows = []
    class_rows = []
    for s in ("train", "val", "test"):
        y = splits[s]["labels"]
        rows.append(
            {
                "split": s,
                "n_samples": len(y),
                "ratio_of_total": round(len(y) / n_total, 4),
                "usage": usage[s],
            }
        )
        counts = np.bincount(y, minlength=9)
        for c in range(9):
            class_rows.append({"split": s, "class_id": c, "class_zh": CLASS_NAMES_ZH[c], "class_en": CLASS_NAMES_EN[c], "count": int(counts[c])})
    with open(os.path.join(TAB_DIR, "split_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(TAB_DIR, "class_counts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(class_rows[0].keys()))
        w.writeheader()
        w.writerows(class_rows)

    # stats table for report
    stats_info = {
        "dataset": DATASET_FLAG,
        "zh_name": "PathMNIST（病理组织学图像）",
        "modality": "彩色组织病理学显微镜图像（H&E 染色结肠组织 patch）",
        "source": "MedMNIST v2 (TCGA 结肠癌病理图像, Kather et al.)",
        "task": info["task"],
        "image_size": "28x28",
        "channels": 3,
        "n_classes": 9,
        "n_samples": {"train": len(splits["train"]["labels"]), "val": len(splits["val"]["labels"]), "test": len(splits["test"]["labels"])},
        "normalization": stats,
    }
    save_json(stats_info, os.path.join(TAB_DIR, "dataset_info.json"))

    # label subset (T5) - create and save as csv for report
    idx = d.get_label_subset_indices(0.1, seed=seed)
    y_train = splits["train"]["labels"]
    with open(os.path.join(TAB_DIR, "t5_label_indices_frac10.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subset_pos", "train_index", "label"])
        for j, i in enumerate(idx):
            w.writerow([j, int(i), int(y_train[i])])
    counts = np.bincount(y_train[idx], minlength=9)
    save_json(
        {
            "fraction": 0.1,
            "seed": seed,
            "n_train_total": int(len(y_train)),
            "n_subset": int(len(idx)),
            "indices_file": "outputs/tables/t5_label_indices_frac10.npy",
            "csv_file": "outputs/tables/t5_label_indices_frac10.csv",
            "class_counts": counts.tolist(),
            "sampling": "numpy.random.default_rng(2412805).choice(89996, 9000, replace=False), sorted",
        },
        os.path.join(TAB_DIR, "t5_label_subset.json"),
    )

    plt = setup_matplotlib()

    # 1) sample grid: one fixed training example per class (all 9 classes)
    img = splits["train"]["imgs"]
    y = splits["train"]["labels"]
    fig, axes = plt.subplots(1, 9, figsize=(12.2, 1.85))
    for c in range(9):
        idx0 = int(np.flatnonzero(y == c)[0])
        axes[c].imshow(img[idx0])
        axes[c].set_title(f"{c} {CLASS_NAMES_ZH[c]}", fontsize=7.5)
        axes[c].axis("off")
    fig.suptitle("PathMNIST 训练集每类一个样本（28×28×3，固定取各类首个训练样本）", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "dataset_samples.png"), bbox_inches="tight")
    plt.close(fig)

    # 2) class distribution: train panel + val/test panel
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    xlabels = [f"{i}\n{CLASS_NAMES_ZH[i]}" for i in range(9)]
    ctr = np.bincount(splits["train"]["labels"], minlength=9)
    cva = np.bincount(splits["val"]["labels"], minlength=9)
    cte = np.bincount(splits["test"]["labels"], minlength=9)
    axes[0].bar(range(9), ctr, color="#4C72B0")
    axes[0].set_xticks(range(9))
    axes[0].set_xticklabels(xlabels, rotation=30, ha="right", fontsize=7)
    axes[0].set_title(f"训练集类别分布 (n={len(y)})")
    axes[0].set_ylabel("样本数")
    width = 0.4
    axes[1].bar(np.arange(9) - width / 2, cva, width=width, label="val (n=10004)")
    axes[1].bar(np.arange(9) + width / 2, cte, width=width, label="test (n=7180)")
    axes[1].set_xticks(range(9))
    axes[1].set_xticklabels(xlabels, rotation=30, ha="right", fontsize=7)
    axes[1].set_title("验证集与测试集类别分布")
    axes[1].set_ylabel("样本数")
    axes[1].legend()
    fig.suptitle("PathMNIST 各类别样本数（9 类结肠组织/病理成分）", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "class_distribution.png"), bbox_inches="tight")
    plt.close(fig)

    # 3) augmentation before/after (training-only transforms)
    seed_everything(seed)
    imgs4 = img[[3, 1003, 2003, 3003]]
    labels4 = y[[3, 1003, 2003, 3003]]
    mean = np.asarray(stats["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(stats["std"], dtype=np.float32).reshape(1, 1, 3)
    x = (imgs4.astype(np.float32) / 255.0 - mean) / std
    xt = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
    torch.manual_seed(seed)
    xa = d.augment_batch(xt)
    xa_np = xa.numpy().transpose(0, 2, 3, 1) * std + mean
    fig, axes = plt.subplots(2, 4, figsize=(8.2, 4.0))
    for k in range(4):
        axes[0, k].imshow(imgs4[k])
        axes[0, k].set_title(f"原图：{CLASS_NAMES_ZH[labels4[k]]}", fontsize=8)
        axes[1, k].imshow(np.clip(xa_np[k], 0, 1))
        axes[1, k].set_title("增强后", fontsize=8)
        axes[0, k].axis("off")
        axes[1, k].axis("off")
    fig.suptitle("训练集增强示例：随机水平翻转(p=0.5) + 随机旋转(±10°)；验证/测试不增强", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "augmentation_demo.png"), bbox_inches="tight")
    plt.close(fig)
    print("saved dataset info, figures, split tables")


if __name__ == "__main__":
    main()
