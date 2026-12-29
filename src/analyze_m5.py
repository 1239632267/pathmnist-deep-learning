"""M5: select confidence rejection thresholds on validation and analyze test coverage."""
from __future__ import annotations

import csv
import json
import os

import numpy as np

from .common import (
    CLASS_NAMES_ZH,
    FIG_DIR,
    LOG_DIR,
    PRED_DIR,
    TAB_DIR,
    compute_metrics,
    load_json,
    save_json,
    setup_matplotlib,
)


def load_pred(name: str, split: str):
    z = np.load(os.path.join(PRED_DIR, f"{name}_{split}.npz"))
    return z["y_true"], z["probs"], z["conf"], z["pred"]


def select_threshold(probs: np.ndarray, y_true: np.ndarray, target_error: float):
    """Largest-coverage threshold on val whose retained error <= target_error."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    order = np.argsort(-conf, kind="stable")
    c = conf[order]
    correct = (pred[order] == y_true[order]).astype(np.float64)
    n = len(c)
    cum = np.cumsum(correct)
    k = np.arange(1, n + 1)
    err = 1.0 - cum / k
    valid = np.where(err <= target_error + 1e-12)[0]
    if len(valid) > 0:
        idx = int(valid[-1])
    else:
        min_err = err.min()
        idx = int(np.where(err <= min_err + 1e-12)[0][-1])
    threshold = float(c[idx])
    return threshold, int(idx + 1), float(err[idx])


def apply_threshold(probs, y_true, threshold: float):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    keep = conf >= threshold
    n = len(y_true)
    n_keep = int(keep.sum())
    n_err = int((pred[keep] != y_true[keep]).sum()) if n_keep else 0
    coverage = n_keep / n
    retained_error = n_err / n_keep if n_keep else float("nan")
    rejected = int((~keep).sum())
    acc_all = float((pred == y_true).mean())
    return {
        "threshold": float(threshold),
        "n_retained": n_keep,
        "n_rejected": rejected,
        "coverage": float(coverage),
        "retained_error_rate": float(retained_error),
        "retained_accuracy": float(1.0 - retained_error),
        "rejection_rate": float(rejected / n),
        "full_accuracy": acc_all,
    }


def main():
    cfg = load_json("configs/mlp_m5.json")
    run = cfg["run_name"]
    yv, pv, cv, predv = load_pred(run, "val")
    yt, pt, ct, predt = load_pred(run, "test")
    target = float(cfg.get("reject_target_error", 0.05))

    thresholds = {}
    rows = []
    for tgt in (target, 0.10):
        val_t, k_val, val_err = select_threshold(pv, yv, tgt)
        val_stats = apply_threshold(pv, yv, val_t)
        test_stats = apply_threshold(pt, yt, val_t)
        key = f"target_{int(round(tgt * 100))}pct"
        thresholds[key] = {
            "target_retained_error": tgt,
            "threshold_selected_on_val": val_t,
            "val_selected_k": k_val,
            "val": val_stats,
            "test": test_stats,
        }
        rows.append(
            {
                "target_error": tgt,
                "threshold": round(val_t, 6),
                "val_coverage": round(val_stats["coverage"], 4),
                "val_retained_error": round(val_stats["retained_error_rate"], 4),
                "test_coverage": round(test_stats["coverage"], 4),
                "test_retained_error": round(test_stats["retained_error_rate"], 4),
                "test_rejection_rate": round(test_stats["rejection_rate"], 4),
                "test_n_retained": test_stats["n_retained"],
                "test_n_rejected": test_stats["n_rejected"],
                "full_test_accuracy": round(test_stats["full_accuracy"], 4),
            }
        )
    with open(os.path.join(TAB_DIR, "m5_thresholds.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    primary = thresholds[f"target_{int(round(target * 100))}pct"]
    full_metrics = compute_metrics(yt, pt, n_classes=9)
    out = {
        "run_name": run,
        "selection_rule": "在验证集上按置信度(最大 softmax 概率)降序排序，取保留样本错误率 <= 目标值时的最大覆盖(即最多保留)所对应的置信度阈值；验证集固定后再用于测试集。",
        "full_test_metrics": full_metrics,
        "thresholds": thresholds,
        "primary": primary,
        "sample_indices": "predictions/mlp_m5_test.npz 中 sample_index 为官方 test split 的 0..7179 顺序",
    }
    save_json(out, os.path.join(LOG_DIR, "m5_reject_analysis.json"))

    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))

    # risk-coverage curves
    for ax, (y, p, lab, color) in zip(axes[:1], [(yv, pv, "验证集", "#4C72B0"), (yt, pt, "测试集", "#DD8452")]):
        pass
    ax = axes[0]
    grid = np.linspace(0.02, 1.0, 99)
    for y, p, lab, color in [(yv, pv, "验证集", "#4C72B0"), (yt, pt, "测试集", "#DD8452")]:
        conf = p.max(axis=1)
        pred = p.argmax(axis=1)
        order = np.argsort(-conf, kind="stable")
        correct = (pred[order] == y[order]).astype(np.float64)
        n = len(correct)
        cum = np.cumsum(correct)
        kk = np.maximum(np.round(grid * n).astype(int), 1)
        err = 1.0 - cum[kk - 1] / kk
        ax.plot(grid, err, label=f"{lab}风险-覆盖率曲线", color=color, lw=1.6)
    pt_primary = primary["test"]
    pv_primary = primary["val"]
    ax.scatter([pv_primary["coverage"], pt_primary["coverage"]],
               [pv_primary["retained_error_rate"], pt_primary["retained_error_rate"]],
               color=["#4C72B0", "#DD8452"], zorder=5, marker="o", s=36)
    ax.axhline(target, color="gray", ls="--", lw=1)
    ax.text(0.02, target + 0.012, f"目标保留错误率 {target:.0%}", color="gray", fontsize=8)
    ax.set_xlabel("覆盖率（保留样本比例）")
    ax.set_ylabel("保留样本错误率")
    ax.set_title("M5 拒判：风险–覆盖率曲线 (val/test)")
    ax.set_ylim(0, 0.35)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # confidence histogram on test
    ax = axes[1]
    keep = ct >= primary["threshold_selected_on_val"]
    bins = np.linspace(0, 1, 51)
    ax.hist(ct[keep], bins=bins, alpha=0.75, label=f"保留 (n={int(keep.sum())})", color="#55A868")
    ax.hist(ct[~keep], bins=bins, alpha=0.75, label=f"拒判 (n={int((~keep).sum())})", color="#C44E52")
    ax.axvline(primary["threshold_selected_on_val"], color="black", ls="--", lw=1.2,
               label=f"阈值={primary['threshold_selected_on_val']:.4f}")
    ax.set_xlabel("最大 softmax 概率（置信度）")
    ax.set_ylabel("测试样本数")
    ax.set_title("测试集置信度分布与拒判阈值")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.suptitle("MLP（M5）验证集确定阈值、测试集报告覆盖率/错误率/拒判比例", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "m5_risk_coverage.png"), bbox_inches="tight")
    plt.close(fig)

    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
