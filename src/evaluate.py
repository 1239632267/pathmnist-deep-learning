"""Load a trained checkpoint and save per-sample predictions + metrics on val/test."""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from . import data as d
from .common import (
    CKPT_DIR,
    CLASS_NAMES_EN,
    CLASS_NAMES_ZH,
    LOG_DIR,
    OUT_DIR,
    PRED_DIR,
    compute_metrics,
    env_info,
    get_device,
    load_json,
    save_json,
    seed_everything,
)
from .engine import predict
from .factory import build_model


def per_class_report(y_true, pred, n_classes=9):
    p, r, f, s = precision_recall_fscore_support(
        y_true, pred, labels=list(range(n_classes)), average=None, zero_division=0
    )
    return [
        {
            "class_id": c,
            "class_zh": CLASS_NAMES_ZH[c],
            "class_en": CLASS_NAMES_EN[c],
            "precision": float(p[c]),
            "recall": float(r[c]),
            "f1": float(f[c]),
            "support": int(s[c]),
        }
        for c in range(n_classes)
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="both", choices=["val", "test", "both"])
    args = ap.parse_args()
    cfg = load_json(args.config)
    run_name = cfg["run_name"]
    seed_everything(int(cfg["seed"]))
    device = get_device()
    info, splits = d.load_medmnist()
    stats = d.get_norm_stats()
    mean, std = stats["mean"], stats["std"]

    model = build_model(cfg, n_classes=len(info["label"])).to(device)
    ckpt_path = os.path.join(CKPT_DIR, cfg["checkpoint"])
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"[{run_name}] loaded {ckpt_path} (epoch={ckpt.get('epoch')}) device={device}")

    os.makedirs(PRED_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    eval_path = os.path.join(LOG_DIR, f"{run_name}_eval.json")
    result = load_json(eval_path) if os.path.exists(eval_path) else {}

    split_names = ["val", "test"] if args.split == "both" else [args.split]
    for split in split_names:
        ds = d.ArrayDataset(splits[split]["imgs"], splits[split]["labels"], mean, std)
        loader = d.make_loader(ds, int(cfg.get("eval_batch_size", 512)), shuffle=False)
        y_true, probs, logits = predict(model, loader, device)
        pred = probs.argmax(axis=1)
        conf = probs.max(axis=1)
        metrics = compute_metrics(y_true, probs, n_classes=9)
        n = len(y_true)
        idx = np.arange(n, dtype=np.int64)
        npz_path = os.path.join(PRED_DIR, f"{run_name}_{split}.npz")
        np.savez_compressed(
            npz_path,
            sample_index=idx,
            y_true=y_true.astype(np.int64),
            probs=probs.astype(np.float32),
            pred=pred.astype(np.int64),
            conf=conf.astype(np.float32),
        )
        csv_path = os.path.join(PRED_DIR, f"{run_name}_{split}_predictions.csv")
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(
                ["sample_index", "true_label", "true_name_zh", "pred_label", "pred_name_zh", "confidence", "correct"]
                + [f"prob_{c}" for c in range(9)]
            )
            for i in range(n):
                w.writerow(
                    [int(i), int(y_true[i]), CLASS_NAMES_ZH[int(y_true[i])], int(pred[i]), CLASS_NAMES_ZH[int(pred[i])],
                     round(float(conf[i]), 6), int(pred[i] == y_true[i])]
                    + [round(float(p), 6) for p in probs[i]]
                )
        result[split] = {
            "split": split,
            "n_samples": int(n),
            "metrics": metrics,
            "per_class": per_class_report(y_true, pred),
            "confusion_matrix": confusion_matrix(y_true, pred, labels=list(range(9))).tolist(),
            "mean_confidence": float(conf.mean()),
            "predictions_npz": npz_path,
            "predictions_csv": csv_path,
        }
        print(f"[{run_name}] {split}: n={n} acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} macro_auc={metrics['macro_roc_auc_ovr']:.4f}")

    result.update(
        {
            "run_name": run_name,
            "model": cfg["model"],
            "scene": cfg.get("scene"),
            "config": cfg,
            "config_path": args.config,
            "checkpoint": ckpt_path,
            "checkpoint_epoch": ckpt.get("epoch"),
            "label_fraction": cfg.get("label_fraction", 1.0),
            "n_train": int(load_json(os.path.join(LOG_DIR, f"{run_name}_result.json"))["n_train"]) if os.path.exists(os.path.join(LOG_DIR, f"{run_name}_result.json")) else None,
            "params": int(sum(p.numel() for p in model.parameters())),
            "git_commit": env_info()["git_commit"],
            "env": env_info(),
            "eval_time": env_info()["time"],
        }
    )
    save_json(result, eval_path)
    print(f"saved {eval_path}")


if __name__ == "__main__":
    main()
