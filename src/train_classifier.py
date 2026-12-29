"""Train a classifier from a JSON config and save the best validation checkpoint."""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Subset

from . import data as d
from .common import (
    CKPT_DIR,
    LOG_DIR,
    ROOT,
    count_params,
    env_info,
    fmt_time,
    load_json,
    save_json,
    seed_everything,
    get_device,
)
from .engine import evaluate, train_one_epoch
from .factory import build_model, load_pretrained_encoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true", help="1 epoch, separate checkpoint/log names")
    args = ap.parse_args()
    cfg = load_json(args.config)
    run_name = cfg["run_name"] + ("_smoke" if args.smoke else "")
    if args.smoke:
        cfg["epochs"] = 1

    seed_everything(int(cfg["seed"]))
    device = get_device()
    print(f"[{run_name}] device={device} seed={cfg['seed']} git={env_info()['git_commit'][:10]}")

    info, splits = d.load_medmnist()
    stats = d.get_norm_stats()
    mean, std = stats["mean"], stats["std"]
    train_full = d.ArrayDataset(splits["train"]["imgs"], splits["train"]["labels"], mean, std)
    frac = float(cfg.get("label_fraction", 1.0))
    if frac < 1.0:
        idx = d.get_label_subset_indices(frac, seed=int(cfg["seed"]))
        train_ds = Subset(train_full, idx.tolist())
        n_train = len(train_ds)
        idx_path = os.path.join(ROOT, "outputs", "tables", f"t5_label_indices_frac{int(round(frac*100))}.npy")
    else:
        train_ds = train_full
        n_train = len(train_ds)
        idx_path = None
    val_ds = d.ArrayDataset(splits["val"]["imgs"], splits["val"]["labels"], mean, std)

    batch_size = int(cfg["batch_size"])
    train_loader = d.make_loader(train_ds, batch_size, shuffle=True, seed=int(cfg["seed"]))
    val_loader = d.make_loader(val_ds, int(cfg.get("eval_batch_size", 512)), shuffle=False)

    model = build_model(cfg, n_classes=len(info["label"])).to(device)
    init_report = load_pretrained_encoder(model, cfg, device) if cfg["model"] == "vit" else {"loaded": [], "skipped": [], "source": None}
    params = count_params(model)
    print(f"[{run_name}] train_samples={n_train} val_samples={len(val_ds)} params={params:,} init={init_report.get('source')}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 0.0)))
    epochs = int(cfg["epochs"])
    scheduler_name = cfg.get("scheduler", "cosine")
    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=float(cfg["lr"]) * 0.01)
    else:
        scheduler = None
    criterion = nn.CrossEntropyLoss()

    ckpt_name = cfg["checkpoint"] if not args.smoke else f"smoke_{cfg['checkpoint']}"
    ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
    log_path = os.path.join(LOG_DIR, f"{run_name}.csv")
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    best_acc, best_loss, best_epoch = -1.0, 1e9, 0
    history = []
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        lr_now = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, augment=bool(cfg.get("augment", True))
        )
        if scheduler is not None:
            scheduler.step()
        y_val, probs_val, val_metrics = evaluate(model, val_loader, device, n_classes=9)
        val_loss = float(nn.functional.cross_entropy(torch.from_numpy(probs_val).clamp_min(1e-9).log(), torch.from_numpy(y_val)).item())
        ep_time = time.perf_counter() - ep_t0
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_metrics["accuracy"], 6),
            "val_macro_f1": round(val_metrics["macro_f1"], 6),
            "lr": lr_now,
            "epoch_time_s": round(ep_time, 2),
        }
        history.append(row)
        improved = val_metrics["accuracy"] > best_acc or (
            abs(val_metrics["accuracy"] - best_acc) < 1e-12 and val_loss < best_loss
        )
        if improved:
            best_acc = val_metrics["accuracy"]
            best_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_acc": best_acc,
                    "val_loss": best_loss,
                    "config": cfg,
                    "run_name": run_name,
                },
                ckpt_path,
            )
        print(
            f"[{run_name}] ep {epoch:02d}/{epochs} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['macro_f1']:.4f} "
            f"lr={lr_now:.2e} {ep_time:.1f}s" + (" *" if improved else "")
        )

    total_time = time.perf_counter() - t0
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    # Report final validation metrics of the selected checkpoint.
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    _, _, val_metrics = evaluate(model, val_loader, device, n_classes=9)
    result = {
        "run_name": run_name,
        "scene": cfg.get("scene"),
        "model": cfg["model"],
        "config": cfg,
        "config_path": args.config,
        "git_commit": env_info()["git_commit"],
        "env": env_info(),
        "n_train": n_train,
        "n_val": len(val_ds),
        "label_fraction": frac,
        "label_indices_file": idx_path,
        "params": params,
        "init_encoder_report": init_report,
        "best_epoch": best_epoch,
        "best_val_acc": best_acc,
        "best_val_loss": best_loss,
        "final_val_metrics": val_metrics,
        "training_time_s": round(total_time, 2),
        "training_time_human": fmt_time(total_time),
        "checkpoint": ckpt_path,
        "history_csv": log_path,
        "history": history,
    }
    result_path = os.path.join(LOG_DIR, f"{run_name}_result.json")
    save_json(result, result_path)
    print(f"[{run_name}] best_epoch={best_epoch} best_val_acc={best_acc:.4f} time={fmt_time(total_time)} params={params:,}")
    print(f"saved checkpoint={ckpt_path} result={result_path}")


if __name__ == "__main__":
    main()
