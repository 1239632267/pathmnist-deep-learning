"""T5 self-supervised stage: masked patch reconstruction on the training split only."""
from __future__ import annotations

import argparse
import csv
import os
import time

import torch

from . import data as d
from .common import (
    CKPT_DIR,
    LOG_DIR,
    count_params,
    env_info,
    fmt_time,
    get_device,
    load_json,
    save_json,
    seed_everything,
)
from .factory import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load_json(args.config)
    run_name = cfg["run_name"] + ("_smoke" if args.smoke else "")
    if args.smoke:
        cfg["epochs"] = 1

    seed_everything(int(cfg["seed"]))
    device = get_device()
    print(f"[{run_name}] device={device}")

    info, splits = d.load_medmnist()
    stats = d.get_norm_stats()
    # SSL uses training images only; labels are never read here.
    train_ds = d.ArrayDataset(splits["train"]["imgs"], splits["train"]["labels"], stats["mean"], stats["std"])
    batch_size = int(cfg["batch_size"])
    loader = d.make_loader(train_ds, batch_size, shuffle=True, seed=int(cfg["seed"]))

    model = build_model(cfg).to(device)
    params = count_params(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 0.05)))
    epochs = int(cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=float(cfg["lr"]) * 0.01)
    print(f"[{run_name}] train_images={len(train_ds)} (no labels used) params={params:,} epochs={epochs}")

    history = []
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        ep_t0 = time.perf_counter()
        for x, _ in loader:
            x = x.to(device, non_blocking=True)
            if cfg.get("augment", True):
                x = d.augment_batch(x)
            optimizer.zero_grad(set_to_none=True)
            loss, _, _, _ = model(x)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()
        mean_loss = total_loss / max(n_batches, 1)
        ep_time = time.perf_counter() - ep_t0
        history.append({"epoch": epoch, "masked_mse": round(mean_loss, 6), "lr": optimizer.param_groups[0]["lr"], "epoch_time_s": round(ep_time, 2)})
        print(f"[{run_name}] ep {epoch:02d}/{epochs} masked_mse={mean_loss:.5f} lr={optimizer.param_groups[0]['lr']:.2e} {ep_time:.1f}s")

    total_time = time.perf_counter() - t0
    log_path = os.path.join(LOG_DIR, f"{run_name}.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    ckpt_path = os.path.join(CKPT_DIR, cfg["checkpoint"])
    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.save({"state_dict": model.encoder_state(), "config": cfg, "run_name": run_name, "epoch": epochs}, ckpt_path)
    result = {
        "run_name": run_name,
        "config": cfg,
        "config_path": args.config,
        "git_commit": env_info()["git_commit"],
        "env": env_info(),
        "n_train_images": len(train_ds),
        "params": params,
        "epochs": epochs,
        "final_masked_mse": history[-1]["masked_mse"],
        "training_time_s": round(total_time, 2),
        "training_time_human": fmt_time(total_time),
        "checkpoint": ckpt_path,
        "history_csv": log_path,
        "history": history,
    }
    save_json(result, os.path.join(LOG_DIR, f"{run_name}_result.json"))
    print(f"[{run_name}] done in {fmt_time(total_time)}; encoder saved to {ckpt_path}")


if __name__ == "__main__":
    main()
