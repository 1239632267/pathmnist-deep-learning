"""Model factory from JSON configs."""
from __future__ import annotations

import os

import torch

from .common import ROOT
from .models import MLP, MaskedPatchAE, SmallCNN, ViTClassifier


def build_model(cfg: dict, n_classes: int = 9) -> torch.nn.Module:
    kind = cfg["model"].lower()
    mc = cfg.get("model_cfg", {})
    if kind == "mlp":
        return MLP(
            in_dim=3 * cfg.get("size", 28) ** 2,
            hidden=tuple(mc.get("hidden", [512, 256, 128])),
            n_classes=n_classes,
            dropout=float(mc.get("dropout", 0.2)),
        )
    if kind == "cnn":
        return SmallCNN(n_classes=n_classes)
    if kind == "vit":
        return ViTClassifier(
            img_size=cfg.get("size", 28),
            patch_size=int(mc.get("patch_size", 4)),
            in_ch=3,
            dim=int(mc.get("dim", 96)),
            depth=int(mc.get("depth", 2)),
            nhead=int(mc.get("nhead", 4)),
            mlp_ratio=float(mc.get("mlp_ratio", 2.0)),
            dropout=float(mc.get("dropout", 0.1)),
            n_classes=n_classes,
        )
    if kind == "mae":
        return MaskedPatchAE(
            img_size=cfg.get("size", 28),
            patch_size=int(mc.get("patch_size", 4)),
            in_ch=3,
            enc_dim=int(mc.get("enc_dim", 96)),
            enc_depth=int(mc.get("enc_depth", 2)),
            nhead=int(mc.get("nhead", 4)),
            dec_dim=int(mc.get("dec_dim", 64)),
            dec_depth=int(mc.get("dec_depth", 1)),
            mlp_ratio=float(mc.get("mlp_ratio", 2.0)),
            mask_ratio=float(mc.get("mask_ratio", 0.5)),
            dropout=float(mc.get("dropout", 0.1)),
        )
    raise ValueError(f"unknown model kind: {kind}")


def load_pretrained_encoder(model, cfg: dict, device) -> dict:
    """If cfg['init_encoder'] is set, load SSL encoder weights into a ViT."""
    rel = cfg.get("init_encoder")
    if not rel:
        return {"loaded": [], "skipped": [], "source": None}
    path = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    report = model.load_pretrained_encoder(state)
    report["source"] = rel
    return report
