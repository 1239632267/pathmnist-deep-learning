"""Visualization: dataset samples, prediction + saliency/Grad-CAM, nearest neighbors.

Usage:
  python -m src.visualize --config configs/cnn_c5.json --mode all
Modes: grid (dataset grid), cam (predict + saliency), nn (nearest neighbor), all.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from . import data as d
from .common import (
    CLASS_NAMES_EN,
    CLASS_NAMES_ZH,
    CKPT_DIR,
    FIG_DIR,
    get_device,
    load_json,
    seed_everything,
    setup_matplotlib,
)
from .factory import build_model
from .models import MLP, MaskedPatchAE, SmallCNN, ViTClassifier


def preprocess_image(img_uint8: np.ndarray, mean, std) -> torch.Tensor:
    """image HWC uint8 -> normalized (1,3,H,W) float tensor."""
    x = torch.from_numpy(np.asarray(img_uint8)).permute(2, 0, 1).float() / 255.0
    x = (x - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)
    return x.unsqueeze(0)


def predict_one(model, img_uint8, mean, std, device):
    model.eval()
    x = preprocess_image(img_uint8, mean, std).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
    pred = int(probs.argmax())
    return pred, probs.cpu().numpy()


def find_closest(probs: np.ndarray, target_class: int, k: int = 1):
    """Indices among samples whose predicted/true class is target_class sorted by prob desc."""
    order = np.argsort(-probs[:, target_class])
    return order[:k].tolist()


def build_features(model, x: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        if isinstance(model, MLP):
            h = x.flatten(1)
            for layer in model.net[:-1]:
                h = layer(h)
            return h
        if isinstance(model, SmallCNN):
            h = model.pool(model.features(x)).flatten(1)
            return h
        if isinstance(model, ViTClassifier):
            return model.forward_features(x)
        raise TypeError(type(model))


def nearest_neighbor(model, splits, mean, std, device, query_indices, k=3):
    """For each test query index, return indices of k nearest train samples (cosine)."""
    tr = splits["train"]
    te = splits["test"]
    xtr = torch.from_numpy(tr["imgs"]).permute(0, 3, 1, 2).float() / 255.0
    xtr = (xtr - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)
    xte = torch.from_numpy(te["imgs"][query_indices]).permute(0, 3, 1, 2).float() / 255.0
    xte = (xte - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)
    ftr = F.normalize(build_features(model, xtr.to(device)), dim=1).cpu()
    fte = F.normalize(build_features(model, xte.to(device)), dim=1).cpu()
    sim = fte @ ftr.T
    top = torch.topk(sim, k=k, dim=1)
    return [
        [(int(idx), float(s)) for idx, s in zip(top.indices[i], top.values[i])]
        for i in range(len(query_indices))
    ]


def compute_cam(model, x, target_class):
    """Return 28x28 attribution map (numpy) for a single normalized input."""
    model.eval()
    if isinstance(model, SmallCNN):
        activations = {}

        def hook(_m, _i, o):
            o.retain_grad()
            activations["a"] = o

        handle = model.features[14].register_forward_hook(hook)
        model.zero_grad()
        logits = model(x)
        logits[0, target_class].backward()
        handle.remove()
        a = activations["a"]
        g = a.grad
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * a).sum(dim=1, keepdim=True))
    else:
        x = x.detach().clone().requires_grad_(True)
        model.zero_grad()
        logits = model(x)
        logits[0, target_class].backward()
        cam = x.grad.abs().sum(dim=1, keepdim=True)
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    cam = F.interpolate(cam, size=(28, 28), mode="bilinear", align_corners=False)[0, 0]
    return cam.detach().cpu().numpy()


def denorm_for_display(img_hwc: np.ndarray, mean, std) -> np.ndarray:
    """Take original uint8 image and return as float [0,1]."""
    return np.asarray(img_hwc).astype(np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", default="all", choices=["grid", "cam", "nn", "all"])
    ap.add_argument("--n", type=int, default=16)
    args = ap.parse_args()
    cfg = load_json(args.config)
    run = cfg["run_name"]
    scene = cfg.get("scene", "run")
    seed_everything(int(cfg["seed"]))
    plt = setup_matplotlib()
    device = get_device()
    info, splits = d.load_medmnist()
    stats = d.get_norm_stats()
    mean, std = stats["mean"], stats["std"]
    test_imgs, test_labels = splits["test"]["imgs"], splits["test"]["labels"]
    train_imgs, train_labels = splits["train"]["imgs"], splits["train"]["labels"]

    os.makedirs(FIG_DIR, exist_ok=True)
    rng = np.random.default_rng(int(cfg["seed"]))

    if args.mode in ("grid", "all"):
        # 1) dataset sample grid
        n = args.n
        idx = rng.choice(len(test_imgs), n, replace=False)
        rows, cols = max(1, n // 8), 8
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.35, rows * 1.65))
        for ax, i in zip(axes.ravel(), idx):
            ax.imshow(denorm_for_display(test_imgs[i], mean, std))
            ax.set_title(CLASS_NAMES_EN[int(test_labels[i])], fontsize=7)
            ax.axis("off")
        fig.suptitle(f"{scene} 数据集样例（MedMNIST OrganA 28×28，9 类器官）", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"dataset_grid_{scene}.png"), bbox_inches="tight")
        plt.close(fig)

    if args.mode in ("cam", "nn", "all"):
        model = build_model(cfg, n_classes=9).to(device)
        ckpt = torch.load(os.path.join(CKPT_DIR, cfg["checkpoint"]), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        xte = torch.from_numpy(test_imgs).permute(0, 3, 1, 2).float() / 255.0
        xte = (xte - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)
        probs_chunks = []
        with torch.no_grad():
            for i in range(0, len(xte), 512):
                probs_chunks.append(torch.softmax(model(xte[i:i + 512].to(device)), dim=1).cpu())
        probs = torch.cat(probs_chunks).numpy()
        pred = probs.argmax(axis=1)
        conf = probs.max(axis=1)
        correct = pred == test_labels

        if args.mode in ("cam", "all"):
            right = np.where(correct)[0]
            wrong = np.where(~correct)[0]
            chosen = []
            if len(right):
                for pos in (0, len(right) // 3):
                    chosen.append(int(right[np.argsort(-conf[right])][pos]))
            if len(wrong):
                chosen += [int(i) for i in wrong[np.argsort(-conf[wrong])][:2]]
            chosen = chosen[:4]
            fig, axes = plt.subplots(3, len(chosen), figsize=(2.7 * len(chosen), 8.0))
            if len(chosen) == 1:
                axes = axes[:, None]
            for col, idx in enumerate(chosen):
                img = denorm_for_display(test_imgs[idx], mean, std)
                x = preprocess_image(test_imgs[idx], mean, std)
                cam = compute_cam(model, x.to(device), int(pred[idx]))
                cam_rgb = plt.get_cmap("jet")(cam)[:, :, :3]
                axes[0, col].imshow(img)
                axes[0, col].set_title(
                    f"真实:{CLASS_NAMES_ZH[int(test_labels[idx])]}\n预测:{CLASS_NAMES_ZH[int(pred[idx])]} ({conf[idx]:.2f})",
                    fontsize=7, color=("#2E7D32" if correct[idx] else "#C62828"))
                axes[1, col].imshow(cam, cmap="jet")
                axes[2, col].imshow(np.clip(0.5 * img + 0.5 * cam_rgb, 0, 1))
                for r in range(3):
                    axes[r, col].axis("off")
            axes[0, 0].set_ylabel("原图", fontsize=9)
            axes[1, 0].set_ylabel("Grad-CAM / 显著性", fontsize=9)
            axes[2, 0].set_ylabel("叠加", fontsize=9)
            fig.suptitle(f"{scene} 测试集预测与特征归因（CNN=Grad-CAM，MLP/ViT=输入梯度显著性）", fontsize=10)
            fig.tight_layout()
            fig.savefig(os.path.join(FIG_DIR, f"gradcam_{scene}.png"), bbox_inches="tight")
            plt.close(fig)

        if args.mode in ("nn", "all"):
            q_idx = rng.choice(len(test_imgs), 4, replace=False).tolist()
            neighbors = nearest_neighbor(model, splits, mean, std, device, q_idx, k=3)
            fig, axes = plt.subplots(4, 4, figsize=(8.2, 9.0))
            for row, (qi, nbs) in enumerate(zip(q_idx, neighbors)):
                axes[row, 0].imshow(denorm_for_display(test_imgs[qi], mean, std))
                axes[row, 0].set_title(f"查询(测试) {CLASS_NAMES_EN[int(test_labels[qi])]}", fontsize=7, color="#1F4E79")
                for j, (ni, sim) in enumerate(nbs):
                    axes[row, j + 1].imshow(denorm_for_display(train_imgs[ni], mean, std))
                    axes[row, j + 1].set_title(f"近邻{j+1} {CLASS_NAMES_EN[int(train_labels[ni])]} sim={sim:.2f}", fontsize=7)
                for j in range(4):
                    axes[row, j].axis("off")
            fig.suptitle(f"{scene} 测试样本在训练集中的最近邻（余弦相似度，CNN 倒数第二层特征）", fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(FIG_DIR, f"nearest_neighbor_{scene}.png"), bbox_inches="tight")
            plt.close(fig)

    print(f"[{run}] figures written for mode={args.mode} into {FIG_DIR}")


if __name__ == "__main__":
    main()
