"""Training and inference utilities."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from .common import compute_metrics
from .data import augment_batch


def train_one_epoch(model, loader, optimizer, criterion, device, augment: bool = False):
    model.train()
    total_loss, total_n, correct = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if augment:
            x = augment_batch(x)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * y.size(0)
        total_n += y.size(0)
        correct += int((logits.argmax(1) == y).sum().item())
    return total_loss / max(total_n, 1), correct / max(total_n, 1)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, logits_list = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        logits_list.append(logits.detach().cpu().numpy())
        ys.append(np.asarray(y))
    y_true = np.concatenate(ys)
    logits = np.concatenate(logits_list)
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    probs = e / e.sum(axis=1, keepdims=True)
    return y_true, probs, logits


def evaluate(model, loader, device, n_classes: int = 9):
    y_true, probs, _ = predict(model, loader, device)
    return y_true, probs, compute_metrics(y_true, probs, n_classes=n_classes)


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0
        return False
