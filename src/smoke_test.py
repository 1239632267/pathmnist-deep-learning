"""Environment / model smoke test (no training)."""
from __future__ import annotations

import torch

from . import data as d
from .common import count_params, get_device, load_json
from .factory import build_model, load_pretrained_encoder
from .models import MLP, MaskedPatchAE, SmallCNN, ViTClassifier


def main():
    device = get_device()
    print("device", device)
    info, splits = d.load_medmnist()
    print("splits", {k: (v["imgs"].shape, v["labels"].shape, v["labels"].dtype) for k, v in splits.items()})
    stats = d.get_norm_stats()
    print("norm", stats["mean"], stats["std"])
    ds = d.ArrayDataset(splits["train"]["imgs"][:8], splits["train"]["labels"][:8], stats["mean"], stats["std"])
    x, y = next(iter(d.make_loader(ds, 8, shuffle=False)))
    print("batch", x.shape, x.dtype, "range", float(x.min()), float(x.max()), "y", y.tolist())
    xa = d.augment_batch(x.clone())
    print("augmented", xa.shape, float(xa.min()), float(xa.max()))

    mlp = MLP().to(device)
    cnn = SmallCNN().to(device)
    vit = ViTClassifier().to(device)
    mae = MaskedPatchAE().to(device)
    xb = x.to(device)
    for name, model in [("mlp", mlp), ("cnn", cnn), ("vit", vit)]:
        logits = model(xb)
        loss = torch.nn.functional.cross_entropy(logits, y.to(device))
        loss.backward()
        print(name, "out", tuple(logits.shape), "params", f"{count_params(model):,}", "loss", round(float(loss), 4))
    loss, pred, target, mask = mae(xb)
    loss.backward()
    print("mae loss", round(float(loss), 4), "pred", tuple(pred.shape), "target", tuple(target.shape), "masked_frac", float(mask.mean()))
    state = mae.encoder_state()
    print("encoder_state keys", len(state), list(state)[:4])
    rep = vit.load_pretrained_encoder(state)
    print("vit pretrained loaded", len(rep["loaded"]), "skipped", rep["skipped"])

    # gradient check for one batch with all classifiers
    for name, model in [("mlp", mlp), ("cnn", cnn), ("vit", vit)]:
        model.train()
        model.zero_grad(set_to_none=True)
        out = model(xb)
        torch.nn.functional.cross_entropy(out, y.to(device)).backward()
        gnorm = sum(float(p.grad.norm()) for p in model.parameters() if p.grad is not None)
        print(name, "grad_norm", round(gnorm, 3))


if __name__ == "__main__":
    main()
