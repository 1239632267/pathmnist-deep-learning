"""MLP (M5), CNN (C5) and tiny Vision Transformer (T5) definitions."""
from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """M5: flattened-pixel MLP with confidence-based rejection applied post hoc."""

    def __init__(self, in_dim: int = 3 * 28 * 28, hidden=(512, 256, 128), n_classes: int = 9, dropout: float = 0.2):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = tuple(hidden)
        self.n_classes = n_classes
        layers = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.flatten(1))


class SmallCNN(nn.Module):
    """C5: small VGG-style CNN; Grad-CAM hooks `features[14]` (last conv)."""

    def __init__(self, n_classes: int = 9):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14 -> 7
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.gradcam_layer = self.features[14]  # last Conv2d, shape (B,128,7,7)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(128, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        f = self.pool(f).flatten(1)
        return self.head(f)


class PatchEmbed(nn.Module):
    """Split an image into non-overlapping patches and linearly embed each."""

    def __init__(self, img_size: int = 28, patch_size: int = 4, in_ch: int = 3, dim: int = 96):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        assert img_size % patch_size == 0
        self.grid = img_size // patch_size
        self.n_patches = self.grid * self.grid
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, dim, grid, grid) -> (B, N, dim)
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class ViTClassifier(nn.Module):
    """Tiny ViT with learnable [CLS] token, learnable position embeddings and mean-/CLS-pooled head."""

    def __init__(
        self,
        img_size: int = 28,
        patch_size: int = 4,
        in_ch: int = 3,
        dim: int = 96,
        depth: int = 2,
        nhead: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        n_classes: int = 9,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.dim = dim
        self.nhead = nhead
        self.depth = depth
        self.patch_embed = PatchEmbed(img_size, patch_size, in_ch, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.patch_embed.n_patches, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=nhead,
            dim_feedforward=int(dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth, norm=nn.LayerNorm(dim), enable_nested_tensor=False)
        self.head = nn.Linear(dim, n_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        tokens = tokens + self.pos_embed
        tokens = self.blocks(tokens)
        return tokens[:, 0]  # CLS token

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))

    def load_pretrained_encoder(self, state: dict) -> dict:
        """Load MAE encoder weights; pos_embed has 49 rows vs 50 (CLS + 49 patches)."""
        own = self.state_dict()
        report = {"loaded": [], "skipped": []}
        for k, v in state.items():
            if k == "pos_embed":
                if v.shape[1] == own["pos_embed"].shape[1] - 1:
                    new = own["pos_embed"].clone()
                    new[:, 1:, :] = v
                    own["pos_embed"] = new
                    report["loaded"].append(k)
                else:
                    report["skipped"].append(k)
            elif k in own and own[k].shape == v.shape:
                own[k] = v
                report["loaded"].append(k)
            else:
                report["skipped"].append(k)
        self.load_state_dict(own)
        return report


class MaskedPatchAE(nn.Module):
    """T5: simplified MAE - mask 50% of 4x4 patches, reconstruct masked pixels with MSE."""

    def __init__(
        self,
        img_size: int = 28,
        patch_size: int = 4,
        in_ch: int = 3,
        enc_dim: int = 96,
        enc_depth: int = 2,
        nhead: int = 4,
        dec_dim: int = 64,
        dec_depth: int = 1,
        mlp_ratio: float = 2.0,
        mask_ratio: float = 0.5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.in_ch = in_ch
        self.mask_ratio = mask_ratio
        self.patch_embed = PatchEmbed(img_size, patch_size, in_ch, enc_dim)
        n = self.patch_embed.n_patches
        self.enc_pos_embed = nn.Parameter(torch.zeros(1, n, enc_dim))
        nn.init.trunc_normal_(self.enc_pos_embed, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=enc_dim,
            nhead=nhead,
            dim_feedforward=int(enc_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_depth, norm=nn.LayerNorm(enc_dim), enable_nested_tensor=False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, enc_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.dec_embed = nn.Linear(enc_dim, dec_dim)
        self.dec_pos_embed = nn.Parameter(torch.zeros(1, n, dec_dim))
        nn.init.trunc_normal_(self.dec_pos_embed, std=0.02)
        dec_layer = nn.TransformerEncoderLayer(
            d_model=dec_dim,
            nhead=nhead,
            dim_feedforward=int(dec_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=dec_depth, norm=nn.LayerNorm(dec_dim), enable_nested_tensor=False)
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.dec_pred = nn.Linear(dec_dim, patch_size * patch_size * in_ch)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, N, C*p*p) using unfold; C*p*p ordering matches Conv2d proj weights
        p = self.patch_size
        unf = nn.functional.unfold(x, kernel_size=p, stride=p)  # (B, C*p*p, N)
        return unf.transpose(1, 2)

    def forward(self, x: torch.Tensor):
        patches = self.patch_embed(x)  # (B, N, D)
        b, n, d = patches.shape
        tokens = patches + self.enc_pos_embed
        num_mask = int(round(n * self.mask_ratio))
        noise = torch.rand(b, n, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_keep = ids_shuffle[:, : n - num_mask]
        ids_keep_exp = ids_keep.unsqueeze(-1).expand(-1, -1, d)
        vis = torch.gather(tokens, 1, ids_keep_exp)
        z = self.encoder(vis)
        full = self.mask_token.expand(b, n, d).clone()
        full.scatter_(1, ids_keep_exp, z)
        dec = self.dec_embed(full) + self.dec_pos_embed
        dec = self.decoder(dec)
        dec = self.dec_norm(dec)
        pred = self.dec_pred(dec)  # (B, N, C*p*p)
        target = self.patchify(x)  # (B, N, C*p*p)
        mask = torch.ones(b, n, device=x.device)
        mask.scatter_(1, ids_keep, torch.zeros_like(ids_keep, dtype=torch.float))
        mask = mask.unsqueeze(-1)  # 1 = masked, 0 = visible
        loss = ((pred - target) ** 2 * mask).sum() / (mask.sum() * target.shape[-1] + 1e-8)
        return loss, pred, target, mask

    def encoder_state(self) -> dict:
        sd = self.state_dict()
        keys = ["patch_embed.proj.weight", "patch_embed.proj.bias", "enc_pos_embed", "encoder.layers", "enc_norm"]
        out = {}
        for k, v in sd.items():
            if k == "enc_pos_embed":
                out["pos_embed"] = v
            elif k.startswith("encoder."):
                out["blocks." + k[len("encoder."):]] = v
            elif k.startswith("patch_embed."):
                out[k] = v
        return out
