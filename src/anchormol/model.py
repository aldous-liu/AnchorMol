"""Frozen five-channel model and scoring logic (carry-10, drop_ln arm).

This is a clean re-implementation of the mathematics documented for the
frozen AnchorMol model; no sealed-test data is read or required.
"""

from __future__ import annotations

from typing import Dict, Mapping

import numpy as np
import torch
import torch.nn as nn

CHANNELS = ("atc", "adr", "indication", "mechanism", "activity")
STRUCT = ("atc", "indication", "mechanism", "activity")
D = 256
NHEAD = 4
FF = 512
DROP = 0.15
ADAPTER_DIM = 64
BETA = 2.0
SPANS = {
    "M1": (0, 1024),
    "M2": (1024, 2048),
    "K": (2048, 2214),
    "P": (2214, 3095),
    "A1": (3095, 4119),
    "A2": (4119, 5143),
}
TOKENS = ("M1", "M2", "K", "P", "A1", "A2")


class BTEnc(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.ModuleDict({t: nn.Linear(hi - lo, D) for t, (lo, hi) in SPANS.items()})
        self.ln = nn.ModuleDict({t: nn.LayerNorm(D) for t in TOKENS})
        self.pos = nn.Parameter(torch.zeros(7, D))
        self.cls = nn.Parameter(torch.zeros(D))
        self.mask_tok = nn.Parameter(torch.zeros(6, D))
        layer = nn.TransformerEncoderLayer(
            d_model=D,
            nhead=NHEAD,
            dim_feedforward=FF,
            dropout=DROP,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=2)
        self.out_ln = nn.LayerNorm(2 * D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hs = []
        for i, token in enumerate(TOKENS):
            lo, hi = SPANS[token]
            hs.append(self.ln[token](self.proj[token](x[:, lo:hi])) + self.pos[i + 1])
        cls = self.cls.unsqueeze(0).expand(x.shape[0], -1) + self.pos[0]
        h = self.tr(torch.stack([cls] + hs, dim=1))
        z = torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1)
        return self.out_ln(z)


class S3Model(nn.Module):
    def __init__(self, widths: Mapping[str, int], n_adr: int, affine: bool = False) -> None:
        super().__init__()
        self.enc = BTEnc()
        self.bn = nn.LayerNorm(2 * D, elementwise_affine=affine)
        self.struct = nn.ModuleDict(
            {ch: nn.Linear(2 * D, int(widths[ch]), bias=True) for ch in STRUCT}
        )
        self.adr = nn.Sequential(
            nn.Linear(2 * D, ADAPTER_DIM),
            nn.LayerNorm(ADAPTER_DIM),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(ADAPTER_DIM, int(n_adr), bias=False),
        )
        self.eta = nn.Parameter(torch.zeros(len(STRUCT)))
        self.eta_adr = nn.Parameter(torch.zeros(()))

    def bottleneck(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.enc(x))


def build_model(widths: Mapping[str, int], n_adr: int, affine: bool = False) -> S3Model:
    return S3Model(widths, n_adr, affine=affine)


def _tensor(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))


def forward_logits(
    model: S3Model,
    features: np.ndarray,
    z: Mapping[str, np.ndarray],
    b_adr: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Forward one batch through an already-loaded model (no weight reload)."""
    x = _tensor(features)
    zt = {ch: _tensor(z[ch]) for ch in CHANNELS}
    prior = _tensor(b_adr)
    with torch.inference_mode():
        zh = model.bottleneck(x)
        out: Dict[str, np.ndarray] = {}
        gate = torch.sigmoid(model.eta)
        for j, ch in enumerate(STRUCT):
            out[ch] = (model.struct[ch](zh) + gate[j] * zt[ch]).float().numpy()
        a = model.adr(zh.detach())
        s = prior.unsqueeze(0) + BETA * torch.tanh(a / BETA)
        s = s + torch.sigmoid(model.eta_adr) * zt["adr"]
        out["adr"] = s.float().numpy()
    return {ch: out[ch].astype(np.float32) for ch in CHANNELS}


def score_logits(
    state_dict: Mapping[str, torch.Tensor],
    features: np.ndarray,
    z: Mapping[str, np.ndarray],
    b_adr: np.ndarray,
    vocab: Mapping[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Score one batch exactly like the frozen carry_scores pipeline.

    ``features`` are the (n, 5143) MKPA blocks; ``z`` holds the per-channel
    standardised merged anchor columns (n, V); ``vocab`` holds the column
    indices into the label space (0..V-1); ``b_adr`` is the dev-only ADR
    log-odds prior.
    """
    widths = {ch: len(vocab[ch]) for ch in CHANNELS}
    model = build_model(widths, len(b_adr)).eval()
    model.load_state_dict(state_dict)
    return forward_logits(model, features, z, b_adr)
