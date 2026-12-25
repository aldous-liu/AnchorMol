"""Applicability support score q and confidence bands."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

BLOCKS = {
    "M": (0, 2048),
    "K": (2048, 2214),
    "P": (2214, 3095),
    "A": (3095, 5143),
}
CHANNELS = ("atc", "adr", "indication", "mechanism", "activity")


def _block_averaged_tanimoto(query: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """Mean over the 4 MKPA blocks of the block Tanimoto for each (query, reference) pair."""
    r = np.asarray(refs, dtype=np.float64)
    q = np.asarray(query, dtype=np.float64).reshape(1, -1)
    total = np.zeros(r.shape[0], dtype=np.float64)
    for lo, hi in BLOCKS.values():
        qb = q[:, lo:hi]
        rb = r[:, lo:hi]
        inter = qb @ rb.T
        denom = qb.sum(axis=1)[:, None] + rb.sum(axis=1)[None, :] - inter
        total += np.clip(inter / np.maximum(denom, 1e-9), 0.0, 1.0).ravel()
    return total / float(len(BLOCKS))


def support_score(query_features: np.ndarray, ref_features: np.ndarray,
                  masks: np.ndarray, channel: str) -> float:
    """q = top-5 mean of the 4-block equal-weight average MKPA Tanimoto to positive refs."""
    idx = CHANNELS.index(channel)
    if query_features.ndim == 1:
        query_features = query_features.reshape(1, -1)
    mask = np.asarray(masks[:, idx], dtype=bool)
    if not mask.any():
        return 0.0
    sims = _block_averaged_tanimoto(query_features[0], ref_features[mask])
    top = np.sort(sims)[-5:]
    return float(top.mean())


def band_for(q: float, channel: str, confidence: Dict[str, object]) -> Tuple[Optional[float], Optional[str]]:
    """Return (thresholds, band); only channels with calibrated thresholds get a band."""
    spec = (confidence.get("by_channel") or {}).get(channel) or {}
    scheme = spec.get("scheme_structural_q_clusterfold_excl") or spec
    thresholds = scheme.get("thresholds")
    t1 = t2 = None
    if isinstance(thresholds, dict):
        t1 = thresholds.get("q_t1")
        t2 = thresholds.get("q_t2")
    elif isinstance(thresholds, (list, tuple)) and len(thresholds) == 2:
        t1, t2 = thresholds
    if t1 is None or t2 is None:
        return None, None
    q_t1, q_t2 = float(t1), float(t2)
    dim = "HIGH" if q >= q_t2 else ("INTERMEDIATE" if q >= q_t1 else "LOW")
    band = {"HIGH": "green", "INTERMEDIATE": "yellow", "LOW": "red"}[dim]
    return (q_t1, q_t2), band
