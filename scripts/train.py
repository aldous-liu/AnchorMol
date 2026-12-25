#!/usr/bin/env python3
"""Train the AnchorMol carry-10 model family on five-channel positives.

Reference implementation of the frozen training recipe:

* five fold-specific Stage-0 linear anchors (three bootstrap ridge models per
  fold and channel), row-standardised per fold, merged by column-wise nan-mean
  and re-standardised over the full label width;
* a dev-derived ADR prior (smoothed log-odds, no ADR gradient into the encoder);
* ten ``drop_ln`` networks trained with BCE, EMA (0.995) and the frozen seed
  list in ``configs/carry10_default.yaml``.

The script accepts a real ``--data-dir`` (``features.npz``, ``positives.npz``,
``split.csv``, optional ``vocab.json``), exports reusable anchors in the same
format consumed by :mod:`anchormol.predict` (``model{k}_W/_b/_good`` + ``vocab``),
writes ``scores.npz``/``eval_data.npz`` for ``scripts/evaluate.py`` and scores
one synthetic out-of-training sample.  ``--smoke`` exercises the whole chain on
a tiny synthetic dataset without touching project data.

Data directory contract
-----------------------
``features.npz``   array ``features`` (n, 5143) float32, row order = split.csv
``positives.npz``  one bool matrix per channel (n, V_ch)
``split.csv``      header ``cid,fold``; row order defines the feature rows
``vocab.json``     optional ``{"channels": {ch: {"label_ids": [...]}}}``;
                   without it label ids default to their column index strings
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional

import numpy as np
import torch

from anchormol.model import CHANNELS, STRUCT, build_model, forward_logits

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "src" / "anchormol" / "configs" / "carry10_default.yaml"
SEEDS = [20261113, 20261114, 20261115, 20261116, 20261117,
         20261118, 20261119, 20261120, 20261121, 20261122]


def _config_scalar(value: str):
    """Parse one scalar/list value of the shipped flat YAML subset."""
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        body = value[1:-1].strip()
        if not body:
            return []
        items = []
        for token in body.split(","):
            token = token.strip()
            if not token:
                continue
            items.append(_config_scalar(token))
        return items
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    lowered = value.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    if lowered in ("null", "none", "~"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _fallback_config(text: str) -> dict:
    """Parse the shipped flat YAML subset when PyYAML is unavailable.

    Supports comments, scalars, flow lists that may span lines (the shipped
    ten-seed list spans two lines), and nested mappings by indentation.
    """
    statements: List[str] = []
    pending = ""
    depth = 0
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        pending = (pending + " " + line.strip()) if pending else line.strip()
        depth = pending.count("[") - pending.count("]")
        if depth <= 0:
            statements.append(pending)
            pending = ""
    if pending.strip():
        statements.append(pending)
    if depth != 0:
        raise SystemExit("cannot parse config: unbalanced flow list")
    root: dict = {}
    stack: List[tuple] = [(-1, root)]
    for statement in statements:
        indent = len(statement) - len(statement.lstrip())
        text_value = statement.strip()
        if ":" not in text_value:
            raise SystemExit(f"cannot parse config line: {statement!r}")
        key, value = text_value.split(":", 1)
        key, value = key.strip(), value.strip()
        if not key:
            raise SystemExit(f"cannot parse config line: {statement!r}")
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if value == "":
            child: dict = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _config_scalar(value)
    return root


def load_config(path: Optional[Path]) -> dict:
    """Read the YAML config.

    An explicitly supplied config path must exist and parse; a missing or
    malformed file is a hard error (never a silent fallback to defaults).
    When PyYAML is unavailable the shipped flat YAML subset is parsed by the
    built-in fallback, including the full ten-seed list.
    """
    cfg: dict = {
        "seeds": list(SEEDS), "folds": 5, "models_per_fold": 3, "epochs": 60,
        "lr": 3e-4, "weight_decay": 3e-3, "warmup": 5, "ema_decay": 0.995,
        "top_k": {"atc": 5, "adr": 10, "indication": 10, "mechanism": 10, "activity": 10},
    }
    if path is None:
        return cfg
    config_path = Path(path)
    if not config_path.is_file():
        raise SystemExit(f"config file not found: {config_path}")
    text = config_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
    except ImportError:  # minimal fallback for the shipped flat config
        data = _fallback_config(text)
    else:
        try:
            data = yaml.safe_load(text) or {}
        except Exception as exc:  # malformed user config must not be ignored
            raise SystemExit(f"cannot parse config {config_path}: {exc}") from exc
        if not isinstance(data, dict):
            raise SystemExit(f"config {config_path} must contain a mapping")
    seeds = data.get("seeds", cfg["seeds"])
    if not isinstance(seeds, (list, tuple)) or not seeds:
        raise SystemExit(f"config {config_path}: seeds must be a non-empty list")
    try:
        cfg["seeds"] = [int(s) for s in seeds]
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"config {config_path}: seeds must be integers") from exc
    try:
        cfg["folds"] = int(data.get("folds", cfg["folds"]))
        cfg["models_per_fold"] = int(data.get("models_per_fold", cfg["models_per_fold"]))
        cfg["epochs"] = int(data.get("epochs", cfg["epochs"]))
        cfg["lr"] = float(data.get("lr", cfg["lr"]))
        cfg["weight_decay"] = float(data.get("weight_decay", cfg["weight_decay"]))
        ema = data.get("ema") or {}
        cfg["ema_decay"] = float(ema.get("decay", cfg["ema_decay"])) if isinstance(ema, dict) else cfg["ema_decay"]
        cfg["warmup"] = int(ema.get("warmup_epochs", cfg["warmup"])) if isinstance(ema, dict) else cfg["warmup"]
        top_k = data.get("top_k") or {}
        if isinstance(top_k, dict) and top_k:
            cfg["top_k"] = dict(cfg["top_k"], **{str(k): int(v) for k, v in top_k.items()})
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"config {config_path}: invalid numeric field: {exc}") from exc
    return cfg


def standardize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    mu = arr.mean(axis=1, keepdims=True)
    sd = arr.std(axis=1, keepdims=True)
    return ((arr - mu) / np.maximum(sd, 1e-8)).astype(np.float32)


def b_prior(positives: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, int]:
    pos = np.asarray(positives)[rows]
    mask = pos.sum(axis=1) > 0
    n_eff = int(mask.sum())
    n_v = pos.sum(axis=0).astype(np.float64)
    pi = (n_v + 0.5) / (n_eff + 1.0)
    return np.log(pi / (1.0 - pi)).astype(np.float64), n_eff


def _ridge(x: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    n, d = x64.shape
    if y64.shape[1] == 0:
        return np.zeros((0, d), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    if n < d:
        kernel = x64 @ x64.T + alpha * np.eye(n)
        dual = np.linalg.solve(kernel, y64)
        weight = (x64.T @ dual).T
    else:
        gram = x64.T @ x64 + alpha * np.eye(d)
        weight = np.linalg.solve(gram, x64.T @ y64).T
    bias = y64.mean(axis=0) - x64.mean(axis=0) @ weight.T
    return weight.astype(np.float32), bias.astype(np.float32)


def build_anchors(features: np.ndarray, positives: Mapping[str, np.ndarray],
                  folds: np.ndarray, vocab_ids: Mapping[str, List[str]],
                  n_folds: int = 5, n_models: int = 3, seed: int = 20261207) -> dict:
    """Fit fold anchors; every returned array is guaranteed finite (rare-label safe)."""
    rng = np.random.default_rng(seed)
    features = np.asarray(features, dtype=np.float32)
    n, n_features = features.shape
    folds = np.asarray(folds, dtype=int)
    anchors: dict = {}
    for ch in CHANNELS:
        y = np.asarray(positives[ch], dtype=bool)
        n_labels = y.shape[1]
        active_by_fold: List[np.ndarray] = []
        for f in range(n_folds):
            inner = folds != f
            active_by_fold.append(np.flatnonzero(y[inner].sum(axis=0) > 0))
        vocab = np.flatnonzero(np.zeros(n_labels, dtype=bool))
        union = np.zeros(n_labels, dtype=bool)
        for active in active_by_fold:
            union[active] = True
        vocab = np.flatnonzero(union)
        z_folds = np.full((n_folds, n, n_labels), np.nan, dtype=np.float32)
        cover = np.zeros((n_folds, n_labels), dtype=bool)
        fold_models = []
        for f in range(n_folds):
            test = folds == f
            inner = ~test
            active = active_by_fold[f]
            models = []
            if active.size:
                for _ in range(n_models):
                    rows = rng.choice(np.flatnonzero(inner), size=int(inner.sum()), replace=True)
                    w, b = _ridge(features[rows], y[rows][:, active])
                    models.append((w, b))
            else:
                models = [(np.zeros((0, n_features), np.float32), np.zeros((0,), np.float32))
                          for _ in range(n_models)]
            good = np.isin(vocab, active)
            test_idx = np.flatnonzero(test)
            acc = np.zeros((int(test.sum()), n_labels), dtype=np.float64)
            cnt = np.zeros((int(test.sum()), n_labels), dtype=np.float64)
            if active.size and test_idx.size:
                for w, b in models:
                    acc[np.ix_(np.arange(test_idx.size), active)] += features[test_idx] @ w.T + b
                cnt[np.ix_(np.arange(test_idx.size), active)] += float(len(models))
            acc = np.divide(acc, cnt, out=np.zeros_like(acc), where=cnt > 0)
            if test_idx.size:
                z_folds[f][test_idx] = standardize_rows(acc)
            cover[f, active] = True
            fold_models.append({
                "W": [m[0] for m in models], "b": [m[1] for m in models],
                "good": good, "active": active,
            })
        cov_cols = cover.any(axis=0)
        wide = np.zeros((n, n_labels), dtype=np.float64)
        if cov_cols.any():
            stacked = z_folds[:, :, cov_cols].astype(np.float64)
            with np.errstate(invalid="ignore"):
                merged = np.nanmean(stacked, axis=0)
            merged = np.nan_to_num(merged, nan=0.0, posinf=0.0, neginf=0.0)
            wide[:, cov_cols] = merged
        z = standardize_rows(wide)
        z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if not np.isfinite(z).all():
            raise RuntimeError(f"non-finite anchor columns for {ch}")
        ids = list(vocab_ids[ch])
        if len(ids) != n_labels:
            ids = [str(i) for i in range(n_labels)]
        anchors[ch] = {
            "z": z, "vocab": vocab.astype(np.int64), "fold_models": fold_models,
            "vocab_ids": ids, "covered": cov_cols,
        }
    return anchors


def export_anchors(anchors: Mapping[str, dict], out_dir: Path) -> None:
    """Write fold npz files in the exact format consumed by anchormol.predict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for ch, info in anchors.items():
        vocab = info["vocab"]
        for f, fm in enumerate(info["fold_models"]):
            payload = {"vocab": vocab}
            for k in range(3):
                payload[f"model{k}_W"] = fm["W"][k]
                payload[f"model{k}_b"] = fm["b"][k]
                payload[f"model{k}_good"] = np.asarray(fm["good"], dtype=bool)
            np.savez(out_dir / f"fold{f}_{ch}.npz", **payload)


def load_exported_anchors(anchors_dir: Path, dims: Mapping[str, int]) -> dict:
    """Rebuild the in-memory anchor structure from the exported fold npz files."""
    anchors: dict = {}
    for ch in CHANNELS:
        vocab = None
        fold_models = []
        for f in range(5):
            with np.load(Path(anchors_dir) / f"fold{f}_{ch}.npz", allow_pickle=False) as handle:
                if vocab is None:
                    vocab = np.asarray(handle["vocab"], dtype=np.int64)
                fold_models.append({
                    "W": [np.asarray(handle[f"model{k}_W"]) for k in range(3)],
                    "b": [np.asarray(handle[f"model{k}_b"]) for k in range(3)],
                    "good": np.asarray(handle["model0_good"], dtype=bool),
                })
        anchors[ch] = {"vocab": vocab, "fold_models": fold_models}
    return anchors


def train_network(features: np.ndarray, anchors: Mapping[str, dict], positives: Mapping[str, np.ndarray],
                  seed: int, epochs: int = 60, lr: float = 3e-4, weight_decay: float = 3e-3,
                  warmup: int = 5, ema_decay: float = 0.995) -> dict:
    torch.manual_seed(seed)
    widths = {ch: int(np.asarray(positives[ch]).shape[1]) for ch in CHANNELS}
    model = build_model(widths, widths["adr"])
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999), eps=1e-8)
    x = torch.from_numpy(np.asarray(features, dtype=np.float32))
    z = {ch: torch.from_numpy(np.asarray(anchors[ch]["z"], dtype=np.float32)) for ch in CHANNELS}
    y = {ch: torch.from_numpy(np.asarray(positives[ch], dtype=np.float32)) for ch in CHANNELS}
    b_adr, _ = b_prior(np.asarray(positives["adr"]), np.arange(x.shape[0]))
    b_adr_t = torch.from_numpy(b_adr.astype(np.float32))
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for epoch in range(epochs):
        scale = min(1.0, (epoch + 1) / max(1, warmup))
        for group in optimizer.param_groups:
            group["lr"] = lr * scale
        optimizer.zero_grad()
        zh = model.bottleneck(x)
        gate = torch.sigmoid(model.eta)
        logits = {}
        for j, ch in enumerate(STRUCT):
            logits[ch] = model.struct[ch](zh) + gate[j] * z[ch]
        a = model.adr(zh.detach())
        s = b_adr_t.unsqueeze(0) + 2.0 * torch.tanh(a / 2.0)
        logits["adr"] = s + torch.sigmoid(model.eta_adr) * z["adr"]
        loss = 0.0
        for ch in CHANNELS:
            loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(logits[ch], y[ch])
        loss = loss / len(CHANNELS)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for key, value in ema_state.items():
                value.mul_(ema_decay).add_(model.state_dict()[key].detach(), alpha=1.0 - ema_decay)
    return {"state_dict": ema_state, "widths": widths, "n_adr": widths["adr"], "seed": seed,
            "epochs": epochs, "rows": int(x.shape[0])}


def score_new_sample(features: np.ndarray, anchors: Mapping[str, dict],
                     b_adr: np.ndarray, state_dict: dict, widths: Mapping[str, int]) -> Dict[str, np.ndarray]:
    """Score one synthetic out-of-training row through the exported anchor format."""
    x = np.asarray(features, dtype=np.float32).reshape(1, -1)
    dims = {ch: int(widths[ch]) for ch in CHANNELS}
    z = {}
    for ch in CHANNELS:
        v = dims[ch]
        z_folds = np.full((5, 1, v), np.nan, dtype=np.float64)
        cover = np.zeros((5, v), dtype=bool)
        for f, fm in enumerate(anchors[ch]["fold_models"]):
            voc = np.asarray(anchors[ch]["vocab"], dtype=np.int64)
            acc = np.zeros((1, len(voc)), dtype=np.float64)
            cnt = np.zeros((1, len(voc)), dtype=np.float64)
            for k in range(3):
                w = np.asarray(fm["W"][k], dtype=np.float64)
                b = np.asarray(fm["b"][k], dtype=np.float64)
                good = np.asarray(fm["good"], dtype=bool)
                if w.shape[0]:
                    acc[:, good] += x @ w.T + b
                    cnt[:, good] += 1
            acc = np.divide(acc, cnt, out=np.zeros_like(acc), where=cnt > 0)
            z_folds[f][:, voc] = standardize_rows(acc)
            cover[f, voc] = True
        cov = cover.any(axis=0)
        wide = np.zeros((1, v), dtype=np.float64)
        if cov.any():
            with np.errstate(invalid="ignore"):
                merged = np.nanmean(z_folds[:, :, cov], axis=0)
            merged = np.nan_to_num(merged, nan=0.0, posinf=0.0, neginf=0.0)
            wide[:, cov] = merged
        z[ch] = torch.from_numpy(standardize_rows(wide))
    model = build_model(dict(widths), int(widths["adr"]))
    model.load_state_dict(state_dict)
    model.eval()
    out = forward_logits(model, torch.from_numpy(x), z, torch.from_numpy(np.asarray(b_adr, np.float32)))
    return {ch: np.asarray(out[ch], dtype=np.float32) for ch in CHANNELS}


def load_dataset(data_dir: Path) -> dict:
    features = np.load(data_dir / "features.npz", allow_pickle=False)["features"]
    features = np.asarray(features, dtype=np.float32)
    with np.load(data_dir / "positives.npz", allow_pickle=False) as handle:
        positives = {ch: handle[ch].astype(bool) for ch in CHANNELS}
    cids: List[str] = []
    folds = np.zeros(len(features), dtype=int)
    split_path = data_dir / "split.csv"
    if not split_path.exists():
        raise SystemExit("split.csv (header cid,fold) is required to preserve row identity")
    with open(split_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != len(features):
        raise SystemExit("split.csv row count does not match features.npz")
    for i, row in enumerate(rows):
        cid = str(row.get("cid") or row.get("CID") or "").strip()
        if not cid:
            raise SystemExit(f"split.csv row {i} has no cid")
        cids.append(cid)
        folds[i] = int(row.get("fold", 0))
    if len(set(cids)) != len(cids):
        raise SystemExit("split.csv cids are not unique")
    vocab: Dict[str, List[str]] = {}
    vocab_path = data_dir / "vocab.json"
    if vocab_path.exists():
        payload = json.loads(vocab_path.read_text(encoding="utf-8"))
        channels = payload.get("channels", payload)
        for ch in CHANNELS:
            ids = channels.get(ch, {}).get("label_ids") if isinstance(channels.get(ch), dict) else channels.get(ch)
            if ids is None:
                vocab[ch] = [str(i) for i in range(positives[ch].shape[1])]
            else:
                vocab[ch] = [str(v) for v in ids]
                if len(vocab[ch]) != positives[ch].shape[1]:
                    raise SystemExit(f"vocab.json label_ids for {ch} do not match positives width")
    else:
        for ch in CHANNELS:
            vocab[ch] = [str(i) for i in range(positives[ch].shape[1])]
    for ch in CHANNELS:
        if positives[ch].shape[0] != len(features):
            raise SystemExit(f"positives_{ch} rows do not match features")
    return {"features": features, "positives": positives, "folds": folds, "cids": cids, "vocab": vocab}


def synthetic(seed: int = 20261207, rows: int = 16) -> dict:
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, 5143)).astype(np.float32)
    positives = {
        "atc": (rng.random((rows, 7)) < 0.35),
        "adr": (rng.random((rows, 6)) < 0.30),
        "indication": (rng.random((rows, 5)) < 0.30),
        "mechanism": (rng.random((rows, 4)) < 0.30),
        "activity": (rng.random((rows, 3)) < 0.30),
    }
    folds = np.arange(rows) % 5
    vocab = {ch: [f"{ch}-{i}" for i in range(positives[ch].shape[1])] for ch in CHANNELS}
    return {"features": features, "positives": positives, "folds": folds,
            "cids": [f"cid-{i}" for i in range(rows)], "vocab": vocab}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", help="directory with features.npz, positives.npz, split.csv")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML config (default: package configs/carry10_default.yaml)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seeds", default=None, help="comma separated seeds (default: config seeds)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="use a synthetic dataset")
    args = parser.parse_args(argv)

    cfg = load_config(Path(args.config) if args.config else None)
    out_dir = Path(args.out_dir)
    data = synthetic() if args.smoke else load_dataset(Path(args.data_dir))
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else list(cfg["seeds"])
    folds = int(args.folds if args.folds is not None else cfg["folds"])
    epochs = int(args.epochs if args.epochs is not None else cfg["epochs"])
    anchors = build_anchors(data["features"], data["positives"], data["folds"], data["vocab"],
                            n_folds=folds, n_models=int(cfg["models_per_fold"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    export_anchors(anchors, out_dir / "anchors")
    meta = {
        "framework": "AnchorMol", "model_version": "carry10_fulldev",
        "channels": {ch: {"n_labels": int(data["positives"][ch].shape[1]),
                          "label_ids": list(data["vocab"][ch])} for ch in CHANNELS},
        "seeds": seeds, "folds": folds, "epochs": epochs, "config": str(args.config),
        "rows": int(len(data["features"])), "cids": list(data["cids"]),
        "note": "Reference training implementation; anchors export uses model{k}_W/_b/_good+vocab consumed by anchormol.predict.",
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    b_adr, _ = b_prior(np.asarray(data["positives"]["adr"]), np.arange(len(data["features"])))
    np.save(out_dir / "b_adr.npy", b_adr.astype(np.float32))
    scores: Dict[str, List[np.ndarray]] = {ch: [] for ch in CHANNELS}
    first_state: Optional[dict] = None
    for seed in seeds:
        record = train_network(data["features"], anchors, data["positives"], seed, epochs=epochs,
                               lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]),
                               warmup=int(cfg["warmup"]), ema_decay=float(cfg["ema_decay"]))
        torch.save(record, out_dir / f"carry_{seed}.pt")
        first_state = record["state_dict"] if first_state is None else first_state
        model = build_model(dict(record["widths"]), int(record["n_adr"]))
        model.load_state_dict(record["state_dict"])
        model.eval()
        with torch.inference_mode():
            z = {ch: torch.from_numpy(np.asarray(anchors[ch]["z"], dtype=np.float32)) for ch in CHANNELS}
            logits = forward_logits(model, torch.from_numpy(data["features"]), z,
                                    torch.from_numpy(b_adr.astype(np.float32)))
        for ch in CHANNELS:
            scores[ch].append(np.asarray(logits[ch], dtype=np.float32))
    mean_scores = {ch: np.mean(scores[ch], axis=0).astype(np.float32) for ch in CHANNELS}
    ordered_ids = {f"vocab__{ch}": np.asarray(data["vocab"][ch]) for ch in CHANNELS}
    np.savez(out_dir / "scores.npz", cids=np.asarray(data["cids"]), **mean_scores, **ordered_ids)
    np.savez(out_dir / "eval_data.npz", cids=np.asarray(data["cids"]), groups=np.asarray(data["cids"]),
             **{f"positives_{ch}": data["positives"][ch] for ch in CHANNELS},
             **{f"label_ids_{ch}": np.asarray(data["vocab"][ch]) for ch in CHANNELS})
    # Out-of-training synthetic sample: exercises the exported anchor format end to end.
    rng = np.random.default_rng(20261208)
    new_sample = rng.normal(size=(5143,)).astype(np.float32)
    assert first_state is not None
    sample_scores = score_new_sample(new_sample, anchors, b_adr, first_state,
                                     {ch: int(data["positives"][ch].shape[1]) for ch in CHANNELS})
    np.savez(out_dir / "new_sample_scores.npz",
             features=new_sample, **{ch: sample_scores[ch] for ch in CHANNELS})
    finite = all(np.isfinite(np.asarray(sample_scores[ch])).all() for ch in CHANNELS)
    print(json.dumps({"out_dir": str(out_dir), "seeds": seeds, "rows": len(data["features"]),
                      "channels": list(mean_scores), "new_sample_finite": bool(finite)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
