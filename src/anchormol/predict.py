"""Prediction orchestration for AnchorMol."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from . import MODEL_VERSION, __version__
from .assets import (
    CHANNELS, SEEDS, STRUCT, detect_seal, load_anchor, load_dev_reference,
    load_metadata, load_weights, resolve_assets_dir, sha256_file, verify_manifest,
)
from .errors import AssetError, ConfigConflictError, InputError, PubChemFingerprintError
from .features import (
    build_feature_matrix, featurize_smiles, parse_pubchem_fp881,
    pug_base64_to_payload_hex,
)
from .model import build_model, forward_logits
from .qc import band_for, support_score

DEFAULT_TOP_K = {"atc": 5, "adr": 10, "indication": 10, "mechanism": 10, "activity": 10}
ZERO_PAYLOAD = "0" * 222


def _standardize_rows(z: np.ndarray) -> np.ndarray:
    mu = z.mean(axis=1, keepdims=True)
    sd = z.std(axis=1, keepdims=True)
    return ((z - mu) / np.maximum(sd, 1e-8)).astype(np.float32)


def compute_anchor_columns(
    features: np.ndarray,
    anchors: Mapping[str, Mapping[int, Mapping[str, np.ndarray]]],
    dims: Mapping[str, int],
) -> Dict[str, np.ndarray]:
    """Reproduce the frozen fold-merge standardisation for arbitrary rows."""
    n = features.shape[0]
    z: Dict[str, np.ndarray] = {}
    for ch in CHANNELS:
        v = int(dims[ch])
        z_folds = np.full((5, n, v), np.nan, dtype=np.float32)
        cover = np.zeros((5, v), dtype=bool)
        for fold in range(5):
            data = anchors[ch][fold]
            voc = np.asarray(data["vocab"], dtype=np.int64)
            acc = np.zeros((n, len(voc)), dtype=np.float64)
            cnt = np.zeros((n, len(voc)), dtype=np.float64)
            for k in range(3):
                w = np.asarray(data[f"model{k}_W"], dtype=np.float64)
                b = np.asarray(data[f"model{k}_b"], dtype=np.float64)
                good = np.asarray(data[f"model{k}_good"], dtype=bool)
                acc[:, good] += features @ w.T + b
                cnt[:, good] += 1
            acc = np.divide(acc, cnt, out=np.zeros_like(acc), where=cnt > 0)
            z_folds[fold][:, voc] = _standardize_rows(acc).astype(np.float32)
            cover[fold, voc] = True
        cov_cols = cover.any(axis=0)
        wide = np.zeros((n, v), dtype=np.float64)
        if cov_cols.any():
            wide[:, cov_cols] = np.nanmean(z_folds[:, :, cov_cols].astype(np.float64), axis=0)
        z[ch] = _standardize_rows(wide).astype(np.float32)
    return z


def _load_anchors(assets_dir: Path) -> Dict[str, Dict[int, Mapping[str, np.ndarray]]]:
    return {ch: {fold: load_anchor(assets_dir, fold, ch) for fold in range(5)} for ch in CHANNELS}


def _cache_lookup(cache: Mapping[str, str], inchikey: str, rdkit_version: str) -> Optional[str]:
    for key in (f"{inchikey}|{rdkit_version}", inchikey, f"{inchikey}|rdkit"):
        value = cache.get(key)
        if value:
            return str(value)
    return None


def _fetch_pubchem_881(inchikey: str) -> Optional[str]:
    import urllib.request

    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/"
        f"{inchikey}/property/Fingerprint2D/JSON"
    )
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:  # nosec - explicit opt-in
            data = json.loads(resp.read().decode("utf-8"))
        value = data["PropertyTable"]["Properties"][0]["Fingerprint2D"]
    except Exception:
        return None
    try:
        return pug_base64_to_payload_hex(str(value))
    except ValueError:
        return None


class AnchorMolPredictor:
    """Load the frozen carry-10 assets once; reuse all ten networks per call."""

    _instances: Dict[str, "AnchorMolPredictor"] = {}
    _configs: Dict[str, tuple] = {}

    def __init__(self, assets: Optional[str] = None, verify: bool = True,
                 pubchem_cache_path: Optional[str] = None,
                 num_threads: Optional[int] = None) -> None:
        self.assets_dir = resolve_assets_dir(assets)
        detect_seal(self.assets_dir)
        self.manifest = verify_manifest(self.assets_dir, require_complete=True) if verify else None
        self.num_threads = num_threads
        if num_threads is not None:
            import torch
            torch.set_num_threads(int(num_threads))
        meta = load_metadata(self.assets_dir)
        self.names: Dict[str, object] = meta["names"]
        self.b_adr = np.asarray(meta["b_adr"], dtype=np.float32)
        self.confidence = meta["confidence"]
        self.dims = {ch: len(self.names["channels"][ch]["label_ids"]) for ch in CHANNELS}
        self.anchors = _load_anchors(self.assets_dir)
        self.dev_ref = load_dev_reference(self.assets_dir)
        self.asset_version = sha256_file(self.assets_dir / "meta" / "ARTIFACTS_MANIFEST.json")
        self._cache = self._load_pubchem_cache(pubchem_cache_path)
        self._models = None
        self.model_build_count = 0
        self.weight_load_count = 0

    @classmethod
    def from_dir(cls, assets: str, verify: bool = True,
                 pubchem_cache_path: Optional[str] = None,
                 num_threads: Optional[int] = None) -> "AnchorMolPredictor":
        """Process-wide singleton per assets root with eager model loading.

        The full effective configuration participates in the cache key: calling
        from_dir() again for the same root with a different configuration raises
        ConfigConflictError instead of silently ignoring the new arguments.
        """
        key = str(Path(assets).expanduser().resolve())
        cache_path = str(Path(pubchem_cache_path).expanduser().resolve()) if pubchem_cache_path else None
        config = (bool(verify), cache_path, int(num_threads) if num_threads is not None else None)
        instance = cls._instances.get(key)
        if instance is not None:
            if cls._configs.get(key) != config:
                raise ConfigConflictError(
                    f"from_dir() configuration conflict for {key}: cached {cls._configs.get(key)} "
                    f"vs requested {config}"
                )
            return instance
        instance = cls(assets=key, verify=verify, pubchem_cache_path=pubchem_cache_path,
                       num_threads=num_threads)
        instance._ensure_models()  # eager: strict load before returning
        cls._instances[key] = instance
        cls._configs[key] = config
        return instance

    def _load_pubchem_cache(self, explicit_path: Optional[str]) -> Dict[str, str]:
        cache: Dict[str, str] = {}
        for path in (self.assets_dir / "meta" / "demo_fp881_cache.json",
                     Path(explicit_path) if explicit_path else None):
            if path is None or not Path(path).exists():
                continue
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            cache.update({str(k): str(v) for k, v in payload.items()})
        return cache

    def _ensure_models(self) -> List[object]:
        if self._models is None:
            models = []
            for seed in SEEDS:
                checkpoint = load_weights(self.assets_dir, seed)
                model = build_model(self.dims, len(self.b_adr))
                model.load_state_dict(checkpoint["state_dict"])
                model.eval()
                for parameter in model.parameters():
                    parameter.requires_grad_(False)
                models.append(model)
                self.weight_load_count += 1
            self._models = models
            self.model_build_count += 1
        return self._models

    def score_features(self, features: np.ndarray) -> Dict[str, np.ndarray]:
        """Average the ten seeded logits for an already-built 5,143-dim matrix."""
        features = np.asarray(features, dtype=np.float32)
        z = compute_anchor_columns(features, self.anchors, self.dims)
        n = features.shape[0]
        scores = {ch: np.zeros((n, self.dims[ch]), dtype=np.float32) for ch in CHANNELS}
        for model in self._ensure_models():
            part = forward_logits(model, features, z, self.b_adr)
            for ch in CHANNELS:
                scores[ch] += part[ch]
        for ch in CHANNELS:
            scores[ch] /= float(len(SEEDS))
        return scores

    def _resolve_pubchem(self, row: Mapping[str, object], inchikey: str,
                         allow_network: bool) -> tuple[str, str]:
        explicit = row.get("pubchem_fp881_hex")
        if explicit:
            if str(explicit).strip().lower() in ("", "nan", "none"):
                raise PubChemFingerprintError("empty explicit PubChem 881-bit fingerprint")
            return parse_pubchem_fp881(str(explicit)), "explicit"
        cached = _cache_lookup(self._cache, inchikey, "")
        if cached:
            return parse_pubchem_fp881(cached), "cache"
        if allow_network:
            payload = _fetch_pubchem_881(inchikey)
            if payload:
                return payload, "network"
        raise PubChemFingerprintError(
            f"no PubChem 881-bit fingerprint for {inchikey}: provide pubchem_fp881_hex, "
            "add a local cache entry, pass --allow-network, or explicitly opt in to "
            "--allow-zero-pubchem-fallback"
        )

    def _quality_block(self, features: np.ndarray, i: int, degraded: bool,
                       dev_missing: bool) -> Dict[str, object]:
        if degraded:
            return {
                "q": None, "q_bands": None, "atc_band": None,
                "q_unavailable_reason": "ZERO_FALLBACK_DEGRADED",
                "channel_qc": {ch: {"q": None, "band": None,
                                    "unavailable_reason": "ZERO_FALLBACK_DEGRADED"}
                               for ch in CHANNELS},
            }
        if dev_missing or self.dev_ref is None:
            return {
                "q": None, "q_bands": None, "atc_band": None,
                "q_unavailable_reason": "DEV_Q_REFERENCE_ASSET_MISSING",
                "channel_qc": {ch: {"q": None, "band": None,
                                    "unavailable_reason": "DEV_Q_REFERENCE_ASSET_MISSING"}
                               for ch in CHANNELS},
            }
        block: Dict[str, object] = {"q": None, "q_bands": {}, "atc_band": None, "channel_qc": {}}
        for ch in CHANNELS:
            q = float(support_score(features[i], self.dev_ref["features"],
                                    self.dev_ref["masks"], ch))
            _, band = band_for(q, ch, self.confidence)
            block["channel_qc"][ch] = {"q": q, "band": band, "unavailable_reason": None}
            block["q_bands"][ch] = band
            if ch == "atc":
                block["q"] = q
                block["atc_band"] = band
        block["q_definition"] = (
            "q = top-5 mean of the 4-block equal-weight average MKPA Tanimoto to "
            "dev positive references (per query-reference pair averaged over blocks, "
            "then top-5 over references); thresholds are cluster/fold-excluded dev "
            "calibration"
        )
        block["oof_calibration"] = False
        return block

    def predict(self, rows: Sequence[Mapping[str, object]], allow_network: bool = False,
                allow_zero_pubchem_fallback: bool = False,
                top_k: Optional[Mapping[str, int]] = None) -> List[Dict[str, object]]:
        top_k = dict(DEFAULT_TOP_K, **(top_k or {}))
        records: List[Dict[str, object]] = []
        statuses: List[str] = []
        for row in rows:
            smiles = row.get("canonical_smiles") or row.get("smiles")
            if not smiles:
                raise InputError("Each input row must include a 'smiles' or 'canonical_smiles' column")
            feats = featurize_smiles(str(smiles))
            given_key = row.get("inchikey")
            inchikey = str(given_key).strip() if given_key else str(feats["inchikey"])
            if given_key and inchikey != feats["inchikey"]:
                raise InputError(
                    f"SMILES/InChIKey mismatch: SMILES gives {feats['inchikey']}, "
                    f"input gives {inchikey}"
                )
            try:
                payload, status = self._resolve_pubchem(row, inchikey, allow_network)
            except PubChemFingerprintError:
                if not allow_zero_pubchem_fallback:
                    raise
                payload, status = ZERO_PAYLOAD, "ZERO_FALLBACK_DEGRADED"
            record = dict(feats)
            record["pubchem_fp881_hex"] = payload
            record["inchikey"] = inchikey
            records.append(record)
            statuses.append(status)

        features = build_feature_matrix(records)
        scores = self.score_features(features)
        results: List[Dict[str, object]] = []
        dev_missing = self.dev_ref is None
        for i, record in enumerate(records):
            degraded = statuses[i] == "ZERO_FALLBACK_DEGRADED"
            out: Dict[str, object] = {
                "model_version": MODEL_VERSION,
                "framework": "AnchorMol",
                "asset_version": self.asset_version,
                "canonical_smiles": record["canonical_smiles"],
                "inchikey": record["inchikey"],
                "pubchem_fp881_status": statuses[i],
                "predictions": {},
            }
            out.update(self._quality_block(features, i, degraded, dev_missing))
            for ch in CHANNELS:
                k = int(top_k[ch])
                order = np.argsort(-scores[ch][i], kind="stable")[:k]
                entries = []
                for rank, col in enumerate(order, start=1):
                    logit = float(scores[ch][i, col])
                    entries.append({
                        "label_id": self.names["channels"][ch]["label_ids"][int(col)],
                        "label_name": self.names["channels"][ch]["label_names"][int(col)],
                        "rank": rank,
                        "logit": round(logit, 6),
                        "sigmoid_score": round(float(1.0 / (1.0 + np.exp(-logit))), 6),
                        "calibrated": False,
                    })
                out["predictions"][ch] = entries
            results.append(out)
        return results

    predict_batch = predict


def load_input_rows(path: str) -> List[Dict[str, object]]:
    import csv

    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))
