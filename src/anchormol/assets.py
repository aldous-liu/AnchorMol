"""Asset resolution, manifest verification and sealed-test sentinel checks."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional

import numpy as np

from .errors import AssetError, ManifestError, SealViolation

SEEDS = (20261113, 20261114, 20261115, 20261116, 20261117,
         20261118, 20261119, 20261120, 20261121, 20261122)
CHANNELS = ("atc", "adr", "indication", "mechanism", "activity")
STRUCT = ("atc", "indication", "mechanism", "activity")
ASSET_ENV = "ANCHORMOL_ASSETS"

REQUIRED_WEIGHTS = tuple(f"weights/carry10_fulldev_s{seed}.pt" for seed in SEEDS)
REQUIRED_ANCHORS = tuple(
    f"anchors/fold{fold}_{channel}.npz" for fold in range(5) for channel in CHANNELS
)
REQUIRED_META = (
    "meta/b_adr.npy",
    "meta/vdev_vocab_and_names.json",
    "meta/vdev_vocab_digest.json",
    "meta/confidence_thresholds.json",
)
OPTIONAL_META = ("meta/dev1368_mkpa_ref.npz",)
REQUIRED_ARTIFACTS = REQUIRED_WEIGHTS + REQUIRED_ANCHORS + REQUIRED_META


def resolve_assets_dir(explicit: Optional[str] = None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get(ASSET_ENV)
    if env:
        return Path(env).expanduser().resolve()
    for cand in (Path.cwd() / "assets", Path(__file__).resolve().parents[2] / "assets"):
        if cand.is_dir():
            return cand
    raise AssetError(
        "model assets not found; set ANCHORMOL_ASSETS, pass --assets, or run "
        "scripts/download_weights.py to populate ./assets"
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _single_run_true(payload) -> bool:
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key == "single_run_consumed" and value is True:
                return True
            if _single_run_true(value):
                return True
    elif isinstance(payload, list):
        return any(_single_run_true(item) for item in payload)
    return False


def detect_seal(assets_dir: Path) -> None:
    """Hard-fail *before* assets are loaded or output paths are created.

    The sentinel checks for either a sealed-test manifest file or a metadata file with
    ``single_run_consumed: true``.  Both are treated as a stop signal.
    """
    roots = {Path(assets_dir), Path(assets_dir).parent, Path.cwd()}
    for root in roots:
        manifest = root / "SEAL_MANIFEST.json"
        if manifest.exists():
            raise SealViolation(f"sealed-test manifest detected at {manifest}; refusing to run")
    meta_dir = Path(assets_dir) / "meta"
    if meta_dir.is_dir():
        for path in sorted(meta_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if _single_run_true(payload):
                raise SealViolation(
                    f"single_run_consumed=true detected in {path}; refusing to run"
                )


def load_metadata(assets_dir: Path) -> Dict[str, object]:
    meta = Path(assets_dir) / "meta"
    names_path = meta / "vdev_vocab_and_names.json"
    b_adr_path = meta / "b_adr.npy"
    conf_path = meta / "confidence_thresholds.json"
    for path in (names_path, b_adr_path, conf_path):
        if not path.exists():
            raise AssetError(f"required metadata asset missing: {path}")
    names = json.loads(names_path.read_text(encoding="utf-8"))
    b_adr = np.load(b_adr_path).astype(np.float32)
    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    channel_names = names.get("channels", {})
    for channel in CHANNELS:
        if channel not in channel_names:
            raise AssetError(f"metadata missing channel vocabulary: {channel}")
        ids = channel_names[channel].get("label_ids")
        if not isinstance(ids, list) or not ids:
            raise AssetError(f"metadata channel {channel} has no ordered label_ids")
        label_names = channel_names[channel].get("label_names")
        if not isinstance(label_names, list) or len(label_names) != len(ids):
            raise AssetError(
                f"metadata channel {channel} label_names must be a list of {len(ids)} display names"
            )
        if any(not isinstance(name, str) or not name.strip() for name in label_names):
            raise AssetError(f"metadata channel {channel} has an empty or non-string display name")
    if len(b_adr) != len(channel_names["adr"]["label_ids"]):
        raise AssetError("b_adr length does not match ADR vocabulary")
    return {"names": names, "b_adr": b_adr, "confidence": conf}


def vocab_digest(names: Mapping[str, object]) -> Dict[str, Dict[str, object]]:
    """Recompute the ordered-ID digest used by the frozen V_dev exports."""
    channels = names.get("channels", {})
    digest: Dict[str, Dict[str, object]] = {}
    for channel in CHANNELS:
        ids = list(channels[channel]["label_ids"])
        if len(ids) != len(set(ids)):
            raise AssetError(f"duplicate label_id in channel {channel}")
        digest[channel] = {
            "n": len(ids),
            "sha256": hashlib.sha256(json.dumps(ids).encode("utf-8")).hexdigest(),
        }
    return digest


def verify_vocab_digest(assets_dir: Path, names: Mapping[str, object]) -> Dict[str, Dict[str, object]]:
    """Compare the ordered label-ID digest against the shipped digest asset."""
    digest_path = Path(assets_dir) / "meta" / "vdev_vocab_digest.json"
    if not digest_path.exists():
        raise AssetError(f"missing vocabulary digest asset: {digest_path}")
    expected = json.loads(digest_path.read_text(encoding="utf-8"))
    actual = vocab_digest(names)
    if actual != expected:
        raise AssetError("vocabulary digest mismatch: shipped digest does not match label_ids")
    return actual


def load_dev_reference(assets_dir: Path) -> Optional[Dict[str, np.ndarray]]:
    path = Path(assets_dir) / "meta" / "dev1368_mkpa_ref.npz"
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=False)
    features = np.unpackbits(data["features_packed"], axis=1, bitorder="little")
    if features.shape[1] > 5143:
        features = features[:, :5143]
    masks = data["masks"].astype(bool)
    if features.shape[0] != masks.shape[0]:
        raise AssetError("dev reference features/masks row mismatch")
    return {"features": features.astype(np.float32), "masks": masks}


def load_weights(assets_dir: Path, seed: int) -> Mapping[str, object]:
    import torch

    path = Path(assets_dir) / "weights" / f"carry10_fulldev_s{seed}.pt"
    if not path.exists():
        raise AssetError(f"missing carry-10 weight checkpoint: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def load_anchor(assets_dir: Path, fold: int, channel: str) -> Mapping[str, np.ndarray]:
    path = Path(assets_dir) / "anchors" / f"fold{fold}_{channel}.npz"
    if not path.exists():
        raise AssetError(f"missing anchor file: {path}")
    return dict(np.load(path))


def _safe_relative(entry_path: str) -> bool:
    text = str(entry_path).replace("\\", "/")
    if text.startswith("/") or (len(text) > 1 and text[1] == ":"):
        return False
    parts = [part for part in text.split("/") if part]
    return bool(parts) and all(part not in ("..", ".") for part in parts)


def verify_manifest(assets_dir: Path, require_complete: bool = False) -> Dict[str, object]:
    """Verify the artifact manifest, and optionally the full required set.

    ``require_complete=True`` is what the release/downloader and the published
    package use: the manifest must cover the hard-coded required set
    (10 weights, 25 anchors, b_adr, vocab+names, vocab digest, thresholds);
    the optional dev q-reference may be absent.  Any bundled entry that is
    present is checked byte-for-byte, and the ordered label-ID digest is
    checked independently of English display names.
    """
    assets_dir = Path(assets_dir)
    manifest_path = assets_dir / "meta" / "ARTIFACTS_MANIFEST.json"
    if not manifest_path.exists():
        raise ManifestError(f"ARTIFACTS_MANIFEST.json not found at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("artifacts", [])
    if not isinstance(entries, list):
        raise ManifestError("ARTIFACTS_MANIFEST.json: 'artifacts' must be a list")
    problems: List[str] = []
    checked = 0
    seen: Dict[str, int] = {}
    if require_complete and not entries:
        problems.append("artifact manifest is empty")
    for entry in entries:
        if not isinstance(entry, dict):
            problems.append(f"artifact entry is not an object: {entry!r}")
            continue
        path = entry.get("path")
        for key in ("path", "version", "source", "availability"):
            if key not in entry:
                problems.append(f"artifact entry missing field {key}: {path}")
        if not isinstance(path, str) or not _safe_relative(path):
            problems.append(f"artifact path is not a safe relative path: {path!r}")
            continue
        if path in seen:
            problems.append(f"duplicate artifact path: {path}")
            continue
        seen[path] = seen.get(path, 0) + 1
        availability = entry.get("availability")
        if availability == "omitted_or_restricted":
            if not str(entry.get("reason", "")).strip():
                problems.append(f"omitted artifact lacks reason: {path}")
            if require_complete and path in REQUIRED_ARTIFACTS:
                problems.append(f"required artifact marked omitted: {path}")
            continue
        if availability != "bundled_verified":
            problems.append(f"unknown availability for {path}: {availability!r}")
            continue
        for key in ("bytes", "sha256"):
            if key not in entry:
                problems.append(f"bundled artifact missing field {key}: {path}")
        target = assets_dir / path
        if not target.is_file():
            if path in OPTIONAL_META:
                continue
            problems.append(f"missing bundled artifact: {path}")
            continue
        checked += 1
        try:
            size = target.stat().st_size
            if size != int(entry.get("bytes", -1)):
                problems.append(f"size mismatch for {path}: {size} != {entry.get('bytes')}")
            digest = sha256_file(target)
            if digest != entry.get("sha256"):
                problems.append(f"sha256 mismatch for {path}: {digest} != {entry.get('sha256')}")
        except (OSError, ValueError, TypeError) as exc:
            problems.append(f"cannot verify {path}: {exc}")
    if require_complete:
        for required in REQUIRED_ARTIFACTS:
            if required not in seen:
                problems.append(f"required artifact missing from manifest: {required}")
    # Ordered label-ID digest: independent of display names and of prediction
    # labels; a swapped/duplicated/edited ID must fail here.
    names_path = assets_dir / "meta" / "vdev_vocab_and_names.json"
    digest_path = assets_dir / "meta" / "vdev_vocab_digest.json"
    if names_path.exists() and digest_path.exists():
        try:
            names = json.loads(names_path.read_text(encoding="utf-8"))
            actual = vocab_digest(names)
            expected = json.loads(digest_path.read_text(encoding="utf-8"))
            if actual != expected:
                problems.append("ordered label-ID digest mismatch against vdev_vocab_digest.json")
        except (OSError, ValueError, KeyError) as exc:
            problems.append(f"cannot verify ordered label-ID digest: {exc}")
    if problems:
        raise ManifestError("; ".join(problems))
    return {
        "checked": checked,
        "artifacts": len(entries),
        "required": len(REQUIRED_ARTIFACTS),
        "required_present": sum(1 for path in REQUIRED_ARTIFACTS if path in seen),
        "optional_missing": [path for path in OPTIONAL_META if path not in seen],
    }
