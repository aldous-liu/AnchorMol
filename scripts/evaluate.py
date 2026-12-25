#!/usr/bin/env python3
"""Evaluate frozen AnchorMol predictions with the registered ranking metrics.

The seal sentinel is checked before any data, weight, or output file is
accessed, for the asset root and for every input-data root (``--data``,
``--scores`` and ``--scores-b`` may live in different directories).  Per-channel
nDCG@K (ATC@5, other channels @10) and the carry-10 S_rank are computed over
aligned drug rows; when a second score file is given, the official paired
group-level bootstrap (shared resampling indices across arms and channels, 5000
draws, seed 1701, 95% and 99% percentiles) reports the paired ΔS_rank and the number of
draws where all five channels are jointly valid.

Both score files must carry the ordered label identity of every channel they
provide (``vocab__<channel>`` written by ``train.py``, or the equivalent
``label_ids_<channel>``).  The evaluator refuses to compare arms whose ordered
label IDs differ from the truth file, so a same-width column permutation can
never be reported as a model difference.  When a truth channel has no positive
label for any drug, its metric and the overall S_rank / ΔS_rank are written as
JSON ``null`` (never bare ``NaN``) and the common valid bootstrap count is 0.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

CHANNELS = ("atc", "adr", "indication", "mechanism", "activity")
TOP_K = {"atc": 5, "adr": 10, "indication": 10, "mechanism": 10, "activity": 10}
SRANK_WEIGHTS = {"atc": 1.0, "adr": 1.0, "indication": 1.0, "mechanism": 0.5, "activity": 0.5}
WEIGHT_SUM = 4.0


def ndcg_at_k(scores: np.ndarray, positives: np.ndarray, k: int) -> float:
    n_rel = int(positives.sum())
    if n_rel == 0:
        return float("nan")
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")[:k]
    hits = positives[order]
    dcg = float(np.sum(1.0 / np.log2(np.flatnonzero(hits) + 2.0)))
    ideal = float(np.sum(1.0 / np.log2(np.arange(min(k, n_rel)) + 2.0)))
    return dcg / ideal if ideal > 0 else float("nan")


def per_drug_ndcg(scores: np.ndarray, positives: np.ndarray, k: int) -> np.ndarray:
    n = int(np.asarray(scores).shape[0])
    return np.asarray([ndcg_at_k(np.asarray(scores)[i], np.asarray(positives)[i], k) for i in range(n)],
                      dtype=np.float64)


def macro(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def s_rank(per_channel: dict) -> float:
    total = 0.0
    for ch in CHANNELS:
        value = per_channel.get(ch, float("nan"))
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return float("nan")
        total += SRANK_WEIGHTS[ch] * float(value)
    return total / WEIGHT_SUM


def clean_number(value):
    """JSON-safe number: non-finite values become ``null`` (never bare NaN)."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _load(npz_path: Path) -> dict:
    with np.load(npz_path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def _require_cids(payload: dict, name: str) -> np.ndarray:
    if "cids" not in payload:
        raise SystemExit(f"{name} has no cids array; cannot align arms")
    return np.asarray(payload["cids"]).astype(str)


def _arm_label_ids(arm: dict, channel: str) -> np.ndarray | None:
    for key in (f"vocab__{channel}", f"label_ids_{channel}"):
        if key in arm:
            return np.asarray(arm[key]).astype(str)
    return None


def _check_channels(data: dict, arm: dict, arm_name: str) -> dict:
    """Return per-channel aligned matrices, or raise SystemExit on misalignment.

    The truth file must carry each channel's ordered label IDs; every arm that
    provides a channel must carry the same ordered IDs.  Missing IDs, width
    mismatches and same-width order mismatches are hard errors.
    """
    out = {}
    n = len(np.asarray(data["cids"]))
    for ch in CHANNELS:
        key = f"positives_{ch}"
        if key not in data or ch not in arm:
            continue
        positives = np.asarray(data[key], dtype=bool)
        matrix = np.asarray(arm[ch], dtype=np.float64)
        ids_key = f"label_ids_{ch}"
        if ids_key not in data:
            raise SystemExit(f"{arm_name}:{ch} truth has no ordered label_ids; refusing to compare without column identity")
        ids = np.asarray(data[ids_key]).astype(str)
        if positives.shape[1] != ids.size:
            raise SystemExit(f"{arm_name}:{ch} truth positives width does not match ordered label_ids")
        if positives.shape[0] != n or matrix.shape[0] != n:
            raise SystemExit(f"{arm_name}:{ch} rows do not match data cids")
        if matrix.shape[1] != ids.size:
            raise SystemExit(f"{arm_name}:{ch} label columns do not match ordered label_ids")
        arm_ids = _arm_label_ids(arm, ch)
        if arm_ids is None:
            raise SystemExit(f"{arm_name}:{ch} score file has no ordered label IDs (vocab__{ch})")
        if not np.array_equal(ids, arm_ids):
            raise SystemExit(f"{arm_name}:{ch} label order differs from the truth label_ids")
        out[ch] = (matrix, positives)
    return out


def _shared_group_bootstrap(nd_a: dict, nd_b: dict, groups: np.ndarray,
                            iterations: int, seed: int) -> dict:
    keys = sorted(set(str(g) for g in groups))
    rows = [np.flatnonzero(groups.astype(str) == key) for key in keys]
    rng = np.random.default_rng(seed)
    deltas = []
    valid = 0
    for _ in range(max(0, iterations)):
        picks = rng.integers(0, len(keys), len(keys))
        index = np.concatenate([rows[int(k)] for k in picks])
        contribution = 0.0
        ok = True
        for ch in CHANNELS:
            a = macro(nd_a[ch][index])
            b = macro(nd_b[ch][index])
            if math.isnan(a) or math.isnan(b):
                ok = False
                break
            contribution += SRANK_WEIGHTS[ch] * (a - b)
        if not ok:
            continue
        valid += 1
        deltas.append(contribution / WEIGHT_SUM)
    if valid >= 2:
        arr = np.asarray(deltas, dtype=np.float64)
        ci95 = [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
        ci99 = [float(np.percentile(arr, 0.5)), float(np.percentile(arr, 99.5))]
    else:
        ci95 = [None, None]
        ci99 = [None, None]
    return {"iterations": int(iterations), "seed": int(seed), "groups": len(keys),
            "n_valid_boot": int(valid), "ci95": [clean_number(v) for v in ci95],
            "ci99": [clean_number(v) for v in ci99],
            "ci95_low": clean_number(ci95[0]), "ci95_high": clean_number(ci95[1]),
            "ci99_low": clean_number(ci99[0]), "ci99_high": clean_number(ci99[1])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", default=None, help="assets directory (seal sentinel is checked first)")
    parser.add_argument("--data", help="NPZ with cids, groups, positives_<channel>, label_ids_<channel>")
    parser.add_argument("--scores", help="NPZ with cids and one matrix per channel")
    parser.add_argument("--scores-b", dest="scores_b", default=None,
                        help="optional second arm for the paired bootstrap")
    parser.add_argument("--out", default=None)
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1701)
    args = parser.parse_args(argv)

    # Seal sentinel first, before any data/weights/output access.  Check the
    # asset root and every actual input-data root: they may be different dirs.
    from anchormol.assets import detect_seal, resolve_assets_dir

    assets_root = resolve_assets_dir(args.assets)
    detect_seal(assets_root)
    if args.data:
        detect_seal(Path(args.data).expanduser().resolve().parent)
    if args.scores:
        detect_seal(Path(args.scores).expanduser().resolve().parent)
    if args.scores_b:
        detect_seal(Path(args.scores_b).expanduser().resolve().parent)

    if not args.data or not args.scores:
        raise SystemExit("--data and --scores are required (after the seal check)")
    data = _load(Path(args.data))
    cids = _require_cids(data, "--data")
    if "groups" not in data:
        raise SystemExit("--data must contain groups (group identity per drug) for the paired bootstrap")
    groups = np.asarray(data["groups"]).astype(str)
    if groups.shape[0] != cids.shape[0]:
        raise SystemExit("groups length does not match cids")
    arm_a = _load(Path(args.scores))
    arm_a_cids = _require_cids(arm_a, "--scores")
    if not np.array_equal(cids, arm_a_cids):
        raise SystemExit("--scores cids are not aligned with --data cids")
    checked_a = _check_channels(data, arm_a, "A")
    missing = [ch for ch in CHANNELS if ch not in checked_a]
    nd_a = {ch: per_drug_ndcg(*checked_a[ch], TOP_K[ch]) for ch in checked_a}
    per_a = {ch: macro(nd_a[ch]) for ch in CHANNELS if ch in nd_a}
    s_rank_a = s_rank(per_a) if not missing else float("nan")

    payload = {
        "n_drugs": int(len(cids)),
        "per_channel_ndcg": {ch: clean_number(per_a.get(ch)) for ch in CHANNELS},
        "s_rank": clean_number(s_rank_a),
        "s_rank_status": "OK" if clean_number(s_rank_a) is not None and not missing else "UNAVAILABLE",
        "missing_channels": missing,
        "top_k": TOP_K,
        "bootstrap": None,
        "n_valid_boot": 0 if clean_number(s_rank_a) is None else None,
    }

    if args.scores_b:
        arm_b = _load(Path(args.scores_b))
        b_cids = _require_cids(arm_b, "--scores-b")
        if not np.array_equal(cids, b_cids):
            raise SystemExit("--scores-b cids are not aligned with --data cids")
        checked_b = _check_channels(data, arm_b, "B")
        missing = [ch for ch in CHANNELS if ch not in checked_a or ch not in checked_b]
        nd_b = {ch: per_drug_ndcg(*checked_b[ch], TOP_K[ch]) for ch in checked_b}
        per_b = {ch: macro(nd_b[ch]) for ch in CHANNELS if ch in nd_b}
        raw_a = s_rank(per_a) if not missing else float("nan")
        raw_b = s_rank(per_b) if not missing else float("nan")
        point = raw_a - raw_b if not missing else float("nan")
        if missing:
            boot = {"iterations": int(args.bootstrap_iterations), "seed": int(args.seed),
                    "groups": int(len(set(groups))), "n_valid_boot": 0,
                    "ci95": [None, None], "ci99": [None, None],
                    "ci95_low": None, "ci95_high": None,
                    "ci99_low": None, "ci99_high": None}
        else:
            boot = _shared_group_bootstrap(nd_a, nd_b, groups, args.bootstrap_iterations, args.seed)
        payload.update({
            "s_rank_a": clean_number(raw_a), "s_rank_b": clean_number(raw_b),
            "delta_s_rank": clean_number(point),
            "delta_s_rank_status": "OK" if clean_number(point) is not None else "UNAVAILABLE",
            "bootstrap": boot,
            "n_valid_boot": boot["n_valid_boot"],
        })

    text = json.dumps(payload, indent=2, allow_nan=False)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
