"""Training, evaluation, eager predictor reuse, and asset rollback tests."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SRC = REPO / "src"
ASSETS = Path(os.environ.get("ANCHORMOL_ASSETS", REPO.parent / "release_github_assets")).resolve()
CHANNELS = ("atc", "adr", "indication", "mechanism", "activity")


def _load(name: str, path: Path):
    sys.path.insert(0, str(SRC))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clean_env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    return env


def _synthetic_dir(root: Path, rows: int = 12) -> Path:
    rng = np.random.default_rng(20261208)
    widths = {"atc": 4, "adr": 4, "indication": 3, "mechanism": 3, "activity": 3}
    data = root / "data"
    data.mkdir(parents=True)
    np.savez(data / "features.npz", features=rng.normal(size=(rows, 5143)).astype(np.float32))
    positives = {}
    for ch in CHANNELS:
        y = np.zeros((rows, widths[ch]), dtype=bool)
        for i in range(rows):
            y[i, i % widths[ch]] = True
            if i % 3 == 0:
                y[i, (i + 1) % widths[ch]] = True
        positives[ch] = y
    np.savez(data / "positives.npz", **positives)
    (data / "split.csv").write_text("cid,fold\n" + "".join(f"cid-{i},{i % 5}\n" for i in range(rows)),
                                    encoding="utf-8")
    vocab = {"channels": {ch: {"label_ids": [f"{ch}-{j}" for j in range(widths[ch])]} for ch in CHANNELS}}
    (data / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    return data


def test_rare_labels_and_export_are_finite(tmp_path):
    train = _load("anchormol_train_script", REPO / "scripts" / "train.py")
    rng = np.random.default_rng(0)
    rows = 10
    features = rng.normal(size=(rows, 5143)).astype(np.float32)
    widths = {"atc": 5, "adr": 4, "indication": 3, "mechanism": 3, "activity": 3}
    positives = {ch: np.zeros((rows, widths[ch]), dtype=bool) for ch in CHANNELS}
    # atc label 4 never positive in any inner fold; atc label 3 only in one row of fold 0
    positives["atc"][0, 3] = True
    positives["atc"][2, 0] = True
    positives["adr"][1, 0] = True
    positives["indication"][3, 1] = True
    positives["mechanism"][4, 2] = True
    positives["activity"][5, 0] = True
    folds = np.arange(rows) % 5
    vocab = {ch: [f"{ch}-{i}" for i in range(widths[ch])] for ch in CHANNELS}
    anchors = train.build_anchors(features, positives, folds, vocab)
    for ch in CHANNELS:
        assert np.isfinite(anchors[ch]["z"]).all()
        for f in range(5):
            for w in anchors[ch]["fold_models"][f]["W"]:
                assert np.isfinite(np.asarray(w)).all()
    train.export_anchors(anchors, tmp_path / "anchors")
    for ch in CHANNELS:
        with np.load(tmp_path / "anchors" / f"fold0_{ch}.npz") as handle:
            for key in ("vocab", "model0_W", "model0_b", "model0_good"):
                assert key in handle.files
            assert np.isfinite(handle["model0_W"]).all()


def test_train_evaluate_chain_and_guards(tmp_path):
    data = _synthetic_dir(tmp_path)
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "train.py"), "--data-dir", str(data),
         "--out-dir", str(out), "--seeds", "20261113", "--epochs", "2", "--folds", "5"],
        capture_output=True, text=True, env=_clean_env(), cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert (out / "scores.npz").exists() and (out / "eval_data.npz").exists()
    with np.load(out / "scores.npz") as handle:
        assert handle["cids"].shape[0] == 12
        for ch in CHANNELS:
            assert np.isfinite(handle[ch]).all()
    with np.load(out / "new_sample_scores.npz") as handle:
        for ch in CHANNELS:
            assert np.isfinite(handle[ch]).all()

    def run_eval(scores: Path, out_path: Path, scores_b: Path | None = None):
        args = [sys.executable, str(REPO / "scripts" / "evaluate.py"), "--assets", str(ASSETS),
                "--data", str(out / "eval_data.npz"), "--scores", str(scores), "--out", str(out_path),
                "--bootstrap-iterations", "200"]
        if scores_b is not None:
            args += ["--scores-b", str(scores_b)]
        return subprocess.run(args, capture_output=True, text=True, env=_clean_env(), cwd=tmp_path)

    same = run_eval(out / "scores.npz", tmp_path / "eval_same.json", out / "scores.npz")
    assert same.returncode == 0, same.stderr[-2000:]
    payload = json.loads((tmp_path / "eval_same.json").read_text(encoding="utf-8"))
    assert payload["s_rank_status"] == "OK"
    assert payload["delta_s_rank"] == 0.0
    assert payload["bootstrap"]["ci95"] == [0.0, 0.0]
    assert payload["bootstrap"]["n_valid_boot"] == 200

    # missing channel -> s_rank unavailable but the CLI still succeeds
    with np.load(out / "scores.npz") as handle:
        partial = {k: handle[k] for k in handle.files if k != "adr"}
    np.savez(tmp_path / "scores_missing.npz", **partial)
    missing = run_eval(tmp_path / "scores_missing.npz", tmp_path / "eval_missing.json")
    assert missing.returncode == 0, missing.stderr[-2000:]
    payload = json.loads((tmp_path / "eval_missing.json").read_text(encoding="utf-8"))
    assert payload["s_rank"] is None and payload["missing_channels"] == ["adr"]

    # scores without cids must be rejected
    with np.load(out / "scores.npz") as handle:
        no_cids = {k: handle[k] for k in handle.files if k != "cids"}
    np.savez(tmp_path / "scores_nocids.npz", **no_cids)
    rejected = run_eval(tmp_path / "scores_nocids.npz", tmp_path / "eval_nocids.json")
    assert rejected.returncode != 0
    assert not (tmp_path / "eval_nocids.json").exists()

    # hand-checked nDCG / S_rank
    evaluate = _load("anchormol_evaluate_script", REPO / "scripts" / "evaluate.py")
    assert evaluate.ndcg_at_k(np.array([2.0, 1.0, 0.0]), np.array([False, False, True]), 2) == 0.0
    assert evaluate.ndcg_at_k(np.array([2.0, 1.0, 0.0]), np.array([False, False, True]), 3) == 0.5
    assert evaluate.s_rank({"atc": 1.0, "adr": 1.0, "indication": 1.0,
                            "mechanism": 1.0, "activity": 1.0}) == 1.0


def test_from_dir_eager_and_config_conflict():
    sys.path.insert(0, str(SRC))
    from anchormol.errors import ConfigConflictError
    from anchormol.predict import AnchorMolPredictor

    first = AnchorMolPredictor.from_dir(str(ASSETS))
    assert first.model_build_count == 1
    assert first.weight_load_count == 10
    assert AnchorMolPredictor.from_dir(str(ASSETS)) is first
    with pytest.raises(ConfigConflictError):
        AnchorMolPredictor.from_dir(str(ASSETS), num_threads=2)


def test_download_weights_rollback(tmp_path):
    dw = _load("anchormol_download_script", REPO / "scripts" / "download_weights.py")
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "new.txt").write_text("new", encoding="utf-8")
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "old.txt").write_text("old", encoding="utf-8")
    real_replace = dw.os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if Path(dst) == assets and Path(src).name == "assets.stage":
            raise OSError("simulated failure")
        return real_replace(src, dst)

    dw.os.replace = flaky
    try:
        with pytest.raises(OSError):
            dw._activate(prepared, assets)
    finally:
        dw.os.replace = real_replace
    assert (assets / "old.txt").read_text(encoding="utf-8") == "old"
    assert not (tmp_path / "assets.bak").exists()
    assert not (tmp_path / "assets.stage").exists()
