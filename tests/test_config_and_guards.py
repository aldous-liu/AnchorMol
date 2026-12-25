"""Config parsing, cross-process reload, label-identity, null-JSON, and seal-guard tests."""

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
SCRIPTS = REPO / "scripts"
ASSETS = Path(os.environ.get("ANCHORMOL_ASSETS", REPO.parent / "release_github_assets")).resolve()
CHANNELS = ("atc", "adr", "indication", "mechanism", "activity")


def _load(name: str, path: Path):
    sys.path.insert(0, str(SRC))
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    env.pop("ANCHORMOL_ASSETS", None)
    return env


def _synthetic(root: Path, zero_channel: str | None = None) -> tuple[Path, Path]:
    rng = np.random.default_rng(11)
    root.mkdir(parents=True, exist_ok=True)
    n = 6
    cids = np.asarray([f"cid-{i}" for i in range(n)])
    data = {"cids": cids, "groups": np.asarray([f"g-{i % 3}" for i in range(n)])}
    scores = {"cids": cids.copy()}
    for ch in CHANNELS:
        positives = rng.random((n, 4)) < 0.4
        if ch == zero_channel:
            positives[:] = False
        label_ids = np.asarray([f"{ch}-{j}" for j in range(4)])
        data[f"positives_{ch}"] = positives
        data[f"label_ids_{ch}"] = label_ids
        scores[ch] = rng.normal(size=(n, 4)).astype(np.float32)
        scores[f"vocab__{ch}"] = label_ids.copy()
    data_path = root / "data.npz"
    scores_path = root / "scores.npz"
    np.savez(data_path, **data)
    np.savez(scores_path, **scores)
    return data_path, scores_path


def _run_eval(cwd: Path, data: Path, scores: Path, scores_b: Path | None = None,
              out: Path | None = None) -> subprocess.CompletedProcess:
    args = [sys.executable, str(SCRIPTS / "evaluate.py"), "--assets", str(ASSETS),
            "--data", str(data), "--scores", str(scores), "--bootstrap-iterations", "200"]
    if scores_b is not None:
        args += ["--scores-b", str(scores_b)]
    if out is not None:
        args += ["--out", str(out)]
    return subprocess.run(args, capture_output=True, text=True, env=_env(), cwd=cwd)


def test_load_config_fallback_reads_all_ten_seeds(tmp_path, monkeypatch):
    train = _load("anchormol_train_cfg_script", SCRIPTS / "train.py")
    config = SRC / "anchormol" / "configs" / "carry10_default.yaml"
    monkeypatch.setitem(sys.modules, "yaml", None)  # simulate an environment without PyYAML
    cfg = train.load_config(config)
    assert cfg["seeds"] == list(range(20261113, 20261123))
    assert cfg["folds"] == 5 and cfg["models_per_fold"] == 3
    with pytest.raises(SystemExit):
        train.load_config(tmp_path / "does_not_exist.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("seeds: [1, 2\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        train.load_config(bad)


def test_train_cross_process_reload(tmp_path):
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / "train.py"), "--smoke", "--out-dir", str(out),
         "--seeds", "20261113", "--epochs", "2"],
        capture_output=True, text=True, env=_env(), cwd=tmp_path, timeout=900,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    with np.load(out / "scores.npz", allow_pickle=False) as handle:
        for ch in CHANNELS:
            assert f"vocab__{ch}" in handle.files
            assert np.isfinite(handle[ch]).all()
    assert (out / "b_adr.npy").is_file()
    probe = tmp_path / "probe.py"
    probe.write_text(PROBE_CODE, encoding="utf-8")
    fresh = subprocess.run(
        [sys.executable, str(probe), str(out), "20261113", str(SCRIPTS)],
        capture_output=True, text=True, env=_env(), cwd=tmp_path, timeout=900,
    )
    assert fresh.returncode == 0, fresh.stderr[-3000:]
    report = json.loads(fresh.stdout.strip().splitlines()[-1])
    for ch in CHANNELS:
        assert report[ch]["finite"] is True
        assert report[ch]["max_abs_diff"] <= 1e-6


PROBE_CODE = '''
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, sys.argv[3])
import train as tr

out = Path(sys.argv[1])
seed = int(sys.argv[2])
meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
dims = {ch: int(meta["channels"][ch]["n_labels"]) for ch in tr.CHANNELS}
anchors = tr.load_exported_anchors(out / "anchors", dims)
b_adr = np.load(out / "b_adr.npy")
checkpoint = torch.load(out / f"carry_{seed}.pt", map_location="cpu", weights_only=False)
reference = np.load(out / "new_sample_scores.npz")
scores = tr.score_new_sample(reference["features"], anchors, b_adr,
                             checkpoint["state_dict"], checkpoint["widths"])
print(json.dumps({ch: {"max_abs_diff": float(np.max(np.abs(scores[ch] - reference[ch]))),
                       "finite": bool(np.isfinite(scores[ch]).all())} for ch in tr.CHANNELS}))
'''


def test_evaluate_label_identity_guards(tmp_path):
    data_dir = tmp_path / "data"
    data_path, scores_path = _synthetic(data_dir)

    same = _run_eval(tmp_path, data_path, scores_path, scores_path, tmp_path / "same.json")
    assert same.returncode == 0, same.stderr[-2000:]
    payload = json.loads((tmp_path / "same.json").read_text(encoding="utf-8"))
    assert payload["delta_s_rank"] == 0.0

    # B arm: swap ATC columns AND their ordered label IDs -> hard error
    with np.load(scores_path, allow_pickle=False) as handle:
        arm = {key: handle[key] for key in handle.files}
    arm["atc"] = arm["atc"][:, [1, 0, 2, 3]]
    arm["vocab__atc"] = arm["vocab__atc"][[1, 0, 2, 3]]
    swapped = data_dir / "scores_swapped.npz"
    np.savez(swapped, **arm)
    rejected = _run_eval(tmp_path, data_path, scores_path, swapped, tmp_path / "swapped.json")
    assert rejected.returncode != 0
    assert not (tmp_path / "swapped.json").exists()

    # B arm: same-width scores but no ordered label IDs -> hard error
    without = {key: value for key, value in arm.items() if key != "vocab__atc"}
    np.savez(data_dir / "scores_no_ids.npz", **without)
    rejected = _run_eval(tmp_path, data_path, scores_path, data_dir / "scores_no_ids.npz",
                         tmp_path / "no_ids.json")
    assert rejected.returncode != 0

    # truth without ordered label IDs -> hard error even for a single arm
    with np.load(data_path, allow_pickle=False) as handle:
        truth = {key: handle[key] for key in handle.files}
    del truth["label_ids_atc"]
    np.savez(data_dir / "data_no_ids.npz", **truth)
    rejected = _run_eval(tmp_path, data_dir / "data_no_ids.npz", scores_path, None,
                         tmp_path / "truth_no_ids.json")
    assert rejected.returncode != 0


def test_evaluate_all_zero_channel_writes_null_json(tmp_path):
    data_dir = tmp_path / "zero"
    data_path, scores_path = _synthetic(data_dir, zero_channel="activity")
    out = tmp_path / "zero.json"
    proc = _run_eval(tmp_path, data_path, scores_path, scores_path, out)
    assert proc.returncode == 0, proc.stderr[-3000:]
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["per_channel_ndcg"]["activity"] is None
    assert payload["s_rank"] is None
    assert payload["s_rank_status"] == "UNAVAILABLE"
    assert payload["delta_s_rank"] is None
    assert payload["delta_s_rank_status"] == "UNAVAILABLE"
    assert payload["bootstrap"]["n_valid_boot"] == 0
    assert payload["bootstrap"]["ci95"] == [None, None]
    assert payload["n_valid_boot"] == 0
    text = out.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text


def test_scores_b_seal_guard_before_data_load(tmp_path):
    data_dir = tmp_path / "data"
    data_path, scores_path = _synthetic(data_dir)
    for sentinel in ("manifest", "single_run"):
        case = tmp_path / sentinel
        case.mkdir()
        b_dir = case / "scores_b"
        b_dir.mkdir()
        np.savez(b_dir / "scores_b.npz", **dict(np.load(scores_path, allow_pickle=False)))
        if sentinel == "manifest":
            (b_dir / "SEAL_MANIFEST.json").write_text(
                json.dumps({"single_run_consumed": True}), encoding="utf-8")
        else:
            (b_dir / "meta").mkdir()
            (b_dir / "meta" / "single_run_consumed.json").write_text(
                json.dumps({"single_run_consumed": True}), encoding="utf-8")
        out = case / "eval.json"
        proc = _run_eval(case, data_path, scores_path, b_dir / "scores_b.npz", out)
        assert proc.returncode != 0
        assert not out.exists()
        lowered = (proc.stderr + proc.stdout).lower()
        assert "seal" in lowered or "single_run" in lowered

    # in-process: the guard fires before any np.load call and before --out exists
    evaluate = _load("anchormol_eval_guard_script", SCRIPTS / "evaluate.py")
    from anchormol.errors import SealViolation

    seal_scores = tmp_path / "manifest" / "scores_b" / "scores_b.npz"
    never = tmp_path / "never.json"
    calls = {"n": 0}
    real_load = np.load

    def counted(*args, **kwargs):
        calls["n"] += 1
        return real_load(*args, **kwargs)

    np.load = counted
    try:
        with pytest.raises(SealViolation):
            evaluate.main(["--assets", str(ASSETS), "--data", str(data_path),
                           "--scores", str(scores_path), "--scores-b", str(seal_scores),
                           "--out", str(never)])
    finally:
        np.load = real_load
    assert calls["n"] == 0
    assert not never.exists()
