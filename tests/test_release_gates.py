"""Release verification gates for the AnchorMol package."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ASSETS = Path(os.environ.get("ANCHORMOL_ASSETS", REPO.parent / "release_github_assets")).resolve()
DEMO = REPO / "examples" / "demo_drugs.csv"
CHANNELS = ("atc", "adr", "indication", "mechanism", "activity")


def _venv_python(env_dir: Path) -> Path:
    for candidate in (env_dir / "bin" / "python", env_dir / "Scripts" / "python.exe"):
        if candidate.exists():
            return candidate
    raise AssertionError(f"venv python not found under {env_dir}")


def _venv_script(env_dir: Path, name: str) -> Path:
    for candidate in (env_dir / "bin" / name, env_dir / "Scripts" / f"{name}.exe"):
        if candidate.exists():
            return candidate
    raise AssertionError(f"venv script {name} not found under {env_dir}")


def _copy_assets_skeleton(target: Path) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    for sub in ("anchors", "weights", "meta"):
        (target / sub).mkdir(exist_ok=True)
        for entry in (ASSETS / sub).iterdir():
            if entry.is_file():
                (target / sub / entry.name).symlink_to(entry)
    return target


def _materialize(path: Path) -> Path:
    """Replace a symlink with a private copy so tests never write through to real assets."""
    data = path.read_bytes()
    path.unlink()
    path.write_bytes(data)
    return path


def _clean_env() -> dict:
    env = dict(os.environ)
    for key in ("PYTHONPATH", "ANCHORMOL_ASSETS"):
        env.pop(key, None)
    return env


def _synthetic_npz(root: Path) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    cids = np.asarray([f"cid-{i}" for i in range(4)])
    data = {"cids": cids, "groups": cids}
    scores = {"cids": cids}
    for ch in CHANNELS:
        data[f"positives_{ch}"] = rng.random((4, 5)) < 0.4
        data[f"label_ids_{ch}"] = np.asarray([f"{ch}-{j}" for j in range(5)])
        scores[ch] = rng.normal(size=(4, 5)).astype(np.float32)
    data_path = root / "data.npz"
    scores_path = root / "scores.npz"
    np.savez(data_path, **data)
    np.savez(scores_path, **scores)
    return data_path, scores_path


def _refresh_manifest_entry(assets: Path, relative: str) -> None:
    """Recompute one synthetic manifest entry after a deliberate test edit."""
    import hashlib
    manifest_path = _materialize(Path(assets) / "meta" / "ARTIFACTS_MANIFEST.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target = Path(assets) / relative
    for entry in manifest["artifacts"]:
        if entry.get("path") == relative:
            entry["bytes"] = target.stat().st_size
            entry["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_isolated_wheel_install_and_demo(tmp_path):
    wheel_dir = tmp_path / "dist"
    wheel_dir.mkdir()
    subprocess.run([sys.executable, "-m", "pip", "wheel", str(REPO), "--no-deps",
                    "--no-build-isolation", "-w", str(wheel_dir)],
                   check=True, capture_output=True, text=True)
    wheels = sorted(wheel_dir.glob("anchormol-*.whl"))
    assert wheels, "wheel build produced no wheel"
    env_dir = tmp_path / "venv"
    venv.EnvBuilder(with_pip=True, system_site_packages=True).create(env_dir)
    python = _venv_python(env_dir)
    subprocess.run([str(python), "-m", "pip", "install", "--no-deps", "--force-reinstall", str(wheels[0])],
                   check=True, capture_output=True, text=True)
    probe = subprocess.run([str(python), "-c", "import anchormol,sys;print(anchormol.__file__)"],
                           check=True, capture_output=True, text=True, env=_clean_env())
    assert str(env_dir) in probe.stdout
    config = subprocess.run([str(python), "-c",
                             "from importlib.resources import files;"
                             "print(files('anchormol').joinpath('configs/carry10_default.yaml').exists())"],
                            check=True, capture_output=True, text=True, env=_clean_env())
    assert config.stdout.strip() == "True"
    assets = _copy_assets_skeleton(tmp_path / "assets")
    out = tmp_path / "out.json"
    subprocess.run([str(_venv_script(env_dir, "anchormol-predict")), "--input", str(DEMO),
                    "--assets", str(assets), "--output", str(out)],
                   check=True, capture_output=True, text=True, env=_clean_env(), cwd=tmp_path)
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["framework"] == "AnchorMol"
    assert payload["model_version"] == "carry10_fulldev"
    assert len(payload["predictions"]) == 2


def _cli(args, cwd, env=None):
    e = _clean_env()
    e["PYTHONPATH"] = str(REPO / "src")
    return subprocess.run([sys.executable, "-m", "anchormol.cli", *args],
                          capture_output=True, text=True, env=e, cwd=cwd)


def _run_probe(assets, cwd):
    probe = "\n".join([
        "import sys",
        "sys.path.insert(0, sys.argv[1])",
        "from anchormol.predict import AnchorMolPredictor",
        "from anchormol.errors import SealViolation",
        "try:",
        "    AnchorMolPredictor(assets=sys.argv[2])",
        "except SealViolation:",
        "    sys.exit(7)",
        "sys.exit(0)",
    ])
    return subprocess.run([sys.executable, "-c", probe, str(REPO / "src"), str(assets)],
                          capture_output=True, text=True, env=_clean_env(), cwd=cwd)


def test_seal_sentinels_all_entrypoints(tmp_path):
    for sentinel in ("manifest", "single_run"):
        case = tmp_path / sentinel
        case.mkdir()
        assets = _copy_assets_skeleton(case / "assets")
        if sentinel == "manifest":
            (assets / "SEAL_MANIFEST.json").write_text(json.dumps({"single_run_consumed": True}), encoding="utf-8")
        else:
            (assets / "meta" / "single_run_consumed.json").write_text(
                json.dumps({"single_run_consumed": True}), encoding="utf-8")
        data_dir = case / "data"
        data_path, scores_path = _synthetic_npz(data_dir)
        before = {p.name for p in data_dir.iterdir()}
        out = case / "eval.json"
        rc = _cli(["--input", str(DEMO), "--assets", str(assets), "--output", str(case / "out.json")], case).returncode
        assert rc != 0 and not (case / "out.json").exists()
        proc = _run_probe(assets, case)
        assert proc.returncode == 7, (proc.returncode, proc.stderr[-800:], proc.stdout[-400:])
        rc = subprocess.run([sys.executable, str(REPO / "scripts" / "evaluate.py"), "--assets", str(assets),
                             "--data", str(data_path), "--scores", str(scores_path), "--out", str(out)],
                            capture_output=True, text=True,
                            env={**_clean_env(), "PYTHONPATH": str(REPO / "src")}, cwd=case).returncode
        assert rc != 0 and not out.exists()
        assert {p.name for p in data_dir.iterdir()} == before


def test_manifest_and_entry_negatives(tmp_path):
    sys.path.insert(0, str(REPO / "src"))
    from anchormol.assets import ManifestError, verify_manifest
    from anchormol.errors import AssetError
    from anchormol.predict import AnchorMolPredictor

    assets = _copy_assets_skeleton(tmp_path / "assets")
    report = verify_manifest(assets, require_complete=True)
    assert report["checked"] >= 40

    # empty manifest -> entry-level failure (from_dir default strict)
    empty = _copy_assets_skeleton(tmp_path / "empty")
    empty_manifest = _materialize(empty / "meta" / "ARTIFACTS_MANIFEST.json")
    empty_manifest.write_text(json.dumps({"artifacts": []}), encoding="utf-8")
    with pytest.raises(ManifestError):
        AnchorMolPredictor.from_dir(str(empty))

    # same-width label ID reorder -> digest mismatch, blocked at entry
    reorder = _copy_assets_skeleton(tmp_path / "reorder")
    names = _materialize(reorder / "meta" / "vdev_vocab_and_names.json")
    payload = json.loads(names.read_text(encoding="utf-8"))
    ids = payload["channels"]["atc"]["label_ids"]
    ids[0], ids[1] = ids[1], ids[0]
    names.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ManifestError):
        AnchorMolPredictor.from_dir(str(reorder))

    # display names swapped but ordered label IDs unchanged -> allowed
    names_swap = _copy_assets_skeleton(tmp_path / "names_swap")
    names = _materialize(names_swap / "meta" / "vdev_vocab_and_names.json")
    payload = json.loads(names.read_text(encoding="utf-8"))
    names_list = payload["channels"]["atc"]["label_names"]
    names_list[0], names_list[1] = names_list[1], names_list[0]
    names.write_text(json.dumps(payload), encoding="utf-8")
    # a legitimate regeneration updates the manifest size/sha for the names file;
    # ordered IDs and therefore the ID digest stay untouched.
    import hashlib
    manifest_path = _materialize(names_swap / "meta" / "ARTIFACTS_MANIFEST.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["artifacts"]:
        if entry.get("path") == "meta/vdev_vocab_and_names.json":
            entry["bytes"] = names.stat().st_size
            entry["sha256"] = hashlib.sha256(names.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    verify_manifest(names_swap, require_complete=True)
    AnchorMolPredictor.from_dir(str(names_swap))

    # display-name negatives: missing and truncated label_names.  The synthetic
    # manifest entry SHA-256 is recomputed so file integrity passes and the
    # failure is the entry-level display-name validation itself.
    for variant in ("missing", "truncated"):
        case = tmp_path / f"names_{variant}"
        assets_case = _copy_assets_skeleton(case / "assets")
        names = _materialize(assets_case / "meta" / "vdev_vocab_and_names.json")
        payload = json.loads(names.read_text(encoding="utf-8"))
        if variant == "missing":
            del payload["channels"]["atc"]["label_names"]
        else:
            payload["channels"]["atc"]["label_names"] = payload["channels"]["atc"]["label_names"][:-1]
        names.write_text(json.dumps(payload), encoding="utf-8")
        _refresh_manifest_entry(assets_case, "meta/vdev_vocab_and_names.json")
        verify_manifest(assets_case, require_complete=True)
        with pytest.raises(AssetError, match="label_names"):
            AnchorMolPredictor.from_dir(str(assets_case))

    # tampered small metadata file (replace the symlink first, never write through it)
    tamper = _copy_assets_skeleton(tmp_path / "tamper")
    meta = _materialize(tamper / "meta" / "b_adr.npy")
    data = bytearray(meta.read_bytes())
    data[0] ^= 0xFF
    meta.write_bytes(bytes(data))
    with pytest.raises(ManifestError):
        verify_manifest(tamper, require_complete=True)

    # missing required anchor
    missing = _copy_assets_skeleton(tmp_path / "missing")
    anchor = sorted((missing / "anchors").glob("*.npz"))[0]
    anchor.unlink()
    with pytest.raises(ManifestError):
        verify_manifest(missing, require_complete=True)

    # optional dev reference: missing is fine
    optional = _copy_assets_skeleton(tmp_path / "optional")
    (optional / "meta" / "dev1368_mkpa_ref.npz").unlink()
    verify_manifest(optional, require_complete=True)

    # evaluate: same-width ordered label IDs reordered in one arm must be rejected
    case = tmp_path / "eval_mismatch"
    data_dir = case / "data"
    data_dir.mkdir(parents=True)
    data_path, scores_path = _synthetic_npz(data_dir)
    with np.load(scores_path) as handle:
        arm = {k: handle[k] for k in handle.files}
    arm["label_ids_atc"] = np.asarray([f"atc-{j}" for j in range(5)])[::-1].copy()
    np.savez(scores_path, **arm)
    rc = subprocess.run([sys.executable, str(REPO / "scripts" / "evaluate.py"), "--assets", str(assets),
                         "--data", str(data_path), "--scores", str(scores_path), "--out", str(case / "eval.json")],
                        capture_output=True, text=True,
                        env={**_clean_env(), "PYTHONPATH": str(REPO / "src")}, cwd=case).returncode
    assert rc != 0

    # vocab digest independent of display names
    digest = json.loads((ASSETS / "meta" / "vdev_vocab_digest.json").read_text(encoding="utf-8"))
    assert {"atc", "adr", "indication", "mechanism", "activity"} <= set(digest)
    assert all("sha256" in entry for entry in digest.values())
