"""Contract tests for the AnchorMol release package."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ASSETS = Path(os.environ.get("ANCHORMOL_ASSETS", REPO.parent / "release_github_assets")).resolve()
CACHE = ASSETS / "meta" / "demo_fp881_cache.json"
DEMO = REPO / "examples" / "demo_drugs.csv"

sys.path.insert(0, str(REPO / "src"))
from anchormol.errors import InputError, PubChemFingerprintError  # noqa: E402
from anchormol.features import (  # noqa: E402
    PUBCHEM_BITS,
    PUBCHEM_PAYLOAD_BYTES,
    build_feature_matrix,
    external_bit_to_model_column,
    model_bits_to_pubchem_payload,
    model_column_to_external_bit,
    parse_pubchem_fp881,
    pubchem_payload_to_model_bits,
    pug_base64_to_payload_hex,
)
from anchormol.predict import AnchorMolPredictor  # noqa: E402


def _payload_with_bit(e: int) -> bytes:
    raw = bytearray(PUBCHEM_PAYLOAD_BYTES)
    raw[e // 8] |= 0x80 >> (e % 8)
    return bytes(raw)


def _model_with_bit(k: int) -> np.ndarray:
    bits = np.zeros(PUBCHEM_BITS, dtype=np.uint8)
    bits[k] = 1
    return bits


def _assets_skeleton(target: Path) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    for sub in ("anchors", "weights", "meta"):
        (target / sub).mkdir(exist_ok=True)
        for entry in (ASSETS / sub).iterdir():
            if entry.is_file():
                (target / sub / entry.name).symlink_to(entry)
    return target


@pytest.fixture(scope="module")
def predictor():
    return AnchorMolPredictor(assets=str(ASSETS))


def test_fp881_single_bits_external(predictor):
    for e in (0, 7, 8, 880):
        raw = _payload_with_bit(e)
        bits = pubchem_payload_to_model_bits(raw)
        assert bits.sum() == 1
        if e == 880:
            assert bits[880] == 1
        else:
            assert bits[external_bit_to_model_column(e)] == 1
        assert model_bits_to_pubchem_payload(bits) == raw.hex()


def test_fp881_single_bits_model_space(predictor):
    for k in (0, 7, 8, 880):
        bits = _model_with_bit(k)
        raw = bytes.fromhex(model_bits_to_pubchem_payload(bits))
        assert len(raw) == PUBCHEM_PAYLOAD_BYTES
        assert raw[-1] in (0, 0x80)
        back = pubchem_payload_to_model_bits(raw)
        assert np.array_equal(bits, back)
        if k < 880:
            assert model_column_to_external_bit(k) == external_bit_to_model_column(k)


def test_fp881_three_paths():
    rng = np.random.default_rng(7)
    for _ in range(20):
        bits = rng.integers(0, 2, PUBCHEM_BITS).astype(np.uint8)
        raw = bytes.fromhex(model_bits_to_pubchem_payload(bits))
        explicit = raw.hex()
        assert np.array_equal(pubchem_payload_to_model_bits(bytes.fromhex(parse_pubchem_fp881(explicit))), bits)
        # cached payload path
        assert np.array_equal(pubchem_payload_to_model_bits(bytes.fromhex(explicit)), bits)
        # saved PUG REST response: 4-byte big-endian length header + payload
        import base64
        pug = (PUBCHEM_BITS.to_bytes(4, "big") + raw)
        encoded = base64.b64encode(pug).decode("ascii")
        decoded_hex = pug_base64_to_payload_hex(encoded)
        assert np.array_equal(pubchem_payload_to_model_bits(bytes.fromhex(decoded_hex)), bits)


def test_fp881_rejects_bad_payloads():
    with pytest.raises(ValueError):
        parse_pubchem_fp881("00" * 110)
    bad = bytearray(_payload_with_bit(880))
    bad[-1] |= 0x40
    with pytest.raises(ValueError):
        parse_pubchem_fp881(bytes(bad).hex())
    with pytest.raises(ValueError):
        parse_pubchem_fp881("zz" * 111)


def test_pubchem_fingerprint_required(predictor):
    rows = [{"smiles": "CCO", "inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"}]
    with pytest.raises(PubChemFingerprintError):
        predictor.predict(rows, allow_network=False)


def test_cache_and_zero_fallback(tmp_path, predictor):
    rows = [{"smiles": "CCO", "inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"},
            {"smiles": "CCO", "inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"}]
    out = predictor.predict(rows, allow_zero_pubchem_fallback=True)
    assert out[0]["pubchem_fp881_status"] == "ZERO_FALLBACK_DEGRADED"
    assert out[0]["q"] is None and out[0]["q_bands"] is None
    assert all(v["q"] is None and v["band"] is None for v in out[0]["channel_qc"].values())
    # explicit cache
    cache = tmp_path / "cache.json"
    payload = json.loads(CACHE.read_text(encoding="utf-8"))
    value = next(iter(payload.values()))
    cache.write_text(json.dumps({"LFQSCWFLJHTTHZ-UHFFFAOYSA-N": value}), encoding="utf-8")
    pred = AnchorMolPredictor(assets=str(ASSETS), pubchem_cache_path=str(cache))
    cached = pred.predict([{"smiles": "CCO", "inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"}])
    assert cached[0]["pubchem_fp881_status"] == "cache"


def test_zero_fallback_q_nulls(predictor):
    rows = [{"smiles": "CCO", "inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"}]
    out = predictor.predict(rows, allow_zero_pubchem_fallback=True)[0]
    assert out["q"] is None
    assert out["q_bands"] is None
    assert out["atc_band"] is None
    for entry in out["predictions"].values():
        assert len({item["rank"] for item in entry}) == len(entry)


def test_schema_and_rank(predictor):
    rows = [{"smiles": "CCO"}]
    out = predictor.predict(rows, allow_zero_pubchem_fallback=True)
    assert out[0]["framework"] == "AnchorMol"
    assert out[0]["model_version"] == "carry10_fulldev"
    assert set(out[0]["predictions"]) == {"atc", "adr", "indication", "mechanism", "activity"}
    for ch, items in out[0]["predictions"].items():
        assert items, ch
        assert [i["rank"] for i in items] == list(range(1, len(items) + 1))
        assert all(i["calibrated"] is False for i in items)


def test_custom_top_k(predictor):
    rows = [{"smiles": "CCO"}]
    out = predictor.predict(rows, allow_zero_pubchem_fallback=True,
                            top_k={"atc": 2, "adr": 3, "indication": 1, "mechanism": 1, "activity": 1})
    assert len(out[0]["predictions"]["atc"]) == 2
    assert len(out[0]["predictions"]["adr"]) == 3


def test_missing_optional_dev_reference(tmp_path):
    assets = _assets_skeleton(tmp_path / "assets")
    (assets / "meta" / "dev1368_mkpa_ref.npz").unlink()
    pred = AnchorMolPredictor(assets=str(assets))
    out = pred.predict([{"smiles": "CCO"}], allow_zero_pubchem_fallback=True)[0]
    assert out["q"] is None
    assert out["q_unavailable_reason"] or out["channel_qc"]["atc"]["unavailable_reason"]
    assert out["predictions"]["atc"]


def test_smiles_inchikey_mismatch():
    rows = [{"smiles": "CCO", "inchikey": "HXWLAJVUJSVENX-HZMVEIRTSA-N"}]
    with pytest.raises(InputError):
        AnchorMolPredictor(assets=str(ASSETS)).predict(
            rows, allow_zero_pubchem_fallback=True,
            top_k={"atc": 1, "adr": 1, "indication": 1, "mechanism": 1, "activity": 1})


def test_train_smoke(tmp_path):
    out = tmp_path / "smoke"
    subprocess.run([sys.executable, str(REPO / "scripts" / "train.py"), "--smoke",
                    "--out-dir", str(out), "--epochs", "1"],
                   check=True, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    assert (out / "scores.npz").exists()
    assert list(out.glob("carry_*.pt"))
    saved = np.load(out / "scores.npz", allow_pickle=False)
    assert set(saved.files) >= {"atc", "adr", "indication", "mechanism", "activity"}


def test_adr_detach_zero_encoder_grad():
    import torch
    from anchormol.model import build_model
    widths = {"atc": 5, "adr": 4, "indication": 3, "mechanism": 2, "activity": 6}
    model = build_model(widths, widths["adr"])
    x = torch.randn(4, 5143)
    z = {ch: torch.randn(4, widths[ch]) for ch in widths}
    zh = model.bottleneck(x)
    logits = model.adr(zh.detach())
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.rand_like(logits))
    loss.backward()
    encoder_norm = sum(float(p.grad.abs().sum()) for p in model.enc.parameters() if p.grad is not None)
    assert encoder_norm == 0.0


def test_persistent_models_and_single_vs_batch():
    pred = AnchorMolPredictor(assets=str(ASSETS))
    rows = [{"smiles": "CCO", "inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"}]
    first = pred.predict(rows, allow_zero_pubchem_fallback=True)
    builds, loads = pred.model_build_count, pred.weight_load_count
    assert builds == 1 and loads == 10
    second = pred.predict(rows, allow_zero_pubchem_fallback=True)
    assert pred.model_build_count == builds
    assert pred.weight_load_count == loads
    batch = pred.predict(rows + [{"smiles": "CCO"}], allow_zero_pubchem_fallback=True)
    assert len(second) == 1 and len(batch) == 2
    for ch in ("atc", "adr", "indication", "mechanism", "activity"):
        for a, b in zip(first[0]["predictions"][ch], batch[0]["predictions"][ch]):
            assert abs(a["logit"] - b["logit"]) <= 2e-6
    assert first[0]["q"] == batch[0]["q"]
