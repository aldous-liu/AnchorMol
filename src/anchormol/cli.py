"""Command-line entry point for AnchorMol inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import FRAMEWORK, MODEL_VERSION, __version__
from .errors import AnchorMolError, InputError, SealViolation
from .predict import DEFAULT_TOP_K, AnchorMolPredictor, load_input_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anchormol-predict",
        description="AnchorMol (anchor-guided multichannel pharmacological prediction from single-molecule chemical structure) "
        "frozen carry-10 inference.",
    )
    parser.add_argument("--input", help="CSV with smiles/canonical_smiles (+ optional inchikey, pubchem_fp881_hex)")
    parser.add_argument("--output", help="write JSON output to this path (default: stdout)")
    parser.add_argument("--assets", help="assets directory (default: ANCHORMOL_ASSETS or ./assets)")
    parser.add_argument("--fp881-cache", dest="fp881_cache",
                        help="optional JSON cache {inchikey or inchikey|rdkit: payload hex}")
    parser.add_argument("--top-k-atc", type=int, default=DEFAULT_TOP_K["atc"])
    parser.add_argument("--top-k-other", type=int, default=DEFAULT_TOP_K["adr"])
    parser.add_argument("--allow-network", action="store_true",
                        help="allow optional PubChem PUG REST lookups (default: off)")
    parser.add_argument("--allow-zero-pubchem-fallback", action="store_true",
                        help="explicitly opt into degraded zero PubChem fallback")
    parser.add_argument("--check-assets", action="store_true",
                        help="verify the full asset manifest and exit")
    parser.add_argument("--version", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.version:
        print(f"{__version__} ({FRAMEWORK} {MODEL_VERSION})")
        return 0
    try:
        from .assets import detect_seal, resolve_assets_dir, verify_manifest

        assets_dir = resolve_assets_dir(args.assets)
        # Sealed-test sentinel: fail before loading assets or creating outputs.
        detect_seal(assets_dir)
        if args.check_assets:
            report = verify_manifest(assets_dir, require_complete=True)
            print(json.dumps(report, indent=2))
            return 0
        if not args.input:
            raise InputError("--input is required unless --check-assets is used")
        top_k = {ch: args.top_k_atc if ch == "atc" else args.top_k_other for ch in DEFAULT_TOP_K}
        predictor = AnchorMolPredictor(assets=str(assets_dir), pubchem_cache_path=args.fp881_cache)
        rows = load_input_rows(args.input)
        predictions = predictor.predict(
            rows,
            allow_network=args.allow_network,
            allow_zero_pubchem_fallback=args.allow_zero_pubchem_fallback,
            top_k=top_k,
        )
        payload = {
            "framework": FRAMEWORK,
            "model_version": MODEL_VERSION,
            "n_input": len(rows),
            "predictions": predictions,
        }
        text = json.dumps(payload, indent=2, ensure_ascii=False)
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
        return 0
    except SealViolation as exc:
        print(f"SEAL_VIOLATION: {exc}", file=sys.stderr)
        return 2
    except AnchorMolError as exc:
        print(f"ANCHORMOL_ERROR: {exc}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
