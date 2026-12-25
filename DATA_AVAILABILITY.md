# Data availability

This repository contains **documentation, code, demo inputs, and aggregate evaluation tables only**. Model parameters and frozen fold anchors are distributed as GitHub Release `v1.0.0` attachments (`anchormol_v1.0_carry10_assets.tar.gz` and `anchormol_v1.0_carry10_assets.sha256.txt`). This release contains **no raw training tables, no per-label ground-truth matrices, and no per-drug sealed-test predictions, labels, or sealed files**. For the 293-drug historical holdout, the repository ships **only offline-aggregated secondary metrics** (`results/source/metrics_secondary_v2.json`, `results/table_carry10_main_results.csv`, and `results/table_holdout_q_strata.csv`).

## Repository contents (Code: MIT `LICENSE`)

- source code (`src/anchormol/`, `scripts/`, `tests/`)
- documentation (`README.md`, `DATA_AVAILABILITY.md`, `LICENSE`, `LICENSE-WEIGHTS`, environment files)
- lightweight aggregate tables (`results/`), including offline-aggregated secondary metrics on the 293-drug historical holdout (`results/source/metrics_secondary_v2.json`, `results/table_carry10_main_results.csv`, `results/table_holdout_q_strata.csv`), external-validation cohorts (`table_external_validation.csv`, `table_approval_year_strata.csv`, `table_external_subset_ci.csv`), simple similarity/prior baselines (`table_simple_baselines.csv`), and curation/comparator fit summaries (`data_curation_and_fit_summary.json`)
- holdout read-path provenance summary (`results/run_provenance_summary.json`)
- built-in demo inputs and cache (`examples/demo_drugs.csv`, `examples/demo_drugs_fp881_cache.json`)
- `ARTIFACTS_MANIFEST.json` and `RELEASE_ARCHIVE.json` at the repository root (the asset-directory copy of `ARTIFACTS_MANIFEST.json` remains under `assets/meta/`)

## GitHub Release `v1.0.0` attachments (Weights & Assets: `LICENSE-WEIGHTS`, Research-Only)

`anchormol_v1.0_carry10_assets.tar.gz` + `anchormol_v1.0_carry10_assets.sha256.txt` (downloaded and verified automatically by `python scripts/download_weights.py`; see `RELEASE_ARCHIVE.json` for the authoritative byte count `568,600,249 B` and SHA-256 `a75048d25d89ea9c3f0377f860d71af68c30b1a8eb0a000a8cc5589cbbadc75a`), containing:

- 10 frozen ensemble checkpoints (`carry10_fulldev_s20261113.pt` … `s20261122.pt`)
- 25 frozen fold anchors (`fold0..4_{atc,adr,indication,mechanism,activity}.npz`), whitelisted to `vocab`, `model{0,1,2}_{W,b,good}` and byte-pinned by SHA-256
- ADR prior (`b_adr.npy`, 393 float32 values derived from the development split)
- vocabulary IDs and English display names (`vdev_vocab_and_names.json`) and vocabulary digest (`vdev_vocab_digest.json`)
- exploratory `q(c)` structural-support threshold table (`confidence_thresholds.json`, development-derived cluster/fold-excluded tertiles, non-OOF)
- development MKPA reference fingerprints (`dev1368_mkpa_ref.npz`): 1,368 × 5,143 packed MKPA bits plus 1,368 × 5 per-channel positive boolean masks. This is a training-derived **optional** `q(c)` asset governed by `LICENSE-WEIGHTS` (non-commercial research use only). When absent, the core five-channel uncalibrated rankings still run normally and only `q(c)` and the exploratory bands return `null`.
- demo cache copy (`meta/demo_fp881_cache.json`)
- `ARTIFACTS_MANIFEST.json` (asset-directory copy)

## Not bundled

- **The 293-drug historical holdout structure test set** (evaluated once with the locked full-development ten-seed model `carry10_fulldev` and permanently sealed thereafter; not a first-contact blind test). Its five sealed files and all per-drug sealed-test predictions and labels remain excluded and sealed (`single_run_consumed=true`); only offline-aggregated secondary metrics are shipped under `results/`. The release sentinel refuses to run if a sealed manifest is present.
- Training structures, per-drug labels, scaffold/identity splits, and hidden test labels. The released anchors support inference but not full retraining.
- External reference databases (ChEMBL, DrugCentral, MeSH, SIDER, CTD, UniProtKB, PubChem). Users must obtain them under their original upstream licenses.
- Optional PubChem 881-bit fingerprints for arbitrary molecules. The package accepts explicit hex payloads, a local cache, or an opt-in PUG REST lookup. No offline PubChem FP881 generator is shipped, and the decoder is strict.

## Reproducibility statement

All reported metrics in `results/` are regenerated from the offline-aggregated source files in `results/source/` (excluding per-drug sealed predictions, labels, and sealed files). Sealed predictions were read offline for secondary aggregation only, never recomputed. CPU-to-CPU equivalence of the release inference path against the frozen `carry_scores` implementation has been verified (`max_abs_diff = 0.0` across 32 development drugs / 70,496 logits).
