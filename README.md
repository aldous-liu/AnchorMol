# AnchorMol

AnchorMol (anchor-guided multichannel pharmacological prediction from single-molecule chemical structure) ranks pharmacological labels across five phenotype channels (`atc`, `adr`, `indication`, `mechanism`, and `activity`) from a single small-molecule SMILES string. The released final model is `carry-10`, distributed as the full-development ten-seed ensemble `carry10_fulldev` (ten seeds of the frozen `drop_ln` architecture trained exclusively on the development split).

This repository contains **no raw training tables, no per-label ground-truth matrices, and no per-drug sealed-test predictions, labels, or sealed files**. For the 293-drug historical holdout, only offline-aggregated secondary metrics are shipped (`results/source/metrics_secondary_v2.json`, `results/table_carry10_main_results.csv`, and `results/table_holdout_q_strata.csv`). Frozen model parameters, fold anchors, and the ADR prior are distributed separately as GitHub Release `v1.0.0` attachments.

## Summary of main results

| Evaluation setting | Cohort size | Primary result (`AnchorMol` / `carry-10`) | Key details |
|---|---|---|---|
| Development 5-fold CV | `n = 1,368` (`666` scaffold groups) | `S_rank = 0.5233` | ATC `0.4957`, ADR `0.6183`, Ind `0.4182`, Mech `0.6827`, Act `0.4392` |
| 293 Historical Holdout (sealed) | `n = 293` (single locked run) | `S_rank = 0.4755` | Macro-5 nDCG `0.4870`, Macro-5 MAP `0.4225`, Row AUROC `0.8884`, Macro AUROC `0.7905` |
| DrugCentral External-All | `n = 2,313` (`1,409` groups) | `S_rank = 0.3298` | ATC `0.4695`, ADR `0.2030`, Ind `0.1917`, Mech `0.5894`, Act `0.3208` (Mech Row AUROC `0.9193`) |
| Pure-CPU Inference Throughput | `N = 1,000` molecules | `535.1 molecules/s` | `1.869 s` median batch (`796.7 ms` single query; `543.5–822.5 MB` cumulative peak RSS) |

## What this package does

Given a SMILES string and a PubChem 881-bit fingerprint, `anchormol-predict` produces an **uncalibrated ranking** across five pharmacological channels (2,203 frozen vocabulary labels in total):

| Channel | Target vocabulary | Vocabulary size | Default top-k |
|---|---|---:|---:|
| `atc` | ATC level-3 codes | 179 | 5 |
| `adr` | UMLS ADR concepts | 393 | 10 |
| `indication` | MeSH disease terms | 668 | 10 |
| `mechanism` | UniProt target IDs | 242 | 10 |
| `activity` | UniProt target IDs | 721 | 10 |

Each channel entry reports `label_id`, `label_name`, `rank`, the raw `logit`, and an uncalibrated logistic-transformed value (`calibrated: false`; never a calibrated probability). Predictions are paired with an **exploratory** per-channel structural-support score `q(c)` and development-derived three-band strata (Green / Yellow / Red). Specifically, `q(c)` is the Top-5 mean of the 4-block equal-weight average MKPA Tanimoto similarity between the query molecule and channel `c`'s positive reference drugs in the development set (`n = 1,368`). Cluster/fold exclusion is used only when deriving the development tertile thresholds and is **not** applied when scoring a new query; `q(c)` bands are exploratory structural-support strata rather than calibrated out-of-fold probabilities.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .

# Automatically download and verify frozen assets from GitHub Release v1.0.0
# (attachments: anchormol_v1.0_carry10_assets.tar.gz + anchormol_v1.0_carry10_assets.sha256)
python scripts/download_weights.py

# Run offline demo predictions
anchormol-predict --assets ./assets --input examples/demo_drugs.csv --output demo_predictions.json
```

A prebuilt pure-Python wheel (`anchormol-1.0.0-py3-none-any.whl`) is also attached to GitHub Release `v1.0.0` for direct `pip install` without cloning the source tree.

### Frozen asset download (GitHub Release `v1.0.0`)

Because the frozen checkpoints and fold anchors exceed Git's file-size limits, they are distributed as GitHub Release `v1.0.0` attachments:

- `anchormol_v1.0_carry10_assets.tar.gz` (`568,600,249 B`, SHA-256 `a75048d25d89ea9c3f0377f860d71af68c30b1a8eb0a000a8cc5589cbbadc75a`)
- `anchormol_v1.0_carry10_assets.sha256` (sidecar checksum file)

`python scripts/download_weights.py` requires **no manual `--url` or `--sha256`**: it resolves the GitHub Release `v1.0.0` URL from the cloned `git remote origin` (or `--repo` / `ANCHORMOL_GITHUB_REPO`), downloads the archive and checksum sidecar, verifies the exact byte count and SHA-256 against local `RELEASE_ARCHIVE.json`, validates every unpacked file against `ARTIFACTS_MANIFEST.json`, and atomically activates `./assets` with automatic rollback on failure.

Offline and override modes are also supported:

```bash
# Unpack a manually downloaded release archive offline (auto-verified via RELEASE_ARCHIVE.json)
python scripts/download_weights.py --local-archive /path/to/anchormol_v1.0_carry10_assets.tar.gz

# Point directly to an already verified assets directory
export ANCHORMOL_ASSETS=/path/to/anchormol_assets
anchormol-predict --check-assets
```

### Input format

Input CSV files require a `smiles` (or `canonical_smiles`) column, with optional `inchikey` and `pubchem_fp881_hex` columns. Exact reproduction requires the PubChem 881-bit fingerprint: provide it explicitly, supply a local cache, opt into public PubChem PUG REST lookup with `--allow-network`, or explicitly opt into degraded inference with `--allow-zero-pubchem-fallback`. The degraded mode zeros the `P` block, tags the row `ZERO_FALLBACK_DEGRADED`, and sets `q(c)` and bands to `null`; silent fallback is disabled.

`examples/demo_drugs.csv` illustrates both explicit-hex and cached inference, `examples/demo_drugs_fp881_cache.json` provides the InChIKey-keyed demo cache (pass `--fp881-cache examples/demo_drugs_fp881_cache.json` for fully offline execution), and `examples/demo_timings.json` records cold-start and steady-state CPU latency.

## Reproducing the reported tables

`results/` contains lightweight aggregate machine-readable tables only (no per-drug sealed predictions or labels):

- `table_carry10_main_results.csv`: offline-aggregated per-channel secondary metrics for `carry10_fulldev` on the 293-drug historical holdout (`S_rank = 0.4755`, Macro-5 nDCG `0.4870`, Macro-5 MAP `0.4225`, Row AUROC `0.8884`, Macro AUROC `0.7905`).
- `table_external_validation.csv`: DrugCentral independent external validation (`n = 2,313`) risk–coverage AURC by cohort; external ADR `ΔAURC = +0.01626289868764974` (`+0.016263`, mean risk slightly increases after confidence-based selection).
- `table_approval_year_strata.csv`: nested external dissimilarity cohorts (`External-All` `n = 2,313`, `External-Dissimilar` `T < 0.85` `n = 2,275`, `External-Dissimilar-070` `T < 0.70` `n = 2,048`) and `Retrospective Approval-Year Strata` (`≥2018` to `≥2023`).
- `table_simple_baselines.csv`: simple similarity (Morgan-r2 Tanimoto kNN `k = 1, 5, 10`) and frequency-prior baselines across Development 5-fold CV (`n = 1,368`), `External-All` (`n = 2,313`), and the 293 holdout (`kNN` on 293 marked `Not available` under the sealed no-rerun policy).
- `table_external_subset_ci.csv`: paired group-level bootstrap Δ`S_rank` contrasts (5,000 resamples, seed `1701`, unadjusted 95% percentile CIs) against `Unhashed MKL` and `MKPA-MKL` across `External-All` (`1,409` groups), `External-Dissimilar` (`1,389` groups), and `External-Dissimilar-070` (`1,301` groups); all six 95% CIs span zero.
- `table_holdout_q_strata.csv`: offline 293-holdout `q(c)` exploratory structural-support strata across all five channels (Green / Yellow / Red bands; ATC and Indication decline monotonically, whereas ADR is non-monotonic: Yellow `0.7073` > Green `0.5378` > Red `0.4550`).
- `data_curation_and_fit_summary.json`: exact ChEMBL-37 isolated pretraining funnel closure (`810,084 → 786,595 → 745,815 → 706,898 → 702,174 → 698,099` molecules across `1,255,798` rows and `2,519` targets; `X = 4,724`, `Y = 4,075`, `12` G-L3 overlap; used solely for evaluated GNN comparators, not locked AnchorMol) and exact comparator fit counts (`RF`: `1,275` channel-level fits = `255` passes; `CatBoost`: `325` fits = `65` passes; scaffold resplits: `2,550` fits = `510` passes).
- `run_provenance_summary.json`: read-path provenance confirming that sealed holdout predictions were read **offline for secondary aggregation only**, with no model forward pass, no holdout rerun, and no sealed-file rewrite.

Regenerate all tables in `results/` with:

```bash
python scripts/reproduce_tables.py
```

The 293-drug historical holdout structure test set was evaluated once with the locked full-development ten-seed model `carry10_fulldev` and permanently sealed thereafter; it is not a first-contact blind test. On that holdout, the sealed `unhash_mkl` arm is reported as an `as-run hybrid-denominator variant` (the registered version is `NOT_EVALUATED_UNDER_SEAL`). DrugCentral `eval_v2` independent external validation covers `n = 2,313` drugs (two `unhash_mkl` rows timed out; the `2,311` common-success subset point estimate is disclosed without any subset significance claim). Year subsets are `Retrospective Approval-Year Strata`; the external ADR `ΔAURC = +0.016263` indicates that mean risk slightly increases after confidence-based selection (exact value `+0.01626289868764974`).

## Package layout

```
src/anchormol/
  assets.py      asset resolution, manifest verification, sealed-test sentinels
  features.py    SMILES featurisation and strict PubChem 881-bit decoder
  model.py       frozen BTEnc/S3Model architecture and ten-seed scoring
  predict.py     fold merge, standardisation, ADR prior, and ensemble averaging
  qc.py          exploratory structural-support score q(c) and Green/Yellow/Red bands
  cli.py         anchormol-predict command-line entry point
scripts/
  download_weights.py    automatic GitHub Release asset download and SHA-256 verification
  reproduce_tables.py    regenerate all aggregate tables in results/
  train.py               reference training script (requires user-supplied data or --smoke)
  evaluate.py            reference evaluation script with paired group-level bootstrap
tests/
  test_contract.py             output schema, 881-bit encoding, and feature-width tests
  test_release_gates.py        isolated wheel install, seal sentinels, and manifest checks
  test_train_evaluate.py       training/evaluation pipeline and atomic asset rollback tests
  test_config_and_guards.py    config parsing, cross-process reload, and label-identity guards
LICENSE                  MIT License (source code)
LICENSE-WEIGHTS          Non-Commercial Academic Research Use Only (frozen weights & assets)
```

## Reproducibility and data-governance safeguards

- **Clean offline installation**: the distributed wheel installs offline into an isolated environment, and the demo runs end to end without network access or modifying input files.
- **Sealed-test sentinel**: if a `SEAL_MANIFEST.json` file is present, or any metadata file declares `single_run_consumed: true`, the CLI, Python API, and evaluation script exit **before** loading weights or creating an output directory. There is no override flag.
- **Manifest and vocabulary verification**: `ARTIFACTS_MANIFEST.json` pins every bundled asset by version, source, byte count, and SHA-256, and documents the status of non-bundled items (`pending_external_release`, `public_downloadable`, `omitted_or_restricted`). Deleted, tampered, reordered, or missing-column assets fail verification before inference.
- **Sealed holdout exclusion**: the five sealed files of the 293-drug historical holdout (`scores_test293.npz`, `results_293.json`, `score_meta.json`, `conformers.sdf`, `SEAL_MANIFEST.json`, `single_run_consumed=true`) and all per-drug sealed-test predictions and labels are excluded from this release; only offline-aggregated secondary metrics (`results/source/metrics_secondary_v2.json`, `results/table_carry10_main_results.csv`, `results/table_holdout_q_strata.csv`) and the read-path provenance summary are shipped.

## Scope, naming, and attribution

AnchorMol (`carry-10`) is an independent five-channel anchor-residual framework and is not a reimplementation of the DAPredict codebase. The comparison baseline `DAPredict` reported in the manuscript is a `DAPredict-inspired local adaptation` restricted to two channels (`ATC` and `ADR`) with `S_rank = null`, using a local Eq.(4) denominator of `2σ²h²` (a slower decay than the original `σ²h²`). If you use AnchorMol in academic work, please cite the accompanying manuscript.

## Licensing

AnchorMol separates source-code licensing from frozen model parameters:

- **Source code (`LICENSE`, MIT License)**: all source code under `src/anchormol/`, `scripts/`, `tests/`, configuration files, and documentation is licensed under the MIT License.
- **Frozen model weights and derived reference assets (`LICENSE-WEIGHTS`, Non-Commercial Academic Research Use Only)**: the frozen 10-seed `carry10_fulldev` weights, 25 frozen fold anchors, development ADR prior, vocabulary mappings, and optional development MKPA reference index distributed in `anchormol_v1.0_carry10_assets.tar.gz` are licensed separately under `LICENSE-WEIGHTS` for non-commercial academic research, peer review, and benchmarking only (**not for clinical or commercial use**).
- **Third-party upstream resources**: PubChem fingerprints and DrugCentral, ChEMBL, SIDER, DrugBank, CTD, WHO ATC, MeSH, UMLS, and UniProtKB identifiers remain subject to their respective upstream terms.

## Reproducibility scope and applicability boundaries

- **What is reproduced.** The released ten-seed ensemble, 25 frozen fold anchors, development ADR prior, and registered tokenisation reproduce the five-channel logits on CPU bit-for-bit against the frozen `carry_scores` pipeline (`max_abs_diff = 0.0` across 32 development drugs / 70,496 logits). All aggregate tables under `results/` are regenerated from `results/source/` by `scripts/reproduce_tables.py`, and the demo runs offline with the built-in cache.
- **What is not reproduced.** Re-evaluating the sealed 293-drug historical holdout (permanently sealed after a single locked run; its five sealed files and all per-drug sealed predictions and labels are excluded), full retraining from scratch (raw training tables and per-label ground-truth matrices are not distributed), and any metric requiring hidden labels.
- **Evidence classes.** (i) Development 5-fold scaffold-grouped CV (`n = 1,368`, `666` groups; AnchorMol `S_rank = 0.5233`); (ii) the 293-drug historical holdout structure test set, sealed after a single locked evaluation (`S_rank = 0.4755`, **not** a first-contact blind test); (iii) DrugCentral external validation (`n = 2,313` in `1,409` groups, AnchorMol `S_rank = 0.3298`; `2,311`-drug common-success sensitivity; external ADR `ΔAURC = +0.016263`); and (iv) descriptive `Retrospective Approval-Year Strata` (`≥2018` to `≥2023`, reported without significance claims).
- **Applicability.** Five-channel outputs are **uncalibrated rankings** (`calibrated: false`) intended as research hypotheses rather than calibrated probabilities or clinical/causal verdicts. `q(c)` is an **exploratory** development-derived structural-support score (cluster/fold-excluded development tertiles, non-OOF), and ADR bands are non-monotonic (`Yellow 0.7073 > Green 0.5378 > Red 0.4550`), confirming that ADR outputs serve only as ranking signals against the known ADR vocabulary rather than clinical safety cutoffs. Labels outside the 2,203 frozen vocabulary columns are unavailable by construction.
- **PubChem 881-bit dual encoding.** The external PUG REST `Fingerprint2D` payload is 111 bytes (222 hex characters), MSB-first within each byte, with bit 881 at `0x80` of the final byte and the low seven bits zero-padded. The model mapping is explicit: columns `0..879` follow the per-byte least-significant-bit order of the external payload (`column k -> external bit 8*(k//8) + 7 - (k%8)`), and column `880` carries external bit 881. Because historical payloads have final byte `0x00`, this mapping is bit-identical to the frozen little-endian decode on historical inputs while preserving bit 881. Explicit hex inputs, local cache entries, and saved PUG REST responses all use the same decoder; malformed payloads raise an error rather than being zero-filled.
