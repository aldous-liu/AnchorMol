#!/usr/bin/env python
"""Regenerate the lightweight aggregate tables shipped in results/.

Inputs (aggregate-only; per-drug sealed predictions, labels, and sealed files are NOT included):
  results/source/metrics_secondary_v2.json      (offline-aggregated secondary metrics on the 293 holdout)
  results/source/external_eval_v2_trimmed.json  (DrugCentral external validation summaries)
  results/source/holdout_read_provenance.json   (sealed holdout read-path provenance)
  results/source/supplementary_summary.json     (simple baselines, subset CIs, q(c) strata, curation & fit counts)

Outputs:
  table_carry10_main_results.csv
  table_external_validation.csv
  table_approval_year_strata.csv
  run_provenance_summary.json
  table_simple_baselines.csv
  table_external_subset_ci.csv
  table_holdout_q_strata.csv
  data_curation_and_fit_summary.json
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "results"
SRC = OUT / "source"
CHANNELS = ("atc", "adr", "indication", "mechanism", "activity")


def write_csv(path: Path, rows, fields) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    metrics = json.loads((SRC / "metrics_secondary_v2.json").read_text(encoding="utf-8"))
    arm = metrics["arms"]["carry10_fulldev"]
    rows = []
    for ch in CHANNELS:
        for metric, value in arm[ch].items():
            rows.append({"channel": ch, "metric": metric, "value": value})
    for metric, value in arm.get("macro5", {}).items():
        rows.append({"channel": "macro5", "metric": metric, "value": value})
    write_csv(OUT / "table_carry10_main_results.csv", rows, ["channel", "metric", "value"])

    ext = json.loads((SRC / "external_eval_v2_trimmed.json").read_text(encoding="utf-8"))
    cohorts = ext["cohorts"]

    def stratum(cohort: str):
        if cohort.startswith("Prospective-"):
            return "retrospective_approval_year", "Retrospective Approval-Year Strata"
        return "external_validation", "External Validation"

    rows = []
    for cohort, payload in cohorts.items():
        st, st_label = stratum(cohort)
        for ch, values in (payload.get("aurc") or {}).items():
            rows.append({"cohort": cohort, "stratum_type": st, "stratum_label": st_label,
                         "n": cohorts[cohort]["n"], "channel": ch,
                         "aurc": values.get("aurc"), "no_selection": values.get("no_selection"),
                         "delta": values.get("delta")})
    write_csv(OUT / "table_external_validation.csv", rows,
              ["cohort", "stratum_type", "stratum_label", "n", "channel", "aurc",
               "no_selection", "delta"])

    rows = []
    for cohort, payload in cohorts.items():
        st, st_label = stratum(cohort)
        rows.append({"cohort": cohort, "stratum_type": st, "stratum_label": st_label,
                     "n": payload["n"],
                     "s_rank": payload.get("s_rank"), "macro5": payload.get("macro5"),
                     "srank_4ch_ext": payload.get("srank_4ch_ext"),
                     **{f"ndcg_{ch}": (payload.get("per_channel_ndcg") or {}).get(ch) for ch in CHANNELS}})
    write_csv(OUT / "table_approval_year_strata.csv", rows,
              ["cohort", "stratum_type", "stratum_label", "n", "s_rank", "macro5",
               "srank_4ch_ext"] + [f"ndcg_{ch}" for ch in CHANNELS])

    prov = json.loads((SRC / "holdout_read_provenance.json").read_text(encoding="utf-8"))
    summary = {
        "source": "results/source/holdout_read_provenance.json",
        "verdict": prov["verdict"],
        "records": prov["records"],
        "note": prov["note"],
    }
    (OUT / "run_provenance_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    supp_path = SRC / "supplementary_summary.json"
    if supp_path.exists():
        supp = json.loads(supp_path.read_text(encoding="utf-8"))
        write_csv(
            OUT / "table_simple_baselines.csv",
            supp["simple_baselines"],
            ["method", "cohort", "n_drugs", "atc", "adr", "indication", "mechanism", "activity", "s_rank", "status"],
        )
        write_csv(
            OUT / "table_external_subset_ci.csv",
            supp["external_subset_ci"],
            [
                "cohort", "n_drugs", "n_groups", "anchormol_s_rank",
                "unhash_mkl_delta", "unhash_mkl_ci95_low", "unhash_mkl_ci95_high",
                "mkpa_mkl_delta", "mkpa_mkl_ci95_low", "mkpa_mkl_ci95_high",
            ],
        )
        write_csv(
            OUT / "table_holdout_q_strata.csv",
            supp["holdout_q_strata_293"],
            [
                "channel", "k", "q_t1", "q_t2", "band", "n_drugs", "n_scorable",
                "mean_ndcg", "hit@5", "hit@10", "monotonic_green_ge_yellow_ge_red",
            ],
        )
        (OUT / "data_curation_and_fit_summary.json").write_text(
            json.dumps(supp["curation_and_fit_summary"], indent=2) + "\n",
            encoding="utf-8",
        )
    print("wrote", OUT / "table_carry10_main_results.csv", len(rows))


if __name__ == "__main__":
    main()
