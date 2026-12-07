# OncoPredict V2 — Methodological Follow-Up Report

**Audited Experiment Run:** `experiments/v2/runs/v2_20261206_215714`  
**Git Commit:** `d4687ee0fced0b9c7cb499528a68b8db9c6cdac1`  
**Audit Date:** 2026-12-07

---

## Summary Verdicts

| Review | Scope | Verdict | Key Finding |
| :--- | :--- | :---: | :--- |
| **Review 1** | Global RNA Preprocessing | **PASS** *(with note)* | `dropna(axis=1)` ran pre-split on `1,898` cell lines (feature availability only, no labels) and dropped `1` gene (`C8orf44-SGK3`). Train-only `dropna(axis=1)` drops the exact same gene and yields the **exact same `800` genes** (`0` diff). |
| **Review 2** | Mutation & CNV Feature Selection | **PASS** | Independent reconstruction from raw CSVs + `train_sids` matched `mut_cols.json` (`305`), `cnv_cols.json` (`201`), and `scaler_params.npz` (`max_abs_error = 0.000e+00`). |
| **Review 3** | Conformal Calibration Methodology | **QUALIFIED** | No test leakage, and empirical test coverage is `88.42%–90.02%`; however, reusing `val_sids` for early stopping (MLP/BINN) and pooling clustered `(cell_line, drug)` pairs makes this an **empirical result**, not a formal finite-sample guarantee. |
| **Review 4** | Test Pair Count Wording | **QUALIFIED** *(wording)* | `28,737` is the exact count of **observed** GDSC2 response pairs (`86.48%` of the `142 × 234 = 33,228` matrix; `14–234` per cell line, `34–142` per drug). Report wording should explicitly state "observed pairs". |

---

## Review 1 — Global RNA Preprocessing

See [preprocessing_provenance.md](file:///c:/Users/prabh/Desktop/onco/research/v2_final_audit/followup_review/preprocessing_provenance.md).

* `src/data/preprocessing.py:80` executes `df.dropna(axis=1)` across all `1,898` cell lines in `data/raw/rnaseq_merged_rsem_tpm_20260323.csv`, removing `1` gene (`C8orf44-SGK3`, `1,862 → 1,861`).
* No `LN_IC50` labels were used.
* Tested without retraining: restricting `dropna(axis=1)` strictly to `train_sids` (`660` cell lines) removes the exact same gene (`C8orf44-SGK3`) and selects the exact same `800` top-variance genes (`symmetric difference = 0`).

---

## Review 2 — Mutation and CNV Feature Selection Reconstruction

See [mutation_cnv_verification.csv](file:///c:/Users/prabh/Desktop/onco/research/v2_final_audit/followup_review/mutation_cnv_verification.csv).

* **Mutations (`305` features):** Top `150` genes by unique mutated cell-line count on `train_sids` matched `features/mut_cols.json` (`305/305` exact). `log1p` + train-only `StandardScaler` on `[MUT_TOTAL_COUNT, MUT_LOF_COUNT, MUT_MISSENSE_COUNT]` matched `scaler_params.npz` with `max_abs_error = 0.000e+00`. VAFs remain unscaled in `[0, 1]`. `18` of `944` matched cell lines lack mutation profiles (`HAS_MUTATION_PROFILE = 0.0`, `0.0` imputed).
* **CNV (`201` features):** Top `200` genes by `train_sids` variance (`log2(clip(CN, 0.05, 64)/2)` with `cn_category` fallback) matched `features/cnv_cols.json` (`201/201` exact). Train-only `StandardScaler` matched `scaler_params.npz` with `max_abs_error = 0.000e+00`. `7` of `944` matched cell lines lack CNV profiles (`HAS_CNV_PROFILE = 0.0`, `0.0` neutral imputed).

---

## Review 3 — Conformal Calibration Methodology

See [conformal_methodology_review.md](file:///c:/Users/prabh/Desktop/onco/research/v2_final_audit/followup_review/conformal_methodology_review.md).

* `val_sids` (`142` cell lines, `28,467` pairs) is used for both early stopping / LR scheduling (`train_mlp_v2`, `train_binn_v2`) and conformal quantile calibration (`calibrate_and_evaluate_conformal`), and residuals are pooled across all pairs.
* Per-cell-line (`0.229–1.000`, `std = 0.103`) and per-drug (`0.525–1.000`, `std = 0.089`) coverage heterogeneity on `D` BINN (`seed_42`) confirms clustered structure.
* **V3 Recommendation:** Use a 4-way cell-line split (Train / Val for early stopping / independent Calibration / Test) with cluster-aware or drug-normalized conformal calibration.

---

## Review 4 — Test Pair Count Wording

See [test_pair_count_audit.csv](file:///c:/Users/prabh/Desktop/onco/research/v2_final_audit/followup_review/test_pair_count_audit.csv).

* **Complete Cartesian product:** `142 × 234 = 33,228`
* **Observed test response pairs:** `28,737` (`86.48%` completeness; `4,491` unmeasured combinations)
* **Pairs per test cell line (`142`):** `min = 14`, `median = 218.0`, `mean = 202.37`, `max = 234`
* **Pairs per drug (`234`):** `min = 34`, `median = 137.0`, `mean = 122.81`, `max = 142`

**Recommended Corrected Wording:**
> "**Test:** `142` cell lines comprising `28,737` observed `(SANGER_MODEL_ID, DRUG_NAME)` response pairs across `234` GDSC2 drugs (`86.48%` of the `142 × 234 = 33,228` complete matrix; `14–234` drugs per cell line, median `218`; `34–142` cell lines per drug, median `137`)."
