# OncoPredict V3 — Phase 1 Data Splitting & Conformal Calibration Infrastructure

> **Phase 1 Scope:** Implementation and unit validation of the isolated V3 4-way scaffold/cell-line splitting, train-only RNA preprocessing, and cluster-aware conformal calibration infrastructure. **Phase 1 does NOT train or evaluate any predictive model.**

---

## 1. Architecture & Isolation

All V3 Phase 1 modules live strictly under `experiments/v3/`, leaving V1 (`src/`), V2 (`experiments/v2/`), and all V1/V2 checkpoints, metrics, and audit reports completely untouched:

* [config_v3.yaml](file:///c:/Users/prabh/Desktop/onco/experiments/v3/config_v3.yaml) — Partition ratios (`60% / 12.5% / 12.5% / 15%`), feature counts, calibration parameters, and output root (`experiments/v3/runs`).
* [split_v3.py](file:///c:/Users/prabh/Desktop/onco/experiments/v3/split_v3.py) — Deterministic 4-way Bemis–Murcko scaffold splitting, 4-way cell-line splitting, raw KEGG RNA CSV loader (`load_raw_rnaseq_kegg_csv`), train-only RNA `dropna` + variance gene selection + `StandardScaler`, and non-overwriting run artifact persistence.
* [conformal_v3.py](file:///c:/Users/prabh/Desktop/onco/experiments/v3/conformal_v3.py) — Benchmark-aware (`cell_line`, `cold_drug`, `joint`) cluster-weighted, cluster-subsampled, drug-normalized, and Mondrian per-drug conformal calibration with multi-view empirical coverage evaluation.

---

## 2. Four-Way Split & Salt-Stripping Methodology

* **Target Partition Ratios:** `Train (60.0%)` / `Validation (12.5%)` / `Calibration (12.5%)` / `Test (15.0%)`.
* **Salt Stripping & Canonicalization:** `extract_bemis_murcko_scaffold` parses SMILES via RDKit, selects the largest fragment via `Chem.GetMolFrags` to strip counter-ions/salts, and computes non-isomeric canonical SMILES.
* **Scaffold Grouping & Acyclic Handling:** Compounds are grouped by Bemis–Murcko scaffold (`MurckoScaffold.GetScaffoldForMol`); ringless compounds are assigned to the stable `"ACYCLIC"` group. Grouping ensures duplicate parent structures (such as salt forms or synonyms) and identical scaffolds never cross partitions.
* **Replicate Response Safety:** `generate_four_way_scaffold_split` detects duplicate `(SANGER_MODEL_ID, DRUG_NAME)` records and fails explicitly rather than silently discarding replicates or inventing an unapproved `LN_IC50` aggregation rule.
* **Exclusions & Non-Overwriting Outputs:** Invalid/empty SMILES are logged in `excluded_compounds`. `create_v3_run_dir` creates a unique timestamped directory under `experiments/v3/runs/v3_<timestamp>/`.

---

## 3. Train-Only RNA Preprocessing

`load_raw_rnaseq_kegg_csv` streams `data/raw/rnaseq_merged_rsem_tpm_20260323.csv` without global `dropna(axis=1)`. `preprocess_rna_train_only` then enforces:
1. Rejects duplicate `SANGER_MODEL_ID` rows, verifies `train_sids` alignment against response IDs (when provided), and asserts zero overlap against `val/cal/test`.
2. Applies `dropna(axis=1)` using **only** `train_sids` rows.
3. Selects the top `num_genes` (`800`) genes by sample variance (`ddof=1`) using **only** `train_sids`.
4. Fits `StandardScaler` on **only** `train_sids`.
5. Explicitly fails with `ValueError` if any `NaN` appears in selected genes within `val/cal/test` (never propagates `NaN`s or invents unapproved imputation).

---

## 4. Conformal Calibration Methodology & Assumptions

* **Benchmark-Specific Isolation:**
  * `benchmark="cell_line"` (Benchmark 1): Clusters by `SANGER_MODEL_ID`; enforces zero cell-line overlap across `train / cal / test`. Targets cell-line-conditional expected coverage under cell-line exchangeability (assuming MAR missingness).
  * `benchmark="cold_drug"` (Benchmark 2): Clusters by `scaffold_smiles` (or `DRUG_NAME`); enforces zero drug/scaffold overlap while **allowing shared cell lines** across partitions. Reports empirical OOD diagnostic coverage only (unseen scaffolds are not exchangeable).
  * `benchmark="joint"` (Benchmark 3): Enforces both cell-line and drug/scaffold disjointness.
* **Exact Conformal Formulas:**
  * **Cluster-Weighted (`calibrate_cluster_weighted`):** Cluster $c$ (of $M$ clusters) receives total weight $\frac{1}{M+1}$ split equally across its $|D_c|$ pairs ($w_{c,d} = \frac{1}{(M+1)|D_c|}$), with $\frac{1}{M+1}$ mass at $+\infty$ (returning $+\infty$ if $1-\alpha > \frac{M}{M+1}$).
  * **Cluster-Subsampled (`calibrate_cell_line_subsampled`):** Draws 1 random observation per cluster across `200` deterministic draws and averages the exact finite-sample order statistic $k = \lceil (M + 1)(1 - \alpha) \rceil$ at zero-indexed position `k - 1` (`+inf` if $k > M$).
  * **Drug-Normalized (`calibrate_drug_normalized`, Benchmark 1 only):** Scales residuals by empirical-Bayes-shrunk validation drug scale $\hat{\sigma}_d = \frac{n_d s_d + k \bar{s}}{n_d + k}$ before cluster-weighted calibration.
  * **Mondrian Per-Drug (`calibrate_mondrian_drug`, Benchmark 1 only):** Computes exact per-drug order statistic $k_d = \lceil (n_{\text{cal}, d} + 1)(1 - \alpha) \rceil$ for drugs with $n_{\text{cal}, d} \ge 20$; sparse drugs are explicitly tracked in `fallback_drugs` using the separate cluster-weighted fallback quantile. **Not valid for unseen cold-drug compounds.**
* **Coverage Labeling:** All outputs are labeled `"empirical"` (`formal_guarantee_claimed = False`).

---

## 5. Running Unit Tests

```powershell
pytest tests/test_v3_phase1.py -v
```
