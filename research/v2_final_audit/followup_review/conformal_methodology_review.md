# Review 3 — Conformal Calibration Methodology Review

**Experiment Run:** `experiments/v2/runs/v2_20261206_215714`  
**Git Commit:** `d4687ee0fced0b9c7cb499528a68b8db9c6cdac1`  
**Verdict:** **QUALIFIED**

---

## 1. Code-Level Trace (`experiments/v2/run_v2.py` and `evaluation_v2.py`)

1. **Validation Data in Early Stopping:**
   - `train_mlp_v2` (`run_v2.py:114-127`) and `train_binn_v2` (`run_v2.py:194-216`) evaluate validation MSE on `va_loader` (`X_va`, `y_va`, consisting of all `28,467` observed pairs from the `142` `val_sids`) at every epoch to drive `ReduceLROnPlateau` and select `best_state` via early stopping (`patience = 5`).
   - `Ridge` (`train_ridge_v2`, `alpha = 100.0`) does not use validation data during fitting.
2. **Validation Residuals Generation:**
   - After training completes, `mlp_val_pred` (`run_v2.py:378`) and `binn_val_pred` (`run_v2.py:402`) are generated on the exact same `va_loader`.
   - `calibrate_and_evaluate_conformal` (`evaluation_v2.py:64-86`) computes `val_residuals = |y_va - v_pred|` (`28,467` residuals, saved in `val_residuals.npz`) and sets `q_alpha = np.quantile(val_residuals, 0.90)`.
3. **Overlap Between Model Selection and Calibration:**
   - For **MLP** and **BINN**, the exact same `142` validation cell lines (`28,467` pairs) are used for **both** early stopping / LR scheduling and conformal quantile calibration.
4. **Pooling Across Pairs:**
   - `val_residuals` pools all `28,467` `(cell_line, drug)` pairs into a single 1D array, producing a single homoscedastic half-width `q_alpha` per `(modality, model, seed)`.
5. **Independence Assumption Within Cell Lines:**
   - `np.quantile(val_residuals, 0.90)` weights every `(cell_line, drug)` pair equally, treating all `28,467` observations as exchangeable/i.i.d. rather than modeling within-cell-line correlation (~200 drugs per cell line).

---

## 2. Split Conformal Assumptions Audit

* **Satisfied:**
  * `val_sids` (`142` cell lines) is strictly disjoint from `train_sids` (`660`) and `test_sids` (`142`).
  * `test_sids` never enters training, early stopping, or quantile estimation.
  * Calibration and evaluation share the same `234` in-distribution GDSC2 drugs.
* **Potentially Violated / Weakened:**
  1. **Validation Reuse Bias (MLP & BINN):** Reusing `val_sids` for early stopping / LR scheduling and conformal calibration breaks strict independence between the fitted model and calibration residuals. This introduces slight downward bias in `q_alpha`, consistent with BINN achieving `88.42%–89.11%` empirical test coverage (slightly below the `90.00%` target).
  2. **Clustered / Non-Exchangeable Observations:** Drug-response pairs sharing a `SANGER_MODEL_ID` (or `DRUG_NAME`) are correlated, not i.i.d. Empirically, on `D_rna_mut_cnv_drug` BINN (`seed_42`, `q_alpha = 2.0806`), test coverage varies substantially across cell lines (`min = 0.229`, `median = 0.913`, `max = 1.000`, `std = 0.103`) and across drugs (`min = 0.525`, `median = 0.901`, `max = 1.000`, `std = 0.089`).

### Empirical Result vs. Formal Guarantee
The observed `88.42%–90.02%` test coverage supports an **empirical marginal result** on observed GDSC2 test pairs, **not** a formal finite-sample `90%` coverage guarantee, due to validation-set reuse for model selection (MLP/BINN) and pair-level pooling across clustered cell lines/drugs.

---

## 3. Proposed Scientifically Valid V3 Calibration Design

1. **Four-Way Cell-Line-Disjoint Split:**
   - **Train (~60% cell lines):** Model weight fitting and train-only feature selection/scaling.
   - **Validation (~12.5% cell lines):** Early stopping, LR scheduling, and hyperparameter selection only.
   - **Calibration (~12.5% cell lines):** Strictly frozen-model residual collection, disjoint from train and validation.
   - **Test (~15% cell lines):** Final held-out evaluation.
2. **Cluster-Aware / Drug-Normalized Conformal Strategy:**
   - **Cell-line cluster conformal:** Sample one drug per calibration cell line (repeated subsampling / cluster-weighted quantile) or calibrate at the cell-line level so exchangeability holds across independent cell lines.
   - **Drug-normalized / Mondrian conformal:** Normalize residuals by drug-specific validation scale (or calibrate per-drug quantiles where `n_cal >= 20`) to prevent heterogeneous per-drug coverage (`52.5%–100%`).
