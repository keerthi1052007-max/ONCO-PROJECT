# OncoPredict V2 — Scientific Validation & Audit Report

**Audited Experiment Run:** `experiments/v2/runs/v2_20261206_215714`  
**Audit Date:** 2026-12-07  
**Recorded Git Commit:** `d4687ee0fced0b9c7cb499528a68b8db9c6cdac1`  
**Total Runtime:** `8,672.4 s` (~2.41 hours on CPU)  
**Disclaimer:** Pre-clinical research and educational evaluation on GDSC2 and Cell Model Passports cancer cell lines. Not for clinical decision-making.

---

## 1. Executive Summary

A strictly leakage-free, multi-seed (`seeds: [42, 43, 44]`) ablation and benchmark of **36 model trainings** (`4` omics configurations × `3` architectures × `3` seeds) was audited end-to-end.

* **Integrity & Reproducibility:** All `84` run files (`57,232,796` bytes) were backed up and verified with `100%` SHA-256 parity. All `36` checkpoints matched their recorded SHA-256 hashes, and independent recalculation of all global metrics, per-drug correlations, and conformal quantiles from `test_predictions.parquet` and `val_residuals.npz` produced **`0.0` maximum discrepancy**.
* **Leakage Audit:** **PASSED.** Train (`660`), validation (`142`), and test (`142`) cell lines are strictly disjoint (`0` overlap). Recomputing `StandardScaler` on `splits.json["train_sids"]` matched `scaler_params.npz` to float32 precision (`max_err = 9.54e-07`).
* **Key Scientific Outcome:** Unlike V1 (where Z-scoring sparse mutation VAFs caused `Z = +86.73` spikes), keeping mutation VAFs in `[0, 1]` allowed **Full Multi-Omics Cross-Attention BINN (`D_rna_mut_cnv_drug`)** to achieve the **best overall global performance** (`MAE = 1.0065 ± 0.0029`, `RMSE = 1.3431 ± 0.0016`, `R² = 0.7673 ± 0.0006`, `Pearson = 0.8781 ± 0.0007`, `ΔR² = +0.0191` over RNA-only BINN), while **MLP (`C_rna_mut_drug`)** achieved the highest mean within-drug Pearson (`0.4950 ± 0.0045` vs. `0.4738 ± 0.0079` for `D` BINN).

---

## 2. Research Objectives and Hypotheses

1. **H1 (Modality Value):** Adding somatic Copy Number Variation (CNV) and/or driver mutation features to RNA-seq expression improves unseen cell-line `LN_IC50` prediction under strict leakage-free preprocessing.
2. **H2 (Biological Inductive Bias):** Constraining gene expression through a `24`-pathway KEGG `PathwayLayer` with Drug-to-Pathway Cross-Attention (`BINN`) outperforms or matches unconstrained `MLP` and linear `Ridge` baselines when multi-omics inputs are properly scaled.
3. **H3 (Uncertainty Calibration):** Split conformal prediction calibrated on held-out validation cell lines achieves near-nominal `90%` empirical coverage on unseen test cell lines for in-distribution GDSC2 drugs.

---

## 3. Dataset Provenance and Sample Counts

| Modality / Source | Source File | Records / Dimensions | Matching & Scope |
| :--- | :--- | :--- | :--- |
| **GDSC2 Drug Response** | `data/processed/gdsc2_response.parquet` | `242,036` raw rows; `234` mapped drugs | Aggregated to unique `(SANGER_MODEL_ID, CELL_LINE_NAME, DRUG_NAME)` means; `28,737` test pairs across `142` test cell lines |
| **RNA-seq Expression** | `data/processed/rnaseq_kegg_tpm.parquet` | `1,898` cell lines × `1,861` KEGG genes | `944` matched to GDSC2; top `800` genes selected on `train_sids` only |
| **Driver Mutations** | `data/raw/mutations_summary_20260724.csv` | `15,025` rows, `1,533` cell lines | Top `150` genes selected on `train_sids` → `305` features (`HAS_MUTATION_PROFILE`, `3` counts, `MUT_MEAN_VAF`, `150` LoF VAF, `150` Missense VAF) |
| **Copy Number (CNV)** | `data/raw/cnv_summary_20260804.csv` | `1,230,390` rows, `1,507` cell lines | Deduplicated (`WGS > WES`, `Sanger > Broad`); top `200` genes selected on `train_sids` → `201` features (`HAS_CNV_PROFILE` + `200` `CNV_*`) |
| **KEGG Pathways** | `data/processed/kegg_pathways.json` | `24` curated pathways | `1,595` biological edges in `features/pathway_mask.pt` `(24, 800)` |
| **Drug Chemistry** | `models/drug_metadata.json` | `234` GDSC2 compounds | `512`-bit RDKit Morgan fingerprints (`radius = 2`) |

---

## 4. Cell-Line Split Methodology

* **Protocol:** Cell-line-disjoint split on `944` matched `SANGER_MODEL_ID`s (`random_state = 42`, `test_size = 0.15`, `val_size = 0.15`):
  * **Train:** `660` cell lines
  * **Validation:** `142` cell lines (`28,467` approx. / val residuals verified across all `12` runs)
  * **Test:** `142` cell lines (`28,737` `(SANGER_MODEL_ID, DRUG_NAME)` pairs across `234` drugs)
* **Verification:** `splits.json` confirmed `0` overlap across all pairs (`|Train ∩ Val| = 0`, `|Train ∩ Test| = 0`, `|Val ∩ Test| = 0`). `prediction_integrity.csv` confirmed all `12` modality-seed runs evaluated on the exact same `28,737` `(SANGER_MODEL_ID, DRUG_NAME, y_true)` tuples with `0` NaNs and `0` duplicates.

---

## 5. Feature Engineering and Preprocessing

All feature selection and scaling occurred **after** splitting (`experiments/v2/preprocess_v2.py`):
* **RNA-seq (`800` genes):** Top `800` genes by sample variance (`ddof=1`) on `train_sids`; standardized via train-only `StandardScaler`.
* **Mutations (`305` features):** Top `150` mutated genes by unique mutated cell-line count on `train_sids`. Truncating Loss-of-Function (`frameshift`, `nonsense`, `ess_splice`, `start_lost`, `stop_lost`) and Missense/Inframe (`missense`, `inframe`) max VAFs kept unscaled in `[0, 1]` (`identity_unscaled_0_1`), while `MUT_TOTAL_COUNT`, `MUT_LOF_COUNT`, `MUT_MISSENSE_COUNT` used `log1p` + train-only `StandardScaler`. Missing profiles received `HAS_MUTATION_PROFILE = 0.0` and `0.0` values.
* **CNV (`201` features):** Centered $\log_2(\text{clip}(\text{CN}, 0.05, 64.0)/2)$ with `cn_category` fallback (`Deletion=-2.0`, `Loss=-1.0`, `Neutral=0.0`, `Gain=0.585`, `Amplification=1.585`); top `200` genes by variance on `train_sids`; standardized via train-only `StandardScaler`; missing profiles received `HAS_CNV_PROFILE = 0.0` and `0.0` values.

---

## 6. Model Architectures

1. **Ridge Regression (`sklearn.linear_model.Ridge`):** `alpha = 100.0` (deterministic closed-form solver).
2. **Expression MLP (`src/models/mlp.py:ExpressionMLP`):** `Input -> Linear(256) -> ReLU -> Dropout(0.2) -> Linear(128) -> ReLU -> Linear(1)`.
3. **Cross-Attention BINN (`src/models/biological_nn.py:BiologicallyInformedNN`):** Sparse masked `PathwayLayer(800 -> 24)` + `4`-head Drug-to-Pathway `MultiheadAttention` (`hidden_dim = 256`) + Drug MLP (`512 -> 256 -> 128`) + optional Genomics Branch (`omics_dim -> 128` for `B`, `C`, `D`; `omics_dim = 0` for `A`).

---

## 7. Experimental Design

* **Configurations:** `A_rna_drug` (`1,312` dims), `B_rna_cnv_drug` (`1,513` dims), `C_rna_mut_drug` (`1,617` dims), `D_rna_mut_cnv_drug` (`1,818` dims).
* **Training Hyperparameters (`config_v2.yaml`):** `seeds = [42, 43, 44]`, `epochs = 20`, `batch_size = 512`, `lr = 0.0015`, `weight_decay = 0.0001`, `patience = 5`, `ranking_loss_weight = 0.25` (for BINN), `conformal_alpha = 0.10`.
* **Determinism:** Explicit `random`, `numpy`, `torch.manual_seed(seed)`, and `DataLoader` generator seeds.

---

## 8. Benchmark Results (`comparison_metrics.csv`, Mean ± Std across 3 Seeds)

| Modality | Model | MAE ↓ | RMSE ↓ | R² ↑ | Pearson r ↑ | Spearman ρ ↑ | Per-Drug r ↑ | Per-Drug ρ ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: RNA + Drug** | Ridge | 1.5458 ± 0.0000 | 1.9672 ± 0.0000 | 0.5008 ± 0.0000 | 0.7592 ± 0.0000 | 0.6856 ± 0.0000 | 0.2416 ± 0.0000 | 0.2063 ± 0.0000 |
| | MLP | 1.0464 ± 0.0086 | 1.3612 ± 0.0079 | 0.7610 ± 0.0028 | 0.8756 ± 0.0018 | 0.8278 ± 0.0040 | 0.4869 ± 0.0080 | 0.4625 ± 0.0104 |
| | BINN | 1.0465 ± 0.0054 | 1.3971 ± 0.0079 | 0.7482 ± 0.0029 | 0.8672 ± 0.0013 | 0.8159 ± 0.0012 | 0.4320 ± 0.0054 | 0.4148 ± 0.0003 |
| **B: RNA + CNV + Drug** | Ridge | 1.2779 ± 0.0000 | 1.6452 ± 0.0000 | 0.6509 ± 0.0000 | 0.8204 ± 0.0000 | 0.7579 ± 0.0000 | 0.3414 ± 0.0000 | 0.3101 ± 0.0000 |
| | MLP | 1.0593 ± 0.0067 | 1.3753 ± 0.0093 | 0.7560 ± 0.0033 | 0.8745 ± 0.0011 | 0.8274 ± 0.0011 | 0.4855 ± 0.0023 | 0.4667 ± 0.0037 |
| | BINN | 1.0096 ± 0.0109 | 1.3463 ± 0.0123 | 0.7662 ± 0.0043 | 0.8772 ± 0.0008 | 0.8298 ± 0.0027 | 0.4703 ± 0.0082 | 0.4520 ± 0.0102 |
| **C: RNA + Mut + Drug** | Ridge | 1.4089 ± 0.0000 | 1.7881 ± 0.0000 | 0.5876 ± 0.0000 | 0.7920 ± 0.0000 | 0.7186 ± 0.0000 | 0.2810 ± 0.0000 | 0.2364 ± 0.0000 |
| | MLP | 1.0560 ± 0.0031 | 1.3687 ± 0.0035 | 0.7584 ± 0.0013 | 0.8778 ± 0.0008 | 0.8307 ± 0.0011 | **0.4950 ± 0.0045** | 0.4686 ± 0.0044 |
| | BINN | 1.0373 ± 0.0136 | 1.3812 ± 0.0133 | 0.7539 ± 0.0047 | 0.8698 ± 0.0033 | 0.8173 ± 0.0049 | 0.4418 ± 0.0159 | 0.4156 ± 0.0191 |
| **D: Full Multi-Omics** | Ridge | 1.2544 ± 0.0000 | 1.6166 ± 0.0000 | 0.6629 ± 0.0000 | 0.8251 ± 0.0000 | 0.7631 ± 0.0000 | 0.3453 ± 0.0000 | 0.3124 ± 0.0000 |
| | MLP | 1.0601 ± 0.0196 | 1.3740 ± 0.0227 | 0.7565 ± 0.0081 | 0.8751 ± 0.0042 | 0.8267 ± 0.0043 | 0.4841 ± 0.0161 | **0.4690 ± 0.0105** |
| | **BINN** | **1.0065 ± 0.0029** | **1.3431 ± 0.0016** | **0.7673 ± 0.0006** | **0.8781 ± 0.0007** | **0.8300 ± 0.0006** | 0.4738 ± 0.0079 | 0.4600 ± 0.0040 |

---

## 9. Ablation Analysis (Research Questions 1–7)

1. **Does adding CNV improve over RNA-only?** Yes for **Ridge** (`ΔR² = +0.1501`) and **BINN** (`ΔR² = +0.0180`, `ΔMAE = -0.0369`, `ΔPer-Drug r = +0.0383`); **MLP** showed a slight decrease (`ΔR² = -0.0050`).
2. **Does adding Mutation improve over RNA-only?** Yes for **Ridge** (`ΔR² = +0.0868`) and modestly for **BINN** (`ΔR² = +0.0057`, `ΔPer-Drug r = +0.0098`); **MLP** decreased slightly in global `R²` (`-0.0026`) while improving slightly in per-drug `r` (`+0.0081`).
3. **Does combining Mutation + CNV improve performance?** Yes for **BINN** (`R² = 0.7673`, `ΔR² = +0.0191`) and **Ridge** (`R² = 0.6629`, `ΔR² = +0.1621`); **MLP** remained slightly below its RNA-only `R²` (`0.7565` vs `0.7610`).
4. **Which architecture benefits most?** **Ridge** gained the largest relative jump (`+0.1621 R²`), while among deep models **BINN** benefited consistently from every added omics modality (`0.7482 → 0.7539 / 0.7662 → 0.7673`) whereas **MLP** did not improve in global `R²`.
5. **Best global R² vs. best per-drug ranking:** **No.** `D` BINN achieved the best global `R²` (`0.7673`) and `MAE` (`1.0065`), while `C` MLP achieved the highest mean per-drug Pearson (`0.4950` vs `0.4738` for `D` BINN).
6. **Cross-seed consistency:** High stability across seeds `[42, 43, 44]`: `D` BINN had `R² std = 0.0006` and `MAE std = 0.0029`; `D` MLP had higher variance (`R² std = 0.0081`, `MAE std = 0.0196`).
7. **Substantial or marginal improvements?** Gains over RNA-only are **substantial for Ridge** (`+0.1621 R²`), **modest and consistent for BINN** (`+0.0191 R²`, `+0.0418` per-drug `r`), and **absent/negligible for MLP** (`-0.0045 R²`). Formal statistical significance testing was not performed on `n = 3` seeds.

---

## 10. Per-Drug Ranking Analysis

Across all `234` evaluated GDSC2 drugs (`n >= 10` test cell lines per drug), global Pearson (`0.76–0.88`) is substantially higher than within-drug Pearson (`0.24–0.50`) because global correlation includes inter-drug `LN_IC50` baseline differences, whereas within-drug correlation measures cell-line sensitivity stratification for a single drug.

---

## 11. Conformal Prediction Analysis (`conformal_audit.csv`)

* **Calibration:** `alpha = 0.10` (nominal `90%` coverage), calibrated strictly on validation residuals (`val_residuals.npz`).
* **Observed Test Coverage:**
  * `A_rna_drug`: Ridge `88.73%` (`±3.0892`), MLP `89.84%` (`±2.1624`), BINN `88.42%` (`±2.1247`)
  * `B_rna_cnv_drug`: Ridge `89.48%` (`±2.6216`), MLP `89.88%` (`±2.1896`), BINN `89.11%` (`±2.1034`)
  * `C_rna_mut_drug`: Ridge `89.94%` (`±2.9126`), MLP `89.54%` (`±2.1530`), BINN `88.65%` (`±2.1327`)
  * `D_rna_mut_cnv_drug`: Ridge `89.77%` (`±2.5943`), MLP `90.02%` (`±2.1949`), BINN `88.80%` (`±2.0806`)
* **Limitations:** Intervals are homoscedastic (fixed half-width per model/seed) and valid **only** for in-distribution GDSC2 drugs—not calibrated for unseen/external compounds.

---

## 12. Leakage Audit

See [leakage_audit.md](file:///c:/Users/prabh/Desktop/onco/research/v2_final_audit/leakage_audit.md). **Result: PASS** (`0` cell-line overlap; train-only scaler verified to `9.54e-07` / `2.38e-07`).

---

## 13. Limitations and Threats to Validity

1. **No cold-drug evaluation:** All `234` drugs appear in training; generalization to unseen chemical scaffolds is not measured by this split.
2. **Sample size of seeds (`n = 3`):** Insufficient for formal parametric significance tests between `BINN` and `MLP`.
3. **Fixed `MLP` weight decay:** `src/models/mlp.py:train_mlp` hardcodes `weight_decay=1e-4` (matching `config_v2.yaml` here, but not dynamically wired).
4. **Deterministic Ridge:** Closed-form Ridge has `std = 0.0` across seeds.

---

## 14. Reproducibility and Artifact Provenance

* **Backup:** `research/v2_final_audit/backup/v2_20261206_215714_20261207_060548/` (`84` files, `57,232,796` bytes, `100%` SHA-256 verified in `backup_manifest.json`).
* **Evidence Files (`research/v2_final_audit/`):** `audit_summary.json`, `run_verification.csv`, `prediction_integrity.csv`, `conformal_audit.csv`, `leakage_audit.md`, `comparison_metrics.csv`, `backup_manifest.json`, and `7` PNG+SVG plots in `plots/`.

---

## 15. Conclusions

1. Keeping sparse mutation VAFs unscaled in `[0, 1]` resolved V1's multi-omics degradation: **Full Multi-Omics BINN (`D_rna_mut_cnv_drug`)** achieved the best global `R²` (`0.7673 ± 0.0006`), `MAE` (`1.0065 ± 0.0029`), `RMSE` (`1.3431 ± 0.0016`), and narrowest 90% conformal interval (`±2.0806`).
2. `MLP` (`C_rna_mut_drug`) remains slightly stronger on within-drug Pearson (`0.4950` vs `0.4738`), suggesting per-drug ranking loss (sampling pairs *within* the same drug) is a high-value next step for BINN.

---

## 16. Future Research Directions

1. **Within-drug pairwise ranking loss** (sampling pairs sharing the same `DRUG_NAME` rather than random cross-drug batches) to boost BINN's per-drug Pearson above `0.50`.
2. **Cold-drug / scaffold-split evaluation** and **drug-normalized conformal intervals** (locally weighted / Mondrian conformal by drug).
3. **Molecular GNN encoder** replacing static 512-bit Morgan fingerprints.
