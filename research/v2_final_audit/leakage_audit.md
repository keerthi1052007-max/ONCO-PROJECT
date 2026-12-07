# OncoPredict V2 — Split and Leakage Audit

**Run Audited:** `C:\Users\prabh\Desktop\onco\experiments\v2\runs\v2_20261206_215714`  
**Git Commit Recorded in Manifest:** `d4687ee0fced0b9c7cb499528a68b8db9c6cdac1`

---

## 1. Split Disjointness & Sample Counts (`splits.json`)
* **Train cell lines:** `660`
* **Validation cell lines:** `142`
* **Test cell lines:** `142`
* **Total matched cell lines:** `944`
* **Pairwise overlaps:** `|Train ∩ Val| = 0`, `|Train ∩ Test| = 0`, `|Val ∩ Test| = 0` → **Strictly disjoint: `True`**
* **Cross-modality & cross-seed identity:** Verified via `prediction_integrity.csv` that all `12` modality-seed test prediction files evaluate on the exact same `28,737` `(SANGER_MODEL_ID, DRUG_NAME)` test pairs (`142` cell lines × `234` drugs).

---

## 2. Feature Selection & Scaling Verification
* **Selected feature dimensions (`features/`):**
  * RNA-seq genes (`gene_cols.json`): `800`
  * Mutation features (`mut_cols.json`): `305` (`HAS_MUTATION_PROFILE` + `3` counts + `MUT_MEAN_VAF` + `150` `MUT_LOF_*` + `150` `MUT_MIS_*`)
  * CNV features (`cnv_cols.json`): `201` (`HAS_CNV_PROFILE` + `200` `CNV_*`)
  * KEGG pathway mask (`pathway_mask.pt`): `(24, 800)`, `1595` edges
* **Empirical Train-Only Scaler Proof (`scaler_params.npz`):**
  * Comparing saved `expr_mean` and `expr_scale` against `StandardScaler` recomputed on `splits.json["train_sids"]` from `data/processed/rnaseq_kegg_tpm.parquet`:
    * Max absolute difference in `expr_mean`: `9.54e-07`
    * Max absolute difference in `expr_scale`: `2.38e-07`
  * This mathematically confirms `StandardScaler` was fit **exclusively on the `660` training cell lines**.
* **Mutation & CNV Transformations (`manifest.json`):**
  * Mutation VAFs (`MUT_LOF_*`, `MUT_MIS_*`, `MUT_MEAN_VAF`): `identity_unscaled_0_1` (shape of `mut_count_mean` is `(3,)`, confirming only the `3` count summary columns were Z-scored).
  * CNV (`CNV_*`): `log2(clip(CN, 0.05, 64)/2) + train StandardScaler` (shape `(200,)`).

---

## 3. Code-Level Data Flow Trace & Residual Uncertainties
1. **RNA-seq (`preprocess_v2.py:select_top_variance_genes`):** `expr_full` was pre-filtered to `1,870` KEGG pathway genes from `data/processed/kegg_pathways.json` and `NaN` gene columns were dropped across all `1,898` cell lines (`rnaseq_kegg_tpm.parquet`) before V2 ran. Variance selection (`800` genes) and scaling (`StandardScaler`) were then executed strictly on `train_sids`.
2. **Drug SMILES & Fingerprints (`run_v2.py:482-491`):** Loaded from `models/drug_metadata.json` (`234` drugs with valid SMILES). Selecting which `234/286` GDSC2 drugs have public SMILES is label-free chemistry filtering, not target leakage; however, **all 234 drugs are seen during training** (cell-line-disjoint split, not cold-drug split).
3. **Validation & Test Isolation:** Early stopping (`train_mlp_v2`, `train_binn_v2`) and split conformal calibration (`val_residuals.npz`) use `val_sids` (`142` cell lines) only. `test_sids` (`142` cell lines) is evaluated once per seed after training finishes.
4. **Conclusion:** **PASS** — No target leakage or train/val/test cell-line leakage was detected.
