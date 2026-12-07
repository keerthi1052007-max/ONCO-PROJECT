# Review 1 — Global RNA Preprocessing Provenance

**Experiment Run:** `experiments/v2/runs/v2_20261206_215714`  
**Git Commit:** `d4687ee0fced0b9c7cb499528a68b8db9c6cdac1`  
**Verdict:** **PASS (with methodological note)**

---

## 1. Provenance of `data/processed/rnaseq_kegg_tpm.parquet`

Inspection of `src/data/preprocessing.py:load_rnaseq_tpm_expression()` (lines 35–88) establishes the exact generation pipeline for `data/processed/rnaseq_kegg_tpm.parquet`:

1. **Raw Input:** Streams `data/raw/rnaseq_merged_rsem_tpm_20260323.csv` (`1,898` cell lines).
2. **KEGG Gene Filtering:** Filters rows to `allowed_genes` from `data/processed/kegg_pathways.json` (`1,870` unique KEGG pathway symbols), finding `1,862` matching genes in the raw CSV.
3. **NaN Column Removal (Line 80):** Executes `df = df.dropna(axis=1)` across the `1,898 × 1,864` DataFrame (`SANGER_MODEL_ID`, `CELL_LINE_NAME`, plus `1,862` genes).
4. **Deduplication (Line 81):** Executes `df = df.drop_duplicates(subset=["SANGER_MODEL_ID"])` (`1,898 → 1,898` rows; no duplicates dropped).
5. **Cached Output:** Writes `data/processed/rnaseq_kegg_tpm.parquet` with shape `(1898, 1863)` (`1,898` cell lines × `1,861` genes).

---

## 2. Specific Review Questions & Empirical Evidence

| Question | Finding | Empirical Evidence |
| :--- | :--- | :--- |
| **1. Were genes containing NaNs removed using all 1,898 cell lines?** | **Yes** | `src/data/preprocessing.py:80` runs `df.dropna(axis=1)` across all `1,898` cell lines, removing **1** gene (`C8orf44-SGK3`, reducing `1,862 → 1,861` genes). |
| **2. Was this operation performed before the train/val/test split?** | **Yes** | `rnaseq_kegg_tpm.parquet` was cached globally before `experiments/v2/run_v2.py` loaded it and executed `generate_cell_line_splits`. |
| **3. Did it use only feature availability or any drug-response labels?** | **Feature availability only** | Only `NaN` presence in raw RNA-seq expression values was checked; zero `LN_IC50` labels or GDSC2 response records were accessed. |
| **4. Could it introduce transductive preprocessing?** | **In principle, yes** | Inspecting feature missingness across non-training cell lines (`val_sids`, `test_sids`, and unmatched cell lines) prior to splitting is technically a transductive feature-availability filter. |
| **5. Can train-only gene availability filtering be tested without retraining?** | **Yes — tested and verified identical** | Re-running `dropna(axis=1)` on `data/raw/rnaseq_merged_rsem_tpm_20260323.csv` restricted strictly to `splits.json["train_sids"]` (`660` cell lines) drops the **exact same single gene** (`C8orf44-SGK3`), leaving the exact same `1,861` candidate genes and producing the **exact same `800` top-variance genes** (`symmetric difference = 0`, `top800_train_only == saved_gene_cols` is `True`). |

---

## 3. Conclusion

Although `df.dropna(axis=1)` in `src/data/preprocessing.py:80` is technically pre-split (transductive in form), it used **no drug-response labels** and empirically had **zero impact** on the V2 feature set, `StandardScaler` parameters, or trained models because the sole dropped gene (`C8orf44-SGK3`) also contains `NaN` values within `train_sids`.
