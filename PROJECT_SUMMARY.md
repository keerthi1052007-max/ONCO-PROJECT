# OncoPredict — Project Summary & Changelog

**Repository:** https://github.com/keerthi1052007-max/ONCO-PROJECT  
**Branch:** `main` (latest pushed commit: `0f031ce`)  
**Disclaimer:** Research and educational system trained on pre-clinical cancer cell-line data (GDSC2 and Cell Model Passports). Not for clinical diagnosis or treatment decisions.

---

## 1. Root Causes Diagnosed & Fixed

1. **Synthetic Mock Data & Random Pathway Mask**
   - The original saved weights in `models/` had been trained on random Gaussian noise (`GENE_0`–`GENE_499` from `src/data/mock_expression_from_excel.py`) and a random binary pathway mask (`torch.randint`), causing the model to predict near the dataset mean (`~2.7–3.3`, "Resistant") for every drug/cell line pair.
2. **Broken Sensitivity Threshold & Hardcoded Confidence**
   - The frontend previously labeled any `LN_IC50 >= -2` as `"Resistant"` regardless of the drug's baseline distribution, and the backend returned a hardcoded `confidence: 87`.
3. **Frontend Build & API Usability Issues**
   - `npm run build` failed in `frontend/src/App.tsx` due to unused icon imports (`Dna`, `Activity`, `Network`).
   - `src/api/main.py` used case-sensitive lookups and had no `uvicorn` entrypoint or autocomplete metadata endpoint.
4. **Broken KEGG API Path**
   - `src/biology/kegg_pathways.py` queried `link/genes/{pathway_id}`, which returned HTTP 400 from KEGG for `path:hsa...` IDs.

---

## 2. Real Data & Biological Pipeline

* **Gene Expression (`src/data/preprocessing.py`)**:
  * Added `load_rnaseq_tpm_expression()` to stream `data/raw/rnaseq_merged_rsem_tpm_20260323.csv` (`1,898` cell lines, `41,145` genes) and cache KEGG cancer-gene TPM profiles to `data/processed/rnaseq_kegg_tpm.parquet` (`1,861` matched genes).
  * Cached `data/raw/GDSC2_fitted_dose_response_27Oct23.xlsx` (`242,036` records, `969` cell lines, `286` drugs) to `data/processed/gdsc2_response.parquet`.
  * Updated `merge_data()` to join on `SANGER_MODEL_ID` (`944/969` GDSC2 cell lines matched) and split strictly at the cell-line level (`135,700` train / `28,467` val / `28,737` test).
  * Fitted `StandardScaler` exclusively on training cell lines (`models/scaler_mean.pt`, `models/scaler_scale.pt`).
* **KEGG Cancer Pathways (`src/biology/kegg_pathways.py`)**:
  * Fixed the KEGG endpoint to `https://rest.kegg.jp/link/hsa/pathway` + `https://rest.kegg.jp/list/hsa` and added `load_cancer_pathway_mapping()` covering `24` curated oncology and drug-resistance pathways (`data/processed/kegg_pathways.json`).
  * Built a sparse `(24, 800)` binary adjacency mask with `1,606` real gene-to-pathway edges (`models/mask.pt`) over the top `800` high-variance KEGG genes.
* **Drug Representation (`src/features/drug_representation.py`)**:
  * Replaced deprecated `AllChem.GetMorganFingerprintAsBitVect` with `rdFingerprintGenerator.GetMorganGenerator` (`512` bits, radius `2`).
  * Cached resolved SMILES for `234/286` GDSC2 drugs in `data/processed/drug_smiles_cache.json` and per-drug IC50 statistics in `models/drug_metadata.json`.

---

## 3. Model Architecture & Training (`src/models/biological_nn.py`, `src/train_pipeline.py`)

* **Cross-Attention Biologically-Informed Neural Network (`BiologicallyInformedNN`)**:
  * `PathwayLayer` maps `800` genes to `24` KEGG pathways using a strictly masked weight matrix.
  * Multi-head **Drug-to-Pathway Cross-Attention** (`nn.MultiheadAttention`) lets the drug embedding attend over the `24` KEGG pathway tokens.
* **Training & Calibration (`configs/train_config.yaml`)**:
  * Combined **MSE + pairwise ranking loss** (`ranking_loss_weight: 0.25`) to improve relative sensitivity ordering.
  * Trained a **3-member ensemble** (`models/binn_ensemble_0.pt`–`2.pt`) with **split conformal calibration** on validation residuals (`conformal_q90 = ±1.9951`, `88.3%` test coverage).

### Unseen Cell-Line Benchmark (`models/model_metrics.json`)

| Model | MAE ↓ | RMSE ↓ | R² ↑ | Pearson r ↑ | Spearman ρ ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Ridge Regression | 1.6042 | 2.0308 | 0.4680 | 0.7529 | 0.6802 |
| XGBoost | 1.0807 | 1.4119 | 0.7429 | 0.8642 | 0.8116 |
| Standard MLP | 1.0471 | 1.3553 | 0.7631 | 0.8767 | 0.8327 |
| Cross-Attn BINN (Single) | 1.0482 | 1.3962 | 0.7485 | 0.8677 | 0.8166 |
| **Cross-Attn BINN (Ensemble)** | **0.9899** | **1.3211** | **0.7749** | **0.8810** | **0.8350** |

* **Within-Drug Ranking (Ensemble, across 234 drugs):** Mean Pearson = `0.4972`, Mean Spearman = `0.4770`.

---

## 4. Backend API (`src/api/main.py`)

* `GET /health`: Model/ensemble status, cell-line count (`1,898`), and drug count (`234`).
* `GET /metadata`: Cell lines, drug metadata, KEGG pathways, and benchmark metrics.
* `POST /predict`: Ensemble prediction, 90% conformal interval, MC-Dropout + ensemble confidence, drug-relative Z-score sensitivity (`Sensitive` / `Intermediate` / `Resistant`), GDSC2 experimental reference (if tested), Captum Integrated Gradients genes, KEGG pathway attention, `Gene × Pathway` attribution matrix, and mechanistic summary.
* `POST /screen`: Vectorized screening of all `234` GDSC2 compounds for a given cell line.
* `POST /perturb`: In-silico gene expression perturbation (`delta_ic50`).
* `POST /predict-custom`: Inference on custom uploaded `GENE_SYMBOL,TPM` expression profiles.
* `GET /molecule/{drug_name}`: 2D chemical structure SVG rendered via RDKit `rdMolDraw2D`.

---

## 5. Frontend UI (`frontend/src/App.tsx`, `frontend/index.html`)

* Fixed TypeScript errors and added live backend status indicator.
* **Predict Tab**: Searchable autocomplete for `1,898` cell lines and `234` drugs, one-click sample oncology presets, 2D molecule SVG viewer, conformal 90% interval, `Gene × Pathway` heatmap, **What-If Gene Perturbation** sliders, and **Custom RNA-seq CSV** upload.
* **Screen All Drugs Tab**: Ranks all `234` compounds for any cell line with CSV export.
* **Datasets & Research Tabs**: Displays dataset stats, curated KEGG pathways, conformal calibration stats, and the unseen cell-line benchmark table.

---

## 6. Testing, Docker & Git History

* **Tests (`tests/test_api.py`, `tests/test_biology_and_pipeline.py`)**:
  * `python -m pytest tests/ -v`: **4 passed** (API end-to-end across `/health`, `/metadata`, `/predict`, `/screen`, `/perturb`, `/predict-custom`, `/molecule/{drug}`; `PathwayLayer` zero-gradient mask check; BINN shape check; cell-line split leakage check).
  * `cd frontend && npm run lint && npm run build`: **0 warnings, 0 errors**.
* **Docker**: Added `Dockerfile.backend`, `Dockerfile.frontend`, and `docker-compose.yml` for one-command deployment (`docker compose up --build`).
* **Git Commits Pushed to `origin/main`**:
  * `4803181`: Initial commit + `.gitignore` (excluding `.venv/`, `node_modules/`, and >5 GB raw RNA-seq CSVs).
  * `2022983`: Real RNA-seq TPM + KEGG pathway pipeline, updated API & frontend UI.
  * `0f031ce`: Cross-Attention BINN ensemble, conformal prediction, drug screening, what-if perturbation, 2D molecules, and Docker setup.
