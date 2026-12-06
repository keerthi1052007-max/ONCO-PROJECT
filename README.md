# OncoPredict

**Explainable Multi-Omics & Biologically-Informed Cancer Drug Response Prediction**

> **Disclaimer:** OncoPredict is a research and educational system trained on pre-clinical cancer cell-line data (GDSC2 and Cell Model Passports). Predictions must **not** be used for clinical recommendations, diagnoses, or treatment decisions.

---

## Overview

OncoPredict predicts how a cancer cell line responds (`LN_IC50`) to candidate anti-cancer compounds by combining:
* **Transcriptomics:** Sanger/Broad RNA-seq $\log_2(\text{TPM}+1)$ expression (`800` high-variance KEGG cancer genes across `1,898` cell lines)
* **Genomics:** Somatic driver mutations (`304` LoF vs. missense VAF + burden features across `1,533` cell lines) and Copy Number Variation (`200` $\log_2(\text{CN}/2)$ features across `1,507` cell lines)
* **Biological Prior Knowledge:** `24` curated KEGG oncology & drug-resistance pathways (`1,606` gene-to-pathway edges)
* **Drug Chemistry:** `512`-bit RDKit Morgan fingerprints (ECFP4, radius `2`) for `234` GDSC2 compounds

---

## Model Architecture

1. **Sparse `PathwayLayer`:** Maps `800` genes to `24` KEGG pathways using a strictly masked binary adjacency matrix (zero gradient leakage to non-member genes).
2. **Drug-to-Pathway Cross-Attention:** Multi-head attention lets the drug embedding query the `24` KEGG pathway tokens.
3. **Multi-Omics Genomics Branch:** Encodes `506` mutation, CNV, and missingness-indicator features (`HAS_MUTATION_PROFILE`, `HAS_CNV_PROFILE`).
4. **Ensemble & Uncertainty:** `3`-member ensemble trained with **MSE + pairwise ranking loss** and **split conformal prediction** (`90%` calibrated prediction intervals) + **Captum Integrated Gradients** for gene and pathway attribution.

### Unseen Cell-Line Benchmark (`28,737` test samples)

| Model | MAE ↓ | RMSE ↓ | R² ↑ | Pearson r ↑ | Spearman ρ ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Ridge Regression | 1.2144 | 1.5829 | 0.6768 | 0.8311 | 0.7703 |
| XGBoost | 1.0844 | 1.4180 | 0.7406 | 0.8629 | 0.8097 |
| Standard MLP | 1.1016 | 1.4185 | 0.7405 | 0.8709 | 0.8238 |
| Cross-Attn BINN (Single) | 1.0496 | 1.4021 | 0.7464 | 0.8644 | 0.8117 |
| **Cross-Attn BINN (Ensemble)** | **1.0332** | **1.3760** | **0.7558** | **0.8697** | **0.8186** |

* **Conformal 90% Interval:** `±2.1181` (`88.7%` empirical test coverage)
* **Within-Drug Ranking (234 drugs):** Mean Pearson `0.4333`, Mean Spearman `0.4179`

---

## Project Structure

```text
onco/
├── configs/
│   └── train_config.yaml          # Hyperparameters, data paths, and split config
├── data/
│   ├── raw/                       # GDSC2, RNA-seq TPM, mutations_summary, cnv_summary
│   └── processed/                 # Cached .parquet tables, KEGG pathways, SMILES cache
├── models/                        # Trained BINN ensemble weights, scaler, mask, metrics
├── src/
│   ├── api/main.py                # FastAPI inference, screening, perturbation & SVG server
│   ├── biology/kegg_pathways.py   # KEGG pathway & HGNC symbol mapping
│   ├── data/preprocessing.py      # GDSC2, RNA-seq, mutation, CNV loaders & splitters
│   ├── evaluation/metrics.py      # MAE, RMSE, R², Pearson, Spearman
│   ├── explainability/explainer.py# SHAP & Integrated Gradients helpers
│   ├── features/                  # Morgan fingerprints & gene variance selection
│   ├── models/                    # PathwayLayer, Cross-Attn BINN, MLP, Ridge/XGBoost
│   └── train_pipeline.py          # End-to-end training & conformal calibration pipeline
├── frontend/                      # React + TypeScript + Tailwind dashboard
├── tests/                         # API & biological sanity tests
├── Dockerfile.backend
├── Dockerfile.frontend
└── docker-compose.yml
```

---

## Getting Started

### Option 1: Run Locally

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Start the FastAPI backend (`:8000`):**
   ```bash
   python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
   ```
3. **Start the React frontend (`:5173`):**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

### Option 2: Docker Compose

```bash
docker compose up --build
```
* Frontend: `http://localhost:5173`
* Backend API docs: `http://localhost:8000/docs`

### Retrain the Pipeline

```bash
python -m src.train_pipeline
```

---

## API Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Model/ensemble readiness, cell-line count, and drug count |
| `GET /metadata` | Available cell lines, drugs, KEGG pathways, and benchmark metrics |
| `POST /predict` | `LN_IC50` prediction, 90% conformal interval, sensitivity, IG genes, pathway heatmap |
| `POST /screen` | Ranks all `234` GDSC2 compounds for a cell line by predicted Z-score |
| `POST /perturb` | In-silico gene expression perturbation simulator (`delta_ic50`) |
| `POST /predict-custom` | Predicts drug response from uploaded `GENE_SYMBOL,TPM` profiles |
| `GET /molecule/{drug_name}` | 2D chemical structure SVG rendered via RDKit |

---

## Running Tests

```bash
python -m pytest tests/ -v
cd frontend && npm run lint && npm run build
```
