import json
import logging
import os
import sys
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Ensure project root is importable even if launched as `python src/api/main.py`
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.features.drug_representation import fetch_smiles, generate_morgan_fingerprint
from src.models.biological_nn import BiologicallyInformedNN

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global inference state
state = {
    "binn_model": None,
    "expr_df": None,
    "cell_lookup": {},
    "cell_alnum_lookup": {},
    "gene_cols": None,
    "fp_cols": None,
    "mask": None,
    "pathway_names": None,
    "scaler_mean": None,
    "scaler_scale": None,
    "drug_metadata": {},
    "drug_lower_lookup": {},
    "smiles_cache": {},
    "model_metrics": {},
    "gdsc2_ref": {},
}


def _alnum(s: str) -> str:
    return "".join(ch.lower() for ch in s if ch.isalnum())


def load_models():
    os.chdir(ROOT_DIR)
    try:
        logger.info("Loading inference artifacts...")
        gene_cols = torch.load("models/gene_cols.pt", weights_only=False)
        fp_cols = torch.load("models/fp_cols.pt", weights_only=False)
        mask = torch.load("models/mask.pt", weights_only=False)
        pathway_names = torch.load("models/pathway_names.pt", weights_only=False)
        scaler_mean = torch.load("models/scaler_mean.pt", weights_only=False).numpy().astype(np.float32)
        scaler_scale = torch.load("models/scaler_scale.pt", weights_only=False).numpy().astype(np.float32)
        scaler_scale = np.where(scaler_scale == 0, 1.0, scaler_scale)

        if os.path.exists("models/expr_subset.parquet"):
            expr_df = pd.read_parquet("models/expr_subset.parquet")
        else:
            expr_df = pd.read_csv("models/expr_subset.csv")

        binn_model = BiologicallyInformedNN(
            gene_dim=len(gene_cols),
            num_pathways=mask.shape[0],
            drug_dim=len(fp_cols),
            mask=mask,
            hidden_dim=256,
        )
        binn_model.load_state_dict(torch.load("models/binn_weights.pt", weights_only=False))
        binn_model.eval()

        with open("models/drug_metadata.json", "r") as f:
            drug_metadata = json.load(f)

        model_metrics = {}
        if os.path.exists("models/model_metrics.json"):
            with open("models/model_metrics.json", "r") as f:
                model_metrics = json.load(f)

        smiles_cache = {}
        if os.path.exists("data/processed/drug_smiles_cache.json"):
            with open("data/processed/drug_smiles_cache.json", "r") as f:
                smiles_cache = json.load(f)

        # Optional reference lookup (for displaying experimental GDSC2 ground truth alongside prediction)
        gdsc2_ref = {}
        if os.path.exists("data/processed/gdsc2_response.parquet"):
            ref_df = pd.read_parquet(
                "data/processed/gdsc2_response.parquet",
                columns=["CELL_LINE_NAME", "DRUG_NAME", "LN_IC50"],
            ).dropna()
            ref_grouped = ref_df.groupby(["CELL_LINE_NAME", "DRUG_NAME"], as_index=False)["LN_IC50"].mean()
            gdsc2_ref = {
                (row["CELL_LINE_NAME"], row["DRUG_NAME"]): float(row["LN_IC50"])
                for _, row in ref_grouped.iterrows()
            }

        cell_lookup = {}
        cell_alnum_lookup = {}
        for idx, name in enumerate(expr_df["CELL_LINE_NAME"].astype(str)):
            cell_lookup[name.strip().lower()] = idx
            cell_alnum_lookup[_alnum(name)] = idx

        drug_lower_lookup = {d.strip().lower(): d for d in drug_metadata.keys()}

        state.update({
            "binn_model": binn_model,
            "expr_df": expr_df,
            "cell_lookup": cell_lookup,
            "cell_alnum_lookup": cell_alnum_lookup,
            "gene_cols": gene_cols,
            "fp_cols": fp_cols,
            "mask": mask,
            "pathway_names": pathway_names,
            "scaler_mean": scaler_mean,
            "scaler_scale": scaler_scale,
            "drug_metadata": drug_metadata,
            "drug_lower_lookup": drug_lower_lookup,
            "smiles_cache": smiles_cache,
            "model_metrics": model_metrics,
            "gdsc2_ref": gdsc2_ref,
        })
        logger.info(
            f"Loaded BINN ({len(gene_cols)} genes, {len(pathway_names)} KEGG pathways), "
            f"{len(expr_df)} cell lines, {len(drug_metadata)} GDSC2 drugs."
        )
    except Exception as e:
        logger.error(f"Failed to load models. Run `python -m src.train_pipeline` first. Error: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()
    yield


app = FastAPI(title="OncoPredict Inference Engine", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    cell_line: str
    drug: str


@app.get("/health")
def health():
    loaded = state["binn_model"] is not None
    return {
        "status": "ok" if loaded else "model_not_loaded",
        "model_loaded": loaded,
        "cell_lines_count": len(state["expr_df"]) if state["expr_df"] is not None else 0,
        "drugs_count": len(state["drug_metadata"]),
    }


@app.get("/metadata")
def get_metadata():
    if state["binn_model"] is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded yet.")

    cell_lines = sorted(state["expr_df"]["CELL_LINE_NAME"].astype(str).unique().tolist())
    drugs = [
        {
            "name": name,
            "putative_target": meta.get("putative_target", "Unknown"),
            "pathway_name": meta.get("pathway_name", "Other"),
            "ic50_mean": round(meta.get("ic50_mean", 0.0), 2),
            "ic50_median": round(meta.get("ic50_median", 0.0), 2),
        }
        for name, meta in sorted(state["drug_metadata"].items())
    ]
    return {
        "cell_lines": cell_lines,
        "drugs": drugs,
        "pathways": state["pathway_names"],
        "model_metrics": state["model_metrics"],
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    binn_model = state["binn_model"]
    if binn_model is None:
        raise HTTPException(status_code=503, detail="Model is still loading or not trained yet.")

    # 1. Cell Line Expression Lookup (case-insensitive + punctuation-tolerant)
    query_cell = request.cell_line.strip()
    row_idx = state["cell_lookup"].get(query_cell.lower())
    if row_idx is None:
        row_idx = state["cell_alnum_lookup"].get(_alnum(query_cell))
    if row_idx is None:
        raise HTTPException(
            status_code=404,
            detail=f"Cell line '{request.cell_line}' not found in expression database ({len(state['expr_df'])} cell lines available).",
        )

    expr_row = state["expr_df"].iloc[row_idx]
    canonical_cell = str(expr_row["CELL_LINE_NAME"])
    raw_genes = expr_row[state["gene_cols"]].values.astype(np.float32)
    gene_features = (raw_genes - state["scaler_mean"]) / state["scaler_scale"]

    # 2. Drug SMILES and 512-bit Morgan Fingerprint
    query_drug = request.drug.strip()
    canonical_drug = state["drug_lower_lookup"].get(query_drug.lower(), query_drug)
    drug_meta = state["drug_metadata"].get(canonical_drug)

    smiles = drug_meta["smiles"] if drug_meta else state["smiles_cache"].get(canonical_drug)
    if not smiles:
        smiles = fetch_smiles(query_drug, cache=state["smiles_cache"])
        if not smiles:
            raise HTTPException(
                status_code=400,
                detail=f"Could not find chemical structure (SMILES) for drug '{request.drug}'. Please choose from the GDSC2 drug list or check spelling.",
            )

    drug_features = generate_morgan_fingerprint(smiles, radius=2, n_bits=len(state["fp_cols"]))

    # 3. Deterministic Prediction + MC Dropout Uncertainty
    x_input = np.concatenate([gene_features, drug_features])
    x_tensor = torch.tensor(x_input, dtype=torch.float32).unsqueeze(0)

    binn_model.eval()
    with torch.no_grad():
        pred_ic50 = float(binn_model(x_tensor).item())

    # Estimate prediction confidence via MC Dropout consistency
    binn_model.train()
    mc_preds = []
    with torch.no_grad():
        for _ in range(16):
            mc_preds.append(float(binn_model(x_tensor).item()))
    binn_model.eval()

    mc_std = float(np.std(mc_preds))
    confidence = int(np.clip(round(98.0 * np.exp(-0.28 * mc_std)), 45, 97))

    # 4. Drug-Relative Sensitivity Classification
    if drug_meta and drug_meta.get("ic50_std", 0) > 0:
        z_score = (pred_ic50 - drug_meta["ic50_mean"]) / drug_meta["ic50_std"]
        if z_score < -0.45:
            sensitivity = "Sensitive"
        elif z_score > 0.45:
            sensitivity = "Resistant"
        else:
            sensitivity = "Intermediate"
    else:
        z_score = None
        sensitivity = "Sensitive" if pred_ic50 < 0.0 else "Resistant"

    # 5. Captum Integrated Gradients (Gene & KEGG Pathway Explainability)
    ig = IntegratedGradients(binn_model)
    baseline = torch.zeros_like(x_tensor)
    attributions = ig.attribute(inputs=x_tensor, baselines=baseline, n_steps=25)

    gene_attrs = attributions[0, :len(state["gene_cols"])].detach().numpy()
    top_indices = np.argsort(np.abs(gene_attrs))[-6:][::-1]

    max_gene_attr = float(np.max(np.abs(gene_attrs[top_indices]))) if len(top_indices) > 0 else 1.0
    if max_gene_attr == 0:
        max_gene_attr = 1.0

    top_genes = []
    for idx in top_indices:
        attr_val = float(gene_attrs[idx])
        top_genes.append({
            "name": state["gene_cols"][idx],
            "val": float(abs(attr_val) / max_gene_attr),
            "direction": "sensitivity" if attr_val < 0 else "resistance",
            "z_expr": round(float(gene_features[idx]), 2),
        })

    # Aggregate absolute gene attributions per KEGG pathway
    mask_np = state["mask"].numpy()
    pathway_scores = []
    for p_idx, p_name in enumerate(state["pathway_names"]):
        gene_indices = np.where(mask_np[p_idx] > 0)[0]
        if len(gene_indices) == 0:
            continue
        score = float(np.mean(np.abs(gene_attrs[gene_indices])))
        pathway_scores.append((p_name, score))

    pathway_scores.sort(key=lambda item: item[1], reverse=True)
    max_pw = pathway_scores[0][1] if pathway_scores and pathway_scores[0][1] > 0 else 1.0
    top_pathways = [
        {"name": p_name, "val": float(score / max_pw)}
        for p_name, score in pathway_scores[:5]
    ]

    experimental_ic50 = state["gdsc2_ref"].get((canonical_cell, canonical_drug))

    return {
        "cell_line": canonical_cell,
        "drug": canonical_drug,
        "predicted_ic50": round(pred_ic50, 2),
        "sensitivity": sensitivity,
        "z_score": round(float(z_score), 2) if z_score is not None else None,
        "confidence": confidence,
        "putative_target": drug_meta.get("putative_target") if drug_meta else "External Compound",
        "drug_pathway": drug_meta.get("pathway_name") if drug_meta else "Custom SMILES",
        "drug_ic50_median": round(drug_meta["ic50_median"], 2) if drug_meta else None,
        "drug_ic50_range": [round(drug_meta["ic50_min"], 2), round(drug_meta["ic50_max"], 2)] if drug_meta else None,
        "experimental_ic50": round(experimental_ic50, 2) if experimental_ic50 is not None else None,
        "genes": top_genes,
        "pathways": top_pathways,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=False)
