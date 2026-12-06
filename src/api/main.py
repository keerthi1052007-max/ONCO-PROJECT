import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.features.drug_representation import fetch_smiles, generate_morgan_fingerprint
from src.models.biological_nn import BiologicallyInformedNN

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

state = {
    "models": [],
    "expr_df": None,
    "omics_df": None,
    "cell_lookup": {},
    "cell_alnum_lookup": {},
    "gene_cols": None,
    "omics_cols": [],
    "gene_to_idx": {},
    "fp_cols": None,
    "mask": None,
    "pathway_names": None,
    "scaler_mean": None,
    "scaler_scale": None,
    "drug_metadata": {},
    "drug_lower_lookup": {},
    "drug_fp_matrix": None,
    "drug_names_ordered": [],
    "smiles_cache": {},
    "model_metrics": {},
    "conformal_q90": 1.8,
    "gdsc2_ref": {},
}


def _alnum(s: str) -> str:
    return "".join(ch.lower() for ch in s if ch.isalnum())


def load_models():
    os.chdir(ROOT_DIR)
    try:
        logger.info("Loading Cross-Attention BINN ensemble and inference artifacts...")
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

        omics_cols = torch.load("models/omics_cols.pt", weights_only=False) if os.path.exists("models/omics_cols.pt") else []
        omics_df = pd.read_parquet("models/omics_subset.parquet") if os.path.exists("models/omics_subset.parquet") else None

        model_metrics = {}
        if os.path.exists("models/model_metrics.json"):
            with open("models/model_metrics.json", "r") as f:
                model_metrics = json.load(f)

        conformal_q90 = float(model_metrics.get("conformal_q90", 1.8))

        # Load ensemble members if present, else single binn_weights.pt
        weight_paths = [
            f"models/binn_ensemble_{i}.pt"
            for i in range(10)
            if os.path.exists(f"models/binn_ensemble_{i}.pt")
        ]
        if not weight_paths and os.path.exists("models/binn_weights.pt"):
            weight_paths = ["models/binn_weights.pt"]

        models = []
        for wp in weight_paths:
            m = BiologicallyInformedNN(
                gene_dim=len(gene_cols),
                num_pathways=mask.shape[0],
                drug_dim=len(fp_cols),
                mask=mask,
                hidden_dim=256,
                omics_dim=len(omics_cols),
            )
            m.load_state_dict(torch.load(wp, weights_only=False))
            m.eval()
            models.append(m)

        with open("models/drug_metadata.json", "r") as f:
            drug_metadata = json.load(f)

        smiles_cache = {}
        if os.path.exists("data/processed/drug_smiles_cache.json"):
            with open("data/processed/drug_smiles_cache.json", "r") as f:
                smiles_cache = json.load(f)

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

        # Precompute fingerprint matrix for fast /screen endpoint across all drugs
        drug_names_ordered = sorted(drug_metadata.keys())
        fp_rows = [
            generate_morgan_fingerprint(drug_metadata[d]["smiles"], radius=2, n_bits=len(fp_cols))
            for d in drug_names_ordered
        ]
        drug_fp_matrix = np.stack(fp_rows).astype(np.float32) if fp_rows else np.zeros((0, len(fp_cols)), dtype=np.float32)

        state.update({
            "models": models,
            "expr_df": expr_df,
            "omics_df": omics_df,
            "cell_lookup": cell_lookup,
            "cell_alnum_lookup": cell_alnum_lookup,
            "gene_cols": gene_cols,
            "omics_cols": omics_cols,
            "gene_to_idx": {g: i for i, g in enumerate(gene_cols)},
            "fp_cols": fp_cols,
            "mask": mask,
            "pathway_names": pathway_names,
            "scaler_mean": scaler_mean,
            "scaler_scale": scaler_scale,
            "drug_metadata": drug_metadata,
            "drug_lower_lookup": drug_lower_lookup,
            "drug_fp_matrix": drug_fp_matrix,
            "drug_names_ordered": drug_names_ordered,
            "smiles_cache": smiles_cache,
            "model_metrics": model_metrics,
            "conformal_q90": conformal_q90,
            "gdsc2_ref": gdsc2_ref,
        })
        logger.info(
            f"Loaded {len(models)}-model BINN ensemble ({len(gene_cols)} genes, {len(pathway_names)} KEGG pathways), "
            f"{len(expr_df)} cell lines, {len(drug_metadata)} drugs."
        )
    except Exception as e:
        logger.error(f"Failed to load models: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()
    yield


app = FastAPI(title="OncoPredict Inference Engine", version="3.0.0", lifespan=lifespan)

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


class PerturbRequest(BaseModel):
    cell_line: str
    drug: str
    gene_overrides: Dict[str, float] = {}


class CustomPredictRequest(BaseModel):
    sample_name: str = "Custom Sample"
    gene_expression: Dict[str, float]
    drug: str


class ScreenRequest(BaseModel):
    cell_line: str
    top_k: int = 20


def _resolve_cell_features(cell_line: str):
    query = cell_line.strip()
    row_idx = state["cell_lookup"].get(query.lower())
    if row_idx is None:
        row_idx = state["cell_alnum_lookup"].get(_alnum(query))
    if row_idx is None:
        raise HTTPException(
            status_code=404,
            detail=f"Cell line '{cell_line}' not found in expression database ({len(state['expr_df'])} cell lines available).",
        )
    expr_row = state["expr_df"].iloc[row_idx]
    canonical_cell = str(expr_row["CELL_LINE_NAME"])
    raw_genes = expr_row[state["gene_cols"]].values.astype(np.float32)
    if state["omics_df"] is not None and state["omics_cols"]:
        raw_omics = state["omics_df"].iloc[row_idx][state["omics_cols"]].values.astype(np.float32)
        raw_all = np.concatenate([raw_genes, raw_omics])
    else:
        raw_all = raw_genes
    z_features = (raw_all - state["scaler_mean"]) / state["scaler_scale"]
    return canonical_cell, z_features


def _resolve_drug(drug_name: str):
    query = drug_name.strip()
    canonical = state["drug_lower_lookup"].get(query.lower(), query)
    meta = state["drug_metadata"].get(canonical)
    smiles = meta["smiles"] if meta else state["smiles_cache"].get(canonical)
    if not smiles:
        smiles = fetch_smiles(query, cache=state["smiles_cache"])
        if not smiles:
            raise HTTPException(
                status_code=400,
                detail=f"Could not resolve SMILES structure for '{drug_name}'.",
            )
    fp = generate_morgan_fingerprint(smiles, radius=2, n_bits=len(state["fp_cols"]))
    return canonical, meta, smiles, fp


def _classify_sensitivity(pred_ic50: float, drug_meta: Optional[dict]):
    if drug_meta and drug_meta.get("ic50_std", 0) > 0:
        z_score = (pred_ic50 - drug_meta["ic50_mean"]) / drug_meta["ic50_std"]
        if z_score < -0.45:
            return "Sensitive", float(z_score)
        if z_score > 0.45:
            return "Resistant", float(z_score)
        return "Intermediate", float(z_score)
    return ("Sensitive" if pred_ic50 < 0.0 else "Resistant"), None


def _run_full_inference(canonical_cell: str, gene_features: np.ndarray, canonical_drug: str, drug_meta: Optional[dict], smiles: str, drug_features: np.ndarray):
    models = state["models"]
    x_input = np.concatenate([gene_features, drug_features])
    x_tensor = torch.tensor(x_input, dtype=torch.float32).unsqueeze(0)

    ens_preds = []
    attn_list = []
    with torch.no_grad():
        for m in models:
            m.eval()
            out, attn = m.forward_with_attention(x_tensor)
            ens_preds.append(float(out.item()))
            attn_list.append(attn.squeeze(0).numpy())

    pred_ic50 = float(np.mean(ens_preds))
    ens_std = float(np.std(ens_preds))

    # MC-Dropout + Ensemble spread for confidence
    mc_preds = list(ens_preds)
    primary_model = models[0]
    primary_model.train()
    with torch.no_grad():
        for _ in range(12):
            mc_preds.append(float(primary_model(x_tensor).item()))
    primary_model.eval()
    total_std = float(np.std(mc_preds))
    confidence = int(np.clip(round(98.0 * np.exp(-0.28 * (total_std + ens_std))), 45, 97))

    q90 = state["conformal_q90"]
    interval = [round(pred_ic50 - q90, 2), round(pred_ic50 + q90, 2)]

    sensitivity, z_score = _classify_sensitivity(pred_ic50, drug_meta)

    # Captum Integrated Gradients on primary model
    ig = IntegratedGradients(primary_model)
    baseline = torch.zeros_like(x_tensor)
    attributions = ig.attribute(inputs=x_tensor, baselines=baseline, n_steps=20)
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

    # Combine Integrated Gradients + Cross-Attention weights for KEGG pathways
    mask_np = state["mask"].numpy()
    mean_attn = np.mean(attn_list, axis=0) if attn_list else np.zeros(len(state["pathway_names"]))
    pathway_scores = []
    for p_idx, p_name in enumerate(state["pathway_names"]):
        g_idxs = np.where(mask_np[p_idx] > 0)[0]
        ig_score = float(np.mean(np.abs(gene_attrs[g_idxs]))) if len(g_idxs) > 0 else 0.0
        attn_score = float(mean_attn[p_idx]) if p_idx < len(mean_attn) else 0.0
        pathway_scores.append((p_name, ig_score, attn_score))

    max_ig_pw = max((s[1] for s in pathway_scores), default=1.0) or 1.0
    max_attn_pw = max((s[2] for s in pathway_scores), default=1.0) or 1.0
    combined_pw = [
        (p_name, 0.65 * (ig_s / max_ig_pw) + 0.35 * (at_s / max_attn_pw), at_s)
        for p_name, ig_s, at_s in pathway_scores
    ]
    combined_pw.sort(key=lambda item: item[1], reverse=True)
    top_pathways = [
        {"name": p_name, "val": round(float(score), 4), "attention": round(float(at_s), 4)}
        for p_name, score, at_s in combined_pw[:5]
    ]

    # Gene x Pathway matrix for heatmap visualization
    heatmap_genes = [g["name"] for g in top_genes]
    heatmap_pathways = [p["name"] for p in top_pathways]
    pw_name_to_idx = {n: i for i, n in enumerate(state["pathway_names"])}
    heatmap = []
    for g_name in heatmap_genes:
        g_idx = state["gene_to_idx"][g_name]
        row_vals = []
        for p_name in heatmap_pathways:
            p_idx = pw_name_to_idx[p_name]
            in_pw = float(mask_np[p_idx, g_idx]) > 0
            row_vals.append(round(float(abs(gene_attrs[g_idx]) / max_gene_attr), 3) if in_pw else 0.0)
        heatmap.append(row_vals)

    experimental_ic50 = state["gdsc2_ref"].get((canonical_cell, canonical_drug))

    # Mechanistic research summary
    lead_genes = ", ".join(f"{g['name']} (Z={g['z_expr']:+.1f}, {g['direction']})" for g in top_genes[:3])
    lead_pws = ", ".join(p["name"] for p in top_pathways[:2])
    z_txt = f" (Z={z_score:+.2f} vs GDSC2 drug mean)" if z_score is not None else ""
    summary = (
        f"For {canonical_cell} treated with {canonical_drug} (target: {drug_meta.get('putative_target', 'External') if drug_meta else 'External'}), "
        f"the Cross-Attention BINN ensemble predicts LN_IC50 = {pred_ic50:.2f}{z_txt}, classified as {sensitivity} "
        f"(90% conformal interval [{interval[0]}, {interval[1]}]). "
        f"Integrated Gradients and pathway attention highlight {lead_pws} driven by {lead_genes}."
    )

    return {
        "cell_line": canonical_cell,
        "drug": canonical_drug,
        "smiles": smiles,
        "predicted_ic50": round(pred_ic50, 2),
        "conformal_interval": interval,
        "sensitivity": sensitivity,
        "z_score": round(z_score, 2) if z_score is not None else None,
        "confidence": confidence,
        "putative_target": drug_meta.get("putative_target") if drug_meta else "External Compound",
        "drug_pathway": drug_meta.get("pathway_name") if drug_meta else "Custom SMILES",
        "drug_ic50_median": round(drug_meta["ic50_median"], 2) if drug_meta else None,
        "drug_ic50_range": [round(drug_meta["ic50_min"], 2), round(drug_meta["ic50_max"], 2)] if drug_meta else None,
        "experimental_ic50": round(experimental_ic50, 2) if experimental_ic50 is not None else None,
        "genes": top_genes,
        "pathways": top_pathways,
        "heatmap": {"genes": heatmap_genes, "pathways": heatmap_pathways, "values": heatmap},
        "explanation": summary,
    }


@app.get("/health")
def health():
    loaded = len(state["models"]) > 0
    return {
        "status": "ok" if loaded else "model_not_loaded",
        "model_loaded": loaded,
        "ensemble_size": len(state["models"]),
        "cell_lines_count": len(state["expr_df"]) if state["expr_df"] is not None else 0,
        "drugs_count": len(state["drug_metadata"]),
    }


@app.get("/metadata")
def get_metadata():
    if not state["models"]:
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
        "genes": state["gene_cols"],
        "pathways": state["pathway_names"],
        "model_metrics": state["model_metrics"],
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    if not state["models"]:
        raise HTTPException(status_code=503, detail="Model is still loading or not trained yet.")
    canonical_cell, gene_features = _resolve_cell_features(request.cell_line)
    canonical_drug, drug_meta, smiles, drug_features = _resolve_drug(request.drug)
    return _run_full_inference(canonical_cell, gene_features, canonical_drug, drug_meta, smiles, drug_features)


@app.post("/perturb")
def perturb_predict(request: PerturbRequest):
    if not state["models"]:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    canonical_cell, base_genes = _resolve_cell_features(request.cell_line)
    canonical_drug, drug_meta, smiles, drug_features = _resolve_drug(request.drug)

    perturbed_genes = base_genes.copy()
    applied = {}
    for g_name, z_val in request.gene_overrides.items():
        idx = state["gene_to_idx"].get(g_name.strip().upper()) or state["gene_to_idx"].get(g_name.strip())
        if idx is not None:
            val = float(np.clip(z_val, -5.0, 5.0))
            perturbed_genes[idx] = val
            applied[state["gene_cols"][idx]] = val

    base_res = _run_full_inference(canonical_cell, base_genes, canonical_drug, drug_meta, smiles, drug_features)
    pert_res = _run_full_inference(canonical_cell, perturbed_genes, canonical_drug, drug_meta, smiles, drug_features)
    pert_res["baseline_ic50"] = base_res["predicted_ic50"]
    pert_res["delta_ic50"] = round(pert_res["predicted_ic50"] - base_res["predicted_ic50"], 3)
    pert_res["applied_overrides"] = applied
    return pert_res


@app.post("/predict-custom")
def predict_custom(request: CustomPredictRequest):
    if not state["models"]:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    # Start from training-mean expression (Z = 0) and populate matched genes
    total_cell_dim = len(state["gene_cols"]) + len(state["omics_cols"])
    gene_features = np.zeros(total_cell_dim, dtype=np.float32)
    matched = 0
    upper_map = {g.upper(): i for i, g in enumerate(state["gene_cols"])}
    for g_sym, val in request.gene_expression.items():
        idx = upper_map.get(g_sym.strip().upper())
        if idx is not None:
            gene_features[idx] = (float(val) - state["scaler_mean"][idx]) / state["scaler_scale"][idx]
            matched += 1

    if matched == 0:
        raise HTTPException(status_code=400, detail="None of the provided gene symbols matched the 800 KEGG model genes.")

    canonical_drug, drug_meta, smiles, drug_features = _resolve_drug(request.drug)
    res = _run_full_inference(request.sample_name, gene_features, canonical_drug, drug_meta, smiles, drug_features)
    res["matched_genes_count"] = matched
    return res


@app.post("/screen")
def screen_all_drugs(request: ScreenRequest):
    if not state["models"]:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    canonical_cell, gene_features = _resolve_cell_features(request.cell_line)
    drug_names = state["drug_names_ordered"]
    fp_mat = state["drug_fp_matrix"]
    n_drugs = len(drug_names)

    Xg = np.repeat(gene_features[None, :], n_drugs, axis=0)
    X = np.concatenate([Xg, fp_mat], axis=1)
    x_tensor = torch.tensor(X, dtype=torch.float32)

    ens_preds = []
    with torch.no_grad():
        for m in state["models"]:
            m.eval()
            ens_preds.append(m(x_tensor).squeeze(-1).numpy())
    mean_preds = np.mean(ens_preds, axis=0)

    results = []
    for i, d_name in enumerate(drug_names):
        pred = float(mean_preds[i])
        meta = state["drug_metadata"][d_name]
        sensitivity, z_score = _classify_sensitivity(pred, meta)
        exp_val = state["gdsc2_ref"].get((canonical_cell, d_name))
        results.append({
            "drug": d_name,
            "putative_target": meta.get("putative_target", "Unknown"),
            "drug_pathway": meta.get("pathway_name", "Other"),
            "predicted_ic50": round(pred, 2),
            "z_score": round(z_score, 2) if z_score is not None else 0.0,
            "sensitivity": sensitivity,
            "drug_ic50_median": round(meta["ic50_median"], 2),
            "experimental_ic50": round(exp_val, 2) if exp_val is not None else None,
        })

    results.sort(key=lambda r: r["z_score"])
    k = max(1, min(request.top_k, len(results)))
    return {
        "cell_line": canonical_cell,
        "total_drugs_screened": n_drugs,
        "top_sensitive": results[:k],
        "top_resistant": results[-min(10, len(results)):][::-1],
    }


@app.get("/molecule/{drug_name}")
def get_molecule_svg(drug_name: str):
    if not state["models"]:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    _, _, smiles, _ = _resolve_drug(drug_name)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise HTTPException(status_code=400, detail="Invalid molecule SMILES.")
    drawer = rdMolDraw2D.MolDraw2DSVG(360, 220)
    opts = drawer.drawOptions()
    opts.setBackgroundColour((0.043, 0.063, 0.055, 0.0))
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    return Response(content=svg, media_type="image/svg+xml")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=False)
