import json
import logging
import os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.biology.kegg_pathways import load_cancer_pathway_mapping
from src.data.preprocessing import load_gdsc_response, load_rnaseq_tpm_expression
from src.evaluation.metrics import evaluate_predictions, print_metrics
from src.features.drug_representation import encode_drug_dataset
from src.models.baselines import train_ridge, train_xgboost
from src.models.biological_nn import BiologicallyInformedNN
from src.models.mlp import DrugResponseDataset, ExpressionMLP, train_mlp

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_pipeline(num_genes: int = 800, n_bits: int = 512, epochs: int = 25):
    # 1. Load Real KEGG Cancer Pathways
    pathway_map = load_cancer_pathway_mapping("data/processed/kegg_pathways.json")
    pathway_names = list(pathway_map.keys())
    all_kegg_genes = sorted({g for genes in pathway_map.values() for g in genes})

    # 2. Load GDSC2 Drug Response
    resp_path = (
        "data/processed/gdsc2_response.parquet"
        if os.path.exists("data/processed/gdsc2_response.parquet")
        else "data/raw/GDSC2_fitted_dose_response_27Oct23.xlsx"
    )
    resp_df = load_gdsc_response(resp_path)

    # 3. Load Real RNA-seq TPM Expression
    expr_full = load_rnaseq_tpm_expression(
        "data/raw/rnaseq_merged_rsem_tpm_20260323.csv",
        allowed_genes=all_kegg_genes,
        cache_path="data/processed/rnaseq_kegg_tpm.parquet",
    )

    # 4. Drug Representation (512-bit Morgan fingerprints)
    unique_drugs = sorted(resp_df["DRUG_NAME"].dropna().unique().tolist())
    drug_features = encode_drug_dataset(
        unique_drugs,
        radius=2,
        n_bits=n_bits,
        cache_path="data/processed/drug_smiles_cache.json",
    )
    valid_drugs = drug_features.dropna(subset=["SMILES"]).copy()
    logger.info(f"Using {len(valid_drugs)}/{len(unique_drugs)} drugs with valid SMILES.")

    # Compute per-drug GDSC2 metadata & IC50 distribution stats
    resp_valid = resp_df[resp_df["DRUG_NAME"].isin(valid_drugs["DRUG_NAME"])].copy()
    smiles_lookup = dict(zip(valid_drugs["DRUG_NAME"], valid_drugs["SMILES"]))
    drug_metadata = {}
    for drug_name, grp in resp_valid.groupby("DRUG_NAME"):
        ic50_vals = grp["LN_IC50"].dropna()
        if len(ic50_vals) == 0:
            continue
        target_vals = grp["PUTATIVE_TARGET"].dropna().unique().tolist() if "PUTATIVE_TARGET" in grp else []
        pw_vals = grp["PATHWAY_NAME"].dropna().unique().tolist() if "PATHWAY_NAME" in grp else []
        drug_metadata[drug_name] = {
            "smiles": smiles_lookup.get(drug_name),
            "putative_target": ", ".join(map(str, target_vals[:2])) if target_vals else "Unknown",
            "pathway_name": str(pw_vals[0]) if pw_vals else "Other",
            "n_tested": int(len(ic50_vals)),
            "ic50_mean": float(ic50_vals.mean()),
            "ic50_median": float(ic50_vals.median()),
            "ic50_std": float(ic50_vals.std(ddof=0)) if len(ic50_vals) > 1 else 1.0,
            "ic50_q25": float(ic50_vals.quantile(0.25)),
            "ic50_q75": float(ic50_vals.quantile(0.75)),
            "ic50_min": float(ic50_vals.min()),
            "ic50_max": float(ic50_vals.max()),
        }

    # Deduplicate (SANGER_MODEL_ID, DRUG_NAME) response records
    group_cols = ["SANGER_MODEL_ID", "CELL_LINE_NAME", "DRUG_NAME"] if "SANGER_MODEL_ID" in resp_valid.columns else ["CELL_LINE_NAME", "DRUG_NAME"]
    resp_agg = resp_valid.groupby(group_cols, as_index=False)["LN_IC50"].mean()

    # Match expression cell lines present in GDSC2
    matched_expr = expr_full[expr_full["SANGER_MODEL_ID"].isin(resp_agg["SANGER_MODEL_ID"].unique())].drop_duplicates("SANGER_MODEL_ID").copy()
    candidate_genes = [c for c in matched_expr.columns if c not in ("SANGER_MODEL_ID", "CELL_LINE_NAME")]

    # Select top high-variance KEGG genes across matched cell lines
    variances = matched_expr[candidate_genes].var().sort_values(ascending=False)
    gene_cols = variances.head(num_genes).index.tolist()
    fp_cols = [c for c in valid_drugs.columns if c.startswith("FP_")]

    # 5. Leakage-safe cell-line split
    all_sids = matched_expr["SANGER_MODEL_ID"].unique()
    train_val_sids, test_sids = train_test_split(all_sids, test_size=0.15, random_state=42)
    train_sids, val_sids = train_test_split(train_val_sids, test_size=0.15 / 0.85, random_state=42)

    # Fit StandardScaler ONLY on training cell lines
    scaler = StandardScaler()
    train_mask = matched_expr["SANGER_MODEL_ID"].isin(train_sids)
    scaler.fit(matched_expr.loc[train_mask, gene_cols].values)

    scaled_vals = scaler.transform(matched_expr[gene_cols].values).astype(np.float32)
    sid_to_expr = {sid: scaled_vals[i] for i, sid in enumerate(matched_expr["SANGER_MODEL_ID"].values)}

    drug_fp_map = {
        row["DRUG_NAME"]: np.array([row[c] for c in fp_cols], dtype=np.float32)
        for _, row in valid_drugs.iterrows()
    }

    def build_xy(sub_df: pd.DataFrame):
        valid = sub_df["SANGER_MODEL_ID"].isin(sid_to_expr) & sub_df["DRUG_NAME"].isin(drug_fp_map)
        sub = sub_df[valid]
        Xg = np.stack([sid_to_expr[s] for s in sub["SANGER_MODEL_ID"].values])
        Xd = np.stack([drug_fp_map[d] for d in sub["DRUG_NAME"].values])
        X = np.concatenate([Xg, Xd], axis=1)
        y = sub["LN_IC50"].values.astype(np.float32)
        return X, y

    X_train, y_train = build_xy(resp_agg[resp_agg["SANGER_MODEL_ID"].isin(train_sids)])
    X_val, y_val = build_xy(resp_agg[resp_agg["SANGER_MODEL_ID"].isin(val_sids)])
    X_test, y_test = build_xy(resp_agg[resp_agg["SANGER_MODEL_ID"].isin(test_sids)])

    logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    metrics_summary = {}

    # 6. Baselines
    logger.info("=== Running Baselines ===")
    ridge_model = train_ridge(X_train, y_train, alpha=100.0)
    ridge_preds = ridge_model.predict(X_test)
    metrics_summary["Ridge Regression"] = {k: round(float(v), 4) for k, v in evaluate_predictions(y_test, ridge_preds).items()}
    print_metrics("Ridge Regression", metrics_summary["Ridge Regression"])

    xgb_model = train_xgboost(X_train, y_train, n_estimators=100, learning_rate=0.1, max_depth=5)
    xgb_preds = xgb_model.predict(X_test)
    metrics_summary["XGBoost"] = {k: round(float(v), 4) for k, v in evaluate_predictions(y_test, xgb_preds).items()}
    print_metrics("XGBoost", metrics_summary["XGBoost"])

    # 7. Standard MLP
    logger.info("=== Running PyTorch MLP ===")
    train_dataset = DrugResponseDataset(X_train, y_train)
    val_dataset = DrugResponseDataset(X_val, y_val)
    test_dataset = DrugResponseDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1024)
    test_loader = DataLoader(test_dataset, batch_size=1024)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mlp = ExpressionMLP(input_dim=X_train.shape[1], hidden_dim1=256, hidden_dim2=128)
    mlp = train_mlp(mlp, train_loader, val_loader, epochs=epochs, patience=5, device=device)

    mlp.eval()
    mlp_preds = []
    with torch.no_grad():
        for X_b, _ in test_loader:
            mlp_preds.append(mlp(X_b.to(device)).cpu().numpy().flatten())
    mlp_preds = np.concatenate(mlp_preds)
    metrics_summary["Standard MLP"] = {k: round(float(v), 4) for k, v in evaluate_predictions(y_test, mlp_preds).items()}
    print_metrics("Standard MLP", metrics_summary["Standard MLP"])

    # 8. Biologically-Informed NN (Real KEGG Pathway Mask)
    logger.info("=== Running Biologically-Informed NN ===")
    gene_to_idx = {g: i for i, g in enumerate(gene_cols)}
    mask = torch.zeros((len(pathway_names), len(gene_cols)), dtype=torch.float32)
    for p_idx, p_name in enumerate(pathway_names):
        for g in pathway_map[p_name]:
            if g in gene_to_idx:
                mask[p_idx, gene_to_idx[g]] = 1.0

    logger.info(f"Built KEGG mask {tuple(mask.shape)} with {int(mask.sum().item())} biological edges.")

    binn = BiologicallyInformedNN(
        gene_dim=len(gene_cols),
        num_pathways=len(pathway_names),
        drug_dim=len(fp_cols),
        mask=mask,
        hidden_dim=256,
    )
    binn = train_mlp(binn, train_loader, val_loader, epochs=epochs, patience=5, device=device)

    binn.eval()
    binn_preds = []
    with torch.no_grad():
        for X_b, _ in test_loader:
            binn_preds.append(binn(X_b.to(device)).cpu().numpy().flatten())
    binn_preds = np.concatenate(binn_preds)
    metrics_summary["Biologically-Informed NN"] = {k: round(float(v), 4) for k, v in evaluate_predictions(y_test, binn_preds).items()}
    print_metrics("Biologically-Informed NN", metrics_summary["Biologically-Informed NN"])

    # 9. Save Artifacts for Inference API
    os.makedirs("models", exist_ok=True)
    binn_cpu = binn.to("cpu")
    torch.save(binn_cpu.state_dict(), "models/binn_weights.pt")
    torch.save(mask, "models/mask.pt")
    torch.save(pathway_names, "models/pathway_names.pt")
    torch.save(gene_cols, "models/gene_cols.pt")
    torch.save(fp_cols, "models/fp_cols.pt")
    torch.save(torch.tensor(scaler.mean_, dtype=torch.float32), "models/scaler_mean.pt")
    torch.save(torch.tensor(scaler.scale_, dtype=torch.float32), "models/scaler_scale.pt")

    # Save ALL 1,898 real cell lines (raw TPM for the selected 800 genes) for inference
    expr_subset = expr_full[["SANGER_MODEL_ID", "CELL_LINE_NAME"] + gene_cols].drop_duplicates(subset=["CELL_LINE_NAME"])
    expr_subset.to_parquet("models/expr_subset.parquet", index=False)

    with open("models/drug_metadata.json", "w") as f:
        json.dump(drug_metadata, f, indent=2)

    dataset_stats = {
        "total_cell_lines_expression": int(len(expr_subset)),
        "matched_gdsc2_cell_lines": int(len(matched_expr)),
        "num_drugs": int(len(drug_metadata)),
        "num_genes": int(len(gene_cols)),
        "num_pathways": int(len(pathway_names)),
        "pathway_edges": int(mask.sum().item()),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "metrics": metrics_summary,
    }
    with open("models/model_metrics.json", "w") as f:
        json.dump(dataset_stats, f, indent=2)

    logger.info("Saved all trained weights, scaler, pathway metadata, and evaluation metrics to models/")


if __name__ == "__main__":
    run_pipeline()
