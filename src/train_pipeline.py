import json
import logging
import os
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.biology.kegg_pathways import load_cancer_pathway_mapping
from src.data.preprocessing import (
    load_and_preprocess_cnv,
    load_and_preprocess_mutations,
    load_gdsc_response,
    load_rnaseq_tpm_expression,
)
from src.evaluation.metrics import evaluate_predictions, print_metrics
from src.features.drug_representation import encode_drug_dataset
from src.models.baselines import train_ridge, train_xgboost
from src.models.biological_nn import BiologicallyInformedNN
from src.models.mlp import DrugResponseDataset, ExpressionMLP, train_mlp

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/train_config.yaml") -> dict:
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {
        "data": {
            "gdsc2_parquet": "data/processed/gdsc2_response.parquet",
            "gdsc2_excel": "data/raw/GDSC2_fitted_dose_response_27Oct23.xlsx",
            "rnaseq_csv": "data/raw/rnaseq_merged_rsem_tpm_20260323.csv",
            "rnaseq_cache": "data/processed/rnaseq_kegg_tpm.parquet",
            "kegg_cache": "data/processed/kegg_pathways.json",
            "smiles_cache": "data/processed/drug_smiles_cache.json",
        },
        "features": {"num_genes": 800, "morgan_bits": 512, "morgan_radius": 2},
        "split": {"test_size": 0.15, "val_size": 0.15, "random_state": 42},
        "model": {"hidden_dim": 256, "num_attention_heads": 4, "dropout": 0.2, "ensemble_size": 3},
        "training": {
            "epochs": 25,
            "batch_size": 512,
            "learning_rate": 0.0015,
            "weight_decay": 0.0001,
            "patience": 6,
            "ranking_loss_weight": 0.25,
            "conformal_alpha": 0.10,
        },
    }


def train_binn_with_ranking(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 25,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    patience: int = 6,
    ranking_weight: float = 0.25,
    device: str = "cpu",
) -> nn.Module:
    model.to(device)
    mse_crit = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            preds = model(X_b)
            loss = mse_crit(preds, y_b)
            if ranking_weight > 0 and preds.size(0) > 1:
                perm = torch.randperm(preds.size(0), device=device)
                rank_loss = nn.functional.smooth_l1_loss(preds - preds[perm], y_b - y_b[perm])
                loss = loss + ranking_weight * rank_loss
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X_b.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                val_loss += mse_crit(model(X_b), y_b).item() * X_b.size(0)
        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        if epoch % 5 == 0 or epoch == epochs - 1:
            logger.info(f"Epoch {epoch:2d}/{epochs} - Train Loss: {train_loss:.4f} - Val MSE: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_loader(model: nn.Module, loader: DataLoader, device: str = "cpu") -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for X_b, _ in loader:
            preds.append(model(X_b.to(device)).cpu().numpy().flatten())
    return np.concatenate(preds)


def compute_per_drug_correlations(drugs: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    df = pd.DataFrame({"drug": drugs, "y_true": y_true, "y_pred": y_pred})
    pearsons, spearmans = [], []
    for _, grp in df.groupby("drug"):
        if len(grp) >= 10 and np.std(grp["y_pred"]) > 0 and np.std(grp["y_true"]) > 0:
            p, _ = pearsonr(grp["y_true"], grp["y_pred"])
            s, _ = spearmanr(grp["y_true"], grp["y_pred"])
            if not np.isnan(p):
                pearsons.append(p)
            if not np.isnan(s):
                spearmans.append(s)
    return {
        "mean_per_drug_pearson": round(float(np.mean(pearsons)), 4) if pearsons else 0.0,
        "mean_per_drug_spearman": round(float(np.mean(spearmans)), 4) if spearmans else 0.0,
        "num_evaluated_drugs": len(pearsons),
    }


def run_pipeline(config_path: str = "configs/train_config.yaml"):
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]
    split_cfg = cfg["split"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    num_genes = feat_cfg["num_genes"]
    n_bits = feat_cfg["morgan_bits"]
    epochs = train_cfg["epochs"]

    # 1. Load Real KEGG Cancer Pathways
    pathway_map = load_cancer_pathway_mapping(data_cfg["kegg_cache"])
    pathway_names = list(pathway_map.keys())
    all_kegg_genes = sorted({g for genes in pathway_map.values() for g in genes})

    # 2. Load GDSC2 Drug Response
    resp_path = data_cfg["gdsc2_parquet"] if os.path.exists(data_cfg["gdsc2_parquet"]) else data_cfg["gdsc2_excel"]
    resp_df = load_gdsc_response(resp_path)

    # 3. Load Real RNA-seq TPM Expression + Mutations + CNV
    expr_full = load_rnaseq_tpm_expression(
        data_cfg["rnaseq_csv"],
        allowed_genes=all_kegg_genes,
        cache_path=data_cfg["rnaseq_cache"],
    )
    mut_df = load_and_preprocess_mutations(
        file_path=data_cfg.get("mutations_csv", "data/raw/mutations_summary_20260724.csv"),
        cache_path=data_cfg.get("mutations_cache", "data/processed/mutations_processed.parquet"),
        top_genes=feat_cfg.get("top_mut_genes", 150),
    )
    cnv_df = load_and_preprocess_cnv(
        file_path=data_cfg.get("cnv_csv", "data/raw/cnv_summary_20260804.csv"),
        cache_path=data_cfg.get("cnv_cache", "data/processed/cnv_processed.parquet"),
        top_genes=feat_cfg.get("top_cnv_genes", 200),
    )
    mut_cols = [c for c in mut_df.columns if c != "SANGER_MODEL_ID"]
    cnv_cols = [c for c in cnv_df.columns if c != "SANGER_MODEL_ID"]

    # 4. Drug Representation (512-bit Morgan fingerprints)
    unique_drugs = sorted(resp_df["DRUG_NAME"].dropna().unique().tolist())
    drug_features = encode_drug_dataset(
        unique_drugs,
        radius=feat_cfg["morgan_radius"],
        n_bits=n_bits,
        cache_path=data_cfg["smiles_cache"],
    )
    valid_drugs = drug_features.dropna(subset=["SMILES"]).copy()
    logger.info(f"Using {len(valid_drugs)}/{len(unique_drugs)} drugs with valid SMILES.")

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

    group_cols = ["SANGER_MODEL_ID", "CELL_LINE_NAME", "DRUG_NAME"] if "SANGER_MODEL_ID" in resp_valid.columns else ["CELL_LINE_NAME", "DRUG_NAME"]
    resp_agg = resp_valid.groupby(group_cols, as_index=False)["LN_IC50"].mean()

    matched_expr = expr_full[expr_full["SANGER_MODEL_ID"].isin(resp_agg["SANGER_MODEL_ID"].unique())].drop_duplicates("SANGER_MODEL_ID").copy()
    candidate_genes = [c for c in matched_expr.columns if c not in ("SANGER_MODEL_ID", "CELL_LINE_NAME")]

    variances = matched_expr[candidate_genes].var().sort_values(ascending=False)
    gene_cols = variances.head(num_genes).index.tolist()
    fp_cols = [c for c in valid_drugs.columns if c.startswith("FP_")]

    # Merge multi-omics (mutations + CNV) onto matched cell lines with missingness indicators
    mut_sids = set(mut_df["SANGER_MODEL_ID"])
    cnv_sids = set(cnv_df["SANGER_MODEL_ID"])
    matched_expr["HAS_MUTATION_PROFILE"] = matched_expr["SANGER_MODEL_ID"].isin(mut_sids).astype(np.float32)
    matched_expr["HAS_CNV_PROFILE"] = matched_expr["SANGER_MODEL_ID"].isin(cnv_sids).astype(np.float32)
    matched_expr = matched_expr.merge(mut_df, on="SANGER_MODEL_ID", how="left").merge(cnv_df, on="SANGER_MODEL_ID", how="left")
    omics_cols = ["HAS_MUTATION_PROFILE", "HAS_CNV_PROFILE"] + mut_cols + cnv_cols
    matched_expr[omics_cols] = matched_expr[omics_cols].fillna(0.0)
    cell_feature_cols = gene_cols + omics_cols

    # 5. Leakage-safe cell-line split
    all_sids = matched_expr["SANGER_MODEL_ID"].unique()
    train_val_sids, test_sids = train_test_split(
        all_sids, test_size=split_cfg["test_size"], random_state=split_cfg["random_state"]
    )
    val_rel = split_cfg["val_size"] / (1.0 - split_cfg["test_size"])
    train_sids, val_sids = train_test_split(
        train_val_sids, test_size=val_rel, random_state=split_cfg["random_state"]
    )

    scaler = StandardScaler()
    train_mask = matched_expr["SANGER_MODEL_ID"].isin(train_sids)
    scaler.fit(matched_expr.loc[train_mask, cell_feature_cols].values)

    scaled_vals = scaler.transform(matched_expr[cell_feature_cols].values).astype(np.float32)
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
        return X, y, sub["DRUG_NAME"].values

    X_train, y_train, _ = build_xy(resp_agg[resp_agg["SANGER_MODEL_ID"].isin(train_sids)])
    X_val, y_val, _ = build_xy(resp_agg[resp_agg["SANGER_MODEL_ID"].isin(val_sids)])
    X_test, y_test, test_drugs = build_xy(resp_agg[resp_agg["SANGER_MODEL_ID"].isin(test_sids)])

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

    train_loader = DataLoader(train_dataset, batch_size=train_cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1024)
    test_loader = DataLoader(test_dataset, batch_size=1024)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mlp = ExpressionMLP(input_dim=X_train.shape[1], hidden_dim1=256, hidden_dim2=128)
    mlp = train_mlp(mlp, train_loader, val_loader, epochs=epochs, patience=train_cfg["patience"], device=device)
    mlp_preds = predict_loader(mlp, test_loader, device=device)
    metrics_summary["Standard MLP"] = {k: round(float(v), 4) for k, v in evaluate_predictions(y_test, mlp_preds).items()}
    print_metrics("Standard MLP", metrics_summary["Standard MLP"])

    # 8. Cross-Attention Biologically-Informed NN Ensemble
    logger.info("=== Running Cross-Attention BINN Ensemble ===")
    gene_to_idx = {g: i for i, g in enumerate(gene_cols)}
    mask = torch.zeros((len(pathway_names), len(gene_cols)), dtype=torch.float32)
    for p_idx, p_name in enumerate(pathway_names):
        for g in pathway_map[p_name]:
            if g in gene_to_idx:
                mask[p_idx, gene_to_idx[g]] = 1.0

    logger.info(f"Built KEGG mask {tuple(mask.shape)} with {int(mask.sum().item())} biological edges.")

    ensemble_size = model_cfg["ensemble_size"]
    ensemble_models = []
    val_preds_list = []
    test_preds_list = []

    for member_idx in range(ensemble_size):
        torch.manual_seed(42 + member_idx)
        np.random.seed(42 + member_idx)
        logger.info(f"--- Training BINN Ensemble Member {member_idx + 1}/{ensemble_size} ---")
        member = BiologicallyInformedNN(
            gene_dim=len(gene_cols),
            num_pathways=len(pathway_names),
            drug_dim=len(fp_cols),
            mask=mask,
            hidden_dim=model_cfg["hidden_dim"],
            num_heads=model_cfg["num_attention_heads"],
            dropout=model_cfg["dropout"],
            omics_dim=len(omics_cols),
        )
        member = train_binn_with_ranking(
            member,
            train_loader,
            val_loader,
            epochs=epochs,
            lr=train_cfg["learning_rate"],
            weight_decay=train_cfg["weight_decay"],
            patience=train_cfg["patience"],
            ranking_weight=train_cfg["ranking_loss_weight"],
            device=device,
        )
        val_preds_list.append(predict_loader(member, val_loader, device=device))
        test_preds_list.append(predict_loader(member, test_loader, device=device))
        ensemble_models.append(member.to("cpu"))

    single_test_preds = test_preds_list[0]
    metrics_summary["Cross-Attn BINN (Single)"] = {
        k: round(float(v), 4) for k, v in evaluate_predictions(y_test, single_test_preds).items()
    }
    print_metrics("Cross-Attn BINN (Single)", metrics_summary["Cross-Attn BINN (Single)"])

    ens_val_preds = np.mean(val_preds_list, axis=0)
    ens_test_preds = np.mean(test_preds_list, axis=0)
    metrics_summary["Cross-Attn BINN (Ensemble)"] = {
        k: round(float(v), 4) for k, v in evaluate_predictions(y_test, ens_test_preds).items()
    }
    print_metrics("Cross-Attn BINN (Ensemble)", metrics_summary["Cross-Attn BINN (Ensemble)"])

    per_drug_stats = compute_per_drug_correlations(test_drugs, y_test, ens_test_preds)
    logger.info(f"Per-drug ranking metrics (unseen cell lines): {per_drug_stats}")

    # Split Conformal Calibration on Validation Residuals
    val_residuals = np.abs(y_val - ens_val_preds)
    alpha = train_cfg["conformal_alpha"]
    conformal_q90 = float(np.quantile(val_residuals, 1.0 - alpha))
    coverage = float(np.mean(np.abs(y_test - ens_test_preds) <= conformal_q90))
    logger.info(f"Conformal 90% interval half-width (q90): ±{conformal_q90:.4f} (test coverage: {coverage:.3f})")

    # 9. Save Artifacts for Inference API
    os.makedirs("models", exist_ok=True)
    torch.save(ensemble_models[0].state_dict(), "models/binn_weights.pt")
    for idx, m in enumerate(ensemble_models):
        torch.save(m.state_dict(), f"models/binn_ensemble_{idx}.pt")

    torch.save(mask, "models/mask.pt")
    torch.save(pathway_names, "models/pathway_names.pt")
    torch.save(gene_cols, "models/gene_cols.pt")
    torch.save(omics_cols, "models/omics_cols.pt")
    torch.save(fp_cols, "models/fp_cols.pt")
    torch.save(torch.tensor(scaler.mean_, dtype=torch.float32), "models/scaler_mean.pt")
    torch.save(torch.tensor(scaler.scale_, dtype=torch.float32), "models/scaler_scale.pt")

    expr_full_merged = expr_full[["SANGER_MODEL_ID", "CELL_LINE_NAME"] + gene_cols].drop_duplicates(subset=["CELL_LINE_NAME"]).copy()
    expr_full_merged.to_parquet("models/expr_subset.parquet", index=False)

    omics_full = expr_full[["SANGER_MODEL_ID", "CELL_LINE_NAME"]].drop_duplicates(subset=["CELL_LINE_NAME"]).copy()
    omics_full["HAS_MUTATION_PROFILE"] = omics_full["SANGER_MODEL_ID"].isin(mut_sids).astype(np.float32)
    omics_full["HAS_CNV_PROFILE"] = omics_full["SANGER_MODEL_ID"].isin(cnv_sids).astype(np.float32)
    omics_full = omics_full.merge(mut_df, on="SANGER_MODEL_ID", how="left").merge(cnv_df, on="SANGER_MODEL_ID", how="left")
    omics_full[omics_cols] = omics_full[omics_cols].fillna(0.0)
    omics_full[["SANGER_MODEL_ID", "CELL_LINE_NAME"] + omics_cols].to_parquet("models/omics_subset.parquet", index=False)

    with open("models/drug_metadata.json", "w") as f:
        json.dump(drug_metadata, f, indent=2)

    dataset_stats = {
        "total_cell_lines_expression": int(len(expr_full_merged)),
        "matched_gdsc2_cell_lines": int(len(matched_expr)),
        "num_drugs": int(len(drug_metadata)),
        "num_genes": int(len(gene_cols)),
        "num_omics_features": int(len(omics_cols)),
        "num_pathways": int(len(pathway_names)),
        "pathway_edges": int(mask.sum().item()),
        "ensemble_size": int(ensemble_size),
        "conformal_q90": round(conformal_q90, 4),
        "conformal_test_coverage": round(coverage, 4),
        "per_drug_metrics": per_drug_stats,
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "metrics": metrics_summary,
    }
    with open("models/model_metrics.json", "w") as f:
        json.dump(dataset_stats, f, indent=2)

    logger.info("Saved ensemble weights, conformal calibration, and metrics to models/")


if __name__ == "__main__":
    run_pipeline()
