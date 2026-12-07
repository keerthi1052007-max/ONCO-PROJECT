import datetime
import hashlib
import json
import logging
import os
import random
import subprocess
import sys
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from experiments.v2.evaluation_v2 import (
    aggregate_seed_metrics,
    calibrate_and_evaluate_conformal,
    compute_regression_and_ranking_metrics,
)
from experiments.v2.preprocess_v2 import (
    fit_and_apply_expression_scaler,
    generate_cell_line_splits,
    preprocess_cnv_train_only,
    preprocess_mutations_train_only,
    select_top_variance_genes,
)
from src.biology.kegg_pathways import load_cancer_pathway_mapping
from src.data.preprocessing import load_gdsc_response, load_rnaseq_tpm_expression
from src.features.drug_representation import generate_morgan_fingerprint
from src.models.baselines import train_ridge
from src.models.biological_nn import BiologicallyInformedNN
from src.models.mlp import DrugResponseDataset, ExpressionMLP, train_mlp

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, text=True).strip()
    except Exception:
        return "unknown"


def get_package_versions() -> dict:
    import captum
    import fastapi
    import rdkit
    import scipy
    import sklearn
    import xgboost

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "rdkit": getattr(rdkit, "__version__", "unknown"),
        "captum": getattr(captum, "__version__", "unknown"),
        "scipy": scipy.__version__,
        "fastapi": fastapi.__version__,
    }


def make_deterministic_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    ds = DrugResponseDataset(X, y)
    gen = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen)


def predict_torch_loader(model: nn.Module, loader: DataLoader, device: str = "cpu") -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for X_b, _ in loader:
            preds.append(model(X_b.to(device)).cpu().numpy().flatten())
    return np.concatenate(preds)


def train_ridge_v2(X_train: np.ndarray, y_train: np.ndarray, alpha: float, seed: int):
    set_all_seeds(seed)
    return train_ridge(X_train, y_train, alpha=alpha)


def train_mlp_v2(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hidden1: int,
    hidden2: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    seed: int,
    device: str = "cpu",
) -> nn.Module:
    set_all_seeds(seed)
    tr_loader = make_deterministic_loader(X_train, y_train, batch_size=batch_size, shuffle=True, seed=seed)
    va_loader = make_deterministic_loader(X_val, y_val, batch_size=1024, shuffle=False, seed=seed)
    model = ExpressionMLP(input_dim=X_train.shape[1], hidden_dim1=hidden1, hidden_dim2=hidden2, dropout_rate=dropout)
    return train_mlp(model, tr_loader, va_loader, epochs=epochs, lr=lr, patience=patience, device=device)


def train_binn_v2(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    gene_dim: int,
    omics_dim: int,
    drug_dim: int,
    mask: torch.Tensor,
    hidden_dim: int,
    num_heads: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    ranking_weight: float,
    seed: int,
    device: str = "cpu",
) -> nn.Module:
    set_all_seeds(seed)
    tr_loader = make_deterministic_loader(X_train, y_train, batch_size=batch_size, shuffle=True, seed=seed)
    va_loader = make_deterministic_loader(X_val, y_val, batch_size=1024, shuffle=False, seed=seed)

    model = BiologicallyInformedNN(
        gene_dim=gene_dim,
        num_pathways=mask.shape[0],
        drug_dim=drug_dim,
        mask=mask,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        dropout=dropout,
        omics_dim=omics_dim,
    ).to(device)

    mse_crit = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_val = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        tr_loss = 0.0
        for X_b, y_b in tr_loader:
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
            tr_loss += loss.item() * X_b.size(0)
        tr_loss /= len(tr_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_b, y_b in va_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                val_loss += mse_crit(model(X_b), y_b).item() * X_b.size(0)
        val_loss /= len(va_loader.dataset)
        scheduler.step(val_loss)
        logger.info(f"[BINN seed={seed}] Epoch {epoch:2d}/{epochs} - Train Loss: {tr_loss:.4f} - Val MSE: {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"[BINN seed={seed}] Early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def execute_v2_pipeline(
    cfg: dict,
    resp_agg: pd.DataFrame,
    expr_df: pd.DataFrame,
    raw_mut_df: pd.DataFrame,
    raw_cnv_df: pd.DataFrame,
    drug_fp_map: dict[str, np.ndarray],
    pathway_map: dict[str, list[str]],
    dataset_hashes: dict[str, str] | None = None,
    run_id: str | None = None,
) -> str:
    """
    Executes the leakage-free V2 experiment pipeline on provided DataFrames and saves all
    reproducibility artifacts into a unique run directory.
    """
    t0 = time.time()
    split_cfg = cfg["split"]
    feat_cfg = cfg["features"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    if run_id is None:
        run_id = f"v2_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = os.path.join(cfg["output_root"], run_id)
    os.makedirs(run_dir, exist_ok=False)

    # 1. Split matched cell lines BEFORE any feature selection or scaling
    matched_expr = expr_df[expr_df["SANGER_MODEL_ID"].isin(resp_agg["SANGER_MODEL_ID"].unique())].drop_duplicates("SANGER_MODEL_ID").copy()
    all_sids = matched_expr["SANGER_MODEL_ID"].astype(str).tolist()
    train_sids, val_sids, test_sids = generate_cell_line_splits(
        all_sids,
        test_size=split_cfg["test_size"],
        val_size=split_cfg["val_size"],
        random_state=split_cfg["random_state"],
        expected_counts=split_cfg.get("expected_counts"),
    )

    with open(os.path.join(run_dir, "splits.json"), "w") as f:
        json.dump({"train_sids": train_sids, "val_sids": val_sids, "test_sids": test_sids}, f, indent=2)

    # 2. Train-only feature selection & scaling
    candidate_genes = [c for c in matched_expr.columns if c not in ("SANGER_MODEL_ID", "CELL_LINE_NAME")]
    gene_cols = select_top_variance_genes(matched_expr, train_sids, candidate_genes, num_genes=feat_cfg["num_genes"])
    expr_map, expr_scaler_params = fit_and_apply_expression_scaler(matched_expr, gene_cols, train_sids)

    mut_map, mut_cols, mut_info = preprocess_mutations_train_only(
        raw_mut_df, all_sids, train_sids, top_genes=feat_cfg["top_mut_genes"]
    )
    cnv_map, cnv_cols, cnv_info = preprocess_cnv_train_only(
        raw_cnv_df, all_sids, train_sids, top_genes=feat_cfg["top_cnv_genes"]
    )

    # Build KEGG mask for selected RNA genes
    pathway_names = list(pathway_map.keys())
    gene_to_idx = {g: i for i, g in enumerate(gene_cols)}
    mask = torch.zeros((len(pathway_names), len(gene_cols)), dtype=torch.float32)
    for p_idx, p_name in enumerate(pathway_names):
        for g in pathway_map[p_name]:
            if g in gene_to_idx:
                mask[p_idx, gene_to_idx[g]] = 1.0

    # Save feature lists & fitted scaler/imputer parameters
    feat_dir = os.path.join(run_dir, "features")
    os.makedirs(feat_dir, exist_ok=True)
    with open(os.path.join(feat_dir, "gene_cols.json"), "w") as f:
        json.dump(gene_cols, f, indent=2)
    with open(os.path.join(feat_dir, "mut_cols.json"), "w") as f:
        json.dump(mut_cols, f, indent=2)
    with open(os.path.join(feat_dir, "cnv_cols.json"), "w") as f:
        json.dump(cnv_cols, f, indent=2)
    torch.save(mask, os.path.join(feat_dir, "pathway_mask.pt"))
    np.savez(
        os.path.join(feat_dir, "scaler_params.npz"),
        expr_mean=expr_scaler_params["mean"],
        expr_scale=expr_scaler_params["scale"],
        mut_count_mean=mut_info["count_scaler_mean"],
        mut_count_scale=mut_info["count_scaler_scale"],
        cnv_mean=cnv_info["cnv_scaler_mean"],
        cnv_scale=cnv_info["cnv_scaler_scale"],
    )

    # Save manifest
    manifest = {
        "run_id": run_id,
        "created_at": datetime.datetime.now().isoformat(),
        "git_commit_sha": get_git_commit_sha(),
        "dataset_sha256": dataset_hashes or {},
        "package_versions": get_package_versions(),
        "config": cfg,
        "transformations": {
            "mutation_vaf_scaling": mut_info["vaf_scaling"],
            "mutation_count_scaling": mut_info["count_scaling"],
            "cnv_scaling": "log2(clip(CN,0.05,64)/2) + train StandardScaler",
        },
    }
    with open(os.path.join(run_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    resp_train = resp_agg[resp_agg["SANGER_MODEL_ID"].isin(set(train_sids))]
    resp_val = resp_agg[resp_agg["SANGER_MODEL_ID"].isin(set(val_sids))]
    resp_test = resp_agg[resp_agg["SANGER_MODEL_ID"].isin(set(test_sids))]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    drug_dim = len(next(iter(drug_fp_map.values())))
    run_summary = {}

    for mod_name, mod_cfg in cfg["modalities"].items():
        mod_dir = os.path.join(run_dir, mod_name)
        os.makedirs(mod_dir, exist_ok=True)
        use_mut = mod_cfg["use_mutations"]
        use_cnv = mod_cfg["use_cnv"]

        def build_split(sub_df: pd.DataFrame):
            valid = sub_df["SANGER_MODEL_ID"].isin(expr_map) & sub_df["DRUG_NAME"].isin(drug_fp_map)
            sub = sub_df[valid]
            parts = [np.stack([expr_map[s] for s in sub["SANGER_MODEL_ID"].values])]
            if use_mut:
                parts.append(np.stack([mut_map[s] for s in sub["SANGER_MODEL_ID"].values]))
            if use_cnv:
                parts.append(np.stack([cnv_map[s] for s in sub["SANGER_MODEL_ID"].values]))
            parts.append(np.stack([drug_fp_map[d] for d in sub["DRUG_NAME"].values]))
            X = np.concatenate(parts, axis=1).astype(np.float32)
            y = sub["LN_IC50"].values.astype(np.float32)
            return X, y, sub["SANGER_MODEL_ID"].values, sub["DRUG_NAME"].values

        X_tr, y_tr, _, _ = build_split(resp_train)
        X_va, y_va, _, _ = build_split(resp_val)
        X_te, y_te, te_sids, te_drugs = build_split(resp_test)
        omics_dim = (len(mut_cols) if use_mut else 0) + (len(cnv_cols) if use_cnv else 0)

        va_loader = make_deterministic_loader(X_va, y_va, batch_size=1024, shuffle=False, seed=0)
        te_loader = make_deterministic_loader(X_te, y_te, batch_size=1024, shuffle=False, seed=0)

        model_seed_overalls = {"Ridge": [], "MLP": [], "BINN": []}

        for seed in train_cfg["seeds"]:
            seed_dir = os.path.join(mod_dir, f"seed_{seed}")
            os.makedirs(seed_dir, exist_ok=True)

            # 1. Ridge
            ridge = train_ridge_v2(X_tr, y_tr, alpha=model_cfg["ridge_alpha"], seed=seed)
            ridge_val_pred = ridge.predict(X_va)
            ridge_test_pred = ridge.predict(X_te)
            ridge_ckpt = os.path.join(seed_dir, "ridge.joblib")
            joblib.dump(ridge, ridge_ckpt)

            # 2. MLP
            mlp = train_mlp_v2(
                X_tr, y_tr, X_va, y_va,
                hidden1=model_cfg["mlp_hidden1"],
                hidden2=model_cfg["mlp_hidden2"],
                dropout=model_cfg["dropout"],
                epochs=train_cfg["epochs"],
                batch_size=train_cfg["batch_size"],
                lr=train_cfg["learning_rate"],
                patience=train_cfg["patience"],
                seed=seed,
                device=device,
            )
            mlp_val_pred = predict_torch_loader(mlp, va_loader, device=device)
            mlp_test_pred = predict_torch_loader(mlp, te_loader, device=device)
            mlp_ckpt = os.path.join(seed_dir, "mlp.pt")
            torch.save(mlp.cpu().state_dict(), mlp_ckpt)

            # 3. BINN
            binn = train_binn_v2(
                X_tr, y_tr, X_va, y_va,
                gene_dim=len(gene_cols),
                omics_dim=omics_dim,
                drug_dim=drug_dim,
                mask=mask,
                hidden_dim=model_cfg["hidden_dim"],
                num_heads=model_cfg["num_attention_heads"],
                dropout=model_cfg["dropout"],
                epochs=train_cfg["epochs"],
                batch_size=train_cfg["batch_size"],
                lr=train_cfg["learning_rate"],
                weight_decay=train_cfg["weight_decay"],
                patience=train_cfg["patience"],
                ranking_weight=train_cfg["ranking_loss_weight"],
                seed=seed,
                device=device,
            )
            binn_val_pred = predict_torch_loader(binn, va_loader, device=device)
            binn_test_pred = predict_torch_loader(binn, te_loader, device=device)
            binn_ckpt = os.path.join(seed_dir, "binn.pt")
            torch.save(binn.cpu().state_dict(), binn_ckpt)

            # Evaluate, Conformal Calibrate, and Save Artifacts
            seed_metrics = {"seed": seed, "checkpoint_sha256": {
                "ridge": sha256_file(ridge_ckpt),
                "mlp": sha256_file(mlp_ckpt),
                "binn": sha256_file(binn_ckpt),
            }, "models": {}}

            pred_df = pd.DataFrame({
                "SANGER_MODEL_ID": te_sids,
                "DRUG_NAME": te_drugs,
                "y_true": y_te,
                "pred_Ridge": ridge_test_pred,
                "pred_MLP": mlp_test_pred,
                "pred_BINN": binn_test_pred,
            })
            pred_df.to_parquet(os.path.join(seed_dir, "test_predictions.parquet"), index=False)

            residuals_dict = {}
            for m_name, v_pred, t_pred in [
                ("Ridge", ridge_val_pred, ridge_test_pred),
                ("MLP", mlp_val_pred, mlp_test_pred),
                ("BINN", binn_val_pred, binn_test_pred),
            ]:
                reg_m = compute_regression_and_ranking_metrics(y_te, t_pred, te_drugs)
                conf_m, val_res = calibrate_and_evaluate_conformal(
                    y_va, v_pred, y_te, t_pred, alpha=train_cfg["conformal_alpha"]
                )
                reg_m["conformal"] = conf_m
                seed_metrics["models"][m_name] = reg_m
                residuals_dict[m_name] = val_res
                combined_overall = dict(reg_m["overall"])
                combined_overall["conformal_quantile"] = conf_m["conformal_quantile"]
                combined_overall["conformal_test_coverage"] = conf_m["test_coverage"]
                model_seed_overalls[m_name].append(combined_overall)

            np.savez(os.path.join(seed_dir, "val_residuals.npz"), **residuals_dict)
            with open(os.path.join(seed_dir, "metrics.json"), "w") as f:
                json.dump(seed_metrics, f, indent=2)

        mod_summary = {m_name: aggregate_seed_metrics(vals) for m_name, vals in model_seed_overalls.items()}
        with open(os.path.join(mod_dir, "summary.json"), "w") as f:
            json.dump(mod_summary, f, indent=2)
        run_summary[mod_name] = mod_summary

    run_summary["elapsed_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(run_dir, "run_summary.json"), "w") as f:
        json.dump(run_summary, f, indent=2)
    return run_dir


def main():
    cfg_path = os.path.join(os.path.dirname(__file__), "config_v2.yaml")
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]

    dataset_hashes = {
        k: sha256_file(p)
        for k, p in data_cfg.items()
        if os.path.exists(p)
    }

    pathway_map = load_cancer_pathway_mapping(data_cfg["kegg_cache"])
    all_kegg_genes = sorted({g for genes in pathway_map.values() for g in genes})
    resp_df = load_gdsc_response(data_cfg["gdsc2_parquet"])
    expr_df = load_rnaseq_tpm_expression(allowed_genes=all_kegg_genes, cache_path=data_cfg["rnaseq_cache"])
    raw_mut_df = pd.read_csv(data_cfg["mutations_csv"], low_memory=False)
    raw_cnv_df = pd.read_csv(
        data_cfg["cnv_csv"],
        usecols=["model_id", "symbol", "total_copy_number", "cn_category", "source", "data_type"],
        low_memory=False,
    )

    with open(data_cfg["drug_metadata"], "r") as f:
        drug_meta = json.load(f)
    drug_fp_map = {
        d_name: generate_morgan_fingerprint(meta["smiles"], radius=feat_cfg["morgan_radius"], n_bits=feat_cfg["morgan_bits"])
        for d_name, meta in drug_meta.items()
        if meta.get("smiles")
    }
    resp_valid = resp_df[resp_df["DRUG_NAME"].isin(drug_fp_map)].copy()
    resp_agg = resp_valid.groupby(["SANGER_MODEL_ID", "CELL_LINE_NAME", "DRUG_NAME"], as_index=False)["LN_IC50"].mean()

    run_dir = execute_v2_pipeline(
        cfg=cfg,
        resp_agg=resp_agg,
        expr_df=expr_df,
        raw_mut_df=raw_mut_df,
        raw_cnv_df=raw_cnv_df,
        drug_fp_map=drug_fp_map,
        pathway_map=pathway_map,
        dataset_hashes=dataset_hashes,
    )
    print(f"V2 pipeline complete. Artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()
