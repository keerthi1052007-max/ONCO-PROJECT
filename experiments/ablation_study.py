import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.biology.kegg_pathways import load_cancer_pathway_mapping
from src.data.preprocessing import (
    load_and_preprocess_cnv,
    load_and_preprocess_mutations,
    load_gdsc_response,
    load_rnaseq_tpm_expression,
)
from src.evaluation.metrics import evaluate_predictions
from src.features.drug_representation import encode_drug_dataset
from src.models.baselines import train_ridge
from src.models.biological_nn import BiologicallyInformedNN
from src.models.mlp import DrugResponseDataset, ExpressionMLP, train_mlp
from src.train_pipeline import (
    compute_per_drug_correlations,
    load_config,
    predict_loader,
    train_binn_with_ranking,
)


def run_ablation():
    t0 = time.time()
    cfg = load_config("configs/train_config.yaml")
    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]
    split_cfg = cfg["split"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    # 1. Load datasets identically to train_pipeline.py
    pathway_map = load_cancer_pathway_mapping(data_cfg["kegg_cache"])
    pathway_names = list(pathway_map.keys())
    all_kegg_genes = sorted({g for genes in pathway_map.values() for g in genes})

    resp_df = load_gdsc_response(data_cfg["gdsc2_parquet"])
    expr_full = load_rnaseq_tpm_expression(
        data_cfg["rnaseq_csv"],
        allowed_genes=all_kegg_genes,
        cache_path=data_cfg["rnaseq_cache"],
    )
    mut_df = load_and_preprocess_mutations(
        file_path=data_cfg["mutations_csv"],
        cache_path=data_cfg["mutations_cache"],
        top_genes=feat_cfg["top_mut_genes"],
    )
    cnv_df = load_and_preprocess_cnv(
        file_path=data_cfg["cnv_csv"],
        cache_path=data_cfg["cnv_cache"],
        top_genes=feat_cfg["top_cnv_genes"],
    )

    mut_cols = [c for c in mut_df.columns if c != "SANGER_MODEL_ID"]
    cnv_cols = [c for c in cnv_df.columns if c != "SANGER_MODEL_ID"]

    with open("models/drug_metadata.json", "r") as f:
        drug_meta = json.load(f)
    from src.features.drug_representation import generate_morgan_fingerprint
    drug_fp_map = {
        d_name: generate_morgan_fingerprint(meta["smiles"], radius=feat_cfg["morgan_radius"], n_bits=feat_cfg["morgan_bits"])
        for d_name, meta in drug_meta.items()
        if meta.get("smiles")
    }

    resp_valid = resp_df[resp_df["DRUG_NAME"].isin(drug_fp_map)].copy()
    resp_agg = resp_valid.groupby(["SANGER_MODEL_ID", "CELL_LINE_NAME", "DRUG_NAME"], as_index=False)["LN_IC50"].mean()

    matched_expr = expr_full[expr_full["SANGER_MODEL_ID"].isin(resp_agg["SANGER_MODEL_ID"].unique())].drop_duplicates("SANGER_MODEL_ID").copy()
    candidate_genes = [c for c in matched_expr.columns if c not in ("SANGER_MODEL_ID", "CELL_LINE_NAME")]

    # Identical cell-line-disjoint split
    all_sids = matched_expr["SANGER_MODEL_ID"].unique()
    train_val_sids, test_sids = train_test_split(
        all_sids, test_size=split_cfg["test_size"], random_state=split_cfg["random_state"]
    )
    val_rel = split_cfg["val_size"] / (1.0 - split_cfg["test_size"])
    train_sids, val_sids = train_test_split(
        train_val_sids, test_size=val_rel, random_state=split_cfg["random_state"]
    )

    # Select top 800 high-variance genes using TRAIN cell lines only (strict zero leakage)
    train_mask = matched_expr["SANGER_MODEL_ID"].isin(train_sids)
    variances = matched_expr.loc[train_mask, candidate_genes].var().sort_values(ascending=False)
    gene_cols = variances.head(feat_cfg["num_genes"]).index.tolist()

    # Merge mutations and CNV with missingness indicators
    mut_sids = set(mut_df["SANGER_MODEL_ID"])
    cnv_sids = set(cnv_df["SANGER_MODEL_ID"])
    matched_expr["HAS_MUTATION_PROFILE"] = matched_expr["SANGER_MODEL_ID"].isin(mut_sids).astype(np.float32)
    matched_expr["HAS_CNV_PROFILE"] = matched_expr["SANGER_MODEL_ID"].isin(cnv_sids).astype(np.float32)
    matched_expr = matched_expr.merge(mut_df, on="SANGER_MODEL_ID", how="left").merge(cnv_df, on="SANGER_MODEL_ID", how="left")
    all_omics = ["HAS_MUTATION_PROFILE", "HAS_CNV_PROFILE"] + mut_cols + cnv_cols
    matched_expr[all_omics] = matched_expr[all_omics].fillna(0.0)
    train_mask = matched_expr["SANGER_MODEL_ID"].isin(train_sids)

    # KEGG pathway mask
    gene_to_idx = {g: i for i, g in enumerate(gene_cols)}
    mask = torch.zeros((len(pathway_names), len(gene_cols)), dtype=torch.float32)
    for p_idx, p_name in enumerate(pathway_names):
        for g in pathway_map[p_name]:
            if g in gene_to_idx:
                mask[p_idx, gene_to_idx[g]] = 1.0

    modalities = {
        "1_rnaseq_only": [],
        "2_rnaseq_mutations": ["HAS_MUTATION_PROFILE"] + mut_cols,
        "3_rnaseq_cnv": ["HAS_CNV_PROFILE"] + cnv_cols,
        "4_rnaseq_mutations_cnv": ["HAS_MUTATION_PROFILE", "HAS_CNV_PROFILE"] + mut_cols + cnv_cols,
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ablation_results = {
        "protocol": {
            "split_seed": split_cfg["random_state"],
            "model_seed": 42,
            "train_cell_lines": int(len(train_sids)),
            "val_cell_lines": int(len(val_sids)),
            "test_cell_lines": int(len(test_sids)),
            "num_genes": len(gene_cols),
            "num_drugs": len(drug_fp_map),
            "epochs": 20,
            "patience": 5,
            "note": "Single-seed (42) controlled ablation; existing models/ checkpoints untouched.",
        },
        "modalities": {},
    }

    resp_train = resp_agg[resp_agg["SANGER_MODEL_ID"].isin(train_sids)]
    resp_val = resp_agg[resp_agg["SANGER_MODEL_ID"].isin(val_sids)]
    resp_test = resp_agg[resp_agg["SANGER_MODEL_ID"].isin(test_sids)]

    for mod_name, omics_cols in modalities.items():
        print(f"\n=== Running Modality: {mod_name} (omics_dim={len(omics_cols)}) ===", flush=True)
        cell_cols = gene_cols + omics_cols

        # Fit StandardScaler strictly on training cell lines
        scaler = StandardScaler()
        scaler.fit(matched_expr.loc[train_mask, cell_cols].values)
        scaled = scaler.transform(matched_expr[cell_cols].values).astype(np.float32)
        sid_map = {sid: scaled[i] for i, sid in enumerate(matched_expr["SANGER_MODEL_ID"].values)}

        def make_xy(sub_df):
            valid = sub_df["SANGER_MODEL_ID"].isin(sid_map) & sub_df["DRUG_NAME"].isin(drug_fp_map)
            sub = sub_df[valid]
            Xc = np.stack([sid_map[s] for s in sub["SANGER_MODEL_ID"].values])
            Xd = np.stack([drug_fp_map[d] for d in sub["DRUG_NAME"].values])
            return np.concatenate([Xc, Xd], axis=1), sub["LN_IC50"].values.astype(np.float32), sub["DRUG_NAME"].values

        X_tr, y_tr, _ = make_xy(resp_train)
        X_va, y_va, _ = make_xy(resp_val)
        X_te, y_te, test_drugs = make_xy(resp_test)

        mod_metrics = {}

        # 1. Ridge Regression
        ridge = train_ridge(X_tr, y_tr, alpha=100.0)
        ridge_pred = ridge.predict(X_te)
        r_m = {k: round(float(v), 4) for k, v in evaluate_predictions(y_te, ridge_pred).items()}
        r_m.update(compute_per_drug_correlations(test_drugs, y_te, ridge_pred))
        mod_metrics["Ridge"] = r_m

        # 2. Standard MLP
        tr_loader = DataLoader(DrugResponseDataset(X_tr, y_tr), batch_size=train_cfg["batch_size"], shuffle=True)
        va_loader = DataLoader(DrugResponseDataset(X_va, y_va), batch_size=1024)
        te_loader = DataLoader(DrugResponseDataset(X_te, y_te), batch_size=1024)

        torch.manual_seed(42)
        np.random.seed(42)
        mlp = ExpressionMLP(input_dim=X_tr.shape[1], hidden_dim1=256, hidden_dim2=128)
        mlp = train_mlp(mlp, tr_loader, va_loader, epochs=20, patience=5, device=device)
        mlp_pred = predict_loader(mlp, te_loader, device=device)
        m_m = {k: round(float(v), 4) for k, v in evaluate_predictions(y_te, mlp_pred).items()}
        m_m.update(compute_per_drug_correlations(test_drugs, y_te, mlp_pred))
        mod_metrics["MLP"] = m_m

        # 3. Cross-Attention BINN
        torch.manual_seed(42)
        np.random.seed(42)
        binn = BiologicallyInformedNN(
            gene_dim=len(gene_cols),
            num_pathways=len(pathway_names),
            drug_dim=feat_cfg["morgan_bits"],
            mask=mask,
            hidden_dim=model_cfg["hidden_dim"],
            num_heads=model_cfg["num_attention_heads"],
            dropout=model_cfg["dropout"],
            omics_dim=len(omics_cols),
        )
        binn = train_binn_with_ranking(
            binn,
            tr_loader,
            va_loader,
            epochs=20,
            lr=train_cfg["learning_rate"],
            weight_decay=train_cfg["weight_decay"],
            patience=5,
            ranking_weight=train_cfg["ranking_loss_weight"],
            device=device,
        )
        binn_pred = predict_loader(binn, te_loader, device=device)
        b_m = {k: round(float(v), 4) for k, v in evaluate_predictions(y_te, binn_pred).items()}
        b_m.update(compute_per_drug_correlations(test_drugs, y_te, binn_pred))
        mod_metrics["BINN"] = b_m

        print(f"Result {mod_name} -> Ridge R2={r_m['R2']}, MLP R2={m_m['R2']}, BINN R2={b_m['R2']} (per-drug r={b_m['mean_per_drug_pearson']})", flush=True)
        ablation_results["modalities"][mod_name] = mod_metrics

    ablation_results["elapsed_seconds"] = round(time.time() - t0, 1)
    with open("models/ablation_results.json", "w") as f:
        json.dump(ablation_results, f, indent=2)
    print("\nSaved models/ablation_results.json", flush=True)


if __name__ == "__main__":
    run_ablation()
