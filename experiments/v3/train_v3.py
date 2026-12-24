import argparse
import json
import logging
import os
import random
import sys
import time
from typing import Any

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

from experiments.v2.evaluation_v2 import compute_regression_and_ranking_metrics
from experiments.v2.preprocess_v2 import preprocess_cnv_train_only, preprocess_mutations_train_only
from experiments.v3.conformal_v3 import (
    calibrate_cell_line_subsampled,
    calibrate_cluster_weighted,
    calibrate_drug_normalized,
    calibrate_mondrian_drug,
    evaluate_empirical_conformal_coverage,
)
from experiments.v3.losses_v3 import DrugAwareDataset, compute_combined_loss
from experiments.v3.split_v3 import (
    create_v3_run_dir,
    generate_four_way_cell_line_split,
    generate_four_way_scaffold_split,
    load_raw_rnaseq_kegg_csv,
    preprocess_rna_train_only,
    save_v3_split_and_preprocessing_artifacts,
)
from src.biology.kegg_pathways import load_cancer_pathway_mapping
from src.data.preprocessing import load_gdsc_response
from src.features.drug_representation import generate_morgan_fingerprint
from src.models.biological_nn import BiologicallyInformedNN
from src.models.mlp import ExpressionMLP

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

AMBIGUOUS_DUAL_DRUG_ID_COMPOUNDS = frozenset({
    "Acetalax",
    "Dactinomycin",
    "Docetaxel",
    "Fulvestrant",
    "GSK343",
    "Oxaliplatin",
    "Selumetinib",
    "Ulixertinib",
    "Uprosertib",
})


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_replicate_policy(
    resp_df: pd.DataFrame,
    policy: str = "exclude_ambiguous_9",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Explicit, auditable replicate policy for GDSC2 response records before V3 splitting.
    - 'exclude_ambiguous_9': excludes the 9 compounds documented with conflicting dual DRUG_IDs
      and asserts zero remaining duplicate (SANGER_MODEL_ID, DRUG_NAME) pairs.
    - 'strict_reject': passes resp_df unmodified (fails if any duplicate pairs remain).
    """
    if policy == "exclude_ambiguous_9":
        filtered = resp_df[~resp_df["DRUG_NAME"].isin(AMBIGUOUS_DUAL_DRUG_ID_COMPOUNDS)].copy()
        dups = int(filtered.duplicated(["SANGER_MODEL_ID", "DRUG_NAME"]).sum())
        if dups > 0:
            raise ValueError(
                f"Found {dups} remaining duplicate (SANGER_MODEL_ID, DRUG_NAME) rows after "
                "excluding the 9 documented dual-DRUG_ID compounds."
            )
        return filtered, {
            "policy": policy,
            "excluded_drugs": sorted(AMBIGUOUS_DUAL_DRUG_ID_COMPOUNDS),
            "rows_before": int(len(resp_df)),
            "rows_after": int(len(filtered)),
        }
    if policy == "strict_reject":
        return resp_df.copy(), {
            "policy": policy,
            "excluded_drugs": [],
            "rows_before": int(len(resp_df)),
            "rows_after": int(len(resp_df)),
        }
    raise ValueError(f"Unsupported replicate_policy: '{policy}'")


def make_v3_loader(
    X: np.ndarray,
    y: np.ndarray,
    drug_ids: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    ds = DrugAwareDataset(X, y, drug_ids)
    gen = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen)


def predict_v3_torch(model: nn.Module, loader: DataLoader, device: str) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for X_b, _, _ in loader:
            preds.append(model(X_b.to(device)).cpu().numpy().flatten())
    return np.concatenate(preds)


def train_v3_torch_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    ranking_weight: float,
    ranknet_sigma: float,
    device: str,
) -> tuple[nn.Module, dict[str, Any]]:
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_val_loss = float("inf")
    best_state = None
    patience_cnt = 0
    epochs_run = 0

    for epoch in range(epochs):
        epochs_run = epoch + 1
        model.train()
        for X_b, y_b, d_b in train_loader:
            X_b = X_b.to(device)
            y_b = y_b.to(device)
            d_b = d_b.to(device)
            optimizer.zero_grad()
            preds = model(X_b)
            loss, _, _ = compute_combined_loss(
                preds, y_b, d_b, ranking_weight=ranking_weight, ranknet_sigma=ranknet_sigma
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        model.eval()
        val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for X_b, y_b, _ in val_loader:
                X_b = X_b.to(device)
                y_b = y_b.to(device)
                val_loss += nn.functional.mse_loss(model(X_b).view(-1), y_b.view(-1)).item() * len(y_b)
                n_val += len(y_b)
        val_mse = val_loss / max(n_val, 1)
        scheduler.step(val_mse)

        if val_mse < best_val_loss:
            best_val_loss = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"best_val_mse": round(float(best_val_loss), 6), "epochs_run": epochs_run}


def run_v3_experiment(
    config_path: str = "experiments/v3/config_v3.yaml",
    benchmark: str = "cell_line",
    seeds: list[int] | None = None,
    epochs_override: int | None = None,
    run_id: str | None = None,
    synthetic_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Executes an isolated OncoPredict V3 training, evaluation, and calibration run.
    Supports benchmark='cell_line' (4-way cell-line split) and benchmark='cold_drug'
    (4-way Bemis-Murcko scaffold split). Supports synthetic_data injection for fast unit tests.
    """
    if benchmark not in ("cell_line", "cold_drug"):
        raise ValueError(f"Unsupported benchmark '{benchmark}'; choose 'cell_line' or 'cold_drug'.")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_cfg = cfg.get("training", {})
    feat_cfg = cfg["features"]
    cal_cfg = cfg["calibration"]
    split_cfg = cfg["split"]
    ratios = split_cfg["ratios"]

    use_seeds = seeds or train_cfg.get("seeds", [42, 43, 44])
    epochs = epochs_override if epochs_override is not None else int(train_cfg.get("epochs", 20))
    batch_size = int(train_cfg.get("batch_size", 512))
    lr = float(train_cfg.get("learning_rate", 0.0015))
    weight_decay = float(train_cfg.get("weight_decay", 0.0001))
    patience = int(train_cfg.get("patience", 5))
    ranking_weight = float(train_cfg.get("ranking_loss_weight", 0.5))
    ranknet_sigma = float(train_cfg.get("ranknet_sigma", 1.0))
    replicate_policy = cfg.get("replicate_policy", "exclude_ambiguous_9")

    if synthetic_data is not None:
        resp_clean = synthetic_data["resp_df"].copy()
        drug_meta = synthetic_data["drug_metadata"]
        rna_raw = synthetic_data["rna_df"].copy()
        pathway_map = synthetic_data["pathway_map"]
        mut_csv = None
        cnv_csv = None
        replicate_info = {"policy": "synthetic", "excluded_drugs": []}
    else:
        data_cfg = cfg["data"]
        resp_raw = load_gdsc_response(data_cfg["gdsc2_parquet"])
        resp_clean, replicate_info = apply_replicate_policy(resp_raw, policy=replicate_policy)
        with open(data_cfg["drug_metadata"], "r", encoding="utf-8") as f:
            drug_meta = json.load(f)
        pathway_map = load_cancer_pathway_mapping(data_cfg["kegg_cache"])
        rna_raw = load_raw_rnaseq_kegg_csv(
            raw_csv_path=data_cfg["rnaseq_raw_csv"],
            kegg_json_path=data_cfg["kegg_cache"],
        )
        mut_csv = data_cfg["mutations_csv"]
        cnv_csv = data_cfg["cnv_csv"]

    # Restrict to drugs present in drug_meta with valid SMILES and cell lines present in RNA
    rna_sids = set(rna_raw["SANGER_MODEL_ID"].astype(str))
    resp_clean = resp_clean[
        resp_clean["DRUG_NAME"].isin(drug_meta) & resp_clean["SANGER_MODEL_ID"].isin(rna_sids)
    ].copy()

    # Build 4-way split according to benchmark
    if benchmark == "cell_line":
        matched_sids = sorted(resp_clean["SANGER_MODEL_ID"].unique().tolist())
        splits = generate_four_way_cell_line_split(
            matched_sids,
            ratios=ratios,
            random_state=split_cfg["random_state"],
        )
        train_sids = splits["train"]
        val_sids = splits["val"]
        cal_sids = splits["cal"]
        test_sids = splits["test"]
        split_dfs = {
            "train": resp_clean[resp_clean["SANGER_MODEL_ID"].isin(train_sids)].copy(),
            "val": resp_clean[resp_clean["SANGER_MODEL_ID"].isin(val_sids)].copy(),
            "cal": resp_clean[resp_clean["SANGER_MODEL_ID"].isin(cal_sids)].copy(),
            "test": resp_clean[resp_clean["SANGER_MODEL_ID"].isin(test_sids)].copy(),
        }
        split_meta = {"benchmark": "cell_line", "splits": splits}
    else:
        drug_smiles_map = {
            d: str(meta["smiles"])
            for d, meta in drug_meta.items()
            if meta.get("smiles")
        }
        scaffold_res = generate_four_way_scaffold_split(
            drug_smiles_map=drug_smiles_map,
            response_df=resp_clean,
            ratios=ratios,
            random_state=split_cfg["random_state"],
        )
        part_drugs = {p: set(scaffold_res["drug_partitions"][p]) for p in ("train", "val", "cal", "test")}
        split_dfs = {p: resp_clean[resp_clean["DRUG_NAME"].isin(part_drugs[p])].copy() for p in part_drugs}
        # In cold_drug benchmark, cell lines can overlap; fit RNA stats strictly on train-partition cell lines
        train_sids = sorted(split_dfs["train"]["SANGER_MODEL_ID"].unique().tolist())
        val_sids = sorted((set(split_dfs["val"]["SANGER_MODEL_ID"]) - set(train_sids)))
        cal_sids = sorted((set(split_dfs["cal"]["SANGER_MODEL_ID"]) - set(train_sids) - set(val_sids)))
        test_sids = sorted((set(split_dfs["test"]["SANGER_MODEL_ID"]) - set(train_sids) - set(val_sids) - set(cal_sids)))
        split_meta = {"benchmark": "cold_drug", "scaffold_audit": scaffold_res}

    # Train-only RNA preprocessing
    rna_out = preprocess_rna_train_only(
        expr_df=rna_raw,
        train_sids=train_sids,
        val_sids=val_sids,
        cal_sids=cal_sids,
        test_sids=test_sids,
        num_genes=int(feat_cfg["num_genes"]),
        expected_response_sids=set(resp_clean["SANGER_MODEL_ID"].unique()),
    )
    gene_cols = rna_out["selected_genes"]
    sid_to_expr = rna_out["sid_to_expr"]
    all_model_sids = sorted(sid_to_expr.keys())

    # Train-only Mutation & CNV preprocessing (or synthetic zero-omics if omitted)
    if mut_csv is not None and cnv_csv is not None:
        raw_mut_df = pd.read_csv(mut_csv, low_memory=False)
        raw_cnv_df = pd.read_csv(cnv_csv, low_memory=False)
        sid_to_mut, mut_cols, _ = preprocess_mutations_train_only(
            raw_mut_df=raw_mut_df,
            all_sids=all_model_sids,
            train_sids=train_sids,
            top_genes=int(feat_cfg["top_mut_genes"]),
        )
        sid_to_cnv, cnv_cols, _ = preprocess_cnv_train_only(
            raw_cnv_df=raw_cnv_df,
            all_sids=all_model_sids,
            train_sids=train_sids,
            top_genes=int(feat_cfg["top_cnv_genes"]),
        )
        omics_cols = mut_cols + cnv_cols
        sid_to_omics = {
            s: np.concatenate([sid_to_mut[s], sid_to_cnv[s]]).astype(np.float32)
            for s in all_model_sids
        }
    else:
        omics_cols = []
        sid_to_omics = None

    # Drug fingerprints
    n_bits = int(feat_cfg["morgan_bits"])
    radius = int(feat_cfg["morgan_radius"])
    drug_fps = {
        d: generate_morgan_fingerprint(drug_meta[d]["smiles"], radius=radius, n_bits=n_bits)
        for d in sorted(resp_clean["DRUG_NAME"].unique())
        if drug_meta.get(d, {}).get("smiles")
    }
    drug_to_idx = {d: i for i, d in enumerate(sorted(drug_fps.keys()))}

    def build_xy(df_part: pd.DataFrame):
        df_valid = df_part[
            df_part["DRUG_NAME"].isin(drug_fps) & df_part["SANGER_MODEL_ID"].isin(sid_to_expr)
        ].copy()
        sids = df_valid["SANGER_MODEL_ID"].values
        drgs = df_valid["DRUG_NAME"].values
        X_rna = np.vstack([sid_to_expr[s] for s in sids]).astype(np.float32)
        X_fp = np.vstack([drug_fps[d] for d in drgs]).astype(np.float32)
        if sid_to_omics is not None:
            X_om = np.vstack([sid_to_omics[s] for s in sids]).astype(np.float32)
            X = np.hstack([X_rna, X_om, X_fp])
        else:
            X = np.hstack([X_rna, X_fp])
        y = df_valid["LN_IC50"].values.astype(np.float32)
        d_idx = np.array([drug_to_idx[d] for d in drgs], dtype=np.int64)
        return df_valid, X, y, d_idx

    df_tr, X_tr, y_tr, d_tr = build_xy(split_dfs["train"])
    df_va, X_va, y_va, d_va = build_xy(split_dfs["val"])
    df_ca, X_ca, y_ca, d_ca = build_xy(split_dfs["cal"])
    df_te, X_te, y_te, d_te = build_xy(split_dfs["test"])

    pathway_names = list(pathway_map.keys())
    gene_to_idx = {g: i for i, g in enumerate(gene_cols)}
    mask = torch.zeros((len(pathway_names), len(gene_cols)), dtype=torch.float32)
    for p_idx, p_name in enumerate(pathway_names):
        for g in pathway_map[p_name]:
            if g in gene_to_idx:
                mask[p_idx, gene_to_idx[g]] = 1.0

    run_dir = create_v3_run_dir(cfg.get("output_root", "experiments/v3/runs"), run_id=run_id)
    save_v3_split_and_preprocessing_artifacts(run_dir, split_meta, rna_out)

    seed_results = {}
    all_test_preds = []
    for seed in use_seeds:
        set_all_seeds(seed)
        tr_loader = make_v3_loader(X_tr, y_tr, d_tr, batch_size=batch_size, shuffle=True, seed=seed)
        va_loader = make_v3_loader(X_va, y_va, d_va, batch_size=batch_size, shuffle=False, seed=seed)
        ca_loader = make_v3_loader(X_ca, y_ca, d_ca, batch_size=batch_size, shuffle=False, seed=seed)
        te_loader = make_v3_loader(X_te, y_te, d_te, batch_size=batch_size, shuffle=False, seed=seed)

        binn = BiologicallyInformedNN(
            gene_dim=len(gene_cols),
            num_pathways=len(pathway_names),
            drug_dim=n_bits,
            mask=mask,
            hidden_dim=int(cfg.get("model", {}).get("hidden_dim", 256)),
            num_heads=int(cfg.get("model", {}).get("num_attention_heads", 4)),
            dropout=float(cfg.get("model", {}).get("dropout", 0.2)),
            omics_dim=len(omics_cols),
        )
        binn, train_stats = train_v3_torch_model(
            binn,
            tr_loader,
            va_loader,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            ranking_weight=ranking_weight,
            ranknet_sigma=ranknet_sigma,
            device=device,
        )

        val_pred = predict_v3_torch(binn, va_loader, device)
        cal_pred = predict_v3_torch(binn, ca_loader, device)
        test_pred = predict_v3_torch(binn, te_loader, device)
        all_test_preds.append(test_pred)

        metrics = compute_regression_and_ranking_metrics(y_te, test_pred, df_te["DRUG_NAME"].values)

        # Conformal calibration strictly on independent `cal` split
        cal_df = pd.DataFrame({
            "SANGER_MODEL_ID": df_ca["SANGER_MODEL_ID"].values,
            "DRUG_NAME": df_ca["DRUG_NAME"].values,
            "y_true": y_ca,
            "y_pred": cal_pred,
        })
        test_df = pd.DataFrame({
            "SANGER_MODEL_ID": df_te["SANGER_MODEL_ID"].values,
            "DRUG_NAME": df_te["DRUG_NAME"].values,
            "y_true": y_te,
            "y_pred": test_pred,
        })
        val_df = pd.DataFrame({
            "SANGER_MODEL_ID": df_va["SANGER_MODEL_ID"].values,
            "DRUG_NAME": df_va["DRUG_NAME"].values,
            "y_true": y_va,
            "y_pred": val_pred,
        })

        min_clusters = 2 if synthetic_data is not None else int(cal_cfg.get("min_cal_cells", 10))
        cw = calibrate_cluster_weighted(
            cal_df,
            alpha=float(cal_cfg["alpha"]),
            benchmark=benchmark,
            min_cal_clusters=min_clusters,
        )
        cov = evaluate_empirical_conformal_coverage(test_df, calibration_result=cw)

        extra_cal = {"cluster_weighted": cw, "empirical_coverage": cov}
        if benchmark == "cell_line" and synthetic_data is None:
            extra_cal["cell_line_subsampled"] = calibrate_cell_line_subsampled(
                cal_df,
                alpha=float(cal_cfg["alpha"]),
                n_subsamples=int(cal_cfg["n_subsamples"]),
                seed=seed,
            )
            extra_cal["drug_normalized"] = calibrate_drug_normalized(
                cal_df,
                val_df,
                alpha=float(cal_cfg["alpha"]),
                shrinkage_k=float(cal_cfg["drug_scale_shrinkage_k"]),
            )
            extra_cal["mondrian_drug"] = calibrate_mondrian_drug(
                cal_df,
                alpha=float(cal_cfg["alpha"]),
                min_cal_per_drug=int(cal_cfg["min_cal_per_drug_mondrian"]),
            )

        seed_dir = os.path.join(run_dir, f"seed_{seed}")
        os.makedirs(seed_dir, exist_ok=True)
        torch.save(binn.state_dict(), os.path.join(seed_dir, "binn_v3.pt"))
        pd.DataFrame({
            "SANGER_MODEL_ID": df_te["SANGER_MODEL_ID"].values,
            "DRUG_NAME": df_te["DRUG_NAME"].values,
            "y_true": y_te,
            "pred_BINN_V3": test_pred,
        }).to_parquet(os.path.join(seed_dir, "test_predictions.parquet"), index=False)

        seed_results[str(seed)] = {
            "train_stats": train_stats,
            "test_overall": metrics["overall"],
            "conformal": extra_cal,
        }

    ens_pred = np.mean(np.vstack(all_test_preds), axis=0)
    ens_metrics = compute_regression_and_ranking_metrics(y_te, ens_pred, df_te["DRUG_NAME"].values)
    elapsed_sec = round(time.time() - t_start, 3)

    summary = {
        "run_dir": run_dir,
        "benchmark": benchmark,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_sec": elapsed_sec,
        "replicate_policy": replicate_info,
        "counts": {
            "train_pairs": int(len(df_tr)),
            "val_pairs": int(len(df_va)),
            "cal_pairs": int(len(df_ca)),
            "test_pairs": int(len(df_te)),
            "gene_dim": int(len(gene_cols)),
            "omics_dim": int(len(omics_cols)),
            "drug_dim": n_bits,
        },
        "ensemble_test_overall": ens_metrics["overall"],
        "seeds": seed_results,
    }
    with open(os.path.join(run_dir, "run_summary_v3.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description="OncoPredict V3 Training & T4 Pilot Runner")
    parser.add_argument("--config", default="experiments/v3/config_v3.yaml")
    parser.add_argument("--benchmark", choices=["cell_line", "cold_drug"], default="cell_line")
    parser.add_argument("--pilot", action="store_true", help="Run fast 1-seed (42) 3-epoch T4 benchmark pilot.")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    seeds = [42] if args.pilot else None
    epochs = 3 if args.pilot and args.epochs is None else args.epochs
    res = run_v3_experiment(
        config_path=args.config,
        benchmark=args.benchmark,
        seeds=seeds,
        epochs_override=epochs,
    )
    print(json.dumps({"run_dir": res["run_dir"], "elapsed_sec": res["elapsed_sec"], "ensemble_test_overall": res["ensemble_test_overall"]}, indent=2))


if __name__ == "__main__":
    main()
