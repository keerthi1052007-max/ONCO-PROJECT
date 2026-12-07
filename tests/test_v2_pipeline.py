import json
import os
import sys
import numpy as np
import pandas as pd
import pytest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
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
from experiments.v2.run_v2 import execute_v2_pipeline


def test_split_disjointness_counts_and_reproducibility():
    sids = [f"SIDM{i:05d}" for i in range(944)]
    expected = {"total": 944, "train": 660, "val": 142, "test": 142}

    tr1, va1, te1 = generate_cell_line_splits(sids, test_size=0.15, val_size=0.15, random_state=42, expected_counts=expected)
    tr2, va2, te2 = generate_cell_line_splits(sids, test_size=0.15, val_size=0.15, random_state=42, expected_counts=expected)

    assert tr1 == tr2 and va1 == va2 and te1 == te2
    assert len(tr1) == 660 and len(va1) == 142 and len(te1) == 142
    assert len(set(tr1) & set(va1)) == 0
    assert len(set(tr1) & set(te1)) == 0
    assert len(set(va1) & set(te1)) == 0
    assert (set(tr1) | set(va1) | set(te1)) == set(sids)


def test_train_only_rna_variance_and_scaler():
    rng = np.random.default_rng(0)
    sids = [f"SIDM{i:05d}" for i in range(20)]
    train_sids = sids[:12]

    # G_TRAIN has high variance in train; G_TEST has huge variance ONLY in val/test
    data_a = {
        "SANGER_MODEL_ID": sids,
        "G_TRAIN": np.concatenate([rng.normal(0, 5.0, 12), rng.normal(0, 0.1, 8)]),
        "G_LOW": rng.normal(2.0, 0.1, 20),
        "G_TEST": np.concatenate([np.full(12, 1.0), np.array([100.0, -100.0] * 4)]),
    }
    df_a = pd.DataFrame(data_a)
    df_b = df_a.copy()
    df_b.loc[12:, "G_TRAIN"] = 999.0
    df_b.loc[12:, "G_TEST"] = -999.0

    genes_a = select_top_variance_genes(df_a, train_sids, ["G_TRAIN", "G_LOW", "G_TEST"], num_genes=2)
    genes_b = select_top_variance_genes(df_b, train_sids, ["G_TRAIN", "G_LOW", "G_TEST"], num_genes=2)
    assert genes_a == genes_b
    assert genes_a[0] == "G_TRAIN"
    assert "G_TEST" not in genes_a

    map_a, params_a = fit_and_apply_expression_scaler(df_a, genes_a, train_sids)
    map_b, params_b = fit_and_apply_expression_scaler(df_b, genes_b, train_sids)
    np.testing.assert_allclose(params_a["mean"], params_b["mean"])
    np.testing.assert_allclose(params_a["scale"], params_b["scale"])
    np.testing.assert_allclose(map_a[train_sids[0]], map_b[train_sids[0]])


def test_train_only_mutation_frequency_and_missing_profile():
    sids = [f"SIDM{i:05d}" for i in range(10)]
    train_sids = sids[:6]

    # TP53 mutated in 4/6 train cells; FAKE_TEST_GENE mutated in 4/4 val/test cells only
    rows = []
    for i in range(4):
        rows.append({"model_id": sids[i], "gene_symbol": "TP53", "effect": "missense", "vaf": 0.8})
    for i in range(6, 10):
        rows.append({"model_id": sids[i], "gene_symbol": "FAKE_TEST_GENE", "effect": "frameshift", "vaf": 0.9})
    raw_mut = pd.DataFrame(rows)

    mut_map, mut_cols, info = preprocess_mutations_train_only(raw_mut, sids, train_sids, top_genes=1)
    assert info["selected_genes"] == ["TP53"]
    assert "MUT_MIS_TP53" in mut_cols
    assert "MUT_LOF_FAKE_TEST_GENE" not in mut_cols

    # SIDM00004 has no mutations -> HAS_MUTATION_PROFILE == 0.0
    idx_has_mut = mut_cols.index("HAS_MUTATION_PROFILE")
    idx_tp53_mis = mut_cols.index("MUT_MIS_TP53")
    assert mut_map[sids[0]][idx_has_mut] == 1.0
    assert mut_map[sids[0]][idx_tp53_mis] == pytest.approx(0.8)  # Unscaled VAF preserved!
    assert mut_map[sids[4]][idx_has_mut] == 0.0
    assert mut_map[sids[4]][idx_tp53_mis] == 0.0


def test_train_only_cnv_selection_scaling_and_missing_profile():
    sids = [f"SIDM{i:05d}" for i in range(10)]
    train_sids = sids[:6]

    rows = []
    for i in range(6):
        rows.append({"model_id": sids[i], "symbol": "ERBB2", "total_copy_number": 2.0 + i * 2.0, "cn_category": "Gain", "data_type": "WGS", "source": "Sanger"})
        rows.append({"model_id": sids[i], "symbol": "CONST", "total_copy_number": 2.0, "cn_category": "Neutral", "data_type": "WES", "source": "Broad"})
    # Huge CNV spike in val/test for CONST should not leak into selection or scaler
    for i in range(6, 9):
        rows.append({"model_id": sids[i], "symbol": "CONST", "total_copy_number": 50.0, "cn_category": "Amplification", "data_type": "WGS", "source": "Sanger"})
    # sids[9] intentionally has NO CNV profile

    raw_cnv = pd.DataFrame(rows)
    cnv_map, cnv_cols, info = preprocess_cnv_train_only(raw_cnv, sids, train_sids, top_genes=1)
    assert info["selected_genes"] == ["ERBB2"]
    assert cnv_cols == ["HAS_CNV_PROFILE", "CNV_ERBB2"]
    assert cnv_map[sids[0]][0] == 1.0
    assert cnv_map[sids[9]][0] == 0.0


def test_metrics_and_conformal_calibration():
    y_val = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    val_pred = np.array([1.1, 1.8, 3.3, 3.9, 5.2])
    y_test = np.array([1.0, 2.0, 3.0, 4.0] * 3)
    test_pred = np.array([1.05, 1.95, 3.1, 3.9] * 3)
    drugs = ["DrugA"] * 12

    reg = compute_regression_and_ranking_metrics(y_test, test_pred, drugs, min_samples_per_drug=10)
    assert reg["overall"]["R2"] > 0.99
    assert reg["overall"]["mean_per_drug_pearson"] > 0.99
    assert "DrugA" in reg["per_drug"]

    conf, res = calibrate_and_evaluate_conformal(y_val, val_pred, y_test, test_pred, alpha=0.10)
    assert len(res) == 5
    assert conf["conformal_quantile"] > 0.0
    assert conf["test_coverage"] == 1.0

    agg = aggregate_seed_metrics([reg["overall"], reg["overall"]])
    assert agg["R2"]["std"] == 0.0


def test_execute_v2_pipeline_artifacts_synthetic(tmp_path):
    rng = np.random.default_rng(42)
    sids = [f"SIDM{i:05d}" for i in range(20)]
    genes = [f"GENE_{i}" for i in range(12)]
    expr_df = pd.DataFrame(rng.normal(5.0, 1.5, size=(20, 12)), columns=genes)
    expr_df.insert(0, "SANGER_MODEL_ID", sids)
    expr_df.insert(1, "CELL_LINE_NAME", [f"CELL_{i}" for i in range(20)])

    resp_rows = []
    for s in sids:
        for d in ["DrugA", "DrugB"]:
            resp_rows.append({"SANGER_MODEL_ID": s, "CELL_LINE_NAME": s, "DRUG_NAME": d, "LN_IC50": float(rng.normal(0, 1))})
    resp_agg = pd.DataFrame(resp_rows)

    raw_mut = pd.DataFrame([
        {"model_id": sids[0], "gene_symbol": "TP53", "effect": "missense", "vaf": 0.7},
        {"model_id": sids[1], "gene_symbol": "KRAS", "effect": "frameshift", "vaf": 0.5},
    ])
    raw_cnv = pd.DataFrame([
        {"model_id": sids[0], "symbol": "EGFR", "total_copy_number": 4.0, "cn_category": "Gain", "data_type": "WGS", "source": "Sanger"},
        {"model_id": sids[1], "symbol": "EGFR", "total_copy_number": 1.0, "cn_category": "Loss", "data_type": "WES", "source": "Broad"},
    ])
    drug_fp_map = {
        "DrugA": rng.integers(0, 2, size=16).astype(np.float32),
        "DrugB": rng.integers(0, 2, size=16).astype(np.float32),
    }
    pathway_map = {"Pathway1": genes[:6], "Pathway2": genes[6:]}

    cfg = {
        "split": {"test_size": 0.2, "val_size": 0.2, "random_state": 42},
        "features": {"num_genes": 8, "top_mut_genes": 2, "top_cnv_genes": 1},
        "model": {"hidden_dim": 16, "num_attention_heads": 2, "dropout": 0.1, "mlp_hidden1": 16, "mlp_hidden2": 8, "ridge_alpha": 1.0},
        "training": {"seeds": [42, 43], "epochs": 1, "batch_size": 8, "learning_rate": 1e-3, "weight_decay": 1e-4, "patience": 1, "ranking_loss_weight": 0.1, "conformal_alpha": 0.10},
        "modalities": {
            "A_rna_drug": {"use_mutations": False, "use_cnv": False},
            "D_rna_mut_cnv_drug": {"use_mutations": True, "use_cnv": True},
        },
        "output_root": str(tmp_path),
    }

    run_dir = execute_v2_pipeline(
        cfg=cfg,
        resp_agg=resp_agg,
        expr_df=expr_df,
        raw_mut_df=raw_mut,
        raw_cnv_df=raw_cnv,
        drug_fp_map=drug_fp_map,
        pathway_map=pathway_map,
        dataset_hashes={"synthetic": "abc123"},
        run_id="test_run_1",
    )

    assert os.path.exists(os.path.join(run_dir, "manifest.json"))
    assert os.path.exists(os.path.join(run_dir, "splits.json"))
    assert os.path.exists(os.path.join(run_dir, "features", "gene_cols.json"))
    assert os.path.exists(os.path.join(run_dir, "features", "scaler_params.npz"))
    assert os.path.exists(os.path.join(run_dir, "A_rna_drug", "summary.json"))
    assert os.path.exists(os.path.join(run_dir, "D_rna_mut_cnv_drug", "seed_42", "metrics.json"))
    assert os.path.exists(os.path.join(run_dir, "D_rna_mut_cnv_drug", "seed_42", "test_predictions.parquet"))
    assert os.path.exists(os.path.join(run_dir, "D_rna_mut_cnv_drug", "seed_42", "val_residuals.npz"))
    assert os.path.exists(os.path.join(run_dir, "D_rna_mut_cnv_drug", "seed_42", "binn.pt"))

    # Running with same run_id must fail rather than overwrite
    with pytest.raises(FileExistsError):
        execute_v2_pipeline(cfg, resp_agg, expr_df, raw_mut, raw_cnv, drug_fp_map, pathway_map, run_id="test_run_1")
