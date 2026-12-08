import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from experiments.v3.conformal_v3 import (
    calibrate_cell_line_subsampled,
    calibrate_cluster_weighted,
    calibrate_drug_normalized,
    calibrate_mondrian_drug,
    evaluate_empirical_conformal_coverage,
    weighted_finite_sample_quantile,
)
from experiments.v3.split_v3 import (
    create_v3_run_dir,
    extract_bemis_murcko_scaffold,
    generate_four_way_cell_line_split,
    generate_four_way_scaffold_split,
    preprocess_rna_train_only,
    save_v3_split_and_preprocessing_artifacts,
)


def _synthetic_drug_map() -> dict[str, str]:
    return {
        "Drug_Benzene_1": "c1ccccc1C",
        "Drug_Benzene_2": "c1ccccc1CC",          # same benzene scaffold
        "Drug_Parent": "c1ccc(CC(=O)O)cc1",
        "Drug_Salt": "c1ccc(CC(=O)O)cc1.[Na+]",  # same parent after salt stripping
        "Drug_Pyridine": "c1ccncc1C",
        "Drug_Naphthalene": "c1ccc2ccccc2c1",
        "Drug_Imidazole": "Cn1ccnc1",
        "Drug_Thiophene": "c1ccsc1C",
        "Drug_Furan": "c1ccoc1C",
        "Drug_Acyclic_1": "CC(=O)N",             # ACYCLIC
        "Drug_Acyclic_2": "NCC(=O)O",            # ACYCLIC
        "Drug_Invalid": "NOT_A_VALID_SMILES",    # excluded
    }


def test_scaffold_split_determinism_seed_diversity_and_grouping():
    dmap = _synthetic_drug_map()
    resp_rows = []
    for i, d in enumerate(dmap.keys()):
        if d == "Drug_Invalid":
            continue
        for c in range(3 + (i % 4)):
            resp_rows.append({"SANGER_MODEL_ID": f"SIDM{c:04d}", "DRUG_NAME": d, "LN_IC50": float(c)})
    resp_df = pd.DataFrame(resp_rows)

    res1 = generate_four_way_scaffold_split(dmap, response_df=resp_df, random_state=42)
    res2 = generate_four_way_scaffold_split(dmap, response_df=resp_df, random_state=42)
    res3 = generate_four_way_scaffold_split(dmap, response_df=resp_df, random_state=99)

    assert res1["drug_partitions"] == res2["drug_partitions"]
    assert res1["scaffold_partitions"] == res2["scaffold_partitions"]
    assert res1["drug_partitions"] != res3["drug_partitions"]
    assert res1["excluded_compounds"] == [{"drug_name": "Drug_Invalid", "reason": "invalid_rdkit_smiles"}]
    assert res1["total_eligible_drugs"] == 11
    assert res1["total_observed_pairs"] == len(resp_df)

    def find_part(drug):
        for p, drugs in res1["drug_partitions"].items():
            if drug in drugs:
                return p
        raise AssertionError(f"{drug} missing")

    assert find_part("Drug_Parent") == find_part("Drug_Salt")
    assert find_part("Drug_Benzene_1") == find_part("Drug_Benzene_2")
    assert find_part("Drug_Acyclic_1") == find_part("Drug_Acyclic_2")
    assert find_part("Drug_Parent") == find_part("Drug_Benzene_1")


def test_scaffold_split_rejects_duplicate_response_records():
    dmap = _synthetic_drug_map()
    dup_resp = pd.DataFrame(
        [
            {"SANGER_MODEL_ID": "SIDM0001", "DRUG_NAME": "Drug_Pyridine", "LN_IC50": 1.0},
            {"SANGER_MODEL_ID": "SIDM0001", "DRUG_NAME": "Drug_Pyridine", "LN_IC50": 1.5},
        ]
    )
    with pytest.raises(ValueError, match="Ambiguous replicate response records"):
        generate_four_way_scaffold_split(dmap, response_df=dup_resp, random_state=42)


def test_scaffold_split_empty_or_invalid_inputs():
    with pytest.raises(ValueError):
        generate_four_way_scaffold_split({})
    with pytest.raises(ValueError):
        generate_four_way_scaffold_split({"Bad1": "", "Bad2": "XXX"})
    assert extract_bemis_murcko_scaffold("CC(=O)O")["scaffold_smiles"] == "ACYCLIC"
    assert extract_bemis_murcko_scaffold(None)["valid"] is False


def test_real_234_drug_metadata_scaffold_grouping():
    meta_path = os.path.join(ROOT_DIR, "models", "drug_metadata.json")
    if not os.path.exists(meta_path):
        pytest.skip("models/drug_metadata.json not present")
    with open(meta_path, "r", encoding="utf-8") as f:
        dm = json.load(f)
    dmap = {k: v["smiles"] for k, v in dm.items()}
    res = generate_four_way_scaffold_split(dmap, response_df=None, random_state=42)

    assert res["total_eligible_drugs"] == 234
    assert res["excluded_compounds"] == []
    assert sum(len(v) for v in res["drug_partitions"].values()) == 234

    # All 4 real duplicate/synonym/salt pairs must stay in the same partition
    def part_of(drug):
        for p, drugs in res["drug_partitions"].items():
            if drug in drugs:
                return p
        raise AssertionError(f"{drug} missing")

    for d1, d2 in [
        ("Afuresertib", "GSK2110183B"),
        ("Bleomycin", "Bleomycin (50 uM)"),
        ("GSK-LSD1", "GSK-LSD1-2HCl "),
        ("MK-1775", "Wee1 Inhibitor"),
    ]:
        assert part_of(d1) == part_of(d2)


def test_four_way_cell_line_split_disjoint():
    sids = [f"SIDM{i:05d}" for i in range(100)]
    sp = generate_four_way_cell_line_split(sids, random_state=42)
    assert sum(len(v) for v in sp.values()) == 100
    assert len(sp["train"]) == 60
    assert len(sp["test"]) == 15


def test_train_only_rna_dropna_duplicate_ids_and_nontrain_nans(tmp_path):
    sids = [f"SIDM{i:03d}" for i in range(20)]
    train_sids = sids[:12]
    val_sids = sids[12:15]
    cal_sids = sids[15:18]
    test_sids = sids[18:]

    rng = np.random.default_rng(7)
    df_a = pd.DataFrame(
        {
            "SANGER_MODEL_ID": sids,
            "G_HIGH_TRAIN": np.concatenate([rng.normal(0, 4.0, 12), np.zeros(8)]),
            "G_LOW": rng.normal(1.0, 0.2, 20),
            "G_NAN_IN_TRAIN": np.concatenate([[np.nan], np.ones(19)]),
        }
    )
    df_b = df_a.copy()
    df_b.loc[12:, "G_HIGH_TRAIN"] = 500.0
    df_b.loc[12:, "G_LOW"] = -500.0

    out_a = preprocess_rna_train_only(
        df_a, train_sids=train_sids, val_sids=val_sids, cal_sids=cal_sids, test_sids=test_sids,
        num_genes=2, expected_response_sids=set(sids),
    )
    out_b = preprocess_rna_train_only(
        df_b, train_sids=train_sids, val_sids=val_sids, cal_sids=cal_sids, test_sids=test_sids,
        num_genes=2, expected_response_sids=set(sids),
    )

    assert out_a["dropped_nan_genes_train"] == ["G_NAN_IN_TRAIN"]
    assert out_a["selected_genes"] == out_b["selected_genes"]
    np.testing.assert_allclose(out_a["scaler_mean"], out_b["scaler_mean"])
    np.testing.assert_allclose(out_a["scaler_scale"], out_b["scaler_scale"])

    # Adversarial: NaN in selected gene inside val/test must fail explicitly, never propagate silently
    df_nontrain_nan = df_a.copy()
    df_nontrain_nan.loc[19, "G_HIGH_TRAIN"] = np.nan
    with pytest.raises(ValueError, match="Non-training NaNs detected"):
        preprocess_rna_train_only(
            df_nontrain_nan, train_sids=train_sids, val_sids=val_sids, cal_sids=cal_sids, test_sids=test_sids, num_genes=2
        )

    # Adversarial: Duplicate SANGER_MODEL_ID rows must be rejected explicitly
    df_dup = pd.concat([df_a, df_a.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate sample identifiers"):
        preprocess_rna_train_only(df_dup, train_sids=train_sids)

    # Alignment error if train_sids missing from response dataset
    with pytest.raises(ValueError, match="Sample ID alignment error"):
        preprocess_rna_train_only(df_a, train_sids=train_sids, expected_response_sids=set(sids[1:]))

    # Leakage and missing-column errors
    with pytest.raises(AssertionError):
        preprocess_rna_train_only(df_a, train_sids=train_sids, val_sids=[train_sids[0]])
    with pytest.raises(ValueError):
        preprocess_rna_train_only(df_a.drop(columns=["SANGER_MODEL_ID"]), train_sids=train_sids)
    with pytest.raises(ValueError):
        preprocess_rna_train_only(df_a, train_sids=train_sids, candidate_genes=["NON_EXISTENT"])

    # Non-overwriting artifact save
    run_dir = create_v3_run_dir(str(tmp_path), run_id="test_run_01")
    scaf = generate_four_way_scaffold_split(_synthetic_drug_map(), random_state=42)
    save_v3_split_and_preprocessing_artifacts(run_dir, scaf, out_a)
    assert os.path.exists(os.path.join(run_dir, "scaffold_split.json"))
    assert os.path.exists(os.path.join(run_dir, "features", "rna_scaler_params.npz"))
    with pytest.raises(FileExistsError):
        create_v3_run_dir(str(tmp_path), run_id="test_run_01")


def test_exact_conformal_rank_m20_and_infinity_boundaries():
    # Exact hand-calculated check: M = 20, alpha = 0.10, sample = [1..20]
    # k = ceil(21 * 0.90) = 19 -> zero-indexed sorted[18] = 19.0
    cal_df_20 = pd.DataFrame(
        {
            "SANGER_MODEL_ID": [f"C{i:02d}" for i in range(20)],
            "DRUG_NAME": ["D0"] * 20,
            "y_true": np.zeros(20),
            "y_pred": np.arange(1.0, 21.0),
        }
    )
    sub_20 = calibrate_cell_line_subsampled(cal_df_20, alpha=0.10, n_subsamples=10, seed=42, min_cal_clusters=10)
    assert sub_20["order_statistic_k"] == 19
    assert sub_20["quantile"] == pytest.approx(19.0)

    # Boundary where k > M -> infinity: M = 10, alpha = 0.05 -> k = ceil(11 * 0.95) = 11 > 10
    cal_df_10 = cal_df_20.iloc[:10].copy()
    sub_inf = calibrate_cell_line_subsampled(cal_df_10, alpha=0.05, n_subsamples=10, seed=42, min_cal_clusters=10)
    assert sub_inf["order_statistic_k"] == 11
    assert np.isinf(sub_inf["quantile"])

    # Weighted quantile exact boundary: M = 9, alpha = 0.10 -> 9/10 = 0.90 -> 9.0 (not overflowing)
    scores = np.arange(1.0, 10.0)
    clusters = np.array([f"C{i}" for i in range(9)])
    assert weighted_finite_sample_quantile(scores, clusters, alpha=0.10) == pytest.approx(9.0)

    # M = 8, alpha = 0.10 -> 8/9 < 0.90 -> +inf
    assert np.isinf(weighted_finite_sample_quantile(scores[:8], clusters[:8], alpha=0.10))


def test_benchmark_specific_calibration_and_mondrian_safeguards():
    # Benchmark 1: Cell-line split
    rows = [{"SANGER_MODEL_ID": "C0", "DRUG_NAME": f"D{i}", "y_true": 0.0, "y_pred": 10.0} for i in range(25)]
    for i in range(1, 10):
        rows.append({"SANGER_MODEL_ID": f"C{i}", "DRUG_NAME": "D0", "y_true": 0.0, "y_pred": float(i)})
    rows.append({"SANGER_MODEL_ID": "C9", "DRUG_NAME": "D_NAN", "y_true": np.nan, "y_pred": 1.0})
    cal_b1 = pd.DataFrame(rows)

    cw = calibrate_cluster_weighted(cal_b1, alpha=0.10, benchmark="cell_line", min_cal_clusters=10)
    assert cw["calibration_unit"] == "SANGER_MODEL_ID"
    assert cw["quantile"] == pytest.approx(10.0)

    with pytest.raises(AssertionError):
        calibrate_cluster_weighted(cal_b1, benchmark="cell_line", forbidden_train_cells={"C0"}, min_cal_clusters=10)
    with pytest.raises(AssertionError):
        calibrate_cluster_weighted(cal_b1, benchmark="cell_line", forbidden_test_cells={"C1"}, min_cal_clusters=10)

    # Benchmark 2: Cold-drug scaffold split -> shared cell lines allowed; drug/scaffold overlap rejected
    cal_b2 = pd.DataFrame(
        {
            "SANGER_MODEL_ID": ["SHARED_CELL_1", "SHARED_CELL_2"] * 5,
            "DRUG_NAME": [f"DRUG_{i}" for i in range(10)],
            "scaffold_smiles": [f"SCAF_{i}" for i in range(10)],
            "y_true": np.zeros(10),
            "y_pred": np.arange(1.0, 11.0),
        }
    )
    cw_b2 = calibrate_cluster_weighted(
        cal_b2,
        alpha=0.10,
        benchmark="cold_drug",
        scaffold_col="scaffold_smiles",
        min_cal_clusters=10,
        forbidden_train_cells={"SHARED_CELL_1"},  # shared cell lines are valid in Benchmark 2!
        forbidden_train_drugs={"TRAIN_ONLY_DRUG"},
        forbidden_train_scaffolds={"TRAIN_ONLY_SCAF"},
    )
    assert cw_b2["calibration_unit"] == "scaffold_smiles"
    assert cw_b2["quantile"] == pytest.approx(10.0)

    with pytest.raises(AssertionError):
        calibrate_cluster_weighted(
            cal_b2, benchmark="cold_drug", scaffold_col="scaffold_smiles",
            min_cal_clusters=10, forbidden_train_scaffolds={"SCAF_0"},
        )

    # Mondrian per-drug calibration: valid only on cell_line, tracks sparse fallback separately
    mon = calibrate_mondrian_drug(cal_b1, alpha=0.10, min_cal_per_drug=20, benchmark="cell_line", min_cal_clusters=10)
    assert mon["n_mondrian_drugs"] == 0
    assert mon["n_fallback_drugs"] == 25

    # Make D0 have >= 20 cal obs to test Mondrian + sparse fallback split explicitly
    cal_mon_df = pd.concat(
        [
            pd.DataFrame({"SANGER_MODEL_ID": [f"C{i}" for i in range(20)], "DRUG_NAME": ["D_DENSE"] * 20, "y_true": np.zeros(20), "y_pred": np.arange(1.0, 21.0)}),
            pd.DataFrame({"SANGER_MODEL_ID": [f"C{i}" for i in range(5)], "DRUG_NAME": ["D_SPARSE"] * 5, "y_true": np.zeros(5), "y_pred": np.ones(5) * 5.0}),
        ],
        ignore_index=True,
    )
    mon2 = calibrate_mondrian_drug(cal_mon_df, alpha=0.10, min_cal_per_drug=20, benchmark="cell_line", min_cal_clusters=10)
    assert mon2["n_mondrian_drugs"] == 1
    assert mon2["drug_quantiles"]["D_DENSE"] == pytest.approx(19.0)
    assert "D_SPARSE" in mon2["fallback_drugs"]

    with pytest.raises(ValueError, match="not identifiable"):
        calibrate_mondrian_drug(cal_b2, benchmark="cold_drug")

    # Drug-normalized calibration using separate val_df
    val_df = pd.DataFrame({"SANGER_MODEL_ID": ["V0", "V1"], "DRUG_NAME": ["D_DENSE", "D_SPARSE"], "y_true": [0.0, 0.0], "y_pred": [2.0, 4.0]})
    dn = calibrate_drug_normalized(val_df, cal_mon_df, alpha=0.10, benchmark="cell_line", min_cal_clusters=10)
    assert "quantile_normalized" in dn and dn["formal_guarantee_claimed"] is False

    # Controlled empirical coverage check
    test_df = pd.DataFrame(
        {
            "SANGER_MODEL_ID": ["T0", "T0", "T1", "T1"],
            "DRUG_NAME": ["D_DENSE", "D_SPARSE", "D_DENSE", "D_SPARSE"],
            "y_true": [0.0, 0.0, 0.0, 0.0],
            "y_pred": [5.0, 5.0, 5.0, 25.0],
        }
    )
    cov = evaluate_empirical_conformal_coverage(test_df, mon2)
    assert cov["n_mondrian_test_pairs"] == 2
    assert cov["n_fallback_test_pairs"] == 2
    assert cov["coverage_label"] == "empirical"
    assert cov["formal_guarantee_claimed"] is False
