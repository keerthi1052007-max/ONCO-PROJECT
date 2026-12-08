from typing import Any

import numpy as np
import pandas as pd

VALID_BENCHMARKS = {"cell_line", "cold_drug", "joint"}


def _validate_cal_dataframe(
    cal_df: pd.DataFrame,
    benchmark: str = "cell_line",
    cell_col: str = "SANGER_MODEL_ID",
    drug_col: str = "DRUG_NAME",
    scaffold_col: str | None = None,
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    min_cal_clusters: int = 10,
    forbidden_train_cells: set[str] | None = None,
    forbidden_test_cells: set[str] | None = None,
    forbidden_train_drugs: set[str] | None = None,
    forbidden_test_drugs: set[str] | None = None,
    forbidden_train_scaffolds: set[str] | None = None,
    forbidden_test_scaffolds: set[str] | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Validates calibration DataFrame schema, missing rows, minimum cluster counts,
    and benchmark-specific leakage isolation rules.
    Returns (cleaned_df, cluster_col).
    """
    if benchmark not in VALID_BENCHMARKS:
        raise ValueError(f"Unsupported benchmark '{benchmark}'. Must be one of {sorted(VALID_BENCHMARKS)}.")

    required = [cell_col, drug_col, y_true_col, y_pred_col]
    if benchmark in ("cold_drug", "joint") and scaffold_col is not None:
        required.append(scaffold_col)
    missing_cols = [c for c in required if c not in cal_df.columns]
    if missing_cols:
        raise ValueError(f"Calibration DataFrame missing required columns: {missing_cols}")

    df = cal_df.dropna(subset=required).copy()
    if df.empty:
        raise ValueError("Calibration DataFrame has zero valid non-missing rows.")

    df[cell_col] = df[cell_col].astype(str)
    df[drug_col] = df[drug_col].astype(str)
    if scaffold_col is not None and scaffold_col in df.columns:
        df[scaffold_col] = df[scaffold_col].astype(str)

    cal_cells = set(df[cell_col].unique())
    cal_drugs = set(df[drug_col].unique())
    cal_scaffolds = set(df[scaffold_col].unique()) if scaffold_col and scaffold_col in df.columns else set()

    # Benchmark-specific leakage checks
    if benchmark in ("cell_line", "joint"):
        if forbidden_train_cells is not None:
            overlap = cal_cells & {str(s) for s in forbidden_train_cells}
            assert len(overlap) == 0, f"Leakage ({benchmark}): calibration overlaps with train cells: {sorted(overlap)[:5]}"
        if forbidden_test_cells is not None:
            overlap = cal_cells & {str(s) for s in forbidden_test_cells}
            assert len(overlap) == 0, f"Leakage ({benchmark}): calibration overlaps with test cells: {sorted(overlap)[:5]}"

    if benchmark in ("cold_drug", "joint"):
        if forbidden_train_drugs is not None:
            overlap = cal_drugs & {str(d) for d in forbidden_train_drugs}
            assert len(overlap) == 0, f"Leakage ({benchmark}): calibration overlaps with train drugs: {sorted(overlap)[:5]}"
        if forbidden_test_drugs is not None:
            overlap = cal_drugs & {str(d) for d in forbidden_test_drugs}
            assert len(overlap) == 0, f"Leakage ({benchmark}): calibration overlaps with test drugs: {sorted(overlap)[:5]}"
        if scaffold_col and forbidden_train_scaffolds is not None:
            overlap = cal_scaffolds & {str(s) for s in forbidden_train_scaffolds}
            assert len(overlap) == 0, f"Leakage ({benchmark}): calibration overlaps with train scaffolds: {sorted(overlap)[:5]}"
        if scaffold_col and forbidden_test_scaffolds is not None:
            overlap = cal_scaffolds & {str(s) for s in forbidden_test_scaffolds}
            assert len(overlap) == 0, f"Leakage ({benchmark}): calibration overlaps with test scaffolds: {sorted(overlap)[:5]}"

    if benchmark == "cell_line":
        cluster_col = cell_col
    elif benchmark == "cold_drug":
        cluster_col = scaffold_col if scaffold_col is not None else drug_col
    else:  # joint: cluster conservatively on scaffold if provided, else drug
        cluster_col = scaffold_col if scaffold_col is not None else drug_col

    n_clusters = int(df[cluster_col].nunique())
    if n_clusters < min_cal_clusters:
        raise ValueError(
            f"Insufficient calibration clusters ({cluster_col}) for benchmark '{benchmark}': "
            f"got {n_clusters}, require >= {min_cal_clusters}."
        )
    return df, cluster_col


def weighted_finite_sample_quantile(
    scores: np.ndarray,
    cluster_ids: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """
    Computes the cluster-weighted finite-sample conformal (1 - alpha) quantile.
    Each unique cluster c (of M total clusters) receives total weight 1 / (M + 1),
    distributed equally across its |D_c| observed pairs: w_{c,d} = 1 / ((M + 1) * |D_c|).
    A point mass of 1 / (M + 1) is placed at +inf.
    A 1e-12 floating-point tolerance is applied in searchsorted so exact rational
    boundaries (e.g., 9 * 0.1 = 0.8999999999999999) do not falsely overflow.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    scores = np.asarray(scores, dtype=np.float64)
    cluster_ids = np.asarray(cluster_ids)
    if len(scores) == 0 or len(scores) != len(cluster_ids):
        raise ValueError("scores and cluster_ids must be non-empty and of equal length.")

    unique_clusters, inv, counts = np.unique(cluster_ids, return_inverse=True, return_counts=True)
    m_clusters = len(unique_clusters)
    if (1.0 - alpha) > (m_clusters / (m_clusters + 1.0)) + 1e-12:
        return float("inf")

    weights = 1.0 / ((m_clusters + 1.0) * counts[inv])
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_weights = weights[order]
    cum_weights = np.cumsum(sorted_weights)
    idx = int(np.searchsorted(cum_weights, (1.0 - alpha) - 1e-12, side="left"))
    idx = min(idx, len(sorted_scores) - 1)
    return float(sorted_scores[idx])


def calibrate_cluster_weighted(
    cal_df: pd.DataFrame,
    alpha: float = 0.10,
    benchmark: str = "cell_line",
    min_cal_clusters: int = 10,
    cell_col: str = "SANGER_MODEL_ID",
    drug_col: str = "DRUG_NAME",
    scaffold_col: str | None = None,
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    forbidden_train_cells: set[str] | None = None,
    forbidden_test_cells: set[str] | None = None,
    forbidden_train_drugs: set[str] | None = None,
    forbidden_test_drugs: set[str] | None = None,
    forbidden_train_scaffolds: set[str] | None = None,
    forbidden_test_scaffolds: set[str] | None = None,
) -> dict[str, Any]:
    """
    Cluster-weighted split conformal calibration.
    - Benchmark 1 ('cell_line'): clusters by cell line, targeting cell-line-conditional
      expected coverage under cell-line exchangeability (assuming MAR missingness).
    - Benchmark 2 ('cold_drug') / 3 ('joint'): clusters by drug/scaffold; reports
      empirical OOD diagnostic coverage only (unseen scaffolds are not exchangeable).
    """
    df, cluster_col = _validate_cal_dataframe(
        cal_df,
        benchmark=benchmark,
        cell_col=cell_col,
        drug_col=drug_col,
        scaffold_col=scaffold_col,
        y_true_col=y_true_col,
        y_pred_col=y_pred_col,
        min_cal_clusters=min_cal_clusters,
        forbidden_train_cells=forbidden_train_cells,
        forbidden_test_cells=forbidden_test_cells,
        forbidden_train_drugs=forbidden_train_drugs,
        forbidden_test_drugs=forbidden_test_drugs,
        forbidden_train_scaffolds=forbidden_train_scaffolds,
        forbidden_test_scaffolds=forbidden_test_scaffolds,
    )
    residuals = np.abs(df[y_true_col].values.astype(np.float64) - df[y_pred_col].values.astype(np.float64))
    q_alpha = weighted_finite_sample_quantile(residuals, df[cluster_col].values, alpha=alpha)

    return {
        "method": "cluster_weighted_split_conformal",
        "benchmark": benchmark,
        "calibration_unit": cluster_col,
        "nonconformity_score": "abs_residual_weighted_by_inv_cluster_size",
        "alpha": alpha,
        "target_coverage": round(1.0 - alpha, 4),
        "quantile": q_alpha,
        "n_cal_pairs": int(len(df)),
        "n_cal_clusters": int(df[cluster_col].nunique()),
        "n_cal_cells": int(df[cell_col].nunique()),
        "n_cal_drugs": int(df[drug_col].nunique()),
        "formal_guarantee_claimed": False,
        "coverage_label": "empirical",
    }


def calibrate_cell_line_subsampled(
    cal_df: pd.DataFrame,
    alpha: float = 0.10,
    n_subsamples: int = 200,
    seed: int = 42,
    benchmark: str = "cell_line",
    min_cal_clusters: int = 10,
    cell_col: str = "SANGER_MODEL_ID",
    drug_col: str = "DRUG_NAME",
    scaffold_col: str | None = None,
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    forbidden_train_cells: set[str] | None = None,
    forbidden_test_cells: set[str] | None = None,
    forbidden_train_drugs: set[str] | None = None,
    forbidden_test_drugs: set[str] | None = None,
    forbidden_train_scaffolds: set[str] | None = None,
    forbidden_test_scaffolds: set[str] | None = None,
) -> dict[str, Any]:
    """
    Deterministic cluster-subsampled split conformal calibration:
    Draws 1 random observation per calibration cluster across `n_subsamples` iterations
    and averages the exact finite-sample order statistic k = ceil((M + 1) * (1 - alpha))
    at zero-indexed position (k - 1). Returns +inf when k > M.
    """
    df, cluster_col = _validate_cal_dataframe(
        cal_df,
        benchmark=benchmark,
        cell_col=cell_col,
        drug_col=drug_col,
        scaffold_col=scaffold_col,
        y_true_col=y_true_col,
        y_pred_col=y_pred_col,
        min_cal_clusters=min_cal_clusters,
        forbidden_train_cells=forbidden_train_cells,
        forbidden_test_cells=forbidden_test_cells,
        forbidden_train_drugs=forbidden_train_drugs,
        forbidden_test_drugs=forbidden_test_drugs,
        forbidden_train_scaffolds=forbidden_train_scaffolds,
        forbidden_test_scaffolds=forbidden_test_scaffolds,
    )
    df["abs_err"] = np.abs(df[y_true_col].values.astype(np.float64) - df[y_pred_col].values.astype(np.float64))
    grouped = [grp["abs_err"].values for _, grp in df.groupby(cluster_col, sort=True)]
    m_clusters = len(grouped)
    k = int(np.ceil((m_clusters + 1) * (1.0 - alpha)))

    if k > m_clusters:
        q_mean = float("inf")
        q_std = 0.0
    else:
        rng = np.random.default_rng(seed)
        qs = []
        for _ in range(n_subsamples):
            sample = np.array([g[int(rng.integers(0, len(g)))] for g in grouped], dtype=np.float64)
            qs.append(float(np.sort(sample)[k - 1]))
        q_mean = float(np.mean(qs))
        q_std = float(np.std(qs, ddof=0))

    return {
        "method": "cluster_subsampled_split_conformal",
        "benchmark": benchmark,
        "calibration_unit": f"1_obs_per_{cluster_col}_subsample",
        "nonconformity_score": "abs_residual",
        "alpha": alpha,
        "order_statistic_k": k,
        "n_subsamples": n_subsamples,
        "seed": seed,
        "target_coverage": round(1.0 - alpha, 4),
        "quantile": q_mean,
        "quantile_subsample_std": round(q_std, 6),
        "n_cal_pairs": int(len(df)),
        "n_cal_clusters": m_clusters,
        "formal_guarantee_claimed": False,
        "coverage_label": "empirical",
    }


def calibrate_drug_normalized(
    val_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    alpha: float = 0.10,
    shrinkage_k: float = 10.0,
    benchmark: str = "cell_line",
    min_cal_clusters: int = 10,
    cell_col: str = "SANGER_MODEL_ID",
    drug_col: str = "DRUG_NAME",
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    forbidden_train_cells: set[str] | None = None,
    forbidden_test_cells: set[str] | None = None,
) -> dict[str, Any]:
    """
    Drug-normalized cluster-weighted conformal calibration (Benchmark 1 / known drugs only):
      1. Estimates per-drug scale sigma_d strictly on `val_df` with empirical Bayes shrinkage
         toward global validation scale s_global: sigma_d = (n_d * s_d + k * s_global) / (n_d + k).
      2. Computes normalized residuals r_{c,d} = |y_{c,d} - yhat_{c,d}| / sigma_d on `cal_df`.
      3. Calibrates q_alpha using cluster-weighted finite-sample quantile on `cal_df`.
    """
    if benchmark != "cell_line":
        raise ValueError(
            f"Drug-normalized calibration requires known drugs shared between val/cal/test "
            f"(not supported for benchmark='{benchmark}')."
        )

    vdf = val_df.dropna(subset=[drug_col, y_true_col, y_pred_col]).copy()
    if vdf.empty:
        raise ValueError("Validation DataFrame cannot be empty for drug-scale estimation.")
    vdf[drug_col] = vdf[drug_col].astype(str)
    vdf["abs_err"] = np.abs(vdf[y_true_col].values.astype(np.float64) - vdf[y_pred_col].values.astype(np.float64))

    s_global = float(np.maximum(vdf["abs_err"].mean(), 1e-6))
    drug_scales: dict[str, float] = {}
    for d_name, grp in vdf.groupby(drug_col):
        n_d = len(grp)
        s_d = float(grp["abs_err"].mean())
        drug_scales[str(d_name)] = float(max((n_d * s_d + shrinkage_k * s_global) / (n_d + shrinkage_k), 1e-6))

    cdf, cluster_col = _validate_cal_dataframe(
        cal_df,
        benchmark=benchmark,
        cell_col=cell_col,
        drug_col=drug_col,
        y_true_col=y_true_col,
        y_pred_col=y_pred_col,
        min_cal_clusters=min_cal_clusters,
        forbidden_train_cells=forbidden_train_cells,
        forbidden_test_cells=forbidden_test_cells,
    )
    scales_cal = np.array([drug_scales.get(d, s_global) for d in cdf[drug_col].values], dtype=np.float64)
    norm_res = np.abs(cdf[y_true_col].values.astype(np.float64) - cdf[y_pred_col].values.astype(np.float64)) / scales_cal
    q_norm = weighted_finite_sample_quantile(norm_res, cdf[cluster_col].values, alpha=alpha)

    return {
        "method": "drug_normalized_cluster_weighted_conformal",
        "benchmark": benchmark,
        "calibration_unit": cluster_col,
        "nonconformity_score": "abs_residual_divided_by_val_drug_scale",
        "alpha": alpha,
        "shrinkage_k": shrinkage_k,
        "global_val_scale": round(s_global, 6),
        "quantile_normalized": q_norm,
        "drug_scales": drug_scales,
        "n_cal_pairs": int(len(cdf)),
        "n_cal_clusters": int(cdf[cluster_col].nunique()),
        "formal_guarantee_claimed": False,
        "coverage_label": "empirical",
    }


def calibrate_mondrian_drug(
    cal_df: pd.DataFrame,
    alpha: float = 0.10,
    min_cal_per_drug: int = 20,
    benchmark: str = "cell_line",
    min_cal_clusters: int = 10,
    cell_col: str = "SANGER_MODEL_ID",
    drug_col: str = "DRUG_NAME",
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    forbidden_train_cells: set[str] | None = None,
    forbidden_test_cells: set[str] | None = None,
) -> dict[str, Any]:
    """
    Drug-wise Mondrian split conformal calibration (known-drug Benchmark 1 ONLY).
    For drugs with n_cal_d >= min_cal_per_drug, computes the exact finite-sample
    order statistic k_d = ceil((n_cal_d + 1) * (1 - alpha)) at index (k_d - 1).
    Sparse drugs (n_cal_d < min_cal_per_drug) and unseen drugs are explicitly tracked
    as falling back to the separate cluster-weighted global quantile (never disguised
    as Mondrian-calibrated).
    Not valid for cold-drug benchmarks where test drugs have zero calibration observations.
    """
    if benchmark != "cell_line":
        raise ValueError(
            f"Mondrian per-drug calibration is not identifiable for benchmark='{benchmark}' "
            "because held-out test drugs have zero calibration observations."
        )

    cdf, cluster_col = _validate_cal_dataframe(
        cal_df,
        benchmark=benchmark,
        cell_col=cell_col,
        drug_col=drug_col,
        y_true_col=y_true_col,
        y_pred_col=y_pred_col,
        min_cal_clusters=min_cal_clusters,
        forbidden_train_cells=forbidden_train_cells,
        forbidden_test_cells=forbidden_test_cells,
    )
    cdf["abs_err"] = np.abs(cdf[y_true_col].values.astype(np.float64) - cdf[y_pred_col].values.astype(np.float64))
    global_fallback = weighted_finite_sample_quantile(cdf["abs_err"].values, cdf[cluster_col].values, alpha=alpha)

    drug_quantiles: dict[str, float] = {}
    fallback_drugs: list[str] = []
    for d_name, grp in cdf.groupby(drug_col, sort=True):
        n_d = len(grp)
        if n_d < min_cal_per_drug:
            fallback_drugs.append(str(d_name))
            continue
        k_d = int(np.ceil((n_d + 1) * (1.0 - alpha)))
        if k_d > n_d:
            drug_quantiles[str(d_name)] = float("inf")
        else:
            drug_quantiles[str(d_name)] = float(np.sort(grp["abs_err"].values)[k_d - 1])

    return {
        "method": "mondrian_per_drug_split_conformal",
        "benchmark": benchmark,
        "calibration_unit": drug_col,
        "nonconformity_score": "abs_residual_per_drug",
        "alpha": alpha,
        "min_cal_per_drug": min_cal_per_drug,
        "drug_quantiles": drug_quantiles,
        "fallback_drugs": fallback_drugs,
        "global_fallback_quantile": global_fallback,
        "n_mondrian_drugs": len(drug_quantiles),
        "n_fallback_drugs": len(fallback_drugs),
        "formal_guarantee_claimed": False,
        "coverage_label": "empirical",
    }


def evaluate_empirical_conformal_coverage(
    test_df: pd.DataFrame,
    calibration_result: dict[str, Any],
    cell_col: str = "SANGER_MODEL_ID",
    drug_col: str = "DRUG_NAME",
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
) -> dict[str, Any]:
    """
    Evaluates empirical test coverage across pair-level marginal, cell-line-conditional
    expected, cell-line simultaneous, and drug-level median views.
    All reported coverage numbers are strictly labeled as empirical.
    """
    df = test_df.dropna(subset=[cell_col, drug_col, y_true_col, y_pred_col]).copy()
    if df.empty:
        raise ValueError("Test DataFrame has zero valid rows.")
    df[cell_col] = df[cell_col].astype(str)
    df[drug_col] = df[drug_col].astype(str)

    n_mondrian_pairs = 0
    n_fallback_pairs = 0

    if "quantile_normalized" in calibration_result:
        q_norm = calibration_result["quantile_normalized"]
        s_global = calibration_result["global_val_scale"]
        scales = calibration_result["drug_scales"]
        half_widths = np.array([q_norm * scales.get(d, s_global) for d in df[drug_col].values], dtype=np.float64)
    elif "drug_quantiles" in calibration_result:
        dq = calibration_result["drug_quantiles"]
        fb = calibration_result["global_fallback_quantile"]
        hw_list = []
        for d in df[drug_col].values:
            if d in dq:
                hw_list.append(dq[d])
                n_mondrian_pairs += 1
            else:
                hw_list.append(fb)
                n_fallback_pairs += 1
        half_widths = np.array(hw_list, dtype=np.float64)
    else:
        q_val = calibration_result["quantile"]
        half_widths = np.full(len(df), q_val, dtype=np.float64)

    abs_err = np.abs(df[y_true_col].values.astype(np.float64) - df[y_pred_col].values.astype(np.float64))
    df["covered"] = (abs_err <= half_widths).astype(np.float64)
    df["interval_width"] = 2.0 * half_widths

    pair_cov = float(df["covered"].mean())
    per_cell = df.groupby(cell_col)["covered"]
    cell_cond_cov = float(per_cell.mean().mean())
    cell_simul_cov = float(per_cell.min().mean())
    per_drug_cov = df.groupby(drug_col)["covered"].mean()

    res = {
        "coverage_label": "empirical",
        "formal_guarantee_claimed": False,
        "pair_level_empirical_coverage": round(pair_cov, 4),
        "cell_line_conditional_expected_coverage": round(cell_cond_cov, 4),
        "cell_line_simultaneous_empirical_coverage": round(cell_simul_cov, 4),
        "drug_level_median_empirical_coverage": round(float(per_drug_cov.median()), 4),
        "mean_interval_width": round(float(df["interval_width"].mean()), 4),
        "n_test_pairs": int(len(df)),
        "n_test_cells": int(df[cell_col].nunique()),
        "n_test_drugs": int(df[drug_col].nunique()),
    }
    if "drug_quantiles" in calibration_result:
        res["n_mondrian_test_pairs"] = n_mondrian_pairs
        res["n_fallback_test_pairs"] = n_fallback_pairs
    return res
