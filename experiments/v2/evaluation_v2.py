import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_and_ranking_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    drugs: np.ndarray | list[str],
    min_samples_per_drug: int = 10,
) -> dict:
    """
    Computes global regression metrics (MAE, RMSE, R2, Pearson, Spearman)
    and within-drug ranking metrics (mean/median per-drug Pearson and Spearman).
    """
    y_true = np.asarray(y_true, dtype=np.float64).flatten()
    y_pred = np.asarray(y_pred, dtype=np.float64).flatten()

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))

    if np.std(y_pred) == 0 or np.std(y_true) == 0:
        pearson_corr, spearman_corr = 0.0, 0.0
    else:
        pearson_corr = float(pearsonr(y_true, y_pred)[0])
        spearman_corr = float(spearmanr(y_true, y_pred)[0])

    df = pd.DataFrame({"drug": list(drugs), "y_true": y_true, "y_pred": y_pred})
    per_drug = {}
    pearsons, spearmans = [], []
    for drug_name, grp in df.groupby("drug"):
        if len(grp) >= min_samples_per_drug and np.std(grp["y_pred"]) > 0 and np.std(grp["y_true"]) > 0:
            p = float(pearsonr(grp["y_true"], grp["y_pred"])[0])
            s = float(spearmanr(grp["y_true"], grp["y_pred"])[0])
            if not np.isnan(p) and not np.isnan(s):
                pearsons.append(p)
                spearmans.append(s)
                per_drug[str(drug_name)] = {
                    "n": int(len(grp)),
                    "pearson": round(p, 4),
                    "spearman": round(s, 4),
                    "mae": round(float(mean_absolute_error(grp["y_true"], grp["y_pred"])), 4),
                }

    return {
        "overall": {
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4),
            "Pearson": round(pearson_corr, 4),
            "Spearman": round(spearman_corr, 4),
            "mean_per_drug_pearson": round(float(np.mean(pearsons)), 4) if pearsons else 0.0,
            "median_per_drug_pearson": round(float(np.median(pearsons)), 4) if pearsons else 0.0,
            "mean_per_drug_spearman": round(float(np.mean(spearmans)), 4) if spearmans else 0.0,
            "median_per_drug_spearman": round(float(np.median(spearmans)), 4) if spearmans else 0.0,
            "num_evaluated_drugs": len(pearsons),
        },
        "per_drug": per_drug,
    }


def calibrate_and_evaluate_conformal(
    y_val: np.ndarray,
    val_pred: np.ndarray,
    y_test: np.ndarray,
    test_pred: np.ndarray,
    alpha: float = 0.10,
) -> tuple[dict, np.ndarray]:
    """
    Calibrates split conformal prediction interval strictly on validation residuals.
    Valid only for in-distribution drugs; not calibrated for external/unseen drugs.
    """
    val_residuals = np.abs(np.asarray(y_val, dtype=np.float64) - np.asarray(val_pred, dtype=np.float64))
    q_alpha = float(np.quantile(val_residuals, 1.0 - alpha))
    test_residuals = np.abs(np.asarray(y_test, dtype=np.float64) - np.asarray(test_pred, dtype=np.float64))
    test_coverage = float(np.mean(test_residuals <= q_alpha))
    info = {
        "alpha": alpha,
        "target_coverage": round(1.0 - alpha, 4),
        "conformal_quantile": round(q_alpha, 4),
        "test_coverage": round(test_coverage, 4),
        "calibration_scope": "in_distribution_gdsc2_drugs_only",
    }
    return info, val_residuals.astype(np.float32)


def aggregate_seed_metrics(seed_overall_list: list[dict]) -> dict:
    """
    Computes mean and standard deviation across seeds for every scalar metric.
    """
    if not seed_overall_list:
        return {}
    keys = [k for k, v in seed_overall_list[0].items() if isinstance(v, (int, float))]
    summary = {}
    for k in keys:
        vals = [float(m[k]) for m in seed_overall_list]
        summary[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=0)), 4),
        }
    return summary
