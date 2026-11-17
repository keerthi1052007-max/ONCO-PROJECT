import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr
import logging

logger = logging.getLogger(__name__)

def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Evaluates predictions using MAE, RMSE, R2, Pearson, and Spearman correlations.
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    # Handle cases where predictions might be constant (variance = 0)
    if np.std(y_pred) == 0:
        logger.warning("Predictions have zero variance. Pearson and Spearman correlations are undefined, setting to 0.")
        pearson_corr, spearman_corr = 0.0, 0.0
    else:
        pearson_corr, _ = pearsonr(y_true, y_pred)
        spearman_corr, _ = spearmanr(y_true, y_pred)
        
    metrics = {
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2,
        'Pearson': pearson_corr,
        'Spearman': spearman_corr
    }
    
    return metrics

def print_metrics(model_name: str, metrics: dict):
    print(f"--- {model_name} Performance ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    print("-" * 30)
