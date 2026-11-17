import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from src.evaluation.metrics import evaluate_predictions
import joblib
import logging

logger = logging.getLogger(__name__)

class BaselineMeanModel:
    """Predicts the mean of the training data."""
    def __init__(self):
        self.mean_val = None
        
    def fit(self, X, y):
        self.mean_val = np.mean(y)
        
    def predict(self, X):
        return np.full(shape=(X.shape[0],), fill_value=self.mean_val)

def train_ridge(X_train, y_train, alpha=1.0):
    logger.info(f"Training Ridge Regression (alpha={alpha})...")
    model = Ridge(alpha=alpha, random_state=42)
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train, n_estimators=100, max_depth=None):
    logger.info(f"Training Random Forest (trees={n_estimators}, max_depth={max_depth})...")
    model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def train_xgboost(X_train, y_train, n_estimators=100, learning_rate=0.1, max_depth=6):
    logger.info(f"Training XGBoost (trees={n_estimators}, lr={learning_rate}, max_depth={max_depth})...")
    model = XGBRegressor(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def save_model(model, filepath):
    joblib.dump(model, filepath)
    logger.info(f"Model saved to {filepath}")

def load_model(filepath):
    return joblib.load(filepath)
