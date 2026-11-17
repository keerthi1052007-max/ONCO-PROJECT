import pandas as pd
import numpy as np
from sklearn.feature_selection import VarianceThreshold
import logging

logger = logging.getLogger(__name__)

def select_high_variance_genes(expression_df: pd.DataFrame, num_genes: int = 2000, id_col: str = 'CELL_LINE_NAME') -> pd.DataFrame:
    """
    Selects the top `num_genes` highly variable genes based on variance.
    This reduces the dimensionality of the expression data.
    """
    logger.info(f"Selecting top {num_genes} high-variance genes from {len(expression_df.columns)-1} initial genes...")
    
    # Separate the identifier column from features
    if id_col in expression_df.columns:
        ids = expression_df[id_col]
        features = expression_df.drop(columns=[id_col])
    else:
        ids = None
        features = expression_df
    
    # Calculate variance for each gene
    variances = features.var()
    
    # Sort genes by variance in descending order
    sorted_genes = variances.sort_values(ascending=False)
    
    # Select top genes
    selected_genes = sorted_genes.head(num_genes).index.tolist()
    
    # Create the reduced dataframe
    reduced_features = features[selected_genes]
    
    if ids is not None:
        reduced_df = pd.concat([ids, reduced_features], axis=1)
    else:
        reduced_df = reduced_features
        
    logger.info(f"Feature selection complete. Reduced shape: {reduced_df.shape}")
    return reduced_df

def normalize_expression(expression_df: pd.DataFrame, id_col: str = 'CELL_LINE_NAME') -> pd.DataFrame:
    """
    Normalizes the gene expression data (e.g., Z-score standardization).
    This assumes that the expression_df has already been separated into train/val/test
    if strict leakage prevention on scaling is required.
    However, for GDSC RMA normalized data, it is often already log-transformed.
    Standard scaling per gene across cell lines is common.
    """
    from sklearn.preprocessing import StandardScaler
    
    logger.info("Normalizing gene expression data...")
    if id_col in expression_df.columns:
        ids = expression_df[id_col].reset_index(drop=True)
        features = expression_df.drop(columns=[id_col]).reset_index(drop=True)
    else:
        ids = None
        features = expression_df.reset_index(drop=True)
        
    scaler = StandardScaler()
    scaled_features = pd.DataFrame(scaler.fit_transform(features), columns=features.columns)
    
    if ids is not None:
        return pd.concat([ids, scaled_features], axis=1), scaler
    return scaled_features, scaler
