import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_gdsc_response(file_path: str) -> pd.DataFrame:
    """
    Loads the GDSC drug response data.
    Supports Parquet, CSV, and Excel formats.
    """
    logger.info(f"Loading GDSC response data from {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Response data file not found: {file_path}")

    if file_path.endswith('.parquet'):
        df = pd.read_parquet(file_path)
    elif file_path.endswith('.xlsx') or file_path.endswith('.xls'):
        df = pd.read_excel(file_path)
    else:
        df = pd.read_csv(file_path)

    # Standardize column names
    df.columns = [col.upper() for col in df.columns]

    # Drop rows with missing crucial identifiers or response
    df = df.dropna(subset=['CELL_LINE_NAME', 'DRUG_ID', 'LN_IC50'])
    logger.info(f"Loaded {len(df)} response records.")
    return df


def load_rnaseq_tpm_expression(
    file_path: str = "data/raw/rnaseq_merged_rsem_tpm_20260323.csv",
    allowed_genes: set | list | None = None,
    cache_path: str | None = "data/processed/rnaseq_kegg_tpm.parquet",
) -> pd.DataFrame:
    """
    Loads real Cell Model Passports / Sanger RNA-seq log2(TPM+1) expression data.
    Returns a DataFrame with SANGER_MODEL_ID, CELL_LINE_NAME, and gene symbol columns.
    """
    if cache_path and os.path.exists(cache_path):
        logger.info(f"Loading cached RNA-seq expression from {cache_path}")
        return pd.read_parquet(cache_path)

    logger.info(f"Streaming RNA-seq TPM data from {file_path}...")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"RNA-seq TPM file not found: {file_path}")

    allowed_set = set(allowed_genes) if allowed_genes is not None else None

    with open(file_path, "r", encoding="utf-8") as f:
        model_ids = f.readline().strip().split(",")[3:]
        model_names = f.readline().strip().split(",")[3:]
        _data_sources = f.readline()
        _hdr = f.readline()

        rows = []
        found_genes = []
        seen = set()
        for line in f:
            idx1 = line.find(",")
            sym = line[:idx1].strip()
            if not sym or sym in seen:
                continue
            if allowed_set is not None and sym not in allowed_set:
                continue
            parts = line.strip().split(",")
            vals = [float(v) if v != "" else np.nan for v in parts[3:]]
            rows.append(vals)
            found_genes.append(sym)
            seen.add(sym)

    mat = np.array(rows, dtype=np.float32).T
    df = pd.DataFrame(mat, columns=found_genes)
    df.insert(0, "SANGER_MODEL_ID", model_ids)
    df.insert(1, "CELL_LINE_NAME", model_names)
    df = df.dropna(axis=1)
    df = df.drop_duplicates(subset=["SANGER_MODEL_ID"])

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        df.to_parquet(cache_path, index=False)

    logger.info(f"Loaded real RNA-seq expression for {len(df)} cell lines and {len(df.columns) - 2} genes.")
    return df

def load_gene_expression(file_path: str) -> pd.DataFrame:
    """
    Loads gene expression data.
    Assumes rows are cell lines and columns are genes.
    """
    logger.info(f"Loading gene expression data from {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Gene expression file not found: {file_path}")
    
    # GDSC expression data is often tab-separated or csv
    sep = '\t' if file_path.endswith('.txt') or file_path.endswith('.tsv') else ','
    df = pd.read_csv(file_path, sep=sep)
    
    # Assuming first column is cell line identifier
    id_col = df.columns[0]
    df = df.rename(columns={id_col: 'CELL_LINE_NAME'})
    
    # Drop duplicated cell lines if any, keeping the first
    df = df.drop_duplicates(subset=['CELL_LINE_NAME'])
    logger.info(f"Loaded expression data for {len(df)} cell lines and {len(df.columns)-1} genes.")
    return df

def merge_data(response_df: pd.DataFrame, expression_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merges drug response and gene expression on SANGER_MODEL_ID (if present in both) or CELL_LINE_NAME.
    """
    logger.info("Merging response and expression data...")
    if 'SANGER_MODEL_ID' in response_df.columns and 'SANGER_MODEL_ID' in expression_df.columns:
        expr_clean = expression_df.drop(columns=['CELL_LINE_NAME']) if 'CELL_LINE_NAME' in expression_df.columns else expression_df
        merged_df = pd.merge(response_df, expr_clean, on='SANGER_MODEL_ID', how='inner')
    else:
        merged_df = pd.merge(response_df, expression_df, on='CELL_LINE_NAME', how='inner')
    logger.info(f"Merged dataset shape: {merged_df.shape}")
    return merged_df

def cell_line_split(df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.1, random_state: int = 42):
    """
    Splits the dataset at the CELL-LINE level to prevent data leakage.
    Ensures that test cell lines are completely unseen during training.
    """
    logger.info(f"Splitting data by cell line. Test size: {test_size}, Val size: {val_size}")
    
    unique_cell_lines = df['CELL_LINE_NAME'].unique()
    
    # First split: Train+Val vs Test
    train_val_cells, test_cells = train_test_split(
        unique_cell_lines, test_size=test_size, random_state=random_state
    )
    
    # Second split: Train vs Val
    # Adjust val_size relative to the remaining training set
    relative_val_size = val_size / (1.0 - test_size)
    train_cells, val_cells = train_test_split(
        train_val_cells, test_size=relative_val_size, random_state=random_state
    )
    
    train_df = df[df['CELL_LINE_NAME'].isin(train_cells)]
    val_df = df[df['CELL_LINE_NAME'].isin(val_cells)]
    test_df = df[df['CELL_LINE_NAME'].isin(test_cells)]
    
    logger.info(f"Train samples: {len(train_df)}, Val samples: {len(val_df)}, Test samples: {len(test_df)}")
    return train_df, val_df, test_df
