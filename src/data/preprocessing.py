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


def load_and_preprocess_mutations(
    file_path: str = "data/raw/mutations_summary_20260724.csv",
    cache_path: str | None = "data/processed/mutations_processed.parquet",
    top_genes: int = 150,
) -> pd.DataFrame:
    """
    Loads Cell Model Passports mutation summary data and builds per-cell-line numerical features:
    - Distinguishes truncating Loss-of-Function (frameshift, nonsense, ess_splice, start_lost, stop_lost)
      from missense/inframe variants using max VAF per (SANGER_MODEL_ID, gene_symbol).
    - Adds global driver burden summary features (total, LoF count, missense count, mean VAF).
    - Keyed by SANGER_MODEL_ID for stable merging.
    """
    if cache_path and os.path.exists(cache_path):
        logger.info(f"Loading cached mutation features from {cache_path}")
        return pd.read_parquet(cache_path)

    logger.info(f"Preprocessing mutation summary from {file_path}...")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Mutation file not found: {file_path}")

    df = pd.read_csv(file_path, low_memory=False)
    df = df.dropna(subset=["model_id", "gene_symbol"]).copy()
    df["model_id"] = df["model_id"].astype(str).str.strip()
    df["gene_symbol"] = df["gene_symbol"].astype(str).str.strip()
    df["vaf"] = pd.to_numeric(df["vaf"], errors="coerce").fillna(0.5).clip(0.0, 1.0)

    lof_effects = {"frameshift", "nonsense", "ess_splice", "start_lost", "stop_lost"}
    missense_effects = {"missense", "inframe"}

    df["is_lof"] = df["effect"].isin(lof_effects).astype(np.float32)
    df["is_missense"] = df["effect"].isin(missense_effects).astype(np.float32)
    df["lof_vaf"] = df["vaf"] * df["is_lof"]
    df["missense_vaf"] = df["vaf"] * df["is_missense"]

    # Global per-cell-line summary features
    summary = df.groupby("model_id", as_index=False).agg(
        MUT_TOTAL_COUNT=("gene_symbol", "count"),
        MUT_LOF_COUNT=("is_lof", "sum"),
        MUT_MISSENSE_COUNT=("is_missense", "sum"),
        MUT_MEAN_VAF=("vaf", "mean"),
    )

    # Select top frequently mutated genes across cell lines
    gene_counts = df.groupby("gene_symbol")["model_id"].nunique().sort_values(ascending=False)
    selected_genes = gene_counts.head(top_genes).index.tolist()

    sub = df[df["gene_symbol"].isin(selected_genes)]
    # Deduplicate multiple mutations in the same (model_id, gene_symbol) by taking max VAF per channel
    agg_gene = sub.groupby(["model_id", "gene_symbol"], as_index=False).agg(
        lof_vaf=("lof_vaf", "max"),
        missense_vaf=("missense_vaf", "max"),
    )

    lof_piv = agg_gene.pivot(index="model_id", columns="gene_symbol", values="lof_vaf").fillna(0.0)
    lof_piv.columns = [f"MUT_LOF_{c}" for c in lof_piv.columns]

    mis_piv = agg_gene.pivot(index="model_id", columns="gene_symbol", values="missense_vaf").fillna(0.0)
    mis_piv.columns = [f"MUT_MIS_{c}" for c in mis_piv.columns]

    out = summary.merge(lof_piv, on="model_id", how="left").merge(mis_piv, on="model_id", how="left").fillna(0.0)
    out = out.rename(columns={"model_id": "SANGER_MODEL_ID"})

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        out.to_parquet(cache_path, index=False)

    logger.info(f"Processed mutations for {len(out)} cell lines and {len(out.columns) - 1} features.")
    return out


def load_and_preprocess_cnv(
    file_path: str = "data/raw/cnv_summary_20260804.csv",
    cache_path: str | None = "data/processed/cnv_processed.parquet",
    top_genes: int = 200,
) -> pd.DataFrame:
    """
    Loads Cell Model Passports CNV summary data and builds per-cell-line log2(CN/2) features:
    - Deduplicates (model_id, symbol) prioritizing WGS over WES and Sanger over Broad.
    - Converts total_copy_number to centered log2(clip(CN, 0.05, 64)/2), imputing missing
      values from cn_category (Deletion=-2, Loss=-1, Neutral=0, Gain=+1, Amplification=+2).
    - Keyed by SANGER_MODEL_ID for stable merging.
    """
    if cache_path and os.path.exists(cache_path):
        logger.info(f"Loading cached CNV features from {cache_path}")
        return pd.read_parquet(cache_path)

    logger.info(f"Preprocessing CNV summary from {file_path}...")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"CNV file not found: {file_path}")

    df = pd.read_csv(
        file_path,
        usecols=["model_id", "symbol", "total_copy_number", "cn_category", "source", "data_type"],
        low_memory=False,
    )
    df = df.dropna(subset=["model_id", "symbol"]).copy()
    df["model_id"] = df["model_id"].astype(str).str.strip()
    df["symbol"] = df["symbol"].astype(str).str.strip()

    # Priority for deduplicating multiple assays per (model_id, symbol): WGS > WES, Sanger > Broad, non-null CN
    df["has_cn"] = df["total_copy_number"].notna().astype(int)
    df["dt_prio"] = (df["data_type"] == "WGS").astype(int)
    df["src_prio"] = (df["source"] == "Sanger").astype(int)
    df = df.sort_values(["has_cn", "dt_prio", "src_prio"], ascending=[False, False, False])
    df = df.drop_duplicates(subset=["model_id", "symbol"], keep="first")

    cat_to_log2 = {
        "Deletion": -2.0,
        "Loss": -1.0,
        "Neutral": 0.0,
        "Gain": 0.585,
        "Amplification": 1.585,
    }
    cn_vals = pd.to_numeric(df["total_copy_number"], errors="coerce")
    log2_cn = np.log2(np.clip(cn_vals, 0.05, 64.0) / 2.0)
    fallback_cn = df["cn_category"].map(cat_to_log2).fillna(0.0)
    df["cnv_score"] = np.where(cn_vals.notna(), log2_cn, fallback_cn).astype(np.float32)

    piv = df.pivot(index="model_id", columns="symbol", values="cnv_score").fillna(0.0)
    variances = piv.var().sort_values(ascending=False)
    selected_genes = variances.head(top_genes).index.tolist()
    piv = piv[selected_genes]
    piv.columns = [f"CNV_{c}" for c in piv.columns]

    out = piv.reset_index().rename(columns={"model_id": "SANGER_MODEL_ID"})

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        out.to_parquet(cache_path, index=False)

    logger.info(f"Processed CNV for {len(out)} cell lines and {len(out.columns) - 1} features.")
    return out
