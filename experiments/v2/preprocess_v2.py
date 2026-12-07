import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

LOF_EFFECTS = {"frameshift", "nonsense", "ess_splice", "start_lost", "stop_lost"}
MISSENSE_EFFECTS = {"missense", "inframe"}
CNV_CATEGORY_TO_LOG2 = {
    "Deletion": -2.0,
    "Loss": -1.0,
    "Neutral": 0.0,
    "Gain": 0.585,
    "Amplification": 1.585,
}


def generate_cell_line_splits(
    matched_sids: list[str] | np.ndarray,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
    expected_counts: dict | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """
    Produces leakage-free, cell-line-disjoint splits and verifies disjointness and counts.
    """
    unique_sids = list(dict.fromkeys(str(s) for s in matched_sids))
    train_val_sids, test_sids = train_test_split(
        unique_sids, test_size=test_size, random_state=random_state
    )
    val_rel = val_size / (1.0 - test_size)
    train_sids, val_sids = train_test_split(
        train_val_sids, test_size=val_rel, random_state=random_state
    )

    tr_set, va_set, te_set = set(train_sids), set(val_sids), set(test_sids)
    assert len(tr_set & va_set) == 0, "Overlap between train and val splits!"
    assert len(tr_set & te_set) == 0, "Overlap between train and test splits!"
    assert len(va_set & te_set) == 0, "Overlap between val and test splits!"
    assert (tr_set | va_set | te_set) == set(unique_sids), "Split union does not match input cell lines!"

    if expected_counts and len(unique_sids) == expected_counts.get("total"):
        assert len(train_sids) == expected_counts["train"], f"Expected {expected_counts['train']} train, got {len(train_sids)}"
        assert len(val_sids) == expected_counts["val"], f"Expected {expected_counts['val']} val, got {len(val_sids)}"
        assert len(test_sids) == expected_counts["test"], f"Expected {expected_counts['test']} test, got {len(test_sids)}"

    return list(train_sids), list(val_sids), list(test_sids)


def select_top_variance_genes(
    expr_df: pd.DataFrame,
    train_sids: list[str] | set[str],
    candidate_genes: list[str],
    num_genes: int = 800,
    id_col: str = "SANGER_MODEL_ID",
) -> list[str]:
    """
    Selects top high-variance RNA-seq genes using ONLY training cell lines.
    """
    train_set = set(train_sids)
    train_df = expr_df[expr_df[id_col].isin(train_set)]
    variances = train_df[candidate_genes].var(ddof=1).sort_values(ascending=False)
    return variances.head(num_genes).index.tolist()


def fit_and_apply_expression_scaler(
    expr_df: pd.DataFrame,
    gene_cols: list[str],
    train_sids: list[str] | set[str],
    id_col: str = "SANGER_MODEL_ID",
) -> tuple[dict[str, np.ndarray], dict]:
    """
    Fits StandardScaler on training cell lines only and transforms all cell lines.
    Returns (sid_to_scaled_expr, scaler_params).
    """
    train_set = set(train_sids)
    train_mask = expr_df[id_col].isin(train_set).values
    scaler = StandardScaler()
    scaler.fit(expr_df.loc[train_mask, gene_cols].values.astype(np.float32))
    scaled = scaler.transform(expr_df[gene_cols].values.astype(np.float32)).astype(np.float32)

    sid_map = {str(sid): scaled[i] for i, sid in enumerate(expr_df[id_col].values)}
    params = {
        "cols": list(gene_cols),
        "mean": scaler.mean_.astype(np.float32),
        "scale": scaler.scale_.astype(np.float32),
    }
    return sid_map, params


def preprocess_mutations_train_only(
    raw_mut_df: pd.DataFrame,
    all_sids: list[str],
    train_sids: list[str] | set[str],
    top_genes: int = 150,
) -> tuple[dict[str, np.ndarray], list[str], dict]:
    """
    Leakage-free mutation preprocessing:
    - Selects top mutated genes using ONLY training cell lines.
    - Preserves LoF vs Missense max-VAF channels in [0, 1] (unscaled, avoiding sparse Z-score explosion).
    - Applies log1p + train-only StandardScaler to mutation count summary columns.
    - Preserves HAS_MUTATION_PROFILE availability indicator.
    """
    df = raw_mut_df.dropna(subset=["model_id", "gene_symbol"]).copy()
    df["model_id"] = df["model_id"].astype(str).str.strip()
    df["gene_symbol"] = df["gene_symbol"].astype(str).str.strip()
    df["vaf"] = pd.to_numeric(df["vaf"], errors="coerce").fillna(0.5).clip(0.0, 1.0)
    df["is_lof"] = df["effect"].isin(LOF_EFFECTS).astype(np.float32)
    df["is_missense"] = df["effect"].isin(MISSENSE_EFFECTS).astype(np.float32)
    df["lof_vaf"] = df["vaf"] * df["is_lof"]
    df["missense_vaf"] = df["vaf"] * df["is_missense"]

    train_set = set(train_sids)
    train_mut = df[df["model_id"].isin(train_set)]
    selected_genes = (
        train_mut.groupby("gene_symbol")["model_id"]
        .nunique()
        .sort_values(ascending=False)
        .head(top_genes)
        .index.tolist()
    )

    present_sids = set(df["model_id"].unique())
    summary = df.groupby("model_id", as_index=False).agg(
        MUT_TOTAL_COUNT=("gene_symbol", "count"),
        MUT_LOF_COUNT=("is_lof", "sum"),
        MUT_MISSENSE_COUNT=("is_missense", "sum"),
        MUT_MEAN_VAF=("vaf", "mean"),
    )

    sub = df[df["gene_symbol"].isin(selected_genes)]
    agg_gene = sub.groupby(["model_id", "gene_symbol"], as_index=False).agg(
        lof_vaf=("lof_vaf", "max"),
        missense_vaf=("missense_vaf", "max"),
    )

    lof_cols = [f"MUT_LOF_{g}" for g in selected_genes]
    mis_cols = [f"MUT_MIS_{g}" for g in selected_genes]
    count_cols = ["MUT_TOTAL_COUNT", "MUT_LOF_COUNT", "MUT_MISSENSE_COUNT"]

    base = pd.DataFrame({"model_id": [str(s) for s in all_sids]})
    base["HAS_MUTATION_PROFILE"] = base["model_id"].isin(present_sids).astype(np.float32)
    base = base.merge(summary, on="model_id", how="left")

    lof_piv = agg_gene.pivot(index="model_id", columns="gene_symbol", values="lof_vaf")
    lof_piv.columns = [f"MUT_LOF_{c}" for c in lof_piv.columns]
    mis_piv = agg_gene.pivot(index="model_id", columns="gene_symbol", values="missense_vaf")
    mis_piv.columns = [f"MUT_MIS_{c}" for c in mis_piv.columns]

    base = base.merge(lof_piv, on="model_id", how="left").merge(mis_piv, on="model_id", how="left")
    for col in lof_cols + mis_cols + count_cols + ["MUT_MEAN_VAF"]:
        if col not in base.columns:
            base[col] = 0.0
    base = base.fillna(0.0)

    # Apply log1p + train-only StandardScaler to count columns only; keep VAFs and flags in [0, 1]
    base[count_cols] = np.log1p(base[count_cols].values.astype(np.float32))
    train_mask = base["model_id"].isin(train_set).values
    count_scaler = StandardScaler()
    count_scaler.fit(base.loc[train_mask, count_cols].values.astype(np.float32))
    base[count_cols] = count_scaler.transform(base[count_cols].values.astype(np.float32)).astype(np.float32)

    mut_cols = ["HAS_MUTATION_PROFILE"] + count_cols + ["MUT_MEAN_VAF"] + lof_cols + mis_cols
    mat = base[mut_cols].values.astype(np.float32)
    sid_map = {str(sid): mat[i] for i, sid in enumerate(base["model_id"].values)}
    transform_info = {
        "selected_genes": selected_genes,
        "mut_cols": mut_cols,
        "vaf_scaling": "identity_unscaled_0_1",
        "count_scaling": "log1p_train_standard_scaler",
        "count_scaler_mean": count_scaler.mean_.astype(np.float32),
        "count_scaler_scale": count_scaler.scale_.astype(np.float32),
    }
    return sid_map, mut_cols, transform_info


def preprocess_cnv_train_only(
    raw_cnv_df: pd.DataFrame,
    all_sids: list[str],
    train_sids: list[str] | set[str],
    top_genes: int = 200,
) -> tuple[dict[str, np.ndarray], list[str], dict]:
    """
    Leakage-free CNV preprocessing:
    - Deduplicates (model_id, symbol) prioritizing WGS > WES, Sanger > Broad, non-null CN.
    - Converts total_copy_number to log2(clip(CN, 0.05, 64.0) / 2.0) with cn_category fallback.
    - Selects top variance genes using ONLY training cell lines.
    - Fits StandardScaler on training cell lines only; preserves HAS_CNV_PROFILE.
    """
    df = raw_cnv_df.dropna(subset=["model_id", "symbol"]).copy()
    df["model_id"] = df["model_id"].astype(str).str.strip()
    df["symbol"] = df["symbol"].astype(str).str.strip()

    df["has_cn"] = df["total_copy_number"].notna().astype(int)
    df["dt_prio"] = (df.get("data_type", pd.Series("", index=df.index)) == "WGS").astype(int)
    df["src_prio"] = (df.get("source", pd.Series("", index=df.index)) == "Sanger").astype(int)
    df = df.sort_values(["has_cn", "dt_prio", "src_prio"], ascending=[False, False, False])
    df = df.drop_duplicates(subset=["model_id", "symbol"], keep="first")

    cn_vals = pd.to_numeric(df["total_copy_number"], errors="coerce")
    log2_cn = np.log2(np.clip(cn_vals, 0.05, 64.0) / 2.0)
    fallback_cn = df["cn_category"].map(CNV_CATEGORY_TO_LOG2).fillna(0.0)
    df["cnv_score"] = np.where(cn_vals.notna(), log2_cn, fallback_cn).astype(np.float32)

    present_sids = set(df["model_id"].unique())
    piv = df.pivot(index="model_id", columns="symbol", values="cnv_score")

    train_set = set(train_sids)
    train_piv = piv.loc[piv.index.isin(train_set)].fillna(0.0)
    selected_genes = train_piv.var(ddof=1).sort_values(ascending=False).head(top_genes).index.tolist()

    base = pd.DataFrame({"model_id": [str(s) for s in all_sids]})
    base["HAS_CNV_PROFILE"] = base["model_id"].isin(present_sids).astype(np.float32)

    sub_piv = piv[selected_genes].copy()
    sub_piv.columns = [f"CNV_{g}" for g in selected_genes]
    cnv_gene_cols = list(sub_piv.columns)

    base = base.merge(sub_piv, on="model_id", how="left").fillna(0.0)
    train_mask = base["model_id"].isin(train_set).values

    cnv_scaler = StandardScaler()
    cnv_scaler.fit(base.loc[train_mask, cnv_gene_cols].values.astype(np.float32))
    base[cnv_gene_cols] = cnv_scaler.transform(base[cnv_gene_cols].values.astype(np.float32)).astype(np.float32)

    cnv_cols = ["HAS_CNV_PROFILE"] + cnv_gene_cols
    mat = base[cnv_cols].values.astype(np.float32)
    sid_map = {str(sid): mat[i] for i, sid in enumerate(base["model_id"].values)}
    transform_info = {
        "selected_genes": selected_genes,
        "cnv_cols": cnv_cols,
        "cnv_scaler_mean": cnv_scaler.mean_.astype(np.float32),
        "cnv_scaler_scale": cnv_scaler.scale_.astype(np.float32),
    }
    return sid_map, cnv_cols, transform_info
