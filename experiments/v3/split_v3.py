import datetime
import json
import os
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DEFAULT_RATIOS = {
    "train": 0.60,
    "val": 0.125,
    "cal": 0.125,
    "test": 0.15,
}


def extract_bemis_murcko_scaffold(smiles: str | None) -> dict[str, Any]:
    """
    Standardizes a compound SMILES by stripping salts (selecting the largest fragment)
    and computing its non-isomeric canonical SMILES and Bemis-Murcko scaffold.
    Acyclic compounds (no ring atoms) are assigned to the stable 'ACYCLIC' group.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return {
            "valid": False,
            "reason": "empty_or_non_string_smiles",
            "has_salt_or_fragment": False,
            "canonical_smiles": None,
            "scaffold_smiles": None,
            "is_acyclic": False,
        }

    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return {
            "valid": False,
            "reason": "invalid_rdkit_smiles",
            "has_salt_or_fragment": ("." in smiles),
            "canonical_smiles": None,
            "scaffold_smiles": None,
            "is_acyclic": False,
        }

    has_frag = "." in smiles
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if not frags:
        return {
            "valid": False,
            "reason": "no_valid_fragments",
            "has_salt_or_fragment": has_frag,
            "canonical_smiles": None,
            "scaffold_smiles": None,
            "is_acyclic": False,
        }

    largest = max(frags, key=lambda m: m.GetNumAtoms()) if len(frags) > 1 else mol
    canonical_smiles = Chem.MolToSmiles(largest, isomericSmiles=False)
    scaf = MurckoScaffold.GetScaffoldForMol(largest)
    if scaf is None or scaf.GetNumAtoms() == 0:
        scaffold_smiles = "ACYCLIC"
        is_acyclic = True
    else:
        scaffold_smiles = Chem.MolToSmiles(scaf, isomericSmiles=False)
        is_acyclic = False

    return {
        "valid": True,
        "reason": None,
        "has_salt_or_fragment": has_frag,
        "canonical_smiles": canonical_smiles,
        "scaffold_smiles": scaffold_smiles,
        "is_acyclic": is_acyclic,
    }


def generate_four_way_cell_line_split(
    matched_sids: list[str] | np.ndarray,
    ratios: dict[str, float] | None = None,
    random_state: int = 42,
) -> dict[str, list[str]]:
    """
    Creates a deterministic, strictly disjoint 4-way cell-line split
    (train / val / cal / test) for Benchmark 1 (known drugs).
    """
    ratios = ratios or DEFAULT_RATIOS
    if not np.isclose(sum(ratios.values()), 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {sum(ratios.values())}")

    unique_sids = list(dict.fromkeys(str(s) for s in matched_sids))
    if len(unique_sids) < 4:
        raise ValueError(f"Need at least 4 cell lines for a 4-way split, got {len(unique_sids)}")

    train_val_cal, test_sids = train_test_split(
        unique_sids, test_size=ratios["test"], random_state=random_state
    )
    rem_ratio = 1.0 - ratios["test"]
    val_cal_rel = (ratios["val"] + ratios["cal"]) / rem_ratio
    train_sids, val_cal_sids = train_test_split(
        train_val_cal, test_size=val_cal_rel, random_state=random_state
    )
    cal_rel = ratios["cal"] / (ratios["val"] + ratios["cal"])
    val_sids, cal_sids = train_test_split(
        val_cal_sids, test_size=cal_rel, random_state=random_state
    )

    splits = {
        "train": list(train_sids),
        "val": list(val_sids),
        "cal": list(cal_sids),
        "test": list(test_sids),
    }
    _assert_disjoint_partitions(splits, set(unique_sids), entity_label="cell_line")
    return splits


def _assert_disjoint_partitions(
    partitions: dict[str, list[str]],
    expected_universe: set[str],
    entity_label: str = "item",
) -> None:
    sets = {k: set(v) for k, v in partitions.items()}
    keys = list(sets.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            overlap = sets[keys[i]] & sets[keys[j]]
            assert len(overlap) == 0, (
                f"Leakage detected: {entity_label} overlap between {keys[i]} and {keys[j]}: {sorted(overlap)[:5]}"
            )
    union = set().union(*sets.values())
    assert union == expected_universe, (
        f"Partition union mismatch for {entity_label}: missing={len(expected_universe - union)}, extra={len(union - expected_universe)}"
    )


def generate_four_way_scaffold_split(
    drug_smiles_map: dict[str, str],
    response_df: pd.DataFrame | None = None,
    ratios: dict[str, float] | None = None,
    random_state: int = 42,
    cell_col: str = "SANGER_MODEL_ID",
    drug_col: str = "DRUG_NAME",
) -> dict[str, Any]:
    """
    Deterministic 4-way Bemis-Murcko scaffold split across compounds:
      - Strips salts via largest fragment before canonicalization.
      - Groups duplicate parent canonical SMILES and identical scaffolds together.
      - Assigns acyclic compounds to the stable 'ACYCLIC' group.
      - Rejects unaggregated response_df with duplicate (cell_col, drug_col) rows rather
        than silently discarding or inventing an LN_IC50 aggregation rule.
      - Uses deficit-based greedy bin-packing across all scaffold groups without forced
        1-to-1 top-4 assignment, ensuring non-empty partitions.
    """
    ratios = ratios or DEFAULT_RATIOS
    if not np.isclose(sum(ratios.values()), 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {sum(ratios.values())}")
    if not drug_smiles_map:
        raise ValueError("drug_smiles_map cannot be empty.")

    pair_counts: dict[str, int] = {}
    if response_df is not None:
        for req in (cell_col, drug_col):
            if req not in response_df.columns:
                raise ValueError(f"Expected column '{req}' in response_df.")
        n_dups = int(response_df.duplicated(subset=[cell_col, drug_col]).sum())
        if n_dups > 0:
            raise ValueError(
                f"Ambiguous replicate response records: found {n_dups} duplicate ({cell_col}, {drug_col}) rows. "
                "Pre-aggregate or resolve replicate LN_IC50 measurements explicitly before splitting."
            )
        pair_counts = response_df.groupby(drug_col).size().to_dict()

    eligible_rows = []
    excluded = []
    for drug_name in sorted(drug_smiles_map.keys()):
        info = extract_bemis_murcko_scaffold(drug_smiles_map[drug_name])
        if not info["valid"]:
            excluded.append({"drug_name": drug_name, "reason": info["reason"]})
            continue
        eligible_rows.append(
            {
                "drug_name": drug_name,
                "canonical_smiles": info["canonical_smiles"],
                "scaffold_smiles": info["scaffold_smiles"],
                "is_acyclic": info["is_acyclic"],
                "has_salt_or_fragment": info["has_salt_or_fragment"],
                "observed_pairs": int(pair_counts.get(drug_name, 0)),
            }
        )

    if len(eligible_rows) < 4:
        raise ValueError(f"Need at least 4 valid compounds for 4-way split, got {len(eligible_rows)}")

    df = pd.DataFrame(eligible_rows)

    scaf_grp = (
        df.groupby("scaffold_smiles", as_index=False)
        .agg(
            n_drugs=("drug_name", "count"),
            observed_pairs=("observed_pairs", "sum"),
            drugs=("drug_name", lambda s: sorted(s.tolist())),
        )
    )
    if len(scaf_grp) < 4:
        raise ValueError(f"Need at least 4 unique scaffold groups for 4-way split, got {len(scaf_grp)}")

    rng = np.random.default_rng(random_state)
    scaf_grp["rand_tie"] = rng.random(len(scaf_grp))
    scaf_grp = scaf_grp.sort_values(["n_drugs", "rand_tie"], ascending=[False, True]).reset_index(drop=True)

    total_drugs = len(df)
    part_order = list(ratios.keys())
    bins: dict[str, dict[str, Any]] = {
        k: {"scaffolds": [], "drugs": [], "observed_pairs": 0} for k in part_order
    }

    # Deficit-based greedy bin-packing; if remaining groups == remaining empty bins, fill empty bins first
    n_groups = len(scaf_grp)
    for idx, row in scaf_grp.iterrows():
        empty_bins = [k for k in part_order if len(bins[k]["drugs"]) == 0]
        remaining_groups = n_groups - idx
        if empty_bins and remaining_groups <= len(empty_bins):
            chosen = max(empty_bins, key=lambda k: ratios[k])
        else:
            chosen = max(
                part_order,
                key=lambda k: (
                    ratios[k] - (len(bins[k]["drugs"]) / total_drugs),
                    -len(bins[k]["drugs"]),
                ),
            )
        bins[chosen]["scaffolds"].append(row["scaffold_smiles"])
        bins[chosen]["drugs"].extend(row["drugs"])
        bins[chosen]["observed_pairs"] += int(row["observed_pairs"])

    for k in part_order:
        if len(bins[k]["drugs"]) == 0:
            raise ValueError(f"Partition '{k}' ended up empty after scaffold splitting.")

    drug_partitions = {k: sorted(v["drugs"]) for k, v in bins.items()}
    scaf_partitions = {k: sorted(v["scaffolds"]) for k, v in bins.items()}

    _assert_disjoint_partitions(drug_partitions, set(df["drug_name"]), entity_label="drug")
    _assert_disjoint_partitions(scaf_partitions, set(df["scaffold_smiles"]), entity_label="scaffold")

    can_partitions = {
        k: set(df[df["drug_name"].isin(v)]["canonical_smiles"].tolist())
        for k, v in drug_partitions.items()
    }
    for i in range(len(part_order)):
        for j in range(i + 1, len(part_order)):
            overlap = can_partitions[part_order[i]] & can_partitions[part_order[j]]
            assert len(overlap) == 0, (
                f"Duplicate parent canonical_smiles crossed {part_order[i]} and {part_order[j]}: {overlap}"
            )

    total_obs_pairs = int(df["observed_pairs"].sum())
    summary = {}
    for k in part_order:
        n_d = len(drug_partitions[k])
        n_s = len(scaf_partitions[k])
        n_p = bins[k]["observed_pairs"]
        summary[k] = {
            "n_scaffolds": n_s,
            "n_drugs": n_d,
            "drug_pct": round(n_d / total_drugs * 100.0, 2),
            "target_pct": round(ratios[k] * 100.0, 2),
            "observed_pairs": n_p,
            "pair_pct": round(n_p / total_obs_pairs * 100.0, 2) if total_obs_pairs > 0 else 0.0,
        }

    if response_df is not None:
        reconciled_pairs = sum(v["observed_pairs"] for v in summary.values())
        eligible_mask = response_df[drug_col].isin(set(df["drug_name"]))
        assert reconciled_pairs == int(eligible_mask.sum()), (
            f"Pair count mismatch: partitions sum to {reconciled_pairs}, source has {int(eligible_mask.sum())}"
        )

    return {
        "random_state": random_state,
        "ratios": ratios,
        "drug_partitions": drug_partitions,
        "scaffold_partitions": scaf_partitions,
        "summary": summary,
        "excluded_compounds": excluded,
        "total_eligible_drugs": total_drugs,
        "total_unique_scaffolds": len(scaf_grp),
        "total_observed_pairs": total_obs_pairs,
    }


def load_raw_rnaseq_kegg_csv(
    raw_csv_path: str = "data/raw/rnaseq_merged_rsem_tpm_20260323.csv",
    kegg_json_path: str = "data/processed/kegg_pathways.json",
) -> pd.DataFrame:
    """
    Streams the raw RNA-seq TPM CSV restricted to KEGG pathway genes WITHOUT
    performing global dropna(axis=1), preserving raw missingness so that NaN
    filtering can be executed strictly inside the training partition.
    """
    if not os.path.exists(raw_csv_path):
        raise FileNotFoundError(f"Raw RNA-seq CSV not found: {raw_csv_path}")
    if not os.path.exists(kegg_json_path):
        raise FileNotFoundError(f"KEGG pathways JSON not found: {kegg_json_path}")

    with open(kegg_json_path, "r", encoding="utf-8") as f:
        kegg_map = json.load(f)
    allowed_set = {g for genes in kegg_map.values() for g in genes}

    with open(raw_csv_path, "r", encoding="utf-8") as f:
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
            if not sym or sym in seen or sym not in allowed_set:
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
    if df["SANGER_MODEL_ID"].duplicated().any():
        n_dup = int(df["SANGER_MODEL_ID"].duplicated().sum())
        raise ValueError(f"Raw RNA-seq CSV contains {n_dup} duplicate SANGER_MODEL_ID rows.")
    return df


def preprocess_rna_train_only(
    expr_df: pd.DataFrame,
    train_sids: list[str] | set[str],
    val_sids: list[str] | set[str] | None = None,
    cal_sids: list[str] | set[str] | None = None,
    test_sids: list[str] | set[str] | None = None,
    candidate_genes: list[str] | None = None,
    num_genes: int = 800,
    id_col: str = "SANGER_MODEL_ID",
    expected_response_sids: set[str] | list[str] | None = None,
) -> dict[str, Any]:
    """
    Strictly leakage-free RNA-seq preprocessing:
      1. Rejects duplicate sample IDs and verifies train_sids disjointness & alignment.
      2. Drops gene columns containing NaNs using ONLY train_sids rows.
      3. Selects top `num_genes` by sample variance (ddof=1) using ONLY train_sids.
      4. Fits StandardScaler using ONLY train_sids.
      5. Checks that selected genes have no NaNs in val/cal/test (fails clearly rather
         than propagating NaNs or inventing an unapproved imputation rule).
    """
    if id_col not in expr_df.columns:
        raise ValueError(f"Missing required ID column '{id_col}' in expr_df.")

    df = expr_df.copy()
    df[id_col] = df[id_col].astype(str)
    if df[id_col].duplicated().any():
        n_dup = int(df[id_col].duplicated().sum())
        raise ValueError(f"Duplicate sample identifiers detected in '{id_col}': {n_dup} duplicate rows.")

    train_set = {str(s) for s in train_sids}
    if not train_set:
        raise ValueError("train_sids cannot be empty.")

    if expected_response_sids is not None:
        resp_set = {str(s) for s in expected_response_sids}
        missing_in_resp = train_set - resp_set
        if missing_in_resp:
            raise ValueError(
                f"Sample ID alignment error: {len(missing_in_resp)} train_sids absent from response dataset."
            )

    for split_name, other_sids in [("val", val_sids), ("cal", cal_sids), ("test", test_sids)]:
        if other_sids is not None:
            overlap = train_set & {str(s) for s in other_sids}
            assert len(overlap) == 0, f"Cell-line leakage: train overlaps with {split_name}: {overlap}"

    if candidate_genes is None:
        candidate_genes = [c for c in df.columns if c not in (id_col, "CELL_LINE_NAME")]
    else:
        missing_cols = [c for c in candidate_genes if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing requested candidate_genes in expr_df: {missing_cols[:5]}")

    train_mask = df[id_col].isin(train_set).values
    if not train_mask.any():
        raise ValueError("No rows in expr_df matched train_sids.")

    train_df = df.loc[train_mask, candidate_genes]

    # Step 2: NaN filtering on training data ONLY
    non_nan_mask = ~train_df.isna().any(axis=0)
    dropped_nan_genes = [g for g, keep in zip(candidate_genes, non_nan_mask) if not keep]
    valid_train_genes = [g for g, keep in zip(candidate_genes, non_nan_mask) if keep]
    if not valid_train_genes:
        raise ValueError("All candidate genes contain NaNs in train_sids.")

    # Step 3: Variance selection on training data ONLY
    k = min(num_genes, len(valid_train_genes))
    variances = train_df[valid_train_genes].var(ddof=1).sort_values(ascending=False)
    selected_genes = variances.head(k).index.tolist()

    # Step 4: Fit StandardScaler on training data ONLY
    scaler = StandardScaler()
    X_train = train_df[selected_genes].values.astype(np.float32)
    scaler.fit(X_train)

    # Step 5: Verify no silent NaN propagation in non-train partitions
    X_all = df[selected_genes].values.astype(np.float32)
    if np.isnan(X_all).any():
        nan_mask = np.isnan(X_all)
        bad_sids = df.loc[nan_mask.any(axis=1), id_col].tolist()
        bad_genes = [selected_genes[j] for j in np.where(nan_mask.any(axis=0))[0]]
        raise ValueError(
            f"Non-training NaNs detected in selected genes {bad_genes[:5]} for sample IDs {bad_sids[:5]}. "
            "No imputation method is specified in V3 design; failing explicitly instead of propagating NaNs."
        )

    scaled_all = scaler.transform(X_all).astype(np.float32)
    sid_to_expr = {sid: scaled_all[i] for i, sid in enumerate(df[id_col].values)}

    return {
        "selected_genes": selected_genes,
        "dropped_nan_genes_train": dropped_nan_genes,
        "sid_to_expr": sid_to_expr,
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
    }


def create_v3_run_dir(output_root: str = "experiments/v3/runs", run_id: str | None = None) -> str:
    """Creates a unique, non-overwriting run directory for V3 artifacts."""
    if run_id is None:
        run_id = f"v3_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = os.path.join(output_root, run_id)
    os.makedirs(run_dir, exist_ok=False)
    return run_dir


def save_v3_split_and_preprocessing_artifacts(
    run_dir: str,
    scaffold_split_result: dict[str, Any],
    rna_result: dict[str, Any] | None = None,
) -> None:
    """Persists split assignments, summary, selected genes, and scaler parameters."""
    with open(os.path.join(run_dir, "scaffold_split.json"), "w", encoding="utf-8") as f:
        json.dump(scaffold_split_result, f, indent=2)

    if rna_result is not None:
        feat_dir = os.path.join(run_dir, "features")
        os.makedirs(feat_dir, exist_ok=True)
        with open(os.path.join(feat_dir, "gene_cols.json"), "w", encoding="utf-8") as f:
            json.dump(rna_result["selected_genes"], f, indent=2)
        with open(os.path.join(feat_dir, "dropped_nan_genes_train.json"), "w", encoding="utf-8") as f:
            json.dump(rna_result["dropped_nan_genes_train"], f, indent=2)
        np.savez(
            os.path.join(feat_dir, "rna_scaler_params.npz"),
            expr_mean=rna_result["scaler_mean"],
            expr_scale=rna_result["scaler_scale"],
        )
