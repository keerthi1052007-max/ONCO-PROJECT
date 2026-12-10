import datetime
import hashlib
import json
import os
import shutil
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from src.models.biological_nn import BiologicallyInformedNN


V2_MODEL_CONFIG = {
    "model_id": "v2_D_rna_mut_cnv_drug_binn_ensemble",
    "modality": "D_rna_mut_cnv_drug",
    "seeds": [42, 43, 44],
    "gene_dim": 800,
    "mut_dim": 305,
    "cnv_dim": 201,
    "omics_dim": 506,
    "drug_dim": 512,
    "total_input_dim": 1818,
    "num_pathways": 24,
    "hidden_dim": 256,
    "num_heads": 4,
    "dropout": 0.2,
    "morgan_radius": 2,
}

RESEARCH_DISCLAIMER = (
    "PRECLINICAL RESEARCH ONLY: OncoPredict V2 LN_IC50 predictions are generated for "
    "preclinical cancer cell-line research and educational evaluation on GDSC2 compounds. "
    "They are NOT validated for clinical decision-making or patient treatment."
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_v2_morgan_fingerprint(smiles: str, radius: int = 2, n_bits: int = 512) -> np.ndarray:
    """Generates exact 512-bit radius-2 RDKit Morgan fingerprint as float32."""
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("Empty or invalid SMILES string.")
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: '{smiles}'")
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.asarray(fp, dtype=np.float32)
    if arr.shape != (n_bits,) or np.isnan(arr).any():
        raise ValueError(f"Invalid fingerprint shape {arr.shape} or NaN values.")
    return arr


def build_v2_inference_bundle(
    v2_run_dir: str = "experiments/v2/runs/v2_20261206_215714",
    bundle_dir: str = "artifacts/v2_inference_bundle",
    rnaseq_cache: str = "data/processed/rnaseq_kegg_tpm.parquet",
    mutations_csv: str = "data/raw/mutations_summary_20260724.csv",
    cnv_csv: str = "data/raw/cnv_summary_20260804.csv",
    drug_metadata_path: str = "models/drug_metadata.json",
    kegg_pathways_path: str = "data/processed/kegg_pathways.json",
) -> dict[str, Any]:
    """
    Constructs a compact, self-contained, SHA-256-verified V2 deployment bundle
    without modifying original datasets or V1/V2 experiment artifacts.
    """
    from experiments.v2.preprocess_v2 import CNV_CATEGORY_TO_LOG2, LOF_EFFECTS, MISSENSE_EFFECTS

    os.makedirs(bundle_dir, exist_ok=True)
    ckpt_dir = os.path.join(bundle_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    feat_src = os.path.join(v2_run_dir, "features")
    for fname in ["gene_cols.json", "mut_cols.json", "cnv_cols.json", "pathway_mask.pt", "scaler_params.npz"]:
        shutil.copy2(os.path.join(feat_src, fname), os.path.join(bundle_dir, fname))

    shutil.copy2(os.path.join(v2_run_dir, "splits.json"), os.path.join(bundle_dir, "splits.json"))
    shutil.copy2(drug_metadata_path, os.path.join(bundle_dir, "drug_metadata.json"))
    shutil.copy2(kegg_pathways_path, os.path.join(bundle_dir, "kegg_pathways.json"))

    for seed in V2_MODEL_CONFIG["seeds"]:
        src_ckpt = os.path.join(v2_run_dir, "D_rna_mut_cnv_drug", f"seed_{seed}", "binn.pt")
        shutil.copy2(src_ckpt, os.path.join(ckpt_dir, f"binn_seed_{seed}.pt"))

    with open(os.path.join(bundle_dir, "gene_cols.json"), "r", encoding="utf-8") as f:
        gene_cols = json.load(f)
    with open(os.path.join(bundle_dir, "mut_cols.json"), "r", encoding="utf-8") as f:
        mut_cols = json.load(f)
    with open(os.path.join(bundle_dir, "cnv_cols.json"), "r", encoding="utf-8") as f:
        cnv_cols = json.load(f)
    with open(os.path.join(bundle_dir, "splits.json"), "r", encoding="utf-8") as f:
        splits = json.load(f)

    all_sids = splits["train_sids"] + splits["val_sids"] + splits["test_sids"]
    sid_set = set(all_sids)

    # 1. Pre-aligned unscaled RNA expression for the 944 matched cell lines
    rna_df = pd.read_parquet(rnaseq_cache)
    rna_sub = rna_df[rna_df["SANGER_MODEL_ID"].isin(sid_set)].drop_duplicates("SANGER_MODEL_ID").copy()
    rna_sub = rna_sub.set_index("SANGER_MODEL_ID").loc[all_sids].reset_index()

    # 2. Pre-aligned unscaled Mutation raw features (counts before log1p/scaler, VAFs in [0, 1])
    selected_mut_genes = [c[len("MUT_LOF_"):] for c in mut_cols if c.startswith("MUT_LOF_")]
    raw_mut = pd.read_csv(mutations_csv, low_memory=False).dropna(subset=["model_id", "gene_symbol"]).copy()
    raw_mut["model_id"] = raw_mut["model_id"].astype(str).str.strip()
    raw_mut["gene_symbol"] = raw_mut["gene_symbol"].astype(str).str.strip()
    raw_mut["vaf"] = pd.to_numeric(raw_mut["vaf"], errors="coerce").fillna(0.5).clip(0.0, 1.0)
    raw_mut["is_lof"] = raw_mut["effect"].isin(LOF_EFFECTS).astype(np.float32)
    raw_mut["is_missense"] = raw_mut["effect"].isin(MISSENSE_EFFECTS).astype(np.float32)
    raw_mut["lof_vaf"] = raw_mut["vaf"] * raw_mut["is_lof"]
    raw_mut["missense_vaf"] = raw_mut["vaf"] * raw_mut["is_missense"]

    present_mut_sids = set(raw_mut["model_id"].unique())
    summary_m = raw_mut.groupby("model_id", as_index=False).agg(
        MUT_TOTAL_COUNT=("gene_symbol", "count"),
        MUT_LOF_COUNT=("is_lof", "sum"),
        MUT_MISSENSE_COUNT=("is_missense", "sum"),
        MUT_MEAN_VAF=("vaf", "mean"),
    )
    sub_m = raw_mut[raw_mut["gene_symbol"].isin(selected_mut_genes)]
    agg_m = sub_m.groupby(["model_id", "gene_symbol"], as_index=False).agg(
        lof_vaf=("lof_vaf", "max"),
        missense_vaf=("missense_vaf", "max"),
    )
    mut_base = pd.DataFrame({"model_id": all_sids})
    mut_base["HAS_MUTATION_PROFILE"] = mut_base["model_id"].isin(present_mut_sids).astype(np.float32)
    mut_base = mut_base.merge(summary_m, on="model_id", how="left")
    lof_piv = agg_m.pivot(index="model_id", columns="gene_symbol", values="lof_vaf")
    lof_piv.columns = [f"MUT_LOF_{c}" for c in lof_piv.columns]
    mis_piv = agg_m.pivot(index="model_id", columns="gene_symbol", values="missense_vaf")
    mis_piv.columns = [f"MUT_MIS_{c}" for c in mis_piv.columns]
    mut_base = mut_base.merge(lof_piv, on="model_id", how="left").merge(mis_piv, on="model_id", how="left")
    for col in mut_cols:
        if col not in mut_base.columns:
            mut_base[col] = 0.0
    mut_base = mut_base.fillna(0.0)

    # 3. Pre-aligned unscaled CNV log2 scores (prior to train StandardScaler)
    selected_cnv_genes = [c[len("CNV_"):] for c in cnv_cols if c.startswith("CNV_")]
    raw_cnv = pd.read_csv(cnv_csv, low_memory=False).dropna(subset=["model_id", "symbol"]).copy()
    raw_cnv["model_id"] = raw_cnv["model_id"].astype(str).str.strip()
    raw_cnv["symbol"] = raw_cnv["symbol"].astype(str).str.strip()
    raw_cnv["has_cn"] = raw_cnv["total_copy_number"].notna().astype(int)
    raw_cnv["dt_prio"] = (raw_cnv.get("data_type", pd.Series("", index=raw_cnv.index)) == "WGS").astype(int)
    raw_cnv["src_prio"] = (raw_cnv.get("source", pd.Series("", index=raw_cnv.index)) == "Sanger").astype(int)
    raw_cnv = raw_cnv.sort_values(["has_cn", "dt_prio", "src_prio"], ascending=[False, False, False])
    raw_cnv = raw_cnv.drop_duplicates(subset=["model_id", "symbol"], keep="first")

    cn_vals = pd.to_numeric(raw_cnv["total_copy_number"], errors="coerce")
    log2_cn = np.log2(np.clip(cn_vals, 0.05, 64.0) / 2.0)
    fallback_cn = raw_cnv["cn_category"].map(CNV_CATEGORY_TO_LOG2).fillna(0.0)
    raw_cnv["cnv_score"] = np.where(cn_vals.notna(), log2_cn, fallback_cn).astype(np.float32)

    present_cnv_sids = set(raw_cnv["model_id"].unique())
    piv_c = raw_cnv[raw_cnv["symbol"].isin(selected_cnv_genes)].pivot(index="model_id", columns="symbol", values="cnv_score")
    piv_c.columns = [f"CNV_{c}" for c in piv_c.columns]
    cnv_base = pd.DataFrame({"model_id": all_sids})
    cnv_base["HAS_CNV_PROFILE"] = cnv_base["model_id"].isin(present_cnv_sids).astype(np.float32)
    cnv_base = cnv_base.merge(piv_c, on="model_id", how="left")
    for col in cnv_cols:
        if col not in cnv_base.columns:
            cnv_base[col] = 0.0
    cnv_base = cnv_base.fillna(0.0)

    # Combine into a compact single pre-aligned raw-value parquet
    combined = pd.concat(
        [
            rna_sub[["SANGER_MODEL_ID", "CELL_LINE_NAME"] + gene_cols].reset_index(drop=True),
            mut_base[mut_cols].astype(np.float32).reset_index(drop=True),
            cnv_base[cnv_cols].astype(np.float32).reset_index(drop=True),
        ],
        axis=1,
    )
    assert combined.shape == (len(all_sids), 2 + 800 + 305 + 201), f"Unexpected bundle table shape: {combined.shape}"
    assert not combined.isna().any().any(), "Bundle cell_features_raw contains NaNs!"
    combined.to_parquet(os.path.join(bundle_dir, "cell_features_raw.parquet"), index=False)

    # Save model config
    with open(os.path.join(bundle_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(V2_MODEL_CONFIG, f, indent=2)

    # Build SHA-256 manifest
    manifest_files = []
    total_bytes = 0
    for root, _, files in os.walk(bundle_dir):
        for fn in sorted(files):
            if fn == "bundle_manifest.json":
                continue
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, bundle_dir).replace("\\", "/")
            sz = os.path.getsize(p)
            total_bytes += sz
            manifest_files.append({"relative_path": rel, "size_bytes": sz, "sha256": sha256_file(p)})

    manifest = {
        "created_at": datetime.datetime.now().isoformat(),
        "source_v2_run": v2_run_dir,
        "model_config": V2_MODEL_CONFIG,
        "file_count": len(manifest_files),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "files": manifest_files,
    }
    with open(os.path.join(bundle_dir, "bundle_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


class V2InferenceEngine:
    """
    Production inference engine for the frozen 3-seed OncoPredict V2
    D_rna_mut_cnv_drug Cross-Attention BINN ensemble.
    """

    def __init__(self, bundle_dir: str = "artifacts/v2_inference_bundle", verify_hashes: bool = True):
        self.bundle_dir = bundle_dir
        self.models: list[BiologicallyInformedNN] = []
        self.load_time_sec: float = 0.0
        self.verified_sha256: bool = False
        self._load(verify_hashes=verify_hashes)

    def _load(self, verify_hashes: bool = True) -> None:
        t0 = time.time()
        manifest_path = os.path.join(self.bundle_dir, "bundle_manifest.json")
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Missing bundle manifest: {manifest_path}")

        with open(manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        if verify_hashes:
            for entry in self.manifest["files"]:
                p = os.path.join(self.bundle_dir, entry["relative_path"])
                if not os.path.exists(p):
                    raise FileNotFoundError(f"Missing bundle file: {p}")
                if sha256_file(p) != entry["sha256"]:
                    raise ValueError(f"SHA-256 mismatch for bundle file: {entry['relative_path']}")
            self.verified_sha256 = True

        with open(os.path.join(self.bundle_dir, "model_config.json"), "r", encoding="utf-8") as f:
            self.config = json.load(f)
        with open(os.path.join(self.bundle_dir, "gene_cols.json"), "r", encoding="utf-8") as f:
            self.gene_cols = json.load(f)
        with open(os.path.join(self.bundle_dir, "mut_cols.json"), "r", encoding="utf-8") as f:
            self.mut_cols = json.load(f)
        with open(os.path.join(self.bundle_dir, "cnv_cols.json"), "r", encoding="utf-8") as f:
            self.cnv_cols = json.load(f)
        with open(os.path.join(self.bundle_dir, "splits.json"), "r", encoding="utf-8") as f:
            self.splits = json.load(f)
        with open(os.path.join(self.bundle_dir, "drug_metadata.json"), "r", encoding="utf-8") as f:
            self.drug_metadata = json.load(f)
        with open(os.path.join(self.bundle_dir, "kegg_pathways.json"), "r", encoding="utf-8") as f:
            self.kegg_pathways = json.load(f)

        assert len(self.gene_cols) == self.config["gene_dim"] == 800
        assert len(self.mut_cols) == self.config["mut_dim"] == 305
        assert len(self.cnv_cols) == self.config["cnv_dim"] == 201
        assert self.mut_cols[0] == "HAS_MUTATION_PROFILE"
        assert self.mut_cols[1:4] == ["MUT_TOTAL_COUNT", "MUT_LOF_COUNT", "MUT_MISSENSE_COUNT"]
        assert self.mut_cols[4] == "MUT_MEAN_VAF"
        assert self.cnv_cols[0] == "HAS_CNV_PROFILE"

        self.pathway_mask = torch.load(os.path.join(self.bundle_dir, "pathway_mask.pt"), weights_only=False)
        assert tuple(self.pathway_mask.shape) == (self.config["num_pathways"], self.config["gene_dim"])

        scalers = np.load(os.path.join(self.bundle_dir, "scaler_params.npz"))
        self.expr_mean = scalers["expr_mean"].astype(np.float32)
        self.expr_scale = np.where(scalers["expr_scale"] == 0, 1.0, scalers["expr_scale"]).astype(np.float32)
        self.mut_count_mean = scalers["mut_count_mean"].astype(np.float32)
        self.mut_count_scale = np.where(scalers["mut_count_scale"] == 0, 1.0, scalers["mut_count_scale"]).astype(np.float32)
        self.cnv_mean = scalers["cnv_mean"].astype(np.float32)
        self.cnv_scale = np.where(scalers["cnv_scale"] == 0, 1.0, scalers["cnv_scale"]).astype(np.float32)

        self.cell_df = pd.read_parquet(os.path.join(self.bundle_dir, "cell_features_raw.parquet"))
        self.sid_to_row = {str(s).upper(): i for i, s in enumerate(self.cell_df["SANGER_MODEL_ID"].values)}
        self.name_to_row = {str(n).strip().lower(): i for i, n in enumerate(self.cell_df["CELL_LINE_NAME"].values)}
        self.drug_lower_lookup = {k.strip().lower(): k for k in self.drug_metadata.keys()}

        self.cell_split_map = {}
        for split_name, key in [("TRAIN", "train_sids"), ("VALIDATION", "val_sids"), ("TEST", "test_sids")]:
            for s in self.splits[key]:
                self.cell_split_map[str(s)] = split_name

        # Load the 3 BINN checkpoints strictly in eval mode
        self.models = []
        for seed in self.config["seeds"]:
            ckpt_path = os.path.join(self.bundle_dir, "checkpoints", f"binn_seed_{seed}.pt")
            model = BiologicallyInformedNN(
                gene_dim=self.config["gene_dim"],
                num_pathways=self.config["num_pathways"],
                drug_dim=self.config["drug_dim"],
                mask=self.pathway_mask,
                hidden_dim=self.config["hidden_dim"],
                num_heads=self.config["num_heads"],
                dropout=self.config["dropout"],
                omics_dim=self.config["omics_dim"],
            )
            state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict, strict=True)
            model.eval()
            self.models.append(model)

        self.load_time_sec = round(time.time() - t0, 4)

    def resolve_cell_line(self, cell_query: str) -> tuple[int, str, str]:
        if not isinstance(cell_query, str) or not cell_query.strip():
            raise KeyError("Cell line identifier cannot be empty.")
        q = cell_query.strip()
        if q.upper() in self.sid_to_row:
            idx = self.sid_to_row[q.upper()]
        elif q.lower() in self.name_to_row:
            idx = self.name_to_row[q.lower()]
        else:
            raise KeyError(f"Unsupported or unknown cell line: '{cell_query}'")
        row = self.cell_df.iloc[idx]
        return idx, str(row["SANGER_MODEL_ID"]), str(row["CELL_LINE_NAME"])

    def resolve_known_drug(self, drug_query: str) -> tuple[str, dict[str, Any]]:
        if not isinstance(drug_query, str) or not drug_query.strip():
            raise KeyError("Drug name cannot be empty.")
        q = drug_query.strip()
        if q in self.drug_metadata:
            return q, self.drug_metadata[q]
        canonical = self.drug_lower_lookup.get(q.lower())
        if canonical and canonical in self.drug_metadata:
            return canonical, self.drug_metadata[canonical]
        raise KeyError(
            f"Unsupported external/unknown compound '{drug_query}'. "
            "OncoPredict V2 production inference supports only the validated 234-drug GDSC2 catalogue."
        )

    def preprocess_features(self, cell_row_idx: int, smiles: str) -> tuple[np.ndarray, dict[str, Any]]:
        row = self.cell_df.iloc[cell_row_idx]

        # 1. RNA (800): StandardScaler
        raw_rna = row[self.gene_cols].values.astype(np.float32)
        rna_z = ((raw_rna - self.expr_mean) / self.expr_scale).astype(np.float32)

        # 2. Mutation (305): flag [0/1], log1p+StandardScaler on 3 counts ONLY, VAFs unscaled [0, 1]
        raw_mut = row[self.mut_cols].values.astype(np.float32).copy()
        has_mut = bool(raw_mut[0] > 0.5)
        raw_counts = np.log1p(raw_mut[1:4])
        raw_mut[1:4] = ((raw_counts - self.mut_count_mean) / self.mut_count_scale).astype(np.float32)
        # raw_mut[4:] (MUT_MEAN_VAF + 150 LoF + 150 Missense) remain unscaled in [0, 1]

        # 3. CNV (201): flag [0/1], StandardScaler on 200 log2 scores
        raw_cnv = row[self.cnv_cols].values.astype(np.float32).copy()
        has_cnv = bool(raw_cnv[0] > 0.5)
        raw_cnv[1:] = ((raw_cnv[1:] - self.cnv_mean) / self.cnv_scale).astype(np.float32)

        # 4. Drug (512): Morgan FP radius=2, 512 bits
        drug_fp = generate_v2_morgan_fingerprint(
            smiles, radius=self.config["morgan_radius"], n_bits=self.config["drug_dim"]
        )

        x = np.concatenate([rna_z, raw_mut, raw_cnv, drug_fp]).astype(np.float32)
        assert x.shape == (1818,), f"Expected 1818 features, got {x.shape}"
        assert x.dtype == np.float32, f"Expected float32, got {x.dtype}"
        if np.isnan(x).any() or np.isinf(x).any():
            raise ValueError("NaN or Inf detected in preprocessed V2 feature vector.")

        avail = {
            "has_rna_profile": True,
            "has_mutation_profile": has_mut,
            "has_cnv_profile": has_cnv,
        }
        return x, avail

    def predict(self, cell_line: str, drug: str) -> dict[str, Any]:
        t0 = time.time()
        row_idx, sanger_id, cell_name = self.resolve_cell_line(cell_line)
        canonical_drug, drug_meta = self.resolve_known_drug(drug)
        smiles = drug_meta["smiles"]

        x_vec, avail = self.preprocess_features(row_idx, smiles)
        x_tensor = torch.from_numpy(x_vec).unsqueeze(0)

        seed_preds = []
        attn_list = []
        with torch.no_grad():
            for model in self.models:
                out, attn = model.forward_with_attention(x_tensor)
                seed_preds.append(float(out.item()))
                attn_list.append(attn.squeeze(0).cpu().numpy())

        mean_ic50 = float(np.mean(seed_preds))
        std_ic50 = float(np.std(seed_preds, ddof=0))
        mean_attn = np.mean(np.stack(attn_list, axis=0), axis=0)
        pathway_names = list(self.kegg_pathways.keys())
        top_pathways = sorted(
            [
                {"name": name, "attention": round(float(score), 4)}
                for name, score in zip(pathway_names, mean_attn)
            ],
            key=lambda x: x["attention"],
            reverse=True,
        )
        latency_ms = round((time.time() - t0) * 1000.0, 2)

        return {
            "predicted_ic50": round(mean_ic50, 4),
            "ensemble_std": round(std_ic50, 4),
            "seed_predictions": {str(s): round(p, 4) for s, p in zip(self.config["seeds"], seed_preds)},
            "top_pathways": top_pathways,
            "cell_line": cell_name,
            "sanger_model_id": sanger_id,
            "cell_split": self.cell_split_map.get(sanger_id, "EXTERNAL"),
            "drug": canonical_drug.strip(),
            "smiles": smiles,
            "putative_target": drug_meta.get("putative_target") or "Unclassified",
            "drug_pathway": drug_meta.get("pathway_name") or "Unclassified",
            "profile_availability": avail,
            "model_info": {
                "model_id": self.config["model_id"],
                "modality": self.config["modality"],
                "ensemble_seeds": self.config["seeds"],
                "input_dim": self.config["total_input_dim"],
                "inference_latency_ms": latency_ms,
            },
            "research_note": (
                "Raw predicted LN_IC50 from the V2 3-seed full multi-omics BINN ensemble. "
                "This value is a preclinical research estimate and is not calibrated for clinical use."
            ),
            "disclaimer": RESEARCH_DISCLAIMER,
        }
