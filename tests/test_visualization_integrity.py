import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.api.v2_main import app

BENCHMARKS_TS = os.path.join(ROOT_DIR, "frontend", "src", "data", "benchmarks.ts")
COMPARISON_CSV = os.path.join(ROOT_DIR, "research", "v2_final_audit", "comparison_metrics.csv")
V1_METRICS_JSON = os.path.join(ROOT_DIR, "models", "model_metrics.json")
V2_BUNDLE_DIR = os.path.join(ROOT_DIR, "artifacts", "v2_inference_bundle")


def _parse_ts_objects(ts_text: str, export_name: str) -> list[dict]:
    m = re.search(rf"export const {export_name}[^=]*=\s*\[(.*?)\];", ts_text, re.DOTALL)
    assert m, f"Could not find {export_name} in benchmarks.ts"
    body = m.group(1)
    objs = []
    for raw_obj in re.findall(r"\{([^}]+)\}", body):
        d = {}
        for kv in re.finditer(r"(\w+):\s*('([^']*)'|null|-?\d+(?:\.\d+)?)", raw_obj):
            k = kv.group(1)
            if kv.group(3) is not None:
                d[k] = kv.group(3)
            elif kv.group(2) == "null":
                d[k] = None
            else:
                d[k] = float(kv.group(2))
        objs.append(d)
    return objs


def test_v2_benchmark_chart_matches_comparison_metrics_csv():
    ts_text = open(BENCHMARKS_TS, "r", encoding="utf-8").read()
    ts_rows = _parse_ts_objects(ts_text, "V2_BENCHMARK_METRICS")
    csv_df = pd.read_csv(COMPARISON_CSV)

    assert len(ts_rows) == len(csv_df) == 12
    field_map = {
        "maeMean": "MAE_mean",
        "maeStd": "MAE_std",
        "rmseMean": "RMSE_mean",
        "rmseStd": "RMSE_std",
        "r2Mean": "R2_mean",
        "r2Std": "R2_std",
        "pearsonMean": "Pearson_mean",
        "pearsonStd": "Pearson_std",
        "spearmanMean": "Spearman_mean",
        "spearmanStd": "Spearman_std",
        "perDrugPearsonMean": "PerDrug_Pearson_mean",
        "perDrugPearsonStd": "PerDrug_Pearson_std",
        "perDrugSpearmanMean": "PerDrug_Spearman_mean",
        "perDrugSpearmanStd": "PerDrug_Spearman_std",
    }
    for ts_row, (_, csv_row) in zip(ts_rows, csv_df.iterrows()):
        assert ts_row["modality"] == csv_row["modality"]
        assert ts_row["model"] == csv_row["model"]
        for ts_k, csv_k in field_map.items():
            assert ts_row[ts_k] == pytest.approx(float(csv_row[csv_k]), abs=1e-6)


def test_v1_historical_table_matches_model_metrics_json():
    ts_text = open(BENCHMARKS_TS, "r", encoding="utf-8").read()
    v1_rows = _parse_ts_objects(ts_text, "V1_BASELINE_METRICS")
    v1_json = json.load(open(V1_METRICS_JSON, "r", encoding="utf-8"))

    key_map = {
        "Ridge Regression": "Ridge Regression",
        "XGBoost": "XGBoost",
        "Standard MLP": "Standard MLP",
        "Cross-Attn BINN (Single)": "Cross-Attn BINN (Single)",
        "Cross-Attn BINN (V1 Ensemble)": "Cross-Attn BINN (Ensemble)",
    }
    assert len(v1_rows) == len(key_map)
    for row in v1_rows:
        src = v1_json["metrics"][key_map[row["model"]]]
        assert row["mae"] == pytest.approx(src["MAE"], abs=1e-6)
        assert row["rmse"] == pytest.approx(src["RMSE"], abs=1e-6)
        assert row["r2"] == pytest.approx(src["R2"], abs=1e-6)
        assert row["pearson"] == pytest.approx(src["Pearson"], abs=1e-6)
        assert row["spearman"] == pytest.approx(src["Spearman"], abs=1e-6)
        if row["perDrugPearson"] is not None:
            assert row["perDrugPearson"] == pytest.approx(v1_json["per_drug_metrics"]["mean_per_drug_pearson"], abs=1e-6)


def test_architecture_diagram_matches_v2_model_config():
    cfg = json.load(open(os.path.join(V2_BUNDLE_DIR, "model_config.json"), "r", encoding="utf-8"))
    assert cfg["gene_dim"] == 800
    assert cfg["mut_dim"] == 305
    assert cfg["cnv_dim"] == 201
    assert cfg["omics_dim"] == 506
    assert cfg["drug_dim"] == 512
    assert cfg["total_input_dim"] == 1818
    assert cfg["num_pathways"] == 24


def test_live_v2_api_visualizations_traceability():
    kegg = json.load(open(os.path.join(V2_BUNDLE_DIR, "kegg_pathways.json"), "r", encoding="utf-8"))
    cell_df = pd.read_parquet(os.path.join(V2_BUNDLE_DIR, "cell_features_raw.parquet"))

    with TestClient(app) as client:
        pred = client.post("/predict", json={"cell_line": "A549", "drug": "Erlotinib"})
        assert pred.status_code == 200
        j = pred.json()

        # Ensemble bar/dot chart matches exact arithmetic mean and population SD of 3 seeds
        seeds = list(j["seed_predictions"].values())
        assert len(seeds) == 3
        assert j["predicted_ic50"] == pytest.approx(float(np.mean(seeds)), abs=1e-3)
        assert j["ensemble_std"] == pytest.approx(float(np.std(seeds, ddof=0)), abs=1e-3)

        # Pathway attention matches 24 KEGG pathways, sorted descending, non-negative, sum ~ 1
        pws = j["top_pathways"]
        assert len(pws) == 24
        assert {p["name"] for p in pws} == set(kegg.keys())
        attns = [p["attention"] for p in pws]
        assert attns == sorted(attns, reverse=True)
        assert all(a >= 0.0 for a in attns)
        assert sum(attns) == pytest.approx(1.0, abs=0.02)

        # Profile availability matches cell_features_raw.parquet exactly
        row = cell_df[cell_df["SANGER_MODEL_ID"] == j["sanger_model_id"]].iloc[0]
        assert j["profile_availability"]["has_mutation_profile"] == bool(row["HAS_MUTATION_PROFILE"] > 0.5)
        assert j["profile_availability"]["has_cnv_profile"] == bool(row["HAS_CNV_PROFILE"] > 0.5)

        # Molecule SVG rendered via RDKit
        mol_resp = client.get("/molecule/Erlotinib")
        assert mol_resp.status_code == 200
        assert "image/svg+xml" in mol_resp.headers["content-type"]
        assert "<svg" in mol_resp.text


def test_sources_page_provenance_counts_and_metrics():
    import torch

    sources_ts = open(os.path.join(ROOT_DIR, "frontend", "src", "data", "sourcesData.ts"), "r", encoding="utf-8").read()
    sources_tsx = open(os.path.join(ROOT_DIR, "frontend", "src", "components", "pages", "SourcesPage.tsx"), "r", encoding="utf-8").read()
    navbar_tsx = open(os.path.join(ROOT_DIR, "frontend", "src", "components", "Navbar.tsx"), "r", encoding="utf-8").read()
    app_tsx = open(os.path.join(ROOT_DIR, "frontend", "src", "App.tsx"), "r", encoding="utf-8").read()

    # Navigation wiring
    assert "id: 'sources', label: 'Sources & Data'" in navbar_tsx
    assert "activePage === 'sources'" in app_tsx

    # Verified official source URLs
    for url in (
        "https://www.cancerrxgene.org/",
        "https://cellmodelpassports.sanger.ac.uk/",
        "https://www.genome.jp/kegg/",
        "https://pubchem.ncbi.nlm.nih.gov/",
        "https://www.rdkit.org/",
    ):
        assert url in sources_ts

    # Bundle counts match saved V2 bundle
    cfg = json.load(open(os.path.join(V2_BUNDLE_DIR, "model_config.json"), "r", encoding="utf-8"))
    drugs = json.load(open(os.path.join(V2_BUNDLE_DIR, "drug_metadata.json"), "r", encoding="utf-8"))
    cell_df = pd.read_parquet(os.path.join(V2_BUNDLE_DIR, "cell_features_raw.parquet"))
    mask = torch.load(os.path.join(V2_BUNDLE_DIR, "pathway_mask.pt"), map_location="cpu", weights_only=True)

    assert f"matchedCellLines: {len(cell_df)}" in sources_ts
    assert f"supportedDrugs: {len(drugs)}" in sources_ts
    assert f"totalInputFeatures: {cfg['total_input_dim']}" in sources_ts
    assert f"keggPathways: {cfg['num_pathways']}" in sources_ts
    assert f"keggPathwayEdgesV2: {int(mask.sum().item())}" in sources_ts

    # Feature breakdown sums to 1818
    counts = [int(x) for x in re.findall(r"count:\s*(\d+)", sources_ts)]
    assert counts == [800, 305, 201, 512]
    assert sum(counts) == cfg["total_input_dim"] == 1818

    # V2 D-BINN metrics match run_summary.json
    run_summary = json.load(
        open(
            os.path.join(ROOT_DIR, "experiments", "v2", "runs", "v2_20261206_215714", "run_summary.json"),
            "r",
            encoding="utf-8",
        )
    )
    dbinn = run_summary["D_rna_mut_cnv_drug"]["BINN"]
    assert f"r2: {dbinn['R2']['mean']}" in sources_ts
    assert f"mae: {dbinn['MAE']['mean']}" in sources_ts
    assert f"rmse: {dbinn['RMSE']['mean']}" in sources_ts
    assert f"globalPearson: {dbinn['Pearson']['mean']}" in sources_ts
    assert f"meanPerDrugPearson: {dbinn['mean_per_drug_pearson']['mean']}" in sources_ts

    # Required plain-language & disclaimer safeguards
    normalized_tsx = re.sub(r"\s+", " ", sources_tsx)
    assert "natural logarithm of the concentration" in normalized_tsx
    assert "must not be used to diagnose cancer, select treatments or make clinical decisions" in normalized_tsx

