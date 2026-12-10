import os
import sys
import time
import tracemalloc

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.api.v2_inference import V2InferenceEngine, generate_v2_morgan_fingerprint
from src.api.v2_main import app


BUNDLE_DIR = os.path.join(ROOT_DIR, "artifacts", "v2_inference_bundle")
V2_RUN_DIR = os.path.join(ROOT_DIR, "experiments", "v2", "runs", "v2_20261206_215714")


@pytest.fixture(scope="module")
def v2_engine():
    tracemalloc.start()
    eng = V2InferenceEngine(bundle_dir=BUNDLE_DIR, verify_hashes=True)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    eng._test_peak_mb = peak / (1024 * 1024)
    return eng


def test_v2_bundle_loading_architecture_and_sha256(v2_engine):
    assert v2_engine.verified_sha256 is True
    assert len(v2_engine.models) == 3
    for m in v2_engine.models:
        assert not m.training
        assert m.gene_dim == 800
        assert m.num_pathways == 24
        assert m.drug_dim == 512
        assert m.omics_dim == 506
        assert m.hidden_dim == 256
    assert v2_engine.manifest["total_bytes"] < 25 * 1024 * 1024


def test_v2_preprocessing_dimensions_vaf_preservation_and_nan_rejection(v2_engine):
    idx, sid, _ = v2_engine.resolve_cell_line("A549")
    smiles = v2_engine.drug_metadata["Erlotinib"]["smiles"]
    x, avail = v2_engine.preprocess_features(idx, smiles)
    assert x.shape == (1818,)
    assert x.dtype == np.float32
    assert not np.isnan(x).any()
    assert avail["has_rna_profile"] is True

    # Verify VAF channels (indices 800+4 .. 800+305) remain unscaled in [0, 1]
    mut_vafs = x[804:1105]
    assert np.all(mut_vafs >= 0.0) and np.all(mut_vafs <= 1.0)

    # Missing mutation/CNV profile cell line in bundle is handled cleanly
    missing_mut_rows = v2_engine.cell_df[v2_engine.cell_df["HAS_MUTATION_PROFILE"] == 0.0]
    if not missing_mut_rows.empty:
        m_sid = str(missing_mut_rows.iloc[0]["SANGER_MODEL_ID"])
        m_idx, _, _ = v2_engine.resolve_cell_line(m_sid)
        x_m, avail_m = v2_engine.preprocess_features(m_idx, smiles)
        assert avail_m["has_mutation_profile"] is False
        assert x_m[800] == 0.0
        assert not np.isnan(x_m).any()

    # Invalid SMILES / NaN rejection
    with pytest.raises(ValueError):
        generate_v2_morgan_fingerprint("NOT_A_VALID_SMILES")
    with pytest.raises(ValueError):
        v2_engine.preprocess_features(idx, "")


def test_v2_deterministic_prediction_and_eval_parity(v2_engine):
    p1 = v2_engine.predict("A549", "Erlotinib")
    p2 = v2_engine.predict("A549", "Erlotinib")
    assert p1["predicted_ic50"] == p2["predicted_ic50"]
    assert p1["seed_predictions"] == p2["seed_predictions"]

    # Check exact numerical parity against saved V2 D_rna_mut_cnv_drug test_predictions.parquet
    pred_dfs = {}
    for seed in [42, 43, 44]:
        pq_path = os.path.join(V2_RUN_DIR, "D_rna_mut_cnv_drug", f"seed_{seed}", "test_predictions.parquet")
        if not os.path.exists(pq_path):
            pytest.skip("Saved V2 test_predictions.parquet not present")
        pred_dfs[seed] = pd.read_parquet(pq_path)

    sample_rows = pred_dfs[42].iloc[[0, 500, 1500, 5000, 10000]]
    for _, row in sample_rows.iterrows():
        sid = str(row["SANGER_MODEL_ID"])
        drug = str(row["DRUG_NAME"])
        out = v2_engine.predict(sid, drug)
        for seed in [42, 43, 44]:
            saved_val = float(
                pred_dfs[seed][
                    (pred_dfs[seed]["SANGER_MODEL_ID"] == sid) & (pred_dfs[seed]["DRUG_NAME"] == drug)
                ]["pred_BINN"].iloc[0]
            )
            assert abs(out["seed_predictions"][str(seed)] - saved_val) < 1e-3


def test_v2_api_endpoints_and_scientific_guardrails(v2_engine):
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["ready"] is True
        assert h_json["ensemble_count"] == 3
        assert h_json["verified_sha256"] is True

        m = client.get("/metadata")
        assert m.status_code == 200
        m_json = m.json()
        assert len(m_json["cell_lines"]) == 944
        assert len(m_json["drugs"]) == 234

        # Valid prediction by cell name and by SANGER_MODEL_ID
        r1 = client.post("/predict", json={"cell_line": "A549", "drug": "Erlotinib"})
        assert r1.status_code == 200
        j1 = r1.json()
        assert isinstance(j1["predicted_ic50"], float)
        assert "sensitivity" not in j1
        assert "conformal_interval" not in j1
        assert "PRECLINICAL RESEARCH ONLY" in j1["disclaimer"]

        r2 = client.post("/predict", json={"cell_line": j1["sanger_model_id"], "drug": "Erlotinib"})
        assert r2.status_code == 200
        assert r2.json()["predicted_ic50"] == j1["predicted_ic50"]

        # Unknown cell line -> 404
        r_bad_cell = client.post("/predict", json={"cell_line": "UNKNOWN_CELL_999", "drug": "Erlotinib"})
        assert r_bad_cell.status_code == 404

        # External/unknown drug -> 422 unsupported_external_drug
        r_ext_drug = client.post("/predict", json={"cell_line": "A549", "drug": "Aspirin"})
        assert r_ext_drug.status_code == 422
        assert r_ext_drug.json()["detail"]["error"] == "unsupported_external_drug"


def test_v2_cpu_latency_benchmark(v2_engine):
    latencies = []
    for _ in range(10):
        t0 = time.time()
        _ = v2_engine.predict("A549", "Erlotinib")
        latencies.append((time.time() - t0) * 1000.0)
    mean_ms = float(np.mean(latencies))
    assert mean_ms < 250.0  # fast CPU inference
