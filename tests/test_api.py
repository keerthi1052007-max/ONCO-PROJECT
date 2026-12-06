import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from fastapi.testclient import TestClient
from src.api.main import app, load_models


def test_api_end_to_end():
    load_models()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    h_data = health.json()
    assert h_data["model_loaded"] is True
    assert h_data["cell_lines_count"] > 1000
    assert h_data["drugs_count"] > 200

    meta = client.get("/metadata")
    assert meta.status_code == 200
    assert "A549" in meta.json()["cell_lines"]

    # 1. Standard predictions
    preds = []
    for cell, drug in [("A549", "Erlotinib"), ("a673", "camptothecin"), ("SW780", "Cisplatin")]:
        res = client.post("/predict", json={"cell_line": cell, "drug": drug})
        assert res.status_code == 200, res.text
        body = res.json()
        preds.append(body["predicted_ic50"])
        assert len(body["genes"]) == 6
        assert len(body["pathways"]) == 5
        assert len(body["conformal_interval"]) == 2
        assert "heatmap" in body and len(body["heatmap"]["genes"]) == 6
        assert body["explanation"]

    assert max(preds) - min(preds) > 2.0

    # 1b. Scientific presentation & split-label checks
    a549 = client.post("/predict", json={"cell_line": "A549", "drug": "Erlotinib"}).json()
    assert a549["cell_split"] == "TRAIN"
    assert a549["predicted_ic50"] == 2.12
    assert a549["conformal_calibrated"] is True
    assert a549["is_external_drug"] is False

    mcf7 = client.post("/predict", json={"cell_line": "MCF7", "drug": "Tamoxifen"}).json()
    assert mcf7["cell_split"] == "TEST"
    assert mcf7["predicted_ic50"] == 4.14

    vem = client.post("/predict", json={"cell_line": "A375", "drug": "Vemurafenib"}).json()
    assert vem["cell_split"] == "TRAIN"
    assert vem["sensitivity"] == "Unclassified (External Drug)"
    assert vem["is_external_drug"] is True
    assert vem["conformal_calibrated"] is False
    assert len(vem["warnings"]) >= 1
    assert "not experimentally validated causal mechanisms" in vem["explanation"]

    # 2. Drug repurposing screen
    scr = client.post("/screen", json={"cell_line": "A549", "top_k": 10})
    assert scr.status_code == 200, scr.text
    scr_data = scr.json()
    assert scr_data["total_drugs_screened"] >= 200
    assert len(scr_data["top_sensitive"]) == 10

    # 3. In-silico gene perturbation
    pert = client.post(
        "/perturb",
        json={"cell_line": "A549", "drug": "Erlotinib", "gene_overrides": {"EGFR": -3.0}},
    )
    assert pert.status_code == 200, pert.text
    assert "delta_ic50" in pert.json()

    # 4. Custom expression profile
    cust = client.post(
        "/predict-custom",
        json={"sample_name": "Sample1", "gene_expression": {"EGFR": 7.5, "TP53": 4.2}, "drug": "Erlotinib"},
    )
    assert cust.status_code == 200, cust.text
    assert cust.json()["matched_genes_count"] == 2

    # 5. 2D molecule SVG
    svg = client.get("/molecule/Erlotinib")
    assert svg.status_code == 200
    assert "<svg" in svg.text
