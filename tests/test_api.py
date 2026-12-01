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
    m_data = meta.json()
    assert "A549" in m_data["cell_lines"]

    samples = [
        ("A549", "Erlotinib"),
        ("a673", "camptothecin"),
        ("MCF7", "Tamoxifen"),
        ("COLO-829", "Dabrafenib"),
        ("SW780", "Cisplatin"),
        ("A549", "Paclitaxel"),
    ]
    preds = []
    for cell, drug in samples:
        res = client.post("/predict", json={"cell_line": cell, "drug": drug})
        assert res.status_code == 200, res.text
        body = res.json()
        preds.append(body["predicted_ic50"])
        assert len(body["genes"]) == 6
        assert len(body["pathways"]) == 5
        print(
            f"{body['cell_line']:8s} x {body['drug']:13s} | pred={body['predicted_ic50']:6.2f} "
            f"| exp={str(body['experimental_ic50']):>6s} | {body['sensitivity']:12s} "
            f"| conf={body['confidence']}% | genes={[g['name'] for g in body['genes'][:3]]} "
            f"| top_pw={body['pathways'][0]['name']}"
        )

    # Ensure predictions genuinely vary across drugs/cell lines
    assert max(preds) - min(preds) > 2.0


if __name__ == "__main__":
    test_api_end_to_end()
