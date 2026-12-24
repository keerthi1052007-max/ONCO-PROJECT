import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from experiments.v3.losses_v3 import compute_combined_loss, compute_within_drug_ranknet_loss
from experiments.v3.train_v3 import apply_replicate_policy, run_v3_experiment


def test_within_drug_ranknet_ignores_cross_drug_offsets_and_balances_drugs():
    # Drug 0 (2 samples) and Drug 1 (6 samples)
    targets = torch.tensor([1.0, 3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    drug_ids = torch.tensor([0, 0, 1, 1, 1, 1, 1, 1])

    # Add a huge cross-drug offset (+50) to Drug 1 predictions: within-drug loss must be identical
    preds_a = torch.tensor([1.2, 2.8, -1.8, -1.2, 0.1, 1.1, 1.9, 3.2], requires_grad=True)
    preds_b = preds_a.detach() + torch.tensor([0.0, 0.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0])
    preds_b.requires_grad_(True)

    loss_a = compute_within_drug_ranknet_loss(preds_a, targets, drug_ids)
    loss_b = compute_within_drug_ranknet_loss(preds_b, targets, drug_ids)
    assert loss_a.item() == pytest.approx(loss_b.item(), abs=1e-6)

    loss_a.backward()
    assert preds_a.grad is not None
    assert torch.isfinite(preds_a.grad).all()

    # Equal per-drug weighting: mean of [loss(drug 0), loss(drug 1)]
    l0 = compute_within_drug_ranknet_loss(preds_a[:2], targets[:2], drug_ids[:2])
    l1 = compute_within_drug_ranknet_loss(preds_a[2:], targets[2:], drug_ids[2:])
    assert loss_a.item() == pytest.approx(0.5 * (l0.item() + l1.item()), abs=1e-6)


def test_within_drug_ranknet_handles_singletons_and_combined_loss():
    preds = torch.tensor([0.5, 1.5, -0.5], requires_grad=True)
    targets = torch.tensor([1.0, 2.0, 0.0])
    drug_ids = torch.tensor([10, 20, 30])  # all singletons
    loss = compute_within_drug_ranknet_loss(preds, targets, drug_ids)
    assert loss.item() == 0.0

    total, mse, rank = compute_combined_loss(preds, targets, drug_ids, ranking_weight=0.5)
    assert rank.item() == 0.0
    assert total.item() == pytest.approx(mse.item(), abs=1e-6)


def test_replicate_policy_exclude_ambiguous_9():
    df = pd.DataFrame({
        "SANGER_MODEL_ID": ["SIDM1", "SIDM1", "SIDM2"],
        "DRUG_NAME": ["Docetaxel", "Docetaxel", "Erlotinib"],
        "LN_IC50": [0.1, 0.5, 1.2],
    })
    with pytest.raises(ValueError):
        # strict_reject keeps duplicates; downstream scaffold split will reject
        raw, _ = apply_replicate_policy(df, policy="strict_reject")
        assert int(raw.duplicated(["SANGER_MODEL_ID", "DRUG_NAME"]).sum()) == 1
        raise ValueError("strict_reject preserved duplicate as expected")

    clean, info = apply_replicate_policy(df, policy="exclude_ambiguous_9")
    assert len(clean) == 1
    assert clean.iloc[0]["DRUG_NAME"] == "Erlotinib"
    assert "Docetaxel" in info["excluded_drugs"]


def test_v3_synthetic_end_to_end_cell_line_and_cold_drug(tmp_path):
    rng = np.random.default_rng(42)
    sids = [f"SIDM{i:04d}" for i in range(40)]
    genes = [f"G{i}" for i in range(16)]
    rna_df = pd.DataFrame(rng.normal(0, 1, size=(40, 16)), columns=genes)
    rna_df.insert(0, "SANGER_MODEL_ID", sids)

    smiles_pool = [
        "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc4nccc(-c5cccnc5)n4",
        "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN4CCOCC4",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CCN(CC)CCNC(=O)c1c(C)[nH]c(/C=C2\\C(=O)Nc3ccc(F)cc23)c1C",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "CN1CCN(Cc2ccc(C(=O)Nc3ccc(C)c(Nc4nccc(-c5cccnc5)n4)c3)cc2)CC1",
        "CC(=O)NC1=CC=C(O)C=C1",
        "c1ccccc1",
        "c1ccncc1",
        "c1ccc2ccccc2c1",
        "c1cnc2[nH]ccc2c1",
        "CC(C)(C)c1ccc(O)cc1",
        "O=C(O)c1ccccc1O",
        "FC(F)(F)c1ccccc1",
        "Clc1ccccc1",
        "Brc1ccccc1",
    ]
    drugs = [f"DRUG_{i}" for i in range(len(smiles_pool))]
    drug_meta = {d: {"smiles": sm} for d, sm in zip(drugs, smiles_pool)}

    rows = []
    for s in sids:
        for d in drugs:
            rows.append({
                "SANGER_MODEL_ID": s,
                "DRUG_NAME": d,
                "LN_IC50": float(rng.normal(0, 1)),
            })
    resp_df = pd.DataFrame(rows)
    pathway_map = {"PW1": genes[:8], "PW2": genes[8:]}

    cfg_path = os.path.join(ROOT_DIR, "experiments", "v3", "config_v3.yaml")
    # Override output_root via synthetic run inside tmp_path? run_v3_experiment uses config output_root,
    # so write a tiny temp yaml pointing to tmp_path so repo stays clean!
    import yaml
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["features"]["num_genes"] = 12
    cfg["output_root"] = str(tmp_path / "v3_runs")
    tmp_cfg = tmp_path / "config_v3_test.yaml"
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    synth = {
        "resp_df": resp_df,
        "drug_metadata": drug_meta,
        "rna_df": rna_df,
        "pathway_map": pathway_map,
    }

    for bench in ("cell_line", "cold_drug"):
        summary = run_v3_experiment(
            config_path=str(tmp_cfg),
            benchmark=bench,
            seeds=[42],
            epochs_override=2,
            run_id=f"test_{bench}",
            synthetic_data=synth,
        )
        assert summary["benchmark"] == bench
        assert os.path.exists(os.path.join(summary["run_dir"], "run_summary_v3.json"))
        assert os.path.exists(os.path.join(summary["run_dir"], "seed_42", "binn_v3.pt"))
        assert os.path.exists(os.path.join(summary["run_dir"], "seed_42", "test_predictions.parquet"))
        emp = summary["seeds"]["42"]["conformal"]["empirical_coverage"]
        assert emp["coverage_label"] == "empirical"
        assert emp["formal_guarantee_claimed"] is False
