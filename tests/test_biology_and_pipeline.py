import os
import sys
import pandas as pd
import torch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.data.preprocessing import cell_line_split
from src.models.biological_nn import BiologicallyInformedNN, PathwayLayer


def test_pathway_layer_mask_enforced():
    """Ensure PathwayLayer strictly zeros out non-member gene connections."""
    gene_dim, num_pathways, drug_dim = 20, 4, 16
    mask = torch.zeros((num_pathways, gene_dim), dtype=torch.float32)
    mask[0, :5] = 1.0
    mask[1, 5:10] = 1.0
    mask[2, 10:15] = 1.0
    mask[3, 15:20] = 1.0

    layer = PathwayLayer(gene_dim, num_pathways, mask)
    x = torch.randn(3, gene_dim)
    out = layer(x)
    loss = out.sum()
    loss.backward()

    # Gradients for masked-out weights must be strictly zero
    masked_out_grads = layer.weight.grad * (1.0 - mask)
    assert torch.all(masked_out_grads == 0.0), "Gradient leaked to non-pathway genes!"


def test_binn_forward_and_pathway_attention_shapes():
    gene_dim, omics_dim, num_pathways, drug_dim = 40, 16, 6, 32
    mask = torch.randint(0, 2, (num_pathways, gene_dim), dtype=torch.float32)
    model = BiologicallyInformedNN(
        gene_dim=gene_dim,
        num_pathways=num_pathways,
        drug_dim=drug_dim,
        mask=mask,
        hidden_dim=64,
        omics_dim=omics_dim,
    )
    x = torch.randn(5, gene_dim + omics_dim + drug_dim)
    out = model(x)
    assert out.shape == (5, 1)


def test_mutation_and_cnv_processed_caches():
    mut = pd.read_parquet("data/processed/mutations_processed.parquet")
    cnv = pd.read_parquet("data/processed/cnv_processed.parquet")
    assert "SANGER_MODEL_ID" in mut.columns and len(mut) > 1000
    assert "SANGER_MODEL_ID" in cnv.columns and len(cnv) > 1000
    assert any(c.startswith("MUT_LOF_") for c in mut.columns)
    assert any(c.startswith("MUT_MIS_") for c in mut.columns)
    assert any(c.startswith("CNV_") for c in cnv.columns)


def test_cell_line_split_no_leakage():
    rows = []
    for c in [f"CELL_{i}" for i in range(20)]:
        for d in ["DrugA", "DrugB", "DrugC"]:
            rows.append({"CELL_LINE_NAME": c, "DRUG_NAME": d, "LN_IC50": 1.0})
    df = pd.DataFrame(rows)
    tr, va, te = cell_line_split(df, test_size=0.2, val_size=0.1, random_state=42)

    tr_cells = set(tr["CELL_LINE_NAME"])
    va_cells = set(va["CELL_LINE_NAME"])
    te_cells = set(te["CELL_LINE_NAME"])

    assert len(tr_cells & va_cells) == 0
    assert len(tr_cells & te_cells) == 0
    assert len(va_cells & te_cells) == 0
