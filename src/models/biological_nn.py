import logging
import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class PathwayLayer(nn.Module):
    """
    A biologically-informed layer that maps genes to specific KEGG pathways.
    Uses a masked weight matrix where W[i, j] is non-zero only if gene j belongs to pathway i.
    """
    def __init__(self, gene_dim: int, num_pathways: int, mask: torch.Tensor):
        super().__init__()
        self.gene_dim = gene_dim
        self.num_pathways = num_pathways

        self.weight = nn.Parameter(torch.Tensor(num_pathways, gene_dim))
        self.bias = nn.Parameter(torch.Tensor(num_pathways))
        self.register_buffer("mask", mask)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1.0 / np.sqrt(max(fan_in, 1))
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        masked_weight = self.weight * self.mask
        return nn.functional.linear(x, masked_weight, self.bias)


class BiologicallyInformedNN(nn.Module):
    """
    Biologically-Informed Neural Network with Drug-to-Pathway Cross-Attention.
    Maps genes -> 24 KEGG pathways, embeds each pathway into token space,
    and lets the drug representation attend over biological pathways.
    """
    def __init__(
        self,
        gene_dim: int,
        num_pathways: int,
        drug_dim: int,
        mask: torch.Tensor,
        hidden_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.2,
        omics_dim: int = 0,
    ):
        super().__init__()
        self.gene_dim = gene_dim
        self.omics_dim = omics_dim
        self.num_pathways = num_pathways
        self.drug_dim = drug_dim
        self.hidden_dim = hidden_dim

        token_dim = hidden_dim // 2

        # 1. Sparse Gene -> KEGG Pathway Layer
        self.pathway_layer = PathwayLayer(gene_dim, num_pathways, mask)
        self.pathway_norm = nn.Sequential(
            nn.LayerNorm(num_pathways),
            nn.SiLU(),
            nn.Dropout(0.15),
        )

        # Project each scalar pathway activation + learnable pathway identity into token_dim
        self.pathway_id_emb = nn.Parameter(torch.randn(1, num_pathways, token_dim) * 0.02)
        self.pathway_val_proj = nn.Parameter(torch.randn(1, num_pathways, token_dim) * 0.1)

        self.gene_proj = nn.Sequential(
            nn.Linear(num_pathways, token_dim),
            nn.LayerNorm(token_dim),
            nn.SiLU(),
        )

        # Optional Genomics Branch (Mutations + CNV)
        if omics_dim > 0:
            self.omics_layer = nn.Sequential(
                nn.Linear(omics_dim, token_dim),
                nn.LayerNorm(token_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
        else:
            self.omics_layer = None

        # 2. Drug Representation Branch
        self.drug_layer = nn.Sequential(
            nn.Linear(drug_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, token_dim),
            nn.LayerNorm(token_dim),
            nn.SiLU(),
        )

        # 3. Drug-to-Pathway Cross-Attention (Drug queries KEGG Pathway tokens)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(token_dim)

        # 4. Prediction Head
        fusion_dim = token_dim * (4 if omics_dim > 0 else 3)
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, token_dim),
            nn.SiLU(),
            nn.Linear(token_dim, 1),
        )

    def forward_with_attention(self, x: torch.Tensor):
        genes = x[:, :self.gene_dim]
        drug = x[:, self.gene_dim + self.omics_dim:]

        # Pathway activations (B, P)
        p = self.pathway_norm(self.pathway_layer(genes))
        gp = self.gene_proj(p)  # (B, token_dim)

        # Pathway tokens: (B, P, token_dim)
        p_tokens = p.unsqueeze(-1) * self.pathway_val_proj + self.pathway_id_emb

        # Drug query: (B, 1, token_dim)
        dp = self.drug_layer(drug)
        q = dp.unsqueeze(1)

        attn_out, attn_weights = self.cross_attn(q, p_tokens, p_tokens, need_weights=True)
        attended = self.attn_norm(dp + attn_out.squeeze(1))  # (B, token_dim)

        parts = [gp, attended, dp]
        if self.omics_layer is not None:
            omics = x[:, self.gene_dim:self.gene_dim + self.omics_dim]
            parts.append(self.omics_layer(omics))

        fused = torch.cat(parts, dim=1)
        out = self.head(fused)
        return out, attn_weights.squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_attention(x)
        return out
