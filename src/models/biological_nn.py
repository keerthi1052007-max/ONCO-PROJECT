import torch
import torch.nn as nn
import numpy as np
import logging

logger = logging.getLogger(__name__)

class PathwayLayer(nn.Module):
    """
    A biologically-informed layer that maps genes to specific pathways.
    Instead of a dense layer, this uses a masked weight matrix where 
    W[i, j] is non-zero only if gene j belongs to pathway i.
    """
    def __init__(self, gene_dim: int, num_pathways: int, mask: torch.Tensor):
        """
        mask: shape (num_pathways, gene_dim) indicating if gene j is in pathway i.
        """
        super(PathwayLayer, self).__init__()
        self.gene_dim = gene_dim
        self.num_pathways = num_pathways
        
        # The underlying weights
        self.weight = nn.Parameter(torch.Tensor(num_pathways, gene_dim))
        self.bias = nn.Parameter(torch.Tensor(num_pathways))
        
        # The binary mask
        self.register_buffer('mask', mask)
        
        self.reset_parameters()
        
    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / np.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)
        
    def forward(self, x):
        # Apply mask to weights
        masked_weight = self.weight * self.mask
        return nn.functional.linear(x, masked_weight, self.bias)


class BiologicallyInformedNN(nn.Module):
    """
    Predicts drug response using explicitly modeled biological pathways.
    Combines pathway-level gene activations with drug Morgan fingerprints.
    """
    def __init__(self, gene_dim: int, num_pathways: int, drug_dim: int, mask: torch.Tensor, hidden_dim: int = 256):
        super(BiologicallyInformedNN, self).__init__()
        self.gene_dim = gene_dim
        self.num_pathways = num_pathways
        self.drug_dim = drug_dim
        self.hidden_dim = hidden_dim

        # Gene -> Pathway layer (sparse biological mask)
        self.pathway_layer = PathwayLayer(gene_dim, num_pathways, mask)
        self.pathway_norm = nn.Sequential(
            nn.LayerNorm(num_pathways),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.gene_proj = nn.Sequential(
            nn.Linear(num_pathways, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
        )

        # Drug representation branch
        self.drug_layer = nn.Sequential(
            nn.Linear(drug_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
        )

        # Combined interaction head
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward_pathways(self, x):
        genes = x[:, :self.pathway_layer.gene_dim]
        return self.pathway_norm(self.pathway_layer(genes))

    def forward(self, x):
        genes = x[:, :self.pathway_layer.gene_dim]
        drug = x[:, self.pathway_layer.gene_dim:]

        p = self.pathway_norm(self.pathway_layer(genes))
        gp = self.gene_proj(p)
        dp = self.drug_layer(drug)

        fused = torch.cat([gp, dp], dim=1)
        return self.head(fused)
