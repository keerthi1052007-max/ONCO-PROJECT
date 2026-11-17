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
    Concatenates pathway-level gene features with drug fingerprints.
    """
    def __init__(self, gene_dim: int, num_pathways: int, drug_dim: int, mask: torch.Tensor, hidden_dim: int = 128):
        super(BiologicallyInformedNN, self).__init__()
        
        # Gene -> Pathway layer
        self.pathway_layer = PathwayLayer(gene_dim, num_pathways, mask)
        
        # Drug representation branch
        self.drug_layer = nn.Sequential(
            nn.Linear(drug_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Combine Pathways and Drug representation
        # Assuming we just use the pathway activations directly (shape: num_pathways)
        self.fc1 = nn.Linear(num_pathways + hidden_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.out = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        # x contains both genes and drug features concatenated.
        # We assume the first self.pathway_layer.gene_dim columns are genes.
        genes = x[:, :self.pathway_layer.gene_dim]
        drug = x[:, self.pathway_layer.gene_dim:]
        
        # Pathway activations
        p = self.pathway_layer(genes)
        p = torch.relu(p)
        
        # Drug embeddings
        d = self.drug_layer(drug)
        
        # Concat
        combined = torch.cat([p, d], dim=1)
        
        out = self.fc1(combined)
        out = self.relu(out)
        out = self.dropout(out)
        return self.out(out)
