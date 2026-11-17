import shap
import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
import logging

logger = logging.getLogger(__name__)

def explain_tree_model(model, X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Computes SHAP values for tree-based models (Random Forest, XGBoost).
    """
    logger.info("Computing SHAP values for Tree model...")
    explainer = shap.TreeExplainer(model, X_train)
    shap_values = explainer(X_test)
    return shap_values

def explain_neural_network(model: torch.nn.Module, input_tensor: torch.Tensor, baseline_tensor: torch.Tensor = None):
    """
    Computes feature attributions using Integrated Gradients for PyTorch models.
    """
    logger.info("Computing Integrated Gradients for Neural Network...")
    model.eval()
    ig = IntegratedGradients(model)
    
    if baseline_tensor is None:
        baseline_tensor = torch.zeros_like(input_tensor)
        
    attributions, delta = ig.attribute(input_tensor, baseline_tensor, return_convergence_delta=True)
    return attributions

def get_top_features_from_shap(shap_values, feature_names, top_n: int = 10):
    """
    Returns the top N most important features based on mean absolute SHAP values.
    """
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    indices = np.argsort(mean_abs_shap)[::-1][:top_n]
    
    top_features = [(feature_names[i], mean_abs_shap[i]) for i in indices]
    return top_features

def aggregate_pathway_importance(gene_attributions: dict, pathway_to_genes: dict) -> dict:
    """
    Aggregates gene-level importance scores to pathway-level scores.
    gene_attributions: dict mapping gene symbol to attribution score.
    """
    pathway_scores = {}
    for pathway, genes in pathway_to_genes.items():
        score = 0.0
        count = 0
        for gene in genes:
            if gene in gene_attributions:
                score += abs(gene_attributions[gene])
                count += 1
        if count > 0:
            pathway_scores[pathway] = score / count  # Average absolute attribution
            
    # Sort pathways by importance
    sorted_pathways = {k: v for k, v in sorted(pathway_scores.items(), key=lambda item: item[1], reverse=True)}
    return sorted_pathways
