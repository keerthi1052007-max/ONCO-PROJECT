import requests
import json
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)

def fetch_kegg_pathways() -> dict:
    """
    Fetches KEGG pathways for Homo sapiens (hsa).
    Returns a dictionary mapping pathway IDs to pathway names.
    """
    logger.info("Fetching KEGG pathway list...")
    try:
        response = requests.get("http://rest.kegg.jp/list/pathway/hsa")
        response.raise_for_status()
        
        pathways = {}
        for line in response.text.strip().split('\n'):
            parts = line.split('\t')
            if len(parts) == 2:
                pathway_id, name = parts
                pathways[pathway_id] = name
        return pathways
    except Exception as e:
        logger.error(f"Failed to fetch KEGG pathways: {e}")
        return {}

def fetch_kegg_genes_for_pathway(pathway_id: str) -> list:
    """
    Fetches all genes associated with a specific KEGG pathway.
    Returns a list of gene names/symbols.
    """
    try:
        response = requests.get(f"http://rest.kegg.jp/link/genes/{pathway_id}")
        response.raise_for_status()
        
        genes = []
        for line in response.text.strip().split('\n'):
            if not line: continue
            parts = line.split('\t')
            if len(parts) == 2:
                # The format is typically: path:hsa00010  hsa:10327
                # We need to map 'hsa:10327' to a gene symbol, which requires another lookup.
                # For simplicity in this research pipeline, we'll store the hsa IDs, 
                # but a real implementation would map Entrez IDs to HGNC symbols.
                gene_id = parts[1]
                genes.append(gene_id)
        return genes
    except Exception as e:
        logger.error(f"Failed to fetch genes for pathway {pathway_id}: {e}")
        return []

def build_gene_to_pathway_mapping(max_pathways: int = 50) -> dict:
    """
    Builds a mapping from gene to a list of pathways, and pathway to a list of genes.
    To avoid massive API calls, we limit to a subset for demonstration/research.
    """
    pathways = fetch_kegg_pathways()
    pathway_ids = list(pathways.keys())[:max_pathways]
    
    pathway_to_genes = {}
    
    for p_id in pathway_ids:
        genes = fetch_kegg_genes_for_pathway(p_id)
        pathway_to_genes[p_id] = genes
        
    return pathway_to_genes
