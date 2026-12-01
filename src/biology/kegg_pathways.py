import os
import requests
import json
import logging

logger = logging.getLogger(__name__)

CANCER_PATHWAYS = {
    "path:hsa05200": "Pathways in cancer",
    "path:hsa04010": "MAPK signaling pathway",
    "path:hsa04012": "ErbB signaling pathway",
    "path:hsa04014": "Ras signaling pathway",
    "path:hsa04015": "Rap1 signaling pathway",
    "path:hsa04151": "PI3K-Akt signaling pathway",
    "path:hsa04150": "mTOR signaling pathway",
    "path:hsa04110": "Cell cycle",
    "path:hsa04115": "p53 signaling pathway",
    "path:hsa04210": "Apoptosis",
    "path:hsa04310": "Wnt signaling pathway",
    "path:hsa04330": "Notch signaling pathway",
    "path:hsa04340": "Hedgehog signaling pathway",
    "path:hsa04350": "TGF-beta signaling pathway",
    "path:hsa04630": "JAK-STAT signaling pathway",
    "path:hsa04064": "NF-kappa B signaling pathway",
    "path:hsa04066": "HIF-1 signaling pathway",
    "path:hsa03030": "DNA replication",
    "path:hsa03410": "Base excision repair",
    "path:hsa03430": "Mismatch repair",
    "path:hsa03440": "Homologous recombination",
    "path:hsa01521": "EGFR tyrosine kinase inhibitor resistance",
    "path:hsa01524": "Platinum drug resistance",
    "path:hsa04140": "Autophagy",
}


def fetch_kegg_pathways() -> dict:
    """
    Fetches KEGG pathways for Homo sapiens (hsa).
    Returns a dictionary mapping pathway IDs to pathway names.
    """
    logger.info("Fetching KEGG pathway list...")
    try:
        response = requests.get("https://rest.kegg.jp/list/pathway/hsa", timeout=20)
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
    Returns a list of KEGG hsa gene IDs.
    """
    try:
        response = requests.get(f"https://rest.kegg.jp/link/hsa/{pathway_id}", timeout=20)
        response.raise_for_status()

        genes = []
        for line in response.text.strip().split('\n'):
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) == 2:
                genes.append(parts[1].strip())
        return genes
    except Exception as e:
        logger.error(f"Failed to fetch genes for pathway {pathway_id}: {e}")
        return []


def build_gene_to_pathway_mapping(max_pathways: int = 50) -> dict:
    """
    Builds a mapping from pathway to a list of KEGG hsa gene IDs.
    """
    pathways = fetch_kegg_pathways()
    pathway_ids = list(pathways.keys())[:max_pathways]

    pathway_to_genes = {}
    for p_id in pathway_ids:
        pathway_to_genes[p_id] = fetch_kegg_genes_for_pathway(p_id)

    return pathway_to_genes


def load_cancer_pathway_mapping(cache_path: str = "data/processed/kegg_pathways.json") -> dict:
    """
    Loads (or fetches and caches) curated human cancer KEGG pathways mapped to HGNC gene symbols.
    """
    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            return json.load(f)

    logger.info("Fetching human gene symbols and cancer pathway links from KEGG...")
    r = requests.get("https://rest.kegg.jp/list/hsa", timeout=30)
    r.raise_for_status()
    hsa_to_symbol = {}
    for line in r.text.strip().split("\n"):
        parts = line.split("\t")
        if len(parts) >= 4:
            gene_id = parts[0].strip()
            symbol_part = parts[3].split(";")[0]
            primary_symbol = symbol_part.split(",")[0].strip()
            if primary_symbol:
                hsa_to_symbol[gene_id] = primary_symbol

    r2 = requests.get("https://rest.kegg.jp/link/hsa/pathway", timeout=30)
    r2.raise_for_status()

    pathway_genes = {p_id: set() for p_id in CANCER_PATHWAYS}
    for line in r2.text.strip().split("\n"):
        parts = line.split("\t")
        if len(parts) == 2:
            p_id, g_id = parts[0].strip(), parts[1].strip()
            if p_id in pathway_genes:
                sym = hsa_to_symbol.get(g_id)
                if sym:
                    pathway_genes[p_id].add(sym)

    pathway_data = {
        p_name: sorted(pathway_genes[p_id])
        for p_id, p_name in CANCER_PATHWAYS.items()
    }
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(pathway_data, f, indent=2)
    return pathway_data
