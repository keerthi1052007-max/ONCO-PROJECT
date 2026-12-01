import json
import os
import re
import urllib.parse
import pandas as pd
import numpy as np
import pubchempy as pcp
import requests
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
import logging

logger = logging.getLogger(__name__)

DRUG_ALIASES = {
    "Bleomycin (50 uM)": "Bleomycin",
    "Nutlin-3a (-)": "Nutlin-3a",
    "ascorbate (vitamin C)": "Ascorbic acid",
    "GSK-LSD1-2HCl ": "GSK-LSD1",
    "Telomerase Inhibitor IX": "MST-312",
    "Wee1 Inhibitor": "MK-1775",
    "Picolinici-acid": "Picolinic acid",
    "Podophyllotoxin bromide": "Podophyllotoxin",
    "PRIMA-1MET": "Eprenetapopt",
    "OTX015": "Birabresib",
    "I-BET-762": "Molibresib",
    "BI-2536": "BI 2536",
    "NU7441": "NU-7441",
    "MG-132": "MG132",
    "MK-1775": "Adavosertib",
    "AZD2014": "Vistusertib",
    "AZD5363": "Capivasertib",
    "AZD6738": "Ceralasertib",
    "PD0325901": "Mirdametinib",
    "PLX-4720": "PLX4720",
    "VE-822": "Berzosertib",
    "GDC0810": "Brilanestrant",
    "XAV939": "XAV-939",
    "ZM447439": "ZM-447439",
    "LGK974": "WNT974",
    "ABT737": "ABT-737",
    "JQ1": "(+)-JQ1",
    "5-Fluorouracil": "Fluorouracil",
}


def fetch_smiles(drug_name: str, cache: dict | None = None) -> str | None:
    """
    Fetches the canonical SMILES string for a drug name using local cache, PubChem REST API, or pubchempy.
    """
    if cache:
        if drug_name in cache:
            return cache[drug_name]
        lower_map = {k.lower(): v for k, v in cache.items()}
        if drug_name.lower() in lower_map:
            return lower_map[drug_name.lower()]

    clean = DRUG_ALIASES.get(drug_name, drug_name).strip()
    candidates = [clean]
    no_paren = re.sub(r"\s*\([^)]*\)\s*", "", clean).strip()
    if no_paren and no_paren not in candidates:
        candidates.append(no_paren)

    for cand in candidates:
        url = (
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            f"{urllib.parse.quote(cand)}/property/CanonicalSMILES,IsomericSMILES/JSON"
        )
        try:
            r = requests.get(url, timeout=8)
            if r.status_code == 200:
                props = r.json().get("PropertyTable", {}).get("Properties", [])
                if props:
                    smi = (
                        props[0].get("CanonicalSMILES")
                        or props[0].get("IsomericSMILES")
                        or props[0].get("ConnectivitySMILES")
                    )
                    if smi and Chem.MolFromSmiles(smi) is not None:
                        return smi
        except Exception:
            pass

    try:
        results = pcp.get_compounds(clean, 'name')
        if results:
            return results[0].canonical_smiles
    except Exception as e:
        logger.error(f"Error fetching SMILES for {drug_name}: {e}")

    logger.warning(f"No SMILES found for {drug_name}")
    return None


def generate_morgan_fingerprint(smiles: str, radius: int = 2, n_bits: int = 512) -> np.ndarray:
    """
    Generates a Morgan fingerprint (ECFP) for a given SMILES string.
    """
    if smiles is None or pd.isna(smiles):
        return np.zeros(n_bits, dtype=np.float32)

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        logger.warning(f"Invalid SMILES string: {smiles}")
        return np.zeros(n_bits, dtype=np.float32)

    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return mfpgen.GetFingerprintAsNumPy(mol).astype(np.float32)


def encode_drug_dataset(
    drug_list: list,
    radius: int = 2,
    n_bits: int = 512,
    cache_path: str = "data/processed/drug_smiles_cache.json",
) -> pd.DataFrame:
    """
    Given a list of unique drug names, resolves SMILES (via cache/PubChem) and computes fingerprints.
    Returns a DataFrame of drug features.
    """
    logger.info(f"Encoding {len(drug_list)} drugs...")
    cache = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            cache = json.load(f)

    drug_features = []
    updated = False

    for drug in drug_list:
        smiles = fetch_smiles(drug, cache=cache)
        if smiles and drug not in cache:
            cache[drug] = smiles
            updated = True
        fp = generate_morgan_fingerprint(smiles, radius=radius, n_bits=n_bits)

        feature_dict = {'DRUG_NAME': drug, 'SMILES': smiles}
        for i in range(n_bits):
            feature_dict[f'FP_{i}'] = fp[i]

        drug_features.append(feature_dict)

    if updated and cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(cache, f, indent=2)

    df = pd.DataFrame(drug_features)
    logger.info("Drug encoding complete.")
    return df
