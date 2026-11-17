import pandas as pd
import numpy as np
import pubchempy as pcp
from rdkit import Chem
from rdkit.Chem import AllChem
import logging

logger = logging.getLogger(__name__)

def fetch_smiles(drug_name: str) -> str:
    """
    Fetches the canonical SMILES string for a drug name using PubChem API.
    """
    try:
        results = pcp.get_compounds(drug_name, 'name')
        if results:
            return results[0].canonical_smiles
        else:
            logger.warning(f"No SMILES found for {drug_name}")
            return None
    except Exception as e:
        logger.error(f"Error fetching SMILES for {drug_name}: {e}")
        return None

def generate_morgan_fingerprint(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """
    Generates a Morgan fingerprint (ECFP) for a given SMILES string.
    """
    if smiles is None or pd.isna(smiles):
        return np.zeros(n_bits)
        
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        logger.warning(f"Invalid SMILES string: {smiles}")
        return np.zeros(n_bits)
        
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((1,))
    Chem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

def encode_drug_dataset(drug_list: list, radius: int = 2, n_bits: int = 1024) -> pd.DataFrame:
    """
    Given a list of unique drug names, fetches their SMILES and computes fingerprints.
    Returns a DataFrame of drug features.
    """
    logger.info(f"Encoding {len(drug_list)} drugs...")
    drug_features = []
    
    for drug in drug_list:
        smiles = fetch_smiles(drug)
        fp = generate_morgan_fingerprint(smiles, radius=radius, n_bits=n_bits)
        
        feature_dict = {'DRUG_NAME': drug, 'SMILES': smiles}
        for i in range(n_bits):
            feature_dict[f'FP_{i}'] = fp[i]
            
        drug_features.append(feature_dict)
        
    df = pd.DataFrame(drug_features)
    logger.info("Drug encoding complete.")
    return df
