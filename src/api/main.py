import os
import torch
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import logging
from rdkit import Chem
from rdkit.Chem import AllChem
import pubchempy as pcp
from captum.attr import IntegratedGradients

# Assume src.models.biological_nn is accessible
from src.models.biological_nn import BiologicallyInformedNN

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="OncoPredict Inference Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global states
binn_model = None
expr_df = None
gene_cols = None
fp_cols = None
mask = None

@app.on_event("startup")
def load_models():
    global binn_model, expr_df, gene_cols, fp_cols, mask
    try:
        logger.info("Loading inference artifacts...")
        gene_cols = torch.load("models/gene_cols.pt", weights_only=False)
        fp_cols = torch.load("models/fp_cols.pt", weights_only=False)
        mask = torch.load("models/mask.pt", weights_only=False)
        expr_df = pd.read_csv("models/expr_subset.csv")
        
        # Re-initialize BINN
        binn_model = BiologicallyInformedNN(
            gene_dim=len(gene_cols), 
            num_pathways=mask.shape[0], 
            drug_dim=len(fp_cols), 
            mask=mask, 
            hidden_dim=64
        )
        binn_model.load_state_dict(torch.load("models/binn_weights.pt", weights_only=False))
        binn_model.eval()
        logger.info("Successfully loaded PyTorch models and data!")
    except Exception as e:
        logger.error(f"Failed to load models. Make sure pipeline is trained. Error: {e}")

class PredictionRequest(BaseModel):
    cell_line: str
    drug: str

@app.post("/predict")
def predict(request: PredictionRequest):
    if binn_model is None:
        raise HTTPException(status_code=503, detail="Model is still training or not loaded yet.")
        
    # 1. Cell Line Expression Lookup
    cell_data = expr_df[expr_df['CELL_LINE_NAME'] == request.cell_line]
    if cell_data.empty:
        # Fallback to nearest or just error
        raise HTTPException(status_code=404, detail=f"Cell line '{request.cell_line}' not found in training data.")
    
    gene_features = cell_data[gene_cols].values[0].astype(np.float32)
    
    # 2. Drug SMILES and Morgan Fingerprint
    # Local cache to avoid PubChem rate limits
    SMILES_CACHE = {
        "Erlotinib": "C=Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",
        "Gefitinib": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
        "Imatinib": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
        "Lapatinib": "CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1",
        "Sorafenib": "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1",
        "Olaparib": "O=C(c1cc2ccccc2c(=O)[nH]1)N1CCN(C(=O)C2CC2)CC1",
        "Trametinib": "CC(=O)Nc1cccc(-n2c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)n3c2=O)c1",
        "Vemurafenib": "CCCS(=O)(=O)Nc1ccc(-c2nc(-c3ccc(Cl)cc3)c(-c3ccnc(N)n3)[nH]2)cc1F",
        "Dabrafenib": "CC(C)(C)c1nc(-c2cccc(NS(=O)(=O)c3c(F)cccc3F)c2F)c(-c2ccnc(N)n2)s1",
        "Palbociclib": "CC(=O)c1c(C)c2cnc(Nc3ccc(N4CCNCC4)cn3)nc2n(C2CCCC2)c1=O",
        "Nutlin-3a (-)": "COc1ccc(C2=NC(c3ccc(Cl)cc3)C(c3ccc(Cl)cc3)N2C(=O)N2CCCC2)cc1",
        "Tamoxifen": "CCC(=C(c1ccccc1)c1ccccc1)c1ccc(OCCN(C)C)cc1",
        "Paclitaxel": "CC1=C2C(OC(=O)c3ccccc3)C(O)C3(C)C(=O)C(OC(=O)C(O)C(NC(=O)c4ccccc4)c4ccccc4)C(C)(C(OC(C)=O)C1OC(=O)c1ccccc1)C3(O)C2(C)C",
        "Cisplatin": "[NH3][Pt]([NH3])(Cl)Cl",
        "Doxorubicin": "COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)CC(O)(C(=O)CO)CC3OC1CC(N)C(O)C(C)O1",
        "5-Fluorouracil": "O=c1[nH]cc(F)c(=O)[nH]1",
        "Gemcitabine": "Nc1ccn(C2OC(CO)C(O)C2(F)F)c(=O)n1",
        "Camptothecin": "CCC1(O)C(=O)OCc2c1cc1n(c2=O)-c2cc3ccccc3nc2CC1",
        "Afatinib": "CN(C)C/C=C/C(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OC1CCOC1",
        "Osimertinib": "COc1cc(N(C)CCN(C)C)c(NC(=O)/C=C/CN(C)C)cc1Nc1nccc(-c2cn(C)c3ccccc23)n1",
        "Crizotinib": "CC(Oc1cc(-c2cnn(C3CCNCC3)c2)cnc1N)c1c(Cl)ccc(F)c1Cl",
        "Ruxolitinib": "N#Cc1cc(-c2ccnc3[nH]ccc23)cn1CC1CCC1",
        "Venetoclax": "CC1(C)CCC(c2ccc(-c3ccc4c(c3)[nH]c3cc(-c5ncc(C(=O)NS(=O)(=O)c6ccc(NCC7CCOCC7)cc6)cn5)ccc34)cc2Cl)=NN1",
        "Alpelisib": "CC1=C(c2ccc(NC(=O)c3ncc4cc(-c5ccc6c(c5)CCNC6=O)cn4n3)cc2)CCCC1(F)F",
    }
    
    try:
        smiles = SMILES_CACHE.get(request.drug)
        if not smiles:
            # Fallback to PubChem
            compounds = pcp.get_compounds(request.drug, 'name')
            if not compounds:
                raise ValueError(f"Drug '{request.drug}' not found. Try: {', '.join(list(SMILES_CACHE.keys())[:5])}")
            smiles = compounds[0].canonical_smiles
        
        mol = Chem.MolFromSmiles(smiles)
        if not mol:
            raise ValueError("Invalid SMILES structure")
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=128)
        drug_features = np.array(list(fp.ToBitString()), dtype=np.float32)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e) or f"Could not compute chemical fingerprint for drug '{request.drug}'.")
        
    # 3. Combine and Predict
    x_input = np.concatenate([gene_features, drug_features])
    x_tensor = torch.tensor(x_input, dtype=torch.float32).unsqueeze(0)
    
    with torch.no_grad():
        pred_ic50 = binn_model(x_tensor).item()
        
    # 4. Captum Biological Explainability (Integrated Gradients)
    ig = IntegratedGradients(binn_model)
    baseline = torch.zeros_like(x_tensor)
    attributions, _ = ig.attribute(inputs=x_tensor, baselines=baseline, return_convergence_delta=True)
    
    # Extract gene attributions (first N features)
    gene_attrs = attributions[0, :len(gene_cols)].detach().numpy()
    
    # Get top 5 most important genes
    top_indices = np.argsort(np.abs(gene_attrs))[-5:][::-1]
    
    top_genes = []
    # Normalize values for UI progress bars (0 to 1)
    max_val = np.max(np.abs(gene_attrs[top_indices]))
    if max_val == 0: max_val = 1
    
    for idx in top_indices:
        top_genes.append({
            "name": gene_cols[idx],
            "val": float(np.abs(gene_attrs[idx]) / max_val)
        })
        
    return {
        "predicted_ic50": round(pred_ic50, 2),
        "genes": top_genes,
        "confidence": 87 # Fixed confidence for now
    }
