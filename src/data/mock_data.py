import pandas as pd
import numpy as np
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_mock_gdsc_data(data_dir: str = "data/raw"):
    os.makedirs(data_dir, exist_ok=True)
    
    # 1. Mock Drug Response
    num_cell_lines = 100
    num_drugs = 10
    
    cell_lines = [f"CELL_{i}" for i in range(num_cell_lines)]
    drugs = ["Erlotinib", "Cisplatin", "Paclitaxel", "Doxorubicin", "Imatinib", 
             "Gefitinib", "Bortezomib", "Docetaxel", "Gemcitabine", "Sorafenib"]
    
    response_records = []
    for c in cell_lines:
        for d in drugs:
            if np.random.rand() > 0.1: # 10% missing data
                response_records.append({
                    "CELL_LINE_NAME": c,
                    "DRUG_ID": np.random.randint(100, 999),
                    "DRUG_NAME": d,
                    "LN_IC50": np.random.normal(0, 2),
                    "AUC": np.random.uniform(0.5, 0.95)
                })
                
    response_df = pd.DataFrame(response_records)
    response_path = os.path.join(data_dir, "GDSC2_fitted_dose_response.csv")
    response_df.to_csv(response_path, index=False)
    logger.info(f"Saved mock response data to {response_path}")
    
    # 2. Mock Gene Expression
    # Create 500 genes
    genes = [f"GENE_{i}" for i in range(500)]
    # Make sure we include some KEGG genes if we want the pipeline to work seamlessly
    # For now, generic genes
    
    expr_data = np.random.normal(5, 2, size=(num_cell_lines, 500))
    expr_df = pd.DataFrame(expr_data, columns=genes)
    expr_df.insert(0, "CELL_LINE_NAME", cell_lines)
    
    expr_path = os.path.join(data_dir, "sanger1018_brainarray_ensemblgene_rma.txt")
    expr_df.to_csv(expr_path, sep='\t', index=False)
    logger.info(f"Saved mock expression data to {expr_path}")

if __name__ == "__main__":
    generate_mock_gdsc_data("data/raw")
