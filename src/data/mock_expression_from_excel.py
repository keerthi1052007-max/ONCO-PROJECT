import pandas as pd
import numpy as np
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_matching_mock_expression():
    excel_path = "data/raw/GDSC2_fitted_dose_response_27Oct23.xlsx"
    if not os.path.exists(excel_path):
        logger.error(f"Excel file not found at {excel_path}")
        return
        
    logger.info("Reading unique cell lines from Excel file...")
    df = pd.read_excel(excel_path)
    
    # Check what the actual cell line column is called
    col_names = [c.upper() for c in df.columns]
    df.columns = col_names
    
    if 'CELL_LINE_NAME' in df.columns:
        unique_cells = df['CELL_LINE_NAME'].dropna().unique()
    else:
        logger.error(f"Could not find CELL_LINE_NAME in columns: {col_names}")
        return
        
    logger.info(f"Found {len(unique_cells)} unique cell lines. Generating mock expression data...")
    
    # Generate 500 random genes for these exact cell lines
    genes = [f"GENE_{i}" for i in range(500)]
    expr_data = np.random.normal(5, 2, size=(len(unique_cells), 500))
    expr_df = pd.DataFrame(expr_data, columns=genes)
    expr_df.insert(0, "CELL_LINE_NAME", unique_cells)
    
    out_path = "data/raw/sanger1018_brainarray_ensemblgene_rma.txt"
    expr_df.to_csv(out_path, sep='\t', index=False)
    logger.info(f"Successfully generated matching mock expression data at {out_path}!")

if __name__ == "__main__":
    generate_matching_mock_expression()
