import pandas as pd
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_gdsc_via_tdc(data_dir: str = "data/raw"):
    """
    Downloads the ML-ready GDSC2 dataset via the Therapeutics Data Commons (TDC) API.
    """
    try:
        from tdc.multi_pred import DrugRes
    except ImportError:
        logger.error("Please install PyTDC: pip install PyTDC")
        return

    os.makedirs(data_dir, exist_ok=True)
    logger.info("Downloading GDSC2 dataset via TDC. This may take a few minutes...")
    
    # Initialize TDC Drug Response dataset
    data = DrugRes(name='GDSC2', path=data_dir)
    df = data.get_data()
    
    # TDC returns columns: Drug, Cell Line, Target (e.g. IC50)
    logger.info(f"Downloaded GDSC2 with {len(df)} records.")
    
    # Save the dataframe
    output_path = os.path.join(data_dir, "GDSC2_tdc.csv")
    df.to_csv(output_path, index=False)
    logger.info(f"Saved GDSC2 dataset to {output_path}")
    
    return df

if __name__ == "__main__":
    download_gdsc_via_tdc("data/raw")
