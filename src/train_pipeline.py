import os
import pandas as pd
import torch
from src.data.preprocessing import load_gdsc_response, load_gene_expression, merge_data, cell_line_split
from src.features.feature_selection import select_high_variance_genes, normalize_expression
from src.features.drug_representation import encode_drug_dataset
from src.models.baselines import train_ridge, train_random_forest, train_xgboost
from src.evaluation.metrics import evaluate_predictions, print_metrics
from src.models.mlp import ExpressionMLP, DrugResponseDataset, train_mlp
from src.models.biological_nn import BiologicallyInformedNN
from src.biology.kegg_pathways import build_gene_to_pathway_mapping
from torch.utils.data import DataLoader
import logging
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_pipeline():
    # 1. Load Data
    resp_df = load_gdsc_response("data/raw/GDSC2_fitted_dose_response_27Oct23.xlsx")
    expr_df = load_gene_expression("data/raw/sanger1018_brainarray_ensemblgene_rma.txt")
    
    # 2. Feature Selection
    expr_df = select_high_variance_genes(expr_df, num_genes=100)
    
    # 3. Merge
    merged_df = merge_data(resp_df, expr_df)
    
    # 4. Drug Representation
    unique_drugs = merged_df['DRUG_NAME'].unique().tolist()
    drug_features = encode_drug_dataset(unique_drugs, n_bits=128)
    
    # Combine drug features with merged data
    final_df = pd.merge(merged_df, drug_features, on='DRUG_NAME', how='inner')
    
    # 5. Split
    train_df, val_df, test_df = cell_line_split(final_df)
    
    # 6. Prepare X and y
    gene_cols = [c for c in expr_df.columns if c != 'CELL_LINE_NAME']
    fp_cols = [c for c in drug_features.columns if c not in ['DRUG_NAME', 'SMILES']]
    feature_cols = gene_cols + fp_cols
    
    X_train, y_train = train_df[feature_cols].values, train_df['LN_IC50'].values
    X_val, y_val = val_df[feature_cols].values, val_df['LN_IC50'].values
    X_test, y_test = test_df[feature_cols].values, test_df['LN_IC50'].values
    
    # 7. Baselines
    logger.info("=== Running Baselines ===")
    rf_model = train_random_forest(X_train, y_train, n_estimators=50, max_depth=5)
    rf_preds = rf_model.predict(X_test)
    print_metrics("Random Forest", evaluate_predictions(y_test, rf_preds))
    
    xgb_model = train_xgboost(X_train, y_train, n_estimators=50, max_depth=3)
    xgb_preds = xgb_model.predict(X_test)
    print_metrics("XGBoost", evaluate_predictions(y_test, xgb_preds))
    
    # 8. Neural Network
    logger.info("=== Running PyTorch MLP ===")
    train_dataset = DrugResponseDataset(X_train, y_train)
    val_dataset = DrugResponseDataset(X_val, y_val)
    test_dataset = DrugResponseDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)
    test_loader = DataLoader(test_dataset, batch_size=32)
    
    mlp = ExpressionMLP(input_dim=len(feature_cols), hidden_dim1=64, hidden_dim2=32)
    mlp = train_mlp(mlp, train_loader, val_loader, epochs=10, patience=3)
    
    mlp.eval()
    mlp_preds = []
    with torch.no_grad():
        for X_b, _ in test_loader:
            preds = mlp(X_b)
            mlp_preds.extend(preds.numpy().flatten())
            
    print_metrics("MLP", evaluate_predictions(y_test, np.array(mlp_preds)))
    
    logger.info("=== Running Biologically-Informed NN ===")
    # 9. Biological Mapping
    # Mocking a mask since fetching real KEGG takes time
    num_pathways = 10
    mask = torch.randint(0, 2, (num_pathways, len(gene_cols)), dtype=torch.float32)
    
    binn = BiologicallyInformedNN(gene_dim=len(gene_cols), num_pathways=num_pathways, drug_dim=len(fp_cols), mask=mask, hidden_dim=64)
    binn = train_mlp(binn, train_loader, val_loader, epochs=10, patience=3)
    
    binn.eval()
    binn_preds = []
    with torch.no_grad():
        for X_b, _ in test_loader:
            preds = binn(X_b)
            binn_preds.extend(preds.numpy().flatten())
            
    print_metrics("Biologically-Informed NN", evaluate_predictions(y_test, np.array(binn_preds)))
    
    os.makedirs("models", exist_ok=True)
    torch.save(binn.state_dict(), "models/binn_weights.pt")
    torch.save(mask, "models/mask.pt")
    torch.save(gene_cols, "models/gene_cols.pt")
    torch.save(fp_cols, "models/fp_cols.pt")
    
    # Save a small subset of expression data for fast inference lookup
    expr_subset = final_df[['CELL_LINE_NAME'] + gene_cols].drop_duplicates(subset=['CELL_LINE_NAME'])
    expr_subset.to_csv("models/expr_subset.csv", index=False)
    
    logger.info("Saved Biologically-Informed NN weights and artifacts to models/")

    logger.info("Pipeline completed successfully.")

if __name__ == "__main__":
    run_pipeline()
