# OncoPredict: Biologically-Informed Cancer Drug Response Prediction
**Research Report**

## 1. Abstract
This project investigates whether biologically informed neural networks can improve cancer drug-response prediction and provide more biologically meaningful explanations compared to conventional machine learning models (e.g., Random Forest, XGBoost). By explicitly modeling the gene-to-pathway hierarchy using KEGG pathways, we attempt to overcome the "black box" nature of standard MLPs while maintaining predictive performance.

## 2. Introduction
Drug response prediction is a critical component of precision oncology. While large-scale datasets like GDSC provide molecular profiles (gene expression, mutations) and drug response metrics (IC50, AUC), mapping tens of thousands of features to a drug response often leads to overfitting and lack of interpretability.

## 3. Methodology
### 3.1 Dataset & Preprocessing
* **Source:** Genomics of Drug Sensitivity in Cancer (GDSC)
* **Features:** Gene expression (highly variable features selected via variance threshold) and drug representation (Morgan Fingerprints via RDKit).
* **Validation:** Leakage-safe, cell-line level splits.

### 3.2 Baseline Models
* Mean/Median baseline
* Ridge Regression
* Random Forest
* XGBoost
* Standard MLP (PyTorch)

### 3.3 Biologically-Informed Neural Network (BINN)
We designed a custom PyTorch architecture containing a `PathwayLayer`. The weight matrix of this layer is masked by a binary adjacency matrix derived from KEGG pathway mapping, enforcing that genes only connect to the pathways they biologically belong to.

### 3.4 Explainability
* **Tree Models:** TreeSHAP
* **Neural Networks:** Integrated Gradients (Captum)
Gene-level attributions were aggregated to pathway-level importance scores.

## 4. Results (Placeholder)
* **Experiment A (Model Comparison):** [Insert table comparing MAE, RMSE, Pearson across models]
* **Experiment B (Ablation):** [Insert comparison of standard MLP vs. Pathway-informed BINN]
* **Experiment C (Interpretability):** [Insert SHAP/Integrated Gradients analysis for a known drug-cell line pair, e.g., Erlotinib on A549]

## 5. Discussion
[Discuss whether biological structure improved predictive performance or solely interpretability. Highlight the value of the RAG explanation layer.]

## 6. Conclusion
[Summarize findings regarding the hypothesis.]
