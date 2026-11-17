# OncoPredict

Explainable & Biologically-Informed Cancer Drug Response Prediction

## Objective
Build a machine-learning system that predicts the response of a cancer cell line to a candidate drug using molecular features such as gene expression and mutations. 

*Research Question*: Can biologically informed neural networks improve cancer drug-response prediction and provide more biologically meaningful explanations than conventional machine-learning models?

**Disclaimer**: This is a research/educational system and must NOT present predictions as clinical recommendations, diagnoses, or treatment decisions.

## Project Structure
- `data/`
  - `raw/`: Raw data downloaded from GDSC/DepMap.
  - `processed/`: Cleaned and preprocessed datasets.
  - `metadata/`: Information about datasets, features, and dictionaries.
- `notebooks/`: Jupyter notebooks for data exploration and initial model building.
- `src/`: Source code for the pipeline.
- `frontend/`: React + TypeScript dashboard.
- `experiments/`: Experiment logs and results.
- `configs/`: Configuration files for models and processing.
- `tests/`: Unit tests.

## Setup Instructions
1. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Download data (Instructions in Phase 1).

## Phases
Phase 1: Data acquisition + exploration.
... (See Development Order)
