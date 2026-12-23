Here is a practical roadmap of upgrades that would take **OncoPredict** from a solid research prototype to a much stronger ML + precision oncology platform, ordered by impact:

---

### 1. Machine Learning & AI Model Upgrades
* **Graph Neural Network (GNN) for Drugs + Cross-Attention**:
  Right now drugs are encoded as static 512-bit Morgan fingerprints. Replacing (or augmenting) that branch with a **GNN (GIN/GAT)** over RDKit atom/bond graphs—paired with **cross-attention** between drug embeddings and your 24 KEGG pathway nodes—lets the model learn *which chemical substructures* target *which biological pathways*, and improves generalization to novel/unseen drugs.
* **Multi-Omics Fusion (Mutations + CNV + RNA-seq)**:
  RNA-seq TPM alone misses critical driver mutations (e.g., `BRAF V600E` for Dabrafenib, `EGFR` exon 19/L858R for Erlotinib/Osimertinib, `KRAS G12C`). Adding somatic mutation & copy-number features from DepMap/GDSC will noticeably improve **within-drug** sensitivity ranking.
* **Per-Drug Ranking Loss & Cold-Drug Evaluation**:
  Currently the pipeline evaluates cell-line-disjoint splits (`R² = 0.7516`, `Pearson = 0.8693`). Adding:
  1. **Per-drug Pearson/Spearman** (how well the model ranks cell lines *for the same drug*),
  2. **Cold-drug splits** (testing on completely unseen drugs), and
  3. A **combined MSE + Pairwise/ListNet ranking loss**
  prevents the model from relying too heavily on global drug averages.
* **Deep Ensemble + Conformal Prediction Intervals**:
  Instead of single-model MC Dropout, train a 5-seed BINN ensemble and calibrate **conformal prediction intervals** (e.g., `LN_IC50 = 2.15 ± 1.1` at 90% coverage) so uncertainty is statistically calibrated.

---

### 2. Explainability & "AI Research Assistant" Layer
* **RAG / LLM Mechanistic Explainer**:
  `experiments/Research_Report_Template.md` already mentions a RAG explanation layer—you can add a `/explain` endpoint that takes the predicted `LN_IC50`, Z-score, top Integrated Gradients genes, and active KEGG pathways and generates a concise mechanistic hypothesis grounded in KEGG pathway definitions and GDSC2 target metadata.
* **In-Silico "What-If" Gene Perturbation Simulator**:
  Add interactive sliders in the UI for top contributing genes (e.g., knock down `EGFR` expression from `Z = +2.0` to `-2.0`) and re-run inference live to visualize how resistance/sensitivity shifts.
* **Gene × Pathway Attribution Heatmap**:
  Visualize how the top genes flow into the 24 KEGG pathways rather than showing two separate bar lists.

---

### 3. High-Value Web App Features
* **"Screen All Drugs" / Drug Repurposing Mode**:
  Pick one cell line (e.g., `A549`) and score all `234` GDSC2 drugs in a single batch (~50ms), returning a ranked table of the top sensitive candidates by Z-score.
* **Custom Expression CSV Upload**:
  Allow uploading a custom RNA-seq profile (matching the `800` KEGG gene symbols) so researchers can test samples outside the `1,898` preloaded cell lines.
* **2D Chemical Structure Rendering**:
  Render the drug's 2D structure (via RDKit SVG endpoint or `smiles-drawer` in React) right inside the prediction card.

---

### 4. Engineering & MLOps Polish
* **Config-Driven Experiments (`configs/`)**: Move hyperparameters (`num_genes`, `n_bits`, `hidden_dim`, `epochs`) into a YAML config and log ablations (MLP vs BINN, 800 vs 1,861 genes, TPM vs counts) to MLflow or JSON reports.
* **Dockerized Setup (`Dockerfile` + `docker-compose.yml`)**: One-command startup for FastAPI + Vite/Nginx so anyone cloning `ONCO-PROJECT` doesn't hit `.venv` vs global Python issues.
* **Biological Sanity Tests (`tests/`)**: Add tests asserting `PathwayLayer` masked weights stay strictly zero for non-member genes (`(layer.weight * (1 - mask)).abs().sum() == 0`) and zero cell-line leakage between splits.

---

If you want to build any of these next, **Drug Repurposing Mode ("rank all 234 drugs for a cell line")**, **In-Silico Gene Perturbation sliders**, or **Multi-Omics / Per-Drug Ranking Loss** are the fastest high-impact wins. Which one do you want to tackle?

