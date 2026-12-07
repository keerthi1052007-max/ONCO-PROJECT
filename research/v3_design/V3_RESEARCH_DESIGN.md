# OncoPredict V3 — Scientific Research Design

**Status:** Research & Experimental Design Blueprint (Read-Only Planning; No Implementation or Training Executed)  
**Baseline Reference:** OncoPredict V2 (`experiments/v2/runs/v2_20261206_215714`, Git Commit `d4687ee0fced0b9c7cb499528a68b8db9c6cdac1`)  
**Target Target Variable:** `LN_IC50` (natural-log half-maximal inhibitory concentration in GDSC2)  
**Disclaimer:** Pre-clinical precision-oncology research and educational evaluation on GDSC2 and Cell Model Passports cancer cell lines. Not for clinical decision-making.

---

## 1. Project Context

OncoPredict is a pre-clinical cancer drug-response prediction platform built on **GDSC2** pharmacological screens (`242,036` raw records; `234` mapped compounds with valid SMILES) and **Cell Model Passports** multi-omics profiles (`944` matched cancer cell lines).

The completed V1 and V2 baselines evaluate three model families—**Ridge Regression** (`alpha = 100.0`), **Expression MLP** (`256 -> 128 -> 1`), and **Cross-Attention Biologically-Informed Neural Network (BINN)** (`24` KEGG pathways with `4`-head Drug-to-Pathway `MultiheadAttention`, `hidden_dim = 256`)—across four modality configurations (`A_rna_drug`, `B_rna_cnv_drug`, `C_rna_mut_drug`, `D_rna_mut_cnv_drug`) and three random seeds (`[42, 43, 44]`). Drug chemistry is represented by `512`-bit RDKit Morgan fingerprints (`radius = 2`).

V1 and V2 are frozen, audited baselines and must remain completely unchanged. V3 is designed to address V2's specific scientific and methodological limitations: within-drug cell-line ranking, cold-drug (unseen scaffold) generalization, independent and cluster-aware conformal calibration, learned molecular graph representations, and controlled multi-omics fusion.

---

## 2. V2 Findings and Limitations

### 2.1 Verified V2 Benchmark Results

From `research/v2_final_audit/V2_Scientific_Validation_Report.md` (Mean ± Std across seeds `[42, 43, 44]` on `28,737` observed test pairs):

| Modality | Model | MAE ↓ | RMSE ↓ | R² ↑ | Pearson r ↑ | Spearman ρ ↑ | Per-Drug r ↑ | Per-Drug ρ ↑ | 90% Conformal Coverage (Width ±q) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: RNA + Drug** (`1,312` dims) | Ridge | 1.5458 ± 0.0000 | 1.9672 ± 0.0000 | 0.5008 ± 0.0000 | 0.7592 ± 0.0000 | 0.6856 ± 0.0000 | 0.2416 ± 0.0000 | 0.2063 ± 0.0000 | 88.73% (±3.0892) |
| | MLP | 1.0464 ± 0.0086 | 1.3612 ± 0.0079 | 0.7610 ± 0.0028 | 0.8756 ± 0.0018 | 0.8278 ± 0.0040 | 0.4869 ± 0.0080 | 0.4625 ± 0.0104 | 89.84% (±2.1624) |
| | BINN | 1.0465 ± 0.0054 | 1.3971 ± 0.0079 | 0.7482 ± 0.0029 | 0.8672 ± 0.0013 | 0.8159 ± 0.0012 | 0.4320 ± 0.0054 | 0.4148 ± 0.0003 | 88.42% (±2.1247) |
| **B: RNA + CNV + Drug** (`1,513` dims) | Ridge | 1.2779 ± 0.0000 | 1.6452 ± 0.0000 | 0.6509 ± 0.0000 | 0.8204 ± 0.0000 | 0.7579 ± 0.0000 | 0.3414 ± 0.0000 | 0.3101 ± 0.0000 | 89.48% (±2.6216) |
| | MLP | 1.0593 ± 0.0067 | 1.3753 ± 0.0093 | 0.7560 ± 0.0033 | 0.8745 ± 0.0011 | 0.8274 ± 0.0011 | 0.4855 ± 0.0023 | 0.4667 ± 0.0037 | 89.88% (±2.1896) |
| | BINN | 1.0096 ± 0.0109 | 1.3463 ± 0.0123 | 0.7662 ± 0.0043 | 0.8772 ± 0.0008 | 0.8298 ± 0.0027 | 0.4703 ± 0.0082 | 0.4520 ± 0.0102 | 89.11% (±2.1034) |
| **C: RNA + Mut + Drug** (`1,617` dims) | Ridge | 1.4089 ± 0.0000 | 1.7881 ± 0.0000 | 0.5876 ± 0.0000 | 0.7920 ± 0.0000 | 0.7186 ± 0.0000 | 0.2810 ± 0.0000 | 0.2364 ± 0.0000 | 89.94% (±2.9126) |
| | MLP | 1.0560 ± 0.0031 | 1.3687 ± 0.0035 | 0.7584 ± 0.0013 | 0.8778 ± 0.0008 | 0.8307 ± 0.0011 | **0.4950 ± 0.0045** | 0.4686 ± 0.0044 | 89.54% (±2.1530) |
| | BINN | 1.0373 ± 0.0136 | 1.3812 ± 0.0133 | 0.7539 ± 0.0047 | 0.8698 ± 0.0033 | 0.8173 ± 0.0049 | 0.4418 ± 0.0159 | 0.4156 ± 0.0191 | 88.65% (±2.1327) |
| **D: Full Multi-Omics** (`1,818` dims) | Ridge | 1.2544 ± 0.0000 | 1.6166 ± 0.0000 | 0.6629 ± 0.0000 | 0.8251 ± 0.0000 | 0.7631 ± 0.0000 | 0.3453 ± 0.0000 | 0.3124 ± 0.0000 | 89.77% (±2.5943) |
| | MLP | 1.0601 ± 0.0196 | 1.3740 ± 0.0227 | 0.7565 ± 0.0081 | 0.8751 ± 0.0042 | 0.8267 ± 0.0043 | 0.4841 ± 0.0161 | **0.4690 ± 0.0105** | **90.02%** (±2.1949) |
| | **BINN** | **1.0065 ± 0.0029** | **1.3431 ± 0.0016** | **0.7673 ± 0.0006** | **0.8781 ± 0.0007** | **0.8300 ± 0.0006** | 0.4738 ± 0.0079 | 0.4600 ± 0.0040 | 88.80% (**±2.0806**) |

**Key Verified Observations:**
* **Global vs. Within-Drug Divergence:** Global Pearson correlations (`0.7592–0.8781`) are substantially higher than mean within-drug Pearson correlations (`0.2416–0.4950`), because global correlation captures large inter-drug `LN_IC50` baseline differences, whereas within-drug correlation measures cell-line sensitivity stratification for a single compound.
* **Architecture & Modality Behavior:** `D` BINN achieved the strongest global `MAE` (`1.0065 ± 0.0029`), `RMSE` (`1.3431 ± 0.0016`), `R²` (`0.7673 ± 0.0006`), `Pearson` (`0.8781 ± 0.0007`), and narrowest 90% conformal interval (`±2.0806`), improving monotonically as modalities were added (`R²: 0.7482 → 0.7539 / 0.7662 → 0.7673`). Conversely, `MLP` did not improve in global `R²` with added omics (`0.7610 → 0.7565`), yet `C` MLP achieved the highest mean per-drug Pearson (`0.4950 ± 0.0045` vs. `0.4738 ± 0.0079` for `D` BINN).
* **Reproducibility & Checkpoint Integrity:** All `84` run files (`57,232,796` bytes) and `36` checkpoints matched SHA-256 hashes with `0.0` metric recalculation discrepancy. Split cell lines (`660` train / `142` val / `142` test) had `0` overlap.

### 2.2 Methodological Findings from Follow-Up Review

1. **Global RNA Preprocessing (`preprocessing_provenance.md` — Verdict: PASS with note):**
   * *Verified Fact:* `src/data/preprocessing.py:80` ran `df.dropna(axis=1)` across all `1,898` cell lines in `rnaseq_merged_rsem_tpm_20260323.csv` before splitting, removing `1` gene (`C8orf44-SGK3`, `1,862 → 1,861`). No drug-response labels (`LN_IC50`) were accessed. Independent train-only `dropna(axis=1)` on `train_sids` (`660` cell lines) dropped the exact same gene and produced the exact same `800` top-variance genes (`0` symmetric difference).
   * *Methodological Concern:* Even though zero feature-selection difference occurred empirically here, performing `dropna(axis=1)` prior to splitting is formally transductive in pipeline structure; on sparser datasets or different splits, missingness patterns in validation/test samples could alter candidate gene sets. V3 must move `NaN` filtering strictly inside the training partition.

2. **Mutation & CNV Feature Reconstruction (`mutation_cnv_verification.csv` — Verdict: PASS):**
   * *Verified Fact:* Independent reconstruction from raw CSVs + `train_sids` matched `features/mut_cols.json` (`305/305`), `features/cnv_cols.json` (`201/201`), and `features/scaler_params.npz` (`max_abs_error = 0.000e+00` for `mut_count_mean`, `mut_count_scale`, `cnv_mean`, and `cnv_scale`). VAFs remained unscaled in `[0, 1]`, and missing profiles (`18/944` mutation, `7/944` CNV) were tracked with `HAS_*_PROFILE = 0.0` and `0.0` neutral imputation.
   * *What This Establishes:* V2's train-only multi-omics preprocessing is 100% deterministic, reproducible, and free of validation/test scaler leakage.

3. **Conformal Calibration (`conformal_methodology_review.md` — Verdict: QUALIFIED):**
   * *Methodological Weakness:* In `run_v2.py` (`lines 378, 402, 431-433`), the exact same `142` `val_sids` (`28,467` pairs) used for `ReduceLROnPlateau` and early stopping (`train_mlp_v2`, `train_binn_v2`) were reused to compute `val_residuals` and `q_alpha`. Furthermore, `calibrate_and_evaluate_conformal` pooled all `28,467` `(cell_line, drug)` residuals into a single homoscedastic quantile, treating observations within a cell line (or drug) as independent.
   * *Empirical Coverage vs. Formal Guarantee:* On `D` BINN (`seed_42`, `q_alpha = 2.0806`), per-cell-line test coverage varied from `22.9%` to `100.0%` (`std = 0.103`), and per-drug coverage varied from `52.5%` to `100.0%` (`std = 0.089`). Therefore, V2's `88.42%–90.02%` coverage is an **empirical marginal result** on observed GDSC2 pairs, **not** a formal finite-sample 90% coverage guarantee.

4. **Test-Pair Completeness (`test_pair_count_audit.csv` — Verdict: QUALIFIED wording):**
   * *Verified Fact:* `28,737` is the number of **observed** GDSC2 response pairs across `142` test cell lines and `234` drugs (`86.48%` of the `142 × 234 = 33,228` complete matrix; `4,491` unmeasured combinations). Observed pairs range from `14` to `234` per test cell line (median `218`, mean `202.37`) and `34` to `142` per drug (median `137`, mean `122.81`).
   * *Implications:* Unweighted pair-level metrics over-weight well-screened cell lines/drugs, whereas unweighted macro per-drug metrics weight a `34`-sample drug equally to a `142`-sample drug.

### 2.3 Epistemic Classification of V2 Claims

| Category | Claims |
| :--- | :--- |
| **Verified Results** | `D` BINN (`R² = 0.7673 ± 0.0006`) > `A` BINN (`0.7482 ± 0.0029`) on global test metrics; `C` MLP (`0.4950 ± 0.0045`) > `D` BINN (`0.4738 ± 0.0079`) on mean per-drug Pearson; `0` train/val/test cell-line overlap; `0.000e+00` scaler reconstruction error. |
| **Methodological Weaknesses** | Pre-split global RNA `dropna(axis=1)` (zero empirical impact here); validation reuse for early stopping + conformal calibration; pooled homoscedastic conformal quantiles ignoring cell-line/drug clustering; no cold-drug split; `n = 3` seeds insufficient for formal significance tests; cross-drug random permutation ranking loss in V2 (`run_v2.py:186`). |
| **Plausible Explanations** | V2 BINN's lower per-drug Pearson relative to MLP (`0.4738` vs `0.4950`) is plausibly caused by `run_v2.py:186` computing pairwise ranking loss over `torch.randperm(batch_size)` across *different drugs* rather than *within the same drug*, plus pathway bottleneck regularization (`800 → 24`). |
| **Unverified Hypotheses** | Whether within-drug pairwise ranking loss improves BINN's per-drug Pearson above `0.50`; whether GNNs outperform 512-bit Morgan fingerprints on `234` drugs; whether `D` BINN generalizes to unseen chemical scaffolds. |

---

## 3. V3 Research Objectives

### Objective A — Improve Within-Drug Ranking

#### Scientific Problem & V2 Diagnosis
Global regression (`MSE`) minimizes squared errors dominated by inter-drug potency variance (`LN_IC50` spans roughly `-8` to `+10` across drugs), whereas precision-oncology stratification requires ordering cell lines **within a single drug** (`c_i` vs. `c_j` for fixed `d`). Inspection of `experiments/v2/run_v2.py:185-188` reveals that V2 computed `rank_loss` using `perm = torch.randperm(preds.size(0))` over random mini-batches—comparing `(c_i, d_A)` against `(c_j, d_B)` across *different* drugs.

#### Mathematical Formulation
For a drug $d$, let $\mathcal{P}_d = \{(i, j) : d_i = d_j = d,\; |y_i - y_j| > \delta_{\text{tie}}\}$ be valid cell-line pairs sharing drug $d$, where $\delta_{\text{tie}} \ge 0$ filters measurement noise/near-ties (candidate grid: $\delta_{\text{tie}} \in \{0.0, 0.25, 0.50\}$ in `LN_IC50` units). Define the combined objective:
$$\mathcal{L}(\theta) = \mathcal{L}_{\text{reg}}(y, \hat{y}) + \lambda_{\text{rank}} \cdot \mathcal{L}_{\text{within-drug}}(y, \hat{y}; \mathcal{P})$$
where $\mathcal{L}_{\text{reg}}$ is MSE (or Huber/Smooth-L1).

1. **Primary Ranking Objective — Drug-Normalized RankNet Logistic Pairwise Loss:**
   Ranking losses are aggregated **within each drug first**, and then averaged uniformly across drugs $D_{\text{batch}}$ present in the mini-batch (preventing drugs with more observed pairs from dominating the gradient):
   $$\mathcal{L}_{\text{within-drug}} = \frac{1}{|D_{\text{batch}}|} \sum_{d \in D_{\text{batch}}} \frac{1}{|\mathcal{P}_d|} \sum_{(i,j)\in\mathcal{P}_d} \log\Big(1 + \exp\big(-\tau \cdot \text{sign}(y_i - y_j)(\hat{y}_i - \hat{y}_j)\big)\Big)$$
   with temperature $\tau > 0$ (candidate $\tau \in \{1.0, 2.0\}$).
2. **Secondary Ablated Variant — Drug-Normalized Smooth-L1 Difference Alignment:**
   Evaluated only as an ablation against RankNet to test whether magnitude-preserving pairwise differences outperform pure ordinal logistic ranking:
   $$\mathcal{L}_{\text{diff}} = \frac{1}{|D_{\text{batch}}|} \sum_{d \in D_{\text{batch}}} \frac{1}{|\mathcal{P}_d|} \sum_{(i,j)\in\mathcal{P}_d} \text{SmoothL1}\big((\hat{y}_i - \hat{y}_j) - (y_i - y_j)\big)$$

#### Sampling, Batching, and Hypothesis Testing
* **Drug-Grouped Batch Construction:** Construct each mini-batch by sampling $K$ drugs (e.g., $K = 16$) and $M$ observed cell lines per drug (e.g., $M = 32$, batch size $\le 512$), naturally ignoring missing `(cell_line, drug)` pairs while guaranteeing $\binom{M}{2}$ same-drug pairs per drug without cross-drug comparisons.
* **Auxiliary vs. Standalone Variant:** Evaluate within-drug ranking as an **auxiliary objective** ($\lambda_{\text{rank}} \in \{0.0, 0.25, 0.5, 1.0\}$) tuned strictly on `val_sids` using a composite validation criterion (e.g., `val_per_drug_pearson` subject to `val_RMSE` degradation $\le 0.03$), alongside a $\lambda_{\text{rank}} = 0.0$ regression-only BINN control.
* **Falsifiable Hypothesis:** *Hypothesis H3-A:* Replacing cross-drug `randperm` with within-drug paired batching increases BINN mean per-drug Pearson over V2 `D` BINN (`0.4738`) without degrading global `R²` (`0.7673`). We do not assume improvement a priori; if $\lambda_{\text{rank}} > 0$ degrades `MAE/RMSE` or conformal calibration width disproportionately, $\lambda_{\text{rank}} = 0$ is retained.

---

### Objective B — Cold-Drug Generalization

#### Scaffold Splitting Design
1. **Bemis–Murcko Scaffold Extraction:** Canonicalize each compound's SMILES via RDKit (`MolFromSmiles` -> salt stripping / largest fragment -> `MurckoScaffold.GetScaffoldForMol` -> canonical SMILES). Compounds with no ring system (acyclic scaffolds) are grouped into a dedicated `"ACYCLIC"` group or hashed by generic molecular framework; invalid/missing SMILES are excluded from scaffold training and audited separately.
2. **Group-Level Partitioning:** Group all `234` GDSC2 drugs by unique Bemis–Murcko scaffold ID so that **zero scaffolds overlap** across Train, Validation, Calibration, and Test partitions. Drugs sharing the same scaffold are assigned to the same partition.
3. **Empirical Feasibility Audit Before Balancing:** Because Bemis–Murcko scaffold group sizes are often heavy-tailed (and `234` compounds may yield skewed scaffold clusters or acyclic singletons), V3 **must not assume** arbitrary fixed-percentage balancing (e.g., $\pm 3\%$) is achievable. Phase 0 must first empirically audit the `234` compounds to measure unique scaffold counts, group size distributions, acyclic compound counts, and observed response coverage per scaffold, and only then select feasible greedy bin-packing / `StratifiedGroupKFold` split tolerances.

#### Benchmark Hierarchy
* **Primary V3 Benchmark 1 (Cell-Line Generalization, Known Drugs):** Unseen cell lines × `234` known GDSC2 drugs (direct upgrade of V2 with 4-way split for Objective A, C, E).
* **Primary V3 Benchmark 2 (Cold-Drug Scaffold Split, Known Cell Lines):** Unseen drug scaffolds × known cell lines—isolates chemical generalization (Objective B & D).
* **Secondary V3 Benchmark 3 (Joint Unseen Cell Lines × Unseen Drug Scaffolds):** Hardest out-of-distribution regime, testing simultaneous biological and chemical extrapolation.
* **Caveat:** Scaffold separation reduces structural memorization of close analogues, but **does not guarantee generalization** to every chemically novel mechanism of action or distinct pharmacophore.

---

### Objective C — Improve Conformal Calibration

#### Strict 4-Way Data Separation
V3 must separate cell lines (and/or scaffolds) into four strictly disjoint sets:
1. **Training Set:** Feature selection, scaling, imputation, and model parameter fitting.
2. **Validation Set:** Early stopping, learning-rate scheduling, and hyperparameter selection (`λ_rank`, `τ`, dropout, fusion).
3. **Independent Calibration Set:** Strictly frozen model weights; zero influence on architecture, early stopping, or hyperparameters.
4. **Final Test Set:** Held-out evaluation only.

#### Coverage Targets & Intended Statistical Target
Because `(cell_line, drug)` observations are clustered and incomplete (`86.48%` observed in V2), V3 explicitly distinguishes three coverage definitions:
1. **Pair-Level Marginal Coverage:** $\mathbb{P}(Y_{c,d} \in \hat{C}(X_{c,d})) \approx 1 - \alpha$ averaged uniformly over all observed `(cell_line, drug)` pairs (over-weights densely screened cell lines/drugs).
2. **Cell-Line-Level Expected vs. Simultaneous Coverage:**
   * *Cell-line-conditional expected coverage:* $\mathbb{E}_{c}[\frac{1}{|D_c|}\sum_{d \in D_c}\mathbb{I}(Y_{c,d} \in \hat{C}(X_{c,d}))] \approx 1 - \alpha$, giving equal weight to each unseen cell line.
   * *Cell-line-level simultaneous coverage:* $\mathbb{P}(\forall d \in D_c,\; Y_{c,d} \in \hat{C}(X_{c,d})) \ge 1 - \alpha$, which requires bounding the *maximum* residual per cell line ($\max_{d \in D_c} |y_{c,d} - \hat{y}_{c,d}|$) and yields much wider intervals.
3. **Drug-Level Conditional Coverage:** $\mathbb{P}(Y_{c,d} \in \hat{C}(X_{c,d}) \mid D = d) \approx 1 - \alpha$ for each drug $d$.

**Intended V3 Statistical Target:** V3 targets **cell-line-conditional expected coverage** (equal weight per unseen cell line) alongside **drug-level empirical coverage** (`~90%` median across drugs), while reporting pair-level marginal coverage and interval width as diagnostics.

#### Candidate Calibration Methods
1. **Cluster-Weighted / Subsampled Split Conformal (Primary Cell-Line-Exchangeable Baseline):** To satisfy cell-line exchangeability despite ~200 drugs per cell line, compute either (a) inverse-cluster-size weighted quantile ($w_{c,d} = 1/|D_c|$ on independent calibration set $\mathcal{C}$), or (b) repeated cell-line subsampling ($B = 200$ draws of 1 random drug per calibration cell line).
2. **Drug-Normalized Residual Calibration (Recommended Primary for Known Drugs):** Estimate per-drug scale $\hat{\sigma}_d$ on validation residuals (with empirical Bayes shrinkage toward $\hat{\sigma}_{\text{global}}$ for sparse drugs) and calibrate $s_{c,d} = |y_{c,d} - \hat{y}_{c,d}| / \hat{\sigma}_d$ on $\mathcal{C}$ using cluster-weighted quantiles ($w_{c,d} = 1/|D_c|$), yielding adaptive half-widths $q_\alpha \cdot \hat{\sigma}_d$.
3. **Drug-Wise Mondrian Conformal (Secondary Comparison):** Compute drug-specific quantiles $q_{\alpha, d}$ for drugs with $n_{\text{cal}, d} \ge 20$ (finite-sample resolution constraint: for $\alpha = 0.10$, $n < 10$ cannot yield a meaningful $90\%$ empirical quantile), falling back to global or scaffold-pooled quantiles for sparse drugs.

#### Assumptions & Limitations
* *Known-Drug Split:* Cell-line-disjoint 4-way split satisfies **cell-line exchangeability** under cluster-weighted or 1-drug-per-cell-line subsampling **only if** missingness in the `(cell_line, drug)` matrix is independent of residual magnitude (Missing At Random given cell line/drug); non-random screening missingness or pair-level pooling weakens formal guarantees.
* *Cold-Drug Split:* Drug scaffolds in test are **not** exchangeable with training/calibration drugs under scaffold shift; therefore, conformal coverage on unseen scaffolds must be reported strictly as an **empirical OOD diagnostic**, with no formal finite-sample guarantee claimed.

---

### Objective D — Molecular GNN Drug Representation

#### Candidate Architectures & Preprocessing
* **Graph Construction:** RDKit standardization (desalting, charge neutralization, canonical SMILES, deduplication check across `234` drugs). Atom features (atomic number, degree, formal charge, hybridization, aromaticity, implicit H, chirality) and bond features (bond type, conjugation, ring membership, stereochemistry).
* **Candidate Encoders:**
  * **GIN (Graph Isomorphism Network)** with edge attributes (`GINEConv`, Xu et al., 2019) + global mean/max pooling (`3` message-passing layers, `hidden_dim = 128`).
  * **GATv2 / MPNN** as lightweight alternatives.
* **Three Drug-Encoder Strategies to Compare:**
  1. **Morgan Fingerprint Only (`512`-bit ECFP4):** V2 baseline.
  2. **GNN Only:** Learned molecular graph embedding (`128`-dim).
  3. **Hybrid Morgan Fingerprint + GNN:** Concatenated or gated projection of `512`-bit FP + `128`-dim GNN embedding.

#### Critical Feasibility & Overfitting Assessment
With only **`234` unique drugs** in GDSC2 (and even fewer in cold-drug training partitions, e.g., ~140–165 drugs), high-capacity GNNs face **severe chemical overfitting risk** and high variance across seeds. Furthermore, graph batching requires PyTorch Geometric (`torch_geometric`) or custom padded adjacency batching, increasing GPU memory and wall-clock runtime. Therefore, **a GNN is NOT assumed to outperform ECFP4 fingerprints**; it is justified only as a controlled hypothesis test on the **Cold-Drug Scaffold Benchmark**, using compact `2–3` layer `GINEConv` (`~50K–150K` parameters) with strong weight decay and dropout, and evaluated directly against `512`-bit Morgan FP under identical splits.

---

### Objective E — Improve Multi-Omics Fusion

#### Candidate Mechanisms & Confound Controls
V2 BINN uses late concatenation of `[gp, attended, dp, omics_emb]` (`512` dims for `B/C/D`, `384` dims for `A`). V3 will evaluate:
1. **Modality-Specific Encoders & Normalization:** Retain `[0, 1]` unscaled VAFs for mutations, train-only `StandardScaler` for RNA-seq (`800` genes) and CNV (`200` genes), and explicit missingness flags (`HAS_MUTATION_PROFILE`, `HAS_CNV_PROFILE`).
2. **Fusion Variants:**
   * *V2 Concatenation Baseline* (`[gp, attended, dp, omics_emb]`).
   * *Gated Multimodal Unit (GMU) / Gated Fusion:* Learnable sigmoid gates $\mathbf{z}_m = \sigma(W_m [\mathbf{h}_{\text{rna}}, \mathbf{h}_{\text{mut}}, \mathbf{h}_{\text{cnv}}, \mathbf{h}_{\text{drug}}])$ dynamically weighting omics modalities per sample (especially when `HAS_*_PROFILE == 0`).
   * *Cross-Modal Drug-to-Omics Attention:* Extending drug query attention beyond the `24` KEGG RNA pathway tokens to include mutation/CNV summary tokens.
3. **Modality Dropout:** Randomly zeroing mutation or CNV embeddings (`p_drop = 0.15`) during training to improve robustness to missing profiles (`18/944` mutation, `7/944` CNV).
4. **Controlling for Parameter Count:** To ensure gains do not come merely from extra parameters, match total trainable parameter counts ($\pm 5\%$) across fusion variants by adjusting hidden widths in the prediction head, and train under identical batch size, learning rate, seeds, and early-stopping budgets.

---

## 4. Proposed V3 Experimental Architecture

```mermaid
flowchart TD
    subgraph Split["Leakage-Free 4-Way Split (Cell-Line &/or Scaffold Disjoint)"]
        TR["Train Partition<br/>(Feature Selection, Scalers, Weights)"]
        VA["Validation Partition<br/>(Early Stopping, LR, Hyperparams)"]
        CA["Calibration Partition<br/>(Frozen Model Residuals Only)"]
        TE["Test Partition<br/>(Final Held-Out Evaluation)"]
    end

    subgraph Encoders["Modular Encoders"]
        RNA["RNA-seq (800 KEGG genes)<br/>V2 PathwayLayer (24) + Tokens"]
        MUT["Mutations (305 dims, VAF in [0,1])<br/>+ HAS_MUTATION_PROFILE"]
        CNV["CNV (201 dims, log2 CN/2)<br/>+ HAS_CNV_PROFILE"]
        DRUG["Drug Encoder Variant:<br/>(1) 512-bit Morgan FP | (2) GINEConv | (3) Hybrid"]
    end

    subgraph Fusion["Fusion & Objective"]
        FUS["Fusion Module:<br/>V2 Concat | Gated (GMU) | Drug-Omics Cross-Attn"]
        HEAD["Prediction Head -> LN_IC50"]
        LOSS["Objective:<br/>MSE + lambda * Within-Drug Ranking Loss"]
    end

    TR --> Encoders --> FUS --> HEAD --> LOSS
    VA -.->|"Model Selection"| HEAD
    HEAD -->|"Frozen Predictions"| CA -->|"Split / Drug-Norm / Cluster Conformal"| TE
```

* **Unchanged V2 Components:** `src/models/biological_nn.py` (`PathwayLayer`, `BiologicallyInformedNN`), `src/models/mlp.py`, and all `experiments/v2/` scripts remain untouched. V3 variants will be implemented in an isolated `experiments/v3/` module (when implementation is later approved) wrapping or subclassing the V2 modules.

---

## 5. Data Splitting and Leakage Prevention

### 5.1 Four-Way Partition Rules

| Partition | Purpose | Allowed Operations | Forbidden Operations |
| :--- | :--- | :--- | :--- |
| **Train** | Model training & preprocessing fitting | `dropna(axis=1)` gene availability filtering; top-variance RNA (`800`), top-count Mut (`150`), top-variance CNV (`200`) selection; `StandardScaler` fitting; RDKit standardization; model weight updates | Using Val, Cal, or Test labels/features for selection or scaling |
| **Validation** | Model selection & tuning | Forward inference; `ReduceLROnPlateau`; early stopping; selecting `λ_rank`, `τ`, dropout, fusion architecture | Fitting scalers/feature selectors; gradient updates; conformal quantile estimation |
| **Calibration** | Uncertainty quantification | Frozen-model forward pass; computing residuals; fitting `q_alpha`, drug-scale `σ_d`, or Mondrian quantiles | Any gradient updates, early stopping, hyperparameter tuning, or architecture selection |
| **Test** | Final evaluation | Single frozen-model inference pass; computing metrics, intervals, and cluster-bootstrap CIs | Any feedback into training, tuning, or calibration |

### 5.2 Benchmark Partitioning Strategy
* **Benchmark 1 (Known-Drug Cell-Line Generalization):** `944` cell lines split **60% Train (`566`) / 12.5% Validation (`118`) / 12.5% Calibration (`118`) / 15% Test (`142`)**, preserving the exact V2 `142` test cell lines if backward comparability with V2 is desired, or using a clean stratified 4-way split (`random_state = 42`).
* **Benchmark 2 (Cold-Drug Scaffold Generalization):** `234` drugs grouped by Bemis–Murcko scaffold into **~60% Train / ~12.5% Val / ~12.5% Cal / ~15% Test scaffolds** (known cell lines).
* **Benchmark 3 (Joint Cold-Cell × Cold-Drug, Secondary):** Intersection of held-out test cell lines and held-out test drug scaffolds.

---

## 6. Baselines and Ablation Studies

To avoid combinatorial explosion, V3 uses a **focused, hypothesis-driven matrix** (`5` seeds `[42, 43, 44, 45, 46]` for deep models):

| Exp ID | Benchmark | Drug Encoder | Omics Config | Fusion / Loss | Baseline Compared Against | Primary Scientific Question |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **E1** | Cell-Line (4-way) | Morgan FP | A, B, C, D | Ridge, MLP, V2 BINN (`λ=0`) | V2 Baseline | Quantify impact of 4-way split & train-only `dropna` |
| **E2** | Cell-Line (4-way) | Morgan FP | D (Full) | V2 BINN + Within-Drug Rank (`λ > 0`) | E1 `D` BINN (`λ=0`) & `C` MLP | Does within-drug ranking raise Per-Drug `r` above `0.4950` without hurting `R²`? |
| **E3** | Cell-Line (4-way) | Morgan FP | A, B, C, D | Gated Fusion (GMU) & Modality Dropout | E1/E2 Capacity-Matched BINN | Does gated fusion + modality dropout improve multi-omics robustness? |
| **E4** | Cold-Drug Scaffold | Morgan FP vs GINEConv vs Hybrid | D (Full) | Best BINN from E2/E3 | Morgan FP `D` BINN & Ridge | Does a GNN or Hybrid encoder beat ECFP4 on unseen scaffolds? |
| **E5** | Joint Cold-Cell × Scaffold | Best from E4 | D (Full) | Best from E2/E3 | Ridge & Morgan FP MLP | Performance & calibration limits under simultaneous biological + chemical shift |

---

## 7. Evaluation Protocol

1. **Global Regression (Observed Pairs):** `MAE`, `RMSE`, `R²`, `Pearson r`, `Spearman ρ` (comparable to V2, explicitly labeled as observed-pair metrics).
2. **Within-Drug Stratification (`n >= 10` test cell lines per drug):** Mean and median per-drug `Pearson r`, `Spearman ρ`, `MAE`, plus **NDCG@10 / Top-10% sensitivity recall** per drug. Report both **unweighted macro-average** across drugs and **sample-size-weighted average** to control for uneven drug counts (`34–142` pairs/drug in V2).
3. **Cold-Drug Generalization:** Mean/median per-drug and **per-scaffold** `MAE`, `RMSE`, `R²`, and within-drug `Pearson r` across held-out scaffolds.
4. **Conformal Calibration:** Marginal empirical coverage, mean prediction interval width (`2 * q_alpha` or mean `2 * q_alpha * σ_d`), **per-drug coverage distribution** (median, IQR, min/max), **per-cell-line coverage distribution**, and **per-scaffold coverage** (for cold-drug).

Global and within-drug metrics must always be reported separately because global metrics conflate inter-drug baseline shifts with patient/cell-line sensitivity ranking.

---

## 8. Statistical Validation

* **Multi-Seed Replication:** Increase from `n = 3` (V2) to **`n = 5` random seeds** (`[42, 43, 44, 45, 46]`) for all deep models.
* **Paired Comparisons on Identical Test Observations:** Compare V3 variants against **E1 (reproduced V2 architectures on the exact V3 4-way split)** on the exact same `(SANGER_MODEL_ID, DRUG_NAME)` test tuples. Historical V2 (`660/142/142`) metrics are used only for context, never for direct cross-split significance testing.
* **Cluster-Aware Bootstrap Resampling Units:** Do **not** treat `~28,000` test pairs as i.i.d. Use a cluster bootstrap (`B = 1,000` resamples) with resampling units matched to the benchmark:
  * *Benchmark 1 (Known Drugs):* Resample **cell lines** with replacement (retaining all observed drug responses for each sampled cell line).
  * *Benchmark 2 (Cold-Drug Scaffold):* Resample **scaffold groups** with replacement (retaining all drugs and observed cell-line pairs in each sampled scaffold).
  * *Benchmark 3 (Joint Cold-Cell × Scaffold):* Use a **two-way cluster bootstrap** (resampling cell lines and scaffold groups) to reflect simultaneous biological and chemical clustering.
* **Missing-Pair Handling & Minimum Sample Requirements:** Within each bootstrap replicate, evaluate **only observed** `(cell_line, drug)` pairs (no imputation of unmeasured GDSC2 entries). Exclude drugs with fewer than `min_samples = 10` observed test cell lines in a replicate when computing per-drug correlations, and require `n_cal >= 20` for Mondrian drug-specific quantiles.
* **Limitations When Scaffold Counts Are Small:** On Benchmark 2/3, if the test partition contains a small number of unique Bemis–Murcko scaffolds (e.g., `~15–25` scaffolds), scaffold-level cluster bootstrap confidence intervals will have wide variance and low statistical power; results must therefore report effect-size distributions per scaffold alongside CIs rather than over-interpreting p-values.
* **Multiple Comparisons & Practical Significance:** Apply **Holm–Bonferroni** correction across primary pairwise comparisons. Require both statistical significance (95% cluster-bootstrap CI excluding `0`) and practical improvement (e.g., provisional `ΔPer-Drug r >= +0.02` or `ΔRMSE <= -0.02` over E1).

---

## 9. Computational Requirements and Kaggle GPU Strategy

*(All runtime and VRAM figures below are **unverified engineering estimates** extrapolated from V2's `8,672.4 s` / `~2.41 hr` CPU run. **Requirement:** Before scheduling or budgeting full multi-seed V3 runs, execute a **representative 1-seed, 1-config Kaggle Tesla T4 benchmark** to empirically measure epoch wall-clock time, data-loading overhead, and peak VRAM.)*

| Task | Hardware Target | Unverified Est. VRAM / RAM | Unverified Est. Runtime | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0 Scaffold Audit & Splits** | CPU | `< 4 GB` RAM | `~1–2 min` | Deterministic RDKit + pandas; cache per split |
| **Ridge Baselines** | CPU | `< 2 GB` RAM | `~1 min` total | Closed-form, deterministic |
| **Representative T4 Pilot Benchmark** | Kaggle Tesla T4 (`14.56 GB` VRAM) | To be measured | To be measured | Mandatory 1-seed calibration run before full matrix |
| **E1–E3 (FP BINN/MLP + Ranking/Fusion, 5 seeds)** | Kaggle Tesla T4 (`14.56 GB` VRAM) | `~1.5–3.0 GB` VRAM *(unverified)* | `~15–30 min` / 5-seed config *(unverified)* | `batch_size = 512`, mixed precision optional |
| **E4–E5 (GINEConv / Hybrid GNN, 5 seeds)** | Kaggle Tesla T4 (`14.56 GB` VRAM) | `~3.0–6.0 GB` VRAM *(unverified)* | `~30–60 min` / 5-seed config *(unverified)* | Graph batching + 2–3 message-passing layers |
| **Cluster Bootstrap & Calibration Audit** | CPU | `< 4 GB` RAM | `~5–10 min` *(unverified)* | Vectorized NumPy/Pandas post-hoc |

* **Checkpointing & Recovery:** Save per-seed checkpoints, `val_residuals.npz`, `cal_residuals.npz`, `test_predictions.parquet`, and `manifest.json` immediately upon seed completion so interrupted Kaggle sessions resume without re-running finished seeds. Track runs via `manifest.json` + SHA-256 hashes (matching V2).

---

## 10. Implementation Roadmap

| Phase | Objective | Conceptual Changes | Dependencies | Deliverables | Success Criteria *(Provisional; anchored to E1)* | Compute *(Unverified Est.)* | Risks | Priority |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **0. Empirical Feasibility Audit** | Audit unique scaffolds, group sizes, acyclic drugs & response coverage | RDKit Bemis–Murcko audit on `234` drugs + T4 1-seed pilot benchmark | None | Scaffold feasibility table & T4 pilot timing/VRAM report | Empirical scaffold counts & observed pair coverage documented | CPU (`< 2 min`) + 1-seed T4 pilot | Heavy-tailed scaffold groups or many acyclic compounds | **P0** |
| **1. Split & Calibration Infra** | 4-way split + train-only RNA `dropna` + cluster-aware conformal + E1 baseline | `experiments/v3/splits_v3.py`, `calibration_v3.py`; reproduce V2 models (`E1`) | Phase 0 | Unit-tested 4-way split, calibration module & E1 baseline | `0` overlap; `0.0` leakage; `E1` baseline established; `~90%` cal coverage | CPU + T4 (`~30 min` unverified) | Smaller `train` (`660 → 566`) shifts baseline vs V2 historical ref | **P0** |
| **2. Ranking-Aware BINN** | Fix V2 cross-drug `randperm` via drug-normalized RankNet loss | Drug-grouped `DataLoader` + within-drug RankNet aggregation | Phase 1 | E2 benchmark results | Beat **E1** `D` BINN & `C` MLP on per-drug `r` *(provisional)* without `R²` loss | T4 GPU (`~1 hr` unverified) | Ranking loss trades off global `MAE` | **P0** |
| **3. Cold-Drug Scaffold Benchmark** | Evaluate chemical OOD generalization | Scaffold-disjoint split + OOD conformal diagnostic | Phase 1–2 | Cold-drug & joint cold-cell/drug metrics | Baseline established without scaffold leakage | T4 GPU (`~1 hr` unverified) | Small scaffold count yields wide CIs | **P1** |
| **4. GNN Drug Encoder** | Compare `GINEConv` & Hybrid vs Morgan FP | RDKit graph builder + `GINEConv` encoder | Phase 3 | E4 ablation (FP vs GNN vs Hybrid) | Beat **E1/E3** Morgan FP on cold-drug scaffold `R²/r` *(provisional)* | T4 GPU (`~2 hr` unverified) | Overfitting on `234` drugs | **P2** |
| **5. Multi-Omics Fusion** | Evaluate GMU gated fusion & modality dropout | Capacity-matched GMU + modality dropout | Phase 2 | E3 ablation + missing-profile robustness | Gain over **E1/E2** concat at matched params *(provisional)* | T4 GPU (`~1.5 hr` unverified) | Marginal gains over V2 concat | **P2** |
| **6. Final Evaluation & Report** | Cluster bootstrap, Holm-Bonferroni, V3 audit | Post-hoc statistical & conformal audit | Phases 1–5 | `V3_Scientific_Validation_Report.md` | Reproducible SHA-256 verified V3 run | CPU (`~15 min` unverified) | Multiple-testing null results | **P0** |

**Minimum Scientifically Valuable V3 Experiment Set:** Phases **0 → 1 → 2 → 3 → 6** (fixing V2's calibration split and cross-drug ranking loss, and establishing the cold-drug scaffold benchmark). GNNs (Phase 4) and GMU fusion (Phase 5) are modular extensions tested only if Phase 0–3 infrastructure is verified.

---

## 11. Scientific Recommendations

1. **Strongest Research Direction to Prioritize First:** **Within-drug pairwise ranking loss (Objective A) paired with the 4-way independent calibration split (Objective C).** Fixing V2's cross-drug `randperm` bug directly targets BINN's only performance deficit vs. MLP (`0.4738` vs `0.4950` per-drug Pearson) at minimal parameter and compute cost.
2. **Highest-Risk Research Direction:** **Replacing Morgan fingerprints with a GNN (Objective D)** on only `234` unique GDSC2 compounds (`~140–165` in cold-drug training), which carries high overfitting risk and may underperform `512`-bit ECFP4.
3. **Most Important Methodological Correction from V2:** **Separating validation (early stopping/tuning) from an independent conformal calibration set**, and moving RNA `dropna(axis=1)` strictly inside the training partition.
4. **V2 Components to Retain:**
   * `PathwayLayer` (`800 → 24` KEGG pathways) + Drug-to-Pathway Cross-Attention (`BiologicallyInformedNN`).
   * Unscaled `[0, 1]` mutation VAFs + `log1p` train-scaled mutation counts + `HAS_MUTATION_PROFILE` / `HAS_CNV_PROFILE` flags.
   * Centered `log2(CN/2)` + train-only `StandardScaler` for CNV and RNA-seq.
   * SHA-256 manifest/checkpoint verification and `test_predictions.parquet` auditability.
5. **V2 Components to Reconsider:**
   * Cross-drug `torch.randperm` ranking loss (`run_v2.py:186`).
   * Reusing `val_sids` for both early stopping and pooled homoscedastic conformal calibration.
   * `n = 3` seeds (increase to `n = 5`) and pair-level i.i.d. assumptions in uncertainty/significance reporting.
6. **What Counts as a Meaningful V3 Improvement *(Provisional; Anchored to E1)*:**
   * All V2 metrics (`R² = 0.7673`, `Per-Drug r = 0.4738` / `0.4950`) are **historical references only** because V3's 4-way split reduces training cell lines (`660 → ~566`). V3 improvements must be measured against **E1** (the reproduced V2 architectures on the identical V3 4-way split).
   * *Provisional Benchmark 1 Criteria (Known Drugs):* Statistically significant gain in `mean_per_drug_pearson` over E1 `D` BINN and E1 `C` MLP (e.g., provisional `Δr >= +0.02`) via cell-line cluster bootstrap without degrading E1 `D` BINN `R²`, plus cell-line-conditional and median per-drug conformal coverage within `[89%, 91%]` with narrower or comparable interval width.
   * *Provisional Benchmark 2 Criteria (Cold-Drug):* Statistically significant improvement over Morgan-FP Ridge/MLP (reproduced on the same scaffold split) across held-out scaffolds.
7. **Evidence Required to Adopt V3 Over V2:** Full SHA-256 reproducibility, zero leakage across the 4-way split, 5-seed paired cluster-bootstrap CIs showing consistent gains on primary metrics, and verified independent calibration without regression in global accuracy.

---

## References

1. **GDSC2 Pharmacogenomics:** Iorio, F., et al. (2016). A landscape of pharmacogenomic interactions in cancer. *Cell*, 166(3), 740–754.
2. **Split Conformal Prediction:** Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. *Journal of the American Statistical Association*, 113(523), 1094–1111.
3. **Mondrian & Locally Adaptive Conformal Prediction:** Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer; Papadopoulos, H., et al. (2011). Regression conformal prediction with nearest neighbours. *JAIR*, 40, 815–840.
4. **Bemis–Murcko Scaffolds:** Bemis, G. W., & Murcko, M. A. (1996). The properties of known drugs. 1. Molecular frameworks. *Journal of Medicinal Chemistry*, 39(15), 2887–2893.
5. **Graph Isomorphism Network (GIN / GINE):** Xu, K., Hu, W., Leskovec, J., & Jegelka, S. (2019). How powerful are graph neural networks? *ICLR*; Hu, W., et al. (2020). Strategies for pre-training graph neural networks. *ICLR*.
6. **Biologically-Informed Neural Networks:** Elmarakeby, H. A., et al. (2021). Biologically informed deep neural network for prostate cancer discovery. *Nature*, 598, 348–352.
7. **Gated Multimodal Fusion:** Arevalo, J., Solorio, T., Montes-y-Gómez, M., & González, F. A. (2017). Gated multimodal units for information fusion. *ICLR Workshop*.
8. **Cluster Bootstrap:** Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011). Robust inference with multiway clustering. *Journal of Business & Economic Statistics*, 29(2), 238–249.
