import type { V2BenchmarkRow } from '../types/oncopredict';

export const PLATFORM_STATS = [
  { label: 'Matched Cell Lines', value: '944', sub: 'Cell Model Passports × GDSC2' },
  { label: 'GDSC2 Compounds', value: '234', sub: '512-bit Morgan FP (radius 2)' },
  { label: 'Multi-Omics Dims', value: '1,818', sub: '800 RNA + 305 Mut + 201 CNV + 512 FP' },
  { label: 'V2 D-BINN Test R²', value: '0.7673', sub: '±0.0006 across 3 seeds (28,737 pairs)' },
];

export const RESEARCH_PRESETS = [
  { cell: 'A549', drug: 'Erlotinib', note: 'NSCLC · EGFR inhibitor' },
  { cell: 'MCF7', drug: 'Tamoxifen', note: 'Breast · ESR modulator' },
  { cell: 'A673', drug: 'Camptothecin', note: 'Ewing Sarcoma · TOP1 inhibitor' },
  { cell: 'COLO-829', drug: 'Trametinib', note: 'Melanoma · MEK1/2 inhibitor' },
  { cell: 'SW780', drug: 'Cisplatin', note: 'Bladder · DNA crosslinker' },
];

// Exact saved V1 metrics from models/model_metrics.json
export const V1_BASELINE_METRICS = [
  { model: 'Ridge Regression', mae: 1.2144, rmse: 1.5829, r2: 0.6768, pearson: 0.8311, spearman: 0.7703, perDrugPearson: null },
  { model: 'XGBoost', mae: 1.0844, rmse: 1.4180, r2: 0.7406, pearson: 0.8629, spearman: 0.8097, perDrugPearson: null },
  { model: 'Standard MLP', mae: 1.1016, rmse: 1.4185, r2: 0.7405, pearson: 0.8709, spearman: 0.8238, perDrugPearson: null },
  { model: 'Cross-Attn BINN (Single)', mae: 1.0496, rmse: 1.4021, r2: 0.7464, pearson: 0.8644, spearman: 0.8117, perDrugPearson: null },
  { model: 'Cross-Attn BINN (V1 Ensemble)', mae: 1.0332, rmse: 1.3760, r2: 0.7558, pearson: 0.8697, spearman: 0.8186, perDrugPearson: 0.4333 },
];

// Exact saved V2 metrics from research/v2_final_audit/comparison_metrics.csv
export const V2_BENCHMARK_METRICS: V2BenchmarkRow[] = [
  { modality: 'A_rna_drug', modalityLabel: 'A: RNA + Drug', model: 'Ridge', maeMean: 1.5458, maeStd: 0.0, rmseMean: 1.9672, rmseStd: 0.0, r2Mean: 0.5008, r2Std: 0.0, pearsonMean: 0.7592, pearsonStd: 0.0, spearmanMean: 0.6856, spearmanStd: 0.0, perDrugPearsonMean: 0.2416, perDrugPearsonStd: 0.0, perDrugSpearmanMean: 0.2063, perDrugSpearmanStd: 0.0 },
  { modality: 'A_rna_drug', modalityLabel: 'A: RNA + Drug', model: 'MLP', maeMean: 1.0464, maeStd: 0.0086, rmseMean: 1.3612, rmseStd: 0.0079, r2Mean: 0.7610, r2Std: 0.0028, pearsonMean: 0.8756, pearsonStd: 0.0018, spearmanMean: 0.8278, spearmanStd: 0.0040, perDrugPearsonMean: 0.4869, perDrugPearsonStd: 0.0080, perDrugSpearmanMean: 0.4625, perDrugSpearmanStd: 0.0104 },
  { modality: 'A_rna_drug', modalityLabel: 'A: RNA + Drug', model: 'BINN', maeMean: 1.0465, maeStd: 0.0054, rmseMean: 1.3971, rmseStd: 0.0079, r2Mean: 0.7482, r2Std: 0.0029, pearsonMean: 0.8672, pearsonStd: 0.0013, spearmanMean: 0.8159, spearmanStd: 0.0012, perDrugPearsonMean: 0.4320, perDrugPearsonStd: 0.0054, perDrugSpearmanMean: 0.4148, perDrugSpearmanStd: 0.0003 },

  { modality: 'B_rna_cnv_drug', modalityLabel: 'B: RNA + CNV + Drug', model: 'Ridge', maeMean: 1.2779, maeStd: 0.0, rmseMean: 1.6452, rmseStd: 0.0, r2Mean: 0.6509, r2Std: 0.0, pearsonMean: 0.8204, pearsonStd: 0.0, spearmanMean: 0.7579, spearmanStd: 0.0, perDrugPearsonMean: 0.3414, perDrugPearsonStd: 0.0, perDrugSpearmanMean: 0.3101, perDrugSpearmanStd: 0.0 },
  { modality: 'B_rna_cnv_drug', modalityLabel: 'B: RNA + CNV + Drug', model: 'MLP', maeMean: 1.0593, maeStd: 0.0067, rmseMean: 1.3753, rmseStd: 0.0093, r2Mean: 0.7560, r2Std: 0.0033, pearsonMean: 0.8745, pearsonStd: 0.0011, spearmanMean: 0.8274, spearmanStd: 0.0011, perDrugPearsonMean: 0.4855, perDrugPearsonStd: 0.0023, perDrugSpearmanMean: 0.4667, perDrugSpearmanStd: 0.0037 },
  { modality: 'B_rna_cnv_drug', modalityLabel: 'B: RNA + CNV + Drug', model: 'BINN', maeMean: 1.0096, maeStd: 0.0109, rmseMean: 1.3463, rmseStd: 0.0123, r2Mean: 0.7662, r2Std: 0.0043, pearsonMean: 0.8772, pearsonStd: 0.0008, spearmanMean: 0.8298, spearmanStd: 0.0027, perDrugPearsonMean: 0.4703, perDrugPearsonStd: 0.0082, perDrugSpearmanMean: 0.4520, perDrugSpearmanStd: 0.0102 },

  { modality: 'C_rna_mut_drug', modalityLabel: 'C: RNA + Mut + Drug', model: 'Ridge', maeMean: 1.4089, maeStd: 0.0, rmseMean: 1.7881, rmseStd: 0.0, r2Mean: 0.5876, r2Std: 0.0, pearsonMean: 0.7920, pearsonStd: 0.0, spearmanMean: 0.7186, spearmanStd: 0.0, perDrugPearsonMean: 0.2810, perDrugPearsonStd: 0.0, perDrugSpearmanMean: 0.2364, perDrugSpearmanStd: 0.0 },
  { modality: 'C_rna_mut_drug', modalityLabel: 'C: RNA + Mut + Drug', model: 'MLP', maeMean: 1.0560, maeStd: 0.0031, rmseMean: 1.3687, rmseStd: 0.0035, r2Mean: 0.7584, r2Std: 0.0013, pearsonMean: 0.8778, pearsonStd: 0.0008, spearmanMean: 0.8307, spearmanStd: 0.0011, perDrugPearsonMean: 0.4950, perDrugPearsonStd: 0.0045, perDrugSpearmanMean: 0.4686, perDrugSpearmanStd: 0.0044 },
  { modality: 'C_rna_mut_drug', modalityLabel: 'C: RNA + Mut + Drug', model: 'BINN', maeMean: 1.0373, maeStd: 0.0136, rmseMean: 1.3812, rmseStd: 0.0133, r2Mean: 0.7539, r2Std: 0.0047, pearsonMean: 0.8698, pearsonStd: 0.0033, spearmanMean: 0.8173, spearmanStd: 0.0049, perDrugPearsonMean: 0.4418, perDrugPearsonStd: 0.0159, perDrugSpearmanMean: 0.4156, perDrugSpearmanStd: 0.0191 },

  { modality: 'D_rna_mut_cnv_drug', modalityLabel: 'D: Full Multi-Omics', model: 'Ridge', maeMean: 1.2544, maeStd: 0.0, rmseMean: 1.6166, rmseStd: 0.0, r2Mean: 0.6629, r2Std: 0.0, pearsonMean: 0.8251, pearsonStd: 0.0, spearmanMean: 0.7631, spearmanStd: 0.0, perDrugPearsonMean: 0.3453, perDrugPearsonStd: 0.0, perDrugSpearmanMean: 0.3124, perDrugSpearmanStd: 0.0 },
  { modality: 'D_rna_mut_cnv_drug', modalityLabel: 'D: Full Multi-Omics', model: 'MLP', maeMean: 1.0601, maeStd: 0.0196, rmseMean: 1.3740, rmseStd: 0.0227, r2Mean: 0.7565, r2Std: 0.0081, pearsonMean: 0.8751, pearsonStd: 0.0042, spearmanMean: 0.8267, spearmanStd: 0.0043, perDrugPearsonMean: 0.4841, perDrugPearsonStd: 0.0161, perDrugSpearmanMean: 0.4690, perDrugSpearmanStd: 0.0105 },
  { modality: 'D_rna_mut_cnv_drug', modalityLabel: 'D: Full Multi-Omics', model: 'BINN', maeMean: 1.0065, maeStd: 0.0029, rmseMean: 1.3431, rmseStd: 0.0016, r2Mean: 0.7673, r2Std: 0.0006, pearsonMean: 0.8781, pearsonStd: 0.0007, spearmanMean: 0.8300, spearmanStd: 0.0006, perDrugPearsonMean: 0.4738, perDrugPearsonStd: 0.0079, perDrugSpearmanMean: 0.4600, perDrugSpearmanStd: 0.0040 },
];
