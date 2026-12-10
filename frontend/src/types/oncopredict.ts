export type PageId = 'overview' | 'predict' | 'explorer' | 'methodology' | 'performance' | 'sources';

export interface DrugInfo {
  name: string;
  putative_target: string;
  pathway_name: string;
  ic50_mean?: number | null;
  ic50_median?: number | null;
}

export interface MetadataResponse {
  model_version?: string;
  cell_lines: string[];
  drugs: DrugInfo[];
  genes?: string[];
  pathways: string[];
  model_metrics?: Record<string, unknown>;
}

export interface GeneAttr {
  name: string;
  val: number;
  direction?: string;
  z_expr?: number;
}

export interface PathwayAttr {
  name: string;
  val: number;
  attention?: number;
}

export interface ProfileAvailability {
  has_rna_profile?: boolean;
  has_mutation_profile?: boolean;
  has_cnv_profile?: boolean;
}

export interface PredictionResult {
  cell_line: string;
  sanger_model_id?: string;
  cell_split?: string;
  drug: string;
  smiles?: string;
  is_external_drug?: boolean;
  predicted_ic50: number;
  ensemble_std?: number;
  seed_predictions?: Record<string, number>;
  top_pathways?: { name: string; attention: number }[];
  putative_target?: string;
  drug_pathway?: string;
  drug_ic50_median?: number | null;
  experimental_ic50?: number | null;
  profile_availability?: ProfileAvailability;
  genomic_profile?: {
    has_mutation?: boolean;
    has_cnv?: boolean;
    total_mutations?: number;
    lof_count?: number;
    missense_count?: number;
  } | null;
  genes?: GeneAttr[];
  pathways?: PathwayAttr[];
  model_info?: {
    model_id?: string;
    modality?: string;
    ensemble_seeds?: number[];
    input_dim?: number;
    inference_latency_ms?: number;
  };
  warnings?: string[];
  research_note?: string;
  disclaimer?: string;
}

export interface V2BenchmarkRow {
  modality: string;
  modalityLabel: string;
  model: 'Ridge' | 'MLP' | 'BINN';
  maeMean: number;
  maeStd: number;
  rmseMean: number;
  rmseStd: number;
  r2Mean: number;
  r2Std: number;
  pearsonMean: number;
  pearsonStd: number;
  spearmanMean: number;
  spearmanStd: number;
  perDrugPearsonMean: number;
  perDrugPearsonStd: number;
  perDrugSpearmanMean: number;
  perDrugSpearmanStd: number;
}
