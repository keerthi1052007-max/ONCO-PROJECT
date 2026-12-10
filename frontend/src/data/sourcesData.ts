export interface FeatureBreakdownRow {
  modality: string;
  count: number;
  explanation: string;
  sourceFile: string;
}

export interface ProvenanceSource {
  id: string;
  category: 'Training & Inference Data' | 'Biological Pathways' | 'Drug Chemistry' | 'Software & Libraries' | 'Methodological Reference';
  name: string;
  organization: string;
  releaseOrYear: string;
  url: string;
  role: string;
  repoEvidence: string;
  attributionNote: string;
}

export const V2_HEADLINE_COUNTS = {
  matchedCellLines: 944,
  supportedDrugs: 234,
  totalInputFeatures: 1818,
  keggPathways: 24,
  keggPathwayEdgesV2: 1595,
  rawGdsc2Rows: 242036,
  rawGdsc2UniquePairs: 235748,
  rawGdsc2CellLines: 969,
  rawGdsc2Drugs: 286,
  rawRnaseqCellLines: 1898,
  rawRnaseqKeggGenes: 1861,
  cellsWithMutationProfile: 926,
  cellsWithCnvProfile: 937,
  splitCounts: {
    train: 660,
    val: 142,
    test: 142,
  },
} as const;

export const FEATURE_BREAKDOWN: FeatureBreakdownRow[] = [
  {
    modality: 'RNA-seq',
    count: 800,
    explanation: 'Which genes are more or less active in each cancer cell line',
    sourceFile: 'artifacts/v2_inference_bundle/gene_cols.json',
  },
  {
    modality: 'Mutation',
    count: 305,
    explanation: 'Genetic changes identified in cancer cells (count, VAF, and availability)',
    sourceFile: 'artifacts/v2_inference_bundle/mut_cols.json',
  },
  {
    modality: 'CNV',
    count: 201,
    explanation: 'Changes in the number of copies of DNA regions (plus availability)',
    sourceFile: 'artifacts/v2_inference_bundle/cnv_cols.json',
  },
  {
    modality: 'Drug fingerprint',
    count: 512,
    explanation: "A numerical representation of a drug's chemical structure (ECFP4, radius 2)",
    sourceFile: 'src/api/v2_inference.py (RDKit Morgan FP)',
  },
];

export const V2_DBINN_REFERENCE_METRICS = {
  r2: 0.7673,
  mae: 1.0065,
  rmse: 1.3431,
  globalPearson: 0.8781,
  meanPerDrugPearson: 0.4738,
} as const;

export const PROVENANCE_SOURCES: ProvenanceSource[] = [
  {
    id: 'gdsc2',
    category: 'Training & Inference Data',
    name: 'GDSC2 — Genomics of Drug Sensitivity in Cancer',
    organization: 'Wellcome Sanger Institute & Massachusetts General Hospital',
    releaseOrYear: '27Oct23 release (exact download date not recorded)',
    url: 'https://www.cancerrxgene.org/',
    role: 'Provides laboratory LN_IC50 drug-response measurements, drug names, putative targets, and pathway annotations across cancer cell lines.',
    repoEvidence: 'data/raw/GDSC2_fitted_dose_response_27Oct23.xlsx, data/processed/gdsc2_response.parquet',
    attributionNote: 'Used strictly for preclinical research and educational modeling.',
  },
  {
    id: 'cell-model-passports',
    category: 'Training & Inference Data',
    name: 'Cell Model Passports',
    organization: 'Wellcome Sanger Institute',
    releaseOrYear: '2026 file timestamps (exact portal release/download date not recorded)',
    url: 'https://cellmodelpassports.sanger.ac.uk/',
    role: 'Provides baseline molecular profiles (RNA-seq TPM expression, somatic mutations, and copy number variation) for cancer cell lines.',
    repoEvidence: 'data/raw/rnaseq_merged_rsem_tpm_20260323.csv, mutations_summary_20260724.csv, cnv_summary_20260804.csv',
    attributionNote: 'Matched to GDSC2 via SANGER_MODEL_ID (944 matched cell lines).',
  },
  {
    id: 'kegg',
    category: 'Biological Pathways',
    name: 'KEGG PATHWAY Database (Homo sapiens)',
    organization: 'Kanehisa Laboratories / Kyoto University',
    releaseOrYear: 'REST API cache (exact fetch date not recorded)',
    url: 'https://www.genome.jp/kegg/',
    role: 'Defines 24 curated human oncology and drug-resistance pathways used to build the sparse gene-to-pathway mask (1,595 edges in V2).',
    repoEvidence: 'src/biology/kegg_pathways.py (rest.kegg.jp), data/processed/kegg_pathways.json, pathway_mask.pt',
    attributionNote: 'Pathway attention weights reflect model focus, not experimentally proven causality.',
  },
  {
    id: 'pubchem',
    category: 'Drug Chemistry',
    name: 'PubChem PUG REST API',
    organization: 'National Center for Biotechnology Information (NCBI)',
    releaseOrYear: 'Cached locally (exact fetch date not recorded)',
    url: 'https://pubchem.ncbi.nlm.nih.gov/',
    role: 'Resolves canonical SMILES chemical strings from GDSC2 compound names for 234 supported drugs.',
    repoEvidence: 'src/features/drug_representation.py, data/processed/drug_smiles_cache.json',
    attributionNote: '234 of 286 GDSC2 compounds resolved with valid SMILES and cached locally.',
  },
  {
    id: 'rdkit',
    category: 'Drug Chemistry',
    name: 'RDKit Open-Source Cheminformatics',
    organization: 'RDKit Community',
    releaseOrYear: '2026.09.1 (in V2 run manifest)',
    url: 'https://www.rdkit.org/',
    role: 'Converts canonical SMILES into 512-bit Morgan fingerprints (ECFP4, radius 2) and renders 2D molecular structure SVGs.',
    repoEvidence: 'src/api/v2_inference.py, src/api/v2_main.py, requirements.txt',
    attributionNote: 'BSD-3-Clause open-source cheminformatics toolkit.',
  },
  {
    id: 'pytorch-captum',
    category: 'Software & Libraries',
    name: 'PyTorch, scikit-learn, pandas & FastAPI',
    organization: 'Open-Source Maintainers',
    releaseOrYear: 'torch 2.14.1+cpu, scikit-learn 1.8.0, fastapi 0.141.1',
    url: 'https://pytorch.org/',
    role: 'Powers the Cross-Attention BINN neural network, preprocessing scalers, and the V2 REST inference API.',
    repoEvidence: 'experiments/v2/runs/v2_20261206_215714/manifest.json, requirements.txt',
    attributionNote: 'Exact software versions recorded in the V2 run manifest.',
  },
  {
    id: 'gdsc-paper',
    category: 'Methodological Reference',
    name: 'Pharmacogenomic agreement & GDSC resource (Iorio et al.)',
    organization: 'Cell (Wellcome Sanger Institute)',
    releaseOrYear: '2016',
    url: 'https://www.cancerrxgene.org/',
    role: 'Primary resource describing how GDSC drug-response screens and cancer cell-line multi-omics profiles are structured and analyzed.',
    repoEvidence: 'Referenced via GDSC2 dataset usage in research/v2_final_audit/',
    attributionNote: 'Exact DOI not stored in repository metadata.',
  },
];
