import React from 'react';
import {
  AlertTriangle,
  ArrowRight,
  BookOpen,
  Database,
  ExternalLink,
  FlaskConical,
  HelpCircle,
  Layers,
  ShieldAlert,
} from 'lucide-react';
import { DataMethodNote } from '../DataMethodNote';
import { AnimatedNumber, RevealSection } from '../MotionPrimitives';
import {
  FEATURE_BREAKDOWN,
  PROVENANCE_SOURCES,
  V2_DBINN_REFERENCE_METRICS,
  V2_HEADLINE_COUNTS,
} from '../../data/sourcesData';

const METRIC_GUIDE = [
  {
    name: 'R² (Variance Explained)',
    value: V2_DBINN_REFERENCE_METRICS.r2.toFixed(4),
    plain:
      'How much of the variation in experimental responses the model explains on the evaluated dataset. R² = 0.7673 does NOT mean 76.73% clinical accuracy.',
  },
  {
    name: 'MAE (Mean Absolute Error)',
    value: V2_DBINN_REFERENCE_METRICS.mae.toFixed(4),
    plain:
      'The average absolute prediction error in LN_IC50 units across evaluated test pairs.',
  },
  {
    name: 'RMSE (Root Mean Squared Error)',
    value: V2_DBINN_REFERENCE_METRICS.rmse.toFixed(4),
    plain:
      'Prediction error that penalizes larger mistakes more strongly than MAE.',
  },
  {
    name: 'Global Pearson correlation',
    value: V2_DBINN_REFERENCE_METRICS.globalPearson.toFixed(4),
    plain:
      'How closely predicted values follow the overall experimental trend across all cell lines and drugs pooled together.',
  },
  {
    name: 'Within-drug Pearson correlation',
    value: V2_DBINN_REFERENCE_METRICS.meanPerDrugPearson.toFixed(4),
    plain:
      'How well predictions rank differences between cancer cell lines for an individual drug — a harder, more clinically relevant test than global correlation.',
  },
];

export const SourcesPage: React.FC = () => {
  const totalFeatures = FEATURE_BREAKDOWN.reduce((acc, row) => acc + row.count, 0);

  return (
    <div className="space-y-12 pb-8">
      {/* Page Header */}
      <section className="space-y-3 border-b border-[#242830] pb-8">
        <p className="text-[11px] font-medium uppercase tracking-[0.2em] text-[#CFA758]">
          TRANSPARENCY · PROVENANCE · PLAIN-LANGUAGE GUIDE
        </p>
        <h1 className="font-display text-3xl font-medium tracking-[-0.015em] text-[#F4F1EA] sm:text-4xl">
          Sources, Datasets &amp; Understanding the Results
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-[#A39E95] sm:text-base">
          This page explains where OncoPredict&apos;s biological and chemical data comes from, how
          the V2 model uses it, and how to read a predicted{' '}
          <span className="font-mono text-[#E5C97B]">LN_IC50</span> value in plain language — no
          bioinformatics or machine learning background required.
        </p>
      </section>

      {/* Verified V2 Headline Numbers */}
      <section className="space-y-4">
        <div className="flex items-center gap-2">
          <Database className="h-4 w-4 text-[#CFA758]" />
          <h2 className="font-display text-xl font-medium tracking-[-0.01em] text-[#F4F1EA] sm:text-2xl">OncoPredict V2 by the Numbers</h2>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-[#242830] bg-[#121418] p-5 transition-colors hover:border-[#CFA758]/40">
            <div className="font-mono text-2xl font-semibold text-[#F4F1EA]">
              <AnimatedNumber value={V2_HEADLINE_COUNTS.matchedCellLines} useGrouping />
            </div>
            <div className="mt-1 text-xs font-medium text-[#E5C97B]">Matched Cancer Cell Lines</div>
            <p className="mt-1.5 text-xs text-[#A39E95]">
              660 train · 142 validation · 142 held-out test cell lines
            </p>
          </div>
          <div className="rounded-xl border border-[#242830] bg-[#121418] p-5 transition-colors hover:border-[#CFA758]/40">
            <div className="font-mono text-2xl font-semibold text-[#F4F1EA]">
              <AnimatedNumber value={V2_HEADLINE_COUNTS.supportedDrugs} />
            </div>
            <div className="mt-1 text-xs font-medium text-[#E5C97B]">Supported GDSC2 Compounds</div>
            <p className="mt-1.5 text-xs text-[#A39E95]">
              Out of 286 GDSC2 drugs, 234 have verified SMILES structures
            </p>
          </div>
          <div className="rounded-xl border border-[#242830] bg-[#121418] p-5 transition-colors hover:border-[#CFA758]/40">
            <div className="font-mono text-2xl font-semibold text-[#F4F1EA]">
              <AnimatedNumber value={V2_HEADLINE_COUNTS.totalInputFeatures} useGrouping />
            </div>
            <div className="mt-1 text-xs font-medium text-[#E5C97B]">Total Model Input Features</div>
            <p className="mt-1.5 text-xs text-[#A39E95]">
              Combined RNA, mutation, CNV, and drug fingerprint features
            </p>
          </div>
          <div className="rounded-xl border border-[#242830] bg-[#121418] p-5 transition-colors hover:border-[#CFA758]/40">
            <div className="font-mono text-2xl font-semibold text-[#F4F1EA]">
              <AnimatedNumber value={V2_HEADLINE_COUNTS.keggPathways} />
            </div>
            <div className="mt-1 text-xs font-medium text-[#E5C97B]">KEGG Pathway Representations</div>
            <p className="mt-1.5 text-xs text-[#A39E95]">
              1,595 gene-to-pathway connections in the V2 PathwayLayer mask
            </p>
          </div>
        </div>

        {/* 1,818 Feature Breakdown Table */}
        <div className="overflow-hidden rounded-xl border border-[#242830] bg-[#121418]">
          <div className="border-b border-[#242830] px-5 py-3.5">
            <h3 className="text-sm font-semibold text-[#F4F1EA]">
              What makes up the 1,818 model inputs?
            </h3>
            <p className="mt-0.5 text-xs text-[#A39E95]">
              These numbers describe numerical model input features, not the total number of genes,
              mutations, or patients.
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-[#242830] bg-[#0E0F12] text-xs uppercase tracking-wider text-[#7E7A72]">
                <tr>
                  <th scope="col" className="px-5 py-3 font-medium">Input</th>
                  <th scope="col" className="px-5 py-3 text-right font-medium">Feature count</th>
                  <th scope="col" className="px-5 py-3 font-medium">Simple explanation</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#242830] text-xs sm:text-sm">
                {FEATURE_BREAKDOWN.map((row) => (
                  <tr key={row.modality} className="hover:bg-[#171A20]/60">
                    <td className="px-5 py-3 font-medium text-[#F4F1EA]">{row.modality}</td>
                    <td className="px-5 py-3 text-right font-mono text-[#E5C97B]">
                      {row.count.toLocaleString()}
                    </td>
                    <td className="px-5 py-3 text-[#A39E95]">{row.explanation}</td>
                  </tr>
                ))}
                <tr className="bg-[#0E0F12]/80 font-semibold">
                  <td className="px-5 py-3 text-[#F4F1EA]">Total</td>
                  <td className="px-5 py-3 text-right font-mono text-[#E5C97B]">
                    {totalFeatures.toLocaleString()}
                  </td>
                  <td className="px-5 py-3 text-[#A39E95]">
                    Information supplied to the V2 model for each cell line + drug pair
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* Collapsible Raw-to-V2 Matching Details */}
        <details className="rounded-xl border border-[#242830] bg-[#121418] p-5">
          <summary className="cursor-pointer text-sm font-medium text-[#E5C97B] focus:outline-none">
            How raw datasets were filtered and matched to build V2 (click to expand)
          </summary>
          <div className="mt-4 space-y-3 text-xs leading-relaxed text-[#A39E95] sm:text-sm">
            <p>
              <strong className="text-[#F4F1EA]">1. Raw GDSC2 screening table:</strong>{' '}
              <span className="font-mono text-[#E5C97B]">
                {V2_HEADLINE_COUNTS.rawGdsc2Rows.toLocaleString()}
              </span>{' '}
              total rows covering{' '}
              <span className="font-mono text-[#E5C97B]">
                {V2_HEADLINE_COUNTS.rawGdsc2UniquePairs.toLocaleString()}
              </span>{' '}
              unique cell-line × drug pairs across{' '}
              <span className="font-mono text-[#E5C97B]">{V2_HEADLINE_COUNTS.rawGdsc2CellLines}</span>{' '}
              GDSC2 cell lines and{' '}
              <span className="font-mono text-[#E5C97B]">{V2_HEADLINE_COUNTS.rawGdsc2Drugs}</span>{' '}
              drug names.
            </p>
            <p>
              <strong className="text-[#F4F1EA]">2. Drug SMILES matching:</strong> Of the 286 GDSC2
              drugs, <span className="font-mono text-[#E5C97B]">234</span> resolved to valid
              canonical SMILES via PubChem and were retained in{' '}
              <span className="font-mono">drug_metadata.json</span>. Compounds without a cached
              SMILES (or external compounds not in GDSC2) are excluded from V2 inference.
            </p>
            <p>
              <strong className="text-[#F4F1EA]">3. Cell-line multi-omics matching:</strong> Cell
              Model Passports RNA-seq TPM data covers{' '}
              <span className="font-mono text-[#E5C97B]">
                {V2_HEADLINE_COUNTS.rawRnaseqCellLines.toLocaleString()}
              </span>{' '}
              cell lines across{' '}
              <span className="font-mono text-[#E5C97B]">
                {V2_HEADLINE_COUNTS.rawRnaseqKeggGenes.toLocaleString()}
              </span>{' '}
              KEGG-matched genes. Intersecting with GDSC2 on{' '}
              <span className="font-mono">SANGER_MODEL_ID</span> yields{' '}
              <span className="font-mono text-[#E5C97B]">
                {V2_HEADLINE_COUNTS.matchedCellLines}
              </span>{' '}
              matched cell lines.
            </p>
            <p>
              <strong className="text-[#F4F1EA]">4. Missing mutation &amp; CNV profiles:</strong>{' '}
              Among the 944 matched cell lines,{' '}
              <span className="font-mono text-[#E5C97B]">
                {V2_HEADLINE_COUNTS.cellsWithMutationProfile}
              </span>{' '}
              have mutation profiles (18 missing) and{' '}
              <span className="font-mono text-[#E5C97B]">
                {V2_HEADLINE_COUNTS.cellsWithCnvProfile}
              </span>{' '}
              have CNV profiles (7 missing). Missing profiles are filled with neutral{' '}
              <span className="font-mono">0.0</span> values alongside explicit binary availability
              indicators (<span className="font-mono">HAS_MUTATION_PROFILE</span>,{' '}
              <span className="font-mono">HAS_CNV_PROFILE</span>).
            </p>
            <p>
              <strong className="text-[#F4F1EA]">5. Known open issue for planned V3:</strong> Nine
              GDSC2 compounds have duplicate <span className="font-mono">DRUG_ID</span> records
              (accounting for 6,288 extra rows in the raw 242,036-row table). Resolving or
              excluding those nine compounds is part of the planned V3 research design and is not
              altered in the frozen V2 234-drug production baseline.
            </p>
          </div>
        </details>

        <DataMethodNote
          category="Measured Data"
          source="artifacts/v2_inference_bundle/bundle_manifest.json, model_config.json, pathway_mask.pt"
          method="Verified directly against the V2 inference bundle (944 cell lines, 234 drugs, 1,818 features, 24 pathways, 1,595 mask edges) and raw GDSC2/Cell Model Passports tables."
          version="v2_D_rna_mut_cnv_drug_binn_ensemble (seeds 42, 43, 44)"
        />
      </section>

      {/* Where Our Data Comes From */}
      <RevealSection delayMs={60}>
      <section className="space-y-4">
        <div className="flex items-center gap-2">
          <FlaskConical className="h-4 w-4 text-[#CFA758]" />
          <h2 className="font-display text-xl font-medium tracking-[-0.01em] text-[#F4F1EA] sm:text-2xl">Where Our Data Comes From</h2>
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          <div className="rounded-xl border border-[#242830] bg-[#121418] p-5 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-base font-semibold text-[#F4F1EA]">
                1. GDSC2 (Drug Sensitivity Experiments)
              </h3>
              <a
                href="https://www.cancerrxgene.org/"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-xs font-medium text-[#CFA758] hover:text-[#E5C97B]"
              >
                cancerrxgene.org <ExternalLink className="h-3 w-3" />
              </a>
            </div>
            <p className="text-xs leading-relaxed text-[#A39E95] sm:text-sm">
              Created by the Wellcome Sanger Institute and Massachusetts General Hospital, GDSC2
              tests anti-cancer drugs directly on laboratory-grown human cancer cell lines and
              records how much drug is needed to slow cell growth (<span className="font-mono">LN_IC50</span>),
              along with drug targets and pathway labels.
            </p>
            <p className="font-mono text-[11px] text-[#7E7A72]">
              Files: GDSC2_fitted_dose_response_27Oct23.xlsx → gdsc2_response.parquet
            </p>
          </div>

          <div className="rounded-xl border border-[#242830] bg-[#121418] p-5 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-base font-semibold text-[#F4F1EA]">
                2. Cell Model Passports (Cell-Line Biology)
              </h3>
              <a
                href="https://cellmodelpassports.sanger.ac.uk/"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-xs font-medium text-[#CFA758] hover:text-[#E5C97B]"
              >
                cellmodelpassports <ExternalLink className="h-3 w-3" />
              </a>
            </div>
            <p className="text-xs leading-relaxed text-[#A39E95] sm:text-sm">
              Provides the biological &ldquo;fingerprint&rdquo; of each cancer cell line before any
              drug is added: gene activity (RNA-seq TPM), genetic mutations, and DNA copy number
              changes (CNV). Because different tumors carry different mutations and gene activity,
              these profiles help the model estimate how each cell line may respond.
            </p>
            <p className="font-mono text-[11px] text-[#7E7A72]">
              Files: rnaseq_merged_rsem_tpm_20260323.csv, mutations_summary_20260724.csv, cnv_summary_20260804.csv
            </p>
          </div>

          <div className="rounded-xl border border-[#242830] bg-[#121418] p-5 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-base font-semibold text-[#F4F1EA]">
                3. KEGG Pathways (Biological Wiring)
              </h3>
              <a
                href="https://www.genome.jp/kegg/"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-xs font-medium text-[#CFA758] hover:text-[#E5C97B]"
              >
                genome.jp/kegg <ExternalLink className="h-3 w-3" />
              </a>
            </div>
            <p className="text-xs leading-relaxed text-[#A39E95] sm:text-sm">
              Genes work together in biological pathways (like signaling circuits in a cell).
              OncoPredict uses 24 curated human cancer and drug-resistance pathways from KEGG so
              genes only connect to the pathways they biologically belong to.
            </p>
            <p className="font-mono text-[11px] text-[#7E7A72]">
              Files: src/biology/kegg_pathways.py → kegg_pathways.json, pathway_mask.pt (1,595 edges)
            </p>
          </div>

          <div className="rounded-xl border border-[#242830] bg-[#121418] p-5 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-base font-semibold text-[#F4F1EA]">
                4. PubChem &amp; RDKit (Drug Chemistry)
              </h3>
              <div className="flex items-center gap-3">
                <a
                  href="https://pubchem.ncbi.nlm.nih.gov/"
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-xs font-medium text-[#CFA758] hover:text-[#E5C97B]"
                >
                  PubChem <ExternalLink className="h-3 w-3" />
                </a>
                <a
                  href="https://www.rdkit.org/"
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-xs font-medium text-[#CFA758] hover:text-[#E5C97B]"
                >
                  RDKit <ExternalLink className="h-3 w-3" />
                </a>
              </div>
            </div>
            <p className="text-xs leading-relaxed text-[#A39E95] sm:text-sm">
              Drug names, putative targets, and pathway labels come from GDSC2. Chemical structures
              (canonical SMILES) were looked up via PubChem&apos;s PUG REST API and cached locally.
              RDKit converts each SMILES into a 512-bit Morgan fingerprint for the AI and draws the
              2D chemical structure diagram.
            </p>
            <p className="font-mono text-[11px] text-[#7E7A72]">
              Files: drug_representation.py → drug_smiles_cache.json, v2_inference.py, v2_main.py
            </p>
          </div>
        </div>
      </section>
      </RevealSection>

      {/* How OncoPredict Works */}
      <section className="space-y-5">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-[#CFA758]" />
          <h2 className="font-display text-xl font-medium tracking-[-0.01em] text-[#F4F1EA] sm:text-2xl">How OncoPredict Works</h2>
        </div>

        {/* Simple V2 Flow Diagram */}
        <div className="rounded-xl border border-[#242830] bg-[#121418] p-5">
          <div className="grid gap-3 md:grid-cols-5 md:items-center">
            <div className="rounded-lg border border-[#242830] bg-[#0A0B0D] p-3.5 text-center">
              <div className="text-xs font-semibold text-[#E5C97B]">1. Cell &amp; Drug Inputs</div>
              <div className="mt-1 text-[11px] text-[#A39E95]">
                800 RNA + 305 Mut + 201 CNV + 512 Drug FP
              </div>
            </div>
            <div className="hidden justify-center md:flex">
              <ArrowRight className="h-4 w-4 text-[#CFA758]" />
            </div>
            <div className="rounded-lg border border-[#242830] bg-[#0A0B0D] p-3.5 text-center">
              <div className="text-xs font-semibold text-[#E5C97B]">2. KEGG PathwayLayer</div>
              <div className="mt-1 text-[11px] text-[#A39E95]">
                800 genes → 24 pathways (1,595 masked edges)
              </div>
            </div>
            <div className="hidden justify-center md:flex">
              <ArrowRight className="h-4 w-4 text-[#CFA758]" />
            </div>
            <div className="rounded-lg border border-[#242830] bg-[#0A0B0D] p-3.5 text-center">
              <div className="text-xs font-semibold text-[#E5C97B]">
                3. Cross-Attention &amp; Ensemble
              </div>
              <div className="mt-1 text-[11px] text-[#A39E95]">
                Drug queries pathways + Mut/CNV → Avg of Seeds 42, 43, 44 → LN_IC50
              </div>
            </div>
          </div>

          <ol className="mt-5 grid gap-2.5 text-xs text-[#A39E95] sm:grid-cols-2 lg:grid-cols-4">
            <li className="rounded-lg border border-[#242830]/70 bg-[#0E0F12] p-3">
              <span className="font-semibold text-[#F4F1EA]">1. Cell-line biology:</span> Receives
              RNA-seq, mutation, and CNV features for the chosen cell line.
            </li>
            <li className="rounded-lg border border-[#242830]/70 bg-[#0E0F12] p-3">
              <span className="font-semibold text-[#F4F1EA]">2. Drug structure:</span> Receives a
              512-bit numerical fingerprint of the selected drug&apos;s chemical structure.
            </li>
            <li className="rounded-lg border border-[#242830]/70 bg-[#0E0F12] p-3">
              <span className="font-semibold text-[#F4F1EA]">3. Pathway encoding:</span> Groups
              RNA-seq gene activity into 24 KEGG pathways using a masked PathwayLayer.
            </li>
            <li className="rounded-lg border border-[#242830]/70 bg-[#0E0F12] p-3">
              <span className="font-semibold text-[#F4F1EA]">4. Cross-attention &amp; fusion:</span>{' '}
              Matches the drug against pathways, adds mutation/CNV context, and averages Seeds 42,
              43, and 44 to predict LN_IC50.
            </li>
          </ol>
        </div>
      </section>

      {/* Understanding Your Prediction */}
      <section className="space-y-5">
        <div className="flex items-center gap-2">
          <HelpCircle className="h-4 w-4 text-[#CFA758]" />
          <h2 className="font-display text-xl font-medium tracking-[-0.01em] text-[#F4F1EA] sm:text-2xl">Understanding Your Prediction</h2>
        </div>

        <div className="grid gap-4 md:grid-cols-3">
          <div className="rounded-xl border border-[#CFA758]/30 bg-[#121418] p-5 space-y-2">
            <h3 className="text-base font-semibold text-[#E5C97B]">What is LN_IC50?</h3>
            <p className="text-xs leading-relaxed text-[#F4F1EA] sm:text-sm">
              <strong>LN_IC50</strong> is the natural logarithm of the concentration of a drug
              associated with reducing cancer cell growth by 50% in a laboratory experiment.
            </p>
            <ul className="space-y-1 text-xs text-[#A39E95]">
              <li>• Lower LN_IC50 generally means less drug is needed for 50% growth inhibition.</li>
              <li>• Higher LN_IC50 generally means more drug is needed.</li>
              <li>
                • Because it is logarithmic, equal steps represent multiplicative concentration
                changes, not linear steps.
              </li>
              <li>• These are cell-line measurements, not patient treatment predictions.</li>
            </ul>
          </div>

          <div className="rounded-xl border border-[#242830] bg-[#121418] p-5 space-y-2">
            <h3 className="text-base font-semibold text-[#F4F1EA]">
              Negative vs. Positive Values
            </h3>
            <p className="text-xs leading-relaxed text-[#A39E95] sm:text-sm">
              A negative <span className="font-mono text-[#E5C97B]">LN_IC50</span> is completely
              normal: whenever an IC50 concentration is less than 1 in the dataset&apos;s
              micromolar units, its natural log is negative.
            </p>
            <p className="text-xs leading-relaxed text-[#A39E95] sm:text-sm">
              A negative number does <strong>not</strong> mean negative potency, and positive values
              simply correspond to concentrations above 1.
            </p>
          </div>

          <div className="rounded-xl border border-[#242830] bg-[#121418] p-5 space-y-2">
            <h3 className="text-base font-semibold text-[#F4F1EA]">
              What are Seeds 42, 43 and 44?
            </h3>
            <p className="text-xs leading-relaxed text-[#A39E95] sm:text-sm">
              Three separately trained copies of the V2 BINN model (initialized with random seeds
              42, 43, and 44) each make a prediction, and their average is reported as the final
              ensemble prediction.
            </p>
            <p className="text-xs leading-relaxed text-[#A39E95] sm:text-sm">
              The <strong>ensemble standard deviation</strong> shows how much those three copies
              disagree. It is <strong>not</strong> a calibrated confidence interval or a formal
              probability of correctness.
            </p>
          </div>
        </div>

        {/* Performance Metrics Plain-Language Table */}
        <div className="overflow-hidden rounded-xl border border-[#242830] bg-[#121418]">
          <div className="border-b border-[#242830] px-5 py-3.5">
            <h3 className="text-sm font-semibold text-[#F4F1EA]">
              What do the performance metrics mean? (V2 D-RNA-MUT-CNV-Drug BINN)
            </h3>
            <p className="mt-0.5 text-xs text-[#A39E95]">
              Historical benchmark results from the saved V2 evaluation — not clinical accuracy
              percentages.
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-[#242830] bg-[#0E0F12] text-xs uppercase tracking-wider text-[#7E7A72]">
                <tr>
                  <th scope="col" className="px-5 py-3 font-medium">Metric</th>
                  <th scope="col" className="px-5 py-3 text-right font-medium">V2 D-BINN</th>
                  <th scope="col" className="px-5 py-3 font-medium">Simple explanation</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#242830] text-xs sm:text-sm">
                {METRIC_GUIDE.map((m) => (
                  <tr key={m.name} className="hover:bg-[#171A20]/60">
                    <td className="px-5 py-3 font-medium text-[#F4F1EA]">{m.name}</td>
                    <td className="px-5 py-3 text-right font-mono text-[#E5C97B]">{m.value}</td>
                    <td className="px-5 py-3 text-[#A39E95]">{m.plain}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <DataMethodNote
          category="Audited Benchmark"
          source="experiments/v2/runs/v2_20261206_215714/run_summary.json & research/v2_final_audit/comparison_metrics.csv"
          method="3-seed mean across seeds 42, 43, 44 on 142 held-out test cell lines (28,737 observed test pairs)."
          version="D_rna_mut_cnv_drug · BINN"
        />
      </section>

      {/* Research Limitations & Responsible Use */}
      <section className="rounded-xl border border-amber-500/30 bg-amber-950/15 p-6 space-y-3">
        <div className="flex items-center gap-2 text-[#E5C97B]">
          <ShieldAlert className="h-5 w-5" />
          <h2 className="font-display text-lg font-medium tracking-[-0.01em] sm:text-xl">Research Limitations &amp; Responsible Use</h2>
        </div>
        <ul className="grid gap-2 text-xs leading-relaxed text-[#D8D3C8] sm:grid-cols-2 sm:text-sm">
          <li>• GDSC2 contains laboratory cell-line experiments, not patient treatment outcomes.</li>
          <li>• Some drug–cell-line combinations were not experimentally measured.</li>
          <li>• Predictions are supported only for the 944 cell lines and 234 GDSC2 drugs.</li>
          <li>• Predictive performance varies across individual drugs (mean per-drug Pearson 0.4738).</li>
          <li>• Model pathway attention highlights model focus, not proven biological causality.</li>
          <li>• Existing V2 conformal estimates are empirical only, not formally guaranteed 90% intervals.</li>
          <li>• Generalization to unseen drugs remains an active research question planned for V3.</li>
        </ul>
        <div className="flex items-start gap-2 rounded-lg border border-amber-500/25 bg-[#0A0B0D]/70 p-3.5 text-xs text-[#F4F1EA]">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#CFA758]" />
          <p>
            OncoPredict is a preclinical research and educational platform. Its predictions must not
            be used to diagnose cancer, select treatments or make clinical decisions.
          </p>
        </div>
      </section>

      {/* References & Citations */}
      <section className="space-y-4">
        <div className="flex items-center gap-2">
          <BookOpen className="h-4 w-4 text-[#CFA758]" />
          <h2 className="font-display text-xl font-medium tracking-[-0.01em] text-[#F4F1EA] sm:text-2xl">References &amp; Verified Sources</h2>
        </div>
        <p className="text-xs text-[#A39E95]">
          Only resources directly evidenced in the repository are listed below. Where an exact
          portal download date or DOI is not recorded in repository metadata, this is stated
          explicitly.
        </p>
        <div className="space-y-3">
          {PROVENANCE_SOURCES.map((src) => (
            <div
              key={src.id}
              className="rounded-xl border border-[#242830] bg-[#121418] p-4 sm:p-5"
            >
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <span className="inline-block rounded border border-[#CFA758]/30 bg-[#CFA758]/10 px-2 py-0.5 text-[10px] font-medium uppercase tracking-wider text-[#E5C97B]">
                    {src.category}
                  </span>
                  <h3 className="mt-1.5 text-sm font-semibold text-[#F4F1EA] sm:text-base">
                    {src.name}
                  </h3>
                  <p className="text-xs text-[#7E7A72]">
                    {src.organization} · {src.releaseOrYear}
                  </p>
                </div>
                <a
                  href={src.url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#CFA758]/35 px-3 py-1.5 text-xs font-medium text-[#E5C97B] transition-colors hover:bg-[#CFA758]/10"
                >
                  <span>Visit source</span>
                  <ExternalLink className="h-3.5 w-3.5" />
                </a>
              </div>
              <p className="mt-2.5 text-xs leading-relaxed text-[#A39E95] sm:text-sm">{src.role}</p>
              <p className="mt-1.5 font-mono text-[11px] text-[#7E7A72]">
                Repository evidence: {src.repoEvidence} · {src.attributionNote}
              </p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
