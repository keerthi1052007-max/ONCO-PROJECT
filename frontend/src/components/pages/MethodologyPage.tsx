import React, { useState } from 'react';
import { Database, GitBranch, Layers, ShieldCheck } from 'lucide-react';
import { DataMethodNote } from '../DataMethodNote';
import { RevealSection } from '../MotionPrimitives';

const PIPELINE_STAGES = [
  {
    id: 'rna',
    label: '1. KEGG PathwayLayer',
    dims: '800 RNA → 24 Pathways (1,595 edges)',
    detail:
      'Maps 800 high-variance KEGG genes strictly to their 24 biological pathways via a masked weight matrix with zero cross-pathway leakage.',
  },
  {
    id: 'drug',
    label: '2. Drug Encoder',
    dims: '512-bit Morgan FP (radius 2)',
    detail:
      'Encodes the canonical SMILES chemical fingerprint of any of the 234 supported GDSC2 compounds into a dense 256-d query vector.',
  },
  {
    id: 'attention',
    label: '3. Cross-Attention + Omics',
    dims: '4-Head Attention + 506 Omics',
    detail:
      'Drug embeddings query the 24 pathway tokens via 4-head cross-attention, then fuse with 305 mutation and 201 CNV features.',
  },
  {
    id: 'output',
    label: '4. 3-Seed Ensemble Head',
    dims: 'Seeds 42, 43, 44 → LN_IC50',
    detail:
      'Three independently initialized BINN checkpoints run in eval mode and average their predictions into the final LN_IC50 estimate.',
  },
] as const;

export const MethodologyPage: React.FC = () => {
  const [activeStage, setActiveStage] = useState<string>('rna');
  const stageInfo = PIPELINE_STAGES.find((s) => s.id === activeStage) || PIPELINE_STAGES[0];
  return (
    <div className="space-y-12">
      <div className="space-y-2">
        <div className="text-xs font-medium uppercase tracking-[0.14em] text-[#D4AF37]">
          How It Works
        </div>
        <h1 className="font-display text-3xl font-medium tracking-[-0.015em] text-[#F4F1EA] sm:text-4xl">
          Simple Guide to Our Data &amp; AI Model
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-[#A3A8B3]">
          OncoPredict looks at a cancer cell&apos;s DNA and gene activity, compares it with a
          drug&apos;s chemical structure, and estimates how strongly that drug slows the cancer cells
          down in a lab dish.
        </p>
      </div>

      {/* Dataset Cards */}
      <section className="grid grid-cols-1 gap-5 md:grid-cols-2">
        <div className="rounded-2xl border border-[#242830] bg-[#121418] p-6">
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-[#D4AF37]">
            <Database className="h-4 w-4" />
            <span>What We Predict</span>
          </div>
          <h2 className="font-display mt-2 text-xl font-medium tracking-[-0.01em] text-[#F4F1EA] sm:text-2xl">
            Lab Drug Sensitivity (LN_IC50)
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-[#A3A8B3]">
            Using the public <strong className="text-[#F4F1EA]">GDSC2</strong> lab dataset (234
            anti-cancer compounds tested on 944 cancer cell lines), our model predicts{' '}
            <code className="font-mono text-[#E5C97B]">LN_IC50</code> — the dose needed to cut
            cancer cell growth in half.{' '}
            <strong className="text-[#F4F1EA]">Lower numbers mean the drug works better</strong> on
            that cell line.
          </p>
        </div>

        <div className="rounded-2xl border border-[#242830] bg-[#121418] p-6">
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-[#D4AF37]">
            <ShieldCheck className="h-4 w-4" />
            <span>Fair Testing (No Cheating)</span>
          </div>
          <h2 className="font-display mt-2 text-xl font-medium tracking-[-0.01em] text-[#F4F1EA] sm:text-2xl">
            Tested on Unseen Cancer Cell Lines
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-[#A3A8B3]">
            The model learns from <strong className="text-[#F4F1EA]">660</strong> cell lines, is
            tuned on <strong className="text-[#F4F1EA]">142</strong> separate cell lines, and is
            graded on <strong className="text-[#F4F1EA]">142</strong> completely unseen cell lines.
            All cleanup and scaling rules are fit strictly on the 660 training cell lines.
          </p>
        </div>
      </section>

      {/* Clean Model Architecture Flow Diagram */}
      <RevealSection delayMs={80}>
        <section className="rounded-2xl border border-[#242830] bg-[#121418] p-6 sm:p-8">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-[#D4AF37]">
                <Layers className="h-4 w-4" />
                <span>Interactive Architecture Explorer</span>
              </div>
              <h2 className="font-display mt-2 text-2xl font-medium tracking-[-0.01em] text-[#F4F1EA]">
                How the Biologically-Informed Neural Network Connects Inputs
              </h2>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {PIPELINE_STAGES.map((stage) => (
                <button
                  key={stage.id}
                  type="button"
                  aria-pressed={activeStage === stage.id}
                  onClick={() => setActiveStage(stage.id)}
                  className={`rounded-md px-2.5 py-1.5 text-xs font-medium transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#CFA758]/70 ${
                    activeStage === stage.id
                      ? 'bg-[#CFA758] text-[#0A0B0D]'
                      : 'border border-[#242830] bg-[#171A20] text-[#A3A8B3] hover:border-[#CFA758]/40 hover:text-[#F4F1EA]'
                  }`}
                >
                  {stage.label}
                </button>
              ))}
            </div>
          </div>

          <div
            key={stageInfo.id}
            className="onco-result-reveal mt-4 rounded-xl border border-[#CFA758]/30 bg-[#0E0F12] px-4 py-3 text-xs"
          >
            <span className="font-mono font-medium text-[#E5C97B]">{stageInfo.dims}</span>
            <span className="mx-2 text-[#6E7480]">·</span>
            <span className="text-[#A3A8B3]">{stageInfo.detail}</span>
          </div>

        <div className="mt-6 grid grid-cols-1 items-center gap-4 lg:grid-cols-11">
          {/* Left Column: 3 Input Branches */}
          <div className="space-y-3 lg:col-span-5">
            {/* Branch 1 */}
            <div className="flex flex-col items-stretch gap-2 sm:flex-row sm:items-center">
              <div className="flex-1 rounded-lg border border-[#242830] bg-[#171A20] px-3.5 py-2.5">
                <div className="font-mono text-[11px] text-[#D4AF37]">RNA-seq (800)</div>
                <div className="text-xs font-medium text-[#F4F1EA]">Gene Activity</div>
              </div>
              <span className="hidden text-xs text-[#6E7480] sm:inline">→</span>
              <div className="flex-1 rounded-lg border border-[#242830] bg-[#171A20] px-3.5 py-2.5">
                <div className="font-mono text-[11px] text-[#E5C97B]">KEGG PathwayLayer</div>
                <div className="text-xs font-medium text-[#F4F1EA]">24 Biological Pathways</div>
              </div>
            </div>

            {/* Branch 2 */}
            <div className="flex flex-col items-stretch gap-2 sm:flex-row sm:items-center">
              <div className="flex-1 rounded-lg border border-[#242830] bg-[#171A20] px-3.5 py-2.5">
                <div className="font-mono text-[11px] text-[#D4AF37]">Morgan FP (512)</div>
                <div className="text-xs font-medium text-[#F4F1EA]">Drug Structure</div>
              </div>
              <span className="hidden text-xs text-[#6E7480] sm:inline">→</span>
              <div className="flex-1 rounded-lg border border-[#242830] bg-[#171A20] px-3.5 py-2.5">
                <div className="font-mono text-[11px] text-[#E5C97B]">Drug Encoder</div>
                <div className="text-xs font-medium text-[#F4F1EA]">Drug Representation</div>
              </div>
            </div>

            {/* Branch 3 */}
            <div className="flex flex-col items-stretch gap-2 sm:flex-row sm:items-center">
              <div className="flex-1 rounded-lg border border-[#242830] bg-[#171A20] px-3.5 py-2.5">
                <div className="font-mono text-[11px] text-[#D4AF37]">Mut (305) + CNV (201)</div>
                <div className="text-xs font-medium text-[#F4F1EA]">DNA Alterations</div>
              </div>
              <span className="hidden text-xs text-[#6E7480] sm:inline">→</span>
              <div className="flex-1 rounded-lg border border-[#242830] bg-[#171A20] px-3.5 py-2.5">
                <div className="font-mono text-[11px] text-[#E5C97B]">Genomics Encoder</div>
                <div className="text-xs font-medium text-[#F4F1EA]">Multi-Omics Features</div>
              </div>
            </div>
          </div>

          <div className="hidden text-center text-sm text-[#6E7480] lg:col-span-1 lg:block">→</div>

          {/* Middle: Cross-Attention + Fusion */}
          <div className="space-y-3 lg:col-span-3">
            <div className="rounded-xl border border-[#D4AF37]/30 bg-[#171A20] p-4">
              <div className="font-mono text-[11px] text-[#D4AF37]">CROSS-ATTENTION</div>
              <div className="mt-1 text-sm font-semibold text-[#F4F1EA]">
                Drug-to-Pathway Attention
              </div>
              <p className="mt-1 text-xs text-[#A3A8B3]">
                Drug representation queries the 24 KEGG pathways.
              </p>
            </div>
            <div className="rounded-xl border border-[#242830] bg-[#171A20] p-4">
              <div className="font-mono text-[11px] text-[#E5C97B]">FUSION</div>
              <div className="mt-1 text-sm font-semibold text-[#F4F1EA]">
                Combined Representations
              </div>
              <p className="mt-1 text-xs text-[#A3A8B3]">
                Blends pathway, attention, drug, and genomics vectors.
              </p>
            </div>
          </div>

          <div className="hidden text-center text-sm text-[#6E7480] lg:col-span-1 lg:block">→</div>

          {/* Output */}
          <div className="rounded-xl border border-[#D4AF37]/50 bg-[#171A20] p-4 text-center lg:col-span-1">
            <div className="font-mono text-[11px] text-[#D4AF37]">HEAD</div>
            <div className="mt-1 font-mono text-base font-semibold text-[#E5C97B]">LN_IC50</div>
            <div className="mt-1 text-[11px] text-[#6E7480]">3-seed mean</div>
          </div>
        </div>

        <DataMethodNote
          category="Illustrative Diagram"
          source="src/models/biological_nn.py (BiologicallyInformedNN)"
          method="Matches exact code dimensions: 800 RNA -> 24 KEGG pathways (1,595 edges), 512 Morgan FP, 506 omics (305 Mut + 201 CNV)."
          version="V2 D_rna_mut_cnv_drug"
        />
      </section>
      </RevealSection>

      {/* Four Clues */}
      <section className="space-y-4">
        <h2 className="font-display text-2xl font-medium tracking-[-0.01em] text-[#F4F1EA]">
          Four Clues the Model Reads (1,818 Inputs)
        </h2>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[
            {
              title: 'Gene Activity (RNA-seq)',
              dims: '800 features',
              detail:
                'Shows which of 800 key cancer genes are turned up or turned down inside the cell.',
            },
            {
              title: 'DNA Mutations',
              dims: '305 features',
              detail:
                'Tracks which of 150 commonly mutated cancer genes are broken, plus overall mutation load.',
            },
            {
              title: 'Extra or Missing Genes (CNV)',
              dims: '201 features',
              detail:
                'Captures whether the cancer cell has extra copies or missing copies of 200 genes.',
            },
            {
              title: 'Drug Chemical Barcode',
              dims: '512 features',
              detail:
                'Turns the drug’s 2D molecular structure into a 512-bit fingerprint so the AI can recognize chemical patterns.',
            },
          ].map((mod) => (
            <div key={mod.title} className="rounded-xl border border-[#242830] bg-[#121418] p-5">
              <div className="flex items-center justify-between">
                <span className="font-mono text-xs text-[#D4AF37]">{mod.dims}</span>
                <GitBranch className="h-3.5 w-3.5 text-[#6E7480]" />
              </div>
              <h3 className="mt-1.5 text-lg font-semibold text-[#F4F1EA]">{mod.title}</h3>
              <p className="mt-2 text-xs leading-relaxed text-[#A3A8B3]">{mod.detail}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
