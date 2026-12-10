import React from 'react';
import { Database, GitBranch, Layers, ShieldCheck } from 'lucide-react';
import { DataMethodNote } from '../DataMethodNote';

export const MethodologyPage: React.FC = () => {
  return (
    <div className="space-y-12">
      <div className="space-y-2">
        <div className="text-xs font-medium uppercase tracking-[0.14em] text-[#D4AF37]">
          How It Works
        </div>
        <h1 className="text-3xl font-semibold text-[#F4F1EA]">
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
          <h2 className="mt-2 text-xl font-semibold text-[#F4F1EA]">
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
          <h2 className="mt-2 text-xl font-semibold text-[#F4F1EA]">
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
      <section className="rounded-2xl border border-[#242830] bg-[#121418] p-6 sm:p-8">
        <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-[#D4AF37]">
          <Layers className="h-4 w-4" />
          <span>Model Architecture Flow</span>
        </div>
        <h2 className="mt-2 text-2xl font-semibold text-[#F4F1EA]">
          How the Biologically-Informed Neural Network Connects Inputs
        </h2>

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

      {/* Four Clues */}
      <section className="space-y-4">
        <h2 className="text-2xl font-semibold text-[#F4F1EA]">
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
