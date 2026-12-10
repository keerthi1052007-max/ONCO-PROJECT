import React, { useMemo, useState } from 'react';
import { Atom, ChevronDown, ChevronUp, Maximize2, Search, X } from 'lucide-react';
import type { DrugInfo } from '../../types/oncopredict';
import { DataMethodNote } from '../DataMethodNote';
import { ModalDialog } from '../ModalDialog';

interface DrugExplorerPageProps {
  apiBase: string;
  drugs: DrugInfo[];
  apiOnline: boolean | null;
}

export const DrugExplorerPage: React.FC<DrugExplorerPageProps> = ({
  apiBase,
  drugs,
  apiOnline,
}) => {
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState<DrugInfo | null>(null);
  const [svgFailed, setSvgFailed] = useState(false);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [expandedSvg, setExpandedSvg] = useState(false);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return drugs.slice(0, 60);
    return drugs
      .filter(
        (d) =>
          d.name.toLowerCase().includes(q) ||
          (d.putative_target && d.putative_target.toLowerCase().includes(q)) ||
          (d.pathway_name && d.pathway_name.toLowerCase().includes(q))
      )
      .slice(0, 60);
  }, [drugs, query]);

  const activeDrug = selected || filtered[0] || null;

  return (
    <div className="space-y-8">
      <div className="space-y-2">
        <div className="text-xs font-medium uppercase tracking-[0.14em] text-[#D4AF37]">
          Chemical Catalogue
        </div>
        <h1 className="font-display text-3xl font-medium tracking-[-0.015em] text-[#F4F1EA] sm:text-4xl">
          GDSC2 Drug Explorer
        </h1>
        <p className="max-w-2xl text-sm text-[#A3A8B3]">
          Search the 234 GDSC2 compounds by name, biological target, or signaling pathway.
        </p>
      </div>

      {/* Search bar */}
      <div className="flex items-center gap-3 rounded-xl border border-[#242830] bg-[#121418] px-4 py-3">
        <Search className="h-4 w-4 text-[#6E7480]" />
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search compound name, target (e.g. EGFR, MEK1), or pathway..."
          className="w-full bg-transparent text-sm text-[#F4F1EA] placeholder-[#6E7480] focus:outline-none"
        />
        <span className="shrink-0 font-mono text-xs text-[#6E7480]">{drugs.length} compounds</span>
      </div>

      {drugs.length === 0 ? (
        <div className="rounded-xl border border-[#242830] bg-[#121418] p-10 text-center text-sm text-[#A3A8B3]">
          Compound catalogue loads from <code className="font-mono">/metadata</code> when the
          backend API is running at <code className="font-mono">{apiBase}</code>.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Compound List */}
          <div className="max-h-[520px] space-y-2 overflow-y-auto pr-1 lg:col-span-5">
            {filtered.map((drug) => {
              const isActive = activeDrug?.name === drug.name;
              return (
                <button
                  key={drug.name}
                  type="button"
                  onClick={() => {
                    setSelected(drug);
                    setSvgFailed(false);
                  }}
                  className={`w-full rounded-xl border p-4 text-left transition-all duration-200 hover:-translate-y-px focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#CFA758]/70 ${
                    isActive
                      ? 'border-[#CFA758]/60 bg-[#171A20] shadow-sm'
                      : 'border-[#242830] bg-[#121418] hover:border-[#CFA758]/35'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-[#F4F1EA]">{drug.name}</span>
                    {typeof drug.ic50_median === 'number' && (
                      <span className="font-mono text-xs text-[#E5C97B]">
                        med {drug.ic50_median.toFixed(2)}
                      </span>
                    )}
                  </div>
                  <div className="mt-1 text-xs text-[#A3A8B3]">
                    {drug.putative_target || 'Unclassified'} ·{' '}
                    <span className="text-[#6E7480]">{drug.pathway_name || 'Unclassified'}</span>
                  </div>
                </button>
              );
            })}
          </div>

          {/* Selected Compound Detail */}
          <div className="rounded-2xl border border-[#242830] bg-[#121418] p-6 lg:col-span-7">
            {activeDrug ? (
              <div key={activeDrug.name} className="onco-result-reveal space-y-5">
                <div className="flex items-start justify-between border-b border-[#242830] pb-4">
                  <div>
                    <div className="text-xs font-medium uppercase tracking-wider text-[#D4AF37]">
                      Compound Profile
                    </div>
                    <h2 className="font-display mt-1 text-2xl font-medium tracking-[-0.01em] text-[#F4F1EA] sm:text-[28px]">
                      {activeDrug.name}
                    </h2>
                  </div>
                  {apiOnline && !svgFailed && (
                    <button
                      type="button"
                      title="Expand molecular structure"
                      aria-label="Expand molecular structure"
                      onClick={() => setExpandedSvg(true)}
                      className="rounded-md border border-[#242830] bg-[#171A20] p-2 text-[#A3A8B3] transition-colors hover:border-[#D4AF37]/50 hover:text-[#E5C97B] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4AF37]/60"
                    >
                      <Maximize2 className="h-4 w-4" />
                    </button>
                  )}
                </div>

                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <div className="rounded-lg border border-[#242830] bg-[#171A20] p-4">
                    <div className="text-xs uppercase tracking-wider text-[#6E7480]">
                      Putative Target
                    </div>
                    <div className="mt-1 text-sm font-medium text-[#F4F1EA]">
                      {activeDrug.putative_target || 'Unclassified'}
                    </div>
                  </div>
                  <div className="rounded-lg border border-[#242830] bg-[#171A20] p-4">
                    <div className="text-xs uppercase tracking-wider text-[#6E7480]">
                      Signaling Pathway
                    </div>
                    <div className="mt-1 text-sm font-medium text-[#F4F1EA]">
                      {activeDrug.pathway_name || 'Unclassified'}
                    </div>
                  </div>
                </div>

                {/* Small 2D Structure */}
                <div className="rounded-xl border border-[#242830] bg-[#0A0B0D] p-4">
                  <div className="mb-2.5 flex items-center justify-between text-xs text-[#6E7480]">
                    <span>2D Molecular Structure</span>
                    <span className="font-mono">RDKit SVG</span>
                  </div>
                  {apiOnline && !svgFailed ? (
                    <div className="flex justify-center rounded-lg bg-[#F4F1EA] p-3">
                      <img
                        src={`${apiBase}/molecule/${encodeURIComponent(activeDrug.name)}`}
                        alt={`2D structure of ${activeDrug.name}`}
                        onError={() => setSvgFailed(true)}
                        className="h-40 object-contain"
                      />
                    </div>
                  ) : (
                    <div className="flex flex-col items-center justify-center py-8 text-center text-xs text-[#6E7480]">
                      <Atom className="mb-2 h-5 w-5 text-[#6E7480]" />
                      <span>2D structure renders when the backend API is running.</span>
                    </div>
                  )}
                </div>

                {/* Expandable Chemical & Assay Details */}
                <div className="rounded-xl border border-[#242830] bg-[#171A20]">
                  <button
                    type="button"
                    onClick={() => setDetailsOpen((o) => !o)}
                    className="flex w-full items-center justify-between px-4 py-3 text-left text-xs font-medium text-[#F4F1EA] hover:text-[#E5C97B] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4AF37]/60"
                  >
                    <span>GDSC2 Assay Statistics &amp; Fingerprint Metadata</span>
                    {detailsOpen ? (
                      <ChevronUp className="h-4 w-4 text-[#A3A8B3]" />
                    ) : (
                      <ChevronDown className="h-4 w-4 text-[#A3A8B3]" />
                    )}
                  </button>

                  {detailsOpen && (
                    <div className="grid grid-cols-1 gap-3 border-t border-[#242830] px-4 py-3 text-xs sm:grid-cols-3">
                      <div>
                        <div className="text-[#6E7480]">GDSC2 Mean LN_IC50</div>
                        <div className="mt-0.5 font-mono text-sm text-[#E5C97B]">
                          {typeof activeDrug.ic50_mean === 'number'
                            ? activeDrug.ic50_mean.toFixed(3)
                            : 'N/A'}
                        </div>
                      </div>
                      <div>
                        <div className="text-[#6E7480]">GDSC2 Median LN_IC50</div>
                        <div className="mt-0.5 font-mono text-sm text-[#E5C97B]">
                          {typeof activeDrug.ic50_median === 'number'
                            ? activeDrug.ic50_median.toFixed(3)
                            : 'N/A'}
                        </div>
                      </div>
                      <div>
                        <div className="text-[#6E7480]">Model Representation</div>
                        <div className="mt-0.5 font-mono text-sm text-[#F4F1EA]">
                          512-bit ECFP4 (r=2)
                        </div>
                      </div>
                    </div>
                  )}
                </div>
                <DataMethodNote
                  category="Measured Data"
                  source="GET /metadata & GET /molecule/{drug_name} (models/drug_metadata.json)"
                  method="RDKit SVG from SMILES; GDSC2 mean/median LN_IC50 aggregated across screened cell lines."
                />
              </div>
            ) : null}
          </div>
        </div>
      )}

      <ModalDialog
        open={Boolean(expandedSvg && activeDrug)}
        onClose={() => setExpandedSvg(false)}
        labelledBy="explorer-mol-dialog-title"
      >
        {activeDrug && (
          <>
            <div className="mb-4 flex items-center justify-between">
              <h1 id="explorer-mol-dialog-title" className="text-lg font-semibold text-[#F4F1EA]">
                {activeDrug.name}
              </h1>
              <button
                type="button"
                aria-label="Close structure preview"
                onClick={() => setExpandedSvg(false)}
                className="rounded-md p-1.5 text-[#A3A8B3] hover:bg-[#171A20] hover:text-[#F4F1EA] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#CFA758]/70"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <div className="flex justify-center rounded-xl bg-[#F4F1EA] p-6">
              <img
                src={`${apiBase}/molecule/${encodeURIComponent(activeDrug.name)}`}
                alt={`Expanded 2D structure of ${activeDrug.name}`}
                className="max-h-72 object-contain"
              />
            </div>
          </>
        )}
      </ModalDialog>
    </div>
  );
};
