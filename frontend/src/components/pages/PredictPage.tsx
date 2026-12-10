import React, { useMemo, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  FlaskConical,
  Info,
  Loader2,
  Maximize2,
  X,
} from 'lucide-react';
import { RESEARCH_PRESETS } from '../../data/benchmarks';
import type { DrugInfo, PredictionResult } from '../../types/oncopredict';
import { DataMethodNote } from '../DataMethodNote';
import { ModalDialog } from '../ModalDialog';
import { AnimatedNumber } from '../MotionPrimitives';
import { SearchableSelect } from '../SearchableSelect';
import type { SelectOption } from '../SearchableSelect';

interface PredictPageProps {
  apiBase: string;
  cellLines: string[];
  drugs: DrugInfo[];
  apiOnline: boolean | null;
}

export const PredictPage: React.FC<PredictPageProps> = ({
  apiBase,
  cellLines,
  drugs,
  apiOnline,
}) => {
  const [selectedCell, setSelectedCell] = useState<string>('A549');
  const [selectedDrug, setSelectedDrug] = useState<string>('Erlotinib');
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [svgFailed, setSvgFailed] = useState<boolean>(false);
  const [moleculeExpanded, setMoleculeExpanded] = useState<boolean>(false);
  const [showAllPathways, setShowAllPathways] = useState<boolean>(false);
  const [showInterpretationGuide, setShowInterpretationGuide] = useState<boolean>(false);

  const cellOptions: SelectOption[] = useMemo(
    () => cellLines.map((c) => ({ value: c, label: c })),
    [cellLines]
  );

  const drugOptions: SelectOption[] = useMemo(
    () =>
      drugs.map((d) => ({
        value: d.name,
        label: d.name,
        sublabel: `${d.putative_target || 'Unclassified'} · ${d.pathway_name || 'Unclassified'}`,
      })),
    [drugs]
  );

  const runPrediction = async (cellOverride?: string, drugOverride?: string) => {
    const cell = cellOverride ?? selectedCell;
    const drug = drugOverride ?? selectedDrug;
    if (!cell || !drug) {
      setError('Please select both a cancer cell line and a GDSC2 compound.');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);
    setSvgFailed(false);
    setShowAllPathways(false);
    setShowInterpretationGuide(false);
    try {
      const res = await fetch(`${apiBase}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cell_line: cell, drug }),
      });
      const data = await res.json();
      if (!res.ok) {
        const detailMsg =
          typeof data?.detail === 'string'
            ? data.detail
            : data?.detail?.message || 'Prediction request failed.';
        throw new Error(detailMsg);
      }
      setResult(data);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to reach inference backend. Start the backend API to run live predictions.'
      );
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  const seedEntries = useMemo(() => {
    if (!result?.seed_predictions) return [];
    return Object.entries(result.seed_predictions).sort(([a], [b]) => Number(a) - Number(b));
  }, [result]);

  const seedRange = useMemo(() => {
    if (seedEntries.length === 0) return { min: -5, max: 5 };
    const vals = seedEntries.map(([, v]) => v);
    const min = Math.min(...vals);
    const max = Math.max(...vals);
    const pad = Math.max(0.5, (max - min) * 0.4);
    return { min: min - pad, max: max + pad };
  }, [seedEntries]);

  const displayedPathways = useMemo(() => {
    if (!result?.top_pathways) return [];
    return showAllPathways ? result.top_pathways : result.top_pathways.slice(0, 5);
  }, [result, showAllPathways]);

  const maxAttn = useMemo(() => {
    if (!result?.top_pathways || result.top_pathways.length === 0) return 0.1;
    return Math.max(...result.top_pathways.map((p) => p.attention), 1e-4);
  }, [result]);

  return (
    <div className="space-y-8">
      <div className="space-y-2">
        <div className="text-xs font-medium uppercase tracking-[0.14em] text-[#D4AF37]">
          Preclinical Inference
        </div>
        <h1 className="font-display text-3xl font-medium tracking-[-0.015em] text-[#F4F1EA] sm:text-4xl">
          Drug Response Prediction
        </h1>
        <p className="max-w-2xl text-sm text-[#A3A8B3]">
          Select a cancer cell line and GDSC2 compound to compute a preclinical{' '}
          <code className="font-mono text-[#E5C97B]">LN_IC50</code> estimate. Lower values indicate
          stronger in-vitro potency.
        </p>
      </div>

      {/* Presets */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="mr-1 text-xs font-medium text-[#6E7480]">Presets:</span>
        {RESEARCH_PRESETS.map((p) => {
          const isActive = selectedCell === p.cell && selectedDrug === p.drug;
          return (
            <button
              key={`${p.cell}-${p.drug}`}
              type="button"
              onClick={() => {
                setSelectedCell(p.cell);
                setSelectedDrug(p.drug);
                runPrediction(p.cell, p.drug);
              }}
              className={`rounded-full border px-3 py-1.5 text-xs font-medium transition-all duration-200 hover:-translate-y-px active:translate-y-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#CFA758]/70 ${
                isActive
                  ? 'border-[#CFA758]/60 bg-[#CFA758]/10 text-[#F4F1EA]'
                  : 'border-[#242830] bg-[#121418] text-[#A3A8B3] hover:border-[#CFA758]/40 hover:text-[#F4F1EA]'
              }`}
            >
              <span className="text-[#E5C97B]">{p.cell}</span> × {p.drug}
            </button>
          );
        })}
      </div>

      {/* Selector Panel */}
      <div className="rounded-2xl border border-[#242830] bg-[#121418] p-6">
        <div className="grid grid-cols-1 gap-5 md:grid-cols-12 md:items-end">
          <div className="md:col-span-5">
            <SearchableSelect
              id="cell-line-select"
              label={`Cancer Cell Line (${cellLines.length || 0} loaded)`}
              placeholder="Search cell line (e.g. A549)..."
              options={cellOptions}
              value={selectedCell}
              onChange={(val) => {
                setSelectedCell(val);
                setResult(null);
                setError(null);
              }}
              disabled={cellLines.length === 0}
            />
          </div>

          <div className="md:col-span-5">
            <SearchableSelect
              id="drug-select"
              label={`GDSC2 Compound (${drugs.length || 0} loaded)`}
              placeholder="Search compound (e.g. Erlotinib)..."
              options={drugOptions}
              value={selectedDrug}
              onChange={(val) => {
                setSelectedDrug(val);
                setResult(null);
                setError(null);
              }}
              disabled={drugs.length === 0}
            />
          </div>

          <div className="md:col-span-2">
            <button
              type="button"
              disabled={loading || apiOnline === false}
              onClick={() => runPrediction()}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#D4AF37] px-4 py-3 text-sm font-medium text-[#0A0B0D] transition-all hover:bg-[#E5C97B] active:translate-y-px focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4AF37] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>Running</span>
                </>
              ) : (
                <>
                  <FlaskConical className="h-4 w-4" />
                  <span>Predict</span>
                </>
              )}
            </button>
          </div>
        </div>

        {apiOnline === false && (
          <div className="mt-4 flex items-center gap-2 rounded-lg border border-[#242830] bg-[#171A20] px-4 py-3 text-xs text-[#A3A8B3]">
            <Info className="h-4 w-4 shrink-0 text-[#D4AF37]" />
            <span>
              Backend API is offline at <code className="font-mono">{apiBase}</code>. Start the
              server to run live predictions.
            </span>
          </div>
        )}
      </div>

      {/* Error State */}
      {error && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-xl border border-[#D4AF37]/40 bg-[#171A20] p-4 text-sm text-[#F4F1EA]"
        >
          <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-[#D4AF37]" />
          <div>
            <div className="font-medium text-[#E5C97B]">Prediction Unavailable</div>
            <div className="mt-0.5 text-xs text-[#A3A8B3]">{error}</div>
          </div>
        </div>
      )}

      {/* Result Section */}
      {result ? (
        <div
          key={`${result.cell_line}-${result.drug}-${result.predicted_ic50}`}
          className="onco-result-reveal space-y-6"
        >
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* A. Primary Prediction Result + Compact Seed Comparison */}
            <div className="rounded-2xl border border-[#D4AF37]/30 bg-[#121418] p-6 lg:col-span-8">
              <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#242830] pb-5">
                <div>
                  <div className="text-xs font-medium uppercase tracking-wider text-[#A3A8B3]">
                    Preclinical Research Estimate
                  </div>
                  <h2 className="font-display mt-1 text-2xl font-medium tracking-[-0.01em] text-[#F4F1EA] sm:text-[28px]">
                    {result.cell_line} <span className="text-[#6E7480]">×</span> {result.drug}
                  </h2>
                  <div className="mt-1 flex flex-wrap gap-3 text-xs text-[#6E7480]">
                    {result.sanger_model_id && (
                      <span className="font-mono">{result.sanger_model_id}</span>
                    )}
                    {result.cell_split && <span>Split: {result.cell_split}</span>}
                    {result.putative_target && <span>Target: {result.putative_target}</span>}
                  </div>
                </div>

                <div className="text-left sm:text-right">
                  <div className="text-xs font-medium uppercase tracking-wider text-[#A3A8B3]">
                    Predicted LN_IC50
                  </div>
                  <div className="mt-1 font-mono text-4xl font-semibold tracking-tight text-[#E5C97B]">
                    <AnimatedNumber value={result.predicted_ic50} decimals={4} durationMs={650} />
                  </div>
                  {typeof result.ensemble_std === 'number' && (
                    <div className="mt-1 font-mono text-xs text-[#6E7480]">
                      Ensemble SD: ±{result.ensemble_std.toFixed(4)}
                    </div>
                  )}
                </div>
              </div>

              {/* Compact 3-Seed Horizontal Dot/Bar Comparison */}
              {seedEntries.length > 0 && (
                <div className="mt-5 rounded-xl border border-[#242830] bg-[#171A20] p-4">
                  <div className="mb-3 flex items-center justify-between text-xs">
                    <span className="font-medium text-[#A3A8B3]">
                      3-Seed Ensemble Consistency (LN_IC50)
                    </span>
                    <span className="font-mono text-[#6E7480]">
                      Mean: {result.predicted_ic50.toFixed(4)}
                    </span>
                  </div>
                  <div className="space-y-2.5">
                    {seedEntries.map(([seed, val]) => {
                      const pct = Math.min(
                        96,
                        Math.max(4, ((val - seedRange.min) / (seedRange.max - seedRange.min)) * 100)
                      );
                      return (
                        <div key={seed} className="flex items-center gap-3 text-xs">
                          <span className="w-16 shrink-0 font-mono text-[#6E7480]">Seed {seed}</span>
                          <div className="relative h-2 flex-1 rounded-full bg-[#0A0B0D]">
                            <div
                              className="absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border border-[#0A0B0D] bg-[#D4AF37] transition-all duration-500 ease-out"
                              style={{ left: `${pct}%` }}
                            />
                          </div>
                          <span className="w-16 shrink-0 text-right font-mono text-[#F4F1EA]">
                            {val.toFixed(4)}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="mt-4 text-xs leading-relaxed text-[#6E7480]">
                {result.research_note ||
                  'Raw LN_IC50 research estimate from the V2 ensemble. Not calibrated for clinical use.'}
              </div>

              <DataMethodNote
                category="Model-Derived Output"
                source="POST /predict (src/api/v2_inference.py)"
                method="Arithmetic mean and population SD across 3 frozen BINN checkpoints evaluated in no_grad() mode."
                version={`${result.model_info?.model_id || 'v2_D_rna_mut_cnv_drug'} · seeds [${(result.model_info?.ensemble_seeds || [42, 43, 44]).join(', ')}]`}
              />
            </div>

            {/* B & D. Compact Molecular Structure + Input Availability */}
            <div className="flex flex-col gap-5 lg:col-span-4">
              {/* Small 2D Molecule Card */}
              <div className="rounded-2xl border border-[#242830] bg-[#121418] p-5">
                <div className="mb-3 flex items-center justify-between">
                  <span className="text-xs font-medium uppercase tracking-wider text-[#A3A8B3]">
                    2D Structure
                  </span>
                  {!svgFailed && (
                    <button
                      type="button"
                      title="Expand molecular structure"
                      aria-label="Expand molecular structure"
                      onClick={() => setMoleculeExpanded(true)}
                      className="rounded p-1 text-[#A3A8B3] transition-colors hover:bg-[#171A20] hover:text-[#E5C97B] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4AF37]/60"
                    >
                      <Maximize2 className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>

                {!svgFailed ? (
                  <div className="group flex justify-center overflow-hidden rounded-lg bg-[#F4F1EA] p-2.5">
                    <img
                      src={`${apiBase}/molecule/${encodeURIComponent(result.drug)}`}
                      alt={`2D structure of ${result.drug}`}
                      onError={() => setSvgFailed(true)}
                      className="h-32 object-contain transition-transform duration-300 group-hover:scale-105"
                    />
                  </div>
                ) : (
                  <div className="rounded-lg border border-[#242830] bg-[#0A0B0D] p-3 font-mono text-[11px] break-all text-[#A3A8B3]">
                    {result.smiles || 'Structure preview unavailable'}
                  </div>
                )}

                {result.smiles && !svgFailed && (
                  <div className="mt-2.5 truncate font-mono text-[11px] text-[#6E7480]">
                    {result.smiles}
                  </div>
                )}
                <DataMethodNote
                  category="Generated from canonical SMILES"
                  source="GET /molecule/{drug_name} (models/drug_metadata.json)"
                  method="RDKit MolDraw2DSVG rendered directly from canonical SMILES."
                />
              </div>

              {/* D. Compact Input Availability */}
              <div className="rounded-2xl border border-[#242830] bg-[#121418] p-5">
                <div className="mb-3 flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-[#A3A8B3]">
                  <Cpu className="h-3.5 w-3.5 text-[#D4AF37]" />
                  <span>Input Availability</span>
                </div>
                <div className="space-y-2 text-xs">
                  {[
                    {
                      label: 'RNA-seq (800)',
                      ok: result.profile_availability?.has_rna_profile !== false,
                    },
                    {
                      label: 'Mutation (305)',
                      ok: Boolean(
                        result.profile_availability?.has_mutation_profile ??
                          result.genomic_profile?.has_mutation
                      ),
                    },
                    {
                      label: 'CNV (201)',
                      ok: Boolean(
                        result.profile_availability?.has_cnv_profile ??
                          result.genomic_profile?.has_cnv
                      ),
                    },
                  ].map((item) => (
                    <div key={item.label} className="flex items-center justify-between">
                      <span className="text-[#A3A8B3]">{item.label}</span>
                      <span
                        className={`inline-flex items-center gap-1 font-medium ${
                          item.ok ? 'text-[#E5C97B]' : 'text-[#6E7480]'
                        }`}
                      >
                        <CheckCircle2 className="h-3 w-3" />
                        {item.ok ? 'Present' : 'Flagged 0'}
                      </span>
                    </div>
                  ))}
                  {typeof result.model_info?.inference_latency_ms === 'number' && (
                    <div className="flex items-center justify-between border-t border-[#242830] pt-2">
                      <span className="text-[#6E7480]">Latency</span>
                      <span className="font-mono text-[#E5C97B]">
                        {result.model_info.inference_latency_ms} ms
                      </span>
                    </div>
                  )}
                </div>
                <DataMethodNote
                  category="Measured Data"
                  source="artifacts/v2_inference_bundle/cell_features_raw.parquet"
                  method="Boolean availability flags (HAS_MUTATION_PROFILE, HAS_CNV_PROFILE) from Cell Model Passports."
                />
              </div>
            </div>
          </div>

          {/* Plain-Language Explanation ("What Does This Mean?") */}
          <div className="rounded-2xl border border-[#D4AF37]/30 border-l-4 border-l-[#D4AF37] bg-[#171A20] p-5">
            <div className="flex items-start gap-3">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#D4AF37]" />
              <div className="flex-1 space-y-2">
                <h3 className="text-sm font-semibold text-[#F4F1EA]">What Does This Mean?</h3>
                <p className="text-xs leading-relaxed text-[#A3A8B3]">
                  For <strong className="text-[#F4F1EA]">{result.cell_line}</strong> cells, the
                  model estimates an <code className="font-mono text-[#E5C97B]">LN_IC50</code> of{' '}
                  <strong className="font-mono text-[#E5C97B]">
                    {result.predicted_ic50.toFixed(4)}
                  </strong>{' '}
                  for <strong className="text-[#F4F1EA]">{result.drug}</strong>, representing the
                  logarithmic concentration associated with reducing cancer cell growth by 50% in a
                  laboratory experiment. A higher <code className="font-mono">LN_IC50</code>{' '}
                  generally means a higher concentration is needed to achieve that effect. This is
                  a preclinical cell-line prediction, not a prediction of patient response.
                </p>

                <div>
                  <button
                    type="button"
                    aria-expanded={showInterpretationGuide}
                    onClick={() => setShowInterpretationGuide((v) => !v)}
                    className="inline-flex items-center gap-1 text-xs font-medium text-[#D4AF37] transition-colors hover:text-[#E5C97B] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4AF37]/60"
                  >
                    <span>Learn how to interpret LN_IC50</span>
                    {showInterpretationGuide ? (
                      <ChevronUp className="h-3.5 w-3.5" />
                    ) : (
                      <ChevronDown className="h-3.5 w-3.5" />
                    )}
                  </button>

                  {showInterpretationGuide && (
                    <div className="mt-2.5 space-y-1.5 rounded-lg border border-[#242830] bg-[#121418] p-3.5 text-xs leading-relaxed text-[#A3A8B3]">
                      <p>
                        <strong className="text-[#F4F1EA]">Logarithmic scale:</strong>{' '}
                        <code className="font-mono text-[#E5C97B]">LN_IC50</code> is the natural
                        logarithm of the half-maximal inhibitory concentration (in µM). Lower values
                        indicate 50% growth inhibition at a lower lab concentration, while higher
                        values indicate a higher concentration is required.
                      </p>
                      <p>
                        <strong className="text-[#F4F1EA]">Ensemble SD:</strong> Shows how closely
                        the 3 model seeds (42, 43, 44) agree on this estimate; it is not a
                        calibrated confidence interval or a clinical sensitivity category.
                      </p>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>

          {/* C. Compact Biological Pathway Attention */}
          <div className="rounded-2xl border border-[#242830] bg-[#121418] p-6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-base font-semibold text-[#F4F1EA]">
                  KEGG Pathway Attention Weights
                </h3>
                <p className="mt-0.5 text-xs text-[#6E7480]">
                  Drug-to-pathway attention across the 3-seed BINN ensemble (descriptive model
                  weights only; not proof of causal biology).
                </p>
              </div>
              {result.top_pathways && result.top_pathways.length > 5 && (
                <button
                  type="button"
                  onClick={() => setShowAllPathways((p) => !p)}
                  className="inline-flex items-center gap-1 rounded-md border border-[#242830] bg-[#171A20] px-3 py-1.5 text-xs font-medium text-[#A3A8B3] transition-colors hover:border-[#D4AF37]/50 hover:text-[#E5C97B] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4AF37]/60"
                >
                  <span>{showAllPathways ? 'Show Top 5' : `Show All (${result.top_pathways.length})`}</span>
                  {showAllPathways ? (
                    <ChevronUp className="h-3.5 w-3.5" />
                  ) : (
                    <ChevronDown className="h-3.5 w-3.5" />
                  )}
                </button>
              )}
            </div>

            {displayedPathways.length > 0 ? (
              <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
                {displayedPathways.map((pw, idx) => {
                  const pct = Math.max(4, (pw.attention / maxAttn) * 100);
                  return (
                    <div key={pw.name} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className="truncate pr-2 text-[#F4F1EA]">{pw.name}</span>
                        <span className="font-mono text-[#E5C97B]">
                          {(pw.attention * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#0A0B0D]">
                        <div
                          className="onco-bar-grow h-full rounded-full bg-gradient-to-r from-[#C29B46] to-[#E5C97B]"
                          style={{
                            width: `${pct}%`,
                            animationDelay: `${Math.min(idx * 40, 280)}ms`,
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="mt-3 text-xs text-[#6E7480]">
                Drug signaling pathway: <span className="text-[#F4F1EA]">{result.drug_pathway || 'Unclassified'}</span>
              </div>
            )}

            <DataMethodNote
              category="Model-Derived Output"
              source="POST /predict -> top_pathways (BiologicallyInformedNN.forward_with_attention)"
              method="Mean 4-head drug-to-pathway attention weights across seeds 42, 43, 44 (descriptive only; non-causal)."
              version="GDSC2 + KEGG (24 pathways)"
            />
          </div>
        </div>
      ) : (
        <div className="rounded-2xl border border-dashed border-[#242830] bg-[#121418]/50 p-10 text-center">
          <FlaskConical className="mx-auto h-7 w-7 text-[#6E7480]" />
          <div className="mt-3 text-lg font-semibold text-[#F4F1EA]">No Prediction Executed Yet</div>
          <p className="mt-1 text-xs text-[#6E7480]">
            Choose a cell line and compound above, or click a research preset to run inference.
          </p>
        </div>
      )}

      {/* Expandable 2D Structure Modal */}
      <ModalDialog
        open={Boolean(moleculeExpanded && result)}
        onClose={() => setMoleculeExpanded(false)}
        labelledBy="predict-mol-dialog-title"
      >
        {result && (
          <>
            <div className="mb-4 flex items-center justify-between">
              <div>
                <div className="text-xs uppercase tracking-wider text-[#D4AF37]">
                  2D Molecular Structure
                </div>
                <h1 id="predict-mol-dialog-title" className="text-lg font-semibold text-[#F4F1EA]">
                  {result.drug}
                </h1>
              </div>
              <button
                type="button"
                aria-label="Close structure preview"
                onClick={() => setMoleculeExpanded(false)}
                className="rounded-md p-1.5 text-[#A3A8B3] hover:bg-[#171A20] hover:text-[#F4F1EA] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#CFA758]/70"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <div className="flex justify-center rounded-xl bg-[#F4F1EA] p-6">
              <img
                src={`${apiBase}/molecule/${encodeURIComponent(result.drug)}`}
                alt={`Expanded 2D structure of ${result.drug}`}
                className="max-h-72 object-contain"
              />
            </div>
            {result.smiles && (
              <div className="mt-4 rounded-lg border border-[#242830] bg-[#0A0B0D] p-3 font-mono text-xs break-all text-[#A3A8B3]">
                {result.smiles}
              </div>
            )}
          </>
        )}
      </ModalDialog>
    </div>
  );
};
