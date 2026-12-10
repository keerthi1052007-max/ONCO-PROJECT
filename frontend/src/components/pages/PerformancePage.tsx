import React, { useState } from 'react';
import { Info } from 'lucide-react';
import { V1_BASELINE_METRICS, V2_BENCHMARK_METRICS } from '../../data/benchmarks';
import { DataMethodNote } from '../DataMethodNote';
import { RevealSection } from '../MotionPrimitives';

type MetricKey = 'r2Mean' | 'maeMean' | 'rmseMean' | 'pearsonMean' | 'perDrugPearsonMean';

const METRIC_META: Record<
  MetricKey,
  { label: string; direction: 'higher' | 'lower'; maxVal: number; note: string }
> = {
  r2Mean: {
    label: 'Global Test R²',
    direction: 'higher',
    maxVal: 0.85,
    note: 'Coefficient of determination across all 28,737 observed test pairs.',
  },
  maeMean: {
    label: 'Global Test MAE (LN_IC50)',
    direction: 'lower',
    maxVal: 1.7,
    note: 'Mean absolute error in natural-log IC50 units (lower is better).',
  },
  rmseMean: {
    label: 'Global Test RMSE (LN_IC50)',
    direction: 'lower',
    maxVal: 2.1,
    note: 'Root mean squared error across observed test pairs (lower is better).',
  },
  pearsonMean: {
    label: 'Global Pearson r',
    direction: 'higher',
    maxVal: 1.0,
    note: 'Global correlation (includes inter-drug potency baseline differences).',
  },
  perDrugPearsonMean: {
    label: 'Within-Drug Mean Pearson r',
    direction: 'higher',
    maxVal: 0.6,
    note: 'Mean per-drug cell-line ranking correlation across 234 GDSC2 drugs.',
  },
};

export const PerformancePage: React.FC = () => {
  const [metric, setMetric] = useState<MetricKey>('r2Mean');
  const meta = METRIC_META[metric];

  const modalities = [
    { id: 'A_rna_drug', title: 'A: RNA + Drug' },
    { id: 'B_rna_cnv_drug', title: 'B: RNA + CNV + Drug' },
    { id: 'C_rna_mut_drug', title: 'C: RNA + Mut + Drug' },
    { id: 'D_rna_mut_cnv_drug', title: 'D: Full Multi-Omics' },
  ];

  const modelColors: Record<string, string> = {
    Ridge: '#6E7480',
    MLP: '#A3A8B3',
    BINN: '#D4AF37',
  };

  return (
    <div className="space-y-12">
      <div className="space-y-2">
        <div className="text-xs font-medium uppercase tracking-[0.16em] text-[#D4AF37]">
          Audited Evaluation Results
        </div>
        <h1 className="font-display text-3xl font-medium tracking-[-0.015em] text-[#F4F1EA] sm:text-4xl">
          V1 &amp; V2 Model Performance
        </h1>
        <p className="max-w-3xl text-sm text-[#A3A8B3]">
          All metrics below are loaded directly from saved V1 (<code className="font-mono">model_metrics.json</code>)
          and V2 (<code className="font-mono">comparison_metrics.csv</code>) audit artifacts across
          142 unseen test cell lines (28,737 observed pairs).
        </p>
      </div>

      {/* Global vs Within-Drug Note */}
      <div className="flex items-start gap-3 rounded-xl border border-[#D4AF37]/30 bg-[#121418] p-4 text-xs leading-relaxed text-[#A3A8B3]">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#D4AF37]" />
        <div>
          <span className="font-semibold text-[#E5C97B]">Global vs. Within-Drug Metrics: </span>
          Global correlations (0.76–0.88) are higher than within-drug correlations (0.24–0.50)
          because global metrics capture inter-drug baseline potency shifts, whereas within-drug
          correlation measures cell-line stratification for each individual drug.
        </div>
      </div>

      {/* Interactive Metric Chart */}
      <section className="rounded-2xl border border-[#242830] bg-[#121418] p-6">
        <div className="flex flex-col justify-between gap-4 border-b border-[#242830] pb-5 lg:flex-row lg:items-center">
          <div>
            <h2 className="font-display text-xl font-medium tracking-[-0.01em] text-[#F4F1EA] sm:text-2xl">{meta.label}</h2>
            <p className="mt-1 text-xs text-[#6E7480]">{meta.note}</p>
          </div>

          <div className="flex flex-wrap gap-2">
            {(Object.keys(METRIC_META) as MetricKey[]).map((k) => (
              <button
                key={k}
                type="button"
                aria-pressed={metric === k}
                onClick={() => setMetric(k)}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#CFA758]/70 ${
                  metric === k
                    ? 'bg-[#D4AF37] text-[#0A0B0D]'
                    : 'border border-[#242830] bg-[#171A20] text-[#A3A8B3] hover:text-[#F4F1EA]'
                }`}
              >
                {METRIC_META[k].label.replace('Global Test ', '').replace(' (LN_IC50)', '')}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-6 grid grid-cols-1 gap-6 md:grid-cols-2">
          {modalities.map((mod) => {
            const rows = V2_BENCHMARK_METRICS.filter((r) => r.modality === mod.id);
            return (
              <div key={mod.id} className="rounded-xl border border-[#242830] bg-[#171A20] p-5">
                <div className="mb-4 flex items-center justify-between">
                  <span className="text-sm font-medium text-[#F4F1EA]">{mod.title}</span>
                  <span className="text-[11px] text-[#6E7480]">
                    {meta.direction === 'higher' ? 'Higher is better' : 'Lower is better'}
                  </span>
                </div>

                <div className="space-y-3.5">
                  {rows.map((row) => {
                    const val = row[metric];
                    const stdKey = metric.replace('Mean', 'Std') as keyof typeof row;
                    const stdVal = Number(row[stdKey] ?? 0);
                    const pct = Math.min(100, Math.max(4, (val / meta.maxVal) * 100));

                    return (
                      <div key={row.model} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span
                            className={`font-medium ${
                              row.model === 'BINN' ? 'text-[#E5C97B]' : 'text-[#A3A8B3]'
                            }`}
                          >
                            {row.model}
                          </span>
                          <span className="font-mono text-[#F4F1EA]">
                            {val.toFixed(4)}{' '}
                            <span className="text-[#6E7480]">± {stdVal.toFixed(4)}</span>
                          </span>
                        </div>
                        <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#0A0B0D]">
                          <div
                            className="h-full rounded-full transition-all duration-500 ease-out"
                            style={{
                              width: `${pct}%`,
                              backgroundColor: modelColors[row.model],
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>

        <DataMethodNote
          category="Audited Benchmark"
          source="research/v2_final_audit/comparison_metrics.csv"
          method="3-seed mean ± population SD across seeds 42, 43, 44 on 28,737 observed GDSC2 test pairs (142 unseen cell lines)."
          version="V2 run v2_20261206_215714 (commit d4687ee)"
        />
      </section>

      {/* V1 vs V2 Summary Table */}
      <RevealSection delayMs={100}>
      <section className="rounded-2xl border border-[#242830] bg-[#121418] p-6">
        <h2 className="font-display text-xl font-medium tracking-[-0.01em] text-[#F4F1EA] sm:text-2xl">
          V1 Historical Reference vs. V2 Full Multi-Omics (D)
        </h2>
        <p className="mt-1 text-xs text-[#A3A8B3]">
          <strong className="text-[#E5C97B]">Historical Reference Only (Not a Controlled Head-to-Head Comparison):</strong>{' '}
          V1 (<code className="font-mono">models/model_metrics.json</code>) and V2 (<code className="font-mono">comparison_metrics.csv</code>)
          originate from separate experimental pipelines (V1 Z-scored sparse VAFs; V2 kept VAFs unscaled in [0, 1] and averaged 3 seeds).
        </p>

        <div className="mt-5 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[#242830] text-[11px] uppercase tracking-[0.12em] text-[#6E7480]">
                <th scope="col" className="py-3 pr-4">Model / Version</th>
                <th scope="col" className="py-3 px-3 text-right">MAE ↓</th>
                <th scope="col" className="py-3 px-3 text-right">RMSE ↓</th>
                <th scope="col" className="py-3 px-3 text-right">R² ↑</th>
                <th scope="col" className="py-3 px-3 text-right">Global r ↑</th>
                <th scope="col" className="py-3 pl-3 text-right">Per-Drug r ↑</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#242830]/60">
              {V1_BASELINE_METRICS.map((v1) => (
                <tr key={v1.model} className="text-[#A3A8B3]">
                  <td className="py-3 pr-4 font-medium text-[#F4F1EA]">V1 · {v1.model}</td>
                  <td className="py-3 px-3 text-right font-mono">{v1.mae.toFixed(4)}</td>
                  <td className="py-3 px-3 text-right font-mono">{v1.rmse.toFixed(4)}</td>
                  <td className="py-3 px-3 text-right font-mono">{v1.r2.toFixed(4)}</td>
                  <td className="py-3 px-3 text-right font-mono">{v1.pearson.toFixed(4)}</td>
                  <td className="py-3 pl-3 text-right font-mono">
                    {v1.perDrugPearson !== null ? v1.perDrugPearson.toFixed(4) : '—'}
                  </td>
                </tr>
              ))}
              {V2_BENCHMARK_METRICS.filter((r) => r.modality === 'D_rna_mut_cnv_drug').map((v2) => (
                <tr
                  key={`v2-${v2.model}`}
                  className={v2.model === 'BINN' ? 'bg-[#D4AF37]/8 text-[#E5C97B]' : 'text-[#A3A8B3]'}
                >
                  <td className="py-3 pr-4 font-semibold">
                    V2 · {v2.model} (3-seed mean)
                  </td>
                  <td className="py-3 px-3 text-right font-mono">{v2.maeMean.toFixed(4)}</td>
                  <td className="py-3 px-3 text-right font-mono">{v2.rmseMean.toFixed(4)}</td>
                  <td className="py-3 px-3 text-right font-mono">{v2.r2Mean.toFixed(4)}</td>
                  <td className="py-3 px-3 text-right font-mono">{v2.pearsonMean.toFixed(4)}</td>
                  <td className="py-3 pl-3 text-right font-mono">
                    {v2.perDrugPearsonMean.toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      </RevealSection>
    </div>
  );
};
