import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Database,
  Dna,
  Download,
  FlaskConical,
  Network,
  Sliders,
  Sparkles,
  Upload,
} from 'lucide-react';

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000';

interface DrugInfo {
  name: string;
  putative_target: string;
  pathway_name: string;
  ic50_mean: number;
  ic50_median: number;
}

interface ModelMetricRow {
  MAE: number;
  RMSE: number;
  R2: number;
  Pearson: number;
  Spearman: number;
}

interface MetadataResponse {
  cell_lines: string[];
  drugs: DrugInfo[];
  genes?: string[];
  pathways: string[];
  model_metrics?: {
    total_cell_lines_expression?: number;
    matched_gdsc2_cell_lines?: number;
    num_drugs?: number;
    num_genes?: number;
    num_omics_features?: number;
    num_pathways?: number;
    pathway_edges?: number;
    ensemble_size?: number;
    conformal_q90?: number;
    conformal_test_coverage?: number;
    per_drug_metrics?: {
      mean_per_drug_pearson: number;
      mean_per_drug_spearman: number;
      num_evaluated_drugs: number;
    };
    train_samples?: number;
    val_samples?: number;
    test_samples?: number;
    metrics?: Record<string, ModelMetricRow>;
  };
  ablation_results?: {
    modalities?: Record<
      string,
      Record<
        string,
        ModelMetricRow & {
          mean_per_drug_pearson?: number;
          mean_per_drug_spearman?: number;
        }
      >
    >;
  } | null;
}

interface GenomicDriver {
  name: string;
  kind: string;
  val: number;
  direction: 'sensitivity' | 'resistance';
}

interface GenomicProfile {
  has_mutation: boolean;
  has_cnv: boolean;
  total_mutations: number;
  lof_count: number;
  missense_count: number;
  mutated_genes: { gene: string; type: string; vaf: number }[];
  altered_cnv: { gene: string; log2_cn: number; status: string }[];
}

interface GeneAttr {
  name: string;
  val: number;
  direction?: 'sensitivity' | 'resistance';
  z_expr?: number;
}

interface PathwayAttr {
  name: string;
  val: number;
  attention?: number;
}

interface PredictionResult {
  cell_line: string;
  cell_split?: 'TRAIN' | 'VALIDATION' | 'TEST' | 'EXTERNAL';
  drug: string;
  smiles?: string;
  is_external_drug?: boolean;
  conformal_calibrated?: boolean;
  warnings?: string[];
  predicted_ic50: number;
  conformal_interval?: [number, number];
  sensitivity: 'Sensitive' | 'Intermediate' | 'Resistant' | 'Unclassified (External Drug)';
  z_score: number | null;
  confidence: number;
  putative_target: string;
  drug_pathway: string;
  drug_ic50_median: number | null;
  drug_ic50_range: [number, number] | null;
  experimental_ic50: number | null;
  genes: GeneAttr[];
  pathways: PathwayAttr[];
  genomic_drivers?: GenomicDriver[];
  genomic_profile?: GenomicProfile | null;
  heatmap?: {
    genes: string[];
    pathways: string[];
    values: number[][];
  };
  explanation?: string;
  baseline_ic50?: number;
  delta_ic50?: number;
  matched_genes_count?: number;
}

interface ScreenDrugRow {
  drug: string;
  putative_target: string;
  drug_pathway: string;
  predicted_ic50: number;
  z_score: number;
  sensitivity: string;
  drug_ic50_median: number;
  experimental_ic50: number | null;
}

const PRESETS = [
  { cell: 'A549', drug: 'Erlotinib', note: 'NSCLC · EGFR inhibitor' },
  { cell: 'A673', drug: 'Camptothecin', note: 'Ewing · TOP1 inhibitor' },
  { cell: 'MCF7', drug: 'Tamoxifen', note: 'Breast · ER modulator' },
  { cell: 'COLO-829', drug: 'Trametinib', note: 'Melanoma · MEK inhibitor' },
  { cell: 'SW780', drug: 'Cisplatin', note: 'Bladder · DNA crosslinker' },
];

type Tab = 'predict' | 'screen' | 'datasets' | 'research';

function App() {
  const [activeTab, setActiveTab] = useState<Tab>('predict');
  const [cellLine, setCellLine] = useState('A549');
  const [drug, setDrug] = useState('Erlotinib');
  const [isPredicting, setIsPredicting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);

  // What-If Perturbation state
  const [geneOverrides, setGeneOverrides] = useState<Record<string, number>>({});
  const [isPerturbing, setIsPerturbing] = useState(false);

  // Custom CSV upload state
  const [showCustomUpload, setShowCustomUpload] = useState(false);
  const [customCsvText, setCustomCsvText] = useState('EGFR,7.5\nTP53,4.2\nKRAS,6.1\nCDKN2A,1.2');

  // Drug Screening state
  const [screenCell, setScreenCell] = useState('A549');
  const [isScreening, setIsScreening] = useState(false);
  const [screenError, setScreenError] = useState<string | null>(null);
  const [screenData, setScreenData] = useState<{
    cell_line: string;
    total_drugs_screened: number;
    top_sensitive: ScreenDrugRow[];
    top_resistant: ScreenDrugRow[];
  } | null>(null);

  const [metadata, setMetadata] = useState<MetadataResponse | null>(null);
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  useEffect(() => {
    let cancelled = false;
    const pollMetadata = () => {
      fetch(`${API_BASE}/metadata`)
        .then(async (res) => {
          if (!res.ok) throw new Error('Backend initializing');
          return res.json();
        })
        .then((data: MetadataResponse) => {
          if (!cancelled) {
            setMetadata(data);
            setBackendOnline(true);
          }
        })
        .catch(() => {
          if (!cancelled) setBackendOnline(false);
        });
    };
    pollMetadata();
    const timer = setInterval(pollMetadata, 8000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  const selectedDrugMeta = useMemo(() => {
    if (!metadata || !drug) return null;
    const q = drug.trim().toLowerCase();
    return metadata.drugs.find((d) => d.name.toLowerCase() === q) || null;
  }, [metadata, drug]);

  const runPrediction = async (targetCell: string, targetDrug: string) => {
    if (!targetCell.trim() || !targetDrug.trim()) return;
    setIsPredicting(true);
    setErrorMsg(null);

    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cell_line: targetCell.trim(), drug: targetDrug.trim() }),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `API error (${res.status})`);
      }

      const data: PredictionResult = await res.json();
      setResult(data);
      const initOverrides: Record<string, number> = {};
      data.genes.slice(0, 4).forEach((g) => {
        initOverrides[g.name] = g.z_expr ?? 0;
      });
      setGeneOverrides(initOverrides);
      setBackendOnline(true);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Failed to connect to Python backend.';
      setErrorMsg(msg);
    } finally {
      setIsPredicting(false);
    }
  };

  const runPerturbation = async () => {
    if (!result) return;
    setIsPerturbing(true);
    setErrorMsg(null);
    try {
      const res = await fetch(`${API_BASE}/perturb`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          cell_line: result.cell_line,
          drug: result.drug,
          gene_overrides: geneOverrides,
        }),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || 'Perturbation error');
      }
      const data: PredictionResult = await res.json();
      setResult(data);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Perturbation failed');
    } finally {
      setIsPerturbing(false);
    }
  };

  const runCustomPrediction = async () => {
    if (!drug.trim() || !customCsvText.trim()) return;
    setIsPredicting(true);
    setErrorMsg(null);
    try {
      const geneExpr: Record<string, number> = {};
      customCsvText.split(/\r?\n/).forEach((line) => {
        const parts = line.split(/[,\t]/).map((s) => s.trim());
        if (parts.length >= 2 && parts[0] && !Number.isNaN(Number(parts[1]))) {
          geneExpr[parts[0]] = Number(parts[1]);
        }
      });
      const res = await fetch(`${API_BASE}/predict-custom`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sample_name: 'Custom RNA-seq Profile',
          gene_expression: geneExpr,
          drug: drug.trim(),
        }),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || 'Custom prediction error');
      }
      const data: PredictionResult = await res.json();
      setResult(data);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Custom prediction failed');
    } finally {
      setIsPredicting(false);
    }
  };

  const runScreen = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!screenCell.trim()) return;
    setIsScreening(true);
    setScreenError(null);
    try {
      const res = await fetch(`${API_BASE}/screen`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cell_line: screenCell.trim(), top_k: 20 }),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || 'Screening failed');
      }
      setScreenData(await res.json());
    } catch (err: unknown) {
      setScreenError(err instanceof Error ? err.message : 'Screening failed');
    } finally {
      setIsScreening(false);
    }
  };

  const exportScreenCsv = () => {
    if (!screenData) return;
    const header = 'drug,sensitivity,predicted_ic50,z_score,drug_ic50_median,experimental_ic50,putative_target,drug_pathway\n';
    const rows = screenData.top_sensitive
      .map(
        (r) =>
          `"${r.drug}",${r.sensitivity},${r.predicted_ic50},${r.z_score},${r.drug_ic50_median},${r.experimental_ic50 ?? ''},"${r.putative_target}","${r.drug_pathway}"`
      )
      .join('\n');
    const blob = new Blob([header + rows], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${screenData.cell_line}_drug_screen.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') setCustomCsvText(reader.result);
    };
    reader.readAsText(file);
  };

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    await runPrediction(cellLine, drug);
  };

  const applyPreset = async (presetCell: string, presetDrug: string) => {
    setCellLine(presetCell);
    setDrug(presetDrug);
    setActiveTab('predict');
    await runPrediction(presetCell, presetDrug);
  };

  const sensitivityBadgeClass = (label: string) => {
    if (label === 'Sensitive') return 'bg-[#1a3326] text-[#86efac] border border-[#2f5e44]';
    if (label === 'Intermediate') return 'bg-[#2c2a1b] text-[#fde047] border border-[#544f27]';
    if (label === 'Resistant') return 'bg-[#331c1c] text-[#fca5a5] border border-[#5e2f2f]';
    return 'bg-[#1e293b] text-[#cbd5e1] border border-[#475569]';
  };

  const splitBadgeInfo = (split?: string) => {
    if (split === 'TEST') return { text: 'TEST — Held-out test cell line', cls: 'bg-[#172b24] border-[#2e5c4a] text-[#86efac]' };
    if (split === 'VALIDATION') return { text: 'VALIDATION — Validation cell line', cls: 'bg-[#2b2617] border-[#5c4e2e] text-[#fde68a]' };
    if (split === 'TRAIN') return { text: 'TRAIN — Training cell line', cls: 'bg-[#1e242b] border-[#3c4856] text-[#cbd5e1]' };
    return { text: 'EXTERNAL — Not in evaluation split', cls: 'bg-[#1e2028] border-[#3d4252] text-[#94a3b8]' };
  };

  const stats = metadata?.model_metrics;

  return (
    <div className="min-h-screen text-[#e2e8f0] font-sans selection:bg-[#cbe2cd] selection:text-[#0b100e] bg-[#0b100e] relative overflow-x-hidden">
      {/* Background Cell Render */}
      <div
        className="fixed inset-0 z-0 opacity-45 mix-blend-screen pointer-events-none"
        style={{
          backgroundImage: "url('/bg-cells.jpg')",
          backgroundPosition: 'right center',
          backgroundSize: 'cover',
          backgroundRepeat: 'no-repeat',
          maskImage: 'linear-gradient(to right, transparent 20%, black 100%)',
          WebkitMaskImage: 'linear-gradient(to right, transparent 20%, black 100%)',
        }}
      />

      <div className="relative z-10">
        {/* Header */}
        <header className="px-6 lg:px-10 py-5 flex justify-between items-center border-b border-[#27322a]/60 backdrop-blur-sm bg-[#0b100e]/70 sticky top-0 z-20">
          <button
            type="button"
            onClick={() => setActiveTab('predict')}
            className="flex items-center gap-3 text-left"
          >
            <div className="flex -space-x-2">
              <div className="w-6 h-6 rounded-full border border-[#cbe2cd]" />
              <div className="w-6 h-6 rounded-full border border-[#cbe2cd] opacity-50" />
            </div>
            <div>
              <h1 className="text-xl tracking-tight text-white">OncoPredict</h1>
              <p className="text-[10px] text-[#869f90] tracking-widest uppercase">
                Precision Oncology AI
              </p>
            </div>
          </button>

          <nav className="flex gap-5 md:gap-8 text-sm font-medium text-[#869f90]">
            {(
              [
                ['predict', 'Predict'],
                ['screen', 'Screen All Drugs'],
                ['datasets', 'Datasets'],
                ['research', 'Research'],
              ] as [Tab, string][]
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setActiveTab(key)}
                className={`pb-1 transition-colors ${
                  activeTab === key ? 'text-white border-b border-white' : 'hover:text-white'
                }`}
              >
                {label}
              </button>
            ))}
          </nav>

          <div className="hidden md:flex items-center gap-3">
            <span
              className={`flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-full border ${
                backendOnline === true
                  ? 'bg-[#14221a] border-[#274432] text-[#9ae6b4]'
                  : backendOnline === false
                    ? 'bg-[#2a1616] border-[#522727] text-[#feb2b2]'
                    : 'bg-[#1b231d] border-[#27322a] text-[#869f90]'
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  backendOnline === true
                    ? 'bg-[#4ade80]'
                    : backendOnline === false
                      ? 'bg-[#f87171]'
                      : 'bg-[#869f90] animate-pulse'
                }`}
              />
              {backendOnline === true
                ? `Ensemble Ready (${stats?.ensemble_size || 1}×)`
                : backendOnline === false
                  ? 'API Offline'
                  : 'Connecting...'}
            </span>
          </div>
        </header>

        <main className="max-w-[1440px] mx-auto px-6 lg:px-10 py-10 lg:py-14">
          {activeTab === 'predict' && (
            <div className="grid lg:grid-cols-12 gap-10 items-start">
              {/* Left Column: Hero + Form */}
              <div className="lg:col-span-5 space-y-7">
                <div>
                  <div className="flex items-center gap-3 text-xs tracking-[0.2em] text-[#869f90] uppercase mb-4 font-medium">
                    <span>RNA-seq TPM</span> <span className="text-[#3c4b42]">×</span>
                    <span>KEGG Cross-Attn</span> <span className="text-[#3c4b42]">×</span>
                    <span>Conformal AI</span>
                  </div>

                  <h2 className="text-4xl lg:text-5xl font-serif text-white leading-[1.1] mb-4 tracking-tight">
                    From Molecular Data to Meaningful Insights.
                  </h2>

                  <p className="text-sm lg:text-base text-[#94a3b8] leading-relaxed font-light">
                    Cross-Attention Biologically-Informed Neural Network ensemble trained on Sanger/Broad RNA-seq, 24 KEGG pathways, and GDSC2 drug sensitivity data.
                  </p>
                </div>

                {/* Quick Example Presets */}
                <div>
                  <p className="text-xs uppercase tracking-wider text-[#869f90] mb-2.5 flex items-center gap-1.5">
                    <Sparkles size={13} /> Sample Oncology Pairs
                  </p>
                  <div className="flex flex-wrap gap-2">
                    {PRESETS.map((p) => (
                      <button
                        key={`${p.cell}-${p.drug}`}
                        type="button"
                        onClick={() => applyPreset(p.cell, p.drug)}
                        className="text-left bg-[#161c18]/90 hover:bg-[#1f2922] border border-[#27322a] hover:border-[#cbe2cd]/50 rounded-xl px-3 py-1.5 transition-all"
                      >
                        <div className="text-xs font-medium text-white">
                          {p.cell} × {p.drug}
                        </div>
                        <div className="text-[10px] text-[#869f90]">{p.note}</div>
                      </button>
                    ))}
                  </div>
                </div>

                {/* Input Form Panel */}
                <div className="bg-[#161c18]/95 border border-[#27322a] rounded-2xl p-6 shadow-2xl space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="text-lg text-white font-medium">Predict Drug Response</h3>
                    <button
                      type="button"
                      onClick={() => setShowCustomUpload((v) => !v)}
                      className="text-xs text-[#cbe2cd] hover:underline flex items-center gap-1"
                    >
                      <Upload size={13} /> {showCustomUpload ? 'Use Cell Line' : 'Custom RNA-seq CSV'}
                    </button>
                  </div>

                  <form onSubmit={handlePredict} className="space-y-4">
                    {!showCustomUpload ? (
                      <div>
                        <label className="block text-xs text-[#869f90] mb-1.5 font-medium">
                          Cancer Cell Line ({metadata?.cell_lines.length || 1898} available)
                        </label>
                        <div className="relative">
                          <Database
                            size={16}
                            className="absolute left-3.5 top-1/2 -translate-y-1/2 text-[#869f90]"
                          />
                          <input
                            type="text"
                            list="cell-line-options"
                            className="w-full bg-[#0b100e] border border-[#27322a] rounded-xl pl-10 pr-3 py-3 focus:outline-none focus:border-[#cbe2cd] transition-colors text-white text-sm"
                            placeholder="e.g. A549, MCF7, A673"
                            value={cellLine}
                            onChange={(e) => setCellLine(e.target.value)}
                          />
                          <datalist id="cell-line-options">
                            {(metadata?.cell_lines || []).map((c) => (
                              <option key={c} value={c} />
                            ))}
                          </datalist>
                        </div>
                      </div>
                    ) : (
                      <div className="space-y-2">
                        <div className="flex items-center justify-between">
                          <label className="text-xs text-[#869f90] font-medium">
                            Gene Expression (`GENE_SYMBOL,TPM`)
                          </label>
                          <input
                            type="file"
                            accept=".csv,.txt,.tsv"
                            onChange={handleFileUpload}
                            className="text-[11px] text-[#869f90] file:mr-2 file:py-1 file:px-2 file:rounded file:border-0 file:bg-[#27322a] file:text-white"
                          />
                        </div>
                        <textarea
                          rows={4}
                          value={customCsvText}
                          onChange={(e) => setCustomCsvText(e.target.value)}
                          className="w-full bg-[#0b100e] border border-[#27322a] rounded-xl p-3 text-xs text-white font-mono focus:outline-none focus:border-[#cbe2cd]"
                        />
                      </div>
                    )}

                    <div>
                      <label className="block text-xs text-[#869f90] mb-1.5 font-medium">
                        Candidate Drug ({metadata?.drugs.length || 234} GDSC2 compounds)
                      </label>
                      <div className="relative">
                        <FlaskConical
                          size={16}
                          className="absolute left-3.5 top-1/2 -translate-y-1/2 text-[#869f90]"
                        />
                        <input
                          type="text"
                          list="drug-options"
                          className="w-full bg-[#0b100e] border border-[#27322a] rounded-xl pl-10 pr-3 py-3 focus:outline-none focus:border-[#cbe2cd] transition-colors text-white text-sm"
                          placeholder="e.g. Erlotinib, Cisplatin"
                          value={drug}
                          onChange={(e) => setDrug(e.target.value)}
                        />
                        <datalist id="drug-options">
                          {(metadata?.drugs || []).map((d) => (
                            <option key={d.name} value={d.name}>
                              {d.putative_target} ({d.pathway_name})
                            </option>
                          ))}
                        </datalist>
                      </div>
                    </div>

                    {selectedDrugMeta && (
                      <div className="text-xs text-[#869f90] bg-[#0b100e]/70 border border-[#27322a] rounded-lg px-3 py-2 flex flex-wrap justify-between gap-2">
                        <span>
                          Target: <strong className="text-[#cbe2cd]">{selectedDrugMeta.putative_target}</strong>
                        </span>
                        <span>
                          Median LN_IC50: <strong className="text-white">{selectedDrugMeta.ic50_median}</strong>
                        </span>
                      </div>
                    )}

                    {errorMsg && (
                      <div className="flex items-start gap-2 text-xs text-[#fca5a5] bg-[#2a1515] border border-[#5e2a2a] rounded-xl px-3.5 py-2.5">
                        <AlertTriangle size={15} className="shrink-0 mt-0.5" />
                        <span>{errorMsg}</span>
                      </div>
                    )}

                    {!showCustomUpload ? (
                      <button
                        type="submit"
                        disabled={isPredicting || !cellLine.trim() || !drug.trim()}
                        className="w-full bg-[#cbe2cd] hover:bg-[#a3bfa5] disabled:bg-[#27322a] disabled:text-[#869f90] text-[#0b100e] font-medium py-3 px-6 rounded-xl transition-all flex items-center justify-center gap-2"
                      >
                        {isPredicting ? 'Running Ensemble & IG...' : 'Run Prediction'}
                        {!isPredicting && <ArrowRight size={17} />}
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={runCustomPrediction}
                        disabled={isPredicting || !drug.trim()}
                        className="w-full bg-[#cbe2cd] hover:bg-[#a3bfa5] disabled:bg-[#27322a] text-[#0b100e] font-medium py-3 px-6 rounded-xl transition-all flex items-center justify-center gap-2"
                      >
                        {isPredicting ? 'Analyzing Custom Sample...' : 'Predict Custom Profile'}
                      </button>
                    )}
                  </form>
                </div>
              </div>

              {/* Right Column: Rich Results, Heatmap, 2D Molecule, & What-If Simulator */}
              <div className="lg:col-span-7 space-y-6">
                {!result ? (
                  <div className="bg-[#161c18]/75 border border-dashed border-[#27322a] rounded-2xl p-12 text-center">
                    <Dna className="mx-auto text-[#869f90] mb-3" size={32} />
                    <h3 className="text-lg text-white font-medium mb-1">Ready for Inference</h3>
                    <p className="text-sm text-[#869f90] max-w-md mx-auto">
                      Select a sample oncology pair on the left or enter any cell line and compound to view IC50 predictions, conformal intervals, 2D drug structure, and KEGG pathway attributions.
                    </p>
                  </div>
                ) : (
                  <>
                    {/* Main Result Card */}
                    <div className="bg-[#161c18]/95 border border-[#27322a] rounded-2xl p-6 shadow-2xl space-y-5">
                      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#27322a] pb-4">
                        <div>
                          <div className="flex flex-wrap items-center gap-2">
                            <p className="text-sm text-white font-medium">
                              {result.cell_line} × {result.drug}
                            </p>
                            {result.cell_split && (
                              <span
                                className={`text-[10px] px-2 py-0.5 rounded border ${splitBadgeInfo(result.cell_split).cls}`}
                                title={
                                  result.cell_split === 'TRAIN'
                                    ? 'This cell line was seen during model training; accuracy here does not demonstrate generalization.'
                                    : undefined
                                }
                              >
                                {splitBadgeInfo(result.cell_split).text}
                              </span>
                            )}
                          </div>
                          <p className="text-xs text-[#869f90] mt-0.5">
                            Target: {result.putative_target} · {result.drug_pathway}
                            {result.matched_genes_count ? ` · ${result.matched_genes_count} genes matched` : ''}
                          </p>
                        </div>
                        <span
                          className={`text-xs uppercase tracking-wider px-3 py-1 rounded-full font-medium ${sensitivityBadgeClass(
                            result.sensitivity
                          )}`}
                        >
                          {result.sensitivity}
                        </span>
                      </div>

                      {result.warnings && result.warnings.length > 0 && (
                        <div className="flex items-start gap-2.5 text-xs text-[#fde68a] bg-[#292212] border border-[#5c4b22] rounded-xl px-4 py-3">
                          <AlertTriangle size={16} className="shrink-0 mt-0.5 text-[#facc15]" />
                          <div className="space-y-1">
                            {result.warnings.map((w, idx) => (
                              <p key={idx}>{w}</p>
                            ))}
                          </div>
                        </div>
                      )}

                      <div className="grid md:grid-cols-12 gap-6 items-center">
                        <div className="md:col-span-7 space-y-3">
                          <p className="text-xs text-[#869f90] font-medium">Predicted LN_IC50</p>
                          <div className="flex items-baseline gap-3 flex-wrap">
                            <p className="text-4xl text-white font-serif">{result.predicted_ic50}</p>
                            {result.conformal_interval && (
                              <span
                                className={`text-xs border px-2.5 py-1 rounded-md ${
                                  result.conformal_calibrated === false
                                    ? 'text-[#fde68a] bg-[#292212] border-[#5c4b22]'
                                    : 'text-[#cbe2cd] bg-[#0b100e] border-[#27322a]'
                                }`}
                                title={
                                  result.conformal_calibrated === false
                                    ? 'Conformal interval was calibrated on in-distribution GDSC2 drugs and is NOT calibrated for unseen external compounds.'
                                    : 'Split conformal 90% prediction interval calibrated on held-out GDSC2 validation cell lines.'
                                }
                              >
                                {result.conformal_calibrated === false ? 'Uncalibrated Interval (OOD)' : '90% CI'}: [
                                {result.conformal_interval[0]}, {result.conformal_interval[1]}]
                              </span>
                            )}
                            {result.delta_ic50 !== undefined && (
                              <span className="text-xs text-[#fde047]">
                                Δ {result.delta_ic50 > 0 ? `+${result.delta_ic50}` : result.delta_ic50} vs baseline
                              </span>
                            )}
                          </div>

                          <div className="text-xs text-[#94a3b8] space-y-1">
                            {result.z_score !== null && (
                              <div>
                                Drug Z-score:{' '}
                                <strong className="text-white">
                                  {result.z_score > 0 ? `+${result.z_score}` : result.z_score}
                                </strong>{' '}
                                {result.drug_ic50_median !== null && `(GDSC2 median ${result.drug_ic50_median})`}
                              </div>
                            )}
                            {result.experimental_ic50 !== null && (
                              <div className="flex items-center gap-1.5 text-[#cbe2cd]">
                                <CheckCircle2 size={13} />
                                GDSC2 Measured LN_IC50:{' '}
                                <strong className="text-white">{result.experimental_ic50}</strong>
                              </div>
                            )}
                          </div>

                          <div className="pt-2">
                            <div
                              className="flex justify-between text-[11px] text-[#869f90] mb-1"
                              title="Uncalibrated measure of ensemble and MC-Dropout agreement; not a probability of prediction correctness."
                            >
                              <span>Model Agreement (uncalibrated)</span>
                              <span className="text-white">{result.confidence}%</span>
                            </div>
                            <div className="w-full bg-[#0b100e] h-2 rounded-full overflow-hidden">
                              <div
                                className="bg-[#cbe2cd] h-full transition-all duration-500"
                                style={{ width: `${result.confidence}%` }}
                              />
                            </div>
                            <p className="text-[10px] text-[#64748b] mt-1">
                              Uncalibrated measure of model agreement across ensemble/dropout passes, not probability of correctness.
                            </p>
                          </div>
                        </div>

                        {/* 2D Chemical Structure SVG */}
                        <div className="md:col-span-5 bg-[#0b100e] border border-[#27322a] rounded-xl p-2 flex flex-col items-center justify-center">
                          <img
                            src={`${API_BASE}/molecule/${encodeURIComponent(result.drug)}`}
                            alt={`${result.drug} 2D structure`}
                            className="max-h-36 w-auto invert hue-rotate-180 opacity-90"
                          />
                          <span className="text-[10px] text-[#64748b] mt-1">2D Molecular Structure</span>
                        </div>
                      </div>

                      {result.explanation && (
                        <div className="bg-[#0b100e]/80 border border-[#27322a] rounded-xl p-4 text-xs text-[#cbd5e1] leading-relaxed">
                          <strong className="text-[#cbe2cd] block mb-1">
                            Model-Based Attribution Summary (Not Causal Validation)
                          </strong>
                          {result.explanation}
                        </div>
                      )}

                      {/* Genes + Pathways */}
                      <div className="grid md:grid-cols-2 gap-6 pt-2">
                        <div>
                          <p className="text-xs text-[#869f90] mb-3 font-medium flex items-center gap-1.5">
                            <Dna size={14} /> Top Contributing Genes
                          </p>
                          <div className="space-y-2.5">
                            {result.genes.map((gene, i) => (
                              <div key={i} className="flex items-center gap-2.5">
                                <span
                                  className="text-xs text-[#e2e8f0] font-medium w-20 truncate"
                                  title={`Expr Z=${gene.z_expr ?? 'n/a'}`}
                                >
                                  {gene.name}
                                </span>
                                <div className="flex-1 h-1.5 bg-[#0b100e] rounded-full overflow-hidden">
                                  <div
                                    className={`h-full rounded-full ${
                                      gene.direction === 'sensitivity' ? 'bg-[#86efac]' : 'bg-[#fca5a5]'
                                    }`}
                                    style={{ width: `${Math.max(gene.val * 100, 4)}%` }}
                                  />
                                </div>
                                <span className="text-[11px] text-[#869f90] w-9 text-right">
                                  {gene.val.toFixed(2)}
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>

                        <div>
                          <p className="text-xs text-[#869f90] mb-3 font-medium flex items-center gap-1.5">
                            <Network size={14} /> Top Active KEGG Pathways
                          </p>
                          <div className="space-y-2.5">
                            {result.pathways.map((pw, idx) => (
                              <div key={idx} className="flex items-center gap-2.5">
                                <span className="text-xs text-[#e2e8f0] flex-1 truncate" title={pw.name}>
                                  {pw.name}
                                </span>
                                <div className="w-24 h-1.5 bg-[#0b100e] rounded-full overflow-hidden">
                                  <div
                                    className="h-full bg-[#cbe2cd] rounded-full"
                                    style={{ width: `${Math.min(pw.val * 100, 100)}%` }}
                                  />
                                </div>
                                <span className="text-[11px] text-[#869f90] w-9 text-right">
                                  {(pw.val * 100).toFixed(0)}%
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>
                      </div>

                      {/* Genomic Profile & Top Mutation/CNV Drivers */}
                      {(result.genomic_profile || (result.genomic_drivers && result.genomic_drivers.length > 0)) && (
                        <div className="border-t border-[#27322a] pt-4 grid md:grid-cols-2 gap-6">
                          {result.genomic_profile && (
                            <div>
                              <p className="text-xs text-[#869f90] mb-2.5 font-medium">
                                Cell-Line Genomic Profile (Mutations & CNV)
                              </p>
                              <div className="text-[11px] text-[#94a3b8] mb-2.5 flex flex-wrap gap-2">
                                <span className="bg-[#0b100e] border border-[#27322a] px-2 py-0.5 rounded">
                                  Drivers: <strong className="text-white">{result.genomic_profile.total_mutations}</strong>{' '}
                                  ({result.genomic_profile.lof_count} LoF · {result.genomic_profile.missense_count} Mis)
                                </span>
                                <span className="bg-[#0b100e] border border-[#27322a] px-2 py-0.5 rounded">
                                  CNV Profile: <strong className="text-white">{result.genomic_profile.has_cnv ? 'Available' : 'Missing'}</strong>
                                </span>
                              </div>
                              <div className="flex flex-wrap gap-1.5">
                                {result.genomic_profile.mutated_genes.slice(0, 6).map((m, idx) => (
                                  <span
                                    key={`mut-${idx}`}
                                    className="text-[10px] bg-[#1f1916] border border-[#4a3529] text-[#fed7aa] px-2 py-0.5 rounded"
                                    title={`VAF ${m.vaf}`}
                                  >
                                    {m.gene} · {m.type} ({m.vaf})
                                  </span>
                                ))}
                                {result.genomic_profile.altered_cnv.slice(0, 6).map((c, idx) => (
                                  <span
                                    key={`cnv-${idx}`}
                                    className={`text-[10px] px-2 py-0.5 rounded border ${
                                      c.log2_cn > 0
                                        ? 'bg-[#17252b] border-[#294c5c] text-[#bae6fd]'
                                        : 'bg-[#261729] border-[#4c295c] text-[#e9d5ff]'
                                    }`}
                                    title={`log2(CN/2) = ${c.log2_cn}`}
                                  >
                                    {c.gene} · {c.status} ({c.log2_cn > 0 ? `+${c.log2_cn}` : c.log2_cn})
                                  </span>
                                ))}
                              </div>
                            </div>
                          )}

                          {result.genomic_drivers && result.genomic_drivers.length > 0 && (
                            <div>
                              <p className="text-xs text-[#869f90] mb-2.5 font-medium">
                                Top Contributing Genomic Features (IG)
                              </p>
                              <div className="space-y-2">
                                {result.genomic_drivers.map((gd, idx) => (
                                  <div key={idx} className="flex items-center gap-2.5">
                                    <span className="text-[11px] text-[#e2e8f0] w-28 truncate" title={`${gd.name} · ${gd.kind}`}>
                                      {gd.name} <span className="text-[#64748b]">({gd.kind.replace('Mutation ', '')})</span>
                                    </span>
                                    <div className="flex-1 h-1.5 bg-[#0b100e] rounded-full overflow-hidden">
                                      <div
                                        className={`h-full rounded-full ${
                                          gd.direction === 'sensitivity' ? 'bg-[#86efac]' : 'bg-[#fca5a5]'
                                        }`}
                                        style={{ width: `${Math.max(gd.val * 100, 4)}%` }}
                                      />
                                    </div>
                                    <span className="text-[11px] text-[#869f90] w-9 text-right">
                                      {gd.val.toFixed(2)}
                                    </span>
                                  </div>
                                ))}
                              </div>
                            </div>
                          )}
                        </div>
                      )}

                      {/* Gene x Pathway Heatmap */}
                      {result.heatmap && result.heatmap.genes.length > 0 && (
                        <div className="border-t border-[#27322a] pt-4 overflow-x-auto">
                          <p className="text-xs text-[#869f90] mb-3 font-medium">
                            Gene × KEGG Pathway Attribution Matrix
                          </p>
                          <table className="w-full text-[11px]">
                            <thead>
                              <tr>
                                <th className="text-left text-[#64748b] py-1 pr-2">Gene</th>
                                {result.heatmap.pathways.map((pw) => (
                                  <th key={pw} className="text-center text-[#869f90] px-1.5 py-1 font-normal max-w-[110px] truncate" title={pw}>
                                    {pw.replace(' signaling pathway', '').replace(' pathway', '')}
                                  </th>
                                ))}
                              </tr>
                            </thead>
                            <tbody>
                              {result.heatmap.genes.map((g, rIdx) => (
                                <tr key={g}>
                                  <td className="py-1 pr-2 text-[#e2e8f0] font-medium">{g}</td>
                                  {result.heatmap!.values[rIdx].map((v, cIdx) => (
                                    <td key={cIdx} className="p-1 text-center">
                                      <div
                                        className="rounded py-1 text-[10px]"
                                        style={{
                                          backgroundColor:
                                            v > 0
                                              ? `rgba(203, 226, 205, ${Math.max(0.15, v * 0.85)})`
                                              : '#0b100e',
                                          color: v > 0.5 ? '#0b100e' : '#94a3b8',
                                        }}
                                      >
                                        {v > 0 ? v.toFixed(2) : '—'}
                                      </div>
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>

                    {/* In-Silico Perturbation Simulator */}
                    <div className="bg-[#161c18]/95 border border-[#27322a] rounded-2xl p-6 shadow-xl">
                      <div className="flex items-center justify-between mb-4">
                        <div className="flex items-center gap-2">
                          <Sliders size={16} className="text-[#cbe2cd]" />
                          <h3 className="text-sm font-medium text-white">
                            In-Silico "What-If" Gene Perturbation Simulator
                          </h3>
                        </div>
                        <button
                          type="button"
                          onClick={runPerturbation}
                          disabled={isPerturbing}
                          className="text-xs bg-[#cbe2cd] hover:bg-[#a3bfa5] text-[#0b100e] font-medium px-3.5 py-1.5 rounded-lg transition-colors"
                        >
                          {isPerturbing ? 'Simulating...' : 'Simulate Perturbation'}
                        </button>
                      </div>
                      <div className="grid sm:grid-cols-2 gap-4">
                        {Object.entries(geneOverrides).map(([gName, zVal]) => (
                          <div key={gName} className="bg-[#0b100e] border border-[#27322a] rounded-xl p-3">
                            <div className="flex justify-between text-xs mb-1.5">
                              <span className="text-white font-medium">{gName}</span>
                              <span className="text-[#cbe2cd]">Z = {zVal.toFixed(2)}</span>
                            </div>
                            <input
                              type="range"
                              min={-4}
                              max={4}
                              step={0.25}
                              value={zVal}
                              onChange={(e) =>
                                setGeneOverrides((prev) => ({
                                  ...prev,
                                  [gName]: parseFloat(e.target.value),
                                }))
                              }
                              className="w-full accent-[#cbe2cd]"
                            />
                          </div>
                        ))}
                      </div>
                    </div>
                  </>
                )}
              </div>
            </div>
          )}

          {activeTab === 'screen' && (
            <div className="max-w-6xl mx-auto space-y-6">
              <div className="flex flex-wrap items-end justify-between gap-4">
                <div>
                  <h2 className="text-3xl font-serif text-white mb-2">
                    Drug Repurposing: Screen All {metadata?.drugs.length || 234} Compounds
                  </h2>
                  <p className="text-sm text-[#94a3b8]">
                    Rank every GDSC2 compound for a given cancer cell line by predicted Z-score sensitivity.
                  </p>
                </div>

                <form onSubmit={runScreen} className="flex gap-2">
                  <input
                    type="text"
                    list="cell-line-options-screen"
                    value={screenCell}
                    onChange={(e) => setScreenCell(e.target.value)}
                    placeholder="Cell line (e.g. A549)"
                    className="bg-[#161c18] border border-[#27322a] rounded-xl px-4 py-2.5 text-sm text-white focus:outline-none focus:border-[#cbe2cd]"
                  />
                  <datalist id="cell-line-options-screen">
                    {(metadata?.cell_lines || []).map((c) => (
                      <option key={c} value={c} />
                    ))}
                  </datalist>
                  <button
                    type="submit"
                    disabled={isScreening}
                    className="bg-[#cbe2cd] hover:bg-[#a3bfa5] text-[#0b100e] font-medium px-5 py-2.5 rounded-xl text-sm transition-colors"
                  >
                    {isScreening ? 'Screening...' : 'Screen Drugs'}
                  </button>
                  {screenData && (
                    <button
                      type="button"
                      onClick={exportScreenCsv}
                      className="bg-[#161c18] border border-[#27322a] hover:bg-[#27322a] text-white px-4 py-2.5 rounded-xl text-sm flex items-center gap-1.5"
                    >
                      <Download size={15} /> CSV
                    </button>
                  )}
                </form>
              </div>

              {screenError && (
                <div className="text-xs text-[#fca5a5] bg-[#2a1515] border border-[#5e2a2a] rounded-xl px-4 py-3">
                  {screenError}
                </div>
              )}

              {screenData && (
                <div className="bg-[#161c18] border border-[#27322a] rounded-2xl p-6 overflow-x-auto">
                  <h3 className="text-white font-medium mb-4">
                    Top {screenData.top_sensitive.length} Predicted Sensitive Drugs for {screenData.cell_line}
                  </h3>
                  <table className="w-full text-sm text-left">
                    <thead>
                      <tr className="border-b border-[#27322a] text-[#869f90] text-xs uppercase">
                        <th className="py-3 pr-4">#</th>
                        <th className="py-3 pr-4">Drug</th>
                        <th className="py-3 px-3">Sensitivity</th>
                        <th className="py-3 px-3">Pred LN_IC50</th>
                        <th className="py-3 px-3">Z-Score</th>
                        <th className="py-3 px-3">GDSC2 Actual</th>
                        <th className="py-3 px-3">Target</th>
                        <th className="py-3 pl-3">Pathway</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#27322a]/60">
                      {screenData.top_sensitive.map((row, idx) => (
                        <tr
                          key={row.drug}
                          className="hover:bg-[#1c251f] cursor-pointer"
                          onClick={() => applyPreset(screenData.cell_line, row.drug)}
                        >
                          <td className="py-2.5 pr-4 text-[#64748b]">{idx + 1}</td>
                          <td className="py-2.5 pr-4 text-white font-medium">{row.drug}</td>
                          <td className="py-2.5 px-3">
                            <span
                              className={`text-[11px] px-2.5 py-0.5 rounded-full ${sensitivityBadgeClass(
                                row.sensitivity
                              )}`}
                            >
                              {row.sensitivity}
                            </span>
                          </td>
                          <td className="py-2.5 px-3 text-white">{row.predicted_ic50}</td>
                          <td className="py-2.5 px-3 text-[#cbe2cd]">{row.z_score}</td>
                          <td className="py-2.5 px-3 text-[#94a3b8]">
                            {row.experimental_ic50 !== null ? row.experimental_ic50 : '—'}
                          </td>
                          <td className="py-2.5 px-3 text-[#cbd5e1] text-xs">{row.putative_target}</td>
                          <td className="py-2.5 pl-3 text-[#869f90] text-xs">{row.drug_pathway}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {activeTab === 'datasets' && (
            <div className="max-w-5xl mx-auto space-y-8">
              <div>
                <h2 className="text-4xl font-serif text-white mb-3">Datasets & Biological Graph</h2>
                <p className="text-[#94a3b8]">
                  Real multi-omics inputs used to train and evaluate OncoPredict under strict cell-line-disjoint splits.
                </p>
              </div>

              <div className="grid sm:grid-cols-3 gap-6">
                <div className="bg-[#161c18] border border-[#27322a] rounded-2xl p-6">
                  <Database className="text-[#cbe2cd] mb-3" size={22} />
                  <h3 className="text-white font-medium mb-1">Sanger/Broad RNA-seq TPM</h3>
                  <p className="text-3xl font-serif text-white mb-2">
                    {stats?.total_cell_lines_expression?.toLocaleString() || '1,898'}
                  </p>
                  <p className="text-xs text-[#869f90]">
                    Cell lines profiled across {stats?.num_genes || 800} high-variance KEGG cancer genes.
                  </p>
                </div>

                <div className="bg-[#161c18] border border-[#27322a] rounded-2xl p-6">
                  <FlaskConical className="text-[#cbe2cd] mb-3" size={22} />
                  <h3 className="text-white font-medium mb-1">GDSC2 Dose Response</h3>
                  <p className="text-3xl font-serif text-white mb-2">
                    {stats?.num_drugs || 234} Drugs
                  </p>
                  <p className="text-xs text-[#869f90]">
                    {stats?.matched_gdsc2_cell_lines || 944} matched cell lines, encoded via 512-bit RDKit Morgan fingerprints.
                  </p>
                </div>

                <div className="bg-[#161c18] border border-[#27322a] rounded-2xl p-6">
                  <Network className="text-[#cbe2cd] mb-3" size={22} />
                  <h3 className="text-white font-medium mb-1">KEGG Pathway Mask</h3>
                  <p className="text-3xl font-serif text-white mb-2">
                    {stats?.pathway_edges?.toLocaleString() || '1,606'} Edges
                  </p>
                  <p className="text-xs text-[#869f90]">
                    Sparse gene-to-pathway adjacency matrix across {stats?.num_pathways || 24} oncology pathways.
                  </p>
                </div>
              </div>

              {metadata?.pathways && (
                <div className="bg-[#161c18] border border-[#27322a] rounded-2xl p-6">
                  <h3 className="text-white font-medium mb-4">Curated KEGG Cancer Pathways</h3>
                  <div className="flex flex-wrap gap-2">
                    {metadata.pathways.map((pw) => (
                      <span
                        key={pw}
                        className="text-xs bg-[#0b100e] border border-[#27322a] text-[#cbe2cd] px-3 py-1.5 rounded-lg"
                      >
                        {pw}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {activeTab === 'research' && (
            <div className="max-w-5xl mx-auto space-y-8">
              <div>
                <h2 className="text-4xl font-serif text-white mb-3">Model Evaluation & Conformal Calibration</h2>
                <p className="text-[#94a3b8]">
                  Unseen cell-line splits (Train: {stats?.train_samples?.toLocaleString() || '—'} · Val:{' '}
                  {stats?.val_samples?.toLocaleString() || '—'} · Test: {stats?.test_samples?.toLocaleString() || '—'}).
                </p>
              </div>

              {stats?.conformal_q90 && (
                <div className="grid sm:grid-cols-3 gap-4">
                  <div className="bg-[#161c18] border border-[#27322a] rounded-xl p-4">
                    <p className="text-xs text-[#869f90]">Conformal 90% Half-Width</p>
                    <p className="text-2xl text-white font-serif">±{stats.conformal_q90}</p>
                    <p className="text-[11px] text-[#64748b]">
                      Test coverage: {((stats.conformal_test_coverage || 0) * 100).toFixed(1)}%
                    </p>
                  </div>
                  <div className="bg-[#161c18] border border-[#27322a] rounded-xl p-4">
                    <p className="text-xs text-[#869f90]">Within-Drug Pearson r</p>
                    <p className="text-2xl text-white font-serif">
                      {stats.per_drug_metrics?.mean_per_drug_pearson ?? '—'}
                    </p>
                    <p className="text-[11px] text-[#64748b]">
                      Across {stats.per_drug_metrics?.num_evaluated_drugs ?? 0} drugs
                    </p>
                  </div>
                  <div className="bg-[#161c18] border border-[#27322a] rounded-xl p-4">
                    <p className="text-xs text-[#869f90]">Within-Drug Spearman ρ</p>
                    <p className="text-2xl text-white font-serif">
                      {stats.per_drug_metrics?.mean_per_drug_spearman ?? '—'}
                    </p>
                    <p className="text-[11px] text-[#64748b]">Ensemble size: {stats.ensemble_size || 1}</p>
                  </div>
                </div>
              )}

              <div className="bg-[#161c18] border border-[#27322a] rounded-2xl p-6 overflow-x-auto">
                <h3 className="text-white font-medium mb-4 flex items-center gap-2">
                  <Activity size={18} className="text-[#cbe2cd]" /> Unseen Cell-Line Benchmark
                </h3>
                {stats?.metrics ? (
                  <table className="w-full text-sm text-left">
                    <thead>
                      <tr className="border-b border-[#27322a] text-[#869f90] text-xs uppercase">
                        <th className="py-3 pr-4">Model</th>
                        <th className="py-3 px-4">MAE ↓</th>
                        <th className="py-3 px-4">RMSE ↓</th>
                        <th className="py-3 px-4">R² ↑</th>
                        <th className="py-3 px-4">Pearson r ↑</th>
                        <th className="py-3 pl-4">Spearman ρ ↑</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#27322a]/60">
                      {Object.entries(stats.metrics).map(([name, m]) => (
                        <tr
                          key={name}
                          className={
                            name.includes('Ensemble') || name.includes('BINN')
                              ? 'bg-[#1b271f]/60 text-white font-medium'
                              : 'text-[#cbd5e1]'
                          }
                        >
                          <td className="py-3 pr-4">{name}</td>
                          <td className="py-3 px-4">{m.MAE.toFixed(4)}</td>
                          <td className="py-3 px-4">{m.RMSE.toFixed(4)}</td>
                          <td className="py-3 px-4">{m.R2.toFixed(4)}</td>
                          <td className="py-3 px-4">{m.Pearson.toFixed(4)}</td>
                          <td className="py-3 pl-4">{m.Spearman.toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                ) : (
                  <p className="text-sm text-[#869f90]">
                    Metrics will appear once the backend is connected.
                  </p>
                )}
              </div>

              {metadata?.ablation_results?.modalities && (
                <div className="bg-[#161c18] border border-[#27322a] rounded-2xl p-6 overflow-x-auto">
                  <h3 className="text-white font-medium mb-1">Controlled 4-Modality Ablation Study</h3>
                  <p className="text-xs text-[#869f90] mb-4">
                    Single-seed (42) comparison on identical cell-line-disjoint splits.
                  </p>
                  <table className="w-full text-xs text-left">
                    <thead>
                      <tr className="border-b border-[#27322a] text-[#869f90] uppercase">
                        <th className="py-2.5 pr-3">Modality</th>
                        <th className="py-2.5 px-3">Model</th>
                        <th className="py-2.5 px-3">MAE ↓</th>
                        <th className="py-2.5 px-3">RMSE ↓</th>
                        <th className="py-2.5 px-3">R² ↑</th>
                        <th className="py-2.5 px-3">Pearson ↑</th>
                        <th className="py-2.5 pl-3">Per-Drug r ↑</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#27322a]/50">
                      {Object.entries(metadata.ablation_results.modalities).flatMap(([modName, models]) =>
                        Object.entries(models).map(([mName, m]) => (
                          <tr key={`${modName}-${mName}`} className="text-[#cbd5e1]">
                            <td className="py-2 pr-3 font-medium text-white">{modName}</td>
                            <td className="py-2 px-3">{mName}</td>
                            <td className="py-2 px-3">{m.MAE.toFixed(4)}</td>
                            <td className="py-2 px-3">{m.RMSE.toFixed(4)}</td>
                            <td className="py-2 px-3">{m.R2.toFixed(4)}</td>
                            <td className="py-2 px-3">{m.Pearson.toFixed(4)}</td>
                            <td className="py-2 pl-3">{m.mean_per_drug_pearson?.toFixed(4) ?? '—'}</td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              )}

              <div className="bg-[#161c18] border border-[#27322a] rounded-2xl p-6 text-xs text-[#94a3b8] leading-relaxed">
                <strong className="text-white block mb-1">Research Disclaimer</strong>
                OncoPredict is a research and educational system trained on pre-clinical cancer cell line data (GDSC2 and Cell Model Passports). Predictions must not be used as clinical recommendations, diagnoses, or treatment decisions.
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
