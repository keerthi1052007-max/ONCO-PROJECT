import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Database,
  Dna,
  FlaskConical,
  Network,
  Sparkles,
  AlertTriangle,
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
  pathways: string[];
  model_metrics?: {
    total_cell_lines_expression?: number;
    matched_gdsc2_cell_lines?: number;
    num_drugs?: number;
    num_genes?: number;
    num_pathways?: number;
    pathway_edges?: number;
    train_samples?: number;
    val_samples?: number;
    test_samples?: number;
    metrics?: Record<string, ModelMetricRow>;
  };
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
}

interface PredictionResult {
  cell_line: string;
  drug: string;
  predicted_ic50: number;
  sensitivity: 'Sensitive' | 'Intermediate' | 'Resistant';
  z_score: number | null;
  confidence: number;
  putative_target: string;
  drug_pathway: string;
  drug_ic50_median: number | null;
  drug_ic50_range: [number, number] | null;
  experimental_ic50: number | null;
  genes: GeneAttr[];
  pathways: PathwayAttr[];
}

const PRESETS = [
  { cell: 'A549', drug: 'Erlotinib', note: 'NSCLC · EGFR inhibitor' },
  { cell: 'A673', drug: 'Camptothecin', note: 'Ewing · TOP1 inhibitor' },
  { cell: 'MCF7', drug: 'Tamoxifen', note: 'Breast · ER modulator' },
  { cell: 'COLO-829', drug: 'Dabrafenib', note: 'Melanoma · BRAF inhibitor' },
  { cell: 'SW780', drug: 'Cisplatin', note: 'Bladder · DNA crosslinker' },
];

type Tab = 'predict' | 'datasets' | 'research';

function App() {
  const [activeTab, setActiveTab] = useState<Tab>('predict');
  const [cellLine, setCellLine] = useState('A549');
  const [drug, setDrug] = useState('Erlotinib');
  const [isPredicting, setIsPredicting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);

  const [metadata, setMetadata] = useState<MetadataResponse | null>(null);
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  useEffect(() => {
    let cancelled = false;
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
    return () => {
      cancelled = true;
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
      setBackendOnline(true);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Failed to connect to Python backend.';
      setErrorMsg(msg);
    } finally {
      setIsPredicting(false);
    }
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
    return 'bg-[#331c1c] text-[#fca5a5] border border-[#5e2f2f]';
  };

  const stats = metadata?.model_metrics;

  return (
    <div className="min-h-screen text-[#e2e8f0] font-sans selection:bg-[#cbe2cd] selection:text-[#0b100e] bg-[#0b100e] relative overflow-x-hidden">
      {/* Background Cell Render */}
      <div
        className="fixed inset-0 z-0 opacity-50 mix-blend-screen pointer-events-none"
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
        <header className="px-6 lg:px-10 py-5 flex justify-between items-center border-b border-[#27322a]/60 backdrop-blur-sm bg-[#0b100e]/60 sticky top-0 z-20">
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

          <nav className="flex gap-6 md:gap-8 text-sm font-medium text-[#869f90]">
            <button
              type="button"
              onClick={() => setActiveTab('predict')}
              className={`pb-1 transition-colors ${
                activeTab === 'predict' ? 'text-white border-b border-white' : 'hover:text-white'
              }`}
            >
              Predict
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('datasets')}
              className={`pb-1 transition-colors ${
                activeTab === 'datasets' ? 'text-white border-b border-white' : 'hover:text-white'
              }`}
            >
              Datasets
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('research')}
              className={`pb-1 transition-colors ${
                activeTab === 'research' ? 'text-white border-b border-white' : 'hover:text-white'
              }`}
            >
              Research
            </button>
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
                ? 'Model Ready'
                : backendOnline === false
                  ? 'API Offline'
                  : 'Connecting...'}
            </span>
            <button
              type="button"
              onClick={() => {
                setActiveTab('predict');
                runPrediction(cellLine || 'A549', drug || 'Erlotinib');
              }}
              className="flex items-center gap-2 bg-[#1b231d] border border-[#27322a] hover:bg-[#27322a] transition-colors text-white px-4 py-2 rounded-lg text-sm font-medium"
            >
              Quick Run <ArrowRight size={15} className="opacity-70" />
            </button>
          </div>
        </header>

        <main className="max-w-[1400px] mx-auto px-6 lg:px-10 py-12 lg:py-16">
          {activeTab === 'predict' && (
            <div className="grid lg:grid-cols-12 gap-12 items-start">
              {/* Left Hero Section */}
              <div className="lg:col-span-6 flex flex-col justify-center">
                <div className="flex items-center gap-3 text-xs tracking-[0.2em] text-[#869f90] uppercase mb-6 font-medium">
                  <span>RNA-seq TPM</span> <span className="text-[#3c4b42]">×</span>
                  <span>KEGG Pathways</span> <span className="text-[#3c4b42]">×</span>
                  <span>BINN</span>
                </div>

                <h2 className="text-5xl lg:text-6xl font-serif text-white leading-[1.1] mb-6 tracking-tight">
                  From Molecular
                  <br />
                  Data to Meaningful
                  <br />
                  Insights.
                </h2>

                <p className="text-base lg:text-lg text-[#94a3b8] max-w-xl leading-relaxed mb-8 font-light">
                  OncoPredict uses a Biologically-Informed Neural Network trained on real Sanger/Broad RNA-seq profiles, KEGG cancer pathways, and GDSC2 drug sensitivity data to predict IC50 and explain the molecular drivers.
                </p>

                {/* Quick Example Presets */}
                <div className="mb-10">
                  <p className="text-xs uppercase tracking-wider text-[#869f90] mb-3 flex items-center gap-1.5">
                    <Sparkles size={13} /> Sample Oncology Pairs
                  </p>
                  <div className="flex flex-wrap gap-2">
                    {PRESETS.map((p) => (
                      <button
                        key={`${p.cell}-${p.drug}`}
                        type="button"
                        onClick={() => applyPreset(p.cell, p.drug)}
                        className="text-left bg-[#161c18]/90 hover:bg-[#1f2922] border border-[#27322a] hover:border-[#cbe2cd]/50 rounded-xl px-3.5 py-2 transition-all"
                      >
                        <div className="text-xs font-medium text-white">
                          {p.cell} × {p.drug}
                        </div>
                        <div className="text-[10px] text-[#869f90]">{p.note}</div>
                      </button>
                    ))}
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-6 border-t border-[#27322a] pt-7 max-w-xl">
                  <div>
                    <p className="text-3xl text-white mb-1 font-serif">
                      {stats?.total_cell_lines_expression?.toLocaleString() || '1,898'}
                    </p>
                    <p className="text-xs text-[#869f90]">RNA-seq cell lines</p>
                  </div>
                  <div>
                    <p className="text-3xl text-white mb-1 font-serif">
                      {stats?.num_drugs || '234'}
                    </p>
                    <p className="text-xs text-[#869f90]">GDSC2 compounds</p>
                  </div>
                  <div>
                    <p className="text-3xl text-white mb-1 font-serif">
                      {stats?.num_pathways || '24'}
                    </p>
                    <p className="text-xs text-[#869f90]">KEGG pathways</p>
                  </div>
                </div>
              </div>

              {/* Right Interface Section */}
              <div className="lg:col-span-6 space-y-6">
                {/* Input Form Panel */}
                <div className="bg-[#161c18]/95 border border-[#27322a] rounded-2xl p-7 shadow-2xl">
                  <div className="flex items-center justify-between mb-5">
                    <h2 className="text-xl text-white font-medium">Predict Drug Response</h2>
                    <span className="text-[11px] text-[#869f90]">
                      GDSC2 · Integrated Gradients
                    </span>
                  </div>

                  <form onSubmit={handlePredict} className="space-y-4">
                    <div className="grid sm:grid-cols-2 gap-4">
                      <div>
                        <label className="block text-xs text-[#869f90] mb-1.5 font-medium">
                          Cancer Cell Line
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

                      <div>
                        <label className="block text-xs text-[#869f90] mb-1.5 font-medium">
                          Candidate Drug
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
                    </div>

                    {selectedDrugMeta && (
                      <div className="text-xs text-[#869f90] bg-[#0b100e]/70 border border-[#27322a] rounded-lg px-3.5 py-2 flex flex-wrap justify-between gap-2">
                        <span>
                          Target: <strong className="text-[#cbe2cd]">{selectedDrugMeta.putative_target}</strong>
                        </span>
                        <span>
                          Pathway: <strong className="text-white">{selectedDrugMeta.pathway_name}</strong>
                        </span>
                        <span>
                          GDSC2 Median LN_IC50: <strong className="text-white">{selectedDrugMeta.ic50_median}</strong>
                        </span>
                      </div>
                    )}

                    {errorMsg && (
                      <div className="flex items-start gap-2.5 text-xs text-[#fca5a5] bg-[#2a1515] border border-[#5e2a2a] rounded-xl px-4 py-3">
                        <AlertTriangle size={16} className="shrink-0 mt-0.5" />
                        <span>{errorMsg}</span>
                      </div>
                    )}

                    <button
                      type="submit"
                      disabled={isPredicting || !cellLine.trim() || !drug.trim()}
                      className="w-full bg-[#cbe2cd] hover:bg-[#a3bfa5] disabled:bg-[#27322a] disabled:text-[#869f90] text-[#0b100e] font-medium py-3.5 px-6 rounded-xl transition-all flex items-center justify-center gap-2"
                    >
                      {isPredicting ? 'Analyzing Biological Pathways...' : 'Run Prediction'}
                      {!isPredicting && <ArrowRight size={18} />}
                    </button>
                  </form>
                </div>

                {/* Results Panel */}
                {result && (
                  <div className="bg-[#161c18]/95 border border-[#27322a] rounded-2xl p-7 shadow-2xl space-y-6">
                    <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#27322a] pb-4">
                      <div>
                        <p className="text-xs text-[#869f90]">
                          {result.cell_line} × {result.drug}
                        </p>
                        <p className="text-[11px] text-[#64748b]">
                          Target: {result.putative_target} · {result.drug_pathway}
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

                    {/* Score & Reference Row */}
                    <div className="grid sm:grid-cols-2 gap-6">
                      <div className="sm:border-r sm:border-[#27322a] sm:pr-6">
                        <p className="text-xs text-[#869f90] mb-1 font-medium">
                          Predicted LN_IC50
                        </p>
                        <div className="flex items-baseline gap-3">
                          <p className="text-4xl text-white font-serif">{result.predicted_ic50}</p>
                          {result.z_score !== null && (
                            <span className="text-xs text-[#869f90]">
                              Z = {result.z_score > 0 ? `+${result.z_score}` : result.z_score} vs drug mean
                            </span>
                          )}
                        </div>

                        {result.drug_ic50_median !== null && (
                          <div className="mt-3 text-xs text-[#94a3b8] space-y-1">
                            <div>
                              Drug Median: <span className="text-white">{result.drug_ic50_median}</span>{' '}
                              {result.drug_ic50_range && (
                                <span className="text-[#64748b]">
                                  (range {result.drug_ic50_range[0]} to {result.drug_ic50_range[1]})
                                </span>
                              )}
                            </div>
                            {result.experimental_ic50 !== null && (
                              <div className="flex items-center gap-1.5 text-[#cbe2cd]">
                                <CheckCircle2 size={13} />
                                GDSC2 Measured LN_IC50:{' '}
                                <strong className="text-white">{result.experimental_ic50}</strong>
                              </div>
                            )}
                          </div>
                        )}

                        <div className="mt-5">
                          <div className="flex justify-between text-[11px] text-[#869f90] mb-1.5">
                            <span>MC-Dropout Consistency</span>
                            <span className="text-white">{result.confidence}%</span>
                          </div>
                          <div className="w-full bg-[#0b100e] h-2 rounded-full overflow-hidden">
                            <div
                              className="bg-[#cbe2cd] h-full transition-all duration-500"
                              style={{ width: `${result.confidence}%` }}
                            />
                          </div>
                        </div>
                      </div>

                      {/* Top Contributing Genes */}
                      <div>
                        <p className="text-xs text-[#869f90] mb-3.5 font-medium flex items-center gap-1.5">
                          <Dna size={14} /> Top Contributing Genes (Integrated Gradients)
                        </p>
                        <div className="space-y-3">
                          {result.genes.map((gene, i) => (
                            <div key={i} className="flex items-center gap-3">
                              <span
                                className="text-xs text-[#e2e8f0] font-medium w-20 truncate"
                                title={`${gene.name} (Expr Z=${gene.z_expr ?? 'n/a'})`}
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
                              <span className="text-[11px] text-[#869f90] w-10 text-right">
                                {gene.val.toFixed(2)}
                              </span>
                            </div>
                          ))}
                        </div>
                        <p className="text-[10px] text-[#64748b] mt-3">
                          Green pushes toward lower IC50 (sensitivity); red toward higher IC50 (resistance).
                        </p>
                      </div>
                    </div>

                    {/* Top Contributing KEGG Pathways */}
                    {result.pathways && result.pathways.length > 0 && (
                      <div className="border-t border-[#27322a] pt-4">
                        <p className="text-xs text-[#869f90] mb-3 font-medium flex items-center gap-1.5">
                          <Network size={14} /> Top Active KEGG Pathways
                        </p>
                        <div className="grid sm:grid-cols-2 gap-2.5">
                          {result.pathways.map((pw, idx) => (
                            <div
                              key={idx}
                              className="bg-[#0b100e]/80 border border-[#27322a] rounded-lg px-3 py-2"
                            >
                              <div className="flex justify-between text-xs mb-1">
                                <span className="text-[#e2e8f0] truncate pr-2">{pw.name}</span>
                                <span className="text-[#cbe2cd] shrink-0">
                                  {(pw.val * 100).toFixed(0)}%
                                </span>
                              </div>
                              <div className="w-full h-1 bg-[#161c18] rounded-full overflow-hidden">
                                <div
                                  className="h-full bg-[#869f90] rounded-full"
                                  style={{ width: `${pw.val * 100}%` }}
                                />
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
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
                    Cell lines profiled across {stats?.num_genes || 800} high-variance KEGG cancer genes (log2 TPM+1, Z-scored on train split).
                  </p>
                </div>

                <div className="bg-[#161c18] border border-[#27322a] rounded-2xl p-6">
                  <FlaskConical className="text-[#cbe2cd] mb-3" size={22} />
                  <h3 className="text-white font-medium mb-1">GDSC2 Dose Response</h3>
                  <p className="text-3xl font-serif text-white mb-2">
                    {stats?.num_drugs || 234} Drugs
                  </p>
                  <p className="text-xs text-[#869f90]">
                    {stats?.matched_gdsc2_cell_lines || 944} matched cell lines, encoded via 512-bit RDKit Morgan fingerprints (radius 2).
                  </p>
                </div>

                <div className="bg-[#161c18] border border-[#27322a] rounded-2xl p-6">
                  <Network className="text-[#cbe2cd] mb-3" size={22} />
                  <h3 className="text-white font-medium mb-1">KEGG Pathway Mask</h3>
                  <p className="text-3xl font-serif text-white mb-2">
                    {stats?.pathway_edges?.toLocaleString() || '1,606'} Edges
                  </p>
                  <p className="text-xs text-[#869f90]">
                    Sparse gene-to-pathway adjacency matrix across {stats?.num_pathways || 24} curated oncology & drug-resistance pathways.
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
                <h2 className="text-4xl font-serif text-white mb-3">
                  Model Evaluation & Architecture
                </h2>
                <p className="text-[#94a3b8]">
                  Leakage-safe evaluation on completely unseen test cell lines (Train:{' '}
                  {stats?.train_samples?.toLocaleString() || '—'} · Val:{' '}
                  {stats?.val_samples?.toLocaleString() || '—'} · Test:{' '}
                  {stats?.test_samples?.toLocaleString() || '—'}).
                </p>
              </div>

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
                            name.includes('Biologically') ? 'bg-[#1b271f]/60 text-white font-medium' : 'text-[#cbd5e1]'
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
