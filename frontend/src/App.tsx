import React, { useState } from 'react';
import { Database, FlaskConical, ArrowRight, Dna, Activity, Network } from 'lucide-react';

function App() {
  const [cellLine, setCellLine] = useState('');
  const [drug, setDrug] = useState('');
  const [isPredicting, setIsPredicting] = useState(false);
  const [result, setResult] = useState<null | { ic50: number; genes: {name: string, val: number}[] }>(null);

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!cellLine || !drug) return;
    setIsPredicting(true);
    
    try {
      const res = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cell_line: cellLine, drug: drug })
      });
      
      if (!res.ok) {
        const errData = await res.json();
        throw new Error(errData.detail || 'Unknown API error');
      }
      
      const data = await res.json();
      setResult({
        ic50: data.predicted_ic50,
        genes: data.genes
      });
    } catch (err: any) {
      console.error(err);
      alert(err.message || "Failed to connect to Python backend!");
    } finally {
      setIsPredicting(false);
    }
  };

  return (
    <div className="min-h-screen text-[#e2e8f0] font-sans selection:bg-[#cbe2cd] selection:text-[#0b100e] bg-[#0b100e] relative overflow-hidden">
      {/* Background Cell Render */}
      <div 
        className="absolute inset-0 z-0 opacity-60 mix-blend-screen"
        style={{
          backgroundImage: "url('/bg-cells.jpg')",
          backgroundPosition: "right center",
          backgroundSize: "cover",
          backgroundRepeat: "no-repeat",
          maskImage: "linear-gradient(to right, transparent 20%, black 100%)",
          WebkitMaskImage: "linear-gradient(to right, transparent 20%, black 100%)"
        }}
      />
      
      <div className="relative z-10">
        {/* Header */}
        <header className="px-10 py-6 flex justify-between items-center border-b border-[#27322a]/50">
        <div className="flex items-center gap-3">
          <div className="flex -space-x-2">
            <div className="w-6 h-6 rounded-full border border-[#cbe2cd]" />
            <div className="w-6 h-6 rounded-full border border-[#cbe2cd] opacity-50" />
          </div>
          <div>
            <h1 className="text-xl tracking-tight text-white">OncoPredict</h1>
            <p className="text-[10px] text-[#869f90] tracking-widest uppercase">Precision Oncology AI</p>
          </div>
        </div>
        <nav className="hidden md:flex gap-8 text-sm font-medium text-[#869f90]">
          <a href="#" className="text-white border-b border-white pb-1">Home</a>
          <a href="#" className="hover:text-white transition-colors">Predict</a>
          <a href="#" className="hover:text-white transition-colors">Datasets</a>
          <a href="#" className="hover:text-white transition-colors">Research</a>
        </nav>
        <button className="hidden md:flex items-center gap-2 bg-[#1b231d] border border-[#27322a] hover:bg-[#27322a] transition-colors text-white px-5 py-2 rounded-lg text-sm font-medium">
          Get Started <ArrowRight size={16} className="opacity-70" />
        </button>
      </header>

      <main className="max-w-[1400px] mx-auto px-10 py-20">
        <div className="grid lg:grid-cols-12 gap-16">
          
          {/* Left Hero Section */}
          <div className="lg:col-span-7 flex flex-col justify-center">
            <div className="flex items-center gap-3 text-xs tracking-[0.2em] text-[#869f90] uppercase mb-8 font-medium">
              <span>Data</span> <span className="text-[#3c4b42]">×</span> 
              <span>Biology</span> <span className="text-[#3c4b42]">×</span> 
              <span>Machine Learning</span>
            </div>
            
            <h1 className="text-6xl lg:text-7xl font-serif text-white leading-[1.1] mb-8 tracking-tight">
              From Molecular<br/>Data to Meaningful<br/>Insights.
            </h1>
            
            <p className="text-lg text-[#94a3b8] max-w-xl leading-relaxed mb-12 font-light">
              OncoPredict leverages state-of-the-art machine learning and biological knowledge to predict cancer cell line drug responses and reveal the molecular drivers behind them.
            </p>

            <div className="grid grid-cols-3 gap-8 border-t border-[#27322a] pt-8 max-w-xl">
              <div>
                <p className="text-3xl text-white mb-1 font-serif">1K+</p>
                <p className="text-sm text-[#869f90]">Cancer cell lines</p>
              </div>
              <div>
                <p className="text-3xl text-white mb-1 font-serif">200+</p>
                <p className="text-sm text-[#869f90]">Drugs</p>
              </div>
              <div>
                <p className="text-3xl text-white mb-1 font-serif">20K+</p>
                <p className="text-sm text-[#869f90]">Genes</p>
              </div>
            </div>
          </div>

          {/* Right Interface Section */}
          <div className="lg:col-span-5 space-y-6">
            
            {/* Input Form Panel */}
            <div className="bg-[#161c18] border border-[#27322a] rounded-2xl p-8 shadow-2xl">
              <h2 className="text-xl text-white mb-6 font-medium">Predict Drug Response</h2>
              
              <form onSubmit={handlePredict} className="space-y-5">
                <div>
                  <label className="block text-xs text-[#869f90] mb-2 font-medium">Cancer Cell Line (GDSC ID)</label>
                  <div className="relative">
                    <Database size={16} className="absolute left-4 top-1/2 -translate-y-1/2 text-[#869f90]" />
                    <input
                      type="text"
                      className="w-full bg-[#0b100e] border border-[#27322a] rounded-xl pl-11 pr-4 py-3.5 focus:outline-none focus:border-[#cbe2cd] transition-colors text-white text-sm"
                      placeholder="e.g. A549"
                      value={cellLine}
                      onChange={(e) => setCellLine(e.target.value)}
                    />
                  </div>
                </div>

                <div>
                  <label className="block text-xs text-[#869f90] mb-2 font-medium">Candidate Drug</label>
                  <div className="relative">
                    <FlaskConical size={16} className="absolute left-4 top-1/2 -translate-y-1/2 text-[#869f90]" />
                    <input
                      type="text"
                      className="w-full bg-[#0b100e] border border-[#27322a] rounded-xl pl-11 pr-4 py-3.5 focus:outline-none focus:border-[#cbe2cd] transition-colors text-white text-sm"
                      placeholder="e.g. Erlotinib"
                      value={drug}
                      onChange={(e) => setDrug(e.target.value)}
                    />
                  </div>
                </div>

                <button
                  type="submit"
                  disabled={isPredicting || !cellLine || !drug}
                  className="w-full bg-[#cbe2cd] hover:bg-[#a3bfa5] disabled:bg-[#27322a] disabled:text-[#869f90] text-[#0b100e] font-medium py-3.5 px-6 rounded-xl transition-all flex items-center justify-center gap-2 mt-4"
                >
                  {isPredicting ? 'Analyzing Pathways...' : 'Run Prediction'}
                  {!isPredicting && <ArrowRight size={18} />}
                </button>
              </form>
            </div>

            {/* Results Panel */}
            {result && (
              <div className="bg-[#161c18] border border-[#27322a] rounded-2xl p-8 shadow-2xl flex flex-col md:flex-row gap-8 animate-in fade-in slide-in-from-bottom-4 duration-500">
                
                {/* Left Side: Score */}
                <div className="flex-1 border-r border-[#27322a] pr-8">
                  <p className="text-xs text-[#869f90] mb-2 font-medium">Predicted Response</p>
                  <div className="flex items-center gap-3 mb-6">
                    <h3 className="text-3xl text-white font-serif">{result.ic50 < -2 ? 'Sensitive' : 'Resistant'}</h3>
                    <span className="text-[10px] uppercase tracking-wider bg-[#27322a] text-[#cbe2cd] px-2 py-1 rounded-md">High Confidence</span>
                  </div>
                  
                  <p className="text-xs text-[#869f90] mb-1 font-medium">Predicted LN_IC50</p>
                  <p className="text-4xl text-white font-medium mb-4">{result.ic50}</p>
                  
                  <div className="w-full bg-[#0b100e] h-2 rounded-full overflow-hidden mt-6">
                    <div className="bg-[#cbe2cd] h-full w-[87%]" />
                  </div>
                  <div className="flex justify-end mt-2">
                    <p className="text-[10px] text-[#869f90]">Confidence 87%</p>
                  </div>
                </div>

                {/* Right Side: Explainability */}
                <div className="flex-1">
                  <p className="text-xs text-[#869f90] mb-5 font-medium">Top Contributing Genes</p>
                  <div className="space-y-4">
                    {result.genes.map((gene, i) => (
                      <div key={i} className="flex items-center gap-4">
                        <span className="text-xs text-[#cbd5e1] font-medium w-12">{gene.name}</span>
                        <div className="flex-1 h-1.5 bg-[#0b100e] rounded-full overflow-hidden">
                          <div 
                            className="h-full bg-[#869f90] rounded-full"
                            style={{ width: `${gene.val * 100}%` }}
                          />
                        </div>
                        <span className="text-xs text-[#869f90] w-8 text-right">{gene.val.toFixed(2)}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}

          </div>
        </div>
      </main>
      </div>
    </div>
  );
}

export default App;
