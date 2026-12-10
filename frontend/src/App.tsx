import { useEffect, useState } from 'react';
import { DisclaimerFooter } from './components/DisclaimerFooter';
import { PageTransition } from './components/MotionPrimitives';
import { Navbar } from './components/Navbar';
import { DrugExplorerPage } from './components/pages/DrugExplorerPage';
import { MethodologyPage } from './components/pages/MethodologyPage';
import { OverviewPage } from './components/pages/OverviewPage';
import { PerformancePage } from './components/pages/PerformancePage';
import { PredictPage } from './components/pages/PredictPage';
import { SourcesPage } from './components/pages/SourcesPage';
import type { DrugInfo, MetadataResponse, PageId } from './types/oncopredict';

const ENV_API_URL = (import.meta.env.VITE_API_URL || '').trim().replace(/\/+$/, '');
const API_BASE = ENV_API_URL || (import.meta.env.DEV ? 'http://localhost:8000' : '');
const MISSING_PROD_API_URL = !import.meta.env.DEV && !ENV_API_URL;

export function App() {
  const [activePage, setActivePage] = useState<PageId>('overview');
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [cellLines, setCellLines] = useState<string[]>([]);
  const [drugs, setDrugs] = useState<DrugInfo[]>([]);

  useEffect(() => {
    if (MISSING_PROD_API_URL) {
      console.error('Configuration error: VITE_API_URL must be set for production builds.');
      setApiOnline(false);
      return;
    }
    let cancelled = false;
    async function loadMetadata() {
      try {
        const res = await fetch(`${API_BASE}/metadata`);
        if (!res.ok) throw new Error('Metadata request failed');
        const data: MetadataResponse = await res.json();
        if (!cancelled) {
          setCellLines(Array.isArray(data.cell_lines) ? data.cell_lines : []);
          setDrugs(Array.isArray(data.drugs) ? data.drugs : []);
          setApiOnline(true);
        }
      } catch {
        if (!cancelled) {
          setApiOnline(false);
        }
      }
    }
    loadMetadata();
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="flex min-h-screen flex-col bg-[#0A0B0D] text-[#F4F1EA]">
      <Navbar activePage={activePage} onNavigate={setActivePage} apiOnline={apiOnline} />

      {MISSING_PROD_API_URL && (
        <div
          role="alert"
          className="border-b border-red-500/40 bg-red-950/60 px-6 py-3 text-center text-xs text-red-200"
        >
          Production configuration error: <span className="font-mono">VITE_API_URL</span> is not
          set. Rebuild the frontend with your V2 backend URL.
        </div>
      )}

      <main className="mx-auto w-full max-w-[1380px] flex-1 px-6 py-10 lg:px-10">
        <PageTransition pageKey={activePage}>
          {activePage === 'overview' && <OverviewPage onNavigate={setActivePage} />}
          {activePage === 'predict' && (
            <PredictPage
              apiBase={API_BASE}
              cellLines={cellLines}
              drugs={drugs}
              apiOnline={apiOnline}
            />
          )}
          {activePage === 'explorer' && (
            <DrugExplorerPage apiBase={API_BASE} drugs={drugs} apiOnline={apiOnline} />
          )}
          {activePage === 'methodology' && <MethodologyPage />}
          {activePage === 'performance' && <PerformancePage />}
          {activePage === 'sources' && <SourcesPage />}
        </PageTransition>
      </main>

      <DisclaimerFooter />
    </div>
  );
}

export default App;
