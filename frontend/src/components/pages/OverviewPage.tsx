import React from 'react';
import {
  ArrowRight,
  CircleDot,
  Database,
  FlaskConical,
  Layers,
  Network,
  Pill,
  Settings,
  TrendingUp,
} from 'lucide-react';
import type { PageId } from '../../types/oncopredict';

interface OverviewPageProps {
  onNavigate: (page: PageId) => void;
}

const HERO_STATS = [
  { label: 'Cancer Cell Lines', value: '944', icon: CircleDot },
  { label: 'GDSC2 Compounds', value: '234', icon: Pill },
  { label: 'Multi-Omics Features', value: '1,818', icon: Layers },
  { label: 'Historical V2 (D-BINN) R²', value: '0.7673', icon: TrendingUp },
];

const HOW_IT_WORKS = [
  {
    step: '01',
    title: 'Multi-Omics Input',
    desc: 'RNA-seq, mutation and CNV profiles with drug representation.',
    icon: Database,
  },
  {
    step: '02',
    title: 'Biologically Informed Model',
    desc: 'KEGG pathway encoding and drug-to-pathway cross-attention.',
    icon: Network,
  },
  {
    step: '03',
    title: 'Drug Response Prediction',
    desc: 'Predicts LN_IC50 response for cancer cell lines.',
    icon: FlaskConical,
  },
];

export const OverviewPage: React.FC<OverviewPageProps> = ({ onNavigate }) => {
  return (
    <div className="space-y-16">
      {/* Continuous Full-Bleed Warm Cinematic Hero */}
      <section className="relative -mt-10 pt-12 pb-8 lg:pt-16 lg:pb-10">
        {/* Full-viewport-width ambient canvas so no 1380px rectangular edge appears */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute top-0 bottom-0 left-1/2 w-screen -translate-x-1/2"
          style={{
            background: [
              'radial-gradient(ellipse 52% 65% at 70% 48%, rgba(168, 120, 48, 0.13) 0%, rgba(17, 14, 10, 0) 68%)',
              'radial-gradient(ellipse 42% 55% at 18% 28%, rgba(130, 95, 42, 0.07) 0%, rgba(10, 11, 13, 0) 68%)',
              'linear-gradient(180deg, #100E0B 0%, #0C0C0B 68%, #0A0B0D 100%)',
            ].join(', '),
          }}
        />

        <div className="relative z-10 mx-auto max-w-[1380px]">
          <div className="grid grid-cols-1 items-center gap-8 lg:grid-cols-12">
            {/* Left (~45%): Headline, Subtitle, Two Action Buttons */}
            <div className="space-y-7 lg:col-span-5">
              <div className="text-[11px] font-medium uppercase tracking-[0.22em] text-[#8E897F]">
                MULTI-OMICS · DEEP LEARNING · PRECISION ONCOLOGY
              </div>

              <h1 className="text-4xl leading-[1.15] font-normal tracking-[-0.015em] text-[#F4F1EA] sm:text-[50px]">
                Modeling Anti-Cancer
                <br />
                Drug Response
                <br />
                <span className="font-medium text-[#CFA758]">with Multi-Omics AI</span>
              </h1>

              <p className="max-w-[440px] text-[15px] leading-[1.65] font-normal text-[#A8A39B]">
                A biologically informed deep learning platform to predict drug response in cancer
                cell lines using transcriptomic, mutational and copy number profiles.
              </p>

              <div className="flex flex-wrap items-center gap-4 pt-1">
                <button
                  type="button"
                  onClick={() => onNavigate('predict')}
                  className="inline-flex items-center gap-2.5 rounded-lg bg-gradient-to-b from-[#DFBD69] to-[#C29B46] px-6 py-3 text-sm font-medium text-[#110E0A] shadow-sm transition-all hover:brightness-105 active:translate-y-px focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#CFA758]"
                >
                  <FlaskConical className="h-4 w-4" />
                  <span>Run Prediction</span>
                  <ArrowRight className="h-4 w-4" />
                </button>

                <button
                  type="button"
                  onClick={() => onNavigate('explorer')}
                  className="inline-flex items-center gap-2.5 rounded-lg border border-[#CFA758]/35 bg-[#16130F]/80 px-6 py-3 text-sm font-medium text-[#F4F1EA] transition-colors hover:border-[#CFA758]/70 hover:text-[#E5C97B] active:translate-y-px focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#CFA758]/60"
                >
                  <Settings className="h-4 w-4 text-[#CFA758]" />
                  <span>Explore Drugs</span>
                </button>
              </div>
            </div>

            {/* Right: Seamlessly Blended 3D Cancer-Cell Visualization */}
            <div className="relative flex items-center justify-center lg:col-span-7 lg:justify-end">
              <div className="relative flex w-full max-w-[660px] items-center justify-center">
                <img
                  src="/hero-cell.jpg"
                  alt="3D cancer cell and molecular interaction sphere"
                  className="pointer-events-none w-full select-none object-contain mix-blend-lighten"
                  style={{
                    WebkitMaskImage:
                      'radial-gradient(ellipse 66% 66% at 50% 50%, #000 32%, rgba(0,0,0,0.6) 56%, transparent 86%)',
                    maskImage:
                      'radial-gradient(ellipse 66% 66% at 50% 50%, #000 32%, rgba(0,0,0,0.6) 56%, transparent 86%)',
                  }}
                />
              </div>
            </div>
          </div>

          {/* Horizontal Statistics Strip Directly Below Hero */}
          <div className="mt-10 lg:mt-12">
            <div className="grid grid-cols-1 divide-y divide-[#CFA758]/15 rounded-xl border border-[#CFA758]/20 bg-[#16130E]/75 backdrop-blur-[2px] sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 lg:divide-x">
              {HERO_STATS.map((stat) => {
                const Icon = stat.icon;
                return (
                  <div key={stat.label} className="flex items-center gap-4 px-7 py-5">
                    <Icon className="h-6 w-6 shrink-0 text-[#CFA758]/80" strokeWidth={1.4} />
                    <div>
                      <div className="text-2xl font-medium tracking-tight text-[#F4F1EA]">
                        {stat.value}
                      </div>
                      <div className="mt-0.5 text-xs text-[#9E9990]">{stat.label}</div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </section>

      {/* Minimal Below-the-Fold How It Works (3 Clean Steps, No Heavy Cards) */}
      <section aria-label="How it works" className="mx-auto max-w-[1380px] pt-2 pb-6">
        <div className="mb-8 flex items-center justify-between">
          <h2 className="text-base font-medium tracking-wide text-[#A39E95] uppercase">
            How It Works
          </h2>
          <button
            type="button"
            onClick={() => onNavigate('methodology')}
            className="text-xs font-medium text-[#CFA758] transition-colors hover:text-[#E5C97B] focus-visible:outline-none focus-visible:underline"
          >
            Methodology →
          </button>
        </div>

        <div className="grid grid-cols-1 items-start gap-8 md:grid-cols-11 md:gap-4">
          {HOW_IT_WORKS.map((item, idx) => {
            const Icon = item.icon;
            return (
              <React.Fragment key={item.step}>
                <div className="flex items-start gap-3.5 md:col-span-3">
                  <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-[#CFA758]/25 bg-[#121418]/60">
                    <Icon className="h-4 w-4 text-[#CFA758]" strokeWidth={1.5} />
                  </div>
                  <div className="space-y-1">
                    <div className="text-sm font-medium text-[#F4F1EA]">{item.title}</div>
                    <p className="text-xs leading-relaxed text-[#9E9990]">{item.desc}</p>
                  </div>
                </div>
                {idx < HOW_IT_WORKS.length - 1 && (
                  <div className="hidden items-center pt-4 md:col-span-1 md:flex">
                    <div className="h-px w-full bg-[#CFA758]/25" />
                    <ArrowRight className="ml-1 h-3 w-3 shrink-0 text-[#CFA758]/50" />
                  </div>
                )}
              </React.Fragment>
            );
          })}
        </div>
      </section>
    </div>
  );
};
