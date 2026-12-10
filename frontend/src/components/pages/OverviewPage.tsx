import React, { useState } from 'react';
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
import { AnimatedNumber, RevealSection, usePrefersReducedMotion } from '../MotionPrimitives';

interface OverviewPageProps {
  onNavigate: (page: PageId) => void;
}

const HERO_STATS = [
  { label: 'Cancer Cell Lines', numeric: 944, decimals: 0, useGrouping: false, icon: CircleDot },
  { label: 'GDSC2 Compounds', numeric: 234, decimals: 0, useGrouping: false, icon: Pill },
  { label: 'Multi-Omics Features', numeric: 1818, decimals: 0, useGrouping: true, icon: Layers },
  { label: 'Historical V2 (D-BINN) R²', numeric: 0.7673, decimals: 4, useGrouping: false, icon: TrendingUp },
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
  const reducedMotion = usePrefersReducedMotion();
  const [tilt, setTilt] = useState<{ rx: number; ry: number }>({ rx: 0, ry: 0 });

  const handleHeroPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (reducedMotion || e.pointerType === 'touch') return;
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / rect.width - 0.5;
    const ny = (e.clientY - rect.top) / rect.height - 0.5;
    setTilt({
      rx: Math.max(-4, Math.min(4, -ny * 6)),
      ry: Math.max(-4, Math.min(4, nx * 6)),
    });
  };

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
              'radial-gradient(ellipse 52% 65% at 70% 48%, rgba(168, 120, 48, 0.14) 0%, rgba(17, 14, 10, 0) 68%)',
              'radial-gradient(ellipse 42% 55% at 18% 28%, rgba(130, 95, 42, 0.08) 0%, rgba(10, 11, 13, 0) 68%)',
              'linear-gradient(180deg, #100E0B 0%, #0C0C0B 68%, #0A0B0D 100%)',
            ].join(', '),
          }}
        />

        <div className="relative z-10 mx-auto max-w-[1380px]">
          <div className="grid grid-cols-1 items-center gap-8 lg:grid-cols-12">
            {/* Left (~45%): Headline, Subtitle, Two Action Buttons */}
            <div className="space-y-7 lg:col-span-5">
              <RevealSection delayMs={40}>
                <div className="inline-flex items-center gap-2 text-[11px] font-medium uppercase tracking-[0.22em] text-[#8E897F]">
                  <span className="h-px w-5 bg-[#CFA758]/60" />
                  <span>MULTI-OMICS · DEEP LEARNING · PRECISION ONCOLOGY</span>
                </div>
              </RevealSection>

              <RevealSection delayMs={110}>
                <h1 className="font-display text-4xl leading-[1.08] font-normal tracking-[-0.02em] text-[#F4F1EA] sm:text-[54px]">
                  Modeling Anti-Cancer
                  <br />
                  Drug Response
                  <br />
                  <span className="font-medium italic text-[#CFA758]">with Multi-Omics AI</span>
                </h1>
              </RevealSection>

              <RevealSection delayMs={180}>
                <p className="max-w-[440px] text-[15px] leading-[1.65] font-normal text-[#A8A39B]">
                  A biologically informed deep learning platform to predict drug response in cancer
                  cell lines using transcriptomic, mutational and copy number profiles.
                </p>
              </RevealSection>

              <RevealSection delayMs={250}>
                <div className="flex flex-wrap items-center gap-4 pt-1">
                  <button
                    type="button"
                    onClick={() => onNavigate('predict')}
                    className="group inline-flex items-center gap-2.5 rounded-lg bg-gradient-to-b from-[#DFBD69] to-[#C29B46] px-6 py-3 text-sm font-medium text-[#110E0A] shadow-sm transition-all duration-200 hover:-translate-y-0.5 hover:brightness-105 active:translate-y-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#CFA758]"
                  >
                    <FlaskConical className="h-4 w-4 transition-transform duration-200 group-hover:-rotate-6" />
                    <span>Run Prediction</span>
                    <ArrowRight className="h-4 w-4 transition-transform duration-200 group-hover:translate-x-0.5" />
                  </button>

                  <button
                    type="button"
                    onClick={() => onNavigate('explorer')}
                    className="group inline-flex items-center gap-2.5 rounded-lg border border-[#CFA758]/35 bg-[#16130F]/80 px-6 py-3 text-sm font-medium text-[#F4F1EA] transition-all duration-200 hover:-translate-y-0.5 hover:border-[#CFA758]/70 hover:text-[#E5C97B] active:translate-y-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#CFA758]/60"
                  >
                    <Settings className="h-4 w-4 text-[#CFA758] transition-transform duration-300 group-hover:rotate-45" />
                    <span>Explore Drugs</span>
                  </button>
                </div>
              </RevealSection>
            </div>

            {/* Right: Seamlessly Blended 3D Cancer-Cell Visualization with Subtle Tilt & Orbital Ring */}
            <div
              onPointerMove={handleHeroPointerMove}
              onPointerLeave={() => setTilt({ rx: 0, ry: 0 })}
              className="relative flex items-center justify-center lg:col-span-7 lg:justify-end"
            >
              <div
                className="relative flex w-full max-w-[660px] items-center justify-center"
                style={
                  reducedMotion
                    ? undefined
                    : {
                        transform: `perspective(950px) rotateX(${tilt.rx}deg) rotateY(${tilt.ry}deg)`,
                        transition: 'transform 350ms cubic-bezier(0.22, 1, 0.36, 1)',
                      }
                }
              >
                {/* Delicate orbital reference ring */}
                <svg
                  aria-hidden="true"
                  viewBox="0 0 500 500"
                  className="onco-orbit-slow pointer-events-none absolute h-[84%] w-[84%] opacity-35"
                >
                  <circle
                    cx="250"
                    cy="250"
                    r="236"
                    fill="none"
                    stroke="rgba(207, 167, 88, 0.35)"
                    strokeWidth="0.8"
                    strokeDasharray="4 10"
                  />
                </svg>

                <img
                  src="/hero-cell.jpg"
                  alt="3D cancer cell and molecular interaction sphere"
                  className="onco-float-slow pointer-events-none w-full select-none object-contain mix-blend-lighten"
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
          <RevealSection delayMs={280} className="mt-10 lg:mt-12">
            <div className="grid grid-cols-1 divide-y divide-[#CFA758]/15 rounded-xl border border-[#CFA758]/20 bg-[#16130E]/75 backdrop-blur-[2px] sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 lg:divide-x">
              {HERO_STATS.map((stat) => {
                const Icon = stat.icon;
                return (
                  <div
                    key={stat.label}
                    className="group flex items-center gap-4 px-7 py-5 transition-colors duration-200 hover:bg-[#CFA758]/[0.04]"
                  >
                    <Icon
                      className="h-6 w-6 shrink-0 text-[#CFA758]/80 transition-transform duration-200 group-hover:scale-110"
                      strokeWidth={1.4}
                    />
                    <div>
                      <div className="font-mono text-2xl font-medium tracking-tight text-[#F4F1EA]">
                        <AnimatedNumber
                          value={stat.numeric}
                          decimals={stat.decimals}
                          useGrouping={stat.useGrouping}
                        />
                      </div>
                      <div className="mt-0.5 text-xs text-[#9E9990]">{stat.label}</div>
                    </div>
                  </div>
                );
              })}
            </div>
          </RevealSection>
        </div>
      </section>

      {/* Minimal Below-the-Fold How It Works (3 Clean Steps, Scroll-Revealed) */}
      <RevealSection delayMs={60}>
        <section aria-label="How it works" className="mx-auto max-w-[1380px] pt-2 pb-6">
          <div className="mb-8 flex items-center justify-between">
            <h2 className="text-xs font-medium tracking-[0.16em] text-[#A39E95] uppercase">
              How It Works
            </h2>
            <button
              type="button"
              onClick={() => onNavigate('methodology')}
              className="group inline-flex items-center gap-1 text-xs font-medium text-[#CFA758] transition-colors hover:text-[#E5C97B] focus-visible:outline-none focus-visible:underline"
            >
              <span>Methodology</span>
              <ArrowRight className="h-3.5 w-3.5 transition-transform duration-200 group-hover:translate-x-0.5" />
            </button>
          </div>

          <div className="grid grid-cols-1 items-start gap-8 md:grid-cols-11 md:gap-4">
            {HOW_IT_WORKS.map((item, idx) => {
              const Icon = item.icon;
              return (
                <React.Fragment key={item.step}>
                  <div className="group flex items-start gap-3.5 rounded-lg p-2 transition-colors duration-200 hover:bg-[#14120E]/60 md:col-span-3">
                    <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-[#CFA758]/25 bg-[#121418]/60 transition-all duration-200 group-hover:border-[#CFA758]/60 group-hover:bg-[#CFA758]/10">
                      <Icon className="h-4 w-4 text-[#CFA758]" strokeWidth={1.5} />
                    </div>
                    <div className="space-y-1">
                      <div className="text-sm font-medium text-[#F4F1EA]">{item.title}</div>
                      <p className="text-xs leading-relaxed text-[#9E9990]">{item.desc}</p>
                    </div>
                  </div>
                  {idx < HOW_IT_WORKS.length - 1 && (
                    <div className="hidden items-center pt-5 md:col-span-1 md:flex">
                      <div className="h-px w-full bg-[#CFA758]/25" />
                      <ArrowRight className="ml-1 h-3 w-3 shrink-0 text-[#CFA758]/50" />
                    </div>
                  )}
                </React.Fragment>
              );
            })}
          </div>
        </section>
      </RevealSection>
    </div>
  );
};
