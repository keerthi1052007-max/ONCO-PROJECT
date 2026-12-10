import React, { useState } from 'react';
import { Dna, Info, Menu, X } from 'lucide-react';
import type { PageId } from '../types/oncopredict';

interface NavbarProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  apiOnline?: boolean | null;
}

const NAV_ITEMS: { id: PageId; label: string }[] = [
  { id: 'overview', label: 'Overview' },
  { id: 'predict', label: 'Predict' },
  { id: 'explorer', label: 'Drug Explorer' },
  { id: 'methodology', label: 'Methodology' },
  { id: 'performance', label: 'Performance' },
  { id: 'sources', label: 'Sources & Data' },
];

export const Navbar: React.FC<NavbarProps> = ({ activePage, onNavigate }) => {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [aboutOpen, setAboutOpen] = useState(false);

  const handleNav = (id: PageId) => {
    onNavigate(id);
    setMobileOpen(false);
  };

  return (
    <>
      <header className="sticky top-0 z-50 border-b border-[#CFA758]/15 bg-[#0E0C09]/90 backdrop-blur-sm">
        <div className="mx-auto flex h-20 max-w-[1380px] items-center justify-between px-6 lg:px-10">
          <button
            type="button"
            onClick={() => handleNav('overview')}
            className="flex items-center gap-3 text-left focus:outline-none"
          >
            <Dna className="h-6 w-6 text-[#CFA758]" strokeWidth={1.6} />
            <div className="flex items-baseline gap-3">
              <span className="text-lg font-medium tracking-tight text-[#F4F1EA]">
                OncoPredict
              </span>
              <span className="hidden text-xs text-[#7E7A72] sm:inline">
                AI for Cancer Drug Response
              </span>
            </div>
          </button>

          {/* Desktop Nav */}
          <nav aria-label="Primary" className="hidden items-center gap-7 md:flex">
            {NAV_ITEMS.map((item) => {
              const active = activePage === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNav(item.id)}
                  className={`relative py-2 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:text-[#E5C97B] ${
                    active ? 'text-[#F4F1EA]' : 'text-[#A39E95] hover:text-[#F4F1EA]'
                  }`}
                >
                  {item.label}
                  {active && (
                    <span className="absolute right-0 -bottom-0.5 left-0 h-[1.5px] rounded-full bg-[#CFA758]" />
                  )}
                </button>
              );
            })}

            <button
              type="button"
              onClick={() => setAboutOpen(true)}
              className="inline-flex items-center gap-1.5 py-2 text-sm font-medium text-[#A39E95] transition-colors hover:text-[#F4F1EA] focus-visible:outline-none focus-visible:text-[#E5C97B]"
            >
              <Info className="h-4 w-4" />
              <span>About</span>
            </button>
          </nav>

          {/* Mobile Toggle */}
          <button
            type="button"
            aria-label="Toggle menu"
            onClick={() => setMobileOpen((p) => !p)}
            className="rounded-md border border-[#242830] bg-[#121418] p-2 text-[#A3A8B3] hover:text-[#F4F1EA] md:hidden"
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>

        {/* Mobile Nav */}
        {mobileOpen && (
          <div className="border-t border-[#242830] bg-[#121418] px-4 py-3 md:hidden">
            <div className="flex flex-col gap-1">
              {NAV_ITEMS.map((item) => {
                const active = activePage === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleNav(item.id)}
                    className={`rounded-md px-3 py-2.5 text-left text-sm font-medium ${
                      active
                        ? 'bg-[#CFA758]/15 text-[#E5C97B]'
                        : 'text-[#A3A8B3] hover:bg-[#171A20] hover:text-[#F4F1EA]'
                    }`}
                  >
                    {item.label}
                  </button>
                );
              })}
              <button
                type="button"
                onClick={() => {
                  setMobileOpen(false);
                  setAboutOpen(true);
                }}
                className="rounded-md px-3 py-2.5 text-left text-sm font-medium text-[#A3A8B3] hover:bg-[#171A20] hover:text-[#F4F1EA]"
              >
                About
              </button>
            </div>
          </div>
        )}
      </header>

      {/* About Modal */}
      {aboutOpen && (
        <div
          role="dialog"
          aria-modal="true"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
          onClick={() => setAboutOpen(false)}
        >
          <div
            className="w-full max-w-md rounded-2xl border border-[#242830] bg-[#121418] p-6"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-3 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Dna className="h-5 w-5 text-[#CFA758]" />
                <h2 className="text-lg font-medium text-[#F4F1EA]">About OncoPredict</h2>
              </div>
              <button
                type="button"
                aria-label="Close about dialog"
                onClick={() => setAboutOpen(false)}
                className="rounded-md p-1 text-[#A3A8B3] hover:bg-[#171A20] hover:text-[#F4F1EA]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="space-y-2.5 text-xs leading-relaxed text-[#A3A8B3]">
              <p>
                OncoPredict is a preclinical research platform predicting{' '}
                <code className="font-mono text-[#E5C97B]">LN_IC50</code> drug sensitivity in cancer
                cell lines using GDSC2 pharmacological screens and Cell Model Passports multi-omics
                data.
              </p>
              <p>
                The V2 engine uses a 3-seed Cross-Attention Biologically-Informed Neural Network (
                <code className="font-mono">D_rna_mut_cnv_drug</code>) constrained by 24 KEGG
                signaling pathways.
              </p>
              <p className="rounded-lg border border-[#242830] bg-[#171A20] p-3 text-[#E5C97B]">
                Preclinical &amp; educational research only — not validated for clinical decision
                making.
              </p>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
