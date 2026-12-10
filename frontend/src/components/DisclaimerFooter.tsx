import React from 'react';
import { ShieldAlert } from 'lucide-react';

export const DisclaimerFooter: React.FC = () => {
  return (
    <footer className="mt-16 border-t border-[#242830] bg-[#0A0B0D]">
      <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        <div className="flex flex-col gap-4 rounded-xl border border-[#242830] bg-[#121418] p-5 sm:flex-row sm:items-start sm:justify-between">
          <div className="flex items-start gap-3">
            <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-[#D4AF37]" />
            <div className="space-y-1 text-xs leading-relaxed text-[#A3A8B3]">
              <p className="font-medium uppercase tracking-[0.12em] text-[#E5C97B]">
                Preclinical Research & Educational Disclaimer
              </p>
              <p>
                OncoPredict is a preclinical cancer cell-line drug-response research platform trained on
                GDSC2 and Cell Model Passports data. Predicted LN_IC50 values are computational
                research estimates only and must not be used for clinical diagnosis, patient
                stratification, or treatment recommendations.
              </p>
            </div>
          </div>
          <div className="shrink-0 text-xs text-[#6E7480] sm:text-right">
            <div>Biologically-Informed Neural Network</div>
            <div className="font-mono text-[#A3A8B3]">GDSC2 · KEGG · Morgan FP</div>
          </div>
        </div>
      </div>
    </footer>
  );
};
