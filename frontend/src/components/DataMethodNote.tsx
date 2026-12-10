import React, { useState } from 'react';
import { ChevronDown, ChevronUp, Info } from 'lucide-react';

interface DataMethodNoteProps {
  category:
    | 'Measured Data'
    | 'Model-Derived Output'
    | 'Illustrative Diagram'
    | 'Audited Benchmark'
    | 'Generated from canonical SMILES';
  source: string;
  method: string;
  version?: string;
}

export const DataMethodNote: React.FC<DataMethodNoteProps> = ({
  category,
  source,
  method,
  version,
}) => {
  const [open, setOpen] = useState(false);

  return (
    <div className="mt-3 rounded-lg border border-[#242830] bg-[#0A0B0D]/80 text-xs">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between px-3 py-2 text-left text-[#A3A8B3] transition-colors hover:text-[#E5C97B] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4AF37]/60"
      >
        <span className="inline-flex items-center gap-1.5">
          <Info className="h-3.5 w-3.5 text-[#D4AF37]" />
          <span className="font-medium">Data &amp; Method</span>
          <span className="text-[#6E7480]">· {category}</span>
        </span>
        {open ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
      </button>

      {open && (
        <div className="space-y-1.5 border-t border-[#242830] px-3 py-2.5 text-[11px] leading-relaxed text-[#A3A8B3]">
          <div>
            <span className="font-medium text-[#F4F1EA]">Source: </span>
            <span className="font-mono text-[#E5C97B]">{source}</span>
          </div>
          <div>
            <span className="font-medium text-[#F4F1EA]">Calculation: </span>
            {method}
          </div>
          {version && (
            <div>
              <span className="font-medium text-[#F4F1EA]">Version / Seeds: </span>
              <span className="font-mono">{version}</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
