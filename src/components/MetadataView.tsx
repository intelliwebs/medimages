import React, { useMemo, useState } from 'react';
import { Search } from 'lucide-react';
import type { MedicalVolume } from '../types/medical';

interface MetadataViewProps {
  volume: MedicalVolume;
}

export const MetadataView: React.FC<MetadataViewProps> = ({ volume }) => {
  const [query, setQuery] = useState('');

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return volume.metadata;
    return volume.metadata.filter(
      (m) =>
        m.group.toLowerCase().includes(q) ||
        m.key.toLowerCase().includes(q) ||
        m.value.toLowerCase().includes(q)
    );
  }, [volume.metadata, query]);

  return (
    <div className="h-full w-full flex flex-col bg-[#06090F] p-5 overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-800 shrink-0">
        <div>
          <h2 className="text-base font-semibold text-slate-100">{volume.name}</h2>
          <p className="text-xs text-slate-400 mt-0.5">
            {volume.format}
            <span className="mx-1.5 text-slate-600" aria-hidden="true">·</span>
            {volume.modality}
            <span className="mx-1.5 text-slate-600" aria-hidden="true">·</span>
            {volume.dimensions.join(' × ')} vóxeles
            <span className="mx-1.5 text-slate-600" aria-hidden="true">·</span>
            {volume.spacing.map((s) => s.toFixed(2)).join(' × ')} mm
          </p>
        </div>

        <div className="relative w-72 max-w-full">
          <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filtrar etiquetas o valores..."
            className="w-full pl-8 pr-3 py-1.5 text-xs bg-[#0D131D] border border-slate-800 rounded text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-cyan-500"
          />
        </div>
      </div>

      <div className="flex-1 overflow-y-auto mt-3 border border-slate-800 bg-[#0A0F17]">
        <table className="w-full text-left border-collapse text-xs">
          <thead className="sticky top-0 bg-[#0D131D] border-b border-slate-800 text-slate-400">
            <tr>
              <th className="py-2.5 px-3 font-medium w-36">Grupo</th>
              <th className="py-2.5 px-3 font-medium w-72">Etiqueta / Campo</th>
              <th className="py-2.5 px-3 font-medium">Valor</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {filtered.map((entry, idx) => (
              <tr key={`${entry.group}-${entry.key}-${idx}`} className="hover:bg-slate-800/30">
                <td className="py-2 px-3 text-slate-400 whitespace-nowrap">{entry.group}</td>
                <td className="py-2 px-3 font-mono text-cyan-300/90 whitespace-nowrap">{entry.key}</td>
                <td className="py-2 px-3 font-mono tabular-nums text-slate-200 break-all">{entry.value}</td>
              </tr>
            ))}
            {filtered.length === 0 && (
              <tr>
                <td colSpan={3} className="py-8 px-3 text-center text-slate-500">
                  No se encontraron metadatos para “{query}”.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
};
