import React, { useMemo } from 'react';
import type { MedicalVolume } from '../types/medical';

interface HistogramBarProps {
  volume: MedicalVolume;
  windowWidth: number;
  windowLevel: number;
  threshMin: number;
  threshMax: number;
  showThreshold: boolean;
  crosshair: [number, number, number];
}

export const HistogramBar: React.FC<HistogramBarProps> = ({
  volume,
  windowWidth,
  windowLevel,
  threshMin,
  threshMax,
  showThreshold,
  crosshair,
}) => {
  const bins = 96;

  const { counts, maxCount } = useMemo(() => {
    const arr = new Uint32Array(bins);
    const data = volume.data;
    const span = Math.max(1e-3, volume.max - volume.min);
    const step = Math.max(1, Math.floor(data.length / 80000));
    for (let i = 0; i < data.length; i += step) {
      const idx = Math.max(
        0,
        Math.min(bins - 1, Math.floor(((data[i] - volume.min) / span) * (bins - 1)))
      );
      arr[idx]++;
    }
    let mx = 1;
    // Use log scale for medical air-dominant CT/MR histograms so tissue peaks remain crisp
    for (let i = 0; i < bins; i++) {
      const lv = Math.log1p(arr[i]);
      if (lv > mx) mx = lv;
    }
    return { counts: arr, maxCount: mx };
  }, [volume]);

  const span = Math.max(1e-3, volume.max - volume.min);
  const toX = (val: number) => Math.max(0, Math.min(100, ((val - volume.min) / span) * 100));

  const wlLow = toX(windowLevel - windowWidth * 0.5);
  const wlHigh = toX(windowLevel + windowWidth * 0.5);
  const tLow = toX(threshMin);
  const tHigh = toX(threshMax);

  const [nx, ny] = volume.dimensions;
  const currentVal =
    volume.data[crosshair[2] * nx * ny + crosshair[1] * nx + crosshair[0]] ?? 0;

  return (
    <div className="h-[68px] shrink-0 bg-[#0A0F17] border-t border-slate-800 px-4 py-1.5 flex items-center gap-5">
      {/* Crosshair readout */}
      <div className="shrink-0 w-52 flex flex-col justify-center gap-0.5 text-xs">
        <div className="flex items-center justify-between text-slate-400">
          <span>Cursor vóxel</span>
          <span className="font-mono tabular-nums text-slate-200">
            [{crosshair[0]}, {crosshair[1]}, {crosshair[2]}]
          </span>
        </div>
        <div className="flex items-center justify-between text-slate-400">
          <span>Intensidad</span>
          <span className="font-mono tabular-nums text-cyan-400 font-medium">
            {currentVal.toFixed(1)} {volume.unitLabel}
          </span>
        </div>
        <div className="flex items-center justify-between text-slate-400">
          <span>Rango</span>
          <span className="font-mono tabular-nums text-slate-300">
            {volume.min.toFixed(0)} … {volume.max.toFixed(0)}
          </span>
        </div>
      </div>

      {/* SVG Histogram */}
      <div className="flex-1 h-full min-w-0 flex flex-col justify-center">
        <div className="relative w-full h-[46px] bg-[#06090F] border border-slate-800/80 overflow-hidden">
          <svg
            viewBox="0 0 100 40"
            preserveAspectRatio="none"
            className="w-full h-full block"
          >
            {/* Active Threshold band */}
            {showThreshold && tHigh > tLow && (
              <rect
                x={tLow}
                y={0}
                width={tHigh - tLow}
                height={40}
                fill="rgba(244, 63, 94, 0.22)"
              />
            )}

            {/* Histogram bars */}
            {Array.from(counts).map((c, i) => {
              const h = (Math.log1p(c) / maxCount) * 36;
              return (
                <rect
                  key={i}
                  x={(i / bins) * 100}
                  y={40 - h}
                  width={100 / bins - 0.15}
                  height={h}
                  fill="#334155"
                />
              );
            })}

            {/* Window/Level ramp line */}
            <polyline
              points={`0,39 ${wlLow},39 ${wlHigh},1 100,1`}
              fill="none"
              stroke="#06B6D4"
              strokeWidth={0.7}
              vectorEffect="non-scaling-stroke"
            />
          </svg>
          <span className="pointer-events-none absolute top-0.5 left-1.5 text-[10px] font-mono text-slate-500">
            Histograma de intensidad · Rampa W/L
          </span>
        </div>
      </div>
    </div>
  );
};
