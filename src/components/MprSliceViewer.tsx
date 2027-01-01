import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Maximize2, Minimize2 } from 'lucide-react';
import type {
  ColormapId,
  CursorTool,
  Measurement,
  MedicalVolume,
  Plane,
  Point2D,
  SegmentationLabel,
} from '../types/medical';
import { COLORMAPS, hexToRgb } from '../utils/colormaps';

interface MprSliceViewerProps {
  plane: Plane;
  volume: MedicalVolume;
  mask: Uint8Array;
  maskVersion: number;
  labels: SegmentationLabel[];
  maskOpacity: number;
  activeLabelId: number;
  crosshair: [number, number, number];
  onCrosshairChange: (next: [number, number, number]) => void;
  windowWidth: number;
  windowLevel: number;
  onWindowChange: (ww: number, wl: number) => void;
  colormap: ColormapId;
  activeTool: CursorTool;
  brushRadius: number;
  onBrushStroke: (plane: Plane, sliceIndex: number, u: number, v: number, isStart: boolean) => void;
  onBrushEnd: () => void;
  onRegionGrowSeed: (voxel: [number, number, number]) => void;
  measurements: Measurement[];
  onAddMeasurement: (m: Measurement) => void;
  isMaximized: boolean;
  onToggleMaximize: () => void;
}

const PLANE_META: Record<
  Plane,
  {
    title: string;
    accent: string;
    border: string;
    top: string;
    bottom: string;
    left: string;
    right: string;
  }
> = {
  axial: {
    title: 'Axial',
    accent: 'text-cyan-400',
    border: 'border-cyan-500/40',
    top: 'A',
    bottom: 'P',
    left: 'R',
    right: 'L',
  },
  sagittal: {
    title: 'Sagital',
    accent: 'text-emerald-400',
    border: 'border-emerald-500/40',
    top: 'S',
    bottom: 'I',
    left: 'A',
    right: 'P',
  },
  coronal: {
    title: 'Coronal',
    accent: 'text-amber-400',
    border: 'border-amber-500/40',
    top: 'S',
    bottom: 'I',
    left: 'R',
    right: 'L',
  },
};

function getSliceDims(
  volume: MedicalVolume,
  plane: Plane
): { width: number; height: number; depth: number; su: number; sv: number } {
  const [nx, ny, nz] = volume.dimensions;
  const [sx, sy, sz] = volume.spacing;
  if (plane === 'axial') {
    return { width: nx, height: ny, depth: nz, su: sx, sv: sy };
  }
  if (plane === 'sagittal') {
    return { width: ny, height: nz, depth: nx, su: sy, sv: sz };
  }
  return { width: nx, height: nz, depth: ny, su: sx, sv: sz };
}

function uvToVoxel(
  dims: [number, number, number],
  plane: Plane,
  sliceIndex: number,
  u: number,
  v: number
): [number, number, number] {
  const [nx, ny, nz] = dims;
  const iu = Math.max(0, Math.min(plane === 'sagittal' ? ny - 1 : nx - 1, Math.round(u)));
  const iv = Math.max(0, Math.min(plane === 'axial' ? ny - 1 : nz - 1, Math.round(v)));
  if (plane === 'axial') {
    return [iu, iv, sliceIndex];
  }
  if (plane === 'sagittal') {
    return [sliceIndex, iu, nz - 1 - iv];
  }
  return [iu, sliceIndex, nz - 1 - iv];
}

function formatDistance(p1: Point2D, p2: Point2D, su: number, sv: number): string {
  const dx = (p2.u - p1.u) * su;
  const dy = (p2.v - p1.v) * sv;
  return `${Math.hypot(dx, dy).toFixed(1)} mm`;
}

function formatAngle(a: Point2D, b: Point2D, c: Point2D, su: number, sv: number): string {
  const v1x = (a.u - b.u) * su;
  const v1y = (a.v - b.v) * sv;
  const v2x = (c.u - b.u) * su;
  const v2y = (c.v - b.v) * sv;
  const mag1 = Math.hypot(v1x, v1y);
  const mag2 = Math.hypot(v2x, v2y);
  if (mag1 < 1e-4 || mag2 < 1e-4) return '0.0°';
  const cosA = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (mag1 * mag2)));
  return `${((Math.acos(cosA) * 180) / Math.PI).toFixed(1)}°`;
}

export const MprSliceViewer: React.FC<MprSliceViewerProps> = ({
  plane,
  volume,
  mask,
  maskVersion,
  labels,
  maskOpacity,
  activeLabelId,
  crosshair,
  onCrosshairChange,
  windowWidth,
  windowLevel,
  onWindowChange,
  colormap,
  activeTool,
  brushRadius,
  onBrushStroke,
  onBrushEnd,
  onRegionGrowSeed,
  measurements,
  onAddMeasurement,
  isMaximized,
  onToggleMaximize,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);

  const [canvasSize, setCanvasSize] = useState<[number, number]>([400, 300]);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<[number, number]>([0, 0]);
  const [hoverInfo, setHoverInfo] = useState<{
    u: number;
    v: number;
    x: number;
    y: number;
    z: number;
    val: number;
    labelName?: string;
  } | null>(null);
  const [draftPoints, setDraftPoints] = useState<Point2D[]>([]);

  const dragRef = useRef<{
    mode: 'none' | 'crosshair' | 'window' | 'pan' | 'brush';
    startX: number;
    startY: number;
    startPan: [number, number];
    startWW: number;
    startWL: number;
  }>({
    mode: 'none',
    startX: 0,
    startY: 0,
    startPan: [0, 0],
    startWW: windowWidth,
    startWL: windowLevel,
  });

  const meta = PLANE_META[plane];
  const { width: sliceW, height: sliceH, depth: sliceDepth, su, sv } = useMemo(
    () => getSliceDims(volume, plane),
    [volume, plane]
  );

  const sliceIndex =
    plane === 'axial' ? crosshair[2] : plane === 'sagittal' ? crosshair[0] : crosshair[1];

  // Reset pan/zoom/draft when switching volume
  useEffect(() => {
    setZoom(1);
    setPan([0, 0]);
    setDraftPoints([]);
  }, [volume.id]);

  // Clear measurement draft on tool switch
  useEffect(() => {
    setDraftPoints([]);
  }, [activeTool]);

  // Resize observer
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(100, Math.floor(entry.contentRect.width));
        const h = Math.max(100, Math.floor(entry.contentRect.height));
        setCanvasSize([w, h]);
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Compute physical aspect ratio draw rectangle
  const drawRect = useMemo(() => {
    const [cw, ch] = canvasSize;
    const physW = sliceW * su;
    const physH = sliceH * sv;
    const scale = Math.min((cw * 0.94) / physW, (ch * 0.94) / physH) * zoom;
    const dw = physW * scale;
    const dh = physH * scale;
    const dx = (cw - dw) * 0.5 + pan[0];
    const dy = (ch - dh) * 0.5 + pan[1];
    return { dx, dy, dw, dh };
  }, [canvasSize, sliceW, sliceH, su, sv, zoom, pan]);

  // Label RGB lookup map
  const labelLut = useMemo(() => {
    const map = new Map<number, [number, number, number]>();
    for (const l of labels) {
      if (l.visible) {
        map.set(l.id, hexToRgb(l.color));
      }
    }
    return map;
  }, [labels]);

  // Render slice + mask + crosshairs + measurements
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const [cw, ch] = canvasSize;
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#04060A';
    ctx.fillRect(0, 0, cw, ch);

    // Prepare offscreen slice ImageData
    if (!offscreenRef.current) {
      offscreenRef.current = document.createElement('canvas');
    }
    const off = offscreenRef.current;
    if (off.width !== sliceW || off.height !== sliceH) {
      off.width = sliceW;
      off.height = sliceH;
    }
    const offCtx = off.getContext('2d');
    if (!offCtx) return;

    const imgData = offCtx.createImageData(sliceW, sliceH);
    const rgba = imgData.data;
    const [nx, ny, nz] = volume.dimensions;
    const strideZ = nx * ny;
    const data = volume.data;
    const rgbData = volume.rgbData;
    const lut = COLORMAPS[colormap].lut;

    const halfW = Math.max(1e-3, windowWidth * 0.5);
    const low = windowLevel - halfW;
    const invW = 255 / (halfW * 2);
    const useRgb = !!rgbData && colormap === 'grayscale';

    for (let v = 0; v < sliceH; v++) {
      for (let u = 0; u < sliceW; u++) {
        let vx = 0;
        let vy = 0;
        let vz = 0;
        if (plane === 'axial') {
          vx = u;
          vy = v;
          vz = sliceIndex;
        } else if (plane === 'sagittal') {
          vx = sliceIndex;
          vy = u;
          vz = nz - 1 - v;
        } else {
          vx = u;
          vy = sliceIndex;
          vz = nz - 1 - v;
        }

        const vIdx = vz * strideZ + vy * nx + vx;
        const pIdx = (v * sliceW + u) * 4;

        let r = 0;
        let g = 0;
        let b = 0;
        if (useRgb && rgbData) {
          // Apply gentle W/L brightness/contrast scaling to RGB
          const factor = 255 / Math.max(1, windowWidth);
          const bias = 127.5 - windowLevel * factor;
          r = Math.max(0, Math.min(255, rgbData[vIdx * 4] * factor + bias));
          g = Math.max(0, Math.min(255, rgbData[vIdx * 4 + 1] * factor + bias));
          b = Math.max(0, Math.min(255, rgbData[vIdx * 4 + 2] * factor + bias));
        } else {
          const val = data[vIdx];
          const lutIdx = Math.max(0, Math.min(255, Math.round((val - low) * invW))) * 4;
          r = lut[lutIdx];
          g = lut[lutIdx + 1];
          b = lut[lutIdx + 2];
        }

        // Overlay segmentation mask
        const mId = mask[vIdx];
        if (mId !== 0 && maskOpacity > 0) {
          const mRgb = labelLut.get(mId);
          if (mRgb) {
            const a = maskOpacity;
            r = r * (1 - a) + mRgb[0] * a;
            g = g * (1 - a) + mRgb[1] * a;
            b = b * (1 - a) + mRgb[2] * a;
          }
        }

        rgba[pIdx] = r;
        rgba[pIdx + 1] = g;
        rgba[pIdx + 2] = b;
        rgba[pIdx + 3] = 255;
      }
    }

    offCtx.putImageData(imgData, 0, 0);

    // Draw image with crisp bilinear smoothing
    ctx.imageSmoothingEnabled = sliceW < drawRect.dw;
    ctx.drawImage(off, drawRect.dx, drawRect.dy, drawRect.dw, drawRect.dh);

    // Subtle hairline frame around image bounds
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.lineWidth = 1;
    ctx.strokeRect(drawRect.dx, drawRect.dy, drawRect.dw, drawRect.dh);

    // Synchronized Crosshairs
    const [cx, cy, cz] = crosshair;
    let cu = 0;
    let cv = 0;
    let hColor = '#10B981';
    let vColor = '#F59E0B';
    if (plane === 'axial') {
      cu = cx;
      cv = cy;
      vColor = 'rgba(16, 185, 129, 0.72)'; // sagittal plane (green)
      hColor = 'rgba(245, 158, 11, 0.72)'; // coronal plane (amber)
    } else if (plane === 'sagittal') {
      cu = cy;
      cv = nz - 1 - cz;
      vColor = 'rgba(245, 158, 11, 0.72)'; // coronal plane
      hColor = 'rgba(6, 182, 212, 0.72)'; // axial plane (cyan)
    } else {
      cu = cx;
      cv = nz - 1 - cz;
      vColor = 'rgba(16, 185, 129, 0.72)'; // sagittal plane
      hColor = 'rgba(6, 182, 212, 0.72)'; // axial plane
    }

    const px = drawRect.dx + ((cu + 0.5) / sliceW) * drawRect.dw;
    const py = drawRect.dy + ((cv + 0.5) / sliceH) * drawRect.dh;

    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1;
    ctx.strokeStyle = hColor;
    ctx.beginPath();
    ctx.moveTo(drawRect.dx, py);
    ctx.lineTo(drawRect.dx + drawRect.dw, py);
    ctx.stroke();

    ctx.strokeStyle = vColor;
    ctx.beginPath();
    ctx.moveTo(px, drawRect.dy);
    ctx.lineTo(px, drawRect.dy + drawRect.dh);
    ctx.stroke();
    ctx.restore();

    // Helper: slice uv -> canvas xy
    const toScreen = (pt: Point2D): [number, number] => [
      drawRect.dx + ((pt.u + 0.5) / sliceW) * drawRect.dw,
      drawRect.dy + ((pt.v + 0.5) / sliceH) * drawRect.dh,
    ];

    // Draw saved measurements on this slice
    const sliceMeasures = measurements.filter(
      (m) => m.plane === plane && m.sliceIndex === sliceIndex
    );
    ctx.font = '500 11px "IBM Plex Mono", monospace';
    for (const m of sliceMeasures) {
      if (m.points.length < 2) continue;
      ctx.strokeStyle = '#22D3EE';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      const [x0, y0] = toScreen(m.points[0]);
      ctx.moveTo(x0, y0);
      for (let i = 1; i < m.points.length; i++) {
        const [xi, yi] = toScreen(m.points[i]);
        ctx.lineTo(xi, yi);
      }
      ctx.stroke();

      for (const p of m.points) {
        const [xp, yp] = toScreen(p);
        ctx.fillStyle = '#06B6D4';
        ctx.beginPath();
        ctx.arc(xp, yp, 3, 0, Math.PI * 2);
        ctx.fill();
      }

      const anchor = m.points[Math.floor(m.points.length / 2)];
      const [ax, ay] = toScreen(anchor);
      const tw = ctx.measureText(m.valueLabel).width;
      ctx.fillStyle = 'rgba(6, 9, 15, 0.85)';
      ctx.fillRect(ax + 6, ay - 16, tw + 8, 16);
      ctx.fillStyle = '#67E8F9';
      ctx.fillText(m.valueLabel, ax + 10, ay - 4);
    }

    // Draw draft measurement points
    if (draftPoints.length > 0) {
      ctx.strokeStyle = '#FCD34D';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      const [x0, y0] = toScreen(draftPoints[0]);
      ctx.moveTo(x0, y0);
      for (let i = 1; i < draftPoints.length; i++) {
        const [xi, yi] = toScreen(draftPoints[i]);
        ctx.lineTo(xi, yi);
      }
      if (hoverInfo) {
        const [hx, hy] = toScreen({ u: hoverInfo.u, v: hoverInfo.v });
        ctx.lineTo(hx, hy);
      }
      ctx.stroke();
      for (const p of draftPoints) {
        const [xp, yp] = toScreen(p);
        ctx.fillStyle = '#FBBF24';
        ctx.beginPath();
        ctx.arc(xp, yp, 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Draw brush preview ring
    if ((activeTool === 'brush' || activeTool === 'eraser') && hoverInfo) {
      const [hx, hy] = toScreen({ u: hoverInfo.u, v: hoverInfo.v });
      const radiusPx = (brushRadius / sliceW) * drawRect.dw;
      const activeLabel = labels.find((l) => l.id === activeLabelId);
      ctx.strokeStyle =
        activeTool === 'eraser' ? '#F87171' : activeLabel?.color ?? '#22D3EE';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(hx, hy, Math.max(3, radiusPx), 0, Math.PI * 2);
      ctx.stroke();
    }
  }, [
    volume,
    mask,
    maskVersion,
    labelLut,
    maskOpacity,
    crosshair,
    windowWidth,
    windowLevel,
    colormap,
    plane,
    sliceIndex,
    sliceW,
    sliceH,
    canvasSize,
    drawRect,
    measurements,
    draftPoints,
    hoverInfo,
    activeTool,
    brushRadius,
    activeLabelId,
    labels,
  ]);

  const pointerToUv = (e: React.PointerEvent<HTMLCanvasElement>): { u: number; v: number } => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const u = ((x - drawRect.dx) / drawRect.dw) * sliceW;
    const v = ((y - drawRect.dy) / drawRect.dh) * sliceH;
    return {
      u: Math.max(0, Math.min(sliceW - 1, u)),
      v: Math.max(0, Math.min(sliceH - 1, v)),
    };
  };

  const updateCrosshairFromUv = (u: number, v: number) => {
    const voxel = uvToVoxel(volume.dimensions, plane, sliceIndex, u, v);
    onCrosshairChange(voxel);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    const { u, v } = pointerToUv(e);

    if (e.button === 2 || activeTool === 'window') {
      dragRef.current = {
        mode: 'window',
        startX: e.clientX,
        startY: e.clientY,
        startPan: pan,
        startWW: windowWidth,
        startWL: windowLevel,
      };
      return;
    }

    if (e.button === 1 || (e.button === 0 && e.shiftKey)) {
      dragRef.current = {
        mode: 'pan',
        startX: e.clientX,
        startY: e.clientY,
        startPan: pan,
        startWW: windowWidth,
        startWL: windowLevel,
      };
      return;
    }

    if (activeTool === 'brush' || activeTool === 'eraser') {
      dragRef.current = { ...dragRef.current, mode: 'brush' };
      onBrushStroke(plane, sliceIndex, u, v, true);
      return;
    }

    if (activeTool === 'regionGrow') {
      const voxel = uvToVoxel(volume.dimensions, plane, sliceIndex, u, v);
      onRegionGrowSeed(voxel);
      return;
    }

    if (activeTool === 'ruler') {
      const pt: Point2D = { u, v };
      if (draftPoints.length === 0) {
        setDraftPoints([pt]);
      } else {
        const p0 = draftPoints[0];
        onAddMeasurement({
          id: `m-${Date.now()}`,
          type: 'ruler',
          plane,
          sliceIndex,
          points: [p0, pt],
          valueLabel: formatDistance(p0, pt, su, sv),
        });
        setDraftPoints([]);
      }
      return;
    }

    if (activeTool === 'angle') {
      const pt: Point2D = { u, v };
      if (draftPoints.length < 2) {
        setDraftPoints([...draftPoints, pt]);
      } else {
        const [a, b] = draftPoints;
        onAddMeasurement({
          id: `m-${Date.now()}`,
          type: 'angle',
          plane,
          sliceIndex,
          points: [a, b, pt],
          valueLabel: formatAngle(a, b, pt, su, sv),
        });
        setDraftPoints([]);
      }
      return;
    }

    // Default: navigate crosshair
    dragRef.current = { ...dragRef.current, mode: 'crosshair' };
    updateCrosshairFromUv(u, v);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const { u, v } = pointerToUv(e);
    const [vx, vy, vz] = uvToVoxel(volume.dimensions, plane, sliceIndex, u, v);
    const [nx, ny] = volume.dimensions;
    const vIdx = vz * nx * ny + vy * nx + vx;
    const val = volume.data[vIdx] ?? 0;
    const mId = mask[vIdx];
    const lbl = mId ? labels.find((l) => l.id === mId) : undefined;
    setHoverInfo({ u, v, x: vx, y: vy, z: vz, val, labelName: lbl?.name });

    const mode = dragRef.current.mode;
    if (mode === 'crosshair') {
      updateCrosshairFromUv(u, v);
    } else if (mode === 'brush') {
      onBrushStroke(plane, sliceIndex, u, v, false);
    } else if (mode === 'window') {
      const dx = e.clientX - dragRef.current.startX;
      const dy = e.clientY - dragRef.current.startY;
      const range = Math.max(10, volume.max - volume.min);
      const scale = range / 300;
      const nextWW = Math.max(1, dragRef.current.startWW + dx * scale);
      const nextWL = dragRef.current.startWL - dy * scale;
      onWindowChange(nextWW, nextWL);
    } else if (mode === 'pan') {
      const dx = e.clientX - dragRef.current.startX;
      const dy = e.clientY - dragRef.current.startY;
      setPan([dragRef.current.startPan[0] + dx, dragRef.current.startPan[1] + dy]);
    }
  };

  const handlePointerUp = () => {
    if (dragRef.current.mode === 'brush') {
      onBrushEnd();
    }
    dragRef.current.mode = 'none';
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    if (e.ctrlKey || e.metaKey) {
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      setZoom((z) => Math.max(0.5, Math.min(8, z * factor)));
      return;
    }
    const step = e.deltaY > 0 ? 1 : -1;
    const nextIdx = Math.max(0, Math.min(sliceDepth - 1, sliceIndex + step));
    const next: [number, number, number] = [...crosshair];
    if (plane === 'axial') next[2] = nextIdx;
    else if (plane === 'sagittal') next[0] = nextIdx;
    else next[1] = nextIdx;
    onCrosshairChange(next);
  };

  const handleSliceSlider = (e: React.ChangeEvent<HTMLInputElement>) => {
    const val = parseInt(e.target.value, 10);
    const next: [number, number, number] = [...crosshair];
    if (plane === 'axial') next[2] = val;
    else if (plane === 'sagittal') next[0] = val;
    else next[1] = val;
    onCrosshairChange(next);
  };

  const cursorClass =
    activeTool === 'brush' || activeTool === 'eraser'
      ? 'cursor-none'
      : activeTool === 'window'
      ? 'cursor-ew-resize'
      : 'cursor-crosshair';

  return (
    <div
      className={`relative flex flex-col bg-[#04060A] border ${meta.border} overflow-hidden select-none min-h-0 min-w-0`}
      onContextMenu={(e) => e.preventDefault()}
    >
      {/* Top slice strip */}
      <div className="flex items-center justify-between gap-2 px-2.5 py-1 bg-[#0B1018] border-b border-slate-800/80 shrink-0">
        <div className="flex items-center gap-2 text-xs min-w-0">
          <span className={`font-semibold tracking-tight ${meta.accent}`}>{meta.title}</span>
          <span className="text-slate-600" aria-hidden="true">·</span>
          <span className="font-mono tabular-nums text-slate-300 whitespace-nowrap">
            {sliceIndex + 1} / {sliceDepth}
          </span>
        </div>

        <div className="flex items-center gap-2 flex-1 max-w-[140px]">
          <input
            type="range"
            min={0}
            max={Math.max(0, sliceDepth - 1)}
            value={sliceIndex}
            onChange={handleSliceSlider}
            className="w-full"
            aria-label={`Corte ${meta.title}`}
          />
        </div>

        <button
          type="button"
          onClick={onToggleMaximize}
          className="p-1 text-slate-400 hover:text-slate-100 rounded transition-colors shrink-0"
          title={isMaximized ? 'Restaurar vista cuádruple' : 'Maximizar vista'}
        >
          {isMaximized ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
        </button>
      </div>

      {/* Canvas stage */}
      <div ref={containerRef} className="relative flex-1 min-h-0 w-full">
        <canvas
          ref={canvasRef}
          className={`block w-full h-full touch-none ${cursorClass}`}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={() => {
            setHoverInfo(null);
            if (dragRef.current.mode === 'brush') onBrushEnd();
            dragRef.current.mode = 'none';
          }}
          onWheel={handleWheel}
          onDoubleClick={() => {
            setZoom(1);
            setPan([0, 0]);
          }}
        />

        {/* Orientation markers */}
        <span className="pointer-events-none absolute top-1.5 left-1/2 -translate-x-1/2 text-[10px] font-mono font-semibold text-slate-400/80">
          {meta.top}
        </span>
        <span className="pointer-events-none absolute bottom-1.5 left-1/2 -translate-x-1/2 text-[10px] font-mono font-semibold text-slate-400/80">
          {meta.bottom}
        </span>
        <span className="pointer-events-none absolute left-2 top-1/2 -translate-y-1/2 text-[10px] font-mono font-semibold text-slate-400/80">
          {meta.left}
        </span>
        <span className="pointer-events-none absolute right-2 top-1/2 -translate-y-1/2 text-[10px] font-mono font-semibold text-slate-400/80">
          {meta.right}
        </span>

        {/* Bottom-left live W/L & zoom */}
        <div className="pointer-events-none absolute bottom-1.5 left-2 text-[10px] font-mono tabular-nums text-slate-400/90 bg-[#06090F]/75 px-1.5 py-0.5">
          W:{Math.round(windowWidth)} L:{Math.round(windowLevel)}
          {zoom !== 1 ? ` · ${(zoom * 100).toFixed(0)}%` : ''}
        </div>

        {/* Bottom-right live voxel probe */}
        {hoverInfo && (
          <div className="pointer-events-none absolute bottom-1.5 right-2 text-[10px] font-mono tabular-nums text-cyan-300/95 bg-[#06090F]/80 px-1.5 py-0.5 text-right">
            ({hoverInfo.x},{hoverInfo.y},{hoverInfo.z}) · {hoverInfo.val.toFixed(1)} {volume.unitLabel}
            {hoverInfo.labelName ? ` · ${hoverInfo.labelName}` : ''}
          </div>
        )}
      </div>
    </div>
  );
};
