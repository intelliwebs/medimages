import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Box,
  Brush,
  Compass,
  Contrast,
  Download,
  Eraser,
  Eye,
  EyeOff,
  FileUp,
  FolderOpen,
  Layers,
  Pause,
  Play,
  Plus,
  Ruler,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  TriangleRight,
  Undo2,
  Wand2,
  X,
} from 'lucide-react';
import { HistogramBar } from './components/HistogramBar';
import { MetadataView } from './components/MetadataView';
import { MprSliceViewer } from './components/MprSliceViewer';
import { Volume3DViewer } from './components/Volume3DViewer';
import { parseMedicalFiles } from './parsers';
import type {
  ClippingState,
  ColormapId,
  CursorTool,
  Measurement,
  MedicalVolume,
  Plane,
  RenderMode3D,
  SegmentationLabel,
  ViewLayout,
} from './types/medical';
import { CLINICAL_WINDOW_PRESETS, COLORMAP_LIST } from './utils/colormaps';
import { getInitialDemoVolumes } from './utils/demoVolumes';
import {
  applyBrushOnSlice,
  applyRegionGrow3D,
  applyThreshold3D,
  computeLabelStats,
  exportLabelToStlBlob,
  exportMaskToNiftiBlob,
  smoothLabel3D,
  triggerBlobDownload,
} from './utils/segmentation';

type SidebarTab = 'display' | 'segment' | 'study';

interface Notice {
  type: 'info' | 'warning' | 'error';
  text: string;
}

const DEFAULT_PALETTE = ['#F43F5E', '#06B6D4', '#10B981', '#F59E0B', '#A855F7', '#3B82F6'];

export default function App() {
  const initialDemos = useMemo(() => getInitialDemoVolumes(), []);
  const [volumes, setVolumes] = useState<MedicalVolume[]>(initialDemos);
  const [activeVolumeId, setActiveVolumeId] = useState<string>(initialDemos[0].id);

  const activeVolume = useMemo(
    () => volumes.find((v) => v.id === activeVolumeId) ?? volumes[0],
    [volumes, activeVolumeId]
  );

  // Per-volume masks & labels stored in maps
  const [maskMap, setMaskMap] = useState<Record<string, Uint8Array>>(() => {
    const init: Record<string, Uint8Array> = {};
    for (const v of initialDemos) {
      const total = v.dimensions[0] * v.dimensions[1] * v.dimensions[2];
      init[v.id] = v.initialMask ? new Uint8Array(v.initialMask) : new Uint8Array(total);
    }
    return init;
  });
  const [labelsMap, setLabelsMap] = useState<Record<string, SegmentationLabel[]>>(() => {
    const init: Record<string, SegmentationLabel[]> = {};
    for (const v of initialDemos) {
      init[v.id] = v.initialLabels
        ? v.initialLabels.map((l) => ({ ...l }))
        : [{ id: 1, name: 'Región 1', color: '#F43F5E', visible: true }];
    }
    return init;
  });

  const [maskVersion, setMaskVersion] = useState(0);
  const undoStackRef = useRef<Uint8Array[]>([]);
  const [undoCount, setUndoCount] = useState(0);

  const activeMask = useMemo(() => {
    const existing = maskMap[activeVolume.id];
    if (existing) return existing;
    return new Uint8Array(
      activeVolume.dimensions[0] * activeVolume.dimensions[1] * activeVolume.dimensions[2]
    );
  }, [maskMap, activeVolume]);

  const activeLabels = useMemo(
    () =>
      labelsMap[activeVolume.id] ?? [
        { id: 1, name: 'Región 1', color: '#F43F5E', visible: true },
      ],
    [labelsMap, activeVolume.id]
  );

  const [activeLabelId, setActiveLabelId] = useState<number>(1);
  const [maskOpacity, setMaskOpacity] = useState<number>(0.48);

  // Layout & UI state
  const [layout, setLayout] = useState<ViewLayout>('quad');
  const [sidebarTab, setSidebarTab] = useState<SidebarTab>('display');
  const [activeTool, setActiveTool] = useState<CursorTool>('navigate');
  const [isDraggingOver, setIsDraggingOver] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [cinePlaying, setCinePlaying] = useState(false);

  // Crosshair & Display parameters
  const [crosshair, setCrosshair] = useState<[number, number, number]>([
    Math.floor(activeVolume.dimensions[0] / 2),
    Math.floor(activeVolume.dimensions[1] / 2),
    Math.floor(activeVolume.dimensions[2] / 2),
  ]);
  const [windowWidth, setWindowWidth] = useState(activeVolume.defaultWindowWidth);
  const [windowLevel, setWindowLevel] = useState(activeVolume.defaultWindowLevel);
  const [colormap, setColormap] = useState<ColormapId>('grayscale');

  // 3D Viewer parameters
  const [renderMode3D, setRenderMode3D] = useState<RenderMode3D>('dvr');
  const [volumeOpacity, setVolumeOpacity] = useState(0.85);
  const [isoThreshold, setIsoThreshold] = useState(
    activeVolume.min + (activeVolume.max - activeVolume.min) * 0.45
  );
  const [showSeg3D, setShowSeg3D] = useState(true);
  const [showMprPlanes3D, setShowMprPlanes3D] = useState(false);
  const [clipping, setClipping] = useState<ClippingState>({
    axial: [0, 1],
    sagittal: [0, 1],
    coronal: [0, 1],
  });

  // Segmentation tool parameters
  const [brushRadius, setBrushRadius] = useState(4);
  const [regionTolerance, setRegionTolerance] = useState(
    Math.max(10, Math.round((activeVolume.max - activeVolume.min) * 0.1))
  );
  const [threshMin, setThreshMin] = useState(
    Math.round(activeVolume.min + (activeVolume.max - activeVolume.min) * 0.65)
  );
  const [threshMax, setThreshMax] = useState(Math.round(activeVolume.max));
  const [measurements, setMeasurements] = useState<Measurement[]>([]);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);

  // Sync display defaults when switching active volume
  const selectVolume = useCallback(
    (vol: MedicalVolume) => {
      setActiveVolumeId(vol.id);
      setCrosshair([
        Math.floor(vol.dimensions[0] / 2),
        Math.floor(vol.dimensions[1] / 2),
        Math.floor(vol.dimensions[2] / 2),
      ]);
      setWindowWidth(vol.defaultWindowWidth);
      setWindowLevel(vol.defaultWindowLevel);
      const span = Math.max(1, vol.max - vol.min);
      setIsoThreshold(vol.min + span * 0.45);
      setThreshMin(Math.round(vol.min + span * 0.65));
      setThreshMax(Math.round(vol.max));
      setRegionTolerance(Math.max(1, Math.round(span * 0.08)));
      setClipping({ axial: [0, 1], sagittal: [0, 1], coronal: [0, 1] });
      setMeasurements([]);
      undoStackRef.current = [];
      setUndoCount(0);
      const lbls = labelsMap[vol.id] ?? vol.initialLabels;
      setActiveLabelId(lbls?.[0]?.id ?? 1);
      setCinePlaying(false);
    },
    [labelsMap]
  );

  // Auto-dismiss info notices
  useEffect(() => {
    if (!notice || notice.type === 'error') return;
    const t = setTimeout(() => setNotice(null), 5000);
    return () => clearTimeout(t);
  }, [notice]);

  // Cine auto-scroll timer
  useEffect(() => {
    if (!cinePlaying || activeVolume.dimensions[2] <= 1) return;
    const timer = window.setInterval(() => {
      setCrosshair((prev) => [prev[0], prev[1], (prev[2] + 1) % activeVolume.dimensions[2]]);
    }, 90);
    return () => clearInterval(timer);
  }, [cinePlaying, activeVolume.dimensions]);

  // Compute stats for active segmentation label
  const activeLabelStats = useMemo(
    () => computeLabelStats(activeVolume, activeMask, activeLabelId),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [activeVolume, activeMask, activeLabelId, maskVersion]
  );

  const pushUndoSnapshot = useCallback(() => {
    const snap = new Uint8Array(activeMask);
    undoStackRef.current.push(snap);
    if (undoStackRef.current.length > 15) {
      undoStackRef.current.shift();
    }
    setUndoCount(undoStackRef.current.length);
  }, [activeMask]);

  const handleUndo = useCallback(() => {
    const prev = undoStackRef.current.pop();
    if (!prev) return;
    setUndoCount(undoStackRef.current.length);
    setMaskMap((m) => ({ ...m, [activeVolume.id]: prev }));
    setMaskVersion((v) => v + 1);
  }, [activeVolume.id]);

  // File loading handler
  const handleFiles = useCallback(
    async (files: FileList | File[]) => {
      if (!files || files.length === 0) return;
      setIsLoading(true);
      setNotice(null);
      try {
        const res = await parseMedicalFiles(files);
        if (res.volumes.length > 0) {
          setVolumes((prev) => [...res.volumes, ...prev]);
          setMaskMap((prev) => {
            const next = { ...prev };
            for (const v of res.volumes) {
              next[v.id] = new Uint8Array(
                v.dimensions[0] * v.dimensions[1] * v.dimensions[2]
              );
            }
            return next;
          });
          setLabelsMap((prev) => {
            const next = { ...prev };
            for (const v of res.volumes) {
              next[v.id] = [{ id: 1, name: 'Segmento 1', color: '#F43F5E', visible: true }];
            }
            return next;
          });
          selectVolume(res.volumes[0]);
          setNotice({
            type: res.warnings.length > 0 ? 'warning' : 'info',
            text:
              res.warnings.length > 0
                ? `Cargado "${res.volumes[0].name}". Aviso: ${res.warnings[0]}`
                : `Cargado ${res.volumes.length} estudio(s): ${res.volumes[0].name} (${res.volumes[0].format})`,
          });
        } else if (res.errors.length > 0) {
          setNotice({ type: 'error', text: res.errors[0] });
        } else if (res.warnings.length > 0) {
          setNotice({ type: 'warning', text: res.warnings[0] });
        }
      } catch (err) {
        setNotice({
          type: 'error',
          text: err instanceof Error ? err.message : 'Error inesperado al procesar los archivos.',
        });
      } finally {
        setIsLoading(false);
      }
    },
    [selectVolume]
  );

  // Brush stroke handler
  const handleBrushStroke = useCallback(
    (plane: Plane, sliceIndex: number, u: number, v: number, isStart: boolean) => {
      if (isStart) {
        pushUndoSnapshot();
      }
      const targetId = activeTool === 'eraser' ? 0 : activeLabelId;
      const changed = applyBrushOnSlice(
        activeMask,
        activeVolume.dimensions,
        plane,
        sliceIndex,
        u,
        v,
        brushRadius,
        targetId
      );
      if (changed) {
        setMaskVersion((ver) => ver + 1);
      }
    },
    [activeTool, activeLabelId, activeMask, activeVolume.dimensions, brushRadius, pushUndoSnapshot]
  );

  const handleBrushEnd = useCallback(() => {
    setMaskVersion((v) => v + 1);
  }, []);

  const handleRegionGrowSeed = useCallback(
    (voxel: [number, number, number]) => {
      pushUndoSnapshot();
      const count = applyRegionGrow3D(
        activeVolume,
        activeMask,
        voxel,
        regionTolerance,
        activeLabelId
      );
      setMaskVersion((v) => v + 1);
      setNotice({
        type: 'info',
        text: `Crecimiento 3D aplicado: ${count.toLocaleString('es-ES')} vóxeles asignados.`,
      });
    },
    [activeVolume, activeMask, regionTolerance, activeLabelId, pushUndoSnapshot]
  );

  const handleApplyThreshold = () => {
    pushUndoSnapshot();
    const low = Math.min(threshMin, threshMax);
    const high = Math.max(threshMin, threshMax);
    const count = applyThreshold3D(activeVolume, activeMask, low, high, activeLabelId, false);
    setMaskVersion((v) => v + 1);
    setNotice({
      type: 'info',
      text: `Umbralización completada: ${count.toLocaleString('es-ES')} vóxeles segmentados.`,
    });
  };

  const handleSmoothLabel = () => {
    pushUndoSnapshot();
    const smoothed = smoothLabel3D(activeMask, activeVolume.dimensions, activeLabelId);
    setMaskMap((m) => ({ ...m, [activeVolume.id]: smoothed }));
    setMaskVersion((v) => v + 1);
    setNotice({ type: 'info', text: 'Suavizado morfológico 3D aplicado.' });
  };

  const handleClearLabel = () => {
    pushUndoSnapshot();
    for (let i = 0; i < activeMask.length; i++) {
      if (activeMask[i] === activeLabelId) activeMask[i] = 0;
    }
    setMaskVersion((v) => v + 1);
  };

  const handleAddLabel = () => {
    const usedIds = new Set(activeLabels.map((l) => l.id));
    let nextId = 1;
    while (usedIds.has(nextId)) nextId++;
    if (nextId > 255) return;
    const color = DEFAULT_PALETTE[(nextId - 1) % DEFAULT_PALETTE.length];
    const nextLabel: SegmentationLabel = {
      id: nextId,
      name: `Región ${nextId}`,
      color,
      visible: true,
    };
    setLabelsMap((prev) => ({
      ...prev,
      [activeVolume.id]: [...activeLabels, nextLabel],
    }));
    setActiveLabelId(nextId);
  };

  const handleToggleLabelVisibility = (id: number) => {
    setLabelsMap((prev) => ({
      ...prev,
      [activeVolume.id]: activeLabels.map((l) =>
        l.id === id ? { ...l, visible: !l.visible } : l
      ),
    }));
  };

  const handleDeleteLabel = (id: number) => {
    if (activeLabels.length <= 1) return;
    pushUndoSnapshot();
    for (let i = 0; i < activeMask.length; i++) {
      if (activeMask[i] === id) activeMask[i] = 0;
    }
    const remaining = activeLabels.filter((l) => l.id !== id);
    setLabelsMap((prev) => ({ ...prev, [activeVolume.id]: remaining }));
    if (activeLabelId === id) setActiveLabelId(remaining[0].id);
    setMaskVersion((v) => v + 1);
  };

  const handleLabelColorChange = (id: number, color: string) => {
    setLabelsMap((prev) => ({
      ...prev,
      [activeVolume.id]: activeLabels.map((l) => (l.id === id ? { ...l, color } : l)),
    }));
  };

  const handleExportStl = () => {
    const blob = exportLabelToStlBlob(activeVolume, activeMask, activeLabelId);
    if (!blob) {
      setNotice({
        type: 'warning',
        text: 'La etiqueta activa no tiene vóxeles segmentados para exportar a STL.',
      });
      return;
    }
    const lbl = activeLabels.find((l) => l.id === activeLabelId);
    const safeName = `${activeVolume.name}_${lbl?.name ?? 'seg'}`.replace(/\s+/g, '_');
    triggerBlobDownload(blob, `${safeName}.stl`);
    setNotice({ type: 'info', text: `Malla 3D STL exportada (${safeName}.stl).` });
  };

  const handleExportNifti = () => {
    const blob = exportMaskToNiftiBlob(activeVolume, activeMask);
    const safeName = `${activeVolume.name}_mascara`.replace(/\s+/g, '_');
    triggerBlobDownload(blob, `${safeName}.nii`);
    setNotice({ type: 'info', text: `Máscara NIfTI exportada (${safeName}.nii).` });
  };

  // Drag & drop handlers across full viewport
  const onDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDraggingOver(true);
  };
  const onDragLeave = (e: React.DragEvent) => {
    if (e.currentTarget.contains(e.relatedTarget as Node)) return;
    setIsDraggingOver(false);
  };
  const onDrop = async (e: React.DragEvent) => {
    e.preventDefault();
    setIsDraggingOver(false);

    const items = e.dataTransfer.items;
    if (items && items.length > 0 && typeof items[0].webkitGetAsEntry === 'function') {
      const collected: File[] = [];
      const readEntry = async (entry: FileSystemEntry): Promise<void> => {
        if (entry.isFile) {
          await new Promise<void>((resolve) => {
            (entry as FileSystemFileEntry).file(
              (f) => {
                collected.push(f);
                resolve();
              },
              () => resolve()
            );
          });
        } else if (entry.isDirectory) {
          const reader = (entry as FileSystemDirectoryEntry).createReader();
          const readAll = async (): Promise<void> => {
            const batch = await new Promise<FileSystemEntry[]>((resolve) => {
              reader.readEntries(
                (entries) => resolve(entries),
                () => resolve([])
              );
            });
            if (batch.length === 0) return;
            for (const child of batch) {
              await readEntry(child);
            }
            await readAll();
          };
          await readAll();
        }
      };

      const entries: FileSystemEntry[] = [];
      for (let i = 0; i < items.length; i++) {
        const entry = items[i].webkitGetAsEntry();
        if (entry) entries.push(entry);
      }
      for (const entry of entries) {
        await readEntry(entry);
      }
      if (collected.length > 0) {
        void handleFiles(collected);
        return;
      }
    }

    if (e.dataTransfer.files?.length) {
      void handleFiles(e.dataTransfer.files);
    }
  };

  const toggleMaximize = (target: ViewLayout) => {
    setLayout((curr) => (curr === target ? 'quad' : target));
  };

  const activeLabel = activeLabels.find((l) => l.id === activeLabelId);
  const windowMinBound = activeVolume.min;
  const windowMaxBound = Math.max(activeVolume.min + 1, activeVolume.max);
  const windowSpan = windowMaxBound - windowMinBound;

  return (
    <div
      className="h-screen w-screen overflow-hidden flex flex-col bg-[#06090F] text-slate-200"
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      {/* Hidden file picker */}
      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept=".zip,.dcm,.dicom,.ima,.nii,.gz,.hdr,.img,.mnc,.tif,.tiff,.png,.jpg,.jpeg,.webp,.bmp"
        className="hidden"
        onChange={(e) => {
          if (e.target.files?.length) {
            void handleFiles(e.target.files);
            e.target.value = '';
          }
        }}
      />
      {/* Hidden folder picker */}
      <input
        ref={folderInputRef}
        type="file"
        multiple
        {...({ webkitdirectory: '', directory: '' } as React.InputHTMLAttributes<HTMLInputElement>)}
        className="hidden"
        onChange={(e) => {
          if (e.target.files?.length) {
            void handleFiles(e.target.files);
            e.target.value = '';
          }
        }}
      />

      {/* Zone 1 / Zone 2 / Zone 3 Top Bar Contract */}
      <header className="h-12 shrink-0 flex items-center justify-between gap-8 px-4 bg-[#0A0F17] border-b border-slate-800">
        <span className="text-[15px] font-semibold tracking-tight text-slate-100 whitespace-nowrap shrink-0">
          MedVisor 3D
        </span>

        <nav className="hidden md:flex items-center gap-5 text-xs font-medium">
          {(
            [
              { id: 'quad', label: 'Cuádruple' },
              { id: '3d', label: 'Vista 3D' },
              { id: 'axial', label: 'Axial' },
              { id: 'sagittal', label: 'Sagital' },
              { id: 'coronal', label: 'Coronal' },
              { id: 'metadata', label: 'Metadatos' },
            ] as Array<{ id: ViewLayout; label: string }>
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setLayout(item.id)}
              className={`py-1 whitespace-nowrap shrink-0 transition-colors border-b-2 ${
                layout === item.id
                  ? 'border-cyan-400 text-cyan-300'
                  : 'border-transparent text-slate-400 hover:text-slate-100'
              }`}
            >
              {item.label}
            </button>
          ))}
        </nav>

        <div className="flex items-center shrink-0">
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium bg-cyan-500 hover:bg-cyan-400 text-slate-950 rounded transition-colors whitespace-nowrap shrink-0"
          >
            <FileUp className="w-3.5 h-3.5" />
            Abrir archivos
          </button>
        </div>
      </header>

      {/* Main Asymmetric Split Console */}
      <div className="flex-1 flex min-h-0 overflow-hidden">
        {/* Left Control & Parameter Rail */}
        <aside className="w-[292px] shrink-0 flex flex-col bg-[#0B111A] border-r border-slate-800 min-h-0">
          {/* Sidebar tab bar */}
          <div className="grid grid-cols-3 border-b border-slate-800 shrink-0 text-xs">
            {(
              [
                { id: 'display', label: 'Visualizar', Icon: SlidersHorizontal },
                { id: 'segment', label: 'Segmentar', Icon: Layers },
                { id: 'study', label: 'Estudio', Icon: Box },
              ] as Array<{ id: SidebarTab; label: string; Icon: React.FC<{ className?: string }> }>
            ).map(({ id, label, Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => setSidebarTab(id)}
                className={`flex items-center justify-center gap-1.5 py-2.5 font-medium transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                  sidebarTab === id
                    ? 'border-cyan-400 text-cyan-300 bg-[#0F1724]'
                    : 'border-transparent text-slate-400 hover:text-slate-200'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {label}
              </button>
            ))}
          </div>

          {/* Scrollable control content */}
          <div className="flex-1 overflow-y-auto p-3.5 space-y-5 text-xs">
            {sidebarTab === 'display' && (
              <>
                {/* Study selector */}
                <section className="space-y-2">
                  <div className="flex items-center justify-between text-slate-300 font-medium">
                    <span>Volumen activo</span>
                    <span className="font-mono text-[10px] text-slate-500">
                      {volumes.length} cargado(s)
                    </span>
                  </div>
                  <select
                    value={activeVolume.id}
                    onChange={(e) => {
                      const found = volumes.find((v) => v.id === e.target.value);
                      if (found) selectVolume(found);
                    }}
                    className="w-full bg-[#06090F] border border-slate-800 rounded px-2.5 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-cyan-500"
                  >
                    {volumes.map((v) => (
                      <option key={v.id} value={v.id}>
                        {v.name} ({v.format})
                      </option>
                    ))}
                  </select>
                  <p className="text-[11px] text-slate-400 leading-relaxed">
                    {activeVolume.dimensions.join(' × ')}
                    <span className="mx-1.5 text-slate-600" aria-hidden="true">·</span>
                    {activeVolume.spacing.map((s) => s.toFixed(1)).join('×')} mm
                    <span className="mx-1.5 text-slate-600" aria-hidden="true">·</span>
                    {activeVolume.modality}
                  </p>
                </section>

                {/* Window / Level */}
                <section className="space-y-2.5 pt-4 border-t border-slate-800/80">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-slate-300">Ventana / Nivel (W/L)</span>
                    <button
                      type="button"
                      onClick={() => {
                        setWindowWidth(activeVolume.defaultWindowWidth);
                        setWindowLevel(activeVolume.defaultWindowLevel);
                      }}
                      className="text-[11px] text-cyan-400 hover:text-cyan-300"
                    >
                      Auto
                    </button>
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px] text-slate-400">
                      <span>Anchura (W)</span>
                      <span className="font-mono tabular-nums text-slate-200">
                        {Math.round(windowWidth)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={Math.max(10, Math.round(windowSpan * 1.5))}
                      value={windowWidth}
                      onChange={(e) => setWindowWidth(Number(e.target.value))}
                      className="w-full"
                    />
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px] text-slate-400">
                      <span>Nivel (L)</span>
                      <span className="font-mono tabular-nums text-slate-200">
                        {Math.round(windowLevel)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={Math.round(windowMinBound)}
                      max={Math.round(windowMaxBound)}
                      value={windowLevel}
                      onChange={(e) => setWindowLevel(Number(e.target.value))}
                      className="w-full"
                    />
                  </div>

                  <div className="grid grid-cols-2 gap-1.5 pt-1">
                    {CLINICAL_WINDOW_PRESETS.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => {
                          setWindowWidth(p.windowWidth);
                          setWindowLevel(p.windowLevel);
                        }}
                        className="px-2 py-1 text-[11px] bg-[#0F1724] hover:bg-slate-800 border border-slate-800 rounded text-slate-300 transition-colors truncate"
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                </section>

                {/* Colormap */}
                <section className="space-y-2 pt-4 border-t border-slate-800/80">
                  <span className="font-medium text-slate-300 block">Mapa de color</span>
                  <div className="grid grid-cols-2 gap-1.5">
                    {COLORMAP_LIST.map((cm) => (
                      <button
                        key={cm.id}
                        type="button"
                        onClick={() => setColormap(cm.id)}
                        className={`px-2 py-1 text-[11px] border rounded transition-colors truncate ${
                          colormap === cm.id
                            ? 'bg-cyan-500/15 border-cyan-500/60 text-cyan-300'
                            : 'bg-[#0F1724] border-slate-800 text-slate-300 hover:bg-slate-800'
                        }`}
                      >
                        {cm.label}
                      </button>
                    ))}
                  </div>
                </section>

                {/* 3D Parameters */}
                <section className="space-y-2.5 pt-4 border-t border-slate-800/80">
                  <span className="font-medium text-slate-300 block">Renderizado 3D</span>

                  <div className="grid grid-cols-4 gap-1 bg-[#06090F] p-0.5 border border-slate-800 rounded">
                    {(
                      [
                        { id: 'dvr', label: 'DVR' },
                        { id: 'mip', label: 'MIP' },
                        { id: 'iso', label: 'Iso' },
                        { id: 'planes', label: 'MPR' },
                      ] as Array<{ id: RenderMode3D; label: string }>
                    ).map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => setRenderMode3D(m.id)}
                        className={`py-1 text-[11px] font-medium rounded-sm transition-colors ${
                          renderMode3D === m.id
                            ? 'bg-cyan-500/20 text-cyan-300'
                            : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {m.label}
                      </button>
                    ))}
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px] text-slate-400">
                      <span>Opacidad 3D</span>
                      <span className="font-mono tabular-nums text-slate-200">
                        {Math.round(volumeOpacity * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={1}
                      step={0.02}
                      value={volumeOpacity}
                      onChange={(e) => setVolumeOpacity(Number(e.target.value))}
                      className="w-full"
                    />
                  </div>

                  {renderMode3D === 'iso' && (
                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px] text-slate-400">
                        <span>Umbral isosuperficie</span>
                        <span className="font-mono tabular-nums text-slate-200">
                          {Math.round(isoThreshold)} {activeVolume.unitLabel}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={windowMinBound}
                        max={windowMaxBound}
                        step={Math.max(1, windowSpan / 200)}
                        value={isoThreshold}
                        onChange={(e) => setIsoThreshold(Number(e.target.value))}
                        className="w-full"
                      />
                    </div>
                  )}

                  <label className="flex items-center justify-between text-[11px] text-slate-300 pt-1 cursor-pointer">
                    <span>Mostrar mallas segmentadas 3D</span>
                    <input
                      type="checkbox"
                      checked={showSeg3D}
                      onChange={(e) => setShowSeg3D(e.target.checked)}
                      className="accent-cyan-400"
                    />
                  </label>
                  <label className="flex items-center justify-between text-[11px] text-slate-300 cursor-pointer">
                    <span>Planos MPR dentro del 3D</span>
                    <input
                      type="checkbox"
                      checked={showMprPlanes3D}
                      onChange={(e) => setShowMprPlanes3D(e.target.checked)}
                      className="accent-cyan-400"
                    />
                  </label>
                </section>

                {/* 3D Clipping planes */}
                <section className="space-y-2 pt-4 border-t border-slate-800/80">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-slate-300">Recorte 3D (Clipping)</span>
                    <button
                      type="button"
                      onClick={() =>
                        setClipping({ axial: [0, 1], sagittal: [0, 1], coronal: [0, 1] })
                      }
                      className="text-[11px] text-cyan-400 hover:text-cyan-300"
                    >
                      Reiniciar
                    </button>
                  </div>
                  {(
                    [
                      { key: 'axial', label: 'Axial (Z)' },
                      { key: 'sagittal', label: 'Sagital (X)' },
                      { key: 'coronal', label: 'Coronal (Y)' },
                    ] as Array<{ key: keyof ClippingState; label: string }>
                  ).map(({ key, label }) => (
                    <div key={key} className="space-y-1">
                      <div className="flex justify-between text-[11px] text-slate-400">
                        <span>{label}</span>
                        <span className="font-mono tabular-nums text-slate-300">
                          {Math.round(clipping[key][0] * 100)}–{Math.round(clipping[key][1] * 100)}%
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        <input
                          type="range"
                          min={0}
                          max={0.95}
                          step={0.02}
                          value={clipping[key][0]}
                          onChange={(e) =>
                            setClipping((prev) => ({
                              ...prev,
                              [key]: [Math.min(Number(e.target.value), prev[key][1] - 0.05), prev[key][1]],
                            }))
                          }
                          className="w-1/2"
                        />
                        <input
                          type="range"
                          min={0.05}
                          max={1}
                          step={0.02}
                          value={clipping[key][1]}
                          onChange={(e) =>
                            setClipping((prev) => ({
                              ...prev,
                              [key]: [prev[key][0], Math.max(Number(e.target.value), prev[key][0] + 0.05)],
                            }))
                          }
                          className="w-1/2"
                        />
                      </div>
                    </div>
                  ))}
                </section>
              </>
            )}

            {sidebarTab === 'segment' && (
              <>
                {/* ROI Labels Manager */}
                <section className="space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-slate-300">Etiquetas / Máscaras</span>
                    <button
                      type="button"
                      onClick={handleAddLabel}
                      className="flex items-center gap-1 text-[11px] text-cyan-400 hover:text-cyan-300"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      Nueva
                    </button>
                  </div>

                  <div className="space-y-1">
                    {activeLabels.map((lbl) => {
                      const isActive = lbl.id === activeLabelId;
                      return (
                        <div
                          key={lbl.id}
                          className={`flex items-center gap-2 px-2 py-1.5 rounded border transition-colors ${
                            isActive
                              ? 'bg-cyan-500/10 border-cyan-500/50 text-slate-100'
                              : 'bg-[#0F1724] border-slate-800/80 text-slate-300 hover:bg-slate-800/60'
                          }`}
                        >
                          <input
                            type="color"
                            value={lbl.color}
                            onChange={(e) => handleLabelColorChange(lbl.id, e.target.value)}
                            className="w-4 h-4 rounded-sm border-0 bg-transparent cursor-pointer shrink-0 p-0"
                            title="Cambiar color"
                          />
                          <button
                            type="button"
                            onClick={() => setActiveLabelId(lbl.id)}
                            className="flex-1 text-left truncate text-xs"
                          >
                            {lbl.name}
                          </button>
                          <button
                            type="button"
                            onClick={() => handleToggleLabelVisibility(lbl.id)}
                            className="text-slate-400 hover:text-slate-100 p-0.5"
                            title={lbl.visible ? 'Ocultar' : 'Mostrar'}
                          >
                            {lbl.visible ? (
                              <Eye className="w-3.5 h-3.5" />
                            ) : (
                              <EyeOff className="w-3.5 h-3.5 opacity-50" />
                            )}
                          </button>
                          {activeLabels.length > 1 && (
                            <button
                              type="button"
                              onClick={() => handleDeleteLabel(lbl.id)}
                              className="text-slate-500 hover:text-rose-400 p-0.5"
                              title="Eliminar etiqueta"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          )}
                        </div>
                      );
                    })}
                  </div>

                  <div className="space-y-1 pt-1">
                    <div className="flex justify-between text-[11px] text-slate-400">
                      <span>Opacidad superposición</span>
                      <span className="font-mono tabular-nums text-slate-200">
                        {Math.round(maskOpacity * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.02}
                      value={maskOpacity}
                      onChange={(e) => setMaskOpacity(Number(e.target.value))}
                      className="w-full"
                    />
                  </div>
                </section>

                {/* Manual Painting Tools */}
                <section className="space-y-2.5 pt-4 border-t border-slate-800/80">
                  <span className="font-medium text-slate-300 block">Herramientas manuales</span>
                  <div className="grid grid-cols-3 gap-1.5">
                    <button
                      type="button"
                      onClick={() => setActiveTool('brush')}
                      className={`flex flex-col items-center gap-1 py-2 px-1 rounded border text-[10px] transition-colors ${
                        activeTool === 'brush'
                          ? 'bg-cyan-500/20 border-cyan-500/60 text-cyan-300'
                          : 'bg-[#0F1724] border-slate-800 text-slate-300 hover:bg-slate-800'
                      }`}
                    >
                      <Brush className="w-3.5 h-3.5" />
                      Pincel
                    </button>
                    <button
                      type="button"
                      onClick={() => setActiveTool('eraser')}
                      className={`flex flex-col items-center gap-1 py-2 px-1 rounded border text-[10px] transition-colors ${
                        activeTool === 'eraser'
                          ? 'bg-rose-500/20 border-rose-500/60 text-rose-300'
                          : 'bg-[#0F1724] border-slate-800 text-slate-300 hover:bg-slate-800'
                      }`}
                    >
                      <Eraser className="w-3.5 h-3.5" />
                      Borrador
                    </button>
                    <button
                      type="button"
                      onClick={() => setActiveTool('regionGrow')}
                      className={`flex flex-col items-center gap-1 py-2 px-1 rounded border text-[10px] transition-colors ${
                        activeTool === 'regionGrow'
                          ? 'bg-emerald-500/20 border-emerald-500/60 text-emerald-300'
                          : 'bg-[#0F1724] border-slate-800 text-slate-300 hover:bg-slate-800'
                      }`}
                    >
                      <Wand2 className="w-3.5 h-3.5" />
                      Crecer 3D
                    </button>
                  </div>

                  {(activeTool === 'brush' || activeTool === 'eraser') && (
                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px] text-slate-400">
                        <span>Radio pincel</span>
                        <span className="font-mono tabular-nums text-slate-200">
                          {brushRadius} px
                        </span>
                      </div>
                      <input
                        type="range"
                        min={1}
                        max={20}
                        value={brushRadius}
                        onChange={(e) => setBrushRadius(Number(e.target.value))}
                        className="w-full"
                      />
                    </div>
                  )}

                  {activeTool === 'regionGrow' && (
                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px] text-slate-400">
                        <span>Tolerancia crecimiento</span>
                        <span className="font-mono tabular-nums text-slate-200">
                          ±{regionTolerance} {activeVolume.unitLabel}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={1}
                        max={Math.max(10, Math.round(windowSpan * 0.5))}
                        value={regionTolerance}
                        onChange={(e) => setRegionTolerance(Number(e.target.value))}
                        className="w-full"
                      />
                      <p className="text-[10px] text-slate-400">
                        Haz clic en un vóxel semilla en cualquier vista Axial, Sagital o Coronal.
                      </p>
                    </div>
                  )}
                </section>

                {/* 3D Thresholding */}
                <section className="space-y-2 pt-4 border-t border-slate-800/80">
                  <span className="font-medium text-slate-300 block">Umbralización 3D</span>
                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px] text-slate-400">
                      <span>Mínimo</span>
                      <span className="font-mono tabular-nums text-slate-200">
                        {threshMin} {activeVolume.unitLabel}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={Math.round(windowMinBound)}
                      max={Math.round(windowMaxBound)}
                      value={threshMin}
                      onChange={(e) => setThreshMin(Number(e.target.value))}
                      className="w-full"
                    />
                  </div>
                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px] text-slate-400">
                      <span>Máximo</span>
                      <span className="font-mono tabular-nums text-slate-200">
                        {threshMax} {activeVolume.unitLabel}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={Math.round(windowMinBound)}
                      max={Math.round(windowMaxBound)}
                      value={threshMax}
                      onChange={(e) => setThreshMax(Number(e.target.value))}
                      className="w-full"
                    />
                  </div>
                  <button
                    type="button"
                    onClick={handleApplyThreshold}
                    className="w-full py-1.5 text-xs font-medium bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-500/40 text-cyan-300 rounded transition-colors"
                  >
                    Aplicar umbral a “{activeLabel?.name}”
                  </button>
                </section>

                {/* Operations */}
                <section className="space-y-1.5 pt-4 border-t border-slate-800/80">
                  <div className="grid grid-cols-3 gap-1.5">
                    <button
                      type="button"
                      onClick={handleSmoothLabel}
                      className="flex items-center justify-center gap-1 py-1.5 bg-[#0F1724] hover:bg-slate-800 border border-slate-800 rounded text-[11px] text-slate-300"
                      title="Suavizado morfológico 3D"
                    >
                      <Sparkles className="w-3 h-3" />
                      Suavizar
                    </button>
                    <button
                      type="button"
                      onClick={handleUndo}
                      disabled={undoCount === 0}
                      className="flex items-center justify-center gap-1 py-1.5 bg-[#0F1724] hover:bg-slate-800 disabled:opacity-40 border border-slate-800 rounded text-[11px] text-slate-300"
                    >
                      <Undo2 className="w-3 h-3" />
                      Deshacer
                    </button>
                    <button
                      type="button"
                      onClick={handleClearLabel}
                      className="flex items-center justify-center gap-1 py-1.5 bg-[#0F1724] hover:bg-rose-950/50 border border-slate-800 rounded text-[11px] text-rose-300"
                    >
                      <Trash2 className="w-3 h-3" />
                      Limpiar
                    </button>
                  </div>
                </section>

                {/* Volumetric statistics */}
                <section className="space-y-1.5 pt-4 border-t border-slate-800/80">
                  <span className="font-medium text-slate-300 block">Volumetría activa</span>
                  <div className="bg-[#06090F] border border-slate-800 p-2.5 space-y-1 font-mono tabular-nums text-[11px]">
                    <div className="flex justify-between">
                      <span className="text-slate-400">Volumen:</span>
                      <span className="text-cyan-300 font-semibold">
                        {activeLabelStats.volumeCm3.toFixed(2)} cm³ (mL)
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Volumen mm³:</span>
                      <span className="text-slate-200">
                        {Math.round(activeLabelStats.volumeMm3).toLocaleString('es-ES')} mm³
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Vóxeles:</span>
                      <span className="text-slate-200">
                        {activeLabelStats.voxelCount.toLocaleString('es-ES')}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Media:</span>
                      <span className="text-slate-200">
                        {activeLabelStats.meanIntensity.toFixed(1)} {activeVolume.unitLabel}
                      </span>
                    </div>
                  </div>
                </section>

                {/* Export */}
                <section className="space-y-1.5 pt-4 border-t border-slate-800/80">
                  <span className="font-medium text-slate-300 block">Exportar segmentación</span>
                  <div className="grid grid-cols-2 gap-1.5">
                    <button
                      type="button"
                      onClick={handleExportStl}
                      className="flex items-center justify-center gap-1 py-1.5 bg-[#0F1724] hover:bg-slate-800 border border-slate-700 rounded text-[11px] text-slate-200"
                    >
                      <Download className="w-3 h-3" />
                      Malla STL
                    </button>
                    <button
                      type="button"
                      onClick={handleExportNifti}
                      className="flex items-center justify-center gap-1 py-1.5 bg-[#0F1724] hover:bg-slate-800 border border-slate-700 rounded text-[11px] text-slate-200"
                    >
                      <Download className="w-3 h-3" />
                      NIfTI .nii
                    </button>
                  </div>
                </section>
              </>
            )}

            {sidebarTab === 'study' && (
              <>
                <section className="space-y-2">
                  <h3 className="font-medium text-slate-200">{activeVolume.name}</h3>
                  {activeVolume.description && (
                    <p className="text-[11px] text-slate-400 leading-relaxed">
                      {activeVolume.description}
                    </p>
                  )}
                  <div className="bg-[#06090F] border border-slate-800 p-2.5 space-y-1.5 text-[11px] font-mono tabular-nums">
                    <div className="flex justify-between">
                      <span className="text-slate-400">Formato</span>
                      <span className="text-cyan-300">{activeVolume.format}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Modalidad</span>
                      <span className="text-slate-200">{activeVolume.modality}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Matriz</span>
                      <span className="text-slate-200">{activeVolume.dimensions.join(' × ')}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Espaciado</span>
                      <span className="text-slate-200">
                        {activeVolume.spacing.map((s) => s.toFixed(2)).join(' × ')} mm
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Tipo dato</span>
                      <span className="text-slate-200">{activeVolume.dataType}</span>
                    </div>
                  </div>
                </section>

                <section className="space-y-2 pt-4 border-t border-slate-800/80">
                  <span className="font-medium text-slate-300 block">Formatos compatibles</span>
                  <div className="space-y-1.5 text-[11px] text-slate-400 leading-relaxed">
                    <div>
                      <span className="text-slate-200 font-medium">DICOM</span> — .dcm, .dicom, .zip o carpetas multicorte
                    </div>
                    <div>
                      <span className="text-slate-200 font-medium">NIfTI</span> — .nii, .nii.gz (NIfTI-1 y NIfTI-2)
                    </div>
                    <div>
                      <span className="text-slate-200 font-medium">Analyze 7.5</span> — par .hdr + .img seleccionado junto
                    </div>
                    <div>
                      <span className="text-slate-200 font-medium">MINC</span> — .mnc, .mnc.gz (MINC-1 NetCDF)
                    </div>
                    <div>
                      <span className="text-slate-200 font-medium">TIFF</span> — .tif, .tiff (8/16/32-bit y pilas multipágina)
                    </div>
                    <div>
                      <span className="text-slate-200 font-medium">PNG / JPG</span> — imágenes individuales o series apiladas
                    </div>
                  </div>
                  <div className="grid grid-cols-2 gap-1.5 mt-2">
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="py-2 flex items-center justify-center gap-1.5 text-xs font-medium bg-[#0F1724] hover:bg-slate-800 border border-slate-700 rounded text-slate-100 transition-colors"
                    >
                      <FileUp className="w-3.5 h-3.5 text-cyan-400" />
                      Archivos / ZIP
                    </button>
                    <button
                      type="button"
                      onClick={() => folderInputRef.current?.click()}
                      className="py-2 flex items-center justify-center gap-1.5 text-xs font-medium bg-[#0F1724] hover:bg-slate-800 border border-slate-700 rounded text-slate-100 transition-colors"
                    >
                      <FolderOpen className="w-3.5 h-3.5 text-cyan-400" />
                      Abrir carpeta
                    </button>
                  </div>
                  <p className="text-[10px] text-slate-500">
                    Todo el procesamiento ocurre localmente en tu navegador; ningún archivo se sube a servidores externos.
                  </p>
                </section>
              </>
            )}
          </div>
        </aside>

        {/* Right Main Viewport Stage */}
        <main className="flex-1 flex flex-col min-w-0 min-h-0 relative">
          {/* Interactive viewport toolbar */}
          <div className="h-9 shrink-0 bg-[#0A0F17] border-b border-slate-800 px-3 flex items-center justify-between gap-4 overflow-x-auto">
            <div className="flex items-center gap-1">
              {(
                [
                  { id: 'navigate', label: 'Cursor', Icon: Compass },
                  { id: 'window', label: 'W/L', Icon: Contrast },
                  { id: 'ruler', label: 'Regla', Icon: Ruler },
                  { id: 'angle', label: 'Ángulo', Icon: TriangleRight },
                  { id: 'brush', label: 'Pincel', Icon: Brush },
                  { id: 'eraser', label: 'Borrador', Icon: Eraser },
                  { id: 'regionGrow', label: 'Crecer 3D', Icon: Wand2 },
                ] as Array<{ id: CursorTool; label: string; Icon: React.FC<{ className?: string }> }>
              ).map(({ id, label, Icon }) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setActiveTool(id)}
                  className={`flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 ${
                    activeTool === id
                      ? 'bg-cyan-500/20 text-cyan-300'
                      : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/60'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-3 shrink-0">
              {measurements.length > 0 && (
                <button
                  type="button"
                  onClick={() => setMeasurements([])}
                  className="text-[11px] text-slate-400 hover:text-rose-300 whitespace-nowrap"
                >
                  Limpiar medidas ({measurements.length})
                </button>
              )}

              <button
                type="button"
                onClick={() => setCinePlaying((p) => !p)}
                disabled={activeVolume.dimensions[2] <= 1}
                className="flex items-center gap-1 px-2 py-1 text-[11px] text-slate-300 hover:text-cyan-300 disabled:opacity-40 whitespace-nowrap"
                title="Reproducción continua de cortes (Cine)"
              >
                {cinePlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                Cine
              </button>

              <span className="text-[11px] text-slate-500 font-mono whitespace-nowrap hidden xl:inline">
                Rueda: cortes · Ctrl+Rueda: zoom · Clic der.: W/L
              </span>
            </div>
          </div>

          {/* Inline notice banner */}
          {notice && (
            <div
              className={`shrink-0 flex items-center justify-between gap-3 px-4 py-1.5 text-xs border-b ${
                notice.type === 'error'
                  ? 'bg-rose-950/70 border-rose-800 text-rose-200'
                  : notice.type === 'warning'
                  ? 'bg-amber-950/60 border-amber-800 text-amber-200'
                  : 'bg-cyan-950/60 border-cyan-800 text-cyan-200'
              }`}
            >
              <span>{notice.text}</span>
              <button
                type="button"
                onClick={() => setNotice(null)}
                className="opacity-70 hover:opacity-100"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          {/* Central Canvas Grid */}
          <div className="flex-1 min-h-0 p-1.5 bg-[#04060A]">
            {layout === 'metadata' ? (
              <MetadataView volume={activeVolume} />
            ) : (
              <div
                className={`h-full w-full grid gap-1.5 min-h-0 ${
                  layout === 'quad' ? 'grid-cols-2 grid-rows-2' : 'grid-cols-1 grid-rows-1'
                }`}
              >
                {(layout === 'quad' || layout === 'axial') && (
                  <MprSliceViewer
                    plane="axial"
                    volume={activeVolume}
                    mask={activeMask}
                    maskVersion={maskVersion}
                    labels={activeLabels}
                    maskOpacity={maskOpacity}
                    activeLabelId={activeLabelId}
                    crosshair={crosshair}
                    onCrosshairChange={setCrosshair}
                    windowWidth={windowWidth}
                    windowLevel={windowLevel}
                    onWindowChange={(w, l) => {
                      setWindowWidth(w);
                      setWindowLevel(l);
                    }}
                    colormap={colormap}
                    activeTool={activeTool}
                    brushRadius={brushRadius}
                    onBrushStroke={handleBrushStroke}
                    onBrushEnd={handleBrushEnd}
                    onRegionGrowSeed={handleRegionGrowSeed}
                    measurements={measurements}
                    onAddMeasurement={(m) => setMeasurements((prev) => [...prev, m])}
                    isMaximized={layout === 'axial'}
                    onToggleMaximize={() => toggleMaximize('axial')}
                  />
                )}

                {(layout === 'quad' || layout === '3d') && (
                  <Volume3DViewer
                    volume={activeVolume}
                    mask={activeMask}
                    maskVersion={maskVersion}
                    labels={activeLabels}
                    showSeg3D={showSeg3D}
                    showMprPlanes3D={showMprPlanes3D}
                    renderMode={renderMode3D}
                    onRenderModeChange={setRenderMode3D}
                    isoThreshold={isoThreshold}
                    volumeOpacity={volumeOpacity}
                    windowWidth={windowWidth}
                    windowLevel={windowLevel}
                    colormap={colormap}
                    crosshair={crosshair}
                    clipping={clipping}
                    isMaximized={layout === '3d'}
                    onToggleMaximize={() => toggleMaximize('3d')}
                  />
                )}

                {(layout === 'quad' || layout === 'sagittal') && (
                  <MprSliceViewer
                    plane="sagittal"
                    volume={activeVolume}
                    mask={activeMask}
                    maskVersion={maskVersion}
                    labels={activeLabels}
                    maskOpacity={maskOpacity}
                    activeLabelId={activeLabelId}
                    crosshair={crosshair}
                    onCrosshairChange={setCrosshair}
                    windowWidth={windowWidth}
                    windowLevel={windowLevel}
                    onWindowChange={(w, l) => {
                      setWindowWidth(w);
                      setWindowLevel(l);
                    }}
                    colormap={colormap}
                    activeTool={activeTool}
                    brushRadius={brushRadius}
                    onBrushStroke={handleBrushStroke}
                    onBrushEnd={handleBrushEnd}
                    onRegionGrowSeed={handleRegionGrowSeed}
                    measurements={measurements}
                    onAddMeasurement={(m) => setMeasurements((prev) => [...prev, m])}
                    isMaximized={layout === 'sagittal'}
                    onToggleMaximize={() => toggleMaximize('sagittal')}
                  />
                )}

                {(layout === 'quad' || layout === 'coronal') && (
                  <MprSliceViewer
                    plane="coronal"
                    volume={activeVolume}
                    mask={activeMask}
                    maskVersion={maskVersion}
                    labels={activeLabels}
                    maskOpacity={maskOpacity}
                    activeLabelId={activeLabelId}
                    crosshair={crosshair}
                    onCrosshairChange={setCrosshair}
                    windowWidth={windowWidth}
                    windowLevel={windowLevel}
                    onWindowChange={(w, l) => {
                      setWindowWidth(w);
                      setWindowLevel(l);
                    }}
                    colormap={colormap}
                    activeTool={activeTool}
                    brushRadius={brushRadius}
                    onBrushStroke={handleBrushStroke}
                    onBrushEnd={handleBrushEnd}
                    onRegionGrowSeed={handleRegionGrowSeed}
                    measurements={measurements}
                    onAddMeasurement={(m) => setMeasurements((prev) => [...prev, m])}
                    isMaximized={layout === 'coronal'}
                    onToggleMaximize={() => toggleMaximize('coronal')}
                  />
                )}
              </div>
            )}
          </div>

          {/* Bottom Histogram & Voxel Telemetry Tray */}
          <HistogramBar
            volume={activeVolume}
            windowWidth={windowWidth}
            windowLevel={windowLevel}
            threshMin={threshMin}
            threshMax={threshMax}
            showThreshold={sidebarTab === 'segment'}
            crosshair={crosshair}
          />

          {/* Loading overlay */}
          {isLoading && (
            <div className="absolute inset-0 bg-[#06090F]/80 flex items-center justify-center z-40">
              <div className="bg-[#0D131D] border border-slate-700 px-6 py-4 text-center space-y-1.5">
                <p className="text-sm font-medium text-slate-100">Decodificando volumen médico…</p>
                <p className="text-xs text-slate-400">Procesando cortes localmente en el navegador</p>
              </div>
            </div>
          )}
        </main>
      </div>

      {/* Drag & drop overlay */}
      {isDraggingOver && (
        <div className="fixed inset-0 z-50 bg-[#06090F]/88 flex items-center justify-center pointer-events-none">
          <div className="border-2 border-dashed border-cyan-400 bg-[#0D131D] px-10 py-8 text-center space-y-2 max-w-md">
            <FileUp className="w-8 h-8 text-cyan-400 mx-auto" />
            <p className="text-base font-semibold text-slate-100">
              Suelta tus archivos, ZIP o carpeta médica aquí
            </p>
            <p className="text-xs text-slate-400 font-mono">
              DICOM · ZIP · Carpetas · NIfTI · Analyze · MINC · TIFF · PNG · JPG
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
