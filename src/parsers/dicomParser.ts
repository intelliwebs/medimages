import dicomParser from 'dicom-parser';
import type { MedicalVolume, MetadataEntry } from '../types/medical';
import { decodeEncapsulatedDicomFrame } from './dicomCodecs';

interface ParsedDicomSlice {
  fileName: string;
  rows: number;
  cols: number;
  instanceNumber: number;
  sliceLocation: number;
  pixelSpacing: [number, number];
  sliceThickness: number;
  seriesUid: string;
  modality: string;
  patientName: string;
  studyDesc: string;
  seriesDesc: string;
  windowWidth?: number;
  windowCenter?: number;
  photometric: string;
  pixels: Float32Array;
  rgbPixels?: Uint8ClampedArray;
  metadata: MetadataEntry[];
}

function safeString(dataSet: dicomParser.DataSet, tag: string): string {
  try {
    return (dataSet.string(tag) ?? '').trim();
  } catch {
    return '';
  }
}

function safeFloat(dataSet: dicomParser.DataSet, tag: string, fallback: number): number {
  const s = safeString(dataSet, tag);
  if (!s) return fallback;
  const first = s.split('\\')[0];
  const n = parseFloat(first);
  return Number.isFinite(n) ? n : fallback;
}

function safeInt(dataSet: dicomParser.DataSet, tag: string, fallback: number): number {
  try {
    const val = dataSet.uint16(tag);
    return typeof val === 'number' && Number.isFinite(val) ? val : fallback;
  } catch {
    const s = safeString(dataSet, tag);
    const n = parseInt(s, 10);
    return Number.isFinite(n) ? n : fallback;
  }
}

function computeAutoWindow(data: Float32Array): {
  min: number;
  max: number;
  ww: number;
  wl: number;
} {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return { min: 0, max: 1, ww: 1, wl: 0.5 };
  }
  if (max === min) {
    return { min, max: min + 1, ww: 1, wl: min + 0.5 };
  }
  // Robust percentile window using histogram
  const bins = 512;
  const hist = new Uint32Array(bins);
  const scale = (bins - 1) / (max - min);
  for (let i = 0; i < data.length; i++) {
    const idx = Math.max(0, Math.min(bins - 1, Math.floor((data[i] - min) * scale)));
    hist[idx]++;
  }
  const lowTarget = data.length * 0.01;
  const highTarget = data.length * 0.99;
  let acc = 0;
  let pLow = min;
  let pHigh = max;
  for (let i = 0; i < bins; i++) {
    acc += hist[i];
    if (acc >= lowTarget) {
      pLow = min + (i / (bins - 1)) * (max - min);
      break;
    }
  }
  acc = 0;
  for (let i = bins - 1; i >= 0; i--) {
    acc += hist[i];
    if (data.length - acc <= highTarget) {
      pHigh = min + (i / (bins - 1)) * (max - min);
      break;
    }
  }
  const ww = Math.max(1e-3, pHigh - pLow);
  const wl = (pHigh + pLow) * 0.5;
  return { min, max, ww, wl };
}

async function parseSingleDicom(buffer: ArrayBuffer, fileName: string): Promise<ParsedDicomSlice> {
  const bytes = new Uint8Array(buffer);
  const dataSet = dicomParser.parseDicom(bytes);

  const rows = safeInt(dataSet, 'x00280010', 0);
  const cols = safeInt(dataSet, 'x00280011', 0);
  if (rows <= 0 || cols <= 0) {
    throw new Error(`El archivo DICOM "${fileName}" no contiene dimensiones válidas.`);
  }

  const bitsAllocated = safeInt(dataSet, 'x00280100', 16);
  const pixelRep = safeInt(dataSet, 'x00280103', 0); // 0 unsigned, 1 signed
  const samplesPerPixel = safeInt(dataSet, 'x00280002', 1);
  const photometric = safeString(dataSet, 'x00280004') || 'MONOCHROME2';
  const slope = safeFloat(dataSet, 'x00281053', 1);
  const intercept = safeFloat(dataSet, 'x00281052', 0);
  const numberOfFrames = Math.max(1, parseInt(safeString(dataSet, 'x00280008') || '1', 10) || 1);

  const wcRaw = safeString(dataSet, 'x00281050');
  const wwRaw = safeString(dataSet, 'x00281051');
  const windowCenter = wcRaw ? parseFloat(wcRaw.split('\\')[0]) : undefined;
  const windowWidth = wwRaw ? parseFloat(wwRaw.split('\\')[0]) : undefined;

  const spacingStr = safeString(dataSet, 'x00280030');
  let spacingY = 1;
  let spacingX = 1;
  if (spacingStr) {
    const parts = spacingStr.split('\\').map(parseFloat);
    if (parts.length >= 2 && Number.isFinite(parts[0]) && Number.isFinite(parts[1])) {
      spacingY = parts[0];
      spacingX = parts[1];
    }
  }
  const sliceThickness = Math.max(0.01, safeFloat(dataSet, 'x00180050', 1));
  const instanceNumber = parseInt(safeString(dataSet, 'x00200013') || '0', 10) || 0;

  let sliceLocation = safeFloat(dataSet, 'x00201041', NaN);
  if (!Number.isFinite(sliceLocation)) {
    const ipp = safeString(dataSet, 'x00200032');
    if (ipp) {
      const parts = ipp.split('\\').map(parseFloat);
      if (parts.length >= 3 && Number.isFinite(parts[2])) {
        sliceLocation = parts[2];
      }
    }
  }
  if (!Number.isFinite(sliceLocation)) {
    sliceLocation = instanceNumber;
  }

  const pixelElement = dataSet.elements['x7fe00010'];
  if (!pixelElement) {
    throw new Error(`El archivo DICOM "${fileName}" no contiene Pixel Data (7FE0,0010).`);
  }

  const pixelCount = rows * cols * numberOfFrames;
  const byteOffset = dataSet.byteArray.byteOffset + pixelElement.dataOffset;
  const totalBytesAvailable = dataSet.byteArray.byteLength - pixelElement.dataOffset;

  const pixels = new Float32Array(pixelCount);
  let rgbPixels: Uint8ClampedArray | undefined;

  // Check if encapsulated compressed transfer syntax
  const transferSyntax = safeString(dataSet, 'x00020010');
  if (pixelElement.encapsulatedPixelData) {
    const slicePixels = rows * cols;
    const hasBot = !!(pixelElement.basicOffsetTable && pixelElement.basicOffsetTable.length > 0);
    for (let f = 0; f < numberOfFrames; f++) {
      let frameBytes: Uint8Array;
      if (hasBot) {
        frameBytes = dicomParser.readEncapsulatedImageFrame(dataSet, pixelElement, f);
      } else {
        const totalFrags = pixelElement.fragments?.length ?? 0;
        if (numberOfFrames === 1 && totalFrags > 0) {
          frameBytes = dicomParser.readEncapsulatedPixelDataFromFragments(
            dataSet,
            pixelElement,
            0,
            totalFrags
          );
        } else {
          frameBytes = dicomParser.readEncapsulatedPixelDataFromFragments(
            dataSet,
            pixelElement,
            f,
            1
          );
        }
      }
      const decoded = await decodeEncapsulatedDicomFrame(
        transferSyntax,
        frameBytes,
        rows,
        cols,
        bitsAllocated,
        pixelRep,
        samplesPerPixel,
        slope,
        intercept
      );
      pixels.set(decoded.pixels.subarray(0, slicePixels), f * slicePixels);
      if (decoded.rgbPixels) {
        if (!rgbPixels) rgbPixels = new Uint8ClampedArray(pixelCount * 4);
        rgbPixels.set(decoded.rgbPixels.subarray(0, slicePixels * 4), f * slicePixels * 4);
      }
    }
  } else {
    const isBigEndian = transferSyntax === '1.2.840.10008.1.2.2';
    const view = new DataView(
      dataSet.byteArray.buffer,
      byteOffset,
      Math.min(totalBytesAvailable, pixelElement.length)
    );

    if (samplesPerPixel === 3 && bitsAllocated === 8) {
      rgbPixels = new Uint8ClampedArray(pixelCount * 4);
      const maxP = Math.min(pixelCount, Math.floor(view.byteLength / 3));
      for (let i = 0; i < maxP; i++) {
        const r = view.getUint8(i * 3);
        const g = view.getUint8(i * 3 + 1);
        const b = view.getUint8(i * 3 + 2);
        rgbPixels[i * 4] = r;
        rgbPixels[i * 4 + 1] = g;
        rgbPixels[i * 4 + 2] = b;
        rgbPixels[i * 4 + 3] = 255;
        pixels[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      }
    } else if (bitsAllocated === 8) {
      const maxP = Math.min(pixelCount, view.byteLength);
      for (let i = 0; i < maxP; i++) {
        const raw = pixelRep === 1 ? view.getInt8(i) : view.getUint8(i);
        pixels[i] = raw * slope + intercept;
      }
    } else if (bitsAllocated === 16) {
      const maxP = Math.min(pixelCount, Math.floor(view.byteLength / 2));
      for (let i = 0; i < maxP; i++) {
        const raw =
          pixelRep === 1
            ? view.getInt16(i * 2, !isBigEndian)
            : view.getUint16(i * 2, !isBigEndian);
        pixels[i] = raw * slope + intercept;
      }
    } else if (bitsAllocated === 32) {
      const maxP = Math.min(pixelCount, Math.floor(view.byteLength / 4));
      for (let i = 0; i < maxP; i++) {
        const raw =
          pixelRep === 1
            ? view.getInt32(i * 4, !isBigEndian)
            : view.getUint32(i * 4, !isBigEndian);
        pixels[i] = raw * slope + intercept;
      }
    } else {
      throw new Error(`Profundidad de bits DICOM no soportada: ${bitsAllocated} bits.`);
    }
  }

  // Handle MONOCHROME1 (invert intensity so bone/dense tissue is bright)
  if (photometric === 'MONOCHROME1') {
    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < pixels.length; i++) {
      if (pixels[i] < minV) minV = pixels[i];
      if (pixels[i] > maxV) maxV = pixels[i];
    }
    const sum = maxV + minV;
    for (let i = 0; i < pixels.length; i++) {
      pixels[i] = sum - pixels[i];
    }
  }

  const modality = safeString(dataSet, 'x00080060') || 'MR';
  const patientName = safeString(dataSet, 'x00100010') || 'Anónimo';
  const studyDesc = safeString(dataSet, 'x00081030') || '';
  const seriesDesc = safeString(dataSet, 'x0008103e') || '';
  const seriesUid = safeString(dataSet, 'x0020000e') || `${rows}x${cols}-${modality}`;

  const metadata: MetadataEntry[] = [
    { group: 'Paciente', key: 'PatientName (0010,0010)', value: patientName },
    { group: 'Paciente', key: 'PatientID (0010,0020)', value: safeString(dataSet, 'x00100020') || '—' },
    { group: 'Paciente', key: 'PatientSex (0010,0040)', value: safeString(dataSet, 'x00100040') || '—' },
    { group: 'Estudio', key: 'Modality (0008,0060)', value: modality },
    { group: 'Estudio', key: 'StudyDate (0008,0020)', value: safeString(dataSet, 'x00080020') || '—' },
    { group: 'Estudio', key: 'StudyDescription (0008,1030)', value: studyDesc || '—' },
    { group: 'Estudio', key: 'SeriesDescription (0008,103E)', value: seriesDesc || '—' },
    { group: 'Estudio', key: 'Manufacturer (0008,0070)', value: safeString(dataSet, 'x00080070') || '—' },
    { group: 'Estudio', key: 'InstitutionName (0008,0080)', value: safeString(dataSet, 'x00080080') || '—' },
    { group: 'Geometría', key: 'Rows × Columns', value: `${rows} × ${cols}` },
    { group: 'Geometría', key: 'PixelSpacing (0028,0030)', value: `${spacingY.toFixed(3)} × ${spacingX.toFixed(3)} mm` },
    { group: 'Geometría', key: 'SliceThickness (0018,0050)', value: `${sliceThickness.toFixed(3)} mm` },
    { group: 'Geometría', key: 'NumberOfFrames (0028,0008)', value: `${numberOfFrames}` },
    { group: 'Imagen', key: 'BitsAllocated (0028,0100)', value: `${bitsAllocated}` },
    { group: 'Imagen', key: 'PixelRepresentation (0028,0103)', value: pixelRep === 1 ? 'Signed (con signo)' : 'Unsigned (sin signo)' },
    { group: 'Imagen', key: 'Photometric (0028,0004)', value: photometric },
    { group: 'Imagen', key: 'RescaleSlope / Intercept', value: `${slope} / ${intercept}` },
    { group: 'Imagen', key: 'TransferSyntaxUID (0002,0010)', value: transferSyntax || 'Implícito' },
    { group: 'Imagen', key: 'WindowCenter / Width', value: `${windowCenter ?? 'Auto'} / ${windowWidth ?? 'Auto'}` },
  ];

  return {
    fileName,
    rows,
    cols,
    instanceNumber,
    sliceLocation,
    pixelSpacing: [spacingX, spacingY],
    sliceThickness,
    seriesUid,
    modality,
    patientName,
    studyDesc,
    seriesDesc,
    windowWidth: Number.isFinite(windowWidth) && (windowWidth ?? 0) > 0 ? windowWidth : undefined,
    windowCenter: Number.isFinite(windowCenter) ? windowCenter : undefined,
    photometric,
    pixels,
    rgbPixels,
    metadata,
  };
}

export async function parseDicomFiles(
  files: File[]
): Promise<{ volumes: MedicalVolume[]; warnings: string[] }> {
  const slices: ParsedDicomSlice[] = [];
  const warnings: string[] = [];
  let skipped = 0;
  let firstError = '';

  for (const file of files) {
    try {
      const buffer = await file.arrayBuffer();
      slices.push(await parseSingleDicom(buffer, file.name));
    } catch (err) {
      skipped++;
      if (!firstError && err instanceof Error) {
        firstError = err.message;
      }
    }
  }

  if (skipped > 0) {
    warnings.push(
      `Se omitieron ${skipped} archivo(s) DICOM sin imagen válida o comprimidos. ${firstError}`
    );
  }

  if (slices.length === 0) {
    if (firstError) throw new Error(firstError);
    return { volumes: [], warnings };
  }

  // Group by seriesUid + dimensions
  const groups = new Map<string, ParsedDicomSlice[]>();
  for (const s of slices) {
    const key = `${s.seriesUid}|${s.cols}x${s.rows}`;
    const list = groups.get(key) ?? [];
    list.push(s);
    groups.set(key, list);
  }

  const volumes: MedicalVolume[] = [];
  for (const group of groups.values()) {
    group.sort((a, b) => {
      if (a.sliceLocation !== b.sliceLocation) return a.sliceLocation - b.sliceLocation;
      if (a.instanceNumber !== b.instanceNumber) return a.instanceNumber - b.instanceNumber;
      return a.fileName.localeCompare(b.fileName, undefined, { numeric: true });
    });

    const first = group[0];
    const nx = first.cols;
    const ny = first.rows;
    const slicePixels = nx * ny;
    const totalFrames = group.reduce((acc, s) => acc + Math.max(1, Math.floor(s.pixels.length / slicePixels)), 0);
    const nz = Math.max(1, totalFrames);

    const data = new Float32Array(nx * ny * nz);
    const hasRgb = group.every((s) => !!s.rgbPixels);
    const rgbData = hasRgb ? new Uint8ClampedArray(nx * ny * nz * 4) : undefined;

    let zCursor = 0;
    for (const s of group) {
      const frames = Math.max(1, Math.floor(s.pixels.length / slicePixels));
      for (let f = 0; f < frames; f++) {
        const srcStart = f * slicePixels;
        const dstStart = zCursor * slicePixels;
        data.set(s.pixels.subarray(srcStart, srcStart + slicePixels), dstStart);
        if (rgbData && s.rgbPixels) {
          rgbData.set(
            s.rgbPixels.subarray(srcStart * 4, (srcStart + slicePixels) * 4),
            dstStart * 4
          );
        }
        zCursor++;
      }
    }

    let sz = first.sliceThickness;
    if (group.length > 1) {
      const dz = Math.abs(group[group.length - 1].sliceLocation - group[0].sliceLocation) / (group.length - 1);
      if (dz > 0.05 && dz < 50) {
        sz = dz;
      }
    }

    const { min, max, ww, wl } = computeAutoWindow(data);
    const finalWW = first.windowWidth ?? ww;
    const finalWL = first.windowCenter ?? wl;

    const unitLabel = first.modality === 'CT' ? 'HU' : 'int.';
    const displayName =
      first.seriesDesc || first.studyDesc || (group.length > 1 ? `Serie DICOM (${nz} cortes)` : first.fileName);

    const metadata: MetadataEntry[] = [
      ...first.metadata,
      { group: 'Volumen', key: 'Cortes apilados (Z)', value: `${nz}` },
      { group: 'Volumen', key: 'Dimensiones totales', value: `${nx} × ${ny} × ${nz}` },
      { group: 'Volumen', key: 'Espaciado (mm)', value: `${first.pixelSpacing[0].toFixed(2)} × ${first.pixelSpacing[1].toFixed(2)} × ${sz.toFixed(2)}` },
      { group: 'Volumen', key: 'Rango de intensidad', value: `${min.toFixed(1)} a ${max.toFixed(1)} ${unitLabel}` },
    ];

    volumes.push({
      id: `dicom-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      name: displayName,
      format: 'DICOM',
      modality: first.modality,
      dimensions: [nx, ny, nz],
      spacing: [first.pixelSpacing[0], first.pixelSpacing[1], sz],
      data,
      min,
      max,
      defaultWindowWidth: finalWW,
      defaultWindowLevel: finalWL,
      unitLabel,
      dataType: first.rgbPixels ? 'RGB8' : 'Float32 (escalado)',
      description: `Estudio DICOM · ${first.patientName} · ${nz} corte(s)`,
      metadata,
      rgbData,
    });
  }

  return { volumes, warnings };
}
