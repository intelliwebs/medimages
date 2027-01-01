import { gunzipSync } from 'fflate';
import type { MedicalVolume, MetadataEntry } from '../types/medical';

const NIFTI_DATATYPE_NAMES: Record<number, string> = {
  2: 'UINT8',
  4: 'INT16',
  8: 'INT32',
  16: 'FLOAT32',
  64: 'FLOAT64',
  128: 'RGB24',
  256: 'INT8',
  512: 'UINT16',
  768: 'UINT32',
  1024: 'INT64',
  1280: 'UINT64',
};

function isGzipped(bytes: Uint8Array): boolean {
  return bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
}

function readAscii(view: DataView, offset: number, length: number): string {
  let out = '';
  for (let i = 0; i < length; i++) {
    const c = view.getUint8(offset + i);
    if (c === 0) break;
    out += String.fromCharCode(c);
  }
  return out.trim();
}

function computeStats(data: Float32Array): { min: number; max: number; ww: number; wl: number } {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (!Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (!Number.isFinite(min) || !Number.isFinite(max) || min === max) {
    return { min: 0, max: 1, ww: 1, wl: 0.5 };
  }
  const bins = 512;
  const hist = new Uint32Array(bins);
  const scale = (bins - 1) / (max - min);
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (!Number.isFinite(v)) continue;
    const idx = Math.max(0, Math.min(bins - 1, Math.floor((v - min) * scale)));
    hist[idx]++;
  }
  let acc = 0;
  let pLow = min;
  let pHigh = max;
  for (let i = 0; i < bins; i++) {
    acc += hist[i];
    if (acc >= data.length * 0.01) {
      pLow = min + (i / (bins - 1)) * (max - min);
      break;
    }
  }
  acc = 0;
  for (let i = bins - 1; i >= 0; i--) {
    acc += hist[i];
    if (data.length - acc <= data.length * 0.99) {
      pHigh = min + (i / (bins - 1)) * (max - min);
      break;
    }
  }
  return { min, max, ww: Math.max(1e-3, pHigh - pLow), wl: (pHigh + pLow) * 0.5 };
}

export function readVoxelValue(
  view: DataView,
  byteOffset: number,
  datatype: number,
  littleEndian: boolean
): number {
  switch (datatype) {
    case 2: // UINT8
      return view.getUint8(byteOffset);
    case 4: // INT16
      return view.getInt16(byteOffset, littleEndian);
    case 8: // INT32
      return view.getInt32(byteOffset, littleEndian);
    case 16: // FLOAT32
      return view.getFloat32(byteOffset, littleEndian);
    case 64: // FLOAT64
      return view.getFloat64(byteOffset, littleEndian);
    case 256: // INT8
      return view.getInt8(byteOffset);
    case 512: // UINT16
      return view.getUint16(byteOffset, littleEndian);
    case 768: // UINT32
      return view.getUint32(byteOffset, littleEndian);
    default:
      return 0;
  }
}

export function getBytesPerVoxel(datatype: number): number {
  switch (datatype) {
    case 2:
    case 256:
      return 1;
    case 4:
    case 512:
      return 2;
    case 128:
      return 3;
    case 8:
    case 16:
    case 768:
      return 4;
    case 64:
    case 1024:
    case 1280:
      return 8;
    default:
      return 0;
  }
}

export async function parseNiftiFile(file: File): Promise<MedicalVolume> {
  const rawBuffer = await file.arrayBuffer();
  let bytes = new Uint8Array(rawBuffer);

  if (isGzipped(bytes) || file.name.toLowerCase().endsWith('.gz')) {
    try {
      bytes = gunzipSync(bytes);
    } catch {
      throw new Error(`No se pudo descomprimir el archivo gzip "${file.name}".`);
    }
  }

  if (bytes.byteLength < 348) {
    throw new Error(`El archivo NIfTI "${file.name}" está truncado o es inválido.`);
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let headerSizeLE = view.getInt32(0, true);
  let headerSizeBE = view.getInt32(0, false);

  let isNifti2 = false;
  let littleEndian = true;

  if (headerSizeLE === 348) {
    littleEndian = true;
    isNifti2 = false;
  } else if (headerSizeBE === 348) {
    littleEndian = false;
    isNifti2 = false;
  } else if (headerSizeLE === 540) {
    littleEndian = true;
    isNifti2 = true;
  } else if (headerSizeBE === 540) {
    littleEndian = false;
    isNifti2 = true;
  } else {
    throw new Error(
      `Encabezado NIfTI no reconocido en "${file.name}" (sizeof_hdr=${headerSizeLE}).`
    );
  }

  let nx = 1;
  let ny = 1;
  let nz = 1;
  let nt = 1;
  let sx = 1;
  let sy = 1;
  let sz = 1;
  let datatype = 16;
  let bitpix = 32;
  let voxOffset = 352;
  let sclSlope = 1;
  let sclInter = 0;
  let calMin = 0;
  let calMax = 0;
  let descrip = '';
  let magic = '';
  let qformCode = 0;
  let sformCode = 0;
  let xyztUnits = 0;

  if (!isNifti2) {
    const dim0 = view.getInt16(40, littleEndian);
    nx = Math.max(1, view.getInt16(42, littleEndian));
    ny = Math.max(1, view.getInt16(44, littleEndian));
    nz = dim0 >= 3 ? Math.max(1, view.getInt16(46, littleEndian)) : 1;
    nt = dim0 >= 4 ? Math.max(1, view.getInt16(48, littleEndian)) : 1;
    datatype = view.getInt16(70, littleEndian);
    bitpix = view.getInt16(72, littleEndian);
    sx = Math.abs(view.getFloat32(80, littleEndian)) || 1;
    sy = Math.abs(view.getFloat32(84, littleEndian)) || 1;
    sz = Math.abs(view.getFloat32(88, littleEndian)) || 1;
    voxOffset = Math.max(352, Math.floor(view.getFloat32(108, littleEndian)));
    sclSlope = view.getFloat32(112, littleEndian);
    sclInter = view.getFloat32(116, littleEndian);
    xyztUnits = view.getUint8(123);
    calMax = view.getFloat32(124, littleEndian);
    calMin = view.getFloat32(128, littleEndian);
    descrip = readAscii(view, 148, 80);
    qformCode = view.getInt16(252, littleEndian);
    sformCode = view.getInt16(254, littleEndian);
    magic = readAscii(view, 344, 4);
  } else {
    datatype = view.getInt16(12, littleEndian);
    bitpix = view.getInt16(14, littleEndian);
    const dim0 = Number(view.getBigInt64(16, littleEndian));
    nx = Math.max(1, Number(view.getBigInt64(24, littleEndian)));
    ny = Math.max(1, Number(view.getBigInt64(32, littleEndian)));
    nz = dim0 >= 3 ? Math.max(1, Number(view.getBigInt64(40, littleEndian))) : 1;
    nt = dim0 >= 4 ? Math.max(1, Number(view.getBigInt64(48, littleEndian))) : 1;
    sx = Math.abs(view.getFloat64(112, littleEndian)) || 1;
    sy = Math.abs(view.getFloat64(120, littleEndian)) || 1;
    sz = Math.abs(view.getFloat64(128, littleEndian)) || 1;
    voxOffset = Math.max(544, Number(view.getBigInt64(168, littleEndian)));
    sclSlope = view.getFloat64(176, littleEndian);
    sclInter = view.getFloat64(184, littleEndian);
    calMax = view.getFloat64(192, littleEndian);
    calMin = view.getFloat64(200, littleEndian);
    descrip = readAscii(view, 240, 80);
    qformCode = view.getInt32(344, littleEndian);
    sformCode = view.getInt32(348, littleEndian);
    xyztUnits = view.getInt32(500, littleEndian);
    magic = readAscii(view, 4, 4);
  }

  if (!Number.isFinite(sclSlope) || sclSlope === 0) sclSlope = 1;
  if (!Number.isFinite(sclInter)) sclInter = 0;

  const voxelCount = nx * ny * nz;
  const bpv = getBytesPerVoxel(datatype);
  if (bpv === 0) {
    throw new Error(`Tipo de dato NIfTI no soportado (datatype=${datatype}).`);
  }

  const availableVoxels = Math.min(
    voxelCount,
    Math.floor((bytes.byteLength - voxOffset) / bpv)
  );
  if (availableVoxels <= 0) {
    throw new Error(`El archivo NIfTI "${file.name}" no contiene datos de vóxeles suficientes.`);
  }

  const data = new Float32Array(voxelCount);
  let rgbData: Uint8ClampedArray | undefined;

  if (datatype === 128) {
    rgbData = new Uint8ClampedArray(voxelCount * 4);
    for (let i = 0; i < availableVoxels; i++) {
      const off = voxOffset + i * 3;
      const r = view.getUint8(off);
      const g = view.getUint8(off + 1);
      const b = view.getUint8(off + 2);
      rgbData[i * 4] = r;
      rgbData[i * 4 + 1] = g;
      rgbData[i * 4 + 2] = b;
      rgbData[i * 4 + 3] = 255;
      data[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    }
  } else {
    for (let i = 0; i < availableVoxels; i++) {
      const raw = readVoxelValue(view, voxOffset + i * bpv, datatype, littleEndian);
      const scaled = raw * sclSlope + sclInter;
      data[i] = Number.isFinite(scaled) ? scaled : 0;
    }
  }

  const stats = computeStats(data);
  const useCal = calMax > calMin && calMin >= stats.min - 1 && calMax <= stats.max + 1;
  const spatialCode = xyztUnits & 0x07;
  const unitName = spatialCode === 1 ? 'm' : spatialCode === 3 ? 'µm' : 'mm';

  const metadata: MetadataEntry[] = [
    { group: 'NIfTI', key: 'Versión', value: isNifti2 ? 'NIfTI-2' : 'NIfTI-1' },
    { group: 'NIfTI', key: 'Magic', value: magic || '—' },
    { group: 'NIfTI', key: 'Endianness', value: littleEndian ? 'Little-Endian' : 'Big-Endian' },
    { group: 'NIfTI', key: 'DataType', value: `${NIFTI_DATATYPE_NAMES[datatype] ?? datatype} (${bitpix} bits)` },
    { group: 'NIfTI', key: 'Descripción', value: descrip || '—' },
    { group: 'Geometría', key: 'Dimensiones (X × Y × Z)', value: `${nx} × ${ny} × ${nz}` },
    { group: 'Geometría', key: 'Volúmenes temporales (T)', value: `${nt}` },
    { group: 'Geometría', key: 'Espaciado (pixdim)', value: `${sx.toFixed(3)} × ${sy.toFixed(3)} × ${sz.toFixed(3)} ${unitName}` },
    { group: 'Geometría', key: 'qform_code / sform_code', value: `${qformCode} / ${sformCode}` },
    { group: 'Escala', key: 'vox_offset', value: `${voxOffset} bytes` },
    { group: 'Escala', key: 'scl_slope / scl_inter', value: `${sclSlope.toFixed(4)} / ${sclInter.toFixed(4)}` },
    { group: 'Escala', key: 'Rango real', value: `${stats.min.toFixed(2)} a ${stats.max.toFixed(2)}` },
  ];

  return {
    id: `nifti-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    name: file.name.replace(/\.(nii\.gz|nii)$/i, ''),
    format: 'NIfTI',
    modality: nt > 1 ? 'fMRI / 4D' : 'Volumen 3D',
    dimensions: [nx, ny, nz],
    spacing: [sx, sy, sz],
    data,
    min: stats.min,
    max: stats.max,
    defaultWindowWidth: useCal ? calMax - calMin : stats.ww,
    defaultWindowLevel: useCal ? (calMax + calMin) * 0.5 : stats.wl,
    unitLabel: 'int.',
    dataType: NIFTI_DATATYPE_NAMES[datatype] ?? `DT_${datatype}`,
    description: descrip || `Archivo NIfTI ${isNifti2 ? '2' : '1'} · ${nx}×${ny}×${nz}`,
    metadata,
    rgbData,
  };
}
