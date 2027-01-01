import { gunzipSync } from 'fflate';
import type { MedicalVolume, MetadataEntry } from '../types/medical';

interface NcDim {
  name: string;
  length: number;
}

interface NcAttr {
  name: string;
  ncType: number;
  values: string | number[];
}

interface NcVar {
  name: string;
  dimIds: number[];
  attrs: Record<string, NcAttr>;
  ncType: number;
  vsize: number;
  begin: number;
}

const NC_BYTE = 1;
const NC_CHAR = 2;
const NC_SHORT = 3;
const NC_INT = 4;
const NC_FLOAT = 5;
const NC_DOUBLE = 6;

const NC_TYPE_SIZE: Record<number, number> = {
  [NC_BYTE]: 1,
  [NC_CHAR]: 1,
  [NC_SHORT]: 2,
  [NC_INT]: 4,
  [NC_FLOAT]: 4,
  [NC_DOUBLE]: 8,
};

class BinaryReader {
  view: DataView;
  offset = 0;

  constructor(bytes: Uint8Array) {
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }

  readUint32(): number {
    const v = this.view.getUint32(this.offset, false);
    this.offset += 4;
    return v;
  }

  readInt32(): number {
    const v = this.view.getInt32(this.offset, false);
    this.offset += 4;
    return v;
  }

  readBigUint64(): number {
    const hi = this.view.getUint32(this.offset, false);
    const lo = this.view.getUint32(this.offset + 4, false);
    this.offset += 8;
    return hi * 4294967296 + lo;
  }

  readString(): string {
    const len = this.readUint32();
    let out = '';
    for (let i = 0; i < len; i++) {
      out += String.fromCharCode(this.view.getUint8(this.offset + i));
    }
    const pad = (4 - (len % 4)) % 4;
    this.offset += len + pad;
    return out;
  }

  readAttrList(): Record<string, NcAttr> {
    const tag = this.readUint32();
    if (tag === 0) {
      this.readUint32(); // absent count = 0
      return {};
    }
    if (tag !== 12) {
      throw new Error(`Etiqueta de atributos NetCDF inesperada: ${tag}`);
    }
    const count = this.readUint32();
    const attrs: Record<string, NcAttr> = {};
    for (let i = 0; i < count; i++) {
      const name = this.readString();
      const ncType = this.readUint32();
      const nelems = this.readUint32();
      const elemSize = NC_TYPE_SIZE[ncType] ?? 1;
      const byteLen = nelems * elemSize;
      let values: string | number[];
      if (ncType === NC_CHAR) {
        let s = '';
        for (let j = 0; j < nelems; j++) {
          const c = this.view.getUint8(this.offset + j);
          if (c !== 0) s += String.fromCharCode(c);
        }
        values = s.trim();
      } else {
        const arr: number[] = [];
        for (let j = 0; j < nelems; j++) {
          const p = this.offset + j * elemSize;
          if (ncType === NC_BYTE) arr.push(this.view.getInt8(p));
          else if (ncType === NC_SHORT) arr.push(this.view.getInt16(p, false));
          else if (ncType === NC_INT) arr.push(this.view.getInt32(p, false));
          else if (ncType === NC_FLOAT) arr.push(this.view.getFloat32(p, false));
          else if (ncType === NC_DOUBLE) arr.push(this.view.getFloat64(p, false));
        }
        values = arr;
      }
      const pad = (4 - (byteLen % 4)) % 4;
      this.offset += byteLen + pad;
      attrs[name] = { name, ncType, values };
    }
    return attrs;
  }
}

function getNumericAttr(attrs: Record<string, NcAttr>, key: string, fallback: number): number {
  const attr = attrs[key];
  if (!attr || !Array.isArray(attr.values) || attr.values.length === 0) return fallback;
  const v = attr.values[0];
  return Number.isFinite(v) ? v : fallback;
}

function getStringAttr(attrs: Record<string, NcAttr>, key: string): string {
  const attr = attrs[key];
  if (!attr) return '';
  return typeof attr.values === 'string' ? attr.values : attr.values.join(', ');
}

function readNcScalarArray(
  view: DataView,
  offset: number,
  ncType: number,
  count: number,
  unsigned: boolean
): Float32Array {
  const out = new Float32Array(count);
  const elemSize = NC_TYPE_SIZE[ncType] ?? 1;
  for (let i = 0; i < count; i++) {
    const p = offset + i * elemSize;
    if (p + elemSize > view.byteLength) break;
    let v = 0;
    if (ncType === NC_BYTE) v = unsigned ? view.getUint8(p) : view.getInt8(p);
    else if (ncType === NC_SHORT) v = unsigned ? view.getUint16(p, false) : view.getInt16(p, false);
    else if (ncType === NC_INT) v = unsigned ? view.getUint32(p, false) : view.getInt32(p, false);
    else if (ncType === NC_FLOAT) v = view.getFloat32(p, false);
    else if (ncType === NC_DOUBLE) v = view.getFloat64(p, false);
    out[i] = Number.isFinite(v) ? v : 0;
  }
  return out;
}

export async function parseMincFile(file: File): Promise<MedicalVolume> {
  const rawBuffer = await file.arrayBuffer();
  let bytes = new Uint8Array(rawBuffer);

  if ((bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) || file.name.toLowerCase().endsWith('.gz')) {
    try {
      bytes = gunzipSync(bytes);
    } catch {
      throw new Error(`No se pudo descomprimir "${file.name}".`);
    }
  }

  if (bytes.byteLength < 16) {
    throw new Error(`El archivo MINC "${file.name}" es inválido o está vacío.`);
  }

  // Detect MINC2 (HDF5 signature)
  if (
    bytes[0] === 0x89 &&
    bytes[1] === 0x48 &&
    bytes[2] === 0x44 &&
    bytes[3] === 0x46
  ) {
    throw new Error(
      `Se detectó MINC-2 (contenedor HDF5) en "${file.name}". La lectura directa en navegador soporta MINC-1 (NetCDF clásico .mnc). Convierte a NIfTI (.nii/.nii.gz) o MINC-1 con "mincconvert" / "mnc2nii".`
    );
  }

  // Check NetCDF classic CDF\x01 or CDF\x02
  const isCdf =
    bytes[0] === 0x43 && // C
    bytes[1] === 0x44 && // D
    bytes[2] === 0x46 && // F
    (bytes[3] === 1 || bytes[3] === 2);

  if (!isCdf) {
    throw new Error(`El archivo "${file.name}" no tiene una firma MINC/NetCDF válida.`);
  }

  const is64BitOffset = bytes[3] === 2;
  const reader = new BinaryReader(bytes);
  reader.offset = 4;
  reader.readUint32(); // numrecs

  // Dimensions list
  const dimTag = reader.readUint32();
  const dims: NcDim[] = [];
  if (dimTag === 0) {
    reader.readUint32();
  } else if (dimTag === 10) {
    const nelems = reader.readUint32();
    for (let i = 0; i < nelems; i++) {
      dims.push({ name: reader.readString(), length: reader.readUint32() });
    }
  } else {
    throw new Error(`Estructura de dimensiones NetCDF no válida en "${file.name}".`);
  }

  const globalAttrs = reader.readAttrList();

  // Variables list
  const varTag = reader.readUint32();
  const vars: NcVar[] = [];
  if (varTag === 0) {
    reader.readUint32();
  } else if (varTag === 11) {
    const nelems = reader.readUint32();
    for (let i = 0; i < nelems; i++) {
      const name = reader.readString();
      const ndims = reader.readUint32();
      const dimIds: number[] = [];
      for (let d = 0; d < ndims; d++) {
        dimIds.push(reader.readUint32());
      }
      const attrs = reader.readAttrList();
      const ncType = reader.readUint32();
      const vsize = reader.readUint32();
      const begin = is64BitOffset ? reader.readBigUint64() : reader.readUint32();
      vars.push({ name, dimIds, attrs, ncType, vsize, begin });
    }
  }

  const imageVar = vars.find((v) => v.name === 'image');
  if (!imageVar) {
    throw new Error(`El archivo MINC "${file.name}" no contiene la variable "image".`);
  }

  const imageDims = imageVar.dimIds.map((id) => dims[id]);
  if (imageDims.length < 2) {
    throw new Error(`La variable "image" en "${file.name}" tiene menos de 2 dimensiones.`);
  }

  // Standard MINC order is typically [zspace, yspace, xspace] or arbitrary order
  let nx = 1;
  let ny = 1;
  let nz = 1;
  if (imageDims.length === 2) {
    ny = imageDims[0].length;
    nx = imageDims[1].length;
  } else {
    const last3 = imageDims.slice(-3);
    nz = last3[0].length;
    ny = last3[1].length;
    nx = last3[2].length;
  }

  // Read spacing from coordinate variables
  const getStep = (dimName: string): number => {
    const cv = vars.find((v) => v.name === dimName);
    if (!cv) return 1;
    const step = Math.abs(getNumericAttr(cv.attrs, 'step', 1));
    return step > 0 ? step : 1;
  };
  const sx = getStep(imageDims[imageDims.length - 1]?.name ?? 'xspace');
  const sy = getStep(imageDims[imageDims.length - 2]?.name ?? 'yspace');
  const sz = imageDims.length >= 3 ? getStep(imageDims[imageDims.length - 3]?.name ?? 'zspace') : 1;

  const signtype = getStringAttr(imageVar.attrs, 'signtype').toLowerCase();
  const unsigned = signtype.includes('unsigned');
  const voxelCount = nx * ny * nz;
  const raw = readNcScalarArray(reader.view, imageVar.begin, imageVar.ncType, voxelCount, unsigned);

  // Apply valid_range and image-min/image-max scaling if available
  const imgMinVar = vars.find((v) => v.name === 'image-min');
  const imgMaxVar = vars.find((v) => v.name === 'image-max');
  const validRange = imageVar.attrs['valid_range'];
  let validMin = 0;
  let validMax = 65535;
  if (validRange && Array.isArray(validRange.values) && validRange.values.length >= 2) {
    validMin = validRange.values[0];
    validMax = validRange.values[1];
  } else if (imageVar.ncType === NC_BYTE) {
    validMin = unsigned ? 0 : -128;
    validMax = unsigned ? 255 : 127;
  } else if (imageVar.ncType === NC_SHORT) {
    validMin = unsigned ? 0 : -32768;
    validMax = unsigned ? 65535 : 32767;
  }

  let data = raw;
  if (
    imgMinVar &&
    imgMaxVar &&
    imageVar.ncType !== NC_FLOAT &&
    imageVar.ncType !== NC_DOUBLE &&
    validMax > validMin
  ) {
    const sliceMins = readNcScalarArray(reader.view, imgMinVar.begin, imgMinVar.ncType, nz, false);
    const sliceMaxs = readNcScalarArray(reader.view, imgMaxVar.begin, imgMaxVar.ncType, nz, false);
    const perSlice = sliceMins.length >= nz && sliceMaxs.length >= nz;
    const scaled = new Float32Array(voxelCount);
    const sliceSize = nx * ny;
    const span = validMax - validMin;
    for (let z = 0; z < nz; z++) {
      const rMin = perSlice ? sliceMins[z] : sliceMins[0] ?? 0;
      const rMax = perSlice ? sliceMaxs[z] : sliceMaxs[0] ?? 1;
      const base = z * sliceSize;
      for (let i = 0; i < sliceSize; i++) {
        const norm = (raw[base + i] - validMin) / span;
        scaled[base + i] = rMin + norm * (rMax - rMin);
      }
    }
    data = scaled;
  }

  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < data.length; i++) {
    if (data[i] < min) min = data[i];
    if (data[i] > max) max = data[i];
  }
  if (!Number.isFinite(min) || !Number.isFinite(max) || min === max) {
    min = 0;
    max = 1;
  }

  const ncTypeNames: Record<number, string> = {
    [NC_BYTE]: unsigned ? 'UINT8' : 'INT8',
    [NC_SHORT]: unsigned ? 'UINT16' : 'INT16',
    [NC_INT]: unsigned ? 'UINT32' : 'INT32',
    [NC_FLOAT]: 'FLOAT32',
    [NC_DOUBLE]: 'FLOAT64',
  };

  const metadata: MetadataEntry[] = [
    { group: 'MINC', key: 'Formato', value: `MINC-1 (NetCDF clásico v${bytes[3]})` },
    { group: 'MINC', key: 'Dimensiones archivo', value: imageDims.map((d) => `${d.name}(${d.length})`).join(' × ') },
    { group: 'MINC', key: 'Tipo de dato', value: ncTypeNames[imageVar.ncType] ?? `NC_${imageVar.ncType}` },
    { group: 'MINC', key: 'History', value: getStringAttr(globalAttrs, 'history').slice(0, 120) || '—' },
    { group: 'Geometría', key: 'Dimensiones (X × Y × Z)', value: `${nx} × ${ny} × ${nz}` },
    { group: 'Geometría', key: 'Espaciado (mm)', value: `${sx.toFixed(3)} × ${sy.toFixed(3)} × ${sz.toFixed(3)}` },
    { group: 'Escala', key: 'Rango real', value: `${min.toFixed(2)} a ${max.toFixed(2)}` },
  ];

  return {
    id: `minc-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    name: file.name.replace(/\.(mnc\.gz|mnc)$/i, ''),
    format: 'MINC',
    modality: 'MINC 3D',
    dimensions: [nx, ny, nz],
    spacing: [sx, sy, sz],
    data,
    min,
    max,
    defaultWindowWidth: Math.max(1e-3, max - min),
    defaultWindowLevel: (max + min) * 0.5,
    unitLabel: 'int.',
    dataType: ncTypeNames[imageVar.ncType] ?? 'Scalar',
    description: `Archivo MINC-1 · ${nx}×${ny}×${nz}`,
    metadata,
  };
}
