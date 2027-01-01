import type { MedicalVolume, MetadataEntry } from '../types/medical';
import { getBytesPerVoxel, readVoxelValue } from './niftiParser';

const ANALYZE_DATATYPE_NAMES: Record<number, string> = {
  2: 'UINT8',
  4: 'INT16',
  8: 'INT32',
  16: 'FLOAT32',
  64: 'FLOAT64',
  128: 'RGB24',
  256: 'INT8',
  512: 'UINT16',
  768: 'UINT32',
};

function readAscii(view: DataView, offset: number, length: number): string {
  let out = '';
  for (let i = 0; i < length; i++) {
    const c = view.getUint8(offset + i);
    if (c === 0) break;
    out += String.fromCharCode(c);
  }
  return out.trim();
}

export async function parseAnalyzePair(
  hdrFile: File,
  imgFile: File
): Promise<MedicalVolume> {
  const [hdrBuf, imgBuf] = await Promise.all([
    hdrFile.arrayBuffer(),
    imgFile.arrayBuffer(),
  ]);

  if (hdrBuf.byteLength < 348) {
    throw new Error(`El encabezado Analyze "${hdrFile.name}" es demasiado pequeño (<348 bytes).`);
  }

  const hView = new DataView(hdrBuf);
  const sizeLE = hView.getInt32(0, true);
  const sizeBE = hView.getInt32(0, false);

  let littleEndian = true;
  if (sizeLE === 348) {
    littleEndian = true;
  } else if (sizeBE === 348) {
    littleEndian = false;
  } else {
    // Fallback heuristic on dim[0]
    const dim0LE = hView.getInt16(40, true);
    littleEndian = dim0LE >= 1 && dim0LE <= 7;
  }

  const dim0 = hView.getInt16(40, littleEndian);
  const nx = Math.max(1, hView.getInt16(42, littleEndian));
  const ny = Math.max(1, hView.getInt16(44, littleEndian));
  const nz = dim0 >= 3 ? Math.max(1, hView.getInt16(46, littleEndian)) : 1;
  const nt = dim0 >= 4 ? Math.max(1, hView.getInt16(48, littleEndian)) : 1;

  const datatype = hView.getInt16(70, littleEndian);
  const bitpix = hView.getInt16(72, littleEndian);
  const sx = Math.abs(hView.getFloat32(80, littleEndian)) || 1;
  const sy = Math.abs(hView.getFloat32(84, littleEndian)) || 1;
  const sz = Math.abs(hView.getFloat32(88, littleEndian)) || 1;
  const funused1 = hView.getFloat32(112, littleEndian); // often scale slope in SPM Analyze
  const funused2 = hView.getFloat32(116, littleEndian);
  const glmax = hView.getInt32(140, littleEndian);
  const glmin = hView.getInt32(144, littleEndian);
  const descrip = readAscii(hView, 148, 80);
  const orient = hView.getUint8(252);

  const scale = Number.isFinite(funused1) && funused1 > 0 ? funused1 : 1;
  const offset = Number.isFinite(funused2) ? funused2 : 0;

  const bpv = getBytesPerVoxel(datatype);
  if (bpv === 0) {
    throw new Error(`Tipo de dato Analyze 7.5 no soportado (datatype=${datatype}).`);
  }

  const voxelCount = nx * ny * nz;
  const iView = new DataView(imgBuf);
  const available = Math.min(voxelCount, Math.floor(imgBuf.byteLength / bpv));
  if (available <= 0) {
    throw new Error(`El archivo Analyze "${imgFile.name}" no contiene vóxeles válidos.`);
  }

  const data = new Float32Array(voxelCount);
  let rgbData: Uint8ClampedArray | undefined;
  let min = Infinity;
  let max = -Infinity;

  if (datatype === 128) {
    rgbData = new Uint8ClampedArray(voxelCount * 4);
    for (let i = 0; i < available; i++) {
      const r = iView.getUint8(i * 3);
      const g = iView.getUint8(i * 3 + 1);
      const b = iView.getUint8(i * 3 + 2);
      rgbData[i * 4] = r;
      rgbData[i * 4 + 1] = g;
      rgbData[i * 4 + 2] = b;
      rgbData[i * 4 + 3] = 255;
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      data[i] = lum;
      if (lum < min) min = lum;
      if (lum > max) max = lum;
    }
  } else {
    for (let i = 0; i < available; i++) {
      const val = readVoxelValue(iView, i * bpv, datatype, littleEndian) * scale + offset;
      const safe = Number.isFinite(val) ? val : 0;
      data[i] = safe;
      if (safe < min) min = safe;
      if (safe > max) max = safe;
    }
  }

  if (!Number.isFinite(min) || !Number.isFinite(max) || max === min) {
    min = 0;
    max = 1;
  }

  const orientNames = [
    'Transversal unflipped',
    'Coronal unflipped',
    'Sagital unflipped',
    'Transversal flipped',
    'Coronal flipped',
    'Sagital flipped',
  ];

  const metadata: MetadataEntry[] = [
    { group: 'Analyze 7.5', key: 'Archivos', value: `${hdrFile.name} + ${imgFile.name}` },
    { group: 'Analyze 7.5', key: 'Endianness', value: littleEndian ? 'Little-Endian' : 'Big-Endian' },
    { group: 'Analyze 7.5', key: 'DataType', value: `${ANALYZE_DATATYPE_NAMES[datatype] ?? datatype} (${bitpix} bits)` },
    { group: 'Analyze 7.5', key: 'Orientación', value: orientNames[orient] ?? `Código ${orient}` },
    { group: 'Analyze 7.5', key: 'Descripción', value: descrip || '—' },
    { group: 'Geometría', key: 'Dimensiones (X × Y × Z)', value: `${nx} × ${ny} × ${nz}` },
    { group: 'Geometría', key: 'Volúmenes temporales (T)', value: `${nt}` },
    { group: 'Geometría', key: 'Espaciado (mm)', value: `${sx.toFixed(3)} × ${sy.toFixed(3)} × ${sz.toFixed(3)}` },
    { group: 'Escala', key: 'glmin / glmax', value: `${glmin} / ${glmax}` },
    { group: 'Escala', key: 'Rango real', value: `${min.toFixed(2)} a ${max.toFixed(2)}` },
  ];

  return {
    id: `analyze-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    name: hdrFile.name.replace(/\.hdr$/i, ''),
    format: 'Analyze',
    modality: 'Analyze 7.5',
    dimensions: [nx, ny, nz],
    spacing: [sx, sy, sz],
    data,
    min,
    max,
    defaultWindowWidth: Math.max(1e-3, max - min),
    defaultWindowLevel: (max + min) * 0.5,
    unitLabel: 'int.',
    dataType: ANALYZE_DATATYPE_NAMES[datatype] ?? `DT_${datatype}`,
    description: descrip || `Par Analyze 7.5 · ${nx}×${ny}×${nz}`,
    metadata,
    rgbData,
  };
}
