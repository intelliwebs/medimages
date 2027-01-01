import { unzlibSync } from 'fflate';
import type { MedicalVolume, MetadataEntry } from '../types/medical';

interface IfdEntry {
  tag: number;
  type: number;
  count: number;
  valueOffset: number;
  inlineOffset: number;
}

const TYPE_SIZE: Record<number, number> = {
  1: 1, // BYTE
  2: 1, // ASCII
  3: 2, // SHORT
  4: 4, // LONG
  5: 8, // RATIONAL
  6: 1, // SBYTE
  7: 1, // UNDEFINED
  8: 2, // SSHORT
  9: 4, // SLONG
  10: 8, // SRATIONAL
  11: 4, // FLOAT
  12: 8, // DOUBLE
};

function readTagNumbers(view: DataView, entry: IfdEntry, le: boolean): number[] {
  const size = TYPE_SIZE[entry.type] ?? 1;
  const totalBytes = size * entry.count;
  const base = totalBytes <= 4 ? entry.inlineOffset : entry.valueOffset;
  const out: number[] = [];
  for (let i = 0; i < entry.count; i++) {
    const p = base + i * size;
    if (p + size > view.byteLength) break;
    switch (entry.type) {
      case 1:
        out.push(view.getUint8(p));
        break;
      case 3:
        out.push(view.getUint16(p, le));
        break;
      case 4:
        out.push(view.getUint32(p, le));
        break;
      case 6:
        out.push(view.getInt8(p));
        break;
      case 8:
        out.push(view.getInt16(p, le));
        break;
      case 9:
        out.push(view.getInt32(p, le));
        break;
      case 11:
        out.push(view.getFloat32(p, le));
        break;
      case 12:
        out.push(view.getFloat64(p, le));
        break;
      default:
        out.push(0);
    }
  }
  return out;
}

function decodePackBits(src: Uint8Array, expectedLen: number): Uint8Array {
  const out = new Uint8Array(expectedLen);
  let sp = 0;
  let dp = 0;
  while (sp < src.length && dp < expectedLen) {
    let n = src[sp++];
    if (n >= 128) n -= 256;
    if (n >= 0 && n <= 127) {
      const count = n + 1;
      for (let i = 0; i < count && sp < src.length && dp < expectedLen; i++) {
        out[dp++] = src[sp++];
      }
    } else if (n >= -127 && n <= -1) {
      const count = 1 - n;
      const val = sp < src.length ? src[sp++] : 0;
      for (let i = 0; i < count && dp < expectedLen; i++) {
        out[dp++] = val;
      }
    }
  }
  return out;
}

interface DecodedTiffPage {
  width: number;
  height: number;
  bitsPerSample: number;
  samplesPerPixel: number;
  compression: number;
  pixels: Float32Array;
  rgbPixels?: Uint8ClampedArray;
}

function decodeTiffPages(buffer: ArrayBuffer): DecodedTiffPage[] {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  if (bytes.length < 8) {
    throw new Error('El archivo TIFF está truncado.');
  }

  const b0 = bytes[0];
  const b1 = bytes[1];
  let le = true;
  if (b0 === 0x49 && b1 === 0x49) le = true; // II
  else if (b0 === 0x4d && b1 === 0x4d) le = false; // MM
  else throw new Error('Firma TIFF inválida (se esperaba II o MM).');

  const magic = view.getUint16(2, le);
  if (magic !== 42) {
    throw new Error(`Versión TIFF no soportada (magic=${magic}). Solo TIFF clásico.`);
  }

  const pages: DecodedTiffPage[] = [];
  let ifdOffset = view.getUint32(4, le);
  let safety = 0;

  while (ifdOffset !== 0 && ifdOffset + 2 <= view.byteLength && safety < 2048) {
    safety++;
    const numEntries = view.getUint16(ifdOffset, le);
    const tags = new Map<number, IfdEntry>();
    let cursor = ifdOffset + 2;

    for (let i = 0; i < numEntries && cursor + 12 <= view.byteLength; i++) {
      const tag = view.getUint16(cursor, le);
      const type = view.getUint16(cursor + 2, le);
      const count = view.getUint32(cursor + 4, le);
      const valueOffset = view.getUint32(cursor + 8, le);
      tags.set(tag, { tag, type, count, valueOffset, inlineOffset: cursor + 8 });
      cursor += 12;
    }

    const nextIfdOffset = cursor + 4 <= view.byteLength ? view.getUint32(cursor, le) : 0;

    const getFirst = (tag: number, fallback: number): number => {
      const entry = tags.get(tag);
      if (!entry) return fallback;
      const arr = readTagNumbers(view, entry, le);
      return arr.length > 0 ? arr[0] : fallback;
    };

    const getArr = (tag: number): number[] => {
      const entry = tags.get(tag);
      return entry ? readTagNumbers(view, entry, le) : [];
    };

    const width = getFirst(256, 0);
    const height = getFirst(257, 0);
    if (width <= 0 || height <= 0) {
      ifdOffset = nextIfdOffset;
      continue;
    }

    const bitsArr = getArr(258);
    const bitsPerSample = bitsArr.length > 0 ? bitsArr[0] : 8;
    const compression = getFirst(259, 1);
    const photometric = getFirst(262, 1);
    const stripOffsets = getArr(273);
    const samplesPerPixel = getFirst(277, 1);
    const rowsPerStrip = getFirst(278, height);
    const stripByteCounts = getArr(279);
    const sampleFormat = getFirst(339, 1); // 1=uint, 2=int, 3=float
    const predictor = getFirst(317, 1);

    if (stripOffsets.length === 0 || stripByteCounts.length === 0) {
      throw new Error('El TIFF usa mosaicos (tiles) o no contiene StripOffsets.');
    }

    const bytesPerSample = Math.max(1, bitsPerSample / 8);
    const rowBytes = width * samplesPerPixel * bytesPerSample;
    const rawImage = new Uint8Array(rowBytes * height);
    let writeRow = 0;

    for (let s = 0; s < stripOffsets.length; s++) {
      const offset = stripOffsets[s];
      const count = stripByteCounts[s];
      if (offset + count > bytes.byteLength) continue;
      const stripData = bytes.subarray(offset, offset + count);
      const stripRows = Math.min(rowsPerStrip, height - writeRow);
      const expected = stripRows * rowBytes;

      let decoded: Uint8Array;
      if (compression === 1) {
        decoded = stripData;
      } else if (compression === 32773) {
        decoded = decodePackBits(stripData, expected);
      } else if (compression === 8 || compression === 32946) {
        decoded = unzlibSync(stripData);
      } else {
        throw new Error(
          `Compresión TIFF no soportada (código ${compression}). Usa TIFF sin comprimir, PackBits o Deflate.`
        );
      }

      // Horizontal differencing predictor (common with Deflate)
      if (predictor === 2 && (bitsPerSample === 8 || bitsPerSample === 16)) {
        decoded = new Uint8Array(decoded);
        for (let r = 0; r < stripRows; r++) {
          const rStart = r * rowBytes;
          if (bitsPerSample === 8) {
            for (let c = samplesPerPixel; c < rowBytes; c++) {
              decoded[rStart + c] = (decoded[rStart + c] + decoded[rStart + c - samplesPerPixel]) & 0xff;
            }
          }
        }
      }

      const copyLen = Math.min(expected, decoded.length);
      rawImage.set(decoded.subarray(0, copyLen), writeRow * rowBytes);
      writeRow += stripRows;
    }

    const rView = new DataView(rawImage.buffer, rawImage.byteOffset, rawImage.byteLength);
    const pixelCount = width * height;
    const pixels = new Float32Array(pixelCount);
    let rgbPixels: Uint8ClampedArray | undefined;

    if (samplesPerPixel >= 3 && bitsPerSample === 8) {
      rgbPixels = new Uint8ClampedArray(pixelCount * 4);
      for (let i = 0; i < pixelCount; i++) {
        const p = i * samplesPerPixel;
        const r = rawImage[p];
        const g = rawImage[p + 1];
        const b = rawImage[p + 2];
        rgbPixels[i * 4] = r;
        rgbPixels[i * 4 + 1] = g;
        rgbPixels[i * 4 + 2] = b;
        rgbPixels[i * 4 + 3] = 255;
        pixels[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      }
    } else {
      for (let i = 0; i < pixelCount; i++) {
        const p = i * samplesPerPixel * bytesPerSample;
        let v = 0;
        if (bitsPerSample === 8) {
          v = sampleFormat === 2 ? rView.getInt8(p) : rView.getUint8(p);
        } else if (bitsPerSample === 16) {
          v = sampleFormat === 2 ? rView.getInt16(p, le) : rView.getUint16(p, le);
        } else if (bitsPerSample === 32) {
          v =
            sampleFormat === 3
              ? rView.getFloat32(p, le)
              : sampleFormat === 2
              ? rView.getInt32(p, le)
              : rView.getUint32(p, le);
        } else if (bitsPerSample === 64 && sampleFormat === 3) {
          v = rView.getFloat64(p, le);
        }
        pixels[i] = Number.isFinite(v) ? v : 0;
      }

      if (photometric === 0) {
        let minV = Infinity;
        let maxV = -Infinity;
        for (let i = 0; i < pixelCount; i++) {
          if (pixels[i] < minV) minV = pixels[i];
          if (pixels[i] > maxV) maxV = pixels[i];
        }
        const sum = maxV + minV;
        for (let i = 0; i < pixelCount; i++) {
          pixels[i] = sum - pixels[i];
        }
      }
    }

    pages.push({ width, height, bitsPerSample, samplesPerPixel, compression, pixels, rgbPixels });
    ifdOffset = nextIfdOffset;
  }

  return pages;
}

export async function parseTiffFiles(files: File[]): Promise<MedicalVolume[]> {
  const sortedFiles = [...files].sort((a, b) =>
    a.name.localeCompare(b.name, undefined, { numeric: true })
  );

  const allPages: Array<{ fileName: string; page: DecodedTiffPage }> = [];
  for (const file of sortedFiles) {
    const buffer = await file.arrayBuffer();
    const pages = decodeTiffPages(buffer);
    if (pages.length === 0) {
      throw new Error(`No se encontraron páginas válidas en "${file.name}".`);
    }
    for (const p of pages) {
      allPages.push({ fileName: file.name, page: p });
    }
  }

  // Group pages with matching dimensions into 3D stacks
  const groups = new Map<string, Array<{ fileName: string; page: DecodedTiffPage }>>();
  for (const item of allPages) {
    const key = `${item.page.width}x${item.page.height}`;
    const list = groups.get(key) ?? [];
    list.push(item);
    groups.set(key, list);
  }

  const volumes: MedicalVolume[] = [];
  for (const list of groups.values()) {
    const first = list[0];
    const nx = first.page.width;
    const ny = first.page.height;
    const nz = list.length;
    const slicePixels = nx * ny;
    const data = new Float32Array(slicePixels * nz);
    const allRgb = list.every((it) => !!it.page.rgbPixels);
    const rgbData = allRgb ? new Uint8ClampedArray(slicePixels * nz * 4) : undefined;

    for (let z = 0; z < nz; z++) {
      data.set(list[z].page.pixels, z * slicePixels);
      if (rgbData && list[z].page.rgbPixels) {
        rgbData.set(list[z].page.rgbPixels!, z * slicePixels * 4);
      }
    }

    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < data.length; i++) {
      if (data[i] < min) min = data[i];
      if (data[i] > max) max = data[i];
    }
    if (!Number.isFinite(min) || !Number.isFinite(max) || max === min) {
      min = 0;
      max = 1;
    }

    const name =
      sortedFiles.length === 1
        ? first.fileName.replace(/\.(tiff?|tif)$/i, '')
        : `Pila TIFF (${nz} cortes)`;

    const metadata: MetadataEntry[] = [
      { group: 'TIFF', key: 'Archivos', value: `${sortedFiles.length}` },
      { group: 'TIFF', key: 'Páginas / cortes', value: `${nz}` },
      { group: 'TIFF', key: 'Bits por muestra', value: `${first.page.bitsPerSample}` },
      { group: 'TIFF', key: 'Muestras por píxel', value: `${first.page.samplesPerPixel}` },
      { group: 'TIFF', key: 'Compresión', value: first.page.compression === 1 ? 'Sin comprimir' : `Código ${first.page.compression}` },
      { group: 'Geometría', key: 'Dimensiones (X × Y × Z)', value: `${nx} × ${ny} × ${nz}` },
      { group: 'Escala', key: 'Rango real', value: `${min.toFixed(2)} a ${max.toFixed(2)}` },
    ];

    volumes.push({
      id: `tiff-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      name,
      format: 'TIFF',
      modality: nz > 1 ? 'TIFF Stack' : 'TIFF 2D',
      dimensions: [nx, ny, nz],
      spacing: [1, 1, 1],
      data,
      min,
      max,
      defaultWindowWidth: Math.max(1e-3, max - min),
      defaultWindowLevel: (max + min) * 0.5,
      unitLabel: 'int.',
      dataType: first.page.rgbPixels ? 'RGB8' : `${first.page.bitsPerSample}-bit`,
      description: `Imagen TIFF · ${nx}×${ny}×${nz}`,
      metadata,
      rgbData,
    });
  }

  return volumes;
}
