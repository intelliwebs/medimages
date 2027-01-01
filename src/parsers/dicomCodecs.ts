import initOpenJPEGWasm, {
  type OpenJpegModule,
} from '@cornerstonejs/codec-openjpeg/decodewasmjs';
import openJpegWasmUrl from '@cornerstonejs/codec-openjpeg/decodewasm?url';
import { Decoder as JpegLosslessDecoder } from 'jpeg-lossless-decoder-js';

let openJpegPromise: Promise<OpenJpegModule> | null = null;

async function getOpenJpegModule(): Promise<OpenJpegModule> {
  if (!openJpegPromise) {
    openJpegPromise = (async () => {
      try {
        const res = await fetch(openJpegWasmUrl);
        if (res.ok) {
          const wasmBinary = await res.arrayBuffer();
          return await initOpenJPEGWasm({ wasmBinary });
        }
        return await initOpenJPEGWasm({
          locateFile: () => openJpegWasmUrl,
        });
      } catch {
        // Fallback to pure-JS build if WASM fails to instantiate
        const jsMod = await import('@cornerstonejs/codec-openjpeg/decode');
        const factory = jsMod.default ?? (jsMod as unknown as () => Promise<OpenJpegModule>);
        return await factory();
      }
    })();
  }
  return openJpegPromise;
}

export interface DecodedFrame {
  pixels: Float32Array;
  rgbPixels?: Uint8ClampedArray;
}

function decodeRleLossless(
  frameBytes: Uint8Array,
  rows: number,
  cols: number,
  bitsAllocated: number,
  pixelRep: number,
  samplesPerPixel: number,
  slope: number,
  intercept: number
): DecodedFrame {
  const view = new DataView(frameBytes.buffer, frameBytes.byteOffset, frameBytes.byteLength);
  const numSegments = view.getUint32(0, true);
  const offsets: number[] = [];
  for (let i = 0; i < numSegments; i++) {
    offsets.push(view.getUint32(4 + i * 4, true));
  }

  const pixelCount = rows * cols;
  const bytesPerSample = Math.max(1, bitsAllocated / 8);
  const segments: Uint8Array[] = [];

  for (let s = 0; s < numSegments; s++) {
    const start = offsets[s];
    const end = s + 1 < numSegments ? offsets[s + 1] : frameBytes.byteLength;
    const out = new Uint8Array(pixelCount);
    let sp = start;
    let dp = 0;
    while (sp < end && dp < pixelCount) {
      let n = frameBytes[sp++];
      if (n >= 128) n -= 256;
      if (n >= 0 && n <= 127) {
        const count = n + 1;
        for (let k = 0; k < count && sp < end && dp < pixelCount; k++) {
          out[dp++] = frameBytes[sp++];
        }
      } else if (n >= -127 && n <= -1) {
        const count = 1 - n;
        const val = sp < end ? frameBytes[sp++] : 0;
        for (let k = 0; k < count && dp < pixelCount; k++) {
          out[dp++] = val;
        }
      }
    }
    segments.push(out);
  }

  const pixels = new Float32Array(pixelCount);
  if (samplesPerPixel === 3 && segments.length >= 3) {
    const rgbPixels = new Uint8ClampedArray(pixelCount * 4);
    for (let i = 0; i < pixelCount; i++) {
      const r = segments[0][i];
      const g = segments[1][i];
      const b = segments[2][i];
      rgbPixels[i * 4] = r;
      rgbPixels[i * 4 + 1] = g;
      rgbPixels[i * 4 + 2] = b;
      rgbPixels[i * 4 + 3] = 255;
      pixels[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    }
    return { pixels, rgbPixels };
  }

  if (bytesPerSample === 2 && segments.length >= 2) {
    const highSeg = segments[0];
    const lowSeg = segments[1];
    for (let i = 0; i < pixelCount; i++) {
      let val = (highSeg[i] << 8) | lowSeg[i];
      if (pixelRep === 1 && val >= 32768) val -= 65536;
      pixels[i] = val * slope + intercept;
    }
  } else if (segments.length >= 1) {
    const seg = segments[0];
    for (let i = 0; i < pixelCount; i++) {
      let val = seg[i];
      if (pixelRep === 1 && val >= 128) val -= 256;
      pixels[i] = val * slope + intercept;
    }
  }

  return { pixels };
}

async function decodeJpeg2000(
  frameBytes: Uint8Array,
  rows: number,
  cols: number,
  pixelRep: number,
  slope: number,
  intercept: number
): Promise<DecodedFrame> {
  const openjpeg = await getOpenJpegModule();
  const decoder = new openjpeg.J2KDecoder();
  try {
    const encodedBuffer = decoder.getEncodedBuffer(frameBytes.byteLength);
    encodedBuffer.set(frameBytes);
    decoder.decode();

    const frameInfo = decoder.getFrameInfo();
    const rawDecoded = decoder.getDecodedBuffer();
    const numComp = frameInfo.componentCount || 1;
    const isSigned = frameInfo.isSigned || pixelRep === 1;
    const bits = frameInfo.bitsPerSample || 16;
    const w = frameInfo.width || cols;
    const h = frameInfo.height || rows;
    const pixelCount = Math.min(rows * cols, w * h);
    const pixels = new Float32Array(rows * cols);

    if (numComp >= 3 && bits <= 8) {
      const rgbPixels = new Uint8ClampedArray(rows * cols * 4);
      for (let i = 0; i < pixelCount; i++) {
        const r = rawDecoded[i * numComp];
        const g = rawDecoded[i * numComp + 1];
        const b = rawDecoded[i * numComp + 2];
        rgbPixels[i * 4] = r;
        rgbPixels[i * 4 + 1] = g;
        rgbPixels[i * 4 + 2] = b;
        rgbPixels[i * 4 + 3] = 255;
        pixels[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      }
      return { pixels, rgbPixels };
    }

    if (bits <= 8) {
      const view = isSigned
        ? new Int8Array(rawDecoded.buffer, rawDecoded.byteOffset, rawDecoded.byteLength)
        : rawDecoded;
      for (let i = 0; i < pixelCount; i++) {
        pixels[i] = view[i] * slope + intercept;
      }
    } else {
      // Ensure aligned copy for Int16Array/Uint16Array view
      const aligned = new Uint8Array(rawDecoded.byteLength);
      aligned.set(rawDecoded);
      const view = isSigned
        ? new Int16Array(aligned.buffer)
        : new Uint16Array(aligned.buffer);
      const maxLen = Math.min(pixelCount, view.length);
      for (let i = 0; i < maxLen; i++) {
        pixels[i] = view[i] * slope + intercept;
      }
    }

    return { pixels };
  } finally {
    decoder.delete?.();
  }
}

function decodeJpegLossless(
  frameBytes: Uint8Array,
  rows: number,
  cols: number,
  bitsAllocated: number,
  pixelRep: number,
  slope: number,
  intercept: number
): DecodedFrame {
  const decoder = new JpegLosslessDecoder();
  const outputBytes = bitsAllocated > 8 ? 2 : 1;
  const copy = new Uint8Array(frameBytes.byteLength);
  copy.set(frameBytes);
  const decoded = decoder.decode(copy.buffer, 0, copy.byteLength, outputBytes);
  const pixelCount = rows * cols;
  const pixels = new Float32Array(pixelCount);

  if (outputBytes === 2) {
    const view =
      pixelRep === 1 ? new Int16Array(decoded) : new Uint16Array(decoded);
    const maxLen = Math.min(pixelCount, view.length);
    for (let i = 0; i < maxLen; i++) {
      pixels[i] = view[i] * slope + intercept;
    }
  } else {
    const view =
      pixelRep === 1 ? new Int8Array(decoded) : new Uint8Array(decoded);
    const maxLen = Math.min(pixelCount, view.length);
    for (let i = 0; i < maxLen; i++) {
      pixels[i] = view[i] * slope + intercept;
    }
  }

  return { pixels };
}

async function decodeJpegBaseline(
  frameBytes: Uint8Array,
  rows: number,
  cols: number,
  samplesPerPixel: number,
  slope: number,
  intercept: number
): Promise<DecodedFrame> {
  const copy = new Uint8Array(frameBytes.byteLength);
  copy.set(frameBytes);
  const blob = new Blob([copy], { type: 'image/jpeg' });
  const bitmap = await createImageBitmap(blob);
  const canvas = document.createElement('canvas');
  canvas.width = cols;
  canvas.height = rows;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('No se pudo inicializar Canvas para JPEG.');
  ctx.drawImage(bitmap, 0, 0, cols, rows);
  bitmap.close();
  const rgba = ctx.getImageData(0, 0, cols, rows).data;
  const pixelCount = rows * cols;
  const pixels = new Float32Array(pixelCount);

  if (samplesPerPixel >= 3) {
    for (let i = 0; i < pixelCount; i++) {
      pixels[i] = 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2];
    }
    return { pixels, rgbPixels: rgba };
  }

  for (let i = 0; i < pixelCount; i++) {
    pixels[i] = rgba[i * 4] * slope + intercept;
  }
  return { pixels };
}

export async function decodeEncapsulatedDicomFrame(
  transferSyntax: string,
  frameBytes: Uint8Array,
  rows: number,
  cols: number,
  bitsAllocated: number,
  pixelRep: number,
  samplesPerPixel: number,
  slope: number,
  intercept: number
): Promise<DecodedFrame> {
  switch (transferSyntax) {
    case '1.2.840.10008.1.2.4.90': // JPEG 2000 Lossless
    case '1.2.840.10008.1.2.4.91': // JPEG 2000 Lossy
      return decodeJpeg2000(frameBytes, rows, cols, pixelRep, slope, intercept);

    case '1.2.840.10008.1.2.4.57': // JPEG Lossless, Non-Hierarchical
    case '1.2.840.10008.1.2.4.70': // JPEG Lossless, First-Order Prediction
      return decodeJpegLossless(frameBytes, rows, cols, bitsAllocated, pixelRep, slope, intercept);

    case '1.2.840.10008.1.2.4.50': // JPEG Baseline (Process 1)
    case '1.2.840.10008.1.2.4.51': // JPEG Extended (Process 2 & 4)
      return decodeJpegBaseline(frameBytes, rows, cols, samplesPerPixel, slope, intercept);

    case '1.2.840.10008.1.2.5': // RLE Lossless
      return decodeRleLossless(
        frameBytes,
        rows,
        cols,
        bitsAllocated,
        pixelRep,
        samplesPerPixel,
        slope,
        intercept
      );

    default:
      throw new Error(
        `Transfer Syntax DICOM comprimida no soportada (${transferSyntax || 'desconocida'}). Soportadas: Sin comprimir, JPEG 2000 (.90/.91), JPEG Lossless (.57/.70), JPEG Baseline (.50/.51) y RLE (.5).`
      );
  }
}
