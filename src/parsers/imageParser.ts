import type { MedicalFormat, MedicalVolume, MetadataEntry } from '../types/medical';

interface LoadedImageSlice {
  fileName: string;
  format: MedicalFormat;
  width: number;
  height: number;
  pixels: Float32Array;
  rgbPixels: Uint8ClampedArray;
  fileSize: number;
}

async function decodeImageFile(file: File): Promise<LoadedImageSlice> {
  const bitmap = await createImageBitmap(file);
  const canvas = document.createElement('canvas');
  // Limit huge photos for smooth interactive 3D/segmentation while preserving detail
  const maxDim = 512;
  const scale = Math.min(1, maxDim / Math.max(bitmap.width, bitmap.height));
  const width = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error(`No se pudo inicializar Canvas 2D para "${file.name}".`);
  }
  ctx.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  const imageData = ctx.getImageData(0, 0, width, height);
  const rgba = imageData.data;
  const count = width * height;
  const pixels = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const r = rgba[i * 4];
    const g = rgba[i * 4 + 1];
    const b = rgba[i * 4 + 2];
    pixels[i] = 0.299 * r + 0.587 * g + 0.114 * b;
  }

  const ext = file.name.toLowerCase();
  const format: MedicalFormat = ext.endsWith('.png') ? 'PNG' : 'JPG';

  return {
    fileName: file.name,
    format,
    width,
    height,
    pixels,
    rgbPixels: rgba,
    fileSize: file.size,
  };
}

export async function parseImageFiles(files: File[]): Promise<MedicalVolume[]> {
  const sorted = [...files].sort((a, b) =>
    a.name.localeCompare(b.name, undefined, { numeric: true })
  );

  const slices: LoadedImageSlice[] = [];
  for (const file of sorted) {
    slices.push(await decodeImageFile(file));
  }

  if (slices.length === 0) return [];

  // Use first image dimensions as target for stacking
  const first = slices[0];
  const nx = first.width;
  const ny = first.height;
  const nz = slices.length;
  const slicePixels = nx * ny;
  const data = new Float32Array(slicePixels * nz);
  const rgbData = new Uint8ClampedArray(slicePixels * nz * 4);

  for (let z = 0; z < nz; z++) {
    const s = slices[z];
    if (s.width === nx && s.height === ny) {
      data.set(s.pixels, z * slicePixels);
      rgbData.set(s.rgbPixels, z * slicePixels * 4);
    } else {
      // Nearest resample to first slice dims for coherent stack
      for (let y = 0; y < ny; y++) {
        const sy = Math.min(s.height - 1, Math.floor((y / ny) * s.height));
        for (let x = 0; x < nx; x++) {
          const sx = Math.min(s.width - 1, Math.floor((x / nx) * s.width));
          const srcIdx = sy * s.width + sx;
          const dstIdx = z * slicePixels + y * nx + x;
          data[dstIdx] = s.pixels[srcIdx];
          rgbData[dstIdx * 4] = s.rgbPixels[srcIdx * 4];
          rgbData[dstIdx * 4 + 1] = s.rgbPixels[srcIdx * 4 + 1];
          rgbData[dstIdx * 4 + 2] = s.rgbPixels[srcIdx * 4 + 2];
          rgbData[dstIdx * 4 + 3] = 255;
        }
      }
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
    max = 255;
  }

  const name =
    nz === 1
      ? first.fileName.replace(/\.(png|jpe?g|webp|bmp)$/i, '')
      : `Serie ${first.format} (${nz} imágenes)`;

  const metadata: MetadataEntry[] = [
    { group: 'Imagen', key: 'Formato', value: first.format },
    { group: 'Imagen', key: 'Archivo(s)', value: nz === 1 ? first.fileName : `${nz} archivos apilados` },
    { group: 'Imagen', key: 'Tamaño total', value: `${(slices.reduce((a, b) => a + b.fileSize, 0) / 1024).toFixed(1)} KB` },
    { group: 'Geometría', key: 'Dimensiones (X × Y × Z)', value: `${nx} × ${ny} × ${nz}` },
    { group: 'Escala', key: 'Rango luminancia', value: `${min.toFixed(0)} a ${max.toFixed(0)}` },
  ];

  return [
    {
      id: `img-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      name,
      format: first.format,
      modality: nz > 1 ? `Serie ${first.format}` : `Imagen ${first.format}`,
      dimensions: [nx, ny, nz],
      spacing: [1, 1, 1],
      data,
      min,
      max,
      defaultWindowWidth: 255,
      defaultWindowLevel: 127.5,
      unitLabel: 'lum.',
      dataType: 'RGB8 / Luminancia',
      description: `Imagen ${first.format} · ${nx}×${ny}×${nz}`,
      metadata,
      rgbData,
    },
  ];
}
