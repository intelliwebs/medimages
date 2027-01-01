import type { ColormapId, WindowPreset } from '../types/medical';

export interface ColormapDefinition {
  id: ColormapId;
  label: string;
  lut: Uint8ClampedArray; // 256 * 4 RGBA
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function buildLutFromStops(stops: Array<[number, number, number, number]>): Uint8ClampedArray {
  const lut = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let j = 0; j < stops.length - 1; j++) {
      if (t >= stops[j][0] && t <= stops[j + 1][0]) {
        s0 = stops[j];
        s1 = stops[j + 1];
        break;
      }
    }
    const span = s1[0] - s0[0];
    const localT = span > 0 ? (t - s0[0]) / span : 0;
    lut[i * 4] = Math.round(lerp(s0[1], s1[1], localT));
    lut[i * 4 + 1] = Math.round(lerp(s0[2], s1[2], localT));
    lut[i * 4 + 2] = Math.round(lerp(s0[3], s1[3], localT));
    lut[i * 4 + 3] = 255;
  }
  return lut;
}

const GRAYSCALE_LUT = buildLutFromStops([
  [0, 0, 0, 0],
  [1, 255, 255, 255],
]);

const BONE_LUT = buildLutFromStops([
  [0.0, 0, 0, 0],
  [0.375, 84, 84, 116],
  [0.75, 168, 199, 199],
  [1.0, 255, 255, 255],
]);

const VIRIDIS_LUT = buildLutFromStops([
  [0.0, 68, 1, 84],
  [0.25, 59, 82, 139],
  [0.5, 33, 145, 140],
  [0.75, 94, 201, 98],
  [1.0, 253, 231, 37],
]);

const PLASMA_LUT = buildLutFromStops([
  [0.0, 13, 8, 135],
  [0.25, 126, 3, 168],
  [0.5, 204, 71, 120],
  [0.75, 248, 149, 64],
  [1.0, 240, 249, 33],
]);

const HOT_LUT = buildLutFromStops([
  [0.0, 0, 0, 0],
  [0.35, 190, 0, 0],
  [0.7, 255, 180, 0],
  [1.0, 255, 255, 255],
]);

const COOL_LUT = buildLutFromStops([
  [0.0, 0, 10, 26],
  [0.4, 6, 110, 175],
  [0.75, 34, 211, 238],
  [1.0, 240, 253, 255],
]);

export const COLORMAPS: Record<ColormapId, ColormapDefinition> = {
  grayscale: { id: 'grayscale', label: 'Gris clínico', lut: GRAYSCALE_LUT },
  bone: { id: 'bone', label: 'Hueso', lut: BONE_LUT },
  viridis: { id: 'viridis', label: 'Viridis', lut: VIRIDIS_LUT },
  plasma: { id: 'plasma', label: 'Plasma', lut: PLASMA_LUT },
  hot: { id: 'hot', label: 'Térmico', lut: HOT_LUT },
  cool: { id: 'cool', label: 'Cian médico', lut: COOL_LUT },
};

export const COLORMAP_LIST: ColormapDefinition[] = Object.values(COLORMAPS);

export const CLINICAL_WINDOW_PRESETS: WindowPreset[] = [
  { id: 'brain', label: 'Cerebro TC', windowWidth: 80, windowLevel: 40 },
  { id: 'subdural', label: 'Subdural', windowWidth: 200, windowLevel: 75 },
  { id: 'bone', label: 'Hueso', windowWidth: 2000, windowLevel: 500 },
  { id: 'lung', label: 'Pulmón', windowWidth: 1500, windowLevel: -600 },
  { id: 'soft', label: 'Tejido blando', windowWidth: 400, windowLevel: 50 },
  { id: 'abdomen', label: 'Abdomen', windowWidth: 350, windowLevel: 45 },
];

export function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  if (clean.length !== 6) return [6, 182, 212];
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return [
    Number.isFinite(r) ? r : 6,
    Number.isFinite(g) ? g : 182,
    Number.isFinite(b) ? b : 212,
  ];
}
