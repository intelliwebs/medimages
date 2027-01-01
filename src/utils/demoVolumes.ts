import type { MedicalVolume, SegmentationLabel } from '../types/medical';

function hash3(x: number, y: number, z: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7 + z * 74.7) * 43758.5453123;
  return s - Math.floor(s);
}

function smoothNoise3(x: number, y: number, z: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fy = y - iy;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);

  const n000 = hash3(ix, iy, iz);
  const n100 = hash3(ix + 1, iy, iz);
  const n010 = hash3(ix, iy + 1, iz);
  const n110 = hash3(ix + 1, iy + 1, iz);
  const n001 = hash3(ix, iy, iz + 1);
  const n101 = hash3(ix + 1, iy, iz + 1);
  const n011 = hash3(ix, iy + 1, iz + 1);
  const n111 = hash3(ix + 1, iy + 1, iz + 1);

  const nx00 = n000 + (n100 - n000) * ux;
  const nx10 = n010 + (n110 - n010) * ux;
  const nx01 = n001 + (n101 - n001) * ux;
  const nx11 = n011 + (n111 - n011) * ux;
  const nxy0 = nx00 + (nx10 - nx00) * uy;
  const nxy1 = nx01 + (nx11 - nx01) * uy;
  return nxy0 + (nxy1 - nxy0) * uz;
}

function fbm3(x: number, y: number, z: number): number {
  let val = 0;
  let amp = 0.5;
  let freq = 1;
  for (let i = 0; i < 3; i++) {
    val += amp * smoothNoise3(x * freq, y * freq, z * freq);
    freq *= 2.02;
    amp *= 0.5;
  }
  return val;
}

function ellipsoid(
  x: number,
  y: number,
  z: number,
  cx: number,
  cy: number,
  cz: number,
  rx: number,
  ry: number,
  rz: number
): number {
  const dx = (x - cx) / rx;
  const dy = (y - cy) / ry;
  const dz = (z - cz) / rz;
  return dx * dx + dy * dy + dz * dz;
}

export function createBrainMriDemo(): MedicalVolume {
  const nx = 112;
  const ny = 112;
  const nz = 84;
  const data = new Float32Array(nx * ny * nz);
  const mask = new Uint8Array(nx * ny * nz);

  for (let z = 0; z < nz; z++) {
    const pz = (z / (nz - 1)) * 2 - 1;
    for (let y = 0; y < ny; y++) {
      const py = (y / (ny - 1)) * 2 - 1;
      for (let x = 0; x < nx; x++) {
        const px = (x / (nx - 1)) * 2 - 1;
        const idx = z * nx * ny + y * nx + x;

        const rHead = ellipsoid(px, py, pz, 0, -0.02, -0.06, 0.72, 0.84, 0.86);
        const rInner = ellipsoid(px, py, pz, 0, -0.01, -0.02, 0.61, 0.72, 0.72);
        const rBrain = ellipsoid(px, py, pz, 0, -0.02, 0.04, 0.56, 0.67, 0.64);
        const rCereb = ellipsoid(px, py, pz, 0, 0.34, -0.44, 0.36, 0.23, 0.22);
        const rStem = ellipsoid(px, py, pz, 0, 0.14, -0.58, 0.12, 0.13, 0.35);

        let val = 8 + hash3(x, y, z) * 14; // background noise

        // Scalp / soft tissue ring
        if (rHead < 1.0 && rInner >= 1.0) {
          val = 360 + fbm3(px * 5, py * 5, pz * 5) * 90;
          if (rHead < 0.87 && rInner >= 1.05) {
            val = 95; // diploe/cortical bone dark in T1
          }
        }

        // CSF space
        if (rInner < 1.0) {
          val = 120;
        }

        // Brain parenchyma with cortical folds (gyri/sulci)
        const inCerebrum = rBrain < 1.0 && (pz > -0.32 || py < 0.12);
        const inCerebellum = rCereb < 1.0;
        const inStem = rStem < 1.0 && pz < -0.15;

        if (inCerebrum || inCerebellum || inStem) {
          const fold = fbm3(px * 6.5 + 3.1, py * 6.5 + 1.4, pz * 6.5 + 7.2);
          const ridge = Math.sin(px * 18 + fold * 7.5) * Math.cos(py * 16 + fold * 6.2);
          const sulci = Math.max(0, Math.min(1, ridge * 0.5 + 0.5));

          // Interhemispheric fissure
          const fissure = Math.abs(px) < 0.032 && pz > -0.22 && rBrain < 0.96;

          if (inCerebrum) {
            const distCore = ellipsoid(px, py, pz, 0, -0.02, 0.04, 0.43, 0.53, 0.49);
            if (fissure) {
              val = 115;
            } else if (distCore < 1.0 - sulci * 0.16) {
              // White matter (bright in T1)
              val = 690 + fold * 110;
              if (distCore < 0.72) {
                mask[idx] = 2; // Pre-seeded label 2: materia blanca
              }
            } else if (rBrain < 0.96 - (1 - sulci) * 0.09) {
              // Gray matter cortex
              val = 460 + fold * 60;
            } else {
              // Sulcal CSF
              val = 135;
            }

            // Lateral ventricles (butterfly shape)
            const vLeft = ellipsoid(px, py, pz, -0.11, -0.02, 0.06, 0.085, 0.25, 0.14);
            const vRight = ellipsoid(px, py, pz, 0.11, -0.02, 0.06, 0.085, 0.25, 0.14);
            if (vLeft < 1.0 || vRight < 1.0) {
              val = 95 + hash3(x, y, z) * 20;
              mask[idx] = 0;
            }

            // Focal hyperintense lesion (T1 contrast-enhanced) in right frontal-parietal lobe
            const rLesion = ellipsoid(
              px,
              py,
              pz,
              0.24 + (fold - 0.5) * 0.04,
              -0.16 + (fold - 0.5) * 0.03,
              0.14,
              0.13,
              0.14,
              0.12
            );
            if (rLesion < 1.0) {
              val = 910 + (1 - rLesion) * 140 + hash3(x, y, z) * 35;
              mask[idx] = 1; // Pre-seeded label 1: lesión focal
            }
          } else if (inCerebellum) {
            const folia = Math.sin(pz * 36 + py * 12) * 0.5 + 0.5;
            val = 430 + folia * 210;
          } else if (inStem) {
            val = 580 + fold * 70;
          }
        }

        // Eyes / orbits
        const eyeL = ellipsoid(px, py, pz, -0.22, -0.62, -0.34, 0.11, 0.11, 0.11);
        const eyeR = ellipsoid(px, py, pz, 0.22, -0.62, -0.34, 0.11, 0.11, 0.11);
        if (eyeL < 1.0 || eyeR < 1.0) {
          val = 190 + (1 - Math.min(eyeL, eyeR)) * 90;
        }

        data[idx] = val;
      }
    }
  }

  const initialLabels: SegmentationLabel[] = [
    { id: 1, name: 'Lesión focal', color: '#F43F5E', visible: true },
    { id: 2, name: 'Sustancia blanca', color: '#06B6D4', visible: false },
  ];

  return {
    id: 'demo-mri-brain',
    name: 'RM Cerebral T1 (Demo)',
    format: 'DEMO',
    modality: 'MR',
    dimensions: [nx, ny, nz],
    spacing: [1.4, 1.4, 1.6],
    data,
    min: 0,
    max: 1100,
    defaultWindowWidth: 820,
    defaultWindowLevel: 440,
    unitLabel: 'int.',
    dataType: 'Float32 (sintético)',
    description: 'Resonancia cerebral T1 sintética con lesión focal presegmentada para probar MPR, DVR y exportación 3D.',
    initialMask: mask,
    initialLabels,
    metadata: [
      { group: 'Estudio', key: 'Origen', value: 'Fantom anatómico procedural (sin datos de paciente)' },
      { group: 'Estudio', key: 'Modalidad', value: 'MR — T1 MPRAGE con contraste' },
      { group: 'Geometría', key: 'Dimensiones', value: `${nx} × ${ny} × ${nz}` },
      { group: 'Geometría', key: 'Espaciado vóxel', value: '1.40 × 1.40 × 1.60 mm' },
      { group: 'Segmentación', key: 'Etiquetas iniciales', value: 'Lesión focal (visible) · Sustancia blanca (oculta)' },
    ],
  };
}

export function createHeadCtDemo(): MedicalVolume {
  const nx = 112;
  const ny = 112;
  const nz = 80;
  const data = new Float32Array(nx * ny * nz);
  const mask = new Uint8Array(nx * ny * nz);

  for (let z = 0; z < nz; z++) {
    const pz = (z / (nz - 1)) * 2 - 1;
    for (let y = 0; y < ny; y++) {
      const py = (y / (ny - 1)) * 2 - 1;
      for (let x = 0; x < nx; x++) {
        const px = (x / (nx - 1)) * 2 - 1;
        const idx = z * nx * ny + y * nx + x;

        let hu = -1000; // air

        const rOuter = ellipsoid(px, py, pz, 0, -0.02, -0.04, 0.74, 0.86, 0.88);
        const rSkullOut = ellipsoid(px, py, pz, 0, -0.01, -0.02, 0.67, 0.78, 0.78);
        const rSkullIn = ellipsoid(px, py, pz, 0, -0.01, -0.02, 0.59, 0.7, 0.7);
        const rJaw = ellipsoid(px, py, pz, 0, -0.45, -0.58, 0.36, 0.28, 0.24);
        const rJawIn = ellipsoid(px, py, pz, 0, -0.42, -0.56, 0.28, 0.22, 0.2);

        if (rOuter < 1.0) {
          hu = 45 + (hash3(x, y, z) - 0.5) * 14; // skin / scalp soft tissue
        }

        // Dense cranial bone (HU 850..1450)
        if ((rSkullOut < 1.0 && rSkullIn >= 1.0) || (rJaw < 1.0 && rJawIn >= 1.0 && pz < -0.35)) {
          const n = fbm3(px * 6, py * 6, pz * 6);
          hu = 950 + n * 480;
          mask[idx] = 1;
        }

        // Sinus air cavities
        const sinusL = ellipsoid(px, py, pz, -0.14, -0.56, -0.36, 0.1, 0.12, 0.1);
        const sinusR = ellipsoid(px, py, pz, 0.14, -0.56, -0.36, 0.1, 0.12, 0.1);
        if (sinusL < 1.0 || sinusR < 1.0) {
          hu = -960;
          mask[idx] = 0;
        }

        // Brain tissue (HU 28..42)
        if (rSkullIn < 1.0) {
          const fold = fbm3(px * 7, py * 7, pz * 7);
          hu = 32 + fold * 14 + (hash3(x, y, z) - 0.5) * 6;

          const vL = ellipsoid(px, py, pz, -0.1, -0.02, 0.06, 0.075, 0.24, 0.13);
          const vR = ellipsoid(px, py, pz, 0.1, -0.02, 0.06, 0.075, 0.24, 0.13);
          if (vL < 1.0 || vR < 1.0) {
            hu = 4 + hash3(x, y, z) * 4; // CSF
          }

          // Small acute hemorrhage / calcification spot
          const hem = ellipsoid(px, py, pz, -0.22, 0.06, 0.12, 0.09, 0.1, 0.09);
          if (hem < 1.0) {
            hu = 72 + (1 - hem) * 18;
          }
        }

        data[idx] = hu;
      }
    }
  }

  return {
    id: 'demo-ct-head',
    name: 'TC Craneal HU (Demo)',
    format: 'DEMO',
    modality: 'CT',
    dimensions: [nx, ny, nz],
    spacing: [1.5, 1.5, 1.8],
    data,
    min: -1000,
    max: 1500,
    defaultWindowWidth: 2000,
    defaultWindowLevel: 500,
    unitLabel: 'HU',
    dataType: 'Float32 (HU sintético)',
    description: 'Tomografía craneal calibrada en Unidades Hounsfield (HU) ideal para pruebas de ventana Ósea y Cerebro.',
    initialMask: mask,
    initialLabels: [{ id: 1, name: 'Cráneo óseo', color: '#F59E0B', visible: false }],
    metadata: [
      { group: 'Estudio', key: 'Origen', value: 'Fantom TC craneal calibrado en HU' },
      { group: 'Estudio', key: 'Modalidad', value: 'CT — Helicoidal' },
      { group: 'Geometría', key: 'Dimensiones', value: `${nx} × ${ny} × ${nz}` },
      { group: 'Geometría', key: 'Espaciado vóxel', value: '1.50 × 1.50 × 1.80 mm' },
      { group: 'Calibración', key: 'Unidades', value: 'Hounsfield Units (HU)' },
    ],
  };
}

export function createAbdomenCtDemo(): MedicalVolume {
  const nx = 112;
  const ny = 112;
  const nz = 68;
  const data = new Float32Array(nx * ny * nz);
  const mask = new Uint8Array(nx * ny * nz);

  for (let z = 0; z < nz; z++) {
    const pz = (z / (nz - 1)) * 2 - 1;
    for (let y = 0; y < ny; y++) {
      const py = (y / (ny - 1)) * 2 - 1;
      for (let x = 0; x < nx; x++) {
        const px = (x / (nx - 1)) * 2 - 1;
        const idx = z * nx * ny + y * nx + x;
        let hu = -1000;

        const body = ellipsoid(px, py, pz * 0.35, 0, 0, 0, 0.84, 0.64, 1.0);
        if (body < 1.0) {
          hu = -95 + fbm3(px * 5, py * 5, pz * 5) * 35; // subcutaneous fat
        }
        const cavity = ellipsoid(px, py, pz * 0.35, 0, 0.02, 0, 0.72, 0.52, 1.0);
        if (cavity < 1.0) {
          hu = 32 + (hash3(x, y, z) - 0.5) * 12; // soft tissue
        }

        // Spine vertebra
        const spine = ellipsoid(px, py, pz * 0.1, 0, 0.36, 0, 0.14, 0.12, 1.0);
        const canal = ellipsoid(px, py, pz * 0.1, 0, 0.36, 0, 0.055, 0.048, 1.0);
        if (spine < 1.0 && canal >= 1.0) {
          const seg = Math.sin(pz * 18) > -0.65;
          if (seg) hu = 780 + hash3(x, y, z) * 180;
        }

        // Aorta
        const aorta = ellipsoid(px, py, pz * 0.1, 0.04, 0.21, 0, 0.055, 0.055, 1.0);
        if (aorta < 1.0) hu = 195 + hash3(x, y, z) * 20;

        // Liver (anatomical right = viewer left)
        const liver = ellipsoid(px, py, pz, -0.26, -0.06, 0.12, 0.36, 0.32, 0.58);
        if (liver < 1.0) {
          hu = 105 + fbm3(px * 6, py * 6, pz * 6) * 25;
          mask[idx] = 1;
        }

        // Hepatic cyst inside liver
        const cyst = ellipsoid(px, py, pz, -0.32, -0.1, 0.22, 0.09, 0.085, 0.12);
        if (cyst < 1.0) {
          hu = 12;
          mask[idx] = 2;
        }

        // Spleen
        const spleen = ellipsoid(px, py, pz, 0.42, 0.06, 0.08, 0.18, 0.22, 0.42);
        if (spleen < 1.0) hu = 120 + hash3(x, y, z) * 15;

        // Kidneys
        const kidL = ellipsoid(px, py, pz, -0.24, 0.26, -0.22, 0.12, 0.11, 0.28);
        const kidR = ellipsoid(px, py, pz, 0.26, 0.26, -0.18, 0.12, 0.11, 0.28);
        if (kidL < 1.0 || kidR < 1.0) hu = 145 + hash3(x, y, z) * 18;

        // Stomach gas pocket
        const stomach = ellipsoid(px, py, pz, 0.18, -0.18, 0.18, 0.18, 0.15, 0.3);
        if (stomach < 1.0) hu = -780;

        data[idx] = hu;
      }
    }
  }

  return {
    id: 'demo-ct-abdomen',
    name: 'Fantom Abdominal TC (Demo)',
    format: 'DEMO',
    modality: 'CT',
    dimensions: [nx, ny, nz],
    spacing: [2.0, 2.0, 2.5],
    data,
    min: -1000,
    max: 1000,
    defaultWindowWidth: 380,
    defaultWindowLevel: 45,
    unitLabel: 'HU',
    dataType: 'Float32 (HU sintético)',
    description: 'Fantom abdominal con hígado, quiste hepático, riñones, bazo, aorta y columna vertebral.',
    initialMask: mask,
    initialLabels: [
      { id: 1, name: 'Hígado', color: '#10B981', visible: true },
      { id: 2, name: 'Quiste hepático', color: '#06B6D4', visible: true },
    ],
    metadata: [
      { group: 'Estudio', key: 'Origen', value: 'Fantom abdominal sintético con contraste' },
      { group: 'Estudio', key: 'Modalidad', value: 'CT — Abdomen con contraste IV' },
      { group: 'Geometría', key: 'Dimensiones', value: `${nx} × ${ny} × ${nz}` },
      { group: 'Geometría', key: 'Espaciado vóxel', value: '2.00 × 2.00 × 2.50 mm' },
    ],
  };
}

export function getInitialDemoVolumes(): MedicalVolume[] {
  return [createBrainMriDemo(), createHeadCtDemo(), createAbdomenCtDemo()];
}
