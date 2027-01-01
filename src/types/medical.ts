export type MedicalFormat =
  | 'DICOM'
  | 'NIfTI'
  | 'Analyze'
  | 'MINC'
  | 'TIFF'
  | 'PNG'
  | 'JPG'
  | 'DEMO';

export type Plane = 'axial' | 'sagittal' | 'coronal';

export type ViewLayout = 'quad' | '3d' | 'axial' | 'sagittal' | 'coronal' | 'metadata';

export type RenderMode3D = 'dvr' | 'mip' | 'iso' | 'planes';

export type ColormapId = 'grayscale' | 'bone' | 'viridis' | 'plasma' | 'hot' | 'cool';

export type CursorTool =
  | 'navigate'
  | 'window'
  | 'ruler'
  | 'angle'
  | 'brush'
  | 'eraser'
  | 'regionGrow';

export interface MetadataEntry {
  group: string;
  key: string;
  value: string;
}

export interface MedicalVolume {
  id: string;
  name: string;
  format: MedicalFormat;
  modality: string;
  /** Voxel dimensions [nx, ny, nz] */
  dimensions: [number, number, number];
  /** Physical voxel spacing in mm [sx, sy, sz] */
  spacing: [number, number, number];
  /** Flattened voxel array indexed as z * (nx * ny) + y * nx + x */
  data: Float32Array;
  min: number;
  max: number;
  defaultWindowWidth: number;
  defaultWindowLevel: number;
  unitLabel: string;
  dataType: string;
  description?: string;
  metadata: MetadataEntry[];
  /** Optional RGB flag for 2D/3D color images (stored interleaved separately if present) */
  rgbData?: Uint8ClampedArray;
  /** Optional initial segmentation mask preloaded with demos */
  initialMask?: Uint8Array;
  initialLabels?: SegmentationLabel[];
}

export interface SegmentationLabel {
  id: number;
  name: string;
  color: string; // hex string e.g. #06B6D4
  visible: boolean;
}

export interface LabelStats {
  labelId: number;
  voxelCount: number;
  volumeMm3: number;
  volumeCm3: number;
  minIntensity: number;
  maxIntensity: number;
  meanIntensity: number;
}

export interface Point2D {
  /** Slice voxel column */
  u: number;
  /** Slice voxel row */
  v: number;
}

export interface Measurement {
  id: string;
  type: 'ruler' | 'angle';
  plane: Plane;
  sliceIndex: number;
  points: Point2D[];
  valueLabel: string;
}

export interface WindowPreset {
  id: string;
  label: string;
  windowWidth: number;
  windowLevel: number;
}

export interface ClippingState {
  axial: [number, number]; // normalized 0..1
  sagittal: [number, number]; // normalized 0..1
  coronal: [number, number]; // normalized 0..1
}

export interface ParseResult {
  volumes: MedicalVolume[];
  warnings: string[];
  errors: string[];
}
