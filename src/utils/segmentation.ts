import type { LabelStats, MedicalVolume, Plane } from '../types/medical';

export function getVoxelIndex(
  nx: number,
  ny: number,
  x: number,
  y: number,
  z: number
): number {
  return z * nx * ny + y * nx + x;
}

/** Paint or erase a circular brush directly on a 2D slice plane */
export function applyBrushOnSlice(
  mask: Uint8Array,
  dims: [number, number, number],
  plane: Plane,
  sliceIndex: number,
  uCenter: number,
  vCenter: number,
  radius: number,
  labelId: number
): boolean {
  const [nx, ny, nz] = dims;
  const r2 = radius * radius;
  const rCeil = Math.ceil(radius);
  let changed = false;

  for (let dv = -rCeil; dv <= rCeil; dv++) {
    for (let du = -rCeil; du <= rCeil; du++) {
      if (du * du + dv * dv > r2) continue;
      const u = Math.round(uCenter + du);
      const v = Math.round(vCenter + dv);

      let x = 0;
      let y = 0;
      let z = 0;
      if (plane === 'axial') {
        x = u;
        y = v;
        z = sliceIndex;
      } else if (plane === 'sagittal') {
        x = sliceIndex;
        y = u;
        z = nz - 1 - v;
      } else {
        x = u;
        y = sliceIndex;
        z = nz - 1 - v;
      }

      if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) continue;
      const idx = getVoxelIndex(nx, ny, x, y, z);
      if (mask[idx] !== labelId) {
        mask[idx] = labelId;
        changed = true;
      }
    }
  }
  return changed;
}

/** Segment all voxels inside [minVal, maxVal] into the target label */
export function applyThreshold3D(
  volume: MedicalVolume,
  mask: Uint8Array,
  minVal: number,
  maxVal: number,
  labelId: number,
  replaceExisting = false
): number {
  const nextMask = mask;
  const data = volume.data;
  let count = 0;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (v >= minVal && v <= maxVal) {
      if (replaceExisting || nextMask[i] === 0 || nextMask[i] === labelId) {
        nextMask[i] = labelId;
        count++;
      }
    }
  }
  return count;
}

/** 3D 6-connected region growing (BFS flood fill) from a seed voxel */
export function applyRegionGrow3D(
  volume: MedicalVolume,
  mask: Uint8Array,
  seed: [number, number, number],
  tolerance: number,
  labelId: number,
  maxVoxels = 120000
): number {
  const [nx, ny, nz] = volume.dimensions;
  const [sx, sy, sz] = seed;
  if (sx < 0 || sx >= nx || sy < 0 || sy >= ny || sz < 0 || sz >= nz) return 0;

  const data = volume.data;
  const total = nx * ny * nz;
  const seedIdx = getVoxelIndex(nx, ny, sx, sy, sz);
  const seedVal = data[seedIdx];
  const low = seedVal - tolerance;
  const high = seedVal + tolerance;

  const visited = new Uint8Array(total);
  const queue = new Int32Array(Math.min(total, maxVoxels + 8192));
  let head = 0;
  let tail = 0;

  queue[tail++] = seedIdx;
  visited[seedIdx] = 1;
  let count = 0;
  const strideZ = nx * ny;

  while (head < tail && count < maxVoxels) {
    const idx = queue[head++];
    mask[idx] = labelId;
    count++;

    const z = Math.floor(idx / strideZ);
    const rem = idx - z * strideZ;
    const y = Math.floor(rem / nx);
    const x = rem - y * nx;

    const tryPush = (nIdx: number) => {
      if (visited[nIdx]) return;
      visited[nIdx] = 1;
      const v = data[nIdx];
      if (v >= low && v <= high && tail < queue.length) {
        queue[tail++] = nIdx;
      }
    };

    if (x > 0) tryPush(idx - 1);
    if (x < nx - 1) tryPush(idx + 1);
    if (y > 0) tryPush(idx - nx);
    if (y < ny - 1) tryPush(idx + nx);
    if (z > 0) tryPush(idx - strideZ);
    if (z < nz - 1) tryPush(idx + strideZ);
  }

  return count;
}

/** 3D majority-vote smoothing pass to fill pinholes and drop isolated noise voxels */
export function smoothLabel3D(
  mask: Uint8Array,
  dims: [number, number, number],
  labelId: number
): Uint8Array {
  const [nx, ny, nz] = dims;
  const strideZ = nx * ny;
  const copy = new Uint8Array(mask);

  for (let z = 1; z < nz - 1; z++) {
    for (let y = 1; y < ny - 1; y++) {
      for (let x = 1; x < nx - 1; x++) {
        const idx = z * strideZ + y * nx + x;
        const isCurrent = mask[idx] === labelId;
        let neighbors = 0;
        if (mask[idx - 1] === labelId) neighbors++;
        if (mask[idx + 1] === labelId) neighbors++;
        if (mask[idx - nx] === labelId) neighbors++;
        if (mask[idx + nx] === labelId) neighbors++;
        if (mask[idx - strideZ] === labelId) neighbors++;
        if (mask[idx + strideZ] === labelId) neighbors++;

        if (isCurrent && neighbors <= 1) {
          copy[idx] = 0;
        } else if (!isCurrent && neighbors >= 4) {
          copy[idx] = labelId;
        }
      }
    }
  }
  return copy;
}

export function computeLabelStats(
  volume: MedicalVolume,
  mask: Uint8Array,
  labelId: number
): LabelStats {
  const data = volume.data;
  let voxelCount = 0;
  let sum = 0;
  let minIntensity = Infinity;
  let maxIntensity = -Infinity;

  for (let i = 0; i < mask.length; i++) {
    if (mask[i] !== labelId) continue;
    voxelCount++;
    const v = data[i];
    sum += v;
    if (v < minIntensity) minIntensity = v;
    if (v > maxIntensity) maxIntensity = v;
  }

  const voxelVol = volume.spacing[0] * volume.spacing[1] * volume.spacing[2];
  const volumeMm3 = voxelCount * voxelVol;

  return {
    labelId,
    voxelCount,
    volumeMm3,
    volumeCm3: volumeMm3 / 1000,
    minIntensity: voxelCount > 0 ? minIntensity : 0,
    maxIntensity: voxelCount > 0 ? maxIntensity : 0,
    meanIntensity: voxelCount > 0 ? sum / voxelCount : 0,
  };
}

export interface ExtractedSurface {
  positions: Float32Array; // triangle soup or indexed vertices
  normals: Float32Array;
  indices: Uint32Array;
}

/**
 * Fast culled-voxel surface extraction with Laplacian vertex smoothing.
 * Produces clean organic 3D meshes centered at origin matching the volume's physical mm extent.
 */
export function extractLabelSurfaceMesh(
  mask: Uint8Array,
  dims: [number, number, number],
  spacing: [number, number, number],
  labelId: number
): ExtractedSurface | null {
  const [nx, ny, nz] = dims;
  const maxDim = Math.max(nx, ny, nz);
  // Downsample huge masks so interactive 3D mesh extraction stays snappy
  const step = maxDim > 140 ? 2 : 1;
  const sx = Math.ceil(nx / step);
  const sy = Math.ceil(ny / step);
  const sz = Math.ceil(nz / step);

  const isInside = (ix: number, iy: number, iz: number): boolean => {
    if (ix < 0 || ix >= sx || iy < 0 || iy >= sy || iz < 0 || iz >= sz) return false;
    const x = Math.min(nx - 1, ix * step);
    const y = Math.min(ny - 1, iy * step);
    const z = Math.min(nz - 1, iz * step);
    return mask[z * nx * ny + y * nx + x] === labelId;
  };

  // World scale normalized so largest physical axis = 2.0 units
  const physX = nx * spacing[0];
  const physY = ny * spacing[1];
  const physZ = nz * spacing[2];
  const maxPhys = Math.max(physX, physY, physZ, 1);
  const scaleX = (physX / maxPhys) * 2.0;
  const scaleY = (physY / maxPhys) * 2.0;
  const scaleZ = (physZ / maxPhys) * 2.0;

  const vertexMap = new Map<number, number>();
  const verts: number[] = [];
  const indices: number[] = [];
  const strideY = sx + 1;
  const strideZ = (sx + 1) * (sy + 1);

  const getOrAddVertex = (vx: number, vy: number, vz: number): number => {
    const key = vz * strideZ + vy * strideY + vx;
    const existing = vertexMap.get(key);
    if (existing !== undefined) return existing;
    const id = verts.length / 3;
    // Map volume coordinates (x=right, y=anterior->depth, z=superior->up)
    const wx = (vx / sx - 0.5) * scaleX;
    const wy = (vz / sz - 0.5) * scaleZ;
    const wz = -(vy / sy - 0.5) * scaleY;
    verts.push(wx, wy, wz);
    vertexMap.set(key, id);
    return id;
  };

  const addQuad = (
    a: [number, number, number],
    b: [number, number, number],
    c: [number, number, number],
    d: [number, number, number]
  ) => {
    const ia = getOrAddVertex(a[0], a[1], a[2]);
    const ib = getOrAddVertex(b[0], b[1], b[2]);
    const ic = getOrAddVertex(c[0], c[1], c[2]);
    const id = getOrAddVertex(d[0], d[1], d[2]);
    indices.push(ia, ib, ic, ia, ic, id);
  };

  for (let z = 0; z < sz; z++) {
    for (let y = 0; y < sy; y++) {
      for (let x = 0; x < sx; x++) {
        if (!isInside(x, y, z)) continue;
        // +X
        if (!isInside(x + 1, y, z)) {
          addQuad([x + 1, y, z], [x + 1, y, z + 1], [x + 1, y + 1, z + 1], [x + 1, y + 1, z]);
        }
        // -X
        if (!isInside(x - 1, y, z)) {
          addQuad([x, y, z], [x, y + 1, z], [x, y + 1, z + 1], [x, y, z + 1]);
        }
        // +Y (world -Z)
        if (!isInside(x, y + 1, z)) {
          addQuad([x, y + 1, z], [x + 1, y + 1, z], [x + 1, y + 1, z + 1], [x, y + 1, z + 1]);
        }
        // -Y (world +Z)
        if (!isInside(x, y - 1, z)) {
          addQuad([x, y, z], [x, y, z + 1], [x + 1, y, z + 1], [x + 1, y, z]);
        }
        // +Z (world +Y)
        if (!isInside(x, y, z + 1)) {
          addQuad([x, y, z + 1], [x, y + 1, z + 1], [x + 1, y + 1, z + 1], [x + 1, y, z + 1]);
        }
        // -Z (world -Y)
        if (!isInside(x, y, z - 1)) {
          addQuad([x, y, z], [x + 1, y, z], [x + 1, y + 1, z], [x, y + 1, z]);
        }
      }
    }
  }

  if (indices.length === 0) return null;

  // Lightweight 2-pass Laplacian smoothing for organic anatomical contours
  const positions = new Float32Array(verts);
  const vCount = positions.length / 3;
  const smoothAccum = new Float32Array(positions.length);
  const smoothCount = new Uint16Array(vCount);

  const passes = vCount < 60000 ? 2 : 1;
  for (let pass = 0; pass < passes; pass++) {
    smoothAccum.fill(0);
    smoothCount.fill(0);
    for (let i = 0; i < indices.length; i += 3) {
      const a = indices[i];
      const b = indices[i + 1];
      const c = indices[i + 2];
      const addEdge = (u: number, v: number) => {
        smoothAccum[u * 3] += positions[v * 3];
        smoothAccum[u * 3 + 1] += positions[v * 3 + 1];
        smoothAccum[u * 3 + 2] += positions[v * 3 + 2];
        smoothCount[u]++;
      };
      addEdge(a, b);
      addEdge(b, a);
      addEdge(b, c);
      addEdge(c, b);
      addEdge(c, a);
      addEdge(a, c);
    }
    const alpha = 0.45;
    for (let v = 0; v < vCount; v++) {
      const c = smoothCount[v];
      if (c === 0) continue;
      positions[v * 3] += (smoothAccum[v * 3] / c - positions[v * 3]) * alpha;
      positions[v * 3 + 1] += (smoothAccum[v * 3 + 1] / c - positions[v * 3 + 1]) * alpha;
      positions[v * 3 + 2] += (smoothAccum[v * 3 + 2] / c - positions[v * 3 + 2]) * alpha;
    }
  }

  // Compute smooth vertex normals
  const normals = new Float32Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3;
    const b = indices[i + 1] * 3;
    const c = indices[i + 2] * 3;
    const abx = positions[b] - positions[a];
    const aby = positions[b + 1] - positions[a + 1];
    const abz = positions[b + 2] - positions[a + 2];
    const acx = positions[c] - positions[a];
    const acy = positions[c + 1] - positions[a + 1];
    const acz = positions[c + 2] - positions[a + 2];
    const nxv = aby * acz - abz * acy;
    const nyv = abz * acx - abx * acz;
    const nzv = abx * acy - aby * acx;
    normals[a] += nxv;
    normals[a + 1] += nyv;
    normals[a + 2] += nzv;
    normals[b] += nxv;
    normals[b + 1] += nyv;
    normals[b + 2] += nzv;
    normals[c] += nxv;
    normals[c + 1] += nyv;
    normals[c + 2] += nzv;
  }
  for (let v = 0; v < vCount; v++) {
    const p = v * 3;
    const len = Math.hypot(normals[p], normals[p + 1], normals[p + 2]) || 1;
    normals[p] /= len;
    normals[p + 1] /= len;
    normals[p + 2] /= len;
  }

  return {
    positions,
    normals,
    indices: new Uint32Array(indices),
  };
}

/** Export a segmentation label mesh to binary STL (scaled in physical mm) */
export function exportLabelToStlBlob(
  volume: MedicalVolume,
  mask: Uint8Array,
  labelId: number
): Blob | null {
  const surface = extractLabelSurfaceMesh(mask, volume.dimensions, volume.spacing, labelId);
  if (!surface) return null;

  const { positions, indices } = surface;
  const maxPhys = Math.max(
    volume.dimensions[0] * volume.spacing[0],
    volume.dimensions[1] * volume.spacing[1],
    volume.dimensions[2] * volume.spacing[2]
  );
  const mmScale = maxPhys / 2.0;

  const triCount = indices.length / 3;
  const buffer = new ArrayBuffer(84 + triCount * 50);
  const view = new DataView(buffer);

  // Header
  const headerText = `MedVisor 3D STL export - label ${labelId}`;
  for (let i = 0; i < Math.min(80, headerText.length); i++) {
    view.setUint8(i, headerText.charCodeAt(i));
  }
  view.setUint32(80, triCount, true);

  let offset = 84;
  for (let i = 0; i < indices.length; i += 3) {
    const ia = indices[i] * 3;
    const ib = indices[i + 1] * 3;
    const ic = indices[i + 2] * 3;

    const ax = positions[ia] * mmScale;
    const ay = positions[ia + 1] * mmScale;
    const az = positions[ia + 2] * mmScale;
    const bx = positions[ib] * mmScale;
    const by = positions[ib + 1] * mmScale;
    const bz = positions[ib + 2] * mmScale;
    const cx = positions[ic] * mmScale;
    const cy = positions[ic + 1] * mmScale;
    const cz = positions[ic + 2] * mmScale;

    const ux = bx - ax;
    const uy = by - ay;
    const uz = bz - az;
    const vx = cx - ax;
    const vy = cy - ay;
    const vz = cz - az;
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len;
    ny /= len;
    nz /= len;

    view.setFloat32(offset, nx, true);
    view.setFloat32(offset + 4, ny, true);
    view.setFloat32(offset + 8, nz, true);
    view.setFloat32(offset + 12, ax, true);
    view.setFloat32(offset + 16, ay, true);
    view.setFloat32(offset + 20, az, true);
    view.setFloat32(offset + 24, bx, true);
    view.setFloat32(offset + 28, by, true);
    view.setFloat32(offset + 32, bz, true);
    view.setFloat32(offset + 36, cx, true);
    view.setFloat32(offset + 40, cy, true);
    view.setFloat32(offset + 44, cz, true);
    view.setUint16(offset + 48, 0, true);
    offset += 50;
  }

  return new Blob([buffer], { type: 'application/octet-stream' });
}

/** Export the full uint8 segmentation mask as a valid NIfTI-1 (.nii) file */
export function exportMaskToNiftiBlob(volume: MedicalVolume, mask: Uint8Array): Blob {
  const [nx, ny, nz] = volume.dimensions;
  const [sx, sy, sz] = volume.spacing;
  const headerSize = 352;
  const buffer = new ArrayBuffer(headerSize + mask.byteLength);
  const view = new DataView(buffer);

  view.setInt32(0, 348, true); // sizeof_hdr
  view.setInt16(40, 3, true); // dim[0]
  view.setInt16(42, nx, true);
  view.setInt16(44, ny, true);
  view.setInt16(46, nz, true);
  view.setInt16(48, 1, true);
  view.setInt16(70, 2, true); // datatype UINT8
  view.setInt16(72, 8, true); // bitpix
  view.setFloat32(76, 1, true); // pixdim[0]
  view.setFloat32(80, sx, true);
  view.setFloat32(84, sy, true);
  view.setFloat32(88, sz, true);
  view.setFloat32(108, 352, true); // vox_offset
  view.setFloat32(112, 1, true); // scl_slope
  view.setFloat32(116, 0, true); // scl_inter
  view.setUint8(123, 2); // xyzt_units: mm
  view.setInt16(252, 1, true); // qform_code
  view.setInt16(254, 1, true); // sform_code
  // Identity sform scaled by voxel spacing
  view.setFloat32(280, sx, true);
  view.setFloat32(300, sy, true);
  view.setFloat32(320, sz, true);
  // magic "n+1\0"
  view.setUint8(344, 0x6e);
  view.setUint8(345, 0x2b);
  view.setUint8(346, 0x31);
  view.setUint8(347, 0x00);

  new Uint8Array(buffer, headerSize).set(mask);
  return new Blob([buffer], { type: 'application/octet-stream' });
}

export function triggerBlobDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
