import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { Camera, Maximize2, Minimize2, RotateCcw } from 'lucide-react';
import type {
  ClippingState,
  ColormapId,
  MedicalVolume,
  RenderMode3D,
  SegmentationLabel,
} from '../types/medical';
import { COLORMAPS } from '../utils/colormaps';
import { extractLabelSurfaceMesh, triggerBlobDownload } from '../utils/segmentation';

interface Volume3DViewerProps {
  volume: MedicalVolume;
  mask: Uint8Array;
  maskVersion: number;
  labels: SegmentationLabel[];
  showSeg3D: boolean;
  showMprPlanes3D: boolean;
  renderMode: RenderMode3D;
  onRenderModeChange: (mode: RenderMode3D) => void;
  isoThreshold: number;
  volumeOpacity: number;
  windowWidth: number;
  windowLevel: number;
  colormap: ColormapId;
  crosshair: [number, number, number];
  clipping: ClippingState;
  isMaximized: boolean;
  onToggleMaximize: () => void;
}

const VOLUME_VERT_GLSL = /* glsl */ `
  out vec3 vLocalPos;
  out vec3 vCameraLocal;

  void main() {
    vLocalPos = position;
    vec4 camObj = inverse(modelMatrix) * vec4(cameraPosition, 1.0);
    vCameraLocal = camObj.xyz;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const VOLUME_FRAG_GLSL = /* glsl */ `
  precision highp float;
  precision highp sampler3D;

  uniform sampler3D uVolume;
  uniform sampler2D uColormap;
  uniform vec3 uTexSize;
  uniform int uMode;          // 0 = DVR, 1 = MIP, 2 = ISO
  uniform float uWindowLow;
  uniform float uWindowInv;
  uniform float uIso;
  uniform float uOpacity;
  uniform vec3 uClipMin;      // [xMin, yMin, zMin] in texture space 0..1
  uniform vec3 uClipMax;      // [xMax, yMax, zMax] in texture space 0..1
  uniform float uSteps;

  in vec3 vLocalPos;
  in vec3 vCameraLocal;
  out vec4 fragColor;

  vec2 intersectBox(vec3 orig, vec3 dir) {
    vec3 boxMin = vec3(-0.5);
    vec3 boxMax = vec3(0.5);
    vec3 invDir = 1.0 / dir;
    vec3 tMinTemp = (boxMin - orig) * invDir;
    vec3 tMaxTemp = (boxMax - orig) * invDir;
    vec3 tMin = min(tMinTemp, tMaxTemp);
    vec3 tMax = max(tMinTemp, tMaxTemp);
    float t0 = max(max(tMin.x, tMin.y), tMin.z);
    float t1 = min(min(tMax.x, tMax.y), tMax.z);
    return vec2(t0, t1);
  }

  vec3 localToTex(vec3 p) {
    return vec3(p.x + 0.5, 0.5 - p.z, p.y + 0.5);
  }

  float sampleVol(vec3 tex) {
    return texture(uVolume, tex).r;
  }

  vec3 calcGrad(vec3 tex) {
    vec3 h = 1.0 / max(uTexSize, vec3(1.0));
    float dx = sampleVol(tex + vec3(h.x, 0.0, 0.0)) - sampleVol(tex - vec3(h.x, 0.0, 0.0));
    float dy = sampleVol(tex + vec3(0.0, h.y, 0.0)) - sampleVol(tex - vec3(0.0, h.y, 0.0));
    float dz = sampleVol(tex + vec3(0.0, 0.0, h.z)) - sampleVol(tex - vec3(0.0, 0.0, h.z));
    // Convert gradient from texture space back to local box space
    return normalize(vec3(dx, dz, -dy) + vec3(1e-6));
  }

  bool inClip(vec3 tex) {
    return all(greaterThanEqual(tex, uClipMin)) && all(lessThanEqual(tex, uClipMax));
  }

  void main() {
    vec3 rayOrig = vCameraLocal;
    vec3 rayDir = normalize(vLocalPos - vCameraLocal);
    vec2 bounds = intersectBox(rayOrig, rayDir);
    if (bounds.x > bounds.y) discard;

    bounds.x = max(bounds.x, 0.0);
    float rayLen = bounds.y - bounds.x;
    float dt = rayLen / uSteps;

    // Slight jitter reduces slice banding
    float jitter = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
    vec3 p = rayOrig + rayDir * (bounds.x + jitter * dt);
    vec3 stepVec = rayDir * dt;

    vec3 lightDir = normalize(vec3(0.6, 0.9, 0.8));
    vec3 viewDir = -rayDir;

    if (uMode == 1) {
      // MIP: Maximum Intensity Projection
      float maxVal = 0.0;
      for (int i = 0; i < 160; i++) {
        if (float(i) >= uSteps) break;
        vec3 tex = localToTex(p);
        if (inClip(tex)) {
          float raw = sampleVol(tex);
          float w = clamp((raw - uWindowLow) * uWindowInv, 0.0, 1.0);
          maxVal = max(maxVal, w);
        }
        p += stepVec;
      }
      if (maxVal < 0.015) discard;
      vec3 col = texture(uColormap, vec2(maxVal, 0.5)).rgb;
      fragColor = vec4(col, clamp(maxVal * 1.15, 0.0, 1.0));
      return;
    }

    if (uMode == 2) {
      // ISO: Gradient-shaded surface rendering
      bool hit = false;
      vec3 hitTex = vec3(0.0);
      float prevRaw = 0.0;
      for (int i = 0; i < 160; i++) {
        if (float(i) >= uSteps) break;
        vec3 tex = localToTex(p);
        if (inClip(tex)) {
          float raw = sampleVol(tex);
          if (raw >= uIso) {
            // One binary refinement step
            vec3 pBack = p - stepVec * 0.5;
            vec3 tMid = localToTex(pBack);
            float midVal = sampleVol(tMid);
            hitTex = midVal >= uIso ? tMid : tex;
            hit = true;
            break;
          }
          prevRaw = raw;
        }
        p += stepVec;
      }
      if (!hit) discard;
      vec3 n = -calcGrad(hitTex);
      if (dot(n, viewDir) < 0.0) n = -n;
      float diff = max(dot(n, lightDir), 0.0);
      vec3 halfVec = normalize(lightDir + viewDir);
      float spec = pow(max(dot(n, halfVec), 0.0), 36.0);
      float fresnel = pow(1.0 - max(dot(n, viewDir), 0.0), 3.0);
      float normV = clamp((uIso - uWindowLow) * uWindowInv, 0.25, 0.95);
      vec3 baseCol = mix(vec3(0.76, 0.80, 0.86), texture(uColormap, vec2(normV, 0.5)).rgb, 0.45);
      vec3 col = baseCol * (0.24 + 0.78 * diff) + vec3(0.85, 0.92, 1.0) * spec * 0.35 + vec3(0.18, 0.52, 0.70) * fresnel * 0.32;
      fragColor = vec4(col, clamp(uOpacity, 0.15, 1.0));
      return;
    }

    // DVR: Direct Volume Rendering (front-to-back emission-absorption)
    vec4 acc = vec4(0.0);
    float opacityScale = uOpacity * (64.0 / uSteps) * 0.16;
    for (int i = 0; i < 160; i++) {
      if (float(i) >= uSteps) break;
      vec3 tex = localToTex(p);
      if (inClip(tex)) {
        float raw = sampleVol(tex);
        float w = clamp((raw - uWindowLow) * uWindowInv, 0.0, 1.0);
        if (w > 0.05) {
          float alpha = pow(w, 1.65) * opacityScale;
          vec3 col = texture(uColormap, vec2(w, 0.5)).rgb;
          // Subtle gradient lighting for volumetric depth
          vec3 g = -calcGrad(tex);
          float lit = 0.55 + 0.45 * abs(dot(g, lightDir));
          col *= lit;
          acc.rgb += (1.0 - acc.a) * col * alpha;
          acc.a += (1.0 - acc.a) * alpha;
          if (acc.a > 0.96) break;
        }
      }
      p += stepVec;
    }
    if (acc.a < 0.01) discard;
    fragColor = acc;
  }
`;

function createPlaneCanvasTexture(
  volume: MedicalVolume,
  plane: 'axial' | 'sagittal' | 'coronal',
  sliceIndex: number,
  windowWidth: number,
  windowLevel: number,
  colormap: ColormapId
): THREE.CanvasTexture {
  const [nx, ny, nz] = volume.dimensions;
  const w = plane === 'sagittal' ? ny : nx;
  const h = plane === 'axial' ? ny : nz;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(w, h);
  const rgba = img.data;
  const lut = COLORMAPS[colormap].lut;
  const halfW = Math.max(1e-3, windowWidth * 0.5);
  const low = windowLevel - halfW;
  const invW = 255 / (halfW * 2);
  const strideZ = nx * ny;
  const data = volume.data;
  const rgbData = volume.rgbData;
  const useRgb = !!rgbData && colormap === 'grayscale';
  const factor = 255 / Math.max(1, windowWidth);
  const bias = 127.5 - windowLevel * factor;

  for (let v = 0; v < h; v++) {
    for (let u = 0; u < w; u++) {
      let x = 0;
      let y = 0;
      let z = 0;
      if (plane === 'axial') {
        x = u;
        y = h - 1 - v; // match Three.js texture Y up to anterior (-Z)
        z = sliceIndex;
      } else if (plane === 'sagittal') {
        x = sliceIndex;
        y = u;
        z = h - 1 - v;
      } else {
        x = u;
        y = sliceIndex;
        z = h - 1 - v;
      }
      const vIdx = z * strideZ + y * nx + x;
      const p = (v * w + u) * 4;
      if (useRgb && rgbData) {
        rgba[p] = Math.max(0, Math.min(255, rgbData[vIdx * 4] * factor + bias));
        rgba[p + 1] = Math.max(0, Math.min(255, rgbData[vIdx * 4 + 1] * factor + bias));
        rgba[p + 2] = Math.max(0, Math.min(255, rgbData[vIdx * 4 + 2] * factor + bias));
        rgba[p + 3] = 240;
      } else {
        const val = data[vIdx];
        const idx = Math.max(0, Math.min(255, Math.round((val - low) * invW))) * 4;
        rgba[p] = lut[idx];
        rgba[p + 1] = lut[idx + 1];
        rgba[p + 2] = lut[idx + 2];
        rgba[p + 3] = 235;
      }
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

export const Volume3DViewer: React.FC<Volume3DViewerProps> = ({
  volume,
  mask,
  maskVersion,
  labels,
  showSeg3D,
  showMprPlanes3D,
  renderMode,
  onRenderModeChange,
  isoThreshold,
  volumeOpacity,
  windowWidth,
  windowLevel,
  colormap,
  crosshair,
  clipping,
  isMaximized,
  onToggleMaximize,
}) => {
  const mountRef = useRef<HTMLDivElement>(null);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [meshSummary, setMeshSummary] = useState<string>('');

  const sceneRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    volumeMesh: THREE.Mesh;
    volumeMat: THREE.ShaderMaterial;
    wireframe: THREE.LineSegments;
    segGroup: THREE.Group;
    planesGroup: THREE.Group;
    axialPlane: THREE.Mesh;
    sagittalPlane: THREE.Mesh;
    coronalPlane: THREE.Mesh;
    volumeTex: THREE.Data3DTexture | null;
    cmapTex: THREE.DataTexture | null;
    isSoftwareGl: boolean;
    requestRender: () => void;
    scale: [number, number, number];
  } | null>(null);

  // Initialize Three.js renderer and scene once
  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    const isSoftwareGl = (() => {
      try {
        const probe = document.createElement('canvas');
        const gl = probe.getContext('webgl2');
        if (!gl) return true;
        const ext = gl.getExtension('WEBGL_debug_renderer_info');
        const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
        const gpu = String(gl.getParameter(param));
        gl.getExtension('WEBGL_lose_context')?.loseContext();
        return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
      } catch {
        return true;
      }
    })();

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: !isSoftwareGl,
        powerPreference: 'high-performance',
        alpha: false,
      });
    } catch {
      setWebglError('WebGL2 no está disponible en este navegador para la vista 3D.');
      return;
    }

    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x05080e, 1);

    mount.innerHTML = '';
    mount.appendChild(renderer.domElement);
    renderer.domElement.style.display = 'block';
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x05080e);

    // Studio environment for metallic/clearcoat segmentation meshes
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;
    pmrem.dispose();

    // Warm/cool 3-point studio lighting rig
    const hemi = new THREE.HemisphereLight(0xbcd9ff, 0x1e2530, 0.9);
    scene.add(hemi);
    const key = new THREE.DirectionalLight(0xfff1dc, 2.1);
    key.position.set(4, 5, 4);
    scene.add(key);
    const rim = new THREE.DirectionalLight(0x66c9ff, 0.9);
    rim.position.set(-4, -2, -3);
    scene.add(rim);

    const camera = new THREE.PerspectiveCamera(36, 1, 0.05, 50);
    camera.position.set(2.55, 1.55, 2.95);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.08;
    controls.minDistance = 0.6;
    controls.maxDistance = 12;
    controls.target.set(0, 0, 0);

    // Raymarched volume proxy box
    const boxGeo = new THREE.BoxGeometry(1, 1, 1);
    const volumeMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: VOLUME_VERT_GLSL,
      fragmentShader: VOLUME_FRAG_GLSL,
      side: THREE.BackSide,
      transparent: true,
      depthWrite: false,
      uniforms: {
        uVolume: { value: null },
        uColormap: { value: null },
        uTexSize: { value: new THREE.Vector3(64, 64, 64) },
        uMode: { value: 0 },
        uWindowLow: { value: 0 },
        uWindowInv: { value: 1 },
        uIso: { value: 0.5 },
        uOpacity: { value: 0.85 },
        uClipMin: { value: new THREE.Vector3(0, 0, 0) },
        uClipMax: { value: new THREE.Vector3(1, 1, 1) },
        uSteps: { value: isSoftwareGl ? 64 : 112 },
      },
    });
    const volumeMesh = new THREE.Mesh(boxGeo, volumeMat);
    volumeMesh.renderOrder = 2;
    scene.add(volumeMesh);

    // Subtle bounding box wireframe
    const edgeGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1));
    const edgeMat = new THREE.LineBasicMaterial({
      color: 0x334155,
      transparent: true,
      opacity: 0.55,
    });
    const wireframe = new THREE.LineSegments(edgeGeo, edgeMat);
    scene.add(wireframe);

    // Groups for segmentation meshes & MPR slice planes
    const segGroup = new THREE.Group();
    segGroup.renderOrder = 1;
    scene.add(segGroup);

    const planesGroup = new THREE.Group();
    scene.add(planesGroup);

    const makePlaneMesh = (borderColor: number) => {
      const geo = new THREE.PlaneGeometry(1, 1);
      const mat = new THREE.MeshBasicMaterial({
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.94,
      });
      const mesh = new THREE.Mesh(geo, mat);
      const frame = new THREE.LineSegments(
        new THREE.EdgesGeometry(geo),
        new THREE.LineBasicMaterial({ color: borderColor, transparent: true, opacity: 0.8 })
      );
      mesh.add(frame);
      return mesh;
    };

    const axialPlane = makePlaneMesh(0x06b6d4);
    axialPlane.rotation.x = -Math.PI / 2;
    planesGroup.add(axialPlane);

    const sagittalPlane = makePlaneMesh(0x10b981);
    sagittalPlane.rotation.y = Math.PI / 2;
    planesGroup.add(sagittalPlane);

    const coronalPlane = makePlaneMesh(0xf59e0b);
    planesGroup.add(coronalPlane);

    // Small anatomical reference triad in corner of bounding box
    const axes = new THREE.AxesHelper(0.35);
    axes.position.set(-1.15, -0.9, 1.15);
    scene.add(axes);

    // Coalesced on-demand render loop with software-WebGL afterDraw pacing
    let frameId = 0;
    let renderBusy = false;
    let renderDirty = false;
    let disposed = false;

    const afterDraw = (cb: () => void) => {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      if (!gl || typeof gl.fenceSync !== 'function') {
        frameId = window.setTimeout(cb, 80);
        return;
      }
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed) {
          if (sync) gl.deleteSync(sync);
          return;
        }
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 80);
        }
      };
      frameId = window.setTimeout(poll, 5);
    };

    const requestRender = () => {
      if (disposed) return;
      if (renderBusy) {
        renderDirty = true;
        return;
      }
      renderBusy = true;
      frameId = requestAnimationFrame(() => {
        if (disposed) return;
        renderDirty = false;
        controls.update();
        renderer.render(scene, camera);
        const done = () => {
          renderBusy = false;
          if (renderDirty && !disposed) requestRender();
        };
        if (isSoftwareGl) afterDraw(done);
        else done();
      });
    };

    controls.addEventListener('change', requestRender);

    sceneRef.current = {
      renderer,
      scene,
      camera,
      controls,
      volumeMesh,
      volumeMat,
      wireframe,
      segGroup,
      planesGroup,
      axialPlane,
      sagittalPlane,
      coronalPlane,
      volumeTex: null,
      cmapTex: null,
      isSoftwareGl,
      requestRender,
      scale: [2, 2, 2],
    };

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(100, Math.floor(entry.contentRect.width));
        const h = Math.max(100, Math.floor(entry.contentRect.height));
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h, false);
        requestRender();
      }
    });
    ro.observe(mount);

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      ro.disconnect();
      controls.dispose();
      boxGeo.dispose();
      volumeMat.dispose();
      edgeGeo.dispose();
      edgeMat.dispose();
      envTex.dispose();
      if (sceneRef.current?.volumeTex) sceneRef.current.volumeTex.dispose();
      if (sceneRef.current?.cmapTex) sceneRef.current.cmapTex.dispose();
      sceneRef.current = null;
      renderer.dispose();
    };
  }, []);

  // Upload normalized 3D DataTexture whenever volume changes
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;

    const [nx, ny, nz] = volume.dimensions;
    const [sx, sy, sz] = volume.spacing;
    const physX = nx * sx;
    const physY = ny * sy;
    const physZ = nz * sz;
    const maxPhys = Math.max(physX, physY, physZ, 1);
    const scaleX = (physX / maxPhys) * 2.0;
    const scaleY = (physY / maxPhys) * 2.0;
    const scaleZ = nz === 1 ? 0.04 : (physZ / maxPhys) * 2.0;

    ctx.scale = [scaleX, scaleY, scaleZ];
    ctx.volumeMesh.scale.set(scaleX, scaleZ, scaleY);
    ctx.wireframe.scale.set(scaleX, scaleZ, scaleY);

    // Downsample very large volumes for GPU 3D texture memory budget
    const maxTex = 192;
    const step = Math.max(1, Math.ceil(Math.max(nx, ny, nz) / maxTex));
    const tx = Math.max(1, Math.floor(nx / step));
    const ty = Math.max(1, Math.floor(ny / step));
    const tz = Math.max(1, Math.floor(nz / step));

    const texData = new Uint8Array(tx * ty * tz);
    const span = Math.max(1e-5, volume.max - volume.min);
    const strideZ = nx * ny;
    let outIdx = 0;
    for (let z = 0; z < tz; z++) {
      const szIdx = Math.min(nz - 1, z * step);
      for (let y = 0; y < ty; y++) {
        const syIdx = Math.min(ny - 1, y * step);
        for (let x = 0; x < tx; x++) {
          const sxIdx = Math.min(nx - 1, x * step);
          const v = volume.data[szIdx * strideZ + syIdx * nx + sxIdx];
          const norm = Math.max(0, Math.min(255, Math.round(((v - volume.min) / span) * 255)));
          texData[outIdx++] = norm;
        }
      }
    }

    if (ctx.volumeTex) ctx.volumeTex.dispose();
    const volTex = new THREE.Data3DTexture(texData, tx, ty, tz);
    volTex.format = THREE.RedFormat;
    volTex.type = THREE.UnsignedByteType;
    volTex.minFilter = THREE.LinearFilter;
    volTex.magFilter = THREE.LinearFilter;
    volTex.unpackAlignment = 1;
    volTex.needsUpdate = true;
    ctx.volumeTex = volTex;

    ctx.volumeMat.uniforms.uVolume.value = volTex;
    ctx.volumeMat.uniforms.uTexSize.value.set(tx, ty, tz);
    ctx.requestRender();
  }, [volume]);

  // Update colormap texture
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    if (ctx.cmapTex) ctx.cmapTex.dispose();
    const lut = COLORMAPS[colormap].lut;
    const tex = new THREE.DataTexture(lut, 256, 1, THREE.RGBAFormat);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.needsUpdate = true;
    ctx.cmapTex = tex;
    ctx.volumeMat.uniforms.uColormap.value = tex;
    ctx.requestRender();
  }, [colormap]);

  // Update shader uniforms (mode, W/L, iso, opacity, clipping)
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    const span = Math.max(1e-5, volume.max - volume.min);
    const wLowNorm = (windowLevel - windowWidth * 0.5 - volume.min) / span;
    const wSpanNorm = Math.max(1e-3, windowWidth / span);
    const isoNorm = Math.max(0.02, Math.min(0.98, (isoThreshold - volume.min) / span));

    const u = ctx.volumeMat.uniforms;
    u.uMode.value = renderMode === 'mip' ? 1 : renderMode === 'iso' ? 2 : 0;
    u.uWindowLow.value = wLowNorm;
    u.uWindowInv.value = 1 / wSpanNorm;
    u.uIso.value = isoNorm;
    u.uOpacity.value = volumeOpacity;
    u.uClipMin.value.set(clipping.sagittal[0], clipping.coronal[0], clipping.axial[0]);
    u.uClipMax.value.set(clipping.sagittal[1], clipping.coronal[1], clipping.axial[1]);

    // Hide raymarched box when in pure MPR Planes mode or single-slice 2D image
    ctx.volumeMesh.visible = renderMode !== 'planes' && volume.dimensions[2] > 1;
    ctx.requestRender();
  }, [volume, renderMode, windowWidth, windowLevel, isoThreshold, volumeOpacity, clipping]);

  // Update 3D Orthogonal MPR Planes synced to crosshairs
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    const shouldShow = showMprPlanes3D || renderMode === 'planes' || volume.dimensions[2] === 1;
    ctx.planesGroup.visible = shouldShow;
    if (!shouldShow) {
      ctx.requestRender();
      return;
    }

    const [nx, ny, nz] = volume.dimensions;
    const [sx, sy, sz] = ctx.scale;

    const updatePlane = (
      mesh: THREE.Mesh,
      plane: 'axial' | 'sagittal' | 'coronal',
      idx: number
    ) => {
      const mat = mesh.material as THREE.MeshBasicMaterial;
      if (mat.map) mat.map.dispose();
      mat.map = createPlaneCanvasTexture(volume, plane, idx, windowWidth, windowLevel, colormap);
      mat.needsUpdate = true;
    };

    ctx.axialPlane.scale.set(sx, sy, 1);
    ctx.axialPlane.position.y = (crosshair[2] / Math.max(1, nz - 1) - 0.5) * sz;
    updatePlane(ctx.axialPlane, 'axial', crosshair[2]);

    ctx.sagittalPlane.scale.set(sy, sz, 1);
    ctx.sagittalPlane.position.x = (crosshair[0] / Math.max(1, nx - 1) - 0.5) * sx;
    updatePlane(ctx.sagittalPlane, 'sagittal', crosshair[0]);

    ctx.coronalPlane.scale.set(sx, sz, 1);
    ctx.coronalPlane.position.z = -(crosshair[1] / Math.max(1, ny - 1) - 0.5) * sy;
    updatePlane(ctx.coronalPlane, 'coronal', crosshair[1]);

    // Hide orthogonal vertical planes for single 2D slice
    ctx.sagittalPlane.visible = volume.dimensions[2] > 1;
    ctx.coronalPlane.visible = volume.dimensions[2] > 1;
    ctx.requestRender();
  }, [volume, showMprPlanes3D, renderMode, crosshair, windowWidth, windowLevel, colormap]);

  // Rebuild smooth PBR 3D segmentation surface meshes
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;

    // Dispose old meshes
    while (ctx.segGroup.children.length > 0) {
      const child = ctx.segGroup.children[0] as THREE.Mesh;
      ctx.segGroup.remove(child);
      if (child.geometry) child.geometry.dispose();
      if (child.material) {
        const mats = Array.isArray(child.material) ? child.material : [child.material];
        mats.forEach((m) => m.dispose());
      }
    }

    if (!showSeg3D) {
      setMeshSummary('');
      ctx.requestRender();
      return;
    }

    let totalTris = 0;
    let activeMeshes = 0;
    for (const label of labels) {
      if (!label.visible) continue;
      const surface = extractLabelSurfaceMesh(
        mask,
        volume.dimensions,
        volume.spacing,
        label.id
      );
      if (!surface) continue;

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(surface.positions, 3));
      geo.setAttribute('normal', new THREE.BufferAttribute(surface.normals, 3));
      geo.setIndex(new THREE.BufferAttribute(surface.indices, 1));

      const mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(label.color),
        roughness: 0.34,
        metalness: 0.08,
        clearcoat: 0.35,
        clearcoatRoughness: 0.25,
        side: THREE.DoubleSide,
      });

      const mesh = new THREE.Mesh(geo, mat);
      ctx.segGroup.add(mesh);
      totalTris += surface.indices.length / 3;
      activeMeshes++;
    }

    setMeshSummary(
      activeMeshes > 0 ? `${activeMeshes} malla(s) · ${(totalTris / 1000).toFixed(1)}k tri` : ''
    );
    ctx.requestRender();
  }, [volume, mask, maskVersion, labels, showSeg3D]);

  const setCameraPreset = (preset: 'iso' | 'ant' | 'lat' | 'sup') => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    ctx.controls.target.set(0, 0, 0);
    if (preset === 'ant') ctx.camera.position.set(0, 0.05, 3.8);
    else if (preset === 'lat') ctx.camera.position.set(3.8, 0.05, 0);
    else if (preset === 'sup') ctx.camera.position.set(0, 3.9, 0.05);
    else ctx.camera.position.set(2.55, 1.55, 2.95);
    ctx.camera.lookAt(0, 0, 0);
    ctx.controls.update();
    ctx.requestRender();
  };

  const handleSnapshot = () => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    ctx.renderer.render(ctx.scene, ctx.camera);
    ctx.renderer.domElement.toBlob((blob) => {
      if (blob) {
        triggerBlobDownload(blob, `${volume.name.replace(/\s+/g, '_')}_3D.png`);
      }
    }, 'image/png');
  };

  return (
    <div className="relative flex flex-col bg-[#05080E] border border-slate-700/70 overflow-hidden select-none min-h-0 min-w-0">
      {/* Header strip */}
      <div className="flex items-center justify-between gap-2 px-2.5 py-1 bg-[#0B1018] border-b border-slate-800/80 shrink-0">
        <div className="flex items-center gap-2 text-xs min-w-0">
          <span className="font-semibold tracking-tight text-slate-100">Vista 3D</span>
          {meshSummary && (
            <>
              <span className="text-slate-600" aria-hidden="true">·</span>
              <span className="font-mono tabular-nums text-[11px] text-cyan-400 truncate">
                {meshSummary}
              </span>
            </>
          )}
        </div>

        {/* Compact mode switch */}
        <div className="flex items-center gap-0.5 bg-[#06090F] p-0.5 border border-slate-800 rounded">
          {(
            [
              { id: 'dvr', label: 'DVR' },
              { id: 'mip', label: 'MIP' },
              { id: 'iso', label: 'Iso' },
              { id: 'planes', label: 'MPR' },
            ] as Array<{ id: RenderMode3D; label: string }>
          ).map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => onRenderModeChange(m.id)}
              className={`px-2 py-0.5 text-[10px] font-medium rounded-sm transition-colors whitespace-nowrap shrink-0 ${
                renderMode === m.id
                  ? 'bg-cyan-500/20 text-cyan-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={handleSnapshot}
            className="p-1 text-slate-400 hover:text-slate-100 rounded transition-colors"
            title="Guardar captura PNG 3D"
          >
            <Camera className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setCameraPreset('iso')}
            className="p-1 text-slate-400 hover:text-slate-100 rounded transition-colors"
            title="Restablecer cámara 3D"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={onToggleMaximize}
            className="p-1 text-slate-400 hover:text-slate-100 rounded transition-colors"
            title={isMaximized ? 'Restaurar vista cuádruple' : 'Maximizar vista 3D'}
          >
            {isMaximized ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      {/* WebGL Canvas mount (isolated from React HUD overlays) */}
      <div className="relative flex-1 min-h-0 w-full">
        <div ref={mountRef} className="w-full h-full" />

        {webglError && (
          <div className="absolute inset-0 flex items-center justify-center p-6 bg-[#06090F] text-center">
            <p className="text-sm text-amber-300 max-w-xs">{webglError}</p>
          </div>
        )}

        {/* Compact camera preset buttons (solid dark surface — no backdrop-blur over WebGL) */}
        <div className="absolute bottom-2 left-1/2 -translate-x-1/2 flex items-center gap-1 bg-[#0B1018]/92 border border-slate-800 px-1.5 py-1 rounded">
          {(
            [
              { id: 'iso', label: 'Iso' },
              { id: 'ant', label: 'Ant' },
              { id: 'lat', label: 'Lat' },
              { id: 'sup', label: 'Sup' },
            ] as Array<{ id: 'iso' | 'ant' | 'lat' | 'sup'; label: string }>
          ).map((cam) => (
            <button
              key={cam.id}
              type="button"
              onClick={() => setCameraPreset(cam.id)}
              className="px-2 py-0.5 text-[10px] font-mono text-slate-300 hover:text-cyan-300 hover:bg-slate-800 rounded-sm transition-colors whitespace-nowrap shrink-0"
            >
              {cam.label}
            </button>
          ))}
        </div>

        <div className="pointer-events-none absolute top-2 left-2 text-[10px] font-mono text-slate-400 bg-[#06090F]/80 px-1.5 py-0.5">
          Arrastrar: rotar · Rueda: zoom
        </div>
      </div>
    </div>
  );
};
