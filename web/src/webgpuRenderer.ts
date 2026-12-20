import { Matrix4, Quaternion, Vector3 } from 'three';
import type { GpuDeviceSnapshot } from './diagnostics';
import { getLang } from './i18n';
import backdropWgsl from './shaders/backdrop.wgsl?raw';
import finishWgsl from './shaders/finish.wgsl?raw';
import hairAoWgsl from './shaders/hairAo.wgsl?raw';
import hairCardsWgsl from './shaders/hairCards.wgsl?raw';
import hairWgsl from './shaders/hair.wgsl?raw';
import meshWgsl from './shaders/mesh.wgsl?raw';
import shadowWgsl from './shaders/shadow.wgsl?raw';
import xpbdWgsl from './shaders/xpbd.wgsl?raw';
import type { CardsBuffers, FinishParams, GroomWithPreview, LoadedMesh, PreviewBudget, ShaderParams, SolverHeadPayload, XpbdParams } from './types';

const MAX_CHILDREN = 5;
const PARENT_POINT_BYTES = 64;
const SHADE_POINT_BYTES = 48;
const LINK_BYTES = 16;
const CURVE_BYTES = 16;
const FINISH_WORK_BYTES = 48;
const EVAL_POINT_BYTES = 16;
const SKIN_BIND_BYTES = 32;
const GUIDE_STATION_BYTES = 32;
const DENSITY_BUCKETS = 101;

function densityBucket(density: number): number {
  return Math.max(0, Math.min(100, Math.round(density * 100)));
}

function mappedBufferSize(bytes: number, minBytes = 16): number {
  return Math.max(minBytes, Math.ceil(bytes / 4) * 4);
}
const SHADOW_MAP_SIZE = 2048;
const AO_GRID_SIZE = 64;
const AO_VOXEL_COUNT = AO_GRID_SIZE * AO_GRID_SIZE * AO_GRID_SIZE;
const AO_UNIFORM_BYTES = 64;
const GUIDE_KNOTS = 16;
const GUIDE_GROUP_SIZE = 32;
const SIM_STEP = 1 / 720; // V046.1: 24 substeps per 30 Hz source frame
const MAX_SIM_STEPS = 16;
const SHAKE_DURATION = 179 / 30;
const FINISH_UNIFORM_BYTES = 112; // original 96 bytes + head shape vec4
const XPBD_UNIFORM_BYTES = 192; // 9 shared vec4s + 3 fitted collider vec4s

const ALPHA_REF = Math.ceil(0.35 * 255);
const linear = Float32Array.from({ length: 256 }, (_, i) => {
  const c = i / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
});
const srgb = Uint8Array.from({ length: 4097 }, (_, i) => {
  const c = i / 4096;
  return Math.round(255 * (c <= 0.0031308 ? c * 12.92 : 1.055 * c ** (1 / 2.4) - 0.055));
});
const flowX = Float32Array.from({ length: 256 }, (_, i) => Math.cos(i * 2 * Math.PI / 255));
const flowY = Float32Array.from({ length: 256 }, (_, i) => Math.sin(i * 2 * Math.PI / 255));

// Castaño coverage preservation, using the exact byte histogram rather than
// repeatedly scanning a mip. Ties prefer the smallest change to opacity.
function coverageScale(histogram: Uint32Array, target: number): number {
  let hits = 0, error = Infinity, scale = 1;
  for (let threshold = 256; threshold >= 1; --threshold) {
    if (threshold < 256) hits += histogram[threshold];
    const delta = Math.abs(hits - target);
    // Map the boundary *between* byte values, including when scaling down.
    const factor = (ALPHA_REF - 0.5) / (threshold - 0.5);
    if (delta < error || (delta === error && Math.abs(factor - 1) < Math.abs(scale - 1))) {
      error = delta;
      scale = factor;
    }
  }
  return scale;
}

/** Stream one level at a time. Neither PNG/GLB bytes nor the next box filter
 * see the coverage correction; recursively filtering boosted alpha fattens tips. */
export function* cardsMipLevels(semantic: number, pixels: Uint8Array, width: number, height: number) {
  const albedo = semantic === 0x201, normal = semantic === 0x202;
  let covered = 0;
  if (albedo) for (let i = 3; i < pixels.length; i += 4) covered += Number(pixels[i] >= ALPHA_REF);
  const coverage = covered / (width * height);
  yield { pixels, width, height };
  while (width > 1 || height > 1) {
    const w = Math.max(1, width >> 1), h = Math.max(1, height >> 1);
    const dst = new Uint8Array(w * h * 4);
    const histogram = new Uint32Array(256);
    for (let y = 0; y < h; y++) {
      const yEnd = Math.floor((y + 1) * height / h);
      for (let x = 0; x < w; x++) {
        const xEnd = Math.floor((x + 1) * width / w);
        let r = 0, g = 0, b = 0, alpha = 0, fx = 0, fy = 0, n = 0;
        for (let row = Math.floor(y * height / h); row < yEnd; row++) {
          for (let col = Math.floor(x * width / w); col < xEnd; col++) {
            const i = 4 * (row * width + col);
            const a = pixels[i + 3];
            if (albedo) {
              r += linear[pixels[i]] * a;
              g += linear[pixels[i + 1]] * a;
              b += linear[pixels[i + 2]] * a;
            } else if (normal) {
              r += pixels[i] - 127.5; g += pixels[i + 1] - 127.5; b += pixels[i + 2] - 127.5;
              fx += flowX[a]; fy += flowY[a];
            } else {
              // Filter the linear strand tint signal, root-to-tip coordinate and depth.
              r += pixels[i] * a; g += pixels[i + 1]; b += pixels[i + 2] * a;
            }
            alpha += a;
            n++;
          }
        }
        const o = 4 * (y * w + x);
        if (normal) {
          const length = Math.sqrt(r * r + g * g + b * b);
          const k = length > 0 ? 127.5 / length : 0;
          dst[o] = Math.round(127.5 + r * k);
          dst[o + 1] = Math.round(127.5 + g * k);
          dst[o + 2] = length > 0 ? Math.round(127.5 + b * k) : 255;
          const angle = fx * fx + fy * fy < 1e-10 ? 0.25 : Math.atan2(fy, fx) / (2 * Math.PI);
          dst[o + 3] = Math.round(255 * (angle < 0 ? 1 + angle : angle));
        } else {
          const k = (albedo ? 4096 : 1) / Math.max(alpha, 1);
          const red = Math.round(r * k), blue = Math.round(b * k);
          // Preserve dilated gutter RGB in fully transparent footprints.
          const src = 4 * (Math.floor(y * height / h) * width + Math.floor(x * width / w));
          dst[o] = albedo ? (alpha ? srgb[red] : pixels[src]) : red;
          dst[o + 1] = albedo ? (alpha ? srgb[Math.round(g * k)] : pixels[src + 1]) : Math.round(g / n);
          dst[o + 2] = albedo ? (alpha ? srgb[blue] : pixels[src + 2]) : blue;
          dst[o + 3] = Math.round(alpha / n);
          histogram[dst[o + 3]]++;
        }
      }
    }
    width = w; height = h; pixels = dst;
    const scale = albedo ? coverageScale(histogram, coverage * w * h) : 1;
    const upload = scale === 1 ? dst : dst.slice();
    if (scale !== 1) {
      for (let i = 3; i < upload.length; i += 4) upload[i] = Math.min(255, Math.round(dst[i] * scale));
    }
    yield { pixels: upload, width, height };
  }
}

export function fittedScalp({ headCenter, headRadii }: NonNullable<CardsBuffers['collider']>) {
  const rings = 32, segments = 64;
  const positions = new Float32Array((2 + (rings - 1) * segments) * 3);
  const normals = new Float32Array(positions.length);
  const indices = new Int32Array(6 * segments * (rings - 1));
  let v = 0, i = 0;
  for (let row = 0; row <= rings; row++) {
    const theta = row * Math.PI / rings;
    for (let col = 0; col < (row === 0 || row === rings ? 1 : segments); col++) {
      const phi = col * 2 * Math.PI / segments;
      const dir = [Math.sin(theta) * Math.cos(phi), Math.sin(theta) * Math.sin(phi), Math.cos(theta)];
      const n = dir.map((d, k) => d / headRadii[k]);
      const length = Math.hypot(...n);
      for (let k = 0; k < 3; k++, v++) {
        positions[v] = headCenter[k] + dir[k] * headRadii[k] * 0.95;
        normals[v] = n[k] / length;
      }
    }
  }
  for (let row = 0; row < rings; row++) {
    const at = (r: number, c: number) => r === 0 ? 0 : r === rings ? positions.length / 3 - 1
      : 1 + (r - 1) * segments + c % segments;
    for (let col = 0; col < segments; col++) {
      const a = at(row, col), b = at(row + 1, col), c = at(row + 1, col + 1), d = at(row, col + 1);
      if (b !== c) { indices[i++] = a; indices[i++] = b; indices[i++] = c; }
      if (a !== d) { indices[i++] = a; indices[i++] = c; indices[i++] = d; }
    }
  }
  return { positions, normals, indices };
}

function smoother01(x: number): number {
  const t = Math.max(0, Math.min(1, x));
  return t * t * t * (10 + t * (-15 + t * 6));
}

function computeVertexNormals(positions: Float32Array, indices: Int32Array): Float32Array {
  const vCount = positions.length / 3;
  // Weld coincident UV-seam vertices so smooth shading never breaks along UV island boundaries
  const keyToWeld = new Map<string, number>();
  const vertToWeld = new Int32Array(vCount);
  let weldCount = 0;
  for (let i = 0; i < vCount; i++) {
    const k = `${Math.round(positions[3 * i] * 1e4)},${Math.round(positions[3 * i + 1] * 1e4)},${Math.round(positions[3 * i + 2] * 1e4)}`;
    let wid = keyToWeld.get(k);
    if (wid === undefined) {
      wid = weldCount++;
      keyToWeld.set(k, wid);
    }
    vertToWeld[i] = wid;
  }
  const weldNormals = new Float32Array(weldCount * 3);
  const triCount = indices.length / 3;
  for (let t = 0; t < triCount; t++) {
    const i0 = indices[3 * t], i1 = indices[3 * t + 1], i2 = indices[3 * t + 2];
    const ax = positions[3 * i0], ay = positions[3 * i0 + 1], az = positions[3 * i0 + 2];
    const bx = positions[3 * i1] - ax, by = positions[3 * i1 + 1] - ay, bz = positions[3 * i1 + 2] - az;
    const cx = positions[3 * i2] - ax, cy = positions[3 * i2 + 1] - ay, cz = positions[3 * i2 + 2] - az;
    const nx = by * cz - bz * cy;
    const ny = bz * cx - bx * cz;
    const nz = bx * cy - by * cx;
    const w0 = vertToWeld[i0] * 3, w1 = vertToWeld[i1] * 3, w2 = vertToWeld[i2] * 3;
    weldNormals[w0] += nx; weldNormals[w0 + 1] += ny; weldNormals[w0 + 2] += nz;
    weldNormals[w1] += nx; weldNormals[w1 + 1] += ny; weldNormals[w1 + 2] += nz;
    weldNormals[w2] += nx; weldNormals[w2 + 1] += ny; weldNormals[w2 + 2] += nz;
  }
  const normals = new Float32Array(positions.length);
  for (let i = 0; i < vCount; i++) {
    const w = vertToWeld[i] * 3;
    const x = weldNormals[w], y = weldNormals[w + 1], z = weldNormals[w + 2];
    const len = Math.hypot(x, y, z);
    if (len > 1e-8) {
      normals[3 * i] = x / len;
      normals[3 * i + 1] = y / len;
      normals[3 * i + 2] = z / len;
    } else {
      normals[3 * i + 2] = 1;
    }
  }
  return normals;
}

function interleavePosNormal(positions: Float32Array, normals: Float32Array): Float32Array {
  const vCount = positions.length / 3;
  const out = new Float32Array(vCount * 6);
  for (let i = 0; i < vCount; i++) {
    out[6 * i] = positions[3 * i];
    out[6 * i + 1] = positions[3 * i + 1];
    out[6 * i + 2] = positions[3 * i + 2];
    out[6 * i + 3] = normals[3 * i];
    out[6 * i + 4] = normals[3 * i + 1];
    out[6 * i + 5] = normals[3 * i + 2];
  }
  return out;
}

function wireTriangleStep(triangleCount: number): number {
  return Math.max(1, Math.ceil(triangleCount / 100_000));
}

function buildWireIndices(indices: Int32Array): Uint32Array {
  const triCount = indices.length / 3;
  const step = wireTriangleStep(triCount);
  const sampled = Math.ceil(triCount / step);
  const out = new Uint32Array(sampled * 6);
  let o = 0;
  for (let t = 0; t < triCount; t += step) {
    const a = indices[3 * t], b = indices[3 * t + 1], c = indices[3 * t + 2];
    out[o++] = a; out[o++] = b;
    out[o++] = b; out[o++] = c;
    out[o++] = c; out[o++] = a;
  }
  return out.subarray(0, o);
}

function writePerspective(m: Float32Array, fovYRad: number, aspect: number, near: number, far: number): void {
  m.fill(0);
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const nf = 1.0 / (near - far);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = far * nf;
  m[11] = -1;
  m[14] = far * near * nf;
}

function writeOrtho(m: Float32Array, halfExtent: number, near: number, far: number): void {
  m.fill(0);
  const inv = 1.0 / Math.max(halfExtent, 1e-4);
  const nf = 1.0 / (near - far);
  m[0] = inv;
  m[5] = inv;
  m[10] = nf;
  m[14] = near * nf;
  m[15] = 1;
}

function writeLookAt(
  m: Float32Array,
  ex: number, ey: number, ez: number,
  tx: number, ty: number, tz: number,
): void {
  let zx = ex - tx, zy = ey - ty, zz = ez - tz;
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;

  // up = (0, 0, 1)
  let xx = -zy;
  let xy = zx;
  let xz = 0;
  len = Math.hypot(xx, xy) || 1;
  xx /= len; xy /= len;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  m[0] = xx; m[1] = yx; m[2] = zx; m[3] = 0;
  m[4] = xy; m[5] = yy; m[6] = zy; m[7] = 0;
  m[8] = xz; m[9] = yz; m[10] = zz; m[11] = 0;
  m[12] = -(xx * ex + xy * ey + xz * ez);
  m[13] = -(yx * ex + yy * ey + yz * ez);
  m[14] = -(zx * ex + zy * ey + zz * ez);
  m[15] = 1;
}

function writeMat4Mul(out: Float32Array, a: Float32Array, b: Float32Array): void {
  for (let col = 0; col < 4; col++) {
    const c4 = col * 4;
    const b0 = b[c4], b1 = b[c4 + 1], b2 = b[c4 + 2], b3 = b[c4 + 3];
    for (let row = 0; row < 4; row++) {
      out[c4 + row] = a[row] * b0 + a[4 + row] * b1 + a[8 + row] * b2 + a[12 + row] * b3;
    }
  }
}

function frontAxisVector(axis: number): [number, number, number] {
  switch (axis) {
    case 1: return [1, 0, 0];
    case 2: return [-1, 0, 0];
    case 3: return [0, 1, 0];
    case 4: return [0, -1, 0];
    case 5: return [0, 0, 1];
    case 6: return [0, 0, -1];
    default: return [0, -1, 0];
  }
}

interface MeshGpu {
  vertexBuffer: GPUBuffer;
  indexBuffer: GPUBuffer;
  indexCount: number;
  wireIndexBuffer: GPUBuffer;
  wireIndexCount: number;
  baseColor: [number, number, number];
  hasMaterial?: boolean;
  texturedVertexBuffer?: GPUBuffer;
  texturedVertexCount?: number;
  albedoTexture?: GPUTexture;
  texturedBindGroup?: GPUBindGroup;
}

// One rest/state/pose ABI for dense strands and packed card vertices.
interface MotionGpu {
  xpbdGuideCount: number;
  guideRestBuf: GPUBuffer;
  guideStateBuf: GPUBuffer;
  guidePoseBuf: GPUBuffer;
  skinBindBuf: GPUBuffer;
  xpbdBindGroup: GPUBindGroup;
  frontDir: [number, number, number];
  headCenter: [number, number, number];
  headRadius: number;
  worldUnitsPerMeter: number;
  boundsCenter: [number, number, number];
  boundsRadius: number;
  collider?: CardsBuffers['collider'];
}

interface GroomGpu extends MotionGpu {
  facial: boolean;
  pointCount: number;
  stripIndexCount: number;
  densityIndexCounts: Uint32Array;
  densityPointCounts: Uint32Array;
  densityCurveCounts: Uint32Array;
  preparedPointCount: number;
  maxChildrenSupported: number;
  pointsInBuf: GPUBuffer;
  shadePtsBuf: GPUBuffer;
  linksBuf: GPUBuffer;
  curvesBuf: GPUBuffer;
  workBufA: GPUBuffer;
  workBufB: GPUBuffer;
  evalPtsBuf: GPUBuffer;
  stripIndexBuf: GPUBuffer;
  prepareBindGroup: GPUBindGroup;
  blurBindGroupAtoB: GPUBindGroup;
  blurBindGroupBtoA: GPUBindGroup;
  evalBindGroup: GPUBindGroup;
  aoBindGroup: GPUBindGroup;
  hairShadowBindGroup: GPUBindGroup;
  hairRenderBindGroup: GPUBindGroup;
  scalp: MeshGpu;
  guideLineBuf: GPUBuffer;
  guideVertexCount: number;
  coreThreshold: number;
  referenceColor: [number, number, number];
}

export interface CardsLookDev {
  alphaMode: 'a2c' | 'mask' | 'blend';
  alphaCutoff: number;
  roughness: number;
  normalStrength: number;
}

interface CardsGpu extends MotionGpu {
  vertex: GPUBuffer;
  index: GPUBuffer;
  sortedIndex: GPUBuffer;
  textures: GPUTexture[];
  scalp: MeshGpu | null;
  bindGroup: GPUBindGroup;
  shadingGroup: GPUBindGroup;
  referenceColor: [number, number, number];
  indices: Uint32Array;
  centers: Float32Array;
  order: Uint32Array;
  keys: Uint16Array;
  bins: Uint32Array;
  sorted: Uint32Array<ArrayBuffer>;
  lastSortDir: [number, number, number];
  hasNormal: boolean;
  hasAttribute: boolean;
  opaque: boolean;
  anime: boolean;
}

export class WebGPUGroomRenderer {
  private canvas: HTMLCanvasElement;
  private device!: GPUDevice;
  private ctx!: GPUCanvasContext;
  private format!: GPUTextureFormat;
  private msaaTexture: GPUTexture | null = null;
  private msaaView: GPUTextureView | null = null;
  private depthTexture: GPUTexture | null = null;
  private depthView: GPUTextureView | null = null;
  private paused = false;
  private texW = 0;
  private texH = 0;

  private finishPreparePipeline!: GPUComputePipeline;
  private finishBlurPipeline!: GPUComputePipeline;
  private finishEvalPipeline!: GPUComputePipeline;
  private facialEvalPipeline!: GPUComputePipeline;
  private finishUniformBuf0!: GPUBuffer;
  private finishUniformBuf1!: GPUBuffer;
  private xpbdStepPipeline!: GPUComputePipeline;
  private guidePosePipeline!: GPUComputePipeline;
  private xpbdUniformBuf!: GPUBuffer;

  private hairPipeline!: GPURenderPipeline;
  private hairUniformBuf!: GPUBuffer;

  private cardsGpu: CardsGpu | null = null;
  private cardsRevision = 0;
  private cardsShadowPipeline!: GPURenderPipeline;
  private cardsA2cPipeline!: GPURenderPipeline;
  private cardsCoveredPipeline!: GPURenderPipeline;
  private cardsOpaquePipeline!: GPURenderPipeline;
  private cardsShadingBgl!: GPUBindGroupLayout;
  private cardsMaskPipeline!: GPURenderPipeline;
  private cardsCorePipeline!: GPURenderPipeline;
  private cardsFringePipeline!: GPURenderPipeline;
  private cardsBgl!: GPUBindGroupLayout;
  private cardsUniformBuf!: GPUBuffer;
  private cardsSampler!: GPUSampler;
  private readonly cardsUbo = new Float32Array(84);
  private cardsLook: CardsLookDev = { alphaMode: 'a2c', alphaCutoff: 0.35, roughness: 0.38, normalStrength: 1 };

  private backdropPipeline!: GPURenderPipeline;
  private hairShadowPipeline!: GPURenderPipeline;
  private scalpShadowPipeline!: GPURenderPipeline;
  private shadowUniformBuf!: GPUBuffer;
  private scalpShadowUniformBuf!: GPUBuffer;
  private scalpShadowBindGroup!: GPUBindGroup;
  private shadowTexture!: GPUTexture;
  private shadowTextureView!: GPUTextureView;
  private shadowDirty = true;

  private aoClearPipeline!: GPUComputePipeline;
  private aoSplatPipeline!: GPUComputePipeline;
  private aoBlurXPipeline!: GPUComputePipeline;
  private aoBlurYPipeline!: GPUComputePipeline;
  private aoBlurZPipeline!: GPUComputePipeline;
  private aoBakePipeline!: GPUComputePipeline;
  private aoBgl!: GPUBindGroupLayout;
  private aoUniformBuf!: GPUBuffer;
  private aoAtomicBuf!: GPUBuffer;
  private aoFloatBufA!: GPUBuffer;
  private aoFloatBufB!: GPUBuffer;
  private aoTex3D!: GPUTexture;
  private aoTex3DView!: GPUTextureView;
  private aoSampler!: GPUSampler;
  private aoDirty = true;
  private aoUboRaw = new ArrayBuffer(AO_UNIFORM_BYTES);
  private aoBoundsMin: [number, number, number] = [-0.5, -0.5, -0.5];
  private aoBoundsInvSpan: [number, number, number] = [1, 1, 1];
  private aoVoxelSize = 1 / AO_GRID_SIZE;

  private meshSolidPipeline!: GPURenderPipeline;
  private meshTexturedPipeline!: GPURenderPipeline;
  private meshTexturedBgl!: GPUBindGroupLayout;
  private meshSampler!: GPUSampler;
  private whiteTexture!: GPUTexture;
  private meshWirePipeline!: GPURenderPipeline;
  private linePipeline!: GPURenderPipeline;
  private scalpUniformBuf!: GPUBuffer;
  private sourceUniformBuf!: GPUBuffer;
  private solveWireUniformBuf!: GPUBuffer;
  private guideUniformBuf!: GPUBuffer;
  private scalpBindGroup!: GPUBindGroup;
  private sourceBindGroup!: GPUBindGroup;
  private solveWireBindGroup!: GPUBindGroup;
  private guideBindGroup!: GPUBindGroup;

  private sourceGpu: MeshGpu | null = null;
  private sourceFrame: { min: [number, number, number]; max: [number, number, number] } | null = null;
  private sourceBounds: [number, number, number, number] = [-0.5, 0.5, 0, 0];
  private solveVisActive = false;
  private solveVisStage = 0;
  private solveVisProgress = 0;
  private solveVisStartMs = 0;
  private groomGpu: GroomGpu | null = null;

  // Pre-allocated zero-GC scratch arrays for 60–120 FPS render loop
  private projMat = new Float32Array(16);
  private viewMat = new Float32Array(16);
  private vpMat = new Float32Array(16);
  private lightProjMat = new Float32Array(16);
  private lightViewMat = new Float32Array(16);
  private lightVpMat = new Float32Array(16);
  private hairUboArr = new Float32Array(96); // 2 mat4 + 16 vec4
  private shadowUboArr = new Float32Array(24);
  private meshUboArr = new Float32Array(36);
  private finishUboRaw0 = new ArrayBuffer(FINISH_UNIFORM_BYTES);
  private finishUboRaw1 = new ArrayBuffer(FINISH_UNIFORM_BYTES);
  private xpbdUboRaw = new ArrayBuffer(XPBD_UNIFORM_BYTES);
  private headMatrix = new Matrix4();
  private headMatrixInverse = new Matrix4();
  private headMatrixRaw = new Float32Array(16);
  private headMeshVp = new Float32Array(16);
  private headLightVp = new Float32Array(16);
  private headRotation = new Quaternion();
  private prevHeadRotation = new Quaternion();
  private yawRotation = new Quaternion();
  private bowRotation = new Quaternion();
  private rollRotation = new Quaternion();
  private headMove = new Vector3();
  private prevHeadMove = new Vector3();
  private headPivot = new Vector3();
  private headForward = new Vector3();
  private headSide = new Vector3();
  private readonly up = new Vector3(0, 0, 1);
  private headCamera = new Vector3();
  private headLight = new Vector3();
  private posedFront = new Vector3();
  private scratchVec = new Vector3();
  private lastLightFrustumDepth = 2.0;

  private xpbdParams: XpbdParams = {
    enabled: true,
    inertia: 1.0,
    stiffness: 0.50,
    damping: 0.140,
    wind: 0.0,
  };
  private lastSimTimeMs = 0;
  private simAccumulator = 0;
  private shakeTime = SHAKE_DURATION;
  private settleTime = 0;
  private orbitAccel = new Vector3();
  private orbitAccelTarget = new Vector3();
  private guidePoseReady = false;
  private lastSimShadowMs = 0;

  private finishParams: FinishParams = {
    hairTipTaper: 0.5, hairFrizzWave: 0,
    rootRadiusRatio: 1, tipRadiusRatio: 1,
    children: 2,
    density: 1.0,
    radiusScale: 1.0,
    clump: 0.45,
    flyaways: 0.35,
  };
  private shaderParams: ShaderParams = {
    hairRootShadow: 0.5, hairColorContrast: 0.5, hairSaturation: 1, hairLockVariation: 0.25,
    radialRoughness: 0.32, coat: 0,
    mode: 0,
    rootColor: [0.02, 0.012, 0.01],
    midColor: [0.07, 0.032, 0.02],
    tipColor: [0.27, 0.125, 0.06],
    lightAngleDeg: 35,
    roughness: 0.28,
    shadowStrength: 1.0,
    selfAoStrength: 0.85,
    enableAo: true,
    enableCavity: true,
    showHair: true,
    showScalp: true,
    showSource: false,
    showGuides: false,
    facialLookDev: { tipTaper: 0.5, strayAmount: 1, creviceShadow: 0.55, colorContrast: 0.5, lockVariation: 0.65 },
  };

  private camTarget: [number, number, number] = [0, 0, 0];
  private targetCamTarget: [number, number, number] = [0, 0, 0];
  private camDistance = 2.0;
  private targetCamDistance = 2.0;
  private baseCamDistance = 2.0;
  private baseCamTarget: [number, number, number] = [0, 0, 0];
  private baseCamAzimuth = -Math.PI * 0.32;
  private baseCamElevation = 0.16;
  private camAzimuth = -Math.PI * 0.32;
  private targetCamAzimuth = -Math.PI * 0.32;
  private camElevation = 0.22;
  private targetCamElevation = 0.22;
  private lastCamFrameMs = 0;
  private fovY = (38 * Math.PI) / 180;
  private interactionTarget: HTMLElement;

  private rafId = 0;
  private frameCounter = 0;
  private fpsTimer = performance.now();
  private activeUntil = performance.now() + 2000;
  private isIdle = false;
  public currentFps = 0;
  private adapterMeta: {
    vendor: string;
    architecture: string;
    device: string;
    description: string;
    isFallbackAdapter: boolean;
  } = {
    vendor: '',
    architecture: '',
    device: '',
    description: '',
    isFallbackAdapter: false,
  };
  public maxStorageBindingBytes = 128 * 1024 * 1024;
  public onFps?: (fps: number, idle: boolean) => void;
  public onGpuError?: (msg: string) => void;
  public onCameraChange?: (state: {
    azimuth: number;
    elevation: number;
    distance: number;
    baseAzimuth: number;
    baseElevation: number;
    baseDistance: number;
  }) => void;

  constructor(canvas: HTMLCanvasElement, interactionTarget?: HTMLElement) {
    this.canvas = canvas;
    this.interactionTarget = interactionTarget ?? canvas;
    this.bindCameraControls();
    window.addEventListener('resize', () => this.markActive(1200));
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        if (this.rafId) {
          cancelAnimationFrame(this.rafId);
          this.rafId = 0;
        }
        this.lastSimTimeMs = 0;
        this.lastCamFrameMs = 0;
        this.isIdle = true;
      } else if (!this.paused) {
        this.lastSimTimeMs = 0;
        this.lastCamFrameMs = 0;
        this.markActive(800);
      }
    });
  }

  private emitCamera(): void {
    this.onCameraChange?.({
      azimuth: this.camAzimuth,
      elevation: this.camElevation,
      distance: this.camDistance,
      baseAzimuth: this.baseCamAzimuth,
      baseElevation: this.baseCamElevation,
      baseDistance: this.baseCamDistance,
    });
  }

  public getCameraFrontAxis(): number {
    const cx = Math.cos(this.targetCamAzimuth);
    const cy = Math.sin(this.targetCamAzimuth);
    if (Math.abs(cx) >= Math.abs(cy)) {
      return cx >= 0 ? 1 : 2; // 1 = +X, 2 = -X
    }
    return cy >= 0 ? 3 : 4; // 3 = +Y, 4 = -Y
  }

  public resetView(): void {
    this.targetCamTarget = [...this.baseCamTarget];
    this.targetCamDistance = this.baseCamDistance;
    // Take the shortest angular path back to baseCamAzimuth
    const diff = Math.atan2(
      Math.sin(this.baseCamAzimuth - this.camAzimuth),
      Math.cos(this.baseCamAzimuth - this.camAzimuth),
    );
    this.targetCamAzimuth = this.camAzimuth + diff;
    this.targetCamElevation = this.baseCamElevation;
    this.markActive(900);
  }

  public setPaused(paused: boolean): void {
    this.paused = paused;
    if (paused) {
      if (this.rafId) {
        cancelAnimationFrame(this.rafId);
        this.rafId = 0;
      }
      this.isIdle = true;
    } else {
      this.markActive(1500);
    }
  }

  public setSolveVisual(active: boolean, stage = 0, progress01 = 0): void {
    const wasActive = this.solveVisActive;
    this.solveVisActive = active;
    this.solveVisStage = stage;
    this.solveVisProgress = Math.max(0, Math.min(1, progress01));
    if (active && !wasActive) {
      this.solveVisStartMs = performance.now();
    }
    if (active) {
      this.markActive(1200);
    } else if (wasActive) {
      this.markActive(400);
    }
  }

  public markActive(durationMs = 1200): void {
    if (this.paused) return;
    const target = performance.now() + durationMs;
    if (target > this.activeUntil) this.activeUntil = target;
    if (this.isIdle) {
      this.isIdle = false;
      this.frameCounter = 0;
      this.fpsTimer = performance.now();
      this.onFps?.(this.currentFps, false);
    }
    if (!this.rafId) {
      this.rafId = requestAnimationFrame(this.renderFrame);
    }
  }

  async init(): Promise<void> {
    if (!navigator.gpu) {
      throw new Error(
        getLang() === 'en'
          ? 'WebGPU is not supported in this browser (please use latest Chrome / Edge with hardware acceleration enabled)'
          : '当前浏览器不支持 WebGPU（请使用最新版 Chrome / Edge 并开启硬件加速）',
      );
    }

    // Try multiple adapter strategies (high-performance -> low-power -> software fallback)
    // to recover automatically when a Windows D3D12 driver hits dxil.dll / DXC load errors.
    const adapterOptions: GPURequestAdapterOptions[] = [
      { powerPreference: 'high-performance' },
      { powerPreference: 'low-power' },
      { forceFallbackAdapter: true },
    ];
    let device: GPUDevice | null = null;
    let lastErr: unknown = null;

    for (const opts of adapterOptions) {
      let adapter: GPUAdapter | null = null;
      try {
        adapter = await navigator.gpu.requestAdapter(opts);
      } catch (err) {
        lastErr = err;
        continue;
      }
      if (!adapter) continue;
      const requiredLimits: Record<string, number> = {
        maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1024 * 1024 * 1024),
        maxBufferSize: Math.min(adapter.limits.maxBufferSize, 1024 * 1024 * 1024),
      };
      try {
        device = await adapter.requestDevice({ requiredLimits });
      } catch (err1) {
        lastErr = err1;
        try {
          device = await adapter.requestDevice();
        } catch (err2) {
          lastErr = err2;
        }
      }
      if (device) {
        const info = (adapter as GPUAdapter & { info?: Record<string, unknown> }).info;
        this.adapterMeta = {
          vendor: String(info?.vendor ?? ''),
          architecture: String(info?.architecture ?? ''),
          device: String(info?.device ?? ''),
          description: String(info?.description ?? ''),
          isFallbackAdapter: Boolean(opts.forceFallbackAdapter || info?.isFallbackAdapter),
        };
        break;
      }
    }

    if (!device) {
      const rawMsg = lastErr instanceof Error ? lastErr.message : String(lastErr ?? '');
      if (/dxil\.dll|EnsureDXCLibraries|PlatformFunctionsD3D12/i.test(rawMsg)) {
        throw new Error(
          getLang() === 'en'
            ? 'WebGPU D3D12 initialization failed (dxil.dll error 87). Please update Chrome/Edge & GPU drivers, or open chrome://flags → enable Vulkan / switch ANGLE backend and relaunch.'
            : 'WebGPU 显卡驱动初始化失败（Windows D3D12 加载 dxil.dll 错误 87）。请更新 Chrome/Edge 与显卡驱动，或在 chrome://flags 中切换 ANGLE/Vulkan 图形后端后重启浏览器。',
        );
      }
      throw new Error(
        rawMsg ||
          (getLang() === 'en'
            ? 'Failed to acquire a WebGPU graphics device'
            : '未能获取 WebGPU 显卡设备'),
      );
    }

    this.device = device;
    this.maxStorageBindingBytes = this.device.limits.maxStorageBufferBindingSize;
    this.device.addEventListener('uncapturederror', (ev) => {
      const msg = (ev as GPUUncapturedErrorEvent).error?.message ?? String(ev);
      console.error('[WebGPU uncapturederror]', msg);
      this.onGpuError?.(msg);
    });
    this.device.lost.then((info) => {
      console.error('WebGPU device lost:', info.message);
      this.onGpuError?.(`WebGPU device lost: ${info.message}`);
    });

    const ctx = this.canvas.getContext('webgpu');
    if (!ctx) {
      throw new Error(getLang() === 'en' ? 'Failed to create WebGPU canvas context' : '无法创建 WebGPU Canvas 上下文');
    }
    this.ctx = ctx;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({
      device: this.device,
      format: this.format,
      alphaMode: 'premultiplied',
    });

    await this.createPipelines();
    this.resizeIfNeeded();
    this.startLoop();
  }

  private async checkShader(label: string, mod: GPUShaderModule): Promise<void> {
    const info = await mod.getCompilationInfo();
    for (const m of info.messages) {
      if (m.type === 'error') {
        const line = `[${label}:${m.lineNum}:${m.linePos}] ${m.message}`;
        console.error(line);
        this.onGpuError?.(line);
      }
    }
  }

  private async createPipelines(): Promise<void> {
    const backdropModule = this.device.createShaderModule({ label: 'backdrop.wgsl', code: backdropWgsl });
    // Facial strands have already been sculpted and tapered against skin/lip barriers.
    // Reuse the Finish bindings, but bypass scalp blur, flyaways and satellite children.
    const finishModule = this.device.createShaderModule({ label: 'finish.wgsl', code: finishWgsl + `
      @compute @workgroup_size(256)
      fn eval_facial(@builtin(global_invocation_id) gid: vec3<u32>) {
        if (gid.x >= u.activePointCount) { return; }
        let p = pointsIn[gid.x].posRad;
        evalPtsOut[gid.x] = vec4<f32>(p.xyz, p.w * u.radiusScale);
      }
    ` });
    const hairAoModule = this.device.createShaderModule({ label: 'hairAo.wgsl', code: hairAoWgsl });
    const cardsModule = this.device.createShaderModule({ label: 'hairCards.wgsl', code: hairCardsWgsl });
    const hairModule = this.device.createShaderModule({ label: 'hair.wgsl', code: hairWgsl });
    const meshModule = this.device.createShaderModule({ label: 'mesh.wgsl', code: meshWgsl });
    const shadowModule = this.device.createShaderModule({ label: 'shadow.wgsl', code: shadowWgsl });
    const xpbdModule = this.device.createShaderModule({ label: 'xpbd.wgsl', code: xpbdWgsl });
    await Promise.all([
      this.checkShader('backdrop.wgsl', backdropModule),
      this.checkShader('finish.wgsl', finishModule),
      this.checkShader('hairAo.wgsl', hairAoModule),
      this.checkShader('hair.wgsl', hairModule),
      this.checkShader('hairCards.wgsl', cardsModule),
      this.checkShader('mesh.wgsl', meshModule),
      this.checkShader('shadow.wgsl', shadowModule),
      this.checkShader('xpbd.wgsl', xpbdModule),
    ]);

    // 1024x1024 directional depth shadow texture (cached in VRAM between light/finish updates)
    this.shadowTexture = this.device.createTexture({
      size: [SHADOW_MAP_SIZE, SHADOW_MAP_SIZE],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.shadowTextureView = this.shadowTexture.createView();
    this.shadowUniformBuf = this.device.createBuffer({
      size: 96,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Studio radial vignette backdrop pipeline
    this.backdropPipeline = this.device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: backdropModule, entryPoint: 'vs_backdrop' },
      fragment: { module: backdropModule, entryPoint: 'fs_backdrop', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'always' },
      multisample: { count: 4 },
    });

    // Hair & Scalp directional shadow pipelines (depth-only, zero fragment cost!)
    const hairShadowBgl = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.hairShadowPipeline = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [hairShadowBgl] }),
      vertex: { module: shadowModule, entryPoint: 'vs_hair_shadow' },
      primitive: { topology: 'triangle-strip', stripIndexFormat: 'uint32', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });

    const scalpShadowBgl = this.device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } }],
    });
    this.scalpShadowPipeline = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [scalpShadowBgl] }),
      vertex: {
        module: shadowModule,
        entryPoint: 'vs_scalp_shadow',
        buffers: [{
          arrayStride: 24,
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 1, offset: 12, format: 'float32x3' },
          ],
        }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
    this.scalpShadowUniformBuf = this.device.createBuffer({
      size: 96,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.scalpShadowBindGroup = this.device.createBindGroup({
      layout: scalpShadowBgl,
      entries: [{ binding: 0, resource: { buffer: this.scalpShadowUniformBuf } }],
    });

    const xpbdBgl = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', minBindingSize: XPBD_UNIFORM_BYTES } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const xpbdLayout = this.device.createPipelineLayout({ bindGroupLayouts: [xpbdBgl] });
    this.xpbdStepPipeline = this.device.createComputePipeline({
      layout: xpbdLayout,
      compute: { module: xpbdModule, entryPoint: 'xpbd_step' },
    });
    this.guidePosePipeline = this.device.createComputePipeline({
      layout: xpbdLayout,
      compute: { module: xpbdModule, entryPoint: 'build_guide_pose' },
    });
    this.xpbdUniformBuf = this.device.createBuffer({
      size: XPBD_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Compute pipelines for GN Finish (prepare + 2x blur + pre-bake eval_children with XPBD skinning)
    const computeBgl = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', minBindingSize: FINISH_UNIFORM_BYTES } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });
    const computeLayout = this.device.createPipelineLayout({ bindGroupLayouts: [computeBgl] });
    this.finishPreparePipeline = this.device.createComputePipeline({
      layout: computeLayout,
      compute: { module: finishModule, entryPoint: 'prepare_parent' },
    });
    this.finishBlurPipeline = this.device.createComputePipeline({
      layout: computeLayout,
      compute: { module: finishModule, entryPoint: 'blur_pass' },
    });
    this.finishEvalPipeline = this.device.createComputePipeline({
      layout: computeLayout,
      compute: { module: finishModule, entryPoint: 'eval_children' },
    });
    this.facialEvalPipeline = this.device.createComputePipeline({
      layout: computeLayout,
      compute: { module: finishModule, entryPoint: 'eval_facial' },
    });
    this.finishUniformBuf0 = this.device.createBuffer({
      size: FINISH_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.finishUniformBuf1 = this.device.createBuffer({
      size: FINISH_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Real-Time 3D Volumetric Hair Self-AO (64^3 voxel density + separable blur + 18-dir raymarch)
    this.aoUniformBuf = this.device.createBuffer({
      size: AO_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const aoVoxelBytes = AO_VOXEL_COUNT * 4;
    this.aoAtomicBuf = this.device.createBuffer({ size: aoVoxelBytes, usage: GPUBufferUsage.STORAGE });
    this.aoFloatBufA = this.device.createBuffer({ size: aoVoxelBytes, usage: GPUBufferUsage.STORAGE });
    this.aoFloatBufB = this.device.createBuffer({ size: aoVoxelBytes, usage: GPUBufferUsage.STORAGE });
    this.aoTex3D = this.device.createTexture({
      size: [AO_GRID_SIZE, AO_GRID_SIZE, AO_GRID_SIZE],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    this.aoTex3DView = this.aoTex3D.createView({ dimension: '3d' });
    this.aoSampler = this.device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });
    this.aoBgl = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', minBindingSize: AO_UNIFORM_BYTES } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' },
        },
      ],
    });
    const aoLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.aoBgl] });
    this.aoClearPipeline = this.device.createComputePipeline({
      layout: aoLayout,
      compute: { module: hairAoModule, entryPoint: 'clear_voxels' },
    });
    this.aoSplatPipeline = this.device.createComputePipeline({
      layout: aoLayout,
      compute: { module: hairAoModule, entryPoint: 'splat_strands' },
    });
    this.aoBlurXPipeline = this.device.createComputePipeline({
      layout: aoLayout,
      compute: { module: hairAoModule, entryPoint: 'blur_x' },
    });
    this.aoBlurYPipeline = this.device.createComputePipeline({
      layout: aoLayout,
      compute: { module: hairAoModule, entryPoint: 'blur_y' },
    });
    this.aoBlurZPipeline = this.device.createComputePipeline({
      layout: aoLayout,
      compute: { module: hairAoModule, entryPoint: 'blur_z' },
    });
    this.aoBakePipeline = this.device.createComputePipeline({
      layout: aoLayout,
      compute: { module: hairAoModule, entryPoint: 'bake_ao' },
    });

    // Group 0 is shared with shadow casting; the shadow map itself lives in group 1.
    this.cardsBgl = this.device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
    ] });
    this.cardsShadingBgl = this.device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
    ] });
    const cardsLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.cardsBgl, this.cardsShadingBgl] });
    const cardBuffers: GPUVertexBufferLayout[] = [{ arrayStride: 64, attributes: [
      { shaderLocation: 0, format: 'float32x3', offset: 0 },
      { shaderLocation: 1, format: 'float32x3', offset: 12 },
      { shaderLocation: 2, format: 'float32x4', offset: 24 },
      { shaderLocation: 3, format: 'float32x2', offset: 40 },
      { shaderLocation: 4, format: 'float32x4', offset: 48 },
    ] }];
    this.cardsShadowPipeline = this.device.createRenderPipeline({
      label: 'Cards alpha-tested shadow',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.cardsBgl] }),
      vertex: { module: cardsModule, entryPoint: 'vs_cards_shadow', buffers: cardBuffers },
      fragment: { module: cardsModule, entryPoint: 'fs_cards_shadow', targets: [] },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const makeCardsPipeline = (entryPoint: string, covered = false) => {
      const fringe = entryPoint === 'fs_fringe', coverage = entryPoint === 'fs_a2c';
      return this.device.createRenderPipeline({
        label: `Cards ${entryPoint}${covered ? ' covered' : ''}`, layout: cardsLayout,
        vertex: { module: cardsModule, entryPoint: 'vs_cards', buffers: cardBuffers },
        fragment: { module: cardsModule, entryPoint, targets: [{ format: this.format,
          writeMask: coverage ? 0 : GPUColorWrite.ALL,
          blend: fringe ? {
            color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
          } : undefined }] },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: !fringe && !covered,
          depthCompare: covered ? 'equal' : 'less' },
        multisample: coverage ? { count: 4, alphaToCoverageEnabled: true } : { count: 4 },
      });
    };
    this.cardsA2cPipeline = makeCardsPipeline('fs_a2c');
    this.cardsCoveredPipeline = makeCardsPipeline('fs_opaque', true);
    this.cardsOpaquePipeline = makeCardsPipeline('fs_opaque');
    this.cardsMaskPipeline = makeCardsPipeline('fs_mask');
    this.cardsCorePipeline = makeCardsPipeline('fs_core');
    this.cardsFringePipeline = makeCardsPipeline('fs_fringe');
    this.cardsUniformBuf = this.device.createBuffer({ size: this.cardsUbo.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.cardsSampler = this.device.createSampler({ magFilter: 'linear', minFilter: 'linear',
      mipmapFilter: 'linear', maxAnisotropy: 8, addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });

    // Cinematic Marschner + Beer-Lambert Shadow + 3D Volumetric Self-AO Hair Ribbon pipeline
    const hairBgl = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    this.hairPipeline = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [hairBgl] }),
      vertex: { module: hairModule, entryPoint: 'vs_main' },
      fragment: {
        module: hairModule,
        entryPoint: 'fs_main',
        targets: [{ format: this.format }],
      },
      primitive: { topology: 'triangle-strip', stripIndexFormat: 'uint32', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
      // Pure geometric 4x MSAA (NO alphaToCoverage 2x2 screendoor dither holes in depth buffer!)
      // Each covered MSAA subsample writes (color, 1.0) so hardware resolve yields exact noise-free premultiplied alpha!
      multisample: { count: 4 },
    });
    this.hairUniformBuf = this.device.createBuffer({
      size: this.hairUboArr.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Mesh pipelines
    const meshBgl = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      ],
    });
    const meshLayout = this.device.createPipelineLayout({ bindGroupLayouts: [meshBgl] });
    const posNormLayout: GPUVertexBufferLayout = {
      arrayStride: 24,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
      ],
    };

    this.meshSolidPipeline = this.device.createRenderPipeline({
      layout: meshLayout,
      vertex: { module: meshModule, entryPoint: 'vs_mesh', buffers: [posNormLayout] },
      fragment: { module: meshModule, entryPoint: 'fs_scalp', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
      multisample: { count: 4 },
    });

    this.meshTexturedBgl = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });
    const sourceVertLayout: GPUVertexBufferLayout = {
      arrayStride: 36,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x2' },
        { shaderLocation: 3, offset: 32, format: 'unorm8x4' },
      ],
    };
    this.meshTexturedPipeline = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.meshTexturedBgl] }),
      vertex: { module: meshModule, entryPoint: 'vs_source', buffers: [sourceVertLayout] },
      fragment: { module: meshModule, entryPoint: 'fs_source', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
      multisample: { count: 4 },
    });
    this.meshSampler = this.device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
    });
    this.whiteTexture = this.device.createTexture({
      size: [1, 1],
      format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: this.whiteTexture },
      new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4, rowsPerImage: 1 },
      [1, 1],
    );

    this.meshWirePipeline = this.device.createRenderPipeline({
      layout: meshLayout,
      vertex: { module: meshModule, entryPoint: 'vs_mesh', buffers: [posNormLayout] },
      fragment: {
        module: meshModule,
        entryPoint: 'fs_wire',
        targets: [{
          format: this.format,
          blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'line-list' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' },
      multisample: { count: 4 },
    });

    this.linePipeline = this.device.createRenderPipeline({
      layout: meshLayout,
      vertex: {
        module: meshModule,
        entryPoint: 'vs_line',
        buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
      },
      fragment: { module: meshModule, entryPoint: 'fs_line', targets: [{ format: this.format }] },
      primitive: { topology: 'line-list' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
      multisample: { count: 4 },
    });

    const mkMeshUbo = () => {
      const buf = this.device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const bg = this.device.createBindGroup({ layout: meshBgl, entries: [{ binding: 0, resource: { buffer: buf } }] });
      return { buf, bg };
    };
    const s = mkMeshUbo(); this.scalpUniformBuf = s.buf; this.scalpBindGroup = s.bg;
    const src = mkMeshUbo(); this.sourceUniformBuf = src.buf; this.sourceBindGroup = src.bg;
    const sw = mkMeshUbo(); this.solveWireUniformBuf = sw.buf; this.solveWireBindGroup = sw.bg;
    const g = mkMeshUbo(); this.guideUniformBuf = g.buf; this.guideBindGroup = g.bg;
  }

  private createBufferFromData(
    data: ArrayBufferView,
    usage: GPUBufferUsageFlags,
    minBytes = 16,
    allocate = (descriptor: GPUBufferDescriptor) => this.device.createBuffer(descriptor),
  ): GPUBuffer {
    const buf = allocate({
      size: mappedBufferSize(data.byteLength, minBytes),
      usage: usage | GPUBufferUsage.COPY_DST,
      mappedAtCreation: true,
    });
    new Uint8Array(buf.getMappedRange()).set(
      new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
    );
    buf.unmap();
    return buf;
  }

  private uploadMeshGpu(
    positions: Float32Array,
    indices: Int32Array,
    baseColor: [number, number, number],
    authoredNormals?: Float32Array | null,
    upload = this.createBufferFromData.bind(this),
  ): MeshGpu {
    const normals =
      authoredNormals && authoredNormals.length === positions.length
        ? authoredNormals
        : computeVertexNormals(positions, indices);
    const interleaved = interleavePosNormal(positions, normals);
    const u32Idx = new Uint32Array(indices.buffer, indices.byteOffset, indices.length);
    const wireIdx = buildWireIndices(indices);
    return {
      vertexBuffer: upload(interleaved, GPUBufferUsage.VERTEX),
      indexBuffer: upload(u32Idx, GPUBufferUsage.INDEX),
      indexCount: u32Idx.length,
      wireIndexBuffer: upload(wireIdx, GPUBufferUsage.INDEX),
      wireIndexCount: wireIdx.length,
      baseColor,
    };
  }

  private destroyMeshGpu(m: MeshGpu | null): void {
    if (!m) return;
    m.vertexBuffer.destroy();
    m.indexBuffer.destroy();
    m.wireIndexBuffer.destroy();
    m.texturedVertexBuffer?.destroy();
    if (m.albedoTexture && m.albedoTexture !== this.whiteTexture) {
      m.albedoTexture.destroy();
    }
  }

  private destroyGroomGpu(groom: GroomGpu): void {
    groom.pointsInBuf.destroy();
    groom.shadePtsBuf.destroy();
    groom.linksBuf.destroy();
    groom.curvesBuf.destroy();
    groom.workBufA.destroy();
    groom.workBufB.destroy();
    groom.evalPtsBuf.destroy();
    groom.stripIndexBuf.destroy();
    this.destroyMotion(groom);
    groom.guideLineBuf.destroy();
    this.destroyMeshGpu(groom.scalp);
  }

  clearGroom(): void {
    if (!this.groomGpu) return;
    this.destroyGroomGpu(this.groomGpu);
    this.groomGpu = null;
    this.markActive(1200);
  }

  setSourceMesh(mesh: LoadedMesh): void {
    this.clearGroom();
    this.clearCards();
    this.destroyMeshGpu(this.sourceGpu);
    const normals =
      mesh.normals && mesh.normals.length === mesh.positions.length
        ? mesh.normals
        : computeVertexNormals(mesh.positions, mesh.indices);
    const gpu = this.uploadMeshGpu(mesh.positions, mesh.indices, mesh.baseColorLinear, normals);
    const vCount = mesh.vertexCount;
    const vUv = mesh.vertexUv ?? null;
    const vcol = mesh.vertexColors;
    // Compact 36-byte indexed vertex buffer (pos3 + norm3 + uv2 + unorm8x4 color)
    // Fits full 5M-triangle meshes (~2.55M verts = 91 MB) well under WebGPU's 256 MB maxBufferSize!
    const raw = new ArrayBuffer(vCount * 36);
    const f32 = new Float32Array(raw);
    const u32 = new Uint32Array(raw);
    for (let i = 0; i < vCount; i++) {
      const o = i * 9;
      f32[o] = mesh.positions[i * 3];
      f32[o + 1] = mesh.positions[i * 3 + 1];
      f32[o + 2] = mesh.positions[i * 3 + 2];
      f32[o + 3] = normals[i * 3];
      f32[o + 4] = normals[i * 3 + 1];
      f32[o + 5] = normals[i * 3 + 2];
      f32[o + 6] = vUv ? vUv[i * 2] : 0;
      f32[o + 7] = vUv ? vUv[i * 2 + 1] : 0;
      if (vcol) {
        const r = Math.max(0, Math.min(255, Math.round(vcol[i * 4] * 255)));
        const g = Math.max(0, Math.min(255, Math.round(vcol[i * 4 + 1] * 255)));
        const b = Math.max(0, Math.min(255, Math.round(vcol[i * 4 + 2] * 255)));
        const a = Math.max(0, Math.min(255, Math.round(vcol[i * 4 + 3] * 255)));
        u32[o + 8] = (r | (g << 8) | (b << 16) | (a << 24)) >>> 0;
      } else {
        u32[o + 8] = 0xffffffff;
      }
    }
    let albedoTex = this.whiteTexture;
    if (mesh.baseColorTex && mesh.baseColorTex.width > 0 && mesh.baseColorTex.height > 0) {
      const { width, height, rgba8 } = mesh.baseColorTex;
      albedoTex = this.device.createTexture({
        size: [width, height],
        format: 'rgba8unorm-srgb',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this.device.queue.writeTexture(
        { texture: albedoTex },
        rgba8.buffer as ArrayBuffer,
        { offset: rgba8.byteOffset, bytesPerRow: width * 4, rowsPerImage: height },
        [width, height],
      );
    }
    gpu.hasMaterial = Boolean(mesh.baseColorTex || mesh.vertexColors);
    gpu.texturedVertexBuffer = this.createBufferFromData(u32, GPUBufferUsage.VERTEX);
    gpu.texturedVertexCount = gpu.indexCount;
    gpu.albedoTexture = albedoTex;
    gpu.texturedBindGroup = this.device.createBindGroup({
      layout: this.meshTexturedBgl,
      entries: [
        { binding: 0, resource: { buffer: this.sourceUniformBuf } },
        { binding: 1, resource: this.meshSampler },
        { binding: 2, resource: albedoTex.createView() },
      ],
    });
    this.sourceGpu = gpu;
    this.sourceBounds = [
      mesh.boundsMin[2],
      mesh.boundsMax[2],
      (mesh.boundsMin[0] + mesh.boundsMax[0]) * 0.5,
      (mesh.boundsMin[1] + mesh.boundsMax[1]) * 0.5,
    ];
    this.solveVisActive = false;
    this.sourceFrame = { min: mesh.boundsMin, max: mesh.boundsMax };
    this.resetSourceView();
    this.markActive(1500);
  }

  resetSourceView(): void {
    if (this.sourceFrame) this.frameBounds(this.sourceFrame.min, this.sourceFrame.max, 4);
    this.markActive();
  }

  private stageMotion(gp: Pick<CardsBuffers, 'xpbdGuides' | 'xpbdSkinBinds' | 'xpbdGuideCount'>,
    allocate: (descriptor: GPUBufferDescriptor) => GPUBuffer) {
    const guideStateBytes = Math.max(GUIDE_STATION_BYTES, gp.xpbdGuides.byteLength);
    const guidePoseBytes = Math.max(1, gp.xpbdGuideCount * (GUIDE_KNOTS + 1)) * GUIDE_STATION_BYTES;
    const storage = (size: number) => allocate({ size, usage: GPUBufferUsage.STORAGE });
    const upload = (data: ArrayBufferView, usage: GPUBufferUsageFlags, minBytes: number) =>
      this.createBufferFromData(data, usage, minBytes, allocate);
    const guideRestBuf = upload(gp.xpbdGuides, GPUBufferUsage.STORAGE, GUIDE_STATION_BYTES);
    const guideStateBuf = storage(guideStateBytes);
    const guidePoseBuf = storage(guidePoseBytes);
    const skinBindBuf = upload(gp.xpbdSkinBinds, GPUBufferUsage.STORAGE, SKIN_BIND_BYTES);
    const xpbdBindGroup = this.device.createBindGroup({
      layout: this.xpbdStepPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.xpbdUniformBuf } },
        { binding: 1, resource: { buffer: guideRestBuf } },
        { binding: 2, resource: { buffer: guideStateBuf } },
        { binding: 3, resource: { buffer: guidePoseBuf } },
      ],
    });

    return { guideRestBuf, guideStateBuf, guidePoseBuf, skinBindBuf, xpbdBindGroup };
  }

  private destroyMotion(gpu: MotionGpu): void {
    gpu.guideRestBuf.destroy();
    gpu.guideStateBuf.destroy();
    gpu.guidePoseBuf.destroy();
    gpu.skinBindBuf.destroy();
  }

  private clearCards(): void {
    this.cardsRevision++;
    const gpu = this.cardsGpu;
    if (!gpu) return;
    this.cardsGpu = null;
    this.destroyMotion(gpu);
    gpu.vertex.destroy();
    gpu.index.destroy();
    gpu.sortedIndex.destroy();
    for (const texture of gpu.textures) texture.destroy();
    this.destroyMeshGpu(gpu.scalp);
    this.markActive();
  }

  setCardsLookDev(params: CardsLookDev): void {
    if (this.cardsLook.alphaCutoff !== params.alphaCutoff || this.cardsLook.alphaMode !== params.alphaMode) {
      this.shadowDirty = true;
    }
    this.cardsLook = { ...params };
    this.markActive();
  }

  async setCards(cards: CardsBuffers | null, isCurrent = () => true, head: SolverHeadPayload | null = null): Promise<boolean> {
    if (!cards) { this.clearCards(); return true; }
    const revision = ++this.cardsRevision;
    const device = this.device;
    const buffers: GPUBuffer[] = [], textures: GPUTexture[] = [];
    const allocate = (desc: GPUBufferDescriptor) => {
      const buffer = device.createBuffer(desc);
      buffers.push(buffer);
      return buffer;
    };
    const upload = (data: ArrayBufferView, usage: GPUBufferUsageFlags) =>
      this.createBufferFromData(data, usage, 16, allocate);
    const count = cards.stats.vertexCount;
    if (!count || !cards.indices.length || cards.indices.length % 3 || cards.positions.length !== count * 3 ||
        cards.normals.length !== count * 3 || cards.tangents.length !== count * 4 ||
        cards.uvs.length !== count * 2 || cards.colors.length !== count * 4 || cards.indices.some(i => i >= count)) {
      throw new Error('Cards v2 returned invalid triangle geometry.');
    }
    const { xpbdGuideCount, xpbdGuides, xpbdSkinBinds, collider } = cards;
    const { maxBufferSize, maxStorageBufferBindingSize, maxComputeWorkgroupsPerDimension } = device.limits;
    const poseBytes = xpbdGuideCount * (GUIDE_KNOTS + 1) * GUIDE_STATION_BYTES;
    if (!Number.isInteger(xpbdGuideCount) || xpbdGuideCount < 0 ||
        xpbdGuides.byteLength !== xpbdGuideCount * GUIDE_KNOTS * GUIDE_STATION_BYTES ||
        xpbdSkinBinds.byteLength !== count * SKIN_BIND_BYTES ||
        Math.max(poseBytes, xpbdSkinBinds.byteLength) > Math.min(maxStorageBufferBindingSize, maxBufferSize) ||
        Math.ceil(xpbdGuideCount / GUIDE_GROUP_SIZE) > maxComputeWorkgroupsPerDimension) {
      throw new Error('Invalid or unsupported Cards v2 XPBD buffer layout.');
    }
    const bmin: [number, number, number] = [Infinity, Infinity, Infinity];
    const bmax: [number, number, number] = [-Infinity, -Infinity, -Infinity];
    const filters = ['validation', 'out-of-memory', 'internal'] as const;
    for (const f of filters) device.pushErrorScope(f);
    let next: CardsGpu | undefined;
    let stagingError: unknown;
    try {
      const vertices = new Float32Array(count * 16);
      const referenceColor: [number, number, number] = [0, 0, 0];
      for (let i = 0; i < count; i++) {
        const o = i * 16;
        for (let k = 0; k < 3; k++) {
          const p = cards.positions[i * 3 + k];
          bmin[k] = Math.min(bmin[k], p); bmax[k] = Math.max(bmax[k], p);
          vertices[o + k] = p;
          vertices[o + 3 + k] = cards.normals[i * 3 + k];
          referenceColor[k] += cards.colors[i * 4 + k] / count;
        }
        for (let k = 0; k < 4; k++) {
          vertices[o + 6 + k] = cards.tangents[i * 4 + k];
          vertices[o + 12 + k] = cards.colors[i * 4 + k];
        }
        vertices[o + 10] = cards.uvs[i * 2]; vertices[o + 11] = cards.uvs[i * 2 + 1];
      }
      if (![...bmin, ...bmax].every(Number.isFinite)) throw new Error('Cards v2 returned non-finite positions.');
      const putPlane = (semantic: number, format: GPUTextureFormat, fallback: number[]) => {
        const plane = cards.atlasPlanes.find(p => p.semantic === semantic);
        if (plane && (plane.rowOrder !== 0 || plane.rgba8.length !== plane.width * plane.height * 4)) {
          throw new Error('Invalid Cards atlas layout (expected tightly packed V0-first RGBA8).');
        }
        const width = plane?.width ?? 1, height = plane?.height ?? 1;
        const mipLevelCount = 1 + Math.floor(Math.log2(Math.max(width, height)));
        const texture = device.createTexture({ size: [width, height], format, mipLevelCount,
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        textures.push(texture);
        const pixels = plane?.rgba8 ?? new Uint8Array(fallback);
        // writeTexture (unlike copyBufferToTexture) accepts an unpadded row, including 1×1.
        let mipLevel = 0;
        for (const level of cardsMipLevels(semantic, pixels, width, height)) {
          device.queue.writeTexture({ texture, mipLevel: mipLevel++ }, level.pixels as Uint8Array<ArrayBuffer>,
            { bytesPerRow: level.width * 4 }, [level.width, level.height]);
        }
        return texture.createView();
      };
      const albedo = putPlane(0x201, 'rgba8unorm-srgb', [255, 255, 255, 255]);
      const normal = putPlane(0x202, 'rgba8unorm', [128, 128, 255, 64]);
      const attr = putPlane(0x203, 'rgba8unorm', [0, 128, 128, 0]);
      const motion = this.stageMotion(cards, allocate);
      const bindGroup = device.createBindGroup({ layout: this.cardsBgl, entries: [
        { binding: 0, resource: { buffer: this.cardsUniformBuf } }, { binding: 1, resource: this.cardsSampler },
        { binding: 2, resource: albedo }, { binding: 3, resource: { buffer: motion.skinBindBuf } },
        { binding: 4, resource: { buffer: motion.guidePoseBuf } },
      ] });
      const shadingGroup = device.createBindGroup({ layout: this.cardsShadingBgl, entries: [
        { binding: 0, resource: normal }, { binding: 1, resource: attr }, { binding: 2, resource: this.shadowTextureView },
      ] });
      const indices = cards.indices;
      const centers = new Float32Array(indices.length);
      for (let i = 0; i < indices.length; i += 3) {
        for (let k = 0; k < 3; k++) {
          centers[i + k] = (cards.positions[3 * indices[i] + k] + cards.positions[3 * indices[i + 1] + k] +
            cards.positions[3 * indices[i + 2] + k]) / 3;
        }
      }
      const triangles = indices.length / 3;
      const hasAlbedo = cards.atlasPlanes.some(p => p.semantic === 0x201);
      const boundsCenter: [number, number, number] = [0, 0, 0];
      for (let k = 0; k < 3; k++) boundsCenter[k] = (bmin[k] + bmax[k]) * 0.5;
      const boundsRadius = Math.max(1e-8, Math.hypot(bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]) * 0.54);
      const fitted = !head && collider ? fittedScalp(collider) : null;
      const scalp = head ?? fitted;
      next = { ...motion, xpbdGuideCount, collider, boundsCenter, boundsRadius, referenceColor,
        headCenter: collider?.headCenter ?? boundsCenter, headRadius: collider?.skullRadius ?? boundsRadius,
        worldUnitsPerMeter: cards.groomMmWorld > 0 ? 1000 * cards.groomMmWorld
          : cards.metersPerWorldUnit > 0 ? 1 / cards.metersPerWorldUnit : 1,
        vertex: upload(vertices, GPUBufferUsage.VERTEX), index: upload(indices, GPUBufferUsage.INDEX),
        sortedIndex: upload(indices, GPUBufferUsage.INDEX), textures, bindGroup, shadingGroup,
        scalp: scalp ? this.uploadMeshGpu(scalp.positions, scalp.indices, referenceColor, fitted?.normals, upload) : null,
        frontDir: frontAxisVector(cards.frame.frontAxis), indices, centers, order: new Uint32Array(triangles),
        keys: new Uint16Array(triangles), bins: new Uint32Array(8192), sorted: new Uint32Array(indices.length), lastSortDir: [NaN, NaN, NaN],
        hasNormal: cards.atlasPlanes.some(p => p.semantic === 0x202),
        hasAttribute: cards.atlasPlanes.some(p => p.semantic === 0x203),
        opaque: cards.stats.materialMode === 1 || !hasAlbedo,
        anime: cards.stats.styleMode === 1 && cards.stats.materialMode === 1 };
    } catch (e) {
      stagingError = e;
    }
    let committed = false;
    try {
      const errors = await Promise.all(filters.map(() => device.popErrorScope()));
      if (revision !== this.cardsRevision || !isCurrent()) return false;
      const gpuError = errors.find(e => e !== null);
      if (gpuError) throw new Error(`WebGPU Cards allocation failed: ${gpuError.message}`);
      if (!next) throw stagingError ?? new Error('WebGPU Cards staging failed.');
      this.clearGroom();
      this.clearCards();
      this.cardsGpu = next;
      committed = true;
    } finally {
      if (!committed) {
        for (const buffer of buffers) buffer.destroy();
        for (const texture of textures) texture.destroy();
      }
    }
    this.solveVisActive = false;
    this.headPivot.fromArray(next.headCenter);
    this.headForward.fromArray(next.frontDir);
    this.headSide.crossVectors(this.up, this.headForward);
    this.resetXpbd();
    this.frameBounds(bmin, bmax, cards.frame.frontAxis);
    this.markActive(1500);
    return true;
  }

  private updateCardsFringeOrder(gpu: CardsGpu): void {
    // Back-to-front in the moving head frame. Keep poses on GPU: a stable
    // linear-time bucket sort of rest centroids approximates only local swing.
    const { x, y, z } = this.scratchVec.set(this.viewMat[2], this.viewMat[6], this.viewMat[10])
      .transformDirection(this.headMatrixInverse);
    const previous = gpu.lastSortDir;
    if (x === previous[0] && y === previous[1] && z === previous[2]) return;
    previous[0] = x; previous[1] = y; previous[2] = z;
    const { centers, keys, bins, order, indices, sorted, boundsCenter } = gpu;
    const mid = x * boundsCenter[0] + y * boundsCenter[1] + z * boundsCenter[2];
    const scale = bins.length / (2 * gpu.boundsRadius);
    bins.fill(0);
    for (let i = 0; i < keys.length; i++) {
      const depth = x * centers[i * 3] + y * centers[i * 3 + 1] + z * centers[i * 3 + 2];
      keys[i] = Math.max(0, Math.min(bins.length - 1, (depth - mid) * scale + bins.length / 2));
      bins[keys[i]]++;
    }
    for (let i = 1; i < bins.length; i++) bins[i] += bins[i - 1];
    for (let i = keys.length - 1; i >= 0; i--) order[--bins[keys[i]]] = i;
    for (let i = 0; i < order.length; i++) {
      const j = order[i] * 3, k = i * 3;
      sorted[k] = indices[j]; sorted[k + 1] = indices[j + 1]; sorted[k + 2] = indices[j + 2];
    }
    this.device.queue.writeBuffer(gpu.sortedIndex, 0, sorted);
  }

  getPreviewBudget(): PreviewBudget {
    const { maxBufferSize, maxStorageBufferBindingSize, maxComputeWorkgroupsPerDimension } = this.device.limits;
    const perBindingBytes = Math.min(maxBufferSize, maxStorageBufferBindingSize);
    const maxPoints = Math.min(
      2_400_000,
      Math.floor(perBindingBytes / Math.max(PARENT_POINT_BYTES, MAX_CHILDREN * EVAL_POINT_BYTES)),
      // Each curve has at least two points. Finish dispatches 64 curves per group.
      maxComputeWorkgroupsPerDimension * 64 * 2,
    );
    const mib = 1024 * 1024;
    return { maxPoints, maxPackedBytes: Math.min(384 * mib, maxPoints * 192 + 3 * mib) };
  }

  async setGroom(groom: GroomWithPreview, isCurrent: () => boolean): Promise<boolean> {
    const device = this.device;
    const stagedBuffers: GPUBuffer[] = [];
    const allocate = (descriptor: GPUBufferDescriptor): GPUBuffer => {
      const buffer = device.createBuffer(descriptor);
      stagedBuffers.push(buffer);
      return buffer;
    };
    const filters = ['validation', 'out-of-memory', 'internal'] as const;
    for (const filter of filters) device.pushErrorScope(filter);
    let next: GroomGpu | undefined;
    let stagingError: unknown;
    try {
      next = this.stageGroom(groom, allocate);
    } catch (error) {
      stagingError = error;
    }
    let committed = false;
    try {
      // Pop synchronously so frame rendering cannot submit into these scopes.
      const errors = await Promise.all(filters.map(() => device.popErrorScope()));
      if (!isCurrent()) return false;
      const error = errors.find((candidate) => candidate !== null);
      if (error) throw new Error(`WebGPU preview allocation failed: ${error.message}`);
      if (stagingError) throw stagingError;
      if (!next) throw new Error('WebGPU preview staging failed.');
      const previous = this.groomGpu;
      this.clearCards();
      this.groomGpu = next;
      committed = true;
      if (previous) this.destroyGroomGpu(previous);
    } finally {
      if (!committed) for (const buffer of stagedBuffers) buffer.destroy();
    }

    this.solveVisActive = false;
    const f = next.frontDir;
    this.camAzimuth = Math.atan2(f[1], f[0]) + 0.42;
    this.camElevation = next.facial && f[2] ? 1.32 * f[2] : 0.16;
    if (next.facial) {
      // Facial geometry can be a tiny patch of a large asset in arbitrary world units.
      this.camTarget = [...next.boundsCenter];
      this.camDistance = next.boundsRadius * 1.06 / Math.sin(this.fovY * 0.5);
      this.baseCamTarget = [...this.camTarget];
      this.baseCamDistance = this.camDistance;
      this.targetCamTarget = [...this.camTarget];
      this.targetCamDistance = this.camDistance;
      this.targetCamAzimuth = this.camAzimuth;
      this.targetCamElevation = this.camElevation;
    }
    this.baseCamAzimuth = this.camAzimuth;
    this.baseCamElevation = this.camElevation;
    this.headPivot.fromArray(groom.headCenter);
    this.headForward.fromArray(f);
    this.headSide.crossVectors(this.up, this.headForward);
    this.resetMotion();
    this.dispatchXpbdResetAndFinish(true);
    this.shadowDirty = true;
    this.aoDirty = true;
    this.emitCamera();
    this.markActive(1800);
    return true;
  }

  private stageGroom(groom: GroomWithPreview, allocate: (desc: GPUBufferDescriptor) => GPUBuffer): GroomGpu {
    const gp = groom.gpu;
    const ptCount = gp.pointCount;
    const xpbdGuideCount = gp.xpbdGuideCount;
    const { maxBufferSize, maxStorageBufferBindingSize, maxComputeWorkgroupsPerDimension } = this.device.limits;
    const storageLimit = Math.min(maxBufferSize, maxStorageBufferBindingSize);
    const parentBytes = ptCount * PARENT_POINT_BYTES;
    const shadeBytes = ptCount * SHADE_POINT_BYTES;
    const linkBytes = ptCount * LINK_BYTES;
    const curveBytes = gp.curveCount * CURVE_BYTES;
    const skinBytes = ptCount * SKIN_BIND_BYTES;
    const guideBytes = xpbdGuideCount * GUIDE_KNOTS * GUIDE_STATION_BYTES;
    const guideStateBytes = Math.max(GUIDE_STATION_BYTES, guideBytes);
    const guidePoseBytes = Math.max(GUIDE_STATION_BYTES, xpbdGuideCount * (GUIDE_KNOTS + 1) * GUIDE_STATION_BYTES);
    const workBytes = groom.facial ? FINISH_WORK_BYTES : Math.max(FINISH_WORK_BYTES, ptCount * FINISH_WORK_BYTES);
    const maxChildrenSupported = Math.min(groom.facial ? 1 : MAX_CHILDREN,
      Math.floor(storageLimit / Math.max(EVAL_POINT_BYTES, ptCount * EVAL_POINT_BYTES)));
    const evalBytes = Math.max(EVAL_POINT_BYTES, ptCount * maxChildrenSupported * EVAL_POINT_BYTES);
    if (maxChildrenSupported < 1 || Math.ceil(ptCount / 256) > maxComputeWorkgroupsPerDimension ||
        Math.ceil(gp.curveCount / 64) > maxComputeWorkgroupsPerDimension ||
        Math.ceil(xpbdGuideCount / GUIDE_GROUP_SIZE) > maxComputeWorkgroupsPerDimension) {
      throw new Error('Groom preview exceeds the WebGPU compute or evaluated point limits.');
    }
    if (gp.parentPts.byteLength !== parentBytes || gp.shadePts.byteLength !== shadeBytes ||
        gp.links.byteLength !== linkBytes || gp.curvesMeta.byteLength !== curveBytes ||
        gp.xpbdSkinBinds.byteLength !== skinBytes || gp.xpbdGuides.byteLength !== guideBytes ||
        gp.stripIndices.length !== gp.stripIndexCount || gp.guideLines.length % 6 !== 0 ||
        gp.densityIndexCounts.length !== DENSITY_BUCKETS ||
        groom.scalpPositions.length !== groom.scalpVertexCount * 3 ||
        groom.scalpIndices.length !== groom.scalpTriangleCount * 3) {
      throw new Error('Groom preview payload does not match the WebGPU buffer layout.');
    }
    const wireCount = Math.ceil(groom.scalpTriangleCount / wireTriangleStep(groom.scalpTriangleCount)) * 6;
    const storageSizes = {
      parent: mappedBufferSize(parentBytes, PARENT_POINT_BYTES), shade: mappedBufferSize(shadeBytes, SHADE_POINT_BYTES),
      links: mappedBufferSize(linkBytes, LINK_BYTES), curves: mappedBufferSize(curveBytes, CURVE_BYTES),
      skin: mappedBufferSize(skinBytes, SKIN_BIND_BYTES), guideRest: guideStateBytes,
      guideState: guideStateBytes, guidePose: guidePoseBytes, workA: workBytes, workB: workBytes, evaluated: evalBytes,
    };
    const otherSizes = {
      strip: mappedBufferSize(gp.stripIndices.byteLength), guideLines: mappedBufferSize(gp.guideLines.byteLength),
      scalpVertices: mappedBufferSize(groom.scalpVertexCount * 24),
      scalpIndices: mappedBufferSize(groom.scalpIndices.byteLength), scalpWire: mappedBufferSize(wireCount * 4),
    };
    const checkSizes = (sizes: Record<string, number>, limit: number) => {
      for (const [label, bytes] of Object.entries(sizes)) {
        if (!Number.isSafeInteger(bytes) || bytes > limit) {
          throw new Error(`WebGPU preview buffer ${label} needs ${bytes} bytes, device limit is ${limit} bytes.`);
        }
      }
    };
    checkSizes(storageSizes, storageLimit);
    checkSizes(otherSizes, maxBufferSize);

    const densityPointCounts = new Uint32Array(DENSITY_BUCKETS);
    const densityCurveCounts = new Uint32Array(DENSITY_BUCKETS);
    let nextBucket = 0;
    let nextPoint = 0;
    let lastKey = 0;
    for (let ci = 0; ci < gp.curveCount; ci++) {
      const offset = ci * 4;
      const key = gp.curvesMeta[offset], start = gp.curvesMeta[offset + 2], length = gp.curvesMeta[offset + 3];
      if (!Number.isFinite(key) || key < lastKey || key >= 1 || start !== nextPoint ||
          !Number.isInteger(length) || length < 2) throw new Error('Invalid density-sorted groom curve metadata.');
      // Match the native f32(bucket) * .01f threshold used for the strip index table.
      while (nextBucket < DENSITY_BUCKETS && key > Math.fround(nextBucket * Math.fround(0.01))) {
        densityPointCounts[nextBucket] = nextPoint;
        densityCurveCounts[nextBucket++] = ci;
      }
      nextPoint += length;
      lastKey = key;
    }
    if (nextPoint !== ptCount) throw new Error('Groom curve metadata does not cover the packed points.');
    densityPointCounts.fill(ptCount, nextBucket);
    densityCurveCounts.fill(gp.curveCount, nextBucket);

    const upload = (data: ArrayBufferView, usage: GPUBufferUsageFlags, minBytes = 16) =>
      this.createBufferFromData(data, usage, minBytes, allocate);
    const storage = (size: number) => allocate({ size, usage: GPUBufferUsage.STORAGE });
    const pointsInBuf = upload(gp.parentPts, GPUBufferUsage.STORAGE, PARENT_POINT_BYTES);
    const shadePtsBuf = upload(gp.shadePts, GPUBufferUsage.STORAGE, SHADE_POINT_BYTES);
    const linksBuf = upload(gp.links, GPUBufferUsage.STORAGE, LINK_BYTES);
    const curvesBuf = upload(gp.curvesMeta, GPUBufferUsage.STORAGE, CURVE_BYTES);
    const stripIndexBuf = upload(gp.stripIndices, GPUBufferUsage.INDEX);
    const { guideRestBuf, guideStateBuf, guidePoseBuf, skinBindBuf, xpbdBindGroup } = this.stageMotion(gp, allocate);
    const workBufA = storage(workBytes);
    const workBufB = storage(workBytes);
    const evalPtsBuf = storage(evalBytes);

    const computeBgl = this.finishPreparePipeline.getBindGroupLayout(0);
    const mkComputeBg = (ubo: GPUBuffer, workIn: GPUBuffer, workOut: GPUBuffer) =>
      this.device.createBindGroup({
        layout: computeBgl,
        entries: [
          { binding: 0, resource: { buffer: ubo } },
          { binding: 1, resource: { buffer: pointsInBuf } },
          { binding: 2, resource: { buffer: linksBuf } },
          { binding: 3, resource: { buffer: workIn } },
          { binding: 4, resource: { buffer: workOut } },
          { binding: 5, resource: { buffer: curvesBuf } },
          { binding: 6, resource: { buffer: evalPtsBuf } },
          { binding: 7, resource: { buffer: skinBindBuf } },
          { binding: 8, resource: { buffer: guidePoseBuf } },
        ],
      });

    const prepareBindGroup = mkComputeBg(this.finishUniformBuf0, workBufB, workBufA);
    const blurBindGroupAtoB = mkComputeBg(this.finishUniformBuf0, workBufA, workBufB);
    const blurBindGroupBtoA = mkComputeBg(this.finishUniformBuf1, workBufB, workBufA);
    const evalBindGroup = mkComputeBg(this.finishUniformBuf0, workBufA, workBufB);

    const aoBindGroup = this.device.createBindGroup({
      layout: this.aoBgl,
      entries: [
        { binding: 0, resource: { buffer: this.aoUniformBuf } },
        { binding: 1, resource: { buffer: evalPtsBuf } },
        { binding: 2, resource: { buffer: this.aoAtomicBuf } },
        { binding: 3, resource: { buffer: this.aoFloatBufA } },
        { binding: 4, resource: { buffer: this.aoFloatBufB } },
        { binding: 5, resource: this.aoTex3DView },
      ],
    });

    const hairShadowBindGroup = this.device.createBindGroup({
      layout: this.hairShadowPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.shadowUniformBuf } },
        { binding: 1, resource: { buffer: evalPtsBuf } },
        { binding: 2, resource: { buffer: shadePtsBuf } },
      ],
    });

    const hairRenderBindGroup = this.device.createBindGroup({
      layout: this.hairPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.hairUniformBuf } },
        { binding: 1, resource: { buffer: evalPtsBuf } },
        { binding: 2, resource: { buffer: shadePtsBuf } },
        { binding: 3, resource: this.shadowTextureView },
        { binding: 4, resource: this.aoTex3DView },
        { binding: 5, resource: this.aoSampler },
      ],
    });

    // Compute tight world bounds for the shadow orthographic frustum (sampled stride for instant speed)
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    const pStride = groom.facial ? 1 : Math.max(1, Math.floor(ptCount / 8192));
    for (let p = 0; p < ptCount; p += pStride) {
      const b = p * 16;
      const x = gp.parentPts[b], y = gp.parentPts[b + 1], z = gp.parentPts[b + 2];
      if (x < minX) minX = x; if (y < minY) minY = y; if (z < minZ) minZ = z;
      if (x > maxX) maxX = x; if (y > maxY) maxY = y; if (z > maxZ) maxZ = z;
    }
    const boundsCenter: [number, number, number] = [
      ptCount ? (minX + maxX) * 0.5 : groom.headCenter[0],
      ptCount ? (minY + maxY) * 0.5 : groom.headCenter[1],
      ptCount ? (minZ + maxZ) * 0.5 : groom.headCenter[2],
    ];
    const boundsRadius = ptCount ? Math.max(groom.facial ? 1e-7 : 0.08, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.54) : groom.headRadius;

    const guideLineBuf = upload(gp.guideLines, GPUBufferUsage.VERTEX);
    const scalp = this.uploadMeshGpu(groom.scalpPositions, groom.scalpIndices, groom.referenceColor, null, upload);

    return {
      facial: groom.facial,
      pointCount: ptCount,
      stripIndexCount: gp.stripIndexCount,
      densityIndexCounts: gp.densityIndexCounts,
      densityPointCounts,
      densityCurveCounts,
      preparedPointCount: 0,
      maxChildrenSupported,
      pointsInBuf,
      shadePtsBuf,
      linksBuf,
      curvesBuf,
      workBufA,
      workBufB,
      evalPtsBuf,
      stripIndexBuf,
      xpbdGuideCount,
      guideRestBuf,
      guideStateBuf,
      guidePoseBuf,
      skinBindBuf,
      xpbdBindGroup,
      prepareBindGroup,
      blurBindGroupAtoB,
      blurBindGroupBtoA,
      evalBindGroup,
      aoBindGroup,
      hairShadowBindGroup,
      hairRenderBindGroup,
      scalp,
      guideLineBuf,
      guideVertexCount: gp.guideLines.length / 3,
      frontDir: frontAxisVector(groom.frontAxis),
      headCenter: groom.headCenter,
      headRadius: groom.facial ? boundsRadius : groom.headRadius,
      worldUnitsPerMeter: groom.facial ? 1000 * groom.frameScale
        : typeof groom.stats.groom_mm_world === 'number' && groom.stats.groom_mm_world > 0
          ? 1000 * groom.stats.groom_mm_world : 1,
      boundsCenter,
      boundsRadius,
      coreThreshold: groom.tipRadiusWorld * 0.01,
      referenceColor: groom.referenceColor,
    };
  }

  getVisibleFiberCount(): number {
    const g = this.groomGpu;
    if (!g) return 0;
    const children = Math.max(1, Math.min(g.maxChildrenSupported, Math.round(this.finishParams.children)));
    return g.densityCurveCounts[densityBucket(this.finishParams.density)] * children;
  }

  updateXpbd(params: XpbdParams): void {
    const previous = this.xpbdParams;
    this.xpbdParams = { ...params };
    if (!params.enabled && previous.enabled) {
      this.resetXpbd();
    } else if (params.enabled && (!previous.enabled || params.wind !== previous.wind ||
        params.stiffness !== previous.stiffness || params.damping !== previous.damping)) {
      this.settleTime = Math.max(this.settleTime, 3.0);
      this.markActive();
    }
  }

  triggerHeadShake(): void {
    if ((!this.groomGpu && !this.cardsGpu) || this.groomGpu?.facial || this.shakeTime < SHAKE_DURATION) return;
    this.xpbdParams.enabled = true;
    this.shakeTime = 0;
    this.orbitAccel.set(0, 0, 0);
    this.orbitAccelTarget.set(0, 0, 0);
    this.settleTime = 6.5;
    this.markActive();
  }

  private resetMotion(): void {
    this.shakeTime = SHAKE_DURATION;
    this.settleTime = 0;
    this.orbitAccel.set(0, 0, 0);
    this.orbitAccelTarget.set(0, 0, 0);
    this.headRotation.identity();
    this.prevHeadRotation.identity();
    this.headMove.set(0, 0, 0);
    this.prevHeadMove.set(0, 0, 0);
    this.updateHeadMatrix();
    this.guidePoseReady = false;
    this.lastSimTimeMs = 0;
    this.simAccumulator = 0;
    this.lastSimShadowMs = 0;
  }

  resetXpbd(): void {
    this.resetMotion();
    if (this.groomGpu || this.cardsGpu) {
      this.dispatchXpbdResetAndFinish(false);
      this.shadowDirty = true;
      this.aoDirty = true;
    }
    this.markActive();
  }

  updateFinish(params: FinishParams): void {
    const prev = this.finishParams;
    const head = !this.groomGpu?.facial;
    const needParentBlur = params.radiusScale !== prev.radiusScale || (head && (
      params.children !== prev.children ||
      params.rootRadiusRatio !== prev.rootRadiusRatio ||
      params.tipRadiusRatio !== prev.tipRadiusRatio
    ));
    const needEval = needParentBlur || params.density !== prev.density || (head && (
      params.hairTipTaper !== prev.hairTipTaper ||
      params.hairFrizzWave !== prev.hairFrizzWave ||
      params.clump !== prev.clump ||
      params.flyaways !== prev.flyaways
    ));
    this.finishParams = { ...params };
    if (needEval && this.groomGpu) {
      this.dispatchFinishCompute(needParentBlur);
      this.shadowDirty = true;
      this.aoDirty = true;
    }
    this.markActive(1200);
  }

  updateShader(params: ShaderParams): void {
    if (params.lightAngleDeg !== this.shaderParams.lightAngleDeg || params.showScalp !== this.shaderParams.showScalp) {
      this.shadowDirty = true;
    }
    if (params.showScalp !== this.shaderParams.showScalp) {
      this.aoDirty = true;
    }
    this.shaderParams = { ...params };
    this.markActive(1200);
  }

  private writeFinishUbo(raw: ArrayBuffer, target: GPUBuffer, blurPassIndex: number): void {
    const g = this.groomGpu;
    if (!g) return;
    const u32 = new Uint32Array(raw);
    const f32 = new Float32Array(raw);
    u32[0] = g.pointCount;
    u32[1] = Math.max(1, Math.min(g.maxChildrenSupported, Math.round(this.finishParams.children)));
    u32[2] = blurPassIndex;
    const bucket = densityBucket(this.finishParams.density);
    u32[3] = g.densityCurveCounts[bucket];
    f32[4] = this.finishParams.radiusScale;
    u32[5] = g.densityPointCounts[bucket];
    f32[6] = this.finishParams.clump;
    f32[7] = this.finishParams.flyaways;
    f32[8] = g.coreThreshold;
    f32[9] = this.guidePoseReady ? 1 : 0;
    this.headRotation.toArray(f32, 12);
    this.headPivot.toArray(f32, 16);
    f32[19] = g.worldUnitsPerMeter;
    this.headMove.toArray(f32, 20);
    // FinishUniforms.headShape at byte 96. eval_facial never reads this slot.
    f32[24] = g.facial ? 0.5 : this.finishParams.hairTipTaper;
    f32[25] = g.facial ? 0 : this.finishParams.hairFrizzWave;
    f32[26] = g.facial ? 1 : this.finishParams.rootRadiusRatio;
    f32[27] = g.facial ? 1 : this.finishParams.tipRadiusRatio;
    this.device.queue.writeBuffer(target, 0, raw);
  }

  private writeXpbdUbo(g: MotionGpu, steps: number, reset: boolean, extraDamp = 0): void {
    const u32 = new Uint32Array(this.xpbdUboRaw);
    const f32 = new Float32Array(this.xpbdUboRaw);
    u32[0] = g.xpbdGuideCount;
    u32[1] = steps;
    u32[2] = reset ? 1 : 0;
    f32[4] = SIM_STEP;
    // Silky, heavy air + inter-fiber damping (~2.7/s at default 0.14) prevents undamped buzzing.
    f32[5] = 1.8 + 6.5 * this.xpbdParams.damping;
    f32[6] = 0.72 + 0.26 * this.xpbdParams.stiffness;
    f32[7] = this.xpbdParams.wind;
    this.headPivot.toArray(f32, 8);
    f32[11] = g.headRadius;
    this.headForward.toArray(f32, 12);
    f32[15] = g.worldUnitsPerMeter;
    this.prevHeadRotation.toArray(f32, 16);
    this.headRotation.toArray(f32, 20);
    this.prevHeadMove.toArray(f32, 24);
    this.headMove.toArray(f32, 28);
    f32[32] = this.orbitAccel.x;
    f32[33] = this.orbitAccel.y;
    f32[34] = this.orbitAccel.z;
    f32[35] = extraDamp;
    // Clear the fitted flag as well as the axes when returning to strands.
    f32.fill(0, 36);
    const c = g.collider;
    if (c) {
      f32.set(c.headRadii, 36);
      f32[39] = 1;
      f32[40] = c.neckCenterXY[0] - c.headCenter[0];
      f32[41] = c.neckCenterXY[1] - c.headCenter[1];
      f32[42] = c.neckZBottom - c.headCenter[2];
      f32[43] = c.neckZTop - c.headCenter[2];
      f32.set(c.neckBottomRadiiXY, 44);
      f32.set(c.neckTopRadiiXY, 46);
    }
    this.device.queue.writeBuffer(this.xpbdUniformBuf, 0, this.xpbdUboRaw);
  }

  private encodeCompute(
    enc: GPUCommandEncoder,
    pipeline: GPUComputePipeline,
    bindGroup: GPUBindGroup,
    gx: number,
    gy = 1,
    gz = 1,
  ): void {
    if (gx === 0 || gy === 0 || gz === 0) return;
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(gx, gy, gz);
    pass.end();
  }

  private encodeHairAo(enc: GPUCommandEncoder, g: GroomGpu): void {
    const children = Math.max(1, Math.min(g.maxChildrenSupported, Math.round(this.finishParams.children)));
    const activePoints = g.densityPointCounts[densityBucket(this.finishParams.density)];
    const totalEvalPts = activePoints * children;
    const half = g.boundsRadius * 1.18;
    const span = Math.max(half * 2.0, 1e-4);
    const invSpan = 1.0 / span;
    const cx = g.boundsCenter[0] + this.headMove.x;
    const cy = g.boundsCenter[1] + this.headMove.y;
    const cz = g.boundsCenter[2] + this.headMove.z;
    this.aoBoundsMin[0] = cx - half;
    this.aoBoundsMin[1] = cy - half;
    this.aoBoundsMin[2] = cz - half;
    this.aoBoundsInvSpan[0] = invSpan;
    this.aoBoundsInvSpan[1] = invSpan;
    this.aoBoundsInvSpan[2] = invSpan;
    this.aoVoxelSize = span / AO_GRID_SIZE;

    const u32 = new Uint32Array(this.aoUboRaw);
    const f32 = new Float32Array(this.aoUboRaw);
    u32[0] = activePoints;
    u32[1] = AO_GRID_SIZE;
    u32[2] = this.shaderParams.showScalp ? 1 : 0;
    u32[3] = g.pointCount;
    f32[4] = this.aoBoundsMin[0];
    f32[5] = this.aoBoundsMin[1];
    f32[6] = this.aoBoundsMin[2];
    f32[7] = 1.0 / Math.max(g.coreThreshold * 240.0, 1e-6); // invRefRadius (unit-scale invariant)
    f32[8] = invSpan;
    f32[9] = invSpan;
    f32[10] = invSpan;
    f32[11] = 1356.25 / Math.max(totalEvalPts, 32000); // strand-count invariant density normalization
    f32[12] = g.headCenter[0] + this.headMove.x;
    f32[13] = g.headCenter[1] + this.headMove.y;
    f32[14] = g.headCenter[2] + this.headMove.z;
    f32[15] = g.headRadius;
    this.device.queue.writeBuffer(this.aoUniformBuf, 0, this.aoUboRaw);

    const clearGroups = Math.ceil(AO_VOXEL_COUNT / 256);
    const splatGroups = Math.min(this.device.limits.maxComputeWorkgroupsPerDimension, Math.ceil(activePoints / 256));
    const gridGroups = AO_GRID_SIZE / 4; // 16x16x16 workgroups of 4x4x4
    this.encodeCompute(enc, this.aoClearPipeline, g.aoBindGroup, clearGroups);
    this.encodeCompute(enc, this.aoSplatPipeline, g.aoBindGroup, splatGroups, children);
    this.encodeCompute(enc, this.aoBlurXPipeline, g.aoBindGroup, gridGroups, gridGroups, gridGroups);
    this.encodeCompute(enc, this.aoBlurYPipeline, g.aoBindGroup, gridGroups, gridGroups, gridGroups);
    this.encodeCompute(enc, this.aoBlurZPipeline, g.aoBindGroup, gridGroups, gridGroups, gridGroups);
    this.encodeCompute(enc, this.aoBakePipeline, g.aoBindGroup, gridGroups, gridGroups, gridGroups);
  }

  private encodeFinish(enc: GPUCommandEncoder, g: GroomGpu, includeParentBlur: boolean): void {
    const bucket = densityBucket(this.finishParams.density);
    const activePoints = g.densityPointCounts[bucket];
    if (includeParentBlur) g.preparedPointCount = 0;
    if (activePoints === 0) return;
    this.writeFinishUbo(this.finishUboRaw0, this.finishUniformBuf0, 0);
    if (g.facial) {
      this.encodeCompute(enc, this.facialEvalPipeline, g.evalBindGroup, Math.ceil(activePoints / 256));
      return;
    }
    // Parent work is pose-independent. Refresh it before eval whenever density
    // exposes a prefix that hasn't been prepared for the current radius/children.
    if (activePoints > g.preparedPointCount) {
      this.writeFinishUbo(this.finishUboRaw1, this.finishUniformBuf1, 1);
      const groups = Math.ceil(activePoints / 256);
      this.encodeCompute(enc, this.finishPreparePipeline, g.prepareBindGroup, groups);
      this.encodeCompute(enc, this.finishBlurPipeline, g.blurBindGroupAtoB, groups);
      this.encodeCompute(enc, this.finishBlurPipeline, g.blurBindGroupBtoA, groups);
      g.preparedPointCount = activePoints;
    }
    this.encodeCompute(enc, this.finishEvalPipeline, g.evalBindGroup, Math.ceil(g.densityCurveCounts[bucket] / 64));
  }

  private dispatchXpbdResetAndFinish(includeParentBlur: boolean): void {
    const g = this.groomGpu ?? this.cardsGpu;
    if (!g) return;
    const enc = this.device.createCommandEncoder();
    if (g.xpbdGuideCount > 0) {
      this.writeXpbdUbo(g, 0, true);
      const groups = Math.ceil(g.xpbdGuideCount / GUIDE_GROUP_SIZE);
      this.encodeCompute(enc, this.xpbdStepPipeline, g.xpbdBindGroup, groups);
      // The vertex shader consumes pose directly, including on the very first frame.
      if (this.cardsGpu) this.encodeCompute(enc, this.guidePosePipeline, g.xpbdBindGroup, groups);
    }
    if (this.groomGpu) this.encodeFinish(enc, this.groomGpu, includeParentBlur);
    this.device.queue.submit([enc.finish()]);
  }

  private dispatchFinishCompute(includeParentBlur: boolean): void {
    const g = this.groomGpu;
    if (!g) return;
    const enc = this.device.createCommandEncoder();
    this.encodeFinish(enc, g, includeParentBlur);
    this.device.queue.submit([enc.finish()]);
  }

  private updateHeadMatrix(): void {
    // H(p) = pivot + translation + R * (p - pivot). Mesh shaders consume VP * H
    // and shade in mesh space using the inverse-transformed eye and light.
    this.headMatrix.makeRotationFromQuaternion(this.headRotation);
    this.scratchVec.copy(this.headPivot).applyQuaternion(this.headRotation).negate();
    this.headMatrix.setPosition(this.scratchVec.add(this.headPivot).add(this.headMove));
    this.headMatrixRaw.set(this.headMatrix.elements);
    this.headMatrixInverse.copy(this.headMatrix).invert();
  }

  private advanceHead(g: MotionGpu, dt: number): void {
    this.prevHeadRotation.copy(this.headRotation);
    this.prevHeadMove.copy(this.headMove);
    // Low-pass filter smooth camera-orbit inertial breeze without ever jerking the head mesh!
    const follow = 1 - Math.exp(-dt / 0.075);
    const targetDecay = Math.exp(-dt / 0.14);
    this.orbitAccel.lerp(this.orbitAccelTarget, follow);
    this.orbitAccelTarget.multiplyScalar(targetDecay);
    if (this.orbitAccel.lengthSq() + this.orbitAccelTarget.lengthSq() < 1e-6) {
      this.orbitAccel.set(0, 0, 0);
      this.orbitAccelTarget.set(0, 0, 0);
    }

    // Same V046.1 frame cues, quintic ramps and yaw * bow * roll order.
    this.shakeTime = Math.min(SHAKE_DURATION, this.shakeTime + dt);
    const frame = this.shakeTime * 30 + 1;
    let yaw = 0, bow = 0, roll = 0, forward = 0, side = 0, rise = 0;
    if (frame > 10 && frame <= 36) {
      const t = smoother01((frame - 10) / 26);
      yaw = -44 * t;
      roll = 9 * t;
      side = -0.08 * t;
    } else if (frame > 36 && frame <= 70) {
      const t = smoother01((frame - 36) / 34);
      yaw = -44 + 90 * t;
      roll = 9 - 21 * t;
      bow = 5 * Math.sin(Math.PI * t);
      side = -0.08 + 0.17 * t;
    } else if (frame > 70 && frame <= 98) {
      const t = smoother01((frame - 70) / 28);
      yaw = 46 * (1 - t) - 10 * Math.sin(Math.PI * t);
      roll = -12 + 32 * t;
      side = 0.09 - 0.22 * t;
    } else if (frame > 98 && frame <= 120) {
      const t = 1 - smoother01((frame - 98) / 22);
      roll = 20 * t;
      side = -0.13 * t;
    } else if (frame > 120 && frame <= 166) {
      const t = frame <= 144 ? smoother01((frame - 120) / 24) : 1 - smoother01((frame - 144) / 22);
      bow = 38 * t;
      forward = 0.20 * t;
      rise = -0.14 * t;
    }
    const radians = 0.9 * Math.PI / 180;
    this.yawRotation.setFromAxisAngle(this.up, yaw * radians);
    this.bowRotation.setFromAxisAngle(this.headSide, bow * radians);
    this.rollRotation.setFromAxisAngle(this.headForward, roll * radians);
    this.headRotation.copy(this.yawRotation).multiply(this.bowRotation).multiply(this.rollRotation).normalize();
    const radius = 0.9 * g.headRadius;
    this.headMove.copy(this.headForward).multiplyScalar(forward * radius);
    this.headMove.addScaledVector(this.headSide, side * radius).addScaledVector(this.up, rise * radius);
    this.updateHeadMatrix();
  }

  private animateGroom(enc: GPUCommandEncoder, g: MotionGpu, now: number): void {
    const previous = this.lastSimTimeMs;
    this.lastSimTimeMs = now;
    const wind = g.xpbdGuideCount > 0 && this.xpbdParams.wind > 0.005;
    const shaking = this.shakeTime < SHAKE_DURATION;
    if (!this.xpbdParams.enabled || (!wind && !shaking && this.settleTime <= 0)) {
      this.simAccumulator = 0;
      return;
    }
    this.activeUntil = Math.max(this.activeUntil, now + 200);
    // Limit catch-up after a suspended tab or a long frame. Keep a fixed h so
    // damping and compliances do not shift with display refresh rate.
    const elapsed = previous > 0 ? Math.max(0, (now - previous) * 0.001) : 1 / 60;
    this.simAccumulator = Math.min(this.simAccumulator + elapsed, SIM_STEP * MAX_SIM_STEPS);
    const steps = Math.min(MAX_SIM_STEPS, Math.floor(this.simAccumulator / SIM_STEP + 1e-7));
    if (steps === 0) return;
    const dt = steps * SIM_STEP;
    this.simAccumulator = Math.max(0, this.simAccumulator - dt);
    this.advanceHead(g, dt);
    if (!shaking && !wind) this.settleTime = Math.max(0, this.settleTime - dt);
    const settlingFinished = !shaking && !wind && this.settleTime === 0;
    // Gently glide residual velocity to zero during the final 1.2s of settle so hair never freezes abruptly.
    const extraDamp = !shaking && !wind && this.settleTime < 1.2
      ? 6.0 * smoother01(1 - this.settleTime / 1.2)
      : 0;
    if (g.xpbdGuideCount > 0) {
      this.writeXpbdUbo(g, steps, false, extraDamp);
      const groups = Math.ceil(g.xpbdGuideCount / GUIDE_GROUP_SIZE);
      this.encodeCompute(enc, this.xpbdStepPipeline, g.xpbdBindGroup, groups);
      this.encodeCompute(enc, this.guidePosePipeline, g.xpbdBindGroup, groups);
      this.guidePoseReady = true;
    }
    if (this.groomGpu) this.encodeFinish(enc, this.groomGpu, false);
    // Strands cache the expensive raster/AO for 40 ms. Card shadows follow every pose.
    if (this.cardsGpu || settlingFinished || now - this.lastSimShadowMs >= 40) {
      this.shadowDirty = true;
      this.aoDirty = true;
      this.lastSimShadowMs = now;
    }
  }

  private clampZoom(distance: number): number {
    if (this.groomGpu?.facial || this.cardsGpu) {
      return Math.max(this.baseCamDistance * 0.035, Math.min(this.baseCamDistance * 20, distance));
    }
    return Math.max(0.08, Math.min(50, distance));
  }

  private frameBounds(bmin: [number, number, number], bmax: [number, number, number], frontAxis: number): void {
    this.camTarget = [
      (bmin[0] + bmax[0]) * 0.5,
      (bmin[1] + bmax[1]) * 0.5,
      (bmin[2] + bmax[2]) * 0.5,
    ];
    const dx = bmax[0] - bmin[0], dy = bmax[1] - bmin[1], dz = bmax[2] - bmin[2];
    const radius = Math.max(this.cardsGpu ? 1e-8 : 0.05, Math.hypot(dx, dy, dz) * 0.5);
    const aspect = this.canvas.clientWidth / Math.max(1, this.canvas.clientHeight);
    const halfFov = this.cardsGpu ? Math.atan(Math.tan(this.fovY * 0.5) * Math.min(1, aspect || 1)) : this.fovY * 0.5;
    this.camDistance = (radius / Math.sin(halfFov)) * 1.06;
    const f = frontAxisVector(frontAxis);
    this.camAzimuth = Math.atan2(f[1], f[0]) + 0.42;
    this.camElevation = 0.16;
    this.targetCamTarget = [...this.camTarget];
    this.targetCamDistance = this.camDistance;
    this.targetCamAzimuth = this.camAzimuth;
    this.targetCamElevation = this.camElevation;
    this.baseCamTarget = [...this.camTarget];
    this.baseCamDistance = this.camDistance;
    this.baseCamAzimuth = this.camAzimuth;
    this.baseCamElevation = this.camElevation;
    this.emitCamera();
  }

  private resizeIfNeeded(): void {
    // Allow up to 2.0 native DPR so HiDPI screens avoid fractional CSS scaling moire on thin hair strands
    const dpr = Math.min(window.devicePixelRatio || 1, 2.0);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (w === this.texW && h === this.texH && this.msaaTexture && this.depthTexture) return;
    this.texW = w;
    this.texH = h;
    this.canvas.width = w;
    this.canvas.height = h;
    this.msaaTexture?.destroy();
    this.depthTexture?.destroy();
    this.msaaTexture = this.device.createTexture({
      size: [w, h],
      sampleCount: 4,
      format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.msaaView = this.msaaTexture.createView();
    this.depthTexture = this.device.createTexture({
      size: [w, h],
      sampleCount: 4,
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthView = this.depthTexture.createView();
  }

  private stepCameraSmoothing(nowMs: number): void {
    const dt = this.lastCamFrameMs > 0 ? Math.min(0.05, Math.max(0.001, (nowMs - this.lastCamFrameMs) * 0.001)) : 1 / 60;
    this.lastCamFrameMs = nowMs;
    const alpha = 1 - Math.exp(-dt / 0.042);

    const dAz = this.targetCamAzimuth - this.camAzimuth;
    const dEl = this.targetCamElevation - this.camElevation;
    const dDist = this.targetCamDistance - this.camDistance;
    const dTx = this.targetCamTarget[0] - this.camTarget[0];
    const dTy = this.targetCamTarget[1] - this.camTarget[1];
    const dTz = this.targetCamTarget[2] - this.camTarget[2];

    const residual =
      Math.abs(dAz) + Math.abs(dEl) + Math.abs(dDist) * 0.5 + Math.abs(dTx) + Math.abs(dTy) + Math.abs(dTz);
    if (residual < 1e-4) {
      if (residual > 0) {
        this.camAzimuth = this.targetCamAzimuth;
        this.camElevation = this.targetCamElevation;
        this.camDistance = this.targetCamDistance;
        this.camTarget[0] = this.targetCamTarget[0];
        this.camTarget[1] = this.targetCamTarget[1];
        this.camTarget[2] = this.targetCamTarget[2];
        this.emitCamera();
      }
      return;
    }

    this.camAzimuth += dAz * alpha;
    this.camElevation += dEl * alpha;
    this.camDistance += dDist * alpha;
    this.camTarget[0] += dTx * alpha;
    this.camTarget[1] += dTy * alpha;
    this.camTarget[2] += dTz * alpha;
    this.emitCamera();
    this.activeUntil = Math.max(this.activeUntil, nowMs + 160);
  }

  private renderSceneAtCurrentCamera(
    nowStart: number,
    skipAnim: boolean,
    offscreen?: {
      width: number;
      height: number;
      msaaView: GPUTextureView;
      depthView: GPUTextureView;
      resolveView: GPUTextureView;
    },
  ): void {
    const msaaView = offscreen ? offscreen.msaaView : this.msaaView;
    const depthView = offscreen ? offscreen.depthView : this.depthView;
    const targetW = offscreen ? offscreen.width : this.texW;
    const targetH = offscreen ? offscreen.height : this.texH;
    if (!msaaView || !depthView || targetW <= 0 || targetH <= 0) return;

    const cosEl = Math.cos(this.camElevation);
    const ex = this.camTarget[0] + this.camDistance * cosEl * Math.cos(this.camAzimuth);
    const ey = this.camTarget[1] + this.camDistance * cosEl * Math.sin(this.camAzimuth);
    const ez = this.camTarget[2] + this.camDistance * Math.sin(this.camElevation);

    const aspect = targetW / Math.max(1, targetH);
    const near = Math.max((this.groomGpu?.facial || this.cardsGpu) ? 1e-8 : 0.002, this.camDistance * 0.01);
    const far = Math.max(20.0, this.camDistance * 20.0);
    writePerspective(this.projMat, this.fovY, aspect, near, far);
    writeLookAt(this.viewMat, ex, ey, ez, this.camTarget[0], this.camTarget[1], this.camTarget[2]);
    writeMat4Mul(this.vpMat, this.projMat, this.viewMat);

    const front = this.groomGpu?.frontDir ?? this.cardsGpu?.frontDir ?? [0, -1, 0];
    const baseAngle = Math.atan2(front[1], front[0]) + (this.shaderParams.lightAngleDeg * Math.PI) / 180;
    const klLen = Math.hypot(Math.cos(baseAngle) * 0.78, Math.sin(baseAngle) * 0.78, 0.62);
    const lx = (Math.cos(baseAngle) * 0.78) / klLen;
    const ly = (Math.sin(baseAngle) * 0.78) / klLen;
    const lz = 0.62 / klLen;
    const flLen = Math.hypot(-ly, lx, 0.35);
    const flx = -ly / flLen, fly = lx / flLen, flz = 0.35 / flLen;
    const rlLen = Math.hypot(-lx, -ly, 0.65);
    const rlx = -lx / rlLen, rly = -ly / rlLen, rlz = 0.65 / rlLen;

    const solvePreviewing = Boolean(this.solveVisActive && this.sourceGpu);
    const solveAnimSec = this.solveVisActive ? (nowStart - this.solveVisStartMs) * 0.001 : 0;
    if (solvePreviewing && !skipAnim) {
      this.activeUntil = Math.max(this.activeUntil, nowStart + 250);
    }

    const writeMeshUbo = (
      buf: GPUBuffer,
      r: number, g: number, b: number, a: number,
      headSpace = false,
      applySolveVis = false,
    ) => {
      const m = this.meshUboArr;
      m.set(headSpace ? this.headMeshVp : this.vpMat, 0);
      m[16] = headSpace ? this.headCamera.x : ex;
      m[17] = headSpace ? this.headCamera.y : ey;
      m[18] = headSpace ? this.headCamera.z : ez;
      m[20] = headSpace ? this.headLight.x : lx;
      m[21] = headSpace ? this.headLight.y : ly;
      m[22] = headSpace ? this.headLight.z : lz;
      m[24] = r; m[25] = g; m[26] = b; m[27] = a;
      if (applySolveVis && this.solveVisActive) {
        m[28] = this.solveVisStage;
        m[29] = this.solveVisProgress;
        m[30] = solveAnimSec;
        m[31] = 1.0;
      } else {
        m[28] = 0; m[29] = 0; m[30] = 0; m[31] = 0;
      }
      m[32] = this.sourceBounds[0];
      m[33] = this.sourceBounds[1];
      m[34] = this.sourceBounds[2];
      m[35] = this.sourceBounds[3];
      this.device.queue.writeBuffer(buf, 0, m);
    };

    const enc = this.device.createCommandEncoder();
    const cards = this.cardsGpu;
    const drawCards = cards && !solvePreviewing && this.shaderParams.showHair;
    const blendCards = drawCards && !cards.opaque && this.cardsLook.alphaMode === 'blend';
    const a2cCards = drawCards && !cards.opaque && this.cardsLook.alphaMode === 'a2c';
    const preview = this.groomGpu ?? cards;
    if (preview) {
      const g = preview;
      if (!skipAnim && !this.groomGpu?.facial) this.animateGroom(enc, g, nowStart);
      writeMat4Mul(this.headMeshVp, this.vpMat, this.headMatrixRaw);
      this.headCamera.set(ex, ey, ez).applyMatrix4(this.headMatrixInverse);
      this.headLight.set(lx, ly, lz).transformDirection(this.headMatrixInverse);

      // Refresh the directional shadow when light, geometry or Finish changes.
      if (this.shadowDirty && (!cards || (drawCards && this.shaderParams.shadowStrength > 0.01))) {
        this.shadowDirty = false;
        const r = g.boundsRadius;
        const nearL = 0.05 * r;
        const farL = 4.2 * r;
        this.lastLightFrustumDepth = farL - nearL;
        const center = this.scratchVec.fromArray(g.boundsCenter);
        if (cards) center.applyMatrix4(this.headMatrix);
        writeOrtho(this.lightProjMat, r * 1.06, nearL, farL);
        writeLookAt(this.lightViewMat, center.x + lx * (2.1 * r), center.y + ly * (2.1 * r),
          center.z + lz * (2.1 * r), center.x, center.y, center.z);
        writeMat4Mul(this.lightVpMat, this.lightProjMat, this.lightViewMat);

        const su = this.shadowUboArr;
        su.set(this.lightVpMat, 0);
        su[16] = lx; su[17] = ly; su[18] = lz; su[19] = this.groomGpu?.pointCount ?? 0;
        su[20] = (r * 2.12) / SHADOW_MAP_SIZE * 0.72; // shadow texel floor so thin wisps cast soft volumetric shadow
        su[21] = 0; su[22] = 0; su[23] = 0;
        this.device.queue.writeBuffer(this.shadowUniformBuf, 0, su);
        writeMat4Mul(this.headLightVp, this.lightVpMat, this.headMatrixRaw);
        this.device.queue.writeBuffer(this.scalpShadowUniformBuf, 0, this.headLightVp);

        const spass = enc.beginRenderPass({
          colorAttachments: [],
          depthStencilAttachment: {
            view: this.shadowTextureView,
            depthClearValue: 1.0,
            depthLoadOp: 'clear',
            depthStoreOp: 'store',
          },
        });
        if (g.scalp && this.shaderParams.showScalp) {
          spass.setPipeline(this.scalpShadowPipeline);
          spass.setBindGroup(0, this.scalpShadowBindGroup);
          spass.setVertexBuffer(0, g.scalp.vertexBuffer);
          spass.setIndexBuffer(g.scalp.indexBuffer, 'uint32');
          spass.drawIndexed(g.scalp.indexCount);
        }
        if (cards) {
          spass.setPipeline(this.cardsShadowPipeline);
          spass.setBindGroup(0, cards.bindGroup);
          spass.setVertexBuffer(0, cards.vertex);
          spass.setIndexBuffer(cards.index, 'uint32');
          spass.drawIndexed(cards.indices.length);
        } else if (this.groomGpu && this.groomGpu.stripIndexCount > 0) {
          const g = this.groomGpu;
          const bucket = Math.max(0, Math.min(100, Math.ceil(this.finishParams.density * 100)));
          const drawCount = g.densityIndexCounts[bucket] ?? g.stripIndexCount;
          if (drawCount > 0) {
            spass.setPipeline(this.hairShadowPipeline);
            spass.setBindGroup(0, g.hairShadowBindGroup);
            spass.setIndexBuffer(g.stripIndexBuf, 'uint32');
            const instances = Math.max(1, Math.min(g.maxChildrenSupported, Math.round(this.finishParams.children)));
            spass.drawIndexed(drawCount, instances, 0, 0, 0);
          }
        }
        spass.end();
      }

      if (this.groomGpu) {
        const g = this.groomGpu;
        if (this.aoDirty) {
          this.aoDirty = false;
          // The cranial AO volume seeds an opaque skull sphere. Use the solver's
          // per-CV inner AO and true shadow map only for a facial binding patch.
          if (!g.facial) this.encodeHairAo(enc, g);
        }

        const u = this.hairUboArr;
        u.set(this.vpMat, 0);
        u.set(this.lightVpMat, 16);
        u[32] = ex; u[33] = ey; u[34] = ez; u[35] = targetH;
        this.posedFront.copy(this.headForward).applyQuaternion(this.headRotation);
        u[36] = g.headCenter[0] + this.headMove.x;
        u[37] = g.headCenter[1] + this.headMove.y;
        u[38] = g.headCenter[2] + this.headMove.z;
        u[39] = g.headRadius;
        u[40] = this.posedFront.x; u[41] = this.posedFront.y; u[42] = this.posedFront.z; u[43] = g.pointCount;
        u[44] = lx; u[45] = ly; u[46] = lz; u[47] = this.shaderParams.mode;
        u[48] = flx; u[49] = fly; u[50] = flz; u[51] = this.shaderParams.roughness;
        u[52] = rlx; u[53] = rly; u[54] = rlz; u[55] = this.shaderParams.shadowStrength;
        u[56] = this.lastLightFrustumDepth; u[57] = SHADOW_MAP_SIZE; u[58] = g.headRadius; u[59] = 0;
        u[60] = this.shaderParams.rootColor[0]; u[61] = this.shaderParams.rootColor[1]; u[62] = this.shaderParams.rootColor[2]; u[63] = this.shaderParams.enableAo ? 1 : 0;
        const midSrc = this.shaderParams.mode === 3 ? this.shaderParams.midColor : g.referenceColor;
        u[64] = midSrc[0]; u[65] = midSrc[1]; u[66] = midSrc[2]; u[67] = !g.facial && this.shaderParams.enableCavity ? 1 : 0;
        u[68] = this.shaderParams.tipColor[0]; u[69] = this.shaderParams.tipColor[1]; u[70] = this.shaderParams.tipColor[2]; u[71] = 1.0 / Math.tan(this.fovY * 0.5);
        u[72] = this.aoBoundsMin[0]; u[73] = this.aoBoundsMin[1]; u[74] = this.aoBoundsMin[2]; u[75] = g.facial ? 0 : this.shaderParams.selfAoStrength;
        u[76] = this.aoBoundsInvSpan[0]; u[77] = this.aoBoundsInvSpan[1]; u[78] = this.aoBoundsInvSpan[2]; u[79] = this.aoVoxelSize;
        const look = this.shaderParams.facialLookDev;
        u[80] = g.facial ? look.tipTaper : 0.5;
        u[81] = g.facial ? look.strayAmount : 1;
        u[82] = g.facial ? look.creviceShadow : 1;
        u[83] = g.facial ? look.colorContrast : 0;
        u[84] = g.facial ? look.lockVariation : 0; u[85] = 0; u[86] = 0; u[87] = 0;
        // RenderUniforms.headLook at byte 352, headMaterial at 368. Never inherit
        // a pending head style when the committed preview is facial.
        u[88] = g.facial ? 0.5 : this.shaderParams.hairRootShadow;
        u[89] = g.facial ? 0.5 : this.shaderParams.hairColorContrast;
        u[90] = g.facial ? 1 : this.shaderParams.hairSaturation;
        u[91] = g.facial ? 0.25 : this.shaderParams.hairLockVariation;
        u[92] = g.facial ? 0.32 : this.shaderParams.radialRoughness;
        u[93] = g.facial ? 0 : this.shaderParams.coat;
        u[94] = 0; u[95] = 0;
        this.device.queue.writeBuffer(this.hairUniformBuf, 0, u);
      }

      // Match groom_setup.py ensure_matte_scalp root-shadow color formula
      let baseR = g.referenceColor[0], baseG = g.referenceColor[1], baseB = g.referenceColor[2];
      if (this.shaderParams.mode === 1) { baseR = 0.24; baseG = 0.145; baseB = 0.109; }
      else if (this.shaderParams.mode === 2) { baseR = 0.68; baseG = 0.43; baseB = 0.19; }
      else if (this.shaderParams.mode === 3) { baseR = this.shaderParams.rootColor[0]; baseG = this.shaderParams.rootColor[1]; baseB = this.shaderParams.rootColor[2]; }
      else if (this.shaderParams.mode === 4) { baseR = 0.024; baseG = 0.074; baseB = 0.361; }
      const lum = 0.2126 * baseR + 0.7152 * baseG + 0.0722 * baseB;
      const val = Math.max(0.024, Math.min(0.24, lum * 0.42));
      const peak = Math.max(baseR, baseG, baseB, 1e-6);
      writeMeshUbo(
        this.scalpUniformBuf,
        val * (0.62 + 0.38 * baseR / peak),
        val * (0.62 + 0.38 * baseG / peak),
        val * (0.62 + 0.38 * baseB / peak),
        1.0,
        true,
      );
      if (this.shaderParams.showGuides) {
        writeMeshUbo(this.guideUniformBuf, 0.22, 0.88, 1.0, 1.0, true);
      }
    }

    if (drawCards) {
      // queue.writeBuffer precedes the entire command buffer (including the shadow pass).
      const sp = this.shaderParams, look = this.cardsLook;
      const u = this.cardsUbo;
      u.set(this.vpMat, 0);
      u.set(this.lightVpMat, 16);
      u.set(this.headMatrixRaw, 32);
      u.set([ex, ey, ez, cards.worldUnitsPerMeter, lx, ly, lz, sp.mode,
        flx, fly, flz, sp.roughness, rlx, rly, rlz, sp.shadowStrength,
        look.alphaMode === 'blend' ? 0.35 : look.alphaCutoff, cards.hasNormal ? look.normalStrength : 0,
        Number(!cards.opaque), cards.xpbdGuideCount,
        Number(cards.anime), Number(cards.hasNormal), Number(cards.hasAttribute),
        this.lastLightFrustumDepth / Math.max(cards.headRadius, 1e-8)], 48);
      u.set(sp.rootColor, 72);
      u.set(sp.midColor, 76);
      u.set(sp.tipColor, 80);
      this.device.queue.writeBuffer(this.cardsUniformBuf, 0, u);
      if (blendCards) this.updateCardsFringeOrder(cards);
    }
    const hasResult = Boolean(this.groomGpu || cards);
    const showSolveWire = Boolean(solvePreviewing && this.solveVisStage <= 2.2);
    if (this.sourceGpu && (!hasResult || solvePreviewing || this.shaderParams.showSource)) {
      if (hasResult && !solvePreviewing) {
        writeMeshUbo(this.sourceUniformBuf, 0.45, 0.72, 1.0, 0.22, Boolean(preview), false);
      } else {
        const c = this.sourceGpu.baseColor;
        if (this.sourceGpu.hasMaterial) {
          writeMeshUbo(this.sourceUniformBuf, c[0], c[1], c[2], 1.0, false, true);
        } else {
          writeMeshUbo(this.sourceUniformBuf, c[0] * 0.72 + 0.16, c[1] * 0.72 + 0.16, c[2] * 0.72 + 0.16, 1.0, false, true);
        }
        if (showSolveWire) {
          const wireAlpha = this.solveVisStage < 1.5 ? 0.28 : 0.14;
          writeMeshUbo(this.solveWireUniformBuf, 0.34, 0.86, 1.0, wireAlpha, false, false);
        }
      }
    }

    const viewTex = offscreen ? offscreen.resolveView : this.ctx.getCurrentTexture().createView();
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: msaaView,
        resolveTarget: viewTex,
        // Transparent premultiplied clear so the 3D hair & scalp composite cleanly over the
        // studio grey backdrop AND physically occlude the floating 3D spatial frosted-glass UI!
        clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 0.0 },
        loadOp: 'clear',
        storeOp: 'discard',
      }],
      depthStencilAttachment: {
        view: depthView,
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    pass.setBlendConstant({ r: 0.0, g: 0.0, b: 0.0, a: 1.0 });

    if ((!hasResult || solvePreviewing) && this.sourceGpu) {
      if (this.sourceGpu.texturedVertexBuffer && this.sourceGpu.texturedBindGroup && this.sourceGpu.texturedVertexCount) {
        pass.setPipeline(this.meshTexturedPipeline);
        pass.setBindGroup(0, this.sourceGpu.texturedBindGroup);
        pass.setVertexBuffer(0, this.sourceGpu.texturedVertexBuffer);
        pass.setIndexBuffer(this.sourceGpu.indexBuffer, 'uint32');
        pass.drawIndexed(this.sourceGpu.indexCount);
      } else {
        pass.setPipeline(this.meshSolidPipeline);
        pass.setBindGroup(0, this.sourceBindGroup);
        pass.setVertexBuffer(0, this.sourceGpu.vertexBuffer);
        pass.setIndexBuffer(this.sourceGpu.indexBuffer, 'uint32');
        pass.drawIndexed(this.sourceGpu.indexCount);
      }
      if (showSolveWire) {
        pass.setPipeline(this.meshWirePipeline);
        pass.setBindGroup(0, this.solveWireBindGroup);
        pass.setVertexBuffer(0, this.sourceGpu.vertexBuffer);
        pass.setIndexBuffer(this.sourceGpu.wireIndexBuffer, 'uint32');
        pass.drawIndexed(this.sourceGpu.wireIndexCount);
      }
    }

    if (preview?.scalp && !solvePreviewing && this.shaderParams.showScalp) {
      pass.setPipeline(this.meshSolidPipeline);
      pass.setBindGroup(0, this.scalpBindGroup);
      pass.setVertexBuffer(0, preview.scalp.vertexBuffer);
      pass.setIndexBuffer(preview.scalp.indexBuffer, 'uint32');
      pass.drawIndexed(preview.scalp.indexCount);
    }

    if (drawCards) {
      pass.setBindGroup(0, cards.bindGroup);
      pass.setBindGroup(1, cards.shadingGroup);
      pass.setVertexBuffer(0, cards.vertex);
      pass.setIndexBuffer(cards.index, 'uint32');
      if (a2cCards) {
        pass.setPipeline(this.cardsA2cPipeline);
        pass.drawIndexed(cards.indices.length);
      }
      pass.setPipeline(cards.opaque ? this.cardsOpaquePipeline : a2cCards ? this.cardsCoveredPipeline
        : blendCards ? this.cardsCorePipeline : this.cardsMaskPipeline);
      pass.drawIndexed(cards.indices.length);
      if (blendCards) {
        pass.setPipeline(this.cardsFringePipeline);
        pass.setIndexBuffer(cards.sortedIndex, 'uint32');
        pass.drawIndexed(cards.indices.length);
      }
    }

    if (this.groomGpu && !solvePreviewing && this.shaderParams.showHair && this.groomGpu.stripIndexCount > 0) {
      const bucket = Math.max(0, Math.min(100, Math.ceil(this.finishParams.density * 100)));
      const drawCount = this.groomGpu.densityIndexCounts[bucket] ?? this.groomGpu.stripIndexCount;
      if (drawCount > 0) {
        pass.setPipeline(this.hairPipeline);
        pass.setBindGroup(0, this.groomGpu.hairRenderBindGroup);
        pass.setIndexBuffer(this.groomGpu.stripIndexBuf, 'uint32');
        const instances = Math.max(1, Math.min(this.groomGpu.maxChildrenSupported, Math.round(this.finishParams.children)));
        pass.drawIndexed(drawCount, instances, 0, 0, 0);
      }
    }

    if (this.groomGpu && !solvePreviewing && this.shaderParams.showGuides && this.groomGpu.guideVertexCount > 0) {
      pass.setPipeline(this.linePipeline);
      pass.setBindGroup(0, this.guideBindGroup);
      pass.setVertexBuffer(0, this.groomGpu.guideLineBuf);
      pass.draw(this.groomGpu.guideVertexCount);
    }

    if (hasResult && !solvePreviewing && this.sourceGpu && this.shaderParams.showSource) {
      pass.setPipeline(this.meshWirePipeline);
      pass.setBindGroup(0, this.sourceBindGroup);
      pass.setVertexBuffer(0, this.sourceGpu.vertexBuffer);
      pass.setIndexBuffer(this.sourceGpu.wireIndexBuffer, 'uint32');
      pass.drawIndexed(this.sourceGpu.wireIndexCount);
    }

    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  private renderFrame = (): void => {
    this.rafId = 0;
    if (this.paused || document.hidden) return;
    const nowStart = performance.now();
    this.resizeIfNeeded();
    if (!this.msaaView || !this.depthView) return;
    this.stepCameraSmoothing(nowStart);

    this.renderSceneAtCurrentCamera(nowStart, false);

    this.frameCounter++;
    const now = performance.now();
    if (now - this.fpsTimer >= 450) {
      this.currentFps = Math.round((this.frameCounter * 1000) / (now - this.fpsTimer));
      this.frameCounter = 0;
      this.fpsTimer = now;
      this.onFps?.(this.currentFps, false);
    }

    if (now < this.activeUntil) {
      this.rafId = requestAnimationFrame(this.renderFrame);
    } else {
      this.isIdle = true;
      this.onFps?.(this.currentFps, true);
    }
  };

  public getDeviceInfo(): GpuDeviceSnapshot {
    return {
      vendor: this.adapterMeta.vendor,
      architecture: this.adapterMeta.architecture,
      device: this.adapterMeta.device,
      description: this.adapterMeta.description,
      isFallbackAdapter: this.adapterMeta.isFallbackAdapter,
      maxBufferSize: this.device?.limits?.maxBufferSize ?? 0,
      maxStorageBufferBindingSize: this.maxStorageBindingBytes,
      canvasSize: [this.texW, this.texH],
      currentFps: this.currentFps,
    };
  }

  /** Renders a 3×2 6-view contact sheet completely offscreen (zero swapchain flicker / zero deadlock). */
  public async captureRenderCanvas(tileSize = 512): Promise<HTMLCanvasElement | null> {
    if (!this.device || this.paused) return null;
    const cols = 3;
    const rows = 2;
    // Align tile width to 64px so bytesPerRow = tile * 4 is always a multiple of 256 for copyTextureToBuffer
    const tile = Math.max(256, Math.min(640, Math.round(tileSize / 64) * 64));
    const bytesPerRow = tile * 4;
    const bufSize = bytesPerRow * tile;

    const msaaTex = this.device.createTexture({
      size: [tile, tile],
      sampleCount: 4,
      format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const depthTex = this.device.createTexture({
      size: [tile, tile],
      sampleCount: 4,
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const resolveTex = this.device.createTexture({
      size: [tile, tile],
      format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const readBuf = this.device.createBuffer({
      size: bufSize,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const offscreen = {
      width: tile,
      height: tile,
      msaaView: msaaTex.createView(),
      depthView: depthTex.createView(),
      resolveView: resolveTex.createView(),
    };

    const sheet = document.createElement('canvas');
    sheet.width = cols * tile;
    sheet.height = rows * tile;
    const ctx2d = sheet.getContext('2d');
    const tileCanvas = document.createElement('canvas');
    tileCanvas.width = tile;
    tileCanvas.height = tile;
    const tileCtx = tileCanvas.getContext('2d');

    const savedAz = this.camAzimuth;
    const savedEl = this.camElevation;
    const savedDist = this.camDistance;
    const savedTarget: [number, number, number] = [...this.camTarget];

    try {
      if (!ctx2d || !tileCtx) return null;
      const front = this.groomGpu?.frontDir ?? this.cardsGpu?.frontDir ?? [0, -1, 0];
      const frontAngle = Math.atan2(front[1], front[0]);
      const views: Array<{ label: string; az: number; el: number }> = [
        { label: 'FRONT', az: frontAngle, el: 0.08 },
        { label: '3/4', az: frontAngle + 0.55, el: 0.16 },
        { label: 'LEFT', az: frontAngle + Math.PI * 0.5, el: 0.08 },
        { label: 'BACK', az: frontAngle + Math.PI, el: 0.08 },
        { label: 'RIGHT', az: frontAngle - Math.PI * 0.5, el: 0.08 },
        { label: 'TOP', az: frontAngle, el: 1.38 },
      ];

      const isBgra = this.format === 'bgra8unorm';
      const now = performance.now();
      const rgba = new Uint8ClampedArray(tile * tile * 4);

      this.camDistance = this.baseCamDistance * 0.98;
      this.camTarget = [...this.baseCamTarget];

      for (let i = 0; i < views.length; i++) {
        const v = views[i];
        this.camAzimuth = v.az;
        this.camElevation = v.el;
        this.renderSceneAtCurrentCamera(now, true, offscreen);

        const copyEnc = this.device.createCommandEncoder();
        copyEnc.copyTextureToBuffer(
          { texture: resolveTex },
          { buffer: readBuf, bytesPerRow, rowsPerImage: tile },
          [tile, tile, 1],
        );
        this.device.queue.submit([copyEnc.finish()]);

        await readBuf.mapAsync(GPUMapMode.READ);
        const mapped = new Uint8Array(readBuf.getMappedRange());
        // Un-premultiply alpha and swizzle BGRA -> RGBA when needed
        for (let p = 0; p < mapped.length; p += 4) {
          const a = mapped[p + 3];
          const b0 = mapped[p];
          const g0 = mapped[p + 1];
          const r0 = mapped[p + 2];
          const r = isBgra ? r0 : b0;
          const g = g0;
          const b = isBgra ? b0 : r0;
          if (a > 0 && a < 255) {
            const inv = 255 / a;
            rgba[p] = Math.min(255, Math.round(r * inv));
            rgba[p + 1] = Math.min(255, Math.round(g * inv));
            rgba[p + 2] = Math.min(255, Math.round(b * inv));
          } else {
            rgba[p] = r;
            rgba[p + 1] = g;
            rgba[p + 2] = b;
          }
          rgba[p + 3] = a;
        }
        readBuf.unmap();

        tileCtx.putImageData(new ImageData(rgba, tile, tile), 0, 0);

        const col = i % cols;
        const row = Math.floor(i / cols);
        const dx = col * tile;
        const dy = row * tile;

        const grad = ctx2d.createRadialGradient(
          dx + tile * 0.5, dy + tile * 0.46, 0,
          dx + tile * 0.5, dy + tile * 0.5, tile * 0.72,
        );
        grad.addColorStop(0, '#b2b9c4');
        grad.addColorStop(1, '#8c94a1');
        ctx2d.fillStyle = grad;
        ctx2d.fillRect(dx, dy, tile, tile);
        ctx2d.drawImage(tileCanvas, dx, dy);

        ctx2d.fillStyle = 'rgba(15, 23, 42, 0.54)';
        ctx2d.fillRect(dx + 10, dy + 10, 56, 20);
        ctx2d.fillStyle = '#f8fafc';
        ctx2d.font = '600 11px system-ui, -apple-system, sans-serif';
        ctx2d.textBaseline = 'middle';
        ctx2d.fillText(v.label, dx + 18, dy + 20);
      }

      ctx2d.strokeStyle = 'rgba(255, 255, 255, 0.32)';
      ctx2d.lineWidth = 1;
      for (let c = 1; c < cols; c++) {
        ctx2d.beginPath();
        ctx2d.moveTo(c * tile + 0.5, 0);
        ctx2d.lineTo(c * tile + 0.5, sheet.height);
        ctx2d.stroke();
      }
      ctx2d.beginPath();
      ctx2d.moveTo(0, tile + 0.5);
      ctx2d.lineTo(sheet.width, tile + 0.5);
      ctx2d.stroke();

      return sheet;
    } finally {
      this.camAzimuth = savedAz;
      this.camElevation = savedEl;
      this.camDistance = savedDist;
      this.camTarget = savedTarget;
      tileCanvas.width = 0;
      tileCanvas.height = 0;
      readBuf.destroy();
      resolveTex.destroy();
      depthTex.destroy();
      msaaTex.destroy();
    }
  }

  private startLoop(): void {
    this.markActive(1500);
  }

  private feedOrbitHairInertia(dx: number, dy: number): void {
    if ((!this.groomGpu && !this.cardsGpu) || !this.xpbdParams.enabled || this.shakeTime < SHAKE_DURATION) return;
    const speed = Math.hypot(dx, dy);
    if (speed > 2.5 && this.xpbdParams.inertia > 0.01) {
      const inertia = this.xpbdParams.inertia;
      const gain = Math.min(1.0, (speed - 2.5) / 14.0) * inertia;
      const rightX = -Math.sin(this.camAzimuth);
      const rightY = Math.cos(this.camAzimuth);
      const impulse = Math.max(-7.5, Math.min(7.5, -dx * 0.14 * gain));
      this.orbitAccelTarget.set(
        Math.max(-9.0, Math.min(9.0, this.orbitAccelTarget.x + rightX * impulse)),
        Math.max(-9.0, Math.min(9.0, this.orbitAccelTarget.y + rightY * impulse)),
        0,
      );
      this.settleTime = Math.max(this.settleTime, 4.5);
    }
  }

  private bindCameraControls(): void {
    let orbiting = false;
    let primaryPointerId = -1;
    let lastX = 0, lastY = 0;
    let lastTrackpadMs = 0;
    let safariGestureBaseDist = this.targetCamDistance;
    const activePointers = new Map<number, { x: number; y: number }>();
    let pinchLastDist = 0;
    const target = this.interactionTarget;

    target.addEventListener('contextmenu', (e) => e.preventDefault());

    // Double-click / double-tap empty studio backdrop smoothly resets camera framing
    target.addEventListener('dblclick', (e) => {
      e.preventDefault();
      this.resetView();
    });

    target.addEventListener('pointerdown', (e) => {
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      try {
        target.setPointerCapture(e.pointerId);
      } catch {
        // ignore synthetic events
      }
      if (activePointers.size === 2) {
        orbiting = false;
        const pts = Array.from(activePointers.values());
        pinchLastDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        return;
      }
      if (e.button !== 0) return;
      orbiting = true;
      primaryPointerId = e.pointerId;
      lastX = e.clientX;
      lastY = e.clientY;
    });

    target.addEventListener('pointermove', (e) => {
      if (activePointers.has(e.pointerId)) {
        activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      }
      // Two-finger touchscreen pinch-to-zoom (pan disabled so hair always stays centered)
      if (activePointers.size === 2) {
        const pts = Array.from(activePointers.values());
        const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        if (pinchLastDist > 8 && dist > 8) {
          const zoomRatio = pinchLastDist / dist;
          this.targetCamDistance = this.clampZoom(this.targetCamDistance * zoomRatio);
        }
        pinchLastDist = dist;
        this.markActive(800);
        return;
      }
      if (!orbiting || e.pointerId !== primaryPointerId) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      this.targetCamAzimuth -= dx * 0.0075;
      this.targetCamElevation = Math.max(-1.45, Math.min(1.45, this.targetCamElevation + dy * 0.0075));
      this.feedOrbitHairInertia(dx, dy);
      this.markActive(800);
    });

    const endDrag = (e: PointerEvent) => {
      activePointers.delete(e.pointerId);
      if (e.pointerId === primaryPointerId || activePointers.size === 0) {
        orbiting = false;
        primaryPointerId = -1;
        pinchLastDist = 0;
      }
    };
    target.addEventListener('pointerup', endDrag);
    target.addEventListener('pointercancel', endDrag);

    // Unified Precision Trackpad + Mouse Wheel handler (orbit + zoom only; pan disabled):
    // - Trackpad two-finger pinch (ctrlKey) -> smooth zoom
    // - Trackpad two-finger swipe -> smooth 3D orbit around centered hair
    // - Discrete mouse scroll wheel -> smooth zoom
    const handleWheel = (e: WheelEvent, fromWindow = false) => {
      const targetEl = e.target as HTMLElement | null;
      // Always allow native smooth two-finger scroll inside the 27-sample grid (unless pinching!)
      if (!e.ctrlKey && targetEl?.closest('.sample-grid')) return;

      // Always suppress browser page pinch-zoom anywhere in the app
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        if (!fromWindow) e.stopPropagation();
        if (this.paused) return;
        const clampedDy = Math.max(-60, Math.min(60, e.deltaY));
        const factor = Math.exp(clampedDy * 0.0085);
        this.targetCamDistance = this.clampZoom(this.targetCamDistance * factor);
        lastTrackpadMs = performance.now();
        this.markActive(800);
        return;
      }

      if (fromWindow) return; // Non-pinch wheel over UI cards does not hijack viewport
      e.preventDefault();
      if (this.paused) return;

      const now = performance.now();
      const absX = Math.abs(e.deltaX);
      const absY = Math.abs(e.deltaY);
      const isFinePixel = e.deltaMode === 0;
      // Trackpad two-finger swipes emit fine pixel deltas (often < 48px) and/or non-zero deltaX,
      // whereas stepped mouse wheels emit discrete >= 50px vertical-only notches (e.g. 100 / 120).
      const looksLikeMouseNotch =
        e.deltaMode !== 0 || (absX === 0 && absY >= 48 && Math.abs(absY % 10) < 0.01 && now - lastTrackpadMs > 320);
      const isTrackpad = isFinePixel && !looksLikeMouseNotch;

      if (isTrackpad) {
        lastTrackpadMs = now;
        // Natural two-finger trackpad orbit around centered hair
        const dx = -e.deltaX;
        const dy = -e.deltaY;
        this.targetCamAzimuth -= dx * 0.0062;
        this.targetCamElevation = Math.max(-1.45, Math.min(1.45, this.targetCamElevation + dy * 0.0062));
        this.feedOrbitHairInertia(dx * 0.72, dy * 0.72);
      } else {
        const lineScale = e.deltaMode === 1 ? 24 : 1;
        const factor = Math.exp(e.deltaY * lineScale * 0.0011);
        this.targetCamDistance = this.clampZoom(this.targetCamDistance * factor);
      }
      this.markActive(800);
    };

    target.addEventListener('wheel', (e) => handleWheel(e, false), { passive: false });
    window.addEventListener('wheel', (e) => {
      if (e.ctrlKey || e.metaKey) handleWheel(e, true);
    }, { passive: false });

    // Safari / macOS WebKit native trackpad pinch gesture events
    const onGestureStart = (e: Event) => {
      e.preventDefault();
      safariGestureBaseDist = this.targetCamDistance;
    };
    const onGestureChange = (e: Event) => {
      e.preventDefault();
      if (this.paused) return;
      const scale = (e as unknown as { scale?: number }).scale ?? 1;
      if (scale > 0.05) {
        this.targetCamDistance = this.clampZoom(safariGestureBaseDist / scale);
        this.markActive(800);
      }
    };
    window.addEventListener('gesturestart', onGestureStart, { passive: false });
    window.addEventListener('gesturechange', onGestureChange, { passive: false });
  }

  dispose(): void {
    cancelAnimationFrame(this.rafId);
  }
}
