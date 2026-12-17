import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import { getLang } from './i18n';
import type {
  LoadedMesh,
  MeshDiagnostics,
  MeshPart,
  MeshWarningKind,
  SolverHeadPayload,
  SolverMeshPayload,
} from './types';

let sharedDracoLoader: DRACOLoader | null = null;
let dracoIdleTimer: number | null = null;
let dracoInFlight = 0;

function getDracoLoader(): DRACOLoader {
  if (dracoIdleTimer !== null) {
    window.clearTimeout(dracoIdleTimer);
    dracoIdleTimer = null;
  }
  if (!sharedDracoLoader) {
    sharedDracoLoader = new DRACOLoader();
    sharedDracoLoader.setDecoderPath('./draco/');
    // 1 Draco WASM worker avoids retaining 4x ~150MB worker heaps in RAM
    sharedDracoLoader.setWorkerLimit(1);
  }
  return sharedDracoLoader;
}

function scheduleDracoDispose(): void {
  if (dracoIdleTimer !== null) {
    window.clearTimeout(dracoIdleTimer);
  }
  dracoIdleTimer = window.setTimeout(() => {
    dracoIdleTimer = null;
    if (dracoInFlight === 0 && sharedDracoLoader) {
      sharedDracoLoader.dispose();
      sharedDracoLoader = null;
    }
  }, 10000);
}

function disposeObject3D(root: THREE.Object3D): void {
  const disposedTex = new Set<THREE.Texture>();
  const disposeTex = (tex: unknown) => {
    if (!(tex instanceof THREE.Texture) || disposedTex.has(tex)) return;
    disposedTex.add(tex);
    const img = tex.image as { close?: () => void } | null | undefined;
    if (img && typeof img.close === 'function') {
      try {
        img.close();
      } catch {
        // ignore already closed ImageBitmap
      }
    }
    tex.dispose();
  };
  root.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh)) return;
    obj.geometry?.dispose();
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const mat of mats) {
      if (!mat) continue;
      for (const val of Object.values(mat as unknown as Record<string, unknown>)) {
        disposeTex(val);
      }
      mat.dispose();
    }
  });
}

function extractTextureRgba8(
  tex: THREE.Texture | null | undefined,
  maxSize = 1024,
  bleedAlpha = false,
): { width: number; height: number; rgba8: Uint8Array; alphaCutoutRatio: number } | null {
  if (!tex || !tex.image) return null;
  const img = tex.image as HTMLImageElement | ImageBitmap | HTMLCanvasElement;
  const srcW = (img as HTMLImageElement).naturalWidth || img.width || 0;
  const srcH = (img as HTMLImageElement).naturalHeight || img.height || 0;
  if (!srcW || !srcH) return null;

  const scale = Math.min(1, maxSize / Math.max(srcW, srcH));
  const w = Math.max(1, Math.round(srcW * scale));
  const h = Math.max(1, Math.round(srcH * scale));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.drawImage(img as CanvasImageSource, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h).data;
  const out = new Uint8Array(data.buffer.slice(0));
  canvas.width = 0;
  canvas.height = 0;

  const pixelCount = w * h;
  let alphaLt128 = 0;
  let alphaLt48 = 0;
  let rSum = 0;
  let gSum = 0;
  let bSum = 0;
  let opaqueCount = 0;
  for (let i = 0; i < pixelCount; i++) {
    const o = i * 4;
    const a = out[o + 3];
    if (a < 128) alphaLt128++;
    if (a < 48) {
      alphaLt48++;
    } else {
      rSum += out[o];
      gSum += out[o + 1];
      bSum += out[o + 2];
      opaqueCount++;
    }
  }
  const alphaCutoutRatio = alphaLt128 / Math.max(1, pixelCount);

  // Inpaint transparent hair-card / UV-padding holes via fast 4-neighbor RGB dilation so
  // alpha=0 black pixels never create dark zebra stripes or fool aperture/mannequin filtering.
  if (bleedAlpha && alphaLt48 > 0 && opaqueCount > 0) {
    let valid = new Uint8Array(pixelCount);
    let nextValid = new Uint8Array(pixelCount);
    const nextRgb = new Uint8Array(pixelCount * 3);
    for (let i = 0; i < pixelCount; i++) {
      const o = i * 4;
      if (out[o + 3] >= 48) {
        valid[i] = 1;
        out[o + 3] = 255;
      }
    }
    const maxPasses = Math.min(28, Math.max(8, Math.round(Math.max(w, h) / 24)));
    for (let pass = 0; pass < maxPasses; pass++) {
      let filled = 0;
      nextValid.set(valid);
      for (let y = 0; y < h; y++) {
        const row = y * w;
        for (let x = 0; x < w; x++) {
          const idx = row + x;
          if (valid[idx]) continue;
          let sr = 0;
          let sg = 0;
          let sb = 0;
          let cnt = 0;
          if (x > 0 && valid[idx - 1]) {
            const o = (idx - 1) * 4;
            sr += out[o]; sg += out[o + 1]; sb += out[o + 2]; cnt++;
          }
          if (x + 1 < w && valid[idx + 1]) {
            const o = (idx + 1) * 4;
            sr += out[o]; sg += out[o + 1]; sb += out[o + 2]; cnt++;
          }
          if (y > 0 && valid[idx - w]) {
            const o = (idx - w) * 4;
            sr += out[o]; sg += out[o + 1]; sb += out[o + 2]; cnt++;
          }
          if (y + 1 < h && valid[idx + w]) {
            const o = (idx + w) * 4;
            sr += out[o]; sg += out[o + 1]; sb += out[o + 2]; cnt++;
          }
          if (cnt > 0) {
            const n3 = idx * 3;
            nextRgb[n3] = Math.round(sr / cnt);
            nextRgb[n3 + 1] = Math.round(sg / cnt);
            nextRgb[n3 + 2] = Math.round(sb / cnt);
            nextValid[idx] = 1;
            filled++;
          }
        }
      }
      if (filled === 0) break;
      for (let i = 0; i < pixelCount; i++) {
        if (!valid[i] && nextValid[i]) {
          const o = i * 4;
          const n3 = i * 3;
          out[o] = nextRgb[n3];
          out[o + 1] = nextRgb[n3 + 1];
          out[o + 2] = nextRgb[n3 + 2];
          out[o + 3] = 255;
        }
      }
      const tmp = valid;
      valid = nextValid;
      nextValid = tmp;
    }
    const meanR = Math.round(rSum / opaqueCount);
    const meanG = Math.round(gSum / opaqueCount);
    const meanB = Math.round(bSum / opaqueCount);
    for (let i = 0; i < pixelCount; i++) {
      if (!valid[i]) {
        const o = i * 4;
        out[o] = meanR;
        out[o + 1] = meanG;
        out[o + 2] = meanB;
        out[o + 3] = 255;
      }
    }
  }

  return { width: w, height: h, rgba8: out, alphaCutoutRatio };
}

function isObjectVisible(obj: THREE.Object3D): boolean {
  for (let cur: THREE.Object3D | null = obj; cur; cur = cur.parent) {
    if (!cur.visible) return false;
  }
  return true;
}

/**
 * Snap near-coincident seam vertices (UV seams, Draco/Meshopt quantization drift,
 * multi-primitive boundaries) to bit-identical float32 coordinates without disturbing
 * per-corner UVs or normals, then propagate consistent winding & outward shell orientation.
 */
function repairAndDiagnoseUserMesh(
  positions: Float32Array,
  indices: Int32Array,
  triangleUv: Float32Array | null,
  boundsMin: [number, number, number],
  boundsMax: [number, number, number],
  alphaCutoutRatio: number,
  hasDoubleSideMat: boolean,
): { diagnostics: MeshDiagnostics; normalsInvalidated: boolean } {
  const vCount = positions.length / 3;
  const tCount = indices.length / 3;
  const dx = boundsMax[0] - boundsMin[0];
  const dy = boundsMax[1] - boundsMin[1];
  const dz = boundsMax[2] - boundsMin[2];
  const diag = Math.hypot(dx, dy, dz);
  const bboxVol = Math.max(dx * dy * dz, 1e-12);
  const aspectTallRatio = dz / Math.max(dx, dy, 1e-6);

  // Leave dense topology to the native solver; unknown is not evidence of a closed shell.
  if (tCount > 500_000 || diag <= 1e-9) {
    const warningKind: MeshWarningKind =
      alphaCutoutRatio > 0.14 ? 'hair_cards' : aspectTallRatio > 2.65 ? 'full_body' : null;
    return {
      diagnostics: {
        boundaryRatio: null,
        componentCount: null,
        alphaCutoutRatio,
        repairedSeams: 0,
        repairedWindingTris: 0,
        warningKind,
      },
      normalsInvalidated: false,
    };
  }

  // Pass 1: Spatial-hash position welding (eps = 1e-5 * diag, exact 51-bit integer cell keys)
  const eps = Math.max(diag * 1e-5, 1e-7);
  const eps2 = eps * eps;
  const invCell = 1.0 / eps;
  const minX = boundsMin[0];
  const minY = boundsMin[1];
  const minZ = boundsMin[2];
  const weldedId = new Int32Array(vCount);
  const nextInCell = new Int32Array(vCount).fill(-1);
  const cellHead = new Map<number, number>();
  let repairedSeams = 0;

  for (let i = 0; i < vCount; i++) {
    const o = i * 3;
    const x = positions[o];
    const y = positions[o + 1];
    const z = positions[o + 2];
    const gx = Math.floor((x - minX) * invCell);
    const gy = Math.floor((y - minY) * invCell);
    const gz = Math.floor((z - minZ) * invCell);

    let found = -1;
    let bestD2 = eps2;
    for (let ox = -1; ox <= 1; ox++) {
      const cx = (gx + ox) & 0x1ffff;
      for (let oy = -1; oy <= 1; oy++) {
        const cy = (gy + oy) & 0x1ffff;
        for (let oz = -1; oz <= 1; oz++) {
          const cz = (gz + oz) & 0x1ffff;
          const key = (cx * 131072 + cy) * 131072 + cz;
          let cur = cellHead.get(key);
          while (cur !== undefined && cur !== -1) {
            const co = cur * 3;
            const ddx = x - positions[co];
            const ddy = y - positions[co + 1];
            const ddz = z - positions[co + 2];
            const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if (d2 <= bestD2) {
              bestD2 = d2;
              found = cur;
              if (d2 === 0) break;
            }
            cur = nextInCell[cur];
          }
          if (bestD2 === 0) break;
        }
        if (bestD2 === 0) break;
      }
      if (bestD2 === 0) break;
    }

    if (found >= 0) {
      weldedId[i] = found;
      const fo = found * 3;
      if (positions[o] !== positions[fo] || positions[o + 1] !== positions[fo + 1] || positions[o + 2] !== positions[fo + 2]) {
        positions[o] = positions[fo];
        positions[o + 1] = positions[fo + 1];
        positions[o + 2] = positions[fo + 2];
        repairedSeams++;
      }
    } else {
      weldedId[i] = i;
      const key = (((gx & 0x1ffff) * 131072) + (gy & 0x1ffff)) * 131072 + (gz & 0x1ffff);
      const prev = cellHead.get(key);
      nextInCell[i] = prev === undefined ? -1 : prev;
      cellHead.set(key, i);
    }
  }
  cellHead.clear();

  // Pass 2: Build manifold edge adjacency for winding consistency & topology diagnostics
  // Store first two incident triangles per undirected edge (lo, hi):
  // packed = (tri << 1) | (sameOrder ? 0 : 1), where sameOrder means triangle edge went lo -> hi.
  const edgeMap = new Map<number, number>();
  const edgeSecond = new Map<number, number>();
  const edgeMulti = new Set<number>();
  const edgeStride = Math.max(vCount + 1, 1);

  for (let t = 0; t < tCount; t++) {
    const w0 = weldedId[indices[3 * t]];
    const w1 = weldedId[indices[3 * t + 1]];
    const w2 = weldedId[indices[3 * t + 2]];
    if (w0 === w1 || w1 === w2 || w2 === w0) continue;
    const pairs: [number, number][] = [[w0, w1], [w1, w2], [w2, w0]];
    for (let e = 0; e < 3; e++) {
      const a = pairs[e][0];
      const b = pairs[e][1];
      const lo = a < b ? a : b;
      const hi = a < b ? b : a;
      const key = lo * edgeStride + hi;
      const entry = (t << 1) | (a < b ? 0 : 1);
      if (!edgeMap.has(key)) {
        edgeMap.set(key, entry);
      } else if (!edgeSecond.has(key)) {
        edgeSecond.set(key, entry);
      } else {
        edgeMulti.add(key);
      }
    }
  }

  let boundaryEdges = 0;
  let inconsistentEdges = 0;
  const totalEdges = edgeMap.size;
  // Adjacency lists for 2-face manifold edges: adjTri[3*t + slot] = neighborTri, adjFlip[3*t + slot] = 1 if same dir
  const adjTri = new Int32Array(tCount * 3).fill(-1);
  const adjSameDir = new Uint8Array(tCount * 3);
  const triDeg = new Uint8Array(tCount);
  const triBoundaryCnt = new Uint8Array(tCount);

  for (const [key, e1] of edgeMap) {
    if (edgeMulti.has(key)) continue;
    const e2 = edgeSecond.get(key);
    const t1 = e1 >> 1;
    if (e2 === undefined) {
      boundaryEdges++;
      triBoundaryCnt[t1]++;
      continue;
    }
    const t2 = e2 >> 1;
    if (t1 === t2) continue;
    const sameDir = ((e1 & 1) === (e2 & 1)) ? 1 : 0;
    if (sameDir) inconsistentEdges++;
    const d1 = triDeg[t1];
    if (d1 < 3) {
      adjTri[t1 * 3 + d1] = t2;
      adjSameDir[t1 * 3 + d1] = sameDir;
      triDeg[t1] = d1 + 1;
    }
    const d2 = triDeg[t2];
    if (d2 < 3) {
      adjTri[t2 * 3 + d2] = t1;
      adjSameDir[t2 * 3 + d2] = sameDir;
      triDeg[t2] = d2 + 1;
    }
  }
  edgeMap.clear();
  edgeSecond.clear();
  edgeMulti.clear();

  const flipTri = (t: number) => {
    const tmp = indices[3 * t + 1];
    indices[3 * t + 1] = indices[3 * t + 2];
    indices[3 * t + 2] = tmp;
    if (triangleUv) {
      const o = 6 * t;
      const u1 = triangleUv[o + 2];
      const v1 = triangleUv[o + 3];
      triangleUv[o + 2] = triangleUv[o + 4];
      triangleUv[o + 3] = triangleUv[o + 5];
      triangleUv[o + 4] = u1;
      triangleUv[o + 5] = v1;
    }
  };

  // BFS connected components + consistent winding propagation + closed-shell outward volume fix
  const visited = new Uint8Array(tCount);
  const triFlipState = new Uint8Array(tCount);
  const queue = new Int32Array(tCount);
  let componentCount = 0;
  let repairedWindingTris = 0;
  const cx = (boundsMin[0] + boundsMax[0]) * 0.5;
  const cy = (boundsMin[1] + boundsMax[1]) * 0.5;
  const cz = (boundsMin[2] + boundsMax[2]) * 0.5;
  let globalRadDot = 0;
  let globalArea = 0;

  for (let seed = 0; seed < tCount; seed++) {
    if (visited[seed]) continue;
    visited[seed] = 1;
    triFlipState[seed] = 0;
    let qHead = 0;
    let qTail = 0;
    queue[qTail++] = seed;

    while (qHead < qTail) {
      const u = queue[qHead++];
      const uFlip = triFlipState[u];
      const deg = triDeg[u];
      for (let k = 0; k < deg; k++) {
        const v = adjTri[u * 3 + k];
        if (v < 0 || visited[v]) continue;
        visited[v] = 1;
        triFlipState[v] = uFlip ^ adjSameDir[u * 3 + k];
        queue[qTail++] = v;
      }
    }

    if (qTail >= 4) componentCount++;

    // Keep the majority original orientation inside each component
    let flipVotes = 0;
    if (inconsistentEdges > 0) {
      for (let i = 0; i < qTail; i++) {
        if (triFlipState[queue[i]]) flipVotes++;
      }
      const invertMajority = flipVotes > qTail / 2;
      for (let i = 0; i < qTail; i++) {
        const t = queue[i];
        const shouldFlip = invertMajority ? triFlipState[t] === 0 : triFlipState[t] === 1;
        if (shouldFlip) {
          flipTri(t);
          repairedWindingTris++;
        }
      }
    }

    // Measure component signed volume & openness to fix completely inside-out closed shells
    let compVol = 0;
    let compBound = 0;
    let compRadDot = 0;
    let compArea = 0;
    for (let i = 0; i < qTail; i++) {
      const t = queue[i];
      compBound += triBoundaryCnt[t];
      const i0 = indices[3 * t] * 3;
      const i1 = indices[3 * t + 1] * 3;
      const i2 = indices[3 * t + 2] * 3;
      const ax = positions[i0], ay = positions[i0 + 1], az = positions[i0 + 2];
      const bx = positions[i1], by = positions[i1 + 1], bz = positions[i1 + 2];
      const cxp = positions[i2], cyp = positions[i2 + 1], czp = positions[i2 + 2];
      compVol += (ax * (by * czp - bz * cyp) - ay * (bx * czp - bz * cxp) + az * (bx * cyp - by * cxp)) / 6.0;
      const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
      const e2x = cxp - ax, e2y = cyp - ay, e2z = czp - az;
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      const area2 = Math.hypot(nx, ny, nz);
      if (area2 > 1e-12) {
        const mx = (ax + bx + cxp) / 3 - cx;
        const my = (ay + by + cyp) / 3 - cy;
        const mz = (az + bz + czp) / 3 - cz;
        const ml = Math.hypot(mx, my, mz) || 1;
        compRadDot += (nx * mx + ny * my + nz * mz) / ml;
        compArea += area2;
      }
    }

    const compBoundRatio = compBound / Math.max(1, qTail * 1.5);
    if (qTail >= 12 && compBoundRatio < 0.12 && compVol < -1e-6 * bboxVol) {
      for (let i = 0; i < qTail; i++) {
        flipTri(queue[i]);
        repairedWindingTris++;
      }
      compRadDot = -compRadDot;
    }
    globalRadDot += compRadDot;
    globalArea += compArea;
  }

  const boundaryRatio = boundaryEdges / Math.max(1, totalEdges);
  const avgRadDot = globalRadDot / Math.max(1e-9, globalArea);
  if (boundaryRatio >= 0.12 && avgRadDot < -0.25) {
    for (let t = 0; t < tCount; t++) {
      flipTri(t);
    }
    repairedWindingTris = tCount;
  }

  let warningKind: MeshWarningKind = null;
  if (
    (alphaCutoutRatio > 0.12 && boundaryRatio > 0.16) ||
    (boundaryRatio > 0.42 && componentCount >= 6) ||
    (hasDoubleSideMat && boundaryRatio > 0.28)
  ) {
    warningKind = 'hair_cards';
  } else if (boundaryRatio > 0.36) {
    warningKind = 'open_sheets';
  } else if (aspectTallRatio > 2.65) {
    warningKind = 'full_body';
  } else if (tCount < 2500) {
    warningKind = 'low_poly';
  }

  return {
    diagnostics: {
      boundaryRatio,
      componentCount,
      alphaCutoutRatio,
      repairedSeams,
      repairedWindingTris,
      warningKind,
    },
    normalsInvalidated: repairedWindingTris > 0,
  };
}

export function rotateMeshUpAxis(mesh: LoadedMesh): LoadedMesh {
  const vCount = mesh.vertexCount;
  const positions = new Float32Array(mesh.positions.length);
  const normals = mesh.normals ? new Float32Array(mesh.normals.length) : null;
  const boundsMin: [number, number, number] = [Infinity, Infinity, Infinity];
  const boundsMax: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  // Rotate -90 deg around X: (x, y, z) -> (x, z, -y), cycling Z-up / Y-up orientations cleanly
  for (let i = 0; i < vCount; i++) {
    const o = i * 3;
    const x = mesh.positions[o];
    const y = mesh.positions[o + 2];
    const z = -mesh.positions[o + 1];
    positions[o] = x;
    positions[o + 1] = y;
    positions[o + 2] = z;
    if (x < boundsMin[0]) boundsMin[0] = x;
    if (y < boundsMin[1]) boundsMin[1] = y;
    if (z < boundsMin[2]) boundsMin[2] = z;
    if (x > boundsMax[0]) boundsMax[0] = x;
    if (y > boundsMax[1]) boundsMax[1] = y;
    if (z > boundsMax[2]) boundsMax[2] = z;
    if (normals && mesh.normals) {
      normals[o] = mesh.normals[o];
      normals[o + 1] = mesh.normals[o + 2];
      normals[o + 2] = -mesh.normals[o + 1];
    }
  }
  return {
    ...mesh,
    positions,
    normals,
    boundsMin,
    boundsMax,
  };
}

function nextPow2(n: number): number {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

function hashPosBits(ux: number, uy: number, uz: number): number {
  let h = Math.imul(ux ^ 0x9e3779b9, 0x85ebca6b);
  h = Math.imul((h ^ uy) ^ (h >>> 13), 0xc2b2ae35);
  h = Math.imul((h ^ uz) ^ (h >>> 16), 0x27d4eb2d);
  return h ^ (h >>> 15);
}

/**
 * Deduplicate bit-identical float32 vertex positions for the WASM solver without touching
 * rendering attributes (per-corner UVs or split normals). OBJLoader always emits non-indexed
 * meshes (3 * T vertices), so this typically shrinks vertex memory & Worker copy overhead by ~6x.
 */
function compactPositionsForSolver(
  positions: Float32Array,
  indices: Int32Array,
  vertexColors: Float32Array | null,
  forceCheck: boolean,
): {
  vertexCount: number;
  positions: Float32Array;
  indices: Int32Array;
  vertexColors: Float32Array | null;
} {
  const vCount = Math.floor(positions.length / 3);
  const tCount = Math.floor(indices.length / 3);
  if (vCount <= 3 || tCount === 0 || (!forceCheck && vCount <= tCount * 0.75)) {
    return { vertexCount: vCount, positions, indices, vertexColors };
  }

  const posU32 = new Uint32Array(positions.buffer, positions.byteOffset, vCount * 3);
  const remap = new Int32Array(vCount);
  const uniqueOrig = new Int32Array(vCount);
  const canonical = (u: number) => (u === 0x80000000 ? 0 : u);

  let tableSize = nextPow2(Math.max(1024, Math.min(vCount * 2, Math.max(tCount * 2, 1024))));
  let mask = tableSize - 1;
  let table = new Int32Array(tableSize);
  let uniqueCount = 0;

  const growTable = () => {
    tableSize <<= 1;
    mask = tableSize - 1;
    table = new Int32Array(tableSize);
    for (let u = 0; u < uniqueCount; u++) {
      const o3 = uniqueOrig[u] * 3;
      const ux = canonical(posU32[o3]);
      const uy = canonical(posU32[o3 + 1]);
      const uz = canonical(posU32[o3 + 2]);
      let slot = hashPosBits(ux, uy, uz) & mask;
      while (table[slot] !== 0) {
        slot = (slot + 1) & mask;
      }
      table[slot] = u + 1;
    }
  };

  for (let i = 0; i < vCount; i++) {
    const i3 = i * 3;
    const ux = canonical(posU32[i3]);
    const uy = canonical(posU32[i3 + 1]);
    const uz = canonical(posU32[i3 + 2]);
    let slot = hashPosBits(ux, uy, uz) & mask;
    let matched = -1;
    while (true) {
      const entry = table[slot];
      if (entry === 0) break;
      const u = entry - 1;
      const o3 = uniqueOrig[u] * 3;
      if (
        canonical(posU32[o3]) === ux &&
        canonical(posU32[o3 + 1]) === uy &&
        canonical(posU32[o3 + 2]) === uz
      ) {
        matched = u;
        break;
      }
      slot = (slot + 1) & mask;
    }

    if (matched >= 0) {
      remap[i] = matched;
    } else {
      if (uniqueCount * 10 >= tableSize * 7) {
        growTable();
        slot = hashPosBits(ux, uy, uz) & mask;
        while (table[slot] !== 0) {
          slot = (slot + 1) & mask;
        }
      }
      const u = uniqueCount++;
      uniqueOrig[u] = i;
      remap[i] = u;
      table[slot] = u + 1;
    }
  }

  // Only allocate compacted buffers when deduplication saves at least 5% of vertices
  if (uniqueCount >= vCount * 0.95) {
    return { vertexCount: vCount, positions, indices, vertexColors };
  }

  const outPositions = new Float32Array(uniqueCount * 3);
  for (let u = 0; u < uniqueCount; u++) {
    const src3 = uniqueOrig[u] * 3;
    const dst3 = u * 3;
    outPositions[dst3] = positions[src3];
    outPositions[dst3 + 1] = positions[src3 + 1];
    outPositions[dst3 + 2] = positions[src3 + 2];
  }

  const outIndices = new Int32Array(indices.length);
  for (let k = 0; k < indices.length; k++) {
    outIndices[k] = remap[indices[k]];
  }

  let outColors: Float32Array | null = null;
  if (vertexColors && vertexColors.length >= vCount * 4) {
    outColors = new Float32Array(uniqueCount * 4);
    const counts = new Uint32Array(uniqueCount);
    for (let i = 0; i < vCount; i++) {
      const u = remap[i];
      const s4 = i * 4;
      const d4 = u * 4;
      outColors[d4] += vertexColors[s4];
      outColors[d4 + 1] += vertexColors[s4 + 1];
      outColors[d4 + 2] += vertexColors[s4 + 2];
      outColors[d4 + 3] += vertexColors[s4 + 3];
      counts[u]++;
    }
    for (let u = 0; u < uniqueCount; u++) {
      const c = counts[u];
      if (c > 1) {
        const inv = 1 / c;
        const d4 = u * 4;
        outColors[d4] *= inv;
        outColors[d4 + 1] *= inv;
        outColors[d4 + 2] *= inv;
        outColors[d4 + 3] *= inv;
      }
    }
  }

  return {
    vertexCount: uniqueCount,
    positions: outPositions,
    indices: outIndices,
    vertexColors: outColors,
  };
}

const solverMeshCache = new WeakMap<LoadedMesh, SolverMeshPayload>();
const solverHeadCache = new WeakMap<LoadedMesh, SolverHeadPayload>();

export function prepareMeshForSolver(mesh: LoadedMesh): SolverMeshPayload {
  const cached = solverMeshCache.get(mesh);
  if (cached) return cached;
  const compacted = compactPositionsForSolver(
    mesh.positions,
    mesh.indices,
    mesh.vertexColors,
    (mesh.diagnostics?.repairedSeams ?? 0) > 0,
  );
  const payload: SolverMeshPayload = {
    vertexCount: compacted.vertexCount,
    triangleCount: mesh.triangleCount,
    positions: compacted.positions,
    indices: compacted.indices,
    triangleUv: mesh.triangleUv,
    vertexColors: compacted.vertexColors,
    baseColorTex: mesh.baseColorTex,
    normalTex: mesh.normalTex,
    baseColorLinear: mesh.baseColorLinear,
    originalVertexCount: mesh.vertexCount,
  };
  solverMeshCache.set(mesh, payload);
  return payload;
}

export function prepareHeadMeshForSolver(mesh: LoadedMesh): SolverHeadPayload {
  const cached = solverHeadCache.get(mesh);
  if (cached) return cached;
  const compacted = compactPositionsForSolver(
    mesh.positions,
    mesh.indices,
    null,
    (mesh.diagnostics?.repairedSeams ?? 0) > 0,
  );
  const payload: SolverHeadPayload = {
    vertexCount: compacted.vertexCount,
    triangleCount: mesh.triangleCount,
    positions: compacted.positions,
    indices: compacted.indices,
    originalVertexCount: mesh.vertexCount,
  };
  solverHeadCache.set(mesh, payload);
  return payload;
}

// Copy only the chosen node. Subarrays would clone the entire GLB backing
// buffers when posted to the solver worker. Indices are global in the preview.
export function selectMeshPart(mesh: LoadedMesh, id: number): LoadedMesh {
  const part = mesh.parts?.[id];
  if (!part) return mesh;
  const { firstVertex: v, vertexCount, firstTriangle: t, triangleCount } = part;
  const positions = mesh.positions.slice(3 * v, 3 * (v + vertexCount));
  const indices = mesh.indices.slice(3 * t, 3 * (t + triangleCount));
  for (let i = 0; i < indices.length; i++) indices[i] -= v;
  const boundsMin: LoadedMesh['boundsMin'] = [Infinity, Infinity, Infinity];
  const boundsMax: LoadedMesh['boundsMax'] = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      boundsMin[k] = Math.min(boundsMin[k], positions[i + k]);
      boundsMax[k] = Math.max(boundsMax[k], positions[i + k]);
    }
  }
  return {
    name: `${mesh.name.replace(/\.gl(?:b|tf)$/i, '')}_${part.name.replace(/[\\/:*?"<>|]/g, '_')}.${mesh.name.split('.').pop()}`,
    vertexCount, triangleCount, positions, indices, boundsMin, boundsMax, ...part.material,
    normals: mesh.normals?.slice(3 * v, 3 * (v + vertexCount)),
    vertexUv: part.hasUv ? mesh.vertexUv?.slice(2 * v, 2 * (v + vertexCount)) : null,
    triangleUv: part.hasUv ? mesh.triangleUv?.slice(6 * t, 6 * (t + triangleCount)) ?? null : null,
    vertexColors: part.hasColor ? mesh.vertexColors?.slice(4 * v, 4 * (v + vertexCount)) ?? null : null,
  };
}

/** Merge geometry only, without allocating a textured mesh for every barrier. */
export function prepareColliders(mesh: LoadedMesh, ids: number[], external: LoadedMesh | null): SolverHeadPayload | null {
  const head = external ? prepareHeadMeshForSolver(external) : null;
  if (!ids.length) return head;
  const parts = ids.map((i) => mesh.parts![i]);
  const vertexCount = parts.reduce((n, p) => n + p.vertexCount, head?.vertexCount ?? 0);
  const triangleCount = parts.reduce((n, p) => n + p.triangleCount, head?.triangleCount ?? 0);
  const positions = new Float32Array(vertexCount * 3);
  const indices = new Int32Array(triangleCount * 3);
  if (head) {
    positions.set(head.positions);
    indices.set(head.indices);
  }
  let v = head?.vertexCount ?? 0, offset = head?.indices.length ?? 0;
  for (const part of parts) {
    const start = part.firstVertex;
    positions.set(mesh.positions.subarray(3 * start, 3 * (start + part.vertexCount)), 3 * v);
    const end = 3 * (part.firstTriangle + part.triangleCount);
    for (let i = 3 * part.firstTriangle; i < end; i++) indices[offset++] = mesh.indices[i] - start + v;
    v += part.vertexCount;
  }
  return { vertexCount, triangleCount, positions, indices, originalVertexCount: vertexCount };
}

async function parseObject3D(root: THREE.Object3D, name: string, isGltf: boolean, repairUserMesh = false,
  nodeFor?: (mesh: THREE.Mesh) => THREE.Object3D): Promise<LoadedMesh> {
  root.updateMatrixWorld(true);

  const meshNodes: THREE.Mesh[] = [];
  // GLTFLoader may split a single named node into several material primitives.
  const spans: (Omit<MeshPart, 'material'> & { node: THREE.Object3D; mat: THREE.Material; weight: number })[] = [];
  let totalVerts = 0;
  let totalTris = 0;
  let hasAllNormals = true;
  let hasAnyUv = false;
  let hasAnyColor = false;
  let dominantMat: THREE.MeshStandardMaterial | THREE.MeshBasicMaterial | null = null;
  let dominantMatTris = -1;
  let hasDoubleSideMat = false;

  root.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh) || !isObjectVisible(obj)) return;
    const geom = obj.geometry as THREE.BufferGeometry;
    const posAttr = geom.getAttribute('position');
    if (!posAttr || posAttr.count === 0) return;

    const normAttr = geom.getAttribute('normal');
    if (!normAttr || normAttr.count !== posAttr.count) hasAllNormals = false;
    if (geom.getAttribute('uv')) hasAnyUv = true;
    if (geom.getAttribute('color')) hasAnyColor = true;

    const indexAttr = geom.getIndex();
    const triCount = indexAttr ? Math.floor(indexAttr.count / 3) : Math.floor(posAttr.count / 3);
    if (triCount === 0) return;

    const mat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
    if (mat && ('map' in mat || 'color' in mat)) {
      if (triCount > dominantMatTris) {
        dominantMat = mat as THREE.MeshStandardMaterial;
        dominantMatTris = triCount;
      }
      const stdMat = mat as THREE.MeshStandardMaterial;
      if (stdMat.side === THREE.DoubleSide || stdMat.transparent || (stdMat.alphaTest ?? 0) > 0) {
        hasDoubleSideMat = true;
      }
    }

    if (nodeFor) {
      const node = nodeFor(obj);
      let span = spans[spans.length - 1];
      if (!span || span.node !== node) {
        span = { node, name: String(node.userData.name || node.name || obj.name || `Mesh ${spans.length + 1}`),
          firstVertex: totalVerts, firstTriangle: totalTris, vertexCount: 0, triangleCount: 0,
          hasUv: false, hasColor: false, mat, weight: 0 };
        spans.push(span);
      }
      span.vertexCount += posAttr.count;
      span.triangleCount += triCount;
      span.hasUv ||= Boolean(geom.getAttribute('uv'));
      span.hasColor ||= Boolean(geom.getAttribute('color'));
      if (triCount > span.weight) { span.mat = mat; span.weight = triCount; }
    }
    totalVerts += posAttr.count;
    totalTris += triCount;
    meshNodes.push(obj);
  });

  if (totalVerts === 0 || totalTris === 0) {
    throw new Error(getLang() === 'en' ? 'No valid triangle mesh found in file' : '模型中未找到有效三角网格');
  }

  const positions = new Float32Array(totalVerts * 3);
  const normals = hasAllNormals ? new Float32Array(totalVerts * 3) : null;
  const indices = new Int32Array(totalTris * 3);
  const vertexUv = hasAnyUv ? new Float32Array(totalVerts * 2) : null;
  const triangleUv = hasAnyUv ? new Float32Array(totalTris * 6) : null;
  const vertexColors = hasAnyColor ? new Float32Array(totalVerts * 4) : null;

  // glTF / Three.js uses +Y up; Mesh-to-Groom native solver expects Blender +Z up:
  // (x, y, z)_glTF -> (x, -z, y)_Blender (right-handed +90 deg around X)
  const zUpMat = new THREE.Matrix4().makeRotationX(Math.PI * 0.5);
  const world = new THREE.Matrix4();
  const v = new THREE.Vector3();
  const nVec = new THREE.Vector3();
  const normMat = new THREE.Matrix3();

  let baseVertex = 0;
  let triOffset = 0;
  const boundsMin: [number, number, number] = [Infinity, Infinity, Infinity];
  const boundsMax: [number, number, number] = [-Infinity, -Infinity, -Infinity];

  // Avoid a single long main-thread task on million-triangle scans. Check the
  // clock only at chunk boundaries, and keep the Three.js resources alive until done.
  const dense = totalTris > 500_000;
  let deadline = performance.now() + 12;
  const yieldForPaint = async () => {
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
    deadline = performance.now() + 12;
  };
  for (const obj of meshNodes) {
    const geom = obj.geometry as THREE.BufferGeometry;
    const posAttr = geom.getAttribute('position');
    const normAttr = geom.getAttribute('normal');
    const uvAttr = geom.getAttribute('uv');
    const colAttr = geom.getAttribute('color');

    world.copy(obj.matrixWorld);
    if (isGltf) {
      world.premultiply(zUpMat);
    }
    const flipped = world.determinant() < 0;
    normMat.getNormalMatrix(world);

    const vCount = posAttr.count;
    for (let i = 0; i < vCount; i++) {
      if (dense && i % 65536 === 0 && performance.now() >= deadline) await yieldForPaint();
      v.fromBufferAttribute(posAttr, i).applyMatrix4(world);
      const o3 = (baseVertex + i) * 3;
      positions[o3] = v.x;
      positions[o3 + 1] = v.y;
      positions[o3 + 2] = v.z;
      if (v.x < boundsMin[0]) boundsMin[0] = v.x;
      if (v.y < boundsMin[1]) boundsMin[1] = v.y;
      if (v.z < boundsMin[2]) boundsMin[2] = v.z;
      if (v.x > boundsMax[0]) boundsMax[0] = v.x;
      if (v.y > boundsMax[1]) boundsMax[1] = v.y;
      if (v.z > boundsMax[2]) boundsMax[2] = v.z;

      if (normals && normAttr) {
        nVec.fromBufferAttribute(normAttr, i).applyMatrix3(normMat).normalize();
        if (flipped) nVec.negate();
        normals[o3] = nVec.x;
        normals[o3 + 1] = nVec.y;
        normals[o3 + 2] = nVec.z;
      }
      if (vertexUv && uvAttr) {
        const o2 = (baseVertex + i) * 2;
        // glTF V=0 is top; flip V to match Blender bottom-up UV (+V up)
        vertexUv[o2] = uvAttr.getX(i);
        vertexUv[o2 + 1] = isGltf ? 1.0 - uvAttr.getY(i) : uvAttr.getY(i);
      }
      if (vertexColors) {
        const o4 = (baseVertex + i) * 4;
        if (colAttr) {
          vertexColors[o4] = colAttr.getX(i);
          vertexColors[o4 + 1] = colAttr.getY(i);
          vertexColors[o4 + 2] = colAttr.getZ(i);
          vertexColors[o4 + 3] = colAttr.itemSize >= 4 ? colAttr.getW(i) : 1.0;
        } else {
          vertexColors[o4] = 1;
          vertexColors[o4 + 1] = 1;
          vertexColors[o4 + 2] = 1;
          vertexColors[o4 + 3] = 1;
        }
      }
    }

    const indexAttr = geom.getIndex();
    const triCount = indexAttr ? Math.floor(indexAttr.count / 3) : Math.floor(vCount / 3);
    for (let t = 0; t < triCount; t++) {
      if (dense && t % 65536 === 0 && performance.now() >= deadline) await yieldForPaint();
      const i0 = indexAttr ? indexAttr.getX(3 * t) : 3 * t;
      let i1 = indexAttr ? indexAttr.getX(3 * t + 1) : 3 * t + 1;
      let i2 = indexAttr ? indexAttr.getX(3 * t + 2) : 3 * t + 2;
      if (flipped) {
        const tmp = i1;
        i1 = i2;
        i2 = tmp;
      }
      const g0 = baseVertex + i0;
      const g1 = baseVertex + i1;
      const g2 = baseVertex + i2;
      const ti3 = (triOffset + t) * 3;
      indices[ti3] = g0;
      indices[ti3 + 1] = g1;
      indices[ti3 + 2] = g2;
      if (triangleUv && vertexUv && uvAttr) {
        const uvo = (triOffset + t) * 6;
        triangleUv[uvo] = vertexUv[g0 * 2];
        triangleUv[uvo + 1] = vertexUv[g0 * 2 + 1];
        triangleUv[uvo + 2] = vertexUv[g1 * 2];
        triangleUv[uvo + 3] = vertexUv[g1 * 2 + 1];
        triangleUv[uvo + 4] = vertexUv[g2 * 2];
        triangleUv[uvo + 5] = vertexUv[g2 * 2 + 1];
      }
    }

    baseVertex += vCount;
    triOffset += triCount;
  }

  // Capture materials before disposing Three.js resources. Shared maps are decoded once.
  const maps = new Map<THREE.Texture, ReturnType<typeof extractTextureRgba8>>();
  const texture = (map: THREE.Texture | null, bleed: boolean) => {
    if (!map) return null;
    if (!maps.has(map)) maps.set(map, extractTextureRgba8(map, 1024, bleed));
    return maps.get(map) ?? null;
  };
  const materialFor = (material: THREE.Material | null) => {
    const m = material as THREE.MeshStandardMaterial | null;
    const baseColorLinear: LoadedMesh['baseColorLinear'] = m?.color
      ? [m.color.r, m.color.g, m.color.b] : [0.08, 0.06, 0.05];
    return { baseColorLinear, baseColorTex: texture(m?.map ?? null, repairUserMesh),
      normalTex: texture(m?.normalMap ?? null, false) };
  };
  const { baseColorLinear, baseColorTex, normalTex } = materialFor(dominantMat);
  const alphaCutoutRatio = baseColorTex?.alphaCutoutRatio ?? 0;
  const parts: MeshPart[] | undefined = spans.length > 1 ? [] : undefined;
  if (parts) {
    for (const { node, mat, weight, ...span } of spans) {
      if (dense && performance.now() >= deadline) await yieldForPaint();
      parts.push({ ...span, material: materialFor(mat) });
    }
  }

  let finalNormals = normals;
  let diagnostics: MeshDiagnostics | undefined;
  if (repairUserMesh) {
    const res = repairAndDiagnoseUserMesh(
      positions,
      indices,
      triangleUv,
      boundsMin,
      boundsMax,
      alphaCutoutRatio,
      hasDoubleSideMat,
    );
    diagnostics = res.diagnostics;
    if (res.normalsInvalidated) {
      finalNormals = null;
    }
  }

  return {
    name,
    parts,
    vertexCount: totalVerts,
    triangleCount: totalTris,
    positions,
    normals: finalNormals,
    indices,
    vertexUv,
    triangleUv,
    vertexColors,
    baseColorTex,
    normalTex,
    baseColorLinear,
    boundsMin,
    boundsMax,
    diagnostics,
  };
}

export async function loadMeshFromArrayBuffer(
  buffer: ArrayBuffer,
  filename: string,
  repairUserMesh = true,
): Promise<LoadedMesh> {
  if (!buffer || buffer.byteLength === 0) {
    throw new Error('EMPTY_FILE');
  }
  const lower = filename.toLowerCase();
  if (!lower.endsWith('.obj') && !lower.endsWith('.glb') && !lower.endsWith('.gltf')) {
    const dot = filename.lastIndexOf('.');
    const ext = dot >= 0 ? filename.slice(dot).toLowerCase() : 'unknown';
    throw new Error(`UNSUPPORTED_FORMAT:${ext}`);
  }
  if (lower.endsWith('.obj')) {
    const text = new TextDecoder().decode(buffer);
    const loader = new OBJLoader();
    const group = loader.parse(text);
    try {
      // OBJ files from Maya/ZBrush/Blender default OBJ exporter are +Y up; convert to +Z up
      return await parseObject3D(group, filename, true, repairUserMesh);
    } finally {
      disposeObject3D(group);
    }
  }
  const loader = new GLTFLoader();
  loader.setDRACOLoader(getDracoLoader());
  loader.setMeshoptDecoder(MeshoptDecoder);
  dracoInFlight++;
  try {
    const gltf = await loader.parseAsync(buffer, '');
    try {
      return await parseObject3D(gltf.scene, filename, true, repairUserMesh, (mesh) => {
        for (let node: THREE.Object3D | null = mesh; node; node = node.parent) {
          if (gltf.parser.associations.get(node)?.nodes !== undefined) return node;
        }
        return mesh;
      });
    } finally {
      disposeObject3D(gltf.scene);
    }
  } finally {
    dracoInFlight = Math.max(0, dracoInFlight - 1);
    if (dracoInFlight === 0) scheduleDracoDispose();
  }
}

const bufferCache = new Map<string, Promise<ArrayBuffer>>();
const parsedMeshCache = new Map<string, LoadedMesh>();
const MAX_MESH_CACHE = 3;
const MAX_MESH_CACHE_BYTES = 120 * 1024 * 1024;

function estimateMeshBytes(m: LoadedMesh): number {
  const textures = new Set([m.baseColorTex, m.normalTex]);
  for (const { material } of m.parts ?? []) {
    textures.add(material.baseColorTex);
    textures.add(material.normalTex);
  }
  return (
    Array.from(textures).reduce((n, tex) => n + (tex?.rgba8.byteLength ?? 0), 0) +
    m.positions.byteLength +
    (m.normals?.byteLength ?? 0) +
    m.indices.byteLength +
    (m.vertexUv?.byteLength ?? 0) +
    (m.triangleUv?.byteLength ?? 0) +
    (m.vertexColors?.byteLength ?? 0)
  );
}

export function hasCachedMesh(url: string): boolean {
  return parsedMeshCache.has(url);
}

export function prefetchMeshUrl(url: string): Promise<ArrayBuffer> {
  let pending = bufferCache.get(url);
  if (!pending) {
    pending = fetch(url).then((res) => {
      if (!res.ok) {
        throw new Error(
          getLang() === 'en'
            ? `Failed to download mesh (${res.status}): ${url}`
            : `下载模型失败 (${res.status}): ${url}`,
        );
      }
      return res.arrayBuffer();
    });
    bufferCache.set(url, pending);
    pending.catch(() => bufferCache.delete(url));
  }
  return pending;
}

export async function loadMeshFromUrl(url: string, filename: string): Promise<LoadedMesh> {
  const cached = parsedMeshCache.get(url);
  if (cached) {
    // Refresh LRU order
    parsedMeshCache.delete(url);
    parsedMeshCache.set(url, cached);
    return cached;
  }
  const buf = await prefetchMeshUrl(url);
  // Release raw compressed ArrayBuffer once parsed to keep RAM lean on 5M meshes
  bufferCache.delete(url);
  const mesh = await loadMeshFromArrayBuffer(buf, filename, false);
  parsedMeshCache.set(url, mesh);
  let totalBytes = 0;
  for (const m of parsedMeshCache.values()) totalBytes += estimateMeshBytes(m);
  while (parsedMeshCache.size > 1 && (parsedMeshCache.size > MAX_MESH_CACHE || totalBytes > MAX_MESH_CACHE_BYTES)) {
    const oldestKey = parsedMeshCache.keys().next().value;
    if (!oldestKey) break;
    const oldest = parsedMeshCache.get(oldestKey);
    parsedMeshCache.delete(oldestKey);
    if (oldest) totalBytes -= estimateMeshBytes(oldest);
  }
  return mesh;
}
