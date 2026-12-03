import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import { getLang } from './i18n';
import type { LoadedMesh } from './types';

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
): { width: number; height: number; rgba8: Uint8Array } | null {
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
  return { width: w, height: h, rgba8: out };
}

function parseObject3D(root: THREE.Object3D, name: string, isGltf: boolean): LoadedMesh {
  root.updateMatrixWorld(true);

  const meshNodes: THREE.Mesh[] = [];
  let totalVerts = 0;
  let totalTris = 0;
  let hasAllNormals = true;
  let hasAnyUv = false;
  let hasAnyColor = false;
  let firstMat: THREE.MeshStandardMaterial | THREE.MeshBasicMaterial | null = null;

  root.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh)) return;
    const geom = obj.geometry as THREE.BufferGeometry;
    const posAttr = geom.getAttribute('position');
    if (!posAttr || posAttr.count === 0) return;

    const normAttr = geom.getAttribute('normal');
    if (!normAttr || normAttr.count !== posAttr.count) hasAllNormals = false;
    if (geom.getAttribute('uv')) hasAnyUv = true;
    if (geom.getAttribute('color')) hasAnyColor = true;

    const mat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
    if (!firstMat && mat && ('map' in mat || 'color' in mat)) {
      firstMat = mat as THREE.MeshStandardMaterial;
    }

    const indexAttr = geom.getIndex();
    const triCount = indexAttr ? Math.floor(indexAttr.count / 3) : Math.floor(posAttr.count / 3);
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
      let i0 = indexAttr ? indexAttr.getX(3 * t) : 3 * t;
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

  let baseColorLinear: [number, number, number] = [0.08, 0.06, 0.05];
  let baseColorTex: LoadedMesh['baseColorTex'] = null;
  let normalTex: LoadedMesh['normalTex'] = null;

  if (firstMat) {
    const m = firstMat as THREE.MeshStandardMaterial;
    if (m.color) {
      baseColorLinear = [m.color.r, m.color.g, m.color.b];
    }
    if (m.map) {
      baseColorTex = extractTextureRgba8(m.map);
    }
    if (m.normalMap) {
      normalTex = extractTextureRgba8(m.normalMap);
    }
  }

  return {
    name,
    vertexCount: totalVerts,
    triangleCount: totalTris,
    positions,
    normals,
    indices,
    vertexUv,
    triangleUv,
    vertexColors,
    baseColorTex,
    normalTex,
    baseColorLinear,
    boundsMin,
    boundsMax,
  };
}

export async function loadMeshFromArrayBuffer(buffer: ArrayBuffer, filename: string): Promise<LoadedMesh> {
  const lower = filename.toLowerCase();
  if (lower.endsWith('.obj')) {
    const text = new TextDecoder().decode(buffer);
    const loader = new OBJLoader();
    const group = loader.parse(text);
    try {
      // OBJ files from Blender/ZBrush may already be +Y up; convert consistently to +Z up
      return parseObject3D(group, filename, true);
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
      return parseObject3D(gltf.scene, filename, true);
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
  return (
    m.positions.byteLength +
    (m.normals?.byteLength ?? 0) +
    m.indices.byteLength +
    (m.vertexUv?.byteLength ?? 0) +
    (m.triangleUv?.byteLength ?? 0) +
    (m.vertexColors?.byteLength ?? 0) +
    (m.baseColorTex?.rgba8.byteLength ?? 0) +
    (m.normalTex?.rgba8.byteLength ?? 0)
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
  const mesh = await loadMeshFromArrayBuffer(buf, filename);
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
