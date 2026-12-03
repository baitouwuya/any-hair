import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import type { LoadedMesh } from './types';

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
  return { width: w, height: h, rgba8: new Uint8Array(data.buffer.slice(0)) };
}

function parseObject3D(root: THREE.Object3D, name: string, isGltf: boolean): LoadedMesh {
  root.updateMatrixWorld(true);

  const posList: number[] = [];
  const normList: number[] = [];
  const idxList: number[] = [];
  const uvList: number[] = [];
  const colList: number[] = [];
  let hasAllNormals = true;
  let hasAnyUv = false;
  let hasAnyColor = false;
  let firstMat: THREE.MeshStandardMaterial | THREE.MeshBasicMaterial | null = null;

  // glTF / Three.js uses +Y up; Mesh-to-Groom native solver expects Blender +Z up:
  // (x, y, z)_glTF -> (x, -z, y)_Blender (right-handed +90 deg around X)
  const zUpMat = new THREE.Matrix4().makeRotationX(Math.PI * 0.5);
  const v = new THREE.Vector3();
  const nVec = new THREE.Vector3();
  const normMat = new THREE.Matrix3();

  root.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh)) return;
    const geom = obj.geometry as THREE.BufferGeometry;
    const posAttr = geom.getAttribute('position');
    if (!posAttr || posAttr.count === 0) return;

    const normAttr = geom.getAttribute('normal');
    if (!normAttr || normAttr.count !== posAttr.count) hasAllNormals = false;
    const uvAttr = geom.getAttribute('uv');
    const colAttr = geom.getAttribute('color');
    if (uvAttr) hasAnyUv = true;
    if (colAttr) hasAnyColor = true;

    const mat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
    if (!firstMat && mat && ('map' in mat || 'color' in mat)) {
      firstMat = mat as THREE.MeshStandardMaterial;
    }

    const world = new THREE.Matrix4().copy(obj.matrixWorld);
    if (isGltf) {
      world.premultiply(zUpMat);
    }
    const flipped = world.determinant() < 0;
    normMat.getNormalMatrix(world);

    const baseVertex = posList.length / 3;
    for (let i = 0; i < posAttr.count; i++) {
      v.fromBufferAttribute(posAttr, i).applyMatrix4(world);
      posList.push(v.x, v.y, v.z);
      if (normAttr && normAttr.count === posAttr.count) {
        nVec.fromBufferAttribute(normAttr, i).applyMatrix3(normMat).normalize();
        if (flipped) nVec.negate();
        normList.push(nVec.x, nVec.y, nVec.z);
      } else {
        normList.push(0, 0, 1);
      }
      if (colAttr) {
        colList.push(colAttr.getX(i), colAttr.getY(i), colAttr.getZ(i), colAttr.itemSize >= 4 ? colAttr.getW(i) : 1.0);
      } else {
        colList.push(1, 1, 1, 1);
      }
    }

    const indexAttr = geom.getIndex();
    const triCount = indexAttr ? Math.floor(indexAttr.count / 3) : Math.floor(posAttr.count / 3);
    for (let t = 0; t < triCount; t++) {
      let i0 = indexAttr ? indexAttr.getX(3 * t) : 3 * t;
      let i1 = indexAttr ? indexAttr.getX(3 * t + 1) : 3 * t + 1;
      let i2 = indexAttr ? indexAttr.getX(3 * t + 2) : 3 * t + 2;
      if (flipped) {
        const tmp = i1;
        i1 = i2;
        i2 = tmp;
      }
      idxList.push(baseVertex + i0, baseVertex + i1, baseVertex + i2);
      if (uvAttr) {
        // glTF V=0 is top; flip V to match Blender bottom-up UV (+V up)
        const u0 = uvAttr.getX(i0), v0 = isGltf ? 1.0 - uvAttr.getY(i0) : uvAttr.getY(i0);
        const u1 = uvAttr.getX(i1), v1 = isGltf ? 1.0 - uvAttr.getY(i1) : uvAttr.getY(i1);
        const u2 = uvAttr.getX(i2), v2 = isGltf ? 1.0 - uvAttr.getY(i2) : uvAttr.getY(i2);
        uvList.push(u0, v0, u1, v1, u2, v2);
      } else {
        uvList.push(0, 0, 0, 0, 0, 0);
      }
    }
  });

  const vertexCount = posList.length / 3;
  const triangleCount = idxList.length / 3;
  if (vertexCount === 0 || triangleCount === 0) {
    throw new Error('模型中未找到有效三角网格');
  }

  const positions = new Float32Array(posList);
  const indices = new Int32Array(idxList);
  const boundsMin: [number, number, number] = [Infinity, Infinity, Infinity];
  const boundsMax: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < vertexCount; i++) {
    const x = positions[3 * i], y = positions[3 * i + 1], z = positions[3 * i + 2];
    if (x < boundsMin[0]) boundsMin[0] = x;
    if (y < boundsMin[1]) boundsMin[1] = y;
    if (z < boundsMin[2]) boundsMin[2] = z;
    if (x > boundsMax[0]) boundsMax[0] = x;
    if (y > boundsMax[1]) boundsMax[1] = y;
    if (z > boundsMax[2]) boundsMax[2] = z;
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
    vertexCount,
    triangleCount,
    positions,
    normals: hasAllNormals && normList.length === posList.length ? new Float32Array(normList) : null,
    indices,
    triangleUv: hasAnyUv ? new Float32Array(uvList) : null,
    vertexColors: hasAnyColor ? new Float32Array(colList) : null,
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
    // OBJ files from Blender/ZBrush may already be +Y up; convert consistently to +Z up
    return parseObject3D(group, filename, true);
  }
  const loader = new GLTFLoader();
  const gltf = await loader.parseAsync(buffer, '');
  return parseObject3D(gltf.scene, filename, true);
}

const bufferCache = new Map<string, Promise<ArrayBuffer>>();
const parsedMeshCache = new Map<string, LoadedMesh>();
const MAX_MESH_CACHE = 6;

export function hasCachedMesh(url: string): boolean {
  return parsedMeshCache.has(url);
}

export function prefetchMeshUrl(url: string): Promise<ArrayBuffer> {
  let pending = bufferCache.get(url);
  if (!pending) {
    pending = fetch(url).then((res) => {
      if (!res.ok) throw new Error(`下载模型失败 (${res.status}): ${url}`);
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
  const mesh = await loadMeshFromArrayBuffer(buf, filename);
  parsedMeshCache.set(url, mesh);
  if (parsedMeshCache.size > MAX_MESH_CACHE) {
    const oldest = parsedMeshCache.keys().next().value;
    if (oldest) parsedMeshCache.delete(oldest);
  }
  return mesh;
}
