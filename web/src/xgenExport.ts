/**
 * Pure TypeScript Maya XGen exporter (.abc curves + _scalp.abc PolyMesh + Maya loader .py)
 * bundled into a single zero-dependency .zip archive.
 * Ported 1:1 from addon/any_hair/core/xgen_export.py.
 *
 * Blender (+Z up) -> Maya (+Y up, cm): (x, y, z) -> (x, z, -y) * scaleCm.
 * Scene units default to metres (100 cm per unit).
 */
import {
  asBytes,
  OgawaWriter,
  POD_BOOL,
  POD_F32,
  POD_F64,
  POD_INT32,
  POD_UINT32,
  POD_UINT8,
  XFORM_SCHEMA,
  type PropNode,
} from './alembicExport';
import type { GroomBuffers } from './types';

export type XGenProfile = 'XGEN_GUIDES' | 'XGEN_INTERACTIVE';
export type XGenScaleMode = 'SCENE_METERS_TO_CM' | 'RAW_CM' | 'GROOM_CALIBRATED' | 'CUSTOM';

export const DEFAULT_GUIDE_CAP = 320;
export const DEFAULT_GUIDE_CV_COUNT = 10;

export interface XGenExportOptions {
  scaleMode?: XGenScaleMode;
  /** Centimetres per world unit in CUSTOM mode. */
  customScaleCm?: number;
  /** Defaults to 320 for Classic and unlimited for Interactive. Zero keeps all curves.
   * Reducing the Classic count selects at most one guide per exact root. */
  maxCurves?: number;
  /** Classic only. Zero preserves CVs. Reduction samples along the source control polygon.
   * Positive limits must exceed the curve degree. */
  guideCvCount?: number;
}

interface CurveData {
  offsets: Int32Array;
  counts: Int32Array;
  xyz: Float32Array;
  width: Float32Array;
  rgb: Float32Array;
  rootUv: Float32Array;
  ids: Int32Array;
  groups: Int32Array;
  degree: 1 | 3;
}

const CURVES_SCHEMA = 'AbcGeom_Curve_v2';
const POLYMESH_SCHEMA = 'AbcGeom_PolyMesh_v1';
const XGEN_ARCHIVE_INFO = '_ai_Application=AnyHair;_ai_Description=Maya XGen (Y-up cm)';
const LINEAR_BASIS = new Uint8Array([1, 0, 0, 0]);
const CUBIC_BSPLINE_BASIS = new Uint8Array([0, 0, 2, 2]);
const textEnc = new TextEncoder();

function xgenGeomMeta(
  scope: string,
  podName: string,
  extent: number,
  interpretation = '',
  sourceName = '',
): string {
  let tags = `arrayExtent=1;geoScope=${scope};`;
  if (interpretation) tags += `interpretation=${interpretation};`;
  tags += `isGeomParam=true;podExtent=${extent};podName=${podName}`;
  if (sourceName) tags += `;sourceName=${sourceName}`;
  return tags;
}

function buildClampedKnots(counts: Int32Array): Float32Array {
  let totalPts = 0;
  for (let i = 0; i < counts.length; i++) totalPts += counts[i];
  const knots = new Float32Array(totalPts + 4 * counts.length);
  let off = 0;
  for (let c = 0; c < counts.length; c++) {
    const n = counts[c];
    const maxK = n - 3;
    knots[off] = 0;
    knots[off + 1] = 0;
    knots[off + 2] = 0;
    knots[off + 3] = 0;
    for (let k = 1; k < maxK; k++) {
      knots[off + 3 + k] = k;
    }
    knots[off + n] = maxK;
    knots[off + n + 1] = maxK;
    knots[off + n + 2] = maxK;
    knots[off + n + 3] = maxK;
    off += n + 4;
  }
  return knots;
}

function computeBounds6(xyz: Float32Array): Float64Array {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < xyz.length; i += 3) {
    const x = xyz[i], y = xyz[i + 1], z = xyz[i + 2];
    if (x < minX) minX = x; if (y < minY) minY = y; if (z < minZ) minZ = z;
    if (x > maxX) maxX = x; if (y > maxY) maxY = y; if (z > maxZ) maxZ = z;
  }
  return new Float64Array([minX, minY, minZ, maxX, maxY, maxZ]);
}

type AbcObject = ReturnType<OgawaWriter['object']>;

function identityProps(w: OgawaWriter): PropNode {
  const ident = new Float64Array(16);
  ident[0] = ident[5] = ident[10] = ident[15] = 1;
  return w.compound('', [w.compound('.xform', [
    w.leaf('.inherits', POD_BOOL, 1, new Uint8Array([1])),
    w.leaf('.ops', POD_UINT8, 1, new Uint8Array([0x30])),
    w.leaf('.vals', POD_F64, 16, asBytes(ident)),
  ], XFORM_SCHEMA)]);
}

function transform(w: OgawaWriter, name: string, props: PropNode, children: AbcObject[]): AbcObject {
  return w.object(name, `${XFORM_SCHEMA};schemaObjTitle=AbcGeom_Xform_v3:.xform`, props, children);
}

function finishArchive(w: OgawaWriter, rootName: string, props: PropNode, children: AbcObject[]): Uint8Array {
  if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(rootName)) throw new Error('rootName must be an ASCII Maya DAG name');
  const root = transform(w, rootName, props, children);
  const top = w.object('', '', w.compound('', []), [root]);
  return w.finishBytes(top.pointer, XGEN_ARCHIVE_INFO);
}

function validateScale(scaleCm: number): void {
  if (!Number.isFinite(scaleCm) || scaleCm <= 0) throw new Error('scaleCm must be finite and greater than zero');
}

/** Resolve a single factor for Maya positions, strand widths and binding geometry. */
export function resolveXGenScaleCm(
  groom: Pick<GroomBuffers, 'facial' | 'stats'>,
  { scaleMode = 'SCENE_METERS_TO_CM', customScaleCm }: XGenExportOptions = {},
): number {
  switch (scaleMode) {
    case 'SCENE_METERS_TO_CM': return 100;
    case 'RAW_CM': return 1;
    case 'GROOM_CALIBRATED': {
      const mmWorld = groom.facial ? groom.stats?.world_units_per_mm : groom.stats?.groom_mm_world;
      if (typeof mmWorld !== 'number' || !Number.isFinite(mmWorld) || mmWorld <= 0 || !Number.isFinite(0.1 / mmWorld)) {
        throw new Error('XGen calibration is missing or invalid. Solve the groom again or choose another scale mode.');
      }
      return 0.1 / mmWorld;
    }
    case 'CUSTOM':
      if (typeof customScaleCm !== 'number' || !Number.isFinite(customScaleCm) || customScaleCm <= 0) {
        throw new Error('Enter a positive finite customScaleCm in centimetres per world unit.');
      }
      return customScaleCm;
    default: throw new Error('Unsupported XGen scale mode');
  }
}

/** Pre-reduction estimate for both profiles. Source Z becomes Maya Y. */
export function xgenHeightWorld(groom: GroomBuffers): number {
  let low = Infinity, high = -Infinity;
  for (const xyz of [groom.guidePositions, groom.renderPositions, groom.scalpPositions]) {
    for (let i = 2; i < xyz.length; i += 3) {
      low = Math.min(low, xyz[i]);
      high = Math.max(high, xyz[i]);
    }
  }
  return high - low;
}

function guideRows({ xyz, offsets, groups }: CurveData, cap: number): number[] {
  const n = groups.length;
  const features = new Float64Array(n * 6);
  const roots: string[] = [];
  for (let row = 0; row < n; row++) {
    const first = offsets[row] * 3;
    const last = (offsets[row + 1] - 1) * 3;
    features.set(xyz.subarray(first, first + 3), row * 6);
    features.set(xyz.subarray(last, last + 3), row * 6 + 3);
    roots.push(`${xyz[first]},${xyz[first + 1]},${xyz[first + 2]}`);
  }
  const remaining = new Set(roots);
  const coveredLocks = new Set<number>();
  const nearest = new Float64Array(n).fill(Infinity);
  const chosen: number[] = [];
  const count = Math.min(cap, remaining.size);
  for (let i = 0; i < count; i++) {
    let farthest = -1;
    let farthestNewLock = -1;
    for (let r = 0; r < n; r++) {
      if (!remaining.has(roots[r])) continue;
      if (farthest === -1 || nearest[r] > nearest[farthest]) farthest = r;
      if (!coveredLocks.has(groups[r]) && (farthestNewLock === -1 || nearest[r] > nearest[farthestNewLock])) {
        farthestNewLock = r;
      }
    }
    const row = farthestNewLock === -1 ? farthest : farthestNewLock;
    chosen.push(row);
    remaining.delete(roots[row]);
    coveredLocks.add(groups[row]);
    for (let r = 0; r < n; r++) {
      let d2 = 0;
      for (let axis = 0; axis < 6; axis++) {
        const delta = features[r * 6 + axis] - features[row * 6 + axis];
        d2 += delta * delta;
      }
      nearest[r] = Math.min(nearest[r], d2);
    }
  }
  return chosen.sort((a, b) => a - b);
}

function limitCurves(data: CurveData, classic: boolean, cap: number, cvLimit: number): CurveData {
  const { offsets, counts } = data;
  const n = counts.length;
  const reduceCount = cap > 0 && cap < n;
  if (!reduceCount && (!cvLimit || counts.every(count => count <= cvLimit))) return data;
  const count = reduceCount ? cap : n;
  const rows = reduceCount && classic ? guideRows(data, cap) : Array.from(
    { length: count }, (_, i) => Math.floor(i * n / count),
  );
  const size = rows.length;
  const outputCounts = Int32Array.from(rows, row => cvLimit ? Math.min(counts[row], cvLimit) : counts[row]);
  const outputOffsets = new Int32Array(size + 1);
  for (let i = 0; i < size; i++) outputOffsets[i + 1] = outputOffsets[i] + outputCounts[i];
  const points = outputOffsets[size];
  const xyz = new Float32Array(points * 3);
  const width = new Float32Array(points);
  const rgb = new Float32Array(points * 3);
  const rootUv = new Float32Array(size * 2);
  const buffers = [
    { src: data.xyz, dest: xyz, extent: 3 },
    { src: data.width, dest: width, extent: 1 },
    { src: data.rgb, dest: rgb, extent: 3 },
  ];
  for (let i = 0; i < size; i++) {
    const row = rows[i];
    const first = offsets[row], stop = offsets[row + 1];
    const out = outputOffsets[i], count = outputCounts[i];
    rootUv.set(data.rootUv.subarray(row * 2, row * 2 + 2), i * 2);
    if (count === stop - first) {
      for (const { src, dest, extent } of buffers) {
        dest.set(src.subarray(first * extent, stop * extent), out * extent);
      }
      continue;
    }

    // Arc length of the CV control polygon, in the same float64 order as Python.
    const arc = new Float64Array(stop - first);
    for (let j = 1; j < arc.length; j++) {
      const at = (first + j) * 3;
      const dx = data.xyz[at] - data.xyz[at - 3];
      const dy = data.xyz[at + 1] - data.xyz[at - 2];
      const dz = data.xyz[at + 2] - data.xyz[at - 1];
      arc[j] = arc[j - 1] + Math.sqrt(dx * dx + dy * dy + dz * dz);
    }
    const total = arc[arc.length - 1];
    if (total === 0) throw new Error('Cannot resample a zero-length XGen guide');
    let hi = 1;
    for (let j = 1; j < count - 1; j++) {
      const target = total * (j / (count - 1));
      while (arc[hi] <= target) hi++;
      const weight = (target - arc[hi - 1]) / (arc[hi] - arc[hi - 1]);
      for (const { src, dest, extent } of buffers) {
        for (let axis = 0; axis < extent; axis++) {
          const left = (first + hi - 1) * extent + axis;
          dest[(out + j) * extent + axis] = src[left] + (src[left + extent] - src[left]) * weight;
        }
      }
    }
    for (const { src, dest, extent } of buffers) {
      dest.set(src.subarray(first * extent, (first + 1) * extent), out * extent);
      dest.set(src.subarray((stop - 1) * extent, stop * extent), (out + count - 1) * extent);
    }
    if (!hasLength(xyz, out, out + count)) throw new Error('The XGen guide collapsed during resampling. Increase guideCvCount.');
  }
  return { offsets: outputOffsets, counts: outputCounts, xyz, width, rgb, rootUv,
    ids: Int32Array.from(rows, row => data.ids[row]),
    groups: Int32Array.from(rows, row => data.groups[row]), degree: data.degree };
}

function hasLength(xyz: Float32Array, first: number, stop: number): boolean {
  const start = 3 * first;
  for (let at = start + 3; at < 3 * stop; at += 3) {
    if (xyz[at] !== xyz[start] || xyz[at + 1] !== xyz[start + 1] || xyz[at + 2] !== xyz[start + 2]) return true;
  }
  return false;
}

function prepareCurves(groom: GroomBuffers, profile: XGenProfile, scaleCm: number, options: XGenExportOptions): CurveData {
  if (profile !== 'XGEN_GUIDES' && profile !== 'XGEN_INTERACTIVE') throw new Error('Unsupported XGen export profile');
  validateScale(scaleCm);
  const classic = profile === 'XGEN_GUIDES';
  const cap = options.maxCurves ?? (classic ? DEFAULT_GUIDE_CAP : 0);
  const cvCount = options.guideCvCount ?? DEFAULT_GUIDE_CV_COUNT;
  if (!Number.isSafeInteger(cap) || cap < 0) throw new Error('maxCurves must be zero or a positive integer');
  if (!Number.isSafeInteger(cvCount) || cvCount < 0 || cvCount === 1) {
    throw new Error('guideCvCount must be zero or at least two');
  }
  const offsets = classic ? groom.guideOffsets : groom.renderOffsets;
  const positions = classic ? groom.guidePositions : groom.renderPositions;
  const radius = classic ? groom.guideRadius : groom.renderRadius;
  const rgba = classic ? groom.guideColor : groom.renderColor;
  const rootUv = classic ? groom.guideRootUv : groom.renderRootUv;
  const groups = classic ? groom.guideLockId : groom.renderLockId;
  const n = classic ? groom.guideCount : groom.renderCount;
  const pointCount = classic ? groom.guidePointCount : groom.renderPointCount;
  if (n < 1 || offsets.length !== n + 1 || offsets[0] !== 0 || offsets[n] !== pointCount ||
      positions.length !== pointCount * 3 || radius.length !== pointCount || rgba.length !== pointCount * 4 ||
      groups.length !== n || rootUv.length !== n * 2 || !rootUv.every(Number.isFinite)) {
    throw new Error('XGen curve buffers have inconsistent counts or invalid root UVs');
  }
  const counts = new Int32Array(n);
  const ids = new Int32Array(n);
  let minCount = Infinity;
  for (let row = 0; row < n; row++) {
    const count = offsets[row + 1] - offsets[row];
    if (count < 2 || groups[row] < 0) throw new Error('XGen requires open strands with nonnegative lock IDs');
    counts[row] = count;
    ids[row] = row;
    minCount = Math.min(minCount, count);
  }
  // Web buffers have no curve-type channel. Keep their established solver
  // convention: cubic at four or more CVs, linear for short legacy buffers.
  const degree = minCount >= 4 ? 3 : 1;
  if (classic && cvCount > 0 && cvCount <= degree) {
    throw new Error(`guideCvCount must be at least ${degree + 1} for degree ${degree} curves`);
  }

  const xyz = new Float32Array(positions.length);
  const width = new Float32Array(pointCount);
  const rgb = new Float32Array(positions.length);
  for (let i = 0; i < pointCount; i++) {
    xyz[3 * i] = positions[3 * i] * scaleCm;
    xyz[3 * i + 1] = positions[3 * i + 2] * scaleCm;
    xyz[3 * i + 2] = -positions[3 * i + 1] * scaleCm;
    width[i] = radius[i] * (2 * scaleCm);
    rgb[3 * i] = rgba[4 * i];
    rgb[3 * i + 1] = rgba[4 * i + 1];
    rgb[3 * i + 2] = rgba[4 * i + 2];
  }
  if (!xyz.every(Number.isFinite) || !width.every(w => Number.isFinite(w) && w >= 0) || !rgb.every(Number.isFinite)) {
    throw new Error('XGen requires finite Maya-space CVs, colors and nonnegative widths');
  }
  for (let row = 0; row < n; row++) {
    if (!hasLength(xyz, offsets[row], offsets[row + 1])) throw new Error('XGen curves cannot have zero length');
  }
  return limitCurves({ offsets, counts, xyz, width, rgb, rootUv, ids, groups, degree }, classic, cap, classic ? cvCount : 0);
}

function curveObject(w: OgawaWriter, name: string, data: CurveData, row?: number): AbcObject {
  const first = row === undefined ? 0 : data.offsets[row];
  const stop = row === undefined ? data.width.length : data.offsets[row + 1];
  const startCurve = row ?? 0;
  const stopCurve = row === undefined ? data.counts.length : row + 1;
  const xyz = data.xyz.subarray(first * 3, stop * 3);
  const counts = data.counts.subarray(startCurve, stopCurve);
  const param = (
    name: string, values: ArrayBufferView, scope: string, extent = 1, integer = false, interpretation = '',
  ): PropNode => w.leaf(name, integer ? POD_INT32 : POD_F32, extent, asBytes(values), true,
    xgenGeomMeta(scope, integer ? 'int32_t' : 'float32_t', extent, interpretation));
  const width = param('width', data.width.subarray(first, stop), 'vtx');
  const uv = param('uv', data.rootUv.subarray(startCurve * 2, stopCurve * 2), 'uni', 2, false, 'vector');
  const arb = w.compound('.arbGeomParams', [
    { ...uv, name: 'groom_root_uv' },
    { ...width, name: 'groom_width' },
    param('groom_id', data.ids.subarray(startCurve, stopCurve), 'uni', 1, true),
    param('groom_group_id', data.groups.subarray(startCurve, stopCurve), 'uni', 1, true),
    param('groom_color', data.rgb.subarray(first * 3, stop * 3), 'vtx', 3, false, 'rgb'),
  ]);
  const meta = `schema=${CURVES_SCHEMA};schemaBaseType=AbcGeom_GeomBase_v1`;
  const fields = [
    w.leaf('.selfBnds', POD_F64, 6, asBytes(computeBounds6(xyz)), false, 'interpretation=box'),
    w.leaf('P', POD_F32, 3, asBytes(xyz), true, 'geoScope=vtx;interpretation=point'),
    w.leaf('nVertices', POD_INT32, 1, asBytes(counts), true),
    w.leaf('curveBasisAndType', POD_UINT8, 4, data.degree === 3 ? CUBIC_BSPLINE_BASIS : LINEAR_BASIS),
    width, uv, arb,
  ];
  if (data.degree === 3) fields.push(w.leaf('.knots', POD_F32, 1, asBytes(buildClampedKnots(counts)), true));
  return w.object(name, `${meta};schemaObjTitle=${CURVES_SCHEMA}:.geom`, w.compound('', [w.compound('.geom', fields, meta)]));
}

function writeCurveArchive(data: CurveData, profile: XGenProfile, rootName: string): Uint8Array {
  const w = new OgawaWriter();
  const identity = identityProps(w);
  let child: AbcObject;
  if (profile === 'XGEN_GUIDES') {
    const guides = Array.from(data.counts, (_, row) => {
      const name = `guide_${String(row + 1).padStart(4, '0')}`;
      return transform(w, name, identity, [curveObject(w, `${name}Shape`, data, row)]);
    });
    child = transform(w, 'Guides', identity, guides);
  } else {
    child = curveObject(w, 'InteractiveGroom', data);
  }
  return finishArchive(w, rootName, identity, [child]);
}

export function buildXGenCurvesAbcBytes(
  groom: GroomBuffers,
  profile: XGenProfile,
  rootName: string,
  scaleCm = 100,
  options: XGenExportOptions = {},
): Uint8Array {
  return writeCurveArchive(prepareCurves(groom, profile, scaleCm, options), profile, rootName);
}

export function buildXGenScalpAbcBytes(
  groom: GroomBuffers,
  rootName: string,
  scaleCm = 100.0,
): Uint8Array {
  validateScale(scaleCm);
  const vCount = groom.scalpVertexCount;
  const tCount = groom.scalpTriangleCount;
  if (vCount < 3 || tCount < 1 || groom.scalpPositions.length !== 3 * vCount ||
      groom.scalpIndices.length !== 3 * tCount || groom.scalpUv.length !== 2 * vCount ||
      !groom.scalpIndices.every(i => i >= 0 && i < vCount) || !groom.scalpUv.every(Number.isFinite)) {
    throw new Error('The binding scalp needs valid triangles and one UV per vertex');
  }
  const verts = new Float32Array(vCount * 3);
  for (let i = 0; i < vCount; i++) {
    verts[3 * i] = groom.scalpPositions[3 * i] * scaleCm;
    verts[3 * i + 1] = groom.scalpPositions[3 * i + 2] * scaleCm;
    verts[3 * i + 2] = -groom.scalpPositions[3 * i + 1] * scaleCm;
  }

  if (!verts.every(Number.isFinite)) throw new Error('The binding scalp needs finite Maya-space vertices');

  // Smooth area-weighted normals from the solver's indexed triangles in Maya Y-up space.
  const vNorms = new Float64Array(vCount * 3);
  for (let t = 0; t < tCount; t++) {
    const a = groom.scalpIndices[3 * t];
    const b = groom.scalpIndices[3 * t + 1];
    const c = groom.scalpIndices[3 * t + 2];
    const ax = verts[3 * a], ay = verts[3 * a + 1], az = verts[3 * a + 2];
    const e1x = verts[3 * b] - ax, e1y = verts[3 * b + 1] - ay, e1z = verts[3 * b + 2] - az;
    const e2x = verts[3 * c] - ax, e2y = verts[3 * c + 1] - ay, e2z = verts[3 * c + 2] - az;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    if (nx === 0 && ny === 0 && nz === 0) throw new Error('The binding scalp has a zero-area triangle');
    for (const vi of [a, b, c]) {
      vNorms[3 * vi] += nx;
      vNorms[3 * vi + 1] += ny;
      vNorms[3 * vi + 2] += nz;
    }
  }
  for (let i = 0; i < vCount; i++) {
    const nx = vNorms[3 * i], ny = vNorms[3 * i + 1], nz = vNorms[3 * i + 2];
    const len = Math.hypot(nx, ny, nz);
    if (len === 0) continue;
    vNorms[3 * i] = nx / len;
    vNorms[3 * i + 1] = ny / len;
    vNorms[3 * i + 2] = nz / len;
  }

  // Maya & Blender reverse on-disk PolyMesh corner order on import: emit (c, b, a) per triangle
  const faceCounts = new Int32Array(tCount);
  const faceIndices = new Int32Array(tCount * 3);
  const uvIndices = new Uint32Array(tCount * 3);
  const cornerNormals = new Float32Array(tCount * 9);
  for (let t = 0; t < tCount; t++) {
    faceCounts[t] = 3;
    const i0 = groom.scalpIndices[3 * t];
    const i1 = groom.scalpIndices[3 * t + 1];
    const i2 = groom.scalpIndices[3 * t + 2];
    const rev = [i2, i1, i0];
    for (let k = 0; k < 3; k++) {
      const vi = rev[k];
      const dst = 3 * t + k;
      faceIndices[dst] = vi;
      uvIndices[dst] = vi >>> 0;
      const nx = vNorms[3 * vi], ny = vNorms[3 * vi + 1], nz = vNorms[3 * vi + 2];
      if (nx === 0 && ny === 0 && nz === 0) throw new Error('The binding scalp has cancelling vertex normals');
      cornerNormals[3 * dst] = nx;
      cornerNormals[3 * dst + 1] = ny;
      cornerNormals[3 * dst + 2] = nz;
    }
  }

  const w = new OgawaWriter();
  const uvMeta = xgenGeomMeta('fvr', 'float32_t', 2, 'vector', 'UVMap');
  const uvCompound = w.compound('uv', [
    w.leaf('.vals', POD_F32, 2, asBytes(groom.scalpUv), true, uvMeta),
    w.leaf('.indices', POD_UINT32, 1, asBytes(uvIndices), true),
  ], uvMeta);

  const geomMetaStr = `schema=${POLYMESH_SCHEMA};schemaBaseType=AbcGeom_GeomBase_v1`;
  const geom = w.compound('.geom', [
    w.leaf('.selfBnds', POD_F64, 6, asBytes(computeBounds6(verts)), false, 'interpretation=box'),
    w.leaf('P', POD_F32, 3, asBytes(verts), true, 'geoScope=vtx;interpretation=point'),
    w.leaf('.faceIndices', POD_INT32, 1, asBytes(faceIndices), true),
    w.leaf('.faceCounts', POD_INT32, 1, asBytes(faceCounts), true),
    uvCompound,
    w.leaf('N', POD_F32, 3, asBytes(cornerNormals), true, xgenGeomMeta('fvr', 'float32_t', 3, 'normal')),
  ], geomMetaStr);

  const scalpObj = w.object(
    'Scalp',
    `${geomMetaStr};schemaObjTitle=${POLYMESH_SCHEMA}:.geom`,
    w.compound('', [geom]),
  );
  return finishArchive(w, rootName, identityProps(w), [scalpObj]);
}

// Keep these in sync with the add-on. test_xgen_export.py checks the shared Python payload.
const MAYA_LOADER_DOC = `Import an AnyHair XGen groom in Maya 2020-2025.

1. Keep the script, curve .abc and any scalp .abc or .obj together in an ASCII folder without spaces.
2. Use a Y-up scene in centimetres (cm). For Classic, set the Maya project and save the scene first.
   If there is no scalp archive, select the matching UV-mapped scalp.
3. Load this file in a Python Script Editor tab, select all, and press Ctrl+Enter.
   You can also use runpy.run_path(path, run_name="__main__") or drop the file into
   the viewport.

Classic guides can be shaped with the Sculpt Guides Tool or by editing their CVs.
Refresh the preview in the XGen Editor. Keep the project's XGen data with the scene.
For Interactive Groom, click Edit on the Sculpt layer above Curve to Spline in
Generate > Interactive Grooming Editor and use the brushes. Keep the curve Alembic
at its cache path. The Alembic fixes the strand count and CV topology. Choose
those at export time, before adding sculpt strokes. Save the Maya scene after editing.
`;

const MAYA_LOADER_BODY = String.raw`
import os
import re

import maya.cmds as cmds
import maya.mel as mel


class _Cancelled(Exception):
    pass


def _path(directory, filename):
    return os.path.join(directory, filename).replace(os.sep, "/")


def _bundle_dir(directory, include_scalp):
    files = [CURVE_FILE]
    if include_scalp:
        files.append(SCALP_FILE)

    def has_bundle(folder):
        return folder and all(os.path.isfile(_path(folder, filename)) for filename in files)

    if directory is None:
        script = globals().get("__file__")
        cwd = getattr(os, "getcwdu", os.getcwd)()  # Maya 2020 uses Python 2 by default.
        candidates = (os.path.dirname(os.path.abspath(script)) if script else None,
                      EXPORT_DIR_HINT, cmds.workspace(query=True, rootDirectory=True), cwd)
        for folder in candidates:
            if has_bundle(folder):
                return os.path.abspath(folder)
        if not cmds.about(batch=True):
            picked = cmds.fileDialog2(dialogStyle=2, fileMode=3, caption="Locate AnyHair Alembic folder")
            if not picked:
                raise _Cancelled()
            directory = picked[0]
    if not has_bundle(directory):
        raise RuntimeError(u"Keep {} together in one folder. In batch, call main(directory=...)."
                           .format(u" and ".join(files)))
    return os.path.abspath(directory)


def _warn_paths(*paths):
    for path in paths:
        if path and re.search(r"[^\x21-\x7e]", path):
            cmds.warning(u"AnyHair: XGen is most reliable with ASCII paths without spaces: " + path)


def _ensure_classic_scene():
    project = cmds.workspace(query=True, rootDirectory=True)
    if not project or not os.path.isdir(project):
        raise RuntimeError("Use File > Set Project before creating Classic XGen guides.")
    scene = cmds.file(query=True, sceneName=True)
    if not scene or not os.path.isfile(scene) or os.path.splitext(scene)[1].lower() not in (".ma", ".mb"):
        message = "Save a .ma or .mb scene in your Maya project so Classic XGen can store its collection and maps."
        if cmds.about(batch=True):
            raise RuntimeError(message)
        choice = cmds.confirmDialog(title="AnyHair Classic XGen", message=message,
                                    button=["Save Scene", "Cancel"], defaultButton="Save Scene",
                                    cancelButton="Cancel", dismissString="Cancel")
        if choice != "Save Scene":
            raise _Cancelled()
        picked = cmds.fileDialog2(dialogStyle=2, fileMode=0, caption="Save Maya scene",
                                  startingDirectory=project,
                                  fileFilter="Maya ASCII (*.ma);;Maya Binary (*.mb)")
        if not picked:
            raise _Cancelled()
        destination = picked[0]
        ext = os.path.splitext(destination)[1].lower()
        if ext not in (".ma", ".mb"):
            raise RuntimeError("Choose a .ma or .mb filename and run the loader again.")
        cmds.file(rename=destination)
        try:
            cmds.file(save=True, type="mayaAscii" if ext == ".ma" else "mayaBinary")
        except RuntimeError:
            cmds.file(rename=scene or "untitled")
            raise
        scene = destination
    _warn_paths(project, scene)


def _loaded_plugins():
    return cmds.pluginInfo(query=True, listPlugins=True) or []


def _load_plugin(plugin):
    if plugin not in _loaded_plugins():
        cmds.loadPlugin(plugin, quiet=True)


def _load_classic_renderer():
    loaded = _loaded_plugins()
    if "xgenToolkit" in loaded and "mtoa" not in loaded:
        cmds.warning("AnyHair: XGen is already loaded. To use Arnold, load MtoA before XGen in a fresh Maya session. "
                     "This description will use FileRenderer with viewport preview.")
        return False
    try:
        _load_plugin("mtoa")
    except RuntimeError as exc:
        cmds.warning("AnyHair: MtoA is unavailable. This description will use FileRenderer with viewport preview. {}"
                     .format(exc))
        return False
    return True


def _shapes(group, kind):
    return cmds.ls(group, dag=True, type=kind, noIntermediate=True, long=True) or []


def _parent(shape):
    parents = cmds.listRelatives(shape, parent=True, fullPath=True) or []
    if len(parents) != 1:
        raise RuntimeError("Expected one parent transform for " + shape)
    return parents[0]


def _import(path, group, kind):
    before = set(_shapes(group, kind))
    cmds.AbcImport(path, mode="import", reparent=group)
    shapes = [shape for shape in _shapes(group, kind) if shape not in before]
    if not shapes:
        raise RuntimeError(u"Alembic import did not create any {} shapes in {}".format(kind, path))
    return shapes


def _import_scalp(directory, group):
    path = _path(directory, SCALP_FILE)
    if SCALP_FORMAT == "abc":
        meshes = _import(path, group, "mesh")
    else:
        _load_plugin("objExport")
        nodes = cmds.file(path, i=True, type="OBJ", returnNewNodes=True)
        meshes = set(_shapes(nodes, "mesh")) if nodes else set()
        if len(meshes) == 1:
            cmds.parent(_parent(next(iter(meshes))), group)
            meshes = _shapes(group, "mesh")
    if len(meshes) != 1:
        raise RuntimeError(u"Expected one binding scalp mesh from " + path)
    scalp, = meshes
    return scalp


def _command_flags(command):
    # Full quick help includes the short and long flags on separate lines.
    return set(re.findall(r"-([A-Za-z][A-Za-z0-9]*)", cmds.help(command) or ""))


def _scalp_area_cm2(scalp):
    import maya.api.OpenMaya as om

    mesh = om.MSelectionList()
    mesh.add(scalp)
    faces = om.MItMeshPolygon(mesh.getDagPath(0))
    area = 0.0
    while not faces.isDone():
        area += faces.getArea(om.MSpace.kWorld)
        faces.next()
    if not 0.0 < area < float("inf"):
        raise RuntimeError("The binding scalp needs a finite positive surface area in cm^2.")
    return area


def _scalp_preflight(scalp):
    area = _scalp_area_cm2(scalp)
    bounds = cmds.exactWorldBoundingBox(scalp)
    extent = max(bounds[i + 3] - bounds[i] for i in range(3))
    if extent < 5.0 or extent > 80.0:
        cmds.warning(u"AnyHair: binding mesh {} spans {:.4g} cm (area {:.4g} cm^2). "
                     u"XGen density is per cm^2. Check the export scale mode and binding region."
                     .format(scalp, extent, area))
    return area


def _classic_preview(description):
    if cmds.about(batch=True):
        return
    cmds.select(description, replace=True)
    try:
        import xgenm.xgGlobal as xgg

        mel.eval("XgCreateDescriptionEditor;")
        if xgg.DescriptionEditor is None:
            raise RuntimeError("The XGen Description Editor did not open.")
        xgg.DescriptionEditor.refresh("Full")
    except (ImportError, AttributeError, RuntimeError, TypeError) as exc:
        cmds.warning("AnyHair: Open Generate > XGen Editor and choose {} to edit the new guides. {}"
                     .format(description, exc))
    try:
        cmds.xgmPreview(selected=True, progress=False)
    except (AttributeError, RuntimeError, TypeError) as exc:
        cmds.warning("AnyHair: Guides are ready. Click Preview in the XGen Editor to see the hairs. {}".format(exc))


def _classic(scalp, shapes, name, arnold):
    import xgenm as xg

    shapes = sorted(shapes)
    sources = [_parent(shape) for shape in shapes]
    if len(sources) != EXPECTED_CURVES or len(set(sources)) != len(sources):
        raise RuntimeError("Expected {} independent guide transforms. Re-export the Classic XGen bundle."
                           .format(EXPECTED_CURVES))
    # XGen Guide Check rejects guides at the same base. Keep each source curve
    # in the scene and convert one representative per exact world-space root.
    roots = set()
    curves = []
    for shape, source in zip(shapes, sources):
        root = tuple(cmds.pointPosition(shape + ".cv[0]", world=True))
        if root not in roots:
            roots.add(root)
            curves.append(source)
    if len(curves) != len(sources):
        cmds.warning("AnyHair: {} source curves share an existing guide root and will be kept as NURBS only."
                     .format(len(sources) - len(curves)))
    area = _scalp_preflight(scalp)
    # Refuse implausible densities before creating a collection or binding patches.
    if area < 8000.0 / 1000000.0:
        raise RuntimeError("Binding area is too small for Classic XGen (over 1,000,000 hairs/cm^2). "
                           "Check the export scale mode before binding.")
    density = 8000.0 / area
    scalp_transform = _parent(scalp)
    namespace = scalp_transform.rsplit("|", 1)[-1].rpartition(":")[0]
    prefix = namespace + ":" if namespace else ""
    previous_descriptions = set(xg.descriptions() or [])
    used_names = set(xg.palettes() or []) | previous_descriptions
    index = 1
    while True:
        stem = name if index == 1 else name + "_" + str(index)
        palette = prefix + stem + "_Collection"
        requested = prefix + stem + "_Description"
        if not any(node in used_names or cmds.objExists(node) for node in (palette, requested)):
            break
        index += 1
    description = requested
    try:
        faces = scalp_transform + ".f[*]"
        cmds.select(faces, replace=True)
        # Maya's create-and-bind wrapper takes the same short tokens as the
        # Create XGen Description UI. setActive takes a full renderer subtype.
        xg.createBindDescription(palette, requested, "Spline", "Random", "Renderman", "Guides", False)
        created = set(xg.descriptions() or []) - previous_descriptions
        if len(created) != 1:
            raise RuntimeError("XGen did not create one new Classic description on " + scalp_transform)
        description, = created
        palette = xg.palette(description)
        if not palette or not xg.boundGeometry(palette, description):
            raise RuntimeError("XGen did not create a collection and scalp patch for " + description)
        if xg.getActive(palette, description, "Primitive") != "SplinePrimitive":
            raise RuntimeError("XGen did not create a Spline description.")
        if arnold:
            # Arnold is a renderer setting within the RendermanRenderer output.
            renderer = "RendermanRenderer"
            try:
                arnold = (xg.getActive(palette, description, "Renderer") == renderer
                          or xg.setActive(palette, description, renderer))
                arnold = arnold and xg.setAttr("renderer", "Arnold Renderer", palette, description, renderer)
            except RuntimeError as exc:
                cmds.warning("AnyHair: Could not configure the Arnold renderer. {}".format(exc))
                arnold = False
            if not arnold:
                cmds.warning("AnyHair: Using FileRenderer. Load MtoA before XGen to enable Arnold in Preview/Output.")
        if not arnold and not xg.setActive(palette, description, "FileRenderer"):
            raise RuntimeError("XGen refused its FileRenderer output mode.")
        if not xg.setAttr("density", str(density), palette, description, "RandomGenerator"):
            raise RuntimeError("XGen could not set the initial density.")
        if not xg.setAttr("width", "0.015", palette, description, "SplinePrimitive"):
            raise RuntimeError("XGen could not set the initial width.")
        cmds.select(curves, replace=True)
        # xgmCurveToGuide uses the selected transforms and a description name.
        cmds.xgmCurveToGuide(description=description, deleteCurve=False)
        count = len(xg.descriptionGuides(description) or [])
        if count != len(curves):
            raise RuntimeError("XGen created {} guides from {} selected transforms.".format(count, len(curves)))
        if not xg.initInterpolation(palette, description):
            raise RuntimeError("XGen could not initialize guide interpolation.")
    except (AttributeError, RuntimeError, TypeError) as exc:
        cmds.select(curves, replace=True)
        raise RuntimeError("Classic XGen setup for {} failed. {}\n\n"
                           "The NURBS guides remain selected. In the XGen Editor, use a bound "
                           "Splines description controlled by Guides, then Utilities > Curves To Guides "
                           "> Base Proximity > Add Guides. Use Guide Check to inspect overlapping roots "
                           "or existing guides before retrying."
                           .format(description, exc))

    cmds.hide(sources)
    _classic_preview(description)
    return description


def _plugs(node, *attributes):
    missing = [attr for attr in attributes if not cmds.attributeQuery(attr, node=node, exists=True)]
    if missing:
        available = cmds.listAttr(node) or []
        raise RuntimeError("{} lacks {}. Installed attributes: {}"
                           .format(node, ", ".join(missing), ", ".join(available)))
    return tuple(node + "." + attr for attr in attributes)


def _spline_stack(description):
    # Walk actual connected spline data plugs. listHistory can also contain
    # nodes from mesh deformation, messages and unrelated description inputs.
    downstream, = _plugs(description, "inSplineData")
    stack = []
    while True:
        source = cmds.connectionInfo(downstream, sourceFromDestination=True)
        node, separator, _ = (source or "").partition(".")
        if not separator or node in stack:
            raise RuntimeError("Invalid XGen spline data connection into " + downstream)
        out, = _plugs(node, "outSplineData")
        if not cmds.isConnected(out, downstream):
            raise RuntimeError("Expected spline data from {} into {}".format(out, downstream))
        if cmds.nodeType(node) == "xgmSplineBase":
            return node, stack
        stack.append(node)
        downstream, = _plugs(node, "inSplineData")


def _ig_nodes():
    return set(cmds.ls(type=["xgmSplineDescription", "xgmSplineBase", "xgmModifierScale",
                            "xgmModifierSculpt", "xgmCurveToSpline"], long=True) or [])


def _interactive(scalp, path, name):
    area = _scalp_preflight(scalp)
    init_density = min(0.1, max(1e-6, 12.0 / area))
    flags = _command_flags("xgmCreateSplineDescription")
    if "density" not in flags and area > 5000.0:
        raise RuntimeError("Binding area is {:.4g} cm^2 and Maya lacks the -density flag. "
                           "Creating default hair could exhaust memory. Re-export with RAW_CM, "
                           "GROOM_CALIBRATED or a smaller scale.".format(area))
    scalp_transform = _parent(scalp)
    before = _ig_nodes()
    try:
        cmds.select(scalp_transform, replace=True)
        # Ask the installed native creator for its defaults, including the
        # initialized Sculpt layer. Maya versions register different flags.
        options = {key: value for key, value in (("name", name + "_Description"),
                   ("createDefaultHair", True), ("density", init_density)) if key in flags}
        cmds.xgmCreateSplineDescription(**options)
        shapes = [node for node in _ig_nodes() - before if cmds.nodeType(node) == "xgmSplineDescription"]
        if len(shapes) != 1:
            raise RuntimeError("Expected one newly created Interactive Groom description.")
        description = shapes[0]
        transform = _parent(description)
        base, stack = _spline_stack(description)
        sculpts = [node for node in stack if cmds.nodeType(node) == "xgmModifierSculpt"]
        if len(sculpts) != 1:
            raise RuntimeError("The native description did not create its editable Sculpt modifier.")
        sculpt = sculpts[0]
        sculpt_in, mute, frozen, tweaks, active_tweak = _plugs(
            sculpt, "inSplineData", "mute", "frozen", "tweaks", "activeTweak")
        # Keep the layer and activeTweak that Maya initializes. An array's
        # logical index need not be the ID used by the artist-facing editor.
        layers = cmds.getAttr(tweaks, multiIndices=True) or []
        if len(layers) != 1 or not cmds.getAttr(active_tweak):
            raise RuntimeError("The native Sculpt modifier did not initialize one active layer.")
        layer = "{}[{}]".format(tweaks, layers[0])
        children = cmds.attributeQuery("tweaks", node=sculpt, listChildren=True) or []
        if not {"enable", "lock"}.issubset(children):
            raise RuntimeError("Cannot enable the sculpt layer. Installed tweak attributes: {}".format(children))

        converter = cmds.createNode("xgmCurveToSpline", name=name + "_CurveToSpline")
        # Validate the installed xgenToolkit plugs before wiring the documented
        # Curve to Spline cache mode. In this mode there are no curve DAG inputs.
        file_plug, cache_plug, curves_plug, spline_in, spline_out, mesh_in = _plugs(
            converter, "fileName", "useAlembicCurve", "useMayaCurve", "inSplineData", "outSplineData", "inMeshData")
        mesh_out, = _plugs(base, "outMeshData")
        source = cmds.connectionInfo(sculpt_in, sourceFromDestination=True)
        cmds.connectAttr(mesh_out, mesh_in)
        cmds.connectAttr(source, spline_in)
        cmds.setAttr(curves_plug, False)
        cmds.setAttr(cache_plug, True)
        # The archive has one static sample. It needs no scene time connection.
        cmds.setAttr(file_plug, path, type="string")
        cmds.connectAttr(spline_out, sculpt_in, force=True)

        active, width, taper = _plugs(description, "activeSculpt", "width", "widthTaper")
        # The Alembic carries final diameters. Keep the description's width
        # multiplier neutral and leave width sculpting in the normal DG stack.
        cmds.setAttr(width, 1.0)
        cmds.setAttr(taper, 0.0)
        cmds.setAttr(mute, False)
        cmds.setAttr(frozen, False)
        cmds.setAttr(layer + ".enable", True)
        cmds.setAttr(layer + ".lock", False)
        sculpt_message = sculpt + ".message"
        if not cmds.isConnected(sculpt_message, active):
            cmds.connectAttr(sculpt_message, active, force=True)
        count = cmds.xgmSplineQuery(splineCount=transform)
        if count != EXPECTED_CURVES:
            raise RuntimeError("Maya evaluated {} splines from a cache of {}."
                               .format(count, EXPECTED_CURVES))
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        # Discard only this attempt's description and modifiers. Keep the scalp
        # selected for Maya's documented UI workflow and never show default hair.
        new_nodes = _ig_nodes() - before
        cleanup = [_parent(node) if cmds.nodeType(node) == "xgmSplineDescription" else node for node in new_nodes]
        if cleanup:
            try:
                cmds.delete(cleanup)
            except RuntimeError as cleanup_error:
                cmds.warning("AnyHair: remove these incomplete XGen nodes before retrying: {}. {}"
                             .format(", ".join(cleanup), cleanup_error))
        cmds.select(scalp_transform, replace=True)
        raise RuntimeError(u"Interactive setup failed in Maya {}. {}\n\n"
                           u"With the scalp selected, use Generate > Create Interactive Groom Splines. "
                           u"In the Interactive Groom Editor add Curve to Spline below Sculpt. "
                           u"In its Attribute Editor disable Curves, enable Cache, then browse to {}. "
                           u"Set the description's Width Scale to 1 and Taper to 0 for baked widths. "
                           u"Click Edit on the Sculpt layer to use the grooming brushes."
                           .format(cmds.about(version=True), exc, path))
    cmds.select(transform, replace=True)
    return transform


def main(scalp=None, directory=None):
    """Import the bundle or bind to a user-supplied matching mesh."""
    try:
        if cmds.upAxis(query=True, axis=True).lower() != "y":
            raise RuntimeError("Use a Y-up Maya scene. AnyHair Alembic positions are in centimetres.")
        if cmds.currentUnit(query=True, linear=True).lower() != "cm":
            raise RuntimeError("Set Maya Preferences > Settings > Working Units > Linear to "
                               "centimetres (cm) before importing this Y-up bundle.")
        include_scalp = bool(SCALP_FILE and scalp is None)
        directory = _bundle_dir(directory, include_scalp)
        curve_path = _path(directory, CURVE_FILE)
        _warn_paths(curve_path)
        if not include_scalp:
            meshes = _shapes(scalp, "mesh") if scalp else (
                cmds.ls(selection=True, dag=True, type="mesh", noIntermediate=True, long=True) or [])
            if len(meshes) != 1:
                raise RuntimeError("Select the matching binding scalp mesh before running the loader.")
            scalp = meshes[0]

        classic = PROFILE == "XGEN_GUIDES"
        arnold = False
        if classic:
            _ensure_classic_scene()
            arnold = _load_classic_renderer()
        _load_plugin("xgenToolkit")
        if include_scalp or classic:
            if classic or SCALP_FORMAT == "abc":
                _load_plugin("AbcImport")
            group = cmds.ls(cmds.group(empty=True, world=True, name=":" + GROUP_NAME), long=True)[0]
            name = group.rsplit("|", 1)[-1]
            if include_scalp:
                scalp = _import_scalp(directory, group)
                # Classic patches are named after the bound geometry. Give
                # this imported scalp a unique name for repeat imports.
                if classic or SCALP_FORMAT == "obj":
                    cmds.rename(_parent(scalp), ":" + name + "_Scalp")
                    scalp, = _shapes(group, "mesh")
                if BINDING_WARNING:
                    cmds.warning(BINDING_WARNING)
        else:
            name = GROUP_NAME
        if not cmds.polyEvaluate(scalp, uvcoord=True):
            raise RuntimeError("Make the matching, populated UV set current on the binding scalp.")
        if classic:
            result = _classic(scalp, _import(curve_path, group, "nurbsCurve"), name, arnold)
        else:
            result = _interactive(scalp, curve_path, name)
        if include_scalp and HIDE_IMPORTED_SCALP:
            cmds.setAttr(scalp + ".visibility", False)
        return result
    except _Cancelled:
        cmds.warning("AnyHair: Import canceled.")
        return None
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        if not cmds.about(batch=True):
            cmds.confirmDialog(title="AnyHair XGen import", message=u"{}".format(exc), button=["OK"])
        raise


def onMayaDroppedPythonFile(*args, **kwargs):
    main()


if not globals().get("__file__") or globals().get("__name__") == "__main__":
    main()
`;

export function buildMayaLoaderScript(
  curveFilename: string,
  scalpFilename: string | null,
  profile: XGenProfile,
  groupName: string,
  curveCount: number,
): string {
  const pyStr = (s: string | null) => s === null ? 'None' : 'u' + JSON.stringify(s).replace(
    /[^\x20-\x7e]/gu, c => {
      const value = c.codePointAt(0)!;
      return value > 0xffff ? `\\U${value.toString(16).padStart(8, '0')}` : `\\u${value.toString(16).padStart(4, '0')}`;
    },
  );
  return (
    `"""${MAYA_LOADER_DOC}"""\n\n` +
    `PROFILE = ${pyStr(profile)}\n` +
    `CURVE_FILE = ${pyStr(curveFilename)}\n` +
    `SCALP_FILE = ${pyStr(scalpFilename)}\n` +
    `SCALP_FORMAT = u"abc"\n` +
    `GROUP_NAME = ${pyStr(groupName)}\n` +
    `EXPORT_DIR_HINT = None\nEXPECTED_CURVES = ${curveCount}\n` +
    `BINDING_WARNING = None\nHIDE_IMPORTED_SCALP = False\n` +
    MAYA_LOADER_BODY
  );
}

// IEEE 802.3 CRC-32 lookup table for zero-dependency PKZIP archive creation
const CRC32_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    tbl[i] = c >>> 0;
  }
  return tbl;
})();

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

/** Build a standard uncompressed (STORE) PKZIP Blob from named byte entries. */
function buildZipBlob(entries: Array<{ name: string; data: Uint8Array }>): Blob {
  const localParts: Uint8Array[] = [];
  const centralParts: Uint8Array[] = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBytes = textEnc.encode(entry.name);
    const data = entry.data;
    const sum = crc32(data);
    const size = data.byteLength >>> 0;

    // Local file header (30 bytes + filename)
    const lh = new Uint8Array(30 + nameBytes.length);
    const ldv = new DataView(lh.buffer);
    ldv.setUint32(0, 0x04034b50, true);
    ldv.setUint16(4, 20, true);      // version needed: 2.0
    ldv.setUint16(6, 0x0800, true);  // UTF-8 filename flag
    ldv.setUint16(8, 0, true);       // compression: STORE
    ldv.setUint16(10, 0, true);      // mod time
    ldv.setUint16(12, 0x5421, true); // mod date
    ldv.setUint32(14, sum, true);
    ldv.setUint32(18, size, true);
    ldv.setUint32(22, size, true);
    ldv.setUint16(26, nameBytes.length, true);
    ldv.setUint16(28, 0, true);
    lh.set(nameBytes, 30);
    localParts.push(lh, data);

    // Central directory header (46 bytes + filename)
    const ch = new Uint8Array(46 + nameBytes.length);
    const cdv = new DataView(ch.buffer);
    cdv.setUint32(0, 0x02014b50, true);
    cdv.setUint16(4, 20, true);
    cdv.setUint16(6, 20, true);
    cdv.setUint16(8, 0x0800, true);
    cdv.setUint16(10, 0, true);
    cdv.setUint16(12, 0, true);
    cdv.setUint16(14, 0x5421, true);
    cdv.setUint32(16, sum, true);
    cdv.setUint32(20, size, true);
    cdv.setUint32(24, size, true);
    cdv.setUint16(28, nameBytes.length, true);
    cdv.setUint16(30, 0, true);
    cdv.setUint16(32, 0, true);
    cdv.setUint16(34, 0, true);
    cdv.setUint16(36, 0, true);
    cdv.setUint32(38, 0, true);
    cdv.setUint32(42, offset >>> 0, true);
    ch.set(nameBytes, 46);
    centralParts.push(ch);

    offset += lh.byteLength + size;
  }

  let cdSize = 0;
  for (const ch of centralParts) cdSize += ch.byteLength;

  // End of central directory record (22 bytes)
  const eocd = new Uint8Array(22);
  const edv = new DataView(eocd.buffer);
  edv.setUint32(0, 0x06054b50, true);
  edv.setUint16(4, 0, true);
  edv.setUint16(6, 0, true);
  edv.setUint16(8, entries.length, true);
  edv.setUint16(10, entries.length, true);
  edv.setUint32(12, cdSize >>> 0, true);
  edv.setUint32(16, offset >>> 0, true);
  edv.setUint16(20, 0, true);

  return new Blob([...localParts, ...centralParts, eocd] as BlobPart[], { type: 'application/zip' });
}

const MAYA_README = `AnyHair XGen for Maya 2020-2025

1. Extract all files to one folder with an ASCII path and no spaces.
2. Use a Y-up Maya scene in centimetres (cm). For Classic, set the project and save a .ma or .mb scene.
   If there is no scalp archive, select the matching UV-mapped scalp.
3. Load *_maya_xgen.py into a Python tab in Maya's Script Editor. Select all and
   press Ctrl+Enter. If prompted, choose the folder containing the Alembic files.

Shape the orange Classic guides with the Sculpt Guides Tool or edit their CVs.
Refresh the preview in the XGen Editor.
For manual import, use Cache > Alembic Cache > Import Alembic for each .abc file.
Bind a Splines description controlled by Guides to the scalp. Select the child
transforms under Guides and use Utilities > Curves To Guides > Base Proximity > Add Guides.

To sculpt Interactive Groom, open Generate > Interactive Grooming Editor. Click Edit
on the Sculpt layer above Curve to Spline and use the grooming brushes.
Keep the curve .abc at its cache path.
The Alembic fixes the strand count and CV topology. Choose those at export time,
before adding sculpt strokes.
For manual setup, import the scalp .abc and create Interactive Groom Splines on it.
Add Curve to Spline below Sculpt, disable Curves, enable Cache and browse to the
curve .abc from that modifier.
Set Width Scale to 1 and Taper to 0 on the description to use the exported widths.

Save the Maya scene after editing. Keep the Classic project's xgen data with it.

AnyHair XGen 导入 Maya 2020-2025

1. 解压全部文件到同一文件夹，路径使用 ASCII 字符且不含空格。
2. 使用 Y 轴向上、单位为厘米 (cm) 的场景。Classic 模式请先设置 Maya 项目，并保存 .ma 或 .mb 场景。
   如果没有头皮文件，请选择匹配的头皮网格（需要 UV）。
3. 在 Maya 脚本编辑器的 Python 标签页中打开 *_maya_xgen.py，全选后按 Ctrl+Enter 运行脚本。
   若出现选择窗口，请选择 Alembic 文件所在的文件夹。

Classic 模式下，在 XGen 编辑器中编辑橙色导向曲线，并刷新预览。手动导入时，分别导入 .abc 文件，
在头皮上创建由导向曲线控制的样条描述，选择 Guides 下的各曲线变换节点，执行
Utilities > Curves To Guides > Base Proximity > Add Guides。

Interactive 模式下，打开 Generate > Interactive Grooming Editor，在 Curve to Spline 上方的 Sculpt 层
点击 Edit，然后使用修饰笔刷。请保留缓存路径中的发丝 .abc 文件。如果自动导入失败，
请在头皮上创建交互式修饰样条，在 Sculpt 下方添加 Curve to Spline，关闭 Curves，启用 Cache，
然后选择发丝 .abc 文件。使用导出宽度时，请将描述的 Width Scale 设为 1，Taper 设为 0。
发丝数量和控制点拓扑由 Alembic 缓存决定，请在开始雕刻前设定导出参数。

编辑后请保存 Maya 场景，并保留 Classic 项目的 xgen 数据目录。
`;

export function exportXGenBundleZip(
  groom: GroomBuffers,
  baseName: string,
  profile: XGenProfile,
  options: XGenExportOptions = {},
): { blob: Blob; filename: string } {
  const safeStem = baseName.replace(/[^A-Za-z0-9_]+/g, '_').replace(/^_+|_+$/g, '') || 'Groom';
  const suffix = profile === 'XGEN_GUIDES' ? 'xgen_guides' : 'xgen_interactive';
  const stem = `${safeStem}_${suffix}`;
  const groupName = `AnyHair_XGen_${safeStem}`;
  const curveFile = `${stem}.abc`;
  const hasScalp = groom.scalpVertexCount > 0 && groom.scalpTriangleCount > 0;
  const scalpFile = hasScalp ? `${stem}_scalp.abc` : null;
  const scriptFile = `${stem}_maya_xgen.py`;

  const scaleCm = resolveXGenScaleCm(groom, options);
  const data = prepareCurves(groom, profile, scaleCm, options);
  const entries: Array<{ name: string; data: Uint8Array }> = [
    { name: curveFile, data: writeCurveArchive(data, profile, `${groupName}_curves`) },
  ];
  if (scalpFile) {
    entries.push({
      name: scalpFile,
      data: buildXGenScalpAbcBytes(groom, `${groupName}_scalp`, scaleCm),
    });
  }
  entries.push({
    name: scriptFile,
    data: textEnc.encode(buildMayaLoaderScript(curveFile, scalpFile, profile, groupName, data.counts.length)),
  }, {
    name: 'README_MAYA.txt',
    data: textEnc.encode(MAYA_README),
  });

  return {
    blob: buildZipBlob(entries),
    filename: `${stem}.zip`,
  };
}
