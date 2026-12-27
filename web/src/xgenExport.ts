/**
 * Pure TypeScript Maya XGen exporter (.abc curves + _scalp.abc PolyMesh + Maya loader .py)
 * bundled into a single zero-dependency .zip archive.
 * Mirrors addon/any_hair/core/xgen_export.py and xgen_guides.py.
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
import type { GroomBuffers, GuideSemantics } from './types';

export type XGenProfile = 'XGEN_GUIDES' | 'XGEN_INTERACTIVE';
export type XGenScaleMode = 'SCENE_METERS_TO_CM' | 'RAW_CM' | 'GROOM_CALIBRATED' | 'CUSTOM';

export const DEFAULT_GUIDE_CAP = 320;
export const DEFAULT_GUIDE_CV_COUNT = 24;

export interface XGenExportOptions {
  scaleMode?: XGenScaleMode;
  /** Centimetres per world unit in CUSTOM mode. */
  customScaleCm?: number;
  /** Defaults to 320 for Classic and unlimited for Interactive. Zero keeps all curves.
   * Reducing the Classic count selects at most one guide per exact root. */
  maxCurves?: number;
  /** Classic only. Defaults to 24. Zero preserves CVs. Curved cubic guides are fitted to their evaluated shape.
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
  layout?: ClassicLayout;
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

// Classic preparation runs in Maya centimetres, in double precision until packing.
type Vec = [number, number, number];
const add = (a: Vec, b: Vec): Vec => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
const sub = (a: Vec, b: Vec): Vec => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const mul = (a: Vec, s: number): Vec => [a[0]*s, a[1]*s, a[2]*s];
const dot = (a: Vec, b: Vec) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const cross = (a: Vec, b: Vec): Vec => [
  a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0],
];
const norm = (a: Vec) => Math.sqrt(dot(a, a));
const unit = (a: Vec) => mul(a, 1 / Math.max(norm(a), 1e-30));
const distance = (a: Vec, b: Vec) => norm(sub(a, b));
const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));
const point = (xyz: ArrayLike<number>, i: number): Vec => [xyz[3*i], xyz[3*i+1], xyz[3*i+2]];
const indices = (n: number) => Array.from({ length: n }, (_, i) => i);
const numeric = (a: number, b: number) => a - b;

function curvePoints(data: CurveData, row: number): Vec[] {
  return Array.from({ length: data.counts[row] }, (_, j) => point(data.xyz, data.offsets[row] + j));
}

function arcLengths(points: Vec[]): Float64Array {
  const arc = new Float64Array(points.length);
  for (let i = 1; i < points.length; i++) arc[i] = arc[i-1] + distance(points[i-1], points[i]);
  return arc;
}

// Inverse piecewise-linear lookup. Like np.interp, take the last of repeated stations.
function station(x: number, knots: Float64Array): number {
  let lo = 0, hi = knots.length - 1;
  if (x >= knots[hi]) return hi;
  if (x < knots[0]) return 0;
  while (hi - lo > 1) {
    const mid = (lo + hi) >>> 1;
    if (knots[mid] <= x) lo = mid;
    else hi = mid;
  }
  return lo + (x - knots[lo]) / (knots[hi] - knots[lo]);
}

function interpolate(values: Float64Array, at: number): number {
  const i = Math.min(Math.floor(at), values.length - 2);
  return values[i] + (values[i+1] - values[i]) * (at - i);
}

const knot = (i: number, n: number) => clamp(i - 3, 0, n - 3);
function greville(n: number): Float64Array {
  return Float64Array.from({ length: n }, (_, i) =>
    (knot(i+1, n) + knot(i+2, n) + knot(i+3, n)) / (3 * (n-3)));
}

interface Basis { first: number; weights: number[] }

// Four nonzero Cox-de Boor weights on the same clamped knots written into the ABC.
function basis(n: number, u: number): Basis {
  const x = u * (n - 3);
  const first = Math.min(Math.floor(x), n - 4);
  const weights = [1, 0, 0, 0];
  for (let degree = 1; degree <= 3; degree++) {
    let carry = 0;
    for (let j = 0; j < degree; j++) {
      const left = knot(first + 4 + j - degree, n), right = knot(first + 4 + j, n);
      const w = weights[j] / (right - left);
      weights[j] = carry + (right - x) * w;
      carry = (x - left) * w;
    }
    weights[degree] = carry;
  }
  return { first, weights };
}

function evaluate(points: Vec[], { first, weights }: Basis): Vec {
  const p: Vec = [0, 0, 0];
  for (let j = 0; j < 4; j++) {
    const q = points[first + j];
    for (let k = 0; k < 3; k++) p[k] += weights[j] * q[k];
  }
  return p;
}

function samples(points: Vec[], spans: number): Vec[] {
  return Array.from({ length: spans + 1 }, (_, i) => evaluate(points, basis(points.length, i / spans)));
}

// Normal equations for Q2..Q(n-2) have half-bandwidth three. Factor once
// for XYZ and the scalar coefficient of the constrained tangent handle.
function solveControls(design: Basis[], targets: Vec[], n: number, tip: Vec, tangent: Vec, step: number): Vec[] {
  const size = n - 3;
  const lower = new Float64Array(size * 4);
  const rhs = new Float64Array(size * 4);
  const equations = design.map(({ first, weights }, i) => {
    const value = sub(targets[i] ?? [0, 0, 0], mul(tip, weights[n - 1 - first] ?? 0));
    const handle = weights[1 - first] ?? 0;
    const start = Math.max(first, 2), end = Math.min(first + weights.length, n - 1);
    for (let j = start; j < end; j++) {
      const row = (j - 2) * 4, w = weights[j - first];
      for (let k = start; k <= j; k++) lower[row+j-k] += w * weights[k-first];
      for (let k = 0; k < 3; k++) rhs[row+k] += w * value[k];
      rhs[row+3] += w * handle;
    }
    return { first, weights, value, handle, start, end };
  });
  // Banded Cholesky and forward/back substitution.
  for (let i = 0; i < size; i++) {
    for (let j = Math.max(0, i-3); j <= i; j++) {
      let v = lower[4*i+i-j];
      for (let k = Math.max(0, i-3); k < j; k++) v -= lower[4*i+i-k] * lower[4*j+j-k];
      lower[4*i+i-j] = i === j ? Math.sqrt(v) : v / lower[4*j];
    }
    for (let k = 0; k < 4; k++) {
      for (let j = Math.max(0, i-3); j < i; j++) rhs[4*i+k] -= lower[4*i+i-j] * rhs[4*j+k];
      rhs[4*i+k] /= lower[4*i];
    }
  }
  for (let i = size-1; i >= 0; i--) {
    for (let k = 0; k < 4; k++) {
      for (let j = i+1; j < Math.min(size, i+4); j++) rhs[4*i+k] -= lower[4*j+j-i] * rhs[4*j+k];
      rhs[4*i+k] /= lower[4*i];
    }
  }
  let numerator = 0, denominator = 0;
  for (const { first, weights, value, handle, start, end } of equations) {
    let residual = handle;
    const delta: Vec = [...value];
    for (let j = start; j < end; j++) {
      const w = weights[j-first], row = 4*(j-2);
      for (let k = 0; k < 3; k++) delta[k] -= w * rhs[row+k];
      residual -= w * rhs[row+3];
    }
    numerator += residual * dot(tangent, delta);
    denominator += residual * residual;
  }
  const upper = Math.min(.75 * step, 1.2);
  const alpha = clamp(numerator / denominator, Math.min(.025 * step, upper), upper);
  const q: Vec[] = [[0, 0, 0], mul(tangent, alpha)];
  for (let r = 0; r < rhs.length; r += 4) {
    q.push(sub([rhs[r], rhs[r+1], rhs[r+2]], mul(tangent, alpha * rhs[r+3])));
  }
  q.push(tip);
  return q;
}

type Comb = { normal: Vec; direction: Vec };

// Keep successive distal derivatives forward relative to the source's
// Greville chords, including the unconstrained least-squares tip handle.
function guardTip(q: Vec[], reference: Vec[], exit: Vec) {
  const first = Math.max(2, q.length - 1 - Math.ceil(.25 * (q.length - 1)));
  const original = q.slice();
  for (const scale of [1,.5,.25,.125,0]) {
    for (let i = first; i < q.length-1; i++) {
      q[i] = add(reference[i],mul(sub(original[i],reference[i]),scale));
    }
    let previous: Vec | undefined, clear = true;
    for (let i = first; i < q.length; i++) {
      const edge = unit(sub(q[i],q[i-1]));
      if (dot(edge,unit(sub(reference[i],reference[i-1]))) < .35 ||
          (previous && dot(previous,edge) < 0)) clear = false;
      previous = edge;
    }
    if (clear && dot(previous!,exit) >= .35) return;
  }
  const k = q.length-1;
  if (dot(unit(sub(q[k],q[k-1])),exit) < .35) {
    const handle = Math.min(distance(q[k],q[k-1]),.35*distance(q[k],q[k-2]));
    q[k-1] = sub(q[k],mul(exit,handle));
  }
}

function fitCubic(points: Vec[], count: number, gather: number, surface?: Surface, comb?: Comb) {
  const p = points.map(v => sub(v, points[0]));
  let tangent = unit(p.find(v => norm(v) > 0)!);
  let extent = 0, deviation = 0;
  for (const v of p) {
    extent = Math.max(extent, norm(v));
    deviation = Math.max(deviation, norm(cross(v, tangent)));
  }
  if (deviation <= 1e-6 * extent) return undefined;
  const spans = Math.max(192, 12 * (p.length - 3));
  const path = samples(p, spans), arc = arcLengths(path), length = arc[spans];
  const budget = count - 3;
  const extra = Math.min(.32, .055 * budget, 2.2 / budget) * length;
  const source = greville(p.length);
  const throat = gather > 1 && gather < p.length-1 ? interpolate(arc, source[gather] * spans) : undefined;
  const metric = arc.map(s => s + extra * (1 - Math.exp(-s / 1.45)) +
    (throat === undefined ? 0 : Math.min(.16, 1/budget) * length * (1 + Math.tanh((s - throat) / 1.2)) * .5));
  if (budget >= 8) {
    const bends = new Float64Array(spans + 1);
    let prev = unit(sub(path[1], path[0]));
    for (let i = 1; i < spans; i++) {
      const next = unit(sub(path[i+1], path[i]));
      bends[i] = bends[i-1] + distance(next, prev);
      prev = next;
    }
    bends[spans] = bends[spans-1];
    const factor = length / (3 * Math.max(budget, bends[spans]));
    for (let i = 0; i <= spans; i++) metric[i] += factor * bends[i];
  }
  const start = metric[0], total = metric[spans] - start;
  for (let i = 0; i <= spans; i++) metric[i] = (metric[i] - start) / total;
  const sourceU = (v: number) => station(v, metric) / spans;
  const design: Basis[] = [], targets: Vec[] = [];
  for (let i = 0; i <= spans; i++) {
    design.push(basis(count, i / spans));
    const at = sourceU(i / spans);
    let target = evaluate(p, basis(p.length, at));
    if (comb) {
      const s = interpolate(arc, at * spans), fade = clamp((s - 1.5) / 5, 0, 1);
      const blend = .85 * (1 - fade*fade*(3 - 2*fade)) * Math.min(1, (length-s)/2);
      const flat = sub(target, mul(comb.normal, dot(target, comb.normal)));
      const radius = norm(flat);
      const turned = unit(add(mul(flat, 1-blend), mul(comb.direction, radius*blend)));
      target = add(target, sub(mul(turned, radius), flat));
    }
    targets.push(target);
  }
  if (comb) {
    const pitch = clamp(dot(tangent, comb.normal), .26, .74);
    tangent = add(mul(comb.direction, Math.sqrt(1-pitch*pitch)), mul(comb.normal, pitch));
  }
  // Second differences regularize the fit without relaxing either endpoint.
  for (let i = 0; i < count-2; i++) design.push({ first: i, weights: [.04, -.08, .04] });
  const step = interpolate(arc, station(1 / (count-3), metric));
  const q = solveControls(design, targets, count, p[p.length-1], tangent, step).map(v => add(v, points[0]));
  q[0] = points[0];
  q[count-1] = points[points.length-1];
  const clear = !surface || clearLaunch(q, surface, !!comb);
  const parameter = greville(count).map(sourceU);
  guardTip(q,Array.from(parameter,u => add(evaluate(p,basis(p.length,u)),points[0])),
    unit(sub(path[path.length-1],path[path.length-2])));
  return { q, clear, stations: parameter.map(u => station(u,source)) };
}

// Project the worst violated evaluated sample while keeping both pins fixed.
function clearLaunch(q: Vec[], surface: Surface, comb: boolean): boolean {
  const n = q.length, original = q.slice(), spans = 32 * (n-3);
  let tangent = unit(sub(q[1], q[0])), handle = distance(q[1], q[0]);
  const depths = [q[0], q[n-1]].map(pin => -surface.closest(pin).signed);
  if (arcLengths(samples(q, spans))[spans] > 3.5) depths[1] = 0;
  const pinClear = depths[0] <= 1e-5 && depths[1] <= 1e-5;
  for (let pass = 0; pass < 24; pass++) {
    if (comb && dot(tangent, unit(sub(q[2], q[1]))) < .78) {
      const chord = sub(q[2], q[0]);
      handle = Math.min(handle, .35 * norm(chord));
      tangent = unit(add(mul(tangent, .3), mul(unit(chord), .7)));
      q[1] = add(q[0], mul(tangent, handle));
    }
    const arc = arcLengths(samples(q, spans)), length = arc[spans], limit = Math.min(3.5, length);
    let worst = 0;
    let violation: { row: Basis; normal: Vec; signed: number; strength: number; ray: number } | undefined;
    for (let i = 1; i <= 288; i++) {
      const s = limit * (i / 288);
      const row = basis(n, station(s, arc) / spans);
      const hit = surface.closest(evaluate(q, row));
      let signed = hit.signed;
      for (let k = 0; k < 2; k++) {
        if (depths[k] <= 0) continue;
        const ramp = Math.min(1, (k ? length-s : s) / Math.min(.25*length, Math.max(.25, 4*depths[k])));
        signed += depths[k] * (1 - ramp*ramp*(3 - 2*ramp));
      }
      if (pinClear) signed -= (comb ? .025 : .008) * Math.min(1, s / .18);
      if (signed >= -1e-6) continue;
      const { first, weights } = row;
      const ray = (weights[1-first] ?? 0) * dot(hit.normal, tangent);
      const near = (weights[2-first] ?? 0) + (n > 4 ? weights[3-first] ?? 0 : 0) > .75;
      let strength = comb ? (weights[1-first] ?? 0) ** 2 : 0;
      for (let j = 0; j < 4; j++) {
        const k = first + j;
        if (k === 1 && comb) continue;
        if (k < 2 || k === n-1 || (near && k > 3)) weights[j] = 0;
        strength += weights[j] ** 2;
      }
      if (strength <= 1e-12 || -signed / Math.sqrt(strength) <= worst) continue;
      worst = -signed / Math.sqrt(strength);
      violation = { row, normal: hit.normal, signed, strength, ray };
    }
    if (!violation) return true;
    const { row, normal, signed, strength, ray } = violation;
    const deficit = -signed * 1.02 + 1e-5, alpha = dot(sub(q[1], q[0]), tangent);
    const change = comb ? 0 : clamp(deficit * ray / (strength + ray*ray), .25*handle-alpha, Math.min(1.2, 1.5*handle)-alpha);
    q[1] = add(q[1], mul(tangent, change));
    const lift = (deficit - change * ray) / strength;
    for (let j = 0; j < 4; j++) {
      if (!row.weights[j]) continue;
      const k = row.first + j;
      q[k] = add(q[k], mul(normal, row.weights[j] * lift));
    }
    if (comb) tangent = unit(sub(q[1], q[0]));
    for (let k = 2; k < n-1; k++) {
      const offset = sub(q[k], original[k]);
      q[k] = add(original[k], mul(offset, 1 / Math.max(1, norm(offset) / limit)));
    }
  }
  return false;
}

interface ScalpGeometry {
  verts: Float32Array;
  indices: Int32Array;
  vNorms: Float64Array;
}

type Link = [face: number, cost: number];
type QueueEntry = [distance: number, face: number, label: number];
type Box = { low: Vec; high: Vec } & ({ faces: number[] } | { left: Box; right: Box });

function boxDistance(p: Vec, box: Box): number {
  let squared = 0;
  for (let k = 0; k < 3; k++) squared += Math.max(0, box.low[k]-p[k], p[k]-box.high[k]) ** 2;
  return squared;
}

function closestPoint(p: Vec, tri: Vec[], normal: Vec): Vec {
  let best = Infinity, nearest = tri[0], inside = true;
  for (let i = 0; i < 3; i++) {
    const a = tri[i], edge = sub(tri[(i+1)%3], a), delta = sub(p, a);
    if (dot(cross(edge, delta), normal) < 0) inside = false;
    const t = clamp(dot(delta, edge) / Math.max(dot(edge, edge), 1e-30), 0, 1);
    const foot = add(a, mul(edge, t)), diff = sub(p, foot), d = dot(diff, diff);
    if (d < best) { best = d; nearest = foot; }
  }
  return inside ? sub(p, mul(normal, dot(sub(p, tri[0]), normal))) : nearest;
}

// Lexicographic heap order matches heapq even on equidistant face boundaries.
function before(a: QueueEntry, b: QueueEntry): boolean {
  return (a[0]-b[0] || a[1]-b[1] || a[2]-b[2]) < 0;
}

class Surface {
  readonly graph: Link[][];
  readonly centers: Vec[] = [];
  readonly area: number[] = [];
  readonly outward: Vec[] = [];
  readonly topology: [number, number];
  private readonly triangles: Vec[][] = [];
  private readonly normals: Vec[] = [];
  private readonly tree: Box;

  constructor({ verts, indices: faces, vNorms }: ScalpGeometry) {
    const n = faces.length / 3;
    this.graph = Array.from({ length: n }, () => []);
    const vertices = indices(verts.length/3).map(i => point(verts, i));
    const centers = this.centers, midpoints: Vec[] = [];
    const edges = new Map<number, number>();
    const topology = new DataView(new ArrayBuffer(n * 16));
    for (let i = 0; i < n; i++) {
      const ids = [faces[3*i], faces[3*i+1], faces[3*i+2]];
      const tri = ids.map(j => vertices[j]);
      this.triangles.push(tri);
      const [a, b, c] = tri;
      const areaVector = cross(sub(b, a), sub(c, a));
      this.area.push(.5 * norm(areaVector));
      const normal = unit(areaVector);
      this.normals.push(normal);
      const smooth = add(add(point(vNorms, ids[0]), point(vNorms, ids[1])), point(vNorms, ids[2]));
      this.outward.push(dot(smooth, normal) < 0 ? mul(normal, -1) : normal);
      centers.push(mul(add(add(a, b), c), 1/3));
      midpoints.push([0, 0, 0]);
      for (let k = 0; k < 3; k++) {
        midpoints[i][k] = Math.min(a[k], b[k], c[k]) + Math.max(a[k], b[k], c[k]);
        const u = ids[k], v = ids[(k+1)%3];
        const key = Math.min(u,v) * vertices.length + Math.max(u,v);
        const other = edges.get(key);
        if (other === undefined) edges.set(key, i);
        else {
          const cost = distance(centers[i], centers[other]);
          this.graph[i].push([other, cost]);
          this.graph[other].push([i, cost]);
        }
      }
      // Face order matters, corner winding does not. Maya checks this CRC before binding.
      topology.setInt32(i*16, 3, true);
      ids.sort(numeric).forEach((id, j) => topology.setInt32(i*16 + 4*(j+1), id, true));
    }
    this.topology = [n, crc32(new Uint8Array(topology.buffer))];
    const build = (ids: number[]): Box => {
      const low: Vec = [Infinity, Infinity, Infinity], high: Vec = [-Infinity, -Infinity, -Infinity];
      for (const i of ids) for (const p of this.triangles[i]) for (let k = 0; k < 3; k++) {
        low[k] = Math.min(low[k], p[k]);
        high[k] = Math.max(high[k], p[k]);
      }
      if (ids.length <= 16) return { low, high, faces: ids };
      const extent = sub(high, low), axis = extent.indexOf(Math.max(...extent));
      ids.sort((a, b) => midpoints[a][axis] - midpoints[b][axis]);
      const mid = ids.length >>> 1;
      return { low, high, left: build(ids.slice(0, mid)), right: build(ids.slice(mid)) };
    };
    this.tree = build(indices(n));
  }

  // A signed projection can jump across a concave fold. Test actual intersections.
  crosses(q: Vec[]): boolean {
    const path = samples(q, 64 * (q.length-3)), arc = arcLengths(path);
    const hit = (a: Vec, b: Vec, box: Box): boolean => {
      for (let k = 0; k < 3; k++) {
        if (Math.max(a[k], b[k]) < box.low[k] || Math.min(a[k], b[k]) > box.high[k]) return false;
      }
      if (!('faces' in box)) return hit(a, b, box.left) || hit(a, b, box.right);
      for (const i of box.faces) {
        const tri = this.triangles[i], n = this.normals[i];
        const h = dot(sub(a, tri[0]), n), g = dot(sub(b, tri[0]), n);
        if (h*g > 0 || Math.abs(h-g) <= 1e-12) continue;
        const p = add(a, mul(sub(b, a), h/(h-g)));
        if (distance(p, closestPoint(p, tri, n)) < 1e-7) return true;
      }
      return false;
    };
    for (let i = 1; i < path.length && arc[i-1] < 3; i++) {
      if (arc[i] <= .005) continue;
      const at = (d: number) => add(path[i-1], mul(sub(path[i], path[i-1]), (d-arc[i-1])/(arc[i]-arc[i-1])));
      if (hit(arc[i-1] < .005 ? at(.005) : path[i-1], arc[i] > 3 ? at(3) : path[i], this.tree)) return true;
    }
    return false;
  }

  closest(p: Vec, hint = 0) {
    let face = hint >= 0 && hint < this.graph.length ? hint : 0;
    let best = Infinity, nearest: Vec = p;
    const test = (i: number) => {
      const foot = closestPoint(p, this.triangles[i], this.normals[i]);
      const diff = sub(p, foot), d = dot(diff, diff);
      if (d < best) { best = d; face = i; nearest = foot; }
    };
    test(face);
    const visit = (node: Box) => {
      if (boxDistance(p, node) >= best) return;
      if ('faces' in node) {
        for (const i of node.faces) test(i);
      } else {
        let { left, right } = node;
        if (boxDistance(p, left) > boxDistance(p, right)) [left, right] = [right, left];
        visit(left);
        visit(right);
      }
    };
    visit(this.tree);
    const normal = this.outward[face];
    return { face, normal, signed: dot(sub(p, nearest), normal) };
  }

  // Either adjacent face may win an edge tie after float32 scene conversion.
  pinEdges(field: Int32Array, picked: number[], faces: number[], roots: Vec[]) {
    const occupied = new Set(picked.map(i => faces[i]));
    for (const i of picked) for (const [j] of this.graph[faces[i]]) {
      if (occupied.has(j)) continue;
      const foot = closestPoint(roots[i], this.triangles[j], this.normals[j]);
      if (distance(foot, roots[i]) <= 2e-5) {
        field[j] = i;
        occupied.add(j);
      }
    }
    return occupied;
  }

  // Reusing distances makes each FPS update visit only the newly covered cells.
  flood(seeds: Iterable<[number, number]>, distances = new Float64Array(this.graph.length).fill(Infinity)) {
    const owners = new Int32Array(this.graph.length).fill(-1);
    const heap: QueueEntry[] = [];
    const relax = (d: number, face: number, label: number) => {
      if (d >= distances[face]) return;
      distances[face] = d;
      owners[face] = label;
      const entry: QueueEntry = [d, face, label];
      let i = heap.length;
      while (i > 0) {
        const parent = (i-1) >>> 1;
        if (!before(entry, heap[parent])) break;
        heap[i] = heap[parent];
        i = parent;
      }
      heap[i] = entry;
    };
    for (const [face, label] of seeds) relax(0, face, label);
    while (heap.length) {
      const [d, face, label] = heap[0], last = heap.pop()!;
      if (heap.length) {
        let i = 0;
        while (2*i+1 < heap.length) {
          let child = 2*i+1;
          if (child+1 < heap.length && before(heap[child+1], heap[child])) child++;
          if (!before(heap[child], last)) break;
          heap[i] = heap[child];
          i = child;
        }
        heap[i] = last;
      }
      if (d > distances[face]) continue;
      for (const [other, cost] of this.graph[face]) relax(d + cost, other, label);
    }
    return owners;
  }
}

function spread(points: Vec[]): number {
  const low: Vec = [...points[0]], high: Vec = [...points[0]];
  for (const p of points) for (let k = 0; k < 3; k++) {
    low[k] = Math.min(low[k], p[k]);
    high[k] = Math.max(high[k], p[k]);
  }
  return norm(sub(high, low));
}

function roundEven(x: number): number {
  const i = Math.floor(x);
  return x - i === .5 ? i + i % 2 : Math.round(x);
}

function groupRows<K>(rows: number[], key: (i: number) => K): Map<K, number[]> {
  const result = new Map<K, number[]>();
  for (const i of rows) {
    const k = key(i);
    if (!result.has(k)) result.set(k, []);
    result.get(k)!.push(i);
  }
  return result;
}

function structuralLayers(data: CurveData, columns: GuideSemantics, roots: Vec[]): string[] {
  const { guideUpdoRegion: updo, guideForegroundTier: tier, guideBraidBundle: bundle,
    guideSourceComponent: component, guideScalpGatherEnd: gather } = columns;
  const braids = new Map<string, string>();
  const names = roots.map((_, i) => {
    const id = bundle?.[i] ?? -1;
    if (id >= 0 || updo?.[i] === 2) {
      const key = id >= 0 ? 'bundle' + id : 'component' + (component?.[i] ?? -1);
      if (!braids.has(key)) braids.set(key, 'braid_' + String(braids.size+1).padStart(2, '0'));
      return braids.get(key)!;
    }
    if (updo?.[i] === 1) return 'bun';
    return tier?.[i] === 1 || tier?.[i] === 2 || updo?.[i] === 3 ? 'fringe' : 'base_hair';
  });
  const base = indices(roots.length).filter(i => names[i] === 'base_hair' && (updo?.[i] ?? -1) < 0);
  const departure = gather?.slice() ?? new Int32Array(roots.length);
  const at = (i: number, j: number) => point(data.xyz, data.offsets[i]+j);
  // A partial column stream can still identify a shared, tightly converging waist.
  if (component) {
    const unknown = base.filter(i => component[i] >= 0 && departure[i] <= 0);
    for (const rows of groupRows(unknown, i => component[i]).values()) {
      if (rows.length < 3) continue;
      const width = spread(rows.map(i => roots[i]));
      if (width < 1) continue;
      const cv = (i: number, k: number) => roundEven((data.counts[i]-1) * (.15 + k * (.6 / 12)));
      const widths = indices(13).map(k => spread(rows.map(i => at(i, cv(i, k)))));
      const best = Math.min(...widths);
      if (best < Math.min(.8, .25 * width) && widths[12] > 1.5 * best) {
        for (const i of rows) departure[i] = cv(i, widths.indexOf(best));
      }
    }
  }
  const clusters: { center: Vec; rows: number[] }[] = [];
  for (const i of base) {
    if (departure[i] <= 1 || departure[i] >= data.counts[i]-1) continue;
    const throat = at(i, departure[i]);
    if (distance(roots[i], throat) < .6) continue;
    let best = Infinity, nearest: number[] | undefined;
    for (const { center, rows } of clusters) {
      const d = distance(center, throat);
      if (d < best) { best = d; nearest = rows; }
    }
    if (!nearest || best > 1.25) clusters.push({ center: throat, rows: [i] });
    else nearest.push(i);
  }
  let tail = 0;
  const nTotal = roots.length;
  const minMembers = Math.max(2, Math.ceil(.045 * nTotal));
  const minSpread = nTotal >= 45 ? 2.2 : .6;
  const maxRatio = nTotal >= 45 ? .42 : .6;
  for (const { rows } of clusters) {
    if (rows.length < minMembers) continue;
    const width = spread(rows.map(i => roots[i]));
    if (width >= minSpread && spread(rows.map(i => at(i, departure[i]))) < maxRatio * width) {
      const name = 'tail_' + String(++tail).padStart(2, '0');
      for (const i of rows) names[i] = name;
    }
  }
  const fringe = indices(roots.length).filter(i => names[i] === 'fringe');
  if (fringe.length >= 6) {
    const lo: Vec = [...roots[0]], hi: Vec = [...roots[0]];
    for (const r of roots) for (const k of [0,2]) {
      lo[k] = Math.min(lo[k], r[k]);
      hi[k] = Math.max(hi[k], r[k]);
    }
    const span = Math.max(hi[0]-lo[0], hi[2]-lo[2]);
    const tips = roots.map((_,i) => at(i, data.counts[i]-1));
    const bearing = tips.map<Vec>(t => [t[0]-(hi[0]+lo[0])/2, 0, t[2]-(hi[2]+lo[2])/2]);
    const falling = fringe.filter(i => tips[i][1] < roots[i][1] - .1*span);
    const bank = falling.length >= 6 ? falling : fringe;
    const axis = mul(bank.reduce<Vec>((sum,i) => add(sum, unit(bearing[i])), [0,0,0]), 1/bank.length);
    if (span > 0 && norm(axis) > .45) for (const i of base) {
      if (names[i] === 'base_hair' && dot(bearing[i], unit(axis)) > .32*span &&
          tips[i][1] < roots[i][1] - .1*span) names[i] = 'fringe';
    }
    if (span > 0 && norm(axis) > .45) for (const i of fringe) {
      if ((columns.guideUpdoRegion?.[i] ?? -1) < 0 && tips[i][1] > roots[i][1] &&
          dot(bearing[i],unit(axis)) < -.12*span) names[i] = 'base_hair';
    }
  }
  return names;
}

function trajectory(data: CurveData, p: Vec[], normal: Vec) {
  const path = data.degree === 3 ? samples(p, Math.max(32, 3*p.length)-1) : p;
  const arc = arcLengths(path), length = arc[path.length-1];
  const at = (s: number) => {
    const t = station(s, arc), i = Math.min(Math.floor(t), path.length-2);
    return add(path[i], mul(sub(path[i+1], path[i]), t-i));
  };
  const heading = (d: number) => unit(sub(at(Math.min(d, .85*length)), at(Math.min(.3, .2*length))));
  const project = (v: Vec) => {
    const flat = sub(v,mul(normal,dot(v,normal)));
    return norm(flat) > .15 ? unit(flat) : v;
  };
  const launch = heading(1.5);
  const stem = unit(add(launch, mul(heading(4.5), .55)));
  return { flow: project(stem), launch: project(launch), body: indices(24).map(i => at((i+1)*length/24)) };
}

function adjacentCells(surface: Surface, rows: number[], faces: number[]) {
  const cells = groupRows(rows, i => faces[i]);
  const distances = new Float64Array(surface.graph.length).fill(Infinity);
  const field = surface.flood(Array.from(cells, ([f, group]) => [f, group[0]]), distances);
  const neighbors = new Map(rows.map(i => [i, new Map<number, number>()]));
  for (const group of cells.values()) {
    for (const i of group.slice(1)) {
      neighbors.get(i)!.set(group[0], 0);
      neighbors.get(group[0])!.set(i, 0);
    }
  }
  for (let f = 0; f < field.length; f++) {
    const i = field[f];
    if (i < 0) continue;
    const near = neighbors.get(i)!;
    for (const [g, cost] of surface.graph[f]) {
      const j = field[g];
      if (j !== i && j >= 0) near.set(j, Math.min(near.get(j) ?? Infinity, distances[f]+cost+distances[g]));
    }
  }
  return { neighbors, field };
}

function launchQuality(surface: Surface, rows: number[], faces: number[], roots: Vec[], flow: Vec[],
                       quality: Float64Array) {
  const { neighbors } = adjacentCells(surface, rows, faces);
  for (const [i, near] of neighbors) {
    const local = [...near.keys()].filter(j => near.get(j)! <= 2.5 && distance(roots[i], roots[j]) <= 2.5).sort(numeric);
    if (!local.length) continue;
    const mean = mul(local.reduce<Vec>((a, j) => add(a, flow[j]), [0,0,0]), 1/local.length);
    const agreement = dot(flow[i], mean);
    quality[i] = clamp(.72 + .28 * agreement, .3, 1);
    // Penalize an impending crossing, but retain diverging banks of a parting.
    if (local.some(j => {
      const delta = sub(roots[j], roots[i]), relative = sub(flow[i], flow[j]);
      const speed2 = dot(relative, relative), t = dot(relative, delta) / Math.max(speed2, 1e-12);
      return t > 0 && t < 1.5 && distance(delta, mul(relative, t)) < .12 && speed2 > .25;
    })) quality[i] *= .5;
    if (local.length >= 2 && agreement < -.5) {
      quality[i] = .15;
    }
  }
}

// Measure both relative and absolute separation over the whole lock. For
// parallel spans, allow longitudinal staggering without relaxing lateral error.
function lockGap(a: Vec[], b: Vec[], rootDelta: Vec): number {
  let gap2 = 0;
  for (let k = 0; k < a.length; k++) {
    const delta = sub(a[k], b[k]), relative = sub(delta, rootDelta);
    let axis: Vec = [0,0,0];
    if (k) {
      const ta = unit(sub(a[k], a[k-1])), tb = unit(sub(b[k], b[k-1]));
      if (dot(ta, tb) > .5) axis = unit(add(ta, tb));
    }
    const width = (v: Vec) => dot(v, v) - .75*dot(v, axis)**2;
    gap2 = Math.max(gap2, Math.min(width(delta), width(relative)));
  }
  return Math.sqrt(gap2);
}

function patchGap(a: Vec[], b: Vec[], rootDelta: Vec, layer: string, relaxed = false) {
  const gap = lockGap(a,b,rootDelta);
  let total = 0, distal = 0, la = 0, lb = 0, peak = 0;
  for (let k = 1; k < a.length; k++) {
    const da = sub(a[k],a[k-1]), db = sub(b[k],b[k-1]);
    const ta = unit(da), tb = unit(db), agreement = dot(ta,tb);
    la += norm(da); lb += norm(db);
    total += agreement;
    if (k >= a.length-6) distal += agreement;
    const axis = unit(add(ta,tb)), delta = sub(a[k],b[k]);
    const width = (v: Vec) => Math.sqrt(Math.max(0,dot(v,v)-(agreement > .5 ? .94*dot(v,axis)**2 : 0)));
    peak = Math.max(peak,Math.min(width(delta),width(sub(delta,rootDelta))));
  }
  total /= a.length-1;
  distal /= 6;
  if (layer.startsWith('fringe')) return distal < .40 || total < .65 ? Infinity : gap * 1.12;
  const allowance = 1 + clamp((Math.min(la,lb)-8)/35,0,.85);
  const width = total >= .76 && distal >= .45 ? Math.min(gap,Math.max(peak,.76*gap)/allowance) : gap;
  return relaxed && total > .68 && distal > .4 ? width * (4.25/5.4) : width;
}

function flowPatches(surface: Surface, rows: number[], faces: number[], roots: Vec[], flow: Vec[], launch: Vec[],
                     components: Int32Array | undefined, body: Vec[][], regions: Int32Array, layer: string) {
  const { field, neighbors } = adjacentCells(surface, rows, faces);
  const parent = new Map(rows.map(i => [i, i]));
  const groups = new Map(rows.map(i => [i, [i]]));
  function find(i: number): number {
    while (parent.get(i) !== i) {
      parent.set(i, parent.get(parent.get(i)!)!);
      i = parent.get(i)!;
    }
    return i;
  }
  const edges: [number, number, number, boolean, number][] = [];
  for (const [i, near] of neighbors) {
    const extended = new Set(near.keys());
    for (const k of near.keys()) for (const j of neighbors.get(k)!.keys()) extended.add(j);
    for (const j of extended) {
      if (j <= i) continue;
      const shared = faces[i] === faces[j];
      const d = Math.max(near.get(j) ?? 0, distance(roots[i], roots[j]));
      if (!shared && d > 5.5) continue;
      const gap = patchGap(body[i], body[j], sub(roots[i], roots[j]), layer);
      if (!shared && gap > 5.4) continue;
      const same = !components || components[i] < 0 || components[j] < 0 || components[i] === components[j];
      let agreement = dot(flow[i], flow[j]);
      if (distance(roots[i],roots[j]) <= 1.6 && dot(launch[i],launch[j]) < .36)
        agreement = Math.min(agreement,dot(launch[i],launch[j]));
      const cost = d + gap + 2*(1-agreement) + (near.has(j) ? 0 : 1);
      const coherent = near.has(j) && d <= (same ? 4.5 : 3.5) && agreement >= (same ? .55 : .70);
      edges.push([shared ? -1 : cost, i, j, coherent, d]);
    }
  }
  edges.sort((a,b) => a[0]-b[0] || a[1]-b[1] || a[2]-b[2]);
  for (const [pairing,relax] of [[true,false],[true,true],[false,false],[false,true]]) {
    if (relax && rows.length < 3) continue;
    for (const [cost,i,j,coherent,d] of edges) {
      const a = find(i), b = find(j);
      if (a === b) continue;
      const left = groups.get(a)!, right = groups.get(b)!;
      if (cost >= 0) {
        const minimum = Math.min(left.length, right.length);
        if (relax ? minimum >= 3 || d > 5.5 : !coherent) continue;
        if (pairing && Math.max(left.length,right.length) > 1) continue;
        let opposite = dot(flow[i], flow[j]) < .36;
        // Guard the whole proposed union against chains across a part.
        if (left.some(k => right.some(l => {
          const delta = sub(roots[k], roots[l]);
          const distance = norm(delta);
          if (distance <= 1.6 && dot(launch[k],launch[l]) < .36) opposite = true;
          if (distance < 2.5 && dot(flow[k], flow[l]) < (distance <= 1.6 ? .50 : .36)) opposite = true;
          return patchGap(body[k],body[l],delta,layer,relax) > (relax ? 4.25 : 3.6);
        }))) continue;
        if (opposite && (!relax || (rows.length < 6 && d > 1.5) || minimum > 1 ||
            left.concat(right).some(k => distance(roots[k], body[k].at(-1)!) > 1.5))) continue;
      }
      parent.set(b, a);
      for (const k of right) left.push(k);
    }
  }
  const owners = new Map(rows.map(i => [i,find(i)]));
  for (const [cost,u,v,coherent] of edges) {
    if (!coherent || cost < 0) continue;
    const [i,j] = groups.get(owners.get(v)!)!.length === 1 ? [v,u] : [u,v];
    const solo = groups.get(owners.get(i)!)!, group = groups.get(owners.get(j)!)!;
    if (solo.length !== 1 || group.length < 3 || group.some(k => k !== j && faces[k] === faces[j])) continue;
    if (patchGap(body[i],body[j],sub(roots[i],roots[j]),layer) <= 3.6) {
      group.splice(group.indexOf(j),1);
      solo.push(j);
      owners.set(j,owners.get(i)!);
    }
  }
  const labels = new Map<number, number>();
  for (const i of rows) {
    const key = owners.get(i)!;
    if (!labels.has(key)) labels.set(key, labels.size+1);
    regions[i] = labels.get(key)!;
  }
  return field;
}

// Point-to-segment coverage catches staggered shafts, without vetoing a
// local crossing or a shared braid socket. The 24 samples are arc spaced.
function coincident(a: Vec[], b: Vec[]) {
  for (let axis = 0; axis < 3; axis++) {
    let lo = Infinity, hi = -Infinity;
    for (const p of a) { lo = Math.min(lo,p[axis]); hi = Math.max(hi,p[axis]); }
    if (b.every(p => p[axis] < lo-.21) || b.every(p => p[axis] > hi+.21)) return false;
  }
  function covered(p: Vec[], q: Vec[]) {
    let matches = 0;
    for (let i = 6; i < p.length && matches + p.length-i >= 9; i++) {
      for (let j = 5; j < q.length; j++) {
        const d = sub(p[i],q[j-1]), v = sub(q[j],q[j-1]);
        const t = clamp(dot(v,d)/Math.max(dot(v,v),1e-20),0,1);
        const gap = sub(d,mul(v,t));
        if (dot(gap,gap) < .21**2) {
          if (++matches >= 9) return true;
          break;
        }
      }
    }
    return false;
  }
  return covered(a,b) || covered(b,a);
}

// Estimate room for root-relative growth in the same scalp frame as the
// addon. No direction is inferred when the foreground is sparse or radial.
function jawClearance(centers: Vec[], body: Vec[][], tier?: Int32Array) {
  if (!tier) return;
  const bounds = (axis: Vec) => {
    let lo = Infinity, hi = -Infinity;
    for (const p of centers) {
      const v = dot(p,axis);
      lo = Math.min(lo,v);
      hi = Math.max(hi,v);
    }
    return { mid:.5*(lo+hi), radius:.5*(hi-lo), hi };
  };
  const mid: Vec = [bounds([1,0,0]).mid,0,bounds([0,0,1]).mid];
  let bearing: Vec = [0,0,0], count = 0;
  for (let i = 0; i < tier.length; i++) {
    if (tier[i] !== 2) continue;
    const ray = sub(body[i].at(-1)!,mid);
    ray[1] = 0;
    bearing = add(bearing,unit(ray));
    count++;
  }
  if (count < 6 || norm(bearing) < .45*count) return;
  const front = unit(bearing), side: Vec = [-front[2],0,front[0]];
  const { radius, mid: lateral } = bounds(side);
  if (radius < 1e-6) return;
  const center = add(mul(side,lateral),mul(front,bounds(front).mid+.10*radius));
  center[1] = bounds([0,1,0]).hi-1.12*radius;
  return (path: Vec[], move: Vec = [0,0,0]) => Math.min(...path.map(point => {
    const p = mul(sub(add(point,move),center),1/radius), z = p[1];
    const jaw = clamp((z+1.35)/.82,0,1);
    const x = (dot(p,front)+.07-.26*jaw)/(.60+.20*jaw);
    const y = dot(p,side)/(.565+.10*jaw);
    return Math.max(.60*(Math.hypot(x,y)-1),z+.37,-z-2.25)*radius;
  }));
}

// The cap may be translated across a tie or a part by relative interpolation.
// Bound its height by the native cloud, retaining the original pin faces.
class Crown {
  readonly island: Int32Array;
  private readonly ceiling = new Map<string,number>();
  private readonly low: number;
  private readonly origin: Vec;

  constructor(surface: Surface, body: Vec[][]) {
    const { centers, graph } = surface;
    this.island = new Int32Array(centers.length).fill(-1);
    for (let i = 0; i < centers.length; i++) {
      if (this.island[i] >= 0) continue;
      const queue = [i];
      this.island[i] = i;
      for (const face of queue) for (const [j] of graph[face]) {
        if (this.island[j] >= 0) continue;
        this.island[j] = i;
        queue.push(j);
      }
    }
    this.origin = mul(centers.reduce(add,[0,0,0]),1/centers.length);
    this.low = centers.reduce((h,p) => Math.max(h,p[1]),-Infinity)-2;
    for (const path of body) for (const p of path) {
      if (p[1] < this.low-1) continue;
      const x = Math.floor(2*(p[0]-this.origin[0])), z = Math.floor(2*(p[2]-this.origin[2]));
      for (let i = x-1; i <= x+1; i++) for (let j = z-1; j <= z+1; j++) {
        const key = i+','+j;
        this.ceiling.set(key,Math.max(this.ceiling.get(key) ?? -Infinity,p[1]+.55));
      }
    }
  }

  unsupported(path: Vec[], move: Vec) {
    return path.some(p => {
      const y = p[1]+move[1];
      if (y < this.low) return false;
      const x = Math.floor(2*(p[0]+move[0]-this.origin[0]));
      const z = Math.floor(2*(p[2]+move[2]-this.origin[2]));
      return y > (this.ceiling.get(x+','+z) ?? -Infinity);
    });
  }
}

function fringeCrossings(body: Vec[][], rows: number[]) {
  const result = new Map<number,Set<number>>();
  if (rows.length < 2) return result;
  const center: Vec = [0,0,0];
  for (const k of [0,2]) {
    let lo = Infinity, hi = -Infinity;
    for (const p of body) { lo = Math.min(lo,p[0][k]); hi = Math.max(hi,p[0][k]); }
    center[k] = .5*(lo+hi);
  }
  let front: Vec = [0,0,0], low = Infinity, high = -Infinity;
  for (const i of rows) {
    const bearing = sub(body[i].at(-1)!,center);
    bearing[1] = 0;
    front = add(front,unit(bearing));
    for (const p of body[i].slice(8)) { low = Math.min(low,p[1]); high = Math.max(high,p[1]); }
  }
  if (norm(front) < .45*rows.length) return result;
  const side = unit([-front[2],0,front[0]]), step = (high-low)/128;
  const depth = unit(front);
  const cuts = new Map<number,{sample:number[]; depths:number[]}>();
  for (const i of rows) {
    const p = body[i].slice(8).reverse();
    if (p.at(-1)![1]-p[0][1] < 2 || p.some((v,k) => k && p[k-1][1]-v[1] > .05)) continue;
    const y = Float64Array.from(p,v => v[1]), x = Float64Array.from(p,v => dot(v,side));
    const z = Float64Array.from(p,v => dot(v,depth));
    const depths = indices(129).map(k => interpolate(z,station(low+k*step,y)));
    const sample = indices(129).map(k => {
      const h = low + k*step;
      return h < y[0] || h > y[y.length-1] ? NaN : interpolate(x,station(h,y));
    });
    const conflicts = new Set<number>();
    for (const [j,other] of cuts) {
      let previous = NaN;
      for (let k = 0; k < sample.length; k++) {
        const diff = sample[k]-other.sample[k];
        if (diff*previous <= 0 && Math.abs(diff-previous) > .48*step &&
            Math.abs(depths[k]-other.depths[k]) < 1.8 &&
            (sample[k]-sample[k-1])*(other.sample[k]-other.sample[k-1]) <= 0) {
          conflicts.add(j); result.get(j)!.add(i); break;
        }
        previous = diff;
      }
    }
    cuts.set(i,{sample,depths}); result.set(i,conflicts);
  }
  return result;
}

function selectGuides(surface: Surface, cap: number, roots: Vec[], body: Vec[][], faces: number[], layers: string[],
                      eligible: boolean[], crossings: Map<number,Set<number>>,
                      cubic: boolean, quality: Float64Array, owner: Int32Array, tier?: Int32Array,
                      support?: Float64Array): number[] {
  const keys = roots.map(p => p.join(','));
  const available = new Set(keys), free = (i: number) => eligible[i] && available.has(keys[i]);
  const area = new Float64Array(roots.length), radius = area.slice(), importance = area.slice().fill(1);
  let totalArea = 0, crown = -Infinity;
  owner.forEach((i, f) => {
    crown = Math.max(crown, surface.centers[f][1]);
    if (i >= 0) {
      area[i] += surface.area[f];
      totalArea += surface.area[f];
      radius[i] = Math.max(radius[i], distance(surface.centers[f], roots[i]));
    }
  });
  const meanArea = totalArea / roots.length, totalVotes = support?.reduce((a,b) => a+b, 0) ?? 0;
  const reach = body.map((path,i) => Math.max(...path.map(p => distance(roots[i], p))));
  const drop = body.map((path,i) => roots[i][1] - Math.min(...path.map(p => p[1])));
  const groups = Array.from(groupRows(indices(roots.length), i => layers[i]), ([name, rows]) => {
    const layerArea = rows.reduce((sum,i) => sum+area[i], 0);
    const complexity = clamp((rows.reduce((sum,i) => sum+reach[i], 0)/rows.length-1.5)/5, 0, 1);
    let mass = rows.length*meanArea;
    if (support) mass = .65*mass + .35*rows.reduce((sum,i) => sum+support[i], 0)*totalArea/totalVotes;
    let w = layerArea + .82*complexity*(mass-layerArea);
    if (name !== 'base_hair') w *= 1 + complexity*(name === 'fringe' ? 1.35 : name === 'bun' ? .85 : .55);
    const maxDrop = rows.reduce((high,i) => Math.max(high,drop[i]), 12);
    for (const i of rows) {
      if (name.startsWith('braid_')) importance[i] += 3*(Math.max(drop[i],0)/maxDrop)**2;
      if ((name === 'base_hair' || name === 'fringe' || name === 'ahoge') && drop[i] < 3 &&
          body[i].some(p => p[1] > crown+2)) importance[i] += 4;
      if (name === 'fringe') {
        importance[i] += clamp((20-reach[i])/8, 0, 1);
        if (tier?.[i] === 2) importance[i] *= 1.6;
        importance[i] /= 1 + .5*(crossings.get(i)?.size ?? 0);
      }
      importance[i] *= 1 + clamp((radius[i]-1.6)*2, 0, 2);
    }
    return { name, rows, seats: 0, weight: Math.max(1e-9,w) };
  });
  const base = groups.find(group => group.name === 'base_hair');
  if (base) base.weight = Math.max(base.weight, .9*groups.reduce((v,g) => v+(g===base ? 0 : g.weight), 0));
  const dist = new Float64Array(surface.graph.length).fill(Infinity);
  const nearest = new Float64Array(roots.length).fill(Infinity);
  const bodyNearest = nearest.slice(), selected: number[] = [];
  while (true) {
    const active = selected.length < cap ? groups.filter(group => group.rows.some(free)) : [];
    if (!active.length) {
      if (!cubic) break;
      // Recheck the curtain in the inferred frame of the surviving roots.
      // A retired root stays unavailable, so refill always terminates.
      const ids = selected.slice().sort(numeric);
      const conflicts = fringeCrossings(ids.map(i => body[i]), indices(ids.length).filter(k => layers[ids[k]] === 'fringe'));
      const bad = [...conflicts.keys()].filter(k => conflicts.get(k)!.size);
      if (!bad.length) break;
      bad.sort((a,b) => conflicts.get(b)!.size - conflicts.get(a)!.size ||
        (support ? support[ids[a]] - support[ids[b]] : 0) || a - b);
      const i = ids[bad[0]];
      selected.splice(selected.indexOf(i),1);
      groups.find(group => group.name === layers[i])!.seats--;
      continue;
    }
    const layer = active.reduce((a, b) => {
      const diff = Math.min(3, a.seats) - Math.min(3, b.seats);
      if (diff) return diff < 0 ? a : b;
      return (a.seats+1)/a.weight <= (b.seats+1)/b.weight ? a : b;
    });
    let candidates = layer.rows.filter(free);
    if (candidates.length > 1 && active.length > 1) {
      const reserved = new Set<string>();
      for (const other of active) {
        if (other === layer || other.seats) continue;
        const ids = new Set(other.rows.filter(free).map(i => keys[i]));
        if (ids.size === 1) reserved.add([...ids][0]);
      }
      const unreserved = candidates.filter(i => !reserved.has(keys[i]));
      if (unreserved.length) candidates = unreserved;
    }
    const blend = layer.name === 'base_hair' ? .30 : .67;
    const metric = (i: number) => cubic && layer.seats
      ? (1-blend)*nearest[i] + blend*Math.min(5,bodyNearest[i]) : nearest[i];
    const cutoff = .55*candidates.reduce((max, i) => Math.max(max, metric(i)), 0);
    let best = -1, chosen = candidates[0];
    for (const i of candidates) {
      const d = metric(i);
      if (d < cutoff/importance[i]) continue;
      let score = (d === Infinity ? 1 : d)*Math.sqrt(quality[i])*importance[i];
      if (support) score *= .83 + .17*Math.sqrt(Math.min(6,support[i]*roots.length/totalVotes));
      if (score > best) { best = score; chosen = i; }
    }
    selected.push(chosen);
    layer.seats++;
    available.delete(keys[chosen]);
    if (cubic) for (let i = 0; i < body.length; i++) {
      if (free(i) && (crossings.get(chosen)?.has(i) || coincident(body[chosen],body[i]))) eligible[i] = false;
    }
    const face = faces[chosen];
    surface.flood([[face, chosen]], dist);
    for (let i = 0; i < roots.length; i++) {
      const chord = distance(roots[i], roots[chosen]);
      const d = faces[i] === face ? chord : .35*dist[faces[i]] + .65*chord;
      nearest[i] = Math.min(nearest[i], d);
    }
    for (const i of layer.rows) {
      let sum = 0, peak = 0;
      for (let q = 0; q < body[i].length; q++) {
        const delta = distance(body[i][q], body[chosen][q]);
        sum += delta;
        peak = Math.max(peak, delta);
      }
      bodyNearest[i] = Math.min(bodyNearest[i], .55 * sum/body[i].length + .45*peak);
    }
  }
  return selected.sort(numeric);
}


function combBank(picked: number[], regions: Int32Array, roots: Vec[], normals: Vec[], flow: Vec[],
                  quality: Float64Array, combs: Map<number, Comb>) {
  for (const ids of groupRows(picked, i => regions[i]).values()) {
    if (ids.length < 3) continue;
    let current = ids.map(i => flow[i]);
    for (let pass = 0; pass < 2; pass++) {
      current = ids.map((i, k) => {
        let mean: Vec = [0,0,0];
        for (let l = 0; l < ids.length; l++) {
          const j = ids[l], delta = sub(roots[i], roots[j]);
          const w = Math.max(0, 1 - dot(delta, delta)/9) ** 2 * quality[j];
          mean = add(mean, mul(current[l], w));
        }
        const flat = sub(mean, mul(normals[i], dot(mean, normals[i])));
        return unit(add(flat, mul(current[k], .3)));
      });
    }
    ids.forEach((i, k) => {
      if (norm(current[k]) > .9) combs.set(i, { normal: normals[i], direction: current[k] });
    });
  }
}

interface ClassicLayout {
  layers: string[];
  payload: string;
  density?: string;
}

// Recover bends from a matching native render strand without moving CV0,
// the two launch controls, or the tip. Match the two splines by arc length.
function restoreDetail(path: Vec[], witness: Vec[]): Vec[] {
  if (path.length < 8 || witness.length < 8) return path;
  const original = samples(path, 128), arc = arcLengths(original), other = arcLengths(samples(witness, 128));
  const length = arc[128];
  if (length < 8 || other[128] <= .8*length || other[128] >= 1.4*length) return path;
  const delta: Vec[] = [];
  for (let i = 0; i <= 128; i++) {
    const u = station(arc[i]/length*other[128], other)/128;
    const d = sub(evaluate(witness, basis(witness.length, u)), original[i]);
    if (norm(d) > 4) return path;
    delta.push(d);
  }
  // Remove length/endpoint drift over the whole stroke, not at its tip.
  const start = delta[0], drift = sub(delta[128],start);
  for (let i = 0; i <= 128; i++) {
    const fade = clamp((arc[i]-3)/3, 0, 1);
    delta[i] = mul(sub(delta[i],add(start,mul(drift,arc[i]/length))), fade*fade*(3-2*fade));
  }
  const stations = Array.from(greville(path.length));
  const target = stations.map(u => {
    const i = Math.min(127, Math.floor(128*u));
    return add(delta[i], mul(sub(delta[i+1], delta[i]), 128*u-i));
  });
  let correction = path.map<Vec>(() => [0,0,0]);
  const design = stations.map(u => basis(path.length, u));
  for (let iter = 0; iter < 3; iter++) {
    correction = correction.map((x,i) => i < 3 || i >= path.length-2 ? x
      : add(x, sub(target[i], evaluate(correction, design[i]))));
  }
  correction = correction.map(v => mul(v,1/Math.max(1,norm(v)/2)));
  const directions = (p: Vec[]) => p.slice(1).map((v,i) => unit(sub(v,p[i])));
  const base = directions(path);
  for (let pass = 0; pass < 16; pass++) {
    const trial = path.map((p,i) => add(p,correction[i]));
    const edges = directions(trial), bad = new Set<number>();
    for (const [i,e] of edges.entries()) {
      if (dot(e,base[i]) < .65) { bad.add(i); bad.add(i+1); }
      if (i && dot(edges[i-1],e) < Math.min(.71,dot(base[i-1],base[i])-1e-6)) {
        bad.add(i-1); bad.add(i); bad.add(i+1);
      }
    }
    if (!bad.size) return trial;
    for (const i of bad) correction[i] = mul(correction[i],.7);
  }
  return path;
}

function lockSupport(data: CurveData, groom: GroomBuffers, scale: number, detail: boolean,
                     restored: Map<number, Vec[]>, eligible: boolean[]) {
  const n = data.counts.length, groups = groom.renderLockId;
  if (!groups || groups.length <= n) return;
  const owners = new Map(Array.from(data.groups, (key,i) => [key,i]));
  if (owners.size !== n) return;
  const support = new Float64Array(n);
  for (const key of groups) {
    const i = owners.get(key);
    if (i === undefined) return;
    support[i]++;
  }
  if (support.includes(0)) return;
  const off = groom.renderOffsets, xyz = groom.renderPositions;
  if (detail && groom.guideScalpGatherEnd && off?.length === groups.length+1 && xyz?.length === off[groups.length]*3) {
    const at = (j: number): Vec => [Math.fround(xyz[3*j]*scale), Math.fround(xyz[3*j+2]*scale),
      Math.fround(-xyz[3*j+1]*scale)];
    const error = new Float64Array(n).fill(3), best = new Int32Array(n).fill(-1);
    const crest = new Float64Array(n).fill(-Infinity);
    for (let j = 0; j < groups.length; j++) {
      const i = owners.get(groups[j])!;
      for (let k = off[j]; k < off[j+1]; k++) crest[i] = Math.max(crest[i],Math.fround(xyz[3*k+2]*scale));
      if (off[j+1]-off[j] < 8) continue;
      const e = distance(at(off[j]), point(data.xyz,data.offsets[i])) +
        distance(at(off[j+1]-1), point(data.xyz,data.offsets[i+1]-1));
      if (e < error[i]) { error[i] = e; best[i] = j; }
    }
    best.forEach((j,i) => {
      eligible[i] = curvePoints(data,i).every(p => p[1] <= crest[i]+1.25);
      if (j < 0) return;
      const witness = indices(off[j+1]-off[j]).map(k => at(off[j]+k));
      if (witness.every(p => p.every(Number.isFinite))) restored.set(i,restoreDetail(curvePoints(data,i),witness));
    });
  }
  return support;
}

function classicBanks(surface: Surface, rows: number[], faces: number[], roots: Vec[], flow: Vec[], launch: Vec[],
                      layers: string[], body: Vec[][], columns: GuideSemantics, supported: boolean) {
  const names = layers.slice(), regions = new Int32Array(layers.length).fill(1);
  const cells = new Map<string, number[][]>();
  const footprints = new Map<string, number[][]>();
  for (const i of rows) {
    // Reuse overlapping fringe descriptions where pins are far enough apart.
    let budget = 1;
    if (names[i] === 'fringe' && supported) {
      budget = columns.guideForegroundTier?.[i] === 2 ? 3 : 2;
      if (budget === 2) names[i] = 'fringe_under';
    }
    const drop = roots[i][1]-Math.min(...body[i].map(p => p[1]));
    const plait = supported && names[i].startsWith('braid_') && drop > 14;
    if (plait) {
      budget = 3;
      if (drop > 24) names[i] += '_hanging';
    }
    const key = names[i] + ':' + faces[i];
    const lanes = cells.get(key) ?? [], centers = footprints.get(names[i]) ?? [];
    let best = -1, index = 0;
    for (let rank = 0; rank < Math.max(budget,lanes.length+1); rank++) {
      if (!((lanes[rank] ?? []).every(j =>
        patchGap(body[i],body[j],sub(roots[i],roots[j]),names[i]) <= 3.6 && (
          (dot(flow[i],flow[j]) >= (distance(roots[i],roots[j]) <= 1.6 ? .50 : .36) &&
            (distance(roots[i],roots[j]) > 1.6 || dot(launch[i],launch[j]) >= .36)) ||
          Math.max(distance(roots[i],body[i].at(-1)!),distance(roots[j],body[j].at(-1)!)) <= 1.5)))) continue;
      let space = 3;
      if (plait) {
        const near = (centers[rank] ?? []).filter(j => distance(roots[i],roots[j]) < 2);
        if (near.length) {
          const gap = Math.min(...near.map(j => patchGap(body[i],body[j],sub(roots[i],roots[j]),names[i])));
          space = 4-Math.min(3,gap/3)-(near.length >= 3 ? .75 : 0);
        }
      } else if (budget > 1) for (const j of centers[rank] ?? []) {
        const d = distance(roots[i],roots[j]);
        if (d < 3) {
          const gap = patchGap(body[i],body[j],sub(roots[i],roots[j]),names[i]);
          if (gap < 2.8 && dot(flow[i],flow[j]) > .55) { space = 6-gap; break; }
          space = Math.min(space,d);
        }
      }
      if (space > best) { best = space; index = rank; }
      if ((!plait && space > 3) || rank >= budget-1) break;
    }
    (lanes[index] ??= []).push(i);
    (centers[index] ??= []).push(i);
    cells.set(key, lanes);
    footprints.set(names[i], centers);
    if (index) names[i] += '_part_' + String(index+1).padStart(2,'0');
  }
  const fields = new Map<string, Int32Array>();
  for (const [name, picked] of groupRows(rows, i => names[i])) {
    fields.set(name, flowPatches(surface,picked,faces,roots,flow,launch,columns.guideSourceComponent,body,regions,name));
  }
  return { names, regions, fields };
}

function transferVotes(support: Float64Array, rows: number[], layers: string[], roots: Vec[], body: Vec[][]) {
  const votes = support.slice(), present = new Set(rows);
  const byLayer = groupRows(rows, i => layers[i]);
  for (let i = 0; i < layers.length; i++) {
    if (present.has(i)) continue;
    const picked = byLayer.get(layers[i]);
    if (!picked) continue;
    let best = Infinity, dest = picked[0];
    for (const j of picked) {
      const cost = body[i].reduce((sum,p,k) => sum+distance(p,body[j][k]), 0)/body[i].length +
        .35 * distance(roots[i],roots[j]);
      if (cost < best) { best = cost; dest = j; }
    }
    votes[dest] += votes[i];
  }
  return votes;
}

function prepareClassic(data: CurveData, columns: GroomBuffers, cap: number, cvLimit: number, scale: number,
                        surface?: Surface) {
  const all = indices(data.counts.length);
  const roots = all.map(i => point(data.xyz, data.offsets[i]));
  const layers = structuralLayers(data, columns, roots);
  const quality = new Float64Array(all.length).fill(1);
  const faces: number[] = [], normals: Vec[] = [], flow: Vec[] = [], launch: Vec[] = [], body: Vec[][] = [];
  const combs = new Map<number, Comb>();
  const fits = new Map<number, ReturnType<typeof fitCubic>>();
  const thinning = cap > 0 && (cap < all.length || (!!surface && data.degree === 3 && all.length > 1));
  const restored = new Map<number, Vec[]>();
  const eligible = all.map(() => true);
  const support = surface && lockSupport(data, columns, scale, thinning && !!cvLimit && data.degree === 3, restored,eligible);
  const path = (i: number) => restored.get(i) ?? curvePoints(data,i);
  if (surface) {
    roots.forEach((root,i) => {
      const hit = surface.closest(root, columns.guideRootTriangle?.[i]);
      faces.push(hit.face);
      normals.push(hit.normal);
      const track = trajectory(data, path(i), hit.normal);
      flow.push(track.flow);
      launch.push(track.launch);
      body.push(track.body);
    });
    if (support) {
      const peaks = body.map(path => Math.max(...path.map(p => p[1])));
      const roof = Math.max(surface.centers.reduce((m,p) => Math.max(m,p[1]),-Infinity)+2.8,
        peaks.slice().sort(numeric)[Math.floor(.98*(peaks.length-1))]+1.4);
      for (const i of all) {
        if (layers[i] === 'base_hair' && (columns.guideUpdoRegion?.[i] ?? -1) < 0 &&
            peaks[i] > roof && body[i].every(p => p[1] > roots[i][1]-3)) layers[i] = 'ahoge';
      }
    }
  }
  const room = support && surface && data.degree === 3
    ? jawClearance(surface.centers,body,columns.guideForegroundTier) : undefined;
  const clearance = room && body.map(path => room(path));
  if (clearance && all.some(i => eligible[i] && clearance[i] >= .55)) {
    for (const i of all) eligible[i] &&= clearance[i] >= .55;
  }
  const members = groupRows(all, i => layers[i]);
  if (surface) for (const ids of members.values()) launchQuality(surface, ids, faces, roots, flow, quality);
  const crossings = surface && thinning && data.degree === 3 ? fringeCrossings(body,members.get('fringe') ?? [])
    : new Map<number,Set<number>>();
  const owner = surface?.flood(faces.map((face, i) => [face, i]));
  const rows = thinning
    ? surface ? selectGuides(surface,cap,roots,body,faces,layers,eligible.slice(),crossings,data.degree === 3,quality,owner!,
                             columns.guideForegroundTier,support)
      : guideRows(data,cap) : all;
  const banks = () => classicBanks(surface!, rows, faces, roots, flow, launch, layers, body, columns, !!support);
  let bank = surface && banks();
  if (surface && bank && cvLimit && data.degree === 3) {
    if (rows.some(i => data.counts[i] > cvLimit)) {
      for (const picked of groupRows(rows, i => bank!.names[i]).values()) {
        if (picked.length >= 6) combBank(picked,bank.regions,roots,normals,flow,quality,combs);
      }
    }
    if (thinning) {
      const taken = new Set(rows.map(i => roots[i].join(',')));
      const valid = (q: Vec[]) => {
        const a = sub(q[1],q[0]), b = sub(q[2],q[1]);
        return dot(a,b) >= .71 * norm(a) * norm(b) && !surface.crosses(q);
      };
      const fit = (i: number) => {
        if (!fits.has(i)) {
          const source = path(i);
          const fitted = source.length > cvLimit
            ? fitCubic(source,cvLimit,columns.guideScalpGatherEnd?.[i] ?? 0,undefined,combs.get(i))
            : { q:source.slice(), stations:new Float64Array(0) };
          if (!fitted) {
            fits.set(i,undefined);
            return;
          }
          let {q} = fitted;
          const {stations} = fitted;
          let clear = valid(q);
          if (!clear) {
            const initial = q.slice();
            clearLaunch(q,surface,true);
            clear = valid(q);
            if (!clear) {
              // Reuse the original socket exit before considering a swap.
              q = initial;
              for (let k = 2; k < Math.min(5,q.length-1); k++) {
                for (let j = 1; j <= k; j++) {
                  q[j] = source[j];
                  if (stations.length) stations[j] = Math.min(j,stations[k+1]);
                }
                clear = valid(q);
                if (clear) break;
              }
            }
          }
          fits.set(i, { q, clear, stations });
        }
        return fits.get(i);
      };
      let changed = false;
      rows.forEach((i,k) => {
        const fitted = fit(i);
        if (!fitted || fitted.clear) return;
        const gap = (j: number) => lockGap(body[j],body[i],sub(roots[j],roots[i]));
        const cost = (j: number) => gap(j) + distance(roots[i],roots[j]);
        const choices = members.get(layers[i])!.filter(j => gap(j) <= 3.2 && dot(flow[j],flow[i]) >= .36)
          .sort((a,b) => cost(a)-cost(b));
        for (const j of choices) {
          const key = roots[j].join(',');
          if (!eligible[j] || taken.has(key)) continue;
          if (rows.some(r => r !== i && (crossings.get(j)?.has(r) || coincident(body[j],body[r])))) continue;
          const comb = combs.get(i);
          if (comb) {
            const n = normals[j], flat = sub(comb.direction, mul(n,dot(comb.direction,n)));
            combs.set(j, { normal:n, direction:unit(flat) });
          }
          if (fit(j)?.clear) {
            taken.add(key);
            rows[k] = j;
            changed = true;
            break;
          }
        }
      });
      const edited = new Set<number>();
      for (const i of rows) {
        const fitted = fits.get(i);
        if (!fitted) continue;
        const track = trajectory(data,fitted.q,normals[i]);
        if (track.body.every((p,j) => p.every((v,k) => Math.abs(v-body[i][j][k]) <= 1e-6))) continue;
        body[i] = track.body;
        flow[i] = track.flow;
        launch[i] = track.launch;
        edited.add(i);
      }
      if (edited.size) {
        const conflicts = fringeCrossings(body,rows.filter(i => layers[i] === 'fringe'));
        const kept = rows.filter(i => !edited.has(i));
        for (const i of rows) {
          if (edited.has(i) && !kept.some(j => conflicts.get(i)?.has(j) || coincident(body[i],body[j]))) kept.push(i);
        }
        rows.splice(0,rows.length,...kept);
        changed = true;
      }
      if (changed) {
        rows.sort(numeric);
        bank = banks();
      }
    }
  }
  const names = rows.map(i => bank?.names[i] ?? layers[i]);
  const groups = groupRows(indices(rows.length), i => names[i]);
  let topology = 'None';
  const votes = support && transferVotes(support,rows,layers,roots,body);
  if (votes) {
    const wisps = rows.filter(i => layers[i] === 'ahoge');
    const mass = wisps.reduce((sum,i) => sum+votes[i],0);
    if (mass > 0) {
      const fraction = Math.min(1,.0014*rows.reduce((sum,i) => sum+votes[i],0)/mass);
      for (const i of wisps) votes[i] *= fraction;
    }
  }
  const total = votes ? rows.reduce((sum,i) => sum+votes[i],0) : 0;
  const meanSupport = support ? support.reduce((a,b) => a+b,0)/support.length : 0;
  const area = surface?.area.reduce((a,b) => a+b,0) ?? 0;
  const patches: { name: string; mass: Float64Array; sizes: Float64Array; activeArea: number }[] = [];
  const masks = new Map<string, Int32Array>();
  if (surface && bank) {
    const covered = new Uint8Array(surface.area.length);
    const crown = clearance && new Crown(surface,body);
    for (const [name, positions] of groups) {
      const picked = positions.map(j => rows[j]);
      const field = bank.fields.get(name)!;
      const occupied = surface.pinEdges(field, picked, faces, roots);
      const mask = new Int32Array(field.length);
      for (let f = 0; f < field.length; f++) {
        const o = owner![f];
        let i = field[f];
        let active = groups.size === 1 || layers[o] === name;
        if (groups.size > 1 && support) {
          if (name === 'fringe' || name === 'fringe_under') {
            active = layers[o] === 'fringe' && (columns.guideForegroundTier?.[o] === 2) === (name === 'fringe');
          }
          if (i >= 0) {
            let radius = clamp(.55+.75*Math.sqrt(support[i]/meanSupport), .65, 2);
            if (name.startsWith('fringe')) radius = Math.min(3,1.8*radius);
            else if (name === 'base_hair') radius = 2.2;
            else if (name.startsWith('ahoge')) {
              active = false;
              radius = .36;
            } else if (/^(bun|tail_|braid_)/.test(name)) {
              active = false;
              if (name.startsWith('braid_')) {
                const drop = roots[i][1]-Math.min(...body[i].map(p => p[1]));
                radius = drop > 24 ? 2.25 : drop > 14 ? 2.15 : Math.min(radius,1.1);
              } else radius = Math.min(radius,name.startsWith('bun') ? .72 : 1.15);
            }
            const reach = distance(surface.centers[f],roots[i]);
            if (reach <= radius) active = true;
            if (name.startsWith('tail_') && surface.centers[f][1]-roots[i][1] > .35) active = false;
            if (room && clearance && (name.startsWith('fringe') || name.startsWith('braid_')) && reach > .45) {
              const margin = name.startsWith('fringe') ? 1.2 : .6;
              active = active && reach <= radius && room(body[i],sub(surface.centers[f],roots[i])) >= margin;
            }
            const base = name === 'base_hair';
            if (crown && clearance && (active || base) && !occupied.has(f) && reach > .45) {
              const center = surface.centers[f], shift = sub(center,roots[i]);
              if (crown.unsupported(body[i],shift) || (base &&
                  (reach > Math.max(.8,.7*clearance[i]) || shift[1] > 1.25))) {
                const alternate = base && picked.slice().sort((a,b) =>
                  distance(center,roots[a])-distance(center,roots[b])).slice(0,8).find(j => {
                    const move = sub(center,roots[j]);
                    return bank!.regions[j] !== bank!.regions[i] && move[1] <= 1.25 &&
                      crown.island[faces[j]] === crown.island[f] && norm(move) <= Math.min(5,.7*clearance[j]) &&
                      !crown.unsupported(body[j],move);
                  });
                if (typeof alternate === 'number') i = field[f] = alternate;
                else active = false;
              }
            }
          }
        }
        if (i >= 0 && (active || occupied.has(f))) {
          mask[f] = bank.regions[i];
          covered[f] = 1;
        }
      }
      masks.set(name,mask);
    }
    const base = masks.get('base_hair'), owners = bank.fields.get('base_hair');
    if (base && owners && support) {
      // Do not fill a collar hole by lifting a distant tail arch. Account
      // for the three nearest drivers in each candidate's actual region.
      const {names,regions} = bank;
      const tails = rows.filter(i => names[i].startsWith('tail_'));
      const candidates = rows.filter(i => names[i] === 'base_hair' || names[i].startsWith('tail_'));
      if (tails.length && crown) for (let f = 0; f < base.length; f++) {
        if (covered[f] || owners[f] < 0) continue;
        const p = surface.centers[f];
        if (!tails.some(i => distance(p,roots[i]) <= 3)) continue;
        const ids = candidates.filter(i => crown.island[faces[i]] === crown.island[f]);
        ids.sort((a,b) => distance(p,roots[a]) - distance(p,roots[b]));
        let best = Infinity, chosen = -1;
        for (const i of ids.slice(0,16)) {
          const shift = sub(p,roots[i]);
          let total = 0, lift = 0;
          for (const j of ids.filter(j => names[i] === names[j] && regions[i] === regions[j]).slice(0,3)) {
            const weight = 1/Math.max(.01,distance(p,roots[j])**2);
            total += weight;
            lift += weight*(p[1]-roots[j][1]);
          }
          const cost = norm(shift) + 3*Math.max(0,shift[1]-.3) + (crown.unsupported(body[i],shift) ? 4 : 0)
            + 3*Math.max(0,lift/total-.3);
          if (cost < best) { best = cost; chosen = i; }
        }
        if (chosen >= 0) {
          masks.get(names[chosen])![f] = regions[chosen];
          covered[f] = 1;
        }
      }
      for (let f = 0; f < base.length; f++)
        if (!covered[f] && owners[f] >= 0) base[f] = bank.regions[owners[f]];
    }
  }
  const payload = [...groups.keys()].sort().map(name => {
    const positions = groups.get(name)!, picked = positions.map(j => rows[j]);
    const labels = picked.map(i => bank?.regions[i] ?? 1);
    const runs: [number,number][] = [];
    if (surface && bank) {
      const sizes = new Float64Array(picked.length+1), mask = masks.get(name)!;
      for (let f = 0; f < mask.length; f++) {
        const label = mask[f];
        sizes[label] += surface.area[f];
        const last = runs.at(-1);
        if (last?.[1] === label) last[0]++;
        else runs.push([1,label]);
      }
      if (runs.length === 1 && runs[0][1] !== 0 && !(support && groups.size > 1)) runs.length = 0;
      if (runs.length) {
        topology = '(' + surface.topology.join(', ') + ')';
        if (votes) {
          const mass = new Float64Array(labels.reduce((a,b) => Math.max(a,b),0)+1);
          for (const i of picked) mass[bank.regions[i]] += votes[i];
          patches.push({name, mass, sizes, activeArea: sizes.subarray(1).reduce((a,b) => a+b,0)});
        }
      }
    }
    return "('" + name + "', [" + positions.map(j => j+1).join(', ') + '], [' + labels.join(', ') +
      '], [' + runs.map(run => '(' + run.join(', ') + ')').join(', ') + '])';
  });
  const ordinary = patches.reduce((a,p) => a+(p.name.startsWith('ahoge') ? 0 : p.activeArea),0);
  const floor = .10 * area / Math.max(ordinary,1e-9);
  const density = patches.map(({name, mass, sizes, activeArea}) => {
    const base = name.startsWith('ahoge') ? 0 : floor;
    const rate = (count: number,size: number) =>
      roundEven(10000*(base+(ordinary ? .90 : 1)*(area/total)*count/Math.max(size,1e-9)));
    const avg = rate(mass.reduce((a,b) => a+b,0),activeArea);
    const values = Array.from(mass,(v,i) => i ? rate(v,sizes[i]) : 0);
    return "'" + name + "': (" + avg + ", [" + values.join(', ') + '])';
  });
  const layout: ClassicLayout = { layers:names, payload:groups.size === 1 && topology === 'None'
    ? 'None' : '(' + topology + ', [' + payload.join(', ') + '])',
    density: density.length ? '{' + density.join(', ') + '}' : 'None' };
  return { rows, layout, combs, fits };
}


function limitCurves(data: CurveData, cap: number, cvLimit: number, columns?: GroomBuffers, surface?: Surface, scale = 1): CurveData {
  const { offsets, counts } = data;
  const n = counts.length;
  const reduceCount = cap > 0 && cap < n;
  const classic = columns && prepareClassic(data, columns, cap, cvLimit, scale, surface);
  const layout = classic?.layout;
  if (!reduceCount && !classic?.fits.size && (!classic || classic.rows.length === n) &&
      (!cvLimit || counts.every(count => count <= cvLimit))) return { ...data, layout };
  const count = reduceCount ? cap : n;
  const rows = classic?.rows ?? Array.from(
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
      const fitted = classic?.fits.get(row);
      if (fitted) for (const [k, cv] of fitted.q.entries()) xyz.set(cv, 3*(out+k));
      continue;
    }

    const path = curvePoints(data, row);
    const fit = classic?.fits.has(row) ? classic.fits.get(row) : data.degree === 3
      ? fitCubic(path, count, columns?.guideScalpGatherEnd?.[row] ?? 0, surface, classic?.combs.get(row)) : undefined;
    if (fit) fit.q.forEach((p, j) => xyz.set(p, (out+j)*3));
    const attributes = fit ? buffers.slice(1) : buffers;
    const arc = fit ? undefined : arcLengths(path);
    let hi = 1;
    for (let j = 1; j < count - 1; j++) {
      let weight: number;
      if (arc) {
        const target = arc[arc.length-1] * (j / (count - 1));
        while (arc[hi] <= target) hi++;
        weight = (target - arc[hi - 1]) / (arc[hi] - arc[hi - 1]);
      } else {
        const station = fit!.stations[j];
        hi = Math.min(Math.floor(station) + 1, path.length - 1);
        weight = station - (hi - 1);
      }
      for (const { src, dest, extent } of attributes) {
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
    groups: Int32Array.from(rows, row => data.groups[row]), degree: data.degree, layout };
}

function hasLength(xyz: Float32Array, first: number, stop: number): boolean {
  const start = 3 * first;
  for (let at = start + 3; at < 3 * stop; at += 3) {
    if (xyz[at] !== xyz[start] || xyz[at + 1] !== xyz[start + 1] || xyz[at + 2] !== xyz[start + 2]) return true;
  }
  return false;
}

function prepareCurves(groom: GroomBuffers, profile: XGenProfile, scaleCm: number, options: XGenExportOptions,
                       scalp?: ScalpGeometry): CurveData {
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
  const data: CurveData = { offsets, counts, xyz, width, rgb, rootUv, ids, groups, degree };
  if (!classic) return limitCurves(data, cap, 0);
  const keys: (keyof GuideSemantics)[] = [
    'guideRootTriangle', 'guideSourceComponent', 'guideForegroundTier',
    'guideUpdoRegion', 'guideBraidBundle', 'guideScalpGatherEnd',
  ];
  for (const key of keys) {
    const values = groom[key];
    if (values !== undefined && (!(values instanceof Int32Array) || values.length !== n)) {
      throw new Error(key + ' requires one integer per guide');
    }
  }
  if (!scalp && groom.scalpTriangleCount > 0) scalp = scalpGeometry(groom, scaleCm);
  return limitCurves(data, cap, cvCount, groom, scalp && new Surface(scalp), scaleCm);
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
  const children: AbcObject[] = [];
  if (profile === 'XGEN_GUIDES') {
    const groups = groupRows(indices(data.counts.length), i => data.layout?.layers[i] ?? 'Guides');
    const guides = Array.from(data.counts, (_, row) => {
      const name = `guide_${String(row + 1).padStart(4, '0')}`;
      return transform(w, name, identity, [curveObject(w, `${name}Shape`, data, row)]);
    });
    for (const layer of [...groups.keys()].sort()) {
      children.push(transform(w, groups.size > 1 ? layer : 'Guides', identity, groups.get(layer)!.map(i => guides[i])));
    }
  } else {
    children.push(curveObject(w, 'InteractiveGroom', data));
  }
  return finishArchive(w, rootName, identity, children);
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
  return writeScalpArchive(groom, rootName, scalpGeometry(groom, scaleCm));
}

function scalpGeometry(groom: GroomBuffers, scaleCm: number): ScalpGeometry {
  validateScale(scaleCm);
  const vCount = groom.scalpVertexCount;
  const tCount = groom.scalpTriangleCount;
  if (vCount < 3 || tCount < 1 || groom.scalpPositions.length !== 3 * vCount ||
      groom.scalpIndices.length !== 3 * tCount || !groom.scalpIndices.every(i => i >= 0 && i < vCount)) {
    throw new Error('The binding scalp needs valid triangles');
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

  return { verts, indices: groom.scalpIndices, vNorms };
}

function writeScalpArchive(groom: GroomBuffers, rootName: string, { verts, vNorms }: ScalpGeometry): Uint8Array {
  const tCount = groom.scalpTriangleCount;
  if (groom.scalpUv?.length !== 2 * groom.scalpVertexCount || !groom.scalpUv.every(Number.isFinite)) {
    throw new Error('The binding scalp needs one UV per vertex');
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

// Preserve XGen's literal description variable inside the shared raw Python template.
const DESC = '${DESC}';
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


def _binding_topology(scalp, expected):
    import maya.api.OpenMaya as om
    import struct
    import zlib

    selection = om.MSelectionList()
    selection.add(scalp)
    counts, vertices = om.MFnMesh(selection.getDagPath(0)).getVertices()
    offset = checksum = 0
    for size in counts:
        face = sorted(vertices[offset:offset+size])
        checksum = zlib.crc32(struct.pack("<i" + "i"*size, size, *face), checksum)
        offset += size
    if (len(counts), checksum & 0xffffffff) != expected:
        raise RuntimeError("AnyHair: scalp topology or face order changed. Import the original binding mesh "
                           "before applying face selections and Ptex regions.")
    return list(counts)


def _region_ptex(counts, labels, mask=None):
    # Ptex v1, one constant RGB8 texel per Catmull-Clark face. A non-quad
    # has one subface per corner. Clamp each edge to avoid color bleeding.
    import struct
    import zlib

    info, colors = [], []
    for corners, region in zip(counts, labels):
        repeats = 1 if corners == 4 else corners
        flags = 5 if corners == 4 else 13  # constant, constant neighborhood, optional subface
        info.append(struct.pack("<4B4i", 0, 0, 0, flags, -1, -1, -1, -1) * repeats)
        if mask is None:
            rgb = region * 0x9e3779
            pixel = struct.pack("<3B", rgb & 255, (rgb >> 8) & 255, (rgb >> 16) & 255)
        else:
            pixel = struct.pack("<f", mask[region])
        colors.append(pixel * repeats)
    pixels = b"".join(colors)
    n = len(pixels) // (3 if mask is None else 4)
    faces = zlib.compress(b"".join(info))
    data = zlib.compress(pixels)
    level = zlib.compress(b"\0" * (4 * n))
    dtype, channels = (0, 3) if mask is None else (3, 1)
    header = struct.pack("<4sIIIiHH6IQII", b"Ptex", 1, 1, dtype, -1, channels, 1, n, 40,
                         len(faces), len(data), 16, 4, len(level), 0, 0)
    return (header + b"\0"*40 + faces + data + struct.pack("<QII", len(level), len(level), n)
            + level + b"\0"*8)


def _write_ptex(xg, description, scalp_transform, relative, data):
    directory = xg.expandFilepath(relative, description)
    if not directory or not os.path.isabs(directory) or "$" in directory:
        raise ValueError("Cannot resolve the XGen description data path")
    if not os.path.isdir(directory):
        os.makedirs(directory)
    patch = scalp_transform.rsplit("|", 1)[-1].rsplit(":", 1)[-1]
    with open(os.path.join(directory, patch + ".ptx"), "wb") as stream:
        stream.write(data)


def _region_map(xg, palette, description, scalp_transform, counts, labels):
    if len(set(labels) - {0}) < 2:
        return
    try:
        relative = "${DESC}/paintmaps/anyhairRegions"
        _write_ptex(xg, description, scalp_transform, relative, _region_ptex(counts, labels))
        if not xg.setAttr("regionMap", relative, palette, description, "SplinePrimitive"):
            raise RuntimeError("XGen refused regionMap")
        if not xg.setAttr("regionMask", "1.0", palette, description, "SplinePrimitive"):
            raise RuntimeError("XGen refused regionMask")
    except (ImportError, AttributeError, IOError, OSError, TypeError, RuntimeError, ValueError) as exc:
        cmds.warning("AnyHair: Ptex region isolation unavailable for {}. Check the description data path "
                     "and set Region Map and Region Mask manually. {}".format(description, exc))


def _classic_density(xg, palette, description, scalp, counts, labels, density, rates):
    if not rates:
        return density
    average, values = rates
    if labels and len(values) > 2:
        # The Random generator samples the mask as a multiplier in [0,1].
        peak = float(max(values))
        try:
            relative = "${DESC}/paintmaps/anyhairDensity"
            mask = [v / peak for v in values]
            _write_ptex(xg, description, scalp, relative, _region_ptex(counts, labels, mask))
            if not xg.setAttr("mask", "map('" + relative + "')", palette, description, "RandomGenerator"):
                raise RuntimeError("XGen refused the density mask")
            return density * (peak / 10000.0)
        except (AttributeError, IOError, OSError, TypeError, RuntimeError, ValueError) as exc:
            cmds.warning("AnyHair: using average lock density for {}. {}".format(description, exc))
    return density * (average / 10000.0)


def _classic(scalp, shapes, name, arnold):
    import xgenm as xg

    shapes = sorted(shapes)
    sources = [_parent(shape) for shape in shapes]
    if len(sources) != EXPECTED_CURVES or len(set(sources)) != len(sources):
        raise RuntimeError("Expected {} independent guide transforms. Re-export the Classic XGen bundle."
                           .format(EXPECTED_CURVES))
    topology, layers = CLASSIC_LAYOUT or (None, [(None, [], [], [])])
    counts = _binding_topology(scalp, topology) if topology else []
    multiple = len(layers) > 1
    indexed = {}
    if multiple:
        for shape, source in zip(shapes, sources):
            leaf = source.rsplit("|", 1)[-1].rsplit(":", 1)[-1]
            indexed[leaf] = (shape, source)
        if len(indexed) != len(sources):
            raise RuntimeError("Duplicate Classic guide names in Alembic.")
    area = _scalp_preflight(scalp)
    # Refuse implausible densities before creating a collection or binding patches.
    population = 32000.0 if CLASSIC_DENSITY else 8000.0
    peak = max([1.] + [max(v) / 10000.0 for _, v in (CLASSIC_DENSITY or {}).values()])
    if area < population * peak / 1000000.0:
        raise RuntimeError("Binding area is too small for Classic XGen (over 1,000,000 hairs/cm^2). "
                           "Check the export scale mode before binding.")
    density = population / area
    scalp_transform = _parent(scalp)
    namespace = scalp_transform.rsplit("|", 1)[-1].rpartition(":")[0]
    prefix = namespace + ":" if namespace else ""
    previous_descriptions = set(xg.descriptions() or [])
    used_names = set(xg.palettes() or []) | previous_descriptions
    index = 1
    while True:
        stem = name if index == 1 else name + "_" + str(index)
        palette = prefix + stem + "_Collection"
        requests = [prefix + stem + ("_" + layer[0] if multiple else "_Description") for layer in layers]
        if not any(node in used_names or cmds.objExists(node) for node in [palette] + requests):
            break
        index += 1
    descriptions = []
    for requested, (layer, rows, regions, runs) in zip(requests, layers):
        pairs = list(zip(shapes, sources))
        if multiple:
            pairs = []
            for row in rows:
                key = "guide_{:04d}".format(row)
                pair = indexed.pop(key, None)
                if pair is None or pair[1].split("|")[-2].rsplit(":", 1)[-1] != layer:
                    raise RuntimeError("Classic layer mismatch for {} in {}".format(key, layer))
                pairs.append(pair)
        # Guide Check rejects duplicate roots within a description. Separate
        # structures may legitimately share a root on the same binding mesh.
        roots = set()
        curves = []
        for shape, source in pairs:
            root = tuple(cmds.pointPosition(shape + ".cv[0]", world=True))
            if root not in roots:
                roots.add(root)
                curves.append(source)
        if len(curves) != len(pairs):
            cmds.warning("AnyHair: {} source curves share an existing guide root and will be kept as NURBS only."
                         .format(len(pairs) - len(curves)))
        faces = scalp_transform + ".f[*]"
        labels = []
        if runs:
            faces = []
            for size, label in runs:
                start = len(labels)
                if label:
                    faces.append("{}.f[{}:{}]".format(scalp_transform, start, start + size - 1))
                labels.extend([label] * size)
            if not faces or len(labels) != len(counts) or set(labels) - {0} != set(regions):
                raise RuntimeError("Invalid Classic region assignment for " + requested)
        description = _bind_classic(xg, scalp_transform, palette, requested, previous_descriptions,
                                    faces, curves, density, arnold, counts, labels,
                                    (CLASSIC_DENSITY or {}).get(layer))
        previous_descriptions.add(description)
        descriptions.append(description)
    cmds.hide(sources)
    for description in descriptions:
        _classic_preview(description)
    return descriptions if multiple else descriptions[0]


def _bind_classic(xg, scalp_transform, palette, requested, previous_descriptions,
                  faces, curves, density, arnold, counts, labels, rates=None):
    description = requested
    try:
        cmds.select(faces, replace=True)
        # Maya's create-and-bind wrapper takes the same short tokens as the
        # Create XGen Description UI. setActive takes a full renderer subtype.
        xg.createBindDescription(palette, requested, "Spline", "Random", "Renderman", "Guides", False)
        created = set(xg.descriptions() or []) - previous_descriptions
        if len(created) != 1:
            raise RuntimeError("XGen did not create one new Classic description on " + scalp_transform)
        description, = created
        bound_palette = xg.palette(description)
        if CLASSIC_LAYOUT and bound_palette != palette:
            raise RuntimeError("XGen did not reuse the requested collection " + palette)
        palette = bound_palette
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
        density = _classic_density(xg, palette, description, scalp_transform, counts, labels, density, rates)
        if not xg.setAttr("density", str(density), palette, description, "RandomGenerator"):
            raise RuntimeError("XGen could not set the initial density.")
        if not xg.setAttr("width", "0.015", palette, description, "SplinePrimitive"):
            raise RuntimeError("XGen could not set the initial width.")
        # Keep enough primitive samples for curled guides. Do not create an
        # uninitialized ClumpingFXModule: it requires project-specific maps.
        try:
            if xg.attrExists("fxCVCount", palette, description, "SplinePrimitive"):
                xg.setAttr("fxCVCount", "32", palette, description, "SplinePrimitive")
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            cmds.warning("AnyHair: check Modifier CV Count on {}. {}".format(description, exc))
        cmds.select(curves, replace=True)
        # xgmCurveToGuide uses the selected transforms and a description name.
        cmds.xgmCurveToGuide(description=description, deleteCurve=False)
        count = len(xg.descriptionGuides(description) or [])
        if count != len(curves):
            raise RuntimeError("XGen created {} guides from {} selected transforms.".format(count, len(curves)))
        _region_map(xg, palette, description, scalp_transform, counts, labels)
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
  layout?: ClassicLayout,
): string {
  // Match Python's u + ascii(value), including its choice of quote.
  const pyStr = (s: string | null) => {
    if (s === null) return 'None';
    const quote = s.includes("'") && !s.includes('"') ? '"' : "'";
    let literal = 'u' + quote;
    for (const c of s) {
      const v = c.codePointAt(0)!;
      if (c === quote || c === '\\') literal += '\\' + c;
      else if (c === '\n' || c === '\r' || c === '\t') literal += JSON.stringify(c).slice(1, -1);
      else if (v >= 32 && v <= 126) literal += c;
      else if (v <= 255) literal += '\\x' + v.toString(16).padStart(2, '0');
      else if (v <= 65535) literal += '\\u' + v.toString(16).padStart(4, '0');
      else literal += '\\U' + v.toString(16).padStart(8, '0');
    }
    return literal + quote;
  };
  return (
    `"""${MAYA_LOADER_DOC}"""\n\n` +
    `PROFILE = ${pyStr(profile)}\n` +
    `CURVE_FILE = ${pyStr(curveFilename)}\n` +
    `SCALP_FILE = ${pyStr(scalpFilename)}\n` +
    `SCALP_FORMAT = u'abc'\n` +
    `GROUP_NAME = ${pyStr(groupName)}\n` +
    `EXPORT_DIR_HINT = None\nBINDING_WARNING = None\nEXPECTED_CURVES = ${curveCount}\n` +
    `CLASSIC_LAYOUT = ${layout?.payload ?? 'None'}\nCLASSIC_DENSITY = ${layout?.density ?? 'None'}\nHIDE_IMPORTED_SCALP = False\n\n` +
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
For each guide group, bind a Splines description controlled by Guides to the matching scalp faces.
Select that group's guide transforms and use Utilities > Curves To Guides > Base Proximity > Add Guides.
The loader checks face order and writes Ptex region maps for descriptions with multiple flow regions.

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
为每个导向曲线组在对应的头皮面上创建由导向曲线控制的样条描述，选择该组下的曲线变换节点，执行
Utilities > Curves To Guides > Base Proximity > Add Guides。
自动导入脚本会检查头皮面顺序，并为包含多个流向分区的描述写入 Ptex 区域贴图。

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
  const scalp = hasScalp ? scalpGeometry(groom, scaleCm) : undefined;
  const data = prepareCurves(groom, profile, scaleCm, options, scalp);
  const entries: Array<{ name: string; data: Uint8Array }> = [
    { name: curveFile, data: writeCurveArchive(data, profile, `${groupName}_curves`) },
  ];
  if (scalpFile && scalp) {
    entries.push({
      name: scalpFile,
      data: writeScalpArchive(groom, `${groupName}_scalp`, scalp),
    });
  }
  entries.push({
    name: scriptFile,
    data: textEnc.encode(buildMayaLoaderScript(curveFile, scalpFile, profile, groupName, data.counts.length, data.layout)),
  }, {
    name: 'README_MAYA.txt',
    data: textEnc.encode(MAYA_README),
  });

  return {
    blob: buildZipBlob(entries),
    filename: `${stem}.zip`,
  };
}
