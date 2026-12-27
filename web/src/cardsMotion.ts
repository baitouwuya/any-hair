import { Vector3 } from 'three';
import { GUIDE_GROUP_SIZE, GUIDE_KNOTS, MAX_GUIDES, SKIN_FLOATS, STATION_FLOATS } from '@baitouwuya/webgpu-xpbd/abi';
import type { CardsBuffers } from './types';

const LAST = GUIDE_KNOTS - 1;

interface Row {
  vertices: number[];
  center: Vector3;
  arc: number;
  hold: number;
}
interface Strip {
  rows: Row[];
  source: number;
  length: number;
}
interface Lock {
  members: Strip[];
  points: Vector3[];
  pin: number;
  arc: number[];
  rope?: boolean;
}

// Corner packing changes vertex order. Only use the atlas to identify equal-V
// rows on unbound lining strips, never to measure distance along a guide.
function strips(cards: CardsBuffers): Strip[] | null {
  const { positions, indices, xpbdSkinBinds: binds, uvs } = cards;
  const parents = Int32Array.from({ length: positions.length / 3 }, (_, i) => i);
  function find(v: number) {
    while (parents[v] !== v) {
      parents[v] = parents[parents[v]];
      v = parents[v];
    }
    return v;
  }
  for (let i = 0; i < indices.length; i += 3) {
    const a = find(indices[i]);
    parents[find(indices[i + 1])] = a;
    parents[find(indices[i + 2])] = a;
  }
  const components = new Map<number, number[]>();
  for (let i = 0; i < parents.length; i++) {
    const id = find(i);
    if (!components.has(id)) components.set(id, []);
    components.get(id)!.push(i);
  }

  const result: Strip[] = [];
  for (const vertices of components.values()) {
    const start = vertices[0] * SKIN_FLOATS;
    const source = binds[start + 3] > 0.5 ? binds[start] : -1;
    // A single anchored strip is the unit of transport. Preserve the native
    // rig if a future packer emits partial strips or welded guide boundaries.
    if (source >= 0 && (!Number.isInteger(source) || source >= cards.xpbdGuideCount)) return null;
    const byStation = new Map<number, number[]>();
    for (const v of vertices) {
      if ((binds[v * SKIN_FLOATS + 3] > 0.5 ? binds[v * SKIN_FLOATS] : -1) !== source) return null;
      const key = source >= 0 ? binds[v * SKIN_FLOATS + 1] : uvs[v * 2 + 1];
      if (!byStation.has(key)) byStation.set(key, []);
      byStation.get(key)!.push(v);
    }
    let sections = [...byStation.keys()].sort((a, b) => a - b).map(k => byStation.get(k)!);
    if (source < 0 && sections.length === 1 && vertices.length % 2 === 0) {
      // UV-less two-rail meshes can still supply ordered vertex pairs.
      sections = [];
      for (let j = 0; j < vertices.length; j += 2) sections.push(vertices.slice(j, j + 2));
    }
    if (sections.length < 2) continue;
    const rows: Row[] = [];
    let length = 0;
    for (const section of sections) {
      const center = new Vector3();
      for (const v of section) center.add(new Vector3().fromArray(positions, 3 * v));
      center.divideScalar(section.length);
      if (rows.length) length += center.distanceTo(rows[rows.length - 1].center);
      const hold = source >= 0 ? binds[SKIN_FLOATS * section[0] + 2] : Number(rows.length === 0);
      rows.push({ vertices: section, center, arc: length, hold });
    }
    if (source >= 0 && rows[0].hold !== 1) return null;
    if (length > 0) result.push({ rows, source, length });
  }
  return result;
}

function sample(rows: Row[], arc: number): Vector3 {
  let j = 1;
  while (j < rows.length - 1 && rows[j].arc < arc) ++j;
  const a = rows[j - 1], b = rows[j];
  return a.center.clone().lerp(b.center, (arc - a.arc) / Math.max(1e-12, b.arc - a.arc));
}

function makeLock(seed: Strip, cards: CardsBuffers): Lock {
  const { xpbdSkinBinds: binds, xpbdGuides: guides } = cards;
  const root = binds[seed.rows[0].vertices[0] * SKIN_FLOATS + 1];
  // Keep the incoming tangent at emergence. All free stations now sample
  // the actual material centerline, including the two exact endpoints.
  const pin = root >= 1 ? 1 : 0;
  const points: Vector3[] = [];
  if (pin) points.push(new Vector3().fromArray(guides, (seed.source * GUIDE_KNOTS + Math.floor(root) - 1) * STATION_FLOATS));
  for (let k = pin; k <= LAST; k++) points.push(sample(seed.rows, seed.length * ((k - pin) / (LAST - pin))));
  // Soften sampling corners without moving the emergence or the tip.
  const raw = points.slice();
  for (let k = pin + 1; k < LAST; k++) {
    points[k] = raw[k - 1].clone().lerp(raw[k + 1], 0.5).lerp(raw[k], 0.5);
  }
  return { members: [seed], points, pin, arc: arcLengths(points) };
}

function arcLengths(points: Vector3[]) {
  const arc = [0];
  for (let k = 1; k <= LAST; k++) arc.push(arc[k - 1] + points[k].distanceTo(points[k - 1]));
  return arc;
}

function quantile(values: number[], fraction: number) {
  values.sort((a, b) => a - b);
  // Nearest rank keeps the uppermost tier on a sparsely sampled braid.
  return values[Math.max(0, Math.ceil(values.length * fraction) - 1)];
}

// Cards v2 exposes the fitted head and the emergence of each strip, but
// not the native motion_group_id. Look for two different kinds of evidence
// in head radii: overlapping shingles in a narrow column, or long paths
// leaving a compact tie outside the scalp. Long hair alone is insufficient.
function gatheredLocks(strips: Strip[], cards: CardsBuffers) {
  const locks: Lock[] = [];
  const attached = new Set<Strip>();
  if (!cards.collider || !(cards.collider.skullRadius > 0)) return { locks, attached };
  const { headCenter, skullRadius: radius } = cards.collider;
  const center = new Vector3().fromArray(headCenter);
  const local = (p: Vector3) => p.clone().sub(center).divideScalar(radius);
  const axis = cards.frame.frontAxis;
  const front = (p: Vector3) => (axis <= 2 ? p.x : p.y) * (axis === 2 || axis === 4 ? -1 : 1);
  const side = (p: Vector3) => axis <= 2 ? p.y : p.x;
  const paths = strips.map(strip => ({
    strip, root: local(strip.rows[0].center), mid: local(sample(strip.rows, strip.length * .5)),
    tip: local(strip.rows[strip.rows.length - 1].center),
  }));
  const xy = (a: Vector3, b: Vector3) => Math.hypot(a.x - b.x, a.y - b.y);
  const median = (p: Vector3[]) => new Vector3(quantile(p.map(v => v.x), .5),
    quantile(p.map(v => v.y), .5), quantile(p.map(v => v.z), .5));
  type Path = typeof paths[number];
  function densest(set: Path[], near: (a: Path, b: Path) => boolean) {
    let best: Path[] = [];
    for (const a of set) {
      const neighbors = set.filter(b => near(a, b));
      if (neighbors.length > best.length) best = neighbors;
    }
    return best;
  }

  for (const sign of [-1, 0, 1]) {
    const inSector = (p: Vector3) => sign ? sign * side(p) > .54 : Math.abs(side(p)) <= .54;
    const hanging = paths.filter(p => !attached.has(p.strip) && inSector(p.mid) &&
      front(p.mid) < .4 && p.root.z - p.tip.z > .2);
    const distal = hanging.filter(p => p.strip.source >= 0 && p.tip.z < -1.35);
    const shingles = densest(distal.filter(p => p.root.z < -.38 && xy(p.root, p.tip) < .76),
      (a, b) => xy(a.mid, b.mid) < .5);
    // A plait has staggered starts AND multiple rails tracing the same
    // lobe. Independent layered curls can satisfy either test alone.
    const sameTier = (a: Path, b: Path) => Math.abs(a.root.z - b.root.z) < .12 &&
      Math.abs(a.tip.z - b.tip.z) < .14;
    const tier = densest(shingles, sameTier);
    const levels = shingles.map(p => p.root.z).sort((a, b) => a - b);
    let members: Path[], top: number;
    let column: Vector3 | undefined;
    if (shingles.length >= 5 && levels[Math.floor(levels.length * .1)] < -.85 &&
        levels[levels.length - 1] - levels[0] > .5 &&
        (tier.length >= 4 || shingles.every(p => xy(p.mid, shingles[0].mid) < .25))) {
      const spine = median(shingles.map(p => p.mid));
      column = spine;
      // Extend the detected column upwards to its first overlapping lobe.
      // Keep incoming scalp sweeps and the updo above the shoulder fixed.
      members = paths.filter(p => !attached.has(p.strip) && p.tip.z < -.2 &&
        p.root.z > p.tip.z && xy(p.mid, spine) < .76 && xy(p.tip, spine) < .85);
      const starts = members.filter(p => xy(p.root, spine) < .85 && p.root.z - p.tip.z > .4 &&
        xy(p.root, p.tip) < .76 && p.root.z < .65).map(p => p.root.z);
      if (!starts.length) continue;
      top = quantile(starts, .95);
      members = members.filter(p => p.tip.z < top - .1 && (xy(p.root, spine) < .85 || p.tip.z < -1));
      // A curved plait's outside rails can leave the distal cylinder.
      // Recover them from a neighboring rail of the same lobe, without
      // growing transitively into other hair that crosses the plait.
      const core = members;
      members = core.concat(distal.filter(p => !core.includes(p) && p.root.z < top &&
        core.some(q => sameTier(p, q) && xy(p.mid, q.mid) < .85)));
    } else {
      const tie = densest(distal, (a, b) => a.root.distanceToSquared(b.root) < .35 ** 2);
      if (tie.length < Math.max(5, .5 * distal.length)) continue;
      const collar = median(tie.map(p => p.root));
      // A high tie may be close to the sagittal plane. Check its 3D
      // standoff and outward fan, not just the lateral distance.
      if (collar.z < -.32 || collar.length() < 1.2 ||
          quantile(tie.map(p => Math.hypot(p.tip.x, p.tip.y)), .5) < 1.3) continue;
      if (!sign && paths.filter(p => p.tip.z < -1.35 && front(p.mid) < 0).length > 2 * tie.length) continue;
      top = quantile(tie.map(p => p.root.z), .1);
      members = hanging.filter(p => p.tip.z < top - .45 && (Math.hypot(p.tip.x, p.tip.y) > 1.2 || p.tip.z < -2.7) &&
        (p.root.distanceTo(collar) < .65 || (p.root.z < top && p.tip.z < -1.35 &&
          front(p.root) < .25 && (sign ? sign * side(p.root) > .8 : front(p.root) < -.8))));
    }
    if (members.length < 5) continue;
    const group = members.map(p => p.strip);
    const rows = group.flatMap(s => s.rows.map(r => r.center));
    const z = center.z + top * radius;
    const bottom = rows.reduce((low, p) => Math.min(low, p.z), z);
    if (z - bottom < radius) continue;
    // Median cross sections suppress alternating left/right lobe centers.
    // Z is the common material coordinate, even on returning tassel curls.
    const step = (z - bottom) / LAST;
    const points = Array.from({ length: GUIDE_KNOTS }, (_, k) => {
      const level = z - k * step;
      const band = rows.filter(p => Math.abs(p.z - level) <= step);
      const nearby = band.length ? band : rows.slice().sort((a, b) =>
        Math.abs(a.z - level) - Math.abs(b.z - level)).slice(0, 3);
      return median(nearby).setZ(level);
    });
    for (let pass = 0; pass < 3; ++pass) {
      const raw = points.slice();
      for (let k = 1; k < LAST; ++k) points[k] = raw[k - 1].clone().lerp(raw[k + 1], .5).lerp(raw[k], .5);
    }
    locks.push({ members: group, points, pin: 0, arc: arcLengths(points), rope: true });
    for (const strip of group) attached.add(strip);
    if (column) {
      for (const p of paths) {
        if (p.tip.z > Math.max(.3, top) && xy(p.tip, column) < .92 && (p.mid.z > top || p.root.z < p.tip.z)) {
          attached.add(p.strip);
        }
      }
    }
  }
  return { locks, attached };
}

function station(strip: Strip, lock: Lock, row: Row) {
  if (lock.rope) {
    const top = lock.points[0].z;
    return LAST * Math.max(0, Math.min(1, (top - row.center.z) / (top - lock.points[LAST].z)));
  }
  return lock.pin + (LAST - lock.pin) * row.arc / Math.max(strip.length, lock.members[0].length);
}

function restPoint(lock: Lock, knot: number) {
  const lo = Math.min(LAST - 1, Math.floor(knot));
  return lock.points[lo].clone().lerp(lock.points[lo + 1], knot - lo);
}

// A shingle can share a longer lock's prefix. Compare the complete path
// at equal material distances, so folds and nearby tips cannot steal roots.
function match(strip: Strip, locks: Lock[], radius: number) {
  let best: Lock | undefined;
  // Recessed lining is farther from its carrier than the outer layers.
  if (strip.source < 0) radius *= 1.4;
  let score = (radius * 0.15) ** 2;
  for (const lock of locks) {
    if (strip.rows[0].center.distanceToSquared(lock.points[lock.pin]) > (radius * 0.18) ** 2) continue;
    let sum = 0;
    let alignment = 0;
    let previous = lock.points[lock.pin];
    for (let i = 0; i < strip.rows.length; ++i) {
      const row = strip.rows[i];
      const point = restPoint(lock, station(strip, lock, row));
      const gap = row.center.distanceToSquared(point);
      if (gap > (radius * 0.26) ** 2) { sum = Infinity; break; }
      sum += gap;
      if (i) {
        const direction = point.clone().sub(previous).normalize();
        alignment += row.center.clone().sub(strip.rows[i - 1].center).dot(direction);
      }
      previous = point;
    }
    if (alignment > 0.5 * strip.length && sum < score * strip.rows.length) {
      score = sum / strip.rows.length;
      best = lock;
    }
  }
  return best;
}

function packLock(lock: Lock, index: number, unit: number, guides: Float32Array) {
  const { points, arc, pin } = lock;
  // Keep the solver's line density and collar profile. Its soft restoration
  // acts on displacement, so scale it inversely with free length for a
  // comparable bend angle on short strips. Cap the first free weight at .9
  // and keep a floor at long, unsupported tips to avoid whipping. A
  // gathered rope uses the long-strand profile all the way to its tassel.
  const length = (arc[LAST] - arc[pin]) / unit;
  const keep = Math.min(30, Math.max(1.6, 0.72 / length));
  for (let k = 0; k <= LAST; k++) {
    const o = (index * GUIDE_KNOTS + k) * STATION_FLOATS;
    const left = k ? arc[k] - arc[k - 1] : 0;
    const right = k < LAST ? arc[k + 1] - arc[k] : 0;
    const mass = 0.0025 * 0.18 * Math.max(0.0001, 0.5 * (left + right) / unit);
    const j = k - pin;
    const weight = j === 1 ? 0.030 : j === 2 ? 0.0088 : 0.0017 - 0.0011 * ((j - 3) / (LAST - pin - 3));
    points[k].toArray(guides, o);
    guides[o + 3] = j <= 0 ? 0 : 1 / mass;
    guides[o + 4] = right;
    guides[o + 5] = Math.max(0, arc[k] - arc[pin]);
    guides[o + 6] = j <= 0 ? 1 : lock.rope ? weight : Math.max(0.0015, weight * keep);
  }
}

// The XPBD kernel exchanges positions only within 32-guide workgroups.
// Favor spatially adjacent, parallel stations, even when two overlapping
// layers start at different points along the lock.
function pairLocks(locks: Lock[], guides: Float32Array, radius: number) {
  const tangents = locks.map(({ points }) => points.map((p, k) => k ? p.clone().sub(points[k - 1]).normalize() : p));
  for (let first = 0; first < locks.length; first += GUIDE_GROUP_SIZE) {
    const end = Math.min(first + GUIDE_GROUP_SIZE, locks.length);
    const pairs: { a: number; b: number; cost: number }[] = [];
    for (let i = first; i < end; ++i) {
      const a = locks[i];
      if (a.rope) continue;
      for (let j = i + 1; j < end; ++j) {
        const b = locks[j];
        if (b.rope) continue;
        for (let k = a.pin + 1; k <= LAST; k++) {
          const s = a.arc[k] - a.arc[a.pin];
          for (let l = b.pin + 1; l <= LAST; ++l) {
            const gap = a.points[k].distanceToSquared(b.points[l]);
            if (gap > (radius * 0.35) ** 2 || gap === 0 || tangents[i][k].dot(tangents[j][l]) < 0.55) continue;
            const arcDiff = s - (b.arc[l] - b.arc[b.pin]);
            pairs.push({ a: i * GUIDE_KNOTS + k, b: j * GUIDE_KNOTS + l, cost: gap + 0.005 * arcDiff ** 2 });
          }
        }
      }
    }
    pairs.sort((a, b) => a.cost - b.cost);
    for (const { a, b } of pairs) {
      const ma = a * STATION_FLOATS + 7, mb = b * STATION_FLOATS + 7;
      if (!guides[ma] && !guides[mb]) {
        guides[ma] = b + 1;
        guides[mb] = a + 1;
      }
    }
  }
}

export function refitCardsMotionToMacroGuides(cards: CardsBuffers): CardsBuffers {
  const { xpbdGuideCount, xpbdGuides, xpbdSkinBinds, positions, stats } = cards;
  if (!xpbdGuideCount || !stats.vertexCount || stats.styleMode !== 2 ||
      xpbdGuides.length !== xpbdGuideCount * GUIDE_KNOTS * STATION_FLOATS ||
      xpbdSkinBinds.length !== stats.vertexCount * SKIN_FLOATS || positions.length !== stats.vertexCount * 3 ||
      cards.uvs.length !== stats.vertexCount * 2 || cards.indices.length % 3 ||
      cards.indices.some(i => i >= stats.vertexCount)) return cards;
  const unit = cards.groomMmWorld > 0 ? 1000 * cards.groomMmWorld
    : cards.metersPerWorldUnit > 0 ? 1 / cards.metersPerWorldUnit : 1;
  const radius = cards.collider?.skullRadius ?? 0.095 * unit;
  const locks: Lock[] = [];
  const ribbons = strips(cards);
  if (!ribbons) return cards;
  const gathered = gatheredLocks(ribbons, cards);
  ribbons.sort((a, b) => Number(a.source < 0) - Number(b.source < 0) || b.length - a.length);
  for (const strip of ribbons) {
    if (gathered.attached.has(strip)) continue;
    const lock = match(strip, locks, radius);
    if (lock) lock.members.push(strip);
    else if (strip.source >= 0) locks.push(makeLock(strip, cards));
  }
  const count = locks.length + gathered.locks.length;
  if (!count || count > MAX_GUIDES) return cards;
  // Keep whole trajectories together across the azimuth seam. Each batch
  // starts with the longest remaining lock, then takes its nearest paths.
  for (let first = 0; first + GUIDE_GROUP_SIZE < locks.length; first += GUIDE_GROUP_SIZE) {
    const pivot = locks[first];
    const distance = (b: Lock) => pivot.points[5].distanceToSquared(b.points[5]) +
      pivot.points[10].distanceToSquared(b.points[10]) + pivot.points[LAST].distanceToSquared(b.points[LAST]);
    const rest = locks.splice(first + 1).sort((a, b) => distance(a) - distance(b));
    locks.push(...rest.slice(0, GUIDE_GROUP_SIZE - 1),
      ...rest.slice(GUIDE_GROUP_SIZE - 1).sort((a, b) => b.members[0].length - a.members[0].length));
  }
  locks.push(...gathered.locks);

  const guides = new Float32Array(locks.length * GUIDE_KNOTS * STATION_FLOATS);
  const binds = new Float32Array(xpbdSkinBinds.length);
  for (let i = 0; i < binds.length; i += SKIN_FLOATS) { binds[i] = -1; binds[i + 2] = 1; }
  locks.forEach((lock, index) => {
    packLock(lock, index, unit, guides);
    for (const strip of lock.members) {
      for (const row of strip.rows) {
        const knot = Math.fround(station(strip, lock, row));
        const origin = restPoint(lock, knot);
        const t = Math.max(0, Math.min(1, (knot / LAST - .035) / .25));
        const hold = lock.rope ? 1 - t * t * (3 - 2 * t) : row.hold;
        for (const v of row.vertices) {
          binds.set([index, knot, hold, lock.rope ? 2 : 1], v * SKIN_FLOATS);
          new Vector3().fromArray(positions, v * 3).sub(origin).toArray(binds, v * SKIN_FLOATS + 4);
        }
      }
    }
  });
  pairLocks(locks, guides, radius);
  return { ...cards, xpbdGuideCount: locks.length, xpbdGuides: guides, xpbdSkinBinds: binds };
}

// Offsets followed by triples of packed vertex indices, grouped once at
// upload. Keep the render index order and both solver streams untouched.
export function cardTriangleRanges({ xpbdGuideCount, xpbdSkinBinds, indices }: CardsBuffers): Uint32Array | null {
  if (!xpbdGuideCount) return null;
  const triangles = Array.from({ length: xpbdGuideCount }, () => [] as number[]);
  let size = xpbdGuideCount + 1;
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i], b = indices[i + 1], c = indices[i + 2];
    const guide = xpbdSkinBinds[a * SKIN_FLOATS];
    if (xpbdSkinBinds[a * SKIN_FLOATS + 3] <= 0.5 || !Number.isInteger(guide) || guide < 0 || guide >= xpbdGuideCount ||
        xpbdSkinBinds[b * SKIN_FLOATS] !== guide || xpbdSkinBinds[c * SKIN_FLOATS] !== guide) continue;
    triangles[guide].push(a, b, c);
    size += 3;
  }
  if (size === xpbdGuideCount + 1) return null;
  const ranges = new Uint32Array(size);
  let cursor = xpbdGuideCount + 1;
  for (let g = 0; g < xpbdGuideCount; g++) {
    ranges[g] = cursor;
    ranges.set(triangles[g], cursor);
    cursor += triangles[g].length;
  }
  ranges[xpbdGuideCount] = cursor;
  return ranges;
}
