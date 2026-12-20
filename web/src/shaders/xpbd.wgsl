// V046.1 reduced guide solver. The canonical Studio world is right-handed Z-up.
// Each lane owns one 16-knot authored guide and exchanges only disjoint, bounded
// cohesion pairs with the other lanes in its workgroup.
struct GuideRestParticle {
  posInvMass: vec4<f32>,
  material: vec4<f32>, // next length, arc from hard pin, pin weight, mate + 1 (0 = none)
};

struct GuideState {
  pos: vec4<f32>,
  velocity: vec4<f32>,
};

struct GuidePoseStation {
  displacement: vec4<f32>, // in the co-moving head frame, relative to the frozen guide
  swing: vec4<f32>,        // xyzw, maps rest offsets into the co-moving pose
};

struct XpbdUniforms {
  guideCount: u32,
  substeps: u32,
  resetFlag: u32,
  _pad: u32,
  stepDt: f32,
  damping: f32,
  shapeRetention: f32,
  wind: f32,
  headCenterRad: vec4<f32>,
  frontAndUnit: vec4<f32>, // world forward, world units per physical metre
  qPrev: vec4<f32>,
  qNow: vec4<f32>,
  movePrev: vec4<f32>,
  moveNow: vec4<f32>,
  inertialForce: vec4<f32>, // xyz = smooth orbit inertial accel (world), w = end-of-settle extra damping
  headRadii: vec4<f32>, // xyz in the authored head frame; w explicitly selects a fitted collider
  neckSpan: vec4<f32>, // centre XY, bottom/top Z relative to headCenter
  neckRadii: vec4<f32>, // bottom XY, top XY
};

@group(0) @binding(0) var<uniform> u: XpbdUniforms;
@group(0) @binding(1) var<storage, read> guideRest: array<GuideRestParticle>;
@group(0) @binding(2) var<storage, read_write> guideState: array<GuideState>;
@group(0) @binding(3) var<storage, read_write> guidePose: array<GuidePoseStation>;

const KNOTS: u32 = 16u;
const IDENTITY: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, 1.0);
const DOWN: vec3<f32> = vec3<f32>(0.0, 0.0, -1.0);
var<workgroup> pairedPositions: array<vec3<f32>, 512>;

fn quatRotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn inverseQuat(q: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(-q.xyz, q.w);
}

fn interpolateQuat(a: vec4<f32>, b: vec4<f32>, f: f32) -> vec4<f32> {
  return normalize(mix(a, select(b, -b, dot(a, b) < 0.0), f));
}

fn safeDir(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
  let dd = dot(v, v);
  return select(fallback, v * inverseSqrt(max(dd, 1e-16)), dd > 1e-16);
}

fn fromHead(p: vec3<f32>, q: vec4<f32>, translation: vec3<f32>) -> vec3<f32> {
  let c = u.headCenterRad.xyz;
  return c + translation + quatRotate(q, p - c);
}

struct DistanceRow {
  length: f32,
  alpha: f32,
};

fn restChord(a: vec3<f32>, b: vec3<f32>, arc: f32, hop: u32, invDtSq: f32) -> DistanceRow {
  let chord = length(b - a);
  let bend = clamp((1.0 - chord / max(arc, 1e-8) - 0.015) / 0.065, 0.0, 1.0);
  if (bend <= 0.02 || chord < 1e-8) { return DistanceRow(0.0, 0.0); }
  let soft = select(0.02, 0.04, hop == 3u);
  let curled = select(0.00075, 0.002, hop == 3u);
  return DistanceRow(chord, soft * pow(curled / soft, bend) * invDtSq);
}

// Same multiplier and compliance signs as cloth_hair_solve_distance_cuda.
fn solveDistance(p: ptr<function, array<vec3<f32>, 16>>, i: u32, j: u32,
                 w: vec2<f32>, row: DistanceRow, damping: f32, lambda: ptr<function, f32>) {
  let edge = (*p)[j] - (*p)[i];
  let len = length(edge);
  if (len <= 1e-8 || w.x + w.y <= 0.0) { return; }
  let dl = (row.length - len - row.alpha * *lambda) / (w.x + w.y + row.alpha + damping);
  *lambda += dl;
  let correction = edge * (dl / len);
  (*p)[i] -= w.x * correction;
  (*p)[j] += w.y * correction;
}

struct BendRow {
  turn: f32,
  dualLength: f32,
  alpha: f32,
};

// The CUDA strand branch (ids.z == ids.w) constrains |t0 - t1| rather
// than a four-point cloth dihedral. The rate term damps changes in curvature.
fn solveBend(p: ptr<function, array<vec3<f32>, 16>>, old: ptr<function, array<vec3<f32>, 16>>,
             k: u32, mass: vec3<f32>, row: BendRow, lambda: ptr<function, f32>) {
  let a = (*p)[k - 1u];
  let b = (*p)[k];
  let c = (*p)[k + 1u];
  let e0 = b - a;
  let e1 = c - b;
  let l0 = length(e0);
  let l1 = length(e1);
  if (min(l0, l1) < 1e-7 || row.dualLength <= 0.0) { return; }
  let t0 = e0 / l0;
  let t1 = e1 / l1;
  let turn = t0 - t1;
  let turnSq = dot(turn, turn);
  // Straight segments have an ill-conditioned turn normal; softening prevents 360 Hz sign-flip buzzing.
  if (turnSq < 1e-6 && row.turn < 0.015) { return; }
  let magnitude = sqrt(turnSq + 2.5e-4);
  let n = turn / magnitude;
  let g0 = -(n - t0 * dot(t0, n)) * (row.dualLength / l0);
  let g2 = -(n - t1 * dot(t1, n)) * (row.dualLength / l1);
  let g1 = -g0 - g2;
  let denom = dot(mass, vec3<f32>(dot(g0, g0), dot(g1, g1), dot(g2, g2)));
  if (denom <= 1e-12) { return; }
  let gamma = 1.6 * sqrt(row.alpha / denom);
  let rate = dot(g0, a - (*old)[k - 1u]) + dot(g1, b - (*old)[k]) + dot(g2, c - (*old)[k + 1u]);
  let rawDl = (row.dualLength * (row.turn - magnitude) - row.alpha * *lambda - gamma * rate)
         / ((1.0 + gamma) * denom + row.alpha);
  let maxCorr = 0.06 * min(l0, l1);
  let maxMass = max(mass.x, max(mass.y, mass.z));
  let dl = clamp(rawDl, -maxCorr / max(maxMass, 1e-8), maxCorr / max(maxMass, 1e-8));
  *lambda += dl;
  (*p)[k - 1u] += g0 * (mass.x * dl);
  (*p)[k] += g1 * (mass.y * dl);
  (*p)[k + 1u] += g2 * (mass.z * dl);
}

// Three co-moving analytic proxies replace the bake's mesh colliders. Limit
// the inflated boundary at each rest sample to keep tight authored shapes clear.
fn ellipsoidContact(p: vec3<f32>, old: vec3<f32>, offset: vec3<f32>, invAxes: vec3<f32>,
                    restLimit: f32) -> vec3<f32> {
  let rel = p - offset;
  let scaled = rel * invAxes;
  let rho2 = dot(scaled, scaled);
  if (rho2 >= restLimit * restLimit) { return p; }
  let fallback = safeDir(old - offset, vec3<f32>(1.0, 0.0, 0.0));
  let ray = safeDir(rel, fallback);
  let surface = offset + ray * (restLimit / length(ray * invAxes));
  let normal = safeDir((surface - offset) * invAxes * invAxes, ray);
  let travel = surface - old;
  let slide = travel - normal * dot(travel, normal);
  return surface - slide * min(1.0, 0.25 * length(surface - p) / max(length(slide), 1e-8));
}

// Clamp the closest axial station to get rounded end caps. Use the same
// tapered cross section for the rest-distance limiter and the live contact.
struct NeckSlice { center: vec3<f32>, invAxes: vec3<f32> };
fn neckSlice(z: f32, margin: f32) -> NeckSlice {
  let span = u.neckSpan;
  let t = clamp((z - span.z) / max(span.w - span.z, 1e-8), 0.0, 1.0);
  let radii = mix(u.neckRadii.xy, u.neckRadii.zw, t);
  let axes = vec3<f32>(radii, min(radii.x, radii.y)) + margin;
  return NeckSlice(vec3<f32>(span.xy, mix(span.z, span.w, t)), 1.0 / axes);
}

@compute @workgroup_size(32)
fn xpbd_step(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let gi = gid.x;
  let base = gi * KNOTS;
  let valid = gi < u.guideCount;
  if (u.resetFlag != 0u) {
    if (valid) {
      for (var k = 0u; k < KNOTS; k++) {
        let rp = guideRest[base + k].posInvMass.xyz;
        guideState[base + k] = GuideState(vec4<f32>(fromHead(rp, u.qNow, u.moveNow.xyz), 0.0), vec4<f32>(0.0));
      }
    }
    return;
  }

  var r: array<GuideRestParticle, 16>;
  var p: array<vec3<f32>, 16>;
  var v: array<vec3<f32>, 16>;
  var old: array<vec3<f32>, 16>;
  var pinPositions: array<vec3<f32>, 16>;
  var chords2: array<DistanceRow, 16>;
  var chords3: array<DistanceRow, 16>;
  var bends: array<BendRow, 16>;
  var contactLimits: array<vec3<f32>, 16>;
  var mateLimit: array<f32, 16>;
  var mateInvMass: array<f32, 16>;
  var firstFree = KNOTS;
  let h = u.stepDt;
  let invH = 1.0 / h;
  let invH2 = invH * invH;
  let c = u.headCenterRad.xyz;
  let radius = u.headCenterRad.w;
  let unit = u.frontAndUnit.w;
  let front = u.frontAndUnit.xyz;
  let side = cross(-DOWN, front);
  // Orthonormal, right handed anatomy axes: forward, side = up × forward, up.
  let fitted = u.headRadii.w > 0.5;
  var anatomy = mat3x3<f32>(front, side, -DOWN);
  if (fitted) {
    // Fitted axes and neck coordinates are already in co-moving XYZ, not forward/side/Z.
    anatomy = mat3x3<f32>(vec3<f32>(1, 0, 0), vec3<f32>(0, 1, 0), -DOWN);
  }
  let toAnatomy = transpose(anatomy);
  let neck = radius * vec3<f32>(-0.10, 0.0, -1.28);
  let shoulders = radius * vec3<f32>(-0.12, 0.0, -2.18);
  let margin = vec3<f32>(0.0045 * unit);
  let skullAxes = 1.0 / (select(radius * vec3<f32>(0.96, 0.92, 1.03), u.headRadii.xyz, fitted) + margin);
  let neckAxes = 1.0 / (radius * vec3<f32>(0.46, 0.45, 0.88) + margin);
  let shoulderAxes = 1.0 / (radius * vec3<f32>(0.54, 1.38, 0.46) + margin);
  let bendCompliance = 0.045 * (1.0 - u.shapeRetention) * (1.0 - u.shapeRetention) + 0.0001;
  if (valid) {
    for (var k = 0u; k < KNOTS; k++) {
      r[k] = guideRest[base + k];
      let state = guideState[base + k];
      p[k] = state.pos.xyz;
      v[k] = state.velocity.xyz;
      if (r[k].posInvMass.w > 0.0) {
        firstFree = min(firstFree, k);
        let restLocal = toAnatomy * (r[k].posInvMass.xyz - c);
        contactLimits[k] = min(vec3<f32>(1.0), vec3<f32>(
          length(restLocal * skullAxes), length((restLocal - neck) * neckAxes),
          length((restLocal - shoulders) * shoulderAxes)) * 0.992);
        if (fitted) {
          let slice = neckSlice(restLocal.z, margin.x);
          contactLimits[k].y = min(1.0, 0.992 * length((restLocal - slice.center) * slice.invAxes));
        }
        if (r[k].material.w > 0.0) {
          let mate = guideRest[u32(r[k].material.w) - 1u].posInvMass;
          let gap = length(mate.xyz - r[k].posInvMass.xyz);
          mateLimit[k] = gap * 1.08 + 0.0008 * unit;
          mateInvMass[k] = mate.w;
        }
      }
    }
    for (var k = max(1u, firstFree - 1u); k < KNOTS - 1u; k++) {
      let len0 = r[k - 1u].material.x;
      let len1 = r[k].material.x;
      let t0 = safeDir(r[k].posInvMass.xyz - r[k - 1u].posInvMass.xyz, DOWN);
      let t1 = safeDir(r[k + 1u].posInvMass.xyz - r[k].posInvMass.xyz, t0);
      let turn = t0 - t1;
      let root = max(0.0, 1.0 - f32(k) / (0.35 * f32(KNOTS - 1u)));
      bends[k] = BendRow(sqrt(dot(turn, turn) + 1e-8), 2.0 * len0 * len1 / max(len0 + len1, 1e-8),
                        bendCompliance * invH2 / (1.0 + 4.0 * root * root));
    }
    // Chords cannot bridge a hard collar. The pivot remains free to turn.
    for (var k = firstFree; k + 2u < KNOTS; k++) {
      let a = r[k].posInvMass.xyz;
      let arc2 = r[k].material.x + r[k + 1u].material.x;
      chords2[k] = restChord(a, r[k + 2u].posInvMass.xyz, arc2, 2u, invH2);
      if (k + 3u < KNOTS) {
        chords3[k] = restChord(a, r[k + 3u].posInvMass.xyz, arc2 + r[k + 2u].material.x, 3u, invH2);
      }
    }
  }

  let gravity = DOWN * (4.6 * unit);
  let windForce = (side * 0.85 - front * 0.35) * (2.5 * u.wind * unit);
  let orbitAccel = u.inertialForce.xyz * unit;
  let stretchAlpha = 1e-6 * invH2;
  let pinCompliance = 0.0014 * (1.0 - u.shapeRetention) * (1.0 - u.shapeRetention) + 8e-6;
  let pinFactor = 1.0 / (1.0 + pinCompliance * invH2);
  let constraintDamping = 0.58 * invH;
  let totalDamp = u.damping + u.inertialForce.w;
  let decay = max(0.0, 1.0 - totalDamp * h);
  let maxSpeed = 3.6 * unit;
  let sharedBase = lane * KNOTS;
  let groupBase = base - sharedBase;
  var previousQ = u.qPrev;
  var previousMove = u.movePrev.xyz;
  for (var step = 0u; step < u.substeps; step++) {
    let f = f32(step + 1u) / f32(u.substeps);
    let q = interpolateQuat(u.qPrev, u.qNow, f);
    let translation = mix(u.movePrev.xyz, u.moveNow.xyz, f);
    let inverse = inverseQuat(q);
    // Gravity equilibrium: sculpted rest hair is already gravity-settled when upright,
    // so cancel 88% of head-frame rest gravity to prevent downward collapse/sag while
    // unleashing full physical -Z gravity whenever the head tilts or bows!
    let restEquilibriumGravity = quatRotate(q, gravity) * 0.88;
    let netAccel = (gravity - restEquilibriumGravity) + windForce + orbitAccel;
    if (valid) {
      for (var k = 0u; k < KNOTS; k++) {
        let rp = r[k].posInvMass.xyz;
        old[k] = p[k];
        pinPositions[k] = fromHead(rp, q, translation);
        if (k < firstFree) {
          p[k] = pinPositions[k];
        } else {
          v[k] += netAccel * h;
          p[k] += v[k] * h;
        }
      }
      var stretchLambda: array<f32, 16>;
      var bendLambda: array<f32, 16>;
      var chordLambda2: array<f32, 16>;
      var chordLambda3: array<f32, 16>;
      for (var iter = 0u; iter < 4u; iter++) {
        for (var i = firstFree - 1u; i < KNOTS - 1u; i++) {
          // Alternating Gauss-Seidel avoids a persistent root-to-tip bias.
          let k = select(i, (KNOTS - 2u) - (i - (firstFree - 1u)), (iter & 1u) != 0u);
          let w = vec2<f32>(r[k].posInvMass.w, r[k + 1u].posInvMass.w);
          solveDistance(&p, k, k + 1u, w, DistanceRow(r[k].material.x, stretchAlpha), constraintDamping, &stretchLambda[k]);
        }
        for (var k = max(1u, firstFree - 1u); k < KNOTS - 1u; k++) {
          let w = vec3<f32>(r[k - 1u].posInvMass.w, r[k].posInvMass.w, r[k + 1u].posInvMass.w);
          solveBend(&p, &old, k, w, bends[k], &bendLambda[k]);
        }
        for (var k = firstFree; k + 2u < KNOTS; k++) {
          if (chords2[k].length > 0.0) {
            let w = vec2<f32>(r[k].posInvMass.w, r[k + 2u].posInvMass.w);
            solveDistance(&p, k, k + 2u, w, chords2[k], constraintDamping, &chordLambda2[k]);
          }
          if (k + 3u < KNOTS && chords3[k].length > 0.0) {
            let w = vec2<f32>(r[k].posInvMass.w, r[k + 3u].posInvMass.w);
            solveDistance(&p, k, k + 3u, w, chords3[k], constraintDamping, &chordLambda3[k]);
          }
        }
        // Soft head-frame rest restoration keeps sculpted curls & bangs from collapsing
        // while still allowing wide, weighted pendulum arcs during head motion.
        for (var k = firstFree; k < KNOTS; k++) {
          p[k] = mix(p[k], pinPositions[k], min(0.25, r[k].material.z * pinFactor * 1.45));
        }
      }
      for (var k = firstFree; k < KNOTS; k++) {
        pairedPositions[sharedBase + k] = p[k];
      }
    }
    workgroupBarrier();
    if (valid) {
      let anchor = p[firstFree - 1u];
      for (var k = firstFree; k < KNOTS; k++) {
        if (r[k].material.w > 0.0) {
          let mate = u32(r[k].material.w) - 1u - groupBase;
          let edge = p[k] - pairedPositions[mate];
          let excess = max(length(edge) - mateLimit[k], 0.0);
          let w = r[k].posInvMass.w;
          let share = w / (w + mateInvMass[k] + 1.2e-4 * invH2 + constraintDamping);
          p[k] -= safeDir(edge, DOWN) * (excess * share * 0.65);
        }
        let tether = p[k] - anchor;
        p[k] = anchor + tether * min(1.0, 1.04 * r[k].material.y / max(length(tether), 1e-8));
        let oldLocal = toAnatomy * quatRotate(inverseQuat(previousQ), old[k] - c - previousMove);
        var local = toAnatomy * quatRotate(inverse, p[k] - c - translation);
        let limits = contactLimits[k];
        local = ellipsoidContact(local, oldLocal, vec3<f32>(0.0), skullAxes, limits.x);
        if (fitted) {
          let slice = neckSlice(local.z, margin.x);
          local = ellipsoidContact(local, oldLocal, slice.center, slice.invAxes, limits.y);
        } else {
          local = ellipsoidContact(local, oldLocal, neck, neckAxes, limits.y);
          local = ellipsoidContact(local, oldLocal, shoulders, shoulderAxes, limits.z);
        }
        p[k] = c + translation + quatRotate(q, anatomy * local);
      }
      // One clean post-collision stretch pass eliminates constraint-fighting jitter
      // before differentiating position into substep velocity.
      var postLambda = 0.0;
      for (var k = firstFree - 1u; k < KNOTS - 1u; k++) {
        postLambda = 0.0;
        let w = vec2<f32>(r[k].posInvMass.w, r[k + 1u].posInvMass.w);
        solveDistance(&p, k, k + 1u, w, DistanceRow(r[k].material.x, stretchAlpha), constraintDamping, &postLambda);
      }
      for (var k = firstFree; k < KNOTS; k++) {
        let vel = (p[k] - old[k]) * (invH * decay);
        let speed = length(vel);
        v[k] = select(vel, vel * (maxSpeed / speed), speed > maxSpeed);
      }
    }
    workgroupBarrier();
    previousQ = q;
    previousMove = translation;
  }
  if (valid) {
    for (var k = 0u; k < KNOTS; k++) {
      guideState[base + k] = GuideState(vec4<f32>(p[k], 0.0), vec4<f32>(v[k], 0.0));
    }
  }
}

fn swing(rest: vec3<f32>, live: vec3<f32>) -> vec4<f32> {
  let restDir = safeDir(rest, DOWN);
  let liveDir = safeDir(live, restDir);
  let d = clamp(dot(restDir, liveDir), -1.0, 1.0);
  let q = vec4<f32>(cross(restDir, liveDir), 1.0 + d);
  // A nearly antiparallel tangent has no reliable twist axis. Fade the
  // directional correction in that region while retaining the exact head pose.
  let confidence = smoothstep(-0.999, -0.91, d);
  return normalize(mix(IDENTITY, q * inverseSqrt(max(dot(q, q), 1e-12)), confidence));
}

@compute @workgroup_size(32)
fn build_guide_pose(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= u.guideCount) { return; }
  let base = gid.x * KNOTS;
  let dest = gid.x * (KNOTS + 1u);
  let q = inverseQuat(u.qNow);
  let c = u.headCenterRad.xyz;
  var rest: array<vec3<f32>, 16>;
  var live: array<vec3<f32>, 16>;
  for (var k = 0u; k < KNOTS; k++) {
    let rp = guideRest[base + k].posInvMass;
    rest[k] = rp.xyz;
    live[k] = rp.xyz;
    if (rp.w > 0.0 && u.resetFlag == 0u) {
      live[k] = c + quatRotate(q, guideState[base + k].pos.xyz - c - u.moveNow.xyz);
    }
  }
  for (var k = 0u; k < KNOTS; k++) {
    let prev = min(max(k, 1u) - 1u, KNOTS - 5u);
    let next = min(k + 1u, KNOTS - 1u);
    guidePose[dest + k] = GuidePoseStation(vec4<f32>(live[k] - rest[k], 0.0),
                                           swing(rest[next] - rest[prev], live[next] - live[prev]));
  }
  // V046 uses a broad director for standard locks and station swing for sculpture.
  let restAxis = (rest[8] + rest[11] + rest[15]) / 3.0 - rest[0];
  let liveAxis = (live[8] + live[11] + live[15]) / 3.0 - live[0];
  guidePose[dest + KNOTS] = GuidePoseStation(vec4<f32>(0.0), swing(restAxis, liveAxis));
}
