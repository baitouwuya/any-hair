// WebGPU Compute Shaders porting Blender GN "Mesh to Groom | Finish"
// Pass 1 (prepare_parent): computes local tangent frame, raw elliptical basis, and joint turn slack.
// Pass 2 (blur_pass): 2-iteration 1D neighbor average along each curve + final turn allowance.
// Pass 3 (eval_children): pre-bakes final (worldPos.xyz, radius) for every (childIdx, parentPt)
//   so the 60+ FPS render pass reads just 2x vec4<f32> per ribbon vertex with zero Finish math!

struct ParentPointIn {
  posRad: vec4<f32>,      // xyz = world pos, w = radius
  normalAllow: vec4<f32>, // xyz = surf_normal, w = finish_allowance
  clumpOut: vec4<f32>,    // xyz = clump_offset, w = outward_allowance
  aux: vec4<f32>,         // x = arc_factor, y = 0, z = 0, w = 0
};

struct PointLink {
  curveIdx: u32,
  localIdx: u32,
  curveStart: u32,
  curveLen: u32,
};

struct CurveMeta {
  densityKey: f32,
  flyawayKey: f32,
  start: f32,            // exact integer in the packed f32 table
  length: f32,
};

struct FinishWork {
  blurX: vec4<f32>,      // xyz = across * span, w = turn_slack (pass 1) -> turn_allowance (pass 2)
  blurY: vec4<f32>,      // xyz = normal * 0.74 * span, w = tapered_radius
  blurClump: vec4<f32>,  // xyz = clump_offset, w = min_edge_length
};

struct FinishUniforms {
  parentPointStride: u32,
  children: u32,
  blurPassIndex: u32,
  activeCurveCount: u32,
  radiusScale: f32,
  activePointCount: u32,
  clump: f32,
  flyaways: f32,
  coreThreshold: f32,
  xpbdEnabled: f32,
  _pad2: f32,
  _pad3: f32,
  headRotation: vec4<f32>,
  headCenterUnit: vec4<f32>, // xyz = rest center, w = world units per physical metre
  headMove: vec4<f32>,
  headShape: vec4<f32>, // byte 96: tip taper, frizz/wave, root and tip radius ratios
};

struct SkinBind {
  bindInfo: vec4<f32>, // guide index (-1 unbound), frozen fractional knot, hold, local swing flag
  restOffset: vec4<f32>, // rest-world offset from the sampled guide center
};

struct GuidePoseStation {
  displacement: vec4<f32>,
  swing: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FinishUniforms;
@group(0) @binding(1) var<storage, read> pointsIn: array<ParentPointIn>;
@group(0) @binding(2) var<storage, read> links: array<PointLink>;
@group(0) @binding(3) var<storage, read> workIn: array<FinishWork>;
@group(0) @binding(4) var<storage, read_write> workOut: array<FinishWork>;
@group(0) @binding(5) var<storage, read> curves: array<CurveMeta>;
@group(0) @binding(6) var<storage, read_write> evalPtsOut: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> skinBinds: array<SkinBind>;
@group(0) @binding(8) var<storage, read> guidePoses: array<GuidePoseStation>;

const TWO_PI: f32 = 6.28318530718;

fn smootherstep(lo: f32, hi: f32, x: f32) -> f32 {
  let t = clamp((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0);
  return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn safeNorm(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
  let len = length(v);
  if (len < 1e-8) {
    return fallback;
  }
  return v / len;
}

@compute @workgroup_size(256)
fn prepare_parent(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.activePointCount) {
    return;
  }

  let pt = pointsIn[i];
  let ln = links[i];
  let hasPrev = ln.localIdx > 0u;
  let hasNext = (ln.localIdx + 1u) < ln.curveLen;

  let pos = pt.posRad.xyz;
  let prevPos = select(pos, pointsIn[i - 1u].posRad.xyz, hasPrev);
  let nextPos = select(pos, pointsIn[i + 1u].posRad.xyz, hasNext);

  let incoming = pos - prevPos;
  let outgoing = nextPos - pos;
  let len0Raw = length(incoming);
  let len1Raw = length(outgoing);
  let len0 = select(len1Raw, len0Raw, hasPrev);
  let len1 = select(len0Raw, len1Raw, hasNext);
  let minLen = min(len0, len1);

  let inDir = safeNorm(incoming, vec3<f32>(0.0, 0.0, -1.0));
  let outDir = safeNorm(outgoing, inDir);

  var tangent: vec3<f32>;
  if (hasPrev && hasNext) {
    tangent = safeNorm(inDir + outDir, outDir);
  } else if (hasNext) {
    tangent = outDir;
  } else {
    tangent = inDir;
  }

  let sharp = 1.012290966; // radians(58.0)
  var slack = sharp;
  if (hasPrev && hasNext) {
    let alignment = clamp(dot(inDir, outDir), -1.0, 1.0);
    let turn = acos(alignment);
    slack = max(0.0, sharp - turn);
  }

  let densityRad = pow(max(f32(u.children), 1.0), -0.305);
  var width = pt.posRad.w * densityRad * u.radiusScale;
  if (u.headShape.z != 1.0 || u.headShape.w != 1.0) {
    width *= mix(u.headShape.z, u.headShape.w, pt.aux.x);
  }
  let tip = smootherstep(0.74, 1.0, pt.aux.x);
  let tapered = width * (1.0 - 0.28 * tip);

  let outward = safeNorm(pt.normalAllow.xyz, vec3<f32>(0.0, -1.0, 0.0));
  let transverse = cross(tangent, outward);
  var across: vec3<f32>;
  if (length(transverse) > 0.05) {
    across = normalize(transverse);
  } else {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(tangent.z) < 0.9);
    across = safeNorm(cross(tangent, up), vec3<f32>(1.0, 0.0, 0.0));
  }
  let normal = safeNorm(cross(across, tangent), outward);

  let gap = pt.normalAllow.w;
  let span = max(gap * 0.82, tapered * 3.1);

  var out: FinishWork;
  out.blurX = vec4<f32>(across * span, slack);
  out.blurY = vec4<f32>(normal * (0.74 * span), tapered);
  out.blurClump = vec4<f32>(pt.clumpOut.xyz, minLen);
  workOut[i] = out;
}

@compute @workgroup_size(256)
fn blur_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.activePointCount) {
    return;
  }

  let ln = links[i];
  let hasPrev = ln.localIdx > 0u;
  let hasNext = (ln.localIdx + 1u) < ln.curveLen;

  let cur = workIn[i];
  let prev = workIn[select(i, i - 1u, hasPrev)];
  let next = workIn[select(i, i + 1u, hasNext)];

  var sumX = cur.blurX.xyz;
  var sumY = cur.blurY.xyz;
  var sumC = cur.blurClump.xyz;
  var count = 1.0;

  if (hasPrev) {
    sumX += prev.blurX.xyz;
    sumY += prev.blurY.xyz;
    sumC += prev.blurClump.xyz;
    count += 1.0;
  }
  if (hasNext) {
    sumX += next.blurX.xyz;
    sumY += next.blurY.xyz;
    sumC += next.blurClump.xyz;
    count += 1.0;
  }

  let invCount = 1.0 / count;
  var turnVal = cur.blurX.w;

  if (u.blurPassIndex == 0u) {
    let sharp = 1.012290966;
    let prevSlack = select(sharp, prev.blurX.w, hasPrev);
    let nextSlack = select(sharp, next.blurX.w, hasNext);
    let minSlack = min(cur.blurX.w, min(prevSlack, nextSlack));
    turnVal = sin(minSlack * 0.48) * (cur.blurClump.w * 0.5);
  }

  var out: FinishWork;
  out.blurX = vec4<f32>(sumX * invCount, turnVal);
  out.blurY = vec4<f32>(sumY * invCount, cur.blurY.w);
  out.blurClump = vec4<f32>(sumC * invCount, cur.blurClump.w);
  workOut[i] = out;
}

const IDENTITY: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, 1.0);
const GUIDE_KNOTS: u32 = 16u;
const MAX_CHILDREN: u32 = 5u;

fn quatRotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn shortestArc(a: vec4<f32>, b: vec4<f32>, t: f32) -> vec4<f32> {
  let end = select(b, -b, dot(a, b) < 0.0);
  let c = clamp(dot(a, end), 0.0, 1.0);
  if (c > 0.9995) { return normalize(mix(a, end, t)); }
  let s = sqrt(1.0 - c * c);
  let angle = atan2(s, c);
  return (sin((1.0 - t) * angle) * a + sin(t * angle) * end) / s;
}

fn headToWorld(p: vec3<f32>) -> vec3<f32> {
  let c = u.headCenterUnit.xyz;
  return c + u.headMove.xyz + quatRotate(u.headRotation, p - c);
}

fn nearOffset(restOffset: vec3<f32>, maxMeters: f32) -> vec3<f32> {
  return restOffset * min(1.0, maxMeters * u.headCenterUnit.w / max(length(restOffset), 1e-8));
}

// One lane walks a parent spline and writes all its children. The walk gives
// the exact rest-edge-length prefix sum for ordinary locks, with guide sample
// and rotation work shared by the satellites. Sculpted bundles use local swing
// and the collar hold without reintegrating their woven centerline.
@compute @workgroup_size(64)
fn eval_children(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= u.activeCurveCount) { return; }
  let curve = curves[gid.x];
  let first = u32(curve.start);
  let end = first + u32(curve.length);
  let rootBind = skinBinds[first];
  let useSkin = u.xpbdEnabled > 0.5 && rootBind.bindInfo.x >= 0.0;
  let sculpted = rootBind.bindInfo.w > 0.5;
  var base = 0u;
  var lockSwing = IDENTITY;
  var rootCorrection = vec3<f32>(0.0);
  if (useSkin) {
    base = u32(rootBind.bindInfo.x) * (GUIDE_KNOTS + 1u);
    lockSwing = guidePoses[base + GUIDE_KNOTS].swing;
    if (!sculpted) {
      let near = nearOffset(rootBind.restOffset.xyz, 0.028);
      rootCorrection = near - quatRotate(lockSwing, near);
    }
  }

  let satellites = max(f32(u.children) - 1.0, 1.0);
  var childPattern: array<vec4<f32>, 5>;
  for (var ch = 0u; ch < min(u.children, MAX_CHILDREN); ch++) {
    let phase = f32(ch) * (TWO_PI / satellites) + curve.flyawayKey * TWO_PI;
    let seed = fract(f32(ch) * 0.61803399 + curve.flyawayKey);
    let loft = (0.22 + 0.55 * select(0.0, 1.0, seed < u.flyaways * 0.12)) * u.flyaways;
    childPattern[ch] = vec4<f32>(cos(phase), sin(phase), 0.94 + 0.12 * seed, min(1.0, loft));
  }

  var prevRest = pointsIn[first].posRad.xyz;
  var prevCandidate = prevRest;
  var integrated = prevRest;
  for (var i = first; i < end; i++) {
    let pt = pointsIn[i];
    let rest = pt.posRad.xyz;
    var candidate = rest;
    var offsetSwing = IDENTITY;
    var isHeld = true;
    if (useSkin && i != first) {
      let sb = skinBinds[i];
      let hold = sb.bindInfo.z;
      if (hold < 1.0) {
        isHeld = false;
        let knot = clamp(sb.bindInfo.y, 0.0, f32(GUIDE_KNOTS - 1u));
        let lo = min(GUIDE_KNOTS - 2u, u32(knot));
        let frac = knot - f32(lo);
        let a = guidePoses[base + lo];
        let b = guidePoses[base + lo + 1u];
        var rotation = lockSwing;
        if (sculpted) { rotation = shortestArc(a.swing, b.swing, frac); }
        // Sculpted braids rotate their full woven cross-section (up to 90 mm radius) rigidly
        // around the unified braid centerline spine; ordinary locks use the 28 mm ribbon envelope.
        let envRadius = select(0.028, 0.090, sculpted);
        let near = nearOffset(sb.restOffset.xyz, envRadius);
        let delta = mix(a.displacement.xyz, b.displacement.xyz, frac) + quatRotate(rotation, near) - near;
        let fix = rootCorrection * (1.0 - smoothstep(0.0, 1.0, knot));
        candidate += (delta + fix) * (1.0 - hold);
        let shortest = select(rotation, -rotation, rotation.w < 0.0);
        offsetSwing = normalize(mix(shortest, IDENTITY, hold));
      }
    }
    if (isHeld || sculpted) {
      integrated = candidate;
    } else {
      let restEdge = rest - prevRest;
      let restLength = length(restEdge);
      let restDir = safeNorm(restEdge, vec3<f32>(0.0, 0.0, -1.0));
      let fallbackDir = quatRotate(offsetSwing, restDir);
      let candEdge = candidate - prevCandidate;
      let candLen = length(candEdge);
      var dir = safeNorm(candEdge, fallbackDir);
      // Guard tiny edges against 180-deg direction flips that cause distal strand flicker.
      if (candLen < 0.2 * restLength || dot(dir, fallbackDir) < -0.35) {
        dir = fallbackDir;
      }
      integrated += dir * restLength;
    }
    prevRest = rest;
    prevCandidate = candidate;

    let fw = workIn[i];
    let worldPos = headToWorld(integrated);
    let visible = pt.posRad.w >= u.coreThreshold;
    let arc = pt.aux.x;
    var radius = select(0.0, fw.blurY.w, visible);
    if (u.headShape.x != 0.5) {
      radius *= 1.0 - (u.headShape.x - 0.5) * 1.9 * smootherstep(0.45, 1.0, arc);
    }

    // One low-frequency, rest-space wave per curve. The root is pinned and the
    // existing finish and turn budgets bound the whole displacement, not just frizz.
    let waveOn = u.headShape.y > 0.0 && arc > 0.12 && pt.normalAllow.w > 0.0 && fw.blurX.w > 0.0;
    var wave = vec3<f32>(0.0);
    if (waveOn) {
      let phase = TWO_PI * curve.flyawayKey;
      let cycle = TWO_PI * arc * (1.45 + 0.85 * curve.flyawayKey);
      let oscillation = sin(vec3<f32>(cycle + phase, 1.23 * cycle - phase, 0.81 * cycle + 2.0 * phase));
      let amplitude = min(min(pt.normalAllow.w, fw.blurX.w), 0.003 * u.headCenterUnit.w);
      wave = oscillation * (0.8 * amplitude * u.headShape.y * smootherstep(0.12, 0.52, arc));
    }
    for (var ch = 0u; ch < u.children; ch++) {
      let pattern = childPattern[ch];
      var outPos = worldPos;
      if (visible && (ch > 0u || waveOn)) {
        var offset = vec3<f32>(0.0);
        if (ch > 0u) {
          let desired = pattern.x * fw.blurX.xyz + pattern.y * fw.blurY.xyz + u.clump * fw.blurClump.xyz;
          offset = desired * min(1.0, pt.normalAllow.w / max(length(desired), 1e-7));
        }
        if (waveOn) {
          offset += wave * pattern.z;
          offset *= min(1.0, pt.normalAllow.w / max(length(offset), 1e-7));
        }
        // Only the original outward-only flyaway has a separate clearance allowance.
        if (ch > 0u && pt.clumpOut.w > 0.0 && u.flyaways > 0.0) {
          let outward = safeNorm(pt.normalAllow.xyz, vec3<f32>(0.0, 0.0, -1.0));
          offset += outward * (pt.clumpOut.w * pattern.w);
        }
        offset *= min(1.0, fw.blurX.w / max(length(offset), 1e-7));
        outPos += quatRotate(u.headRotation, quatRotate(offsetSwing, offset));
      }
      evalPtsOut[ch * u.parentPointStride + i] = vec4<f32>(outPos, radius * pattern.z);
    }
  }
}
