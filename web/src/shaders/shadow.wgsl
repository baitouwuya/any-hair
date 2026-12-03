// Directional Key-Light Depth Shadow Pass for Hair Self-Shadowing & Dual-Scattering
// Uses the exact same pre-baked evalPts + indexed triangle-strip buffer as hair.wgsl.
// Cached in VRAM and only re-rendered when Groom, Finish sliders, or Light Angle change!

struct ShadowUniforms {
  lightViewProj: mat4x4<f32>,
  lightDirAndCount: vec4<f32>, // xyz = unit lightDir (toward light), w = parentPointCount
  shadowParams: vec4<f32>,     // x = minWorldHalfWidth, y = 0, z = 0, w = 0
};

struct ShadePoint {
  surfNormalFly: vec4<f32>,
  colorAo: vec4<f32>,
  aux: vec4<f32>, // w = encoded arc (0=first, >0=mid, <0=last)
};

@group(0) @binding(0) var<uniform> u: ShadowUniforms;
@group(0) @binding(1) var<storage, read> evalPts: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> shadePts: array<ShadePoint>;

fn decodeSubU(code: u32) -> f32 {
  if (code == 1u) { return 0.33333334; }
  if (code == 2u) { return 0.5; }
  if (code == 3u) { return 0.66666667; }
  return 0.0;
}

fn evalCentripetalCatmullRom(
  p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, p3: vec3<f32>, t: f32,
) -> array<vec3<f32>, 2> {
  let d01 = max(pow(max(dot(p1 - p0, p1 - p0), 1e-12), 0.25), 1e-4);
  let d12 = max(pow(max(dot(p2 - p1, p2 - p1), 1e-12), 0.25), 1e-4);
  let d23 = max(pow(max(dot(p3 - p2, p3 - p2), 1e-12), 0.25), 1e-4);
  let m1 = ((p1 - p0) / d01 - (p2 - p0) / (d01 + d12) + (p2 - p1) / d12) * d12;
  let m2 = ((p2 - p1) / d12 - (p3 - p1) / (d12 + d23) + (p3 - p2) / d23) * d12;
  let t2 = t * t;
  let t3 = t2 * t;
  let pos = (2.0 * t3 - 3.0 * t2 + 1.0) * p1
          + (t3 - 2.0 * t2 + t) * m1
          + (-2.0 * t3 + 3.0 * t2) * p2
          + (t3 - t2) * m2;
  let tan = (6.0 * t2 - 6.0 * t) * p1
          + (3.0 * t2 - 4.0 * t + 1.0) * m1
          + (-6.0 * t2 + 6.0 * t) * p2
          + (3.0 * t2 - 2.0 * t) * m2;
  return array<vec3<f32>, 2>(pos, tan);
}

@vertex
fn vs_hair_shadow(
  @builtin(vertex_index) vIdx: u32,
  @builtin(instance_index) childIdx: u32,
) -> @builtin(position) vec4<f32> {
  let side = select(-1.0, 1.0, (vIdx & 1u) != 0u);
  let subCode = (vIdx >> 1u) & 3u;
  let ptIdx = vIdx >> 3u;
  let t = decodeSubU(subCode);
  let parentCount = u32(u.lightDirAndCount.w + 0.5);
  let childBase = childIdx * parentCount;

  let e1 = evalPts[childBase + ptIdx];
  if (e1.w <= 0.0) {
    return vec4<f32>(0.0, 0.0, 2.0, 1.0);
  }

  let encArc1 = shadePts[ptIdx].aux.w;
  let isFirst = encArc1 == 0.0;
  let isLast = encArc1 < 0.0;
  let prevIdx = select(ptIdx - 1u, ptIdx, isFirst);
  let nextIdx = select(ptIdx + 1u, ptIdx, isLast);

  let e2 = evalPts[childBase + nextIdx];
  if (subCode != 0u && (isLast || e2.w <= 0.0)) {
    return vec4<f32>(0.0, 0.0, 2.0, 1.0);
  }
  let isNextLast = isLast || (shadePts[nextIdx].aux.w < 0.0);
  let next2Idx = select(ptIdx + 2u, nextIdx, isNextLast);

  var curPos = e1.xyz;
  var curRad = e1.w;
  var tangent: vec3<f32>;
  if (isLast) {
    let segVec = e1.xyz - evalPts[childBase + prevIdx].xyz;
    let segLen = length(segVec);
    tangent = select(vec3<f32>(0.0, 0.0, -1.0), segVec / segLen, segLen > 1e-7);
  } else {
    let p1 = e1.xyz;
    let p2 = e2.xyz;
    let p0 = select(evalPts[childBase + prevIdx].xyz, p1 + (p1 - p2), isFirst);
    let p3 = select(evalPts[childBase + next2Idx].xyz, p2 + (p2 - p1), isNextLast);
    let cr = evalCentripetalCatmullRom(p0, p1, p2, p3, t);
    curPos = cr[0];
    let tLen = length(cr[1]);
    let chord = p2 - p1;
    let cLen = length(chord);
    let fallbackT = select(vec3<f32>(0.0, 0.0, -1.0), chord / cLen, cLen > 1e-7);
    tangent = select(fallbackT, cr[1] / tLen, tLen > 1e-7);
    curRad = mix(e1.w, e2.w, t);
  }

  var right = cross(tangent, u.lightDirAndCount.xyz);
  let rLen = length(right);
  right = select(vec3<f32>(1.0, 0.0, 0.0), right / rLen, rLen > 1e-6);

  let halfWidth = max(curRad * 1.45, u.shadowParams.x);
  let worldPos = curPos + right * (side * halfWidth);
  return u.lightViewProj * vec4<f32>(worldPos, 1.0);
}

// Scalp occluder shadow pass
struct ScalpShadowIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
};

@vertex
fn vs_scalp_shadow(in: ScalpShadowIn) -> @builtin(position) vec4<f32> {
  return u.lightViewProj * vec4<f32>(in.position, 1.0);
}
