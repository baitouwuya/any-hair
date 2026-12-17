// Real-Time 3D Volumetric Hair Self-AO (64^3 Voxel Density + 3D Isotropic Blur + 18-Dir Raymarch)
// Produces true lock-to-lock crevice occlusion, scalp-contact grounding, and upper-hemisphere sky visibility.

struct AoUniforms {
  activePointCount: u32,
  gridSize: u32,
  showScalp: u32,
  parentPointStride: u32,
  boundsMin: vec4<f32>,     // xyz = cubic grid min, w = invRefRadius (1 / nominalStrandRadius)
  boundsInvSpan: vec4<f32>, // xyz = 1 / span, w = densityNormScale
  headCenterRad: vec4<f32>, // xyz = posed head center, w = head radius
};

@group(0) @binding(0) var<uniform> u: AoUniforms;
@group(0) @binding(1) var<storage, read> evalPts: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> voxelAtomic: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> voxelA: array<f32>;
@group(0) @binding(4) var<storage, read_write> voxelB: array<f32>;
@group(0) @binding(5) var aoTex3D: texture_storage_3d<rgba16float, write>;

fn vIdx(x: i32, y: i32, z: i32, n: i32) -> u32 {
  let cx = clamp(x, 0, n - 1);
  let cy = clamp(y, 0, n - 1);
  let cz = clamp(z, 0, n - 1);
  return u32((cz * n + cy) * n + cx);
}

fn loadNormalizedDensity(x: i32, y: i32, z: i32, n: i32) -> f32 {
  let idx = vIdx(x, y, z, n);
  let raw = f32(atomicLoad(&voxelAtomic[idx])) * u.boundsInvSpan.w;
  var occ = 1.0 - exp(-raw);
  if (u.showScalp != 0u && u.headCenterRad.w > 1e-4) {
    let invN = 1.0 / f32(n);
    let uvw = (vec3<f32>(f32(x) + 0.5, f32(y) + 0.5, f32(z) + 0.5)) * invN;
    let worldPos = u.boundsMin.xyz + uvw / max(u.boundsInvSpan.xyz, vec3<f32>(1e-6));
    let dHead = length(worldPos - u.headCenterRad.xyz);
    let rHead = u.headCenterRad.w;
    // Conservative inner skull core blocks impossible ambient light through the cranium
    let skullOcc = 1.0 - smoothstep(rHead * 0.72, rHead * 0.90, dHead);
    occ = max(occ, skullOcc * 0.95);
  }
  return occ;
}

@compute @workgroup_size(256)
fn clear_voxels(@builtin(global_invocation_id) gid: vec3<u32>) {
  let total = u.gridSize * u.gridSize * u.gridSize;
  if (gid.x < total) {
    atomicStore(&voxelAtomic[gid.x], 0u);
  }
}

@compute @workgroup_size(256)
fn splat_strands(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) numWg: vec3<u32>,
) {
  let stride = numWg.x * 256u;
  let nF = f32(u.gridSize);
  let nI = i32(u.gridSize);
  let maxI = nI - 1;
  let childBase = gid.y * u.parentPointStride;
  var i = gid.x;
  loop {
    if (i >= u.activePointCount) {
      break;
    }
    let pt = evalPts[childBase + i];
    if (pt.w > 0.0) {
      let uvw = (pt.xyz - u.boundsMin.xyz) * u.boundsInvSpan.xyz;
      if (all(uvw >= vec3<f32>(0.0)) && all(uvw < vec3<f32>(1.0))) {
        let g = vec3<i32>(floor(uvw * nF));
        let cx = clamp(g.x, 0, maxI);
        let cy = clamp(g.y, 0, maxI);
        let cz = clamp(g.z, 0, maxI);
        let radWeight = clamp(pt.w * u.boundsMin.w, 0.35, 2.2);
        let mass = max(1u, u32(round(radWeight * 16.0)));
        atomicAdd(&voxelAtomic[u32((cz * nI + cy) * nI + cx)], mass);
      }
    }
    i = i + stride;
  }
}

@compute @workgroup_size(4, 4, 4)
fn blur_x(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = i32(u.gridSize);
  if (i32(gid.x) >= n || i32(gid.y) >= n || i32(gid.z) >= n) {
    return;
  }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let z = i32(gid.z);
  let d = loadNormalizedDensity(x - 1, y, z, n) * 0.25
        + loadNormalizedDensity(x,     y, z, n) * 0.50
        + loadNormalizedDensity(x + 1, y, z, n) * 0.25;
  voxelA[vIdx(x, y, z, n)] = d;
}

@compute @workgroup_size(4, 4, 4)
fn blur_y(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = i32(u.gridSize);
  if (i32(gid.x) >= n || i32(gid.y) >= n || i32(gid.z) >= n) {
    return;
  }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let z = i32(gid.z);
  let d = voxelA[vIdx(x, y - 1, z, n)] * 0.25
        + voxelA[vIdx(x, y,     z, n)] * 0.50
        + voxelA[vIdx(x, y + 1, z, n)] * 0.25;
  voxelB[vIdx(x, y, z, n)] = d;
}

@compute @workgroup_size(4, 4, 4)
fn blur_z(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = i32(u.gridSize);
  if (i32(gid.x) >= n || i32(gid.y) >= n || i32(gid.z) >= n) {
    return;
  }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let z = i32(gid.z);
  let d = voxelB[vIdx(x, y, z - 1, n)] * 0.25
        + voxelB[vIdx(x, y, z,     n)] * 0.50
        + voxelB[vIdx(x, y, z + 1, n)] * 0.25;
  voxelA[vIdx(x, y, z, n)] = d;
}

// Fast trilinear sample of smoothed 3D hair occupancy volume voxelA (returns 0 outside grid = open air)
fn sampleDensTrilinear(p: vec3<f32>, n: i32) -> f32 {
  let nF = f32(n);
  if (any(p < vec3<f32>(0.0)) || any(p >= vec3<f32>(nF))) {
    return 0.0;
  }
  let q = p - vec3<f32>(0.5);
  let b = vec3<i32>(floor(q));
  let f = clamp(q - vec3<f32>(b), vec3<f32>(0.0), vec3<f32>(1.0));
  let c000 = voxelA[vIdx(b.x,     b.y,     b.z,     n)];
  let c100 = voxelA[vIdx(b.x + 1, b.y,     b.z,     n)];
  let c010 = voxelA[vIdx(b.x,     b.y + 1, b.z,     n)];
  let c110 = voxelA[vIdx(b.x + 1, b.y + 1, b.z,     n)];
  let c001 = voxelA[vIdx(b.x,     b.y,     b.z + 1, n)];
  let c101 = voxelA[vIdx(b.x + 1, b.y,     b.z + 1, n)];
  let c011 = voxelA[vIdx(b.x,     b.y + 1, b.z + 1, n)];
  let c111 = voxelA[vIdx(b.x + 1, b.y + 1, b.z + 1, n)];
  let x00 = mix(c000, c100, f.x);
  let x10 = mix(c010, c110, f.x);
  let x01 = mix(c001, c101, f.x);
  let x11 = mix(c011, c111, f.x);
  let y0 = mix(x00, x10, f.y);
  let y1 = mix(x01, x11, f.y);
  return mix(y0, y1, f.z);
}

// 18 well-distributed 3D directions (6 cardinal + 12 edge-bisectors, unit length)
const AO_DIRS: array<vec3<f32>, 18> = array<vec3<f32>, 18>(
  vec3<f32>( 1.0,  0.0,  0.0),
  vec3<f32>(-1.0,  0.0,  0.0),
  vec3<f32>( 0.0,  1.0,  0.0),
  vec3<f32>( 0.0, -1.0,  0.0),
  vec3<f32>( 0.0,  0.0,  1.0),
  vec3<f32>( 0.0,  0.0, -1.0),
  vec3<f32>( 0.70710678,  0.70710678,  0.0),
  vec3<f32>(-0.70710678,  0.70710678,  0.0),
  vec3<f32>( 0.70710678, -0.70710678,  0.0),
  vec3<f32>(-0.70710678, -0.70710678,  0.0),
  vec3<f32>( 0.70710678,  0.0,  0.70710678),
  vec3<f32>(-0.70710678,  0.0,  0.70710678),
  vec3<f32>( 0.0,  0.70710678,  0.70710678),
  vec3<f32>( 0.0, -0.70710678,  0.70710678),
  vec3<f32>( 0.70710678,  0.0, -0.70710678),
  vec3<f32>(-0.70710678,  0.0, -0.70710678),
  vec3<f32>( 0.0,  0.70710678, -0.70710678),
  vec3<f32>( 0.0, -0.70710678, -0.70710678),
);

@compute @workgroup_size(4, 4, 4)
fn bake_ao(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = i32(u.gridSize);
  if (i32(gid.x) >= n || i32(gid.y) >= n || i32(gid.z) >= n) {
    return;
  }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let z = i32(gid.z);
  let localDens = voxelA[vIdx(x, y, z, n)];
  let pos = vec3<f32>(f32(x) + 0.5, f32(y) + 0.5, f32(z) + 0.5);

  var omniSum = 0.0;
  var skySum = 0.0;
  var skyWeightSum = 0.0;

  for (var d = 0u; d < 18u; d = d + 1u) {
    let dir = AO_DIRS[d];
    // 4 progressive distances (tight lock-to-lock crease -> mid clump valley -> macro hairstyle pocket)
    let s1 = sampleDensTrilinear(pos + dir * 1.30, n);
    let s2 = sampleDensTrilinear(pos + dir * 2.75, n);
    let s3 = sampleDensTrilinear(pos + dir * 5.20, n);
    let s4 = sampleDensTrilinear(pos + dir * 9.00, n);
    let tau = s1 * 0.44 + s2 * 0.32 + s3 * 0.16 + s4 * 0.08;
    let vis = exp(-tau * 4.1);
    omniSum = omniSum + vis;

    let skyW = max(0.0, dir.z * 0.85 + 0.25);
    skySum = skySum + vis * skyW;
    skyWeightSum = skyWeightSum + skyW;
  }

  let rawOmni = omniSum / 18.0;
  let rawSky = skySum / max(skyWeightSum, 1e-4);

  // Calibrate surface visibility: an exposed flat outer hair surface has ~50% open hemisphere (rawOmni ~0.58),
  // so remap [0.06 .. 0.62] -> [0.04 .. 1.0] to preserve outer lock brightness while carving crisp lock crevices!
  let omniVis = clamp((rawOmni - 0.06) / 0.56, 0.04, 1.0);
  let skyVis = clamp((rawSky - 0.05) / 0.72, 0.04, 1.0);

  textureStore(aoTex3D, vec3<i32>(x, y, z), vec4<f32>(localDens, omniVis, skyVis, 1.0));
}
