// Shaders for Matte Scalp mesh, Source Hair Mesh preview/overlay, and Guide Curves.

struct MeshUniforms {
  viewProj: mat4x4<f32>,
  cameraPos: vec4<f32>,
  lightDir: vec4<f32>,
  baseColor: vec4<f32>,   // rgb = linear color, a = opacity / mode
  solveVis: vec4<f32>,    // x = stage (0..5), y = progress01, z = animTime, w = active (0/1)
  solveBounds: vec4<f32>, // x = minZ, y = maxZ, z = centerX, w = centerY
};

@group(0) @binding(0) var<uniform> u: MeshUniforms;
@group(0) @binding(1) var sourceSampler: sampler;
@group(0) @binding(2) var sourceTex: texture_2d<f32>;

struct MeshVsIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
};

struct MeshVsOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) normal: vec3<f32>,
};

fn srgbEncode(c: vec3<f32>) -> vec3<f32> {
  let lo = c * 12.92;
  let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
  return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn acesToneMap(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@vertex
fn vs_mesh(in: MeshVsIn) -> MeshVsOut {
  var out: MeshVsOut;
  out.clipPos = u.viewProj * vec4<f32>(in.position, 1.0);
  out.worldPos = in.position;
  out.normal = in.normal;
  return out;
}

@fragment
fn fs_scalp(in: MeshVsOut, @builtin(front_facing) isFront: bool) -> @location(0) vec4<f32> {
  // Cull interior backface of the open scalp cap visible through the empty facial aperture
  if (!isFront) {
    discard;
  }
  let N = normalize(in.normal);
  let L = normalize(u.lightDir.xyz);
  let V = normalize(u.cameraPos.xyz - in.worldPos);
  let ndl = max(dot(N, L), 0.0);
  let hemi = 0.5 + 0.5 * N.z;
  let rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.08;

  let lit = u.baseColor.rgb * 0.62 * (0.24 + 0.16 * hemi + 0.68 * ndl) + u.baseColor.rgb * 0.45 * rim;
  return vec4<f32>(srgbEncode(acesToneMap(lit)), u.baseColor.a);
}

@fragment
fn fs_wire(in: MeshVsOut) -> @location(0) vec4<f32> {
  return vec4<f32>(u.baseColor.rgb, u.baseColor.a);
}

// Textured PBR preview for the imported source hair mesh (GLB/OBJ albedo texture + vertex colors)
struct SourceVsIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) color: vec4<f32>,
};

struct SourceVsOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) color: vec4<f32>,
};

@vertex
fn vs_source(in: SourceVsIn) -> SourceVsOut {
  var out: SourceVsOut;
  out.clipPos = u.viewProj * vec4<f32>(in.position, 1.0);
  out.worldPos = in.position;
  out.normal = in.normal;
  out.uv = in.uv;
  out.color = in.color;
  return out;
}

@fragment
fn fs_source(in: SourceVsOut, @builtin(front_facing) isFront: bool) -> @location(0) vec4<f32> {
  let rawN = normalize(in.normal);
  let N = select(-rawN, rawN, isFront);
  let L = normalize(u.lightDir.xyz);
  let V = normalize(u.cameraPos.xyz - in.worldPos);
  let F = normalize(vec3<f32>(-L.y, L.x, 0.38));
  let R = normalize(vec3<f32>(-L.x, -L.y, 0.62));

  // triangleUv uses Blender bottom-up +V; canvas-extracted RGBA8 has row 0 at top.
  let texSample = textureSample(sourceTex, sourceSampler, vec2<f32>(in.uv.x, 1.0 - in.uv.y)).rgb;
  let albedo = texSample * in.color.rgb * u.baseColor.rgb;

  let ndl = max(dot(N, L), 0.0);
  let ndf = max(dot(N, F), 0.0);
  let ndr = max(dot(N, R), 0.0);
  let ndv = max(dot(N, V), 0.0);
  let hemi = 0.5 + 0.5 * N.z;

  // Soft studio 3-point PBR shading + subtle satin specular so sculpted hair strands read crisply
  let H = normalize(L + V);
  let ndh = max(dot(N, H), 0.0);
  let spec = pow(ndh, 36.0) * 0.22 * (0.35 + 0.65 * ndl);
  let rim = pow(1.0 - ndv, 3.0) * (0.14 + 0.18 * ndr);

  let diffLight = (0.26 + 0.18 * hemi) + 0.92 * ndl + 0.22 * ndf;
  let specTint = mix(vec3<f32>(1.0), albedo * 1.35 + vec3<f32>(0.15), 0.45);
  var lit = albedo * diffLight + specTint * spec + (albedo * 0.65 + vec3<f32>(0.18)) * rim;

  // Real-time 5-stage solver visualization shader directly on the 3D hair mesh
  let solveActive = u.solveVis.w;
  if (solveActive > 0.001) {
    let stage = u.solveVis.x;
    let prog = u.solveVis.y;
    let t = u.solveVis.z;
    let minZ = u.solveBounds.x;
    let spanZ = max(u.solveBounds.y - minZ, 0.01);
    let h01 = clamp((in.worldPos.z - minZ) / spanZ, 0.0, 1.0); // 0 = tips, 1 = crown
    let relX = in.worldPos.x - u.solveBounds.z;
    let relY = in.worldPos.y - u.solveBounds.w;
    let ang = atan2(relY, relX);
    let fresnel = pow(1.0 - ndv, 2.4);
    let luma = dot(lit, vec3<f32>(0.2126, 0.7152, 0.0722));

    var stageCol = lit;

    if (stage < 1.5) {
      // Stage 1: Mesh Topology & Skull Fitting — holographic blueprint scan + geodesic isolines
      let scanY = fract(1.0 - t * 0.42);
      let scanBand = exp(-pow((h01 - scanY) * 14.0, 2.0));
      let iso = smoothstep(0.84, 0.98, abs(sin(h01 * 54.0 - t * 2.2)));
      let clayBase = vec3<f32>(0.14, 0.20, 0.30) * (0.45 + 0.85 * luma) + lit * 0.28;
      let cyan = vec3<f32>(0.18, 0.76, 1.0);
      stageCol = clayBase + cyan * (iso * 0.34 + fresnel * 0.62 + scanBand * 0.95);
    } else if (stage < 2.5) {
      // Stage 2: Surface Flow Field & Clump Feature Extraction — directional tangent streamlines & ridges
      let ridge = smoothstep(0.15, 0.85, abs(N.x * sin(ang) - N.y * cos(ang)));
      let flowCoord = h01 * 28.0 + t * 5.2 + sin(ang * 9.0 + h01 * 6.0) * 1.1;
      let stream = smoothstep(0.68, 0.98, 0.5 + 0.5 * sin(flowCoord)) *
                   smoothstep(0.45, 0.96, 0.5 + 0.5 * sin(ang * 22.0 + h01 * 8.0));
      let flowTint = mix(vec3<f32>(0.12, 0.52, 0.98), vec3<f32>(0.54, 0.36, 1.0), 0.5 + 0.5 * N.z);
      let baseFlow = mix(lit * 0.52, vec3<f32>(0.14, 0.19, 0.30) * (0.5 + luma), 0.48);
      stageCol = baseFlow + flowTint * (ridge * 0.48 + stream * 0.85 + fresnel * 0.58);
    } else if (stage < 3.5) {
      // Stage 3: Geodesic Path & 3D Strand Tracing — root-to-tip luminous hair filament pulses
      let strandFreq = 0.5 + 0.5 * sin(ang * 96.0 + sin(h01 * 18.0) * 2.4 + in.uv.x * 48.0);
      let fineStrands = smoothstep(0.55, 0.96, strandFreq);
      let pulseHead = fract(1.0 - t * 0.72 + sin(ang * 7.0) * 0.08);
      let pulse = exp(-pow((h01 - pulseHead) * 9.5, 2.0));
      let traced = smoothstep(1.0 - prog - 0.12, 1.0 - prog + 0.12, h01);
      let tracerCol = mix(vec3<f32>(0.24, 0.78, 1.0), vec3<f32>(0.88, 0.96, 1.0), pulse);
      let baseStrand = mix(lit * 0.62, lit * 0.92, traced);
      stageCol = baseStrand + tracerCol * (fineStrands * (0.28 + 0.88 * pulse) + fresnel * 0.36);
    } else if (stage < 4.5) {
      // Stage 4: Precision Postpass & Clump Contour Fitting — PBR re-emerges + precision contour lock-in
      let sweep = 0.5 + 0.5 * sin(t * 2.1);
      let lockBand = exp(-pow((h01 - sweep) * 18.0, 2.0));
      let microGrain = 0.5 + 0.5 * sin(ang * 130.0 + h01 * 32.0);
      let goldCyan = mix(vec3<f32>(0.22, 0.82, 1.0), vec3<f32>(1.0, 0.84, 0.42), fresnel);
      stageCol = lit * (0.88 + 0.14 * microGrain) + goldCyan * (fresnel * 0.62 + lockBand * 0.48);
    } else {
      // Stage 5: Volumetric Strand Baking & Assembly — strand materialization shimmer toward final reveal
      let bakeWave = exp(-pow((h01 - (1.0 - fract(t * 0.55))) * 10.0, 2.0));
      let hairGrain = 0.5 + 0.5 * sin(ang * 160.0 + in.uv.x * 70.0 + h01 * 24.0);
      let shimmer = vec3<f32>(0.76, 0.90, 1.0) * (bakeWave * 0.42 + fresnel * 0.34);
      stageCol = lit * (0.94 + 0.12 * hairGrain) + shimmer;
    }

    lit = mix(lit, stageCol, solveActive);
  }

  return vec4<f32>(srgbEncode(acesToneMap(lit)), 1.0);
}

// Guide curves rendered as crisp colored lines
struct LineVsIn {
  @location(0) position: vec3<f32>,
};

struct LineVsOut {
  @builtin(position) clipPos: vec4<f32>,
};

@vertex
fn vs_line(in: LineVsIn) -> LineVsOut {
  var out: LineVsOut;
  out.clipPos = u.viewProj * vec4<f32>(in.position, 1.0);
  return out;
}

@fragment
fn fs_line() -> @location(0) vec4<f32> {
  return vec4<f32>(u.baseColor.rgb, u.baseColor.a);
}
