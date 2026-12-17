// Cinematic Physical Hair Renderer (WebGPU Indexed Triangle-Strip)
// - Marschner / Chiang physical R (Fresnel cuticle) + TT (backlit transmission) + TRT (internal glint)
// - Beer-Lambert optical-depth self-shadowing & Dual-Scattering colored multiple bounce via 1024^2 shadow map
// - Blender 5.3 AgX filmic tonemapping (eliminates ACES blue-plastic hue shift)

struct ShadePoint {
  surfNormalFly: vec4<f32>, // xyz = surf_normal, w = curve flyaway_key
  colorAo: vec4<f32>,       // rgb = source linear color, a = inner_ao
  aux: vec4<f32>,           // x = ombre, y = cav_eligible, z = cav_3q, w = encoded arc (0=first, >0=mid, <0=last)
};

struct RenderUniforms {
  viewProj: mat4x4<f32>,
  lightViewProj: mat4x4<f32>,
  cameraPos: vec4<f32>,     // xyz = camera world pos, w = viewportHeight
  headCenterRad: vec4<f32>, // xyz = head center, w = head radius
  frontDir: vec4<f32>,      // xyz = detected front unit vector, w = parentPointCount (as f32)
  lightDir: vec4<f32>,      // xyz = pre-normalized key light dir, w = shaderMode (0..4)
  fillLightDir: vec4<f32>,  // xyz = pre-normalized fill light dir, w = roughness (0.15..0.60)
  rimLightDir: vec4<f32>,   // xyz = pre-normalized rim light dir, w = shadowStrength (0..1.5)
  shadowInfo: vec4<f32>,    // x = lightFrustumDepth, y = shadowMapSize, z = headRadiusWorld, w = 0
  rootColor: vec4<f32>,     // rgb = linear root color, w = enableAo (0/1)
  midColor: vec4<f32>,      // rgb = linear mid color, w = enableCavity (0/1)
  tipColor: vec4<f32>,      // rgb = linear tip color, w = projScale (1 / tan(fov/2))
  aoBoundsMin: vec4<f32>,     // xyz = 3D AO voxel grid min, w = selfAoStrength (0..1.5)
  aoBoundsInvSpan: vec4<f32>, // xyz = 1 / AO grid span, w = AO voxel world size
  facialLookDev: vec4<f32>, // x tip taper, y stray retention, z crevice shadow, w color contrast
  facialColor: vec4<f32>, // x macro lock variation; remaining lanes padded
  headLook: vec4<f32>,     // byte 352: root shadow, contrast, saturation, lock variation
  headMaterial: vec4<f32>, // byte 368: radial roughness, coat, padding, padding
};

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<storage, read> evalPts: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> shadePts: array<ShadePoint>;
@group(0) @binding(3) var shadowMap: texture_depth_2d;
@group(0) @binding(4) var aoTex3D: texture_3d<f32>;
@group(0) @binding(5) var aoSampler: sampler;

struct VsOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) tangent: vec3<f32>,
  @location(2) surfNormal: vec3<f32>,
  @location(3) sourceColor: vec3<f32>,
  @location(4) attrs: vec4<f32>,      // x = ombre, y = innerAo, z = cavEligible, w = cav3q
  @location(5) strandInfo: vec4<f32>, // x = across [-1,1], y = coverage, z = fiberSeed, w = arc
  @location(6) lightPos: vec3<f32>,   // shadow map UV.xy + light NDC depth z
};

fn smootherstep(lo: f32, hi: f32, x: f32) -> f32 {
  let t = clamp((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0);
  return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn decodeSubU(code: u32) -> f32 {
  if (code == 1u) { return 0.33333334; }
  if (code == 2u) { return 0.5; }
  if (code == 3u) { return 0.66666667; }
  return 0.0;
}

// Exact Centripetal Catmull-Rom Spline (alpha = 0.5, Hermite form)
// Guarantees C1 smooth curves passing through every control point with ZERO loops/cusps
// even across non-uniform segment lengths! Returns (position, analytical derivative tangent).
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
fn vs_main(
  @builtin(vertex_index) vIdx: u32,
  @builtin(instance_index) childIdx: u32,
) -> VsOut {
  var out: VsOut;
  let side = select(-1.0, 1.0, (vIdx & 1u) != 0u);
  let subCode = (vIdx >> 1u) & 3u;
  let ptIdx = vIdx >> 3u;
  let t = decodeSubU(subCode);
  let parentCount = u32(u.frontDir.w + 0.5);
  let childBase = childIdx * parentCount;

  let e1 = evalPts[childBase + ptIdx];
  if (e1.w <= 0.0) {
    out.clipPos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    return out;
  }

  let sp1 = shadePts[ptIdx];
  let encArc1 = sp1.aux.w;
  let isFirst = encArc1 == 0.0;
  let isLast = encArc1 < 0.0;
  let prevIdx = select(ptIdx - 1u, ptIdx, isFirst);
  let nextIdx = select(ptIdx + 1u, ptIdx, isLast);

  let e2 = evalPts[childBase + nextIdx];
  if (subCode != 0u && (isLast || e2.w <= 0.0)) {
    out.clipPos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    return out;
  }

  let sp2 = shadePts[nextIdx];
  let isNextLast = isLast || (sp2.aux.w < 0.0);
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

  let arc1 = select(encArc1, 1.0, isLast);
  let arc2 = select(sp2.aux.w, 1.0, sp2.aux.w < 0.0);
  let arc = mix(arc1, arc2, t);
  let taper = 1.0 - (u.facialLookDev.x - 0.5) * 2.0 * arc;
  curRad = max(curRad * taper, 1e-8);

  let toCam = u.cameraPos.xyz - curPos;
  let dist = max(length(toCam), 1e-4);
  let viewDir = toCam / dist;
  var right = cross(tangent, viewDir);
  let rLen = length(right);
  right = select(vec3<f32>(1.0, 0.0, 0.0), right / rLen, rLen > 1e-6);

  let worldPerPixel = (2.0 * dist) / max(u.cameraPos.w * u.tipColor.w, 1.0);
  // Crisp geometric 4x MSAA minimum half-width (~0.58px -> ~1.16px strand) with zero alphaToCoverage dither holes!
  let minHalfWidth = min(worldPerPixel * 0.58, curRad * 3.8);
  let halfWidth = max(curRad * 1.06, minHalfWidth);
  // Track true physical pixel width ratio in strandInfo.y for sub-pixel shading AA (cylN & specular AA)
  let pixelRatio = clamp(curRad / max(worldPerPixel, 1e-7), 0.0, 1.0);

  let finalPos = curPos + right * (side * halfWidth);
  let fiberSeed = fract(f32(childIdx) * 0.61803399 + sp1.surfNormalFly.w);
  // flyawayKey supplies a stable per-strand key; thinning is deterministic and needs no re-solve.
  let strayCut = 1.0 - u.facialLookDev.y;
  if (fiberSeed < strayCut) {
    out.clipPos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    return out;
  }

  // Sample shadow map at TRUE physical centerline curPos (camera-distance invariant!)
  let lp = u.lightViewProj * vec4<f32>(curPos, 1.0);
  let lightUv = vec2<f32>(lp.x * 0.5 + 0.5, 0.5 - lp.y * 0.5);

  out.clipPos = u.viewProj * vec4<f32>(finalPos, 1.0);
  out.worldPos = curPos;
  out.tangent = tangent;
  out.surfNormal = mix(sp1.surfNormalFly.xyz, sp2.surfNormalFly.xyz, t);
  out.sourceColor = mix(sp1.colorAo.rgb, sp2.colorAo.rgb, t);
  out.attrs = vec4<f32>(
    mix(sp1.aux.x, sp2.aux.x, t),
    mix(sp1.colorAo.a, sp2.colorAo.a, t),
    mix(sp1.aux.y, sp2.aux.y, t),
    mix(sp1.aux.z, sp2.aux.z, t),
  );
  out.strandInfo = vec4<f32>(side, pixelRatio, fiberSeed, arc);
  out.lightPos = vec3<f32>(lightUv, lp.z);
  return out;
}

fn srgbEncode(c: vec3<f32>) -> vec3<f32> {
  let lo = c * 12.92;
  let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
  return select(hi, lo, c <= vec3<f32>(0.0031308));
}

// Blender 5.3 AgX Filmic Tonemapping (Benjamin Wrensch / Troy Sobotka approximation)
// Preserves silky sapphire/royal blues and warm champagne highlights with zero plastic cyan clipping.
fn agxDefaultContrastApprox(x: vec3<f32>) -> vec3<f32> {
  let x2 = x * x;
  let x4 = x2 * x2;
  return 15.5 * x4 * x2
       - 40.14 * x4 * x
       + 31.96 * x4
       - 6.868 * x2 * x
       + 0.4298 * x2
       + 0.1191 * x
       - 0.00232;
}

fn agxToneMap(col: vec3<f32>) -> vec3<f32> {
  let agxMat = mat3x3<f32>(
    vec3<f32>(0.842479062253094,  0.0423282422610123, 0.0423756549057051),
    vec3<f32>(0.0784335999999992, 0.878468636469772,  0.0784336),
    vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104)
  );
  let agxInv = mat3x3<f32>(
    vec3<f32>( 1.19687900512017,   -0.0528968517574562, -0.0529716355144438),
    vec3<f32>(-0.0980208811401368,  1.15190312990417,   -0.0980434501171241),
    vec3<f32>(-0.0990297440797205, -0.0989611768448433,  1.15107367264116)
  );
  var v = agxMat * max(col, vec3<f32>(1e-6));
  // Log2 encoding [-12.47393, 4.026069]
  v = clamp(log2(v), vec3<f32>(-12.47393), vec3<f32>(4.026069));
  v = (v - vec3<f32>(-12.47393)) / (4.026069 - (-12.47393));
  v = agxDefaultContrastApprox(v);
  v = agxInv * v;
  // Punchy subtle contrast lift matching Blender AgX Punchy feel
  let luma = dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
  let punchy = pow(max(v, vec3<f32>(0.0)), vec3<f32>(1.14));
  return clamp(mix(vec3<f32>(luma), punchy, 1.12), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn evalBaseAlbedo(in: VsOut) -> vec3<f32> {
  let mode = i32(round(u.lightDir.w));
  let ombre = clamp(in.attrs.x, 0.0, 1.0);
  let seed = in.strandInfo.z;
  let seed2 = fract(seed * 11.718 + 0.39);
  // Ultra-silky per-strand melanin variation (±4% avoids high-frequency pixel static across dense locks)
  let lumGrain = 0.96 + 0.08 * seed2;
  let hueTint = mix(vec3<f32>(0.99, 0.995, 1.008), vec3<f32>(1.008, 1.00, 0.99), seed);

  if (mode == 1) {
    let rootC = vec3<f32>(0.009, 0.0055, 0.0045);
    let midC  = vec3<f32>(0.036, 0.017, 0.011);
    let tipC  = vec3<f32>(0.165, 0.075, 0.026);
    let c = select(mix(midC, tipC, (ombre - 0.5) * 2.0), mix(rootC, midC, ombre * 2.0), ombre < 0.5);
    let amberHighlight = select(1.0, 1.55, seed > 0.84);
    return c * lumGrain * amberHighlight;
  }
  if (mode == 2) {
    // Rich warm honey-to-champagne gold (silky luminous look under AgX)
    let rootC = vec3<f32>(0.24, 0.125, 0.042);
    let midC  = vec3<f32>(0.58, 0.375, 0.145);
    let tipC  = vec3<f32>(0.88, 0.675, 0.355);
    let c = select(mix(midC, tipC, (ombre - 0.5) * 2.0), mix(rootC, midC, ombre * 2.0), ombre < 0.5);
    return c * (0.78 + 0.44 * seed2) * hueTint;
  }
  if (mode == 3) {
    let c = select(
      mix(u.midColor.rgb, u.tipColor.rgb, (ombre - 0.5) * 2.0),
      mix(u.rootColor.rgb, u.midColor.rgb, ombre * 2.0),
      ombre < 0.5
    );
    return c * lumGrain;
  }
  if (mode == 4) {
    let rootC = vec3<f32>(0.008, 0.022, 0.118);
    let midC  = vec3<f32>(0.026, 0.078, 0.365);
    let cyanC = vec3<f32>(0.235, 0.545, 0.905);
    let iceC  = vec3<f32>(0.56, 0.82, 1.0);
    let shift = (seed - 0.5) * 0.07;
    let p = clamp(ombre + shift, 0.0, 1.0);
    let midF = smootherstep(0.0, 0.56, p);
    let endF = smootherstep(0.70, 0.92, p);
    let flash = smootherstep(0.90, 1.0, p) * seed;
    let tipC = mix(cyanC, iceC, flash);
    let base = mix(mix(rootC, midC, midF), tipC, endF);
    return base * (0.80 + 0.36 * seed2);
  }
  // Source texture color: dual luminance + chromaticity (hue) contamination healer!
  // Automatically cleans AI-baked texture leaks (skin/tan/brown neck shadows, white background/collar leaks,
  // and black UV seams) back into the model's true median hair color family while preserving authentic shading & ombre.
  let refCol = max(u.midColor.rgb, vec3<f32>(0.003));
  let refLum = dot(refCol, vec3<f32>(0.2126, 0.7152, 0.0722));
  let refMax = max(refCol.r, max(refCol.g, refCol.b));
  let refMin = min(refCol.r, min(refCol.g, refCol.b));
  let refSat = (refMax - refMin) / max(refMax, 1e-4);

  let srcCol = max(in.sourceColor, vec3<f32>(0.003));
  let srcLum = dot(srcCol, vec3<f32>(0.2126, 0.7152, 0.0722));
  let hueCos = dot(normalize(srcCol), normalize(refCol));

  let darkOutlier = smoothstep(0.08, 0.18, refLum) * smoothstep(refLum * 0.30, refLum * 0.08, srcLum);
  let hueOutlier = smoothstep(0.28, 0.55, refSat) * smoothstep(0.945, 0.83, hueCos);
  let cleanMask = clamp(max(darkOutlier, hueOutlier), 0.0, 1.0);

  let relLum = clamp(srcLum / max(refLum, 0.02), 0.42, 1.45);
  let healedCol = refCol * mix(relLum, 0.62, darkOutlier);
  let cleanSrc = mix(srcCol, healedCol, cleanMask);
  let richSrc = pow(max(cleanSrc, vec3<f32>(0.003)), vec3<f32>(1.12));
  let luma = dot(richSrc, vec3<f32>(0.2126, 0.7152, 0.0722));
  let whiteGuard = 1.0 - smoothstep(0.82, 0.96, max(richSrc.r, max(richSrc.g, richSrc.b)));
  let contrast = 1.0 + u.facialLookDev.w * 0.8 * whiteGuard;
  let contrasted = max(vec3<f32>(0.0), vec3<f32>(luma) + (richSrc - vec3<f32>(luma)) * contrast);
  let macroLock = 1.0 + (seed2 - 0.5) * u.facialColor.x * 0.42 * whiteGuard;
  return contrasted * macroLock * (0.96 + 0.08 * seed2) * hueTint;
}

// Grade after source cleanup (or the selected dye) and before lighting. The
// reference luminance anchors contrast so black and blond hair retain their hue.
fn gradeHeadHair(base: vec3<f32>, seed: f32) -> vec3<f32> {
  if (all(u.headLook.yzw == vec3<f32>(0.5, 1.0, 0.25))) { return base; }
  let weights = vec3<f32>(0.2126, 0.7152, 0.0722);
  let lum = dot(base, weights);
  let pivot = select(0.18, dot(u.midColor.rgb, weights), u.lightDir.w == 0.0);
  let relativeLum = (lum - pivot) / max(lum + pivot, 0.003);
  let contrast = 1.0 + (u.headLook.y - 0.5) * 1.6 * relativeLum;
  // Use the preview's stable fiber key, not an index into the differently
  // ordered lossless export. At 0.25 the original melanin grain is unchanged.
  let grain = fract(seed * 11.718 + 0.39) - 0.5;
  let variation = 1.0 + (u.headLook.w - 0.25) * 0.32 * grain;
  let chroma = base - vec3<f32>(lum);
  let graded = max(vec3<f32>(0.0), vec3<f32>(lum) + chroma * u.headLook.z) * contrast * variation;
  let peak = max(base.r, max(base.g, base.b));
  return mix(graded, base, smoothstep(0.82, 0.98, peak));
}

fn evalCavityFactor(worldPos: vec3<f32>, viewDir: vec3<f32>, rear: f32, cheek: f32) -> f32 {
  if (u.midColor.w < 0.5) {
    return 1.0;
  }
  let front = u.frontDir.xyz;
  let lateral = vec3<f32>(-front.y, front.x, 0.0);
  let frontView = dot(viewDir, front);
  let sideView = dot(viewDir, lateral);
  let absSide = abs(sideView);

  let frontGate = smootherstep(0.80, 0.92, frontView);
  let frontShadow = frontGate * rear;

  let rel = worldPos - u.headCenterRad.xyz;
  let depth = dot(rel, front);
  let width = dot(rel, lateral);
  let signedWidth = width * sign(sideView);
  let screen = absSide * depth - frontView * signedWidth;
  let obliqueGate = smootherstep(0.20, 0.65, absSide) * smootherstep(0.05, 0.70, frontView);
  let cheekShadow = obliqueGate * cheek * smootherstep(0.15 * u.headCenterRad.w, -0.45 * u.headCenterRad.w, screen);

  let mask = clamp(max(frontShadow, cheekShadow), 0.0, 1.0);
  return mix(1.0, 0.30, mask);
}

// Smooth bilinear sub-texel shadow depth sample (eliminates integer-texel shadow moire & banding)
fn sampleShadowBilinear(uvTexel: vec2<f32>, maxCoord: i32, lightZ: f32, bias: f32, ndcToHeadRad: f32, strength: f32) -> vec2<f32> {
  let baseF = floor(uvTexel - vec2<f32>(0.5));
  let f = clamp(uvTexel - vec2<f32>(0.5) - baseF, vec2<f32>(0.0), vec2<f32>(1.0));
  let c00 = clamp(vec2<i32>(i32(baseF.x),     i32(baseF.y)),     vec2<i32>(0, 0), vec2<i32>(maxCoord, maxCoord));
  let c10 = clamp(vec2<i32>(i32(baseF.x) + 1, i32(baseF.y)),     vec2<i32>(0, 0), vec2<i32>(maxCoord, maxCoord));
  let c01 = clamp(vec2<i32>(i32(baseF.x),     i32(baseF.y) + 1), vec2<i32>(0, 0), vec2<i32>(maxCoord, maxCoord));
  let c11 = clamp(vec2<i32>(i32(baseF.x) + 1, i32(baseF.y) + 1), vec2<i32>(0, 0), vec2<i32>(maxCoord, maxCoord));

  let t00 = max(0.0, lightZ - bias - textureLoad(shadowMap, c00, 0)) * ndcToHeadRad;
  let t10 = max(0.0, lightZ - bias - textureLoad(shadowMap, c10, 0)) * ndcToHeadRad;
  let t01 = max(0.0, lightZ - bias - textureLoad(shadowMap, c01, 0)) * ndcToHeadRad;
  let t11 = max(0.0, lightZ - bias - textureLoad(shadowMap, c11, 0)) * ndcToHeadRad;

  let kDir = -3.8 * strength;
  let kSca = -1.45 * strength;
  let d0 = mix(exp(t00 * kDir), exp(t10 * kDir), f.x);
  let d1 = mix(exp(t01 * kDir), exp(t11 * kDir), f.x);
  let s0 = mix(exp(t00 * kSca), exp(t10 * kSca), f.x);
  let s1 = mix(exp(t01 * kSca), exp(t11 * kSca), f.x);
  return vec2<f32>(mix(d0, d1, f.y), mix(s0, s1, f.y));
}

// Smooth bilinear 4-tap rotated PCF Beer-Lambert optical thickness sampling from 2048^2 shadow map
fn sampleHairShadow(lightPos: vec3<f32>, strength: f32) -> vec2<f32> {
  if (strength <= 0.01) {
    return vec2<f32>(1.0, 1.0);
  }
  if (lightPos.x < 0.01 || lightPos.x > 0.99 || lightPos.y < 0.01 || lightPos.y > 0.99 || lightPos.z <= 0.0 || lightPos.z >= 1.0) {
    return vec2<f32>(1.0, 1.0);
  }
  let mapSize = u.shadowInfo.y;
  let maxCoord = i32(mapSize) - 1;
  let baseTexel = lightPos.xy * mapSize;
  let ndcToHeadRad = u.shadowInfo.x / max(u.shadowInfo.z, 0.02);
  let bias = 0.0048;

  let s0 = sampleShadowBilinear(baseTexel + vec2<f32>( 1.55,  0.65), maxCoord, lightPos.z, bias, ndcToHeadRad, strength);
  let s1 = sampleShadowBilinear(baseTexel + vec2<f32>(-1.55, -0.65), maxCoord, lightPos.z, bias, ndcToHeadRad, strength);
  let s2 = sampleShadowBilinear(baseTexel + vec2<f32>(-0.65,  1.55), maxCoord, lightPos.z, bias, ndcToHeadRad, strength);
  let s3 = sampleShadowBilinear(baseTexel + vec2<f32>( 0.65, -1.55), maxCoord, lightPos.z, bias, ndcToHeadRad, strength);
  return (s0 + s1 + s2 + s3) * 0.25;
}

fn gauss(x: f32, beta: f32) -> f32 {
  let inv = 1.0 / max(beta, 0.04);
  return exp(-0.5 * x * x * inv * inv) * inv * 0.3989423;
}

// Physical Marschner / Chiang hair reflectance: R (cuticle) + TT (backlit) + TRT (internal sheen)
struct HairEval {
  directSpec: vec3<f32>,
  transmission: vec3<f32>,
  diffuse: vec3<f32>,
};

fn evalMarschner(
  T: vec3<f32>,
  L: vec3<f32>,
  V: vec3<f32>,
  surfN: vec3<f32>,
  albedo: vec3<f32>,
  roughness: f32,
  fiberSeed: f32,
  cylN: f32,
) -> HairEval {
  let sinTL = clamp(dot(T, L), -0.998, 0.998);
  let sinTV = clamp(dot(T, V), -0.998, 0.998);
  let thetaL = asin(sinTL);
  let thetaV = asin(sinTV);
  let thetaH = 0.5 * (thetaL + thetaV);
  let thetaD = 0.5 * (thetaL - thetaV);
  let cosThetaD = cos(thetaD);

  let Lperp = L - T * sinTL;
  let Vperp = V - T * sinTV;
  let cosPhi = clamp(dot(Lperp, Vperp) / max(length(Lperp) * length(Vperp), 1e-4), -1.0, 1.0);
  let cosHalfPhi = sqrt(max(0.0, 0.5 + 0.5 * cosPhi));

  // Physical Schlick Fresnel for human hair cuticle (IOR = 1.55 -> F0 = 0.0465)
  let fresnel = 0.0465 + 0.9535 * pow(1.0 - clamp(cosThetaD * cosHalfPhi, 0.0, 1.0), 5.0);

  let seedShift = (fiberSeed - 0.5) * 0.014;
  let seedRough = roughness * (0.96 + 0.08 * fract(fiberSeed * 7.31));

  // 1. Primary Specular R (refined cuticle silk sheen — subtle hair-tinted Fresnel avoids chalky white washout on grey)
  let alphaR = -0.095 + seedShift;
  let betaR = max(0.11, seedRough * 0.46);
  let M_R = gauss(thetaH - alphaR, betaR);
  let N_R = 0.22 * cosHalfPhi;
  let tintR = mix(vec3<f32>(1.0), pow(max(albedo, vec3<f32>(0.005)), vec3<f32>(0.38)), 0.35);
  var specR = tintR * (M_R * N_R * (0.05 + 0.95 * fresnel) * 0.88);
  if (u.headMaterial.y > 0.0) { specR *= 1.0 + u.headMaterial.y; }

  // 2. Secondary Specular TRT (smooth internal silk glow — broad glint eliminates sub-pixel sparkle noise)
  let alphaTRT = 0.155 + seedShift * 1.05;
  let betaTRT = max(0.17, seedRough * 0.88);
  let M_TRT = gauss(thetaH - alphaTRT, betaTRT);
  // 0.32 reproduces the original azimuthal falloff; smoother fibers narrow it.
  var falloff = 9.0;
  if (u.headMaterial.x != 0.32) { falloff *= 0.32 / u.headMaterial.x; }
  let glint = exp(-falloff * abs(cosPhi - 0.86)) * (0.55 + 0.45 * fiberSeed);
  let N_TRT = 0.17 + 0.09 * glint;
  let tintTRT = pow(max(albedo, vec3<f32>(0.004)), vec3<f32>(0.84));
  let specTRT = tintTRT * (M_TRT * N_TRT * (1.0 - fresnel) * 1.85);

  // 3. Forward Backlit Transmission TT (luminous airy backlit hair halo)
  let alphaTT = 0.048 + seedShift * 0.5;
  let betaTT = max(0.10, seedRough * 0.52);
  let M_TT = gauss(thetaH - alphaTT, betaTT);
  let N_TT = exp(-3.65 * cosPhi - 3.98);
  let tintTT = pow(max(albedo, vec3<f32>(0.005)), vec3<f32>(0.55));
  let transTT = tintTT * (M_TT * N_TT * (1.0 - fresnel) * 1.45);

  // 4. Cylindrical + macro-normal Dual-Scattering diffuse (velvety 3D clump modeling)
  let cosTL = sqrt(max(0.0, 1.0 - sinTL * sinTL));
  let macroWrap = clamp(dot(surfN, L) * 0.56 + 0.44, 0.06, 1.0);
  let diff = albedo * (cosTL * macroWrap * (0.72 + 0.28 * cylN));

  return HairEval(specR + specTRT, transTT, diff);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  // Pure geometric 4x MSAA opaque strand shading (zero alphaToCoverage 2x2 screendoor dither noise!)
  let across = in.strandInfo.x;
  let pixelRatio = clamp(in.strandInfo.y, 0.0, 1.0);

  // Smoothly filter sub-pixel cylindrical normal contrast as strand approaches 1px (kills parallel-strand moire!)
  let rawCylN = sqrt(max(0.0, 1.0 - across * across));
  let cylN = mix(0.92, rawCylN, smoothstep(0.18, 0.85, pixelRatio));
  let T = normalize(in.tangent);
  let toCam = u.cameraPos.xyz - in.worldPos;
  let camDist = length(toCam);
  let V = toCam / max(camDist, 1e-4);
  let surfN = normalize(in.surfNormal + vec3<f32>(1e-6));

  let albedo = gradeHeadHair(evalBaseAlbedo(in), in.strandInfo.z);
  let ao = select(1.0, mix(0.24, 1.0, clamp(in.attrs.y, 0.0, 1.0)), u.rootColor.w > 0.5);
  let facialAo = mix(1.0, ao, u.facialLookDev.z);
  let cav = evalCavityFactor(in.worldPos, V, in.attrs.z, in.attrs.w);
  var shadeMask = facialAo * cav;
  if (u.headLook.x != 0.5) {
    shadeMask = pow(ao, 2.0 * u.headLook.x) * cav;
  }

  // Sub-pixel Specular AA: automatically broaden roughness when strands are <= 1px wide to eliminate pixel shimmer!
  let subpixelAa = (1.0 - smoothstep(0.15, 0.85, pixelRatio)) * 0.14;
  let distRatio = clamp((camDist / max(u.headCenterRad.w * 12.0, 0.5)) - 0.35, 0.0, 1.0);
  let roughness = clamp(u.fillLightDir.w + subpixelAa + distRatio * 0.12, 0.18, 0.68);
  let shadowStrength = u.rimLightDir.w;

  // Beer-Lambert directional self-shadowing & colored multiple scattering transmittance
  let shadow = sampleHairShadow(in.lightPos, shadowStrength);
  let directVis = shadow.x;
  let scatterVis = shadow.y;

  // Real-time 3D Volumetric Hair Self-AO (lock crevices + scalp contact + upper-hemisphere sky occlusion)
  let selfAoStrength = max(u.aoBoundsMin.w, 0.0);
  var omniVis = 1.0;
  var skyVis = 1.0;
  if (selfAoStrength > 0.001) {
    let aoSamplePos = in.worldPos + surfN * (u.aoBoundsInvSpan.w * 0.30);
    let aoUvw = clamp((aoSamplePos - u.aoBoundsMin.xyz) * u.aoBoundsInvSpan.xyz, vec3<f32>(0.01), vec3<f32>(0.99));
    let aoTex = textureSampleLevel(aoTex3D, aoSampler, aoUvw, 0.0);
    var rootContact = mix(0.58, 1.0, smootherstep(0.0, 0.15, in.strandInfo.w));
    if (u.headLook.x != 0.5) { rootContact = pow(rootContact, 2.0 * u.headLook.x); }
    omniVis = pow(clamp(aoTex.g * rootContact, 0.03, 1.0), selfAoStrength * 1.35);
    skyVis = pow(clamp(aoTex.b, 0.04, 1.0), selfAoStrength * 1.15);
  }

  let keyL = u.lightDir.xyz;
  let fillL = u.fillLightDir.xyz;
  let rimL = u.rimLightDir.xyz;

  // Evaluate physical Marschner BSDF for 3-point studio lighting
  let keyH = evalMarschner(T, keyL, V, surfN, albedo, roughness, in.strandInfo.z, cylN);
  let fillH = evalMarschner(T, fillL, V, surfN, albedo, roughness * 1.15, in.strandInfo.z, cylN);
  let rimH = evalMarschner(T, rimL, V, surfN, albedo, roughness, in.strandInfo.z, cylN);

  // Balanced studio exposure tuned for neutral grey cyclorama (preserves vivid hair chroma & shadow depth without AgX white-out)
  let keyCol = vec3<f32>(1.36, 1.30, 1.24);
  let fillCol = vec3<f32>(0.24, 0.28, 0.36);
  let rimCol = vec3<f32>(1.02, 0.98, 0.94);

  // Colored multi-bounce absorption tint: crevices deepen in rich hair hue instead of muddy grey
  let albPeak = max(albedo.r, max(albedo.g, albedo.b));
  let normHue = albedo / max(albPeak, 0.02);
  let richTint = mix(vec3<f32>(1.0), pow(max(normHue, vec3<f32>(0.02)), vec3<f32>(0.65)), 0.78);
  let aoChromaOmni = mix(richTint, vec3<f32>(1.0), omniVis);
  let aoChromaSky = mix(richTint, vec3<f32>(1.0), skyVis);

  // Colored Dual-Scattering bounce inside shadowed hair volume (rich velvety hue instead of flat plastic/grey)
  let deepScatterAlbedo = pow(max(albedo, vec3<f32>(0.004)), vec3<f32>(1.38));
  let multiScatter = deepScatterAlbedo * keyCol * (scatterVis * 0.34 * (0.36 + 0.64 * (1.0 - directVis)))
                   * aoChromaOmni * mix(0.28, 1.0, omniVis);

  // Soft studio hemisphere ambient (strongly modulated by 3D volumetric sky & crevice Self-AO)
  let hemi = 0.5 + 0.5 * surfN.z;
  let skyAmb = mix(vec3<f32>(0.045, 0.048, 0.060), vec3<f32>(0.105, 0.118, 0.145), hemi);
  let ambient = mix(deepScatterAlbedo, albedo, 0.35) * skyAmb
              * aoChromaSky * mix(0.14, 1.0, skyVis * (0.45 + 0.55 * omniVis));

  // Combine direct (Beer-Lambert shadowed + micro-crevice Self-AO) + multiple scattering + fill + backlit TT rim halo
  let keySpecAo = mix(0.22, 1.0, omniVis);
  let keyDiffAo = mix(0.42, 1.0, omniVis);
  let keyDirect = (keyH.diffuse * 0.88 * keyDiffAo + keyH.directSpec * 0.92 * keySpecAo) * keyCol * directVis
                + keyH.transmission * keyCol * scatterVis * 0.52 * mix(0.38, 1.0, omniVis);
  let fillTerm = (fillH.diffuse * 0.74 + fillH.directSpec * 0.22 * keySpecAo + fillH.transmission * 0.28)
               * fillCol * (0.50 + 0.50 * scatterVis) * aoChromaOmni * mix(0.14, 1.0, omniVis);
  let rimTerm = (rimH.transmission * 0.85 + rimH.directSpec * 0.42 * keySpecAo)
              * rimCol * (0.30 + 0.70 * scatterVis) * mix(0.22, 1.0, omniVis);

  var color = (keyDirect + multiScatter + fillTerm + rimTerm + ambient) * shadeMask;
  color = agxToneMap(color);
  color = srgbEncode(color);

  return vec4<f32>(color, 1.0);
}
