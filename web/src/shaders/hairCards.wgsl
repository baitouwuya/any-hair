// Cards v2. V0-first UVs; only the light projection needs WebGPU's framebuffer Y flip.
struct CardsUniforms {
  viewProj: mat4x4<f32>,
  lightViewProj: mat4x4<f32>,
  head: mat4x4<f32>,
  camera: vec4<f32>, // w = world units per metre
  key: vec4<f32>,    // w = material preset
  fill: vec4<f32>,   // w = roughness
  rim: vec4<f32>,    // w = shadow strength
  look: vec4<f32>,   // cutoff, normal strength, use alpha, guide count
  atlas: vec4<f32>,  // anime, has flow map, has attributes, light depth / skull radius
  rootColor: vec4<f32>,
  midColor: vec4<f32>,
  tipColor: vec4<f32>,
};
// info = guide, fractional station, hold, mode (0 broad, 1 local, 2 gathered).
struct SkinBind { info: vec4<f32>, restOffset: vec4<f32> };
struct GuidePoseStation { displacement: vec4<f32>, swing: vec4<f32> };
@group(0) @binding(0) var<uniform> u: CardsUniforms;
@group(0) @binding(1) var atlasSampler: sampler;
@group(0) @binding(2) var albedoAtlas: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> xpbdSkinBinds: array<SkinBind>;
@group(0) @binding(4) var<storage, read> guidePoseBuf: array<GuidePoseStation>;
@group(0) @binding(5) var<storage, read> lockResponse: array<f32>;
// Separate group: the depth attachment must never be bound for sampling in the caster pass.
@group(1) @binding(0) var normalFlowAtlas: texture_2d<f32>;
@group(1) @binding(1) var attrAtlas: texture_2d<f32>;
@group(1) @binding(2) var shadowTex: texture_depth_2d;

struct Vertex {
  @builtin(vertex_index) index: u32,
  @location(0) p: vec3<f32>,
  @location(1) n: vec3<f32>,
  @location(2) t: vec4<f32>,
  @location(3) uv: vec2<f32>,
  @location(4) color: vec4<f32>,
};
struct Varying {
  @builtin(position) @invariant clip: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) tangent: vec3<f32>,
  @location(3) @interpolate(flat) handedness: f32,
  @location(4) uv: vec2<f32>,
  @location(5) color: vec4<f32>,
};

fn quatRotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

// A whole material row has one station, hold and rotation. Blend the
// rotation first: mixing two rotated positions would shrink the ribbon.
const IDENTITY = vec4<f32>(0.0, 0.0, 0.0, 1.0);
struct CardMotion { delta: vec3<f32>, rotation: vec4<f32> };

fn cardMotion(sb: SkinBind, response: f32) -> CardMotion {
  let weight = response * (1.0 - clamp(sb.info.z, 0.0, 1.0));
  if (weight == 0.0) { return CardMotion(vec3<f32>(0.0), IDENTITY); }
  let base = u32(sb.info.x) * 17u;
  let knot = clamp(sb.info.y, 0.0, 15.0);
  var displacement: vec3<f32>;
  var swing = guidePoseBuf[base + 16u].swing;
  if (sb.info.w > 1.5) {
    // A gathered cross section can be much wider than a knot interval.
    // Use a cubic Bezier with zero displacement at the collar, half
    // the first third's travel for a gentle departure, and the live
    // tassel as its endpoint. The broad director filters local kinks.
    let t = knot / 15.0;
    let s = 1.0 - t;
    let upper = guidePoseBuf[base + 5u].displacement.xyz;
    let lower = guidePoseBuf[base + 10u].displacement.xyz;
    let tip = guidePoseBuf[base + 15u];
    displacement = 1.5 * s * s * t * upper + 3.0 * s * t * t * lower + t * t * t * tip.displacement.xyz;
    let end = select(tip.swing, -tip.swing, dot(swing, tip.swing) < 0.0);
    swing = normalize(s * s * IDENTITY + 2.0 * s * t * swing + t * t * end);
  } else {
    let lo = min(14u, u32(knot));
    let f = knot - f32(lo);
    let a = guidePoseBuf[base + lo];
    let b = guidePoseBuf[base + lo + 1u];
    displacement = mix(a.displacement.xyz, b.displacement.xyz, f);
    if (sb.info.w > 0.5) {
      swing = normalize(mix(a.swing, select(b.swing, -b.swing, dot(a.swing, b.swing) < 0.0), f));
    }
  }
  let q = normalize(mix(IDENTITY, select(swing, -swing, swing.w < 0.0), weight));
  let offset = sb.restOffset.xyz;
  let delta = weight * displacement + (quatRotate(q, offset) - offset);
  return CardMotion(delta, q);
}

// The strand solver emits head-relative poses. Apply H once, even for unbound vertices.
fn skin(v: Vertex, projection: mat4x4<f32>) -> Varying {
  let sb = xpbdSkinBinds[v.index];
  var motion = CardMotion(vec3<f32>(0.0), IDENTITY);
  if (sb.info.x >= 0.0 && sb.info.x < u.look.w) {
    motion = cardMotion(sb, lockResponse[u32(sb.info.x)]);
  }
  let world = u.head * vec4<f32>(v.p + motion.delta, 1.0);
  let n = u.head * vec4<f32>(quatRotate(motion.rotation, v.n), 0.0);
  let t = u.head * vec4<f32>(quatRotate(motion.rotation, v.t.xyz), 0.0);
  return Varying(projection * world, world.xyz, n.xyz, t.xyz, v.t.w, v.uv, v.color);
}

@vertex fn vs_cards(v: Vertex) -> Varying { return skin(v, u.viewProj); }
@vertex fn vs_cards_shadow(v: Vertex) -> Varying { return skin(v, u.lightViewProj); }

fn opacity(v: Varying) -> f32 {
  if (u.look.z < 0.5) { return 1.0; }
  return clamp(textureSample(albedoAtlas, atlasSampler, v.uv).a * v.color.a, 0.0, 1.0);
}

@fragment fn fs_cards_shadow(v: Varying) {
  if (opacity(v) < u.look.x) { discard; }
}

// A2C is a depth prepass with color writes masked off. Resolve opaque *samples*,
// not a second copy of the coverage alpha, into the transparent studio canvas.
@fragment fn fs_a2c(v: Varying) -> @location(0) vec4<f32> {
  let alpha = opacity(v);
  // A minimum ramp keeps a slowly fading tip soft even under magnification.
  let width = min(max(fwidth(alpha), 0.14), 2.0 * min(u.look.x, 1.0 - u.look.x));
  let coverage = clamp((alpha - u.look.x) / max(width, 0.0001) + 0.5, 0.0, 1.0);
  return vec4<f32>(0.0, 0.0, 0.0, coverage);
}

fn unit(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
  let q = dot(v, v);
  return select(fallback, v * inverseSqrt(max(q, 1e-14)), q > 1e-14);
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

fn fiber_lobe(t: vec3<f32>, n: vec3<f32>, h: vec3<f32>, shift: f32, power: f32) -> f32 {
  let d = dot(unit(t + n * shift, t), h);
  return pow(sqrt(max(0.0, 1.0 - d * d)), power);
}

// Same rotated, bilinear Beer-Lambert PCF as hair.wgsl. Depth is already in [0,1].
fn transmission(pixel: vec2<i32>, z: f32) -> vec2<f32> {
  let thickness = max(0.0, z - 0.0048 - textureLoad(shadowTex, pixel, 0)) * u.atlas.w;
  return exp(vec2<f32>(-3.8, -1.45) * (u.rim.w * thickness));
}
fn pcf(texel: vec2<f32>, z: f32) -> vec2<f32> {
  let b = vec2<i32>(floor(texel));
  let f = fract(texel);
  return mix(mix(transmission(b, z), transmission(b + vec2<i32>(1, 0), z), f.x),
             mix(transmission(b + vec2<i32>(0, 1), z), transmission(b + vec2<i32>(1), z), f.x), f.y);
}
fn sampleHairShadow(world: vec3<f32>) -> vec2<f32> {
  let lp = u.lightViewProj * vec4<f32>(world, 1.0);
  let uv = vec2<f32>(lp.x * 0.5 + 0.5, 0.5 - lp.y * 0.5);
  if (u.rim.w <= 0.01 || any(uv < vec2<f32>(0.01)) || any(uv > vec2<f32>(0.99)) || lp.z <= 0.0 || lp.z >= 1.0) {
    return vec2<f32>(1.0);
  }
  let t = uv * vec2<f32>(textureDimensions(shadowTex)) - 0.5;
  let a = vec2<f32>(1.55, 0.65);
  let b = vec2<f32>(-0.65, 1.55);
  return 0.25 * (pcf(t + a, lp.z) + pcf(t - a, lp.z) + pcf(t + b, lp.z) + pcf(t - b, lp.z));
}

fn pigment(source: vec3<f32>, v: f32) -> vec3<f32> {
  var root = u.rootColor.rgb;
  var mid = u.midColor.rgb;
  var tip = u.tipColor.rgb;
  switch i32(u.key.w) {
    case 1: {
      root = vec3<f32>(0.009, 0.0055, 0.0045);
      mid = vec3<f32>(0.036, 0.017, 0.011);
      tip = vec3<f32>(0.165, 0.075, 0.026);
    }
    case 2: {
      root = vec3<f32>(0.24, 0.125, 0.042);
      mid = vec3<f32>(0.58, 0.375, 0.145);
      tip = vec3<f32>(0.88, 0.675, 0.355);
    }
    case 3: {} // Custom three-stop ombre, already in linear space.
    case 4: {
      root = vec3<f32>(0.008, 0.022, 0.118);
      mid = vec3<f32>(0.026, 0.078, 0.365);
      tip = mix(vec3<f32>(0.235, 0.545, 0.905), vec3<f32>(0.56, 0.82, 1.0), smoothstep(0.9, 1.0, v));
      return mix(mix(root, mid, smoothstep(0.0, 0.56, v)), tip, smoothstep(0.70, 0.92, v));
    }
    default: { return source; }
  }
  return select(mix(root, mid, 2.0 * v), mix(mid, tip, 2.0 * v - 1.0), v > 0.5);
}

fn shade(v: Varying, front: bool, tex: vec4<f32>) -> vec3<f32> {
  let nf = textureSample(normalFlowAtlas, atlasSampler, v.uv);
  let attr = textureSample(attrAtlas, atlasSampler, v.uv);
  let localV = clamp(select(v.uv.y, attr.g, u.atlas.z > 0.5), 0.0, 1.0);
  let roots = mix(0.52, 1.0, smoothstep(0.0, 0.24, localV));
  let depth = mix(1.0, mix(0.57, 1.04, attr.b), u.atlas.z * attr.a);
  let variation = 1.0 + (attr.r - 0.5) * 0.08 * u.atlas.z * attr.a;
  let albedo = max(pigment(v.color.rgb, localV), vec3<f32>(0.0))
             * mix(tex.rgb, vec3<f32>(1.0), u.atlas.x) * (variation * depth * roots);
  let side = select(-1.0, 1.0, front);
  let n = unit(v.normal, vec3<f32>(0.0, 0.0, 1.0)) * side;
  let axis = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.z) > 0.9);
  let t = unit(v.tangent * side - n * dot(n, v.tangent * side), normalize(cross(axis, n)));
  // Reverse the entire perturbed normal on backfaces, not just its geometric Z term.
  let b = cross(n, t) * (v.handedness * side);
  let nm = nf.rgb * 2.0 - 1.0;
  let normal = unit((t * nm.x + b * nm.y) * u.look.y + n * nm.z, n);
  let angle = nf.a * 6.283185307;
  let flow = select(b, t * cos(angle) + b * sin(angle), u.atlas.y > 0.5 && u.atlas.x < 0.5);
  let fiber = unit(flow - normal * dot(normal, flow), b);
  let view = unit(u.camera.xyz - v.world, n);
  let halfDir = unit(u.key.xyz + view, normal);
  let shadow = sampleHairShadow(v.world);
  let power = mix(144.0, 12.0, u.fill.w);
  let ndl = dot(normal, u.key.xyz);
  let diffuse = mix(max(0.0, ndl), length(cross(fiber, u.key.xyz)), 0.34);
  let primary = fiber_lobe(fiber, normal, halfDir, -0.12, power);
  let secondary = fiber_lobe(fiber, normal, halfDir, 0.21, 0.42 * power);
  let spec = (vec3<f32>(0.11 * primary) + sqrt(albedo) * (0.19 * secondary)) * smoothstep(-0.12, 0.65, ndl);
  let keyCol = vec3<f32>(1.36, 1.30, 1.24);
  let direct = (albedo * (0.88 * diffuse) + spec * roots) * keyCol * shadow.x;
  let deepScatterAlbedo = pow(max(albedo, vec3<f32>(0.004)), vec3<f32>(1.38));
  let bounce = deepScatterAlbedo * keyCol * (shadow.y * 0.34 * (1.0 - 0.64 * shadow.x));
  let ambient = mix(deepScatterAlbedo, albedo, 0.35) * mix(vec3<f32>(0.045, 0.048, 0.060),
      vec3<f32>(0.105, 0.118, 0.145), 0.5 + 0.5 * normal.z);
  let fill = albedo * vec3<f32>(0.24, 0.28, 0.36) * max(0.0, dot(normal, u.fill.xyz));
  let rim = pow(1.0 - clamp(dot(normal, view), 0.0, 1.0), 2.0) * max(0.0, -dot(u.rim.xyz, view));
  let backlit = sqrt(albedo) * vec3<f32>(1.0, 0.80, 0.62) * (0.42 * rim + 0.13 * max(0.0, -ndl) * shadow.y);
  return srgbEncode(agxToneMap(direct + ambient + bounce + fill + backlit));
}

@fragment fn fs_opaque(v: Varying, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
  return vec4<f32>(shade(v, front, textureSample(albedoAtlas, atlasSampler, v.uv)), 1.0);
}

@fragment fn fs_mask(v: Varying, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
  let tex = textureSample(albedoAtlas, atlasSampler, v.uv);
  if (tex.a * v.color.a < u.look.x) { discard; }
  return vec4<f32>(shade(v, front, tex), 1.0);
}

@fragment fn fs_core(v: Varying, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
  let tex = textureSample(albedoAtlas, atlasSampler, v.uv);
  if (tex.a * v.color.a < 0.98) { discard; }
  return vec4<f32>(shade(v, front, tex), 1.0);
}

@fragment fn fs_fringe(v: Varying, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
  let tex = textureSample(albedoAtlas, atlasSampler, v.uv);
  let alpha = tex.a * v.color.a;
  if (alpha >= 0.98 || alpha < 1.0 / 255.0) { discard; }
  return vec4<f32>(shade(v, front, tex) * alpha, alpha);
}

// One workgroup per guide, including all its layers. The compute and draw
// bindings alias the response buffer in separate passes. The vertex buffer
// is the same 64-byte record used by vs_cards, with position in its first xyz.
@group(0) @binding(6) var<storage, read_write> responseOut: array<f32>;
@group(0) @binding(7) var<storage, read> lockTriangles: array<u32>;
@group(0) @binding(8) var<storage, read> restVertices: array<vec4<f32>>;
var<workgroup> peak: atomic<u32>;
var<workgroup> demand: f32;

fn triangleDemand(i: u32, response: f32) -> f32 {
  let a = lockTriangles[i];
  let b = lockTriangles[i + 1u];
  let c = lockTriangles[i + 2u];
  let ma = cardMotion(xpbdSkinBinds[a], response);
  let mb = cardMotion(xpbdSkinBinds[b], response);
  let mc = cardMotion(xpbdSkinBinds[c], response);
  let ab = restVertices[4u * b].xyz - restVertices[4u * a].xyz;
  let ac = restVertices[4u * c].xyz - restVertices[4u * a].xyz;
  let x = ab + (mb.delta - ma.delta);
  let y = ac + (mc.delta - ma.delta);
  let face = cross(ab, ac);
  let areaSq = dot(face, face);
  if (areaSq == 0.0) { return 0.0; }
  let lengths = vec3<f32>(length(ab), length(ac), length(ac - ab));
  let strain = abs(vec3<f32>(length(x), length(y), length(y - x)) / lengths - 1.0);
  // Test orientation against the transported rest normal, not a fixed world axis.
  let qb = select(mb.rotation, -mb.rotation, dot(ma.rotation, mb.rotation) < 0.0);
  let qc = select(mc.rotation, -mc.rotation, dot(ma.rotation, mc.rotation) < 0.0);
  let q = normalize(ma.rotation + qb + qc);
  let det = dot(cross(x, y), quatRotate(q, face)) / areaSq;
  // Overlapping lobes expose gaps well before a single strip would fold.
  // The entire rope shares this stricter bound and one response.
  let limit = select(0.32, 0.10, xpbdSkinBinds[a].info.w > 1.5);
  return max(max(strain.x, max(strain.y, strain.z)) / limit, (1.0 - det) / 0.8);
}

@compute @workgroup_size(32)
fn limit_cards(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let guide = group.x;
  let end = lockTriangles[guide + 1u];
  var response = 1.0;
  for (var attempt = 0u; attempt < 5u; attempt++) {
    if (lane == 0u) { atomicStore(&peak, 0u); }
    workgroupBarrier();
    var worst = 0.0;
    for (var i = lockTriangles[guide] + 3u * lane; i < end; i += 96u) {
      worst = max(worst, triangleDemand(i, response));
    }
    // Unsigned bit order is float order for non-negative values.
    atomicMax(&peak, bitcast<u32>(worst));
    workgroupBarrier();
    if (lane == 0u) { demand = bitcast<f32>(atomicLoad(&peak)); }
    let load = workgroupUniformLoad(&demand);
    // Ease in before the ceiling and recheck the actual nonlinear rotation.
    if (load <= select(1.0, 0.75, attempt == 0u)) { break; }
    response /= 1.0 + (load - 0.75);
    if (attempt == 4u) { response = 0.0; }
  }
  if (lane == 0u) { responseOut[guide] = response; }
}
