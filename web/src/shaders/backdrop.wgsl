// Subtle neutral studio radial vignette backdrop (mirrors Blender LookDev / Cycles studio)

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_backdrop(@builtin(vertex_index) idx: u32) -> VsOut {
  var p = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0),
  );
  var out: VsOut;
  out.pos = vec4<f32>(p[idx], 0.9999, 1.0);
  out.uv = p[idx] * 0.5 + 0.5;
  return out;
}

@fragment
fn fs_backdrop(in: VsOut) -> @location(0) vec4<f32> {
  // Subtle studio radial dome gradient: slightly lighter charcoal behind subject, deeper edges
  let centered = (in.uv - vec2<f32>(0.42, 0.54)) * vec2<f32>(1.15, 1.0);
  let r = clamp(length(centered), 0.0, 1.35);
  let glow = exp(-r * r * 1.8);
  let topGrad = smoothstep(0.0, 1.0, in.uv.y);
  let darkEdge = vec3<f32>(0.042, 0.046, 0.056);
  let midStudio = vec3<f32>(0.098, 0.106, 0.124);
  let col = mix(darkEdge, midStudio, glow * 0.85 + topGrad * 0.15);
  return vec4<f32>(col, 1.0);
}
