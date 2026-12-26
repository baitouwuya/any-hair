#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "gpu_surface_accel.hpp"

#if defined(_WIN32) && !defined(__EMSCRIPTEN__)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include "precision_internal.hpp"
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <type_traits>

namespace mtg {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

template <class T>
struct ComPtr {
    T *ptr{};
    ComPtr() = default;
    ~ComPtr() { reset(); }
    ComPtr(const ComPtr &) = delete;
    ComPtr &operator=(const ComPtr &) = delete;
    ComPtr(ComPtr &&o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
    ComPtr &operator=(ComPtr &&o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            o.ptr = nullptr;
        }
        return *this;
    }
    void reset(T *p = nullptr) noexcept {
        if (ptr)
            ptr->Release();
        ptr = p;
    }
    T *get() const noexcept { return ptr; }
    T *operator->() const noexcept { return ptr; }
    T **put() noexcept {
        reset();
        return &ptr;
    }
    explicit operator bool() const noexcept { return ptr != nullptr; }
};

struct alignas(16) GpuBvhTri {
    float v0x, v0y, v0z;
    std::uint32_t face;
    float e1x, e1y, e1z, n2;
    float e2x, e2y, e2z;
    std::int32_t component;
    float nx, ny, nz;
    std::uint32_t check_shape;
};

// Only elide the shader's degeneracy test well outside the rounding band.
// Thin triangles and extreme scales still use the exact shader expression.
std::uint32_t check_triangle_shape(Vec3f e1, Vec3f e2, float n2) {
    constexpr float eps = 8.f * std::numeric_limits<float>::epsilon();
    const float a = precision_detail::dot(e1, e1), b = precision_detail::dot(e2, e2);
    return !(a > 1e-12f && a < 1e12f && b > 1e-12f && b < 1e12f &&
             n2 > 2.f * eps * eps * a * b);
}

constexpr std::size_t kMaxGpuPartKnots = 64;

struct alignas(16) GpuEnvelopeConstants {
    float ext_root_min[3];
    std::uint32_t ext_node_count;
    float ext_root_max[3];
    std::uint32_t cav_node_count;
    std::uint32_t curve_base;
    std::uint32_t curve_count;
    std::uint32_t padding[2];
    float head_center[3];
    float skull_radius;
    float mm;
    float part_z_lo_pad;
    std::uint32_t part_knot_count;
    std::uint32_t max_passes;
    float part_knots[kMaxGpuPartKnots][4]; // x, y, z, 0
};

static_assert(sizeof(Bvh4Node) == 128 && alignof(Bvh4Node) == 16);
static_assert(sizeof(GpuBvhTri) == 64 && alignof(GpuBvhTri) == 16);
static_assert(sizeof(GpuEnvelopeConstants) == 1104 && alignof(GpuEnvelopeConstants) == 16);

constexpr const char *kCommonBvhHlsl = R"HLSL(
struct Bvh4Node {
    float4 min_x;
    float4 min_y;
    float4 min_z;
    float4 max_x;
    float4 max_y;
    float4 max_z;
    uint4 child;
    uint4 count;
};

struct BvhTri {
    float3 v0;
    uint face;
    float3 e1;
    float n2;
    float3 e2;
    int component;
    float3 normal;
    uint check_shape;
};

cbuffer EnvelopeCB : register(b0) {
    float3 g_ext_root_min;
    uint g_ext_node_count;
    float3 g_ext_root_max;
    uint g_cav_node_count;
    uint g_curve_base;
    uint g_curve_count;
    uint2 g_padding;
    float3 g_head_center;
    float g_skull_radius;
    float g_mm;
    float g_part_z_lo_pad;
    uint g_part_knot_count;
    uint g_max_passes;
    float4 g_part_knots[64];
};

StructuredBuffer<Bvh4Node> g_ext_nodes : register(t0);
StructuredBuffer<BvhTri> g_ext_tris : register(t1);
StructuredBuffer<Bvh4Node> g_cav_nodes : register(t2);
StructuredBuffer<BvhTri> g_cav_tris : register(t3);

// Private to a shader invocation. Curve kernels reduce these bits across lanes.
static uint traversal_flags = 0u;
static const uint STACK_CAPACITY = 48u;

// Traversals never nest. Each curve lane reuses one depth-major stack
// for every nearest and ray call. Scalar kernels keep private stacks.
static uint bvh_lane;
#ifdef CURVE_BVH
groupshared uint bvh_slots[STACK_CAPACITY * 32];
groupshared float bvh_distances[STACK_CAPACITY * 32];
#define SLOT(i) bvh_slots[(i) * 32u + bvh_lane]
#define DIST(i) bvh_distances[(i) * 32u + bvh_lane]
#else
static uint bvh_slots[STACK_CAPACITY];
static float bvh_distances[STACK_CAPACITY];
#define SLOT(i) bvh_slots[i]
#define DIST(i) bvh_distances[i]
#endif

bool stack_fits(Bvh4Node n, bool4 live, uint top, uint nhit) {
    if (top + nhit > STACK_CAPACITY || any(live && (n.count > 31u || n.child > 0x07ffffffu))) {
        traversal_flags |= TRAVERSAL_OVERFLOW;
        return false;
    }
    return true;
}

float3 closest_weights_edges(float3 a, float3 ab, float3 ac, float3 p) {
    float3 ap = p - a;
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f)
        return float3(1.0f, 0.0f, 0.0f);
    float3 bp = ap - ab;
    float d3 = dot(ab, bp);
    float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3)
        return float3(0.0f, 1.0f, 0.0f);
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / (d1 - d3);
        return float3(1.0f - v, v, 0.0f);
    }
    float3 cp = ap - ac;
    float d5 = dot(ab, cp);
    float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6)
        return float3(0.0f, 0.0f, 1.0f);
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / (d2 - d6);
        return float3(1.0f - w, 0.0f, w);
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && d4 >= d3 && d5 >= d6) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return float3(0.0f, 1.0f - w, w);
    }
    float inv = 1.0f / (va + vb + vc);
    float v = vb * inv;
    float w = vc * inv;
    return float3(1.0f - v - w, v, w);
}

float box_dist2(float3 bmin, float3 bmax, float3 p) {
    float3 d = max(max(bmin - p, p - bmax), float3(0.0f, 0.0f, 0.0f));
    return dot(d, d);
}

// Stable adjacent swaps keep the original lane order for equal distances.
void order_pair(inout uint2 a, inout uint2 b) {
    bool exchange = a.y > b.y;
    uint2 tmp = a;
    a = exchange ? b : a;
    b = exchange ? tmp : b;
}

bool nearest_filtered(float3 p, float reach, int component, bool any_hit,
                                 out float3 hit_pos, out float3 hit_normal, out float out_dist, out int best_face) {
    best_face = -1;
    hit_pos = float3(0.0f, 0.0f, 0.0f);
    hit_normal = float3(0.0f, 0.0f, 0.0f);
    out_dist = 0.0f;
    if (!(reach >= 0.0f) || g_ext_node_count == 0u)
        return false;
    float limit = reach * reach;
    float root_d = box_dist2(g_ext_root_min, g_ext_root_max, p);
    if (root_d > limit || isnan(root_d) || isinf(root_d))
        return false;

    uint top = 1u;
    SLOT(0) = 0u;
    DIST(0) = root_d;
    [loop]
    while (top > 0u) {
        --top;
        uint slot = SLOT(top);
        uint e_idx = slot >> 5;
        uint e_cnt = slot & 31u;
        float e_dist = DIST(top);
        if (e_dist > limit)
            continue;
        if (e_cnt > 0u) {
            for (uint tj = 0u; tj < e_cnt; ++tj) {
                BvhTri tri = g_ext_tris[e_idx + tj];
                if (component >= 0 && tri.component != component)
                    continue;
                float3 w = closest_weights_edges(tri.v0, tri.e1, tri.e2, p);
                float3 hp = tri.v0 + tri.e1 * w.y + tri.e2 * w.z;
                float3 diff = hp - p;
                float d = dot(diff, diff);
                if (any_hit && d <= limit)
                    return true;
                int f = (int)tri.face;
                if (d < limit || (d == limit && (best_face < 0 || f < best_face))) {
                    limit = d;
                    best_face = f;
                    hit_pos = hp;
                    hit_normal = tri.normal;
                }
            }
            continue;
        }
        Bvh4Node n = g_ext_nodes[e_idx];
        float4 dx = max(max(n.min_x - p.x, p.x - n.max_x), float4(0.0f, 0.0f, 0.0f, 0.0f));
        float4 dy = max(max(n.min_y - p.y, p.y - n.max_y), float4(0.0f, 0.0f, 0.0f, 0.0f));
        float4 dz = max(max(n.min_z - p.z, p.z - n.max_z), float4(0.0f, 0.0f, 0.0f, 0.0f));
        float4 d2v = dx * dx + dy * dy + dz * dz;

        bool4 live = n.child != 0xffffffffu && d2v <= limit;
        uint4 packed = (n.child << 5) | n.count;
        // Nonnegative floats sort by their bits. Missing children follow +inf.
        uint4 key = live ? asuint(d2v) : 0xffffffffu;
        uint2 a = uint2(packed.x, key.x), b = uint2(packed.y, key.y);
        uint2 c = uint2(packed.z, key.z), d = uint2(packed.w, key.w);
        order_pair(a, b); order_pair(c, d);
        order_pair(b, c);
        order_pair(a, b); order_pair(c, d);
        order_pair(b, c);
        uint nhit = uint(live.x) + uint(live.y) + uint(live.z) + uint(live.w);
        if (!stack_fits(n, live, top, nhit))
            return false;
        if (nhit >= 4u) { SLOT(top) = d.x; DIST(top) = asfloat(d.y); ++top; }
        if (nhit >= 3u) { SLOT(top) = c.x; DIST(top) = asfloat(c.y); ++top; }
        if (nhit >= 2u) { SLOT(top) = b.x; DIST(top) = asfloat(b.y); ++top; }
        if (nhit >= 1u) { SLOT(top) = a.x; DIST(top) = asfloat(a.y); ++top; }
    }
    if (best_face >= 0) {
        out_dist = sqrt(max(limit, 0.0f));
        return true;
    }
    return false;
}

bool nearest_exterior_gpu(float3 p, float reach, out float3 hp, out float3 hn, out float dist) {
    int face;
    return nearest_filtered(p, reach, -1, false, hp, hn, dist, face);
}

void clip_slab(float4 lower, float4 upper, float origin, float inv_d, inout float4 lo, inout float4 hi) {
    if (inv_d == 0.0f) {
        // A parallel ray on either slab boundary is inside for its entire length.
        hi = (origin < lower || origin > upper) ? -1.0f : hi;
        return;
    }
    float4 t0 = (lower - origin) * inv_d;
    float4 t1 = (upper - origin) * inv_d;
    lo = max(lo, min(t0, t1));
    hi = min(hi, max(t0, t1));
}

// The acceptance bounds are the CPU ray_cast/ray_any_hit bounds. The
// uncertainty band only requests exact replay, never expands the triangle.
bool ray_triangle(BvhTri tri, float3 orig, float3 dir, float limit, out float3 tuv) {
    tuv = 0.0f;
    const float eps = 8.0f * 1.192092896e-7f;
    float3 h = cross(dir, tri.e2);
    float det = dot(tri.e1, h);
    float det2 = det * det;
    [branch]
    if (tri.check_shape != 0u) {
        if (tri.n2 <= eps * eps * dot(tri.e1, tri.e1) * dot(tri.e2, tri.e2))
            traversal_flags |= RAY_AMBIGUOUS;
    }
    if (det2 <= eps * eps * tri.n2)
        traversal_flags |= RAY_AMBIGUOUS;
    if (det2 <= 1e-18f * tri.n2)
        return false;
    float inv_det = 1.0f / det;
    float3 s = orig - tri.v0;
    float u = dot(s, h) * inv_det;
    float3 q = cross(s, tri.e1);
    float v = dot(dir, q) * inv_det;
    float t = dot(tri.e2, q) * inv_det;
    if (!all(isfinite(float3(t, u, v)))) {
        traversal_flags |= RAY_AMBIGUOUS;
        return false;
    }
    float edge = min(min(u, v), 1.0f - (u + v));
    [branch]
    if (edge < -eps)
        return false;
    float endpoint = min(t, limit - t);
    // 2 * max(abs(s)) bounds length(s) with room for rounding. Retain
    // the full test at extreme scales where dot(s,s) could overflow.
    float extent = max(abs(s.x), max(abs(s.y), abs(s.z)));
    float bound = eps * max(limit, 2.0f * extent);
    [branch]
    if (endpoint <= bound || extent >= 1e19f) {
        if (endpoint < -bound && extent < 1e19f)
            return false;
        float tol = eps * max(limit, length(s));
        if (endpoint >= -tol && (edge <= eps || endpoint <= tol))
            traversal_flags |= RAY_AMBIGUOUS;
    } else if (edge <= eps) {
        traversal_flags |= RAY_AMBIGUOUS;
    }
    tuv = float3(t, u, v);
    return u >= 0.0f && u <= 1.0f && v >= 0.0f && u + v <= 1.0f && t >= 0.0f && t <= limit;
}

struct RayHit {
    float3 tuv;
    float3 normal;
    int face;
};

// Literal modes let FXC strip the unused tree and hit payload.
bool trace_ray(float3 orig, float3 dir, float limit, bool cavity, bool any_hit, out RayHit hit) {
    hit.tuv = 0.0f;
    hit.normal = 0.0f;
    hit.face = -1;
    float3 inv_d = float3(dir.x != 0.0f ? 1.0f / dir.x : 0.0f,
                          dir.y != 0.0f ? 1.0f / dir.y : 0.0f,
                          dir.z != 0.0f ? 1.0f / dir.z : 0.0f);
    uint top = 1u;
    SLOT(0) = 0u;
    [loop]
    while (top > 0) {
        --top;
        uint st = SLOT(top);
        uint idx = st >> 5;
        uint count = st & 31u;
        if (count > 0u) {
            for (uint j = 0u; j < count; ++j) {
                BvhTri tri;
                if (cavity)
                    tri = g_cav_tris[idx + j];
                else
                    tri = g_ext_tris[idx + j];
                float3 tuv;
                if (!ray_triangle(tri, orig, dir, limit, tuv))
                    continue;
                if (any_hit)
                    return true;
                int face = (int)tri.face;
                if (tuv.x == limit && hit.face >= 0 && face >= hit.face)
                    continue;
                limit = tuv.x;
                hit.tuv = tuv;
                hit.normal = tri.normal;
                hit.face = face;
            }
            continue;
        }
        Bvh4Node n;
        if (cavity)
            n = g_cav_nodes[idx];
        else
            n = g_ext_nodes[idx];
        float4 tmin = 0.0f, tmx = limit;
        clip_slab(n.min_x, n.max_x, orig.x, inv_d.x, tmin, tmx);
        clip_slab(n.min_y, n.max_y, orig.y, inv_d.y, tmin, tmx);
        clip_slab(n.min_z, n.max_z, orig.z, inv_d.z, tmin, tmx);
        bool4 live = n.child != 0xffffffffu && tmin <= tmx;
        uint nhit = uint(live.x) + uint(live.y) + uint(live.z) + uint(live.w);
        if (!stack_fits(n, live, top, nhit))
            return false;
        uint4 packed = (n.child << 5) | n.count;
        if (live.x) { SLOT(top) = packed.x; ++top; }
        if (live.y) { SLOT(top) = packed.y; ++top; }
        if (live.z) { SLOT(top) = packed.z; ++top; }
        if (live.w) { SLOT(top) = packed.w; ++top; }
    }
    return hit.face >= 0;
}

bool ray_any_hit_cav(float3 orig, float3 dir, float limit) {
    RayHit unused;
    return trace_ray(orig, dir, limit, true, true, unused);
}

bool ray_any_hit_ext(float3 orig, float3 dir, float limit) {
    RayHit unused;
    return trace_ray(orig, dir, limit, false, true, unused);
}

bool ray_closest_ext(float3 orig, float3 dir, float limit, out RayHit hit) {
    return trace_ray(orig, dir, limit, false, false, hit);
}

bool crosses_cavity_gpu(float3 a, float3 b) {
    if (g_cav_node_count == 0u)
        return false;
    float3 d = b - a;
    float len = length(d);
    if (len <= 1e-8f)
        return false;
    float eps = min(len * 0.001f, 1e-6f);
    float3 dir = d * (1.0f / len);
    float3 orig = a + dir * eps;
    float tmax = len - 2.0f * eps;
    if (tmax <= 0.0f)
        return false;
    return ray_any_hit_cav(orig, dir, tmax);
}

float3 part_at(float x) {
    uint n = g_part_knot_count;
    if (x <= g_part_knots[0].x)
        return g_part_knots[0].xyz;
    if (x >= g_part_knots[n - 1u].x)
        return g_part_knots[n - 1u].xyz;
    uint lo = 0u, hi = n - 1u;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        if (g_part_knots[mid].x <= x) lo = mid; else hi = mid;
    }
    float3 a = g_part_knots[lo].xyz;
    float3 b = g_part_knots[hi].xyz;
    float t = (x - a.x) / (b.x - a.x);
    return lerp(a, b, t);
}

bool on_part_gpu(float3 p) {
    if (g_part_knot_count < 2u || p.x < g_part_knots[0].x || p.x > g_part_knots[g_part_knot_count - 1u].x)
        return false;
    float z = part_at(p.x).z;
    return p.z >= z - g_part_z_lo_pad && p.z <= z + 0.26f * g_skull_radius;
}

bool crosses_part_gpu(float3 a, float3 b) {
    if (g_part_knot_count < 2u ||
        max(a.x, b.x) < g_part_knots[0].x ||
        min(a.x, b.x) > g_part_knots[g_part_knot_count - 1u].x ||
        max(a.z, b.z) < g_head_center.z + 0.64f * g_skull_radius)
        return false;
    float left = a.y - part_at(a.x).y;
    float right = b.y - part_at(b.x).y;
    if (left * right >= 0.0f)
        return false;
    return on_part_gpu(a + (b - a) * (left / (left - right)));
}

bool crown_sheet_zone(float3 p) {
    float3 q = p - g_head_center;
    return q.z > 0.40f * g_skull_radius && length(q.xy) < 1.45f * g_skull_radius;
}

bool distal_lock_zone(float3 p) {
    float3 q = p - g_head_center;
    return q.z < -2.05f * g_skull_radius && abs(q.y) > 0.48f * g_skull_radius;
}
)HLSL";

constexpr const char *kNearestExteriorHlsl = R"HLSL(
struct Query {
    float3 pos;
    float reach;
};

struct Result {
    float3 hit_pos;
    float distance;
    float3 hit_normal;
    int hit_face;
    uint flags;
};
StructuredBuffer<Query> g_queries : register(t4);
RWStructuredBuffer<Result> g_results : register(u0);

[numthreads(64, 1, 1)]
void CS_NearestExteriorBatch(uint3 dtid : SV_DispatchThreadID) {
    uint i = g_curve_base + dtid.x;
    if (i >= g_curve_count)
        return;
    Query q = g_queries[i];
    Result res;
    nearest_filtered(q.pos, q.reach, -1, false, res.hit_pos, res.hit_normal, res.distance, res.hit_face);
    res.flags = traversal_flags;
    g_results[i] = res;
}
)HLSL";

constexpr const char *kValidateReseatSpansHlsl = R"HLSL(
struct Span { float3 from; float reach; float3 to; int component; };
StructuredBuffer<Span> g_spans : register(t4);
RWStructuredBuffer<uint> g_results : register(u0);

bool supported(float3 p, float reach, int component) {
    float3 hp, hn;
    float dist;
    int face;
    return nearest_filtered(p, reach, component, true, hp, hn, dist, face);
}

[numthreads(64,1,1)]
void CS_ValidateReseatSpans(uint3 dtid : SV_DispatchThreadID) {
    uint i = g_curve_base + dtid.x;
    if (i >= g_curve_count)
        return;
    Span s = g_spans[i];
    float3 delta = s.to - s.from;
    bool ok = supported(s.from + delta * .5f, s.reach, s.component) &&
              (length(delta) <= 2.f * s.reach ||
               (supported(s.from + delta * .25f, s.reach, s.component) &&
                supported(s.from + delta * .75f, s.reach, s.component)));
    g_results[i] = traversal_flags | (ok ? RESEAT_SUPPORTED : 0u);
}
)HLSL";

constexpr const char *kUndercoatFollicleTailHlsl = R"HLSL(
struct UndercoatQuery {
    float3 origin; float tmax;
    float3 dir; float pad0;
    float3 root; float pad1;
};
struct UndercoatResult {
    float3 hit_pos; float distance;
    float3 hit_normal; int hit_face;
    uint packed; float2 uv; float pad;
};
StructuredBuffer<UndercoatQuery> g_undercoat_queries : register(t4);
RWStructuredBuffer<UndercoatResult> g_undercoat_results : register(u0);

[numthreads(64, 1, 1)]
void CS_UndercoatFollicleBatch(uint3 dtid : SV_DispatchThreadID) {
    uint i = g_curve_base + dtid.x;
    if (i >= g_curve_count)
        return;
    UndercoatQuery q = g_undercoat_queries[i];
    UndercoatResult r = (UndercoatResult)0;
    r.hit_face = -1;
    RayHit hit;
    if (ray_closest_ext(q.origin, q.dir, q.tmax, hit)) {
        r.distance = hit.tuv.x;
        r.uv = hit.tuv.yz;
        r.hit_pos = q.origin + q.dir * r.distance;
        r.hit_normal = hit.normal;
        r.hit_face = hit.face;
        r.packed = crosses_cavity_gpu(q.root, r.hit_pos) ? 3u : 1u;
    }
    r.packed |= traversal_flags;
    g_undercoat_results[i] = r;
}
)HLSL";

constexpr const char *kFitEnvelopeResidentHlsl = R"HLSL(
struct CurveDesc {
    uint offset;
    uint count;
    uint join;
    uint flags; // bit0 = raised
};

struct CurveResult {
    float initial_error;
    float after_error;
    float peak_turn;
    uint packed; // bits0..15=passes, bit16=modified, bit17=needs_cpu, bit18=valid_geom
};

StructuredBuffer<CurveDesc> g_curves : register(t4);
StructuredBuffer<float3> g_in_pos : register(t5);

RWStructuredBuffer<float3> g_out_pos : register(u0);
RWStructuredBuffer<CurveResult> g_out_res : register(u1);

groupshared float3 s_pos[64];
groupshared float3 s_seat[64];
groupshared uint s_ver[64];
groupshared uint2 s_clean[64];
groupshared float3 s_dl[64];
groupshared float3 s_dr[64];
groupshared float3 s_dp[64];
groupshared float2 s_reduce[32];
groupshared uint s_any_moved;
groupshared uint s_needs_cpu;
groupshared uint s_geom_ok;
groupshared float s_init_err;
groupshared uint s_limit_passes;
groupshared uint s_active;
groupshared uint s_passes_done;

float3 safe_unit(float3 v) {
    float l = length(v);
    return l > 1e-12f ? (v / l) : float3(0.0f, 0.0f, 0.0f);
}

float3 eval_correction(float3 p, bool exterior, bool raised) {
    bool crown = crown_sheet_zone(p);
    bool distal = exterior && !raised && distal_lock_zone(p);
    bool under = exterior && !raised && (p.z < g_head_center.z - 1.12f * g_skull_radius);
    if (!crown && !distal && !under)
        return float3(0.0f, 0.0f, 0.0f);
    float3 wp, wn;
    float dist;
    if (!nearest_exterior_gpu(p, (crown ? 31.0f : 23.0f) * g_mm, wp, wn, dist))
        return float3(0.0f, 0.0f, 0.0f);
    float3 offset = p - wp;
    float gap = dot(offset, wn);
    float tol = (crown ? 1.30f : (distal ? 2.05f : 3.45f)) * g_mm;
    if (gap > tol && (crown || distal || gap > 0.60f * dist)) {
        if (crown) {
            float3 radial = safe_unit(p - g_head_center);
            float outward = dot(radial, wn);
            if (outward > 0.43f)
                return radial * (-min(19.0f * g_mm, (gap - 0.32f * g_mm) / outward));
        }
        return offset * (-(gap - 0.48f * g_mm) / gap);
    }
    if (distal && dist > 4.0f * g_mm) {
        // Rare distal tube containment check requires dual-ray test: hand off curve to exact CPU path.
        InterlockedOr(s_needs_cpu, 1u);
    }
    return float3(0.0f, 0.0f, 0.0f);
}

// The initial error and first projection use the same four samples.
// Later iterations discard the error, leaving just the weighted deltas.
float segment_correction(uint seg, uint join, bool raised) {
    float3 p0 = s_pos[seg - 1u];
    float3 p1 = s_pos[seg];
    bool ext = seg > join;
    float3 acc_l = float3(0.0f, 0.0f, 0.0f);
    float3 acc_r = float3(0.0f, 0.0f, 0.0f);
    float error = 0.0f;
    [loop]
    for (int k = 0; k < 4; ++k) {
        float t = 0.25f * float(k + 1);
        float3 delta = eval_correction(lerp(p0, p1, t), ext, raised);
        float magnitude = length(delta);
        error = max(error, magnitude / g_mm);
        if (magnitude >= 0.003f * g_mm) {
            float u = 1.0f - t;
            float w = 0.47f / (t * t + u * u);
            acc_l += delta * (w * u);
            acc_r += delta * (w * t);
        }
    }
    s_dl[seg] = acc_l;
    s_dr[seg] = acc_r;
    return error;
}

void apply_vertex_move(uint j, float3 step, uint join, bool raised) {
    if (j == 0u || length(step) < 0.003f * g_mm)
        return;
    float3 old_p = s_pos[j];
    float3 q = old_p + step;
    float3 seat = s_seat[j];
    float reach = (raised ? 2.0f : (j < join ? 10.0f : 20.0f)) * g_mm;
    float3 disp = q - seat;
    float dlen = length(disp);
    if (dlen > reach)
        q = seat + (disp / dlen) * reach;
    if (crosses_cavity_gpu(old_p, q) || (j <= join && crosses_part_gpu(old_p, q)))
        return;
    if (q.x != old_p.x || q.y != old_p.y || q.z != old_p.z) {
        s_pos[j] = q;
        s_ver[j] += 1u;
        InterlockedOr(s_any_moved, 1u);
    }
}

void warp_max_to_shared(uint tid, float2 val) {
    s_reduce[tid] = val;
    GroupMemoryBarrierWithGroupSync();
    if (tid < 16u) s_reduce[tid] = max(s_reduce[tid], s_reduce[tid + 16u]);
    GroupMemoryBarrierWithGroupSync();
    if (tid < 8u) s_reduce[tid] = max(s_reduce[tid], s_reduce[tid + 8u]);
    GroupMemoryBarrierWithGroupSync();
    if (tid < 4u) s_reduce[tid] = max(s_reduce[tid], s_reduce[tid + 4u]);
    GroupMemoryBarrierWithGroupSync();
    if (tid < 2u) s_reduce[tid] = max(s_reduce[tid], s_reduce[tid + 2u]);
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u) s_reduce[0] = max(s_reduce[0], s_reduce[1]);
    GroupMemoryBarrierWithGroupSync();
}

[numthreads(32, 1, 1)]
void CS_FitEnvelopeResident(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint ci = g_curve_base + gid.x;
    if (ci >= g_curve_count)
        return;
    uint tid = gtid.x;
    bvh_lane = tid;
    CurveDesc desc = g_curves[ci];
    uint n = desc.count;
    if (n < 3u || n > 64u) {
        if (tid == 0u) {
            CurveResult r;
            r.initial_error = 0.0f;
            r.after_error = 0.0f;
            r.peak_turn = 0.0f;
            r.packed = (1u << 17); // needs_cpu
            g_out_res[ci] = r;
        }
        return;
    }

    uint last = n - 1u;
    uint join = desc.join;
    bool raised = (desc.flags & 1u) != 0u;
    uint j, seg;

    if (tid == 0u) {
        s_needs_cpu = 0u;
        s_geom_ok = 1u;
        s_init_err = 0.0f;
        s_limit_passes = 0u;
        s_active = 0u;
        s_passes_done = 0u;
    }
    for (j = tid; j < n; j += 32u) {
        float3 p = g_in_pos[desc.offset + j].xyz;
        s_pos[j] = p;
        s_seat[j] = p;
        s_ver[j] = 1u;
        s_clean[j] = uint2(0u, 0u);
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 0: Initial span_error across all segments in parallel.
    float local_err = 0.0f;
    for (seg = tid + 1u; seg <= last; seg += 32u)
        local_err = max(local_err, segment_correction(seg, join, raised));
    warp_max_to_shared(tid, float2(local_err, 0.0f));
    if (tid == 0u) {
        s_init_err = s_reduce[0].x;
        s_limit_passes = (s_reduce[0].x > 3.1f) ? 42u : 18u;
        s_active = (s_reduce[0].x > 0.0f && s_needs_cpu == 0u) ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 1: GPU-resident iterative relaxation (uniform cbuffer bound for cs_5_0 barrier safety).
    [loop]
    for (uint it = 0u; it < g_max_passes; ++it) {
        if (s_active != 0u && tid == 0u) {
            s_any_moved = 0u;
            s_passes_done = it + 1u;
        }

        // 1a. Step 0 already populated the first projection.
        if (it != 0u && s_active != 0u) {
            for (seg = tid + 1u; seg <= last; seg += 32u) {
                if (s_clean[seg].x == s_ver[seg - 1u] && s_clean[seg].y == s_ver[seg]) {
                    s_dl[seg] = 0.0f;
                    s_dr[seg] = 0.0f;
                    continue;
                }
                segment_correction(seg, join, raised);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (s_active != 0u && s_needs_cpu != 0u && tid == 0u)
            s_active = 0u;
        GroupMemoryBarrierWithGroupSync();

        // Apply accumulated surface moves per vertex (deterministic, zero atomics).
        if (s_active != 0u) {
            for (j = tid + 1u; j <= last; j += 32u) {
                float3 step = s_dr[j] + (j < last ? s_dl[j + 1u] : float3(0.0f, 0.0f, 0.0f));
                apply_vertex_move(j, step, join, raised);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Update clean segment tags & clear scratch for bend pass.
        if (s_active != 0u) {
            for (seg = tid + 1u; seg <= last; seg += 32u) {
                uint v0 = s_ver[seg - 1u];
                uint v1 = s_ver[seg];
                if (length(s_dl[seg]) < 0.003f * g_mm && length(s_dr[seg]) < 0.003f * g_mm)
                    s_clean[seg] = uint2(v0, v1);
                s_dl[seg] = 0.0f;
                s_dp[seg] = 0.0f;
                s_dr[seg] = 0.0f;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // 1b. Tangent bend projection.
        if (s_active != 0u) {
            for (j = tid + 1u; j < last; j += 32u) {
                float3 d0 = s_pos[j] - s_pos[j - 1u];
                float3 d1 = s_pos[j + 1u] - s_pos[j];
                float l0 = length(d0);
                float l1 = length(d1);
                if (min(l0, l1) < 1e-8f)
                    continue;
                float3 t0 = d0 / l0;
                float3 t1 = d1 / l1;
                float mean = 0.5f * (l0 + l1) / g_mm;
                float curv_lim = (float(j) >= 0.78f * float(last) ? 0.137f : 0.089f) * mean;
                float lim = min(0.712f, max(0.135f, curv_lim));
                float target = cos(lim);
                float actual = dot(t0, t1);
                if (actual >= target)
                    continue;
                float3 left_v = (t0 * actual - t1) / l0;
                float3 right_v = (t0 - t1 * actual) / l1;
                float3 pivot_v = -(left_v + right_v);
                float w0 = j > 1u ? 0.64f : 0.0f;
                float w1 = (j + 1u) < last ? 0.64f : 0.12f;
                float sum = dot(pivot_v, pivot_v) + w0 * dot(left_v, left_v) + w1 * dot(right_v, right_v);
                if (sum <= 1e-12f)
                    continue;
                float strength = 0.86f * (target - actual) / sum;
                s_dl[j] = left_v * (w0 * strength);
                s_dp[j] = pivot_v * strength;
                s_dr[j] = right_v * (w1 * strength);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (s_active != 0u) {
            for (j = tid + 1u; j <= last; j += 32u) {
                float3 step = s_dp[j] + (j > 1u ? s_dr[j - 1u] : float3(0.0f, 0.0f, 0.0f))
                                      + (j < last ? s_dl[j + 1u] : float3(0.0f, 0.0f, 0.0f));
                apply_vertex_move(j, step, join, raised);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // 1c. Chord length clamp for exterior spans (join+1..last).
        if (s_active != 0u) {
            for (seg = tid + 1u; seg <= last; seg += 32u) {
                // Clear only after every lane has consumed its neighbors' bend deltas.
                s_dl[seg] = 0.0f;
                s_dr[seg] = 0.0f;
                if (seg <= join)
                    continue;
                float3 delta = s_pos[seg] - s_pos[seg - 1u];
                float span_len = length(delta);
                float clipped = clamp(span_len, 2.016f * g_mm, 25.984f * g_mm);
                if (span_len == clipped)
                    continue;
                float3 stretch = safe_unit(delta) * (0.48f * (clipped - span_len));
                s_dr[seg] = stretch;
                s_dl[seg] = -stretch;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (s_active != 0u) {
            for (j = tid + 1u; j <= last; j += 32u) {
                float3 step = s_dr[j] + (j < last ? s_dl[j + 1u] : float3(0.0f, 0.0f, 0.0f));
                apply_vertex_move(j, step, join, raised);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (s_active != 0u && tid == 0u) {
            if (s_any_moved == 0u || (it + 1u) >= s_limit_passes)
                s_active = 0u;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Step 2: Final after_error, peak_turn, and segment/cavity validity in parallel.
    float local_after = 0.0f;
    float local_turn = 0.0f;
    if (s_init_err > 0.0f && s_needs_cpu == 0u) {
        for (seg = tid + 1u; seg <= last; seg += 32u) {
            float3 p0 = s_pos[seg - 1u];
            float3 p1 = s_pos[seg];
            bool ext = seg > join;
            [loop]
            for (int k = 0; k < 4; ++k) {
                float t = 0.25f * float(k + 1);
                float3 d = eval_correction(lerp(p0, p1, t), ext, raised);
                local_after = max(local_after, length(d) / g_mm);
            }
            float slen = length(p1 - p0);
            if (slen < 0.045f * g_mm || (ext && (slen < 2.002f * g_mm || slen > 26.0f * g_mm)) ||
                (crosses_cavity_gpu(p0, p1) && !crosses_cavity_gpu(s_seat[seg - 1u], s_seat[seg]))) {
                InterlockedAnd(s_geom_ok, 0u);
            }
            if (seg < last) {
                float3 d0 = p1 - p0;
                float3 d1 = s_pos[seg + 1u] - p1;
                float l0 = length(d0);
                float l1 = length(d1);
                if (min(l0, l1) > 1e-12f) {
                    float c = clamp(dot(d0 / l0, d1 / l1), -1.0f, 1.0f);
                    local_turn = max(local_turn, acos(c));
                }
            }
        }
    }
    warp_max_to_shared(tid, float2(local_after, local_turn));
    float after_err = s_reduce[0].x;
    float peak_turn = s_reduce[0].y;

    if (traversal_flags != 0u)
        InterlockedOr(s_needs_cpu, traversal_flags);
    GroupMemoryBarrierWithGroupSync();
    bool need_cpu = (s_needs_cpu != 0u);
    bool was_active = (!need_cpu) && (s_init_err > 0.0f);
    bool maybe_accept = was_active && (s_geom_ok != 0u) && (after_err < s_init_err - 0.20f) && (peak_turn <= 0.732f);
    if (maybe_accept) {
        for (j = tid; j < n; j += 32u)
            g_out_pos[desc.offset + j] = s_pos[j];
    }
    if (tid == 0u) {
        CurveResult r;
        r.initial_error = s_init_err;
        r.after_error = after_err;
        r.peak_turn = peak_turn;
        if (need_cpu)
            r.packed = (1u << 17) | (s_needs_cpu & REPLAY_MASK);
        else if (!was_active)
            r.packed = 0u;
        else
            r.packed = (s_passes_done & 0xffffu) | (1u << 16) | (maybe_accept ? (1u << 18) : 0u);
        g_out_res[ci] = r;
    }
}
)HLSL";

// Certify only direct witnesses of scalp_approach_supported. The CPU owns
// roof/tier, aperture and cavity decisions, and resolves all other approaches.
constexpr const char *kSettleLaunchTrialsTailHlsl = R"HLSL(
struct SettleTrial {
    uint segment_offset;
    uint segment_count;
    float shell_reach;
    float bed_reach;
};
struct SettleSegment {
    float3 from;
    uint extra;
    float3 to;
    float pad;
};
StructuredBuffer<SettleTrial> g_settle_trials : register(t6);
StructuredBuffer<SettleSegment> g_settle_segments : register(t7);
RWStructuredBuffer<uint> g_settle_results : register(u2);

bool settle_supported_point(float3 p, float3 scalp_root, SettleTrial trial) {
    // The projected root itself is a witness on the scalp mesh.
    float3 dr = p - scalp_root;
    if (dot(dr, dr) < trial.bed_reach * trial.bed_reach)
        return true;
    float3 hp, hn;
    float d;
    return nearest_exterior_gpu(p, trial.shell_reach, hp, hn, d) && d < trial.shell_reach;
}

bool settle_approach_certified(SettleSegment seg, float3 scalp_root, SettleTrial trial) {
    float3 delta = seg.to - seg.from;
    if (!settle_supported_point(seg.from + delta * .5f, scalp_root, trial))
        return false;
    if (seg.extra == 0u)
        return true;
    if (!settle_supported_point(seg.from + delta * .25f, scalp_root, trial) ||
        !settle_supported_point(seg.from + delta * .75f, scalp_root, trial))
        return false;
    [loop]
    for (uint i = 0u; seg.extra > 2u && i < seg.extra; ++i)
        if (!settle_supported_point(seg.from + delta * ((i + .5f) / seg.extra), scalp_root, trial))
            return false;
    return true;
}

[numthreads(64, 1, 1)]
void CS_SettleLaunchTrials(uint3 dtid : SV_DispatchThreadID) {
    const uint i = g_curve_base + dtid.x;
    if (i >= g_curve_count)
        return;
    SettleTrial trial = g_settle_trials[i];
    float3 scalp_root = g_settle_segments[trial.segment_offset].from;
    [loop]
    for (uint j = 0u; j < trial.segment_count; ++j) {
        SettleSegment seg = g_settle_segments[trial.segment_offset + j];
        if (!settle_approach_certified(seg, scalp_root, trial)) {
            g_settle_results[i] = traversal_flags;
            return;
        }
    }
    g_settle_results[i] = traversal_flags | 1u;
}
)HLSL";

constexpr const char *kRefineFitPass1TailHlsl = R"HLSL(

struct FitPass1Desc {
    uint offset;
    uint count;
    uint pre;
    uint flags;
};

StructuredBuffer<FitPass1Desc> g_fit_desc : register(t6);
struct FitPass1Point {
    float3 position;
    float return_reach;
    float3 outward;
    float3 comb;
};
StructuredBuffer<FitPass1Point> g_fit_points : register(t7);
RWStructuredBuffer<float3> g_fit_out_work : register(u2);
RWStructuredBuffer<uint> g_fit_out_result : register(u3);

groupshared float3 s_fit_pos[384];
groupshared float3 s_fit_proposal[384];
groupshared uint s_comb_valid[12];
groupshared uint s_fit_offset;
groupshared uint s_fit_needs_cpu;

float fit_turning(float3 a, float3 b) {
    float la = length(a), lb = length(b);
    return (la > 1e-12f && lb > 1e-12f) ? acos(clamp(dot(a / la, b / lb), -1.0f, 1.0f)) : 0.0f;
}

float3 fit_limit_motion(float3 candidate, uint j, float reach, float normal_reach) {
    float3 seat = g_fit_points[s_fit_offset + j].position;
    if (distal_lock_zone(seat)) {
        reach = min(reach, 2.8f * g_mm);
        normal_reach = min(normal_reach, 1.05f * g_mm);
    }
    float3 delta = candidate - seat;
    float n = dot(delta, g_fit_points[s_fit_offset + j].outward);
    delta += g_fit_points[s_fit_offset + j].outward * (clamp(n, -normal_reach, normal_reach) - n);
    float magnitude = length(delta);
    if (magnitude > reach)
        delta *= reach / magnitude;
    return seat + delta;
}

bool fit_exterior_supported(float3 from, float3 to, bool check_distal) {
    const uint taps = length(to - from) > 9.0f * g_mm ? 4u : 2u;
    [loop]
    for (uint s = 0u; s < taps; ++s) {
        float t = s == 0u ? 1.0f : (s == 1u ? 0.5f : (s == 2u ? 0.25f : 0.75f));
        float3 p = lerp(from, to, t);
        bool distal = check_distal && distal_lock_zone(p);
        if (!crown_sheet_zone(p) && !distal)
            continue;
        float3 hp, hn;
        float distance;
        if (!nearest_exterior_gpu(p, (distal ? 18.0f : 29.0f) * g_mm, hp, hn, distance))
            return false;
        if (dot(p - hp, hn) > (distal ? 0.85f : 1.25f) * g_mm)
            return false;
        if (distal && distance > 3.3f * g_mm) {
            InterlockedOr(s_fit_needs_cpu, 1u);
            return false;
        }
    }
    return true;
}

[numthreads(32, 1, 1)]
void CS_RefineFitPass1(uint3 gid : SV_GroupID, uint3 tid3 : SV_GroupThreadID) {
    const uint tid = tid3.x;
    bvh_lane = tid;
    const uint ci = g_curve_base + gid.x;
    if (ci >= g_curve_count)
        return;
    FitPass1Desc desc = g_fit_desc[ci];
    const uint n = min(desc.count, 384u);
    const uint pre = min(desc.pre, n - 2u);
    const bool ribbon = (desc.flags & 1u) != 0u;
    const bool preserve_return = (desc.flags & 2u) != 0u;
    if (tid == 0u) {
        s_fit_needs_cpu = 0u;
        s_fit_offset = desc.offset;
    }
    if (tid < 12u)
        s_comb_valid[tid] = 0u;
    GroupMemoryBarrierWithGroupSync();
    [loop]
    uint j;
    for (j = tid; j < n; j += 32u)
        s_fit_pos[j] = g_fit_points[desc.offset + j].position;
    GroupMemoryBarrierWithGroupSync();

    // Validate invariant comb targets ONCE before Jacobi iterations (matches CPU check_distal=false).
    [loop]
    for (j = tid + pre; j + 1u < n && j < pre + 18u; j += 32u) {
        float3 comb = g_fit_points[s_fit_offset + j].comb;
        float mag = length(comb);
        if (mag > 0.12f * g_mm) {
            float3 authored = g_fit_points[s_fit_offset + j].position;
            float3 combed = authored + comb * min(1.0f, 5.0f * g_mm / mag);
            if (!crosses_part_gpu(authored, combed) && fit_exterior_supported(authored, combed, false))
                InterlockedOr(s_comb_valid[j >> 5u], 1u << (j & 31u));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    [loop]
    for (uint iteration = 0u; iteration < 6u; ++iteration) {
        [loop]
        for (j = tid + 1u; j + 1u < n; j += 32u) {
            float3 p = s_fit_pos[j - 1u], q = s_fit_pos[j], r = s_fit_pos[j + 1u];
            s_fit_proposal[j] = q;
            float l = length(q - p), h = length(r - q);
            if (l + h < 1e-8f)
                continue;
            float bend = fit_turning(q - p, r - q);
            float allowance = float(j) > float(pre) + 0.78f * float(n - 1u - pre) ? 0.122f : 0.078f;
            float density = bend * (2.0f * g_mm / (l + h));
            float excess = clamp((density - 0.40f * allowance) / allowance, 0.0f, 1.0f);
            float stiff = j <= pre + 3u ? 0.22f : 0.14f;
            float3 target = lerp(q, lerp(p, r, l / (l + h)), stiff + 0.64f * excess);
            if (excess > 0.30f && j > 1u && j + 2u < n) {
                float3 left = s_fit_pos[j - 2u], right = s_fit_pos[j + 2u];
                float u = length(p - left) + l, v = length(right - r) + h;
                target = lerp(target, lerp(left, right, u / max(u + v, 1e-8f)), 0.46f * excess);
            }
            if (j >= pre && (s_comb_valid[j >> 5u] & (1u << (j & 31u))) != 0u) {
                float3 comb = g_fit_points[s_fit_offset + j].comb;
                float mag = length(comb);
                float3 correction = comb * min(1.0f, 5.0f * g_mm / max(mag, 1e-12f));
                target = lerp(target, g_fit_points[s_fit_offset + j].position + correction, 0.56f);
            }
            float reach = (ribbon ? 2.2f : j <= pre + 2u ? 12.0f : 9.5f) * g_mm;
            float normal = (ribbon ? 1.65f : j <= pre + 2u ? 7.0f : 5.5f) * g_mm;
            target = fit_limit_motion(target, j, reach, normal);
            if (length(target - q) > 0.025f * g_mm && (crosses_cavity_gpu(q, target) || crosses_part_gpu(q, target)))
                target = q;
            s_fit_proposal[j] = target;
        }
        GroupMemoryBarrierWithGroupSync();
        [loop]
        for (uint parity = 0u; parity != 2u; ++parity) {
            [loop]
            for (j = 2u * tid + 1u + parity; j + 1u < n; j += 64u) {
                float3 q = s_fit_proposal[j], current = s_fit_pos[j];
                if (length(q - current) <= 0.025f * g_mm)
                    continue;
                bool ok = true;
                if (preserve_return) {
                    float rch = g_fit_points[s_fit_offset + j].return_reach;
                    if (rch != 0.0f && !isnan(rch) && !isinf(rch)) {
                        float3 hp, hn;
                        float dist;
                        ok = nearest_exterior_gpu(q, rch, hp, hn, dist);
                    }
                }
                [loop]
                for (uint side = 0u; side < 2u && ok; ++side) {
                    float3 a = side == 0u ? s_fit_pos[j - 1u] : q;
                    float3 b = side == 0u ? q : s_fit_pos[j + 1u];
                    if (crosses_cavity_gpu(a, b) || crosses_part_gpu(a, b)) {
                        ok = false;
                        break;
                    }
                    bool need_ext = side == 0u ? (j > pre) : (j >= pre);
                    if (need_ext && !fit_exterior_supported(a, b, true))
                        ok = false;
                }
                if (ok)
                    s_fit_pos[j] = q;
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    if (traversal_flags != 0u)
        InterlockedOr(s_fit_needs_cpu, traversal_flags);
    GroupMemoryBarrierWithGroupSync();
    for (j = tid; j < n; j += 32u)
        g_fit_out_work[desc.offset + j] = s_fit_pos[j];
    if (tid == 0u)
        g_fit_out_result[ci] = s_fit_needs_cpu;
}
)HLSL";

using FnCreateDXGIFactory1 = HRESULT(WINAPI *)(REFIID, void **);

using FnD3D11CreateDevice = HRESULT(WINAPI *)(IDXGIAdapter *, D3D_DRIVER_TYPE, HMODULE, UINT,
                                              const D3D_FEATURE_LEVEL *, UINT, UINT, ID3D11Device **,
                                              D3D_FEATURE_LEVEL *, ID3D11DeviceContext **);

using FnD3DCompile = HRESULT(WINAPI *)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO *, ID3DInclude *, LPCSTR,
                                       LPCSTR, UINT, UINT, ID3DBlob **, ID3DBlob **);

struct D3D11Runtime {
    std::mutex mutex;
    bool initialized{};
    bool ok{};
    HMODULE d3d11_dll{};
    HMODULE d3dcompiler_dll{};
    HMODULE dxgi_dll{};
    std::string adapter_name;
    std::string failure_reason;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<ID3D11ComputeShader> cs_nearest;
    ComPtr<ID3D11ComputeShader> cs_undercoat;
    ComPtr<ID3D11ComputeShader> cs_reseat;
    ComPtr<ID3D11ComputeShader> cs_settle;
    ComPtr<ID3D11ComputeShader> cs_envelope;
    ComPtr<ID3D11ComputeShader> cs_fit_pass1;
    ComPtr<ID3D11Buffer> cb_envelope;

    bool ensure_ready_locked() {
        if (initialized)
            return ok;
        initialized = true;
        d3d11_dll = LoadLibraryA("d3d11.dll");
        d3dcompiler_dll = LoadLibraryA("d3dcompiler_47.dll");
        if (!d3d11_dll || !d3dcompiler_dll) {
            failure_reason = "d3d11_runtime_unavailable";
            return false;
        }
        auto create_device = reinterpret_cast<FnD3D11CreateDevice>(GetProcAddress(d3d11_dll, "D3D11CreateDevice"));
        auto compile_fn = reinterpret_cast<FnD3DCompile>(GetProcAddress(d3dcompiler_dll, "D3DCompile"));
        if (!create_device || !compile_fn) {
            failure_reason = "d3d11_runtime_exports_missing";
            return false;
        }

        const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
        D3D_FEATURE_LEVEL actual = D3D_FEATURE_LEVEL_11_0;
        IDXGIAdapter1 *selected_adapter = nullptr;
        ComPtr<IDXGIAdapter1> adapter;
        dxgi_dll = LoadLibraryA("dxgi.dll");
        auto create_factory = dxgi_dll ? reinterpret_cast<FnCreateDXGIFactory1>(
            GetProcAddress(dxgi_dll, "CreateDXGIFactory1")) : nullptr;
        ComPtr<IDXGIFactory1> factory;
        if (create_factory && SUCCEEDED(create_factory(__uuidof(IDXGIFactory1),
                                                       reinterpret_cast<void **>(factory.put())))) {
            std::uint64_t best_memory = 0;
            for (UINT index = 0;; ++index) {
                ComPtr<IDXGIAdapter1> candidate;
                const HRESULT enum_hr = factory->EnumAdapters1(index, candidate.put());
                if (enum_hr == DXGI_ERROR_NOT_FOUND)
                    break;
                if (FAILED(enum_hr) || !candidate)
                    continue;
                DXGI_ADAPTER_DESC1 desc{};
                if (FAILED(candidate->GetDesc1(&desc)) || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE))
                    continue;
                if (!selected_adapter || desc.DedicatedVideoMemory > best_memory) {
                    adapter = std::move(candidate);
                    selected_adapter = adapter.get();
                    best_memory = desc.DedicatedVideoMemory;
                    const int size = WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, nullptr, 0, nullptr, nullptr);
                    if (size > 1) {
                        std::string name(static_cast<std::size_t>(size), '\0');
                        WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, name.data(), size, nullptr, nullptr);
                        name.resize(static_cast<std::size_t>(size - 1));
                        adapter_name = std::move(name);
                    }
                }
            }
        }
        D3D_DRIVER_TYPE driver_type = D3D_DRIVER_TYPE_HARDWARE;
        IDXGIAdapter *device_adapter = nullptr;
        bool selected_device_used = selected_adapter != nullptr;
        if (selected_adapter) {
            driver_type = D3D_DRIVER_TYPE_UNKNOWN;
            device_adapter = selected_adapter;
        } else if (!create_factory) {
            failure_reason = "dxgi_unavailable_default_hardware";
        } else {
            failure_reason = "no_discrete_hardware_adapter_default_hardware";
        }
        HRESULT hr = create_device(device_adapter, driver_type, nullptr, D3D11_CREATE_DEVICE_SINGLETHREADED,
                                   levels, 2, D3D11_SDK_VERSION, device.put(), &actual, context.put());
        if ((FAILED(hr) || !device || !context) && selected_adapter) {
            device.reset();
            context.reset();
            driver_type = D3D_DRIVER_TYPE_HARDWARE;
            device_adapter = nullptr;
            selected_device_used = false;
            failure_reason = "selected_adapter_create_failed_default_hardware";
            hr = create_device(nullptr, driver_type, nullptr, D3D11_CREATE_DEVICE_SINGLETHREADED,
                               levels, 2, D3D11_SDK_VERSION, device.put(), &actual, context.put());
            if (SUCCEEDED(hr) && device && context)
                adapter_name.clear();
        }
        if (FAILED(hr) || !device || !context) {
            if (failure_reason.empty())
                failure_reason = "d3d11_device_create_failed";
            return false;
        }
        if (selected_device_used)
            failure_reason.clear();

        auto hash_fnv1a64 = [](const char *s, std::size_t n, std::uint64_t seed) noexcept {
            std::uint64_t h = seed;
            for (std::size_t i = 0; i < n; ++i) {
                h ^= static_cast<unsigned char>(s[i]);
                h *= 1099511628211ull;
            }
            return h;
        };

        auto cache_path_for = [&](const char *src, const char *entry, UINT flags) -> std::filesystem::path {
            const char *base = std::getenv("LOCALAPPDATA");
            if (!base || !base[0])
                base = std::getenv("TEMP");
            if (!base || !base[0])
                return {};
            std::uint64_t h = 14695981039346656037ull;
            h = hash_fnv1a64(src, std::strlen(src), h);
            h = hash_fnv1a64(entry, std::strlen(entry), h);
            h ^= static_cast<std::uint64_t>(flags);
            h *= 1099511628211ull;
            char fname[64];
            std::snprintf(fname, sizeof(fname), "dxbc_%016llx.bin", static_cast<unsigned long long>(h));
            return std::filesystem::path(base) / "AnyHair" / "dxbc_cache" / fname;
        };

        const std::string common =
            "static const uint TRAVERSAL_OVERFLOW = " + std::to_string(gpu_traversal_overflow) + "u;\n" +
            "static const uint RAY_AMBIGUOUS = " + std::to_string(gpu_ray_ambiguous) + "u;\n" +
            "static const uint REPLAY_MASK = TRAVERSAL_OVERFLOW | RAY_AMBIGUOUS;\n" +
            "static const uint RESEAT_SUPPORTED = " + std::to_string(GpuReseatSpanResult::supported) + "u;\n" +
            kCommonBvhHlsl;
        auto compile_cs = [&](const char *tail, const char *name, const char *entry,
                              ComPtr<ID3D11ComputeShader> &out_cs,
                              UINT kFlags = D3DCOMPILE_OPTIMIZATION_LEVEL3) -> bool {
            const bool curve_kernel = tail == kFitEnvelopeResidentHlsl || tail == kRefineFitPass1TailHlsl;
            const std::string source = (curve_kernel ? "#define CURVE_BVH 1\n" : "") + common + tail;
            const auto *src = source.c_str();
            const auto cpath = cache_path_for(src, entry, kFlags);
            if (!cpath.empty()) {
                std::error_code ec;
                if (std::filesystem::is_regular_file(cpath, ec)) {
                    std::ifstream ifs(cpath, std::ios::binary | std::ios::ate);
                    const auto sz = ifs ? ifs.tellg() : std::streampos(-1);
                    if (sz > 0 && sz < 4 * 1024 * 1024) {
                        std::vector<char> buf(static_cast<std::size_t>(sz));
                        ifs.seekg(0);
                        if (ifs.read(buf.data(), sz) &&
                            SUCCEEDED(device->CreateComputeShader(buf.data(), buf.size(), nullptr, out_cs.put())) &&
                            static_cast<bool>(out_cs)) {
                            return true;
                        }
                    }
                }
            }
            ComPtr<ID3DBlob> bytecode, errors;
            HRESULT chr = compile_fn(src, std::strlen(src), name, nullptr, nullptr, entry, "cs_5_0",
                                     kFlags, 0, bytecode.put(), errors.put());
            if (FAILED(chr) || !bytecode) {
                if (errors && std::getenv("MTG_GPU_VERBOSE"))
                    std::fprintf(stderr, "[MTG-GPU] HLSL compile error (%s): %s\n", name,
                                 static_cast<const char *>(errors->GetBufferPointer()));
                return false;
            }
            if (!cpath.empty()) {
                std::error_code ec;
                std::filesystem::create_directories(cpath.parent_path(), ec);
                auto tmp = cpath;
                tmp += ".tmp";
                std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
                if (ofs.write(static_cast<const char *>(bytecode->GetBufferPointer()),
                              static_cast<std::streamsize>(bytecode->GetBufferSize()))) {
                    ofs.close();
                    std::filesystem::rename(tmp, cpath, ec);
                    if (ec) {
                        std::filesystem::remove(tmp, ec);
                    }
                }
            }
            return SUCCEEDED(device->CreateComputeShader(bytecode->GetBufferPointer(), bytecode->GetBufferSize(),
                                                         nullptr, out_cs.put())) &&
                   static_cast<bool>(out_cs);
        };

        if (!compile_cs(kNearestExteriorHlsl, "nearest_exterior.hlsl", "CS_NearestExteriorBatch", cs_nearest)) {
            failure_reason = "nearest_shader_compile_failed";
            return false;
        }
        if (!compile_cs(kUndercoatFollicleTailHlsl, "undercoat_follicle_batch.hlsl", "CS_UndercoatFollicleBatch", cs_undercoat,
                        D3DCOMPILE_OPTIMIZATION_LEVEL3)) {
            failure_reason = "undercoat_shader_compile_failed";
            return false;
        }
        if (!compile_cs(kValidateReseatSpansHlsl, "validate_reseat_spans.hlsl", "CS_ValidateReseatSpans", cs_reseat,
                        D3DCOMPILE_OPTIMIZATION_LEVEL1)) {
            failure_reason = "reseat_shader_compile_failed";
            return false;
        }
        if (!compile_cs(kFitEnvelopeResidentHlsl, "fit_envelope_resident.hlsl", "CS_FitEnvelopeResident", cs_envelope)) {
            failure_reason = "envelope_shader_compile_failed";
            return false;
        }
        if (!compile_cs(kSettleLaunchTrialsTailHlsl, "settle_launch_trials.hlsl", "CS_SettleLaunchTrials", cs_settle,
                        D3DCOMPILE_OPTIMIZATION_LEVEL1)) {
            failure_reason = "settle_shader_compile_failed";
            return false;
        }
        if (!compile_cs(kRefineFitPass1TailHlsl, "refine_fit_pass1.hlsl", "CS_RefineFitPass1", cs_fit_pass1,
                        D3DCOMPILE_OPTIMIZATION_LEVEL3)) {
            failure_reason = "fit_pass1_shader_compile_failed";
            return false;
        }

        auto make_cb = [&](UINT bytes, ComPtr<ID3D11Buffer> &buf) -> bool {
            D3D11_BUFFER_DESC d{};
            d.ByteWidth = bytes;
            d.Usage = D3D11_USAGE_DYNAMIC;
            d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            return SUCCEEDED(device->CreateBuffer(&d, nullptr, buf.put())) && static_cast<bool>(buf);
        };
        if (!make_cb(sizeof(GpuEnvelopeConstants), cb_envelope)) {
            failure_reason = "constant_buffer_create_failed";
            return false;
        }

        ok = true;
        return true;
    }

    static D3D11Runtime &instance() {
        static auto *rt = new D3D11Runtime();
        return *rt;
    }
};

bool gpu_disabled_by_env() noexcept {
    if (const char *v = std::getenv("MTG_DISABLE_GPU"))
        return v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y';
    return false;
}

class D3D11SurfaceAccel final : public GpuSurfaceAccel {
public:
    bool init(const SourceAnalysis &a) {
        const auto &bvh = a.exterior_bvh;
        if (bvh.nodes4.empty() || bvh.leaf_tris.size() != bvh.primitives.size() || bvh.leaf_tris.empty())
            return false;
        if (bvh.nodes4.size() > 10'000'000u || bvh.leaf_tris.size() > 20'000'000u)
            return false;

        auto &rt = D3D11Runtime::instance();
        std::lock_guard lock(rt.mutex);
        if (!rt.ensure_ready_locked())
            return false;

        const auto t0 = Clock::now();
        ext_node_count_ = static_cast<std::uint32_t>(bvh.nodes4.size());
        ext_root_min_[0] = bvh.root_bounds.min.x;
        ext_root_min_[1] = bvh.root_bounds.min.y;
        ext_root_min_[2] = bvh.root_bounds.min.z;
        ext_root_max_[0] = bvh.root_bounds.max.x;
        ext_root_max_[1] = bvh.root_bounds.max.y;
        ext_root_max_[2] = bvh.root_bounds.max.z;

        std::vector<GpuBvhTri> tris(bvh.leaf_tris.size());
        for (std::size_t i = 0; i < bvh.leaf_tris.size(); ++i) {
            const auto &src = bvh.leaf_tris[i];
            const auto n = a.faces[src.face].normal;
            tris[i] = {src.v0.x, src.v0.y, src.v0.z, static_cast<std::uint32_t>(src.face),
                       src.e1.x, src.e1.y, src.e1.z, src.n2,
                       src.e2.x, src.e2.y, src.e2.z, a.faces[src.face].component,
                       n.x, n.y, n.z, check_triangle_shape(src.e1, src.e2, src.n2)};
        }
        if (!create_immutable_srv(rt.device.get(), bvh.nodes4.data(), sizeof(Bvh4Node),
                                  static_cast<UINT>(bvh.nodes4.size()), ext_nodes_buf_, ext_nodes_srv_) ||
            !create_immutable_srv(rt.device.get(), tris.data(), sizeof(GpuBvhTri),
                                  tris.size(), ext_tris_buf_, ext_tris_srv_))
            return false;

        // Upload cavity barrier BVH4 (or 1 dummy entry so SRV binding is always valid).
        const auto &cav = a.cavity_barrier_bvh;
        if (!cav.nodes4.empty() && cav.leaf_tris.size() == cav.primitives.size() && !cav.leaf_tris.empty()) {
            cav_node_count_ = static_cast<std::uint32_t>(cav.nodes4.size());
            std::vector<GpuBvhTri> ctris(cav.leaf_tris.size());
            for (std::size_t i = 0; i < cav.leaf_tris.size(); ++i) {
                const auto &src = cav.leaf_tris[i];
                const auto n = a.faces[src.face].normal;
                ctris[i] = {src.v0.x, src.v0.y, src.v0.z, static_cast<std::uint32_t>(src.face),
                            src.e1.x, src.e1.y, src.e1.z, src.n2,
                            src.e2.x, src.e2.y, src.e2.z, a.faces[src.face].component,
                            n.x, n.y, n.z, check_triangle_shape(src.e1, src.e2, src.n2)};
            }
            if (!create_immutable_srv(rt.device.get(), cav.nodes4.data(), sizeof(Bvh4Node),
                                      static_cast<UINT>(cav.nodes4.size()), cav_nodes_buf_, cav_nodes_srv_) ||
                !create_immutable_srv(rt.device.get(), ctris.data(), sizeof(GpuBvhTri),
                                      ctris.size(), cav_tris_buf_, cav_tris_srv_))
                return false;
        } else {
            cav_node_count_ = 0u;
            Bvh4Node dummy_node{};
            GpuBvhTri dummy_tri{};
            if (!create_immutable_srv(rt.device.get(), &dummy_node, sizeof(Bvh4Node), 1, cav_nodes_buf_, cav_nodes_srv_) ||
                !create_immutable_srv(rt.device.get(), &dummy_tri, sizeof(GpuBvhTri), 1, cav_tris_buf_, cav_tris_srv_))
                return false;
        }

        head_center_[0] = a.cranial.head_center.x;
        head_center_[1] = a.cranial.head_center.y;
        head_center_[2] = a.cranial.head_center.z;
        skull_radius_ = a.cranial.skull_radius;
        mm_ = a.frame.canonical_mm(1.f);
        part_z_lo_pad_ = std::max(.12f * skull_radius_, a.frame.scene_mm(10.f));
        has_open_explicit_head_ = a.explicit_head.has_value() && !a.explicit_head->closed_oriented;

        part_knot_count_ = 0u;
        part_supported_ = true;
        if (a.parting.split()) {
            if (a.parting.knots.size() > kMaxGpuPartKnots) {
                part_supported_ = false;
            } else {
                part_knot_count_ = static_cast<std::uint32_t>(a.parting.knots.size());
                for (std::size_t i = 0; i < a.parting.knots.size(); ++i) {
                    part_knots_[i][0] = a.parting.knots[i].x;
                    part_knots_[i][1] = a.parting.knots[i].y;
                    part_knots_[i][2] = a.parting.knots[i].z;
                    part_knots_[i][3] = 0.f;
                }
            }
        }

        stats_.active = true;
        stats_.backend = "d3d11";
        stats_.adapter_name = rt.adapter_name;
        stats_.fallback_reason = rt.failure_reason;
        stats_.upload_ms = elapsed_ms(t0);
        return true;
    }

    bool supports_curve_fit() const noexcept override {
        return !has_open_explicit_head_ && part_supported_;
    }

    bool nearest_exterior_batch(std::span<const GpuNearestQuery> queries,
                                std::vector<GpuNearestHit> &out) override {
        out.resize(queries.size());
        if (queries.empty())
            return true;

        auto &rt = D3D11Runtime::instance();
        std::lock_guard lock(rt.mutex);
        if (!rt.ok || !ext_nodes_srv_ || !ext_tris_srv_)
            return false;

        const auto t0 = Clock::now();
        constexpr std::size_t kMaxChunk = 2'097'152u;
        const auto capacity = std::min(queries.size(), kMaxChunk);
        if (!nearest_results_.ensure(rt.device.get(), capacity))
            return false;
        auto *ctx = rt.context.get();
        for (std::size_t offset = 0; offset < queries.size(); offset += kMaxChunk) {
            const std::size_t chunk = std::min(kMaxChunk, queries.size() - offset);
            if (!descriptors_.upload(rt, queries.subspan(offset, chunk)))
                return false;
            ctx->CSSetShader(rt.cs_nearest.get(), nullptr, 0);
            ID3D11ShaderResourceView *srvs[] = {
                ext_nodes_srv_.get(), ext_tris_srv_.get(), nullptr, nullptr, descriptors_.view.get()};
            ctx->CSSetShaderResources(0, 5, srvs);
            auto *uav = nearest_results_.view.get();
            ctx->CSSetUnorderedAccessViews(0, 1, &uav, nullptr);
            if (!dispatch_chunks(rt, chunk, 64u))
                return false;
            unbind(ctx, 5, 1);
            if (!readback(rt, nearest_results_, std::span(out).subspan(offset, chunk)))
                return false;
        }
        stats_.queries += queries.size();
        const double elapsed = elapsed_ms(t0);
        stats_.dispatch_ms += elapsed;
        return true;
    }

    bool validate_reseat_spans_batch(std::span<const GpuReseatSpanDesc> spans,
                                     std::vector<GpuReseatSpanResult> &out) override {
        out.resize(spans.size());
        if (spans.empty())
            return true;
        auto &rt = D3D11Runtime::instance();
        std::lock_guard lock(rt.mutex);
        if (!rt.ok || !rt.cs_reseat || !ext_nodes_srv_ || !ext_tris_srv_)
            return false;
        const auto t0 = Clock::now();
        auto *dev = rt.device.get();
        auto *ctx = rt.context.get();
        if (!segments_.upload(rt, spans) ||
            !flags_.ensure(dev, spans.size()))
            return false;
        ID3D11ShaderResourceView *srvs[] = {ext_nodes_srv_.get(), ext_tris_srv_.get(), nullptr, nullptr, segments_.view.get()};
        ctx->CSSetShader(rt.cs_reseat.get(), nullptr, 0);
        ctx->CSSetShaderResources(0, 5, srvs);
        ID3D11UnorderedAccessView *result_view = flags_.view.get();
        UINT initial_count = 0;
        ctx->CSSetUnorderedAccessViews(0, 1, &result_view, &initial_count);
        if (!dispatch_chunks(rt, spans.size(), 64u))
            return false;
        unbind(ctx, 5, 1);
        if (!readback(rt, flags_, std::span(out)))
            return false;
        stats_.queries += spans.size();
        stats_.dispatch_ms += elapsed_ms(t0);
        return true;
    }

    bool validate_settle_launch_trials(std::span<const GpuSettleTrialDesc> trials,
                                       std::span<const GpuSettleSegmentDesc> segments,
                                       std::vector<GpuSettleTrialResult> &out) override {
        out.resize(trials.size());
        if (trials.empty())
            return true;
        auto &rt = D3D11Runtime::instance();
        std::lock_guard lock(rt.mutex);
        if (!rt.ok || !rt.cs_settle || !ext_nodes_srv_ || !ext_tris_srv_)
            return false;
        const auto t0 = Clock::now();
        auto *dev = rt.device.get();
        auto *ctx = rt.context.get();
        if (!descriptors_.upload(rt, trials) || !segments_.upload(rt, segments) ||
            !flags_.ensure(dev, trials.size()))
            return false;
        ctx->CSSetShader(rt.cs_settle.get(), nullptr, 0);
        ID3D11ShaderResourceView *srvs[8] = {
            ext_nodes_srv_.get(), ext_tris_srv_.get(), nullptr, nullptr,
            nullptr, nullptr, descriptors_.view.get(), segments_.view.get()};
        ctx->CSSetShaderResources(0, 8, srvs);
        ID3D11UnorderedAccessView *uav = flags_.view.get();
        UINT initial_count = 0;
        ctx->CSSetUnorderedAccessViews(2, 1, &uav, &initial_count);
        if (!dispatch_chunks(rt, trials.size(), 64u))
            return false;
        unbind(ctx, 8, 3);
        if (!readback(rt, flags_, std::span(out)))
            return false;
        stats_.queries += trials.size();
        stats_.dispatch_ms += elapsed_ms(t0);
        return true;
    }

    void note_settle_launches(double elapsed_ms, std::uint32_t dispatches) override {
        stats_.settle_launches_ms += elapsed_ms;
        stats_.settle_launches_dispatches += dispatches;
    }

    void note_reseat_pack(double elapsed_ms, std::uint32_t dispatches) override {
        stats_.reseat_pack_ms += elapsed_ms;
        stats_.reseat_pack_dispatches += dispatches;
    }

    bool refine_fit_pass1_batch(std::span<const GpuFitPass1Desc> curves,
                                std::span<const precision_detail::FitPass1Point> points,
                                std::span<Vec3f> positions,
                                std::vector<GpuFitPass1Result> &out_results) override {
        out_results.resize(curves.size());
        if (curves.empty())
            return true;
        if (positions.size() != points.size())
            return false;
        for (const auto &curve : curves)
            if (curve.count < 3u || curve.pre > curve.count - 2u || curve.count > 384u ||
                std::size_t(curve.offset) + curve.count > points.size())
                return false;

        auto &rt = D3D11Runtime::instance();
        std::lock_guard lock(rt.mutex);
        if (!supports_curve_fit() || !rt.ok || !rt.cs_fit_pass1 || !ext_nodes_srv_ || !ext_tris_srv_ ||
            !cav_nodes_srv_ || !cav_tris_srv_)
            return false;
        const auto t0 = Clock::now();
        auto *dev = rt.device.get();
        auto *ctx = rt.context.get();
        if (!descriptors_.upload(rt, curves) || !fit_points_.upload(rt, points) ||
            !positions_.ensure(dev, points.size()) ||
            !flags_.ensure(dev, curves.size()))
            return false;

        ctx->CSSetShader(rt.cs_fit_pass1.get(), nullptr, 0);
        ID3D11ShaderResourceView *srvs[8] = {
            ext_nodes_srv_.get(), ext_tris_srv_.get(), cav_nodes_srv_.get(), cav_tris_srv_.get(),
            nullptr, nullptr, descriptors_.view.get(), fit_points_.view.get()};
        ctx->CSSetShaderResources(0, 8, srvs);
        ID3D11UnorderedAccessView *uavs[2] = {positions_.view.get(), flags_.view.get()};
        ctx->CSSetUnorderedAccessViews(2, 2, uavs, nullptr);
        if (!dispatch_chunks(rt, curves.size(), 1u, &stats_.fit_pass1_dispatches))
            return false;
        unbind(ctx, 8, 4);
        if (!readback(rt, flags_, std::span(out_results), positions))
            return false;
        stats_.queries += curves.size();
        const double elapsed = elapsed_ms(t0);
        stats_.dispatch_ms += elapsed;
        stats_.fit_pass1_ms += elapsed;
        return true;
    }

    bool fit_envelope_resident(std::span<const GpuCurveDesc> curves,
                               std::span<Vec3f> positions,
                               std::vector<GpuCurveResult> &out_results) override {
        // Resident envelope relaxation uses inferred-head parity and is not
        // valid for an open explicit collider. Exterior-only batch queries do
        // not take this path and remain available for that case.
        if (!supports_curve_fit())
            return false;
        out_results.resize(curves.size());
        if (curves.empty())
            return true;
        if (positions.empty() || positions.size() > 60'000'000u)
            return false;
        for (const auto &curve : curves)
            if (std::size_t(curve.offset) + curve.count > positions.size())
                return false;

        auto &rt = D3D11Runtime::instance();
        std::lock_guard lock(rt.mutex);
        if (!rt.ok || !rt.cs_envelope || !ext_nodes_srv_ || !ext_tris_srv_ || !cav_nodes_srv_ || !cav_tris_srv_)
            return false;

        const auto t0 = Clock::now();
        auto *dev = rt.device.get();
        auto *ctx = rt.context.get();

        if (!descriptors_.upload(rt, curves) || !envelope_points_.upload(rt, positions) ||
            !positions_.ensure(dev, positions.size()) ||
            !curve_results_.ensure(dev, curves.size()))
            return false;

        ctx->CSSetShader(rt.cs_envelope.get(), nullptr, 0);
        ID3D11ShaderResourceView *srvs[6] = {
            ext_nodes_srv_.get(), ext_tris_srv_.get(), cav_nodes_srv_.get(), cav_tris_srv_.get(),
            descriptors_.view.get(), envelope_points_.view.get()};
        ctx->CSSetShaderResources(0, 6, srvs);
        ID3D11UnorderedAccessView *uavs[2] = {positions_.view.get(), curve_results_.view.get()};
        ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
        if (!dispatch_chunks(rt, curves.size(), 1u, &stats_.silhouettes_dispatches))
            return false;
        unbind(ctx, 6, 2);
        if (!readback(rt, curve_results_, std::span(out_results), positions))
            return false;
        stats_.queries += curves.size();
        const double elapsed = elapsed_ms(t0);
        stats_.dispatch_ms += elapsed;
        stats_.silhouettes_ms += elapsed;
        return true;
    }

    GpuAccelStats stats() const override { return stats_; }

    bool undercoat_follicle_batch(std::span<const GpuUndercoatQuery> queries,
                                  std::vector<GpuUndercoatResult> &out) override {
        out.resize(queries.size());
        if (queries.empty())
            return true;
        auto &rt = D3D11Runtime::instance();
        std::lock_guard lock(rt.mutex);
        if (!rt.ok || !rt.cs_undercoat || !ext_nodes_srv_ || !ext_tris_srv_ || !cav_nodes_srv_ || !cav_tris_srv_)
            return false;
        const auto t0 = Clock::now();
        auto *dev = rt.device.get();
        auto *ctx = rt.context.get();
        if (!undercoat_queries_.upload(rt, queries) ||
            !undercoat_results_.ensure(dev, queries.size()))
            return false;
        ctx->CSSetShader(rt.cs_undercoat.get(), nullptr, 0);
        ID3D11ShaderResourceView *srvs[5] = {ext_nodes_srv_.get(), ext_tris_srv_.get(),
                                              cav_nodes_srv_.get(), cav_tris_srv_.get(), undercoat_queries_.view.get()};
        ctx->CSSetShaderResources(0, 5, srvs);
        ID3D11UnorderedAccessView *uav = undercoat_results_.view.get();
        UINT initial_count = 0;
        ctx->CSSetUnorderedAccessViews(0, 1, &uav, &initial_count);
        if (!dispatch_chunks(rt, queries.size(), 64u, &stats_.root_refill_dispatches))
            return false;
        unbind(ctx, 5, 1);
        if (!readback(rt, undercoat_results_, std::span(out)))
            return false;
        stats_.queries += queries.size();
        const double elapsed = elapsed_ms(t0);
        stats_.dispatch_ms += elapsed;
        stats_.root_refill_ms += elapsed;
        return true;
    }

    void note_root_streams(double elapsed_ms, std::uint32_t dispatches) override {
        stats_.root_streams_ms += elapsed_ms;
        stats_.root_streams_dispatches += dispatches;
    }

private:
    // Scalar kernels process 64 records per group. Cooperative curve kernels
    // process one. The shader base is always measured in records.
    bool dispatch_chunks(D3D11Runtime &rt, std::size_t count, UINT records_per_group,
                         std::uint32_t *stage_dispatches = nullptr) {
        auto *ctx = rt.context.get();
        ID3D11Buffer *buffer = rt.cb_envelope.get();
        ctx->CSSetConstantBuffers(0, 1, &buffer);
        GpuEnvelopeConstants cb{};
        std::memcpy(cb.ext_root_min, ext_root_min_, sizeof(ext_root_min_));
        cb.ext_node_count = ext_node_count_;
        std::memcpy(cb.ext_root_max, ext_root_max_, sizeof(ext_root_max_));
        cb.cav_node_count = cav_node_count_;
        cb.curve_count = static_cast<std::uint32_t>(count);
        std::memcpy(cb.head_center, head_center_, sizeof(head_center_));
        cb.skull_radius = skull_radius_;
        cb.mm = mm_;
        cb.part_z_lo_pad = part_z_lo_pad_;
        cb.part_knot_count = part_knot_count_;
        cb.max_passes = 42u;
        if (part_knot_count_ > 0u)
            std::memcpy(cb.part_knots, part_knots_, part_knot_count_ * sizeof(part_knots_[0]));
        constexpr std::size_t max_groups = D3D11_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
        for (std::size_t base = 0; base < count; base += max_groups * records_per_group) {
            cb.curve_base = static_cast<UINT>(base);
            const auto groups = std::min(max_groups, (count - base + records_per_group - 1u) / records_per_group);
            D3D11_MAPPED_SUBRESOURCE mapped{};
            if (FAILED(ctx->Map(buffer, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
                unbind(ctx, 12, 4);
                return false;
            }
            std::memcpy(mapped.pData, &cb, sizeof(cb));
            ctx->Unmap(buffer, 0);
            ctx->Dispatch(static_cast<UINT>(groups), 1, 1);
            ++stats_.dispatches;
            if (stage_dispatches)
                ++*stage_dispatches;
        }
        return true;
    }

    static void unbind(ID3D11DeviceContext *ctx, UINT n_srv, UINT n_uav) noexcept {
        ID3D11ShaderResourceView *null_srvs[12] = {};
        ID3D11UnorderedAccessView *null_uavs[4] = {};
        ctx->CSSetShaderResources(0, n_srv, null_srvs);
        ctx->CSSetUnorderedAccessViews(0, n_uav, null_uavs, nullptr);
        ctx->CSSetShader(nullptr, nullptr, 0);
    }

    static bool create_immutable_srv(ID3D11Device *dev, const void *data, UINT stride, std::size_t elements,
                                     ComPtr<ID3D11Buffer> &buf, ComPtr<ID3D11ShaderResourceView> &srv) {
        if (!elements || elements > std::numeric_limits<UINT>::max() / stride)
            return false;
        const auto count = static_cast<UINT>(elements);
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = stride * count;
        desc.Usage = D3D11_USAGE_IMMUTABLE;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        desc.StructureByteStride = stride;
        D3D11_SUBRESOURCE_DATA init{};
        init.pSysMem = data;
        if (FAILED(dev->CreateBuffer(&desc, &init, buf.put())) || !buf)
            return false;

        D3D11_SHADER_RESOURCE_VIEW_DESC sdesc{};
        sdesc.Format = DXGI_FORMAT_UNKNOWN;
        sdesc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
        sdesc.Buffer.FirstElement = 0;
        sdesc.Buffer.NumElements = count;
        return SUCCEEDED(dev->CreateShaderResourceView(buf.get(), &sdesc, srv.put())) && static_cast<bool>(srv);
    }

    // The immediate context is serialized by rt.mutex. Different kernels
    // can share slots of the same stride, including the one staging buffer.
    // Round to 1/8 of a power of two to absorb small changes in point counts.
    static UINT capacity_for(std::size_t count, UINT stride) {
        const auto max_count = std::numeric_limits<UINT>::max() / stride;
        if (!count || count > max_count)
            return 0;
        const auto quantum = std::max(1u, std::bit_floor(static_cast<UINT>(count)) / 8u);
        const auto rounded = (std::uint64_t(count) + quantum - 1) / quantum * quantum;
        return static_cast<UINT>(std::min<std::uint64_t>(max_count, rounded));
    }

    template<class View, UINT stride>
    struct StructuredPool {
        ComPtr<ID3D11Buffer> buffer;
        ComPtr<View> view;
        UINT capacity{};

        bool ensure(ID3D11Device *dev, std::size_t count) {
            if (!count)
                return false;
            if (count <= capacity)
                return true;
            const UINT next = capacity_for(count, stride);
            if (!next)
                return false;
            constexpr bool input = std::is_same_v<View, ID3D11ShaderResourceView>;
            D3D11_BUFFER_DESC desc{};
            desc.ByteWidth = next * stride;
            desc.Usage = D3D11_USAGE_DEFAULT;
            desc.BindFlags = input ? D3D11_BIND_SHADER_RESOURCE : D3D11_BIND_UNORDERED_ACCESS;
            desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            desc.StructureByteStride = stride;
            ComPtr<ID3D11Buffer> buf;
            ComPtr<View> new_view;
            if (FAILED(dev->CreateBuffer(&desc, nullptr, buf.put())))
                return false;
            if constexpr (input) {
                D3D11_SHADER_RESOURCE_VIEW_DESC srv{};
                srv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
                srv.Buffer.NumElements = next;
                if (FAILED(dev->CreateShaderResourceView(buf.get(), &srv, new_view.put())))
                    return false;
            } else {
                D3D11_UNORDERED_ACCESS_VIEW_DESC uav{};
                uav.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
                uav.Buffer.NumElements = next;
                if (FAILED(dev->CreateUnorderedAccessView(buf.get(), &uav, new_view.put())))
                    return false;
            }
            buffer = std::move(buf);
            view = std::move(new_view);
            capacity = next;
            return true;
        }

        template<class T>
        bool upload(D3D11Runtime &rt, std::span<T> data) {
            static_assert(std::is_same_v<View, ID3D11ShaderResourceView>);
            static_assert(sizeof(T) == stride && std::is_trivially_copyable_v<T>);
            if (!ensure(rt.device.get(), data.size()))
                return false;
            D3D11_BOX box{0, 0, 0, static_cast<UINT>(data.size_bytes()), 1, 1};
            rt.context->UpdateSubresource(buffer.get(), 0, &box, data.data(), 0, 0);
            return true;
        }
    };
    template<class T> using InputPool = StructuredPool<ID3D11ShaderResourceView, sizeof(T)>;
    template<class T> using OutputPool = StructuredPool<ID3D11UnorderedAccessView, sizeof(T)>;

    // Queue both live prefixes before a single blocking Map. No stale
    // capacity tail is transferred, even for the last partial batch.
    template<class T>
    bool readback(D3D11Runtime &rt, const OutputPool<T> &results, std::span<T> out,
                  std::span<Vec3f> positions = {}) {
        if (out.size_bytes() > std::numeric_limits<UINT>::max() - positions.size_bytes())
            return false;
        const auto bytes = out.size_bytes() + positions.size_bytes();
        if (bytes > staging_bytes_) {
            const UINT next = capacity_for(bytes, 1u);
            if (!next)
                return false;
            D3D11_BUFFER_DESC desc{};
            desc.ByteWidth = next;
            desc.Usage = D3D11_USAGE_STAGING;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            ComPtr<ID3D11Buffer> buf;
            if (FAILED(rt.device->CreateBuffer(&desc, nullptr, buf.put())))
                return false;
            staging_ = std::move(buf);
            staging_bytes_ = next;
        }
        auto *ctx = rt.context.get();
        D3D11_BOX box{0, 0, 0, static_cast<UINT>(out.size_bytes()), 1, 1};
        ctx->CopySubresourceRegion(staging_.get(), 0, 0, 0, 0, results.buffer.get(), 0, &box);
        if (!positions.empty()) {
            box.right = static_cast<UINT>(positions.size_bytes());
            ctx->CopySubresourceRegion(staging_.get(), 0, static_cast<UINT>(out.size_bytes()), 0, 0,
                                       positions_.buffer.get(), 0, &box);
        }
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(ctx->Map(staging_.get(), 0, D3D11_MAP_READ, 0, &mapped)))
            return false;
        const auto *src = static_cast<const std::byte *>(mapped.pData);
        std::memcpy(out.data(), src, out.size_bytes());
        if (!positions.empty())
            std::memcpy(positions.data(), src + out.size_bytes(), positions.size_bytes());
        ctx->Unmap(staging_.get(), 0);
        return true;
    }

    InputPool<GpuCurveDesc> descriptors_;
    InputPool<precision_detail::FitPass1Point> fit_points_;
    InputPool<Vec3f> envelope_points_;
    InputPool<GpuSettleSegmentDesc> segments_;
    InputPool<GpuUndercoatQuery> undercoat_queries_;
    OutputPool<Vec3f> positions_;
    OutputPool<GpuCurveResult> curve_results_;
    OutputPool<std::uint32_t> flags_;
    OutputPool<GpuNearestHit> nearest_results_;
    OutputPool<GpuUndercoatResult> undercoat_results_;
    ComPtr<ID3D11Buffer> staging_;
    UINT staging_bytes_{};
    static_assert(sizeof(Vec3f) == 12);

    ComPtr<ID3D11Buffer> ext_nodes_buf_, ext_tris_buf_, cav_nodes_buf_, cav_tris_buf_;
    ComPtr<ID3D11ShaderResourceView> ext_nodes_srv_, ext_tris_srv_, cav_nodes_srv_, cav_tris_srv_;
    std::uint32_t ext_node_count_{}, cav_node_count_{};
    float ext_root_min_[3]{}, ext_root_max_[3]{};
    float head_center_[3]{}, skull_radius_{}, mm_{}, part_z_lo_pad_{};
    std::uint32_t part_knot_count_{};
    float part_knots_[kMaxGpuPartKnots][4]{};
    bool has_open_explicit_head_{};
    bool part_supported_{true};
    GpuAccelStats stats_{};
};

} // namespace

std::unique_ptr<GpuSurfaceAccel> GpuSurfaceAccel::create(const SourceAnalysis &a, GpuAccelStats &attempt) {
    attempt = {};
    attempt.backend = "none";
    if (gpu_disabled_by_env()) {
        attempt.fallback_reason = "disabled_by_env";
        return nullptr;
    }
    auto accel = std::make_unique<D3D11SurfaceAccel>();
    if (!accel->init(a)) {
        auto &rt = D3D11Runtime::instance();
        {
            std::lock_guard lock(rt.mutex);
            attempt.adapter_name = rt.adapter_name;
            attempt.fallback_reason = rt.failure_reason.empty() ? "gpu_initialization_failed" : rt.failure_reason;
        }
        return nullptr;
    }
    return accel;
}

} // namespace mtg

#else

namespace mtg {

std::unique_ptr<GpuSurfaceAccel> GpuSurfaceAccel::create(const SourceAnalysis &, GpuAccelStats &attempt) {
    attempt = {};
    attempt.backend = "none";
    attempt.fallback_reason = "unsupported_platform";
    return nullptr;
}

} // namespace mtg

#endif
