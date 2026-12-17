#include "gpu_surface_accel.hpp"

#if defined(_WIN32) && !defined(__EMSCRIPTEN__)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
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
#include <mutex>
#include <string>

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
    float e1x, e1y, e1z, pad0;
    float e2x, e2y, e2z, pad1;
    float nx, ny, nz, pad2;
};

struct alignas(16) GpuDispatchConstants {
    float root_min[3];
    std::uint32_t query_count;
    float root_max[3];
    std::uint32_t node_count;
};

constexpr std::size_t kMaxGpuPartKnots = 64;

struct alignas(16) GpuEnvelopeConstants {
    float ext_root_min[3];
    std::uint32_t ext_node_count;
    float ext_root_max[3];
    std::uint32_t cav_node_count;
    float cav_root_min[3];
    std::uint32_t curve_base;
    float cav_root_max[3];
    std::uint32_t curve_count;
    float head_center[3];
    float skull_radius;
    float mm;
    float part_z_lo_pad;
    std::uint32_t part_knot_count;
    std::uint32_t max_passes;
    float part_knots[kMaxGpuPartKnots][4]; // x, y, z, 0
};

static_assert(sizeof(Bvh4Node) == 128);
static_assert(sizeof(GpuBvhTri) == 64);
static_assert(sizeof(GpuDispatchConstants) == 32);

constexpr const char *kNearestExteriorHlsl = R"HLSL(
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
    float pad0;
    float3 e2;
    float pad1;
    float3 normal;
    float pad2;
};

struct Query {
    float3 pos;
    float reach;
};

struct Result {
    float3 hit_pos;
    float distance;
    float3 hit_normal;
    int hit_face;
};

cbuffer DispatchCB : register(b0) {
    float3 g_root_min;
    uint g_query_count;
    float3 g_root_max;
    uint g_node_count;
};

StructuredBuffer<Bvh4Node> g_nodes : register(t0);
StructuredBuffer<BvhTri> g_tris : register(t1);
StructuredBuffer<Query> g_queries : register(t2);
RWStructuredBuffer<Result> g_results : register(u0);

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

[numthreads(64, 1, 1)]
void CS_NearestExteriorBatch(uint3 dtid : SV_DispatchThreadID) {
    uint qi = dtid.x;
    if (qi >= g_query_count)
        return;

    Query q = g_queries[qi];
    Result res;
    res.hit_pos = float3(0.0f, 0.0f, 0.0f);
    res.distance = 0.0f;
    res.hit_normal = float3(0.0f, 0.0f, 0.0f);
    res.hit_face = -1;

    if (!(q.reach >= 0.0f) || g_node_count == 0u) {
        g_results[qi] = res;
        return;
    }

    float limit = q.reach * q.reach;
    float root_d = box_dist2(g_root_min, g_root_max, q.pos);
    if (root_d > limit || isnan(root_d) || isinf(root_d)) {
        g_results[qi] = res;
        return;
    }

    uint stack_idx[64];
    uint stack_cnt[64];
    float stack_dist[64];
    int top = 1;
    stack_idx[0] = 0u;
    stack_cnt[0] = 0u;
    stack_dist[0] = root_d;

    int best_face = -1;
    float3 best_pos = float3(0.0f, 0.0f, 0.0f);
    float3 best_normal = float3(0.0f, 0.0f, 0.0f);

    [loop]
    while (top > 0) {
        --top;
        uint e_idx = stack_idx[top];
        uint e_cnt = stack_cnt[top];
        float e_dist = stack_dist[top];
        if (e_dist > limit)
            continue;

        if (e_cnt > 0u) {
            [loop]
            for (uint j = 0u; j < e_cnt; ++j) {
                BvhTri tri = g_tris[e_idx + j];
                float3 w = closest_weights_edges(tri.v0, tri.e1, tri.e2, q.pos);
                float3 hp = tri.v0 + tri.e1 * w.y + tri.e2 * w.z;
                float3 diff = hp - q.pos;
                float d = dot(diff, diff);
                int f = (int)tri.face;
                if (d < limit || (d == limit && (best_face < 0 || f < best_face))) {
                    limit = d;
                    best_face = f;
                    best_pos = hp;
                    best_normal = tri.normal;
                }
            }
            continue;
        }

        Bvh4Node n = g_nodes[e_idx];
        float4 dx = max(max(n.min_x - q.pos.x, q.pos.x - n.max_x), float4(0.0f, 0.0f, 0.0f, 0.0f));
        float4 dy = max(max(n.min_y - q.pos.y, q.pos.y - n.max_y), float4(0.0f, 0.0f, 0.0f, 0.0f));
        float4 dz = max(max(n.min_z - q.pos.z, q.pos.z - n.max_z), float4(0.0f, 0.0f, 0.0f, 0.0f));
        float4 d2v = dx * dx + dy * dy + dz * dz;

        uint h_idx[4];
        uint h_cnt[4];
        float h_dist[4];
        int nhit = 0;

        if (n.child.x != 0xffffffffu && d2v.x <= limit) {
            h_idx[nhit] = n.child.x; h_cnt[nhit] = n.count.x; h_dist[nhit] = d2v.x; ++nhit;
        }
        if (n.child.y != 0xffffffffu && d2v.y <= limit) {
            h_idx[nhit] = n.child.y; h_cnt[nhit] = n.count.y; h_dist[nhit] = d2v.y; ++nhit;
        }
        if (n.child.z != 0xffffffffu && d2v.z <= limit) {
            h_idx[nhit] = n.child.z; h_cnt[nhit] = n.count.z; h_dist[nhit] = d2v.z; ++nhit;
        }
        if (n.child.w != 0xffffffffu && d2v.w <= limit) {
            h_idx[nhit] = n.child.w; h_cnt[nhit] = n.count.w; h_dist[nhit] = d2v.w; ++nhit;
        }

        for (int a = 1; a < nhit; ++a) {
            uint ki = h_idx[a];
            uint kc = h_cnt[a];
            float kd = h_dist[a];
            int b = a - 1;
            while (b >= 0 && h_dist[b] > kd) {
                h_idx[b + 1] = h_idx[b];
                h_cnt[b + 1] = h_cnt[b];
                h_dist[b + 1] = h_dist[b];
                --b;
            }
            h_idx[b + 1] = ki;
            h_cnt[b + 1] = kc;
            h_dist[b + 1] = kd;
        }
        for (int k = nhit - 1; k >= 0; --k) {
            if (top < 64) {
                stack_idx[top] = h_idx[k];
                stack_cnt[top] = h_cnt[k];
                stack_dist[top] = h_dist[k];
                ++top;
            }
        }
    }

    if (best_face >= 0) {
        res.hit_pos = best_pos;
        res.distance = sqrt(max(limit, 0.0f));
        res.hit_normal = best_normal;
        res.hit_face = best_face;
    }
    g_results[qi] = res;
}
)HLSL";

constexpr const char *kFitEnvelopeResidentHlsl = R"HLSL(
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
    float pad0;
    float3 e2;
    float pad1;
    float3 normal;
    float pad2;
};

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

cbuffer EnvelopeCB : register(b0) {
    float3 g_ext_root_min;
    uint g_ext_node_count;
    float3 g_ext_root_max;
    uint g_cav_node_count;
    float3 g_cav_root_min;
    uint g_curve_base;
    float3 g_cav_root_max;
    uint g_curve_count;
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
StructuredBuffer<CurveDesc> g_curves : register(t4);
StructuredBuffer<float4> g_in_pos : register(t5);

RWStructuredBuffer<float4> g_out_pos : register(u0);
RWStructuredBuffer<CurveResult> g_out_res : register(u1);

groupshared float3 s_pos[64];
groupshared float3 s_seat[64];
groupshared uint s_ver[64];
groupshared uint2 s_clean[64];
groupshared float3 s_dl[64];
groupshared float3 s_dr[64];
groupshared float3 s_dp[64];
groupshared float s_reduce[32];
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

bool nearest_exterior_gpu(float3 p, float reach, out float3 hit_pos, out float3 hit_normal, out float out_dist) {
    hit_pos = float3(0.0f, 0.0f, 0.0f);
    hit_normal = float3(0.0f, 0.0f, 0.0f);
    out_dist = 0.0f;
    if (!(reach >= 0.0f) || g_ext_node_count == 0u)
        return false;
    float limit = reach * reach;
    float root_d = box_dist2(g_ext_root_min, g_ext_root_max, p);
    if (root_d > limit || isnan(root_d) || isinf(root_d))
        return false;

    uint2 stack[48]; // x = (idx << 5) | (cnt & 31), y = asuint(dist)
    int top = 1;
    stack[0] = uint2(0u, asuint(root_d));

    int best_face = -1;
    [loop]
    while (top > 0) {
        --top;
        uint2 st = stack[top];
        uint e_idx = st.x >> 5;
        uint e_cnt = st.x & 31u;
        float e_dist = asfloat(st.y);
        if (e_dist > limit)
            continue;
        if (e_cnt > 0u) {
            for (uint tj = 0u; tj < e_cnt; ++tj) {
                BvhTri tri = g_ext_tris[e_idx + tj];
                float3 w = closest_weights_edges(tri.v0, tri.e1, tri.e2, p);
                float3 hp = tri.v0 + tri.e1 * w.y + tri.e2 * w.z;
                float3 diff = hp - p;
                float d = dot(diff, diff);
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

        uint2 hits[4];
        int nhit = 0;
        if (n.child.x != 0xffffffffu && d2v.x <= limit) { hits[nhit] = uint2((n.child.x << 5) | (n.count.x & 31u), asuint(d2v.x)); ++nhit; }
        if (n.child.y != 0xffffffffu && d2v.y <= limit) { hits[nhit] = uint2((n.child.y << 5) | (n.count.y & 31u), asuint(d2v.y)); ++nhit; }
        if (n.child.z != 0xffffffffu && d2v.z <= limit) { hits[nhit] = uint2((n.child.z << 5) | (n.count.z & 31u), asuint(d2v.z)); ++nhit; }
        if (n.child.w != 0xffffffffu && d2v.w <= limit) { hits[nhit] = uint2((n.child.w << 5) | (n.count.w & 31u), asuint(d2v.w)); ++nhit; }
        for (int a = 1; a < nhit; ++a) {
            uint2 kv = hits[a]; float kd = asfloat(kv.y);
            int b = a - 1;
            while (b >= 0 && asfloat(hits[b].y) > kd) {
                hits[b + 1] = hits[b]; --b;
            }
            hits[b + 1] = kv;
        }
        for (int k = nhit - 1; k >= 0; --k) {
            if (top < 48) {
                stack[top] = hits[k]; ++top;
            }
        }
    }
    if (best_face >= 0) {
        out_dist = sqrt(max(limit, 0.0f));
        return true;
    }
    return false;
}

bool ray_box_hit(float3 bmin, float3 bmax, float3 orig, float3 inv_d, float tmax) {
    float3 t0 = (bmin - orig) * inv_d;
    float3 t1 = (bmax - orig) * inv_d;
    float3 lo = min(t0, t1);
    float3 hi = max(t0, t1);
    float tmin = max(max(lo.x, lo.y), max(lo.z, 0.0f));
    float tmx = min(min(hi.x, hi.y), min(hi.z, tmax));
    return tmin <= tmx;
}

bool ray_tri_hit(BvhTri tri, float3 orig, float3 dir, float tmax) {
    float3 pvec = cross(dir, tri.e2);
    float det = dot(tri.e1, pvec);
    if (abs(det) < 1e-12f)
        return false;
    float inv_det = 1.0f / det;
    float3 tvec = orig - tri.v0;
    float u = dot(tvec, pvec) * inv_det;
    if (u < -1e-6f || u > 1.0f + 1e-6f)
        return false;
    float3 qvec = cross(tvec, tri.e1);
    float v = dot(dir, qvec) * inv_det;
    if (v < -1e-6f || u + v > 1.0f + 1e-6f)
        return false;
    float t = dot(tri.e2, qvec) * inv_det;
    return t >= 0.0f && t <= tmax;
}

bool crosses_cavity_gpu(float3 a, float3 b) {
    if (g_cav_node_count == 0u)
        return false;
    float3 d = b - a;
    float len = length(d);
    if (len <= 1e-8f)
        return false;
    float eps = min(len * 0.001f, 1e-6f);
    float3 dir = d / len;
    float3 orig = a + dir * eps;
    float tmax = len - 2.0f * eps;
    if (tmax <= 0.0f)
        return false;
    float3 inv_d = float3(
        abs(dir.x) > 1e-12f ? (1.0f / dir.x) : 1e30f,
        abs(dir.y) > 1e-12f ? (1.0f / dir.y) : 1e30f,
        abs(dir.z) > 1e-12f ? (1.0f / dir.z) : 1e30f);
    if (!ray_box_hit(g_cav_root_min, g_cav_root_max, orig, inv_d, tmax))
        return false;

    uint stack[48];
    int top = 1;
    stack[0] = 0u;
    [loop]
    while (top > 0) {
        --top;
        uint st = stack[top];
        uint e_idx = st >> 5;
        uint e_cnt = st & 31u;
        if (e_cnt > 0u) {
            bool hit_cav = false;
            for (uint tj = 0u; tj < e_cnt; ++tj) {
                if (ray_tri_hit(g_cav_tris[e_idx + tj], orig, dir, tmax)) {
                    hit_cav = true;
                    break;
                }
            }
            if (hit_cav)
                return true;
            continue;
        }
        Bvh4Node n = g_cav_nodes[e_idx];
        float4 tx0 = (n.min_x - orig.x) * inv_d.x;
        float4 tx1 = (n.max_x - orig.x) * inv_d.x;
        float4 ty0 = (n.min_y - orig.y) * inv_d.y;
        float4 ty1 = (n.max_y - orig.y) * inv_d.y;
        float4 tz0 = (n.min_z - orig.z) * inv_d.z;
        float4 tz1 = (n.max_z - orig.z) * inv_d.z;
        float4 tmin = max(max(min(tx0, tx1), min(ty0, ty1)), max(min(tz0, tz1), float4(0.0f, 0.0f, 0.0f, 0.0f)));
        float4 tmx = min(min(max(tx0, tx1), max(ty0, ty1)), min(max(tz0, tz1), float4(tmax, tmax, tmax, tmax)));
        if (n.child.x != 0xffffffffu && tmin.x <= tmx.x && top < 48) { stack[top] = (n.child.x << 5) | (n.count.x & 31u); ++top; }
        if (n.child.y != 0xffffffffu && tmin.y <= tmx.y && top < 48) { stack[top] = (n.child.y << 5) | (n.count.y & 31u); ++top; }
        if (n.child.z != 0xffffffffu && tmin.z <= tmx.z && top < 48) { stack[top] = (n.child.z << 5) | (n.count.z & 31u); ++top; }
        if (n.child.w != 0xffffffffu && tmin.w <= tmx.w && top < 48) { stack[top] = (n.child.w << 5) | (n.count.w & 31u); ++top; }
    }
    return false;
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
    float denom = max(b.x - a.x, 1e-12f);
    float t = saturate((x - a.x) / denom);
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

void warp_max_to_shared(uint tid, float val) {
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
    for (seg = tid + 1u; seg <= last; seg += 32u) {
        float3 p0 = s_pos[seg - 1u];
        float3 p1 = s_pos[seg];
        bool ext = seg > join;
        [loop]
        for (int k = 0; k < 4; ++k) {
            float t = 0.25f * float(k + 1);
            float3 d = eval_correction(lerp(p0, p1, t), ext, raised);
            local_err = max(local_err, length(d) / g_mm);
        }
    }
    warp_max_to_shared(tid, local_err);
    if (tid == 0u) {
        s_init_err = s_reduce[0];
        s_limit_passes = (s_reduce[0] > 3.1f) ? 42u : 18u;
        s_active = (s_reduce[0] > 0.0f && s_needs_cpu == 0u) ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 1: GPU-resident iterative relaxation (uniform cbuffer bound for cs_5_0 barrier safety).
    [loop]
    for (uint it = 0u; it < g_max_passes; ++it) {
        if (s_active != 0u) {
            if (tid == 0u) {
                s_any_moved = 0u;
                s_passes_done = it + 1u;
            }
            for (j = tid; j < n; j += 32u) {
                s_dl[j] = float3(0.0f, 0.0f, 0.0f);
                s_dr[j] = float3(0.0f, 0.0f, 0.0f);
                s_dp[j] = float3(0.0f, 0.0f, 0.0f);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // 1a. Surface correction on dirty segments.
        if (s_active != 0u) {
            for (seg = tid + 1u; seg <= last; seg += 32u) {
                uint v0 = s_ver[seg - 1u];
                uint v1 = s_ver[seg];
                if (s_clean[seg].x == v0 && s_clean[seg].y == v1)
                    continue;
                float3 p0 = s_pos[seg - 1u];
                float3 p1 = s_pos[seg];
                bool ext = seg > join;
                float3 acc_l = float3(0.0f, 0.0f, 0.0f);
                float3 acc_r = float3(0.0f, 0.0f, 0.0f);
                [loop]
                for (int k = 0; k < 4; ++k) {
                    float t = 0.25f * float(k + 1);
                    float3 delta = eval_correction(lerp(p0, p1, t), ext, raised);
                    if (length(delta) >= 0.003f * g_mm) {
                        float u = 1.0f - t;
                        float w = 0.47f / (t * t + u * u);
                        acc_l += delta * (w * u);
                        acc_r += delta * (w * t);
                    }
                }
                s_dl[seg] = acc_l;
                s_dr[seg] = acc_r;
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
            }
            for (j = tid; j < n; j += 32u) {
                s_dl[j] = float3(0.0f, 0.0f, 0.0f);
                s_dp[j] = float3(0.0f, 0.0f, 0.0f);
                s_dr[j] = float3(0.0f, 0.0f, 0.0f);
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
            for (j = tid; j < n; j += 32u) {
                s_dl[j] = float3(0.0f, 0.0f, 0.0f);
                s_dr[j] = float3(0.0f, 0.0f, 0.0f);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // 1c. Chord length clamp for exterior spans (join+1..last).
        if (s_active != 0u) {
            for (seg = tid + 1u; seg <= last; seg += 32u) {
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
    warp_max_to_shared(tid, local_after);
    float after_err = s_reduce[0];
    warp_max_to_shared(tid, local_turn);
    float peak_turn = s_reduce[0];

    bool need_cpu = (s_needs_cpu != 0u);
    bool was_active = (!need_cpu) && (s_init_err > 0.0f);
    bool maybe_accept = was_active && (s_geom_ok != 0u) && (after_err < s_init_err - 0.20f) && (peak_turn <= 0.732f);
    if (maybe_accept) {
        for (j = tid; j < n; j += 32u)
            g_out_pos[desc.offset + j] = float4(s_pos[j], 0.0f);
    }
    if (tid == 0u) {
        CurveResult r;
        r.initial_error = s_init_err;
        r.after_error = after_err;
        r.peak_turn = peak_turn;
        if (need_cpu)
            r.packed = (1u << 17);
        else if (!was_active)
            r.packed = 0u;
        else
            r.packed = (s_passes_done & 0xffffu) | (1u << 16) | (maybe_accept ? (1u << 18) : 0u);
        g_out_res[ci] = r;
    }
}
)HLSL";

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
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<ID3D11ComputeShader> cs_nearest;
    ComPtr<ID3D11ComputeShader> cs_envelope;
    ComPtr<ID3D11Buffer> cb_dispatch;
    ComPtr<ID3D11Buffer> cb_envelope;

    bool ensure_ready_locked() {
        if (initialized)
            return ok;
        initialized = true;
        d3d11_dll = LoadLibraryA("d3d11.dll");
        d3dcompiler_dll = LoadLibraryA("d3dcompiler_47.dll");
        if (!d3d11_dll || !d3dcompiler_dll)
            return false;
        auto create_device = reinterpret_cast<FnD3D11CreateDevice>(GetProcAddress(d3d11_dll, "D3D11CreateDevice"));
        auto compile_fn = reinterpret_cast<FnD3DCompile>(GetProcAddress(d3dcompiler_dll, "D3DCompile"));
        if (!create_device || !compile_fn)
            return false;

        const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
        D3D_FEATURE_LEVEL actual = D3D_FEATURE_LEVEL_11_0;
        HRESULT hr = create_device(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, D3D11_CREATE_DEVICE_SINGLETHREADED,
                                   levels, 2, D3D11_SDK_VERSION, device.put(), &actual, context.put());
        if (FAILED(hr) || !device || !context)
            return false;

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

        auto compile_cs = [&](const char *src, const char *name, const char *entry,
                              ComPtr<ID3D11ComputeShader> &out_cs) -> bool {
            constexpr UINT kFlags = D3DCOMPILE_OPTIMIZATION_LEVEL3;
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

        if (!compile_cs(kNearestExteriorHlsl, "nearest_exterior.hlsl", "CS_NearestExteriorBatch", cs_nearest))
            return false;
        if (!compile_cs(kFitEnvelopeResidentHlsl, "fit_envelope_resident.hlsl", "CS_FitEnvelopeResident", cs_envelope))
            return false;

        auto make_cb = [&](UINT bytes, ComPtr<ID3D11Buffer> &buf) -> bool {
            D3D11_BUFFER_DESC d{};
            d.ByteWidth = bytes;
            d.Usage = D3D11_USAGE_DYNAMIC;
            d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            return SUCCEEDED(device->CreateBuffer(&d, nullptr, buf.put())) && static_cast<bool>(buf);
        };
        if (!make_cb(sizeof(GpuDispatchConstants), cb_dispatch) ||
            !make_cb(sizeof(GpuEnvelopeConstants), cb_envelope))
            return false;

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
                       src.e1.x, src.e1.y, src.e1.z, 0.f,
                       src.e2.x, src.e2.y, src.e2.z, 0.f,
                       n.x, n.y, n.z, 0.f};
        }
        if (!create_immutable_srv(rt.device.get(), bvh.nodes4.data(), sizeof(Bvh4Node),
                                  static_cast<UINT>(bvh.nodes4.size()), ext_nodes_buf_, ext_nodes_srv_) ||
            !create_immutable_srv(rt.device.get(), tris.data(), sizeof(GpuBvhTri),
                                  static_cast<UINT>(tris.size()), ext_tris_buf_, ext_tris_srv_))
            return false;

        // Upload cavity barrier BVH4 (or 1 dummy entry so SRV binding is always valid).
        const auto &cav = a.cavity_barrier_bvh;
        if (!cav.nodes4.empty() && cav.leaf_tris.size() == cav.primitives.size() && !cav.leaf_tris.empty()) {
            cav_node_count_ = static_cast<std::uint32_t>(cav.nodes4.size());
            cav_root_min_[0] = cav.root_bounds.min.x;
            cav_root_min_[1] = cav.root_bounds.min.y;
            cav_root_min_[2] = cav.root_bounds.min.z;
            cav_root_max_[0] = cav.root_bounds.max.x;
            cav_root_max_[1] = cav.root_bounds.max.y;
            cav_root_max_[2] = cav.root_bounds.max.z;
            std::vector<GpuBvhTri> ctris(cav.leaf_tris.size());
            for (std::size_t i = 0; i < cav.leaf_tris.size(); ++i) {
                const auto &src = cav.leaf_tris[i];
                const auto n = a.faces[src.face].normal;
                ctris[i] = {src.v0.x, src.v0.y, src.v0.z, static_cast<std::uint32_t>(src.face),
                            src.e1.x, src.e1.y, src.e1.z, 0.f,
                            src.e2.x, src.e2.y, src.e2.z, 0.f,
                            n.x, n.y, n.z, 0.f};
            }
            if (!create_immutable_srv(rt.device.get(), cav.nodes4.data(), sizeof(Bvh4Node),
                                      static_cast<UINT>(cav.nodes4.size()), cav_nodes_buf_, cav_nodes_srv_) ||
                !create_immutable_srv(rt.device.get(), ctris.data(), sizeof(GpuBvhTri),
                                      static_cast<UINT>(ctris.size()), cav_tris_buf_, cav_tris_srv_))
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
        stats_.upload_ms = elapsed_ms(t0);
        return true;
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
        if (!ensure_query_capacity(rt.device.get(), std::min(queries.size(), kMaxChunk)))
            return false;

        auto *ctx = rt.context.get();
        ctx->CSSetShader(rt.cs_nearest.get(), nullptr, 0);
        ID3D11ShaderResourceView *srvs[3] = {ext_nodes_srv_.get(), ext_tris_srv_.get(), query_srv_.get()};
        ctx->CSSetShaderResources(0, 3, srvs);
        ID3D11UnorderedAccessView *uavs[1] = {result_uav_.get()};
        ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        ID3D11Buffer *cbs[1] = {rt.cb_dispatch.get()};
        ctx->CSSetConstantBuffers(0, 1, cbs);

        for (std::size_t offset = 0; offset < queries.size(); offset += kMaxChunk) {
            const std::size_t chunk = std::min(kMaxChunk, queries.size() - offset);
            D3D11_MAPPED_SUBRESOURCE mq{};
            if (FAILED(ctx->Map(query_buf_.get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mq))) {
                unbind(ctx, 3, 1);
                return false;
            }
            std::memcpy(mq.pData, queries.data() + offset, chunk * sizeof(GpuNearestQuery));
            ctx->Unmap(query_buf_.get(), 0);

            D3D11_MAPPED_SUBRESOURCE mcb{};
            if (FAILED(ctx->Map(rt.cb_dispatch.get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mcb))) {
                unbind(ctx, 3, 1);
                return false;
            }
            GpuDispatchConstants cb{};
            std::memcpy(cb.root_min, ext_root_min_, sizeof(ext_root_min_));
            cb.query_count = static_cast<std::uint32_t>(chunk);
            std::memcpy(cb.root_max, ext_root_max_, sizeof(ext_root_max_));
            cb.node_count = ext_node_count_;
            std::memcpy(mcb.pData, &cb, sizeof(cb));
            ctx->Unmap(rt.cb_dispatch.get(), 0);

            ctx->Dispatch(static_cast<UINT>((chunk + 63u) / 64u), 1, 1);
            D3D11_BOX box{0, 0, 0, static_cast<UINT>(chunk * sizeof(GpuNearestHit)), 1, 1};
            ctx->CopySubresourceRegion(staging_buf_.get(), 0, 0, 0, 0, result_buf_.get(), 0, &box);
            D3D11_MAPPED_SUBRESOURCE mr{};
            if (FAILED(ctx->Map(staging_buf_.get(), 0, D3D11_MAP_READ, 0, &mr))) {
                unbind(ctx, 3, 1);
                return false;
            }
            std::memcpy(out.data() + offset, mr.pData, chunk * sizeof(GpuNearestHit));
            ctx->Unmap(staging_buf_.get(), 0);
            ++stats_.dispatches;
        }
        unbind(ctx, 3, 1);
        stats_.queries += queries.size();
        stats_.dispatch_ms += elapsed_ms(t0);
        return true;
    }

    bool fit_envelope_resident(std::span<const GpuCurveDesc> curves,
                               std::span<const float> in_pos_xyz4,
                               std::vector<float> &out_pos_xyz4,
                               std::vector<GpuCurveResult> &out_results) override {
        if (has_open_explicit_head_ || !part_supported_)
            return false;
        out_results.resize(curves.size());
        out_pos_xyz4.resize(in_pos_xyz4.size());
        if (curves.empty() || in_pos_xyz4.empty())
            return true;
        const std::size_t n_pts = in_pos_xyz4.size() / 4;
        if (n_pts * 4 != in_pos_xyz4.size() || n_pts > 60'000'000u)
            return false;

        auto &rt = D3D11Runtime::instance();
        std::lock_guard lock(rt.mutex);
        if (!rt.ok || !rt.cs_envelope || !ext_nodes_srv_ || !ext_tris_srv_ || !cav_nodes_srv_ || !cav_tris_srv_)
            return false;

        const auto t0 = Clock::now();
        auto *dev = rt.device.get();
        auto *ctx = rt.context.get();

        ComPtr<ID3D11Buffer> curves_buf, in_pos_buf, out_pos_buf, out_pos_stage, out_res_buf, out_res_stage;
        ComPtr<ID3D11ShaderResourceView> curves_srv, in_pos_srv;
        ComPtr<ID3D11UnorderedAccessView> out_pos_uav, out_res_uav;

        if (!create_immutable_srv(dev, curves.data(), sizeof(GpuCurveDesc),
                                  static_cast<UINT>(curves.size()), curves_buf, curves_srv) ||
            !create_immutable_srv(dev, in_pos_xyz4.data(), 16,
                                  static_cast<UINT>(n_pts), in_pos_buf, in_pos_srv))
            return false;

        if (!create_uav_and_staging(dev, 16, static_cast<UINT>(n_pts), out_pos_buf, out_pos_uav, out_pos_stage) ||
            !create_uav_and_staging(dev, sizeof(GpuCurveResult), static_cast<UINT>(curves.size()),
                                    out_res_buf, out_res_uav, out_res_stage))
            return false;

        ctx->CSSetShader(rt.cs_envelope.get(), nullptr, 0);
        ID3D11ShaderResourceView *srvs[6] = {
            ext_nodes_srv_.get(), ext_tris_srv_.get(),
            cav_nodes_srv_.get(), cav_tris_srv_.get(),
            curves_srv.get(), in_pos_srv.get()
        };
        ctx->CSSetShaderResources(0, 6, srvs);
        ID3D11UnorderedAccessView *uavs[2] = {out_pos_uav.get(), out_res_uav.get()};
        ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
        ID3D11Buffer *cbs[1] = {rt.cb_envelope.get()};
        ctx->CSSetConstantBuffers(0, 1, cbs);

        GpuEnvelopeConstants cb{};
        std::memcpy(cb.ext_root_min, ext_root_min_, sizeof(ext_root_min_));
        cb.ext_node_count = ext_node_count_;
        std::memcpy(cb.ext_root_max, ext_root_max_, sizeof(ext_root_max_));
        cb.cav_node_count = cav_node_count_;
        std::memcpy(cb.cav_root_min, cav_root_min_, sizeof(cav_root_min_));
        std::memcpy(cb.cav_root_max, cav_root_max_, sizeof(cav_root_max_));
        cb.curve_count = static_cast<std::uint32_t>(curves.size());
        std::memcpy(cb.head_center, head_center_, sizeof(head_center_));
        cb.skull_radius = skull_radius_;
        cb.mm = mm_;
        cb.part_z_lo_pad = part_z_lo_pad_;
        cb.part_knot_count = part_knot_count_;
        cb.max_passes = 42u;
        if (part_knot_count_ > 0u)
            std::memcpy(cb.part_knots, part_knots_, part_knot_count_ * sizeof(part_knots_[0]));

        constexpr std::size_t kMaxGroups = 65535u;
        for (std::size_t base = 0; base < curves.size(); base += kMaxGroups) {
            const UINT groups = static_cast<UINT>(std::min(kMaxGroups, curves.size() - base));
            cb.curve_base = static_cast<std::uint32_t>(base);
            D3D11_MAPPED_SUBRESOURCE mcb{};
            if (FAILED(ctx->Map(rt.cb_envelope.get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mcb))) {
                unbind(ctx, 6, 2);
                return false;
            }
            std::memcpy(mcb.pData, &cb, sizeof(cb));
            ctx->Unmap(rt.cb_envelope.get(), 0);
            ctx->Dispatch(groups, 1, 1);
            ++stats_.dispatches;
        }

        ctx->CopyResource(out_res_stage.get(), out_res_buf.get());
        ctx->CopyResource(out_pos_stage.get(), out_pos_buf.get());

        D3D11_MAPPED_SUBRESOURCE mr{}, mp{};
        if (FAILED(ctx->Map(out_res_stage.get(), 0, D3D11_MAP_READ, 0, &mr))) {
            unbind(ctx, 6, 2);
            return false;
        }
        std::memcpy(out_results.data(), mr.pData, curves.size() * sizeof(GpuCurveResult));
        ctx->Unmap(out_res_stage.get(), 0);

        if (FAILED(ctx->Map(out_pos_stage.get(), 0, D3D11_MAP_READ, 0, &mp))) {
            unbind(ctx, 6, 2);
            return false;
        }
        std::memcpy(out_pos_xyz4.data(), mp.pData, in_pos_xyz4.size() * sizeof(float));
        ctx->Unmap(out_pos_stage.get(), 0);

        unbind(ctx, 6, 2);
        stats_.queries += curves.size();
        stats_.dispatch_ms += elapsed_ms(t0);
        return true;
    }

    GpuAccelStats stats() const noexcept override { return stats_; }

private:
    static void unbind(ID3D11DeviceContext *ctx, UINT n_srv, UINT n_uav) noexcept {
        ID3D11ShaderResourceView *null_srvs[8] = {};
        ID3D11UnorderedAccessView *null_uavs[4] = {};
        ctx->CSSetShaderResources(0, n_srv, null_srvs);
        ctx->CSSetUnorderedAccessViews(0, n_uav, null_uavs, nullptr);
        ctx->CSSetShader(nullptr, nullptr, 0);
    }

    static bool create_immutable_srv(ID3D11Device *dev, const void *data, UINT stride, UINT count,
                                     ComPtr<ID3D11Buffer> &buf, ComPtr<ID3D11ShaderResourceView> &srv) {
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

    static bool create_uav_and_staging(ID3D11Device *dev, UINT stride, UINT count,
                                       ComPtr<ID3D11Buffer> &buf, ComPtr<ID3D11UnorderedAccessView> &uav,
                                       ComPtr<ID3D11Buffer> &stage) {
        D3D11_BUFFER_DESC rdesc{};
        rdesc.ByteWidth = stride * count;
        rdesc.Usage = D3D11_USAGE_DEFAULT;
        rdesc.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        rdesc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        rdesc.StructureByteStride = stride;
        if (FAILED(dev->CreateBuffer(&rdesc, nullptr, buf.put())) || !buf)
            return false;

        D3D11_UNORDERED_ACCESS_VIEW_DESC udesc{};
        udesc.Format = DXGI_FORMAT_UNKNOWN;
        udesc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        udesc.Buffer.NumElements = count;
        if (FAILED(dev->CreateUnorderedAccessView(buf.get(), &udesc, uav.put())) || !uav)
            return false;

        D3D11_BUFFER_DESC sdesc{};
        sdesc.ByteWidth = stride * count;
        sdesc.Usage = D3D11_USAGE_STAGING;
        sdesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        return SUCCEEDED(dev->CreateBuffer(&sdesc, nullptr, stage.put())) && static_cast<bool>(stage);
    }

    bool ensure_query_capacity(ID3D11Device *dev, std::size_t count) {
        if (count <= io_capacity_)
            return true;
        std::size_t next_cap = std::max<std::size_t>(count, io_capacity_ ? io_capacity_ * 2 : 65536u);
        next_cap = std::min<std::size_t>(next_cap, 2'097'152u);

        ComPtr<ID3D11Buffer> q_buf, r_buf, s_buf;
        ComPtr<ID3D11ShaderResourceView> q_srv;
        ComPtr<ID3D11UnorderedAccessView> r_uav;

        D3D11_BUFFER_DESC qdesc{};
        qdesc.ByteWidth = static_cast<UINT>(next_cap * sizeof(GpuNearestQuery));
        qdesc.Usage = D3D11_USAGE_DYNAMIC;
        qdesc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        qdesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        qdesc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        qdesc.StructureByteStride = sizeof(GpuNearestQuery);
        if (FAILED(dev->CreateBuffer(&qdesc, nullptr, q_buf.put())))
            return false;
        D3D11_SHADER_RESOURCE_VIEW_DESC qsdesc{};
        qsdesc.Format = DXGI_FORMAT_UNKNOWN;
        qsdesc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
        qsdesc.Buffer.NumElements = static_cast<UINT>(next_cap);
        if (FAILED(dev->CreateShaderResourceView(q_buf.get(), &qsdesc, q_srv.put())))
            return false;

        if (!create_uav_and_staging(dev, sizeof(GpuNearestHit), static_cast<UINT>(next_cap), r_buf, r_uav, s_buf))
            return false;

        query_buf_ = std::move(q_buf);
        query_srv_ = std::move(q_srv);
        result_buf_ = std::move(r_buf);
        result_uav_ = std::move(r_uav);
        staging_buf_ = std::move(s_buf);
        io_capacity_ = next_cap;
        return true;
    }

    ComPtr<ID3D11Buffer> ext_nodes_buf_, ext_tris_buf_, cav_nodes_buf_, cav_tris_buf_;
    ComPtr<ID3D11ShaderResourceView> ext_nodes_srv_, ext_tris_srv_, cav_nodes_srv_, cav_tris_srv_;
    ComPtr<ID3D11Buffer> query_buf_, result_buf_, staging_buf_;
    ComPtr<ID3D11ShaderResourceView> query_srv_;
    ComPtr<ID3D11UnorderedAccessView> result_uav_;
    std::size_t io_capacity_{};
    std::uint32_t ext_node_count_{}, cav_node_count_{};
    float ext_root_min_[3]{}, ext_root_max_[3]{};
    float cav_root_min_[3]{}, cav_root_max_[3]{};
    float head_center_[3]{}, skull_radius_{}, mm_{}, part_z_lo_pad_{};
    std::uint32_t part_knot_count_{};
    float part_knots_[kMaxGpuPartKnots][4]{};
    bool has_open_explicit_head_{};
    bool part_supported_{true};
    GpuAccelStats stats_{};
};

} // namespace

std::unique_ptr<GpuSurfaceAccel> GpuSurfaceAccel::create(const SourceAnalysis &a) {
    if (gpu_disabled_by_env())
        return nullptr;
    auto accel = std::make_unique<D3D11SurfaceAccel>();
    if (!accel->init(a))
        return nullptr;
    return accel;
}

} // namespace mtg

#else

namespace mtg {

std::unique_ptr<GpuSurfaceAccel> GpuSurfaceAccel::create(const SourceAnalysis &) {
    return nullptr;
}

} // namespace mtg

#endif
