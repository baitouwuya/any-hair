#include "mesh_to_groom_c_api.h"
#ifdef MTG_BUILD_CARDS_V2
#include "any_hair_cards_c_api.h"
#include <bit>
#include <stdexcept>
#include <unordered_map>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <queue>
#include <utility>
#include <vector>

#ifdef __EMSCRIPTEN__
#  include <emscripten/emscripten.h>
#  define MTG_WASM_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#  define MTG_WASM_EXPORT extern "C"
#endif

// Worker validates this packed WebGPU contract independently of MTG_ABI_VERSION.
constexpr uint32_t GPU_PHYSICS_LAYOUT = 1u;
constexpr uint32_t XPBD_GUIDE_PTS = 16u;
constexpr uint32_t XPBD_GUIDES_PER_GROUP = 32u;
constexpr uint32_t XPBD_GUIDE_BUDGET = 1800u;
static_assert(sizeof(float) == 4 && sizeof(uint32_t) == 4 && sizeof(int32_t) == 4);
#ifdef __EMSCRIPTEN__
static_assert(sizeof(void*) == 4 || sizeof(void*) == 8, "Worker pointers are wasm32 or wasm64 addresses");
#endif

struct MtgGpuPack {
    uint32_t point_count{};
    uint32_t curve_count{};
    uint32_t strip_index_count{};
    uint32_t xpbd_guide_count{};
    std::vector<float> parent_pts;       // 16 floats (64B) per point
    std::vector<float> shade_pts;        // 12 floats (48B) per point
    std::vector<uint32_t> links;         // 4 uint32 (16B) per point
    std::vector<float> curves_meta;      // 4 floats (16B) per curve
    std::vector<uint32_t> strip_indices; // triangle-strip indices with 0xFFFFFFFF restart
    std::array<uint32_t, 101> density_index_counts{}; // O(1) drawIndexed count for density in [0..100]%
    std::vector<float> guide_lines;      // 3 floats per vertex (line-list)
    // Two vec4<f32> per station: (world rest position, inverse line mass),
    // (next edge length, arc back to the last hard pin, pin weight, cohesion mate + 1).
    std::vector<float> xpbd_guides;
    // Two vec4<f32> per parent point: (guide index, fractional knot, surface hold,
    // local-swing flag), (world rest offset from the interpolated guide center, 0).
    std::vector<float> xpbd_skin_binds;
    float reference_color[3]{0.08f, 0.06f, 0.05f};
    float tip_radius_world{0.0001f};
};

struct MtgWasmSession {
    MtgOutputGroom groom{};
    bool facial{};
    MtgGpuPack gpu{};
    ~MtgWasmSession() {
        if (groom.owner) {
            mtg_free_groom(&groom);
        }
    }
};

static std::vector<float> rgba8_to_rgba32f(const uint8_t* src, uint32_t w, uint32_t h) {
    if (h && w > std::vector<float>{}.max_size() / 4u / h) throw std::bad_alloc{};
    const std::size_t count = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4u;
    std::vector<float> out(count);
    constexpr float inv = 1.0f / 255.0f;
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = static_cast<float>(src[i]) * inv;
    }
    return out;
}

struct V3 {
    float x{}, y{}, z{};
};
static inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static inline float vdot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline float vlen(V3 a) { return std::sqrt(vdot(a, a)); }
static V3 vnorm(V3 a, V3 fallback) {
    const float l = vlen(a);
    return l > 1e-8f ? a * (1.f / l) : fallback;
}
static V3 point(const float* pos, uint32_t i) {
    return {pos[3u * i], pos[3u * i + 1u], pos[3u * i + 2u]};
}

static float smoother01(float x) {
    const float t = std::clamp(x, 0.f, 1.f);
    return t * t * t * (10.f + t * (-15.f + t * 6.f));
}

struct PhysicsGuide {
    std::array<V3, XPBD_GUIDE_PTS> points{};
    std::array<float, XPBD_GUIDE_PTS> arc{};
    std::array<uint32_t, XPBD_GUIDE_PTS> mate{}; // global particle index + 1
    float gather_u{};
    uint32_t pin_end{};
    bool rigid{};

    // Budgeted followers keep their own emergence arc on the selected spine.
    float knot(float u, float source_gather) const {
        const float last = float(XPBD_GUIDE_PTS - 1u);
        if (u == source_gather) return float(pin_end);
        if (u < source_gather) return float(pin_end) * u / source_gather;
        return float(pin_end) + (last - float(pin_end)) * (u - source_gather) / (1.f - source_gather);
    }
    float knot(float u) const { return knot(u, gather_u); }
};

static bool rigid_mount(const MtgCurveBuffers& curves, uint32_t ci) {
    return curves.updo_region[ci] == MTG_UPDO_CAP || curves.updo_region[ci] == MTG_UPDO_COIL;
}

// V046's three implicit heat steps on the deviation from the free-span chord.
// The hard pin prefix and tip are Dirichlet boundaries, so resampling and
// fairing never shift either attachment or authored end point.
static void fair_free_spine(PhysicsGuide& guide) {
    const uint32_t span = XPBD_GUIDE_PTS - 1u - guide.pin_end;
    if (guide.rigid || span < 2u) return;
    const float ratio = float(span) / 5.f;
    const float weight = .18f * ratio * ratio;
    const float diagonal = 1.f + 2.f * weight;
    const V3 a = guide.points[guide.pin_end], b = guide.points.back();
    std::array<V3, XPBD_GUIDE_PTS> chord{}, residual{};
    std::array<float, XPBD_GUIDE_PTS> upper{};
    upper[0] = -weight / diagonal;
    for (uint32_t i = 1; i < span; ++i) {
        chord[i] = a + (b - a) * (float(i) / float(span));
        residual[i] = guide.points[guide.pin_end + i] - chord[i];
        upper[i] = -weight / (diagonal + weight * upper[i - 1u]);
    }
    for (uint32_t step = 0; step < 3u; ++step) {
        for (uint32_t i = 1; i < span; ++i) {
            const float denom = i == 1u ? diagonal : (diagonal + weight * upper[i - 2u]);
            residual[i] = (residual[i] + residual[i - 1u] * weight) * (1.f / denom);
        }
        for (uint32_t i = span - 1u; i > 1u; --i) {
            residual[i - 1u] = residual[i - 1u] - residual[i] * upper[i - 2u];
        }
    }
    for (uint32_t i = 1; i < span; ++i) guide.points[guide.pin_end + i] = chord[i] + residual[i];
}

static void resample_physics_guide(PhysicsGuide& guide, uint32_t start, uint32_t last,
                                   auto arc_at, auto position_at) {
    constexpr uint32_t knots = XPBD_GUIDE_PTS - 1u;
    uint32_t lo = start;
    for (uint32_t k = 0; k <= knots; ++k) {
        const float u = k < guide.pin_end
            ? guide.gather_u * float(k) / float(guide.pin_end)
            : std::lerp(guide.gather_u, 1.f, float(k - guide.pin_end) / float(knots - guide.pin_end));
        while (lo + 1u < last && arc_at(lo + 1u) < u) ++lo;
        const float u0 = arc_at(lo), u1 = arc_at(lo + 1u);
        const float t = std::clamp((u - u0) / std::max(u1 - u0, 1e-8f), 0.f, 1.f);
        const V3 a = position_at(lo), b = position_at(lo + 1u);
        // Preserve an authored emergence knot even when its arc interval is tiny.
        guide.points[k] = k == knots ? position_at(last) : (u == u1 ? b : a + (b - a) * t);
    }
    fair_free_spine(guide);
    for (uint32_t k = 1; k < XPBD_GUIDE_PTS; ++k) {
        guide.arc[k] = guide.arc[k - 1u] + vlen(guide.points[k] - guide.points[k - 1u]);
    }
}

static PhysicsGuide build_physics_guide(const MtgOutputGroom& groom, uint32_t ci) {
    const auto& curves = groom.curves;
    const auto& points = groom.points;
    const uint32_t start = uint32_t(curves.offsets[ci]);
    const uint32_t last = uint32_t(curves.offsets[ci + 1]) - 1u;
    const uint32_t gather = start + uint32_t(std::clamp(curves.scalp_gather_end[ci], 0, int32_t(last - start - 1u)));
    constexpr uint32_t knots = XPBD_GUIDE_PTS - 1u;
    PhysicsGuide guide;
    // Pin at least two knots and put an actual knot at the end of the scalp gather.
    // Both donors and followers use the native frozen station, with this same remap.
    guide.gather_u = std::clamp(points.xpbd_bind_u[gather], 1.f / float(knots), 0.999f);
    guide.pin_end = std::clamp(uint32_t(std::lround(guide.gather_u * float(knots))), 1u, knots - 1u);
    guide.rigid = rigid_mount(curves, ci) || guide.pin_end >= knots - 2u;
    resample_physics_guide(guide, start, last, [&](uint32_t i) { return points.xpbd_bind_u[i]; },
                           [&](uint32_t i) { return point(points.positions_xyz, i); });
    return guide;
}

// The source groom ABI can expose more guides than the V046 live budget.
// Preserve the producer mapping at ordinary counts. Above budget, cover the
// launch, middle and tip geometry with a deterministic farthest-point subset.
static std::vector<int32_t> limit_physics_guides(
    std::vector<PhysicsGuide>& guides, std::vector<std::pair<int32_t, int32_t>>& groups,
    std::vector<int32_t>& donor_to_sim, float skull_radius) {
    const uint32_t count = uint32_t(guides.size());
    std::vector<int32_t> old_to_new(count, -1);
    if (count <= XPBD_GUIDE_BUDGET) {
        std::iota(old_to_new.begin(), old_to_new.end(), 0);
        return old_to_new;
    }
    struct Shape { V3 launch, middle, tip; float length; };
    std::vector<Shape> shapes;
    shapes.reserve(count);
    for (const auto& guide : guides) {
        shapes.push_back({guide.points[guide.pin_end], guide.points[(guide.pin_end + 15u) / 2u],
                          guide.points.back(), guide.arc.back() - guide.arc[guide.pin_end]});
    }
    const float plait_penalty = 16.f * skull_radius * skull_radius;
    std::vector<float> distance(count, std::numeric_limits<float>::infinity());
    std::vector<uint32_t> nearest(count, 0u);
    std::vector<uint32_t> chosen(count, 0u);
    uint32_t pick = 0u;
    for (uint32_t k = 0; k < XPBD_GUIDE_BUDGET; ++k) {
        chosen[pick] = 1u;
        nearest[pick] = pick;
        const auto& a = shapes[pick];
        float farthest = -1.f;
        uint32_t next = pick;
        for (uint32_t i = 0; i < count; ++i) {
            if (chosen[i]) continue;
            const auto& b = shapes[i];
            const V3 dp = a.launch - b.launch, dm = a.middle - b.middle, dt = a.tip - b.tip;
            const float length_delta = a.length - b.length;
            float d = 2.f * vdot(dp, dp) + vdot(dm, dm) + vdot(dt, dt) + length_delta * length_delta;
            if ((groups[pick].first == 0 || groups[i].first == 0) && groups[pick] != groups[i]) d += plait_penalty;
            if (d < distance[i]) {
                distance[i] = d;
                nearest[i] = pick;
            }
            if (distance[i] > farthest) {
                farthest = distance[i];
                next = i;
            }
        }
        pick = next;
    }
    // Compact in group order so cross-guide constraints remain workgroup-local.
    uint32_t kept = 0u;
    for (uint32_t i = 0; i < count; ++i) {
        if (!chosen[i]) continue;
        old_to_new[i] = int32_t(kept);
        guides[kept] = guides[i];
        groups[kept] = groups[i];
        ++kept;
    }
    // Followers can use a nearby donor. A braid's axial binding requires its own spine.
    for (auto& slot : donor_to_sim) {
        slot = slot >= 0 && uint32_t(slot) < count ? old_to_new[nearest[uint32_t(slot)]] : -1;
    }
    guides.resize(kept);
    groups.resize(kept);
    return old_to_new;
}

// V046 links only designated groups. Within each GPU batch, match an unpaired
// station to a nearby, aligned station of another donor in the same lock/plait.
// A station is in at most one pair, so the unilateral Jacobi update is symmetric.
static void pair_guide_stations(std::vector<PhysicsGuide>& guides,
                                const std::vector<std::pair<int32_t, int32_t>>& groups) {
    struct Candidate { uint32_t a, b; float cost; };
    std::vector<Candidate> candidates;
    for (uint32_t first = 0; first < guides.size(); first += XPBD_GUIDES_PER_GROUP) {
        const uint32_t end = std::min(uint32_t(guides.size()), first + XPBD_GUIDES_PER_GROUP);
        candidates.clear();
        for (uint32_t i = first; i < end; ++i) {
            const auto& a = guides[i];
            for (uint32_t j = i + 1u; j < end && groups[i] == groups[j]; ++j) {
                const auto& b = guides[j];
                const float span = std::min(a.arc.back() - a.arc[a.pin_end], b.arc.back() - b.arc[b.pin_end]);
                if (span <= 1e-6f) continue;
                const float radius = (groups[i].first == 0 ? .18f : .22f) * span;
                for (uint32_t k = a.pin_end + 1u; k <= 12u; ++k) {
                    const V3 ta = a.points[k + 1u] - a.points[k - 1u];
                    for (uint32_t l = b.pin_end + 1u; l <= 12u; ++l) {
                        const float arc_gap = (a.arc[k] - a.arc[a.pin_end]) - (b.arc[l] - b.arc[b.pin_end]);
                        if (std::abs(arc_gap) >= .22f * span) continue;
                        const V3 d = a.points[k] - b.points[l];
                        const float sq = vdot(d, d);
                        if (sq <= 1e-12f || sq >= radius * radius) continue;
                        const V3 tb = b.points[l + 1u] - b.points[l - 1u];
                        const float la = vlen(ta);
                        if (la <= 1e-7f || vdot(ta, tb) < .40f * la * vlen(tb)) continue;
                        const float axial = vdot(d, ta) / la;
                        candidates.push_back({i * XPBD_GUIDE_PTS + k, j * XPBD_GUIDE_PTS + l,
                                              sq + .45f * arc_gap * arc_gap + 2.f * axial * axial});
                    }
                }
            }
        }
        std::stable_sort(candidates.begin(), candidates.end(), [](auto a, auto b) { return a.cost < b.cost; });
        for (const auto& pair : candidates) {
            auto& a = guides[pair.a / XPBD_GUIDE_PTS].mate[pair.a % XPBD_GUIDE_PTS];
            auto& b = guides[pair.b / XPBD_GUIDE_PTS].mate[pair.b % XPBD_GUIDE_PTS];
            if (a == 0u && b == 0u) { a = pair.b + 1u; b = pair.a + 1u; }
        }
    }
}

// Both Cards and strand grooms feed the same GuideRestParticle array in xpbd.wgsl.
static void pack_physics_guides(std::vector<float>& packed, const std::vector<PhysicsGuide>& sim_guides,
                                float world_units_per_meter) {
    packed.reserve(sim_guides.size() * XPBD_GUIDE_PTS * 8u);
    for (const auto& guide : sim_guides) {
        const float free_m = (guide.arc.back() - guide.arc[guide.pin_end]) / world_units_per_meter;
        const float bang_keep = std::clamp(.18f / std::max(free_m, .09f), 1.f, 1.85f);
        for (uint32_t k = 0; k < XPBD_GUIDE_PTS; ++k) {
            const bool pinned = k <= guide.pin_end;
            const float left = k > 0 ? guide.arc[k] - guide.arc[k - 1u] : 0.f;
            const float right = k + 1u < XPBD_GUIDE_PTS ? guide.arc[k + 1u] - guide.arc[k] : 0.f;
            // The native strand topology uses a 2.5 mm effective width and
            // 0.18 kg/m². Lump half of each incident segment onto the knot.
            const float line_length_m = .5f * (left + right) / world_units_per_meter;
            const float inv_mass = pinned ? 0.f : 1.f / (.0025f * .18f * std::max(line_length_m, .0001f));
            float pin = 1.f;
            if (!pinned) {
                const uint32_t j = k - guide.pin_end;
                if (j == 1u) pin = .030f;
                else if (j == 2u) pin = .0088f;
                else {
                    const uint32_t n = XPBD_GUIDE_PTS - 1u - guide.pin_end;
                    pin = std::lerp(.0017f, .00060f, float(j - 3u) / float(std::max(1u, n - 3u)));
                }
                pin *= bang_keep;
            }
            const V3 p = guide.points[k];
            packed.insert(packed.end(), {p.x, p.y, p.z, inv_mass, right,
                std::max(0.f, guide.arc[k] - guide.arc[guide.pin_end]), pin, float(guide.mate[k])});
        }
    }
}

MTG_WASM_EXPORT void* mtg_wasm_alloc(uint32_t bytes) {
    return std::malloc(bytes ? bytes : 1u);
}

MTG_WASM_EXPORT void mtg_wasm_free_buf(void* ptr) {
    std::free(ptr);
}

MTG_WASM_EXPORT const char* mtg_wasm_last_error(void) {
    return mtg_last_error();
}

MTG_WASM_EXPORT int32_t mtg_wasm_abi_version(void) {
    return static_cast<int32_t>(mtg_abi_version());
}

static thread_local bool solve_out_of_memory = false;

MTG_WASM_EXPORT uint32_t mtg_wasm_solve_out_of_memory() {
    return solve_out_of_memory ? 1u : 0u;
}

// Texture storage and all borrowed views live through either synchronous native solve.
template<class Solve>
static auto with_source_mesh(
    uint32_t vertex_count,
    uint32_t triangle_count,
    const float* positions_xyz,
    const int32_t* triangle_indices,
    const float* triangle_uv,
    const float* colors_rgba,
    uint32_t color_domain,
    uint32_t base_tex_w,
    uint32_t base_tex_h,
    const uint8_t* base_tex_rgba8,
    uint32_t norm_tex_w,
    uint32_t norm_tex_h,
    const uint8_t* norm_tex_rgba8,
    float base_r,
    float base_g,
    float base_b,
    Solve&& solve
) {
    std::vector<float> base_tex_f32;
    std::vector<float> norm_tex_f32;

    MtgTextureView base_tex{};
    MtgTextureView norm_tex{};
    MtgMaterialView mat{};
    bool has_material = false;

    if (base_tex_rgba8 && base_tex_w > 0 && base_tex_h > 0 && triangle_uv) {
        base_tex_f32 = rgba8_to_rgba32f(base_tex_rgba8, base_tex_w, base_tex_h);
        base_tex.struct_size = sizeof(MtgTextureView);
        base_tex.width = base_tex_w;
        base_tex.height = base_tex_h;
        base_tex.row_order = MTG_ROW_V1_FIRST;
        base_tex.row_stride_bytes = static_cast<uint64_t>(base_tex_w) * 16u;
        base_tex.byte_count = static_cast<uint64_t>(base_tex_f32.size()) * sizeof(float);
        base_tex.pixels_rgba = base_tex_f32.data();
        base_tex.encoding = MTG_RGB_SRGB;
        base_tex.wrap_u = MTG_WRAP_REPEAT;
        base_tex.wrap_v = MTG_WRAP_REPEAT;
        mat.base_color = &base_tex;
        has_material = true;
    }

    if (norm_tex_rgba8 && norm_tex_w > 0 && norm_tex_h > 0 && triangle_uv) {
        norm_tex_f32 = rgba8_to_rgba32f(norm_tex_rgba8, norm_tex_w, norm_tex_h);
        norm_tex.struct_size = sizeof(MtgTextureView);
        norm_tex.width = norm_tex_w;
        norm_tex.height = norm_tex_h;
        norm_tex.row_order = MTG_ROW_V1_FIRST;
        norm_tex.row_stride_bytes = static_cast<uint64_t>(norm_tex_w) * 16u;
        norm_tex.byte_count = static_cast<uint64_t>(norm_tex_f32.size()) * sizeof(float);
        norm_tex.pixels_rgba = norm_tex_f32.data();
        norm_tex.encoding = MTG_RGB_NORMAL_GL;
        norm_tex.wrap_u = MTG_WRAP_REPEAT;
        norm_tex.wrap_v = MTG_WRAP_REPEAT;
        mat.normal_gl = &norm_tex;
        has_material = true;
    }

    if (base_r >= 0.0f && base_g >= 0.0f && base_b >= 0.0f) {
        mat.base_color_linear_rgb[0] = base_r;
        mat.base_color_linear_rgb[1] = base_g;
        mat.base_color_linear_rgb[2] = base_b;
        has_material = true;
    } else {
        mat.base_color_linear_rgb[0] = 0.03f;
        mat.base_color_linear_rgb[1] = 0.02f;
        mat.base_color_linear_rgb[2] = 0.02f;
    }

    MtgInputMesh src{};
    src.struct_size = sizeof(MtgInputMesh);
    src.abi_version = MTG_ABI_VERSION;
    src.vertex_count = vertex_count;
    src.triangle_count = triangle_count;
    src.positions_xyz = positions_xyz;
    src.triangle_indices = triangle_indices;
    src.triangle_uv = triangle_uv;
    src.normal_triangle_uv = nullptr;
    src.colors_rgba = color_domain ? colors_rgba : nullptr;
    src.materials = has_material ? &mat : nullptr;
    src.triangle_material_slot = nullptr;
    src.material_count = has_material ? 1u : 0u;
    src.color_domain = color_domain;

    return solve(src);
}

static MtgWasmSession* solve_groom_session(const MtgInputMesh& src,
    const MtgSolveConfig* head_config, const MtgFacialGroomConfig* facial_config) {
    auto session = std::make_unique<MtgWasmSession>();
    session->groom.struct_size = sizeof(MtgOutputGroom);
    session->groom.abi_version = MTG_ABI_VERSION;

    session->facial = facial_config != nullptr;
    const MtgStatus st = facial_config
        ? mtg_solve_facial_groom_v1(&src, facial_config, &session->groom)
        : mtg_solve_groom(&src, head_config, &session->groom);
    if (st != MTG_OK) {
        solve_out_of_memory = st == MTG_OUT_OF_MEMORY;
        return nullptr;
    }
    return session.release();
}

static MtgInputMesh make_head_mesh(uint32_t vertices, uint32_t triangles, const float* positions,
                                   const int32_t* indices) {
    MtgInputMesh head{};
    if (vertices && triangles && positions && indices) {
        head.struct_size = sizeof(head);
        head.abi_version = MTG_ABI_VERSION;
        head.vertex_count = vertices;
        head.triangle_count = triangles;
        head.positions_xyz = positions;
        head.triangle_indices = indices;
    }
    return head;
}

static MtgSolveConfig make_head_config(const MtgInputMesh& head, uint32_t front_axis,
    uint32_t parting_mode, uint32_t seed, uint32_t strand_count, uint32_t points_per_curve,
    uint32_t flow_precision, uint32_t thread_count, float root_radius_mm, float tip_radius_mm,
    float volume_loft, float head_clearance_mm) {
    MtgSolveConfig cfg{};
    cfg.struct_size = sizeof(MtgSolveConfig);
    cfg.abi_version = MTG_ABI_VERSION;
    cfg.front_axis = front_axis;
    cfg.parting_mode = parting_mode;
    cfg.seed = seed ? seed : 519201u;
    cfg.strand_count = strand_count;
    cfg.points_per_curve = points_per_curve ? points_per_curve : 24u;
    cfg.max_macro_locks = 0u;
#if defined(__EMSCRIPTEN_PTHREADS__)
    cfg.thread_count = thread_count ? thread_count : 8u;
#else
    (void)thread_count;
    cfg.thread_count = 1u;
#endif
    cfg.flow_precision = flow_precision;
    cfg.meters_per_world_unit = 1.0;
    cfg.root_radius_mm = root_radius_mm > 0.0f ? root_radius_mm : 0.108f;
    cfg.tip_radius_mm = tip_radius_mm > 0.0f ? tip_radius_mm : 0.028f;
    cfg.volume_loft = volume_loft > 0.0f ? volume_loft : 1.0f;
    cfg.scalp_inset_ratio = 0.022f;
    cfg.head_clearance_mm = head_clearance_mm >= 0.0f ? head_clearance_mm : 1.5f;
    cfg.depth_step_mm = 2.5f;
    cfg.fallback_color_linear_rgb[0] = 0.0033f;
    cfg.fallback_color_linear_rgb[1] = 0.0024f;
    cfg.fallback_color_linear_rgb[2] = 0.0027f;
    cfg.head_mesh = head.vertex_count ? &head : nullptr;
    return cfg;
}

MTG_WASM_EXPORT MtgWasmSession* mtg_wasm_solve(
    uint32_t vertex_count,
    uint32_t triangle_count,
    const float* positions_xyz,
    const int32_t* triangle_indices,
    const float* triangle_uv,
    const float* colors_rgba,
    uint32_t color_domain,
    uint32_t base_tex_w,
    uint32_t base_tex_h,
    const uint8_t* base_tex_rgba8,
    uint32_t norm_tex_w,
    uint32_t norm_tex_h,
    const uint8_t* norm_tex_rgba8,
    float base_r,
    float base_g,
    float base_b,
    uint32_t head_vertex_count,
    uint32_t head_triangle_count,
    const float* head_positions_xyz,
    const int32_t* head_triangle_indices,
    uint32_t front_axis,
    uint32_t parting_mode,
    uint32_t seed,
    uint32_t strand_count,
    uint32_t points_per_curve,
    uint32_t flow_precision,
    uint32_t thread_count,
    float root_radius_mm,
    float tip_radius_mm,
    float volume_loft,
    float head_clearance_mm
) try {
    solve_out_of_memory = false;
    const auto head = make_head_mesh(head_vertex_count, head_triangle_count, head_positions_xyz, head_triangle_indices);
    const auto cfg = make_head_config(head, front_axis, parting_mode, seed, strand_count, points_per_curve,
                                      flow_precision, thread_count, root_radius_mm, tip_radius_mm,
                                      volume_loft, head_clearance_mm);
    return with_source_mesh(vertex_count, triangle_count, positions_xyz, triangle_indices, triangle_uv,
                         colors_rgba, color_domain, base_tex_w, base_tex_h, base_tex_rgba8,
                         norm_tex_w, norm_tex_h, norm_tex_rgba8, base_r, base_g, base_b,
                         [&](const MtgInputMesh& src) { return solve_groom_session(src, &cfg, nullptr); });
} catch (const std::bad_alloc&) {
    solve_out_of_memory = true;
    return nullptr;
}

static_assert(sizeof(MtgFacialGroomConfig) == (sizeof(void*) == 8 ? 112u : 104u));

// Keep counts as i32 even in memory64. Only pointer arguments and the session
// handle change width; JS never writes native structs or pointer-sized fields.
MTG_WASM_EXPORT MtgWasmSession* mtg_wasm_solve_facial(
    uint32_t vertex_count,
    uint32_t triangle_count,
    const float* positions_xyz,
    const int32_t* triangle_indices,
    const float* triangle_uv,
    const float* colors_rgba,
    uint32_t color_domain,
    uint32_t base_tex_w,
    uint32_t base_tex_h,
    const uint8_t* base_tex_rgba8,
    uint32_t norm_tex_w,
    uint32_t norm_tex_h,
    const uint8_t* norm_tex_rgba8,
    float base_r,
    float base_g,
    float base_b,
    uint32_t base_vertex_count, uint32_t base_triangle_count, const float* base_positions,
    const int32_t* base_indices, const float* base_uv,
    uint32_t collider_vertex_count, uint32_t collider_triangle_count,
    const float* collider_positions, const int32_t* collider_indices,
    uint32_t preset, uint32_t flags, uint32_t guide_count, uint32_t render_count,
    uint32_t points_per_curve, uint32_t seed, uint32_t forward_axis, uint32_t up_axis,
    uint32_t auto_scale_normalize, uint32_t thread_count,
    float length_scale, float density_scale, float width_scale, float launch_angle_deg,
    float clump_strength, float frizz_strength, float curl_strength, float edge_feather,
    float mouth_setback, float manual_scale_mult
) try {
    MtgFacialGroomConfig cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.version = MTG_FACIAL_GROOM_V1_VERSION;
    cfg.preset = preset;
    cfg.flags = flags;
    cfg.guide_count = guide_count;
    cfg.render_count = render_count;
    cfg.points_per_curve = points_per_curve;
    cfg.seed = seed;
    cfg.forward_axis = forward_axis;
    cfg.up_axis = up_axis;
    cfg.auto_scale_normalize = auto_scale_normalize;
#if defined(__EMSCRIPTEN_PTHREADS__)
    cfg.thread_count = thread_count;
#else
    (void)thread_count;
    cfg.thread_count = 1u;
#endif
    cfg.length_scale = length_scale;
    cfg.density_scale = density_scale;
    cfg.width_scale = width_scale;
    cfg.launch_angle_deg = launch_angle_deg;
    cfg.clump_strength = clump_strength;
    cfg.frizz_strength = frizz_strength;
    cfg.curl_strength = curl_strength;
    cfg.edge_feather = edge_feather;
    cfg.mouth_setback = mouth_setback;
    cfg.manual_scale_mult = manual_scale_mult;

    MtgInputMesh base{}, collider{};
    MtgScalpInputV1 skin{};
    if (base_vertex_count || base_triangle_count || base_positions || base_indices || base_uv) {
        base.struct_size = sizeof(base);
        base.abi_version = MTG_ABI_VERSION;
        base.vertex_count = base_vertex_count;
        base.triangle_count = base_triangle_count;
        base.positions_xyz = base_positions;
        base.triangle_indices = base_indices;
        base.triangle_uv = base_uv;
        skin.struct_size = sizeof(skin);
        skin.version = MTG_SCALP_INPUT_V1_VERSION;
        skin.mesh = &base;
        cfg.base_mesh = &skin;
    }
    if (collider_vertex_count || collider_triangle_count || collider_positions || collider_indices) {
        collider.struct_size = sizeof(collider);
        collider.abi_version = MTG_ABI_VERSION;
        collider.vertex_count = collider_vertex_count;
        collider.triangle_count = collider_triangle_count;
        collider.positions_xyz = collider_positions;
        collider.triangle_indices = collider_indices;
        cfg.collider_mesh = &collider;
    }
    solve_out_of_memory = false;
    return with_source_mesh(vertex_count, triangle_count, positions_xyz, triangle_indices, triangle_uv,
                         colors_rgba, color_domain, base_tex_w, base_tex_h, base_tex_rgba8,
                         norm_tex_w, norm_tex_h, norm_tex_rgba8, base_r, base_g, base_b,
                         [&](const MtgInputMesh& src) { return solve_groom_session(src, nullptr, &cfg); });
} catch (const std::bad_alloc&) {
    solve_out_of_memory = true;
    return nullptr;
}

#ifdef MTG_BUILD_CARDS_V2
// Keep the native atlas owner, but expose only flat, independently typed streams.
struct MtgWasmCardsSession {
    AhCardsV2Output cards;
    std::vector<float> positions, normals, tangents, uvs, colors;
    std::vector<uint32_t> indices;
    std::vector<float> xpbd_guides, xpbd_skin_binds;
    std::array<float, 16> collider_params{};

    MtgWasmCardsSession() {
        // The native empty-output validation also checks the wasm32 padding bytes.
        std::memset(&cards, 0, sizeof(cards));
        cards.struct_size = sizeof(cards);
        cards.abi_version = AH_CARDS_ABI_VERSION_2;
    }
    MtgWasmCardsSession(const MtgWasmCardsSession&) = delete;
    MtgWasmCardsSession& operator=(const MtgWasmCardsSession&) = delete;
    ~MtgWasmCardsSession() { ah_free_cards_v2(&cards); }
};

static thread_local bool cards_out_of_memory;
static thread_local const char* cards_wrapper_error;

static V3 vcross(V3 a, V3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

struct CardCorner {
    uint32_t vertex, u_bits, v_bits;
    bool mirrored;
    bool operator==(const CardCorner&) const = default;
};
struct CardCornerHash {
    std::size_t operator()(const CardCorner& k) const noexcept {
        uint32_t h = k.vertex;
        for (auto word : {k.u_bits, k.v_bits, uint32_t(k.mirrored)})
            h ^= word + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

static std::vector<uint32_t> pack_cards(MtgWasmCardsSession& s) {
    const auto& c = s.cards;
    std::vector<uint32_t> source_vertex_index;
    source_vertex_index.reserve(c.vertex_count);
    std::unordered_map<CardCorner, uint32_t, CardCornerHash> remap;
    remap.reserve(c.vertex_count);
    s.indices.reserve(c.index_count);
    std::vector<V3> tangent_sum;
    std::vector<float> tangent_sign;
    const auto bits = [](float x) { return x == 0.f ? 0u : std::bit_cast<uint32_t>(x); };
    const auto vec = [](const float* xyz) { return V3{xyz[0], xyz[1], xyz[2]}; };
    for (uint32_t i = 0; i < c.index_count; i += 3) {
        const auto* tri = c.indices + i;
        const auto* uv = c.index_uv + 2u * i;
        const auto p = vec(c.vertices[tri[0]].position);
        const auto e1 = vec(c.vertices[tri[1]].position) - p;
        const auto e2 = vec(c.vertices[tri[2]].position) - p;
        const float u1 = uv[2] - uv[0], v1 = uv[3] - uv[1];
        const float u2 = uv[4] - uv[0], v2 = uv[5] - uv[1];
        const float det = u1 * v2 - u2 * v1;
        // Only the derivative directions matter (avoid division by tiny UV areas).
        // Native triangles are CCW. Use the UV Jacobian sign once per triangle:
        // even at a smooth tube cap, all three glTF TANGENT.w values must agree.
        const bool mirrored = det < 0.f;
        const float sign = mirrored ? -1.f : 1.f;
        const V3 du = det == 0.f ? V3{} : (e1 * v2 - e2 * v1) * sign;
        for (uint32_t k = 0; k < 3; ++k) {
            const auto& v = c.vertices[tri[k]];
            const float u = uv[2u * k], v_coord = uv[2u * k + 1u];
            // Corner UVs are authoritative: tube wraps and independent caps cannot
            // share a GPU vertex if UV or tangent handedness differs.
            const auto [entry, inserted] = remap.try_emplace(
                CardCorner{tri[k], bits(u), bits(v_coord), mirrored}, uint32_t(tangent_sum.size()));
            const uint32_t index = entry->second;
            if (inserted) {
                // Motion rows address welded vertices, not corners or packed GPU indices.
                source_vertex_index.push_back(tri[k]);
                s.positions.insert(s.positions.end(), v.position, v.position + 3);
                s.normals.insert(s.normals.end(), v.normal, v.normal + 3);
                s.uvs.insert(s.uvs.end(), {u, v_coord});
                s.colors.insert(s.colors.end(), v.linear_rgba, v.linear_rgba + 4);
                tangent_sum.push_back({});
                tangent_sign.push_back(sign);
            }
            tangent_sum[index] = tangent_sum[index] + du;
            s.indices.push_back(index);
        }
    }
    s.tangents.reserve(tangent_sum.size() * 4u);
    for (std::size_t i = 0; i < tangent_sum.size(); ++i) {
        const auto n = vnorm(vec(s.normals.data() + 3u * i), {0, 0, 1});
        const auto t = tangent_sum[i];
        const auto axis = std::abs(n.z) < .9f ? V3{0, 0, 1} : V3{0, 1, 0};
        const auto ortho = t - n * vdot(n, t);
        const float length = std::hypot(ortho.x, ortho.y, ortho.z);
        const auto dir = length > 0.f && std::isfinite(length)
            ? V3{ortho.x / length, ortho.y / length, ortho.z / length} : vnorm(vcross(axis, n), {1, 0, 0});
        s.tangents.insert(s.tangents.end(), {dir.x, dir.y, dir.z, tangent_sign[i]});
    }
    return source_vertex_index;
}

static void pack_cards_motion(MtgWasmCardsSession& s, const AhCardsMotionRig& rig,
                              const std::vector<uint32_t>& source_vertex_index) {
    const bool has_collider = rig.skull_radius > 0.f && rig.head_radii[0] > 0.f &&
                              rig.head_radii[1] > 0.f && rig.head_radii[2] > 0.f;
    s.collider_params = {
        rig.head_center[0], rig.head_center[1], rig.head_center[2], rig.skull_radius,
        rig.head_radii[0], rig.head_radii[1], rig.head_radii[2], rig.neck_z_bottom,
        rig.neck_center_xy[0], rig.neck_center_xy[1], rig.neck_top_radii_xy[0], rig.neck_top_radii_xy[1],
        rig.neck_bottom_radii_xy[0], rig.neck_bottom_radii_xy[1], rig.neck_z_top, has_collider ? 1.f : 0.f};

    constexpr uint32_t last = XPBD_GUIDE_PTS - 1u;
    // Rows are contiguous ranges in the *source* mesh. Only simulate guides with
    // a moving row: WLR's scalp shell has a two-point guide but just a root row.
    std::vector<uint32_t> vertex_row(s.cards.vertex_count, rig.row_count);
    std::vector<float> gather(rig.guide_count, -1.f);
    std::vector<uint32_t> donors;
    for (uint32_t i = 0; i < rig.row_count; ++i) {
        const auto& row = rig.rows[i];
        if (row.layer_id == AH_CARD_LAYER_LINING || row.guide_id >= rig.guide_count ||
            row.first_vertex > s.cards.vertex_count || row.vertex_count > s.cards.vertex_count - row.first_vertex) continue;
        const auto& g = rig.guides[row.guide_id];
        if (g.point_count < 2u || g.first_point > rig.point_count || g.point_count > rig.point_count - g.first_point ||
            g.emergence_index >= g.point_count - 1u || row.segment >= g.point_count - 1u) continue;
        const auto* points = rig.points + g.first_point;
        // Realistic rows can fall inside a segment; Anime rings/apices typically
        // land on its endpoints. Both carry full pin-to-tip arc, never atlas V.
        const float u = std::lerp(points[row.segment].scalp_arc_u, points[row.segment + 1u].scalp_arc_u, row.fraction);
        if (!(std::abs(u - row.scalp_arc_u) <= 1e-5f)) continue;
        std::fill_n(vertex_row.begin() + row.first_vertex, row.vertex_count, i);
        const float emergence = points[g.emergence_index].scalp_arc_u;
        if (gather[row.guide_id] < 0.f && emergence >= 0.f && row.scalp_arc_u > emergence && emergence < 1.f) {
            gather[row.guide_id] = emergence;
            donors.push_back(row.guide_id);
        }
    }

    // The shared limiter/pairer uses kind 0 for plaits. Sort before compaction
    // and only form reciprocal mates inside the final 32-guide workgroups.
    const auto group = [&](uint32_t id) -> std::pair<int32_t, int32_t> {
        const auto& g = rig.guides[id];
        const int32_t kind = g.group_kind == AH_CARD_MOTION_BRAID ? 0 : g.group_kind == AH_CARD_MOTION_TAIL ? 1 : 2;
        return {kind, int32_t(g.motion_group_id)};
    };
    std::stable_sort(donors.begin(), donors.end(), [&](uint32_t a, uint32_t b) { return group(a) < group(b); });
    std::vector<int32_t> donor_to_sim(rig.guide_count, -1);
    std::vector<PhysicsGuide> guides;
    std::vector<std::pair<int32_t, int32_t>> groups;
    guides.reserve(donors.size());
    groups.reserve(donors.size());
    for (uint32_t id : donors) {
        const auto& g = rig.guides[id];
        const auto* points = rig.points + g.first_point;
        PhysicsGuide guide;
        guide.gather_u = gather[id];
        guide.pin_end = guide.gather_u == 0.f ? 0u :
            std::clamp(uint32_t(std::lround(guide.gather_u * float(last))), 1u, last - 1u);
        resample_physics_guide(guide, 0, g.point_count - 1u,
            [&](uint32_t i) { return points[i].scalp_arc_u; },
            [&](uint32_t i) {
                const auto& p = points[i].position;
                return V3{p[0], p[1], p[2]};
            });
        if (!(guide.arc.back() > guide.arc[guide.pin_end])) continue;
        donor_to_sim[id] = int32_t(guides.size());
        guides.push_back(guide);
        groups.push_back(group(id));
    }
    limit_physics_guides(guides, groups, donor_to_sim, rig.skull_radius);
    pair_guide_stations(guides, groups);
    const float unit = float(1000. * s.cards.groom_mm_world);
    pack_physics_guides(s.xpbd_guides, guides, unit);

    s.xpbd_skin_binds.reserve(source_vertex_index.size() * 8u);
    for (uint32_t i = 0; i < source_vertex_index.size(); ++i) {
        const uint32_t ri = vertex_row[source_vertex_index[i]];
        const int32_t sim = ri < rig.row_count ? donor_to_sim[rig.rows[ri].guide_id] : -1;
        // finish.wgsl: hold=1 means rigid in the head frame. Use an actual
        // pinned station when available, otherwise its -1 unbound sentinel.
        float index = guides.empty() ? -1.f : 0.f, knot = 0.f, hold = 1.f;
        V3 center = guides.empty() ? V3{} : guides.front().points.front();
        const bool bound = sim >= 0 && uint32_t(sim) < guides.size();
        if (bound) {
            const auto& row = rig.rows[ri];
            const auto& guide = guides[uint32_t(sim)];
            index = float(sim);
            knot = std::clamp(guide.knot(row.scalp_arc_u, gather[row.guide_id]), 0.f, float(last));
            const uint32_t lo = std::min(last - 1u, uint32_t(knot));
            const float t = knot - float(lo);
            center = guide.points[lo] + (guide.points[lo + 1u] - guide.points[lo]) * t;
            const float pin_arc = guide.arc[guide.pin_end];
            const float arc = std::lerp(guide.arc[lo], guide.arc[lo + 1u], t) - pin_arc;
            const float release = std::min(.00475f * unit, .4f * (guide.arc.back() - pin_arc));
            hold = 1.f - smoother01(arc / std::max(release, 1e-8f));
        }
        // Both strips and tubes are sculpted cross-sections. Use finish's local
        // swing path, not its sequential strand edge-length reintegration.
        const V3 offset = point(s.positions.data(), i) - center;
        s.xpbd_skin_binds.insert(s.xpbd_skin_binds.end(), {index, knot, hold, bound ? 1.f : 0.f,
                                                          offset.x, offset.y, offset.z, 0.f});
    }
}

MTG_WASM_EXPORT MtgWasmCardsSession* mtg_wasm_solve_cards_v2(
    uint32_t vertex_count, uint32_t triangle_count, const float* positions_xyz,
    const int32_t* triangle_indices, const float* triangle_uv, const float* colors_rgba,
    uint32_t color_domain, uint32_t base_tex_w, uint32_t base_tex_h, const uint8_t* base_tex_rgba8,
    uint32_t norm_tex_w, uint32_t norm_tex_h, const uint8_t* norm_tex_rgba8,
    float base_r, float base_g, float base_b,
    uint32_t head_vertex_count, uint32_t head_triangle_count, const float* head_positions_xyz,
    const int32_t* head_triangle_indices, uint32_t front_axis, uint32_t parting_mode, uint32_t seed,
    uint32_t flow_precision, uint32_t thread_count, float volume_loft, float head_clearance_mm,
    uint32_t style_mode, uint32_t material_mode, uint32_t triangle_budget,
    uint32_t atlas_width, uint32_t atlas_height, uint32_t tile_count, uint32_t card_flags
) try {
    cards_out_of_memory = false;
    cards_wrapper_error = nullptr;
    const auto head = make_head_mesh(head_vertex_count, head_triangle_count, head_positions_xyz, head_triangle_indices);
    auto solve = make_head_config(head, front_axis, parting_mode, seed, 0u, 0u, flow_precision,
                                  thread_count, .108f, .028f, volume_loft, head_clearance_mm);
    // Unlike the legacy groom wrapper, v2 preserves zero as an explicit seed.
    solve.seed = seed;
    solve.volume_loft = volume_loft;
    solve.head_clearance_mm = head_clearance_mm;
    AhCardsV2Config cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.abi_version = AH_CARDS_ABI_VERSION_2;
    cfg.seed = seed;
    cfg.style_mode = style_mode;
    cfg.material_mode = material_mode;
    cfg.triangle_budget = triangle_budget;
    cfg.atlas_width = atlas_width;
    cfg.atlas_height = atlas_height;
    cfg.tile_count = tile_count;
    cfg.flags = card_flags;
    auto session = std::make_unique<MtgWasmCardsSession>();
    const auto status = with_source_mesh(vertex_count, triangle_count, positions_xyz, triangle_indices, triangle_uv,
        colors_rgba, color_domain, base_tex_w, base_tex_h, base_tex_rgba8,
        norm_tex_w, norm_tex_h, norm_tex_rgba8, base_r, base_g, base_b,
        [&](const MtgInputMesh& src) { return ah_solve_cards_v2(&src, &solve, &cfg, &session->cards); });
    if (status != MTG_OK) {
        cards_out_of_memory = status == MTG_OUT_OF_MEMORY;
        return nullptr;
    }
    AhCardsMotionRig rig{};
    rig.struct_size = sizeof(rig);
    rig.version = AH_CARDS_MOTION_VERSION;
    if (ah_cards_motion_rig_v2(&session->cards, &rig) != MTG_OK) {
        cards_wrapper_error = "Cards v2 motion rig ABI mismatch";
        return nullptr;
    }
    const auto source_vertex_index = pack_cards(*session);
    pack_cards_motion(*session, rig, source_vertex_index);
    return session.release();
} catch (const std::bad_alloc&) {
    cards_out_of_memory = true;
    cards_wrapper_error = "Insufficient WASM memory for Cards v2";
    return nullptr;
} catch (const std::length_error&) {
    cards_wrapper_error = "Cards v2 buffer exceeds WASM limits";
    return nullptr;
} catch (...) {
    cards_wrapper_error = "WASM Cards v2 packing failed";
    return nullptr;
}

MTG_WASM_EXPORT const char* mtg_wasm_cards_last_error() {
    return cards_wrapper_error ? cards_wrapper_error : ah_cards_last_error();
}
MTG_WASM_EXPORT uint32_t mtg_wasm_cards_out_of_memory() { return cards_out_of_memory ? 1u : 0u; }
MTG_WASM_EXPORT uint32_t mtg_wasm_cards_layout() { return 2u; }
MTG_WASM_EXPORT void mtg_wasm_free_cards_v2(MtgWasmCardsSession* s) { delete s; }

#define CARDS_VALUE(type, name, value) \
    MTG_WASM_EXPORT type mtg_wasm_cards_##name(const MtgWasmCardsSession* s) { return s ? type(value) : type{}; }
CARDS_VALUE(uint32_t, vertex_count, s->positions.size() / 3u)
CARDS_VALUE(uint32_t, index_count, s->indices.size())
CARDS_VALUE(uint32_t, card_count, s->cards.card_count)
CARDS_VALUE(uint32_t, tile_count, s->cards.tile_count)
CARDS_VALUE(uint32_t, output_flags, s->cards.flags)
CARDS_VALUE(uint32_t, style_mode, s->cards.style_mode)
CARDS_VALUE(uint32_t, material_mode, s->cards.material_mode)
CARDS_VALUE(uint32_t, triangle_budget, s->cards.triangle_budget)
CARDS_VALUE(uint32_t, frame_front_axis, s->cards.frame.front_axis)
CARDS_VALUE(float, frame_origin_x, s->cards.frame.origin_world[0])
CARDS_VALUE(float, frame_origin_y, s->cards.frame.origin_world[1])
CARDS_VALUE(float, frame_origin_z, s->cards.frame.origin_world[2])
CARDS_VALUE(float, frame_scale, s->cards.frame.world_units_per_canonical_unit)
CARDS_VALUE(float, meters_per_world_unit, s->cards.meters_per_world_unit)
CARDS_VALUE(float, groom_mm_world, s->cards.groom_mm_world)
CARDS_VALUE(float, stage02_ms, s->cards.stage02_ms)
CARDS_VALUE(float, backend_ms, s->cards.backend_ms)
CARDS_VALUE(float, atlas_ms, s->cards.atlas_ms)
CARDS_VALUE(uint32_t, plane_count, s->cards.atlas_plane_count)
CARDS_VALUE(uint32_t, xpbd_guide_count, s->xpbd_guides.size() / (XPBD_GUIDE_PTS * 8u))
#undef CARDS_VALUE

#define CARDS_STREAM(type, name) \
    MTG_WASM_EXPORT const type* mtg_wasm_cards_##name(const MtgWasmCardsSession* s) { \
        return s && !s->name.empty() ? s->name.data() : nullptr; \
    }
CARDS_STREAM(float, positions)
CARDS_STREAM(float, normals)
CARDS_STREAM(float, tangents)
CARDS_STREAM(float, uvs)
CARDS_STREAM(float, colors)
CARDS_STREAM(uint32_t, indices)
CARDS_STREAM(float, xpbd_guides)
CARDS_STREAM(float, xpbd_skin_binds)
CARDS_STREAM(float, collider_params)
#undef CARDS_STREAM

// Native pixels are tightly packed RGBA8, MTG_ROW_V0_FIRST. Pair them with the
// unchanged UVs: GPU upload row 0 / encoded glTF top image row both index V=0.
// Do not flip either side when carrying that pair into WebGPU or glTF.
static const AhCardsV2AtlasPlane* cards_plane(const MtgWasmCardsSession* s, uint32_t i) {
    return s && i < s->cards.atlas_plane_count ? s->cards.atlas_planes + i : nullptr;
}
#define CARDS_PLANE_VALUE(name, field) \
    MTG_WASM_EXPORT uint32_t mtg_wasm_cards_plane_##name(const MtgWasmCardsSession* s, uint32_t i) { \
        const auto* p = cards_plane(s, i); \
        return p ? static_cast<uint32_t>(p->field) : 0u; \
    }
CARDS_PLANE_VALUE(semantic, semantic)
CARDS_PLANE_VALUE(width, width)
CARDS_PLANE_VALUE(height, height)
CARDS_PLANE_VALUE(row_order, row_order)
CARDS_PLANE_VALUE(byte_count, byte_count) // bounded by 4096 * 4096 * 4
#undef CARDS_PLANE_VALUE
MTG_WASM_EXPORT const uint8_t* mtg_wasm_cards_plane_pixels_ptr(const MtgWasmCardsSession* s, uint32_t i) {
    const auto* p = cards_plane(s, i);
    return p ? p->pixels : nullptr;
}
#endif // MTG_BUILD_CARDS_V2

// Upper bound per retained point for a strand with at least two points:
// 160 B point records, <=24 B strip indices (including restarts), <=8 B curve metadata.
constexpr uint32_t GPU_PACK_BYTES_PER_POINT = 192u;
constexpr uint32_t GPU_DENSITY_TABLE_BYTES = 101u * sizeof(uint32_t);
constexpr uint32_t GPU_PACK_OK = 0u;
constexpr uint32_t GPU_PACK_OOM = 1u;
constexpr uint32_t GPU_PACK_BUDGET_TOO_SMALL = 2u;

// Assign a proportional point quota to each (lock, volume layer). Sample within
// each stratum in density-key order, then use any spare quota for whole strands.
static void thin_preview_strands(std::vector<uint32_t>& lengths, const std::vector<uint32_t>& order,
                                 const MtgCurveBuffers& curves, uint32_t guide_count,
                                 uint64_t total, uint32_t cap) {
    std::vector<uint32_t> strata;
    for (uint32_t i = 0; i < lengths.size(); ++i) {
        if (lengths[i] != 0u) strata.push_back(i);
    }
    const auto key = [&](uint32_t i) {
        const uint32_t c = guide_count + order[i];
        return std::pair{curves.lock_id[c], curves.volume_layer[c]};
    };
    std::sort(strata.begin(), strata.end(), [&](uint32_t a, uint32_t b) {
        const auto ka = key(a), kb = key(b);
        return ka == kb ? a < b : ka < kb;
    });
    std::vector<uint8_t> selected(lengths.size());
    struct Stratum {
        std::size_t next, end;
        uint64_t weight;
        uint32_t kept;
        uint32_t tie_break;
        double next_share;
    };
    const auto compare = [](const Stratum& a, const Stratum& b) {
        return std::pair{a.next_share, a.tie_break} > std::pair{b.next_share, b.tie_break};
    };
    std::priority_queue<Stratum, std::vector<Stratum>, decltype(compare)> spare(compare);
    const auto enqueue = [&](Stratum group, uint32_t remaining) {
        while (group.next < group.end) {
            const uint32_t i = strata[group.next];
            if (!selected[i] && lengths[i] <= remaining) {
                group.next_share = (double(group.kept) + 0.5 * lengths[i]) / double(group.weight);
                spare.push(group);
                return;
            }
            ++group.next;
        }
    };
    uint64_t cumulative = 0;
    uint32_t remaining = cap;
    for (std::size_t first = 0; first < strata.size();) {
        std::size_t last = first;
        uint64_t weight = 0;
        do {
            weight += lengths[strata[last++]];
        } while (last < strata.size() && key(strata[first]) == key(strata[last]));
        const uint32_t quota = uint32_t((cumulative + weight) * cap / total - cumulative * cap / total);
        cumulative += weight;
        uint32_t group_remaining = quota;
        uint64_t credit = weight / 2u;
        for (std::size_t j = first; j < last && group_remaining > 0u; ++j) {
            const uint32_t i = strata[j];
            const uint32_t n = lengths[i];
            credit += uint64_t(n) * quota;
            if (n <= group_remaining && credit >= uint64_t(n) * weight) {
                selected[i] = 1u;
                group_remaining -= n;
                credit -= uint64_t(n) * weight;
            }
        }
        const uint32_t kept_points = quota - group_remaining;
        remaining -= kept_points;
        // Spread equal-priority groups across locks instead of favoring sorted IDs.
        enqueue({first, last, weight, kept_points, uint32_t(first) * 2654435761u, 0.0}, remaining);
        first = last;
    }
    while (remaining >= 2u && !spare.empty()) {
        auto group = spare.top();
        spare.pop();
        const uint32_t i = strata[group.next++];
        if (lengths[i] <= remaining) {
            selected[i] = 1u;
            group.kept += lengths[i];
            remaining -= lengths[i];
        }
        enqueue(group, remaining);
    }
    for (std::size_t i = 0; i < lengths.size(); ++i) {
        if (!selected[i]) lengths[i] = 0u;
    }
}

MTG_WASM_EXPORT uint32_t mtg_wasm_pack_gpu_budgeted(MtgWasmSession* s, float tip_radius_mm,
    uint32_t max_points, uint32_t max_bytes, float world_units_per_meter, float skull_rad) try {
    if (!s || !s->groom.owner) return GPU_PACK_OK;
    const auto& g = s->groom;
    auto& out = s->gpu;
    out = {};
    if (max_bytes < GPU_DENSITY_TABLE_BYTES) return GPU_PACK_BUDGET_TOO_SMALL;
    uint32_t bytes_left = max_bytes - GPU_DENSITY_TABLE_BYTES;

    const uint32_t guide_count = g.stats.guide_curve_count;
    const uint32_t render_count = g.stats.render_curve_count;
    const uint32_t total_curves = g.curve_count;
    if (render_count == 0 || guide_count + render_count > total_curves) return GPU_PACK_OK;

    const auto* offsets = g.curves.offsets;
    const auto* pos = g.points.positions_xyz;
    const auto* rad = g.points.radius;
    const auto* col = g.points.source_color_rgba;
    const auto* clump = g.points.clump_offset_xyz;
    const auto* fin = g.points.finish_allowance;
    const auto* outw = g.points.outward_allowance;
    const auto* ombre = g.points.ombre_factor;
    const auto* ao = g.points.inner_ao;
    const auto* surf_n = g.points.surf_normal_xyz;
    const auto* cav_e = g.points.cav_eligible;
    const auto* cav_3q = g.points.cav_3q;
    const auto* dkey = g.curves.density_key;
    const auto* fkey = g.curves.flyaway_key;
    const auto* lock_id = g.curves.lock_id;
    const auto* gather_end = g.curves.scalp_gather_end;

    if (!std::isfinite(world_units_per_meter) || world_units_per_meter <= 0.f) world_units_per_meter = 1.f;
    const float tip_world = s->facial ? rad[offsets[guide_count + 1u] - 1] :
        tip_radius_mm * 0.001f * world_units_per_meter;
    const float core_thresh = s->facial ? 0.f : tip_world * 0.01f;
    const float emergence_len = 0.00475f * world_units_per_meter;
    out.tip_radius_world = tip_world;

    // 1. Identify all braid curves (native braid_bundle >= 0 or MTG_UPDO_PLAIT) and
    //    cluster spatially adjacent braid lobes into ONE unified physical braid spine per braid!
    //    (Native FeatureKind::braid_lobe assigns a separate feature ID per zig-zag lobe, so
    //    clustering by horizontal XY proximity merges all lobes of one braid into a single rope
    //    while keeping twin left/right braids as two independent ropes.)
    std::vector<int32_t> curve_braid_cluster(total_curves, -1);
    struct BraidClusterInfo {
        std::vector<uint32_t> guide_curves;
        std::vector<uint32_t> all_curves;
        float z_top{-std::numeric_limits<float>::infinity()};
        float z_bot{std::numeric_limits<float>::infinity()};
        int32_t sim_gi{-1};
    };
    std::vector<BraidClusterInfo> braid_clusters;
    if (!s->facial) {
        struct BraidSeed {
            uint32_t ci;
            V3 mid;
            V3 tip;
        };
        std::vector<BraidSeed> seeds;
        seeds.reserve(total_curves / 4u + 16u);
        for (uint32_t ci = 0; ci < total_curves; ++ci) {
            if (rigid_mount(g.curves, ci)) continue;
            if (g.curves.braid_bundle[ci] < 0 && g.curves.updo_region[ci] != MTG_UPDO_PLAIT) continue;
            const uint32_t s0 = uint32_t(offsets[ci]);
            const uint32_t s1 = uint32_t(offsets[ci + 1u]);
            if (s1 <= s0 + 1u) continue;
            seeds.push_back({ci, point(pos, (s0 + s1) / 2u), point(pos, s1 - 1u)});
        }
        if (!seeds.empty()) {
            // Cluster by native braid_bundle first into super-nodes, then merge spatially touching lobes
            std::vector<int32_t> feat_ids;
            feat_ids.reserve(seeds.size());
            for (const auto& sd : seeds) {
                const int32_t fid = g.curves.braid_bundle[sd.ci] >= 0 ? g.curves.braid_bundle[sd.ci] : -1;
                if (std::find(feat_ids.begin(), feat_ids.end(), fid) == feat_ids.end()) feat_ids.push_back(fid);
            }
            const uint32_t nf = uint32_t(feat_ids.size());
            std::vector<V3> f_mid(nf), f_tip(nf);
            std::vector<uint32_t> f_cnt(nf, 0u);
            for (const auto& sd : seeds) {
                const int32_t fid = g.curves.braid_bundle[sd.ci] >= 0 ? g.curves.braid_bundle[sd.ci] : -1;
                const uint32_t fi = uint32_t(std::find(feat_ids.begin(), feat_ids.end(), fid) - feat_ids.begin());
                f_mid[fi] = f_mid[fi] + sd.mid;
                f_tip[fi] = f_tip[fi] + sd.tip;
                ++f_cnt[fi];
            }
            for (uint32_t fi = 0; fi < nf; ++fi) {
                if (f_cnt[fi] > 0u) {
                    const float inv = 1.f / float(f_cnt[fi]);
                    f_mid[fi] = f_mid[fi] * inv;
                    f_tip[fi] = f_tip[fi] * inv;
                }
            }
            std::vector<uint32_t> uf(nf);
            std::iota(uf.begin(), uf.end(), 0u);
            auto find_root = [&](uint32_t x) {
                while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; }
                return x;
            };
            const float merge_xy = 0.85f * std::max(skull_rad, 1e-4f);
            const float merge_xy2 = merge_xy * merge_xy;
            for (uint32_t i = 0; i < nf; ++i) {
                for (uint32_t j = i + 1u; j < nf; ++j) {
                    const float dmx = f_mid[i].x - f_mid[j].x, dmy = f_mid[i].y - f_mid[j].y;
                    const float dtx = f_tip[i].x - f_tip[j].x, dty = f_tip[i].y - f_tip[j].y;
                    if (dmx * dmx + dmy * dmy <= merge_xy2 || dtx * dtx + dty * dty <= merge_xy2) {
                        const uint32_t ri = find_root(i), rj = find_root(j);
                        if (ri != rj) uf[rj] = ri;
                    }
                }
            }
            std::vector<int32_t> root_to_cluster(nf, -1);
            for (const auto& sd : seeds) {
                const int32_t fid = g.curves.braid_bundle[sd.ci] >= 0 ? g.curves.braid_bundle[sd.ci] : -1;
                const uint32_t fi = uint32_t(std::find(feat_ids.begin(), feat_ids.end(), fid) - feat_ids.begin());
                const uint32_t root = find_root(fi);
                if (root_to_cluster[root] < 0) {
                    root_to_cluster[root] = int32_t(braid_clusters.size());
                    braid_clusters.emplace_back();
                }
                const int32_t cid = root_to_cluster[root];
                curve_braid_cluster[sd.ci] = cid;
                auto& bc = braid_clusters[uint32_t(cid)];
                bc.all_curves.push_back(sd.ci);
                if (sd.ci < guide_count) bc.guide_curves.push_back(sd.ci);
                const uint32_t s0 = uint32_t(offsets[sd.ci]);
                const uint32_t s1 = uint32_t(offsets[sd.ci + 1u]);
                for (uint32_t p = s0; p < s1; ++p) {
                    const float pz = pos[3u * p + 2u];
                    bc.z_top = std::max(bc.z_top, pz);
                    bc.z_bot = std::min(bc.z_bot, pz);
                }
            }
        }
    }

    // guide_curve_index is a row in the authored guide prefix. lock_id alone is
    // many-to-one and can collapse dissimilar lengths, curls or layered mounts.
    std::vector<uint32_t> donors(s->facial ? 0u : guide_count);
    std::iota(donors.begin(), donors.end(), 0u);
    auto group = [&](uint32_t ci) -> std::pair<int32_t, int32_t> {
        if (curve_braid_cluster[ci] >= 0) return {0, curve_braid_cluster[ci]};
        if (lock_id[ci] >= 0) return {1, lock_id[ci]};
        return {2, int32_t(ci)};
    };
    std::stable_sort(donors.begin(), donors.end(), [&](uint32_t a, uint32_t b) { return group(a) < group(b); });
    std::vector<int32_t> donor_to_sim(guide_count, -1);
    std::vector<PhysicsGuide> sim_guides;
    std::vector<std::pair<int32_t, int32_t>> groups;
    sim_guides.reserve(guide_count);
    groups.reserve(guide_count);

    // Emit ONE unified centerline spine PhysicsGuide for each detected braid cluster
    for (uint32_t bc_idx = 0; bc_idx < braid_clusters.size(); ++bc_idx) {
        auto& bc = braid_clusters[bc_idx];
        const auto& src_list = !bc.guide_curves.empty() ? bc.guide_curves : bc.all_curves;
        if (src_list.empty() || bc.z_top - bc.z_bot < 1e-4f) continue;
        PhysicsGuide spine{};
        spine.gather_u = 2.f / float(XPBD_GUIDE_PTS - 1u);
        spine.pin_end = 2u;
        spine.rigid = false;
        const float z_span = bc.z_top - bc.z_bot;
        std::array<V3, XPBD_GUIDE_PTS> sum{};
        std::array<float, XPBD_GUIDE_PTS> wsum{};
        for (const uint32_t ci : src_list) {
            const uint32_t s0 = uint32_t(offsets[ci]);
            const uint32_t s1 = uint32_t(offsets[ci + 1u]);
            if (s1 <= s0 + 1u) continue;
            for (uint32_t p = s0; p < s1; ++p) {
                const V3 wp = point(pos, p);
                const float u = std::clamp((bc.z_top - wp.z) / z_span, 0.f, 1.f);
                const float fk = u * float(XPBD_GUIDE_PTS - 1u);
                const uint32_t k0 = std::min(XPBD_GUIDE_PTS - 2u, uint32_t(fk));
                const float frac = fk - float(k0);
                sum[k0] = sum[k0] + wp * (1.f - frac);
                wsum[k0] += (1.f - frac);
                sum[k0 + 1u] = sum[k0 + 1u] + wp * frac;
                wsum[k0 + 1u] += frac;
            }
        }
        // Fill any empty bins by linear interpolation between populated neighbors
        for (uint32_t k = 0; k < XPBD_GUIDE_PTS; ++k) {
            if (wsum[k] > 1e-6f) {
                spine.points[k] = sum[k] * (1.f / wsum[k]);
            }
        }
        for (uint32_t k = 0; k < XPBD_GUIDE_PTS; ++k) {
            if (wsum[k] > 1e-6f) continue;
            int32_t lo = int32_t(k) - 1, hi = int32_t(k) + 1;
            while (lo >= 0 && wsum[uint32_t(lo)] <= 1e-6f) --lo;
            while (hi < int32_t(XPBD_GUIDE_PTS) && wsum[uint32_t(hi)] <= 1e-6f) ++hi;
            if (lo >= 0 && hi < int32_t(XPBD_GUIDE_PTS)) {
                const float t = float(int32_t(k) - lo) / float(hi - lo);
                spine.points[k] = spine.points[uint32_t(lo)] * (1.f - t) + spine.points[uint32_t(hi)] * t;
            } else if (lo >= 0) {
                spine.points[k] = spine.points[uint32_t(lo)];
            } else if (hi < int32_t(XPBD_GUIDE_PTS)) {
                spine.points[k] = spine.points[uint32_t(hi)];
            }
        }
        fair_free_spine(spine);
        spine.arc[0] = 0.f;
        for (uint32_t k = 1; k < XPBD_GUIDE_PTS; ++k) {
            spine.arc[k] = spine.arc[k - 1u] + vlen(spine.points[k] - spine.points[k - 1u]);
        }
        if (spine.arc.back() < 1e-4f) continue;
        bc.sim_gi = int32_t(sim_guides.size());
        sim_guides.push_back(spine);
        groups.push_back({0, int32_t(bc_idx)});
        for (const uint32_t ci : bc.guide_curves) {
            donor_to_sim[ci] = bc.sim_gi;
        }
    }

    // Add remaining non-braid guides normally
    for (const uint32_t ci : donors) {
        if (curve_braid_cluster[ci] >= 0) continue;
        if (offsets[ci + 1u] - offsets[ci] < 2) continue;
        const auto guide = build_physics_guide(g, ci);
        if (guide.rigid) continue;
        donor_to_sim[ci] = int32_t(sim_guides.size());
        sim_guides.push_back(guide);
        groups.push_back(group(ci));
    }
    const auto old_to_new = limit_physics_guides(sim_guides, groups, donor_to_sim, skull_rad);
    // Render-only clusters have a simulation slot but no authored donor.
    for (auto& bc : braid_clusters) {
        const int32_t slot = bc.sim_gi;
        bc.sim_gi = slot >= 0 && uint32_t(slot) < old_to_new.size() ? old_to_new[uint32_t(slot)] : -1;
    }
    const auto physics_bytes = sim_guides.size() * XPBD_GUIDE_PTS * 32u;
    const bool pack_physics = !s->facial && physics_bytes <= bytes_left / 4u;
    if (pack_physics) {
        bytes_left -= static_cast<uint32_t>(physics_bytes);
        pair_guide_stations(sim_guides, groups);
    } else {
        sim_guides.clear();
    }
    out.xpbd_guide_count = uint32_t(sim_guides.size());
    pack_physics_guides(out.xpbd_guides, sim_guides, world_units_per_meter);

    // Median reference color for matte scalp shading
    const uint32_t r_start_all = static_cast<uint32_t>(offsets[guide_count]);
    const uint32_t r_stop_all = static_cast<uint32_t>(offsets[guide_count + render_count]);
    const uint32_t raw_render_pts = r_stop_all - r_start_all;
    const bool dense_viewport = !s->facial && raw_render_pts > 1'200'000u;
    {
        const uint32_t step = std::max(1u, raw_render_pts / 2048u);
        std::vector<float> rs, gs, bs;
        rs.reserve(2048); gs.reserve(2048); bs.reserve(2048);
        for (uint32_t p = r_start_all; p < r_stop_all; p += step) {
            rs.push_back(col[4 * p]);
            gs.push_back(col[4 * p + 1]);
            bs.push_back(col[4 * p + 2]);
        }
        if (!rs.empty()) {
            const std::size_t mid = rs.size() / 2;
            std::nth_element(rs.begin(), rs.begin() + mid, rs.end());
            std::nth_element(gs.begin(), gs.begin() + mid, gs.end());
            std::nth_element(bs.begin(), bs.begin() + mid, bs.end());
            out.reference_color[0] = rs[mid];
            out.reference_color[1] = gs[mid];
            out.reference_color[2] = bs[mid];
        }
    }

    // Sort render curves by density_key ascending for O(1) GPU drawIndexed culling
    std::vector<uint32_t> order(render_count);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const float da = dkey[guide_count + a];
        const float db = dkey[guide_count + b];
        return da != db ? da < db : a < b;
    });

    // CurveMeta stores numeric f32 offsets, which are exact through 2^24.
    const uint32_t point_cap = std::min({max_points, bytes_left / GPU_PACK_BYTES_PER_POINT, 1u << 24u});
    // Facial control polygons are already short. Thin whole strands instead of
    // dropping the few CVs that define lip clearance and curl.
    const bool need_adaptive = !s->facial && raw_render_pts > point_cap;
    const float cos_lim = std::cos(8.0f * 3.1415926535f / 180.0f);
    const float eff_scale = std::max(static_cast<float>(g.frame.world_units_per_canonical_unit), 0.1f);
    const float max_seg = 0.014f * eff_scale;
    const float max_err_sq = (0.0006f * eff_scale) * (0.0006f * eff_scale);

    std::vector<uint32_t> kept;
    kept.reserve(512);
    const auto decimate = [&](uint32_t orig_c, uint32_t start, uint32_t orig_len) {
        kept.clear();
        if (!need_adaptive || orig_len <= 4u) {
            kept.resize(orig_len);
            std::iota(kept.begin(), kept.end(), 0u);
        } else {
            kept.push_back(0u);
            uint32_t last = 0u;
            for (uint32_t k = 2u; k < orig_len; ++k) {
                const uint32_t p_last = start + last;
                const uint32_t p_prev = start + k - 1u;
                const uint32_t p_cur = start + k;
                const float abx = pos[3 * p_cur] - pos[3 * p_last];
                const float aby = pos[3 * p_cur + 1] - pos[3 * p_last + 1];
                const float abz = pos[3 * p_cur + 2] - pos[3 * p_last + 2];
                const float ab_len = std::sqrt(abx * abx + aby * aby + abz * abz);
                bool bad = ab_len > max_seg;
                if (!bad && ab_len > 1e-8f) {
                    const float v1x = pos[3 * p_prev] - pos[3 * p_last];
                    const float v1y = pos[3 * p_prev + 1] - pos[3 * p_last + 1];
                    const float v1z = pos[3 * p_prev + 2] - pos[3 * p_last + 2];
                    const float l1 = std::sqrt(v1x * v1x + v1y * v1y + v1z * v1z);
                    const float v2x = pos[3 * p_cur] - pos[3 * p_prev];
                    const float v2y = pos[3 * p_cur + 1] - pos[3 * p_prev + 1];
                    const float v2z = pos[3 * p_cur + 2] - pos[3 * p_prev + 2];
                    const float l2 = std::sqrt(v2x * v2x + v2y * v2y + v2z * v2z);
                    if (l1 > 1e-8f && l2 > 1e-8f && (v1x * v2x + v1y * v2y + v1z * v2z) / (l1 * l2) < cos_lim) {
                        bad = true;
                    } else {
                        const float inv_ab = 1.0f / ab_len;
                        const float dx = abx * inv_ab, dy = aby * inv_ab, dz = abz * inv_ab;
                        const uint32_t checks[2] = {k - 1u, (last + k) >> 1u};
                        for (uint32_t m : checks) {
                            const uint32_t pm = start + m;
                            const float amx = pos[3 * pm] - pos[3 * p_last];
                            const float amy = pos[3 * pm + 1] - pos[3 * p_last + 1];
                            const float amz = pos[3 * pm + 2] - pos[3 * p_last + 2];
                            const float proj = amx * dx + amy * dy + amz * dz;
                            const float px = amx - proj * dx, py = amy - proj * dy, pz = amz - proj * dz;
                            if (px * px + py * py + pz * pz > max_err_sq) {
                                bad = true;
                                break;
                            }
                        }
                    }
                }
                if (bad) {
                    kept.push_back(k - 1u);
                    last = k - 1u;
                }
            }
            if (kept.back() != orig_len - 1u) {
                kept.push_back(orig_len - 1u);
            }
        }

        if (gather_end[orig_c] > 0 && uint32_t(gather_end[orig_c]) < orig_len - 1u) {
            const uint32_t gather = uint32_t(gather_end[orig_c]);
            const auto it = std::lower_bound(kept.begin(), kept.end(), gather);
            if (it == kept.end() || *it != gather) kept.insert(it, gather);
        }
    };

    // Count first, so resistant curves never cause the packed arrays to grow past the cap.
    std::vector<uint32_t> lengths(order.size());
    uint64_t decimated_total = 0;
    for (std::size_t i = 0; i < order.size(); ++i) {
        const uint32_t orig_c = guide_count + order[i];
        const uint32_t start = uint32_t(offsets[orig_c]);
        const uint32_t n = uint32_t(offsets[orig_c + 1u]) - start;
        if (n < 2u || point_cap < 2u) continue;
        if (need_adaptive) decimate(orig_c, start, n);
        lengths[i] = need_adaptive ? uint32_t(kept.size()) : n;
        decimated_total += lengths[i];
    }
    if (decimated_total > point_cap) {
        thin_preview_strands(lengths, order, g.curves, guide_count, decimated_total, point_cap);
    }
    const auto packed_points = std::accumulate(lengths.begin(), lengths.end(), std::size_t{0});
    const auto packed_curves = std::count_if(lengths.begin(), lengths.end(), [](uint32_t n) { return n != 0u; });
    if (s->facial && !packed_points) return GPU_PACK_BUDGET_TOO_SMALL;
    out.parent_pts.reserve(packed_points * 16u);
    out.shade_pts.reserve(packed_points * 12u);
    out.links.reserve(packed_points * 4u);
    out.xpbd_skin_binds.reserve(packed_points * 8u);
    out.curves_meta.resize(static_cast<std::size_t>(packed_curves) * 4u);
    out.strip_indices.reserve(packed_points * 6u);

    uint32_t ci = 0;
    uint32_t dst_p = 0;
    uint32_t next_bucket = 0;
    constexpr uint32_t RESTART = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (lengths[i] == 0u) continue;
        const uint32_t orig_c = guide_count + order[i];
        const float dk = dkey[orig_c];
        while (next_bucket <= 100u && dk > static_cast<float>(next_bucket) * 0.01f) {
            out.density_index_counts[next_bucket++] = static_cast<uint32_t>(out.strip_indices.size());
        }
        const uint32_t start = uint32_t(offsets[orig_c]);
        const uint32_t orig_len = uint32_t(offsets[orig_c + 1u]) - start;
        const float fly = fkey[orig_c];
        out.curves_meta[4u * ci] = dk;
        out.curves_meta[4u * ci + 1u] = fly;
        decimate(orig_c, start, orig_len);
        const uint32_t new_len = static_cast<uint32_t>(kept.size());
        const uint32_t dst_start = dst_p;
        const float denom = static_cast<float>(std::max(1u, orig_len - 1u));

        // Precompute per-curve cumulative arc distance for exact scalp surface_hold transition
        const int32_t donor = g.curves.guide_curve_index[orig_c];
        const bool mounted = rigid_mount(g.curves, orig_c);
        const int32_t b_cid = curve_braid_cluster[orig_c];
        const auto* braid = b_cid >= 0 && uint32_t(b_cid) < braid_clusters.size()
            ? &braid_clusters[uint32_t(b_cid)] : nullptr;
        const int32_t slot = braid ? braid->sim_gi :
            (!mounted && donor >= 0 && uint32_t(donor) < donor_to_sim.size() ? donor_to_sim[donor] : -1);
        const int32_t sim_gi = slot >= 0 && uint32_t(slot) < sim_guides.size() ? slot : -1;
        const bool sculpted = braid && sim_gi >= 0;
        const uint32_t c_ge = uint32_t(std::clamp(gather_end[orig_c], 0, int32_t(orig_len) - 2));
        std::vector<float> curve_cum(sim_gi >= 0 && !sculpted ? orig_len : 0u, 0.f);
        for (uint32_t k = 1; k < curve_cum.size(); ++k) {
            curve_cum[k] = curve_cum[k - 1u] + vlen(point(pos, start + k) - point(pos, start + k - 1u));
        }
        const float c_gather_dist = curve_cum.empty() ? 0.f : curve_cum[c_ge];
        const float hold_width = curve_cum.empty() ? 0.f :
            std::max(1e-8f, std::min(emergence_len, 0.4f * (curve_cum.back() - c_gather_dist)));
        // Numeric f32 indices are exact at Studio's point budget (< 2^24).
        out.curves_meta[4u * ci + 2u] = float(dst_start);
        out.curves_meta[4u * ci + 3u] = float(new_len);

        bool in_strip = false;
        float prev_braid_u = 0.f;
        for (uint32_t k = 0; k < new_len; ++k) {
            const uint32_t src_k = kept[k];
            const uint32_t p = start + src_k;
            const float r = rad[p];
            const float arc = static_cast<float>(src_k) / denom;
            // Encode endpoint sentinel in shade_pts.aux.w:
            //   0.0f for k == 0, positive arc (0..1) for interior, -1.0f for k == new_len - 1
            const float arc_encoded = (k == 0u) ? 0.0f : (k + 1u == new_len ? -1.0f : std::max(arc, 1e-5f));

            const float nx = surf_n[3 * p], ny = surf_n[3 * p + 1], nz = surf_n[3 * p + 2];
            const V3 wp{pos[3 * p], pos[3 * p + 1], pos[3 * p + 2]};

            float knot = 0.f;
            float hold = 1.f;
            V3 relative{};
            if (sim_gi >= 0) {
                const auto& guide = sim_guides[uint32_t(sim_gi)];
                if (sculpted) {
                    // Axial vertical station (matches V046 _axial_stations): interlaced left/right
                    // lobes at the same height share the exact same braid spine station!
                    const auto& bc = *braid;
                    const float z_span = std::max(bc.z_top - bc.z_bot, 1e-5f);
                    const float axial_u = std::clamp((bc.z_top - wp.z) / z_span, 0.f, 1.f);
                    prev_braid_u = std::max(prev_braid_u, axial_u);
                    knot = prev_braid_u * float(XPBD_GUIDE_PTS - 1u);
                    const uint32_t k0 = std::min(XPBD_GUIDE_PTS - 2u, uint32_t(knot));
                    const V3 a = guide.points[k0], b = guide.points[k0 + 1u];
                    relative = wp - (a + (b - a) * (knot - float(k0)));
                    // Smooth collar hold near the top of the braid so it locks seamlessly to the bun/scalp
                    hold = 1.f - smoother01((prev_braid_u - 0.06f) / 0.14f);
                } else {
                    const float station = std::clamp(g.points.xpbd_bind_u[p], 0.f, 1.f);
                    knot = guide.knot(station);
                    const uint32_t k0 = std::min(XPBD_GUIDE_PTS - 2u, uint32_t(knot));
                    const V3 a = guide.points[k0], b = guide.points[k0 + 1u];
                    relative = wp - (a + (b - a) * (knot - float(k0)));
                    hold = 1.f - smoother01((curve_cum[src_k] - c_gather_dist) / hold_width);
                }
            }
            out.xpbd_skin_binds.insert(out.xpbd_skin_binds.end(), {
                float(sim_gi), knot, hold, sculpted ? 1.f : 0.f, relative.x, relative.y, relative.z, 0.f});

            out.parent_pts.push_back(pos[3 * p]);
            out.parent_pts.push_back(pos[3 * p + 1]);
            out.parent_pts.push_back(pos[3 * p + 2]);
            out.parent_pts.push_back(r);
            out.parent_pts.push_back(nx);
            out.parent_pts.push_back(ny);
            out.parent_pts.push_back(nz);
            out.parent_pts.push_back(fin[p]);
            out.parent_pts.push_back(clump[3 * p]);
            out.parent_pts.push_back(clump[3 * p + 1]);
            out.parent_pts.push_back(clump[3 * p + 2]);
            out.parent_pts.push_back(outw[p]);
            out.parent_pts.push_back(arc);
            out.parent_pts.push_back(0.0f);
            out.parent_pts.push_back(0.0f);
            out.parent_pts.push_back(0.0f);

            out.shade_pts.push_back(nx);
            out.shade_pts.push_back(ny);
            out.shade_pts.push_back(nz);
            out.shade_pts.push_back(fly);
            out.shade_pts.push_back(col[4 * p]);
            out.shade_pts.push_back(col[4 * p + 1]);
            out.shade_pts.push_back(col[4 * p + 2]);
            out.shade_pts.push_back(ao[p]);
            out.shade_pts.push_back(ombre[p]);
            out.shade_pts.push_back(cav_e[p]);
            out.shade_pts.push_back(cav_3q[p]);
            out.shade_pts.push_back(arc_encoded);

            out.links.push_back(ci);
            out.links.push_back(k);
            out.links.push_back(dst_start);
            out.links.push_back(new_len);

            // Emit visible exterior vertices with adaptive 2x-3x GPU Centripetal Catmull-Rom spline indices!
            // Bit layout: [ptIdx (29b) | subCode (2b) | side (1b)], where subCode: 0->0.0, 1->1/3, 2->1/2, 3->2/3.
            const bool prev_vis = k > 0u && rad[start + kept[k - 1u]] >= core_thresh;
            const bool next_vis = (k + 1u < new_len) && rad[start + kept[k + 1u]] >= core_thresh;
            const bool vis = (r >= core_thresh) || prev_vis || next_vis;
            if (vis) {
                const uint32_t base_v = dst_p << 3u;
                out.strip_indices.push_back(base_v);
                out.strip_indices.push_back(base_v | 1u);
                in_strip = true;

                // Emit curved spline interior stations between k and k+1 whenever next point is also in strip
                if (k + 1u < new_len && ((r >= core_thresh) || next_vis)) {
                    const uint32_t p_next = start + kept[k + 1u];
                    const V3 p1_v{pos[3 * p], pos[3 * p + 1], pos[3 * p + 2]};
                    const V3 p2_v{pos[3 * p_next], pos[3 * p_next + 1], pos[3 * p_next + 2]};
                    const V3 seg_v = p2_v - p1_v;
                    const float seg_l = vlen(seg_v);
                    float min_cos = 1.f;
                    if (seg_l > 1e-7f) {
                        const V3 dir = seg_v * (1.f / seg_l);
                        if (k > 0u) {
                            const V3 prev = point(pos, start + kept[k - 1u]);
                            min_cos = std::min(min_cos, vdot(vnorm(p1_v - prev, dir), dir));
                        }
                        if (k + 2u < new_len) {
                            const V3 next = point(pos, start + kept[k + 2u]);
                            min_cos = std::min(min_cos, vdot(dir, vnorm(next - p2_v, dir)));
                        }
                    }
                    // Long straight spans at high density do not need extra
                    // vertices in both the ribbon and shadow draws. Estimate
                    // the spline deviation from the segment's endpoint turns.
                    const float deviation = .125f * seg_l * std::sqrt(std::max(0.f, 2.f * (1.f - min_cos)));
                    const bool need_mid = !dense_viewport || deviation > .0025f * skull_rad;
                    const bool need_3x = dense_viewport ? deviation > .008f * skull_rad
                                                       : (seg_l > .045f * skull_rad || min_cos < .992f);
                    if (need_3x) {
                        // 3x Centripetal Catmull-Rom: u = 1/3 (code 1), u = 2/3 (code 3)
                        out.strip_indices.push_back(base_v | 2u);
                        out.strip_indices.push_back(base_v | 3u);
                        out.strip_indices.push_back(base_v | 6u);
                        out.strip_indices.push_back(base_v | 7u);
                    } else if (need_mid) {
                        // 2x Centripetal Catmull-Rom: u = 1/2 (code 2)
                        out.strip_indices.push_back(base_v | 4u);
                        out.strip_indices.push_back(base_v | 5u);
                    }
                }
            } else if (in_strip) {
                out.strip_indices.push_back(RESTART);
                in_strip = false;
            }
            ++dst_p;
        }
        if (in_strip) {
            out.strip_indices.push_back(RESTART);
        }
        ++ci;
    }

    while (next_bucket <= 100u) {
        out.density_index_counts[next_bucket++] = static_cast<uint32_t>(out.strip_indices.size());
    }

    out.point_count = dst_p;
    out.curve_count = ci;
    out.strip_index_count = static_cast<uint32_t>(out.strip_indices.size());

    const auto hair_bytes = (out.parent_pts.size() + out.shade_pts.size() + out.links.size() +
        out.xpbd_skin_binds.size() + out.curves_meta.size() + out.strip_indices.size()) * 4u;
    bytes_left -= static_cast<uint32_t>(hair_bytes);
    // Guide lines are optional and use only the remaining packed payload budget.
    const uint32_t guide_step = std::max(1u, (guide_count + 1599u) / 1600u);
    for (uint32_t gi = 0; gi < guide_count; gi += guide_step) {
        const uint32_t a = static_cast<uint32_t>(offsets[gi]);
        const uint32_t b = static_cast<uint32_t>(offsets[gi + 1]);
        const uint32_t step = std::max(1u, (b - a) / 24u);
        for (uint32_t p = a; p + 1u < b; p += step) {
            const uint32_t pn = std::min(b - 1u, p + step);
            if (rad[p] < core_thresh && rad[pn] < core_thresh) continue;
            if (bytes_left < 6u * sizeof(float)) return GPU_PACK_OK;
            bytes_left -= 6u * sizeof(float);
            out.guide_lines.push_back(pos[3 * p]);
            out.guide_lines.push_back(pos[3 * p + 1]);
            out.guide_lines.push_back(pos[3 * p + 2]);
            out.guide_lines.push_back(pos[3 * pn]);
            out.guide_lines.push_back(pos[3 * pn + 1]);
            out.guide_lines.push_back(pos[3 * pn + 2]);
        }
    }
    return GPU_PACK_OK;
} catch (const std::bad_alloc&) {
    s->gpu = {};
    return GPU_PACK_OOM;
}

// Preserve the original export signature for existing worker builds.
MTG_WASM_EXPORT void mtg_wasm_pack_gpu(MtgWasmSession* s, float tip_radius_mm, uint32_t max_lossless_pts,
                                      float world_units_per_meter, float skull_rad) {
    mtg_wasm_pack_gpu_budgeted(s, tip_radius_mm, max_lossless_pts ? max_lossless_pts : 1'800'000u,
                              UINT32_MAX, world_units_per_meter, skull_rad);
}

MTG_WASM_EXPORT void mtg_wasm_destroy(MtgWasmSession* s) {
    delete s;
}

/* Metadata & stats */
MTG_WASM_EXPORT uint32_t mtg_wasm_curve_count(const MtgWasmSession* s) { return s ? s->groom.curve_count : 0; }
MTG_WASM_EXPORT uint32_t mtg_wasm_point_count(const MtgWasmSession* s) { return s ? s->groom.point_count : 0; }
MTG_WASM_EXPORT uint32_t mtg_wasm_guide_count(const MtgWasmSession* s) { return s ? s->groom.stats.guide_curve_count : 0; }
MTG_WASM_EXPORT uint32_t mtg_wasm_render_count(const MtgWasmSession* s) { return s ? s->groom.stats.render_curve_count : 0; }
MTG_WASM_EXPORT uint32_t mtg_wasm_scalp_vertex_count(const MtgWasmSession* s) { return s ? s->groom.scalp.vertex_count : 0; }
MTG_WASM_EXPORT uint32_t mtg_wasm_scalp_triangle_count(const MtgWasmSession* s) { return s ? s->groom.scalp.triangle_count : 0; }
MTG_WASM_EXPORT const char* mtg_wasm_stats_json_ptr(const MtgWasmSession* s) { return s ? s->groom.stats_json : ""; }
MTG_WASM_EXPORT uint32_t mtg_wasm_stats_json_len(const MtgWasmSession* s) { return s ? s->groom.stats_json_byte_count : 0; }

/* Canonical frame */
MTG_WASM_EXPORT uint32_t mtg_wasm_frame_front_axis(const MtgWasmSession* s) { return s ? s->groom.frame.front_axis : 0; }
MTG_WASM_EXPORT float mtg_wasm_frame_origin_x(const MtgWasmSession* s) { return s ? static_cast<float>(s->groom.frame.origin_world[0]) : 0.0f; }
MTG_WASM_EXPORT float mtg_wasm_frame_origin_y(const MtgWasmSession* s) { return s ? static_cast<float>(s->groom.frame.origin_world[1]) : 0.0f; }
MTG_WASM_EXPORT float mtg_wasm_frame_origin_z(const MtgWasmSession* s) { return s ? static_cast<float>(s->groom.frame.origin_world[2]) : 0.0f; }
MTG_WASM_EXPORT float mtg_wasm_frame_scale(const MtgWasmSession* s) { return s ? static_cast<float>(s->groom.frame.world_units_per_canonical_unit) : 1.0f; }
MTG_WASM_EXPORT double mtg_wasm_elapsed_ms(const MtgWasmSession* s) { return s ? s->groom.stats.elapsed_ms : 0.0; }

/* Raw curve/point/scalp buffers (for lossless Alembic & Scalp export) */
MTG_WASM_EXPORT const int32_t* mtg_wasm_curve_offsets(const MtgWasmSession* s) { return s ? s->groom.curves.offsets : nullptr; }
MTG_WASM_EXPORT const float* mtg_wasm_curve_root_uv(const MtgWasmSession* s) { return s ? s->groom.curves.root_uv : nullptr; }
MTG_WASM_EXPORT const int32_t* mtg_wasm_curve_lock_id(const MtgWasmSession* s) { return s ? s->groom.curves.lock_id : nullptr; }
MTG_WASM_EXPORT const int32_t* mtg_wasm_curve_foreground_tier(const MtgWasmSession* s) { return s ? s->groom.curves.foreground_tier : nullptr; }
MTG_WASM_EXPORT const int32_t* mtg_wasm_curve_updo_region(const MtgWasmSession* s) { return s ? s->groom.curves.updo_region : nullptr; }
MTG_WASM_EXPORT const int32_t* mtg_wasm_curve_braid_bundle(const MtgWasmSession* s) { return s ? s->groom.curves.braid_bundle : nullptr; }
MTG_WASM_EXPORT const int32_t* mtg_wasm_curve_source_component(const MtgWasmSession* s) { return s ? s->groom.curves.source_component : nullptr; }
MTG_WASM_EXPORT const int32_t* mtg_wasm_curve_scalp_gather_end(const MtgWasmSession* s) { return s ? s->groom.curves.scalp_gather_end : nullptr; }
MTG_WASM_EXPORT const int32_t* mtg_wasm_curve_root_triangle(const MtgWasmSession* s) { return s ? s->groom.curves.root_triangle : nullptr; }
MTG_WASM_EXPORT const float* mtg_wasm_point_positions_xyz(const MtgWasmSession* s) { return s ? s->groom.points.positions_xyz : nullptr; }
MTG_WASM_EXPORT const float* mtg_wasm_point_radius(const MtgWasmSession* s) { return s ? s->groom.points.radius : nullptr; }
MTG_WASM_EXPORT const float* mtg_wasm_point_source_color_rgba(const MtgWasmSession* s) { return s ? s->groom.points.source_color_rgba : nullptr; }
MTG_WASM_EXPORT const float* mtg_wasm_scalp_positions_xyz(const MtgWasmSession* s) { return s ? s->groom.scalp.positions_xyz : nullptr; }
MTG_WASM_EXPORT const int32_t* mtg_wasm_scalp_triangle_indices(const MtgWasmSession* s) { return s ? s->groom.scalp.triangle_indices : nullptr; }
MTG_WASM_EXPORT const float* mtg_wasm_scalp_vertex_uv(const MtgWasmSession* s) { return s ? s->groom.scalp.vertex_uv : nullptr; }

/* Pre-packed GPU viewport getters */
MTG_WASM_EXPORT uint32_t mtg_wasm_gpu_point_count(const MtgWasmSession* s) { return s ? s->gpu.point_count : 0; }
MTG_WASM_EXPORT uint32_t mtg_wasm_gpu_curve_count(const MtgWasmSession* s) { return s ? s->gpu.curve_count : 0; }
MTG_WASM_EXPORT uint32_t mtg_wasm_gpu_strip_index_count(const MtgWasmSession* s) { return s ? s->gpu.strip_index_count : 0; }
MTG_WASM_EXPORT uint32_t mtg_wasm_gpu_guide_line_floats(const MtgWasmSession* s) { return s ? static_cast<uint32_t>(s->gpu.guide_lines.size()) : 0; }
MTG_WASM_EXPORT const float* mtg_wasm_gpu_parent_pts(const MtgWasmSession* s) { return s ? s->gpu.parent_pts.data() : nullptr; }
MTG_WASM_EXPORT const float* mtg_wasm_gpu_shade_pts(const MtgWasmSession* s) { return s ? s->gpu.shade_pts.data() : nullptr; }
MTG_WASM_EXPORT const uint32_t* mtg_wasm_gpu_links(const MtgWasmSession* s) { return s ? s->gpu.links.data() : nullptr; }
MTG_WASM_EXPORT const float* mtg_wasm_gpu_curves_meta(const MtgWasmSession* s) { return s ? s->gpu.curves_meta.data() : nullptr; }
MTG_WASM_EXPORT const uint32_t* mtg_wasm_gpu_strip_indices(const MtgWasmSession* s) { return s ? s->gpu.strip_indices.data() : nullptr; }
MTG_WASM_EXPORT const uint32_t* mtg_wasm_gpu_density_counts(const MtgWasmSession* s) { return s ? s->gpu.density_index_counts.data() : nullptr; }
MTG_WASM_EXPORT const float* mtg_wasm_gpu_guide_lines(const MtgWasmSession* s) { return s ? s->gpu.guide_lines.data() : nullptr; }
MTG_WASM_EXPORT float mtg_wasm_gpu_ref_r(const MtgWasmSession* s) { return s ? s->gpu.reference_color[0] : 0.08f; }
MTG_WASM_EXPORT float mtg_wasm_gpu_ref_g(const MtgWasmSession* s) { return s ? s->gpu.reference_color[1] : 0.06f; }
MTG_WASM_EXPORT float mtg_wasm_gpu_ref_b(const MtgWasmSession* s) { return s ? s->gpu.reference_color[2] : 0.05f; }
MTG_WASM_EXPORT float mtg_wasm_gpu_tip_radius_world(const MtgWasmSession* s) { return s ? s->gpu.tip_radius_world : 0.0001f; }
MTG_WASM_EXPORT uint32_t mtg_wasm_gpu_physics_layout() { return GPU_PHYSICS_LAYOUT; }
MTG_WASM_EXPORT uint32_t mtg_wasm_gpu_xpbd_guide_count(const MtgWasmSession* s) { return s ? s->gpu.xpbd_guide_count : 0; }
MTG_WASM_EXPORT const float* mtg_wasm_gpu_xpbd_guides(const MtgWasmSession* s) { return s ? s->gpu.xpbd_guides.data() : nullptr; }
MTG_WASM_EXPORT const float* mtg_wasm_gpu_xpbd_skin_binds(const MtgWasmSession* s) { return s ? s->gpu.xpbd_skin_binds.data() : nullptr; }
