#include "groom_internal.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <functional>
#include <limits>
#include <locale>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>

namespace mtg {

void parallel_ranges(std::size_t count, std::uint32_t requested, std::size_t grain,
                     const std::function<void(std::size_t, std::size_t)> &work) {
    if (!count)
        return;
    const auto cpus = std::max(1u, std::thread::hardware_concurrency());
    const auto threads =
        std::min<std::size_t>({requested ? requested : cpus, cpus, (count + grain - 1) / grain});
    if (threads <= 1) {
        work(0, count);
        return;
    }
    std::atomic_size_t cursor{};
    std::atomic_bool cancelled{};
    std::exception_ptr error;
    std::mutex error_mutex;
    auto worker = [&] {
        try {
            while (!cancelled.load(std::memory_order_relaxed)) {
                auto begin = cursor.fetch_add(grain, std::memory_order_relaxed);
                if (begin >= count)
                    break;
                work(begin, std::min(count, begin + grain));
            }
        } catch (...) {
            std::lock_guard guard(error_mutex);
            if (!error)
                error = std::current_exception();
            cancelled.store(true, std::memory_order_relaxed);
        }
    };
    {
        std::vector<std::jthread> pool;
        pool.reserve(threads - 1);
        for (std::size_t i = 1; i < threads; ++i)
            pool.emplace_back(worker);
        worker();
    }
    if (error)
        std::rethrow_exception(error);
}

namespace {
Vec3f operator+(Vec3f a, Vec3f b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
Vec3f operator-(Vec3f a, Vec3f b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
Vec3f operator*(Vec3f a, float t) {
    return {a.x * t, a.y * t, a.z * t};
}
float dot(Vec3f a, Vec3f b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
float length(Vec3f x) {
    return std::sqrt(dot(x, x));
}
Vec3f unit(Vec3f v) {
    return v * (1.f / std::max(length(v), 1e-20f));
}
Vec3f cross(Vec3f a, Vec3f b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float ramp(float x) {
    x = std::clamp(x, 0.f, 1.f);
    return x * x * (3 - 2 * x);
}
void put(std::vector<float> &v, std::size_t i, Vec3f p) {
    v[3 * i] = p.x;
    v[3 * i + 1] = p.y;
    v[3 * i + 2] = p.z;
}
Vec3f get(const std::vector<float> &v, std::size_t i) {
    return {v[3 * i], v[3 * i + 1], v[3 * i + 2]};
}
void invalid(const char *message) {
    throw SolveError(MTG_INVALID_ARGUMENT, message);
}
void limit(const char *message) {
    throw SolveError(MTG_LIMIT_EXCEEDED, message);
}

template <class T> bool aligned(const T *p) {
    return reinterpret_cast<std::uintptr_t>(p) % alignof(T) == 0;
}
template <class T> void header(const T *p) {
    if (!p || !aligned(p))
        invalid("Missing or misaligned ABI descriptor");
    if (p->struct_size != sizeof(T) || p->abi_version != MTG_ABI_VERSION)
        throw SolveError(MTG_ABI_MISMATCH, "Native descriptor size or ABI version mismatch");
}
template <class T> std::span<const T> buffer(const T *p, std::size_t n, bool optional = false) {
    if (!p) {
        if (n && !optional)
            invalid("Required input buffer is null");
        return {};
    }
    const auto base = reinterpret_cast<std::uintptr_t>(p);
    if (!aligned(p))
        invalid("Misaligned input buffer");
    if (n > std::size_t(PTRDIFF_MAX) / sizeof(T) || n > (UINTPTR_MAX - base) / sizeof(T))
        limit("Input buffer address overflow");
    return {p, n};
}
void finite_buffer(std::span<const float> values) {
    if (std::any_of(values.begin(), values.end(), [](float x) { return !std::isfinite(x); }))
        invalid("Non-finite mesh or material data");
}
void validate_texture(const MtgTextureView *v, bool normal) {
    if (!v)
        return;
    if (!aligned(v))
        invalid("Misaligned texture descriptor");
    if (v->struct_size != sizeof(*v))
        throw SolveError(MTG_ABI_MISMATCH, "Texture descriptor size mismatch");
    if (v->reserved || !v->width || !v->height || v->row_order > MTG_ROW_V1_FIRST ||
        v->wrap_u > MTG_WRAP_CLIP || v->wrap_v > MTG_WRAP_CLIP ||
        (normal ? v->encoding != MTG_RGB_NORMAL_GL : v->encoding > MTG_RGB_SRGB))
        invalid("Invalid texture dimensions, sampling or encoding");
    std::uint64_t row = std::uint64_t(v->width) * 4 * sizeof(float);
    auto stride = v->row_stride_bytes ? v->row_stride_bytes : row;
    if (stride < row || stride % alignof(float) || row > v->byte_count ||
        (v->height > 1 && stride > (v->byte_count - row) / (v->height - 1)))
        invalid("Texture stride or byte count is too small");
    auto span = buffer(v->pixels_rgba, ((v->height - 1) * stride + row) / sizeof(float));
    for (std::uint32_t y = 0; y < v->height; ++y) {
        auto pixels = span.subspan(std::uint64_t(y) * (stride / sizeof(float)), row / sizeof(float));
        finite_buffer(pixels);
        if (normal)
            for (std::size_t i = 0; i < pixels.size(); i += 4)
                for (int k = 0; k < 3; ++k)
                    if (pixels[i + k] < 0 || pixels[i + k] > 1)
                        invalid("NormalGL channels must lie in [0,1]");
    }
}
MeshView validate_mesh(const MtgInputMesh *m) {
    header(m);
    const auto v = std::size_t(m->vertex_count), f = std::size_t(m->triangle_count);
    if (v < 3 || !f)
        invalid("Mesh needs vertices and triangles");
    if (v > INT32_MAX || f > INT32_MAX / 3 || m->material_count > INT32_MAX)
        limit("Mesh exceeds signed index domain");
    if (m->color_domain > MTG_COLOR_CORNER ||
        ((m->color_domain == MTG_COLOR_NONE) != (m->colors_rgba == nullptr)))
        invalid("Mesh color domain/pointer mismatch");
    if (!m->material_count && (m->materials || m->triangle_material_slot))
        invalid("Empty material table must use null pointers");
    MeshView view{buffer(m->positions_xyz, 3 * v),
                  buffer(m->triangle_indices, 3 * f),
                  buffer(m->triangle_uv, 6 * f, true),
                  buffer(m->normal_triangle_uv, 6 * f, true),
                  buffer(m->colors_rgba, m->color_domain == MTG_COLOR_NONE
                                             ? 0
                                             : 4 * (m->color_domain == MTG_COLOR_VERTEX ? v : 3 * f)),
                  buffer(m->materials, m->material_count),
                  buffer(m->triangle_material_slot, f, m->material_count <= 1),
                  m->color_domain};
    finite_buffer(view.world_positions_xyz);
    finite_buffer(view.triangle_uv);
    finite_buffer(view.normal_triangle_uv);
    finite_buffer(view.colors_rgba);
    for (auto i : view.triangle_indices)
        if (i < 0 || std::size_t(i) >= v)
            invalid("Triangle vertex index out of range");
    for (auto i : view.triangle_material_slot)
        if (i < -1 || i >= std::int32_t(m->material_count))
            invalid("Triangle material slot out of range");
    for (auto &mat : view.materials) {
        if (mat.reserved)
            invalid("Material reserved field must be zero");
        finite_buffer(mat.base_color_linear_rgb);
        validate_texture(mat.base_color, false);
        validate_texture(mat.normal_gl, true);
    }
    return view;
}
SolveOptions validate_options(const MtgSolveConfig *c) {
    SolveOptions o;
    if (!c)
        return o;
    header(c);
    if (c->reserved || c->front_axis > MTG_FRONT_NEG_Y || c->parting_mode > MTG_PART_WHORL ||
        c->flow_precision > MTG_FLOW_FINE)
        invalid("Unknown solve option");
    if (c->points_per_curve && c->points_per_curve < 3)
        invalid("points_per_curve must be zero or at least three");
    if (c->max_macro_locks > MTG_MAX_MACRO_LOCKS)
        limit("Macro lock count exceeds ABI limit");
    if (!std::isfinite(c->meters_per_world_unit) || c->meters_per_world_unit <= 0 ||
        !std::isfinite(c->root_radius_mm) || c->root_radius_mm <= 0 ||
        !(c->tip_radius_mm > 0 && c->tip_radius_mm <= c->root_radius_mm) ||
        !(c->volume_loft >= .3f && c->volume_loft <= 2) ||
        !(c->scalp_inset_ratio >= 0 && c->scalp_inset_ratio < 1) || !std::isfinite(c->head_clearance_mm) ||
        c->head_clearance_mm < 0 || !(c->depth_step_mm > 0) || !std::isfinite(c->depth_step_mm))
        invalid("Invalid physical solve parameters");
    for (auto x : c->fallback_color_linear_rgb)
        if (!(x >= 0 && x <= 1))
            invalid("Invalid linear fallback color");
    o.front_axis = c->front_axis;
    o.parting_mode = c->parting_mode;
    o.flow_precision = c->flow_precision;
    o.seed = c->seed;
    o.strand_count = c->strand_count;
    o.thread_count = c->thread_count;
    if (c->points_per_curve)
        o.points_per_curve = c->points_per_curve;
    if (c->max_macro_locks)
        o.max_macro_locks = c->max_macro_locks;
    if ((std::uint64_t(std::max(c->strand_count, 1u)) + 1) * o.points_per_curve > INT32_MAX)
        limit("Curve budget exceeds signed point domain");
    o.meters_per_world_unit = c->meters_per_world_unit;
    o.root_radius_mm = c->root_radius_mm;
    o.tip_radius_mm = c->tip_radius_mm;
    o.volume_loft = c->volume_loft;
    o.scalp_inset_ratio = c->scalp_inset_ratio;
    o.head_clearance_mm = c->head_clearance_mm;
    o.depth_step_mm = c->depth_step_mm;
    std::copy_n(c->fallback_color_linear_rgb, 3, o.fallback_color.begin());
    return o;
}

void allocate(GroomStorage &g, std::size_t n, std::size_t p) {
    auto &c = g.curves;
    c.offsets.resize(n + 1);
    c.root_uv.resize(2 * n);
    c.root_triangle.resize(n);
    c.root_barycentric.resize(3 * n);
    c.groom_guide.resize(n);
    c.lock_id.resize(n);
    c.parent_lock_id.resize(n);
    c.parent_u.resize(n);
    c.guide_curve_index.resize(n);
    c.volume_layer.resize(n);
    c.volume_depth.resize(n);
    c.feather_tip.resize(n);
    c.density_key.resize(n);
    c.flyaway_key.resize(n);
    c.source_component.resize(n);
    c.attachment_component.resize(n);
    c.foreground_tier.resize(n);
    c.updo_region.resize(n);
    c.braid_bundle.resize(n);
    c.scalp_gather_end.resize(n);
    auto &q = g.points;
    q.positions_xyz.resize(3 * p);
    q.radius.resize(p);
    q.source_color_rgba.resize(4 * p);
    q.clump_offset_xyz.resize(3 * p);
    q.finish_allowance.resize(p);
    q.ombre_factor.resize(p);
    q.ribbon_spread_xyz.resize(3 * p);
    q.ribbon_finish.resize(p);
    q.ribbon_normal_xyz.resize(3 * p);
    q.outward_allowance.resize(p);
    q.flyaway_gain.resize(p);
    q.volume_depth.resize(p);
    q.inner_ao.resize(p);
    q.surf_normal_xyz.resize(3 * p);
    q.cav_eligible.resize(p);
    q.cav_3q.resize(p);
    q.parent_point_u.resize(p);
    q.xpbd_bind_u.resize(p);
}
std::pair<float, float> cavity_masks(const SourceAnalysis &a, Vec3f p, Vec3f normal, bool undercoat) {
    const auto &c = a.cavity;
    const auto h = a.cranial.head_center;
    const float r = a.cranial.skull_radius;
    const float x = (p.x - h.x) / r, y = (p.y - h.y) / r;
    // The visible footprint widens on the rear wall. Feather the lower and
    // lateral edges into exterior fibers while keeping the foreground bright.
    const float spread = 1.03f + .75f * ramp((-x + .10f) / .86f);
    const float contour = .18f * r * ramp((std::abs(y) - .64f) / .94f);
    const float top = c.z_max + .14f * r - contour;
    const float bottom = c.z_min - .24f * r + contour;
    if (std::abs(y) > spread + .26f || p.z < bottom || p.z > top)
        return {};
    const float cavity_height = ramp((top - p.z) / (.34f * r)) * ramp((p.z - bottom) / (.51f * r));
    const float transverse = ramp((spread + .26f - std::abs(y)) / .61f);
    const float recessed = ramp((c.aperture_x - p.x - .090f * r) / (.33f * r));
    const float radial = (x * normal.x + y * normal.y) / std::max(.05f, std::hypot(x, y));
    const float inside = ramp((-.08f - radial) / .32f);
    const float rear = ramp((-.14f - x) / .41f);
    const float width = transverse * std::max(rear, inside);
    const float body = cavity_height * std::max(width * recessed, undercoat ? transverse : 0.f);
    const float lateral_normal = normal.y * std::copysign(1.f, y);
    const float side = ramp((std::abs(y) - .30f) / .25f) * ramp((.14f - lateral_normal) / .36f);
    return {body, cavity_height * transverse * recessed * inside * side};
}
std::optional<SurfaceHit> refresh(const SourceAnalysis &a, const FlowAndFeatures &f, const DraftCurve &c,
                                  const PathSample &p) {
    auto id = p.support.face;
    SurfaceFilter filter{p.outward, .40f, id >= 0 ? a.faces[id].component : c.source_component,
                         id >= 0 ? f.feature_by_face[id] : c.feature, f.feature_by_face};
    float reach = std::max(a.frame.canonical_mm(10), .12f * a.cranial.skull_radius);
    if (id >= 0) {
        const auto &t = a.mesh.triangles[id];
        auto v0 = a.mesh.vertices[t[0]], e = a.mesh.vertices[t[1]] - v0, b = a.mesh.vertices[t[2]] - v0;
        auto n = a.faces[id].normal, delta = p.position - v0;
        float height = dot(n, delta), area = a.faces[id].twice_area;
        if (area > 0 && dot(n, p.outward) >= .4f) {
            float y = dot(cross(delta, b), n) / area, z = dot(cross(e, delta), n) / area, x = 1 - y - z;
            if (x >= 0 && y >= 0 && z >= 0 && std::abs(height) < reach)
                return SurfaceHit{{id, {x, y, z}}, p.position - n * height, n, std::abs(height)};
        }
    }
    auto hit = nearest_exterior(a, p.position, reach, filter);
    if (!hit && id >= 0) {
        // Root launches and recessed undercoat may be far from the scan. Use
        // the known source triangle for albedo without labeling it as a close hit.
        const auto &t = a.mesh.triangles[id];
        auto w = p.support.barycentric;
        auto q = a.mesh.vertices[t[0]] * w.x + a.mesh.vertices[t[1]] * w.y + a.mesh.vertices[t[2]] * w.z;
        hit = SurfaceHit{p.support, q, a.faces[id].normal, length(q - p.position)};
    }
    return hit;
}
} // namespace

GroomStorage bake_and_pack(const MeshView &mesh, const SourceAnalysis &a, const FlowAndFeatures &f,
                           const SolveOptions &o, const GroomDraft &d, MtgSolveStats &stats) {
    GroomStorage g;
    auto &sc = g.scalp;
    const auto &scalp = a.scalp.mesh;
    sc.positions_xyz.resize(scalp.vertices.size() * 3);
    sc.vertex_uv.resize(scalp.vertices.size() * 2);
    sc.triangle_indices.reserve(scalp.triangles.size() * 3);
    for (std::size_t i = 0; i < scalp.vertices.size(); ++i) {
        put(sc.positions_xyz, i, a.frame.world_position(scalp.vertices[i]));
        sc.vertex_uv[2 * i] = a.scalp.vertex_uv[i].x;
        sc.vertex_uv[2 * i + 1] = a.scalp.vertex_uv[i].y;
    }
    for (auto &tri : scalp.triangles)
        sc.triangle_indices.insert(sc.triangle_indices.end(), tri.begin(), tri.end());
    auto n = d.curves.size(), np = d.points.size();
    allocate(g, n, np);
    auto &cv = g.curves;
    auto &pt = g.points;
    cv.offsets.back() = std::int32_t(np);
    const float mm = a.frame.canonical_mm(1), scale = a.frame.world_length(1);
    std::vector<float> support_mm(np, -1.f);
    parallel_ranges(n, o.thread_count, 32, [&](std::size_t first, std::size_t last) {
        for (auto i = first; i < last; ++i) {
            auto &c = d.curves[i];
            auto path = std::span(d.points).subspan(c.points.first, c.points.count);
            cv.offsets[i] = int(c.points.first);
            cv.groom_guide[i] = int(c.kind == CurveKind::macro_guide);
            cv.lock_id[i] = c.lock_id;
            cv.parent_lock_id[i] = invalid_id;
            cv.parent_u[i] = no_parent_u;
            cv.guide_curve_index[i] = c.guide_curve_index;
            cv.volume_layer[i] = c.layer;
            cv.feather_tip[i] = c.feather_tip;
            cv.density_key[i] = c.density_key;
            cv.flyaway_key[i] = c.flyaway_key;
            cv.source_component[i] = c.source_component;
            cv.attachment_component[i] = c.attachment_component;
            cv.foreground_tier[i] = c.foreground_tier;
            cv.updo_region[i] = c.updo_region;
            cv.braid_bundle[i] = c.braid_bundle;
            cv.scalp_gather_end[i] = std::int32_t(c.scalp_gather_end);
            cv.root_triangle[i] = c.pin.triangle;
            put(cv.root_barycentric, i, c.pin.barycentric);
            cv.root_uv[2 * i] = c.pin.uv.x;
            cv.root_uv[2 * i + 1] = c.pin.uv.y;
            float distance = 0;
            for (std::size_t j = 1; j < path.size(); ++j)
                distance += length(path[j].sample.position - path[j - 1].sample.position);
            const auto witness =
                std::find_if(path.begin(), path.end(), [](auto &p) { return p.sample.support.face >= 0; });
            const auto launch_color = witness == path.end()
                                          ? o.fallback_color
                                          : sample_base_color(mesh, witness->sample.support, o.fallback_color);
            float cumulative = 0, depth_sum = 0;
            for (std::size_t j = 0; j < path.size(); ++j) {
                auto &p = path[j];
                auto k = c.points.first + j;
                auto x = p.sample.position;
                if (j)
                    cumulative += length(x - path[j - 1].sample.position);
                float u = cumulative / std::max(distance, 1e-20f);
                auto before = path[j ? j - 1 : j].sample.position,
                     after = path[std::min(j + 1, path.size() - 1)].sample.position;
                auto tangent = unit(after - before);
                auto hit = refresh(a, f, c, p.sample);
                auto normal = hit ? hit->normal : p.sample.outward;
                auto rgb = hit ? sample_base_color(mesh, hit->ref, launch_color) : launch_color;
                if (j && p.sample.support.face >= 0 && hit && !cv.groom_guide[i])
                    support_mm[k] = float(a.frame.millimeters(hit->distance));
                auto world = a.frame.world_position(x);
                if (!j && c.pin.triangle >= 0) {
                    auto t = scalp.triangles[c.pin.triangle];
                    auto w = c.pin.barycentric;
                    world = get(sc.positions_xyz, t[0]) * w.x + get(sc.positions_xyz, t[1]) * w.y +
                            get(sc.positions_xyz, t[2]) * w.z;
                }
                put(pt.positions_xyz, k, world);
                pt.radius[k] = p.radius * scale;
                if (!std::isfinite(world.x) || !std::isfinite(world.y) || !std::isfinite(world.z) ||
                    !(pt.radius[k] > 0) || !std::isfinite(pt.radius[k]))
                    invalid("Output lengths exceed float32 world representation");
                if (j) {
                    auto previous = get(pt.positions_xyz, k - 1);
                    if (world.x == previous.x && world.y == previous.y && world.z == previous.z)
                        invalid("World offset collapses adjacent controls in float32");
                }
                for (int ch = 0; ch < 3; ++ch)
                    pt.source_color_rgba[4 * k + ch] = std::max(0.f, rgb[ch]);
                pt.source_color_rgba[4 * k + 3] = 1;
                pt.ombre_factor[k] = std::clamp(u, 0.f, 1.f);
                pt.parent_point_u[k] = no_parent_u;
                pt.xpbd_bind_u[k] = p.stream_u;
                pt.volume_depth[k] = p.volume_depth;
                depth_sum += p.volume_depth;
                put(pt.surf_normal_xyz, k, a.frame.world_direction(normal));
                auto [rear, oblique] = cavity_masks(a, x, normal, c.kind == CurveKind::posterior_undercoat);
                pt.cav_eligible[k] = rear;
                pt.cav_3q[k] = oblique;
                pt.inner_ao[k] = std::clamp(.70f + .30f * p.volume_depth - .14f * rear, 0.f, 1.f);
                const auto side = unit(cross(normal, tangent));
                float fade = ramp(u / .18f) * ramp((1 - u) / .12f);
                float room = std::max(0.f, solid_gap(a, x) - mm * o.head_clearance_mm);
                const float max_spread =
                    mm * (c.kind == CurveKind::lateral_fill
                              ? 1.3f
                              : (f.has_updo_bun && c.updo_region != MTG_UPDO_PLAIT ? 1.48f : .80f));
                float spread_finish = max_spread * fade;
                if (a.explicit_head)
                    spread_finish = std::min(spread_finish, (room + .25f * mm) * fade);
                float normal_finish =
                    std::min(room, mm * (c.kind == CurveKind::lateral_fill ? 1.3f : .80f)) * fade;
                if (c.kind == CurveKind::macro_guide || !hit || aperture_zone(a, x)) {
                    spread_finish = 0;
                    normal_finish = 0;
                }
                // Bound child offsets near a free rim or opposing sheet; preserve tangential soft-ribbon width across shallow sculpted grooves.
                if (spread_finish > 0) {
                    auto face = hit->ref.face;
                    auto t = a.mesh.triangles[face];
                    auto b = hit->ref.barycentric;
                    const std::array<float, 3> bary{b.x, b.y, b.z};
                    for (int edge = 0; edge < 3; ++edge) {
                        const auto twin = a.topology.twin[3 * std::size_t(face) + edge];
                        if (twin < 0 || (f.flow[face].cut_edges & (1u << edge))) {
                            auto e = a.mesh.vertices[t[(edge + 2) % 3]] - a.mesh.vertices[t[(edge + 1) % 3]];
                            const float edge_bound =
                                .8f * bary[edge] * a.faces[face].twice_area / std::max(1e-20f, length(e));
                            normal_finish = std::min(normal_finish, edge_bound);
                            const bool hard_rim =
                                twin < 0 || dot(a.faces[face].normal, a.faces[twin / 3].normal) < -.15f;
                            spread_finish =
                                std::min(spread_finish, hard_rim ? edge_bound : std::max(edge_bound, .62f * max_spread * fade));
                        }
                    }
                }
                float amount = (2 * c.flyaway_key - 1) * .42f * spread_finish;
                put(pt.clump_offset_xyz, k, a.frame.world_direction(side) * (amount * scale));
                put(pt.ribbon_spread_xyz, k, a.frame.world_direction(side) * (spread_finish * scale));
                put(pt.ribbon_normal_xyz, k, a.frame.world_direction(normal) * (-.55f * normal_finish * scale));
                pt.finish_allowance[k] = spread_finish * scale;
                pt.outward_allowance[k] = c.layer == MTG_LAYER_HALO ? std::min(normal_finish, .30f * mm) * scale : 0;
                pt.ribbon_finish[k] = fade;
                pt.flyaway_gain[k] =
                    c.kind == CurveKind::posterior_undercoat ? 0.f : (.04f + .10f * p.volume_depth) * fade;
            }
            cv.volume_depth[i] = depth_sum / float(path.size());
        }
    });
    support_mm.erase(std::remove(support_mm.begin(), support_mm.end(), -1.f), support_mm.end());
    auto quantile = [&](double q) -> double {
        if (support_mm.empty())
            return -1;
        auto k = std::size_t(q * double(support_mm.size() - 1));
        std::nth_element(support_mm.begin(), support_mm.begin() + k, support_mm.end());
        return support_mm[k];
    };
    stats.surface_support_p50_mm = quantile(.5);
    stats.surface_support_p90_mm = quantile(.9);
    stats.macro_lock_count = 1 + *std::max_element(cv.lock_id.begin(), cv.lock_id.end());
    stats.guide_curve_count = d.guide_curve_count;
    stats.render_curve_count = std::uint32_t(n) - d.guide_curve_count;
    stats.attached_curve_count = stats.posterior_undercoat_curve_count = stats.crown_bridge_curve_count = 0;
    for (const auto &c : d.curves) {
        stats.posterior_undercoat_curve_count += c.kind == CurveKind::posterior_undercoat;
        stats.crown_bridge_curve_count += c.kind == CurveKind::crown_bridge;
    }
    return g;
}

namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

MtgOutputGroom views(GroomStorage &owner, const CanonicalFrame &frame, const MtgSolveStats &stats) {
    auto &c = owner.curves;
    auto &p = owner.points;
    auto &s = owner.scalp;
    MtgOutputGroom result{};
    result.struct_size = sizeof(result);
    result.abi_version = MTG_ABI_VERSION;
    result.owner = &owner;
    result.curve_count = std::uint32_t(c.lock_id.size());
    result.point_count = std::uint32_t(p.radius.size());
    result.curves = {c.offsets.data(),           c.root_uv.data(),
                     c.root_triangle.data(),     c.root_barycentric.data(),
                     c.groom_guide.data(),       c.lock_id.data(),
                     c.parent_lock_id.data(),    c.parent_u.data(),
                     c.guide_curve_index.data(), c.volume_layer.data(),
                     c.volume_depth.data(),      c.feather_tip.data(),
                     c.density_key.data(),       c.flyaway_key.data(),
                     c.source_component.data(),  c.attachment_component.data(),
                     c.foreground_tier.data(),   c.updo_region.data(),
                     c.braid_bundle.data(),      c.scalp_gather_end.data()};
    result.points = {p.positions_xyz.data(),     p.radius.data(),
                     p.source_color_rgba.data(), p.clump_offset_xyz.data(),
                     p.finish_allowance.data(),  p.ombre_factor.data(),
                     p.ribbon_spread_xyz.data(), p.ribbon_finish.data(),
                     p.ribbon_normal_xyz.data(), p.outward_allowance.data(),
                     p.flyaway_gain.data(),      p.volume_depth.data(),
                     p.inner_ao.data(),          p.surf_normal_xyz.data(),
                     p.cav_eligible.data(),      p.cav_3q.data(),
                     p.parent_point_u.data(),   p.xpbd_bind_u.data()};
    result.scalp = {std::uint32_t(s.vertex_uv.size() / 2), std::uint32_t(s.triangle_indices.size() / 3),
                    s.positions_xyz.data(), s.triangle_indices.data(), s.vertex_uv.data()};
    result.frame = {{frame.origin_world.x, frame.origin_world.y, frame.origin_world.z},
                    frame.world_units_per_canonical_unit,
                    frame.front_axis,
                    frame.front_confidence};
    result.stats = stats;
    result.stats_json = owner.stats_json.c_str();
    result.stats_json_byte_count = std::uint32_t(owner.stats_json.size());
    return result;
}
struct FeatureCounts {
    std::size_t wisp_regions{}, emitted_wisp_regions{};
};
std::string make_stats_json(const MtgSolveStats &s, std::uint32_t rejected_render, const FeatureCounts &features,
                            const FlowAndFeatures &flow, double dijkstra_ms,
                            double tracing_ms, const SourceAnalysis &a, std::size_t paths, std::uint32_t refill) {
    std::ostringstream json;
    json.imbue(std::locale::classic());
    json.precision(14);
    json << "{\"abi_version\":" << MTG_ABI_VERSION;
#define MTG_STAT(field) json << ",\"" #field "\":" << s.field
    MTG_STAT(input_vertex_count);
    MTG_STAT(input_triangle_count);
    MTG_STAT(active_triangle_count);
    MTG_STAT(degenerate_triangle_count);
    MTG_STAT(cavity_triangle_count);
    MTG_STAT(mannequin_triangle_count);
    MTG_STAT(neck_plug_triangle_count);
    MTG_STAT(accessory_triangle_count);
    MTG_STAT(feature_count);
    MTG_STAT(macro_lock_count);
    MTG_STAT(guide_curve_count);
    MTG_STAT(render_curve_count);
    MTG_STAT(attached_curve_count);
    MTG_STAT(posterior_undercoat_curve_count);
    MTG_STAT(opened_ahoge_count);
    MTG_STAT(crown_bridge_curve_count);
    MTG_STAT(elapsed_ms);
    MTG_STAT(analysis_ms);
    MTG_STAT(flow_ms);
    MTG_STAT(trace_emit_ms);
    MTG_STAT(postpass_ms);
    MTG_STAT(bake_pack_ms);
    MTG_STAT(surface_support_p50_mm);
    MTG_STAT(surface_support_p90_mm);
#undef MTG_STAT
    json << ",\"dijkstra_ms\":" << dijkstra_ms << ",\"tracing_ms\":" << tracing_ms
         << ",\"classified_wisp_regions\":" << features.wisp_regions
         << ",\"emitted_wisp_regions\":" << features.emitted_wisp_regions
         << ",\"surface_trace_count\":" << paths << ",\"coverage_refill_count\":" << refill
         << ",\"skull_radius_world\":" << a.frame.world_length(a.cranial.skull_radius)
         << ",\"groom_mm_world\":" << a.frame.world_length(a.frame.canonical_mm(1))
         << ",\"rejected_render_curves\":" << rejected_render
         << ",\"cranial_center_world\":[" << a.frame.world_position(a.cranial.head_center).x
         << ',' << a.frame.world_position(a.cranial.head_center).y
         << ',' << a.frame.world_position(a.cranial.head_center).z << ']'
         << ",\"fringe_depth_world\":" << a.frame.world_length(a.cavity.aperture_x);
    if (flow.has_updo_bun) {
        const auto mount = a.frame.world_position(flow.updo_gather);
        json << ",\"updo_mount_world\":[" << mount.x << ',' << mount.y << ',' << mount.z << ']';
    }
    json << '}';
    return json.str();
}
void solve(const MtgInputMesh *source, const MtgSolveConfig *config, MtgOutputGroom *out) {
    const auto start = Clock::now();
    header(out);
    const auto payload = std::as_bytes(std::span(out, 1)).subspan(offsetof(MtgOutputGroom, curve_count));
    if (std::any_of(payload.begin(), payload.end(), [](std::byte x) { return x != std::byte{}; }))
        invalid("Destination must be an empty native result");
    auto o = validate_options(config);
    auto mesh = validate_mesh(source);
    const std::uint64_t renders =
        o.strand_count ? o.strand_count : (source->triangle_count >= 500000 ? 125000u : 62000u);
    if ((renders + 1) * o.points_per_curve > INT32_MAX)
        limit("Effective render budget exceeds signed point domain");
    std::optional<MeshView> head;
    if (config && config->head_mesh)
        head = validate_mesh(config->head_mesh);
    MtgSolveStats stats{};
    auto stage = Clock::now();
    auto a = analyze_source(mesh, head ? &*head : nullptr, o, stats);
    if (!(a.frame.canonical_mm(1) > 0) || !std::isfinite(a.frame.canonical_mm(1000)) ||
        !(a.frame.world_length(1) > 0) || !std::isfinite(a.frame.world_length(1)) ||
        !(a.frame.canonical_mm(o.tip_radius_mm) > 0) || !std::isfinite(a.frame.canonical_mm(o.root_radius_mm)))
        invalid("Scene scale or radius exceeds representable solve units");
    // Derive exclusive counts from the final face classifications on the raw input.
    auto &s = stats;
    std::array<std::uint32_t, 6> classes{};
    for (auto &info : a.faces)
        ++classes.at(std::size_t(info.classification));
    s.input_triangle_count = source->triangle_count;
    s.input_vertex_count = source->vertex_count;
    s.active_triangle_count = classes[0];
    s.degenerate_triangle_count = classes[1];
    s.cavity_triangle_count = classes[2];
    s.mannequin_triangle_count = classes[3];
    s.neck_plug_triangle_count = classes[4];
    s.accessory_triangle_count = classes[5];
    if (!s.active_triangle_count)
        throw SolveError(MTG_NO_GROOM, "No exterior source triangles");
    stats.analysis_ms = elapsed(stage);
    stage = Clock::now();
    auto f = build_flow_and_features(mesh, a, o, stats);
    stats.feature_count = std::uint32_t(f.features.size());
    stats.flow_ms = elapsed(stage);
    stage = Clock::now();
    double dijkstra_ms{}, tracing_ms{};
    std::size_t path_count{};
    std::uint32_t refill_count{};
    auto field = solve_geodesic(a, f, o);
    dijkstra_ms = elapsed(stage);
    auto draft = [&] {
        auto trace = [&] {
            auto t = Clock::now();
            auto result = trace_geodesic_paths(a, f, field, o);
            tracing_ms = elapsed(t);
            path_count = result.paths.size();
            refill_count = result.refill_paths;
            return result;
        }();
        return synthesize_clumps(a, f, field, trace, o, stats);
    }();
    stats.trace_emit_ms = elapsed(stage);
    stage = Clock::now();
    open_ahoge_tips(a, f, o, draft, stats);
    snap_bang_rim(a, f, o, draft);
    cohere_clumps(a, f, o, draft);
    bridge_crown_gaps(a, f, o, draft, stats);
    root_groom(a, field, o, draft);
    field = {};
    stats.postpass_ms = elapsed(stage);
    stage = Clock::now();
    auto storage = std::make_unique<GroomStorage>(bake_and_pack(mesh, a, f, o, draft, stats));
    FeatureCounts features;
    std::vector<std::uint8_t> emitted(f.features.size());
    for (const auto &curve : draft.curves)
        if (curve.kind != CurveKind::macro_guide)
            emitted[curve.feature] = 1;
    for (std::size_t i = 0; i < f.features.size(); ++i)
        if (f.features[i].kind == FeatureKind::thin_wisp) {
            ++features.wisp_regions;
            features.emitted_wisp_regions += emitted[i];
        }
    stats.bake_pack_ms = elapsed(stage);
    stats.elapsed_ms = elapsed(start);
    storage->stats_json = make_stats_json(stats, draft.rejected_render_curves, features, f, dijkstra_ms, tracing_ms, a, path_count, refill_count);
    *out = views(*storage, a.frame, stats);
    storage.release();
}
thread_local std::array<char, 512> last_error{};
MtgStatus fail(MtgStatus status, const char *message) noexcept {
    // Allocation-free even while handling bad_alloc. Keep diagnostics valid UTF-8
    // if a worker's std::exception::what() comes from the local Windows code page.
    std::size_t n = 0;
    for (; message[n] && n + 1 < last_error.size(); ++n) {
        auto c = static_cast<unsigned char>(message[n]);
        last_error[n] = c >= 32 && c < 127 ? char(c) : '?';
    }
    last_error[n] = '\0';
    return status;
}
} // namespace
} // namespace mtg

extern "C" MTG_API MtgStatus MTG_CALL mtg_solve_groom(const MtgInputMesh *mesh, const MtgSolveConfig *config,
                                                      MtgOutputGroom *out) noexcept {
    try {
        mtg::solve(mesh, config, out);
        mtg::last_error[0] = '\0';
        return MTG_OK;
    } catch (const mtg::SolveError &e) {
        return mtg::fail(e.status(), e.what());
    } catch (const std::bad_alloc &) {
        return mtg::fail(MTG_OUT_OF_MEMORY, "Insufficient memory for solve");
    } catch (const std::length_error &e) {
        return mtg::fail(MTG_LIMIT_EXCEEDED, e.what());
    } catch (const std::exception &e) {
        return mtg::fail(MTG_INTERNAL_ERROR, e.what());
    } catch (...) {
        return mtg::fail(MTG_INTERNAL_ERROR, "Unknown native exception");
    }
}
extern "C" MTG_API void MTG_CALL mtg_free_groom(MtgOutputGroom *groom) noexcept {
    if (!groom || !mtg::aligned(groom) || groom->struct_size != sizeof(*groom) ||
        groom->abi_version != MTG_ABI_VERSION)
        return;
    delete static_cast<mtg::GroomStorage *>(groom->owner);
    *groom = {};
    groom->struct_size = sizeof(*groom);
    groom->abi_version = MTG_ABI_VERSION;
}
extern "C" MTG_API std::uint32_t MTG_CALL mtg_abi_version(void) noexcept {
    return MTG_ABI_VERSION;
}
extern "C" MTG_API const char *MTG_CALL mtg_last_error(void) noexcept {
    return mtg::last_error.data();
}
