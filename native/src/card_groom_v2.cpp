#if defined(MTG_BUILD_CARDS_V2)
#include "card_v2_internal.hpp"
#include "precision_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <numbers>
#include <numeric>
#include <queue>
#include <set>
#include <tuple>
#include <unordered_map>

namespace mtg {
// Private C++ bridge to the Realistic rasterizer. No atlas planes or C ABI changes.
std::vector<float> realistic_opacity_profiles(const CardV2Options &, int, int);
namespace {
using namespace structural_math;
using U32 = std::uint32_t;

U32 budget(const CardV2Context &ctx) {
    return std::min(ctx.options.triangle_budget, card_v2_triangle_ceiling);
}

float smooth(float x) {
    x = std::clamp(x, 0.f, 1.f);
    return x * x * (3.f - 2.f * x);
}
Vec3f blend(Vec3f a, Vec3f b, float t) {
    return a + (b - a) * t;
}
Vec3f perpendicular(Vec3f t, Vec3f n) {
    auto p = n - t * dot(t, n);
    if (length(p) < 1e-4f)
        p = cross(t, std::abs(t.z) < .8f ? Vec3f{0, 0, 1} : Vec3f{1, 0, 0});
    return unit(p);
}
Vec3f scalp_normal(const ScalpSurface &scalp, const ScalpPin &pin) {
    const auto tri = scalp.mesh.triangles[pin.triangle];
    const auto &n = scalp.vertex_normals;
    const auto w = pin.barycentric;
    return unit(n[tri[0]] * w.x + n[tri[1]] * w.y + n[tri[2]] * w.z);
}

Vec3f dome_normal(const CranialFit &head, Vec3f p) {
    const auto d = p - head.head_center;
    const auto r = head.head_radii;
    return unit({d.x / (r.x * r.x), d.y / (r.y * r.y), d.z / (r.z * r.z)});
}

struct Knot {
    Vec3f p, n;
    LinearRgb rgb;
    float width{}; // Half-width in the transported section.
    int braid{invalid_id};
};
using Path = std::vector<Knot>;

bool sculpted(FeatureKind kind) {
    return kind == FeatureKind::braid_lobe || kind == FeatureKind::updo_coil;
}

struct Strand {
    ScalpPin pin;
    ComponentId component, attachment;
    FeatureKind feature;
    Path path;
    bool stray{};
    std::span<const DraftPoint> route{}; // Hidden motion prefix, never swept as optical rows.
    FaceId plait{invalid_id};
    bool course{}; // The gathered feature buries both ends inside adjacent courses.
    bool collar{};
    std::vector<Vec3f> continuation{}; // Hidden follow-through down a measured lumen.
    bool attached{};                   // A seated branch must retain its launch through final relaxation.
    bool feature_fit{};                // Extra bend/clearance budget for a measured free feature.
};
Knot between(const Knot &a, const Knot &b, float t) {
    Knot k{blend(a.p, b.p, t), blend(a.n, b.n, t), {}, std::lerp(a.width, b.width, t), t < .5f ? a.braid : b.braid};
    for (int c = 0; c < 3; ++c)
        k.rgb[c] = std::lerp(a.rgb[c], b.rgb[c], t);
    return k;
}
std::vector<float> stations(const Path &path) {
    std::vector<float> arc(path.size());
    for (std::size_t i = 1; i < path.size(); ++i)
        arc[i] = arc[i - 1] + length(path[i].p - path[i - 1].p);
    return arc;
}
// Both the coverage witness and the final rod must use the same sparse
// physical stations. Distances include every intervening visible row.
std::vector<U32> visible_knots(std::span<const float> arc, float radius) {
    const float intervals = std::max(6.f, std::round(arc.back() / (.6f * radius)));
    const float pitch = arc.back() / intervals;
    std::vector<U32> knots{0};
    for (U32 i = 1; i < arc.size(); ++i)
        if (i + 1 == arc.size() || arc[i] >= (std::floor(arc[knots.back()] / pitch) + 1.f) * pitch)
            knots.push_back(i);
    return knots;
}
Path resample(const Path &path, std::span<const float> arc, U32 count) {
    Path result;
    result.reserve(count);
    result.push_back(path.front());
    std::size_t j = 1;
    for (U32 i = 1; i + 1 < count; ++i) {
        const float u = arc.back() * (float(i) / float(count - 1));
        while (j + 1 < path.size() && arc[j] < u)
            ++j;
        result.push_back(between(path[j - 1], path[j], (u - arc[j - 1]) / std::max(arc[j] - arc[j - 1], 1e-20f)));
    }
    result.push_back(path.back());
    return result;
}

// Uniform arc sampling is not enough for a tie throat or a braid turn: a
// long, straight shoulder can consume most of the samples while the actual
// bend is represented by one chord. Bias the parameter arc by local tangent
// change so every high-curvature interval receives longitudinal detail.
Path curvature_resample(const Path &path, U32 count) {
    if (path.size() < 3 || count < 3)
        return resample(path, stations(path), count);
    const auto arc = stations(path);
    std::vector<float> weighted(path.size());
    for (std::size_t i = 1; i < path.size(); ++i) {
        const auto incoming = unit(path[i].p - path[i - 1].p);
        const auto outgoing = i + 1 < path.size() ? unit(path[i + 1].p - path[i].p) : incoming;
        const float bend = i + 1 < path.size() ? std::acos(std::clamp(dot(incoming, outgoing), -1.f, 1.f)) : 0.f;
        const float surface_turn =
            i + 1 < path.size() ? std::acos(std::clamp(dot(unit(path[i - 1].n), unit(path[i].n)), -1.f, 1.f)) : 0.f;
        const float density = 1.f + 4.5f * bend / 3.1415926536f + 1.25f * surface_turn / 3.1415926536f;
        weighted[i] = weighted[i - 1] + (arc[i] - arc[i - 1]) * density;
    }
    return resample(path, weighted, count);
}
void fair(Path &path, float amount) {
    auto prev = path.front().p;
    for (std::size_t i = 1; i + 1 < path.size(); ++i) {
        const auto mid = (prev + path[i + 1].p) * .5f;
        prev = path[i].p;
        path[i].p = blend(prev, mid, amount);
    }
}
// AUTO supplies a geometric candidate even on swept caps. Measure the
// signed departure on *each* shoulder, after the gather: a common lateral
// drift or the turn of the part itself is not evidence of a split.
bool diverging_banks(const CardV2Context &ctx, const GroomDraft &draft) {
    const auto &src = ctx.analysis.source;
    const auto &part = src.parting;
    if (!part.split())
        return false;
    if (ctx.solve.parting_mode != MTG_PART_AUTO && !ctx.analysis.flow.has_updo_bun)
        return true;
    const float r = src.cranial.skull_radius;
    float travel[2]{}, departure[2]{};
    for (const auto &c : std::span(draft.curves).subspan(draft.guide_curve_count)) {
        if (c.stem_routed || c.braid_bundle >= 0 || c.updo_region == MTG_UPDO_COIL || c.updo_region == MTG_UPDO_PLAIT ||
            ctx.analysis.flow.relief_lobe(c.source_component))
            continue;
        const auto path = std::span(draft.points).subspan(c.points.first, c.points.count);
        for (auto j = std::max(c.scalp_gather_end, c.authored_shell_entry); j + 1 < path.size(); ++j) {
            const auto &a = path[j].sample;
            if (a.support.face < 0 || a.position.x < part.knots.front().x || a.position.x > part.knots.back().x)
                continue;
            const auto k = part.at(a.position.x);
            const float d = a.position.y - k.y;
            if (std::abs(d) > .28f * r || std::abs(a.position.z - k.z) > .30f * r)
                continue;
            const auto p = path[j + 1].sample.position;
            const float step = length(p - a.position);
            travel[d > 0] += step;
            departure[d > 0] += std::clamp((part.distance(p) - d) * std::copysign(1.f, d), -step, step);
        }
    }
    if (std::min(travel[0], travel[1]) < r)
        return !ctx.analysis.flow.has_updo_bun; // No reliable counter-evidence on a sparse scan.
    return departure[0] > .22f * travel[0] && departure[1] > .22f * travel[1];
}

// The part is a finite measured polyline, not the sagittal plane. Allow
// for the thickness of the lining below it, but not a detached bun above it.
struct CrownBanks {
    const SourceAnalysis &src;
    const bool split;
    const bool inferred;
    // Both inferred lips, the clearance test and the optical probes use
    // the same continuous seam. An authored centre or side part is immutable.
    PartingProfile natural_part() const {
        auto p = src.parting;
        if (!split || !inferred || p.knots.size() < 2)
            return p;
        const float lo = p.knots.front().x, hi = p.knots.back().x;
        if (hi - lo < .2f * src.cranial.skull_radius)
            return p;
        const auto steps = std::max<std::size_t>(32, p.knots.size() - 1);
        p.knots.resize(steps + 1);
        for (std::size_t i = 0; i <= steps; ++i) {
            const float s = float(i) / steps;
            auto k = src.parting.at(std::lerp(lo, hi, s));
            const float wave = .013f * std::sin(6.8f * s + .48f) + .004f * std::sin(15.2f * s + .73f);
            k.y += src.cranial.skull_radius * wave * smooth(8.f * std::min(s, 1.f - s));
            p.knots[i] = k;
        }
        return p;
    }
    const PartingProfile part = natural_part();
    const float r = src.cranial.skull_radius;
    // A flow-inferred part needs a hairline of clearance. Reserve the
    // wider authored valley only when a part was explicitly requested.
    const float gap = inferred ? std::clamp(src.frame.scene_mm(.10f), .0008f * r, .0016f * r)
                               : std::clamp(src.frame.scene_mm(.28f), .0022f * r, .0048f * r);
    const float below = std::max(.18f * r, src.frame.scene_mm(8));
    const float above = .55f * r;

    bool near(Vec3f p, float pad = 0.f) const {
        if (!split || p.x < part.knots.front().x - pad || p.x > part.knots.back().x + pad)
            return false;
        const auto k = part.at(p.x);
        return std::abs(p.y - k.y) < .46f * r + pad && p.z >= k.z - below - pad && p.z <= k.z + above + pad;
    }

    // Within each knot interval signed distance is affine. Its extrema on
    // a clipped polygon occur at vertices or where edges meet a knot plane.
    // Check the entire edge, including the endpoints of the finite valley.
    float edge_room(Vec3f a, Vec3f b, float side) const {
        if (a.x > b.x)
            std::swap(a, b);
        const float lo = std::max(a.x, part.knots.front().x), hi = std::min(b.x, part.knots.back().x);
        if (lo > hi)
            return INFINITY;
        if (a.x == b.x)
            return std::min(side * part.distance(a), side * part.distance(b));
        const auto room = [&](float x, float y) { return side * (std::lerp(a.y, b.y, (x - a.x) / (b.x - a.x)) - y); };
        float result = std::min(room(lo, part.at(lo).y), room(hi, part.at(hi).y));
        for (const auto &k : part.knots)
            if (k.x > lo && k.x < hi)
                result = std::min(result, room(k.x, k.y));
        return result;
    }

    bool clear_span(const CardV2Row &a, const CardV2Row &b, U32 columns) const {
        if (!split)
            return true;
        const auto mid = (a.position[0] + a.position[columns - 1] + b.position[0] + b.position[columns - 1]) * .25f;
        float lo = INFINITY, hi = -INFINITY, bottom = INFINITY, top = -INFINITY;
        for (const auto *row : {&a, &b})
            for (U32 j = 0; j < columns; ++j) {
                const auto p = row->position[j];
                lo = std::min(lo, p.x);
                hi = std::max(hi, p.x);
                bottom = std::min(bottom, p.z);
                top = std::max(top, p.z);
            }
        if (hi < part.knots.front().x || lo > part.knots.back().x)
            return true;
        float low = part.at(lo).z, high = low;
        const auto include = [&](float z) {
            low = std::min(low, z);
            high = std::max(high, z);
        };
        include(part.at(hi).z);
        for (const auto &k : part.knots)
            if (k.x > lo && k.x < hi)
                include(k.z);
        if (bottom > high + above || top < low - below)
            return true;
        const float side = std::copysign(1.f, part.distance(mid));
        for (U32 j = 0; j < columns; ++j) {
            if (j && (edge_room(a.position[j - 1], a.position[j], side) < gap ||
                      edge_room(b.position[j - 1], b.position[j], side) < gap))
                return false;
            for (U32 k = j ? j - 1 : 0; k < std::min(columns, j + 2); ++k)
                if (edge_room(a.position[j], b.position[k], side) < gap)
                    return false;
        }
        return true;
    }
};

// Orthographic depth envelopes of the measured exterior. A cavity wall is
// not an outer lock just because it has a nearby triangle. Query opposite
// views together, including obliques and the top, in bounded storage.
struct Exposure {
    struct Cell {
        float lo{INFINITY}, hi{-INFINITY};
    };
    struct View {
        Vec3f u, v, n;
        std::vector<Cell> cells;
    };
    static constexpr int size = 192;
    std::vector<View> views;
    Vec3f center;
    float pitch, r;

    int pixel(const View &view, Vec3f d) const {
        const int x = int(dot(view.u, d) / pitch + size / 2);
        const int y = int(dot(view.v, d) / pitch + size / 2);
        return x >= 0 && x < size && y >= 0 && y < size ? y * size + x : -1;
    }
    explicit Exposure(const SourceAnalysis &src) {
        const auto &box = src.exterior_bvh.root_bounds;
        center = (box.min + box.max) * .5f;
        r = src.cranial.skull_radius;
        pitch = std::max(.022f * r, length(box.max - box.min) / (size - 4));
        for (Vec3f axis : {Vec3f{1, 0, 0}, Vec3f{0, 1, 0}, Vec3f{0, 0, 1}, Vec3f{1, 1, 0}, Vec3f{1, -1, 0},
                           Vec3f{1, 1, 1}, Vec3f{1, -1, 1}, Vec3f{-1, 1, 1}, Vec3f{-1, -1, 1}}) {
            const auto n = unit(axis), u = perpendicular(n, {0, 0, 1});
            auto &view = views.emplace_back(View{u, cross(n, u), n, std::vector<Cell>(size * size)});
            for (const auto &q : src.exterior_cloud.samples) {
                const auto d = q.position - center;
                const int index = pixel(view, d);
                if (index < 0)
                    continue;
                auto &cell = view.cells[index];
                const float depth = dot(n, d);
                cell.lo = std::min(cell.lo, depth);
                cell.hi = std::max(cell.hi, depth);
            }
        }
    }
    float measure(Vec3f p) const {
        const auto d = p - center;
        float result = 0.f;
        for (const auto &view : views) {
            const int index = pixel(view, d);
            if (index < 0)
                continue;
            const auto &cell = view.cells[index];
            if (cell.lo > cell.hi)
                continue;
            const float depth = dot(view.n, d);
            const float front = smooth(1.f - (cell.hi - depth) / (.14f * r));
            const float back = smooth(1.f - (depth - cell.lo) / (.14f * r));
            result += front + back;
        }
        return std::min(1.f, result / 4.f);
    }
};

// Source colors on guide controls may come from either side of a folded
// sheet. Keep a spatial palette of visible, outward-facing hair only.
struct ExteriorDye {
    const CardV2Context &ctx;
    const SourceAnalysis &src = ctx.analysis.source;
    const float r = src.cranial.skull_radius;
    struct Swatch {
        Vec3f p;
        LinearRgb rgb;
    };
    using Key = std::array<int, 3>;
    std::map<Key, std::vector<Swatch>> palette;
    LinearRgb typical;
    // Visibility from the outside of the hair mass, independent of the
    // winding of a scanned inner lining. Cache by original triangle ID.
    mutable std::vector<signed char> exterior = std::vector<signed char>(src.faces.size(), -1);
    bool hair(FaceId face) const {
        if (face < 0 || src.faces[face].classification != FaceClass::exterior)
            return false;
        auto &visible = exterior[face];
        if (visible < 0) {
            const auto t = src.mesh.triangles[face];
            const auto &v = src.mesh.vertices;
            const auto p = (v[t[0]] + v[t[1]] + v[t[2]]) * (1.f / 3.f);
            const auto d = (p - src.cranial.head_center) * (1.f / r);
            visible = 1;
            if (d.z < .48f && d.z > -2.5f && d.x < .30f && std::abs(d.y) < 1.06f) {
                const auto n = outward(p);
                const auto hit = ray_cast(src.mesh, src.exterior_bvh, p + n * (2.f * r), n * -1.f, 1.92f * r);
                visible = !hit || (src.faces[hit->ref.face].component == src.faces[face].component &&
                                   hit->distance > 1.80f * r && dot(src.faces[face].normal, n) > .15f);
            }
        }
        return visible != 0;
    }
    static float light(const LinearRgb &v) { return .2126f * v[0] + .7152f * v[1] + .0722f * v[2]; }
    Vec3f outward(Vec3f p) const {
        const auto d = p - src.cranial.head_center;
        return unit({d.x, d.y, std::max(0.f, d.z)});
    }
    Key key(Vec3f p) const {
        const auto q = (p - src.cranial.head_center) * (4.f / r);
        return {int(std::floor(q.x)), int(std::floor(q.y)), int(std::floor(q.z))};
    }
    bool valid(FaceId f, Vec3f n) const { return hair(f) && dot(src.faces[f].normal, n) > .12f; }
    ExteriorDye(const CardV2Context &context, const Exposure &exposure)
        : ctx(context), typical(ctx.solve.fallback_color) {
        std::vector<LinearRgb> samples;
        const auto &cloud = src.exterior_cloud.samples;
        const auto stride = std::max<std::size_t>(1, (cloud.size() + 23999) / 24000);
        for (std::size_t i = 0; i < cloud.size(); i += stride) {
            const auto &q = cloud[i];
            if (!valid(q.ref.face, outward(q.position)) || exposure.measure(q.position) < .05f)
                continue;
            const auto tint = sample_base_color(ctx.mesh, q.ref, ctx.solve.fallback_color);
            if (tint == ctx.solve.fallback_color)
                continue;
            palette[key(q.position)].push_back({q.position, tint});
            samples.push_back(tint);
        }
        if (!samples.empty()) {
            const auto mid = samples.begin() + samples.size() / 2;
            std::nth_element(samples.begin(), mid, samples.end(), [](auto a, auto b) { return light(a) < light(b); });
            typical = *mid;
        }
    }
    LinearRgb sample(Vec3f p, SurfaceRef ref = {}) const {
        const auto n = outward(p);
        if (!valid(ref.face, n)) {
            const auto hit = nearest_exterior(src, p, .32f * r, {n, .12f, invalid_id});
            ref = hit ? hit->ref : SurfaceRef{};
        }
        const auto color = valid(ref.face, n) ? sample_base_color(ctx.mesh, ref, typical) : typical;
        const bool found = valid(ref.face, n) && color != ctx.solve.fallback_color;
        // Retain genuinely dark hairstyles. Only replace isolated, very
        // dark texels when nearby exterior swatches support a lighter dye.
        if (found && light(color) >= std::max(.018f, .16f * light(typical)))
            return color;
        std::vector<LinearRgb> local;
        const auto [x, y, z] = key(p);
        for (int a = x - 1; a <= x + 1; ++a)
            for (int b = y - 1; b <= y + 1; ++b)
                for (int c = z - 1; c <= z + 1; ++c) {
                    const auto it = palette.find({a, b, c});
                    if (it == palette.end())
                        continue;
                    for (const auto &q : it->second)
                        if (length(q.p - p) <= .25f * r)
                            local.push_back(q.rgb);
                }
        if (local.empty())
            return found ? color : typical;
        const auto mid = local.begin() + local.size() / 2;
        std::nth_element(local.begin(), mid, local.end(), [](auto a, auto b) { return light(a) < light(b); });
        // When the outside is bright and the sample is on the return
        // of a lock, use the local outside median. Preserve dark palettes.
        return !found || light(color) < .42f * light(*mid) ? *mid : color;
    }
};

struct GuidePopulation {
    const CardV2Context &ctx;
    const GroomDraft &draft;
    const PointStorage &points;
    const Exposure &exposure;
    ExteriorDye dye{ctx, exposure};
    const SourceAnalysis &src = ctx.analysis.source;
    const FlowAndFeatures &flow = ctx.analysis.flow;
    const float radius = src.cranial.skull_radius;

    const CrownBanks banks{src, diverging_banks(ctx, draft) || (flow.has_updo_bun && src.parting.split()),
                           ctx.solve.parting_mode == MTG_PART_AUTO};

    // Guides and render followers share the same anatomical ownership.
    FeatureKind draft_kind(const DraftCurve &c) const {
        auto kind = c.feature >= 0 ? flow.features[c.feature].kind : FeatureKind::sheet;
        if (c.braid_bundle >= 0 || c.updo_region == MTG_UPDO_PLAIT || flow.relief_lobe(c.source_component))
            kind = FeatureKind::braid_lobe;
        else if (c.updo_region == MTG_UPDO_COIL)
            kind = FeatureKind::updo_coil;
        else if (c.stem_routed)
            kind = FeatureKind::ahoge;
        else if (c.foreground_tier == MTG_TIER_FRINGE)
            kind = FeatureKind::bang;
        else if (c.foreground_tier == MTG_TIER_CHEEK)
            kind = FeatureKind::cheek_petal;
        return kind;
    }
    std::span<const DraftPoint> controls(const DraftCurve &c) const {
        return std::span(draft.points).subspan(c.points.first, c.points.count);
    }
    GuidePopulation(const CardV2Context &context, const GroomDraft &d, const PointStorage &p, const Exposure &e)
        : ctx(context), draft(d), points(p), exposure(e) {}
    Path read(const DraftCurve &curve, U32 first, U32 end) const {
        Path path;
        path.reserve(end - first);
        for (U32 j = first; j < end; ++j) {
            const auto idx = curve.points.first + j;
            const auto &sample = draft.points[idx].sample;
            const float *n = points.surf_normal_xyz.data() + 3 * idx;
            const auto face = sample.support.face;
            // Unsupported controls supply geometry only. Sample their fitted
            // optical rows after admission, never the hidden routing points.
            const auto color = dye.valid(face, dye.outward(sample.position))
                                   ? sample_base_color(ctx.mesh, sample.support, dye.typical)
                                   : dye.typical;
            const int section =
                face >= 0 && !flow.braids.section_by_face.empty() ? flow.braids.section_by_face[face] : invalid_id;
            const auto *side = points.ribbon_spread_xyz.data() + 3 * idx;
            const auto *loft = points.ribbon_normal_xyz.data() + 3 * idx;
            const auto surface = src.frame.canonical_direction({n[0], n[1], n[2]});
            const auto normal = src.frame.canonical_direction({-loft[0], -loft[1], -loft[2]});
            const float spread = length({side[0], side[1], side[2]}) / float(src.frame.world_units_per_canonical_unit);
            path.push_back({sample.position, unit(surface + unit(normal) * .4f), color, spread, section});
        }
        return path;
    }

    Path evaluate(const DraftCurve &curve) const {
        auto cv = controls(curve);
        auto knots = read(curve, 0, curve.points.count);
        if (cv.size() < 4)
            return knots;
        Path result;
        for (U32 i = 0; i + 3 < cv.size(); ++i) {
            const auto [a, b, c, d] = guide_bezier_span(cv, i);
            for (int k = i ? 1 : 0; k <= 4; ++k) {
                float u = k * .25f, v = 1.f - u;
                const auto p = (a * v + b * (3 * u)) * (v * v) + (c * (3 * v) + d * u) * (u * u);
                float t = (i + u) * (cv.size() - 1) / (cv.size() - 3);
                U32 j = std::min(U32(t), U32(cv.size() - 2));
                auto knot = between(knots[j], knots[j + 1], t - j);
                knot.p = p;
                result.push_back(knot);
            }
        }

        return result;
    }
};

constexpr float circle = 2.f * std::numbers::pi_v<float>;
float quantile(std::vector<float> &v, float t, float fallback) {
    if (v.empty())
        return fallback;
    auto it = v.begin() + std::size_t(t * (v.size() - 1));
    std::nth_element(v.begin(), it, v.end());
    return *it;
}

// Both the strand center and the two edges must clear the scalp. A safe
// centerline alone says nothing about a wide or highly curved ribbon.
Vec3f outside(const SourceAnalysis &src, Vec3f p, float margin) {
    const auto &h = src.cranial;
    const auto r = h.head_radii;
    const auto d = p - h.head_center;
    const float rho = length({d.x / r.x, d.y / r.y, d.z / r.z});
    const float target = 1.f + margin / std::min({r.x, r.y, r.z});
    if (rho < target && rho > 1e-4f)
        p = h.head_center + d * (target / rho);
    if (const auto pin = pin_to_scalp(src.scalp, p, .26f * h.skull_radius)) {
        const auto q = scalp_pin_position(src.scalp, *pin);
        const auto n = scalp_normal(src.scalp, *pin);
        const auto diff = p - q;
        const float side = dot(diff, n);
        // A rim does not extend its supporting plane over the face opening.
        if (side < margin && length(diff - n * side) < .09f * h.skull_radius)
            p = p + n * (margin - side);
    }
    if (src.explicit_head)
        p = p + head_clearance_offset(src, p, margin);
    return p;
}

// Certify the area, not just vertices or a fixed set of sample points. A
// bounding ball disjoint from both barriers proves the whole triangle clear.
bool clear_triangle(const SourceAnalysis &src, Vec3f a, Vec3f b, Vec3f c, float margin, int depth = 10) {
    const auto center = (a + b + c) * (1.f / 3.f);
    const float size = std::max({length(a - center), length(b - center), length(c - center)});
    const float gap = solid_gap(src, center);
    if (gap > margin + size && !near_scalp(src.scalp, center, size))
        return true;
    if (!depth || gap <= margin)
        return false;
    const float ab = length(a - b), bc = length(b - c), ca = length(c - a);
    if (bc > ab && bc >= ca)
        std::swap(a, c);
    else if (ca > ab)
        std::swap(b, c);
    const auto m = (a + b) * .5f;
    return clear_triangle(src, a, m, c, margin, depth - 1) && clear_triangle(src, m, b, c, margin, depth - 1);
}

struct Section {
    Vec3f t, n, b;
};
Section orient(Vec3f tangent, Vec3f normal) {
    const auto t = unit(tangent);
    const auto b = unit(cross(t, perpendicular(t, normal)));
    return {t, unit(cross(b, t)), b};
}
std::vector<Section> frames(const Path &path) {
    std::vector<Section> result;
    result.reserve(path.size());
    if (path.size() < 2)
        return result;
    auto tangent_at = [&](std::size_t i) {
        if (!i)
            return unit(path[1].p - path[0].p);
        if (i + 1 == path.size())
            return unit(path[i].p - path[i - 1].p);
        return unit(path[i + 1].p - path[i - 1].p);
    };
    const auto t0 = tangent_at(0);
    auto n0 = perpendicular(t0, path.front().n);
    result.push_back(orient(t0, n0));
    // Bishop transport is the primary frame. The measured outward normal is
    // only a low-gain surface correction; it must never reset roll at every
    // knot, which is what creates the alternating braid/card twists.
    for (std::size_t i = 1; i < path.size(); ++i) {
        const auto t = tangent_at(i);
        const auto &prev = result.back();
        const auto carried = transport_section(prev.n, prev.t, t);
        auto surface = perpendicular(t, path[i].n);
        if (dot(surface, carried) < 0.f)
            surface = surface * -1.f;
        const float blend_amount = path[i].braid != invalid_id ? .14f : .20f;
        result.push_back(orient(t, blend(carried, surface, blend_amount)));
    }
    return result;
}

void write(float (&dst)[3], Vec3f value) {
    dst[0] = value.x;
    dst[1] = value.y;
    dst[2] = value.z;
}
// Keep the pin and the long bends of a hidden gather on the physical rod.
// The optical strip and its first binding start only at the final station.
Path motion_route(const SourceAnalysis &src, const Strand &strand, Vec3f exit) {
    const auto pin = scalp_pin_position(src.scalp, strand.pin);
    const float pitch = .36f * src.cranial.skull_radius;
    Path route{{pin, {}, {}}};
    for (const auto &q : strand.route) {
        const auto p = q.sample.position;
        if (length(p - route.back().p) > pitch && length(p - exit) > .5f * pitch)
            route.push_back({p, q.sample.outward, {}});
    }
    for (auto p : strand.continuation)
        if (length(p - route.back().p) > .5f * pitch && length(p - exit) > .25f * pitch)
            route.push_back({p, unit(p - src.cranial.head_center), {}});
    return route; // Hidden stations only. The final visible root comes from the settled mesh.
}

// Owned by the Realistic emitter only. Keep the fitted rows in canonical
// coordinates until the final publication of the mesh and motion rig.
struct RibbonVertex {
    Vec3f position, outward;
};
// Sine of latitude on the fitted head, independent of loft, world axes and
// skull aspect ratio. Launch is measured at the first visible row.
Vec3f head_coordinates(const CranialFit &head, Vec3f p) {
    const auto d = p - head.head_center, r = head.head_radii;
    return {d.x / r.x, d.y / r.y, d.z / r.z};
}
float latitude(const CranialFit &head, Vec3f p) {
    return unit(head_coordinates(head, p)).z;
}
struct RibbonBinding {
    ScalpPin pin;
    ComponentId component, attachment;
    U32 columns;
    Path hidden;
    std::vector<int> sections;
    bool collar{}; // The first visible row is the outgoing throat.
};

using RowNormals = std::array<Vec3f, 4>;

// A complete candidate. The optical quadrature and the writer consume these
// exact rows, including the same tessellation, tile and longitudinal UVs.
struct PlannedRibbon {
    Strand strand{};
    U32 role{}, columns{}, tile{};
    enum class Course { free, bank, temple, temple_outer, front_return, blade, arch, trench };
    Course course{Course::free};
    bool fitted_lock() const { return course == Course::blade || course == Course::arch; }
    U32 shoulder{}; // Last manifold row before a traced continuation.
    bool buried{}, recessed{}, inner_body{}, paired{}, wind_tip{}, petal{};
    int support_tier{}; // 0 exterior, 1 staggered return, 2 deep wave.
    bool behind_arch{};
    std::vector<CardV2Row> rows;
    std::vector<RowNormals> normals;
    std::vector<float> arc;
    U32 cost() const { return 2u * (columns - 1u) * U32(rows.size() - 1); }
};

// ABI enum values are not in physical depth order.
U32 layer_rank(U32 role) {
    switch (role) {
    case AH_CARD_LAYER_LINING:
        return 0;
    case AH_CARD_LAYER_BASE:
        return 1;
    case AH_CARD_LAYER_BODY:
        return 2;
    default:
        return 3; // BREAKUP
    }
}

struct OpticalAtlas {
    static constexpr int height = 64;
    int width;
    std::vector<float> alpha;
    explicit OpticalAtlas(const CardV2Context &ctx) : width(32) {
        for (const auto &tile : ctx.tiles) {
            const auto pixels = int(std::lround((tile.u1 - tile.u0) * ctx.options.atlas_width)) + 1;
            width = std::min(width, pixels);
        }
        alpha = realistic_opacity_profiles(ctx.options, width, height);
    }
    float sample(U32 tile, float u, float v) const {
        const float x = std::clamp(u, 0.f, 1.f) * (width - 1);
        const float y = std::clamp(v, 0.f, 1.f) * (height - 1);
        const int i = std::min(int(x), width - 2), j = std::min(int(y), height - 2);
        const auto *p = alpha.data() + (tile * height + j) * width + i;
        return std::lerp(std::lerp(p[0], p[1], x - i), std::lerp(p[width], p[width + 1], x - i), y - j);
    }
};

std::uint64_t ribbon_occupancy_key(int x, int y, int z) {
    const auto ux = static_cast<std::uint64_t>(static_cast<std::int64_t>(x) + (1LL << 20));
    const auto uy = static_cast<std::uint64_t>(static_cast<std::int64_t>(y) + (1LL << 20));
    const auto uz = static_cast<std::uint64_t>(static_cast<std::int64_t>(z) + (1LL << 20));
    return (ux << 42) ^ (uy << 21) ^ uz;
}
bool cards_triangles_cross(Vec3f, Vec3f, Vec3f, Vec3f, Vec3f, Vec3f, float);

// Admission is transactional. The same two triangles per cell that the ABI
// publishes own both the spatial index and the crossing budget. Never push
// an accepted wing through its neighbour to accommodate a later feature.
struct RibbonClearance {
    const CranialFit &head;
    float R = head.skull_radius;
    float cell = .18f * std::max({head.head_radii.x, head.head_radii.y, head.head_radii.z});
    struct Face {
        Vec3f a, b, c, lo, hi;
        U32 stamp{};
        U32 owner{};
        bool mantle{};
        bool touched{};
        Face(Vec3f x, Vec3f y, Vec3f z)
            : a(x), b(y), c(z), lo{std::min({x.x, y.x, z.x}), std::min({x.y, y.y, z.y}), std::min({x.z, y.z, z.z})},
              hi{std::max({x.x, y.x, z.x}), std::max({x.y, y.y, z.y}), std::max({x.z, y.z, z.z})} {}
    };
    struct Signature {
        std::array<Vec3f, 9> sample;
        Vec3f tangent;
        float width;
        U32 role;
    };
    using Cell = std::pair<U32, std::uint64_t>;
    std::vector<Face> faces{}, pending{};
    std::vector<Signature> tracks{};
    std::vector<bool> repeated{};
    std::vector<U32> repeats{};
    U32 duplicate_count{};
    std::map<Cell, U32> stack{};
    std::unordered_map<std::uint64_t, std::vector<U32>> grid{}, roof{}, sides{};
    std::vector<U32> contacts{};
    // Keep the actual SAT witnesses, including contacts with an already
    // touched face. Such a face is still a physical barrier for the next lock.
    std::vector<std::pair<U32, U32>> witnesses{};

    std::set<Cell> occupied{};
    Signature candidate{};
    U32 serial{}, touched{}, new_hits{};
    bool crown{}, lateral{};

    // Count both incident faces once even when a card intersects several
    // neighbours. Refits can compare the incremental cost without publishing.
    U32 added() const { return new_hits + U32(contacts.size()); }
    float crossing_limit = .096f;

    static Signature signature(std::span<const CardV2Row> rows, U32 columns, U32 role) {
        Signature s{};
        s.role = role;
        Path path;
        std::vector<float> widths;
        for (const auto &r : rows) {
            Vec3f p{};
            for (U32 i = 0; i < columns; ++i)
                p = p + r.position[i] * (1.f / columns);
            path.push_back({p, {}, {}});
            widths.push_back(length(r.position[columns - 1] - r.position[0]));
        }
        std::ranges::sort(widths);
        s.width = .5f * (widths[(widths.size() - 1) / 2] + widths[widths.size() / 2]);
        s.tangent = unit(path.back().p - path.front().p);
        const auto arc = resample(path, stations(path), 9);
        for (U32 i = 0; i < 9; ++i)
            s.sample[i] = arc[i].p;
        return s;
    }
    std::set<Cell> cells(const Signature &s) const {
        std::set<Cell> keys;
        for (auto p : s.sample) {
            const auto q = (p - head.head_center) * (1.f / cell);
            keys.emplace(s.role,
                         ribbon_occupancy_key(int(std::floor(q.x)), int(std::floor(q.y)), int(std::floor(q.z))));
        }
        return keys;
    }
    bool duplicate(const Signature &s) {
        repeats.clear();
        bool match = false;
        for (U32 index = 0; index < tracks.size(); ++index) {
            const auto &old = tracks[index];
            if (old.role != s.role || std::abs(dot(old.tangent, s.tangent)) <= .85f)
                continue;
            const float limit = .505f * std::max(old.width, s.width);
            std::array<bool, 9> matched{};
            U32 n = 0;
            for (auto p : s.sample) {
                bool found = false;
                for (U32 j = 0; j < 9; ++j) {
                    const auto d = p - old.sample[j];
                    if (dot(d, d) <= limit * limit)
                        matched[j] = found = true;
                }
                n += found;
            }
            if (n >= 6 || std::ranges::count(matched, true) >= 6) {
                match = true;
                if (!repeated[index])
                    repeats.push_back(index);
            }
        }
        if (match)
            repeats.push_back(U32(tracks.size()));
        return match && (duplicate_count + repeats.size() > .14f * (tracks.size() + 1));
    }
    template <class Fn> void bins(const Face &f, Fn fn) const {
        const auto lo = (f.lo - head.head_center) * (1.f / cell);
        const auto hi = (f.hi - head.head_center) * (1.f / cell);
        for (int z = int(std::floor(lo.z)); z <= int(std::floor(hi.z)); ++z)
            for (int y = int(std::floor(lo.y)); y <= int(std::floor(hi.y)); ++y)
                for (int x = int(std::floor(lo.x)); x <= int(std::floor(hi.x)); ++x)
                    fn(ribbon_occupancy_key(x, y, z));
    }

    // Compare disjoint sheets too. In perspective (x/z,y/z), inverse depth
    // is affine on each projected triangle. Its extrema on their intersection
    // occur at an included vertex or a projected edge/edge crossing.
    template <class Fn> void roof_bins(const Face &f, Fn fn) const {
        if (f.hi.z < head.head_center.z + .40f * head.head_radii.z)
            return;
        // An outgoing curl can share a projected angle with the crown while
        // lying wholly beyond its envelope. Exclude only if a separating
        // plane puts the entire triangle outside the ellipsoid.
        const auto a = head_coordinates(head, f.a), b = head_coordinates(head, f.b);
        const auto c = head_coordinates(head, f.c), axis = unit(a + b + c);
        if (std::min({dot(a, axis), dot(b, axis), dot(c, axis)}) > 1.57f)
            return;
        int x0 = 32, x1 = -32, y0 = 32, y1 = -32;
        for (auto p : {f.a, f.b, f.c}) {
            const auto d = head_coordinates(head, p);
            const float scale = 16.f / std::max(d.z, .01f);
            const int x = int(std::floor(d.x * scale)), y = int(std::floor(d.y * scale));
            x0 = std::min(x0, x);
            x1 = std::max(x1, x);
            y0 = std::min(y0, y);
            y1 = std::max(y1, y);
        }
        for (int y = std::max(-30, y0); y <= std::min(30, y1); ++y)
            for (int x = std::max(-30, x0); x <= std::min(30, x1); ++x)
                fn(ribbon_occupancy_key(x, y, 0));
    }
    bool inversion(const Face &outer, const Face &side) const {
        const auto project = [&](const Face &f) {
            std::array<Vec3f, 3> p{f.a, f.b, f.c};
            for (auto &v : p) {
                v = head_coordinates(head, v);
                v = Vec3f{v.x, v.y, 1.f} * (1.f / std::max(.01f, v.z));
            }
            return p;
        };
        const auto a = project(outer), b = project(side);
        const auto wedge = [](Vec3f u, Vec3f v) { return u.x * v.y - u.y * v.x; };
        // Test the entire overlap of the binned faces. Clipping the depth
        // comparison at individual vertices can miss an inversion whose
        // extrema fall just outside the sampled shoulder annulus.
        const auto behind = [](float crown_z, float side_z) { return crown_z + .0025f > side_z; };
        const auto inside = [&](Vec3f p, const auto &v, bool is_side) {
            const auto e = v[1] - v[0], f = v[2] - v[0];
            const float det = wedge(e, f);
            if (std::abs(det) < 1e-10f)
                return false;
            const float s = wedge(p - v[0], f) / det, t = wedge(e, p - v[0]) / det;
            if (s < 0.f || t < 0.f || s + t > 1.f)
                return false;
            const float z = v[0].z + s * e.z + t * f.z;
            return is_side ? behind(z, p.z) : behind(p.z, z);
        };
        for (int i = 0; i < 3; ++i) {
            if (inside(a[i], b, false) || inside(b[i], a, true))
                return true;
            const auto e = a[(i + 1) % 3] - a[i];
            for (int j = 0; j < 3; ++j) {
                const auto f = b[(j + 1) % 3] - b[j], d = b[j] - a[i];
                const float det = wedge(e, f);
                if (std::abs(det) < 1e-10f)
                    continue;
                const float u = wedge(d, f) / det, v = wedge(d, e) / det;
                if (u >= 0.f && u <= 1.f && v >= 0.f && v <= 1.f && behind(a[i].z + e.z * u, b[j].z + f.z * v))
                    return true;
            }
        }
        return false;
    }

    bool admit(std::span<const CardV2Row> rows, U32 columns, U32 role, FeatureKind kind, bool buried, bool outgoing,
               U32 refit = ~0u) {
        pending.clear();
        witnesses.clear();

        candidate = signature(rows, columns, role);
        if (refit == ~0u) {
            occupied = cells(candidate);
            for (const auto &key : occupied)
                if (auto it = stack.find(key); it != stack.end() && it->second >= 7)
                    return false;
            if (duplicate(candidate))
                return false;
        } else {
            // A successful refit can enter a different cell later in the
            // course, even when the endpoints are unchanged.
            const auto old = cells(tracks[refit]);
            for (const auto &key : cells(candidate))
                if (auto it = stack.find(key); it != stack.end() && it->second >= 8 && !old.contains(key))
                    return false;
        }
        const bool sheet = !outgoing && !sculpted(kind) && kind != FeatureKind::ahoge;
        const float lat = latitude(head, candidate.sample.front());
        crown = sheet && role == AH_CARD_LAYER_BODY && (lat >= .84f || (buried && kind == FeatureKind::sheet));
        lateral = sheet && !crown && layer_rank(role) >= 2 && lat <= .725f;
        const auto &opposite = crown ? sides : roof;
        contacts.clear();
        new_hits = 0;
        for (U32 i = 1; i < rows.size(); ++i)
            for (U32 j = 1; j < columns; ++j) {
                const auto &p = rows[i - 1].position, &q = rows[i].position;
                pending.emplace_back(p[j - 1], p[j], q[j]);
                pending.emplace_back(p[j - 1], q[j], q[j - 1]);
            }
        for (auto &tri : pending) {
            ++serial;
            bool inverted = false;
            // A late high-launch lock must also clear every existing side.
            // Contact SAT alone cannot detect a completely buried crown.
            if (lateral || crown)
                roof_bins(tri, [&](auto key) {
                    const auto it = opposite.find(key);
                    if (inverted || it == opposite.end())
                        return;
                    for (auto id : it->second) {
                        auto &f = faces[id];
                        if (f.owner == refit || f.stamp == serial)
                            continue;
                        f.stamp = serial;
                        if (crown ? inversion(tri, f) : inversion(f, tri)) {
                            inverted = true;
                            break;
                        }
                    }
                });
            if (inverted)
                return false;
            ++serial;
            bins(tri, [&](auto key) {
                const auto it = grid.find(key);
                if (it == grid.end())
                    return;
                for (auto id : it->second) {
                    auto &f = faces[id];
                    if (f.owner == refit || f.stamp == serial)
                        continue;
                    f.stamp = serial;
                    if (tri.lo.x > f.hi.x || tri.hi.x < f.lo.x || tri.lo.y > f.hi.y || tri.hi.y < f.lo.y ||
                        tri.lo.z > f.hi.z || tri.hi.z < f.lo.z)
                        continue;
                    if (cards_triangles_cross(tri.a, tri.b, tri.c, f.a, f.b, f.c, 1e-7f * R)) {
                        witnesses.emplace_back(U32(&tri - pending.data()), id);

                        tri.touched = true;
                        if (refit != ~0u || !f.touched)
                            contacts.push_back(id);
                    }
                }
            });
            new_hits += tri.touched;
        }
        std::ranges::sort(contacts);
        contacts.erase(std::unique(contacts.begin(), contacts.end()), contacts.end());
        const auto total = faces.size() + pending.size();
        return refit != ~0u || touched + added() <= crossing_limit * total ||
               (touched > crossing_limit * faces.size() && added() < .06f * pending.size());
    }
    void commit() {
        for (auto id : contacts)
            faces[id].touched = true;
        touched += U32(contacts.size()) + new_hits;
        for (const auto &f : pending) {
            const auto id = U32(faces.size());
            faces.push_back(f);
            faces.back().owner = U32(tracks.size());
            faces.back().mantle = crown;
            bins(f, [&](auto key) { grid[key].push_back(id); });
            if (crown || lateral) {
                auto &index = crown ? roof : sides;
                roof_bins(f, [&](auto key) { index[key].push_back(id); });
            }
        }
        tracks.push_back(candidate);
        repeated.push_back(false);
        for (auto id : repeats)
            repeated[id] = true;
        duplicate_count += U32(repeats.size());
        for (const auto &key : occupied)
            ++stack[key];
    }
};

// A source ray ending on the far wall of a cavity is empty in front of it.
// Cache the first exterior crossing in head-local orthographic views. A
// background pixel is evidence of free space, never an instruction to seal it.
struct SourceOccupancy {
    const SourceAnalysis &src;
    const Vec3f origin = src.cranial.head_center;
    const float R = src.cranial.skull_radius;
    struct View {
        Vec3f look, right, up;
        mutable std::unordered_map<std::uint64_t, float> depth;
        mutable std::unordered_map<std::uint64_t, bool> aperture;
        mutable std::unordered_map<std::uint64_t, float> wall;
    };
    std::vector<View> views;
    View crown{};
    explicit SourceOccupancy(const SourceAnalysis &s) : src(s) {
        for (float yaw : {0.f, -32.f * circle / 360.f, 32.f * circle / 360.f}) {
            const Vec3f right{-std::sin(yaw), std::cos(yaw), 0.f};
            const auto look = unit(Vec3f{right.y, -right.x, .1051f});
            views.push_back({look, right, cross(look, right), {}, {}, {}});
        }
        const float a = 35.f * circle / 360.f, b = 56.f * circle / 360.f;
        crown.right = {-std::sin(a), std::cos(a), 0};
        crown.look = {std::cos(a) * std::cos(b), std::sin(a) * std::cos(b), std::sin(b)};
        crown.up = cross(crown.look, crown.right);
    }
    // Peeling for the groom can classify the underside of a lifted lock
    // as cavity. Its first visible lip is still source geometry. Exclude
    // mannequin and neck barriers, and never use a remote back wall.
    std::optional<SurfaceHit> first_surface(const View &v, Vec3f target) const {
        const auto start = target + v.look * (4.f * R);
        auto hit = ray_cast(src.mesh, src.exterior_bvh, start, v.look * -1.f, 8.f * R);
        if (dot(target - origin, v.up) < .90f * R) {
            const auto lip = ray_cast(src.mesh, src.cavity_barrier_bvh, start, v.look * -1.f, 8.f * R);
            if (lip && src.faces[lip->ref.face].classification == FaceClass::cavity &&
                (!hit || dot(lip->position - hit->position, v.look) > 0.f))
                return lip;
        }
        return hit;
    }
    float first(const View &v, int x, int y) const {
        const auto key = ribbon_occupancy_key(x, y, 0);
        auto [it, fresh] = v.depth.try_emplace(key);
        if (fresh) {
            const auto target = origin + (v.right * float(x) + v.up * float(y)) * (R / 80.f);
            const auto hit = first_surface(v, target);
            it->second = hit ? dot(hit->position - origin, v.look) / R : -INFINITY;
        }
        return it->second;
    }
    // A hole between two filaments is a missing sample, not necessarily
    // the hairline. Trace the open run down to a ribbon-scale mouth.
    bool opening(const View &v, int x, int y) const {
        auto [it, fresh] = v.aperture.try_emplace(ribbon_occupancy_key(x, y, 0));
        if (!fresh)
            return it->second;
        for (int j = y; j >= y - 12; j -= 2) {
            if (first(v, x, j) >= .755f)
                break;
            int span = 1;
            for (int side : {-1, 1})
                for (int k = 1; k <= 24 && first(v, x + k * side, j) < .755f; ++k)
                    ++span;
            if (span >= 24)
                return it->second = true;
        }
        return false;
    }
    // Dilate the observed front by one rim tolerance. Inside the remaining
    // window, compare against the nearest *local* return. A missing return
    // is open air at every depth, including the underside of the jaw.
    float wall_limit(const View &v, int x, int y) const {
        auto [it, fresh] = v.wall.try_emplace(ribbon_occupancy_key(x, y, 0));
        if (!fresh)
            return it->second;
        float near = first(v, x, y);
        for (int i = -2; i <= 2 && near < .50f; ++i)
            for (int j = std::abs(i) - 2; j <= 2 - std::abs(i); ++j)
                near = std::max(near, first(v, x + 2 * i, y + 2 * j));
        if (near >= .50f)
            return it->second = INFINITY;
        return it->second = near + .145f;
    }

    bool blocked(const View &v, int x, int y, float d) const {
        const auto limit = wall_limit(v, x, y);
        if (d <= limit)
            return false;
        if (d > -.94f || !std::isfinite(limit))
            return true;
        // A rear curl can run across a grazing ray on another curl.
        // Validate the physical shell even behind a full cranial radius.
        const auto p = origin + (v.right * float(x) + v.up * float(y) + v.look * (80.f * d)) * (R / 80.f);
        return !has_exterior_within(src, p, .265f * R);
    }

    // The projected mouth is bounded laterally by the cheeks. A ray with
    // only a posterior hit permits the wall, never a foreground bridge.
    bool empty(Vec3f p, bool inner = false) const {
        const auto q = (p - origin) * (1.f / R);
        if (q.z > 1.15f || q.z < -2.3f)
            return false;
        for (const auto &v : views) {
            const float d = dot(q, v.look), x = dot(q, v.right), y = dot(q, v.up);
            if (std::abs(x) > .90f || y > .93f || y < -2.15f)
                continue;
            const int i = int(std::lround(80 * x)), j = int(std::lround(80 * y));
            const float depth = first(v, i, j);
            if (std::abs(x) <= .75f && y >= -1.93f && d > -.6f && d > wall_limit(v, i, j))
                return true;
            if (depth >= .755f || d < depth + .14f)
                continue;
            if (d < .48f && (std::isfinite(depth) || std::abs(x) > .76f))
                continue;
            // Reject only inside the opening. The surrounding samples keep
            // real thin ends and tolerate the finite pitch of the depth map.
            if (inner && &v == &views.front() && d > .75f && y > -.87f && x * x + y * y < .99f) {
                for (int k = j; k >= j - 56; k -= 4)
                    if (opening(v, i, k))
                        return true;
            }
            const int pad = inner ? 1 : 3;
            const float limit = d < .48f ? -3.f : std::min(.755f, d - .14f);
            if (first(v, i - pad, j) >= limit || first(v, i + pad, j) >= limit || first(v, i, j + pad) >= limit ||
                first(v, i, j - pad) >= limit)
                continue;
            if (opening(v, i, j)) {
                // A grazing view can lose an entire thin cheek. Resolve
                // the edge against the precise 3D surface before culling.
                if (!inner && has_exterior_within(src, p, .050f * R))
                    continue;
                return true;
            }
        }
        return false;
    }
    // Rasterize the final triangles in projected space. An oblique
    // triangle can be thinner than the planning grid, even if its edges
    // in world space are long. Test the actual depth at each covered ray.
    bool intrudes(Vec3f a, Vec3f b, Vec3f c) const {
        for (const auto &v : views) {
            auto project = [&](Vec3f p) {
                const auto d = (p - origin) * (1.f / R);
                return Vec3f{40.f * dot(d, v.right), 40.f * dot(d, v.up), dot(d, v.look)};
            };
            const auto p = project(a), q = project(b), r = project(c);
            const auto u = q - p, w = r - p;
            const float det = u.x * w.y - u.y * w.x;
            if (std::abs(det) < 1.e-7f)
                continue;
            const int x0 = std::max(-30, int(std::ceil(std::min({p.x, q.x, r.x}))));
            const int x1 = std::min(30, int(std::floor(std::max({p.x, q.x, r.x}))));
            const int y0 = std::max(-77, int(std::ceil(std::min({p.y, q.y, r.y}))));
            const int y1 = std::min(37, int(std::floor(std::max({p.y, q.y, r.y}))));
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x) {
                    const float s = ((x - p.x) * w.y - (y - p.y) * w.x) / det;
                    const float t = ((y - p.y) * u.x - (x - p.x) * u.y) / det;
                    if (s >= 0.f && t >= 0.f && s + t <= 1.f && blocked(v, 2 * x, 2 * y, p.z + u.z * s + w.z * t))
                        return true;
                }
        }
        return false;
    }
    bool intrudes(const PlannedRibbon &p) const {
        for (U32 j = 1; j < p.rows.size(); ++j) {
            const auto &a = p.rows[j - 1].position, &b = p.rows[j].position;
            for (U32 k = 1; k < p.columns; ++k)
                if (intrudes(a[k - 1], a[k], b[k]) || intrudes(a[k - 1], b[k], b[k - 1]))
                    return true;
        }
        return false;
    }

    // A thin flyaway may support the centreline but neither wing. Measure
    // the projected section, including the two sides of the actual scan.
    float supported_width(Vec3f p, Vec3f across, Vec3f tangent) const {
        const auto q = (p - origin) * (1.f / R);
        float scale = 1.f;
        for (const View *v : {&views[0], &views[1], &views[2], &crown}) {
            const float x = dot(q, v->right), y = dot(q, v->up);
            if (std::abs(x) < 1.10f || std::abs(dot(tangent, v->right)) < 1.18f * std::abs(dot(tangent, v->up)))
                continue;
            const float height = std::abs(dot(across, v->up)) / R;
            if (height < .075f)
                continue;
            const int i = int(std::round(x * 80)), j = int(std::round(y * 80));
            const auto present = [&](int k) { return std::isfinite(first(*v, i, j + k)); };
            int span = 0;
            for (int k = -8; k <= 8; ++k)
                span += present(k);
            if (span < 13)
                scale = std::min(scale, std::clamp((.004f + span / 96.f) / height, .20f, 1.f));
        }
        return scale;
    }

    bool accepts(const PlannedRibbon &p) const {
        if (intrudes(p))
            return false;
        for (U32 i = 1; i < p.rows.size(); ++i)
            if (!clear(p.rows[i - 1], p.rows[i], p.columns, layer_rank(p.role) < 2))
                return false;
        return true;
    }
    // Check filled triangles, including the diagonal and the interior of a
    // broad wing. Vertex-only tests let a chord bridge a concave hairline.
    bool clear(const CardV2Row &a, const CardV2Row &b, U32 columns, bool inner) const {
        float low = INFINITY, high = -INFINITY;
        for (const auto *row : {&a, &b})
            for (U32 k = 0; k < columns; ++k) {
                const auto q = row->position[k] - origin;
                low = std::min(low, q.z);
                high = std::max(high, q.z);
            }
        if (low > 1.15f * R || high < -2.3f * R)
            return true;
        bool relevant = false;
        for (const auto &view : views) {
            const auto center = (a.position[1] + b.position[1]) * .5f;
            const float extent = .5f * length(a.position[1] - b.position[1]) +
                                 std::max(length(a.position[2] - a.position[0]), length(b.position[2] - b.position[0]));
            relevant |= std::abs(dot(center - origin, view.right)) <= .90f * R + extent;
        }
        if (!relevant)
            return true;
        for (U32 k = 1; k < columns; ++k) {
            const auto u = a.position[k - 1], v = a.position[k], w = b.position[k], z = b.position[k - 1];
            const int nx = std::clamp(int(std::ceil(std::max(length(v - u), length(w - z)) / (.018f * R))), 2, 48);
            const int ny = std::clamp(int(std::ceil(std::max(length(z - u), length(w - v)) / (.018f * R))), 2, 64);
            for (int i = 0; i <= ny; ++i)
                for (int j = 0; j <= nx; ++j) {
                    const float x = float(j) / nx, y = float(i) / ny;
                    const auto point = x >= y ? u + (v - u) * x + (w - v) * y : u + (w - z) * x + (z - u) * y;
                    if (empty(point, inner))
                        return false;
                }
        }
        return true;
    }
};
struct BodyCover {
    struct Texel {
        float u, v;
        U32 tile;
    };
    CanonicalMesh mesh;
    std::vector<Texel> uv;
    TriangleBvh bvh;

    // Only a through-going scalp lane can establish the roof. An outgoing
    // tail can be identified later by the motion builder even without a tie.
    // Retain incoming tail scalp lanes only when the throat must be downstream.
    static bool through(const PlannedRibbon &p, const CranialFit &head) {
        return !p.recessed && !p.strand.collar && p.role == AH_CARD_LAYER_BODY &&
               (p.strand.feature == FeatureKind::sheet || p.strand.feature == FeatureKind::bang ||
                p.strand.feature == FeatureKind::cheek_petal) &&
               ((p.buried && p.strand.feature == FeatureKind::sheet) ||
                latitude(head, p.strand.path.front().p) >= .842f);
    }
    void add(const PlannedRibbon &p, const CranialFit &head) {
        if (!through(p, head))
            return;
        const auto relative = [&](Vec3f q) { return (q - head.head_center) * (1.f / head.skull_radius); };
        const auto tip = relative(p.strand.path.back().p);
        if ((tip.z < -1.399f && std::abs(tip.y) > .859f && tip.x < .521f) ||
            (tip.z < -2.699f && std::abs(tip.y) > .399f)) {
            // Conservative bounds on MotionBuild::group_legacy_guides.
            // A tail with no measured neck may fall back to the emergence
            // itself. Such a strip cannot vouch for another launch edge.
            const auto knots = visible_knots(stations(p.strand.path), head.skull_radius);
            const float sign = std::copysign(1.f, tip.y);
            const auto root = relative(p.strand.path.front().p);
            if (sign * root.y >= .799f && root.z <= 1.051f)
                return;
            bool downstream = false;
            for (U32 i = 1; i + 3 < knots.size(); ++i) {
                const auto q = relative(p.strand.path[knots[i]].p);
                downstream |= sign * q.y > .801f && q.z > -.319f && q.z < 1.049f && q.x > -1.279f && q.x < .209f;
            }
            if (!downstream)
                return;
        }
        const auto first = VertexId(mesh.vertices.size());
        for (U32 i = 0; i < p.rows.size(); ++i)
            for (U32 j = 0; j < p.columns; ++j) {
                mesh.vertices.push_back(p.rows[i].position[j]);
                uv.push_back({float(j) / (p.columns - 1), p.arc[i], p.tile});
                if (i && j) {
                    const auto d = VertexId(first + i * p.columns + j), a = VertexId(d - p.columns - 1);
                    mesh.triangles.push_back({a, VertexId(a + 1), d});
                    mesh.triangles.push_back({a, d, VertexId(d - 1)});
                }
            }
    }
    void seal() {
        if (mesh.triangles.empty())
            return;
        std::vector<FaceId> faces(mesh.triangles.size());
        std::iota(faces.begin(), faces.end(), 0);
        bvh = build_sah_bvh(mesh, faces);
    }
    bool hidden(std::span<const CardV2Row> rows, U32 columns, const CranialFit &head, const OpticalAtlas &atlas) const {
        if (bvh.nodes.empty() || rows.empty())
            return false;
        const auto &row = rows.front();
        const auto width = [&](const CardV2Row &q) { return length(q.position[columns - 1] - q.position[0]); };
        if (width(row) > .29f * width(*std::ranges::max_element(rows, {}, width)))
            return false;
        const float r = head.skull_radius;
        const auto covered = [&](Vec3f p, Vec3f ray, bool opacity) {
            // Skip the near plane. Merely touching a neighbour is not cover.
            const auto hit = ray_cast(mesh, bvh, p + ray * (.006f * r), ray, .8f * r);
            if (!hit || hit->distance < .0005f * r || hit->distance > .7995f * r)
                return false;
            if (!opacity)
                return true;
            const auto tri = mesh.triangles[hit->ref.face];
            const auto &a = uv[tri[0]], &b = uv[tri[1]], &c = uv[tri[2]];
            const auto w = hit->ref.barycentric;
            return atlas.sample(a.tile, a.u * w.x + b.u * w.y + c.u * w.z, a.v * w.x + b.v * w.y + c.v * w.z) >= .5f;
        };
        // Parallel projection: one frame for the complete edge, including
        // the two half-wing samples. A per-vertex radial fan misses slits.
        Vec3f root{};
        for (U32 k = 0; k < columns; ++k)
            root = root + (row.position[k] - head.head_center) * (1.f / columns);
        const auto radial = unit(root);
        const auto side = unit(Vec3f{root.x, root.y, 0});
        const auto across = Vec3f{-side.y, side.x, 0};
        if (length(side) < .99f)
            return false;
        std::array<Vec3f, 8> rays{radial, Vec3f{0, 0, 1}};
        U32 n = 2;
        for (float el : {36.f, 62.f})
            for (float az : {-60.f, 0.f, 60.f}) {
                const float yaw = az * (circle / 360.f), tilt = el * (circle / 360.f);
                const auto d = (side * std::cos(yaw) + across * std::sin(yaw)) * std::cos(tilt);
                rays[n++] = d + Vec3f{0, 0, std::sin(tilt)};
            }
        for (U32 i = 0; i < 2 * columns - 1; ++i) {
            const auto p = blend(row.position[i / 2], row.position[(i + 1) / 2], i % 2 ? .5f : 0.f);
            for (U32 j = 0; j < rays.size(); ++j)
                if (!covered(p, rays[j], j == 0))
                    return false;
        }
        return true;
    }
};

struct CrestSurface {
    const SourceAnalysis &src;
    const float R = src.cranial.skull_radius;
    const Vec3f head = src.cranial.head_center;
    static constexpr int n = 161;
    std::vector<float> z;
    std::vector<float> skin = std::vector<float>(n * n);
    float limit{INFINITY};
    float shell{};
    std::array<float, n> valley{}, relief{}, profile{};
    float fall{};
    bool arched{};
    static constexpr int sides = 192, levels = 116;
    std::vector<float> extent = std::vector<float>(sides * levels);
    int bin(Vec3f v) const { return int((1.f + std::atan2(v.y, v.x) / circle) * sides + .5f) % sides; }
    float outside_radius(Vec3f v) const {
        const int a = bin(v), b = int((v.z + 3.92f) * 20 + .5f);
        float r = 0;
        for (int j = std::max(0, b - 1); j <= std::min(levels - 1, b + 1); ++j)
            for (int i = -2; i <= 2; ++i)
                r = std::max(r, extent[j * sides + (a + i + sides) % sides] - .018f * (std::abs(i) + std::abs(j - b)));
        return r;
    }
    // Bounds on the swept surface in a fan of orthographic sections.
    // A constraint only pushes an overshooting wing back towards the scan.
    // This preserves undercuts and cannot turn a cavity into an exterior.
    struct Profile {
        Vec3f right, up;
        std::array<float, 161> high{};
    };
    std::vector<Profile> bounds;
    // The first azimuth looks along the face opening. Its first elevated
    // section sees both lips, including the crest that rolls behind the other.
    static constexpr int frontal_section = 1;
    static constexpr float cleft_slope = .11f;
    // The two maxima on either side of the part are often at different
    // longitudinal stations. Locate their common saddle in the projected
    // transverse profile so that an off-center part keeps its asymmetry.
    float cleft_y{}, cleft_lip{}, cleft_depth{};
    std::array<float, 2> banks_y{};
    void measure_cleft() {
        std::array<float, n> top{}, h{};
        for (int j = 0; j < n; ++j)
            for (int i = 14; i < n - 14; ++i)
                top[j] = std::max(top[j], z[i * n + j] - cleft_slope * (i - 80) / 60.f);
        for (int j = 2; j < n - 2; ++j)
            h[j] = (top[j - 2] + 2.f * top[j - 1] + 3.f * top[j] + 2.f * top[j + 1] + top[j + 2]) / 9.f;
        for (int j = 60; j <= 100; ++j) {
            const auto k = h.begin() + j;
            const auto left = std::max_element(k - 29, k - 5);
            const auto right = std::max_element(k + 6, k + 30);
            const float rise = std::min(*left, *right) - *k;
            if (*k < .82f || rise < .009f || rise <= cleft_depth)
                continue;
            cleft_depth = rise;
            cleft_y = (j - 80) / 60.f;
            cleft_lip = *k;
            banks_y = {(left - h.begin() - 80) / 60.f, (right - h.begin() - 80) / 60.f};
        }
    }
    void measure_bounds() {
        for (int a = 0; a < 16; ++a) {
            const float yaw = circle * a / 16.f;
            Vec3f right{-std::sin(yaw), std::cos(yaw), 0};
            for (float angle : {.0f, .13f, .28f, .65f, 1.03f}) {
                Vec3f up{-right.y * std::sin(angle), right.x * std::sin(angle), std::cos(angle)};
                auto &view = bounds.emplace_back(Profile{right, up});
                const auto &v = src.mesh.vertices;
                const auto stride = std::max<size_t>(1, v.size() / 420000);
                for (size_t k = 0; k < v.size(); k += stride) {
                    const auto p = (v[k] - head) * (1.f / R);
                    if (p.z < -.2f || p.z > limit)
                        continue;
                    const int key = 80 + int(std::round(50 * dot(p, right)));
                    if (key >= 0 && key <= 160)
                        view.high[key] = std::max(view.high[key], dot(p, up));
                }
            }
        }
    }
    Vec3f constrain(Vec3f point) const {
        const auto p = (point - head) * (1.f / R);
        if (p.z < .38f)
            return point;
        float worst = 0;
        Vec3f vector{};
        for (const auto &v : bounds) {
            const int key = 80 + int(std::round(50 * dot(p, v.right)));
            if (key < 2 || key > 158)
                continue;
            const auto bin = v.high.begin() + key;
            const float high =
                std::lerp(*std::max_element(bin - 2, bin + 3), *std::max_element(bin - 1, bin + 2), .37f);
            if (high < .6f)
                continue;
            const float error = dot(p, v.up) - high;
            if (error > worst) {
                worst = error;
                vector = v.up;
            }
        }
        return point - vector * (R * std::min(.145f, worst) * .94f);
    }
    explicit CrestSurface(const GuidePopulation &g) : src(g.src), z(n * n) {
        std::vector<float> heights;
        for (const auto &c : g.draft.curves) {
            float peak = 0.f;
            for (const auto &q : g.controls(c))
                peak = std::max(peak, (q.sample.position.z - head.z) / R);
            heights.push_back(peak);
        }
        shell = quantile(heights, .98f, 1.f);
        if (!g.flow.has_updo_bun && *std::max_element(heights.begin(), heights.end()) - shell > .40f)
            limit = shell + .18f;
        for (auto p : src.mesh.vertices) {
            const auto q = (p - head) * (1.f / R);
            fall = std::max(fall, -q.z);
            const int level = int((q.z + 3.92f) * 20 + .5f);
            if (level >= 0 && level < levels) {
                auto &d = extent[level * sides + bin(q)];
                d = std::max(d, std::hypot(q.x, q.y));
            }
            if (q.z < .65f || q.z > limit)
                continue;
            const int i = 80 + int(std::round(q.x * 60)), j = 80 + int(std::round(q.y * 60));
            if (i >= 0 && j >= 0 && i < n && j < n)
                z[i * n + j] = std::max(z[i * n + j], q.z);
        }
        for (int x = 12; x < n - 12; ++x) {
            // Resolve narrow concave parts with a vertical source crossing.
            // Point samples alone lose the floor on a coarsely triangulated mesh.
            for (int j = 23; j <= 137; ++j) {
                const auto top = head + Vec3f{(x - 80) / 60.f, (j - 80) / 60.f, 2.3f} * R;
                auto h = ray_cast(src.mesh, src.exterior_bvh, top, {0, 0, -1}, 1.58f * R);
                if (h) {
                    const float height = (h->position.z - head.z) / R;
                    if (height <= limit) {
                        z[x * n + j] = std::max(z[x * n + j], height);
                        skin[x * n + j] = height;
                    }
                }
            }
            for (int j = 49; j <= 111; ++j)
                profile[x] = std::max(profile[x], z[x * n + j]);
            for (int j = 68; j <= 92; ++j) {
                float trough = 0.f, left = 0.f, right = 0.f;
                int samples = 0;
                for (int k = x - 2; k <= x + 2; ++k) {
                    const auto p = z.begin() + k * n + j;
                    if (*p < .75f)
                        continue;
                    trough += *p;
                    left += *std::max_element(p - 21, p - 4);
                    right += *std::max_element(p + 5, p + 22);
                    ++samples;
                }
                if (samples < 3)
                    continue;
                const float rise = (std::min(left, right) - trough) / samples;
                if (rise > relief[x]) {
                    relief[x] = rise;
                    valley[x] = (j - 80) / 60.f;
                }
            }
        }
        if (long_waves() && g.flow.tail_ties.empty()) {
            measure_bounds();
            measure_cleft();
        }
        // The part can run diagonally across several rows. Fit the
        // continuous trough to the first vertical intersection, not the
        // highest vertex in its neighbourhood.
        if (!bounds.empty() && shallow() > .0f) {
            for (int i = 14; i < n - 14; ++i) {
                float best = 0;
                for (int j = 68; j <= 92; ++j) {
                    const auto v = skin.begin() + i * n + j;
                    if (*v < .73f)
                        continue;
                    const float h = std::min(*std::max_element(v - 21, v - 4), *std::max_element(v + 5, v + 22));
                    const float d = h - *v;
                    if (d > best) {
                        best = d;
                        valley[i] = (j - 80) / 60.f;
                    }
                }
                relief[i] = best;
            }
        }
        auto location = valley, drop = relief;
        for (int i = 14; i < n - 14; ++i) {
            float s = 0, d = 0;
            const int span = bounds.empty() || shallow() == 0.f ? 3 : 1;
            for (int j = i - span; j <= i + span; ++j) {
                s += location[j] * drop[j];
                d += drop[j];
            }
            valley[i] = s / std::max(.0001f, d);
            relief[i] = d / (2 * span + 1);
        }
        // Require a run of bilateral relief at the part. A single high
        // point (a hook, bun or loose fibre) cannot switch the crown model.
        arched = !bounds.empty() &&
                 std::count_if(relief.begin() + 47, relief.begin() + 130, [](float q) { return q > .049f; }) >= 10;
    }
    // Detached stems and gathered tails have their own outline and motion.
    bool long_waves() const { return !std::isfinite(limit) && fall_influence() > .5f && src.parting.split(); }
    // A low crown leaves less vertical room for the arch of the undercoat.
    float shallow() const { return smooth((1.19f - shell) / .09f); }
    float fall_influence() const { return smooth((shell - 1.38f) * -6.f) * smooth((fall - 2.60f) / .75f); }
    float thickness() const { return smooth((shell - src.cranial.head_radii.z / R - .36f) / .30f); }
    // Cache posterior depth in head-local coordinates. A missing ray has zero depth.
    mutable std::map<std::pair<int, int>, float> posterior;
    float rear(Vec3f p) const {
        auto key = std::pair(int(std::round(p.y * 32)), int(std::round(p.z * 32)));
        auto [it, fresh] = posterior.try_emplace(key);
        if (fresh) {
            const auto top = head + Vec3f{-3.f, key.first / 32.f, key.second / 32.f} * R;
            auto hit = ray_cast(src.mesh, src.exterior_bvh, top, {1, 0, 0}, 2.8f * R);
            if (hit)
                it->second = (hit->position.x - head.x) / R;
        }
        return it->second;
    }
    // Compact vertical footprint. Averaging only actual hits avoids filling
    // the groove with the highest mesh vertex from a neighbouring bank.
    float surface(Vec3f p) const {
        const auto v = (p - head) * (1.f / R);
        const float x = 80 + 60 * v.x, y = 80 + 60 * v.y;
        float sum = 0, wt = 0;
        for (int i = std::max(0, int(x) - 2); i <= std::min(n - 1, int(x) + 3); ++i)
            for (int j = std::max(0, int(y) - 2); j <= std::min(n - 1, int(y) + 3); ++j) {
                float h = skin[i * n + j];
                if (h == 0)
                    continue;
                float a = std::max(0.f, 6.25f - (i - x) * (i - x) - (j - y) * (j - y));
                sum += h * a;
                wt += a;
            }
        return wt > 1.f ? sum / wt : 0.f;
    }
    float height(Vec3f p) const {
        const auto d = (p - head) * (1.f / R);
        const int i = 80 + int(std::round(d.x * 60)), j = 80 + int(std::round(d.y * 60));
        float h = 0.f;
        for (int x = std::max(0, i - 4); x <= std::min(n - 1, i + 4); ++x)
            for (int y = std::max(0, j - 4); y <= std::min(n - 1, j + 4); ++y)
                h = std::max(h, z[x * n + y] - .009f * std::sqrt(float((x - i) * (x - i) + (y - j) * (y - j))));
        if (i >= 2 && i < n - 2 && h > .70f) {
            const float groove = smooth(1.f - std::abs(d.y - valley[i]) / .19f);
            h -= std::min(.215f, 1.6f * relief[i]) * groove * smooth(relief[i] / .085f);
        }
        if (i > 13 && i < n - 14 && std::abs(d.y) < .55f && profile[i] > .82f) {
            float roof = std::max({profile[i - 1], profile[i], profile[i + 1]});
            h = std::min(h, roof);
        }
        return head.z + h * R;
    }
};
struct OpenRibbonEmitter {
    const CardV2Context &ctx;
    CardV2Geometry &out;
    const CrownBanks &banks;
    const ExteriorDye &dye;
    const CrestSurface &crest;
    const SourceAnalysis &src = ctx.analysis.source;
    const float radius = src.cranial.skull_radius;
    const float margin = src.frame.canonical_mm(ctx.solve.head_clearance_mm);

    U32 used() const { return U32(out.indices.size() / 3); }
    U32 left() const { return budget(ctx) - used(); }
    OpticalAtlas atlas{ctx};
    SourceOccupancy occupancy{src};
    U32 inner{}, foundation_budget{};
    // Keep the inner inventory below 35% of the settled triangle count.
    void reserve_foundation() { foundation_budget = std::min(budget(ctx) * 31 / 100, (used() - inner) * 520 / 1000); }
    std::vector<FaceId> plaits{};
    std::vector<RibbonVertex> vertices{};
    std::vector<RibbonBinding> bindings{};
    std::vector<PlannedRibbon> courses{};
    RibbonClearance clearance{src.cranial};
    BodyCover cover{};
    // Frontmost blades own the free fringe. A course that returns down a
    // temple may still pass beside it, or over its recessed proximal end.
    float brow_span{}, brow_floor{};
    bool covers_fringe(const PlannedRibbon &p) const {
        if (!brow_span || p.fitted_lock() || p.strand.collar || sculpted(p.strand.feature) ||
            p.strand.feature == FeatureKind::ahoge)
            return false;
        for (const auto &row : p.rows) {
            const auto q = (row.position[1] - crest.head) * (1.f / radius);
            if (q.x > .78f && std::abs(q.y) < brow_span && q.z < brow_floor && q.z > -1.15f &&
                (p.strand.feature != FeatureKind::cheek_petal ||
                 std::abs(q.y) < (ctx.analysis.flow.has_updo_bun ? .53f : .36f)))
                return true;
        }
        return false;
    }
    bool sweep(Path &path, std::span<CardV2Row> rows, std::span<std::array<Vec3f, 4>> normals, U32 columns, float arch,
               float floor, bool foundation, bool relief, bool feature_fit, bool underpass) const {
        const U32 segments = U32(path.size()) - 1;
        // Retry only from the unshifted rail, never accumulating edge offsets.
        // A moved row affects both neighboring spans and their transported
        // frames, so certify the entire candidate again before committing it.
        const int repair_limit = feature_fit || crest.thickness() > .5f ? 9 : 5;
        std::vector<float> width_floor(path.size(), 0.f);
        if (feature_fit)
            for (std::size_t i = 0; i < path.size(); ++i)
                width_floor[i] = std::max(.006f * radius, (relief ? .74f : .08f) * path[i].width);
        for (int pass = 0;; ++pass) {
            const auto basis = frames(path);
            bool degenerate = false;
            for (U32 i = 1; i <= segments; ++i) {
                const auto delta = path[i].p - path[i - 1].p;
                const float extent = length(delta);
                if (extent < .0005f * radius || length(basis[i].b) < .9f || length(basis[i - 1].b) < .9f ||
                    dot(basis[i].b, basis[i - 1].b) <= 0.f) {
                    const U32 j = i == segments ? i - 1 : i;
                    path[j] = between(path[j - 1], path[j + 1], .5f);
                    degenerate = true;
                    break;
                }
                const auto along = unit(delta);
                // Keep both rails advancing around a bend.
                {
                    const float limit_k = relief ? .62f : .44f;
                    for (auto j : {i - 1, i}) {
                        const auto &s = basis[j];
                        const float skew =
                            std::abs(dot(s.b, along)) + (columns == 3 ? arch * std::abs(dot(s.n, along)) : 0.f);
                        const float fitted = std::min(path[j].width, limit_k * extent / std::max(.001f, skew));
                        path[j].width = feature_fit ? std::max(width_floor[j], fitted) : fitted;
                    }
                }
            }
            if (degenerate) {
                if (pass >= repair_limit) {
                    return false;
                }
                continue;
            }
            // Limit expansion away from a tight bend on both sides. A
            // single clipped section must not produce a sawtooth edge.
            for (U32 j = 0; j < 2; ++j)
                for (U32 i = 1; i <= segments; ++i) {
                    auto &k = path[j ? segments - i : i];
                    const auto &prev = path[j ? segments - i + 1 : i - 1];
                    k.width = std::min(k.width, prev.width + .40f * length(k.p - prev.p));
                }
            for (U32 i = 0; i <= segments; ++i) {
                auto &row = rows[i];
                const auto &k = path[i];
                const auto &s = basis[i];
                row.color = k.rgb;
                Vec3f shift{};
                for (U32 j = 0; j < columns; ++j) {
                    const float side = 2.f * j / (columns - 1) - 1.f;
                    const float rise = columns == 3 ? .45f * (1.f - side * side) * arch : 0.f;
                    row.position[j] = k.p + (s.b * side + s.n * rise) * k.width;
                    normals[i][j] = unit(s.n + s.b * (side * arch));
                }
                if (foundation && !feature_fit && !ctx.analysis.flow.has_updo_bun) {
                    for (U32 j = 0; j < columns; ++j) {
                        auto &v = row.position[j];
                        const auto z = (v.z - crest.head.z) / radius;
                        auto u = (v - crest.head) * (1.f / radius);
                        if (u.x < -.20f && crest.fall_influence() > 0.f && !std::isfinite(crest.limit)) {
                            const float extent = std::hypot(u.x, u.y);
                            const float error = crest.outside_radius(u) - extent;
                            const float falloff = smooth((-u.x - .20f) / .44f) * smooth((1.26f - z) / .36f);
                            const float range = .35f + .12f * smooth((z + .15f) / .45f);
                            if (std::abs(error) < range && extent > .52f) {
                                const float control = z < 0.f ? .12f : .77f;
                                const float amount = control * falloff * crest.fall_influence() *
                                                     smooth((range - std::abs(error)) / .16f);
                                v = v + unit(Vec3f{u.x, u.y, 0}) * (radius * error * amount);
                            }
                        }
                        // Restore the measured change of depth lost to smoothing on
                        // long, free falls. Never interpolate across a missing ray.
                        if (z < -.24f && u.x < -.45f && crest.long_waves() && ctx.analysis.flow.tail_ties.empty()) {
                            const float center = crest.rear(u);
                            auto delta = Vec3f{0, 0, .18f};
                            const float high = crest.rear(u + delta), low = crest.rear(u - delta);
                            if (center < -.4f && high < -.25f && low < -.25f) {
                                const float wt = smooth((-z - .24f) / .40f) * smooth((-u.x - .45f) / .34f);
                                const float detail = center - .5f * (low + high);
                                v.x += radius * wt * std::clamp(detail * .54f, -.052f, .052f) *
                                       (1.f + .18f * smooth((-z - 1.66f) / .48f));
                            }
                        }
                        if (z < .78f)
                            continue;
                        const auto high = crest.height(v);
                        if (high < crest.head.z + .72f * radius)
                            continue;
                        const float rise = high - v.z;
                        const float weight = rise < 0.f ? 1.f : .94f * smooth((.43f * radius - rise) / (.22f * radius));
                        v.z += std::clamp(rise + .022f * radius, -.22f * radius, .145f * radius) * weight *
                               smooth((z - .78f) / .31f) * (1.f - crest.thickness());
                    }
                }
                // A transverse launch can be wide *along* the crease. Fit
                // the root section to its polyline instead of pinching the
                // strip to a point. Leave room for its internal knot extrema.
                if (foundation && banks.near(k.p, k.width)) {
                    const auto &part = banks.part;
                    const float d = part.distance(k.p), side = std::copysign(1.f, d);
                    const float fit =
                        smooth(1.f - std::abs(d) / (.14f * radius)) * smooth((std::abs(s.b.x) - .30f) / .45f);
                    for (U32 j = 0; j < columns; ++j) {
                        auto &p = row.position[j];
                        p.y = std::lerp(p.y, part.at(p.x).y + d, fit);
                        if (j) {
                            const float room = banks.edge_room(row.position[j - 1], p, side);
                            shift.y = side * std::max(std::abs(shift.y), banks.gap * 1.1f - room);
                        }
                    }
                }
                if (crest.thickness() > .5f && foundation) {
                    auto d = k.p - crest.head;
                    shift = shift - unit(d) * (.066f * radius * smooth((d.z / radius - .18f) / .68f));
                }
                // The undercoat can pass under the part. Its wings must descend
                // with the floor even when the centre lies on one bank.
                if (!feature_fit && (foundation || underpass) && banks.split && banks.inferred) {
                    for (U32 j = 0; j < columns; ++j) {
                        auto &v = row.position[j];
                        const auto d = (v - crest.head) * (1.f / radius);
                        if (d.z < .66f)
                            continue;
                        const auto lip = banks.part.at(v.x);
                        float seam = smooth(1.f - std::abs(v.y - lip.y) / (.16f * radius)) *
                                     smooth((.95f - std::abs(d.x)) / .25f);
                        const float top = crest.surface(v);
                        if (underpass) {
                            float valley = (lip.z - crest.head.z) / radius;
                            if (top > .74f)
                                valley = std::min(top, valley);
                            if (top > .74f && crest.long_waves() && ctx.analysis.flow.tail_ties.empty())
                                v.z -= radius * crest.shallow() * std::clamp(d.z - top + .105f, 0.f, .18f) *
                                       smooth((d.x - .12f) / .20f) * smooth((.50f - std::abs(d.y)) / .14f);
                            v.z -= radius * seam * std::clamp(d.z - valley + .070f, 0.f, .24f);
                            if (crest.long_waves() && ctx.analysis.flow.tail_ties.empty())
                                v.z -= radius * .064f * smooth(1.f - std::abs(d.y) / .50f) *
                                       smooth((.80f - std::abs(d.x)) / .32f);
                        } else {
                            if (top > .73f && std::abs(d.z - top) < .46f) {
                                float follow = crest.fall_influence() * (!std::isfinite(crest.limit) ? 1.f : 0.f) *
                                               smooth((d.z - .72f) / .30f) * smooth((.96f - std::abs(d.y)) / .21f);
                                const float under =
                                    smooth(1.f - std::abs(d.y) / .68f) * smooth(1.f - std::abs(d.x) / .84f);
                                v.z += radius *
                                       (std::clamp(top + .008f - d.z, -.16f, .12f) * .62f -
                                        (crest.long_waves() && ctx.analysis.flow.tail_ties.empty() ? .122f : .084f) *
                                            under) *
                                       follow;
                            }
                            const float dive = (1.f - smooth(float(i) / 2.2f)) * seam;
                            v.z -= radius * dive * .052f;
                        }
                    }
                }
                const float lip_shift = shift.y;
                for (U32 j = 0; j < columns; ++j) {
                    const auto p = row.position[j] + shift;
                    shift = shift + (outside(src, p, floor) - p);
                }
                // A scalp correction normal can point across the lip. Keep
                // the fitted transverse coordinate, then certify both diagonals.
                if (foundation && banks.near(k.p) && std::abs(banks.part.distance(k.p)) < .10f * radius) {
                    shift.z += std::abs(shift.y - lip_shift);
                    shift.y = lip_shift;
                }
                for (U32 j = 0; j < columns; ++j)
                    row.position[j] = row.position[j] + shift;
            }
            bool clear = true;
            for (U32 i = 0; i < segments; ++i) {
                const auto &a = rows[i].position, &b = rows[i + 1].position;
                // Edge lifts and the choice of diagonal can both invalidate
                // an otherwise safe centreline. Re-certify after every repair.
                if (!underpass && !banks.clear_span(rows[i], rows[i + 1], columns)) {
                    if (pass >= repair_limit) {
                        return false;
                    }
                    path[i].width = feature_fit ? std::max(width_floor[i], .55f * path[i].width) : .55f * path[i].width;
                    path[i + 1].width =
                        feature_fit ? std::max(width_floor[i + 1], .55f * path[i + 1].width) : .55f * path[i + 1].width;
                    clear = false;
                    continue;
                }
                const auto n = unit(basis[i].n + basis[i + 1].n);
                const auto &na = normals[i], &nb = normals[i + 1];
                for (U32 j = 0; j + 1 < columns; ++j) {
                    const U32 k = j + 1;
                    const auto p = a[j], q = a[k], r = b[k], s = b[j];
                    // Both diagonals must be forward and clear, even after
                    // importers retriangulate the quad.
                    const bool fold = dot(cross(q - p, r - p), na[j] + na[k] + nb[k]) <= 0.f ||
                                      dot(cross(r - p, s - p), na[j] + nb[k] + nb[j]) <= 0.f ||
                                      dot(cross(q - p, s - p), n) <= 0.f || dot(cross(r - q, s - q), n) <= 0.f;
                    if (!fold && clear_triangle(src, p, q, r, margin) && clear_triangle(src, p, r, s, margin) &&
                        clear_triangle(src, p, q, s, margin) && clear_triangle(src, q, r, s, margin)) {
                        continue;
                    }
                    if (pass >= repair_limit) {
                        return false;
                    }
                    clear = false;
                    for (auto index : {i, i + 1}) {
                        auto &k = path[index];
                        const float fitted = k.width * (fold ? .6f : .86f);
                        k.width = feature_fit ? std::max(width_floor[index], fitted) : fitted;
                        if (!fold) {
                            const auto normal =
                                src.scalp.is_explicit || relief ? unit(k.n) : dome_normal(src.cranial, k.p);
                            k.p = outside(src, k.p + normal * ((relief ? .008f : .028f) * radius), floor);
                        }
                    }
                    break;
                }
            }
            if (clear)
                break;
        }

        // The certified rows are immutable here. Reject post-lift cusps
        // rather than moving geometry after seam/clearance certification.
        Vec3f last{}, prevSide{};
        for (U32 i = 0; i <= segments; ++i) {
            auto &v = rows[i].position;
            Vec3f center{};
            for (U32 j = 0; j < columns; ++j)
                center = center + v[j] * (1.f / columns);
            path[i].p = center;
            const auto side = unit(v[columns - 1] - v[0]);
            if (i) {
                auto d = unit(center - path[i - 1].p);
                const float bend = feature_fit || crest.thickness() > .5f || (foundation && i < 6) ? .28f : .50f;
                if (length(d) < .9f || dot(side, prevSide) < .24f || (i > 1 && dot(last, d) < bend))
                    return false;
                last = d;
            }
            prevSide = side;
        }
        for (U32 i = 0; i <= segments; ++i) {
            const auto &v = rows[i].position;
            const auto &prev = rows[i ? i - 1 : i].position, &next = rows[std::min(i + 1, segments)].position;
            for (U32 j = 0; j < columns; ++j) {
                auto lateral = v[std::min(columns - 1, j + 1)] - v[j ? j - 1 : j];
                auto surface = unit(cross(lateral, next[j] - prev[j]));
                if (dot(surface, normals[i][j]) <= 0.f)
                    return false;
                normals[i][j] = unit(blend(surface, normals[i][j], .42f));
                if (i && dot(normals[i - 1][j], normals[i][j]) <= .08f)
                    return false;
            }
        }
        return true;
    }
    // Follow the departing shoulder rather than the side of a jittering
    // pin. Only absorb small launch errors; reject a real transverse route.
    bool open_bank(Path &path) const {
        if (!banks.split)
            return true;
        const auto &part = banks.part;
        float side = 0.f;
        for (const auto &k : path) {
            if (!banks.near(k.p, k.width)) {
                if (side != 0.f)
                    break;
                continue;
            }
            const float d = part.distance(k.p);
            side = std::copysign(1.f, d);
            if (std::abs(d) > .075f * radius)
                break;
        }
        if (!side)
            return true;
        const float lip = banks.gap + (banks.inferred ? .0003f : .0008f) * radius;
        for (auto &k : path) {
            if (!banks.near(k.p, k.width))
                continue;
            float d = side * part.distance(k.p);
            if (d < -.075f * radius)
                return false;
            if (d < lip) {
                k.p.y += side * (lip - d);
                d = lip;
            }
        }
        return true;
    }

    // A transported lock has no common parameterization with a neighbouring
    // wave. Fit it against the actual triangles of the older strip. The
    // depth order belongs to the pair, not to the individual contact point.
    bool settle_contacts(Path &path, std::span<const CardV2Row> rows, U32 columns, U32 role) const {
        if (clearance.witnesses.empty())
            return false;
        struct Load {
            Vec3f push{}, normal{};
            float weight{}, squeeze{};
        };
        std::array<Load, 21> loads{};
        const auto &trial = clearance.candidate;
        for (const auto &[local, id] : clearance.witnesses) {
            const auto &face = clearance.faces[id];
            const auto &fixed = clearance.tracks[face.owner];
            const auto normal = unit(cross(face.b - face.a, face.c - face.a));
            const U32 span = local / (2 * (columns - 1));
            const bool below = face.mantle || (role == fixed.role ? trial.sample.front().z <= fixed.sample.front().z
                                                                  : layer_rank(role) < layer_rank(fixed.role));
            const auto axis = below ? normal * -1.f : normal;
            for (U32 j : {span, span + 1}) {
                const auto &row = rows[j].position;
                // Bound the support function of the entire arched row.
                // A centre-only projection leaves the high wing through it.
                float depth = INFINITY;
                for (U32 k = 0; k < columns; ++k)
                    depth = std::min(depth, dot(row[k] - face.a, axis));
                const float lift = std::max(0.f, .008f * radius - depth);
                const float roll = std::abs(dot(row[columns - 1] - row[0], axis));
                const float w = face.mantle ? 4.f : 1.f;
                auto &q = loads[j];
                q.push = q.push + axis * (w * lift);
                q.normal = q.normal + normal * (dot(normal, path[j].n) < 0.f ? -w : w);
                q.weight += w;
                q.squeeze = std::max(q.squeeze, roll / std::max(.01f * radius, 2.f * path[j].width));
            }
        }
        // Diffuse the displacement, never the measured centreline. Spread a
        // contact across adjoining spans so a single witness cannot make a
        // kink, and rotate the frame before giving up transverse coverage.
        for (auto &q : loads)
            if (q.weight > 0.f) {
                q.push = q.push * (1.f / q.weight);
                q.normal = unit(q.normal);
            }
        const U32 last = U32(path.size() - 1);
        const auto original = path;
        for (U32 i = 0; i <= last; ++i) {
            auto &k = path[i];
            const auto &a = loads[i ? i - 1 : i], &b = loads[i], &c = loads[std::min(last, i + 1)];
            const auto push = (a.push + b.push * 2.f + c.push) * .25f;
            const float span = length(original[std::min(last, i + 1)].p - original[i ? i - 1 : i].p);
            const float reach = std::min(.105f * radius, .5f * span);
            k.p = k.p + push * std::min(1.35f, reach / std::max(1e-8f * radius, length(push)));
            const auto normal = (a.normal + b.normal * 2.f + c.normal) * .25f;
            k.n = unit(k.n + normal);
            const float roll = (a.squeeze + 2.f * b.squeeze + c.squeeze) * .25f;
            k.width *= 1.f - .32f * std::min(1.f, roll);
        }
        return true;
    }
    // Search actual settled rails, never the hidden prefix of a motion
    // guide. A wing-edge projection is bounded to the parent segment.
    struct Seat {
        Vec3f p{}, n{};
        float distance{INFINITY};
    };
    Seat seat(Vec3f p, float reach, U32 ignore = ~0u) const {
        Seat best;
        const Vec3f r{reach, reach, reach};
        clearance.bins({p - r, p + r, p}, [&](auto key) {
            auto it = clearance.grid.find(key);
            if (it == clearance.grid.end())
                return;
            for (auto i : it->second) {
                const auto &f = clearance.faces[i];
                if (f.owner == ignore || layer_rank(courses[f.owner].role) < 2)
                    continue;
                const auto ab = f.b - f.a, ac = f.c - f.a;
                const auto n = unit(cross(ab, ac));
                const auto h = dot(n, p - f.a);
                if (std::abs(h) >= std::min(reach, best.distance))
                    continue;
                auto q = p - n * h;
                for (auto edge : {std::pair{f.a, f.b}, std::pair{f.b, f.c}, std::pair{f.c, f.a}}) {
                    const auto d = edge.second - edge.first;
                    if (dot(cross(d, q - edge.first), n) < 0.f)
                        q = edge.first + d * std::clamp(dot(p - edge.first, d) / std::max(dot(d, d), 1e-16f), 0.f, 1.f);
                }
                const float distance = length(q - p);
                if (distance < reach && distance < best.distance)
                    best = {q, n, distance};
            }
        });
        return best;
    }
    bool rooted(const PlannedRibbon &p, U32 ignore = ~0u) const {
        const auto &root = p.rows.front().position;
        if (std::isfinite(seat(root[1], .112f * radius, ignore).distance))
            return true;
        // A supported branch can run on the opposite side of a thin
        // source sheet. Test the emerging rails, not its midpoint alone.
        for (U32 j = 0; j < 3; ++j)
            for (auto k : {0, 1, 2})
                if (!has_exterior_within(src, p.rows[j].position[k], .115f * radius))
                    return false;
        return true;
    }
    std::vector<U32> outer_locks;
    LinearRgb row_pigment(const CardV2Row &row) const {
        const auto &v = row.position;
        const auto mid = dye.sample(v[1]), left = dye.sample(v[0]), right = dye.sample(v[2]);
        LinearRgb color{};
        for (int k = 0; k < 3; ++k)
            color[k] = .5f * mid[k] + .25f * (left[k] + right[k]);
        return color;
    }

    // A deep return is legal at the back of the skull, but a drawn-up
    // nape must not turn into a belt seen through the lower opening.
    std::span<const PlaitAxis> plait_axes{};
    bool crosses_plait(const PlannedRibbon &p) const {
        if (plait_axes.empty() || sculpted(p.strand.feature))
            return false;
        for (const auto &axis : plait_axes) {
            int inside = 0;
            for (const auto &row : p.rows) {
                const auto q = row.position[1];
                if (q.z > axis.stations.front().center.z + .15f * radius)
                    continue;
                for (const auto &k : axis.stations) {
                    const auto d = q - k.center;
                    if (std::abs(d.z) > .091f * radius ||
                        std::hypot(d.x, d.y) > std::max(.39f * radius, k.radius + .15f * radius))
                        continue;
                    if (++inside >= 2)
                        return true;
                    break;
                }
            }
        }
        return false;
    }

    bool crosses_nape(const PlannedRibbon &p) const {
        if (crosses_plait(p))
            return true;
        if (!ctx.analysis.flow.has_updo_bun || p.strand.feature == FeatureKind::updo_coil || p.strand.plait >= 0)
            return false;
        const auto mid = [&](U32 k) {
            Vec3f v{};
            for (U32 i = 0; i < p.columns; ++i)
                v = v + p.rows[k].position[i];
            return v * (1.f / p.columns);
        };
        for (const auto &view : occupancy.views) {
            float run = 0.f;
            for (U32 j = 1; j < p.rows.size(); ++j) {
                const auto a = mid(j - 1), b = mid(j);
                const auto q = ((a + b) * .5f - src.cranial.head_center) * (1.f / radius);
                const float span = std::abs(dot(b - a, view.right));
                if (q.x < -.36f && q.z > -.72f && q.z < -.16f && std::abs(dot(q, view.right)) < .64f &&
                    span > 1.32f * std::abs(b.z - a.z)) {
                    run += span;
                    if (run > .19f * radius)
                        return true;
                } else
                    run = 0.f;
            }
        }
        return false;
    }

    bool emit_planned_ribbon(const PlannedRibbon &p) {
        const auto &strand = p.strand;
        if (p.cost() > left() || strand.pin.triangle < 0 ||
            (layer_rank(p.role) < 2 && inner + p.cost() > foundation_budget))
            return false;
        if (strand.attached && !rooted(p))
            return false;
        if (covers_fringe(p) || crosses_nape(p) || !occupancy.accepts(p))
            return false;
        if (p.recessed && p.role == AH_CARD_LAYER_BODY && !cover.hidden(p.rows, p.columns, src.cranial, atlas))
            return false;
        if (!clearance.admit(p.rows, p.columns, p.role, strand.feature, p.buried, strand.collar))
            return false;
        // Bound the span/width ratio of the actual settled strip, including both wings.
        const auto &path = strand.path;
        if (!sculpted(strand.feature) && strand.feature != FeatureKind::ahoge &&
            stations(path).back() < std::max(3.85f * clearance.candidate.width, .705f * radius))
            return false;
        const U32 columns = p.columns;
        auto rows = p.rows;
        // Reacquire exterior pigment after settling, including the wings
        // where the centre of a deep bundle is behind the source surface.
        if (!sculpted(strand.feature))
            for (auto &row : rows)
                row.color = row_pigment(row);
        const auto &normals = p.normals;
        const auto &arc = p.arc;
        AhCardsV2CardRange range{};
        range.structural_lock_id = U32(out.cards.size());
        range.component_id = strand.component;
        range.feature_role = card_v2_feature_role(strand.feature);
        range.flags = AH_CARD_V2_RANGE_WIDTH_UNOBSERVED | AH_CARD_V2_RANGE_DEPTH_UNOBSERVED;
        range.tip_archetype = p.buried ? AH_CARD_V2_TIP_UNOBSERVED : AH_CARD_V2_TIP_TAPERED;
        range.layer_role = p.role;
        range.tile_index = p.tile;
        if (!append_card_v2_grid(ctx, rows, columns, range, out, CardGridStage::defer_geometry))
            return false;
        const auto &card = out.cards.back();
        map_ribbon_strip_arc(ctx.tiles[card.tile_index], arc, columns, card, out);
        RibbonBinding binding{
            strand.pin, strand.component, strand.attachment, columns, motion_route(src, strand, path.front().p),
            {},         strand.collar};
        binding.sections.reserve(path.size());
        for (U32 i = 0; i < rows.size(); ++i) {
            binding.sections.push_back(path[i].braid);
            for (U32 j = 0; j < columns; ++j)
                vertices.push_back({rows[i].position[j], normals[i][j]});
        }
        bindings.push_back(std::move(binding));
        plaits.push_back(strand.plait);
        const bool base = layer_rank(range.layer_role) <= 1;
        if (base)
            inner += p.cost();
        courses.push_back(p);
        clearance.commit();
        cover.add(p, src.cranial);
        if (p.role == AH_CARD_LAYER_BODY && !sculpted(strand.feature) && strand.feature != FeatureKind::ahoge &&
            path.back().p.z < src.cranial.head_center.z - .54f * radius)
            outer_locks.push_back(range.structural_lock_id);
        return true;
    }

    bool emit(Strand strand, U32 role) {
        const bool sculpt = sculpted(strand.feature);
        const bool stem = strand.feature == FeatureKind::ahoge;
        auto &raw = strand.path;
        if (strand.pin.triangle < 0 || raw.size() < 2 || left() < 64)
            return false;
        const float span = stations(raw).back();
        if (span < (stem ? .09f : sculpt ? .15f : .74f) * radius)
            return false;
        float turn = 0.f;
        for (size_t i = 2; i < raw.size(); ++i)
            turn += length(unit(raw[i].p - raw[i - 1].p) - unit(raw[i - 1].p - raw[i - 2].p));
        const bool raised =
            stem || (!sculpt && !ctx.analysis.flow.tail_ties.empty() && std::ranges::any_of(raw, [&](const Knot &k) {
                return k.p.z > crest.head.z + (crest.shell + .25f) * radius;
            }));
        const U32 steps =
            sculpt && strand.plait == invalid_id ? 16u : raised || strand.feature_fit ? 20u : std::clamp(U32(14.3f + .53f * turn + .52f * span / radius), 16u, 20u);
        PlannedRibbon p;
        p.role = role;
        p.columns = 3;
        p.rows.resize(steps + 1);
        p.normals.resize(steps + 1);
        p.strand = std::move(strand);
        auto &path = p.strand.path;
        if (raised) {
            for (int pass = 0; pass < 3; ++pass) {
                Path curve{path.front()};
                for (size_t j = 1; j < path.size(); ++j) {
                    curve.push_back(between(path[j - 1], path[j], .25f));
                    curve.push_back(between(path[j - 1], path[j], .75f));
                }
                curve.push_back(path.back());
                path = std::move(curve);
            }
            auto a = stations(path);
            if (!stem) {
                for (size_t j = 1; j < a.size(); ++j) {
                    const float h = (path[j].p.z - crest.head.z) / radius;
                    const float lift = smooth((h - crest.shell - .04f) / .26f);
                    a[j] = a[j - 1] + length(path[j].p - path[j - 1].p) * (1.f + 1.6f * lift);
                    path[j].width *= 1.f - .72f * lift;
                }
                path.front().width = path[1].width;
            }
            path = stem ? curvature_resample(path, steps + 1) : resample(path, a, steps + 1);
        } else if (!sculpt && !p.strand.collar &&
                   !(p.strand.feature_fit && !crest.bounds.empty() && crest.shallow() < .5f) &&
                   crest.fall_influence() > .5f && path.front().p.z > crest.head.z + .82f * radius && banks.inferred) {
            auto a = stations(path);
            for (auto &u : a)
                u += (p.strand.feature_fit ? 1.55f : .37f) * radius * (1.f - std::exp(-u / (.38f * radius)));
            path = resample(path, a, steps + 1);
        } else
            path = curvature_resample(path, steps + 1);
        fair(path, .04f);
        if (!sculpt && !stem) {
            const auto smooth_path = path;
            for (size_t i = 1; i + 1 < path.size(); ++i) {
                const float free = smooth((src.cranial.head_center.z - path[i].p.z) / (.65f * radius));
                const auto d = path[i].p - (smooth_path[i - 1].p + smooth_path[i + 1].p) * .5f;
                auto pos = (path[i].p - crest.head) * (1.f / radius);
                if (pos.x < -.4f && free > 0 && crest.fall_influence() > .5f && !std::isfinite(crest.limit)) {
                    const float fall = smooth((-pos.x - .4f) / .48f);
                    const float residual = crest.rear(pos) - pos.x;
                    const float observed =
                        std::clamp(residual, -.09f, .09f) * smooth((.30f - std::abs(residual)) / .17f);
                    const bool loose = ctx.analysis.flow.tail_ties.empty();
                    const float gain = .79f;
                    const float bound = (loose ? .102f : .074f) * radius;
                    path[i].p.x += free * fall * (std::clamp(d.x * gain, -bound, bound) + .24f * radius * observed);
                }
                path[i].p =
                    path[i].p + d * (free * std::min(.20f, .028f * radius / std::max(.001f * radius, length(d))));
            }
        }
        const bool inner_layer = layer_rank(role) < 2;
        const bool wisp = role == AH_CARD_LAYER_BREAKUP;
        p.tile = wisp ? realistic_breakup_tile(ctx, U32(out.cards.size()), p.strand.stray)
                      : card_v2_tile_for_lock(ctx, role, U32(out.cards.size()));
        const bool local = sculpt || stem || p.strand.collar;
        const bool underpass = inner_layer && banks.inferred;
        if (!local && !underpass && !open_bank(path))
            return false;
        auto original = path;
        for (int retry = 0; retry < 4; ++retry) {
            const float scale =
                p.strand.feature == FeatureKind::braid_lobe ? 1.f - .09f * retry : std::pow(.81f, float(retry));
            path = original;
            for (auto &k : path) {
                const float free = smooth((src.cranial.head_center.z - k.p.z) / (.8f * radius));
                if (retry && p.strand.feature == FeatureKind::braid_lobe)
                    k.p = k.p + k.n * (.012f * radius * retry);
                k.width = (sculpt ? k.width : std::min(k.width, span * .121f)) * std::lerp(scale, std::max(.80f, scale), free);
                if (retry && !local && !p.strand.feature_fit)
                    k.p = k.p + k.n * ((inner_layer ? -1.f : 1.f) * .012f * radius * retry * (1.f - .76f * free));
            }
            if (!sweep(path, p.rows, p.normals, 3,
                       sculpt               ? .51f
                       : crest.long_waves() ? .34f
                                            : .25f,
                       margin + .014f * radius, !local && !underpass, sculpt, p.strand.feature_fit, underpass || sculpt))
                continue;
            if (!local) {
                const auto root = path.front().p;
                p.recessed = root.z > src.cranial.head_center.z + .295f * radius &&
                             (latitude(src.cranial, root) < .842f || p.strand.feature == FeatureKind::thin_wisp);
            }
            p.arc = stations(path);
            if (p.arc.back() < (local ? .08f : .705f) * radius)
                return false;
            const float start = p.recessed && !inner_layer ? 0.f : inner_layer ? .19f : wisp ? .035f : .17f;
            const float end = inner_layer ? .93f : p.strand.course ? .77f : 1.f;
            const float distance = p.arc.back();
            for (auto &u : p.arc)
                u = std::lerp(start, end, u / distance);
            clearance.witnesses.clear();
            if (emit_planned_ribbon(p))
                return true;
            if (!clearance.witnesses.empty() && !local)
                settle_contacts(original, p.rows, 3, role);
        }
        return false;
    }
};
Vec3f face_center(const CanonicalMesh &mesh, FaceId id) {
    const auto t = mesh.triangles[id];
    return (mesh.vertices[t[0]] + mesh.vertices[t[1]] + mesh.vertices[t[2]]) * (1.f / 3.f);
}

struct FeatureGeometry {
    const GuidePopulation &g;
    const SourceAnalysis &src = g.src;
    const float R = g.radius;
    std::vector<PlaitAxis> axes = measured_plait_axes(g.ctx.analysis, g.draft);
    // Retain the actual upstream driver and attachment for a measured exit.
    Strand anchor(Vec3f p, FeatureKind kind, ComponentId component = invalid_id) const {
        Strand lock{{}, component, invalid_id, kind, {}};
        float best = INFINITY;
        for (U32 i = 0; i < g.draft.guide_curve_count; ++i) {
            auto &c = g.draft.curves[i];
            if (c.pin.triangle < 0)
                continue;
            float penalty = component >= 0 && component != c.source_component ? .28f * R : 0.f;
            if (kind == FeatureKind::braid_lobe && c.braid_bundle < 0)
                penalty += .18f * R;
            if (kind == FeatureKind::updo_coil && c.updo_region != MTG_UPDO_COIL)
                penalty += .22f * R;
            if (penalty >= best)
                continue;
            auto points = g.controls(c);
            for (std::size_t j = 0; j < points.size(); ++j) {
                float d = length(points[j].sample.position - p) + penalty;
                if (d >= best)
                    continue;
                best = d;
                lock.pin = c.pin;
                lock.component = component >= 0 ? component : c.source_component;
                lock.attachment = c.attachment_component;
                lock.route = points.first(j);
            }
        }
        return lock;
    }
    LinearRgb tint(Vec3f p, SurfaceRef fallback = {}) const { return g.dye.sample(p, fallback); }
};

// Cluster in trajectory space. Each probe represents the same fraction of *arc*,
// regardless of the number of controls in the gathered route. Ownership is a
// hard partition, including for a bridge or an undercoat without a parent guide.
struct StrandBundles {
    const GuidePopulation &g;
    const SourceAnalysis &src = g.src;
    const float R = g.radius;
    const Vec3f head = src.cranial.head_center;
    struct Member {
        U32 id;
        std::array<Vec3f, 9> trace;
        float span, depth;
    };
    struct Bundle {
        Strand lock;
        U32 tier;
        float span, depth;
        float score{};
        std::vector<U32> footprint;
    };
    std::vector<Member> members;
    std::vector<Bundle> bundles;
    using Owner = std::tuple<ComponentId, ComponentId, FeatureKind, int, int, int, U32>;

    explicit StrandBundles(const GuidePopulation &population) : g(population) {
        std::map<Owner, std::vector<U32>> groups;
        members.reserve(g.draft.curves.size());
        for (U32 id = g.draft.guide_curve_count; id < g.draft.curves.size(); ++id) {
            const auto &c = g.draft.curves[id];
            const auto kind = g.draft_kind(c);
            if (c.pin.triangle < 0 || c.points.count < 3 || sculpted(kind))
                continue;
            const auto controls = g.controls(c);
            const bool stem = kind == FeatureKind::ahoge;
            const auto raw = g.read(c, 0, c.points.count);
            const auto arc = stations(raw);
            if (arc.back() < (stem ? .22f : .78f) * R)
                continue;
            const auto trace = resample(raw, arc, 9);
            Member m{id, {}, arc.back(), 0.f};
            for (U32 i = 0; i < trace.size(); ++i)
                m.trace[i] = trace[i].p;
            for (U32 i = 0; i < c.points.count; ++i)
                m.depth += g.points.volume_depth[c.points.first + i] / c.points.count;
            int tie = -1;
            float best = .55f * R;
            for (U32 t = 0; t < g.flow.tail_ties.size(); ++t)
                for (const auto &k : controls) {
                    const float d = length(k.sample.position - head - g.flow.tail_ties[t].center);
                    if (d < best) {
                        best = d;
                        tie = int(t);
                    }
                }
            const int bank = g.banks.split ? (g.banks.part.distance(trace[2].p) > 0 ? 1 : -1) : 0;
            const bool lining = c.kind == CurveKind::conformal_undercoat || c.kind == CurveKind::posterior_undercoat;
            const U32 tier = lining                                             ? 0
                             : c.kind == CurveKind::crown_bridge                ? 1
                             : c.layer == MTG_LAYER_UNDERCOAT || m.depth < .39f ? 2
                             : c.layer == MTG_LAYER_HALO                        ? 4
                                                                                : 3;
            groups[{c.source_component, c.attachment_component, kind, c.updo_region, tie, bank, tier}].push_back(
                U32(members.size()));
            members.push_back(m);
        }
        for (auto &[owner, ids] : groups)
            partition(ids, std::get<6>(owner));
    }

    void partition(std::span<U32> ids, U32 tier) {
        // Median cuts on the widest section of the bundle separate diverging
        // tips even when their roots and endpoint chords nearly coincide.
        std::array<Vec3f, 9> mean{};
        for (auto id : ids)
            for (U32 i = 0; i < 9; ++i)
                mean[i] = mean[i] + members[id].trace[i] * (1.f / ids.size());
        auto axis = [](Vec3f p, int k) { return k == 0 ? p.x : k == 1 ? p.y : p.z; };
        int cut = 0;
        float variance = 0.f;
        for (int k = 0; k < 27; ++k) {
            float sum = 0.f;
            for (auto id : ids) {
                const float d = axis(members[id].trace[k / 3] - mean[k / 3], k % 3);
                sum += d * d;
            }
            if (sum > variance) {
                variance = sum;
                cut = k;
            }
        }
        if (ids.size() > 12 || (ids.size() > 2 && variance > .021f * R * R * ids.size())) {
            const auto n = ids.size() / 2;
            std::nth_element(ids.begin(), ids.begin() + n, ids.end(), [&](U32 a, U32 b) {
                const auto x = axis(members[a].trace[cut / 3], cut % 3), y = axis(members[b].trace[cut / 3], cut % 3);
                return x == y ? a < b : x < y;
            });
            partition(ids.first(n), tier);
            partition(ids.subspan(n), tier);
            return;
        }
        auto error = [&](U32 id) {
            float e = 0;
            for (int k = 0; k < 9; ++k) {
                const auto d = members[id].trace[k] - mean[k];
                e += dot(d, d);
            }
            return e;
        };
        const auto &m = members[*std::ranges::min_element(ids, {}, error)];
        const auto &c = g.draft.curves[m.id];
        auto kind = g.draft_kind(c);
        auto raw = g.evaluate(c);
        if (raw.size() < 3)
            return;
        auto arc = stations(raw);
        if (arc.back() < (kind == FeatureKind::ahoge ? .18f : .735f) * R)
            return;
        auto path = resample(raw, arc, 49);
        auto basis = frames(path);
        std::array<float, 9> widths{};
        for (U32 j = 0; j < 9; ++j) {
            std::vector<float> offsets;
            const auto &frame = basis[j * 6];
            for (auto id : ids)
                offsets.push_back(std::abs(dot(members[id].trace[j] - m.trace[j], frame.b)));
            widths[j] = quantile(offsets, .85f, 0.f);
        }
        for (U32 j = 0; j < path.size(); ++j) {
            auto &k = path[j];
            const float w = std::lerp(widths[j / 6], widths[std::min(8u, j / 6 + 1)], float(j % 6) / 6);
            k.width = std::clamp(.085f * R + .74f * w + k.width, .085f * R, .162f * R);
            const auto out = g.dye.outward(k.p);
            auto n = unit(k.n);
            if (dot(n, out) < 0.f)
                n = n * -1.f;
            k.n = unit(blend(n, out, .33f + .58f * smooth((k.p.z - head.z) / (.6f * R))));
        }
        Strand lock{c.pin, c.source_component, c.attachment_component, kind, std::move(path)};
        bundles.push_back({std::move(lock), tier, arc.back() / R, m.depth});
    }
};

// A bounded 3D sample of the complete input, including the inside of a
// returning wave. A strand can win a slot only as a unit. Its votes extend
// over its entire transverse footprint and stop at component boundaries.
struct BundleSupport {
    const SourceAnalysis &src;
    float R = src.cranial.skull_radius;
    Vec3f head = src.cranial.head_center;
    struct Witness {
        Vec3f p;
        float weight;
        FaceId face;
        ComponentId component;
    };
    std::vector<Witness> cloud;
    std::unordered_map<std::uint64_t, std::vector<U32>> buckets;
    std::array<int, 3> cell(Vec3f q) const {
        q = (q - head) * (1.f / (.17f * R));
        return {int(std::floor(q.x)), int(std::floor(q.y)), int(std::floor(q.z))};
    }
    explicit BundleSupport(const ExteriorDye &dye) : src(dye.src) {
        const auto step = std::max<size_t>(1, (src.faces.size() + 27999) / 28000);
        for (size_t f = 0; f < src.faces.size(); f += step) {
            const auto p = face_center(src.mesh, FaceId(f));
            const auto d = (p - head) * (1.f / R);
            // A peeled underside on a distant return curl is still part
            // of the lock. Only the anatomical cavity is a forbidden seed.
            const bool returning = src.faces[f].classification == FaceClass::cavity &&
                                   (std::abs(d.y) > 1.04f || d.x > .82f || d.z < -2.5f);
            const bool flank = src.faces[f].classification == FaceClass::exterior &&
                               (d.x > -.20f || std::abs(d.y) > .76f || d.z < -1.9f);
            if (!returning && !flank && !dye.hair(FaceId(f)))
                continue;
            const auto [x, y, z] = cell(p);
            buckets[ribbon_occupancy_key(x, y, z)].push_back(U32(cloud.size()));
            cloud.push_back({p, 1.f, FaceId(f), src.faces[f].component});
        }
    }
    template <class Fn> void near(Vec3f p, float reach, Fn visit) const {
        auto [i, j, k] = cell(p);
        const int r = int(std::ceil(reach / (.17f * R)));
        for (int x = i - r; x <= i + r; ++x)
            for (int y = j - r; y <= j + r; ++y)
                for (int z = k - r; z <= k + r; ++z) {
                    auto it = buckets.find(ribbon_occupancy_key(x, y, z));
                    if (it == buckets.end())
                        continue;
                    for (auto id : it->second) {
                        auto diff = cloud[id].p - p;
                        if (dot(diff, diff) < reach * reach)
                            visit(id, diff);
                    }
                }
    }
    void collect(StrandBundles::Bundle &b) const {
        auto &path = b.lock.path;
        for (U32 j = 0; j < path.size(); j += 2) {
            near(path[j].p, .165f * R, [&](U32 id, Vec3f) { b.footprint.push_back(id); });
        }
        std::ranges::sort(b.footprint);
        b.footprint.erase(std::unique(b.footprint.begin(), b.footprint.end()), b.footprint.end());
    }
    U32 committed{};
    void record(const OpenRibbonEmitter &emit) {
        while (committed < emit.out.cards.size()) {
            const auto &card = emit.out.cards[committed++];
            const auto v = std::span(emit.vertices).subspan(card.first_vertex, card.vertex_count);
            for (U32 j = 3; j < v.size(); j += 3) {
                const auto a = v[j - 2].position, b = v[j + 1].position;
                const auto along = b - a;
                const float q = dot(along, along);
                const float width = .5f * length(v[j + 2].position - v[j].position);
                const auto side = unit(v[j + 2].position - v[j].position);
                near((a + b) * .5f, .11f * R + width + .5f * length(along), [&](U32 id, Vec3f) {
                    auto d = cloud[id].p - a;
                    d = d - along * std::clamp(dot(along, d) / std::max(q, 1e-15f), 0.f, 1.f);
                    d = d - side * std::clamp(dot(side, d), -width, width);
                    cloud[id].weight =
                        std::min(cloud[id].weight, .02f + .98f * smooth((length(d) / R - .041f) / .038f));
                });
            }
        }
    }
    // Directional samples of the local clump field. Keep opposite flow
    // branches separate at folds. The trace and both trial wings can query
    // this field at arbitrary phase, independent of strand CV spacing.
    struct FlowSample {
        Vec3f p, t, n;
    };
    std::unordered_map<std::uint64_t, std::vector<FlowSample>> flow;
    void index(const StrandBundles &pool) {
        for (const auto &b : pool.bundles) {
            if (b.lock.feature == FeatureKind::ahoge || b.tier == 1)
                continue;
            const auto &a = b.lock.path;
            for (size_t j = 2; j + 2 < a.size(); j += 2) {
                auto [x, y, z] = cell(a[j].p);
                flow[ribbon_occupancy_key(x, y, z)].push_back({a[j].p, unit(a[j + 2].p - a[j - 2].p), a[j].n});
            }
        }
    }

    FlowSample frame(Vec3f p, Vec3f along, Vec3f n) const {
        auto [x, y, z] = cell(p);
        Vec3f sum{}, normal{};
        float wt = 0;
        for (int i = x - 1; i <= x + 1; ++i)
            for (int j = y - 1; j <= y + 1; ++j)
                for (int k = z - 1; k <= z + 1; ++k) {
                    auto it = flow.find(ribbon_occupancy_key(i, j, k));
                    if (it == flow.end())
                        continue;
                    for (const auto &v : it->second) {
                        const float q = dot(v.t, along);
                        const auto d = v.p - p;
                        const float w = std::max(0.f, 1.f - dot(d, d) / (.052f * R * R)) * smooth((q + .15f) / .85f);
                        sum = sum + v.t * w;
                        normal = normal + v.n * std::copysign(w, dot(v.n, n));
                        wt += w;
                    }
                }
        const auto t = unit(along * (.8f + .30f * wt) + sum);
        const auto orient = perpendicular(t, n * (1.f + .45f * wt) + normal);
        return {p, t, orient};
    }

    // Integrate in both directions from a supported interior station.
    // Residuals act transversely only. Never shorten a ribbon to a single
    // isolated triangle or let a fit jump over a gap between two lobes.
    Path trace(U32 seed) const {
        const auto p = cloud[seed].p;
        const auto d = p - head;
        auto initial = frame(p, {0, 0, -1}, unit({d.x, d.y, 0}));
        Path path{{p, initial.n, {}, .115f * R}};
        for (int sign : {-1, 1}) {
            auto f = initial;
            const auto owner = cloud[seed].component;
            for (int step = 1; step <= 17; ++step) {
                const auto mid = frame(f.p + f.t * (sign * .046f * R), f.t, f.n);
                const auto prediction = f.p + mid.t * (sign * .092f * R);
                Vec3f shift{};
                float mass = 0;
                near(prediction, .19f * R, [&](U32 i, Vec3f delta) {
                    if (cloud[i].component != owner && std::abs(dot(mid.n, delta)) > .13f * R)
                        return;
                    const auto r = delta * (1.f / R);
                    const float weight = std::max(0.f, 1.f - dot(r, r) / .035f) * (.15f + .85f * cloud[i].weight) *
                                         std::max(0.f, 1.f - std::abs(dot(mid.t, r)) / .14f);
                    shift = shift + delta * weight;
                    mass += weight;
                });
                if (mass < .015f)
                    break;
                shift = (shift - mid.t * dot(mid.t, shift)) * (.76f / (mass + .22f));
                f = frame(prediction + shift, mid.t, mid.n);
                if (f.p.z > head.z + .94f * R || solid_gap(src, f.p) < -.012f * R)
                    break;
                if (!has_exterior_within(src, f.p, .12f * R))
                    break;
                path.push_back({f.p, f.n, {}, .115f * R});
            }
            if (sign < 0)
                std::ranges::reverse(path);
        }
        if (path.size() < 11)
            return {};
        for (int i = 0; i < 3; ++i)
            fair(path, .46f);
        const auto basis = frames(path);
        for (size_t j = 0; j < path.size(); ++j) {
            auto &k = path[j];
            // A cut UV seam may split a physical lock across components.
            // Require local overlap along the transported section instead.
            const SurfaceFilter branch{};
            auto hit = nearest_exterior(src, k.p, .125f * R, branch);
            if (!hit)
                return {};
            k.p = blend(k.p, hit->position, .32f * smooth(hit->distance / (.09f * R)));
            // Measure each rail independently, then recenter the camber.
            float room[2]{};
            for (int side : {0, 1}) {
                float w = k.width;
                while (w > .025f * R &&
                       !has_exterior_within(src, k.p + basis[j].b * ((side * 2 - 1) * w), .105f * R, branch))
                    w *= .72f;
                room[side] = w;
            }
            k.p = k.p + basis[j].b * (.5f * (room[1] - room[0]));
            k.width = .5f * (room[0] + room[1]);
        }
        auto arc = stations(path);
        if (arc.back() < .91f * R)
            return {};
        for (size_t j = 0; j < path.size(); ++j) {
            const float u = arc[j] / arc.back();
            path[j].width *= (.60f + .40f * smooth(u / .17f)) * (1.f - .89f * smooth((u - .78f) / .22f));
        }
        return path;
    }
    void conform(Path &path, float reach) const {
        // Solve a smooth normal and lateral displacement for the entire
        // bundle. A few noisy triangles cannot redirect a single section.
        std::vector<Vec3f> shift(path.size());
        auto basis = frames(path);
        for (U32 j = 0; j < path.size(); ++j) {
            const auto p = path[j].p;
            if (p.z > head.z + .62f * R)
                continue;
            float total = 0.f;
            near(p, .31f * R, [&](U32 id, Vec3f d) {
                const float x = dot(d, basis[j].b), y = dot(d, basis[j].n), z = dot(d, basis[j].t);
                const float anchor = smooth(float(j) / (path.size() - 1));
                const float strength = reach * anchor;
                const float tangent = std::lerp(.115f, .19f, strength);
                const float weight = cloud[id].weight * std::max(0.f, 1.f - std::abs(z) / (tangent * R)) *
                                     std::lerp(1.f, 1.f / (.30f + dot(d, d) / (.012f * R * R)), strength);
                if (j + 1 == path.size())
                    shift[j] = shift[j] + basis[j].t * (strength * weight * std::max(0.f, z));
                shift[j] = shift[j] + (basis[j].n * y + basis[j].b * (.72f * x)) * weight;
                total += weight;
            });
            shift[j] = shift[j] * (1.f / (.45f + total));
        }
        for (int pass = 0; pass < 4; ++pass) {
            auto a = shift;
            for (U32 j = 1; j + 1 < shift.size(); ++j)
                shift[j] = (a[j - 1] + a[j] * 2.f + a[j + 1]) * .25f;
        }
        for (U32 j = 0; j < path.size(); ++j)
            path[j].p = path[j].p + shift[j] * .89f;
    }
};

// The chart is a ruled net, one per bank. The first boundary follows the
// part, the second a shoulder section. Measurements move the net along
// local transverse rays. In particular two stations above the same XY
// can occupy opposite sides of a returning lock.
struct BankSheet {
    const GuidePopulation &g;
    const CrestSurface &crest;
    const SourceAnalysis &src = g.src;
    const Vec3f head = src.cranial.head_center;
    const float R = g.radius;
    const int sign;
    static constexpr int lanes = 96, crown = 16, rows = 31;
    struct Node {
        Vec3f p{}, n{}, flow{};
        float density{}, room{};
    };
    std::vector<Node> net = std::vector<Node>((lanes + 1) * rows);
    Node &at(int i, int j) { return net[std::clamp(i, 0, lanes) * rows + std::clamp(j, 0, rows - 1)]; }
    const Node &at(int i, int j) const { return net[std::clamp(i, 0, lanes) * rows + std::clamp(j, 0, rows - 1)]; }

    // Accumulate line directions, not independent roll frames. Structural
    // stations and the smoothed followers vote in the same physical cells.
    struct Vote {
        Vec3f t{};
        float mass{};
    };
    std::unordered_map<std::uint64_t, Vote> field;
    static int bin(float v) { return int(std::round(v * 7.f)); }
    void vote(Vec3f a, Vec3f b, float weight) {
        auto d = b - a;
        const auto p = ((a + b) * .5f - head) * (1.f / R);
        if (p.z < -1.8f || length(d) < .0001f * R)
            return;
        if (p.z > .65f && sign * (g.banks.split ? g.banks.part.distance((a + b) * .5f) : p.y * R) < 0.f)
            return;
        auto &v = field[ribbon_occupancy_key(bin(p.x), bin(p.y), bin(p.z))];
        const float w = weight * std::min(.24f, length(d) / R);
        v.t = v.t + unit(d) * w;
        v.mass += w;
    }
    Vec3f direction(Vec3f p, Vec3f forward) const {
        p = (p - head) * (1.f / R);
        Vec3f sum{};
        float total = 0;
        for (int i = bin(p.x) - 1; i <= bin(p.x) + 1; ++i)
            for (int j = bin(p.y) - 1; j <= bin(p.y) + 1; ++j)
                for (int k = bin(p.z) - 1; k <= bin(p.z) + 1; ++k) {
                    auto it = field.find(ribbon_occupancy_key(i, j, k));
                    if (it == field.end())
                        continue;
                    const auto d = p * 7.f - Vec3f{float(i), float(j), float(k)};
                    const auto &vote = it->second;
                    float w = std::max(0.f, 3.2f - dot(d, d)) / (1.f + vote.mass);
                    if (dot(vote.t, forward) <= 0.f)
                        continue;
                    sum = sum + vote.t * w;
                    total += vote.mass * w;
                }
        return sum * (1.f / (total + .15f));
    }

    explicit BankSheet(const GuidePopulation &pop, const CrestSurface &surface, int side)
        : g(pop), crest(surface), sign(side) {
        for (auto id : g.ctx.locks.eligible) {
            const auto &path = g.ctx.locks.lanes[id].points;
            for (size_t i = 1; i < path.size(); ++i)
                vote(path[i - 1].position, path[i].position, 12.f);
        }
        for (const auto &c : g.draft.curves) {
            if (c.stem_routed || sculpted(g.draft_kind(c)))
                continue;
            const auto cv = g.controls(c);
            for (size_t i = std::max(c.scalp_gather_end, c.authored_shell_entry) + 1; i < cv.size(); ++i)
                vote(cv[i - 1].sample.position, cv[i].sample.position, 1.f);
        }
        // Sample the scan with a rotating orthographic section. Launch
        // positions form a line, not a collapsed pole. Continue the last
        // direction horizontally below the shoulder (undercuts allowed).
        for (int i = 0; i <= lanes; ++i) {
            const float u = float(i) / lanes, theta = u * .5f * circle;

            const float seam = .53f * (1.f - 2.f * u);
            float drift = 0.f;
            for (int j = 0; j < rows; ++j) {
                const float t = std::min(1.f, float(j) / crown), a = .25f * circle * t;
                const float open = std::sin(a), rise = std::cos(a);
                // Follow the opening around the temple. Change the section's
                // azimuth continuously, with zero turn at the root.
                const float turn =
                    crest.bounds.empty() ? 0.f : .49f * smooth((t - .14f) / .8f) * smooth(1.f - u / .36f);
                const float angle = theta + turn;
                const Vec3f out{std::cos(angle), sign * std::sin(angle), 0.f};
                const Vec3f along{-std::sin(angle), sign * std::cos(angle), 0.f};
                auto &q = at(i, j);
                const float x = std::lerp(seam, out.x * 1.12f, open);
                const float lip = g.banks.split ? (g.banks.part.at(head.x + x * R).y - head.y) / R : 0.f;
                const float z = .24f + (std::max(1.02f, src.cranial.head_radii.z / R) - .12f) * rise -
                                .12f * std::max(0, j - crown);
                const auto base = head + (Vec3f{x, lip * (1.f - open) + out.y * 1.12f * open, z} + along * drift) * R;
                const auto n = unit(out * open + Vec3f{0, 0, rise});
                const auto t0 = unit(out * rise - Vec3f{0, 0, open});
                const float reach = g.flow.has_updo_bun && out.x < .16f ? .55f : 1.13f;
                auto hit = ray_cast(src.mesh, src.exterior_bvh, base + n * (reach * R), n * -1.f, (reach + .42f) * R);
                q.p = base;
                q.n = n;
                if (hit && (hit->position.z - head.z) / R <= crest.limit) {
                    q.p = hit->position;
                    q.density = 1.f;
                } else if (j) {
                    q.p = at(i, j - 1).p + t0 * (.105f * R);
                }
                q.flow = direction(q.p, t0);
                const float edge = smooth(std::min(u, 1.f - u) * 8.f);
                drift = std::clamp(drift + .050f * dot(q.flow, along) * edge, -.20f, .20f);
            }
        }
        // Jacobi fairing in chart coordinates. Keep the broad ridges of
        // the scan, attenuate isolated spikes and across-bank phase noise.
        const auto measured = net;
        for (int step = 0; step < 10; ++step) {
            auto next = net;
            for (int i = 0; i <= lanes; ++i)
                for (int j = 0; j < rows; ++j) {
                    const auto &q = at(i, j);
                    auto &v = next[i * rows + j];
                    const auto &m = measured[i * rows + j];
                    auto p = q.p;
                    if (i && i < lanes)
                        p = p + ((at(i - 1, j).p + at(i + 1, j).p) * .5f - q.p) * .49f;
                    if (j && j + 1 < rows)
                        p = p + ((at(i, j - 1).p + at(i, j + 1).p) * .5f - q.p) * .43f;
                    const auto d = m.p - p;
                    const auto local = (m.p - head) * (1.f / R);
                    const bool arch =
                        (!g.flow.tail_ties.empty() && std::abs(local.y) > .75f && local.z > .75f) ||
                        (!crest.bounds.empty() && local.x > .46f && local.z > .77f && std::abs(local.y) < .55f);
                    if (arch && !crest.bounds.empty() && step >= 4)
                        p = blend(q.p, p, .16f);
                    const float restore = arch ? .18f : .10f;
                    const float step_limit = arch ? .012f : .005f;
                    v.p = p + d * (m.density * std::min(restore, step_limit * R / std::max(length(d), .0001f * R)));
                    if (j == 0) {
                        v.p.x = m.p.x;
                        v.p.y = m.p.y;
                    }
                }
            net.swap(next);
        }
        // A gathered fringe often has a second forward roll below the
        // forehead. The chart fairing averages it with the recessed sides.
        // Restore the measured forward displacement before deriving frames.
        if (g.flow.has_updo_bun) {
            for (int i = 0; i <= lanes; ++i)
                for (int j = 1; j < rows; ++j) {
                    auto &q = at(i, j);
                    const auto u = (q.p - head) * (1.f / R);
                    if (u.x < 1.05f || u.z > .93f)
                        continue;
                    const float weight = smooth((u.x - 1.05f) / .44f) * smooth((.93f - u.z) / .64f);
                    float sum = 0, mass = 0;
                    for (float dy : {-.085f, 0.f, .085f}) {
                        const auto start = q.p + Vec3f{1.05f, dy, 0.f} * R;
                        auto hit = ray_cast(src.mesh, src.exterior_bvh, start, {-1, 0, 0}, 1.42f * R);
                        if (!hit)
                            continue;
                        const float dx = (hit->position.x - q.p.x) / R;
                        if (std::abs(dx) > .47f)
                            continue;
                        sum += dx;
                        mass += 1;
                    }
                    if (mass > 0.f)
                        q.p.x += R * weight * std::clamp(sum / mass + .064f, 0.f, .21f);
                }
        }
        // Fit high-frequency height only where a top-down scan resolves a
        // real lip. Retain lateral ordering even through deep creases.
        for (int i = 0; i <= lanes; ++i)
            for (int j = 0; j <= crown; ++j) {
                auto &q = at(i, j);
                auto u = (q.p - head) * (1.f / R);
                const float h = crest.height(q.p);
                if (!g.flow.has_updo_bun && h > head.z + .73f * R && u.z > .69f && std::abs(h - q.p.z) < .49f * R) {
                    const float w = smooth((u.z - .69f) / .34f);
                    const float observed = crest.surface(q.p);
                    float target = h;
                    if (observed > .74f && crest.long_waves() && g.flow.tail_ties.empty()) {
                        const float groove = smooth((.42f - std::abs(u.y)) / .20f);
                        const int ix = std::clamp(80 + int(std::round(u.x * 60)), 0, CrestSurface::n - 1);
                        const float trough = smooth(1.f - std::abs(u.y - crest.valley[ix]) / .16f);
                        target -= R * groove * std::min(.142f, crest.relief[ix] * 1.55f) * trough;
                    }
                    q.p.z += w * std::clamp(target - q.p.z + .025f * R, -.21f * R, .22f * R);
                }
                if (g.flow.tail_ties.size() >= 2 && g.banks.split && u.z > .85f) {
                    const float distance = std::abs(g.banks.part.distance(q.p)) / R;
                    const float valley = smooth(1.f - distance / .30f) * smooth((u.z - .85f) / .34f);
                    const float surface = crest.surface(q.p);
                    if (surface > .75f)
                        q.p.z -= R * valley * std::clamp(u.z - surface + .036f, .0f, .09f);
                }
                if (u.x < -.31f && !g.flow.has_updo_bun && g.flow.tail_ties.empty()) {
                    const float rear = crest.rear(u);
                    if (rear < -.35f && std::abs(rear - u.x) < .52f) {
                        const float influence = smooth((-u.x - .31f) / .41f) * smooth((1.23f - u.z) / .31f);
                        const float support = crest.outside_radius(u);
                        const float gap = support - std::hypot(u.x, u.y);
                        q.p.x += R * influence * std::clamp(rear - u.x, -.30f, .05f) * .73f;
                        if (gap > 0 && gap < .54f)
                            q.p = q.p + unit(Vec3f{u.x, u.y, 0}) * (R * influence * gap * .60f);
                    }
                }
            }
        // A tie sits beyond a dip in each temple. Resolve the inboard
        // scalp separately so the high return cannot flatten the roof.
        if (g.flow.tail_ties.size() >= 2) {
            for (auto &q : net) {
                const auto u = (q.p - head) * (1.f / R);
                const float h = crest.surface(q.p);
                if (h < .73f || std::abs(u.z - h) > .38f)
                    continue;
                const float shoulder = smooth((std::abs(u.y) - .27f) / .45f);
                const float gain = smooth((u.z - .70f) / .27f) * smooth((1.22f - std::abs(u.y)) / .26f);
                q.p.z += R * gain * std::clamp(h - u.z - .016f * shoulder, -.16f, .056f);
            }
        }
        for (int pass = 0; pass < 2; ++pass) {
            auto copy = net;
            for (int i = 1; i < lanes; ++i)
                for (int j = 0; j < crown; ++j) {
                    auto &q = copy[i * rows + j];
                    q.p.z += .36f * ((at(i - 1, j).p.z + at(i + 1, j).p.z) * .5f - q.p.z);
                    if (j)
                        q.p.z += .25f * ((at(i, j - 1).p.z + at(i, j + 1).p.z) * .5f - q.p.z);
                }
            net.swap(copy);
        }
        for (int i = 0; i <= lanes; ++i)
            for (int j = 0; j < rows; ++j) {
                auto &q = at(i, j);
                const auto t = unit(at(i, j + 1).p - at(i, j - 1).p);
                const auto b = at(i + 3, j).p - at(i - 3, j).p;
                const auto local = unit(cross(b, t)) * (-float(sign));
                q.n = unit(blend(q.n, local, .52f * smooth(dot(q.n, local) / .65f)));
                const auto free = outside(src, q.p, src.frame.canonical_mm(g.ctx.solve.head_clearance_mm) + .032f * R);
                q.p = free;
                q.room = std::clamp(solid_gap(src, q.p) / R - .037f, .0f, .56f);
                if (auto hit = ray_cast(src.scalp.mesh, src.scalp.bvh, q.p + q.n * (.23f * R), q.n * -1.f, .82f * R)) {
                    float free_depth = dot(q.p - hit->position, q.n) / R;
                    if (free_depth < .062f)
                        q.p = q.p + q.n * ((.062f - free_depth) * R);
                    q.room = std::min(q.room, std::max(.025f, free_depth - .038f));
                }
            }
        if (crest.long_waves() && g.flow.tail_ties.empty()) {
            const float shallow = crest.shallow();
            for (int i = 0; i <= lanes; ++i)
                for (int j = 0; j <= crown + 1; ++j) {
                    auto &q = at(i, j);
                    auto v = (q.p - head) * (1.f / R);
                    const float a = std::abs(v.y);
                    const float side = smooth((a - .21f) / .25f);
                    const float high = smooth((v.z - .68f) / .32f);
                    const float local = crest.surface(q.p);
                    if (local > .74f && std::abs(local - v.z) < .34f)
                        q.p.z += R * shallow * high * side * std::clamp(local - v.z - .035f, -.082f, .02f);
                    if (v.x < -.28f) {
                        const float radius = std::hypot(v.x, v.y);
                        const float residual = crest.outside_radius(v) - radius;
                        const float strength = smooth((-v.x - .28f) / .37f) * smooth((1.26f - v.z) / .32f);
                        if (residual > 0 && residual < .47f)
                            q.p = q.p + unit(Vec3f{v.x, v.y, 0}) *
                                            (strength * R * std::min(.175f, residual) * (.75f - .65f * shallow));
                    }
                }
        }
        if (!crest.bounds.empty()) {
            for (auto &q : net)
                q.p = crest.constrain(q.p);
        }
        for (int step = 0; step < 9; ++step) {
            auto copy = net;
            for (int i = 0; i <= lanes; ++i)
                for (int j = 0; j < rows; ++j) {
                    auto &q = copy[i * rows + j];
                    q.n = unit(q.n * 2.f + at(i - 1, j).n + at(i + 1, j).n + at(i, j - 1).n + at(i, j + 1).n);
                    q.room =
                        (q.room * 2.f + at(i - 1, j).room + at(i + 1, j).room + at(i, j - 1).room + at(i, j + 1).room) /
                        6.f;
                }
            net.swap(copy);
        }
    }
    Node sample(float lane, float row) const {
        const int i = int(std::floor(lane)), j = int(row);
        const auto mix = [](const Node &a, const Node &b, float u) {
            return Node{blend(a.p, b.p, u), unit(blend(a.n, b.n, u)), blend(a.flow, b.flow, u),
                        std::lerp(a.density, b.density, u), std::lerp(a.room, b.room, u)};
        };
        return mix(mix(at(i, j), at(i + 1, j), lane - i), mix(at(i, j + 1), at(i + 1, j + 1), lane - i), row - j);
    }
};

// Ray queries must see the final settled rails, including underlayers.
struct RibbonSurface {
    CanonicalMesh mesh;
    TriangleBvh bvh;
    explicit RibbonSurface(const OpenRibbonEmitter &emit) {
        for (const auto &v : emit.vertices)
            mesh.vertices.push_back(v.position);
        const auto &indices = emit.out.indices;
        for (size_t i = 0; i < indices.size(); i += 3)
            mesh.triangles.push_back({VertexId(indices[i]), VertexId(indices[i + 1]), VertexId(indices[i + 2])});
        std::vector<FaceId> faces(mesh.triangles.size());
        std::iota(faces.begin(), faces.end(), 0);
        bvh = build_sah_bvh(mesh, faces);
    }
};

struct BundlePlanner {
    const FeatureGeometry &e;
    OpenRibbonEmitter &emit;
    const GuidePopulation &g = e.g;
    const SourceAnalysis &src = g.src;
    const FlowAndFeatures &flow = g.flow;
    float R = e.R;
    const Vec3f head = src.cranial.head_center;
    float lod = std::sqrt(float(budget(g.ctx)) / card_v2_triangle_ceiling);
    bool compact = budget(g.ctx) < 11000;
    bool gathered_sides{};
    static constexpr float pi = .5f * circle;
    enum class Fit { clear, scalp, split, fold };

    // Test all four triangles of each quad. This checks the sign of the
    // projected chart Jacobian at all corners, including both diagonals.
    Fit certify(const PlannedRibbon &p, U32 &span, bool underpass = false) const {
        Vec3f prev{}, tangent{}, side{};
        for (U32 i = 0; i < p.rows.size(); ++i) {
            const auto &v = p.rows[i].position;
            const auto across = unit(v[p.columns - 1] - v[0]);
            Vec3f center{};
            for (U32 c = 0; c < p.columns; ++c)
                center = center + v[c] * (1.f / p.columns);
            if (i) {
                span = i - 1;
                const auto &a = p.rows[span].position;
                const auto along = unit(center - prev);
                if (length(center - prev) <= .00025f * R || dot(side, across) <= .12f ||
                    (i > 1 && dot(tangent, along) < .24f))
                    return Fit::fold;
                if (!underpass && !g.banks.clear_span(p.rows[span], p.rows[i], p.columns))
                    return Fit::split;
                for (U32 c = 0; c + 1 < p.columns; ++c) {
                    const auto q = a[c], r = a[c + 1], w = v[c + 1], z = v[c];
                    const auto n = unit(p.normals[span][c] + p.normals[i][c]);
                    const auto forward = [&](Vec3f x, Vec3f y, Vec3f h) {
                        const auto face = cross(y - x, h - x);
                        return dot(face, n) > std::max(1e-8f * R * R, .035f * length(face));
                    };
                    if (!forward(q, r, w) || !forward(q, w, z) || !forward(q, r, z) || !forward(r, w, z))
                        return Fit::fold;
                    if (!clear_triangle(src, q, r, w, emit.margin) || !clear_triangle(src, q, w, z, emit.margin) ||
                        !clear_triangle(src, q, r, z, emit.margin) || !clear_triangle(src, r, w, z, emit.margin))
                        return Fit::scalp;
                }
                tangent = along;
            }
            prev = center;
            side = across;
        }
        return Fit::clear;
    }

    void parameterize(PlannedRibbon &p) const {
        auto &path = p.strand.path;
        path.clear();
        for (const auto &row : p.rows) {
            // Match the settled centre used for sparse station selection.
            Vec3f offsets{};
            for (U32 c = 1; c < p.columns; ++c)
                offsets = offsets + (row.position[c] - row.position[0]);
            path.push_back({row.position[0] + offsets * (1.f / p.columns), {}, row.color});
        }
        p.arc = stations(path);
        const float length = p.arc.back();
        const bool backing = layer_rank(p.role) < 2;
        const float start = p.recessed ? 0.f : backing ? .14f : p.role == AH_CARD_LAYER_BODY ? .115f : .028f;
        const float end = p.buried ? .765f : backing ? .89f : 1.f;
        for (auto &a : p.arc)
            a = std::lerp(start, end, a / length);
    }
    std::vector<PlannedRibbon> plait_cores;
    std::vector<std::pair<U32, int>> plait_lobes;
    void hanging(const PlaitAxis &axis) {
        // The feature graph marks the inside of a crossing. Refit the
        // horizontal silhouette to both sides of the original skin. This
        // includes the outward half which can belong to a different mesh
        // island from the graph anchor.
        auto a = axis.stations;
        const int end = int(axis.hem);
        if (end < 2)
            return;
        std::vector<std::vector<float>> xs(end + 1), ys(end + 1);
        for (auto p : src.mesh.vertices) {
            if (p.z > a.front().center.z + .10f * R || p.z < a[end].center.z - .10f * R)
                continue;
            for (int j = 0; j <= end; ++j) {
                const auto d = (p - a[j].center) * (1.f / R);
                if (std::abs(d.z) < .073f && std::hypot(d.x, d.y) < .435f) {
                    xs[j].push_back(p.x);
                    ys[j].push_back(p.y);
                }
            }
        }
        for (int j = 0; j <= end; ++j) {
            if (xs[j].size() < 10)
                continue;
            const float x0 = quantile(xs[j], .036f, 0), x1 = quantile(xs[j], .964f, 0);
            const float y0 = quantile(ys[j], .036f, 0), y1 = quantile(ys[j], .964f, 0);
            auto &q = a[j];
            const auto mid = Vec3f{.5f * (x0 + x1), .5f * (y0 + y1), q.center.z};
            q.center = blend(q.center, mid, .85f);
            q.radius = std::lerp(q.radius, .26f * (x1 - x0 + y1 - y0), .80f);
        }
        for (int it = 0; it < 2; ++it) {
            const auto raw = a;
            for (int j = 1; j < end; ++j) {
                a[j].center = blend(raw[j].center, (raw[j - 1].center + raw[j + 1].center) * .5f, .6f);
                a[j].radius = .5f * raw[j].radius + .25f * (raw[j - 1].radius + raw[j + 1].radius);
            }
        }
        auto root = e.anchor(a.front().center, FeatureKind::braid_lobe, src.faces[axis.anchor].component);
        root.plait = axis.anchor;
        auto sample = [&](float t) {
            t = std::clamp(t, 0.f, float(a.size() - 1));
            int j = std::min(int(t), int(a.size()) - 2);
            float u = t - j;
            auto q = a[j + (u > .5f)];
            q.center = blend(a[j].center, a[j + 1].center, u);
            q.radius = std::lerp(a[j].radius, a[j + 1].radius, u);
            return q;
        };
        // Non-maximum suppression of neighboring peak witnesses, followed by
        // a measured minimum-radius cut between each adjacent pair of lobes.
        std::vector<int> peaks;
        for (int j = 0; j <= end; ++j) {
            const auto &raw = axis.stations;
            if (!raw[j].peak && !(j && j < end && raw[j].radius > 1.07f * std::max(raw[j - 1].radius, raw[j + 1].radius)))
                continue;
            if (!peaks.empty() && j - peaks.back() < 3) {
                if ((a[j].peak && !a[peaks.back()].peak) || raw[j].radius > raw[peaks.back()].radius)
                    peaks.back() = j;
            } else
                peaks.push_back(j);
        }
        std::vector<int> cuts{0};
        for (std::size_t j = 1; j < peaks.size(); ++j) {
            int k = peaks[j - 1] + 1;
            for (int i = k + 1; i < peaks[j]; ++i)
                if (axis.stations[i].radius < axis.stations[k].radius)
                    k = i;
            cuts.push_back(k);
        }
        cuts.push_back(end);
        for (std::size_t j = 1; j < cuts.size(); ++j)
            while (cuts[j] - cuts[j - 1] > 6)
                cuts.insert(cuts.begin() + j, cuts[j - 1] + 4);
        // Each radius minimum is a shared waist. Sweep the two sides of the
        // overpass in opposite directions, with matching angular stations at
        // the joins. A pair of lobes fits on a single bound strip. This avoids
        // the exposed ends and the hollow middle of independently culled plies.
        const int lobes = int(cuts.size()) - 1;
        const int lanes = compact ? 4 : 6;
        const float pitch = circle / lanes;
        const float azimuth = std::atan2(a.front().center.y - head.y, head.x - a.front().center.x);
        for (int first = 0; first < lobes; first += 2) {
            const int last = std::min(first + 2, lobes);
            const int steps = compact ? 12 : 20;
            for (int lane = 0; lane < lanes; ++lane) {
                PlannedRibbon patch;
                patch.columns = 3;
                patch.role = AH_CARD_LAYER_BODY;
                patch.buried = true;
                patch.strand = root;
                patch.strand.course = true;
                patch.tile = card_v2_tile_for_lock(g.ctx, patch.role, U32(emit.courses.size()));
                for (int j = 0; j < cuts[first]; ++j)
                    patch.strand.continuation.push_back(a[j].center);
                std::vector<int> sections;
                for (int j = 0; j <= steps; ++j) {
                    const float u = std::lerp(float(first), float(last), float(j) / steps);
                    const int k = std::min(int(u), lobes - 1);
                    const float f = u - k, turn = k % 2 ? -1.f : 1.f;
                    const float t = std::lerp(float(cuts[k]), float(cuts[k + 1]), f);
                    const auto q = sample(t);
                    const float belly = std::sin(pi * std::pow(f, 1.14f));
                    const float phase = -.65f * turn * std::cos(pi * f);
                    const float waist = std::lerp(a[cuts[k]].radius, a[cuts[k + 1]].radius, f);
                    const float radius = std::lerp(q.radius, waist, .23f);
                    auto &v = patch.rows.emplace_back();
                    auto &n = patch.normals.emplace_back();
                    for (int c = 0; c < 3; ++c) {
                        // Positive across points clockwise down the axis.
                        const float angle = azimuth + phase - (lane + (c - 1) * .499f) * pitch;
                        const auto radial = Vec3f{std::cos(angle), std::sin(angle), 0};
                        const float face = angle - azimuth;
                        const float ridge = .071f * std::cos(3.f * face + turn * pi * f);
                        const float pear = .812f + belly * (.245f + ridge);
                        const float bevel = c == 1 ? .052f : -.052f;
                        const float drop = .235f * radius * std::cos(2.f * face);
                        v.position[c] = q.center + radial * (radius * (pear + bevel)) - Vec3f{0, 0, drop};
                        n[c] = radial;
                    }
                    v.color = e.tint(v.position[1], q.support);
                    // A crossing is recessed on both sides of a waist. Let
                    // the light recover across the advancing, oblique lobe.
                    const float light = .52f + .60f * smooth(belly / .89f);
                    for (int channel = 0; channel < 3; ++channel)
                        v.color[channel] *= light;
                    sections.push_back(q.section);
                }
                U32 bad{};
                if (certify(patch, bad, true) != Fit::clear)
                    continue;
                parameterize(patch);
                for (int j = 0; j <= steps; ++j)
                    patch.strand.path[j].braid = sections[j];
                if (emit.emit_planned_ribbon(patch) && !compact)
                    plait_lobes.emplace_back(U32(emit.courses.size() - 1), last - first);
            }
        }
        // Carry a recessed, uninterrupted core through the joins. Its
        // motion samples use the same measured section labels as the skin.
        if (!compact)
            for (int side = 0; side < 3; ++side) {
                auto ply = root;
                ply.course = ply.feature_fit = true;
                for (int j = 0; j <= 40; ++j) {
                    const auto q = sample(end * j / 40.f);
                    const float theta = azimuth + circle * side / 3.f + .42f * std::sin(j * pi * lobes / 40.f);
                    const auto n = Vec3f{std::cos(theta), std::sin(theta), 0};
                    const auto p = q.center + n * (.39f * q.radius);
                    ply.path.push_back({p, n, e.tint(p, q.support), .40f * q.radius, q.section});
                }
                emit.emit(std::move(ply), AH_CARD_LAYER_BODY);
            }

        // Keep the core behind the lobes, including at the narrowest waist.
        // No uninterrupted outer ribbon may run from nape to tie.
        if (!compact && lobes >= 3) {
            PlannedRibbon braid;
            braid.columns = 3;
            braid.role = AH_CARD_LAYER_LINING;
            braid.buried = true;
            braid.strand = root;
            braid.strand.course = true;
            braid.tile = card_v2_tile_for_lock(g.ctx, braid.role, 347);
            std::vector<int> sections;
            for (int j = 0; j <= 20; ++j) {
                const float u = j / 20.f;
                const auto q = sample(u * end);
                const float phase = azimuth + .24f * circle * lobes * u;
                const Vec3f radial{std::cos(phase), std::sin(phase), 0};
                const Vec3f across{radial.y, -radial.x, 0};
                auto &row = braid.rows.emplace_back();
                auto &normal = braid.normals.emplace_back();
                for (int k = 0; k < 3; ++k) {
                    const float half = .34f * q.radius;
                    row.position[k] = q.center + (across * float(k - 1) + radial * (k == 1 ? .12f : -.08f)) * half;
                    normal[k] = radial;
                }
                row.color = e.tint(q.center, q.support);
                sections.push_back(q.section);
            }
            U32 bad{};
            if (certify(braid, bad, true) == Fit::clear) {
                parameterize(braid);
                for (int j = 0; j <= 20; ++j)
                    braid.strand.path[j].braid = sections[j];
                plait_cores.push_back(std::move(braid));
            }
        }
        if (a.size() <= axis.hem + 1)
            return;
        for (int i = 0; i < lanes + 4; ++i) {
            auto tuft = root;
            for (int j = 0; j + 1 < end; ++j)
                tuft.continuation.push_back(a[j].center);
            for (int j = 0; j <= 24; ++j) {
                float u = j / 24.f, t = std::lerp(float(end) - 1.f, float(a.size() - 1) - .23f * (i % 5), u);
                auto q = sample(t);
                const auto neck = a[end].center - axis.stations[end].center;
                if (t > end)
                    q.center = q.center + neck * (1.f - smooth(u));
                float angle = circle * i / (lanes + 4) + u * .52f;
                Vec3f radial{std::cos(angle), std::sin(angle), 0};
                // Spread the released fibres over the whole section. One
                // central lock continues through the hollow of the tie.
                const float spread = i == 2 ? .085f : (i % 3 == 1 ? .85f : .49f) + .16f * std::sin(u * 3.f);
                auto p = q.center + radial * (q.radius * spread);
                tuft.path.push_back({p, radial, e.tint(p, q.support),
                                     q.radius * .37f * (1 - .94f * smooth((u - .46f) / .54f)), q.section});
            }
            for (int pass = 0; pass < 5; ++pass)
                fair(tuft.path, .7f);
            emit.emit(std::move(tuft), AH_CARD_LAYER_BODY);
        }
    }
    void mounted() {
        std::map<ComponentId, std::vector<Vec3f>> group;
        for (FaceId i = 0; i < int(src.faces.size()); ++i) {
            auto id = src.faces[i].component;
            if (!flow.relief_lobe(id))
                continue;
            // The measured hanging axis owns its lumen. Mounted relief is
            // reserved for independent scalp-bound lobes.
            const auto owner = flow.plait_by_face.empty() ? invalid_id : flow.plait_by_face[i];
            const int section = flow.braids.section_by_face.empty() ? invalid_id : flow.braids.section_by_face[i];
            if (std::ranges::any_of(e.axes, [&](const auto &axis) {
                    return (owner >= 0 && axis.anchor == owner) ||
                           (section >= 0 && std::ranges::any_of(axis.stations, [&](const auto &station) {
                                return station.section == section;
                            }));
                }))
                continue;
            group[id].push_back(face_center(src.mesh, i));
        }
        // A relief island is a single oblique crossing. Pooling the islands
        // into one temple spline loses their alternating principal axes.
        for (auto &[id, cloud] : group) {
            if (cloud.size() < 8)
                continue;
            auto axis = unit(flow.relief_axes[id]);
            Vec3f center{};
            for (auto p : cloud)
                center = center + p * (1.f / cloud.size());
            if (axis.z > 0.f)
                axis = axis * -1.f;
            const auto n = perpendicular(axis, dome_normal(src.cranial, center));
            const auto b = cross(axis, n);
            std::vector<float> axial, side, depth;
            for (auto p : cloud) {
                const auto d = p - center;
                axial.push_back(dot(d, axis));
                side.push_back(std::abs(dot(d, b)));
                depth.push_back(std::abs(dot(d, n)));
            }
            const float lo = quantile(axial, .01f, 0), hi = quantile(axial, .99f, 0);
            const float width = std::max(.027f * R, quantile(side, .94f, 0)), rise = quantile(depth, .91f, 0);
            if (hi - lo < .16f * R)
                continue;
            auto root = e.anchor(center + axis * lo, FeatureKind::braid_lobe, id);
            root.course = root.feature_fit = true;
            for (float lane : {0.f, -.61f, .61f}) {
                if (compact && lane != 0.f)
                    break;
                auto patch = root;
                for (int i = 0; i <= 16; ++i) {
                    const float u = i / 16.f, belly = std::sin(pi * u);
                    const auto p = center + axis * std::lerp(lo, hi, u) + b * (lane * width * (.64f + .35f * belly)) +
                                   n * (rise * (1.04f - .48f * std::abs(lane)) * belly + (.014f + .028f * belly) * R);
                    const float span = width * (lane == 0 ? .63f : .44f) * (.62f + .46f * belly);
                    patch.path.push_back({p, unit(n + b * lane), e.tint(p), span});
                }
                emit.emit(std::move(patch), AH_CARD_LAYER_BODY);
            }
        }

        // Carry the last temple crossing up behind the ear into the
        // measured gather. These two turns sit under the meridional coils.
        if (!flow.has_updo_bun || group.empty())
            return;
        const float side = std::copysign(1.f, flow.updo_gather.y - head.y);
        Vec3f entry{};
        float distance = INFINITY;
        for (const auto &p : emit.courses) {
            if (p.strand.feature != FeatureKind::braid_lobe || p.strand.plait >= 0)
                continue;
            for (auto &row : p.rows) {
                const auto q = (row.position[1] - head) * (1.f / R);
                if (q.z < -.65f || q.z > .08f || side * q.y < .68f || q.x > distance)
                    continue;
                distance = q.x;
                entry = row.position[1];
            }
        }
        if (!std::isfinite(distance))
            return;
        for (float lane : {0.f, -.115f, .115f}) {
            auto arc = e.anchor(entry, FeatureKind::braid_lobe);
            arc.feature_fit = arc.course = true;
            for (int i = 0; i <= 24; ++i) {
                const float t = i / 24.f, bow = std::sin(pi * t);
                auto p = blend(entry, flow.updo_gather, t);
                p = p + Vec3f{lane - .24f * bow, side * (.12f * bow - .38f * lane), 0.f} * R;
                const auto n = dome_normal(src.cranial, p);
                arc.path.push_back({p, n, e.tint(p), R * (.051f + .039f * bow)});
            }
            emit.emit(std::move(arc), AH_CARD_LAYER_BODY);
        }
    }
    void bun() {
        if (!flow.has_updo_bun)
            return;
        const auto peak = flow.updo_center;
        const float reach = flow.updo_coil_reach;
        std::vector<float> xs, ys, zs;
        for (auto &q : src.exterior_cloud.samples) {
            auto d = q.position - peak;
            if (std::hypot(d.x, d.y) > reach || d.z < -1.18f * reach || d.z > reach ||
                flow.relief_lobe(src.faces[q.ref.face].component))
                continue;
            xs.push_back(q.position.x);
            ys.push_back(q.position.y);
            zs.push_back(q.position.z);
        }
        if (xs.empty())
            return;
        auto extent = [&](auto &v) { return std::pair{quantile(v, .025f, 0), quantile(v, .985f, 0)}; };
        auto [x0, x1] = extent(xs);
        auto [y0, y1] = extent(ys);
        auto [z0, z1] = extent(zs);
        Vec3f center{.5f * (x0 + x1), .5f * (y0 + y1), .5f * (z0 + z1)};
        Vec3f r{.51f * (x1 - x0), .51f * (y1 - y0), .51f * (z1 - z0)};
        if (std::min({r.x, r.y, r.z}) < .055f * R)
            return;
        auto root = e.anchor(flow.updo_gather, FeatureKind::updo_coil);
        root.course = true;

        // In gather space the measured coil is a local volume, independent
        // of the scalp ray. Cross the dense courses under the spiral and
        // bury both ends of every sector inside its two neighbours.
        auto pole = unit(peak - flow.updo_gather);
        if (length(pole) < .9f)
            pole = unit(center - head);
        if (length(pole) < .9f)
            return;
        const auto lateral = perpendicular(pole, {0, 1, 0});
        const auto transform = [&](Vec3f v) { return Vec3f{r.x * v.x, r.y * v.y, r.z * v.z}; };
        const auto low = center - transform(pole);
        center = center + (outside(src, low, emit.margin + .024f * R) - low);
        const float coil_radius = std::max({r.x, r.y, r.z});
        const int bands = std::clamp(int(std::lround(15.f * coil_radius / R)), 9, 11);
        for (int layer = 0; layer < (compact ? 1 : 3); ++layer) {
            emit.foundation_budget = budget(g.ctx) * 30 / 100;
            const bool outer = layer == 0;
            const U32 role = outer ? AH_CARD_LAYER_BODY : AH_CARD_LAYER_BASE;
            const float rotate = outer ? 0.f : layer == 1 ? .83f : -1.08f;
            const auto axis = lateral * std::cos(rotate) + cross(pole, lateral) * std::sin(rotate);
            const auto across = cross(pole, axis);
            const int n = outer ? bands : layer == 1 ? bands - 2 : 6;
            const float pitch = pi / n;
            const float radius = outer ? 1.012f : layer == 1 ? .829f : .66f;
            for (int i = 0; i < n; ++i) {
                const float latitude = (i + .5f - .5f * n) * pitch;
                // Short cross-grain arches fill the core between the two
                // longer, overlapping winding courses.
                const bool core = layer == 2;
                const float sweep = (compact ? 202.f : core ? 104.f : 160.f + 9.f * std::cos(latitude)) * pi / 180.f;
                const U32 steps = core ? 11u : U32(std::clamp(int(std::ceil(16.f + 4.f * std::cos(latitude))), 16, 20));
                const int arcs = compact ? 2 : core ? 5 : 3;
                for (int part = 0; part < arcs; ++part) {
                    const float start = circle * part / arcs + .57f * layer + .33f * i;
                    for (float feather : {.85f, .72f, .62f}) {
                        PlannedRibbon p;
                        p.role = role;
                        p.columns = 3;
                        p.buried = true;
                        p.strand = root;
                        p.strand.continuation.push_back(flow.updo_gather);
                        for (U32 j = 0; j <= steps; ++j) {
                            const float u = float(j) / steps;
                            const float theta = start + sweep * u;
                            const float open = smooth(std::min(u, 1.f - u) / .21f);
                            auto &row = p.rows.emplace_back();
                            auto &normal = p.normals.emplace_back();
                            for (U32 c = 0; c < 3; ++c) {
                                const float lat = std::clamp(latitude + (float(c) - 1.f) * feather * pitch,
                                                             -.5f * pi + .024f, .5f * pi - .024f);
                                const auto local = axis * std::sin(lat) +
                                                   (pole * std::cos(theta) + across * std::sin(theta)) * std::cos(lat);
                                const float z = dot(local, pole);
                                const float twist = (outer ? .54f : core ? .12f : -.25f) * z;
                                const auto tangent = local - pole * z;
                                const auto v =
                                    pole * z + tangent * std::cos(twist) + cross(pole, tangent) * std::sin(twist);
                                const float tuck = (core ? .009f : .022f) * (1.f - open) * std::cos(latitude);
                                const float roll = (i % 2 ? .027f : -.027f) + (c == 1 ? .008f : -.008f)
                                                     + ((part % 2 ? .016f : -.016f));
                                row.position[c] = center + transform(v) * (radius + roll - tuck);
                                normal[c] = unit({v.x / r.x, v.y / r.y, v.z / r.z});
                            }
                            row.color = e.tint(row.position[1]);
                        }
                        U32 span{};
                        if (certify(p, span) != Fit::clear)
                            continue;
                        parameterize(p);
                        p.tile = card_v2_tile_for_lock(g.ctx, role, 713 + U32(i * arcs + part));
                        if (emit.emit_planned_ribbon(p))
                            break;
                    }
                }
            }
        }
    }
    // Short half-twins can have a pinched saddle without an annular
    // accessory. Detect a dip and outward rebound independently on both
    // transverse roof profiles, and require a measured returning limb.
    bool half_twins() {
        if (compact || flow.has_updo_bun || !flow.tail_ties.empty())
            return false;
        std::array<std::array<Vec3f, 31>, 2> roof{};
        std::array<int, 2> neck{}, peak{};
        for (int s = 0; s < 2; ++s) {
            auto &strip = roof[s];
            for (auto p : src.mesh.vertices) {
                auto q = (p - head) * (1.f / R);
                const int i = int(std::round((q.y * (2 * s - 1) - .64f) / .05f));
                if (i >= 0 && i < 31 && q.x < .58f && q.z > strip[i].z)
                    strip[i] = q;
            }
            float lift = 0;
            for (int i = 4; i < 14; ++i)
                for (int j = i + 3; j < 22; ++j) {
                    const float d = strip[j].z - strip[i].z;
                    if (d > lift && strip[i].z > .75f && strip[0].z > strip[i].z + .10f &&
                        strip[j].z > strip[j + 6].z + .06f) {
                        lift = d;
                        neck[s] = i;
                        peak[s] = j;
                    }
                }
            if (lift < .025f)
                return false;
        }
        for (int s = 0; s < 2; ++s) {
            const auto &strip = roof[s];
            const float sign = float(2 * s - 1);
            // The high ridge and the lateral extremum occur at different
            // depths. Join them with a transported, rounded fan, without
            // switching between unrelated extrema at every sample.
            const auto saddle = strip[neck[s]], apex = strip[peak[s]];
            std::vector<float> x, y, z;
            for (auto p : src.mesh.vertices) {
                const auto q = (p - head) * (1.f / R);
                if (q.y * sign < std::abs(apex.y) + .16f || q.z < .12f || q.z > apex.z || q.x > .25f)
                    continue;
                x.push_back(q.x);
                y.push_back(q.y * sign);
                z.push_back(q.z);
            }
            const float outer = quantile(y, .985f, std::abs(apex.y) + .42f);
            const float low = quantile(z, .04f, .16f), high = apex.z;
            const float mid = .5f * (low + high);
            const float depth = quantile(x, .52f, apex.x);
            const float spread = .5f * (quantile(x, .94f, depth + .35f) - quantile(x, .06f, depth - .35f));
            const float tie = std::abs(saddle.y);
            for (int lane : {1, -1, 2, -2, 3, -3, 4, -4, 0}) {
                const float f = .24f * lane;
                Path path;
                for (int j = 0; j <= 40; ++j) {
                    const float t = j / 40.f;
                    const float angle = std::lerp(-.92f, 2.77f + .19f * f, t);
                    const float fan = smooth(t / .48f);
                    const float radius = 1.f - .23f * f * f;
                    const float reach = (outer - tie) / (1.f + std::sin(.92f));
                    const float lateral = tie + reach * (std::sin(.92f) + radius * std::sin(angle));
                    const float height =
                        mid + .5f * (high - low) * radius * std::cos(angle) + .115f * (1.f - smooth(t / .30f));
                    const float offset = std::lerp(saddle.x, depth + spread * f, fan);
                    Vec3f q{offset, sign * lateral, height};
                    const auto normal = unit(Vec3f{f * fan, sign * std::sin(angle), std::cos(angle)});
                    auto p = head + q * R;
                    if (auto h = nearest_exterior(src, p, .38f * R, {}))
                        p = blend(p, h->position, .72f);
                    const float width = (.054f + .053f * fan) * (1.f - .85f * smooth((t - .74f) / .26f));
                    path.push_back({p, normal, {}, width * R});
                }
                for (int pass = 0; pass < 4; ++pass)
                    fair(path, .54f);
                const auto root = path.front();
                Path bridge;
                for (int i = 0; i < 12; ++i) {
                    const float t = i / 12.f;
                    const auto q = blend(head + Vec3f{-.18f, .25f * sign, 0} * R, root.p, t);
                    const auto h =
                        ray_cast(src.mesh, src.exterior_bvh, {q.x, q.y, head.z + 2.5f * R}, {0, 0, -1}, 2.f * R);
                    if (h)
                        bridge.push_back(
                            {h->position - Vec3f{0, 0, .075f * R}, unit({0, sign * t * .56f, 1}), {}, .072f * R});
                }
                path.insert(path.begin(), bridge.begin(), bridge.end());
                for (int i = 0; i < 4; ++i)
                    fair(path, .59f);
                auto lock = e.anchor(path.front().p, FeatureKind::decorative_curl);
                lock.feature_fit = true;
                lock.path = std::move(path);
                emit.emit(std::move(lock), AH_CARD_LAYER_BODY);
            }
        }
        return true;
    }
    void collars() {
        for (const auto &tie : flow.tail_ties) {
            const auto peak = head + tie.center;
            const auto neck = peak - tie.axis * (.34f * R);
            auto out = unit({tie.axis.x * .20f, tie.axis.y, 0});
            if (length(out) < .5f)
                continue;
            const auto side = unit(cross(out, {0, 0, 1}));
            std::vector<float> transverse, drop, reach;
            // The detector reports the upper outside patch, not the center
            // of a cylindrical neck. Measure the returning limb separately.
            auto observe = [&](Vec3f p) {
                Vec3f d = (p - peak) * (1.f / R);
                float u = dot(d, out);
                if (std::abs(dot(d, side)) > .45f || d.z > .14f || d.z < -.86f)
                    return;
                if (std::abs(u) < .16f && d.z > -.34f)
                    transverse.push_back(std::abs(dot(d, side)));
                if (u > .21f && u < .72f && d.z < -.19f) {
                    drop.push_back(-d.z);
                    reach.push_back(u);
                }
            };
            for (auto &c : std::span(g.draft.curves).subspan(g.draft.guide_curve_count)) {
                auto pts = g.controls(c);
                if (pts.empty() || pts.back().sample.position.z > head.z - R)
                    continue;
                for (auto &q : pts)
                    observe(q.sample.position);
            }
            // Include outer arch witnesses even when the guide follows the
            // inside of the turn. Keep the neck fixed while the fan opens.
            for (const auto &q : src.exterior_cloud.samples)
                if (g.exposure.measure(q.position) > .18f)
                    observe(q.position);
            const float w =
                std::clamp(quantile(transverse, .91f, .20f) * R, std::min(1.35f * tie.radius, .30f * R), .39f * R);
            const float length_out = std::clamp(quantile(reach, .85f, .49f), .36f, .69f) * R;
            const float descent = std::clamp(quantile(drop, .76f, .70f), .57f, .85f) * R;
            // The tie is at the neck. Locate the apex of the raised return
            // independently, so the high arc cannot drag the exit upwards.
            std::vector<float> tops, along, across;
            for (const auto &sample : src.exterior_cloud.samples) {
                const auto d = sample.position - peak;
                if (dot(d, out) > .10f * R && dot(d, out) < .75f * length_out && std::abs(dot(d, side)) < w &&
                    d.z > 0.f) {
                    tops.push_back(d.z);
                    along.push_back(dot(d, out));
                    across.push_back(dot(d, side));
                }
            }
            const auto apex = peak + out * quantile(along, .52f, .32f * length_out) +
                              side * quantile(across, .5f, 0.f) +
                              Vec3f{0, 0, std::max(0.f, quantile(tops, .96f, tie.radius) - .43f * tie.radius)};
            const auto exit = peak + out * length_out - Vec3f{0, 0, descent};
            const auto start = outside(src, neck, emit.margin + .045f * R);
            const float sign = std::copysign(1.f, tie.center.y);
            std::vector<Vec3f> cloud;
            std::vector<float> heights;
            for (const auto &q : src.exterior_cloud.samples) {
                const auto d = q.position - head;
                if (d.y * sign < std::abs(tie.center.y) + .20f * R || d.x > .42f * R ||
                    q.position.z > exit.z + .15f * R)
                    continue;
                cloud.push_back(q.position);
                heights.push_back(q.position.z);
            }
            const float hem = quantile(heights, .018f, exit.z);
            const bool hanging_tail = hem < exit.z - .36f * R;
            const U32 turn = hanging_tail ? 6 : 16;
            const U32 steps = hanging_tail ? 20 : turn;
            std::array<Vec3f, 21> axis{}, lateral{}, normal{};
            std::array<float, 21> width{}, height{};
            const auto bezier = [](Vec3f a, Vec3f b, Vec3f c, Vec3f d, float u) {
                const float v = 1.f - u;
                return (a * v + b * (3.f * u)) * (v * v) + (c * (3.f * v) + d * u) * (u * u);
            };
            for (U32 j = 0; j <= turn; ++j) {
                const float u = float(j) / turn;
                axis[j] = u <= .4f
                              ? bezier(start, start + tie.axis * (.12f * R), apex - out * (.16f * R), apex, u / .4f)
                              : bezier(apex, apex + out * (.35f * length_out), exit + Vec3f{0, 0, .64f * descent}, exit,
                                       (u - .4f) / .6f);
                const float puff = std::sin(pi * u);
                width[j] = std::lerp(tie.radius, w, smooth(u)) * (1.f + .15f * puff);
                height[j] = tie.radius * (.96f + .14f * puff + .46f * smooth((u - .46f) / .54f));
            }
            // Associate the distal limb by its measured tie exit. Track
            // the densest moving cluster rather than the entire side skirt.
            std::vector<Path> trajectories;
            for (U32 id = 0; id < g.draft.guide_curve_count; ++id) {
                const auto &c = g.draft.curves[id];
                auto path = g.evaluate(c);
                if (path.size() < 4 || path.back().p.z > exit.z - R || sign * (path.back().p.y - head.y) < R)
                    continue;
                auto it = std::ranges::min_element(path, {}, [&](const Knot &k) { return length(k.p - exit); });
                if (length(it->p - exit) > .78f * R || path.end() - it < 4)
                    continue;
                path.erase(path.begin(), it);
                trajectories.push_back(resample(path, stations(path), steps - turn + 1));
            }
            for (U32 j = turn + 1; j <= steps; ++j) {
                const float u = float(j - turn) / (steps - turn);
                const float z = std::lerp(exit.z, hem, u);
                std::vector<float> x, y;
                for (auto p : cloud) {
                    if (std::abs(p.z - z) > .77f * (exit.z - hem) / (steps - turn))
                        continue;
                    x.push_back(dot(p - exit, side));
                    y.push_back(dot(p - exit, out));
                }
                const float x0 = quantile(x, .035f, -w), x1 = quantile(x, .965f, w);
                const float y0 = quantile(y, .035f, -w), y1 = quantile(y, .965f, w);
                const auto d = side * (.5f * (x0 + x1)) + out * (.5f * (y0 + y1));
                axis[j] = exit + d * smooth(u * 4.f) + Vec3f{0, 0, z - exit.z};
                if (!trajectories.empty()) {
                    std::vector<float> dx, dy, dz;
                    for (const auto &path : trajectories) {
                        const auto q = path[j - turn].p;
                        dx.push_back(q.x);
                        dy.push_back(q.y);
                        dz.push_back(q.z);
                    }
                    const Vec3f median{quantile(dx, .5f, axis[j].x), quantile(dy, .5f, axis[j].y),
                                       quantile(dz, .5f, z)};
                    axis[j] = blend(axis[j], median, .41f * smooth(4.f * u));
                }
                width[j] = std::clamp(.5f * (x1 - x0), .075f * R, .62f * R);
                height[j] = std::clamp(.5f * (y1 - y0), .075f * R, .62f * R);
            }
            for (U32 j = turn; j < steps; ++j) {
                axis[j] = blend(axis[j], blend(axis[j - 1], axis[j + 1], .5f), .36f);
                width[j] = .5f * width[j] + .25f * (width[j - 1] + width[j + 1]);
                height[j] = .5f * height[j] + .25f * (height[j - 1] + height[j + 1]);
            }
            for (U32 j = 0; j <= steps; ++j) {
                const auto t = unit(axis[std::min(j + 1, steps)] - axis[j ? j - 1 : 0]);
                lateral[j] = perpendicular(t, side);
                if (j && dot(lateral[j], lateral[j - 1]) < 0.f)
                    lateral[j] = lateral[j] * -1.f;
                normal[j] = unit(cross(lateral[j], t));
                if (j && j < steps) {
                    const auto a = axis[j] - axis[j - 1], b = axis[j + 1] - axis[j];
                    const float curvature = length(unit(a) - unit(b));
                    const float reach_limit = .68f * std::min(length(a), length(b)) / std::max(curvature, .001f);
                    // Only the inner rail approaches the osculating centre.
                    // Retain the observed distal section through the S bend.
                    height[j] = std::min(height[j], std::max(reach_limit, (j > turn ? .84f : .62f) * height[j]));
                }
            }
            constexpr U32 role = AH_CARD_LAYER_BODY;
            const U32 sectors = compact ? 12u : 20u;
            for (U32 i = 0; i < sectors; ++i) {
                // Opposite sectors first. A tight contact budget must not
                // consume the entire near side before reaching the far side.
                const float f = ((i % 4) * (sectors / 4) + i / 4 + .5f) / sectors;
                auto root = e.anchor(start, FeatureKind::sheet);
                root.collar = true;
                const float shell = 1.f + (i / 4 % 2 ? .023f : -.023f);
                bool placed = false;
                for (float feather : {.72f, .62f, .49f}) {
                    PlannedRibbon p;
                    p.strand = root;
                    p.columns = 3;
                    p.role = role;
                    for (U32 j = 0; j <= steps; ++j) {
                        auto &row = p.rows.emplace_back();
                        auto &normals = p.normals.emplace_back();
                        const float u = float(j) / steps;
                        const float phase = std::sin(2.4f * i);
                        const float release = smooth(float(j) / (3.5f + .7f * phase));
                        const float taper = (.57f + .43f * release) * (1.f - .80f * smooth((u - .88f) / .12f));
                        const float shift = 1.32f * sign * smooth((u - .31f) / .69f);
                        for (U32 k = 0; k < p.columns; ++k) {
                            const float d = (2.f * k / (p.columns - 1) - 1.f) * feather * taper;
                            const float theta = circle * (f + d / sectors) + shift;
                            const auto a = lateral[j] * std::sin(theta), b = normal[j] * std::cos(theta);
                            auto v = axis[j] + (a * width[j] + b * height[j]) * (shell * (.80f + .20f * release));
                            row.position[k] = v;
                            normals[k] = unit(a * height[j] + b * width[j]);
                        }
                        row.color = e.tint((row.position[0] + row.position[p.columns - 1]) * .5f);
                    }
                    U32 span{};
                    if (certify(p, span) != Fit::clear)
                        continue;
                    parameterize(p);
                    p.tile = card_v2_tile_for_lock(g.ctx, role, 997 + i);
                    if ((placed = emit.emit_planned_ribbon(p)))
                        break;
                }
                if (placed || emit.left() < 80)
                    continue;
                // A narrow throat can fold the inner wing of a ruled
                // ellipse. Keep the same continuous sector and the same
                // motion neck, transporting a narrower section through it.
                auto lock = root;
                lock.feature_fit = true;
                for (U32 j = 0; j <= steps; ++j) {
                    const float u = float(j) / steps;
                    const float theta = circle * f + 1.32f * sign * smooth((u - .31f) / .69f);
                    const auto a = lateral[j] * std::sin(theta), b = normal[j] * std::cos(theta);
                    const auto q = axis[j] + (a * width[j] + b * height[j]) * shell;
                    const auto direction = unit(a * height[j] + b * width[j]);
                    const float pitch = circle * length(a * height[j] + b * width[j]) / sectors;
                    lock.path.push_back(
                        {q, direction, e.tint(q), .62f * pitch * (1.f - .81f * smooth((u - .86f) / .14f))});
                }
                fair(lock.path, .32f);
                emit.emit(std::move(lock), role);
            }
        }
    }

    const CrestSurface &crest = emit.crest;
    using Bundle = StrandBundles::Bundle;
    Strand fit(const Bundle &b, U32 role) {
        auto strand = b.lock;
        auto &path = strand.path;
        const bool inner = layer_rank(role) < 2;
        const bool wisp = role == AH_CARD_LAYER_BREAKUP;
        const bool stem = strand.feature == FeatureKind::ahoge;
        const float rank = std::clamp(b.depth, 0.f, 1.f);
        const bool tucked = latitude(src.cranial, path.front().p) < .85f || strand.feature == FeatureKind::thin_wisp;
        strand.stray = wisp && b.tier == 4;
        for (U32 j = 0; j < path.size(); ++j) {
            auto &k = path[j];
            const auto d = k.p - head;
            const float u = float(j) / (path.size() - 1);
            const float crown = smooth((d.z / R - .15f) / .56f);
            const float release = smooth(u * b.span / .28f);
            const float width = inner ? 1.43f
                                : wisp
                                    ? .84f
                                    : 1.29f + .09f * crest.fall_influence() * (!std::isfinite(crest.limit) ? 1.f : 0.f);
            const float taper = smooth((u - (inner ? .89f : .87f)) / (inner ? .11f : .13f));
            k.width =
                (stem ? .047f * R : k.width * width * (1.f + .30f * crown)) * (1.f - (inner ? .72f : .91f) * taper);
            if (!inner && (tucked || stem || wisp))
                k.width *= .14f + .86f * release;
            if (stem)
                continue;
            if (!inner)
                k.width *= 1.f - .30f * crest.fall_influence() *
                                     (!std::isfinite(crest.limit) && flow.tail_ties.empty() ? 1.f : 0.f) *
                                     smooth((-d.x / R - .68f) / .43f) * smooth(-d.z / R);
            if (!flow.has_updo_bun && !inner && d.z > .70f * R) {
                const float high = crest.height(k.p);
                if (high > head.z + .68f * R && std::abs(high - k.p.z) < .49f * R)
                    k.p.z = std::lerp(k.p.z, high + (.065f * rank - .029f) * R, smooth((d.z / R - .70f) / .25f) * .90f);
            }
            if (tucked)
                k.p = k.p - k.n * (.075f * R * (1.f - release));
            if (wisp)
                k.p = k.p + k.n * (.037f * R * release);
            if (inner)
                k.p = k.p - k.n * (.035f * R * (1.f - crown));
        }
        fair(path, .24f);
        return strand;
    }

    // Average corresponding distal arcs around a medoid. The medoid
    // selects one branch of a wave, never its absolute orientation. Local
    // followers supply the bend and width while the chart owns the join.
    Path fall(const std::vector<Bundle> &all, Vec3f exit, Vec3f tangent, Vec3f normal) const {
        struct Match { float error; U32 id, first; };
        std::vector<Match> matches;
        for (U32 id=0;id<all.size();++id) {
            const auto &b=all[id];
            const auto &a=b.lock.path;
            if (b.tier < 2 || b.lock.feature == FeatureKind::bang || b.lock.feature == FeatureKind::ahoge ||
                a.back().p.z > exit.z - 1.55f * R ||
                (crest.arched && exit.x < head.x - .60f * R && a.back().p.z > head.z - 2.20f * R))
                continue;
            float best=.52f; U32 first=0;
            for(U32 k=0;k+4<a.size();++k) {
                const auto d=(a[k].p-exit)*(1.f/R);
                if (std::abs(d.z)>.32f) continue;
                const auto t=unit(a[k+2].p-a[k].p);
                if (dot(t, tangent) < .48f || (a[k].p.y - head.y) * (exit.y - head.y) < 0.f ||
                    emit.occupancy.empty(a[k].p))
                    continue;
                const float err=length(d)+.14f*(1.f-dot(t,tangent))-.11f*dot(d,normal);
                if(err<best) { best=err;first=k; }
            }
            if(best<.52f) matches.push_back({best,id,first});
        }
        if(matches.empty()) return {};
        std::ranges::sort(matches,{},&Match::error);
        Path leader, mean;
        float weight=0;
        for(const auto &m:matches) {
            if (all[m.id].lock.component != all[matches.front().id].lock.component)
                continue;
            const auto &a=all[m.id].lock.path;
            Path suffix(a.begin()+m.first,a.end());
            auto path=resample(suffix,stations(suffix),13);
            if(leader.empty()) { leader=mean=path;weight=1.f;continue; }
            float error=0;
            for(U32 j=1;j<path.size();++j) error+=length(path[j].p-leader[j].p)/(12.f*R);
            if(error>.29f) continue;
            const float w=1.f-error/.32f;
            weight+=w;
            for(U32 j=0;j<path.size();++j) mean[j]=between(mean[j],path[j],w/weight);
            if(weight>4.f) break;
        }
        const auto shift=exit-mean.front().p;
        for(U32 j=0;j<mean.size();++j)
            mean[j].p=mean[j].p+shift*(1.f-smooth(j/3.f));
        fair(mean,.26f);
        return mean;
    }

    // Signed vertex constraints from the actual overlapping triangles.
    // Keep the preferred side fixed for a whole pair. Spread the correction
    // over the strip, then recheck both diagonals and all new neighbours.
    bool settle(PlannedRibbon &p, bool bridge, U32 refit = ~0u) const {
        auto &c = emit.clearance;
        const auto test = [&]() {
            return c.admit(p.rows, p.columns, p.role, p.strand.feature, p.buried, p.strand.collar, refit);
        };
        bool legal = test();
        if (c.witnesses.empty() || (refit != ~0u && !legal))
            return false;
        const auto initial = p.rows;
        std::set<U32> neighbours;
        if (refit != ~0u)
            for (auto [local, id] : c.witnesses)
                neighbours.insert(c.faces[id].owner);
        bool changed = false;
        auto best = p.rows;
        U32 score = legal ? c.added() : ~0u;
        const U32 end = U32(p.rows.size() - 1);
        std::map<U32, float> order;
        for (int pass = 0; pass < 4 && !c.witnesses.empty(); ++pass) {
            std::vector<std::array<float, 3>> offset(p.rows.size());
            for (auto [local, id] : c.witnesses) {
                const auto &f = c.faces[id];
                auto n = unit(cross(f.b - f.a, f.c - f.a));
                const U32 j = local / 4, k = (local % 4) / 2;
                const auto &row = p.rows[j].position;
                if (dot(n, p.normals[j][1]) < 0.f)
                    n = n * -1.f;
                const auto &other = c.tracks[f.owner];
                auto [it, first] = order.try_emplace(f.owner, 1.f);
                if (first) {
                    if (p.role != other.role)
                        it->second = layer_rank(p.role) < layer_rank(other.role) ? -1.f : 1.f;
                    else if (refit != ~0u && p.inner_body != emit.courses[f.owner].inner_body)
                        it->second = p.inner_body ? -1.f : 1.f;
                    else {
                        const auto mid = (row[1] + p.rows[j + 1].position[1]) * .5f;
                        it->second = std::copysign(1.f, dot(n, mid - f.a));
                    }
                }
                const auto axis = n * it->second;
                for (U32 a : {j, j + 1})
                    for (U32 b : {k, k + 1}) {
                        const float d = dot(p.rows[a].position[b] - f.a, axis);
                        const float correction = it->second * std::clamp(.004f * R - d, 0.f, .024f * R);
                        if (std::abs(correction) > std::abs(offset[a][b]))
                            offset[a][b] = correction;
                    }
            }
            for (U32 i = (refit == ~0u ? 0u : 1u); i <= end; ++i) {
                const auto &q = offset[i];
                const float mean = (q[0] + q[1] + q[2]) / 3;
                for (U32 k = 0; k < 3; ++k) {
                    const float du = offset[i ? i - 1 : i][k] + offset[std::min(i + 1, end)][k];
                    auto &v = p.rows[i].position[k];
                    auto n = p.normals[i][k];
                    float delta = .62f * q[k] + .27f * mean + .18f * du;
                    if (refit != ~0u) {
                        const auto origin = initial[i].position[k];
                        const float limit =
                            std::min(.023f * R, .16f * length(initial[i].position[2] - initial[i].position[0]));
                        v = origin + n * std::clamp(dot(v - origin, n) + delta, -limit, limit);
                    } else
                        v = v + n * delta;
                }
            }
            U32 bad{};
            if (certify(p, bad, bridge) != Fit::clear)
                break;
            if (test() && c.added() < score) {
                if (refit != ~0u && std::ranges::any_of(c.witnesses, [&](auto hit) {
                        return !neighbours.contains(c.faces[hit.second].owner);
                    }))
                    continue;
                changed = true;
                score = c.added();
                best = p.rows;
            }
            if (!score)
                break;
        }
        p.rows = std::move(best);
        return changed;
    }

    // Recover fine wave relief lost when sampling a bent section with a
    // straight quad. Fit the whole back to the same smoothed scan residual
    // rather than amplifying curvature independently on each lock.
    bool fit_relief(PlannedRibbon &p) const {
        float change = 0;
        for (size_t i = 1; i < p.rows.size(); ++i)
            for (int k = 0; k < 3; ++k) {
                auto &v = p.rows[i].position[k];
                const auto q = (v - head) * (1.f / R);
                if (q.z > -.31f || q.x > -.49f || std::abs(q.y) > 1.55f)
                    continue;
                float sum = 0, weight = 0;
                for (float dy : {-.04f, .0f, .04f}) {
                    auto a = crest.rear(q + Vec3f{0, dy, 0});
                    if (a > -.4f || std::abs(q.x - a) > .41f)
                        continue;
                    const float w = dy == 0.f ? 2.f : 1.f;
                    sum += a * w;
                    weight += w;
                }
                if (!weight)
                    continue;
                const float delta = std::clamp(sum / weight - q.x, -.068f, .065f) * smooth((-.31f - q.z) / .34f);
                v.x += R * delta * .78f;
                change = std::max(change, std::abs(delta));
            }
        return change > .003f;
    }

    // Register a common, continuous displacement field on the finished
    // chart. The posterior section can turn back twice between two widely
    // spaced controls. Use its measured second difference to recover that
    // relief, and keep the crown within its measured transverse envelope.
    void register_waves() {
        if (crest.bounds.empty())
            return;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.collar || sculpted(p.strand.feature) ||
                p.strand.feature == FeatureKind::ahoge || p.recessed)
                continue;
            auto fit = p;
            // Restore lateral excursion suppressed by the coarse control
            // polygon. Translate each cross-section as a unit and use a
            // physical averaging length so short locks do not oscillate.
            for (U32 j = 1; j + 1 < p.rows.size(); ++j) {
                const auto mid = p.rows[j].position[1];
                auto q = (mid - head) * (1.f / R);
                if (q.z > -.24f || q.x > -.42f)
                    continue;
                float offset = 0, weight = 0;
                for (int step : {-1, 1}) {
                    float travel = 0;
                    for (int i = int(j) + step; i >= 0 && i < int(p.rows.size()); i += step) {
                        const auto &a = p.rows[i - step].position[1], &b = p.rows[i].position[1];
                        const float distance = length(b - a) / R;
                        if (travel + distance >= .58f) {
                            offset += mid.y - blend(a, b, (.58f - travel) / std::max(distance, .00001f)).y;
                            weight += 1;
                            break;
                        }
                        travel += distance;
                    }
                }
                if (weight < 2.f)
                    continue;
                const float bend = smooth((-q.x - .42f) / .39f) * smooth((-.24f - q.z) / .54f);
                const float gain = p.course == PlannedRibbon::Course::arch ? .29f : .135f;
                for (int k = 0; k < 3; ++k)
                    fit.rows[j].position[k].y +=
                        bend * std::clamp(std::lerp(.04f, gain, crest.shallow()) * offset, -.066f * R, .066f * R);
            }
            for (U32 j = 1; j < fit.rows.size(); ++j)
                for (int k = 0; k < 3; ++k) {
                    auto &v = fit.rows[j].position[k];
                    const auto q = (v - head) * (1.f / R);
                    if (q.x < -.62f && q.z > -.20f && q.z < 1.2f) {
                        const float scan = crest.rear(q);
                        if (scan < q.x && q.x - scan < .50f) {
                            const float support =
                                smooth((-q.x - .62f) / .43f) * smooth((1.2f - q.z) / .4f) * smooth((q.z + .2f) / .5f);
                            v.x -= support * R * (1.f - crest.shallow()) * std::min(.062f, (q.x - scan) * .38f);
                        }
                    }
                    if (q.x < -.52f && q.z < -.34f) {
                        float sum = 0, weight = 0;
                        for (float dy : {-.046f, .0f, .046f}) {
                            const auto pt = q + Vec3f{0, dy, 0};
                            const float x = crest.rear(pt);
                            const float left = crest.rear(pt - Vec3f{0, 0, .18f});
                            const float right = crest.rear(pt + Vec3f{0, 0, .18f});
                            if (std::max({x, left, right}) > -.38f || std::abs(x - q.x) > .48f)
                                continue;
                            sum += std::clamp(x - .5f * (left + right), -.19f, .19f);
                            weight += 1;
                        }
                        if (weight > 0)
                            v.x += R * smooth((-.34f - q.z) / .36f) * smooth((-q.x - .52f) / .31f) *
                                   (.42f + .32f * crest.shallow()) * sum / weight;
                    } else if (q.z > .85f) {
                        const float high = smooth((q.z - .85f) / .26f);
                        const float side = smooth((std::abs(q.y) - .35f) / .21f);
                        float over = 0;
                        for (auto &view : crest.bounds) {
                            const int index = int(std::round(80 + 50 * dot(q, view.right)));
                            if (index < 2 || index > 158 || view.up.z < .89f)
                                continue;
                            const auto it = view.high.begin() + index;
                            const float h = std::max(*it, .5f * (it[-1] + it[1]));
                            if (h > .63f)
                                over = std::max(over, dot(q, view.up) - h);
                        }
                        const float delta = high * side * (.41f * std::min(.055f, over) + .008f * crest.shallow());
                        v.z -= R * delta;
                        // Cross-section relief at the lips of the part.
                        // A long wing can span a whole valley between stations.
                        const int bin = std::clamp(80 + int(std::round(50 * q.y)), 2, 158);
                        const auto &front = crest.bounds[CrestSurface::frontal_section];
                        const auto mid = front.high.begin() + bin;
                        const float h = .5f * mid[0] + .25f * (mid[-1] + mid[1]);
                        const float gap = h - dot(q, front.up);
                        if (h > .78f && std::abs(gap) < .17f) {
                            const float strength = .52f + .33f * crest.shallow();
                            v.z += R * high * std::clamp(gap + .001f, -.052f, .018f) * strength;
                        }
                        const float groove = smooth(1.f - std::abs(q.y - crest.cleft_y) / .19f);
                        const float height =
                            smooth((q.z - CrestSurface::cleft_slope * q.x - crest.cleft_lip + .17f) / .16f);
                        v.z -= R * groove * height * smooth((1.f - std::abs(q.x)) / .35f) *
                               std::min(.074f, 1.55f * crest.cleft_depth);
                        const int ix = std::clamp(80 + int(std::round(60 * q.x)), 2, CrestSurface::n - 3);
                        const float envelope =
                            .5f * crest.profile[ix] + .25f * (crest.profile[ix - 1] + crest.profile[ix + 1]);
                        // Where the wave rolls back over the part, interpolate
                        // its lifted shoulder up to the measured ridge. Keep
                        // the lower, flatter crown attached to its own scan.
                        if (envelope > 1.f && q.x < -.35f) {
                            const float ridge = smooth((-q.x - .35f) / .20f) * smooth((.4f - std::abs(q.y)) / .19f) *
                                                smooth((q.z - 1.02f) / .23f) * (1.f - crest.shallow());
                            v.z += R * ridge * std::clamp(envelope + .018f - q.z, 0.f, .05f);
                        }
                        if (envelope > .75f && q.x > .32f)
                            v.z -= R * smooth((.65f - std::abs(q.y)) / .14f) *
                                   std::clamp(q.z - envelope + .014f, .0f, .085f);
                    }
                }
            U32 bad{};
            if (certify(fit, bad, layer_rank(p.role) < 2 && g.banks.inferred) != Fit::clear)
                continue;
            parameterize(fit);
            auto arc = stations(fit.strand.path);
            const float len = arc.back();
            if (len < std::max(.705f * R, 3.85f * RibbonClearance::signature(fit.rows, 3, p.role).width))
                continue;
            for (auto &a : arc)
                a = std::lerp(p.arc.front(), p.arc.back(), a / len);
            fit.arc = std::move(arc);
            auto &c = emit.clearance;
            if (!c.admit(fit.rows, 3, fit.role, fit.strand.feature, fit.buried, false, id))
                continue;
            if (layer_rank(fit.role) < 2) {
                bool clear = true;
                for (U32 i = 1; i < fit.rows.size(); ++i)
                    if (!emit.occupancy.clear(fit.rows[i - 1], fit.rows[i], 3, true)) {
                        clear = false;
                        break;
                    }
                if (!clear)
                    continue;
            }
            update_course(id, std::move(fit));
        }
    }

    void update_course(U32 id, PlannedRibbon &&proposal, bool whole_blade = false) {
        if (sculpted(emit.courses[id].strand.feature) ||
            (!whole_blade && emit.courses[id].course == PlannedRibbon::Course::blade) ||
            emit.covers_fringe(proposal) || emit.crosses_nape(proposal))
            return;
        if ((proposal.strand.attached && !emit.rooted(proposal, id)) || !emit.occupancy.accepts(proposal))
            return;
        commit_course(id, std::move(proposal));
    }

    void commit_course(U32 id, PlannedRibbon &&proposal) {
        auto &p = emit.courses[id];
        auto &c = emit.clearance;
        const auto &card = emit.out.cards[id];
        p = std::move(proposal);
        map_ribbon_strip_arc(g.ctx.tiles[p.tile], p.arc, 3, card, emit.out);
        for (U32 j = 0; j < p.rows.size(); ++j)
            for (int k = 0; k < 3; ++k)
                emit.vertices[card.first_vertex + 3 * j + k] = {p.rows[j].position[k], p.normals[j][k]};
        for (const auto &key : c.cells(c.tracks[id]))
            --c.stack[key];
        for (const auto &key : c.cells(c.candidate))
            ++c.stack[key];
        c.tracks[id] = c.candidate;
        for (U32 i = 0; i < c.pending.size(); ++i) {
            const auto face = card.first_index / 3 + i;
            auto &f = c.faces[face];
            f = c.pending[i];
            f.owner = id;
            f.mantle = c.crown;
            // Old cells remain conservative. The per-query stamp
            // de-duplicates a face in overlapping swept cells.
            c.bins(f, [&](auto key) { c.grid[key].push_back(face); });
            if (c.lateral || c.crown)
                c.roof_bins(f, [&](auto key) { (c.crown ? c.roof : c.sides)[key].push_back(face); });
        }
    }

    // Contacts at the crown and on a returning curl can ask for opposite
    // moves. Refine a compact neighbourhood at a time, accepting only
    // separation that keeps the other neighbours disjoint.
    bool separate_local(PlannedRibbon &p, bool bridge, U32 id, bool finishing = false) const {
        auto &c = emit.clearance;
        const auto test = [&] { return c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id); };
        if (!test() || c.witnesses.empty())
            return false;
        const auto initial = p.rows;
        const int last = int(p.rows.size()) - 1;
        bool changed = false;
        std::vector<int> bands;
        std::set<U32> near;
        for (auto [local, face] : c.witnesses) {
            const int station = int(local / 4);
            if (bands.empty() || station > bands.back() + 2)
                bands.push_back(station);
            near.insert(c.faces[face].owner);
        }
        auto best = p.rows;
        U32 score = c.added();
        for (int j : bands) {
            p.rows = best;
            if (!test() || c.witnesses.empty())
                break;
            std::array<float, 3> preference{};
            bool adjacent = false;
            for (auto [local, face] : c.witnesses) {
                const auto &f = c.faces[face];
                const int station = int(local / 4);
                if (station < j || station > j + 2)
                    continue;
                adjacent = true;
                auto n = unit(cross(f.b - f.a, f.c - f.a));
                if (dot(n, p.normals[station][1]) < 0.f)
                    n = n * -1.f;
                const auto &neighbour = emit.courses[f.owner];
                float sign = layer_rank(neighbour.role) < layer_rank(p.role) ? 1.f : -1.f;
                if (p.role == neighbour.role) {
                    if (p.inner_body != neighbour.inner_body)
                        sign = p.inner_body ? -1.f : 1.f;
                    else
                        sign = std::copysign(
                            1.f, dot((p.rows[station].position[1] + p.rows[station + 1].position[1]) * .5f - f.a, n));
                }
                const int wing = (local % 4) / 2;
                for (int k = wing; k <= wing + 1; ++k)
                    preference[k] += sign;
            }
            if (!adjacent)
                continue;
            const float vote = preference[0] + preference[1] + preference[2];
            const float direction = std::copysign(1.f, vote);
            const auto current = best;
            for (int attempt = 0; attempt < 3; ++attempt) {
                p.rows = current;
                for (int i = std::max(finishing ? 0 : 1, j - 1); i <= std::min(j + 3, last); ++i) {
                    const float weight = (i == j - 1 || i == j + 3) ? .33f : i == j + 2 ? .78f : 1.f;
                    const float limit =
                        std::min(.021f * R, .135f * length(initial[i].position[2] - initial[i].position[0]));
                    for (int k = 0; k < 3; ++k) {
                        const auto n = p.normals[i][k];
                        const auto base = initial[i].position[k];
                        const float delta = dot(n, current[i].position[k] - base);
                        float w = attempt == 2 ? -.73f : attempt == 1 ? 1.f : .58f;
                        if (attempt == 0 && !preference[k])
                            w *= .56f;
                        p.rows[i].position[k] =
                            base + n * std::clamp(delta + limit * weight * w * direction, -limit, limit);
                    }
                }
                U32 bad{};
                if (!test() || c.added() >= score ||
                    ((!finishing || c.added() + 4 > score) &&
                     std::ranges::any_of(c.witnesses,
                                         [&](auto hit) { return !near.contains(c.faces[hit.second].owner); })) ||
                    certify(p, bad, bridge) != Fit::clear)
                    continue;
                score = c.added();
                best = p.rows;
                changed = true;
                if (!score)
                    break;
            }
        }
        p.rows = std::move(best);
        return changed;
    }

    // Fit the unsupported flank in the normal direction only. Use a
    // compact kernel on both wings, then regularise along the lock. The
    // final contact test below prevents a refit cutting across a neighbour.
    bool fit_flank(PlannedRibbon &p, const BundleSupport &support) const {
        const auto count = U32(p.rows.size());
        std::vector<float> shift(count);
        float max_shift = 0;
        for (U32 j = 1; j < count; ++j) {
            const auto &v = p.rows[j].position;
            if (v[1].z > head.z + .69f * R)
                continue;
            const auto n = p.normals[j][1];
            float sum = 0, weight = 0;
            for (int k = 0; k < 3; ++k)
                support.near(v[k], .144f * R, [&](U32 id, Vec3f d) {
                    const float x = dot(n, d);
                    const float w =
                        std::max(0.f, 1.f - dot(d, d) / (.144f * .144f * R * R)) * (.08f + support.cloud[id].weight);
                    sum += w * x;
                    weight += w;
                });
            shift[j] = std::clamp(sum / (1.f + weight), -.029f * R, .029f * R);
        }
        const auto before = shift;
        for (U32 j = 1; j < count; ++j) {
            float d = (before[j - 1] + 2.f * before[j] + before[std::min(j + 1, count - 1)]) * .25f;
            max_shift = std::max(max_shift, std::abs(d));
            for (int k = 0; k < 3; ++k)
                p.rows[j].position[k] = p.rows[j].position[k] + p.normals[j][k] * d;
        }
        return max_shift > .003f * R;
    }

    // A later course can land on either wing of a previously accepted
    // shingle. Relax both directions with the complete neighbourhood present.
    // Roots and designed features are pinned. A move may remove contacts,
    // never transmit them to a previously disjoint pair of locks.
    void relax_courses(BundleSupport &support) {
        support.record(emit);
        auto &c = emit.clearance;
        const int sweeps = crest.bounds.empty() ? 4 : 7;
        for (int sweep = 0; sweep < sweeps; ++sweep) {
            const U32 count = U32(emit.courses.size());
            for (U32 index = 0; index < count; ++index) {
                const U32 id = sweep % 2 ? index : count - 1 - index;
                auto &p = emit.courses[id];
                if (p.course == PlannedRibbon::Course::blade || p.columns != 3 || p.strand.collar ||
                    sculpted(p.strand.feature) || p.strand.feature == FeatureKind::ahoge || p.recessed)
                    continue;
                const bool backing = layer_rank(p.role) < 2;
                const auto start = p.arc.front(), end = p.arc.back();
                auto proposal = p;
                bool moved = settle(proposal, backing && g.banks.inferred, id);
                if (sweep >= 2)
                    moved = separate_local(proposal, backing && g.banks.inferred, id) || moved;
                if ((!sweep && p.role == AH_CARD_LAYER_BODY) ||
                    (!crest.bounds.empty() && sweep < 2 && p.role == AH_CARD_LAYER_BREAKUP)) {
                    auto fit = proposal;
                    U32 bad{};
                    if ((crest.bounds.empty() ? fit_flank(fit, support) : fit_relief(fit)) &&
                        certify(fit, bad) == Fit::clear &&
                        c.admit(proposal.rows, 3, p.role, p.strand.feature, p.buried, false, id)) {
                        const auto hits = c.added();
                        std::set<U32> neighbours;
                        for (auto [local, face] : c.witnesses)
                            neighbours.insert(c.faces[face].owner);
                        if (c.admit(fit.rows, 3, p.role, p.strand.feature, p.buried, false, id) && c.added() <= hits &&
                            std::ranges::all_of(c.witnesses, [&](auto hit) {
                                return neighbours.contains(c.faces[hit.second].owner);
                            })) {
                            proposal = std::move(fit);
                            moved = true;
                        }
                    }
                }
                if (!moved)
                    continue;
                parameterize(proposal);
                auto arc = stations(proposal.strand.path);
                if (!c.admit(proposal.rows, 3, p.role, p.strand.feature, p.buried, false, id) ||
                    arc.back() < std::max(3.85f * c.candidate.width, .705f * R))
                    continue;
                bool clear = true;
                if (backing)
                    for (U32 i = 1; i < proposal.rows.size(); ++i)
                        if (!emit.occupancy.clear(proposal.rows[i - 1], proposal.rows[i], 3, true)) {
                            clear = false;
                            break;
                        }
                if (!clear)
                    continue;
                const auto distance = arc.back();
                for (auto &a : arc)
                    a = std::lerp(start, end, a / distance);
                proposal.arc = std::move(arc);
                update_course(id, std::move(proposal));
            }
        }
    }

    enum class Tier { lining, base, inner, outer, breakup };
    bool trim_rim(PlannedRibbon &p) const {
        const U32 steps = U32(p.rows.size() - 1);
        if (!emit.occupancy.accepts(p)) {
            U32 stop = 1;
            while (stop <= steps && emit.occupancy.clear(p.rows[stop - 1], p.rows[stop], 3, false))
                ++stop;
            if (stop < 12 || stop > steps)
                return false;
            auto old = p.rows;
            auto normals = p.normals;
            for (U32 j = 1; j <= steps; ++j) {
                const float u = float(j) / steps, a = u * (stop - 1);
                const U32 l = U32(a);
                const auto center = blend(old[l].position[1], old[l + 1].position[1], a - l);
                for (int k = 0; k < 3; ++k) {
                    const auto v = blend(old[l].position[k], old[l + 1].position[k], a - l);
                    p.rows[j].position[k] = blend(v, center, .90f * smooth((u - .67f) / .33f));
                    p.normals[j][k] = unit(blend(normals[l][k], normals[l + 1][k], a - l));
                }
            }
        }
        return true;
    }
    bool lane(const BankSheet &sheet, int i, int n, Tier tier, const std::vector<Bundle> &all, bool recover = false) {
        const bool outer = tier == Tier::outer, inner = tier == Tier::inner, lining = tier == Tier::lining;
        const bool hero = tier == Tier::breakup, backing = lining || tier == Tier::base;
        const U32 role = lining    ? AH_CARD_LAYER_LINING
                         : backing ? AH_CARD_LAYER_BASE
                         : hero    ? AH_CARD_LAYER_BREAKUP
                                   : AH_CARD_LAYER_BODY;
        const int side = sheet.sign;
        const float pitch = float(BankSheet::lanes) / n;
        const float stagger = inner ? .25f : hero ? -.23f : lining ? -.12f : .0f;
        const float x = (i + .5f + stagger + (recover ? (i % 2 ? .16f : -.16f) : 0.f)) * pitch;
        const auto root = sheet.sample(x, 0);
        const float phase = std::sin(2.4f * i + .7f * int(tier) + side);
        float start = recover ? (backing ? .54f
                                 : inner ? 3.1f
                                         : .85f)
                      : inner ? 1.52f + .36f * phase
                      : hero  ? 1.15f + .36f * phase
                              : 0.f;
        if (inner || outer)
            while (start > .10f && latitude(src.cranial, sheet.sample(x, start).p) < .88f)
                start = std::max(0.f, start - .30f);
        float end = backing ? (lining ? 20.f + 1.8f * phase : 16.55f + .34f * phase)
                            : std::min(29.f, 23.5f + 2.4f * phase + (outer ? 1.f : 0.f));
        int missing = 0;
        for (int j = 10; j <= int(end); ++j) {
            missing = sheet.sample(x, float(j)).density < .3f ? missing + 1 : 0;
            if (missing >= 3) {
                end = float(j - 2);
                break;
            }
        }
        const auto exit = sheet.sample(x, end);
        const auto tangent = unit(exit.p - sheet.sample(x, end - 2).p);
        Path tail;
        if (!recover && (outer || (inner && gathered_sides)) && end >= 20.f && g.flow.tail_ties.empty() &&
            !g.flow.has_updo_bun && (exit.p.x < head.x + .58f * R || std::abs(exit.p.y - head.y) > .76f * R))
            tail = fall(all, exit.p, tangent, exit.n);
        const U32 steps = tail.empty() ? 18u : 20u;
        const U32 seam = tail.empty() ? steps : 10u;
        PlannedRibbon p;
        p.strand = e.anchor(root.p, FeatureKind::sheet);
        p.columns = 3;
        p.role = role;
        p.inner_body = inner;
        if (outer || hero || !tail.empty()) {
            p.course = PlannedRibbon::Course::bank;
            if (!tail.empty())
                p.shoulder = seam;
        }
        p.tile = hero ? realistic_breakup_tile(g.ctx, U32(emit.out.cards.size()), false)
                      : card_v2_tile_for_lock(g.ctx, role, U32(emit.out.cards.size()));
        p.rows.resize(steps + 1);
        p.normals.resize(steps + 1);
        const float depth = outer ? .0f : hero ? -.039f : inner ? .069f : lining ? .199f : .126f;
        const float inset = depth + (i % 2 ? .015f : -.015f) + (recover ? .024f : 0.f);
        const bool bridge = backing && g.banks.inferred;
        const bool part = g.banks.split && !bridge;
        const auto protect = [&](Vec3f v) {
            if (part && g.banks.near(v, .15f * R))
                v.y += side * std::max(.0f, g.banks.gap * 1.3f - side * g.banks.part.distance(v));
            return v;
        };
        if (!tail.empty()) {
            tail = resample(tail, stations(tail), steps - seam + 1);
            const auto raw = tail;
            for (size_t j = 1; j + 1 < tail.size(); ++j) {
                const auto delta = raw[j].p - (raw[j - 1].p + raw[j + 1].p) * .5f;
                tail[j].p =
                    tail[j].p + delta * std::min(.64f + .58f * crest.shallow(), (.070f + .036f * crest.shallow()) * R /
                                                                                    std::max(.001f * R, length(delta)));
            }
        }
        for (int trial = 0; trial < 4; ++trial) {
            const float feather = (hero ? .49f : lining ? .94f : .86f) * std::pow(.87f, float(trial));
            Vec3f last{};
            for (U32 j = 0; j <= seam; ++j) {
                const float u = float(j) / steps;
                const U32 shoulder = tail.empty() ? 13 : 7;
                const float row = end < 17.f      ? std::lerp(start, end, float(j) / seam)
                                  : j <= shoulder ? std::lerp(start, 16.f, float(j) / shoulder)
                                                  : std::lerp(16.f, end, float(j - shoulder) / (seam - shoulder));
                const auto center = sheet.sample(x, row);
                const float taper_start = !backing && x < .24f * BankSheet::lanes ? (hero ? .63f : .70f) : .80f;
                float taper = 1.f - (backing ? .65f : .91f) * smooth((u - taper_start) / (1.f - taper_start));
                const float half = feather * pitch * taper * (1.f + .06f * (1.f - smooth(row / 7.f)));
                const auto a = sheet.sample(x - half, row), b = sheet.sample(x + half, row);
                const float width = std::min(length(b.p - a.p), .36f * R);
                auto &v = p.rows[j].position;
                for (int k = 0; k < 3; ++k) {
                    const float lane = std::clamp(x - side * (k - 1) * half, 0.f, float(BankSheet::lanes));
                    auto q = sheet.sample(lane, row);
                    const float room = std::min(1.f, q.room / (.22f + .18f * crest.thickness()));
                    const float relief = crest.thickness() * smooth((q.p.z - head.z) / R);
                    float offset = (inset > 0.f ? inset * std::lerp(.12f, 1.f, room) : inset) * (1.f + relief * .88f) +
                                   (backing ? .0f : .022f) * (1.f - smooth(row / 2.2f));
                    const float minimum = outer ? -.021f : inner ? .002f : lining ? .054f : hero ? -.053f : .029f;
                    const float compression = smooth((q.room - .025f) / .155f);
                    offset = std::lerp(minimum + float(i % 2) * .009f, offset, compression);
                    // At a tall gathered crown the fitted scalp rises close
                    // to the surface. Open out the strata gradually once
                    // there is measured clearance below the shoulders.
                    const float expansion = crest.thickness() * smooth((row - 2.f) / 5.f);
                    offset += expansion * (outer ? .062f : hero ? .043f : inner ? .076f : lining ? .108f : .10f);
                    offset += crest.thickness() *
                              (outer   ? .016f
                               : inner ? .031f
                               : hero  ? .03f
                                       : .042f) *
                              smooth((q.room - .035f) / .1f);
                    auto d = q.p - center.p;
                    d = d * std::min(1.f, .19f * R / std::max(.001f * R, length(d)));
                    const float lift = (k == 1 ? .026f : -.018f) * width;
                    auto axis = q.n;
                    axis.y *= smooth(row / 5.f);
                    axis.x *= smooth(row / 4.f);
                    auto point = center.p + d + unit(axis) * (lift - offset * R);
                    if (j == 0 && start == 0.f) {
                        const auto y = g.banks.split ? g.banks.part.at(point.x).y : head.y;
                        point.y = y + side * (part ? g.banks.gap * 1.35f : -.011f * R);
                        if (!part)
                            point.z += side * .011f * R;
                    }
                    if (!crest.bounds.empty() && point.z > head.z + .40f * R) {
                        const auto u = (point - head) * (1.f / R);
                        const int ix = std::clamp(int(std::round(80.f + 60.f * u.x)), 0, CrestSurface::n - 1);
                        const float groove = smooth(1.f - std::abs(u.y - crest.valley[ix]) / .184f);
                        const float deep = smooth((u.z - .76f) / .32f);
                        const float amplitude = std::min(.138f, crest.relief[ix] * 2.15f);
                        point.z -= R * groove * amplitude * deep;
                        const float h = crest.surface(point);
                        if (h > .71f && std::abs(h - u.z) < .35f) {
                            const float station = smooth((u.x - .22f) / .23f) * smooth((.70f - std::abs(u.y)) / .18f);
                            const float observed = head.z + R * (h + .015f);
                            const float correction = std::clamp(observed - point.z, -.142f * R, .05f * R);
                            point.z += station * deep * std::min(0.f, correction) * .88f;
                        }
                        if (h > .73f && std::abs(h - u.z) < .32f) {
                            const float closeness = smooth((u.z - .84f) / .24f) * smooth((.68f - std::abs(u.y)) / .20f);
                            const float weight = std::max(.72f * crest.shallow(), smooth((u.x - .22f) / .18f));
                            point.z += closeness * weight * std::clamp(head.z + h * R - point.z, -.085f * R, .010f * R);
                        }
                        const float local = crest.profile[ix];
                        if (local > .78f) {
                            const float band = smooth((.68f - std::abs(u.y)) / .20f);
                            point.z -= R * band * std::clamp((point.z - head.z) / R - local + .015f, 0.f, .16f);
                        }
                        point = crest.constrain(point);
                        const float lift = smooth((u.z - .88f) / .22f);
                        point.z += lift * R * (.022f - .021f * crest.shallow() * smooth(1.f - std::abs(u.y) / .115f));
                        if (crest.shallow() > .0f && h > .82f) {
                            const float influence = deep * crest.shallow() * smooth((.56f - std::abs(u.y)) / .22f);
                            const float residual = h - (point.z - head.z) / R;
                            const float exposure = hero ? 1.f : outer ? .81f : .16f;
                            const float detail = std::clamp(residual, -.10f, .079f);
                            point.z +=
                                R * influence * (exposure * detail - .048f * groove * smooth(crest.relief[ix] / .075f));
                        }
                    }
                    v[k] = protect(outside(src, point, emit.margin + R * (.012f + .004f * trial)));
                    p.normals[j][k] = q.n;
                }
                last = unit(v[2] - v[0]);
            }
            if (!tail.empty()) {
                auto c = p.rows[seam].position[1];
                const auto d = c - tail.front().p;
                auto t = tangent;
                for (U32 j = seam + 1; j <= steps; ++j) {
                    auto &v = p.rows[j].position;
                    const U32 k = j - seam;
                    const auto next = unit(tail[std::min(k + 1, steps - seam)].p - tail[k - 1].p);
                    last = transport_section(last, t, next);
                    const auto oriented = orient(next, tail[k].n);
                    last = unit(blend(last, oriented.b * (dot(last, oriented.b) > 0 ? 1.f : -1.f), .38f));
                    const auto norm = unit(cross(last, next));
                    const float w = R * feather * .151f * (1.f - .90f * smooth((float(j) / steps - .84f) / .16f));
                    for (int l = 0; l < 3; ++l) {
                        v[l] = tail[k].p + d * (1.f - smooth(k / 3.f)) +
                               (last * float(l - 1) + norm * (l == 1 ? .13f : -.012f)) * w;
                        p.normals[j][l] = norm;
                    }
                    t = next;
                }
            }
            for (int pass = 0; pass < 2; ++pass) {
                auto orig = p.rows;
                for (U32 j = 1; j < steps; ++j)
                    for (int k = 0; k < 3; ++k) {
                        const auto mid = (orig[j - 1].position[k] + orig[j + 1].position[k]) * .5f;
                        const float w = j > seam ? .0f : trial ? .34f : .12f;
                        p.rows[j].position[k] = protect(blend(orig[j].position[k], mid, w));
                    }
            }
            U32 bad{};
            // Repair the surface as a strip. An edge that impinges on a
            // barrier must not bend a single wing or change the layer order.
            for (int pass = 0; pass < 7; ++pass) {
                if (part) {
                    for (U32 j = 0; j <= seam; ++j) {
                        auto &v = p.rows[j].position;
                        if (!g.banks.near(v[1], .32f * R))
                            continue;
                        float room = INFINITY;
                        for (int k = 0; k < 3; ++k) {
                            if (k)
                                room = std::min(room, g.banks.edge_room(v[k - 1], v[k], float(side)));
                            if (j)
                                for (int l = std::max(0, k - 1); l <= std::min(2, k + 1); ++l)
                                    room =
                                        std::min(room, g.banks.edge_room(p.rows[j - 1].position[l], v[k], float(side)));
                        }
                        if (room < g.banks.gap) {
                            const float delta = std::min(.022f * R, 1.2f * g.banks.gap - room);
                            for (int k = 0; k < 3; ++k) {
                                v[k].y += side * delta;
                                if (j)
                                    p.rows[j - 1].position[k].y += side * delta;
                            }
                        }
                    }
                }
                auto fit = certify(p, bad, bridge);
                if (fit == Fit::clear || fit == Fit::split)
                    break;
                if (fit == Fit::scalp) {
                    for (U32 j = bad ? bad - 1 : bad; j <= std::min(steps, bad + 2); ++j) {
                        auto &v = p.rows[j].position;
                        auto shift = p.normals[j][1] * ((j == bad || j == bad + 1 ? .024f : .010f) * R);
                        for (int k = 0; k < 3; ++k)
                            v[k] = protect(outside(src, v[k] + shift, emit.margin + .024f * R));
                    }
                } else {
                    const U32 j = bad ? bad : 1;
                    auto &v = p.rows[j].position;
                    for (int k = 0; k < 3; ++k)
                        v[k] =
                            protect(blend(v[k], (p.rows[j - 1].position[k] + p.rows[j + 1].position[k]) * .5f, .59f));
                    for (int k : {0, 2})
                        v[k] = blend(v[k], v[1], .14f);
                }
            }
            // Trim a terminal overrun at the first unsupported span and
            // resample the full strip. A clipped tip keeps its bend rows.
            if (!backing && tail.empty() && !trim_rim(p))
                continue;
            auto verdict = certify(p, bad, bridge);
            if (verdict != Fit::clear)
                continue;
            settle(p, bridge);
            if (!crest.bounds.empty() && hero) {
                const auto old = p.rows;
                for (auto &row : p.rows)
                    for (int k = 0; k < 3; ++k) {
                        auto &v = row.position[k];
                        const auto q = (v - head) * (1.f / R);
                        if (q.z < .90f || q.x < .25f || std::abs(q.y) > .64f)
                            continue;
                        const int ix = std::clamp(80 + int(std::round(60 * q.x)), 1, CrestSurface::n - 2);
                        const float h =
                            .5f * crest.profile[ix] + .25f * (crest.profile[ix - 1] + crest.profile[ix + 1]);
                        if (h > .76f)
                            v.z -= R * smooth((.64f - std::abs(q.y)) / .15f) * std::clamp(q.z - h + .012f, .0f, .17f);
                    }
                if (certify(p, bad, bridge) != Fit::clear)
                    p.rows = old;
            }
            parameterize(p);
            if ((inner || outer) && latitude(src.cranial, p.strand.path.front().p) < .845f)
                continue;
            if (emit.emit_planned_ribbon(p))
                return true;
        }
        return false;
    }

    // The seam has two finite ends. The last transverse lanes turn away
    // from one another there, exposing a wedge behind the whorl. Continue
    // the recessed hair along the measured bed and fan it out at each end.
    bool needs_long_return() const {
        return flow.tail_ties.empty() && !std::isfinite(crest.limit) &&
               (!crest.bounds.empty() || flow.has_updo_bun || src.cranial.head_radii.z >= 1.20f * R);
    }
    void crown_bed() {
        if (compact || (!flow.has_updo_bun && (!g.banks.inferred || (!crest.arched && crest.shallow() > .5f))))
            return;
        emit.foundation_budget = budget(g.ctx) * 30 / 100;
        // Longitudinal returns follow the measured scalp, below the
        // whorl. Sweep the three rails independently on the ellipsoid.
        const auto radii = src.cranial.head_radii;
        for (int lane : {0, -1, 1, -2, 2, -3, 3, -4, 4}) {
            for (int trial = 0; trial < 4; ++trial) {
                PlannedRibbon p;
                p.role = AH_CARD_LAYER_LINING;
                p.tile = card_v2_tile_for_lock(g.ctx, p.role, U32(emit.out.cards.size()));
                p.columns = 3;
                int supported = 0;
                for (int j = 0; j <= 18; ++j) {
                    auto &row = p.rows.emplace_back().position;
                    auto &normals = p.normals.emplace_back();
                    const float t = j / 18.f;
                    const float start = flow.has_updo_bun        ? 1.05f
                                        : flow.tail_ties.empty() ? (crest.bounds.empty() ? .29f : .68f)
                                                                 : .86f;
                    const float a = std::lerp(start, -1.08f, t);
                    for (int k = 0; k < 3; ++k) {
                        const float width = flow.has_updo_bun ? .14f : .117f;
                        float v = .14f * lane + width * (k - 1) * (1.f - .55f * smooth((t - .80f) / .20f));
                        float x = std::sin(a) * std::cos(v), y = std::sin(v), z = std::cos(a) * std::cos(v);
                        auto n = unit({x / radii.x, y / radii.y, z / radii.z});
                        auto q = head + Vec3f{x * radii.x, y * radii.y, z * radii.z};
                        auto hit = ray_cast(src.mesh, src.exterior_bvh, q + n * R, n * -1.f, 1.09f * R);
                        if (k == 1 && hit)
                            ++supported;
                        const float lift = .036f + (crest.bounds.empty() ? .021f : .018f) * trial + .012f * (lane & 1) +
                                           (k == 1 ? .012f : 0.f);
                        const auto bed =
                            ray_cast(src.scalp.mesh, src.scalp.bvh, q + n * (.68f * R), n * -1.f, 1.1f * R);
                        const float surface =
                            bed && crest.bounds.empty() ? std::max(0.f, dot(bed->position - q, n)) : 0.f;
                        row[k] = outside(src, q + n * (R * lift + surface),
                                         emit.margin + (crest.bounds.empty() ? .019f : .013f) * R);
                        normals[k] = n;
                    }
                }
                if (supported < 16)
                    break;
                for (int step = 0; crest.bounds.empty() && step < 4; ++step) {
                    const auto old = p.rows;
                    for (int j = 1; j < 18; ++j)
                        for (int k = 0; k < 3; ++k) {
                            auto &point = p.rows[j].position[k];
                            point = blend(point, (old[j - 1].position[k] + old[j + 1].position[k]) * .5f, .50f);
                            const auto gap = solid_gap(src, point);
                            point = point + p.normals[j][k] * std::max(emit.margin + .021f * R - gap, 0.f);
                        }
                }
                p.strand = e.anchor(p.rows.front().position[1], FeatureKind::sheet);
                U32 bad{};
                for (int pass = 0; crest.bounds.empty() && pass < 20 && certify(p, bad, true) == Fit::scalp; ++pass)
                    for (U32 j = bad; j <= bad + 1; ++j)
                        for (int k = 0; k < 3; ++k)
                            p.rows[j].position[k] = p.rows[j].position[k] + p.normals[j][k] * (.014f * R);
                if (certify(p, bad, true) != Fit::clear)
                    continue;
                settle(p, true);
                parameterize(p);
                if (emit.emit_planned_ribbon(p))
                    break;
            }
        }
    }
    // Follow a rolled lip along the part where the transverse fan alone
    // would leave the side of the ridge exposed. Start below its high
    // point and follow the departing branch all the way to the temple.
    void trace_lips() {
        const bool low = crest.shallow() > .5f;
        for (int side : {-1, 1}) {
            // On an overhanging brow the high lip turns away from the
            // opening. Its opposite continuation would bridge the part.
            if (!low && side * crest.cleft_y > 0.f)
                continue;
            Path lock;
            int previous = 80;
            for (int j = 0; j <= 35; ++j) {
                const float u = j / 35.f;
                const float release = smooth((u - .49f) / .51f);
                const int x = 72 + j;
                const float base = crest.valley[x];
                float best = -INFINITY;
                Vec3f hit{};
                for (int k = 0; k <= 29; ++k) {
                    const int a = low ? x : 111 + k;
                    const int b = low ? 80 + int(std::round(base * 60)) + side * (4 + k / 2) : 80 + side * j * 3 / 2;
                    const int index = low ? b : a;
                    const float h = (low ? crest.skin : crest.z)[a * CrestSurface::n + b];
                    if (h < .60f)
                        continue;
                    const float error = j ? (low ? .006f : .003f) * std::abs(index - previous) : .0f;
                    const float score = h - error - (low ? .003f * k : 0.f);
                    if (score > best) {
                        best = score;
                        hit = {(a - 80) / 60.f, (b - 80) / 60.f, h};
                    }
                }
                if (!std::isfinite(best))
                    break;
                previous = 80 + int(std::round(60.f * (low ? hit.y : hit.x)));
                if (low) {
                    hit.y += side * .24f * release;
                    const int b = std::clamp(80 + int(std::round(60.f * hit.y)), 23, 137);
                    hit.z = std::lerp(hit.z, std::max(.85f, crest.skin[x * CrestSurface::n + b]), release);
                }
                const float launch = smooth(1.f - u / (low ? .21f : .24f));
                if (!low) {
                    if (j > 22 && hit.z < 1.07f)
                        break;
                    hit.x -= .27f * launch;
                }
                hit.z += low ? .031f - .20f * launch : .024f - .25f * launch;
                const auto n = unit(Vec3f{.19f * hit.x, .44f * hit.y, 1.f});
                lock.push_back({outside(src, head + hit * R, emit.margin + .026f * R), n, {}, .07f * R});
            }
            if (lock.size() < 20)
                continue;
            for (int j = 0; j < 5; ++j)
                fair(lock, .66f);
            do {
                auto rail = fair_lock(lock, 12);
                for (int i = 0; i <= 20; ++i) {
                    const float f = i * .05f;
                    rail[i].width = (.032f + (low ? .048f : .024f) * smooth(f / .32f)) *
                                    (1.f - .93f * smooth((f - .75f) / .25f)) * R;
                }
                if (sculpt_lock(rail, false, AH_CARD_LAYER_BODY, side) || low)
                    break;
                lock.resize(lock.size() - 2);
            } while (lock.size() >= 21);
        }
    }

    // Local coordinates of the two intersecting undercoat courses. The
    // row normals come from the same ellipsoid as the fitted vertices.
    Vec3f lining_surface(float along, float offset, bool transverse, Vec3f &normal) const {
        const auto r = src.cranial.head_radii;
        const float x = transverse ? std::sin(offset) : std::sin(along) * std::cos(offset);
        const float y = transverse ? std::sin(along) * std::cos(offset) : std::sin(offset);
        const float z = std::cos(along) * std::cos(offset);
        normal = unit({x / r.x, y / r.y, z / r.z});
        return head + Vec3f{r.x * x, r.y * y, r.z * z};
    }

    // Retain an opaque scalp below an inferred part even where every
    // exposed lock is rising away from it. Follow the cranial ellipsoid,
    // not the exterior envelope of the arches.
    // A deep saddle also needs a diagonal return below the crossing
    // banks. Its ends stay beneath the launch and posterior counter-slope.
    std::vector<std::pair<U32, float>> trench_profiles;

    void trench_lining(bool front_return = false, float offset_y = 0.f, float across = 0.f) {
        if (!crest.arched || !g.banks.inferred)
            return;
        const bool shallow = crest.shallow() > .5f;
        const float side = std::copysign(1.f, crest.cleft_y);
        const float offset = front_return ? .112f : (shallow ? -.068f : 0.f) + offset_y;
        for (int attempt = 0; attempt < 7; ++attempt) {
            PlannedRibbon p;
            p.columns = 3;
            p.role = AH_CARD_LAYER_LINING;
            p.course = PlannedRibbon::Course::trench;
            p.buried = true;
            p.tile = card_v2_tile_for_lock(g.ctx, p.role, U32(emit.out.cards.size()));
            for (int j = 0; j <= 16; ++j) {
                auto &v = p.rows.emplace_back().position;
                auto &ns = p.normals.emplace_back();
                const float t = j / 16.f;
                const float a = front_return ? std::lerp(.685f, -.45f, t)
                                             : std::lerp(.46f, -.53f, t) + .16f * crest.shallow() +
                                                   (shallow ? 0.f : .076f * smooth(1.f - t * 3.f));
                const float center = front_return ? side * (offset - .316f * smooth((t - .32f) / .42f)) : offset;
                const float half = shallow ? .109f : .128f + .017f * smooth(1.f - t * 3.f);
                for (int k = 0; k < 3; ++k) {
                    const float u = center + (k - 1) * (half - .002f * attempt);
                    const float along = across ? std::lerp(-.58f, .58f, t) : a;
                    const float crossway = across ? across + (k - 1) * (.125f - .006f * attempt) : u;
                    const auto q = lining_surface(along, crossway, across != 0.f, ns[k]);
                    const float rise =
                        (front_return ? .040f : .025f) + .015f * attempt + .009f * (k == 1) + .12f * std::abs(offset_y);
                    v[k] = outside(src, q + ns[k] * (R * rise), emit.margin + .025f * R);
                }
            }
            p.strand = e.anchor(p.rows.front().position[1], FeatureKind::sheet);
            U32 bad{};
            for (int pass = 0; pass < 32 && certify(p, bad, true) == Fit::scalp; ++pass)
                for (U32 j = bad; j <= bad + 1; ++j)
                    for (int k = 0; k < 3; ++k)
                        p.rows[j].position[k] = p.rows[j].position[k] + p.normals[j][k] * (.009f * R);
            if (certify(p, bad, true) != Fit::clear)
                continue;
            settle(p, true);
            parameterize(p);
            if (emit.emit_planned_ribbon(p)) {
                if (shallow)
                    trench_profiles.emplace_back(U32(emit.courses.size() - 1), across);
                break;
            }
        }
    }

    // The initial admission count belongs to the pre-relaxation mesh.
    // Measure the actual current faces before fitting recessed roots.
    void refresh_contacts() {
        auto &c = emit.clearance;
        for (auto &f : c.faces)
            f.touched = false;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            c.admit(p.rows, p.columns, p.role, p.strand.feature, p.buried, true, id);
            for (const auto &[local, other] : c.witnesses) {
                c.faces[emit.out.cards[id].first_index / 3 + local].touched = true;
                c.faces[other].touched = true;
            }
        }
        c.touched = U32(std::count_if(c.faces.begin(), c.faces.end(), [](const auto &f) { return f.touched; }));
    }
    void part_returns() {
        if (!g.banks.inferred || !g.banks.split || compact)
            return;
        for (int end : {-1, 1}) {
            if (end == 1 && !crest.bounds.empty())
                continue;
            const bool gathered = !needs_long_return();
            for (int slot : {0, -1, 1, -2, 2, -3, 3, -4, 4}) {
                if (gathered && std::abs(slot) > 3)
                    continue;
                for (int attempt = 0; attempt < (gathered ? 1 : 6); ++attempt) {
                    const bool upper = attempt >= 4;
                    const float y0 = slot * (upper ? .088f : .102f);
                    const float depth = (slot % 2 ? .19f : .24f) + .22f * crest.thickness();
                    PlannedRibbon p;
                    p.columns = 3;
                    p.role = upper ? AH_CARD_LAYER_BASE : AH_CARD_LAYER_LINING;
                    p.tile = card_v2_tile_for_lock(g.ctx, p.role, U32(emit.out.cards.size()));
                    for (int j = 0; j <= 18; ++j) {
                        const float t = j / 18.f;
                        const float a = upper     ? std::lerp(.255f, 1.29f, t)
                                        : attempt ? std::lerp(.18f + .047f * attempt, 1.29f - .13f * (attempt - 1), t)
                                                  : t * 1.30f;
                        const float x =
                            end *
                            (.024f + (gathered ? .99f : std::min(1.08f, src.cranial.head_radii.x / R)) * std::sin(a));
                        const float lip = (g.banks.part.at(head.x + x * R).y - head.y) / R;
                        const float z = .16f + src.cranial.head_radii.z / R * std::cos(a);
                        const auto n = unit(Vec3f{end * std::sin(a), .58f * y0, std::cos(a)});
                        const float width = (upper     ? .128f
                                             : attempt ? .114f - .009f * attempt
                                                       : .105f) *
                                            (.80f + .20f * smooth(t * 4)) * (1.f - .59f * smooth((t - .83f) / .17f));
                        auto &v = p.rows.emplace_back().position;
                        auto &ns = p.normals.emplace_back();
                        for (int k = 0; k < 3; ++k) {
                            const float y = lip * (1.f - t) + y0 * (.65f + .86f * t) + end * (1 - k) * width;
                            auto q = head + Vec3f{x, y, z} * R;
                            auto bed = ray_cast(src.scalp.mesh, src.scalp.bvh, q + n * (1.1f * R), n * -1.f, 1.76f * R);
                            auto skin = ray_cast(src.mesh, src.exterior_bvh, q + n * (1.1f * R), n * -1.f, 1.62f * R);
                            if (skin)
                                q = skin->position - n * (R * depth);
                            if (bed) {
                                const float gap = dot(q - bed->position, n);
                                q = bed->position + n * std::clamp(gap, .019f * R, (slot % 2 ? .063f : .032f) * R);
                            }
                            if (attempt) {
                                const auto base = head + Vec3f{x, y, z - .13f} * R;
                                q = blend(base, q, upper ? .16f : .45f - .11f * attempt);
                                if (upper) {
                                    auto target = outside(src, q, emit.margin + .024f * R);
                                    if (skin) {
                                        const auto free = dot(skin->position - target, n);
                                        target = target + n * std::clamp(.43f * free, .0f, .08f * R);
                                    }
                                    q = target + n * (R * (attempt == 4 ? .017f : .046f));
                                }
                            }
                            v[k] = outside(src, q + n * (R * (k == 1 ? .006f : -.003f)),
                                           emit.margin + (.019f + .008f * attempt) * R);
                            ns[k] = n;
                        }
                    }
                    for (int pass = 0; pass < 6; ++pass) {
                        const auto before = p.rows;
                        for (int j = 1; j < 18; ++j)
                            for (int k = 0; k < 3; ++k) {
                                auto &v = p.rows[j].position[k];
                                v = outside(
                                    src, blend(v, (before[j - 1].position[k] + before[j + 1].position[k]) * .5f, .53f),
                                    emit.margin + .017f * R);
                            }
                    }
                    p.strand = e.anchor(p.rows.front().position[1], FeatureKind::sheet);
                    U32 bad{};
                    for (int repair = 0; !gathered && repair < 7; ++repair) {
                        if (certify(p, bad, true) != Fit::scalp)
                            break;
                        for (U32 j = bad; j <= bad + 1; ++j)
                            for (int k = 0; k < 3; ++k)
                                p.rows[j].position[k] = p.rows[j].position[k] + p.normals[j][k] * (.018f * R);
                    }
                    if (certify(p, bad, true) != Fit::clear)
                        continue;
                    settle(p, true);
                    parameterize(p);
                    if (emit.emit_planned_ribbon(p))
                        break;
                }
            }
        }
    }

    // The chart collapses in the direction of flow at the two ends of
    // the seam. A transverse return follows the local scalp across that
    // singularity instead of forcing the last two bank lanes to twist.
    void end_fan() {
        if (!g.banks.inferred || compact || !g.banks.split || !flow.tail_ties.empty() || flow.has_updo_bun ||
            src.cranial.head_radii.z < 1.20f * R)
            return;
        for (int end : {-1, 1})
            for (int side : {-1, 1})
                for (int i = 0; i < 5; ++i) {
                    PlannedRibbon p;
                    p.columns = 3;
                    p.role = AH_CARD_LAYER_BASE;
                    p.tile = card_v2_tile_for_lock(g.ctx, p.role, U32(emit.out.cards.size()));
                    const float offset = .34f + .094f * i;
                    const float y0 = (g.banks.part.at(head.x + end * offset * R).y - head.y) / R;
                    constexpr int steps = 18;
                    for (int j = 0; j <= steps; ++j) {
                        const float t = float(j) / steps;
                        const float a = 1.22f * t;
                        const float x = end * (offset + .34f * std::sin(a));
                        const float y = y0 * (1.f - t) + side * (.86f - .061f * i) * std::sin(a);
                        const float z = (src.cranial.head_radii.z / R - .36f * offset) * std::cos(a);
                        const auto n = unit(Vec3f{end * (.31f + .36f * t), side * .62f * t, std::cos(a)});
                        const auto b = unit(cross(Vec3f{end * .34f, side * (.86f - .061f * i), -std::sin(a)}, n));
                        const float width = .121f * (1.f - .67f * smooth((t - .82f) / .18f));
                        auto &v = p.rows.emplace_back().position;
                        auto &ns = p.normals.emplace_back();
                        for (int k = 0; k < 3; ++k) {
                            auto q = head + (Vec3f{x, y, z} + b * ((k - 1) * width)) * R;
                            const auto bed =
                                ray_cast(src.scalp.mesh, src.scalp.bvh, q + n * (.9f * R), n * -1.f, 1.5f * R);
                            if (bed)
                                q = blend(q, bed->position, .58f);
                            const float spacing = (i % 2 ? .025f : .054f) + (k == 1 ? .006f : .0f);
                            v[k] = outside(src, q + n * (R * spacing), emit.margin + spacing * R);
                            ns[k] = n;
                        }
                    }
                    for (int it = 0; it < 6; ++it) {
                        const auto rows = p.rows;
                        for (int j = 1; j < steps; ++j)
                            for (int k = 0; k < 3; ++k) {
                                const auto mean = (rows[j - 1].position[k] + rows[j + 1].position[k]) * .5f;
                                p.rows[j].position[k] =
                                    outside(src, blend(rows[j].position[k], mean, .58f), emit.margin + .021f * R);
                            }
                    }
                    p.strand = e.anchor(p.rows.front().position[1], FeatureKind::sheet);
                    U32 bad{};
                    for (int it = 0; it < 8 && certify(p, bad, true) == Fit::scalp; ++it)
                        for (U32 j = bad; j <= bad + 1; ++j)
                            for (int k = 0; k < 3; ++k)
                                p.rows[j].position[k] = p.rows[j].position[k] + p.normals[j][k] * (.022f * R);
                    if (certify(p, bad, true) != Fit::clear)
                        continue;
                    settle(p, true);
                    parameterize(p);
                    emit.emit_planned_ribbon(p);
                }
    }

    // At the end of a part the longitudinal chart has a vanishing
    // Jacobian. A transverse chart over the same scan carries the backing
    // across the diverging banks. Both wings sample the same surface.
    void transverse_undercoat(int end, bool seed = false) {
        const bool gathered = crest.bounds.empty() && (flow.has_updo_bun || !flow.tail_ties.empty());
        if (compact || (!gathered && (!g.banks.inferred || crest.bounds.empty())))
            return;
        constexpr int segments = 18, bands = 12, cols = 2 * bands + 5;
        struct Sample {
            Vec3f point, normal;
        };
        for (int side : {-1, 1}) {
            std::array<std::array<Sample, cols>, segments + 1> chart{};
            for (int i = 0; i < cols; ++i) {
                const float a = .14f + (i - 2) * .046f;
                const float x = end * (.16f + .86f * std::sin(a));
                const float z = .105f + src.cranial.head_radii.z / R * std::cos(a);
                const float part = (g.banks.part.at(head.x + x * R).y - head.y) / R;
                for (int j = 0; j <= segments; ++j) {
                    const float t = float(j) / segments;
                    const float sweep = 1.10f * t;
                    const float dy = std::sin(sweep);
                    const float y = part * (1.f - dy) + side * (1.05f * dy - .050f);
                    const float fall = 1.f - std::cos(sweep);
                    auto p = head + Vec3f{x * (1.f - .42f * fall), y, z - .87f * fall} * R;
                    auto n = unit(Vec3f{end * std::sin(a), side * dy, std::cos(a) * (1.f - fall)});
                    const auto hit = ray_cast(src.mesh, src.exterior_bvh, p + n * (.95f * R), n * -1.f, 1.43f * R);
                    const auto bed = ray_cast(src.scalp.mesh, src.scalp.bvh, p + n * (.65f * R), n * -1.f, 1.04f * R);
                    float low = bed ? dot(bed->position - p, n) / R : -.14f;
                    float high = hit ? dot(hit->position - p, n) / R : low;
                    const float dz = low + .27f * std::clamp(high - low, .0f, .37f);
                    chart[j][i] = {outside(src, p + n * (R * std::clamp(dz, -.21f, .24f)), emit.margin + .016f * R), n};
                }
            }
            for (int step = 0; step < 9; ++step) {
                const auto before = chart;
                for (int j = 0; j <= segments; ++j)
                    for (int i = 0; i < cols; ++i) {
                        auto &p = chart[j][i].point;
                        const auto &line = before[j];
                        if (i && i + 1 < cols)
                            p = p + ((line[i - 1].point + line[i + 1].point) * .5f - line[i].point) * .43f;
                        if (j && j < segments)
                            p = p + ((before[j - 1][i].point + before[j + 1][i].point) * .5f - line[i].point) * .43f;
                    }
            }
            for (int lane : {6, 8, 4, 10, 2, 7, 5, 9, 3, 11, 1}) {
                // Plant spaced anchors before the body is packed. Fill between
                // them afterwards, stopping short of the open forehead.
                const bool anchor =
                    end > 0 ? (lane == 7 || lane == 9) : (lane == 3 || lane == 5 || lane == 9 || lane == 1);
                if (gathered ? (lane < 3 || lane > 7) : (seed != anchor || (end > 0 && lane == 11)))
                    continue;
                const int center = lane * 2 + 2;
                for (int trial = 0; trial < 3; ++trial) {
                    PlannedRibbon p;
                    p.columns = 3;
                    if (end > 0)
                        p.course = PlannedRibbon::Course::front_return;
                    p.role = gathered ? AH_CARD_LAYER_LINING : AH_CARD_LAYER_BASE;
                    p.tile = card_v2_tile_for_lock(g.ctx, p.role, U32(emit.out.cards.size()));
                    const float spacing = (lane % 2 ? .047f : .021f) + .009f * trial + (side > 0 ? .007f : .0f);
                    for (int j = 0; j <= segments; ++j) {
                        auto &v = p.rows.emplace_back().position;
                        auto &ns = p.normals.emplace_back();
                        const float taper = (1.f - .69f * smooth((j - 14.f) / 4.f)) * (1.f - .135f * trial);
                        const auto &q = chart[j][center];
                        for (int k = 0; k < 3; ++k) {
                            const auto &b = chart[j][center + (k - 1) * side * end * 3];
                            const auto n = unit(blend(q.normal, b.normal, taper));
                            auto point =
                                blend(q.point, b.point, taper) + n * (R * (spacing + (k == 1 ? .007f : -.003f)));
                            v[k] = outside(src, point, emit.margin + .021f * R);
                            ns[k] = n;
                        }
                    }
                    if (end == 1) {
                        for (int step = 0; step < 8; ++step) {
                            bool valid = true;
                            std::array<float, segments + 1> raise{};
                            for (int j = 0; j < segments; ++j) {
                                if (emit.occupancy.clear(p.rows[j], p.rows[j + 1], 3, true))
                                    continue;
                                valid = false;
                                for (int k = std::max(j - 2, 0); k <= std::min(segments, j + 3); ++k)
                                    raise[k] =
                                        std::max(raise[k], .032f - .011f * std::max(0, std::max(j - k, k - j - 1)));
                            }
                            if (valid)
                                break;
                            for (int j = 0; j <= segments; ++j)
                                for (int k = 0; k < 3; ++k)
                                    p.rows[j].position[k].z += raise[j] * R;
                        }
                    }
                    p.strand = e.anchor(p.rows.front().position[1], FeatureKind::sheet);
                    U32 bad{};
                    for (int it = 0; it < 8 && certify(p, bad, true) == Fit::scalp; ++it)
                        for (U32 j = bad; j <= bad + 1; ++j)
                            for (int k = 0; k < 3; ++k)
                                p.rows[j].position[k] = p.rows[j].position[k] + p.normals[j][k] * (.018f * R);
                    if (certify(p, bad, true) != Fit::clear)
                        continue;
                    settle(p, true);
                    parameterize(p);
                    if (emit.emit_planned_ribbon(p))
                        break;
                }
            }
        }
    }

    // A lifted lip needs an outgoing course below the crest. Its tangent
    // turns around the open temple before the tips drop. Use the measured
    // roll to set the height and the actual front wall for the lateral sweep.
    void temple_sweep(float rise) {
        constexpr int steps = 18;
        for (int side : {-1, 1}) {
            for (int lane : {0, 1}) {
                PlannedRibbon p;
                p.columns = 3;
                p.course = lane == 0 ? PlannedRibbon::Course::temple : PlannedRibbon::Course::temple_outer;
                p.role = AH_CARD_LAYER_BODY;
                p.tile = card_v2_tile_for_lock(g.ctx, p.role, U32(emit.out.cards.size()));
                std::array<Vec3f, steps + 1> center, normal;
                for (int j = 0; j <= steps; ++j) {
                    const float t = j / float(steps);
                    const float x = .44f + .66f * std::sin(2.37f * t);
                    const float y = (g.banks.part.at(head.x + x * R).y - head.y) / R * (1.f - smooth(t * 2.f)) +
                                    side * (.068f + .94f * t * t + .105f * lane);
                    const float z = 1.08f + .29f * rise + .16f * lane - .70f * std::sin(1.52f * t) - .10f * t;
                    auto q = head + Vec3f{x, y, z} * R;
                    auto n =
                        unit(Vec3f{std::sin(std::min(1.52f, t * 3.2f)), side * t, std::cos(std::min(1.52f, t * 3.2f))});
                    auto hit = ray_cast(src.mesh, src.exterior_bvh, q + n * .78f * R, n * -1.f, 1.14f * R);
                    if (hit)
                        q = q + n * (.6f * std::clamp(dot(hit->position - q, n), -.09f * R, .17f * R));
                    center[j] = outside(src, q, emit.margin + .056f * R);
                    normal[j] = n;
                }
                for (int pass = 0; pass < 4; ++pass) {
                    const auto copy = center;
                    for (int j = 1; j < steps; ++j)
                        center[j] = blend(center[j], (copy[j - 1] + copy[j + 1]) * .5f, .52f);
                }
                for (int trial = 0; trial < 4; ++trial) {
                    p.rows.clear();
                    p.normals.clear();
                    for (int j = 0; j <= steps; ++j) {
                        const float t = j / float(steps);
                        const auto tangent = unit(center[std::min(steps, j + 1)] - center[std::max(0, j - 1)]);
                        auto across = unit(cross(tangent, normal[j]));
                        auto n = unit(cross(across, tangent));
                        const float w = (.046f + .107f * smooth(t / .25f)) * (1.f - .86f * smooth((t - .80f) / .20f)) *
                                        (1.f - .14f * trial);
                        auto &v = p.rows.emplace_back().position;
                        auto &ns = p.normals.emplace_back();
                        for (int k = 0; k < 3; ++k) {
                            auto q = center[j] +
                                     (across * ((k - 1) * w) + n * ((k == 1 ? .008f : -.004f) + .014f * trial)) * R;
                            if (g.banks.near(q, .04f * R))
                                q.y += side * std::max(.0f, .008f * R - side * g.banks.part.distance(q));
                            v[k] = outside(src, q, emit.margin + .022f * R);
                            ns[k] = n;
                        }
                    }
                    p.strand = e.anchor(p.rows.front().position[1], FeatureKind::sheet);
                    U32 bad{};
                    if (certify(p, bad) != Fit::clear)
                        continue;
                    settle(p, false);
                    parameterize(p);
                    if (latitude(src.cranial, p.strand.path.front().p) > .847f && emit.emit_planned_ribbon(p))
                        break;
                }
            }
        }
    }

    // A lifted forelock can turn back over an undercut in front of the
    // part. Follow the ridge across successive transverse scan sections.
    // Its two banks share the ridge station and the fitted cross-section.
    // Stack front and top sections along an arc through the crest. This
    // retains the overhang where a scalar height field is multi-valued.
    // Fit the inner roll in a frontal section. A sagittal ray aimed
    // through a crest can hit a different, higher lobe in front of it.
    // Follow the first continuous band above the opening. At a part
    // the two locks rise from separate roots, then curl out along the
    // measured brow. The margin is along the view plane, so a recessed
    // arch does not turn into an inward-pointing tuft.
    void brow_turns() {
        if (compact || crest.bounds.empty())
            return;
        const auto &view = emit.occupancy.views.front();
        for (int side : {-1, 1})
            for (int lane : {0, 1, 2}) {
                Path path;
                const float offset = (.048f + .116f * lane) * side;
                float lip = .91f;
                for (int j = 70; j >= 8; --j) {
                    int x = int(std::round(offset * 80.f));
                    float d = emit.occupancy.first(view, x, j);
                    if (d < .755f && emit.occupancy.opening(view, x, j))
                        break;
                    if (d > .755f)
                        lip = j / 80.f;
                }
                if (lip > .74f)
                    continue;
                const float drop = std::max(.475f, lip + .030f);
                for (int j = 0; j <= 32; ++j) {
                    const float t = j / 32.f;
                    const float beta = 1.07f * t + .12f;
                    const float y = offset + side * (.072f * (1.f - t) + .21f * lane * smooth((t - .80f) / .32f));
                    Vec3f n = unit({std::sin(beta), y * .32f, std::cos(beta)});
                    auto point = head + Vec3f{.998f * std::sin(beta), y, 1.04f * std::cos(beta)} * R;
                    auto hit = ray_cast(src.mesh, src.exterior_bvh, point + n * (.83f * R), n * -1.f, 1.17f * R);
                    float offset_n = hit ? dot(n, hit->position - point) / R : .02f;
                    const float lift = smooth(t / .39f);
                    point = point + n * (R * std::clamp(offset_n - .075f * (1.f - lift), .015f, .19f + .08f * lift));
                    const float height = dot(view.up, point - head) / R;
                    const float z = std::lerp(height, drop - .065f * lane, smooth((t - .65f) / .35f));
                    if (t > .60f) {
                        const auto depth = emit.occupancy.first(view, int(std::round(y * 80)), int(std::round(z * 80)));
                        const float depth0 = dot(view.look, point - head) / R;
                        const float d =
                            std::lerp(depth0, std::clamp(depth - .024f, .935f, 1.09f), smooth((t - .60f) / .28f));
                        point = head + (view.look * d + view.right * y + view.up * z) * R;
                    }
                    point = outside(src, point, emit.margin + .027f * R);
                    path.push_back(
                        {point, n, {}, R * (.073f + .052f * lift) * (1.f - .70f * smooth((t - .89f) / .11f))});
                }
                for (int j = 0; j < 6; ++j)
                    fair(path, .58f);
                auto lock = e.anchor(path.front().p, FeatureKind::bang);
                lock.feature_fit = true;
                lock.path = std::move(path);
                emit.emit(std::move(lock), AH_CARD_LAYER_BODY);
            }
    }
    void rolled_lips() {
        if (compact || (crest.bounds.empty() && !flow.has_updo_bun))
            return;
        const auto &view = emit.occupancy.views.front();
        for (int side : {1, -1})
            for (int lane : {0, 1, 2}) {
                Path path;
                const float y0 = side * (.075f + .144f * lane);
                for (int j = 0; j <= 18; ++j) {
                    const float u = j / 18.f;
                    const float x = .19f + .63f * u;
                    const float y = y0 + side * .08f * (1.f - u);
                    const auto h =
                        ray_cast(src.mesh, src.exterior_bvh, head + Vec3f{x, y, 2.2f} * R, {0, 0, -1}, 1.57f * R);
                    if (!h)
                        break;
                    auto n = unit(Vec3f{u * .52f, .32f * y, 1.f});
                    path.push_back({h->position - n * (.074f * R * (1.f - smooth(u / .48f))), n, {}, .088f * R});
                }
                if (path.size() < 10)
                    continue;
                const float start = dot(view.up, path.back().p - head) / R;
                for (int j = 1; j < 36; ++j) {
                    const float z = start - .033f * j;
                    const float y =
                        y0 + side * (flow.has_updo_bun ? .018f : .001f + .32f * lane) * smooth((.72f - z) / .83f);
                    const int i = int(std::round(y * 80)), k = int(std::round(z * 80));
                    const float d = emit.occupancy.first(view, i, k);
                    if (d < .76f)
                        break;
                    const auto p = head + (view.up * z + view.right * y + view.look * d) * R;
                    if (length(p - path.back().p) > .46f * R || emit.occupancy.empty(p))
                        break;
                    path.push_back({p, unit(Vec3f{1.f, .38f * y, z * .36f}), {}, .11f * R});
                }
                if (path.size() < 22)
                    continue;
                for (int j = 0; j < 5; ++j)
                    fair(path, .58f);
                for (size_t i = 0; i < path.size(); ++i)
                    path[i].width *= 1.f - .87f * smooth((float(i) / (path.size() - 1) - .78f) / .22f);
                auto lock = e.anchor(path.front().p, FeatureKind::bang);
                lock.feature_fit = true;
                lock.path = std::move(path);
                emit.emit(std::move(lock), AH_CARD_LAYER_BODY);
            }
    }
    void rolled_flanks() {
        if (crest.bounds.empty() || compact || crest.shallow() > .5f)
            return;
        // Sweep the azimuth of each bank in the sagittal plane. The
        // measured radius preserves the high return at the occiput as
        // well as the rolled lip between the brow and the part.
        for (int sign : {-1, 1})
            for (int side : {-1, 1})
                for (int lane = 0; lane < 5; ++lane) {
                    Path path;
                    for (int j = 0; j <= 36; ++j) {
                        const float u = j / 36.f;
                        const float a = sign * (.05f + 1.33f * u);
                        const Vec3f n{std::sin(a), 0, std::cos(a)};
                        const float y = side * (.105f + .137f * lane + (sign > 0 ? .16f : .08f) * u * u);
                        const auto o = head + Vec3f{0, y, 0} * R;
                        auto h = ray_cast(src.mesh, src.exterior_bvh, o + n * (2.5f * R), n * -1.f, 1.8f * R);
                        if (!h || (!path.empty() && length(h->position - path.back().p) > .40f * R))
                            break;
                        const auto rise = smooth(u / .26f);
                        auto p = h->position + n * (R * std::lerp(-.085f, .024f, rise));
                        if (p.z > head.z + .87f * R && sign > 0) {
                            const auto roof = crest.height(p);
                            p.z += std::clamp(roof - p.z, 0.f, .19f * R) * rise;
                        }
                        if (sign > 0 && emit.occupancy.empty(p))
                            break;
                        path.push_back({p, unit(n + Vec3f{0, .52f * y, 0}), {}, R * (.066f + .046f * rise)});
                    }
                    if (path.size() < 16)
                        continue;
                    for (auto j = 0u; j < path.size(); ++j)
                        path[j].width *= 1.f - .86f * smooth((float(j) / (path.size() - 1) - .73f) / .27f);
                    for (int j = 0; j < 4; ++j)
                        fair(path, .53f);
                    auto lock = e.anchor(path.front().p, sign > 0 ? FeatureKind::bang : FeatureKind::posterior);
                    lock.path = std::move(path);
                    lock.feature_fit = true;
                    emit.emit(std::move(lock), AH_CARD_LAYER_BODY);
                }
    }
    void rolled_crests() {
        if (crest.bounds.empty() || compact)
            return;
        for (int side : {-1, 1}) {
            for (int lane : {0, 1, 2}) {
                Path ridge;
                for (int i = 0; i <= 36; ++i) {
                    const float u = i / 36.f;
                    const float bend = u * 2.15f - .45f;
                    const float y = side * (.078f + .108f * lane + .69f * u * u);
                    auto n = unit(Vec3f{std::sin(bend), .36f * y, std::cos(bend)});
                    auto origin = head + Vec3f{.65f, y, .65f - .46f * u * u} * R;
                    auto h = ray_cast(src.mesh, src.exterior_bvh, origin + n * (1.55f * R), n * -1.f, 1.75f * R);
                    if (!h)
                        continue;
                    auto q = h->position;
                    if (g.banks.near(q, .09f * R))
                        q.y += side * std::max(0.f, .078f * R - side * g.banks.part.distance(q));
                    q.z -= R * .10f * (1.f - smooth(u / .24f));
                    ridge.push_back(
                        {q, n, {}, (.086f + .045f * smooth(u / .23f)) * (1.f - .84f * smooth((u - .73f) / .27f)) * R});
                }
                if (ridge.size() < 22)
                    continue;
                for (int j = 0; j < 5; ++j)
                    fair(ridge, .54f);
                auto lock = e.anchor(ridge.front().p, FeatureKind::bang);
                lock.path = std::move(ridge);
                lock.feature_fit = true;
                emit.emit(std::move(lock), AH_CARD_LAYER_BODY);
            }
        }
    }

    void forelock() {
        if (crest.bounds.empty() || compact)
            return;
        const auto first = crest.profile.begin() + 113;
        const auto peak = std::max_element(first, first + 24);
        const float relief = *peak - *std::min_element(first - 6, peak);
        temple_sweep(relief);
        if (crest.arched || relief < .12f || *peak < 1.f)
            return;
        for (int side : {-1, 1}) {
            const float origin = float(peak - crest.profile.begin() - 80) / 60.f;
            const float lip = (g.banks.part.at(head.x + origin * R).y - head.y) / R;
            constexpr int count = 18;
            std::array<Vec3f, count + 1> ridge;
            int ix = int(peak - crest.profile.begin());
            for (int j = 0; j <= count; ++j) {
                const float y = lip + side * (.019f + j * .060f);
                const int iy = std::clamp(80 + int(std::round(y * 60)), 2, 158);
                float best = 0;
                int at = ix;
                for (int i = std::max(92, ix - 5); i <= std::min(150, ix + 5); ++i) {
                    const auto p = crest.z.begin() + i * CrestSurface::n + iy;
                    const auto h = *std::max_element(p - 2, p + 3) - .008f * std::abs(i - ix);
                    if (h > best) {
                        best = h;
                        at = i;
                    }
                }
                ix = at;
                const float z = j ? std::clamp(best, ridge[j - 1].z - .104f, ridge[j - 1].z + .057f) : *peak;
                ridge[j] = {(ix - 80) / 60.f, y, z};
            }
            for (int pass = 0; pass < 3; ++pass) {
                const auto a = ridge;
                for (int j = 1; j < count; ++j)
                    ridge[j] = (a[j - 1] + a[j] * 2.f + a[j + 1]) * .25f;
            }
            for (int lane : {0, -1, 1}) {
                for (int trial = 0; trial < 3; ++trial) {
                    PlannedRibbon p;
                    p.role = AH_CARD_LAYER_BODY;
                    p.columns = 3;
                    p.tile = card_v2_tile_for_lock(g.ctx, p.role, U32(emit.out.cards.size()));
                    for (int j = 0; j <= count; ++j) {
                        const auto t = unit(ridge[std::min(count, j + 1)] - ridge[std::max(0, j - 1)]);
                        const auto b = Vec3f{float(side), 0, 0};
                        const auto normal = unit(cross(b, t));
                        auto &v = p.rows.emplace_back().position;
                        auto &ns = p.normals.emplace_back();
                        const float taper = 1.f - .88f * smooth((j - 13.f) / 5.f);
                        for (int k = 0; k < 3; ++k) {
                            auto q = ridge[j] + b * (.086f * lane + (.064f + .010f * trial) * taper * (k - 1));
                            q.x -= .037f * smooth(1.f - j / 4.f);
                            const auto point = head + q * R;
                            const float observed = crest.surface(point);
                            const float drop = std::clamp(q.z - observed, 0.f, .112f);
                            q.z -= lane ? .064f + .69f * drop : k == 1 ? -.006f : .079f + .49f * drop;
                            if (trial == 0 && q.x > ridge[j].x) {
                                const auto high =
                                    crest.profile[std::clamp(80 + int(std::round(q.x * 60)), 0, CrestSurface::n - 1)];
                                if (high > .7f)
                                    q.z -= std::clamp(q.z - high, 0.f, .060f);
                            }
                            v[k] = outside(src, head + q * R, emit.margin + .025f * R);
                            ns[k] = normal;
                        }
                    }
                    p.strand = e.anchor(p.rows.front().position[1], FeatureKind::bang);
                    U32 bad{};
                    if (!trim_rim(p) || certify(p, bad) != Fit::clear)
                        continue;
                    settle(p, false);
                    parameterize(p);
                    if (latitude(src.cranial, p.strand.path.front().p) > .845f)
                        if (emit.emit_planned_ribbon(p))
                            break;
                }
            }
        }
    }

    // A lane can lose its scan at an undercut. After the interior has been
    // fitted, the outgoing locks supply both a measured continuation and a
    // local frame for the outside of that curl. Retain the root and use one
    // rod and one UV interval through the join.
    bool accept_join(U32 id, PlannedRibbon &fit, std::optional<U32> allowance, bool whole_blade = false) {
        auto &c = emit.clearance;
        const auto &p = emit.courses[id];
        if (sculpted(p.strand.feature) || (!whole_blade && p.course == PlannedRibbon::Course::blade) ||
            emit.covers_fringe(fit) ||
            emit.crosses_nape(fit))
            return false;
        const bool inner = layer_rank(p.role) < 2;
        U32 bad{};
        if (certify(fit, bad, (inner || p.fitted_lock()) && g.banks.inferred) != Fit::clear)
            return false;
        if ((fit.strand.attached && !emit.rooted(fit, id)) || !emit.occupancy.accepts(fit))
            return false;
        const auto &candidate = fit.support_tier ? fit : p;
        if (!c.admit(fit.rows, 3, candidate.role, candidate.strand.feature, candidate.buried,
                     candidate.strand.collar, id))
            return false;
        if (allowance && c.added() > *allowance)
            return false;
        parameterize(fit);
        auto arc = stations(fit.strand.path);
        const float len = arc.back();
        if (len < std::max(3.85f * c.candidate.width, .71f * R))
            return false;
        for (auto &a : arc)
            a = std::lerp(p.arc.front(), p.arc.back(), a / len);
        fit.arc = std::move(arc);
        // The physical route and the settled render strip must share the
        // same emergence, including when the first visible row recedes.
        emit.bindings[id].hidden = motion_route(src, fit.strand, fit.strand.path.front().p);
        const auto first = emit.out.cards[id].first_vertex;
        for (U32 j = 0; j < fit.rows.size(); ++j) {
            auto &row = fit.rows[j];
            row.color = emit.row_pigment(row);
            for (int k = 0; k < 3; ++k)
                for (int channel = 0; channel < 3; ++channel)
                    emit.out.vertices[first + 3 * j + k].linear_rgba[channel] = row.color[channel];
        }
        update_course(id, std::move(fit), whole_blade);
        return true;
    }

    std::set<U32> joined;
    void join_fall(U32 id, U32 hits) {
        const auto &p = emit.courses[id];
        const auto &a = p.strand.path;
        const int last = int(a.size()) - 1;
        const auto end = (a.back().p - head) * (1.f / R);
        if (p.strand.feature == FeatureKind::bang || (end.x > .58f && std::abs(end.y) < .76f) ||
            a.back().p.z < head.z - .52f * R)
            return;
        const bool temple =
            p.course == PlannedRibbon::Course::temple || p.course == PlannedRibbon::Course::temple_outer;
        int j = temple ? last - 8 : last - 6;
        while (j > 6 && a[j].p.z < head.z + .31f * R)
            --j;
        if (j < 5 || a[j].p.z > head.z + .94f * R)
            return;
        auto o = a[j].p;
        auto t = unit(o - a[j - 1].p);
        if (!temple && t.z > -.28f)
            return;
        const auto n = p.normals[j][1];
        const auto edge = p.rows[j].position[2] - p.rows[j].position[0];
        const float width = length(edge);
        struct Match {
            float cost;
            U32 id;
            int join;
        };
        std::vector<Match> matches;
        for (U32 k = 0; k < emit.courses.size(); ++k) {
            const auto &q = emit.courses[k];
            const auto &b = q.strand.path;
            if (k == id || joined.contains(k) || q.strand.feature == FeatureKind::bang || q.columns != 3 ||
                q.strand.collar || q.buried || sculpted(q.strand.feature) || q.strand.feature == FeatureKind::ahoge ||
                q.role != AH_CARD_LAYER_BODY || (!temple && b.front().p.z > head.z + .50f * R) ||
                b.back().p.z > a.back().p.z - .32f * R || b.back().p.z > head.z - (temple ? .66f : .24f) * R ||
                (!temple && length(b.front().p - o) > 1.18f * R))
                continue;
            float best = 1.f;
            int pick = 0;
            for (int l = 1; l + 4 < int(b.size()); ++l) {
                const auto d = (b[l].p - o) * (1.f / R);
                const float s = dot(d, t);
                if (s < .24f || s > 1.06f || d.z > -.19f)
                    continue;
                const auto bt = unit(b[l + 1].p - b[l - 1].p);
                if (dot(t, bt) < .56f || (b[l].p.y - head.y) * (o.y - head.y) < 0.f || dot(n, q.normals[l][1]) < .36f ||
                    length(d - t * s) > .25f ||
                    (p.strand.component != q.strand.component &&
                     (p.strand.attachment < 0 || p.strand.attachment != q.strand.attachment)))
                    continue;
                const float normal = dot(n, d);
                const float cost = length(d - t * s) + .18f * (1.f - dot(t, bt)) + .11f * std::abs(s - .59f) -
                                   .25f * normal + .25f * (1.f - dot(q.normals[l][1], n));
                if (cost < best) {
                    best = cost;
                    pick = l;
                }
            }
            if (best < (temple ? .79f : .54f))
                matches.push_back({best, k, pick});
        }
        std::ranges::sort(matches, {}, &Match::cost);
        if (matches.size() > (temple ? 16u : 5u))
            matches.resize(temple ? 16 : 5);
        std::vector<PlannedRibbon> crowded;
        for (auto m : matches) {
            const auto &q = emit.courses[m.id];
            const auto &b = q.strand.path;
            const int k = m.join;
            auto end = b[k].p + q.normals[k][1] * (.048f * R);
            const auto exit = unit(b[k + 1].p - b[k - 1].p);
            const auto span = length(end - o);
            Path fall;
            for (int l = 0; l <= 9; ++l) {
                const float u = l / 9.f, v = 1.f - u;
                const auto pos = blend(o, end, smooth(u)) + (t * v - exit * u) * (span * u * v);
                fall.push_back({pos, unit(blend(n, q.normals[k][1], smooth(u)))});
            }
            for (int l = k + 1; l < int(b.size()); ++l)
                fall.push_back({b[l].p + q.normals[l][1] * (.048f * R), q.normals[l][1]});
            const auto arc = stations(fall);
            if (arc.back() > (last - j) * (temple ? .43f : .36f) * R)
                continue;
            auto samples = resample(fall, arc, last - j + 1);
            auto fit = p;
            Vec3f lateral = unit(edge), prev = t;
            for (int l = j + 1; l <= last; ++l) {
                const int u = l - j;
                const auto &s = samples[u];
                const auto along = unit(samples[std::min(last - j, u + 1)].p - samples[u - 1].p);
                lateral = transport_section(lateral, prev, along);
                auto across = unit(cross(along, s.n));
                lateral = unit(blend(lateral, across * (dot(lateral, across) > 0 ? 1.f : -1.f), .38f));
                const auto normal = unit(cross(lateral, along));
                const float f = float(u) / (last - j);
                const float w = std::lerp(width, .235f * R, smooth(f)) * (1.f - .91f * smooth((f - .54f) / .46f));
                for (int c = 0; c < 3; ++c) {
                    auto &pt = fit.rows[l].position[c];
                    const auto target = s.p + (lateral * (.5f * (c - 1)) + normal * (c == 1 ? .032f : -.014f)) * w;
                    pt = blend(pt, target, smooth(u / 2.f));
                    fit.normals[l][c] = normal;
                }
                prev = along;
            }
            if (temple) {
                // A sparse guide may turn twice between stations. Filter
                // the shared centre only, preserving camber and roll.
                for (int pass = 0; pass < 3; ++pass) {
                    auto before = fit.rows;
                    for (int l = j + 1; l < last; ++l) {
                        const auto center = before[l].position[1];
                        const auto left = before[l - 1].position[1] - center;
                        const auto right = before[l + 1].position[1] - center;
                        const float bend = 1.f + dot(unit(left), unit(right));
                        const float scale = std::min(.48f, .65f * std::sqrt(std::max(.0f, bend)));
                        auto shift = (left + right) * (.5f * scale);
                        shift = shift * std::min(1.f, .034f * R / std::max(length(shift), .001f * R));
                        for (int k = 0; k < 3; ++k)
                            fit.rows[l].position[k] = before[l].position[k] + shift;
                    }
                }
            }
            if (accept_join(id, fit, hits + (temple ? 13 : 5))) {
                joined.insert(id);
                joined.insert(m.id);
                return;
            }
            if (temple)
                crowded.push_back(std::move(fit));
        }
        // Prefer a distinct open lane over forcing two tips down the same
        // curl. Only settle contacting continuations if all lanes were busy.
        for (auto &fit : crowded) {
            U32 bad{};
            if (certify(fit, bad) == Fit::clear && separate_local(fit, false, id) && accept_join(id, fit, hits + 13)) {
                joined.insert(id);
                return;
            }
        }
    }

    // Secondary wisps rise from inside an existing lock. The tracing stage
    // can consume the tapered prefix while following a clump underground.
    // Reconstruct that buried end in physical distance, including both wings.
    void nest_root(U32 id, U32 hits) {
        const auto &p = emit.courses[id];
        auto arc = stations(p.strand.path);
        const auto q = (p.strand.path.front().p - head) * (1.f / R);
        const float projection = crest.bounds.empty() ? 1.f : smooth((q.x + 1.46f) / .63f);
        const float rise = smooth((q.z + .16f) / .32f) * projection;
        if (rise == 0.f || q.z > .30f)
            return;
        const auto outward = unit(Vec3f{q.x, q.y, 0});
        const auto w = length(p.rows.front().position[2] - p.rows.front().position[0]);
        for (float depth : {.10f, .065f, .035f}) {
            auto fit = p;
            const float flare =
                flow.has_updo_bun ? smooth((std::hypot(q.x, q.y) - 1.23f) / .48f) * smooth((q.x + .05f) / .6f) : 0.f;
            const float reach = std::min((.42f + .33f * flare) * R, arc.back() * (.38f + .21f * flare));
            for (U32 j = 0; j < p.rows.size() && arc[j] < reach; ++j) {
                auto &v = fit.rows[j].position;
                const float f = rise * (1.f - smooth(arc[j] / reach));
                auto n = unit(blend(outward, p.normals[j][1], .34f));
                // Keep the origin on the same section rather than dragging
                // an emerging strand uphill when entering the bed.
                n.z = 0.f;
                const auto center = v[1];
                const float taper =
                    std::max(smooth((w / R - .025f) / .10f), .89f * flare * smooth(arc[j] / (.11f * R))) * f;
                for (int k = 0; k < 3; ++k) {
                    const auto a = blend(v[k], center, .54f * taper);
                    v[k] = a - n * (R * f * depth);
                }
            }
            if (accept_join(id, fit, hits + (flare > .5f ? 10 : 4)))
                break;
        }
    }

    void arch_return(U32 id, U32 hits) {
        const auto &p = emit.courses[id];
        const float side = std::copysign(1.f, p.rows.back().position[1].y - head.y);
        auto fit = p;
        for (auto &row : fit.rows)
            for (int k = 0; k < 3; ++k) {
                auto &v = row.position[k];
                const auto q = (v - head) * (1.f / R);
                const float part = (g.banks.part.at(v.x).y - head.y) / R;
                const float u = std::max(0.f, side * (q.y - part));
                const float central = smooth(1.f - u / .42f);
                const float amount = central * smooth((q.x - .32f) / .37f);
                const float height = .85f + .025f * (1.f - crest.shallow());
                const float lift = amount * std::max(0.f, height - q.z);
                // Clearance for the lower wing as the bank turns away from
                // the viewer. Offset the complete shoulder, not just its edge.
                const float seat = crest.shallow() * smooth((.38f - u) / .25f) * smooth((q.x - .55f) / .20f);
                v.z += R * (lift * .70f + .053f * seat);
                v.x -= R * lift * .14f;
                v.y += R * side * amount * (.055f + .17f * std::max(0.f, height - q.z));
            }
        // Recheck the entire wing in the three source projections. If
        // a corner meets air, carry the correction back along its bank.
        for (int pass = 0; pass < 8; ++pass) {
            std::vector<float> lift(fit.rows.size());
            bool valid = true;
            for (int j = 1; j < int(fit.rows.size()); ++j) {
                if (emit.occupancy.clear(fit.rows[j - 1], fit.rows[j], 3, true))
                    continue;
                valid = false;
                for (int k = std::max(0, j - 4); k <= std::min(int(fit.rows.size()) - 1, j + 3); ++k)
                    lift[k] = std::max(lift[k], .021f * smooth(1.f - std::max(0, std::max(j - 1 - k, k - j)) * .25f));
            }
            if (valid)
                break;
            for (U32 j = 0; j < lift.size(); ++j)
                for (int k = 0; k < 3; ++k)
                    fit.rows[j].position[k].z += R * lift[j];
        }
        if (accept_join(id, fit, hits + 30))
            return;
        // If the lip has an undercut the lateral move itself can leave
        // the hair mass. Seat the strand back under the crest instead.
        for (float turn : {.145f, .095f, .05f}) {
            fit = p;
            for (U32 j = 0; j < fit.rows.size(); ++j)
                for (int k = 0; k < 3; ++k) {
                    auto &v = fit.rows[j].position[k];
                    const float f = smooth(1.f - j / 3.8f);
                    v.y += side * R * f * .039f;
                    v.z += R * f * turn;
                    v.x -= R * f * turn * .54f;
                }
            if (accept_join(id, fit, hits + 26))
                return;
        }
    }

    // Fit each of the three rails through the shoulder with the same
    // physical parameter. Hermite boundary slopes come from the incoming
    // and outgoing strips, so there is no width or twist reset at the join.
    void fair_shoulder(U32 id, U32 hits) {
        const auto &p = emit.courses[id];
        const auto &path = p.strand.path;
        const int last = int(path.size()) - 1;
        const int mid = int(p.shoulder);
        if (mid < 4 || last - mid < 4 || path.back().p.z > head.z - 1.30f * R)
            return;
        const auto a = stations(path);
        const auto width = [&](int i) { return length(p.rows[i].position[2] - p.rows[i].position[0]); };
        const float ratio = width(mid) / std::max(.001f * R, width(mid + 1));
        const auto before = unit(path[mid].p - path[mid - 1].p), after = unit(path[mid + 1].p - path[mid].p);
        if (ratio > .76f && ratio < 1.32f && dot(before, after) > .92f)
            return;
        for (int half : {2, 3}) {
            auto fit = p;
            const int lo = mid - half, hi = mid + half;
            const float span = a[hi] - a[lo];
            for (int j = lo + 1; j < hi; ++j) {
                const float u = (a[j] - a[lo]) / span, v = 1.f - u;
                for (int k = 0; k < 3; ++k) {
                    const auto point = [&](int j) { return p.rows[j].position[k]; };
                    const auto t = (point(lo) - point(lo - 1)) * (span / (a[lo] - a[lo - 1]));
                    const auto s = (point(hi + 1) - point(hi)) * (span / (a[hi + 1] - a[hi]));
                    const auto target = blend(point(lo), point(hi), smooth(u)) + (t * v - s * u) * (u * v);
                    // Do not flatten a wave that turns inside this interval.
                    const auto d = target - point(j);
                    fit.rows[j].position[k] = point(j) + d * std::min(1.f, .075f * R / std::max(.0001f * R, length(d)));
                }
            }
            if (accept_join(id, fit, hits + 3))
                return;
        }
        // With neighbouring sheets on both sides there may be no room
        // to move a full rail. Ease the width on the existing centreline.
        auto fit = p;
        for (int j = mid - 1; j <= mid + 2; ++j) {
            auto &v = fit.rows[j].position;
            const float target = std::lerp(width(mid - 2), width(mid + 3), smooth((j - mid + 2.f) / 5.f));
            const float scale = std::clamp(target / std::max(width(j), .001f * R), .77f, 1.23f);
            for (int c : {0, 2})
                v[c] = blend(v[1], v[c], scale);
        }
        accept_join(id, fit, hits + 2);
    }

    // A lateral extremum is especially sensitive to a flow trace
    // overshooting its last reliable support. Turn the whole distal arc
    // back onto the same flank without snapping its three tips together.
    void follow_flank(U32 id) {
        const auto &p = emit.courses[id];
        const auto tip = p.strand.path.back().p;
        const auto q = (tip - head) * (1.f / R);
        if (q.z > .82f || q.z < -1.65f || std::abs(q.y) < .84f)
            return;
        const auto hit = nearest_exterior(src, tip, .50f * R);
        if (!hit || hit->distance < .10f * R)
            return;
        auto v = hit->position - tip;
        if (v.y * q.y > 0.f)
            return;
        const auto last = U32(p.rows.size()) - 1;
        const auto arc = stations(p.strand.path);
        const float length_scale = std::min(arc.back() * .60f, std::max(.55f * R, 3.f * hit->distance));
        auto &c = emit.clearance;
        if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
            return;
        const auto hits = c.added();
        for (float gain : {.94f, .68f, .42f}) {
            auto fit = p;
            for (U32 j = 1; j <= last; ++j) {
                const float u = smooth(1.f - (arc.back() - arc[j]) / length_scale);
                for (int k = 0; k < 3; ++k)
                    fit.rows[j].position[k] = p.rows[j].position[k] + v * (gain * u);
            }
            if (accept_join(id, fit, hits + 2))
                return;
        }
    }

    // Finish a bank along the same surface when no downstream course
    // matches. Transport the original taper as one unit so no secondary
    // ribbon or common termination plane is introduced.
    void extend_hem(U32 id) {
        auto &c = emit.clearance;
        const auto &p = emit.courses[id];
        const auto &path = p.strand.path;
        const int last = int(path.size()) - 1;
        const auto q = (path.back().p - head) * (1.f / R);
        if (q.z > .49f || (std::abs(q.y) < .72f && q.x > -.58f) || q.x > .86f || !crest.bounds.empty() ||
            flow.has_updo_bun || !flow.tail_ties.empty())
            return;
        auto d = unit(path.back().p - path[last - 3].p);
        if (gathered_sides)
            d = unit(d + Vec3f{0.f, 0.f, -.58f});
        if (d.z > -.28f)
            return;
        if (gathered_sides && q.z < .12f && q.z > -.44f &&
            c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id)) {
            const auto hits = c.added();
            const auto end = path.back().p + d * (.29f * R);
            if (has_exterior_within(src, end, .28f * R)) {
                auto fit = p;
                for (int j = last - 4; j <= last; ++j)
                    for (int k = 0; k < 3; ++k) {
                        auto &v = fit.rows[j].position[k];
                        v = outside(src, v + (end - path.back().p) * smooth((j - last + 4) * .25f),
                                    emit.margin + .015f * R);
                    }
                if (accept_join(id, fit, hits + 7))
                    return;
            }
        }
        const auto branch = nearest_exterior(src, path.back().p, .23f * R, {});
        if (!branch)
            return;
        if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
            return;
        auto hits = c.added();
        auto tip = path.back().p;
        const auto surface = src.faces[branch->ref.face].component;
        for (int j = 1; j <= 13; ++j) {
            const auto next = tip + d * (.071f * R);
            auto h = nearest_exterior(src, next, .17f * R, {{}, -1.f, surface});
            if (!h || std::abs(dot(h->position - next, p.normals.back()[1])) > .115f * R)
                break;
            // Use the actual tip's surface component. A bank assembled
            // from votes can have the scalp component on its binding.

            auto follow = blend(next, h->position, .40f);
            if (follow.z > tip.z - .012f * R)
                break;
            d = unit(blend(d, unit(follow - tip), .25f));
            tip = follow;
        }
        const auto delta = tip - path.back().p;
        if (delta.z > -.10f * R)
            return;
        // Spread the advance across the tapered end first. When the
        // interior of the bank is interlocked, keep the upper spans in
        // place and let just the free end follow the outgoing tangent.
        for (float scale : {1.f, .78f, .54f, .34f})
            for (int count : {5, 3, 2}) {
                if (length(delta) * scale > R * .19f * count)
                    continue;
                auto fit = p;
                for (int j = last - count; j <= last; ++j) {
                    auto &v = fit.rows[j].position;
                    const float w = smooth(float(j - last + count) / count);
                    for (int k : {0, 2})
                        v[k] = blend(v[k], v[1], .34f * w);
                    for (int k = 0; k < 3; ++k)
                        v[k] = outside(src, v[k] + delta * (scale * w), emit.margin + .013f * R);
                }
                if (accept_join(id, fit, hits + 4))
                    return;
                if (separate_local(fit, false, id) && accept_join(id, fit, hits + 5))
                    return;
            }
    }
    void complete_banks() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.collar || p.buried || p.recessed || p.paired || sculpted(p.strand.feature) ||
                p.strand.feature == FeatureKind::ahoge)
                continue;
            if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            if (p.course == PlannedRibbon::Course::temple) {
                auto fit = p;
                for (auto &row : fit.rows)
                    for (int k = 0; k < 3; ++k) {
                        auto &v = row.position[k];
                        const auto q = (v - head) * (1.f / R);
                        const float w = smooth((q.x - .67f) / .28f) * smooth((1.f - q.z) / .25f);
                        const float curl = .067f * w;
                        v.y -= R * std::copysign(std::min(.55f * std::abs(q.y), curl), q.y) *
                               smooth((1.05f - std::abs(q.y)) / .40f);
                        v.z -= R * curl * 1.25f * crest.shallow() * smooth(std::abs(q.y) / .46f);
                    }
                accept_join(id, fit, c.added() + 13);
            } else if (p.course == PlannedRibbon::Course::front_return)
                arch_return(id, c.added());
            else if (p.course == PlannedRibbon::Course::bank || p.course == PlannedRibbon::Course::arch) {
                if (p.shoulder)
                    fair_shoulder(id, c.added());
                else
                    join_fall(id, c.added());
            } else if (layer_rank(p.role) >= 2 || (flow.has_updo_bun && p.role == AH_CARD_LAYER_LINING))
                nest_root(id, c.added());
            if (p.course == PlannedRibbon::Course::temple || p.course == PlannedRibbon::Course::temple_outer) {
                if (c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                    join_fall(id, c.added());
            }
            if (!crest.bounds.empty() && layer_rank(p.role) >= 2)
                follow_flank(id);
            if (p.strand.feature == FeatureKind::sheet && p.role == AH_CARD_LAYER_BODY &&
                p.strand.path.front().p.z > head.z + .64f * R && p.strand.path.back().p.z > head.z - .49f * R)
                extend_hem(id);
            if ((p.strand.feature == FeatureKind::decorative_curl || p.strand.feature == FeatureKind::cheek_petal) &&
                p.strand.path.front().p.z > head.z + .60f * R && std::abs(p.strand.path.back().p.y - head.y) > .78f * R)
                extend_hem(id);
        }
    }

    // Trace a single sculpted lobe. The search plane rotates from the
    // part to the shoulder. Consecutive hits follow the same radial branch
    // and may turn back in X, Y or Z. There is no transverse surface fit.
    Path ridge_trace(const BundleSupport &support, float u, int side, float inset) const {
        const float seam = .52f - 1.02f * u;
        const float angle = .28f + (pi - .30f) * u;
        const Vec3f out{std::cos(angle), side * std::sin(angle), 0};
        const Vec3f across{-std::sin(angle), side * std::cos(angle), 0};
        const auto lip = g.banks.part.at(head.x + seam * R);
        const int x = std::clamp(80 + int(std::round(seam * 60.f)), 14, 146);
        const float origin = std::lerp((lip.y - head.y) / R, crest.valley[x], g.banks.inferred ? .75f : 0.f);
        Path trace;
        float offset = 0;
        for (int j = 0; j <= 30; ++j) {
            const float t = j / 30.f;
            const float open = std::sin(.5f * pi * t), rise = std::cos(.5f * pi * t);
            const auto normal = out * open + Vec3f{0, 0, rise};
            const auto along = out * rise - Vec3f{0, 0, open};
            const auto axis = Vec3f{seam, origin, 0} * (1.f - open) +
                              Vec3f{0, 0, (.03f + .17f * out.x + .10f * std::sin(13.f * angle)) * open};
            const auto center = head + (axis + normal * 1.1f) * R;
            float best = -INFINITY;
            Vec3f pick{};
            float station = 0;
            const auto lateral = unit(blend(Vec3f{-1, 0, 0}, across, smooth(t * 2.f)));
            const auto predict = trace.empty() ? center : trace.back().p + along * (.065f * R);
            for (int i = -4; i <= 4; ++i) {
                const float step = .016f * i;
                auto base = center + lateral * ((offset + step) * R);
                auto hit = ray_cast(src.mesh, src.exterior_bvh, base + normal * (1.18f * R), normal * -1.f, 1.73f * R);
                if (!hit)
                    continue;
                const auto d = (hit->position - predict) * (1.f / R);
                const float prominence = dot(hit->position - base, normal) / R;
                const float score =
                    .67f * prominence - .50f * length(d) - 6.f * step * step - .16f * std::abs(offset + step);
                if (score > best) {
                    best = score;
                    pick = hit->position;
                    station = step;
                }
            }
            if (!std::isfinite(best) || (j > 4 && length(pick - predict) > .39f * R))
                break;
            const auto field = support.frame(pick, along, normal);
            offset = std::clamp(offset + .68f * station + .041f * dot(field.t, lateral), -.15f, .15f);
            trace.push_back({pick - normal * (R * inset), normal, {}, .1f * R});
        }
        if (trace.size() < 18)
            return {};
        // Find this lock's own lip. Do not take a maximum over neighbouring
        // lobes. Lift the start out of the trench with an upright tangent
        // and roll it over the measured extremum into the departing trace.
        const int high = int(std::max_element(trace.begin() + 2, trace.begin() + 11,
                                              [](const Knot &a, const Knot &b) { return a.p.z < b.p.z; }) -
                             trace.begin());
        auto peak = trace[high].p;
        // A sloping search plane can cut the flank before reaching the
        // crest. Recover the highest connected part of this same lobe,
        // limiting each step so the search never jumps across the part.
        for (int pass = 0; pass < 3 && crest.shallow() < .5f; ++pass) {
            const auto previous = peak;
            float best = peak.z;
            for (int i = -1; i <= 1; ++i)
                for (int j = -1; j <= 1; ++j) {
                    const auto start = previous + Vec3f{.041f * i, .041f * j, .24f} * R;
                    auto h = ray_cast(src.mesh, src.exterior_bvh, start, {0, 0, -1}, .35f * R);
                    if (!h || side * ((h->position.y - head.y) / R - origin) < .028f)
                        continue;
                    const auto point = h->position - Vec3f{0, 0, inset * R};
                    const float score = point.z - .22f * length(point - previous);
                    if (score > best && length(point - previous) < .11f * R) {
                        best = score;
                        peak = point;
                    }
                }
        }
        const auto correction = peak - trace[high].p;
        for (int j = high; j < high + 5; ++j)
            trace[j].p = trace[j].p + correction * (1.f - smooth((j - high) * .2f));
        auto foot = head + Vec3f{seam, origin + side * .021f, .82f} * R;
        const float floor = crest.surface(foot);
        const float depth = std::clamp(.84f * crest.relief[x] + .10f, .135f, .315f);
        foot.z = std::min(peak.z - depth * R, head.z + (floor - .052f) * R);
        foot = outside(src, foot, emit.margin + .018f * R);
        const auto roll = unit(Vec3f{peak.x - foot.x, peak.y - foot.y, 0});
        const float run = std::hypot(peak.x - foot.x, peak.y - foot.y);
        const auto a = foot + Vec3f{0, 0, .81f * (peak.z - foot.z)} + roll * (.035f * run);
        const auto b = peak - roll * (.51f * run) + Vec3f{0, 0, .043f * R};
        Path path;
        for (int i = 0; i < 10; ++i) {
            const float t = i * .1f, h = 1.f - t;
            const auto p = foot * (h * h * h) + a * (3.f * t * h * h) + b * (3.f * t * t * h) + peak * (t * t * t);
            const auto n = unit(blend(roll * -1.f, Vec3f{0, 0, 1}, t));
            path.push_back({p, n, {}, .065f * R});
        }
        path.insert(path.end(), trace.begin() + high, trace.end());
        for (int pass = 0; pass < 3; ++pass)
            fair(path, .55f);
        for (auto &k : path)
            k.p = outside(src, k.p, emit.margin + .028f * R);
        return path;
    }

    void fountain_locks(const std::vector<Bundle> &all, const BundleSupport &support, U32 target) {
        const int n = std::clamp(int(target / 13), 10, 33);
        // The second set follows the valleys below the crests. Both sets
        // are rooted locks. Neither one is sampled from the scalp lining.
        for (int layer = 0; layer < 3; ++layer) {
            const bool hero = layer == 2;
            const int count = hero ? n / 2 : n;
            for (int pass = 0; pass < 2; ++pass)
                for (int step = pass; step < count; step += 2)
                    for (int side : {-1, 1}) {
                        const int i = crest.shallow() < .5f ? step : count - 1 - step;
                        const float u = (i + (hero ? .56f : layer ? .82f : .32f)) / count;
                        const float inset = hero ? -.025f : layer ? .081f : .002f;
                        auto path = ridge_trace(support, u, side, inset);
                        if (path.empty())
                            continue;
                        const auto tangent = unit(path.back().p - path[path.size() - 4].p);
                        auto tail = fall(all, path.back().p, tangent, path.back().n);
                        if (!tail.empty() && !hero) {
                            const auto old = tail;
                            for (U32 j = 1; j + 1 < tail.size(); ++j) {
                                const auto residual = old[j].p - (old[j - 1].p + old[j + 1].p) * .5f;
                                const float detail = crest.shallow() > .5f ? .83f : .43f;
                                tail[j].p =
                                    tail[j].p +
                                    residual * std::min(detail, .078f * R / std::max(.001f * R, length(residual)));
                            }
                        }
                        for (int attempt = 0; attempt < 2; ++attempt) {
                            const bool full = !attempt && !tail.empty();
                            if (attempt && tail.empty())
                                break;
                            auto rail = fair_lock(path, 17);
                            if (full) {
                                rail = curvature_resample(rail, 12);
                                auto skirt = resample(tail, stations(tail), 10);
                                rail.insert(rail.end(), skirt.begin() + 1, skirt.end());
                                rail[11].p = blend(rail[11].p, (rail[10].p + rail[12].p) * .5f, .38f);
                            }
                            for (int j = 0; j <= 20; ++j) {
                                const float f = j * .05f;
                                const float root = smooth(f / (full ? .38f : .61f));
                                const float width = std::lerp(.027f, hero ? .070f : .125f, root);
                                rail[j].width = R * width * (1.f - .91f * smooth((f - .81f) / .19f));
                            }
                            if (!full && rail.back().p.z > head.z - .16f * R) {
                                const auto d =
                                    unit(rail.back().p - rail[rail.size() - 4].p + Vec3f{0.f, 0.f, -.25f * R});
                                const auto shift = d * (R * (.29f + .21f * std::abs(d.x)));
                                if (has_exterior_within(src, rail.back().p + shift, .22f * R))
                                    for (int j = 14; j <= 20; ++j)
                                        rail[j].p = rail[j].p + shift * smooth((j - 14) / 6.f);
                            }
                            if (sculpt_lock(rail, false, hero ? AH_CARD_LAYER_BREAKUP : AH_CARD_LAYER_BODY, side))
                                break;
                        }
                    }
        }
    }

    void distribute_roots(const std::vector<Bundle> &all, U32 target) {
        BankSheet left(g, crest, -1), right(g, crest, 1);
        // Allocate in proportion to the amount of distal hair. The same
        // crown density would crowd out the long returning tail sectors.
        const float long_fall =
            flow.tail_ties.empty() && crest.bounds.empty() ? smooth((crest.fall - 4.55f) / .58f) : 0.f;
        const int lanes = std::clamp(int(std::round(target * (.074f - .011f * long_fall))), 10, 32);
        emit.foundation_budget = budget(g.ctx) * 30 / 100;
        struct Gap {
            const BankSheet *sheet;
            int lane, count;
            Tier tier;
        };
        std::vector<Gap> gaps;
        for (auto tier : {Tier::lining, Tier::outer, Tier::inner, Tier::base, Tier::breakup}) {
            if (crest.arched && tier != Tier::lining && tier != Tier::base)
                continue;
            const float density = tier == Tier::base      ? .62f
                                  : tier == Tier::breakup ? .29f
                                  : tier == Tier::lining  ? .86f
                                                          : 1.f;
            const int count = std::max(6, int(std::round(lanes * density)));
            for (int pass = 0; pass < 2; ++pass)
                for (int i = pass; i < count; i += 2)
                    for (const auto *s : {&left, &right})
                        if (!lane(*s, i, count, tier, all) && tier != Tier::breakup)
                            gaps.push_back({s, i, count, tier});
        }
        if (!compact) {
            for (const auto &gap : gaps) {
                if (emit.out.cards.size() >= target * (.51f - .08f * long_fall))
                    break;
                lane(*gap.sheet, gap.lane, gap.count, gap.tier, all, true);
            }
        }
    }

    // Inset a measured parent in its own tangent plane. Contract both
    // ends as well as the wings, so that an underlock cannot project
    // past a returning wave. Verify the complete angular footprint against
    // the parent before admitting it to the rest of the contact graph.
    bool underlock(const PlannedRibbon &outer, float recess) {
        PlannedRibbon p = outer;
        p.course = PlannedRibbon::Course::free;
        p.role = AH_CARD_LAYER_BASE;
        p.recessed = false;
        p.tile = card_v2_tile_for_lock(g.ctx, p.role, U32(emit.out.cards.size()));
        const U32 end = U32(p.rows.size() - 1);
        for (U32 j = 0; j <= end; ++j) {
            const float u = std::lerp(.75f, end - .85f, float(j) / end);
            const U32 a = U32(u);
            const auto interpolate = [&](int k) {
                return blend(outer.rows[a].position[k], outer.rows[a + 1].position[k], u - a);
            };
            auto &v = p.rows[j].position;
            const auto mid = interpolate(1);
            for (int k = 0; k < 3; ++k) {
                const auto n = unit(blend(outer.normals[a][k], outer.normals[a + 1][k], u - a));
                v[k] = blend(mid, interpolate(k), .70f) - n * (recess * R);
                p.normals[j][k] = n;
            }
        }
        U32 span{};
        if (certify(p, span, g.banks.inferred) != Fit::clear)
            return false;
        const auto covered = [&](Vec3f q) {
            auto ray = q - head;
            const auto hit = [&](Vec3f a, Vec3f b, Vec3f c) {
                auto e = b - a, f = c - a, n = cross(e, f);
                const float d = dot(n, ray);
                if (std::abs(d) < 1e-10f * R * R * R)
                    return false;
                const float t = dot(n, a - head) / d;
                if (t < 1.001f)
                    return false;
                auto point = head + ray * t;
                return dot(cross(e, point - a), n) >= 0 && dot(cross(c - b, point - b), n) >= 0 &&
                       dot(cross(a - c, point - c), n) >= 0;
            };
            for (U32 j = 0; j < end; ++j) {
                const auto &a = outer.rows[j].position, &b = outer.rows[j + 1].position;
                for (int k = 0; k < 2; ++k)
                    if (hit(a[k], a[k + 1], b[k + 1]) || hit(a[k], b[k + 1], b[k]))
                        return true;
            }
            return false;
        };
        for (U32 j = 0; j <= end; ++j)
            for (int k = 0; k < 3; ++k) {
                auto q = p.rows[j].position[k];
                if (!covered(q) || (j && !covered(blend(q, p.rows[j - 1].position[k], .5f))))
                    return false;
            }
        parameterize(p);
        return emit.emit_planned_ribbon(p);
    }

    // Select a visible emergence on a rendered parent or a continuous
    // supported branch. Recompute arc length and width after cutting.
    bool release(Strand strand, U32 role) {
        auto &path = strand.path;
        if (path.size() < 3)
            return false;
        const auto arc = stations(path);
        size_t first = path.size();
        OpenRibbonEmitter::Seat parent;
        float best = INFINITY;
        for (size_t j = 0; j + 2 < path.size() && arc.back() - arc[j] > .83f * R; ++j) {
            const auto &k = path[j];
            const float proximal = arc[j] / arc.back();
            if (k.p.z > head.z + .29f * R || proximal > .68f)
                continue;
            const auto hit = emit.seat(k.p, .12f * R);
            const bool supported = has_exterior_within(src, k.p, .073f * R);
            if (!supported && !std::isfinite(hit.distance))
                continue;
            const float preferred = strand.attached ? 0.f : .43f;
            const float cost = std::min(.10f, hit.distance / R) + .42f * std::abs(proximal - preferred);
            if (cost < best) {
                first = j;
                best = cost;
                parent = hit;
            }
            if (first < path.size() && arc[j] - arc[first] > .31f * R && (strand.attached || proximal > .40f))
                break;
        }
        if (first >= path.size())
            return false;
        for (size_t j = 0; j < first; ++j)
            strand.continuation.push_back(path[j].p);
        path.erase(path.begin(), path.begin() + first);
        strand.attached = true;
        const bool seated = std::isfinite(parent.distance);
        const auto start = (path.front().p - head) * (1.f / R);
        const float brow = smooth((start.x - .32f) / .61f) * smooth((start.z + .64f) / .65f);
        const auto shift = seated ? parent.p - parent.n * ((.023f + .045f * brow) * R) - path.front().p
                                  : path.front().n * (-.047f * R * brow);
        const float width = path[std::min(size_t(4), path.size() - 1)].width;
        for (size_t j = 0; j < path.size(); ++j) {
            auto &k = path[j];
            const float f = 1.f - smooth((arc[j + first] - arc[first]) / (.36f * R));
            k.width = std::lerp(k.width, width * (seated ? .42f : .74f), f);
            k.p = k.p + shift * f;
        }
        return emit.emit(std::move(strand), role);
    }
    // First depth in an anatomical frontal section. Never interpolate a
    // broken rim run or a lip on the opposite side of an open face.
    float front(float y, float z) const {
        const auto p = head + Vec3f{3.2f, y, z} * R;
        auto h = ray_cast(src.mesh, src.exterior_bvh, p, {-1, 0, 0}, 2.55f * R);
        return h ? (h->position.x - head.x) / R : -INFINITY;
    }

    // Follow a return across the back of a thick shell, from one
    // supported flank to the other. Stop at discontinuities in the scan.
    // Never connect two disjoint locks across a missing posterior ray.
    void nape_returns() {
        if (compact || flow.has_updo_bun || src.cavity.posterior_curtain.empty() || crest.thickness() < .22f)
            return;
        // Through a short open fringe the viewer sees the inside of
        // the posterior shell. Follow the fall of the hair on that wall.
        const bool vertical = std::ranges::any_of(blade_profiles, &BladeProfile::hero);
        for (int side : {-1, 1})
            for (int lane = 0; lane < 12; ++lane) {
                Path path;
                for (int j = 0; j <= 32; ++j) {
                    const float u = j / 32.f;
                    const float y = side * (vertical ? (.5f + lane) * (.086f + .016f * u) + .056f * u * u
                                                     : std::lerp(1.26f, -.13f, u));
                    const float z = vertical ? .29f - 2.48f * u : .32f - .175f * lane - .55f * smooth(u);
                    const auto start = head + Vec3f{-.45f, y, z} * R;
                    auto h = ray_cast(src.mesh, src.exterior_bvh, start, {-1, 0, 0}, 2.4f * R);
                    const auto lip = ray_cast(src.mesh, src.cavity_barrier_bvh, start, {-1, 0, 0}, 2.4f * R);
                    if (lip && src.faces[lip->ref.face].classification == FaceClass::cavity &&
                        (!h || lip->distance < h->distance))
                        h = lip;
                    if (!h || h->distance < .27f * R ||
                        (!path.empty() && length(path.back().p - h->position) > .25f * R)) {
                        if (path.size() >= 18)
                            break;
                        path.clear();
                        continue;
                    }
                    const auto n = unit(Vec3f{-1.f, y * .45f, 0});
                    const float recess = vertical ? .034f + .043f * (lane % 2) : .028f;
                    const float half = vertical ? .071f : .126f;
                    path.push_back({h->position + n * (recess * R), n, {},
                                    R * (half - (vertical ? .052f : .094f) * smooth((u - .76f) / .24f))});
                }
                if (path.size() < 18)
                    continue;
                for (int i = 0; i < 4; ++i)
                    fair(path, .52f);
                auto lock = e.anchor(path.front().p, FeatureKind::posterior);
                lock.feature_fit = true;
                lock.path = std::move(path);
                emit.emit(std::move(lock), AH_CARD_LAYER_LINING);
            }
    }

    // Fit a cubic uniform B-spline in arclength. Extrapolated end controls
    // interpolate both measured endpoints without flattening their tangents.
    static Path fair_lock(const Path &samples, int spans) {
        auto controls = resample(samples, stations(samples), spans + 1);
        Path curve;
        for (int j = 0; j <= 4 * spans; ++j) {
            const int k = std::min(j / 4, spans - 1);
            const float f = .25f * j - k, h = 1.f - f;
            const auto &a = controls[k], &b = controls[k + 1];
            auto point = between(a, b, f);
            const auto before = k ? controls[k - 1].p : a.p * 2.f - b.p;
            const auto after = k + 2 <= spans ? controls[k + 2].p : b.p * 2.f - a.p;
            point.p = a.p + ((before - a.p) * (h * h * h) + (b.p - a.p) * (1.f + 3.f * f + 3.f * f * f * h) +
                             (after - a.p) * (f * f * f)) *
                                (1.f / 6.f);
            point.n = unit(point.n);
            curve.push_back(point);
        }
        return curvature_resample(curve, 21);
    }

    // Solve roll outward from the exposed middle. A scalp pin is a poor
    // frame reference at a near-vertical launch. Each correction has bounded
    // angular velocity relative to parallel transport, independent of width.
    static std::vector<Section> lock_frames(const Path &rail, bool fringe) {
        const int end = int(rail.size()) - 1, anchor = fringe ? 12 : 5;
        std::vector<Section> basis(end + 1);
        for (int j = 0; j <= end; ++j)
            basis[j] = orient(rail[std::min(end, j + 1)].p - rail[std::max(0, j - 1)].p, rail[j].n);
        for (int step : {-1, 1})
            for (int j = anchor + step; j >= 0 && j <= end; j += step) {
                const auto &prev = basis[j - step];
                auto &s = basis[j];
                const auto n = transport_section(prev.n, prev.t, s.t);
                const float follow = fringe ? .044f : .26f;
                s = orient(s.t, blend(n, s.n, follow));
            }
        return basis;
    }

    // Keep the rail and both wings coupled. Each trial changes the clearance
    // or width of a whole blade. No row is cut back by the contact solver.
    bool sculpt_lock(const Path &rail, bool fringe, U32 role, int side = 0) {
        PlannedRibbon p;
        p.role = role;
        p.columns = 3;
        p.course = fringe ? PlannedRibbon::Course::blade : PlannedRibbon::Course::arch;
        p.tile = role == AH_CARD_LAYER_BREAKUP ? realistic_breakup_tile(g.ctx, U32(emit.out.cards.size()), false)
                                               : card_v2_tile_for_lock(g.ctx, role, U32(emit.out.cards.size()));
        p.strand = e.anchor(rail.front().p, fringe ? FeatureKind::bang : FeatureKind::sheet);
        p.rows.resize(rail.size());
        p.normals.resize(rail.size());
        const auto basis = lock_frames(rail, fringe);
        const float arch = fringe ? .31f : .38f;
        for (int trial = 0; trial < 9; ++trial) {
            const float scale = std::pow(.84f, float(trial / 3));
            const float lift = (trial % 3 == 1 ? .024f : trial % 3 == 2 ? -.021f : 0.f) + .012f * (trial / 3);
            for (U32 j = 0; j < rail.size(); ++j) {
                const auto &b = basis[j];
                const float w = rail[j].width * scale;
                const auto center = rail[j].p + b.n * (lift * R);
                auto &v = p.rows[j].position;
                for (int k = 0; k < 3; ++k) {
                    const float u = float(k - 1);
                    v[k] = center + (b.b * u - b.n * (arch * u * u)) * w;
                    p.normals[j][k] = unit(b.n + b.b * (1.55f * arch * u));
                }
                if (side && !g.banks.inferred && g.banks.near(center, w)) {
                    float room = INFINITY;
                    for (int k = 0; k < 3; ++k)
                        room = std::min(room, side * g.banks.part.distance(v[k]));
                    const float shift = side * std::max(0.f, .008f * R - room);
                    for (int k = 0; k < 3; ++k)
                        v[k].y += shift;
                }
            }
            U32 bad{};
            if (certify(p, bad, g.banks.inferred) != Fit::clear)
                continue;
            if (!fringe && role == AH_CARD_LAYER_BODY && latitude(src.cranial, p.rows.front().position[1]) < .85f)
                continue;
            parameterize(p);
            if (fringe)
                for (auto &u : p.arc)
                    u = .10f + .79f * u;
            if (emit.emit_planned_ribbon(p))
                return true;
        }
        return false;
    }

    // fair_lock samples 20 spans. Preserve station correspondence through
    // tip fitting and the collision solve.
    struct BladeProfile {
        U32 id;
        float girth, notch;
        Vec3f tip;
        std::array<float, 21> bend{};
        float release{};
        float lobe_width{};

        bool hero() const { return lobe_width > 0.f; }
        float taper_width(float z, float head_z) const {
            const float depth = (z - head_z) / (tip.z - head_z);
            return (1.f - .94f * std::max(0.f, (depth - .64f) / .36f)) * lobe_width;
        }
    };
    std::vector<BladeProfile> blade_profiles;

    // Project a coupled section. Independent closest points would twist the
    // cross axis at every triangle boundary. Estimate the slope using both
    // wings, parallel transport it, then balance the three signed residuals.
    void conform_sections(PlannedRibbon &fit, float weight) const {
        const int count = int(fit.rows.size());
        Path rail = fit.strand.path;
        std::vector<Vec3f> slope(count);
        auto offset = [&](Vec3f p, Vec3f n) {
            const auto hit = nearest_exterior(src, p, .135f * R, SurfaceFilter{n, -.26f});
            return hit ? std::clamp(dot(hit->position - p, n), -.069f * R, .069f * R) : 0.f;
        };
        for (int j = 0; j < count; ++j) {
            const auto &v = fit.rows[j].position;
            const auto axis = v[2] - v[0];
            const auto n = unit(v[1] - (v[0] + v[2]) * .5f);
            const float roll = (offset(v[2], n) - offset(v[0], n)) / std::max(length(axis), .038f * R);
            slope[j] = unit(n - unit(axis) * std::clamp(roll, -.60f, .60f));
            rail[j].p = (v[0] + v[1] + v[2]) * (1.f / 3.f);
            rail[j].width = .5f * length(axis);
        }
        for (int j = 0; j < count; ++j)
            rail[j].n = unit(slope[std::max(0, j - 1)] + slope[j] * 2.f + slope[std::min(count - 1, j + 1)]);
        auto basis = lock_frames(rail, true);
        std::vector<float> crown(count, .321f);
        for (int pass = 0; pass < 6; ++pass) {
            for (int j = 0; j < count; ++j)
                basis[j] = orient(basis[j].t, rail[j].n);
            for (int iteration = 0; iteration < 48; ++iteration)
                for (int step : {-1, 1})
                    for (int j = step < 0 ? count - 2 : 1; j >= 0 && j < count; j += step) {
                        auto &a = basis[j - step], &b = basis[j];
                        const auto n = transport_section(a.n, a.t, b.t);
                        const auto diff = b.n - n;
                        const float angle = length(diff);
                        if (angle <= .036f)
                            continue;
                        const float move = (1.f - .036f / angle) * .5f;
                        b = orient(b.t, b.n - diff * move);
                        a = orient(a.t, transport_section(n + diff * move, b.t, a.t));
                    }
            std::vector<float> corrections(count);
            for (int j = 0; j < count; ++j) {
                const auto &b = basis[j];
                const float w = rail[j].width;
                const float lift = crown[j] * w;
                const auto foot = rail[j].p - b.n * (lift / 3.f);
                const auto l = offset(foot - b.b * w, b.n), r = offset(foot + b.b * w, b.n);
                const auto s = offset(foot + b.n * lift, b.n);
                // Re-evaluate the slope on the transported section. A
                // single estimate at the old wing locations is biased at
                // a shoulder where one rail straddles a groove.
                const float roll = std::clamp((r - l) / std::max(2.f * w, .055f * R), -.36f, .36f);
                rail[j].n = unit(b.n - b.b * (.79f * roll));
                corrections[j] = .33f * s + .335f * (l + r);
                // On the broad body the shell curvature, rather than the
                // radius of a cylinder, sets the camber. At the narrow
                // launch and terminal the cross section is ill-conditioned.
                if (j >= count * 2 / 5 && j < count * 4 / 5 && pass < 5) {
                    const float shape = (s - (l + r) * .5f) / std::max(w, .016f * R);
                    crown[j] = std::clamp(crown[j] + .6f * shape, .095f, .323f);
                }
            }
            for (int j = 0; j < count; ++j) {
                const float q = smooth((float(j) / (count - 1) - .14f) / .20f);
                const float d = .058f * (corrections[std::max(0, j - 1)] + corrections[std::min(count - 1, j + 1)]) +
                                .884f * corrections[j];
                rail[j].p = rail[j].p + basis[j].n * (d * q * weight * (pass ? .46f : .93f));
            }
            // Limit curvature introduced by the projection itself. Preserve
            // the relative arc lengths of the two spans around each vertex.
            for (int j = 1; j + 1 < count; ++j) {
                const auto a = rail[j - 1].p, b = rail[j].p, c = rail[j + 1].p;
                const float l = length(b - a), r = length(c - b);
                const float kink = 1.f - dot(unit(b - a), unit(c - b));
                if (kink > .042f) {
                    const float pull = std::min(.51f, (kink - .042f) / (kink + .045f));
                    rail[j].p = blend(b, blend(a, c, l / std::max(l + r, .0001f * R)), pull);
                }
            }
            for (int j = 0; j < count; ++j)
                basis[j] = orient(rail[std::min(count - 1, j + 1)].p - rail[std::max(0, j - 1)].p, basis[j].n);
        }
        for (int j = 0; j < count; ++j) {
            const auto &b = basis[j];
            for (int k = 0; k < 3; ++k) {
                const float u = float(k - 1);
                fit.rows[j].position[k] =
                    rail[j].p + (b.b * u + b.n * (crown[j] * (2.f / 3.f - u * u))) * rail[j].width;
                fit.normals[j][k] = unit(b.n + b.b * (.53f * u));
            }
        }
    }

    // Resolve a broad, pointed fringe before allocating cards. The two
    // notches identify the lobe and a section above its apex measures
    // the continuous width (including the overhanging side of the curl).
    struct Plume {
        Vec3f peak;
        float left, right, height;
        float width() const { return right - left; }
        float middle() const { return .5f * (left + right); }
        float hand() const { return std::copysign(1.f, peak.y - middle()); }
        bool contains(Vec3f tip) const {
            const float local = (tip.y - middle()) * hand();
            return tip.z < peak.z + .34f && local > -.5f * width() - .014f && local < .5f * width() + .081f;
        }
    };

    std::optional<Plume> central_plume() const {
        constexpr int mid = 90;
        std::array<Vec3f, 2 * mid + 1> lip{};
        for (auto &v : lip)
            v.z = INFINITY;
        for (auto v : src.mesh.vertices) {
            const auto q = (v - head) * (1.f / R);
            if (q.x < .80f || q.z > .42f || q.z < -1.33f || std::abs(q.y) > .90f)
                continue;
            const int k = mid + int(std::round(q.y * 100.f));
            if (q.z < lip[k].z)
                lip[k] = q;
        }
        // Require support on both sides. This excludes single wisps and
        // the longer temple returns outside a central lobe.
        auto floor = [&](int j) {
            float z = INFINITY;
            for (int i = j - 2; i <= j + 2; ++i)
                z = std::min(z, lip[i].z);
            return z;
        };
        int hero = mid;
        for (int i = mid - 24; i <= mid + 24; ++i)
            if (lip[i].z < lip[hero].z && floor(i - 3) < lip[i].z + .18f && floor(i + 3) < lip[i].z + .18f)
                hero = i;
        const auto peak = lip[hero];
        if (peak.z > -.54f)
            return {};
        int left = hero, right = hero;
        for (int sign : {-1, 1}) {
            int &cut = sign < 0 ? left : right;
            for (int j = hero + sign * 16; std::abs(j - mid) < 74; j += sign) {
                if (floor(j) > floor(cut))
                    cut = j;
                if (floor(cut) > peak.z + .53f)
                    break;
            }
        }
        if (std::min(floor(left), floor(right)) < peak.z + .43f)
            return {};
        const float height = .64f * peak.z;
        int seed = int(std::round(peak.y * 45.f));
        const auto supported = [&](int i) { return front(i * .01f, height) > .80f; };
        if (!supported(seed))
            return {};
        int lo = seed, hi = seed;
        while (lo > left - mid && supported(lo - 1))
            --lo;
        while (hi < right - mid && supported(hi + 1))
            ++hi;
        if (hi - lo < 21 || hi - lo > 54)
            return {};
        return Plume{peak, lo * .01f, hi * .01f, height};
    }

    // Alternate contact with constraints in the transported frame. Moving
    // the wings only along a shared normal cannot seat the edges of a hook:
    // they must slide along the lock as well. Preserve the tapered span,
    // limit differential roll, and let the crown of a section flatten where
    // it meets a locally flat part of the sculpt.
    void seat_blade(PlannedRibbon &fit, const BladeProfile &shape, float strength) const {
        const auto start = fit.rows;
        const int count = int(start.size());
        std::vector<Vec3f> path(count), offset(count);
        std::vector<Section> basis(count);
        std::vector<float> width(count), prior(count);
        std::vector<ComponentId> shell(count, invalid_id);
        for (int j = 0; j < count; ++j) {
            const auto &v = start[j].position;
            prior[j] = length(v[2] - v[0]);
            if (auto h = nearest_exterior(src, v[1], .125f * R))
                shell[j] = src.faces[h->ref.face].component;
        }
        // A balanced centre part has strong but opposing turns. Recover
        // the signed curvature lost when the fairing spline shortened
        // the return, keeping both the brow and the apex stationary.
        if (shape.release > 0.f) {
            const auto &p = fit.strand.path;
            for (int j = 8; j + 1 < count; ++j) {
                const float u = float(j - 7) / (count - 8);
                const float arc = p[j].p.y - std::lerp(p[7].p.y, p.back().p.y, u);
                const float dy = shape.release * strength * std::clamp(.85f * arc, -.105f * R, .105f * R);
                for (int k = 0; k < 3; ++k)
                    fit.rows[j].position[k].y += dy;
            }
        }
        for (int pass = 0; pass <= 16; ++pass) {
            for (int j = 0; j < count; ++j) {
                auto &v = fit.rows[j].position;
                const float w = pass == 16 ? 0.f : smooth((j - 2.f) / 3.f);
                for (int k = 0; k < 3 && w > 0.f; ++k) {
                    auto hit = nearest_exterior(src, v[k], .135f * R, {{}, -1.f, shell[j]});
                    if (!hit || hit->distance > .016f * R) {
                        const auto local = nearest_exterior(src, v[k], .056f * R);
                        if (local && (!hit || local->distance + .004f * R < hit->distance))
                            hit = local;
                    }
                    if (!hit)
                        continue;
                    const float gap = length(hit->position - v[k]);
                    const float relax = std::clamp((gap / R - .003f) / .010f, .18f, .96f);
                    v[k] = blend(v[k], hit->position, w * strength * relax);
                }
                path[j] = (v[0] + v[1] + v[2]) * (1.f / 3.f);
                if (pass < 16 && shape.hero() && j >= count - 4) {
                    const float f = smooth((j - (count - 5.f)) / 4.f);
                    const auto apex =
                        (start.back().position[0] + start.back().position[1] + start.back().position[2]) * (1.f / 3.f);
                    const auto prev =
                        (start[j].position[0] + start[j].position[1] + start[j].position[2]) * (1.f / 3.f);
                    path[j] = blend(path[j], prev + (shape.tip - apex) * (f * strength * .90f), f);
                }
                offset[j] = v[1] - (v[0] + v[2]) * .5f;
                width[j] = fit.petal ? std::clamp(length(v[2] - v[0]), .98f * prior[j], 1.04f * prior[j])
                                     : std::clamp(length(v[2] - v[0]), .85f * prior[j], 1.11f * prior[j]);
                if (shape.hero() && j >= count - 5) {
                    // Carry the full connected mid-fringe width down to
                    // the last taper rather than widening the root.
                    const float target = std::min(prior[j] * 1.45f, shape.taper_width(path[j].z, head.z));
                    width[j] = std::max(width[j], std::lerp(prior[j], target, strength));
                }
            }
            // Bend in the surface normal is independent of the signed
            // lateral curvature. Suppress only a local zigzag or a kink.
            for (int it = 0; it < 12; ++it) {
                float prev = 0.f;
                for (int i = 1; i + 1 < count; ++i) {
                    const int j = it % 2 ? count - 1 - i : i;
                    const auto &v = fit.rows[j].position;
                    const auto side = perpendicular(unit(path[j + 1] - path[j - 1]), v[2] - v[0]);
                    const auto a = path[j] - path[j - 1], b = path[j + 1] - path[j];
                    const float l = length(a), r = length(b);
                    const auto bend = unit(b) - unit(a);
                    const float turn = dot(bend, side);
                    const float ripple = prev * turn < 0.f ? std::min(std::abs(prev), std::abs(turn)) : 0.f;
                    const float step = l * r / std::max(l + r, .0001f * R);
                    if (ripple > .039f)
                        path[j] = path[j] + side * ((turn - std::copysign(.024f, turn)) * step * .72f);
                    if (length(bend) > .36f)
                        path[j] = path[j] + bend * ((1.f - .34f / length(bend)) * step * .78f);
                    prev = turn;
                }
            }
            for (int j = 0; j < count; ++j) {
                const auto t = unit(path[std::min(j + 1, count - 1)] - path[std::max(0, j - 1)]);
                const auto &v = fit.rows[j].position;
                basis[j] = orient(t, cross(v[2] - v[0], t));
            }
            for (int it = 0; it < 18; ++it)
                for (int sign : {-1, 1})
                    for (int j = sign < 0 ? count - 2 : 1; j >= 0 && j < count; j += sign) {
                        auto &a = basis[j - sign], &b = basis[j];
                        const auto n = transport_section(a.n, a.t, b.t);
                        const auto d = b.n - n;
                        if (length(d) <= .038f)
                            continue;
                        const float amount = (1.f - .038f / length(d)) * (it == 17 ? 1.f : .5f);
                        b = orient(b.t, b.n - d * amount);
                        if (it < 17)
                            a = orient(a.t, transport_section(n + d * amount, b.t, a.t));
                    }
            for (int j = 0; j < count; ++j) {
                auto &v = fit.rows[j].position;
                const auto &b = basis[j];
                const float w = width[j];
                const float skew = std::clamp(dot(unit(v[2] - v[0]), b.t), -.24f, .24f);
                const auto axis = b.b * std::sqrt(1.f - skew * skew) + b.t * skew;
                const float minimum = j < 8 || j >= count - 5 ? (pass == 16 ? .169f : .168f) : .048f;
                const auto rise = b.n * std::clamp(dot(offset[j], b.n), minimum * w, std::max(minimum, .168f) * w) +
                                  b.t * std::clamp(dot(offset[j], b.t), -.016f * w, .016f * w) +
                                  b.b * std::clamp(dot(offset[j], b.b), -.125f * w, .125f * w);
                const auto base = path[j] - rise * (1.f / 3.f);
                v[0] = base - axis * (.5f * w);
                v[1] = base + rise;
                v[2] = base + axis * (.5f * w);
                for (int k = 0; k < 3; ++k)
                    fit.normals[j][k] = unit(b.n + b.b * (.53f * (k - 1)));
            }
        }
    }

    // Transport the complete three-column section. Keeping its skew and
    // camber together prevents a change of curvature from shearing a tip.
    void bend_course(PlannedRibbon &fit, const std::vector<Vec3f> &original, const std::vector<Vec3f> &curve,
                     const std::vector<Section> &basis, const std::vector<float> &scale) const {
        const int last = int(curve.size()) - 1;
        for (int j = 0; j <= last; ++j) {
            auto &v = fit.rows[j].position;
            const auto &b = basis[j];
            const auto t = unit(original[std::min(j + 1, last)] - original[std::max(j - 1, 0)]);
            const auto axis = perpendicular(t, v[2] - v[0]);
            const auto n = unit(cross(axis, t));
            const auto rotate = [&](Vec3f a) {
                return b.b * dot(axis, a) + b.n * dot(n, a) + b.t * dot(t, a);
            };
            for (int k = 0; k < 3; ++k) {
                const auto local = v[k] - (head + original[j] * R);
                v[k] = head + curve[j] * R + rotate(local) * scale[j];
                fit.normals[j][k] = rotate(fit.normals[j][k]);
            }
        }
    }

    // Trace the lower connected edge in the source mesh, in skull units.
    // Ignore isolated wisps and rear returns. The tip of a cheek strand
    // cannot set the height of the neighbouring fringe.
    struct BrowRim {
        static constexpr int half = 100;
        static constexpr float dy = .012f;
        std::array<float, 2 * half + 1> z{};
        int left{}, right{};
        float height{};
        bool cupped() const { return right - left >= 36; }
        float y(int i) const { return (i - half) * dy; }
        int bin(float y) const { return std::clamp(half + int(std::round(y / dy)), 0, 2 * half); }
    };

    BrowRim measure_brow() const {
        BrowRim rim;
        for (int i = 0; i <= 2 * rim.half; ++i) {
            const float y = rim.y(i);
            float x = front(y, .32f);
            int misses = 0;
            rim.z[i] = .32f;
            for (int k = 1; k <= 132; ++k) {
                const float z = .32f - k * .012f;
                const float d = front(y, z);
                if (!(d > .79f) || (std::isfinite(x) && std::abs(d - x) > .29f)) {
                    if (++misses > 3)
                        break;
                    continue;
                }
                misses = 0;
                x = d;
                rim.z[i] = z;
            }
        }
        // A narrow split in the front projection can interrupt the ray
        // trace before it reaches the rolled edge. Recover only connected
        // lower witnesses from the canonical input, never a distant cheek.
        auto envelope = rim.z;
        for (const auto &v : src.mesh.vertices) {
            const auto q = (v - head) * (1.f / R);
            if (q.x < .92f || std::abs(q.y) > 1.16f || q.z > .23f)
                continue;
            const int i = rim.bin(q.y);
            for (int j = i - 2; j <= i + 2; ++j)
                envelope[j] = std::min(envelope[j], q.z);
        }
        for (int i = 2; i < 2 * rim.half - 1; ++i)
            if (envelope[i] > -1.17f && envelope[i] < rim.z[i] &&
                front(rim.y(i), envelope[i] + .056f) > .83f)
                rim.z[i] = envelope[i];
        const auto raw = rim.z;
        for (int i = 2; i < 2 * rim.half - 1; ++i) {
            std::array<float, 5> window;
            std::copy_n(raw.begin() + i - 2, 5, window.begin());
            std::ranges::sort(window);
            rim.z[i] = window[2];
        }
        // A broad return has a shared hem and a measurable sagittal curl.
        // A diagonal cut, isolated V or separated pair of hooks does not.
        for (int i = rim.bin(-.54f); i <= rim.bin(.54f); ++i) {
            const float z = rim.z[i];
            if (z > -.09f || z < -1.14f)
                continue;
            int lo = i, hi = i;
            while (lo > 0 && std::abs(rim.z[lo - 1] - z) < .093f)
                --lo;
            while (hi < 2 * rim.half && std::abs(rim.z[hi + 1] - z) < .093f)
                ++hi;
            if (hi - lo <= rim.right - rim.left)
                continue;
            int rolled = 0;
            for (int j = lo; j <= hi; ++j) {
                const float tip = front(rim.y(j), rim.z[j] + .035f);
                if (std::isfinite(tip) && front(rim.y(j), rim.z[j] + .30f) > tip + .036f)
                    ++rolled;
            }
            if (rolled * 4 > hi - lo) {
                rim.left = lo;
                rim.right = hi;
                rim.height = z;
            }
        }
        return rim;
    }

    // At each station follow the transverse extent of the same front
    // sheet. The depth discontinuity at a notch ends the section even
    // when there is another, lower strand behind it.
    float section_width(Vec3f q, Vec3f axis, float pitch) const {
        float width = 0.f;
        for (float side : {-1.f, 1.f}) {
            float extent = 0.f;
            for (int i = 1; i <= 15; ++i) {
                const float step = pitch * i / 24.f;
                const auto point = q + axis * (step * side);
                const float d = front(point.y, point.z);
                if (!std::isfinite(d) || std::abs(d - point.x) > .135f)
                    break;
                extent = step;
            }
            width += extent;
        }
        return width;
    }

    void fit_fringe(const BrowRim &rim) {
        std::vector<U32> ids;
        for (const auto &shape : blade_profiles)
            if (emit.courses[shape.id].role == AH_CARD_LAYER_BODY)
                ids.push_back(shape.id);
        if (ids.empty())
            return;
        std::ranges::sort(ids, {}, [&](U32 id) { return emit.courses[id].rows[13].position[1].y; });
        const float lo = rim.y(rim.left), hi = rim.y(rim.right);
        std::vector<U32> bowl;
        if (rim.cupped()) {
            for (auto id : ids) {
                const auto q = scroll_centers(emit.courses[id]);
                if (q[13].y >= lo - .125f && q[13].y <= hi + .015f)
                    bowl.push_back(id);
            }
        }
        for (auto id : ids) {
            const auto &p = emit.courses[id];
            const auto original = scroll_centers(p);
            const auto &profile = *std::ranges::find(blade_profiles, id, &BladeProfile::id);
            const auto it = std::ranges::find(bowl, id);
            const bool rounded = it != bowl.end() && bowl.size() >= 2;
            const float pitch = (hi - lo) / std::max(1.f, float(bowl.size()));
            const auto apex = (profile.tip - head) * (1.f / R);
            const float y = profile.hero() ? apex.y : rounded ? lo + pitch * (float(it - bowl.begin()) + .5f) : original.back().y;
            float z = rim.z[rim.bin(y)];
            if (profile.hero())
                z = apex.z;
            else if (rounded)
                z = std::clamp(z, rim.height - .035f, rim.height + .055f) + .018f;
            else if (std::abs(z - original.back().z) > .15f)
                z = original.back().z;
            const auto &mid = p.rows[12].position;
            const float girth = length(mid[2] - mid[0]) / R;
            const float target = rounded ? std::clamp(1.16f * pitch, .68f * girth, 1.25f * girth) : girth;
            auto curve = original;
            for (int j = 8; j <= 20; ++j) {
                const float t = (j - 8) / 12.f;
                const float w = smooth(t);
                auto &q = curve[j];
                q.y += (y - original.back().y) * w;
                q.z += (z - original.back().z) * w;
                std::vector<float> depths;
                for (int k = -2; k <= 2; ++k) {
                    const float x = front(q.y + k * target * .12f, q.z);
                    if (std::isfinite(x) && std::abs(x - q.x) < .36f)
                        depths.push_back(x);
                }
                const float x = quantile(depths, .50f, q.x);
                const float pull = rounded ? .94f : .34f;
                q.x += pull * smooth(t * 3.f) * (x - q.x);
            }
            if (profile.hero()) {
                const auto delta = apex - curve.back();
                for (int j = 14; j <= 20; ++j)
                    curve[j] = curve[j] + delta * smooth((j - 14.f) / 6.f);
            }
            curve = wave_spline(curve);
            const auto basis = wave_frames(p, curve, 20, .037f, .036f);
            std::vector<float> widths;
            for (int j = 0; j <= 20; ++j) {
                const auto &v = p.rows[j].position;
                const float old = length(v[2] - v[0]) / R;
                const auto q = curve[j];
                const float extent = section_width(q, basis[j].b, target);
                const float local = std::clamp(extent, .12f * target, 1.08f * target);
                const float w = smooth((j - 9.f) / 6.f);
                const float support = rounded ? std::max(.87f * target, local) : local;
                float width = std::lerp(old, support, w * (rounded ? 1.f : .42f));
                if (j >= 18) {
                    const float run = smooth((j - 17.f) / 3.f);
                    const float shoulder = section_width({q.x, q.y, q.z + .045f}, basis[j].b, target);
                    const float retention = std::clamp(shoulder / target, .08f, 1.f);
                    const float cap = rounded ? .42f + .17f * retention :
                                      profile.hero() ? .065f + .075f * retention : .075f + .22f * retention;
                    width = std::lerp(width, target * cap, run * run);
                }
                widths.push_back(width);
            }
            auto &c = emit.clearance;
            if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const U32 hits = c.added();
            for (float amount : {1.f, .78f, .52f, .29f}) {
                auto fit = p;
                fit.petal = true;
                for (int j = 0; j <= 20; ++j) {
                    const auto &v = p.rows[j].position;
                    const float width = std::lerp(length(v[2] - v[0]) / R, widths[j], amount);
                    scroll_section(fit, j, basis[j], blend(original[j], curve[j], amount), width, 0.f);
                }
                seat_blade(fit, {}, rounded ? .42f : .92f);
                // Hold the launch and parting fixed. A diagonal trace can
                // otherwise pivot against the next bank as the rim opens.
                if (gathered_sides) {
                    // The diagonal field fit already contains the J return.
                    // Rescale its rails about the fitted spine without
                    // mixing frames across the bend of the lock.
                    fit = p;
                    for (int j = 11; j <= 20; ++j) {
                        const auto &v = p.rows[j].position;
                        const auto center = (v[0] + v[1] + v[2]) * (1.f / 3.f);
                        const float gain = std::lerp(1.f, widths[j] * R / length(v[2] - v[0]),
                                                     smooth((j - 14.f) / 6.f) * amount);
                        for (int k = 0; k < 3; ++k)
                            fit.rows[j].position[k] = center + (v[k] - center) * gain;
                    }
                }
                if (accept_join(id, fit, hits + (rounded ? 60 : profile.hero() ? 45 : 16), true))
                    break;
            }
        }
    }

    // The fringe traces are samples of the front surface. Several traces
    // may end in one lobe. Keep one full-length leaf per pointed return and
    // use the shorter tracks to back the dome, stopping above the fork.
    void separate_fringe_returns(const BrowRim &rim) {
        const bool gathered = rim.cupped() && !std::ranges::any_of(blade_profiles, &BladeProfile::hero);
        if (!gathered && !std::ranges::any_of(blade_profiles, &BladeProfile::hero))
            return;
        std::vector<U32> front;
        for (const auto &s : blade_profiles) {
            const auto &p = emit.courses[s.id];
            if (p.columns == 3 && p.rows.size() == 21)
                front.push_back(s.id);
        }
        const size_t count = gathered ? 6 : 7;
        if (front.size() < count)
            return;
        const auto center = [&](U32 id, int j) {
            const auto &v = emit.courses[id].rows[j].position;
            return ((v[0] + v[1] + v[2]) * (1.f / 3.f) - head) * (1.f / R);
        };
        const auto span = [&](U32 id) {
            const auto &v = emit.courses[id].rows[12].position;
            return length(v[2] - v[0]) / R;
        };
        std::set<U32> backing;
        if (gathered) {
            // Keep the separated outer lock, four tracks over the shared
            // bowl and the shorter return bordering the cheek.
            std::ranges::sort(front, {}, [&](U32 id) { return center(id, 13).y; });
            const float lo = rim.y(rim.left), hi = rim.y(rim.right);
            std::set<U32> keep{front.front()};
            for (float y : {lo, std::lerp(lo, hi, .25f), std::lerp(lo, hi, .51f),
                            std::lerp(lo, hi, .77f), hi + .07f}) {
                float best = INFINITY;
                U32 chosen = front.back();
                for (auto id : front)
                    if (!keep.contains(id) && std::abs(center(id, 13).y - y) < best) {
                        best = std::abs(center(id, 13).y - y);
                        chosen = id;
                    }
                keep.insert(chosen);
            }
            for (auto id : front)
                if (!keep.contains(id))
                    backing.insert(id);
            front.assign(keep.begin(), keep.end());
        }
        while (front.size() > count) {
            // Sideburns under the cheek drape do not need another point.
            auto remove = *std::ranges::max_element(front, {}, [&](U32 i) { return std::abs(center(i, 16).y); });
            if (std::abs(center(remove, 16).y) < (gathered ? .62f : .97f)) {
                float closest = INFINITY;
                for (auto i : front)
                    for (auto j : front) {
                        if (j <= i)
                            continue;
                        const float gap = length(center(i, 20) - center(j, 20)) +
                                          .28f * length(center(i, 14) - center(j, 14));
                        if (gap < closest) {
                            closest = gap;
                            remove = span(i) < span(j) ? i : j;
                        }
                    }
            }
            backing.insert(remove);
            std::erase(front, remove);
        }
        for (const auto &shape : blade_profiles) {
            const auto id = shape.id;
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.rows.size() != 21)
                continue;
            if (backing.contains(id)) {
                auto fit = p;
                const auto original = scroll_centers(p);
                auto path = original;
                // Resample the supporting shoulder in its own arclength.
                // Pull the entire section under the outer prism, then
                // turn the end into the shell before the tips separate.
                const auto arc = stations(p.strand.path);
                int stop = 12;
                while (stop < 18 && original[stop].z > .04f)
                    ++stop;
                for (int j = 0; j <= 20; ++j) {
                    const float v = j / 20.f;
                    const float s = v * arc[stop];
                    int k = 0;
                    while (k + 1 < stop && arc[k + 1] < s)
                        ++k;
                    const float f = (s - arc[k]) / (arc[k + 1] - arc[k]);
                    const auto q = blend(original[k], original[k + 1], f);
                    path[j] = q - unit(q) * (.10f * smooth((v - .32f) / .48f));
                }
                const auto frames = wave_frames(p, path, 20);
                for (int j = 0; j <= 20; ++j) {
                    const float v = j / 20.f;
                    const float width = span(id) * (.35f + .65f * smooth(v / .53f)) *
                                        (1.f - .94f * smooth((v - .76f) / .24f));
                    scroll_section(fit, j, frames[j], path[j], width, 0.f);
                }
                fit.role = AH_CARD_LAYER_BASE;
                fit.buried = true;
                fit.tile = card_v2_tile_for_lock(g.ctx, fit.role, id);
                if (emit.inner + fit.cost() <= budget(g.ctx) * 34 / 100 &&
                    accept_join(id, fit, std::nullopt, true)) {
                    auto &card = emit.out.cards[id];
                    card.layer_role = AH_CARD_LAYER_BASE;
                    card.tip_archetype = AH_CARD_V2_TIP_UNOBSERVED;
                    card.tile_index = emit.courses[id].tile;
                    emit.inner += emit.courses[id].cost();
                }
                continue;
            }
        }
    }

    void finish_blades() {
        for (const auto &shape : blade_profiles) {
            const auto &p = emit.courses[shape.id];
            auto &c = emit.clearance;
            if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, shape.id))
                continue;
            const U32 contacts = c.added();
            const auto delta = shape.tip - p.strand.path.back().p;
            const auto shift = delta * std::min(1.f, .175f * R / std::max(length(delta), .001f * R));
            bool seated = false;
            for (float weight : {1.f, .75f, .48f, .25f}) {
                auto fit = p;
                for (U32 j = 0; j < p.rows.size(); ++j) {
                    const float t = float(j) / (p.rows.size() - 1);
                    const float tail = smooth((t - .49f) / .51f);
                    const auto &v = p.rows[j].position;
                    const float rim = smooth((t - .55f) / .32f);
                    const float span =
                        1.f + weight * ((shape.girth - 1.f) * smooth(t / .48f) - .24f * shape.notch * rim +
                                        .21f * shape.release * smooth((t - .36f) / .21f));
                    const auto center = p.strand.path[j].p;
                    const float bend =
                        (.5f * shape.bend[j] + .25f * (shape.bend[j ? j - 1 : j] + shape.bend[std::min(j + 1, 20u)])) *
                        R;
                    for (int k = 0; k < 3; ++k)
                        fit.rows[j].position[k] =
                            center + (v[k] - center) * span + shift * (tail * weight) + Vec3f{0, bend * weight, 0};
                }
                conform_sections(fit, weight);
                if (accept_join(shape.id, fit, contacts + 21 + U32(4 * shape.release), true)) {
                    seated = true;
                    break;
                }
            }
            if (seated)
                continue;
            // The wider lobe can be blocked while there is still room to
            // seat the original span. Interpolate all three rails together
            // and check parallel transport again on the actual new spine.
            auto target = p;
            conform_sections(target, 1.f);
            for (float fraction : {.84f, .64f, .46f, .30f}) {
                auto fit = p;
                for (U32 j = 0; j < fit.rows.size(); ++j)
                    for (int k = 0; k < 3; ++k) {
                        auto &v = fit.rows[j].position[k];
                        v = blend(v, target.rows[j].position[k], fraction);
                        fit.normals[j][k] = unit(blend(fit.normals[j][k], target.normals[j][k], fraction));
                    }
                parameterize(fit);
                bool fair_section = true;
                float last_bend = 0.f;
                Section prev{};
                for (U32 j = 0; j < fit.rows.size(); ++j) {
                    const auto &row = fit.rows[j].position;
                    const auto tangent = unit(fit.strand.path[std::min(j + 1, U32(fit.rows.size() - 1))].p -
                                              fit.strand.path[j ? j - 1 : j].p);
                    const auto side = perpendicular(tangent, row[2] - row[0]);
                    if (j && dot(side, transport_section(prev.b, prev.t, tangent)) < .99912f) {
                        fair_section = false;
                        break;
                    }
                    if (j && j + 1 < fit.rows.size()) {
                        const auto &path = fit.strand.path;
                        const auto in = unit(path[j].p - path[j - 1].p);
                        const auto out = unit(path[j + 1].p - path[j].p);
                        const float bend = dot(out - in, side);
                        if (bend * last_bend < 0.f && std::min(std::abs(bend), std::abs(last_bend)) > .075f) {
                            fair_section = false;
                            break;
                        }
                        last_bend = bend;
                    }
                    prev = {tangent, {}, side};
                }
                if (fair_section && accept_join(shape.id, fit, contacts + 13, true))
                    break;
            }
        }
        for (const auto &shape : blade_profiles) {
            const auto &p = emit.courses[shape.id];
            auto &c = emit.clearance;
            if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, shape.id))
                continue;
            const U32 contacts = c.added();
            for (float strength : {1.f, .42f, .15f}) {
                auto fit = p;
                seat_blade(fit, shape, strength);
                if (accept_join(shape.id, fit, contacts + 55, true))
                    break;
            }
            // Preserve the seated frame when restoring the last taper.
            // A crescent often has a free wing and a wing touching the
            // aperture. Try the full width on the supported side first.
            if (!shape.hero())
                continue;
            auto flare = [&](float fraction, float bias, size_t fixed) {
                auto fit = p;
                for (size_t j = p.rows.size() - 4; j + fixed < p.rows.size(); ++j) {
                    const auto center = p.strand.path[j].p;
                    const auto &v = p.rows[j].position;
                    const auto axis = v[2] - v[0];
                    const float ratio = std::clamp(shape.taper_width(center.z, head.z) / length(axis), 1.f, 1.48f);
                    const float grow = fraction * (ratio - 1.f);
                    for (int k = 0; k < 3; ++k)
                        fit.rows[j].position[k] = v[k] + (v[k] - center + axis * (.5f * bias)) * grow;
                }
                return accept_join(shape.id, fit, contacts + 55, true);
            };
            constexpr std::array bias{0.f, .33f, -.33f, .66f, -.66f};
            for (float fraction : {1.f, .80f, .60f, .33f, .10f})
                if (std::ranges::any_of(bias, [&](float side) {
                        return flare(fraction, side, 1) || flare(fraction, side, 2) || flare(fraction, side, 3);
                    }))
                    break;
        }
    }

    // The frontal surface may have several flow directions at the same
    // height. Track the direction of least normal variation on each lobe.
    // Subtract the mean gradient so the tilt of the forehead does not
    // get mistaken for a ridge. A depth jump is a boundary, not a tangent.
    struct FringeField {
        const BundlePlanner &plan;
        BundleSupport support;
        static constexpr int n = 161, mid = n / 2;
        static constexpr float step = .018f;
        std::vector<float> depth = std::vector<float>(n * n);
        struct Direction {
            float angle{}, confidence{};
        };
        std::vector<Direction> field = std::vector<Direction>(n * n);

        std::array<float, n> drift{};
        float sweep{}, divergence{};

        explicit FringeField(const BundlePlanner &owner, const BundleSupport &cloud) : plan(owner), support(cloud) {
            // Structural rails can span several short interpolated followers.
            // Keep both sources in the same directional neighbourhood.
            const auto &ctx = owner.g.ctx;
            for (const auto id : ctx.locks.eligible) {
                const auto guide = structural_guide(ctx.analysis, ctx.locks, id);
                if (guide.stem_routed || sculpted(guide.feature))
                    continue;
                const auto &points = guide.points;
                for (size_t j = 1; j + 1 < points.size(); ++j) {
                    const auto p = points[j].position;
                    const auto q = (p - owner.head) * (1.f / owner.R);
                    if (q.x < .22f || std::abs(q.y) > 1.4f)
                        continue;
                    const auto [x, y, z] = support.cell(p);
                    const auto t = unit(points[j + 1].position - points[j - 1].position);
                    support.flow[ribbon_occupancy_key(x, y, z)].push_back({p, t, unit(q)});
                }
            }
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i)
                    depth[j * n + i] = plan.front((i - mid) * step, (j - mid) * step);
            for (int j = 7; j < n - 7; ++j)
                for (int i = 7; i < n - 7; ++i) {
                    const int k = j * n + i;
                    const float x = depth[k];
                    if (!std::isfinite(x))
                        continue;
                    float y = 0, z = 0, yy = 0, yz = 0, zz = 0, total = 0;
                    for (int b = -5; b <= 5; ++b)
                        for (int a = -5; a <= 5; ++a) {
                            const int u = k + b * n + a;
                            float l = depth[u + 2] - depth[u - 2];
                            float h = depth[u + 2 * n] - depth[u - 2 * n];
                            if (!std::isfinite(l + h) || std::abs(depth[u] - x) > .24f)
                                continue;
                            const float w = 1.f / (1.f + .0625f * (a * a + b * b));
                            l = std::clamp(l, -.22f, .22f);
                            h = std::clamp(h, -.22f, .22f);
                            y += w * l;
                            z += w * h;
                            yy += w * l * l;
                            yz += w * l * h;
                            zz += w * h * h;
                            total += w;
                        }
                    if (total < 3.f)
                        continue;
                    yy -= y * y / total;
                    yz -= y * z / total;
                    zz -= z * z / total;
                    auto &d = field[k];
                    d.angle = .5f * std::atan2(2.f * yz, std::max(-.35f * std::abs(yz), yy - zz));
                    d.confidence = smooth(std::hypot(yy - zz, 2.f * yz) / (.010f + yy + zz)) * smooth(total / 26.f);
                }
            // Advect the neighbourhood as well as its individual fibres.
            // Otherwise neighbouring solutions all fall into the deepest
            // notch of a broad lock and leave its opposite wing uncovered.
            std::array<float, n> velocity{};
            for (int j = 7; j < n - 7; ++j) {
                float sum = 0, wt = 0;
                for (int i = mid - 24; i <= mid + 24; ++i) {
                    const auto &d = field[j * n + i];
                    const float weight = d.confidence / (1.f + .004f * (i - mid) * (i - mid));
                    sum += d.angle * weight;
                    wt += weight;
                }
                velocity[j] = std::tan(sum / (wt + 1.f));
            }
            float inclination = 0.f;
            for (int j = mid + 8; j <= mid + 36; ++j)
                inclination += velocity[j] / 29.f;
            // For a nearly balanced part, neighbours on opposite banks
            // diverge rapidly. Increase their relative spacing stiffness.
            const float brow_depth = depth[(mid + 21) * n + mid];
            divergence = std::isfinite(brow_depth)
                             ? smooth((.11f - std::abs(inclination)) / .055f) * smooth((1.6f - brow_depth) / .2f)
                             : 0.f;
            sweep = plan.gathered_sides ? smooth((std::abs(inclination) - .23f) / .18f) : 0.f;
            for (int sign : {-1, 1}) {
                float slope = 0.f;
                for (int j = mid + 21; j > 0 && j < n - 1; j += sign) {
                    slope = std::lerp(slope, velocity[j], .21f);
                    const float z = step * (j - mid);
                    drift[j + sign] = drift[j] - sign * step * slope * smooth((z + .47f) / .56f);
                }
            }
        }

        float carrier(float z) const {
            const float h = std::clamp(z / step + mid, 0.f, n - 1.001f);
            return std::lerp(drift[int(h)], drift[int(h) + 1], h - int(h));
        }

        // Integrate on the shell in both directions from the brow. The
        // projection here is local, so an occluded return cannot be replaced
        // by a point on the back of the head.
        float angle(Vec3f q, float previous) const {
            const int i = mid + int(std::round(q.y / step)), j = mid + int(std::round(q.z / step));
            float sum = 0.f, wt = 0.f;
            for (int b = std::max(0, j - 2); b <= std::min(n - 1, j + 2); ++b)
                for (int a = std::max(0, i - 2); a <= std::min(n - 1, i + 2); ++a) {
                    const auto &v = field[b * n + a];
                    const float w = v.confidence * smooth(1.f - std::abs(depth[b * n + a] - q.x) / .22f);
                    sum += v.angle * w;
                    wt += w;
                }
            const auto normal = unit(Vec3f{1, .51f * q.y, .72f * std::max(0.f, q.z)});
            const auto along = perpendicular(normal, {0, std::sin(previous), -std::cos(previous)});
            const auto t = support.frame(plan.head + q * plan.R, along, normal).t;
            const float guide = std::clamp(std::atan2(t.y, std::max(.25f, -t.z)), -.95f, .95f);
            return std::clamp((sum + (previous + 1.6f * guide)) / (wt + 2.6f), -.93f, .93f);
        }
    };

    struct FringeTrace {
        Path path;
        float depth{}, groove{};
        Vec3f tip{};
    };

    FringeTrace trace_fringe(const FringeField &field, float seed) const {
        constexpr float brow = .38f;
        const float x = front(seed, brow);
        if (!std::isfinite(x))
            return {};
        const Vec3f start{x, seed, brow};
        const auto knot = [&](Vec3f q) {
            return Knot{head + q * R, unit(Vec3f{1.f, .57f * q.y, .71f * std::max(.0f, q.z)}), {}, 0};
        };
        FringeTrace trace;
        trace.depth = x;
        for (int sign : {-1, 1}) {
            auto q = start;
            float direction = field.angle(q, .0f);
            Path arc;
            for (int k = 0; k < 86; ++k) {
                const float a = field.angle(q, direction);
                const float turn = std::clamp(a - direction, -.21f, .21f);
                direction += .41f * turn;
                const float ds = sign * .028f;
                Vec3f next{q.x, q.y + ds * std::sin(direction), q.z - ds * std::cos(direction)};
                const float carry = field.carrier(next.z);
                const float lag = q.y - seed - field.carrier(q.z);
                const float freedom = std::lerp(.55f, .92f, smooth((std::abs(direction) - .34f) / .37f));
                const float release = field.divergence * .71f * smooth((.54f - q.z) / .46f);
                const float target = std::lerp(std::atan((carry - field.carrier(q.z)) / ds), direction,
                                               flow.has_updo_bun ? .57f : std::lerp(freedom, .47f, field.divergence));
                next.y = q.y + ds * std::sin(std::lerp(target, direction, std::max(release, field.sweep * .72f))) -
                         std::lerp(.054f + .027f * field.divergence, .017f, field.sweep) * lag * (1.f - .93f * release);
                if (next.z < -1.13f || next.z > .90f || std::abs(next.y) > 1.32f)
                    break;
                // Follow a bending edge into its point. Search transverse
                // to the prediction, never across a discontinuity in depth.
                float best = INFINITY;
                Vec3f pick{};
                for (int d : {0, -1, 1}) {
                    const float y = next.y + .012f * d;
                    const float h = front(y, next.z);
                    if (!std::isfinite(h) || std::abs(h - q.x) > .235f)
                        continue;
                    const float loss = .082f * std::abs(d) + .32f * std::abs(h - q.x);
                    if (loss < best) {
                        best = loss;
                        pick = {h, y, next.z};
                    }
                }
                if (!std::isfinite(best))
                    break;
                if (sign > 0 && emit.occupancy.empty(head + pick * R))
                    break;
                const float actual = std::atan2(sign * (pick.y - q.y), sign * (q.z - pick.z));
                direction = std::lerp(direction, actual, .10f);
                arc.push_back(knot(pick));
                q = pick;
            }
            if (sign < 0) {
                trace.path.assign(arc.rbegin(), arc.rend());
                trace.path.push_back(knot(start));
            } else {
                trace.path.insert(trace.path.end(), arc.begin(), arc.end());
                trace.tip = q;
            }
        }
        return trace;
    }

    // The launch is guided by the same local 3-D clump field as the
    // descending section. March back over the brow with a transported
    // transverse direction and retain the measured roll into the part.
    Path fringe_root(const Path &face, const BundleSupport &support) const {
        const auto brow = (face.front().p - head) * (1.f / R);
        const float beta = std::atan2(brow.x, brow.z);
        const float start = .20f;
        Vec3f last = brow;
        Path path;
        for (int k = 1; k <= 18; ++k) {
            const float t = k / 18.f;
            const float a = std::lerp(beta, start, t);
            const Vec3f ray{std::sin(a), 0, std::cos(a)};
            const auto along = unit(Vec3f{ray.z, .50f * brow.y, -ray.x});
            const auto flow_t = support.frame(head + last * R, along, ray).t;
            const float radial = std::lerp(std::hypot(brow.x, brow.z), crest.shell, t);
            const float guided = last.y - flow_t.y * radial * (beta - start) / 18.f;
            const float y = std::lerp(guided, brow.y * (1.f - .66f * smooth(t)), .23f);
            const auto base = head + Vec3f{0, y, 0} * R;
            const auto hit = ray_cast(src.mesh, src.exterior_bvh, base + ray * (2.72f * R), ray * -1.f, 2.26f * R);
            const float measured = hit ? length(hit->position - base) / R : radial;
            const auto n = unit(ray + Vec3f{0, .53f * y, 0});
            const float r = std::clamp(measured, radial - .21f, radial + .18f);
            const auto p = base + (ray * r - n * (.061f * smooth((t - .52f) / .48f))) * R;
            path.push_back({p, n, {}, 0});
            last = (p - head) * (1.f / R);
        }
        std::reverse(path.begin(), path.end());
        path.insert(path.end(), face.begin(), face.end());
        return path;
    }

    void fringe_blades(const BundleSupport &support) {
        if (compact || !crest.bounds.empty() || !g.banks.inferred)
            return;
        constexpr int bins = 121, middle = bins / 2;
        const FringeField field(*this, support);
        std::array<FringeTrace, bins> traces;
        std::vector<float> depth;
        for (int i = 0; i < bins; ++i) {
            auto &tr = traces[i];
            tr = trace_fringe(field, (i - middle) * FringeField::step);
            if (std::abs(i - middle) < 27 && tr.path.size() >= 12)
                depth.push_back(tr.depth);
        }
        if (depth.size() < 20)
            return;
        const float thick = quantile(depth, .50f, 1.20f);
        const float span = std::clamp(.62f * thick, .78f, 1.06f);
        const int lo = middle - int(span / FringeField::step), hi = 2 * middle - lo;
        const int pitch =
            std::clamp(int(std::round(.118f * thick / FringeField::step)), 7, flow.has_updo_bun ? 10 : 11);
        for (int i = lo + 3; i <= hi - 3; ++i) {
            auto &tr = traces[i];
            const auto &l = traces[i - 3], &r = traces[i + 3];
            const float notch = tr.tip.z - std::max(l.tip.z, r.tip.z);
            const float valley = .5f * (l.depth + r.depth) - tr.depth;
            tr.groove = std::clamp(notch, 0.f, .32f) + std::clamp(1.4f * valley, -.08f, .18f);
        }
        std::vector<int> cuts{lo};
        while (hi - cuts.back() > pitch * 1.50f) {
            const int start = cuts.back();
            float best = -INFINITY;
            int cut = start + pitch;
            for (int k = pitch * 2 / 3; k <= pitch * 3 / 2 && start + k <= hi - pitch / 2; ++k) {
                const float score = traces[start + k].groove - .024f * std::abs(k - pitch);
                if (score > best) {
                    best = score;
                    cut = start + k;
                }
            }
            cuts.push_back(cut);
        }
        cuts.push_back(hi);
        const auto plume = central_plume();
        bool assigned = false;
        int core = -1;
        if (plume) {
            float best = INFINITY;
            for (int k = lo; k <= hi; ++k) {
                const auto &tr = traces[k];
                if (tr.path.size() < 15 || !plume->contains(tr.tip))
                    continue;
                const float error =
                    length(tr.tip - plume->peak) + .30f * std::abs((k - middle) * FringeField::step - plume->middle());
                if (error < best) {
                    best = error;
                    core = k;
                }
            }
        }
        for (int pass = 0; pass < 2; ++pass)
            for (int index = pass; index + 1 < int(cuts.size()); index += 2) {
                const int a = cuts[index], b = cuts[index + 1], mid = (a + b) / 2;
                int tip = -1;
                float best = INFINITY;
                for (int i = a + 1; i < b; ++i) {
                    const auto &tr = traces[i];
                    if (tr.path.size() < 15 || tr.depth < .77f || tr.tip.z > .33f)
                        continue;
                    const float score =
                        tr.tip.z + (flow.has_updo_bun ? .024f : .012f + .002f * field.divergence) * std::abs(i - mid) -
                        .10f * tr.depth;
                    if (score < best) {
                        best = score;
                        tip = i;
                    }
                }
                if (tip < 0)
                    continue;
                const bool hero = core >= 0 && plume->contains(traces[tip].tip);
                if (hero && assigned)
                    continue;
                if (hero)
                    tip = core;
                const auto &tr = traces[tip];
                // Width is a half span in sculpt_lock. In a thick shell a
                // wider root already lies on the adjoining lobe.
                const bool thick = crest.thickness() > .5f;
                const float half = hero ? (thick ? .58f : .655f) * plume->width() : .5f * (b - a) * FringeField::step;
                const float prominence = .5f * (traces[a].tip.z + traces[b].tip.z) - tr.tip.z;
                const float reach = std::clamp(.99f + .69f * prominence, .74f, 1.33f);
                auto face = tr.path;
                for (size_t j = 0; j < face.size(); ++j) {
                    const float u = float(j) / (face.size() - 1);
                    const auto q = (face[j].p - head) * (1.f / R);
                    float dy = (mid - tip) * FringeField::step * (1.f - smooth((u - .55f) / .45f));
                    if (hero) {
                        const float bend =
                            smooth((plume->height + .16f - q.z) / (plume->height + .16f - plume->peak.z));
                        const float y =
                            std::lerp(plume->middle() - .135f * plume->hand() * smooth((q.z - plume->height) / .87f),
                                      plume->peak.y, bend);
                        dy = (y - q.y) * .92f;
                    }
                    const float h = front(q.y + dy, q.z);
                    if (std::isfinite(h) && std::abs(h - q.x) < .22f) {
                        face[j].p.x = head.x + h * R;
                        face[j].p.y += dy * R;
                    }
                }
                if (hero) {
                    const auto top = face.back().p;
                    const auto tip_pos = head + plume->peak * R;
                    if (length(tip_pos - top) <= .04f * R)
                        face.back().p = tip_pos;
                    else
                        for (int k = 1; k <= 6; ++k) {
                            auto sample = face.back();
                            sample.p = blend(top, tip_pos, k / 6.f);
                            face.push_back(sample);
                        }
                }
                auto path = fringe_root(face, field.support);
                for (int j = 0; j < 4; ++j)
                    fair(path, .72f);
                for (auto &k : path)
                    k.p = outside(src, k.p, emit.margin + .043f * R);
                if (stations(path).back() < .76f * R)
                    continue;
                for (int trial = 0; trial < 5; ++trial) {
                    auto rail = fair_lock(path, 10);
                    for (int j = 0; j <= 20; ++j) {
                        const float f = .05f * j;
                        const float release =
                            hero ? (thick ? .24f : .208f) : std::clamp(.235f + .19f * prominence, .18f, .38f);
                        const float taper = 1.f - .957f * std::pow(std::max(0.f, 1.f - (1.f - f) / release), 1.34f);
                        const float flank = plume && !hero ? smooth((.66f - std::abs(tr.tip.y)) / .25f) : 0.f;
                        rail[j].width =
                            R * half * 1.24f * (.38f + .62f * smooth(f / .41f)) * taper * (1.f + .12f * flank);
                        rail[j].p = rail[j].p +
                                    rail[j].n * ((flow.has_updo_bun ? .005f + .038f * pass : .005f + .029f * pass) * R);
                    }
                    if (sculpt_lock(rail, true, AH_CARD_LAYER_BODY)) {
                        if (hero) {
                            assigned = true;
                            blade_profiles.push_back({U32(emit.courses.size() - 1),
                                                      1.f,
                                                      .0f,
                                                      head + plume->peak * R,
                                                      {},
                                                      0.f,
                                                      plume->width() * R});
                            break;
                        }
                        const float notch = std::clamp(prominence, .0f, .32f);
                        auto &profile = blade_profiles.emplace_back(
                            BladeProfile{U32(emit.courses.size() - 1), reach, notch, head + tr.tip * R});
                        // Release lateral packing pressure on the final turn.
                        // The measured directional residual is integrated in
                        // arc length, with the brow as the neutral station.
                        profile.release = field.divergence;
                        const auto &p = emit.courses.back().strand.path;
                        for (int step : {-1, 1}) {
                            float turn = 0.f;
                            for (int j = 12; j + step >= 0 && j + step < 21; j += step) {
                                const auto q = (p[j].p - head) * (1.f / R);
                                const auto delta = (p[j + step].p - p[j].p) * (float(step) / R);
                                const float angle = std::atan2(delta.y, -delta.z);
                                const float sample = field.angle(q, angle);
                                const float diff = std::sin(sample) * std::hypot(delta.y, delta.z) - delta.y;
                                turn = .85f * turn + step * std::clamp(diff, -.042f, .042f);
                                profile.bend[j + step] =
                                    field.sweep * turn * .96f * smooth((.92f - q.z) / .27f) +
                                    (1.f - field.sweep) * turn * smooth((j - 10.f) / 4.f) *
                                        (flow.has_updo_bun ? 0.f : .04f + .54f * field.divergence) +
                                    field.divergence * (turn * .80f * smooth((.98f - q.z) / .32f) +
                                                        (p.front().p.y - p[j].p.y) / R * .18f *
                                                            smooth((q.z - .41f) / .46f) * smooth((1.18f - q.z) / .28f));
                            }
                        }
                        // Anchor the descending return at its measured apex.
                        // Distribute the integral residual over the brow so
                        // the last turn can retain its full signed tangent.
                        const auto end = profile.bend.back();
                        for (int j = 7; j <= 20; ++j) {
                            const float anchor = smooth((j - 7.f) / 7.f);
                            profile.bend[j] -= end * field.divergence * .30f * anchor;
                        }
                        break;
                    }
                    if (path.size() <= 23)
                        break;
                    path.resize(path.size() - 2);
                }
            }
        if (blade_profiles.size() >= 3) {
            emit.brow_span = std::min(.64f, span * .70f);
            emit.brow_floor = .36f;
        }
    }

    void shade_brow(bool thick = false) {
        if ((!flow.has_updo_bun && !thick) || !emit.brow_span)
            return;
        if (thick)
            emit.foundation_budget = budget(g.ctx) * 30 / 100;
        const auto end = emit.courses.size();
        for (size_t id = 0; id < end; ++id) {
            const auto &blade = emit.courses[id];
            if (blade.course != PlannedRibbon::Course::blade || blade.role != AH_CARD_LAYER_BODY)
                continue;
            if (std::abs(blade.rows[10].position[1].y - head.y) > (thick ? 1.22f : .60f) * R)
                continue;
            for (float recess : {.24f, .155f, .10f}) {
                PlannedRibbon base;
                base.columns = 3;
                base.role = AH_CARD_LAYER_BASE;
                base.course = PlannedRibbon::Course::blade;
                base.tile = card_v2_tile_for_lock(g.ctx, base.role, U32(emit.out.cards.size()));
                for (int j = 0; j <= 16; ++j) {
                    auto &v = base.rows.emplace_back().position;
                    const float t = j / 16.f, u = (thick ? 1.f + 10.f * t : 2.f + 8.5f * t);
                    const int i = int(u);
                    const auto &a = blade.rows[i].position, &b = blade.rows[i + 1].position;
                    const auto center = blend(a[1], b[1], u - i);
                    const float width = (thick ? 1.10f : .92f) * (1.f - .87f * smooth((t - .74f) / .26f));
                    auto &ns = base.normals.emplace_back();
                    for (int k = 0; k < 3; ++k)
                        ns[k] = unit(blend(blade.normals[i][k], blade.normals[i + 1][k], u - i));
                    for (int k = 0; k < 3; ++k) {
                        const auto q = blend(center, blend(a[k], b[k], u - i), width) -
                                       ns[1] * (R * recess * smooth(t + (thick ? .82f : .32f)));
                        v[k] = outside(src, q, emit.margin + .018f * R);
                    }
                }
                base.strand = e.anchor(base.rows.front().position[1], FeatureKind::bang);
                U32 bad{};
                if (certify(base, bad, true) != Fit::clear)
                    continue;
                parameterize(base);
                if (emit.emit_planned_ribbon(base))
                    break;
            }
        }
    }
    void seat_brow_lining() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.role != AH_CARD_LAYER_LINING || p.strand.collar || p.columns != 3)
                continue;
            auto fit = p;
            bool changed = false;
            for (auto &row : fit.rows)
                for (int k = 0; k < 3; ++k) {
                    auto &v = row.position[k];
                    const auto q = (v - head) * (1.f / R);
                    const float w = smooth((q.z - .72f) / .28f) * smooth((.79f - std::abs(q.y)) / .24f) *
                                    smooth((q.x + .48f) / .26f) * smooth((.83f - q.x) / .31f);
                    if (w > .01f) {
                        v = outside(src, v - unit(q) * (.065f * R * w), emit.margin + .01f * R);
                        changed = true;
                    }
                }
            if (changed && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                settle_change(id, fit, c.added() + 7, 4, .64f);
        }
    }
    void returning_locks(std::vector<Bundle> &all, std::vector<bool> &used, BundleSupport &support) {
        for (int side : {-1, 1}) {
            std::vector<std::pair<float, U32>> order;
            for (U32 i = 0; i < all.size(); ++i) {
                const auto &b = all[i];
                if (used[i] || b.tier == 1 || b.lock.feature == FeatureKind::ahoge)
                    continue;
                const auto q = (b.lock.path.back().p - head) * (1.f / R);
                if (q.x > .18f && q.z < -1.55f && side * q.y > .28f && side * q.y < 1.4f)
                    order.emplace_back(q.z, i);
            }
            std::ranges::sort(order);
            int count = 0;
            for (auto [z, i] : order) {
                auto strand = fit(all[i], AH_CARD_LAYER_BODY);
                strand.feature = FeatureKind::cheek_petal;
                strand.feature_fit = true;
                for (int j = 0; j < 3; ++j)
                    support.conform(strand.path, 1.f);
                bool placed = false;
                for (float start : {-.55f, -.88f, -1.11f}) {
                    auto a = strand;
                    auto &path = a.path;
                    auto it = std::ranges::find_if(path, [&](const Knot &k) { return k.p.z < head.z + start * R; });
                    if (it == path.end())
                        break;
                    for (auto k = path.begin(); k != it; ++k)
                        a.continuation.push_back(k->p);
                    path.erase(path.begin(), it);
                    a.attached = true;
                    if (release(std::move(a), AH_CARD_LAYER_BODY)) {
                        placed = true;
                        break;
                    }
                }
                if (placed) {
                    used[i] = true;
                    if (++count >= 4)
                        break;
                }
            }
        }
    }

    // Track lobes in horizontal sections, from a free end back to the
    // temple. A gravity streamline alone cuts the inside of an S curl.
    void cheek_sections(BundleSupport &support) {
        if (compact)
            return;
        support.record(emit);
        for (int side : {-1, 1}) {
            int admitted = 0;
            std::vector<std::pair<float, U32>> starts;
            for (U32 i = 0; i < support.cloud.size(); ++i) {
                const auto &sample = support.cloud[i];
                const auto q = (sample.p - head) * (1.f / R);
                if (q.z < -.90f && q.z > -3.4f && side * q.y > .36f && side * q.y < 1.22f && q.x > .26f &&
                    sample.weight > .32f)
                    starts.emplace_back(q.z, i);
            }
            std::ranges::sort(starts);
            std::set<std::uint64_t> tried;
            for (auto [z, i] : starts) {
                const auto &seed = support.cloud[i];
                if (seed.weight < .22f)
                    continue;
                const auto q = (seed.p - head) * (1.f / R);
                if (!tried.insert(ribbon_occupancy_key(int(q.x * 9), int(q.y * 9), int(q.z * 4))).second)
                    continue;
                if (tried.size() > 80)
                    break;
                const auto radial = unit(Vec3f{q.x, q.y, 0.f});
                Path path{{seed.p, radial, {}, .02f * R}};
                Vec3f velocity{};
                while (path.back().p.z < head.z - .14f * R) {
                    const auto prev = path.back().p;
                    const auto prediction = prev + velocity * .56f + Vec3f{0, 0, .067f * R};
                    float total = 0;
                    Vec3f delta{};
                    support.near(prediction, .235f * R, [&](U32 j, Vec3f d) {
                        const auto r = d * (1.f / R);
                        if (std::abs(r.z) > .062f)
                            return;
                        const auto &v = support.cloud[j];
                        const float w = (v.component == seed.component ? 1.f : .23f) * (.18f + v.weight) *
                                        std::exp(-68.f * (r.x * r.x + r.y * r.y) - 760.f * r.z * r.z);
                        delta = delta + d * w;
                        total += w;
                    });
                    if (total < .002f)
                        break;
                    auto p = prediction + delta * (.83f / total);
                    p.z = prediction.z;
                    auto hit = nearest_exterior(src, p, .135f * R, {});
                    if (!hit || (p.y - head.y) * side < .29f * R || p.x < head.x + .12f * R)
                        break;
                    p = blend(p, hit->position, .46f);
                    p.z = prediction.z;
                    velocity = p - prev;
                    velocity.z = 0;
                    if (length(velocity) > .155f * R)
                        break;
                    const auto normal = unit(Vec3f{p.x - head.x, p.y - head.y, 0.f});
                    path.push_back({p, normal, {}, .094f * R});
                }
                if (path.size() < 16)
                    continue;
                if (!flow.tail_ties.empty()) {
                    // At the jaw the source branch becomes independent of
                    // its temple guide. Attach it under the measured overlap.
                    while (path.size() > 17 && path.back().p.z > head.z - .83f * R)
                        path.pop_back();
                }
                std::ranges::reverse(path);
                for (int j = 0; j < 3; ++j)
                    fair(path, .42f);
                auto basis = frames(path);
                for (size_t j = 0; j < path.size(); ++j) {
                    auto &k = path[j];
                    for (int sign : {-1, 1})
                        while (k.width > .022f * R &&
                               !has_exterior_within(src, k.p + basis[j].b * (k.width * sign), .091f * R))
                            k.width *= .78f;
                    k.width *= 1.f - .86f * smooth((float(j) / (path.size() - 1) - .79f) / .21f);
                }
                auto lock = e.anchor(path.front().p, FeatureKind::cheek_petal, seed.component);
                lock.path = std::move(path);
                lock.attached = lock.feature_fit = true;
                if (release(std::move(lock), AH_CARD_LAYER_BODY)) {
                    support.record(emit);
                    if (++admitted >= 9)
                        break;
                }
            }
        }
    }

    void facial_bundles(std::vector<Bundle> &all, std::vector<bool> &used, U32 target) {
        if (compact)
            return;
        for (int side : {-1, 1, 0}) {
            std::vector<std::pair<float, U32>> ranked;
            for (U32 i = 0; i < all.size(); ++i) {
                const auto &b = all[i];
                if ((!side && emit.brow_span) || b.tier < 2 ||
                    b.lock.feature != (side ? FeatureKind::cheek_petal : FeatureKind::bang))
                    continue;
                const auto tip = (b.lock.path.back().p - head) * (1.f / R);
                if (tip.x < .38f || (side ? tip.y * side < .28f : std::abs(tip.y) > .86f))
                    continue;
                ranked.emplace_back(-b.span - .30f * b.depth, i);
            }
            std::ranges::sort(ranked);
            U32 count = 0;
            for (auto [score, i] : ranked) {
                auto strand = fit(all[i], AH_CARD_LAYER_BODY);
                strand.feature_fit = true;
                if (emit.emit(strand, AH_CARD_LAYER_BODY) || release(strand, AH_CARD_LAYER_BODY)) {
                    used[i] = true;
                    if (++count >= std::max(2u, target / 85))
                        break;
                }
            }
        }
    }
    void fill_lobes(BundleSupport &support, U32 count) {
        support.record(emit);
        const U32 end = U32(emit.out.cards.size()) + count;
        std::priority_queue<std::pair<float, U32>> ranked;
        const auto score = [&](U32 id) {
            const auto &q = support.cloud[id];
            if (q.weight < .24f)
                return 0.f;
            float s = 0;
            support.near(q.p, .20f * R,
                         [&](U32 j, Vec3f d) { s += support.cloud[j].weight * (1.f - dot(d, d) / (.04f * R * R)); });
            return q.weight * std::sqrt(1.f + s);
        };
        for (U32 i = 0; i < support.cloud.size(); ++i) {
            const auto &q = support.cloud[i];
            if (q.p.z < head.z + .50f * R && q.weight > .25f)
                ranked.emplace(score(i), i);
        }
        std::set<std::uint64_t> tried;
        while (!ranked.empty() && emit.out.cards.size() < end && emit.left() >= 68 && tried.size() < 10 * count + 120) {
            const auto [key, id] = ranked.top();
            ranked.pop();
            const float s = score(id);
            if (s < .50f)
                continue;
            if (s < .99f * key) {
                ranked.emplace(s, id);
                continue;
            }
            const auto v = (support.cloud[id].p - head) * (1.f / (.125f * R));
            if (!tried.insert(ribbon_occupancy_key(int(std::floor(v.x)), int(std::floor(v.y)), int(std::floor(v.z))))
                     .second)
                continue;
            auto path = support.trace(id);
            if (path.empty())
                continue;
            if (std::ranges::any_of(e.axes, [&](const PlaitAxis &axis) {
                    return std::ranges::any_of(axis.stations, [&](const auto &section) {
                        return length(section.center - support.cloud[id].p) < .92f * section.radius;
                    });
                }))
                continue;
            // A transverse trace across the bangs belongs to the arch,
            // never to the descending lobe field under the temples.
            const auto root = (path.front().p - head) * (1.f / R);
            if (root.x > .5f && root.z > -.14f && path.back().p.z > head.z - .42f * R &&
                (path.front().p.z - path.back().p.z) < .64f * stations(path).back())
                continue;
            auto strand = e.anchor(path.front().p, FeatureKind::sheet, support.cloud[id].component);
            strand.attached = true;
            strand.path = std::move(path);
            if (release(std::move(strand), AH_CARD_LAYER_BODY))
                support.record(emit);
        }
    }

    // A small welded hook can be absent from the render-follower
    // population. Recover its centreline by geodesic sections of the
    // projecting island, including the descending half of the turn.
    U32 raised_island() {
        if (flow.has_updo_bun)
            return 0;
        const auto &v = src.mesh.vertices;
        auto peak = std::ranges::max_element(v, {}, &Vec3f::z);
        if (peak == v.end() || peak->z < head.z + (crest.shell + .37f) * R)
            return 0;
        const auto &weld = src.topology.welded_vertex;
        const auto key = [&](VertexId i) { return weld.empty() ? i : weld[i]; };
        std::unordered_map<VertexId, std::vector<VertexId>> edges;
        for (const auto &tri : src.mesh.triangles) {
            for (int k = 0; k < 3; ++k) {
                const auto a = key(tri[k]), b = key(tri[(k + 1) % 3]);
                if (std::min(v[a].z, v[b].z) < head.z + (crest.shell - .28f) * R)
                    continue;
                edges[a].push_back(b);
                edges[b].push_back(a);
            }
        }
        const auto distances = [&](VertexId root) {
            using Step = std::pair<float, VertexId>;
            std::priority_queue<Step, std::vector<Step>, std::greater<Step>> q;
            std::map<VertexId, float> dist;
            q.emplace(0.f, root);
            while (!q.empty()) {
                const auto [d, i] = q.top();
                q.pop();
                if (!dist.emplace(i, d).second)
                    continue;
                for (auto j : edges[i])
                    if (!dist.contains(j))
                        q.emplace(d + length(v[i] - v[j]), j);
            }
            return dist;
        };
        const auto top = key(VertexId(peak - v.begin()));
        const auto island = distances(top);
        if (island.size() < 12 || island.size() > edges.size() / 2)
            return 0;
        const auto base = std::ranges::min_element(island, {}, [&](auto item) {
                              const auto d = (v[item.first] - head) * (1.f / R);
                              return std::hypot(d.x, d.y) + 1.6f * d.z;
                          })->first;
        const auto dist = distances(base);
        const float total = std::ranges::max_element(dist, {}, [](auto p) { return p.second; })->second;
        if (total < .48f * R)
            return 0;
        Path axis;
        for (int j = 0; j <= 32; ++j) {
            const float u = j / 32.f;
            Vec3f center{};
            float sum = 0.f;
            for (const auto &[i, d] : dist) {
                const float w = smooth(1.f - std::abs(d / total - u) * 13.f);
                center = center + v[i] * w;
                sum += w;
            }
            if (sum > 0) {
                center = center * (1.f / sum);
                std::vector<float> radii;
                for (const auto &[i, d] : dist)
                    if (std::abs(d / total - u) < .04f)
                        radii.push_back(length(v[i] - center));
                axis.push_back({center, {}, {}, std::clamp(quantile(radii, .70f, .05f * R), .030f * R, .089f * R)});
            }
        }
        if (axis.size() < 9)
            return 0;
        for (int i = 0; i < 3; ++i)
            fair(axis, .55f);
        auto stem = e.anchor(axis.front().p, FeatureKind::ahoge);
        stem.feature_fit = true;
        U32 count = 0;
        for (auto view : {Vec3f{1, 0, 0}, Vec3f{0, 1, 0}, Vec3f{0, 0, 1}}) {
            stem.path = axis;
            Vec3f previous{};
            for (size_t j = 0; j < axis.size(); ++j) {
                auto &k = stem.path[j];
                const float t = float(j) / (axis.size() - 1);
                auto tangent = unit(axis[std::min(axis.size() - 1, j + 1)].p - axis[j ? j - 1 : 0].p);
                k.n = j ? transport_section(stem.path[j - 1].n, previous, tangent) : perpendicular(tangent, view);
                previous = tangent;
                k.p = k.p + k.n * (.34f * k.width);
                k.width *= (1.f - .86f * smooth((t - .74f) / .26f));
            }
            if (emit.emit(stem, AH_CARD_LAYER_BODY))
                ++count;
        }
        return count;
    }

    // Distribute remaining source residuals to their nearest rendered
    // section. Move a smooth strip of sections as one unit, with a bounded
    // transverse expansion. The collision and aperture certificates apply
    // to the displaced grid before it replaces the original.
    void register_sections(BundleSupport &support) {
        auto &c = emit.clearance;
        struct Residual {
            Vec3f d{};
            float w{};
        };
        const bool long_tails = crest.fall > 4.8f;
        const int passes = long_tails || flow.has_updo_bun ? 16 : (crest.bounds.empty() ? 9 : 4);
        for (int pass = 0; pass < passes; ++pass) {
            std::vector<Residual> shifts(emit.vertices.size());
            for (const auto &q : support.cloud) {
                float best = .26f * R;
                U32 pick = ~0u;
                Vec3f delta{};
                const Vec3f reach{best, best, best};
                ++c.serial;
                c.bins({q.p - reach, q.p + reach, q.p}, [&](auto key) {
                    auto it = c.grid.find(key);
                    if (it == c.grid.end())
                        return;
                    for (auto face : it->second) {
                        auto &f = c.faces[face];
                        if (f.stamp == c.serial)
                            continue;
                        f.stamp = c.serial;
                        if (q.p.x < f.lo.x - best || q.p.x > f.hi.x + best || q.p.y < f.lo.y - best ||
                            q.p.y > f.hi.y + best || q.p.z < f.lo.z - best || q.p.z > f.hi.z + best)
                            continue;
                        const auto n = unit(cross(f.b - f.a, f.c - f.a));
                        auto point = q.p - n * dot(q.p - f.a, n);
                        for (auto edge : {std::pair{f.a, f.b}, std::pair{f.b, f.c}, std::pair{f.c, f.a}}) {
                            auto d = edge.second - edge.first;
                            if (dot(cross(d, point - edge.first), n) < 0.f)
                                point =
                                    edge.first +
                                    d * std::clamp(dot(d, q.p - edge.first) / std::max(dot(d, d), 1e-18f), 0.f, 1.f);
                        }
                        float distance = length(q.p - point);
                        if (distance >= best)
                            continue;
                        best = distance;
                        delta = q.p - point;
                        float local = INFINITY;
                        for (int k = 0; k < 3; ++k) {
                            const auto id = emit.out.indices[3 * face + k];
                            const float d = length(emit.vertices[id].position - point);
                            if (d < local) {
                                local = d;
                                pick = id;
                            }
                        }
                    }
                });
                if (pick == ~0u || best < .015f * R)
                    continue;
                const float bandwidth = long_tails && !flow.tail_ties.empty() ? .050f : .075f;
                const float w = smooth(best / (bandwidth * R)) * smooth((.26f * R - best) / (.10f * R));
                auto &r = shifts[pick];
                r.d = r.d + delta * w;
                r.w += w;
            }
            for (U32 id = 0; id < emit.courses.size(); ++id) {
                const auto &p = emit.courses[id];
                if (p.course == PlannedRibbon::Course::blade || p.paired || (!long_tails && p.strand.collar) ||
                    p.recessed || sculpted(p.strand.feature) || p.strand.feature == FeatureKind::ahoge ||
                    p.role == AH_CARD_LAYER_BASE)
                    continue;
                const auto first = emit.out.cards[id].first_vertex;
                auto fit = p;
                bool moved = false;
                for (int j = p.strand.collar ? 5 : 1; j < int(p.rows.size()); ++j) {
                    const auto mid = p.rows[j].position[1];
                    const float free = flow.has_updo_bun ? smooth((head.z + 1.32f * R - mid.z) / (.51f * R))
                                                         : smooth((head.z + .61f * R - mid.z) / (.37f * R));
                    if (mid.x > head.x + .30f * R && mid.z > head.z - .50f * R &&
                        p.course == PlannedRibbon::Course::bank && !flow.has_updo_bun)
                        continue;
                    if (free == 0.f)
                        continue;
                    for (int k = 0; k < 3; ++k) {
                        float total = .45f;
                        Vec3f shift{};
                        for (int l = std::max(1, j - 2); l <= std::min(int(p.rows.size()) - 1, j + 2); ++l)
                            for (int rail = 0; rail < 3; ++rail) {
                                const auto &res = shifts[first + 3 * l + rail];
                                const float weight = (3 - std::abs(l - j)) * (k == rail    ? 1.f
                                                                              : long_tails ? .16f
                                                                                           : .38f);
                                total += weight * res.w;
                                shift = shift + res.d * weight;
                            }
                        shift = shift * std::min(.56f / total, .044f * R / std::max(length(shift), 1.e-9f)) * free;
                        fit.rows[j].position[k] = fit.rows[j].position[k] + shift;
                        moved |= length(shift) > .002f * R;
                    }
                }
                if (moved && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, p.strand.collar, id)) {
                    const auto hits = c.added();
                    if (!accept_join(id, fit, hits + (long_tails || flow.has_updo_bun ? 1 : 0)) &&
                        (long_tails || flow.has_updo_bun)) {
                        for (U32 j = 1; j < fit.rows.size(); ++j)
                            for (int k = 0; k < 3; ++k)
                                fit.rows[j].position[k] = blend(p.rows[j].position[k], fit.rows[j].position[k], .47f);
                        accept_join(id, fit, hits + 2);
                    }
                }
            }
        }
    }
    // Register the topmost rendered sheet to the source height field.
    // A shared displacement across neighbouring layers preserves spacing.
    void register_roof() {
        constexpr int n = CrestSurface::n;
        std::vector<float> roof(n * n, 0.f);
        for (const auto &f : emit.clearance.faces) {
            if (f.hi.z < head.z + .68f * R)
                continue;
            const auto a = (f.a - head) * (1.f / R), b = (f.b - f.a) * (1.f / R), d = (f.c - f.a) * (1.f / R);
            const auto det = b.x * d.y - b.y * d.x;
            if (std::abs(det) < 1.e-8f)
                continue;
            const auto lo = (f.lo - head) * (60.f / R), hi = (f.hi - head) * (60.f / R);
            for (int i = std::max(13, 80 + int(std::floor(lo.x))); i <= std::min(147, 80 + int(std::ceil(hi.x))); ++i)
                for (int j = std::max(24, 80 + int(std::floor(lo.y))); j <= std::min(136, 80 + int(std::ceil(hi.y)));
                     ++j) {
                    const float x = (i - 80) / 60.f - a.x, y = (j - 80) / 60.f - a.y;
                    const float u = (x * d.y - y * d.x) / det, v = (b.x * y - b.y * x) / det;
                    if (u >= 0.f && v >= 0.f && u + v <= 1.f)
                        roof[i * n + j] = std::max(roof[i * n + j], a.z + b.z * u + d.z * v);
                }
        }
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            auto fit = p;
            bool moved = false;
            for (auto &row : fit.rows)
                for (int k = 0; k < 3; ++k) {
                    auto &point = row.position[k];
                    const auto q = (point - head) * (1.f / R);
                    if (q.z < .70f || std::abs(q.y) > .91f || std::abs(q.x) > 1.09f)
                        continue;
                    const float x = 80.f + q.x * 60.f, y = 80.f + q.y * 60.f;
                    float weight = 0.f, delta = 0.f;
                    for (int i = int(x) - 4; i <= int(x) + 4; ++i)
                        for (int j = int(y) - 4; j <= int(y) + 4; ++j) {
                            const float h = roof[i * n + j], ref = std::max(crest.skin[i * n + j], crest.z[i * n + j]);
                            if (h < .70f || ref < .70f || std::abs(q.z - h) > .33f)
                                continue;
                            const float w = std::max(0.f, 18.f - (i - x) * (i - x) - (j - y) * (j - y));
                            const float trough = smooth(1.f - std::abs(crest.valley[i] - (j - 80) / 60.f) / .14f);
                            delta += w * std::clamp(ref - h + .015f - std::min(.052f, crest.relief[i] * .55f) * trough,
                                                    -.12f, .24f);
                            weight += w;
                        }
                    if (weight < 1.f)
                        continue;
                    const int ix = std::clamp(int(std::round(x)), 14, n - 15);
                    const float trough = smooth(1.f - std::abs(q.y - crest.valley[ix]) / .14f);
                    const float cleft = smooth(1.f - std::abs(q.y - crest.cleft_y) / .13f);
                    const float valley = std::min(.083f, .76f * crest.relief[ix]) * trough;
                    const float groove = .046f * cleft * smooth((q.z - crest.cleft_lip + .09f) / .1f);
                    const float cap = crest.profile[ix];
                    const float shoulder = smooth((q.x - .31f) / .34f) * smooth((1.08f - q.x) / .18f) *
                                           smooth((.78f - std::abs(q.y)) / .19f) * (1.f - crest.shallow());
                    const float lift = shoulder * std::clamp(cap - q.z, 0.f, .18f) * smooth((q.z - .9f) / .23f);
                    const float register_z = delta / weight * .72f + .65f * lift - valley - groove;
                    point.z += R * smooth((q.z - .70f) / .27f) * register_z;
                    moved = true;
                }
            if (moved && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id)) {
                const auto hits = c.added();
                if (!accept_join(id, fit, hits + 4)) {
                    for (U32 j = 0; j < fit.rows.size(); ++j)
                        for (int k = 0; k < 3; ++k)
                            fit.rows[j].position[k] = blend(p.rows[j].position[k], fit.rows[j].position[k], .46f);
                    accept_join(id, fit, hits + 1);
                }
            }
        }
    }
    // Compress the stack as a whole. Moving one elevated strand at a
    // time against stationary neighbours would drive it through the next
    // layer. Use the same monotone, height-dependent displacement for
    // every intercepted sheet, then separate residual contacts.
    void settle_tops() {
        if (!crest.bounds.empty() || flow.has_updo_bun)
            return;
        float overhang = 0.f;
        for (const auto &p : emit.courses) {
            if (p.course != PlannedRibbon::Course::bank || p.role != AH_CARD_LAYER_BREAKUP)
                continue;
            for (const auto &row : p.rows) {
                const auto point = row.position[1];
                if (point.z < head.z + crest.shell * R)
                    continue;
                const auto h = crest.surface(point);
                if (h > .9f && h > crest.shell - .18f)
                    overhang = std::max(overhang, (point.z - head.z) / R - h);
            }
        }
        if (overhang < .105f)
            return;
        std::vector<std::pair<U32, PlannedRibbon>> proposals;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            auto fit = emit.courses[id];
            if (sculpted(fit.strand.feature) || fit.strand.feature == FeatureKind::ahoge || fit.strand.collar)
                continue;
            bool changed = false;
            for (auto &row : fit.rows)
                for (int k = 0; k < 3; ++k) {
                    auto &v = row.position[k];
                    const auto q = (v - head) * (1.f / R);
                    if (q.z < crest.shell - .14f || std::abs(q.y) > .93f)
                        continue;
                    const auto ref = crest.surface(v);
                    if (ref < crest.shell - .23f || ref < .84f)
                        continue;
                    const float w = smooth((ref - crest.shell + .23f) / .15f) * smooth((.93f - std::abs(q.y)) / .18f);
                    const float dz = .45f * std::clamp(q.z - ref - .035f, 0.f, .16f) * w;
                    v.z -= R * dz;
                    changed |= dz > .0002f;
                }
            if (changed) {
                proposals.emplace_back(id, std::move(fit));
            }
        }
        warp_bank(proposals);
    }
    void warp_bank(std::vector<std::pair<U32, PlannedRibbon>> &proposals, bool preserve_spacing = false) {
        auto &c = emit.clearance;
        std::vector<U32> moved;
        std::vector<std::pair<U32, PlannedRibbon>> saved;
        // A deformation is accepted against the other displaced sheets.
        // Contacts with the old locations are transient and cannot be
        // used as a local veto. Count each incident face only once.
        const auto contacts = [&]() {
            std::set<U32> incident;
            for (const auto &[id, unused] : proposals) {
                const auto &p = emit.courses[id];
                if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                    continue;
                for (const auto &[a, b] : c.witnesses) {
                    incident.insert(emit.out.cards[id].first_index / 3 + a);
                    incident.insert(b);
                }
            }
            return incident.size();
        };
        const auto old = contacts();
        size_t affected = 0;
        for (auto &[id, fit] : proposals) {
            saved.emplace_back(id, emit.courses[id]);
            for (int attempt = 0; attempt < (preserve_spacing ? 3 : 1); ++attempt) {
                if (accept_join(id, fit, std::nullopt)) {
                    moved.push_back(id);
                    affected += emit.courses[id].cost();
                    break;
                }
                const auto &p = emit.courses[id];
                for (U32 j = 0; j < p.rows.size(); ++j)
                    for (int k = 0; k < 3; ++k)
                        fit.rows[j].position[k] = blend(p.rows[j].position[k], fit.rows[j].position[k], .68f);
            }
        }
        separate_courses(moved);
        if (preserve_spacing) {
            // In dense layers the same deformation may have been clipped
            // by the scalp or a fold on just one of two neighbours. Relax
            // the local mismatch against the already moved sheets.
            for (auto &[id, original] : saved) {
                const auto &p = emit.courses[id];
                if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                    continue;
                auto hits = c.added();
                if (hits < 5)
                    continue;
                auto fit = p;
                for (U32 j = 0; j < p.rows.size(); ++j)
                    for (int k = 0; k < 3; ++k)
                        fit.rows[j].position[k] = blend(p.rows[j].position[k], original.rows[j].position[k], .47f);
                if (!c.admit(fit.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                    continue;
                if (c.added() + 4 < hits)
                    accept_join(id, fit, hits - 4);
            }
            separate_courses(moved);
        }
        if (contacts() > old + c.crossing_limit * affected)
            for (auto &[id, p] : saved)
                accept_join(id, p, std::nullopt);
    }
    void separate_courses(const std::vector<U32> &group) {
        auto &c = emit.clearance;
        for (int pass = 0; pass < 3; ++pass)
            for (auto id : group) {
                const auto &p = emit.courses[id];
                if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, p.strand.collar, id))
                    continue;
                auto fit = p;
                const auto hits = c.added();
                if (hits && separate_local(fit, layer_rank(p.role) < 2 && g.banks.inferred, id))
                    accept_join(id, fit, hits - 1);
            }
    }
    // A wing on a return bend can be in free space even when both
    // neighbouring sections are well supported. Pull the section back
    // towards the scanned surface with an arc-local displacement.
    void support_returns() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (sculpted(p.strand.feature) || p.strand.feature == FeatureKind::ahoge || p.paired || p.recessed)
                continue;
            const int n = int(p.rows.size());
            for (int j = p.strand.collar ? 6 : 1; j < n; ++j) {
                const auto &row = p.rows[j].position;
                const auto q = (row[1] - head) * (1.f / R);
                if ((std::abs(q.y) < 1.04f && q.z < crest.shell) || length(row[2] - row[0]) < .10f * R)
                    continue;
                const auto h = nearest_exterior(src, row[1], .48f * R, {});
                if (!h || h->distance < .11f * R)
                    continue;
                const auto d = unit(row[1] - p.rows[j - 1].position[1]);
                if (std::abs(d.z) > .84f && !p.strand.collar)
                    continue;
                bool clear = true;
                for (const auto &v : emit.occupancy.views) {
                    auto hit =
                        ray_cast(src.mesh, src.exterior_bvh, row[1] + v.look * (5.f * R), v.look * -1.f, 10.f * R);
                    if (!hit) {
                        clear = false;
                        break;
                    }
                }
                if (clear && q.z < crest.shell && !p.strand.collar && p.strand.feature != FeatureKind::decorative_curl)
                    continue;
                if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                    continue;
                const auto hits = c.added();
                for (float amount : {.78f, .49f, .27f}) {
                    auto fit = p;
                    for (int i = std::max(1, j - 2); i <= std::min(n - 1, j + 2); ++i) {
                        const float f = smooth(1.f - std::abs(i - j) / 3.f);
                        const auto delta = (h->position - row[1]) * (amount * f);
                        auto &a = fit.rows[i].position;
                        for (int k : {0, 2})
                            a[k] = blend(a[k], a[1], .19f * f);
                        for (int k = 0; k < 3; ++k)
                            a[k] = a[k] + delta;
                    }
                    if (accept_join(id, fit, hits + (p.strand.collar ? 5 : 2)))
                        break;
                }
            }
        }
    }
    // A vertical height map misses the rolled rear shoulder seen from above.
    void fit_shoulders(bool upper_only = false) {
        if (crest.shallow() > .5f)
            return;
        // Compare the two outer envelopes on a hemisphere. The correction
        // varies continuously through the thickness of a curled bank.
        constexpr int nx = 128, ny = 96;
        const auto polar = [](Vec3f q) {
            return std::pair{64.f + std::atan2(q.y, -q.x) / .032f,
                             32.f + std::atan2(q.z, std::hypot(q.x, q.y)) / .032f};
        };
        struct Sample {
            float target{}, actual{};
        };
        std::vector<Sample> grid(nx * ny);
        const auto record = [&](Vec3f v, float Sample::*field) {
            const auto q = (v - head) * (1.f / R);
            if (q.x > 0.f || q.z < -.55f || length(q) < .78f)
                return;
            const auto [x, y] = polar(q);
            if (y < 2.f || y > ny - 3.f)
                return;
            // Widen the angular footprint by one bin to bridge mesh
            // discretisation without blurring adjoining rolls.
            for (int i = int(std::round(x)) - 1; i <= int(std::round(x)) + 1; ++i)
                for (int j = int(std::round(y)) - 1; j <= int(std::round(y)) + 1; ++j) {
                    auto &r = grid[i * ny + j].*field;
                    r = std::max(r, length(q));
                }
        };
        for (auto v : src.mesh.vertices)
            record(v, &Sample::target);
        for (auto &v : emit.vertices)
            record(v.position, &Sample::actual);
        std::vector<std::pair<U32, PlannedRibbon>> proposals;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.collar || p.strand.feature == FeatureKind::ahoge)
                continue;
            auto fit = p;
            bool changed = false;
            for (auto &row : fit.rows)
                for (int k = 0; k < 3; ++k) {
                    auto &v = row.position[k];
                    const auto q = (v - head) * (1.f / R);
                    if (q.x > -.3f || q.z < -.1f || (upper_only && q.z < .52f))
                        continue;
                    const auto [x, y] = polar(q);
                    float sum = 0.f, weight = 0.f;
                    for (int i = int(x) - 2; i <= int(x) + 3; ++i)
                        for (int j = int(y) - 2; j <= int(y) + 3; ++j) {
                            const auto &r = grid[i * ny + j];
                            if (r.target < .7f)
                                continue;
                            const auto a = std::max(0.f, 8.f - (x - i) * (x - i) - (y - j) * (y - j));
                            sum += a * std::clamp(r.target - r.actual, -.12f, .18f);
                            weight += a;
                        }
                    if (weight < 1.f)
                        continue;
                    const float w =
                        smooth((-.28f - q.x) / .28f) * smooth((q.z + .1f) / .35f) * smooth((1.235f - q.z) / .31f);
                    float ds = w * std::clamp(sum / weight + .024f, -.10f, .14f);
                    if (std::abs(ds) < .001f)
                        continue;
                    v = outside(src, v + unit(q) * (ds * R), emit.margin + .009f * R);
                    changed = true;
                }
            if (changed)
                proposals.emplace_back(id, std::move(fit));
        }
        warp_bank(proposals, true);
    }
    // Backtrack along the proposed displacement. Every step is checked
    // against the current mesh, including exposure, bank and attachment.
    void settle_change(U32 id, PlannedRibbon &fit, U32 allowance, int count, float decay) {
        const auto &p = emit.courses[id];
        for (int trial = 0; trial < count; ++trial) {
            if (accept_join(id, fit, allowance))
                return;
            for (U32 j = 0; j < p.rows.size(); ++j)
                for (int k = 0; k < 3; ++k)
                    fit.rows[j].position[k] = blend(p.rows[j].position[k], fit.rows[j].position[k], decay);
        }
    }
    // Beneath the elevated lip the returning sides converge again.
    // Pull the inside rails around the actual opening, never through it.
    void wrap_hairline() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            const auto launch = (p.rows.front().position[1] - head) * (1.f / R);
            if (p.role != AH_CARD_LAYER_LINING || p.rows.size() < 10 || launch.x < .56f || std::abs(launch.y) > .28f ||
                launch.z < .76f || p.rows.back().position[1].x > head.x)
                continue;
            if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const auto hits = c.added();
            const auto radii = src.cranial.head_radii;
            const float side = std::copysign(1.f, launch.y);
            // Wind the scalp rails forward under the lip. At a split,
            // try successively narrower fans on the same side of the part.
            bool placed = false;
            for (float turn : {.145f, .108f}) {
                for (float inset : {-.046f, -.012f, .01f, .027f, .04f, .08f}) {
                    auto fit = p;
                    for (int j = 0; j < 5; ++j) {
                        auto &v = fit.rows[j].position;
                        const float w = smooth(1.f - j / 5.f);
                        for (int k = 0; k < 3; ++k) {
                            const auto q = (v[k] - head) * (1.f / R);
                            const float a = turn * w;
                            const float u = side > 0.f ? k * .5f : 1.f - k * .5f;
                            const float y = std::lerp(q.y, side * std::lerp(inset, .32f, u), w);
                            const auto n = unit(
                                Vec3f{q.x * std::cos(a) + q.z * std::sin(a), y, q.z * std::cos(a) - q.x * std::sin(a)});
                            const auto target = head + Vec3f{n.x * radii.x, n.y * radii.y, n.z * radii.z} +
                                                n * (R * (k == 1 ? .048f : .036f));
                            v[k] = outside(src, blend(v[k], target, std::sqrt(w)), emit.margin + .014f * R);
                        }
                    }
                    U32 span{};
                    for (int pass = 0; pass < 12 && certify(fit, span, true) == Fit::scalp; ++pass)
                        for (auto j : {span, span + 1})
                            for (int k = 0; k < 3; ++k)
                                fit.rows[j].position[k] = fit.rows[j].position[k] + fit.normals[j][k] * (R * .009f);
                    if (accept_join(id, fit, hits + 10)) {
                        placed = true;
                        break;
                    }
                }
                if (placed)
                    break;
            }
        }
    }
    // Fan the descending fringe beneath a raised roll. A single unsupported
    // end must not veto the whole fan. Walk back up the lock, validating each
    // swept span independently against the source opening and the part.
    void drape_brow() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.role != AH_CARD_LAYER_BODY || p.strand.feature != FeatureKind::bang)
                continue;
            const auto tip = (p.rows.back().position[1] - head) * (1.f / R);
            if (tip.x < .75f || std::abs(tip.y) > .48f || tip.z < .35f || tip.z > .78f)
                continue;
            if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const auto hits = c.added();
            auto fit = p;
            const float side = std::copysign(1.f, tip.y);
            for (int j = int(p.rows.size()) - 1; j > 0; --j) {
                auto &v = fit.rows[j].position;
                auto q = (v[1] - head) * (1.f / R);
                if (q.z > .99f || q.x < .63f || std::abs(q.y) > .41f)
                    continue;
                const float w = smooth((.99f - q.z) / .20f) * smooth((.41f - std::abs(q.y)) / .14f);
                const int k = side * (v[0].y - v[2].y) < 0.f ? 0 : 2;
                const auto old = fit.rows[j];
                const float width = length(v[2] - v[0]);
                for (float gain : {1.f, .75f, .50f, .25f, 0.f}) {
                    fit.rows[j] = old;
                    const float reach = std::min(.158f * R, .92f * width) * w * gain;
                    v[k].y -= side * reach;
                    v[1].y -= side * reach * .51f;
                    v[1].x += .012f * gain * w * R;
                    v[2 - k].y += side * reach * .21f;
                    U32 bad{};
                    if (certify(fit, bad) != Fit::clear)
                        continue;
                    if (!emit.occupancy.clear(fit.rows[j - 1], fit.rows[j], 3, false))
                        continue;
                    if (j + 1 < int(p.rows.size()) && !emit.occupancy.clear(fit.rows[j], fit.rows[j + 1], 3, false))
                        continue;
                    break;
                }
            }
            settle_change(id, fit, hits + 12, 4, .71f);
        }
    }
    void fit_brow() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.role != AH_CARD_LAYER_BODY || p.strand.feature == FeatureKind::ahoge || p.recessed)
                continue;
            auto fit = p;
            bool changed = false;
            for (U32 j = 1; j < p.rows.size(); ++j) {
                auto &v = fit.rows[j].position;
                const auto q = (v[1] - head) * (1.f / R);
                if (q.x < .73f || q.z < .41f || q.z > .99f || std::abs(q.y) > .52f)
                    continue;
                const float w = smooth((q.x - .73f) / .14f) * smooth((.99f - q.z) / .16f) *
                                smooth((q.z - .41f) / .21f) * smooth((.52f - std::abs(q.y)) / .24f);
                if (w < .005f)
                    continue;
                const float side = std::copysign(1.f, q.y);
                const int k = (v[0].y - v[2].y) * side < 0.f ? 0 : 2;
                const float reach = std::clamp(.86f * side * (v[k].y - head.y) + .043f * R, 0.f, .18f * R);
                const auto delta = Vec3f{.012f * R, -side * reach, -.044f * R} * w;
                v[k] = outside(src, v[k] + delta, emit.margin + .01f * R);
                v[1] = outside(src, v[1] + delta * .50f, emit.margin + .01f * R);
                changed = true;
            }
            if (!changed || !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            auto hits = c.added();
            settle_change(id, fit, hits + 5, 3, .72f);
        }
    }
    // On a returning fringe only the very end of the physical lock
    // tapers. Match the atlas transition to this measured loss of width
    // so that a long buried approach does not bleach out the whole lip.
    void register_tapers() {
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            auto &p = emit.courses[id];
            if (p.role != AH_CARD_LAYER_BODY || p.strand.feature != FeatureKind::bang || p.buried)
                continue;
            const auto tip = (p.rows.back().position[1] - head) * (1.f / R);
            if (tip.x < .75f || std::abs(tip.y) > .54f || tip.z < .35f || tip.z > .82f)
                continue;
            const auto width = [&](U32 j) {
                const auto &v = p.rows[j].position;
                return length(v[2] - v[0]);
            };
            const U32 last = U32(p.rows.size()) - 1;
            float full = 0.f;
            for (U32 j = last / 2; j < last; ++j)
                full = std::max(full, width(j));
            U32 taper = last - 1;
            while (taper > last / 2 && width(taper) < full * .74f)
                --taper;
            const float start = p.arc.front(), end = p.arc.back(), at = p.arc[taper];
            if (at <= .64f || at >= end || at <= start)
                continue;
            for (auto &u : p.arc)
                u = u < at ? std::lerp(start, .64f, (u - start) / (at - start))
                           : std::lerp(.64f, end, (u - at) / (end - at));
            map_ribbon_strip_arc(g.ctx.tiles[p.tile], p.arc, 3, emit.out.cards[id], emit.out);
        }
    }
    void settle_lips() {
        if (crest.shallow() > .5f)
            return;
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.strand.feature != FeatureKind::bang || p.role != AH_CARD_LAYER_BODY)
                continue;
            if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            auto hits = c.added();
            auto fit = p;
            bool changed = false;
            for (auto &row : fit.rows)
                for (int k = 0; k < 3; ++k) {
                    auto &point = row.position[k];
                    auto q = (point - head) * (1.f / R);
                    if (q.x < .60f || q.x > 1.12f || q.z < 1.02f || std::abs(q.y) > .67f)
                        continue;
                    int i = std::clamp(int(80 + q.x * 60 + .5f), 13, 147);
                    const float observed = crest.profile[i];
                    if (observed < .70f)
                        continue;
                    const float drop = std::clamp(q.z - observed - .010f, 0.f, .22f);
                    if (drop < .002f)
                        continue;
                    if (k != 1) {
                        const float focus = smooth(drop / .09f);
                        point = blend(point, row.position[1], .54f * focus);
                    }
                    point.z -= R * drop * .47f;
                    changed = true;
                }
            if (!changed)
                continue;
            settle_change(id, fit, hits + 6, 4, .74f);
        }
    }
    void refine_part() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.strand.feature == FeatureKind::ahoge || p.strand.collar)
                continue;
            auto fit = p;
            bool changed = false;
            for (auto &row : fit.rows)
                for (int k = 0; k < 3; ++k) {
                    auto &v = row.position[k];
                    const auto q = (v - head) * (1.f / R);
                    if (q.z < .93f || q.x < -.38f || q.x > 1.f || std::abs(q.y) > .58f)
                        continue;
                    const int i = std::clamp(80 + int(std::round(60 * q.x)), 14, 146);
                    // A longitudinal section can contain two distinct grooves.
                    // Register to the nearest one, without switching banks when
                    // the stronger of the two changes from row to row.
                    float relief = 0.f, dy = .5f, score = 0.f;
                    for (int bin = 68; bin <= 92; ++bin) {
                        const auto z = crest.z.begin() + i * CrestSurface::n + bin;
                        const float d = std::abs(q.y - (bin - 80) / 60.f);
                        const float rise =
                            std::min(*std::max_element(z - 21, z - 4), *std::max_element(z + 5, z + 22)) - *z;
                        if (*z < .73f || rise < .035f || rise - .68f * d <= score)
                            continue;
                        score = rise - .68f * d;
                        relief = rise;
                        dy = d;
                    }
                    const float trough = smooth(1.f - dy / .123f);
                    const auto high = crest.surface(v);
                    if (high < .76f)
                        continue;
                    const float crestward = smooth((std::abs(q.y) - .28f) / .13f);
                    const auto &front = crest.bounds[CrestSurface::frontal_section];
                    const auto h = front.high.begin() + 80 + int(std::round(50 * q.y));
                    const float deficit = *std::max_element(h - 2, h + 3) - dot(q, front.up);
                    const float raised =
                        crestward * std::clamp(deficit + .01f, 0.f, .050f) * smooth((.14f - deficit) / .08f);
                    const float sink = std::min(.161f, 1.19f * relief) * trough;
                    const float dz = (raised - sink) * smooth((q.z - .93f) / .24f);
                    if (std::abs(dz) < .001f)
                        continue;
                    v.z += R * dz;
                    changed = true;
                }
            if (!changed || !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const auto hits = c.added();
            for (int it = 0; it < 4; ++it) {
                const auto allowance = hits + (p.role == AH_CARD_LAYER_BREAKUP ? 19 : 4);
                if (accept_join(id, fit, allowance))
                    break;
                auto spaced = fit;
                if (separate_local(spaced, layer_rank(p.role) < 2, id) && accept_join(id, spaced, hits + 4))
                    break;
                for (U32 j = 0; j < p.rows.size(); ++j)
                    for (int k = 0; k < 3; ++k)
                        fit.rows[j].position[k] = blend(p.rows[j].position[k], fit.rows[j].position[k], .67f);
            }
        }
    }
    void restore_ridges() {
        const float highest = *std::max_element(crest.profile.begin(), crest.profile.end());
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (layer_rank(p.role) < 2 || p.strand.feature == FeatureKind::ahoge)
                continue;
            auto fit = p;
            bool changed = false;
            for (auto &row : fit.rows)
                for (int k = 0; k < 3; ++k) {
                    auto &v = row.position[k];
                    const auto q = (v - head) * (1.f / R);
                    if (std::abs(q.x) > .6f || std::abs(q.y) > .56f || q.z < highest - .24f)
                        continue;
                    const int i = 80 + int(std::round(q.x * 60.f));
                    const int j = 80 + int(std::round(q.y * 60.f));
                    float lip = 0.f;
                    for (int x = -3; x <= 3; ++x)
                        for (int y = -3; y <= 3; ++y)
                            lip = std::max(lip, crest.z[(i + x) * CrestSurface::n + j + y] -
                                                    .006f * std::hypot(float(x), float(y)));
                    const float w = smooth((lip - highest + .105f) / .072f) * smooth((q.z - highest + .22f) / .080f) *
                                    smooth((.172f - std::abs(q.y)) / .109f);
                    const auto v0 = crest.bounds[CrestSurface::frontal_section].up;
                    const auto cleft = smooth(1.f - std::abs(q.y - crest.cleft_y) / .174f);
                    const float compression = smooth((dot(q, v0) - crest.cleft_lip + .095f) / .095f);
                    const float flank = smooth((std::abs(q.y) - .245f) / .115f) * smooth((.47f - std::abs(q.y)) / .12f);
                    const float roll = flank * std::clamp(lip + .067f - q.z, 0.f, .063f);
                    // Thin rear-facing ridges can bridge a trough where the
                    // outer tip of the row sits above the measured skin.
                    const float recess = smooth((-q.x - .08f) / .11f) * smooth((q.x + .38f) / .13f) *
                                         smooth((.21f - std::abs(q.y)) / .13f);
                    const float back = recess * std::clamp(q.z - crest.profile[i] - .012f, 0.f, .055f);
                    const float rise =
                        w * std::clamp(lip - q.z + .016f, 0.f, .103f) + roll - back - .084f * cleft * compression;
                    if (std::abs(rise) < .003f)
                        continue;
                    v.z += R * rise;
                    changed = true;
                }
            if (!changed || !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            auto hits = c.added();
            settle_change(id, fit, hits + 7, 3, .64f);
        }
    }
    void settle_valleys() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.strand.feature == FeatureKind::ahoge || p.strand.collar)
                continue;
            auto fit = p;
            bool changed = false;
            for (auto &row : fit.rows)
                for (int k = 0; k < 3; ++k) {
                    auto &v = row.position[k];
                    const auto q = (v - head) * (1.f / R);
                    if (q.x < .26f || q.x > .77f || q.z < .93f || std::abs(q.y) > .56f)
                        continue;
                    const int i = 80 + int(std::round(q.x * 60.f));
                    const float h = crest.surface(v);
                    if (h < .74f)
                        continue;
                    const float valley = smooth(1.f - std::abs(q.y - crest.valley[i]) / .18f);
                    const float w = smooth((q.x - .26f) / .17f) * smooth((.77f - q.x) / .14f);
                    const float rim = smooth((std::abs(q.y) - .23f) / .12f);
                    const float lift = rim * std::clamp(h + .042f - q.z, 0.f, .082f);
                    const float drop = w * (valley * std::clamp(q.z - h + .79f * crest.relief[i], 0.f, .128f) - lift);
                    if (std::abs(drop) < .002f)
                        continue;
                    v.z -= R * drop;
                    changed = true;
                }
            if (!changed || !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const auto hits = c.added();
            settle_change(id, fit, hits + 8, 3, .63f);
        }
    }
    // Thin curls can span two angular bins. Measure the rear envelope
    // in a transverse grid as well, at approximately a lock's footprint.
    void fit_rear_curls() {
        constexpr int n = 65;
        std::array<float, n * n> rear{};
        for (auto point : src.mesh.vertices) {
            const auto q = (point - head) * (1.f / R);
            if (q.x > -.95f || std::abs(q.y) > 1.f || q.z < -.35f || q.z > 1.4f)
                continue;
            const int i = 32 + int(std::round(q.y * 30)), j = 15 + int(std::round(q.z * 30));
            rear[i * n + j] = std::min(rear[i * n + j], q.x);
        }
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (layer_rank(p.role) < 2 || p.strand.feature == FeatureKind::ahoge)
                continue;
            auto fit = p;
            bool changed = false;
            for (auto &row : fit.rows)
                for (int k = 0; k < 3; ++k) {
                    auto &v = row.position[k];
                    const auto q = (v - head) * (1.f / R);
                    if (q.x > -1.10f || q.z < -.10f || q.z > 1.19f || std::abs(q.y) > .70f)
                        continue;
                    const float w = smooth((-q.x - 1.10f) / .27f) * smooth((.7f - std::abs(q.y)) / .29f) *
                                    smooth((q.z + .1f) / .33f) * smooth((1.19f - q.z) / .26f);
                    const int i = 32 + int(std::round(q.y * 30)), j = 15 + int(std::round(q.z * 30));
                    float target = q.x;
                    for (int a = i - 3; a <= i + 3; ++a)
                        for (int b = j - 3; b <= j + 3; ++b)
                            target = std::min(target, rear[a * n + b]);
                    const float delta = w * std::min(.12f, .61f * (q.x - target));
                    if (delta < .003f)
                        continue;
                    v.x -= R * delta;
                    changed = true;
                }
            if (changed && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id)) {
                const auto hits = c.added();
                for (int it = 0; it < 4; ++it) {
                    if (accept_join(id, fit, hits + 4))
                        break;
                    for (U32 j = 0; j < p.rows.size(); ++j)
                        for (int k = 0; k < 3; ++k)
                            fit.rows[j].position[k] = blend(p.rows[j].position[k], fit.rows[j].position[k], .65f);
                }
            }
        }
    }
    // A long first span can cut across a turn in the longitudinal
    // groove even when the start is seated correctly. Ease the interior
    // knots into the measured depression without moving the pin.
    void seat_rolls() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.role != AH_CARD_LAYER_BODY || p.strand.feature == FeatureKind::ahoge)
                continue;
            for (U32 j = 1; j + 1 < p.rows.size(); ++j) {
                const auto q = (p.rows[j].position[1] - head) * (1.f / R);
                if (q.x > -.11f || q.x < -.52f || q.z < 1.24f || std::abs(q.y) > .2f)
                    continue;
                if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                    continue;
                auto hits = c.added();
                auto fit = p;
                auto &v = fit.rows[j].position;
                float drop = 0.f;
                for (int k = 0; k < 3; ++k) {
                    const auto h = crest.surface(v[k]);
                    if (h < .7f)
                        continue;
                    const float gap = (v[k].z - head.z) / R - h;
                    drop += std::clamp(gap - .035f, 0.f, .065f) / 3.f;
                }
                if (drop < .004f)
                    continue;
                for (int k = 0; k < 3; ++k)
                    v[k].z -= R * drop * smooth((-.10f - q.x) / .185f);
                for (int it = 0; it < 4; ++it) {
                    if (accept_join(id, fit, hits + 11))
                        break;
                    for (int k = 0; k < 3; ++k)
                        v[k] = blend(v[k], p.rows[j].position[k], .38f);
                }
            }
        }
    }
    void settle_overhangs() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (layer_rank(p.role) < 2 || p.strand.feature == FeatureKind::ahoge)
                continue;
            auto fit = p;
            bool changed = false;
            for (auto &row : fit.rows)
                for (int k = 0; k < 3; ++k) {
                    auto &v = row.position[k];
                    const auto q = (v - head) * (1.f / R);
                    if (q.x > -.07f || q.x < -.98f || q.z < 1.17f)
                        continue;
                    const int i = 80 + int(std::round(q.x * 60.f));
                    const float h = crest.profile[i];
                    if (h < .85f)
                        continue;
                    const float drop = std::min(.138f, q.z - h + .083f) * smooth((-.07f - q.x) / .20f) *
                                       smooth((.52f - std::abs(q.y)) / .25f) * smooth((q.x + .715f) / .222f);
                    if (drop <= 0.f)
                        continue;
                    v.z -= R * drop;
                    changed = true;
                }
            if (!changed || !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            auto hits = c.added();
            settle_change(id, fit, hits + 12, 4, .71f);
        }
    }
    // Collapse only the rail facing a contact. Preserve the centerline
    // and blend over the neighbouring spans to avoid a notch in the lock.
    bool trim_contact(U32 id, PlannedRibbon &fit, U32 hits, float amount) {
        auto &c = emit.clearance;
        std::vector<std::array<float, 3>> trim(fit.rows.size());
        for (const auto &[local, other] : c.witnesses) {
            const U32 wing = local % 4 < 2 ? 0 : 2;
            const int span = int(local / 4);
            for (int j = std::max(0, span - 1); j <= std::min(int(trim.size()) - 1, span + 2); ++j) {
                const float w = (j == span || j == span + 1) ? amount : amount * .4166667f;
                trim[j][wing] = std::max(trim[j][wing], w);
            }
        }
        for (U32 j = 0; j < fit.rows.size(); ++j) {
            auto &v = fit.rows[j].position;
            for (int k : {0, 2})
                v[k] = blend(v[k], v[1], trim[j][k]);
        }
        return accept_join(id, fit, hits - 2);
    }
    void separate_roof(bool preserve_lip = false) {
        std::vector<U32> crest_ids;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            // A raised near-side lip roofs the visible opening. Resolve its
            // lower neighbours without pushing that overhang into the part.
            if (preserve_lip && p.strand.feature == FeatureKind::bang && p.rows[0].position[1].z > head.z + 1.08f * R)
                continue;
            if (!p.strand.collar && !p.paired && !p.recessed && !sculpted(p.strand.feature) &&
                p.strand.feature != FeatureKind::ahoge && p.rows[0].position[1].z >= head.z + .42f * R)
                crest_ids.push_back(id);
        }
        separate_courses(crest_ids);
        auto &c = emit.clearance;
        for (int pass = 0; pass < 5; ++pass)
            for (auto id : crest_ids) {
                const auto &p = emit.courses[id];
                if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                    continue;
                auto fit = p;
                auto hits = c.added();
                if (!hits)
                    continue;
                // Recess an interleaved wing locally when translating an
                // entire cross section would displace the adjoining roll.
                if (pass == 1 && hits > 4 && layer_rank(p.role) < 3) {
                    if (trim_contact(id, fit, hits, .12f))
                        continue;
                    fit = p;
                }
                if (separate_local(fit, layer_rank(p.role) < 2 && g.banks.inferred, id, true))
                    accept_join(id, fit, hits - 1);
            }
    }
    void finish_relief() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (sculpted(p.strand.feature) || p.strand.collar || p.strand.feature == FeatureKind::ahoge || p.paired ||
                p.recessed || layer_rank(p.role) < 2)
                continue;
            auto fit = p;
            bool moved = false;
            for (U32 i = 1; i + 1 < p.rows.size(); ++i) {
                const auto &a = p.rows[i - 1].position, &b = p.rows[i].position, &d = p.rows[i + 1].position;
                const auto mid = (b[1] - head) * (1.f / R);
                if (mid.x > .15f && std::abs(mid.y) < 1.65f && mid.z > -.95f) {
                    float bend = dot(unit(b[1] - a[1]), unit(d[1] - b[1]));
                    const auto across = b[2] - b[0];
                    const float w = length(across);
                    const float ref = .5f * (length(a[2] - a[0]) + length(d[2] - d[0]));
                    if (bend < .91f || std::abs(w - ref) > .26f * w) {
                        for (int k = 0; k < 3; ++k)
                            fit.rows[i].position[k] = blend(b[k], (a[k] + d[k]) * .5f, .53f);
                        moved = true;
                    }
                }
                if (!crest.bounds.empty() && mid.z > .78f && std::abs(mid.y) < .74f) {
                    for (int k = 0; k < 3; ++k) {
                        auto &v = fit.rows[i].position[k];
                        const auto q = (v - head) * (1.f / R);
                        const int ix = std::clamp(80 + int(std::round(q.x * 60.f)), 2, 158);
                        const float y = crest.valley[ix];
                        const float trough = smooth(1.f - std::abs(q.y - y) / .14f);
                        const float h = crest.surface(v);
                        if (h < .74f || std::abs(h - q.z) > .25f)
                            continue;
                        const float depth = std::min(.10f, crest.relief[ix] * .85f);
                        const float change = std::clamp(h - q.z + .024f - depth * trough, -.052f, .041f);
                        v.z += R * change * smooth((q.z - .78f) / .23f);
                        moved = true;
                    }
                }
            }
            if (moved && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id)) {
                const auto hits = c.added();
                if (!accept_join(id, fit, hits + 1)) {
                    auto retry = fit;
                    if (separate_local(retry, false, id))
                        accept_join(id, retry, hits + 1);
                }
            }
        }
    }

    // Warp both banks by the same measured height field, so overlapping
    // layers stay ordered. Preserve the part floor and lift the two lips
    // separately. The rise decays along the outward roll into the S bend.
    void lift_banks() {
        if (crest.bounds.empty())
            return;
        std::vector<std::pair<U32, PlannedRibbon>> lifted;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.strand.feature == FeatureKind::ahoge || p.strand.collar)
                continue;
            auto fit = p;
            bool changed = false;
            for (auto &row : fit.rows)
                for (int k = 0; k < 3; ++k) {
                    auto &v = row.position[k];
                    const auto q = (v - head) * (1.f / R);
                    if (q.z < .75f || std::abs(q.y) > .87f || q.x < -.28f || q.x > 1.23f)
                        continue;
                    const int i = std::clamp(80 + int(std::round(60 * q.x)), 14, 146);
                    const float floor = crest.valley[i];
                    const float dx = std::abs(q.y - floor);
                    const float lip = smooth((dx - .046f) / .13f) * smooth((.66f - dx) / .33f);
                    const float valley = smooth(1.f - dx / .137f);
                    const float w =
                        smooth((q.z - .75f) / .27f) * smooth((q.x + .28f) / .3f) * smooth((1.23f - q.x) / .38f);
                    const float h = crest.surface(v);
                    if (h < .76f)
                        continue;
                    const float rise = std::clamp(h + .046f - q.z, 0.f, .104f);
                    const float drop = std::clamp(q.z - h + .72f * crest.relief[i], 0.f, .11f);
                    const float dz = w * (lip * rise - valley * std::max(drop, .072f));
                    v.z += dz * R;
                    changed |= std::abs(dz) > .002f;
                }
            if (changed)
                lifted.emplace_back(id, std::move(fit));
        }
        for (auto &[id, fit] : lifted) {
            const auto &p = emit.courses[id];
            auto &c = emit.clearance;
            if (c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                settle_change(id, fit, c.added() + 2, 4, .70f);
        }
        std::vector<U32> roof;
        for (U32 i = 0; i < emit.courses.size(); ++i)
            if (emit.courses[i].rows.front().position[1].z > head.z + .50f * R)
                roof.push_back(i);
        separate_courses(roof);
        separate_roof();
    }

    // Follow the upper envelope obliquely as well as vertically. Treat the
    // two lips separately so an overhanging sheet cannot bury the valley.
    void contour_banks(bool finish = false) {
        if (crest.bounds.empty())
            return;
        std::array<CrestSurface::Profile, 2> rims{};
        std::array<float, 2> groove{}, prominence{};
        std::array<std::array<int, 2>, 2> lips{};
        for (int side : {-1, 1}) {
            auto &view = rims[side > 0];
            const float yaw = side * .61f;
            view.right = {-std::sin(yaw), std::cos(yaw), 0};
            view.up = unit(Vec3f{-.176f * view.right.y, .176f * view.right.x, 1.f});
            for (auto v : src.mesh.vertices) {
                const auto q = (v - head) * (1.f / R);
                int key = 80 + int(std::round(50 * dot(q, view.right)));
                if (q.z > .5f && key >= 0 && key <= 160)
                    view.high[key] = std::max(view.high[key], dot(q, view.up));
            }
            // An oblique view changes both the location of the cleft and
            // which crest is nearer. Measure its own saddle between the lips.
            if (finish) {
                auto h = view.high;
                for (int k = 36; k <= 124; ++k)
                    h[k] = (view.high[k - 1] + 2.f * view.high[k] + view.high[k + 1]) * .25f;
                for (int k = 63; k <= 97; ++k) {
                    auto it = h.begin() + k;
                    const float drop =
                        std::min(*std::max_element(it - 23, it - 4), *std::max_element(it + 5, it + 24)) - *it;
                    if (*it > .8f && drop > prominence[side > 0]) {
                        prominence[side > 0] = drop;
                        groove[side > 0] = (k - 80) / 50.f;
                        lips[side > 0] = {int(std::max_element(it - 23, it - 4) - h.begin()),
                                          int(std::max_element(it + 5, it + 24) - h.begin())};
                    }
                }
            }
        }
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            auto fit = p;
            bool changed = false;
            for (auto &row : fit.rows)
                for (int k = 0; k < 3; ++k) {
                    auto &point = row.position[k];
                    const auto q = (point - head) * (1.f / R);
                    if (q.z < .85f)
                        continue;
                    float excess = 0.f;
                    for (const auto &view : rims) {
                        const int j = 80 + int(std::round(50 * dot(q, view.right)));
                        if (j < 25 || j > 135)
                            continue;
                        auto it = view.high.begin() + j;
                        const float height = *std::max_element(it - 1, it + 2);
                        if (height > .84f) {
                            const float over = dot(q, view.up) - height;
                            const float trough =
                                smooth(1.f - std::abs(dot(q, view.right) - crest.cleft_y * view.right.y) / .17f);
                            if (finish) {
                                const int side = view.right.x < 0;
                                const float valley = smooth(1.f - std::abs(dot(q, view.right) - groove[side]) / .14f);
                                const float cut = std::min(.105f, 1.25f * prominence[side]) * valley;
                                excess = std::max(excess, over + cut);
                            } else
                                excess = std::max(excess, over + (.078f - .036f * crest.shallow()) * trough);
                        }
                    }
                    if (excess > .014f) {
                        point.z -= std::min(.16f, excess - .008f) * R;
                        changed = true;
                    }
                }
            auto &c = emit.clearance;
            if (changed && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                settle_change(id, fit, c.added() + 14, 4, .65f);
        }
        if (!finish)
            return;
        // Recover the outer ridge separately. A vertical push around the
        // global part raises the near sheet across the far-side undercut.
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (layer_rank(p.role) < 2)
                continue;
            auto fit = p;
            bool changed = false;
            for (auto &row : fit.rows)
                for (int k = 0; k < 3; ++k) {
                    auto &v = row.position[k];
                    const auto q = (v - head) * (1.f / R);
                    if (q.z < .90f)
                        continue;
                    float dz = 0.f;
                    for (int side = 0; side < 2; ++side) {
                        const auto &view = rims[side];
                        if (prominence[side] < .04f)
                            continue;
                        for (int j : lips[side]) {
                            const float higher = std::max(view.high[lips[side][0]], view.high[lips[side][1]]);
                            const float deficit = higher - view.high[j];
                            if (deficit < .028f)
                                continue;
                            const float u = dot(q, view.right);
                            const float gap = view.high[j] - dot(q, view.up);
                            const float w = smooth(1.f - std::abs(u - (j - 80) * .02f) / .125f) *
                                            smooth((.22f - gap) / .12f) *
                                            smooth((std::abs(u - groove[side]) - .045f) / .09f);
                            dz = std::max(dz, w * std::clamp(gap + .036f, 0.f, .067f));
                        }
                    }
                    if (dz > .002f) {
                        v.z += dz * R;
                        changed = true;
                    }
                }
            auto &c = emit.clearance;
            if (changed && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                settle_change(id, fit, c.added() + 2, 4, .70f);
        }
    }

    void seat_part_backing() {
        // Sink the part-side ends of the transverse backing where
        // they meet the high banks. Keep the outward fringe in front.
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (layer_rank(p.role) >= 2 || p.strand.collar)
                continue;
            const float side = std::copysign(1.f, p.rows.back().position[1].y - head.y);
            auto fit = p;
            bool moved = false;
            for (auto &row : fit.rows)
                for (int k = 0; k < 3; ++k) {
                    auto &v = row.position[k];
                    const auto q = (v - head) * (1.f / R);
                    const float w = smooth((.46f - std::abs(q.y)) / .23f) * smooth((q.x - .18f) / .18f) *
                                    smooth((q.z - .41f) / .24f);
                    if (w < .02f)
                        continue;
                    const float brow = smooth((q.x - .63f) / .15f) * smooth((.96f - q.z) / .24f);
                    const auto d = Vec3f{-.046f, side * (.11f + .042f * brow), .145f * brow - .067f} * (w * R);
                    v = outside(src, v + d, emit.margin + .010f * R);
                    moved = true;
                }
            if (moved && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                settle_change(id, fit, c.added() + 12, 5, .70f);
            if (p.role != AH_CARD_LAYER_LINING)
                continue;
            fit = p;
            for (auto &row : fit.rows)
                for (int k = 0; k < 3; ++k) {
                    auto &v = row.position[k];
                    const auto q = (v - head) * (1.f / R);
                    const float turn = smooth((q.x - .62f) / .18f) * smooth((.93f - q.z) / .22f) *
                                       smooth((q.z - .33f) / .25f) * smooth((.46f - std::abs(q.y)) / .19f);
                    v.y += R * side * .11f * turn;
                    v.z += R * .057f * turn;
                }
            if (c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                settle_change(id, fit, c.added() + 9, 5, .70f);
        }
    }

    // The orbit is centred on the whole hairstyle, often well below the
    // skull. Keep the reciprocal depth and the 3-D witness of each skyline
    // sample. An orthographic envelope loses the near lip of a rolled lock.
    struct SkyView {
        static constexpr int scale = 256, mid = 288;
        Vec3f center, right, up, look;
        float distance;
        std::array<float, 2 * mid + 1> roof{}, cover{}, parallel{};
        std::array<std::array<float, scale + 1>, 2> flank{};

        void shoulders(Vec3f a, Vec3f b) {
            const float l = dot(a, right), r = dot(b, right);
            const float h = dot(a, up), k = dot(b, up);
            auto span = [&](auto &out, int origin, float x, float y, float u, float v) {
                if (x > u) {
                    std::swap(x, u);
                    std::swap(y, v);
                }
                if (x == u)
                    return;
                const int hi = std::min(int(out.size()) - 1, int(origin + scale * u));
                for (int j = std::max(0, int(std::ceil(origin + scale * x))); j <= hi; ++j)
                    out[j] = std::max(out[j], std::lerp(y, v, ((j - origin) / float(scale) - x) / (u - x)));
            };
            span(parallel, mid, l, h, r, k);
            span(flank[0], -64, h, -l, k, -r);
            span(flank[1], -64, h, l, k, r);
        }

        float side_limit(Vec3f q, int side) const {
            const float h = dot(q, up) * scale - 64;
            if (h < 0 || h >= scale)
                return INFINITY;
            const auto &v = flank[side];
            return std::lerp(v[int(h)], v[int(h)+1], h - int(h));
        }
        std::array<Vec3f, 2 * mid + 1> witness{};

        Vec3f project(Vec3f q) const {
            const auto d = q - center;
            // 55 mm, 36 mm sensor. Work in R on the plane of focus, so
            // the common focal length / pixel pitch cancels on both meshes.
            const float w = distance / (distance - dot(d, look));
            return {mid + scale * (dot(center, right) + w * dot(d, right)), w * dot(d, up), w};
        }
        void edge(Vec3f a, Vec3f b, bool source) {
            auto p = project(a), q = project(b);
            if (p.x > q.x) {
                std::swap(p, q);
                std::swap(a, b);
            }
            if (q.x <= p.x || q.x < 0 || p.x > 2 * mid)
                return;
            auto &h = source ? roof : cover;
            for (int i = std::max(0, int(std::ceil(p.x))); i <= std::min(2 * mid, int(q.x)); ++i) {
                const float t = (i - p.x) / (q.x - p.x);
                const float y = std::lerp(p.y, q.y, t);
                if (y <= h[i])
                    continue;
                h[i] = y;
                if (source)
                    witness[i] = blend(a, b, t * q.z / std::lerp(p.z, q.z, t));
            }
        }
        // Solve for vertical excess in object space, including the change
        // in camera depth. Re-evaluate the abscissa after each displacement.
        float excess(Vec3f q, float inset) const {
            const auto p = project(q);
            if (std::abs(p.x - mid) > .81f * scale)
                return -INFINITY;
            const int i = int(p.x);
            if (std::min(roof[i], roof[i + 1]) <= 0.f)
                return -INFINITY;
            const float h = std::lerp(roof[i], roof[i + 1], p.x - i) - inset;
            return (p.y - h) / (p.z * (up.z + h * look.z / distance));
        }
    };
    using Sky = std::array<SkyView, 3>;

    Sky fountain_sky() const {
        Sky views{};
        const auto &v = src.mesh.vertices;
        Vec3f lo = v.front(), hi = lo;
        for (auto q : v) {
            lo = {std::min(lo.x, q.x), std::min(lo.y, q.y), std::min(lo.z, q.z)};
            hi = {std::max(hi.x, q.x), std::max(hi.y, q.y), std::max(hi.z, q.z)};
        }
        for (int i = 0; i < 3; ++i) {
            auto &s = views[i];
            const float a = (i - 1) * 32.f * pi / 180.f, b = (i == 1 ? 6.f : 10.f) * pi / 180.f;
            s.right = {-std::sin(a), std::cos(a), 0};
            s.look = {std::cos(a) * std::cos(b), std::sin(a) * std::cos(b), std::sin(b)};
            s.up = cross(s.look, s.right);
            s.center = ((lo + hi) * .5f - head) * (1.f / R);
            s.distance = 2.95f * .5f * length(hi - lo) / R;
        }
        for (const auto &tri : src.mesh.triangles) {
            if (std::max({v[tri[0]].z, v[tri[1]].z, v[tri[2]].z}) < head.z + .32f * R)
                continue;
            for (int k = 0; k < 3; ++k) {
                const auto a = (v[tri[k]] - head) * (1.f / R);
                const auto b = (v[tri[(k + 1) % 3]] - head) * (1.f / R);
                for (auto &s : views) {
                    s.edge(a, b, true);
                    s.shoulders(a, b);
                }
            }
        }
        return views;
    }

    // Use one exterior draft medoid for the whole launch and first return.
    // StrandBundles already separates opposite banks and clusters the 3-D
    // traces. Matching by arc (not latitude) retains the phase of its curl.
    void follow_wave_bundles(const std::vector<Bundle> &all) {
        struct Plume {
            Path arc;
            float side;
            bool taken{};
        };
        std::vector<Plume> plumes;
        const auto shoulder = [&](const Path &a) {
            int j = 0;
            while (j + 1 < int(a.size()) && a[j].p.z > head.z + .53f * R)
                ++j;
            return j;
        };
        for (const auto &b : all) {
            const auto &a = b.lock.path;
            if (b.tier < 2 || b.lock.feature == FeatureKind::ahoge || a.front().p.z < head.z + .72f * R)
                continue;
            const int end = shoulder(a);
            if (end < 4 || std::abs(a.front().p.y - head.y) > .50f * R)
                continue;
            Path arc(a.begin(), a.begin() + end + 1);
            const auto s = stations(arc);
            if (s.back() < .75f * R || s.back() > 2.8f * R)
                continue;
            plumes.push_back({resample(arc, s, 25), g.banks.part.distance(arc.back().p)});
        }
        auto &c = emit.clearance;
        // Let the separated accent locks claim the most exposed arcs first.
        for (const auto role : {AH_CARD_LAYER_BREAKUP, AH_CARD_LAYER_BODY})
            for (U32 id = 0; id < emit.courses.size(); ++id) {
                const auto &p = emit.courses[id];
                const auto &a = p.strand.path;
                if (p.role != role || p.columns != 3 || p.strand.feature != FeatureKind::sheet || p.strand.collar ||
                    a.front().p.z < head.z + .76f * R || std::abs(a.front().p.y - head.y) > .36f * R)
                    continue;
                const int last = shoulder(a);
                if (last < 5 || std::abs(a[last].p.y - a.front().p.y) < .38f * R)
                    continue;
                const float side = g.banks.part.distance(a[last].p);
                const Path arc(a.begin(), a.begin() + last + 1);
                const auto s = stations(arc);
                const auto sampled = resample(arc, s, 25);
                Plume *leader = nullptr;
                float best = .58f;
                for (auto &m : plumes) {
                    if (m.taken || side * m.side <= 0)
                        continue;
                    float error = 0;
                    for (int j = 0; j <= 24; j += 3) {
                        const auto d = (m.arc[j].p - sampled[j].p) * (1.f / R);
                        error += length(d) - .34f * dot(d, unit(sampled[j].p - head));
                    }
                    if (error < best * 9) {
                        best = error / 9;
                        leader = &m;
                    }
                }
                if (!leader || !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                    continue;
                const auto hits = c.added();
                const bool accent = role == AH_CARD_LAYER_BREAKUP;
                auto fit = p;
                std::vector<Vec3f> shifts(last + 1);
                std::vector<float> bank(last + 1);
                float handed = 0.f;
                for (int j = 1; j < last; ++j) {
                    const float u = std::min(23.999f, 24.f * s[j] / s.back());
                    const auto &m = leader->arc;
                    const auto donor = blend(m[int(u)].p, m[int(u) + 1].p, u - int(u));
                    const auto base = orient(a[j + 1].p - a[j - 1].p, a[j].p - head);
                    const auto d = (donor - a[j].p) * (1.f / R);
                    const float across = std::clamp(dot(d, base.b), -.145f, .145f);
                    const auto seed = a[j].p + base.b * (across * .67f * R);
                    // Follow this clump's own exterior lip. Allow the surface
                    // to roll inward again on the far side of the ridge.
                    float slope = 0, height = 0, weight = 0;
                    for (int k = -2; k <= 2; ++k) {
                        const auto start = seed + (base.b * (.034f * k) + base.n * .225f) * R;
                        const auto hit = ray_cast(src.mesh, src.exterior_bvh, start, base.n * -1.f, .42f * R);
                        if (!hit)
                            continue;
                        const float h = .225f - hit->distance / R;
                        const float w = 1.f / (1.f + k * k);
                        height += w * h;
                        weight += w;
                        slope += k * h;
                    }
                    const float h = weight > .5f ? height / weight : 0.f;
                    const float rise =
                        std::clamp(.72f * h + .24f * dot(d, base.n) + (accent ? .047f : .013f), -.049f, .123f);
                    const float amount =
                        smooth(u * .24f) * smooth((24.f - u) * .17f) * smooth(((a[j].p.z - head.z) / R - .82f) / .25f);
                    shifts[j] = (base.b * (.67f * across) + base.n * rise) * (R * amount);
                    const auto &row = p.rows[j].position;
                    bank[j] = std::clamp(slope / .34f, -1.f, 1.f);
                    handed += amount * (bank[j] + .55f * dot(unit(row[2] - row[0]), base.n));
                }
                for (int j = 1; j < last; ++j) {
                    auto &v = fit.rows[j].position;
                    const float u = s[j] / s.back();
                    const float weight =
                        smooth(u * 6.f) * smooth((1.f - u) * 4.f) * smooth(((a[j].p.z - head.z) / R - .82f) / .25f);
                    const auto move = (shifts[j - 1] + shifts[j] * 4.f + shifts[j + 1]) * (1.f / 6.f);
                    const auto axis = unit(v[2] - v[0]);
                    const auto t = a[j + 1].p + shifts[j + 1] - a[j - 1].p - shifts[j - 1];
                    const auto base = orient(t, a[j].p - head);
                    if (dot(axis, base.b) > .36f) {
                        const float angle = std::copysign((accent ? .71f : .62f) + .33f * std::abs(bank[j]),
                                                          dot(axis, base.n) + .18f * handed);
                        const auto b =
                            unit(blend(axis, base.b * std::cos(angle) + base.n * std::sin(angle), .86f * weight));
                        const auto normal = unit(cross(b, base.t));
                        const float w = length(v[2] - v[0]);
                        for (int k : {0, 2}) {
                            const auto edge = v[1] + (b * (.5f * (k - 1)) - normal * .154f) * w;
                            v[k] = blend(v[k], edge, weight);
                        }
                    }
                    for (int k = 0; k < 3; ++k)
                        v[k] = v[k] + move;
                }
                leader->taken = true;
                settle_change(id, fit, hits + (accent ? 7 : 4), 5, .68f);
            }
    }

    void trace_wave_shoulders(const Sky &sky) {
        // Where the front wave turns away, its outer shoulder can
        // be visible edge-on. Walk the high ridge out from the part
        // in object space, retaining the depth of the same crest.
        for (int side : {1, -1}) {
            if (emit.left() < 80)
                return;
            Path rail;
            for (int j = 0; j <= 12; ++j) {
                const float y = side * (.26f + .042f * j);
                Vec3f best{};
                float score = 0;
                for (const auto &v : src.mesh.vertices) {
                    const auto q = (v - head) * (1.f / R);
                    if (std::abs(q.y - y) > .065f || q.z < .95f)
                        continue;
                    const float h = q.z - .18f * std::abs(q.x - (rail.empty() ? 0.f : (rail.back().p.x - head.x) / R)) -
                                    .56f * std::abs(q.y - y);
                    if (h > score) {
                        score = h;
                        best = q;
                    }
                }
                if (!score || (rail.empty() && (best.z < 1.30f || best.x < 0.f)))
                    break;
                best.z += .010f;
                best.y = y;
                rail.push_back({head + best * R, unit(Vec3f{.36f, best.y, best.z - .86f}), {}, .045f * R});
            }
            if (rail.size() < 9)
                continue;
            auto root = rail.front(), tip = rail.back();
            auto a = (root.p - head) * (1.f / R);
            auto b = (tip.p - head) * (1.f / R);
            root.p = head + Vec3f{a.x * .55f, .028f * side, a.z - .24f} * R;
            tip.p = head + Vec3f{b.x * 1.24f, b.y + .23f * side, b.z - .24f} * R;
            rail.insert(rail.begin(), root);
            rail.push_back(tip);
            rail = resample(rail, stations(rail), 21);
            for (int j = 0; j < 4; ++j)
                fair(rail, .43f);
            for (int j = 0; j <= 20; ++j) {
                rail[j].p = outside(src, rail[j].p, emit.margin + .012f * R);
                rail[j].width = R * (.014f + .031f * smooth(j * .16f)) * (1.f - .88f * smooth((j - 14) / 6.f));
            }
            // Fan the buried end into an available slot below this lip.
            for (float turn : {0.f, .13f, -.13f, .23f, -.23f}) {
                auto branch = rail;
                for (int j = 0; j <= 20; ++j) {
                    branch[j].p.x += turn * R * smooth(1.f - j / 10.f);
                    branch[j].width *= 1.f - std::abs(turn) * 1.55f;
                }
                for (auto &k : branch) {
                    auto q = (k.p - head) * (1.f / R);
                    q.x += .214f * smooth((q.y - .415f) / .20f);
                    for (const auto &view : sky)
                        q.z -= std::max(0.f, view.excess(q, .001f));
                    k.p = head + q * R;
                }
                if (sculpt_lock(branch, false, AH_CARD_LAYER_BREAKUP) || sculpt_lock(branch, false, AH_CARD_LAYER_BODY))
                    break;
            }
        }
    }

    // A foreshortened front roll can disappear entirely between the two
    // bank traces. Recover its connected rim, stopping at a depth jump:
    // neighbouring screen samples may be on opposite sides of the head.
    void recover_wave_lip(SkyView &view) {
        if (emit.left() < 80)
            return;
        const bool transverse = view.right.x != 0.f;
        const bool lateral = view.right.x < 0.f;
        for (const auto &p : emit.courses)
            for (U32 j = 1; j < p.rows.size(); ++j)
                for (int k = 0; k < 3; ++k)
                    view.edge((p.rows[j - 1].position[k] - head) * (1.f / R),
                              (p.rows[j].position[k] - head) * (1.f / R), false);
        const auto &rim = view.witness;
        int peak = 0;
        float gap = lateral ? .0f : transverse ? .014f : .075f;
        for (int i = view.mid - 112; i <= view.mid + 112; ++i) {
            if ((lateral      ? rim[i].y < .35f || i < view.mid + 52
                 : transverse ? std::abs(rim[i].x) > .24f
                              : rim[i].x < .45f) ||
                rim[i].z < 1.f)
                continue;
            // A foreshortened shoulder needs the highest lateral ridge.
            // Else trace the greatest sustained deficit over a ribbon width.
            float score = rim[i].z;
            if (!lateral) {
                float missing = 0;
                for (int k = i - 12; k <= i + 12; ++k)
                    missing += view.roof[k] - view.cover[k];
                score = missing / 25;
            }
            if (score > gap) {
                peak = i;
                gap = score;
            }
        }
        if (!peak)
            return;
        int l = peak, r = peak;
        const float jump = transverse ? .24f : .055f;
        while (l > 1 && length(rim[l] - rim[l - 1]) < jump && rim[l - 1].z > rim[peak].z - .18f)
            --l;
        while (r + 1 < int(rim.size()) && length(rim[r] - rim[r + 1]) < jump && rim[r + 1].z > rim[peak].z - .18f)
            ++r;
        if (lateral) {
            l = std::max(l, view.mid + 51);
            r = std::min(r, view.mid + 133);
        }
        if (r - l < (lateral ? 27 : 52))
            return;
        for (int dir : {-1, 1}) {
            const int side = lateral ? -dir : dir;
            const int first = side > 0 ? l : r, last = side > 0 ? r : l;
            const auto a = rim[first], b = rim[last];
            const auto root = Vec3f{.64f * a.x, a.y * (lateral ? .25f : .69f),
                                    std::max(a.z - .20f, src.cranial.head_radii.z / R + .075f)};
            const auto end =
                Vec3f{transverse ? b.x + .13f * side : .88f * b.x, b.y + side * .31f, b.z - (lateral ? .39f : .24f)};
            Path path;
            auto push = [&](Vec3f q) {
                const auto n = unit(Vec3f{transverse ? q.x - .32f : 1.35f, q.y, q.z - .48f});
                path.push_back({outside(src, head + q * R, emit.margin + .012f * R), n, {}, .047f * R});
            };
            for (int j = 0; j < 10; ++j) {
                const float u = j * .1f;
                push(blend(root, a, u) +
                     Vec3f{transverse ? -.08f * side : .04f, -side * .092f, lateral ? .044f : .005f} *
                         (4 * u * (1 - u)));
            }
            if (transverse) {
                for (int j = 0; j <= 20; ++j) {
                    const int center = first + (last - first) * j / 20;
                    Vec3f q{};
                    for (int k = -8; k <= 8; ++k)
                        q = q + rim[std::clamp(center + k, l, r)] * (1.f / 17);
                    // Two peaks can coincide in this view. Stay on one
                    // lip of the part instead of bridging the valley at
                    // the mean depth of two disjoint groups of witnesses.
                    if (!lateral) {
                        const int ix = std::clamp(80 + int(std::round(q.x * 60)), 0, 160);
                        const float slip = std::clamp(.115f - (q.y - crest.valley[ix]), 0.f, .086f);
                        q = q - view.look * (slip * crest.shallow());
                    }
                    push(q + Vec3f{0, 0, lateral ? .017f : .009f});
                }
            } else
                for (int i = first; i != last; i += side)
                    push(rim[i]);
            for (int j = 0; j <= 14; ++j) {
                const float u = j / 14.f;
                push(blend(b, end, u) + Vec3f{.024f, side * .052f, .061f} * (4 * u * (1 - u)));
            }
            auto rail = resample(path, stations(path), 21);
            for (int j = 0; j < (lateral ? 5 : 3); ++j)
                fair(rail, .45f);
            for (int j = 0; j <= 20; ++j)
                rail[j].width = R * (.015f + (transverse ? .031f : .017f) * smooth(j * .17f)) *
                                (1.f - .91f * smooth((j - 14) / 6.f)) *
                                (transverse && !lateral ? 1.f - .32f * crest.shallow() : 1.f);
            if (sculpt_lock(rail, false, AH_CARD_LAYER_BREAKUP) || sculpt_lock(rail, false, AH_CARD_LAYER_BODY))
                break;
        }
    }

    // Enforce all three ceilings simultaneously. Constrain the edges of
    // both triangles of every panel, including diagonals across a notch.
    // Translating a section together retains its bank and camber.
    void seat_skyline(const Sky &sky, const std::vector<PlannedRibbon> &before) {
        auto &c = emit.clearance;
        for (int pass = 0; pass < 15; ++pass) {
            if (pass == 2 || pass == 10) {
                if (pass == 2)
                    finish_whorl();
                separate_roof(true);
                if (crest.shallow() > .5f)
                    space_banks(true);
            }
            if (pass == 4) {
                separate_roof(true);
                // Restrict contact corrections to the crown. Carry the
                // incoming lower shoulder through the solve unchanged.
                for (U32 id = 0; id < before.size(); ++id) {
                    const auto &p = emit.courses[id];
                    if (p.columns != 3 || p.strand.collar)
                        continue;
                    auto fit = p;
                    bool moved = false;
                    for (U32 j = 0; j < p.rows.size(); ++j) {
                        const float w = smooth((1.11f - (p.rows[j].position[1].z - head.z) / R) / .155f);
                        for (int k = 0; k < 3; ++k) {
                            auto &q = fit.rows[j].position[k];
                            const auto d = before[id].rows[j].position[k] - q;
                            moved |= w * length(d) > .0005f * R;
                            q = q + d * w;
                        }
                    }
                    if (moved && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                        settle_change(id, fit, c.added() + 12, 4, .7f);
                }
            }
            for (U32 id = 0; id < emit.courses.size(); ++id) {
                const auto &p = emit.courses[id];
                if (p.columns != 3 || p.strand.collar || p.strand.feature == FeatureKind::ahoge)
                    continue;
                const float inset = layer_rank(p.role) < 2 ? .028f : .0015f;
                const int n = int(p.rows.size());
                std::vector<std::array<float, 3>> drop(n);
                float largest = .004f;
                Vec3f slide{};
                int pivot = 0;
                auto bound = [&](int j, int k, int i, int h) {
                    const auto a = (p.rows[j].position[k] - head) * (1.f / R);
                    const auto b = (p.rows[i].position[h] - head) * (1.f / R);
                    if (std::max(a.z, b.z) < .68f)
                        return;
                    const int steps = std::max(1, int(std::ceil(length(b - a) * 320.f)));
                    for (int u = 0; u <= steps; ++u) {
                        const float f = float(u) / steps;
                        const auto q = blend(a, b, f);
                        float dz = 0;
                        for (const auto &s : sky) {
                            const float error = s.excess(q, inset);
                            dz = std::max(dz, error);
                            if ((pass < 6 && (j > 3 || std::abs(s.right.x) < .4f)) || error <= largest)
                                continue;
                            largest = error;
                            pivot = f > .5f ? i : j;
                            slide = {};
                            float best = error * error;
                            for (int x = -18; x <= 18; ++x) {
                                const auto shift = s.right * (x * .004f);
                                const float fall = std::max(0.f, s.excess(q + shift, inset));
                                const float cost = dot(shift, shift) + fall * fall;
                                if (cost < best) {
                                    best = cost;
                                    slide = shift;
                                }
                            }
                        }
                        const float w = dz / (f * f + (1 - f) * (1 - f));
                        drop[j][k] = std::max(drop[j][k], (1 - f) * w);
                        drop[i][h] = std::max(drop[i][h], f * w);
                    }
                };
                for (int j = 0; j < n; ++j)
                    for (int k = 0; k < 3; ++k) {
                        if (k < 2)
                            bound(j, k, j, k + 1);
                        if (j + 1 < n) {
                            bound(j, k, j + 1, k);
                            if (k < 2)
                                bound(j, k, j + 1, k + 1);
                        }
                    }
                // Spread a deep correction along the arc. A single steep
                // drop at a short station could invert a neighbouring panel.
                if (pass >= 3) {
                    const auto arc = stations(p.strand.path);
                    const auto raw = drop;
                    for (int j = 0; j < n; ++j)
                        for (int i = 0; i < n; ++i) {
                            const float x = (arc[i] - arc[j]) / (R * (pass >= 6 ? .20f : .11f));
                            const float w = std::exp(-x * x);
                            for (int k = 0; k < 3; ++k)
                                drop[j][k] = std::max(drop[j][k], raw[i][k] * w);
                        }
                }
                auto fit = p;
                bool changed = false;
                for (int j = 0; j < n; ++j) {
                    const auto &v = p.rows[j].position;
                    const float worst = std::max({drop[j][0], drop[j][1], drop[j][2]});
                    float delta = 0;
                    const auto tip = (v[1] - head) * (1.f / R);
                    const bool free_lip = pass == 12 && tip.z > 1.20f && (tip.y < -.28f || tip.x > .24f);
                    if ((pass == 0 || free_lip) && layer_rank(p.role) >= 2 && v[1].z > head.z + .96f * R &&
                        v[1].x < head.x + .48f * R) {
                        float gap = INFINITY;
                        for (int k = 0; k < 3; ++k)
                            for (const auto &s : sky)
                                gap = std::min(gap, -s.excess((v[k] - head) * (1.f / R), inset));
                        delta = std::clamp(gap, 0.f, .048f) * smooth((.12f - gap) / .075f);
                        if (free_lip)
                            delta = std::clamp(gap, 0.f, .025f) * smooth((.126f - gap) / .08f);
                    }
                    for (int k = 0; k < 3; ++k) {
                        const float adjacent = std::max(drop[std::max(j - 1, 0)][k], drop[std::min(j + 1, n - 1)][k]);
                        const float d = pass >= 6 ? worst * smooth(((v[1].z - head.z) / R - .78f) / .25f)
                                                  : std::max(.24f * drop[j][k] + .76f * worst, .36f * adjacent) *
                                                        (j == 0 ? 0.f : smooth(((v[1].z - head.z) / R - .86f) / .22f));
                        const float change = std::max(-.043f, delta - d);
                        const float falloff = smooth(1.f - std::abs(j - pivot) / 4.f);
                        fit.rows[j].position[k] = v[k] + (slide * falloff + Vec3f{0, 0, change}) * R;
                        changed |= std::abs(change) > .0005f || length(slide) > .001f;
                    }
                }
                if (!changed)
                    continue;
                if (pass >= 6) {
                    for (int iteration = 0; iteration < 6; ++iteration) {
                        U32 span = 0;
                        const auto issue = certify(fit, span, true);
                        if (issue == Fit::clear)
                            break;
                        for (int j : {int(span), int(span) + 1})
                            for (int k = 0; k < 3; ++k) {
                                auto &q = fit.rows[j].position[k];
                                if (issue == Fit::scalp)
                                    q = blend(q, p.rows[j].position[k], .80f);
                                else if (j > 0 && j + 1 < n)
                                    q = blend(q, (fit.rows[j - 1].position[k] + fit.rows[j + 1].position[k]) * .5f,
                                              .23f);
                            }
                    }
                }
                if (c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                    settle_change(id, fit, c.added() + 44, 6, .65f);
            }
        }
    }

    // Let the cambered front roll stand proud of the underlying sheet.
    // Keep its attachment fixed while the free lip turns forward.
    void offset_front_roll(U32 id) {
        auto &c = emit.clearance;
        const auto &p = emit.courses[id];
        if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
            return;
        auto fit = p;
        for (auto &row : fit.rows) {
            const float stand = .016f * R * smooth(((row.position[1].x - head.x) / R - .54f) / .21f);
            for (int k = 0; k < 3; ++k)
                row.position[k].x += stand;
        }
        settle_change(id, fit, c.added() + 16, 4, .75f);
    }

    // The front curtain emerges from a much lower seam than the crown.
    // A single downward trace from the crown would span the hollow behind
    // this roll. Probe the forward lobe, keeping each bank independent.
    float curtain_depth(float y, float z) const {
        const auto start = head + Vec3f{2.35f, y, z} * R;
        const auto hit = ray_cast(src.mesh, src.exterior_bvh, start, {-1, 0, 0}, 1.87f * R);
        return hit ? 2.35f - hit->distance / R : 0.f;
    }

    float curtain_seam(float side) const {
        float seam = .32f;
        while (seam < .61f && curtain_depth(.042f * side, seam) < .87f)
            seam += .01f;
        return seam;
    }

    Path curtain_roll(int side, float spread, float relief, float lift) const {
        float seam = .42f;
        while (seam < .71f && curtain_depth(.04f * side, seam) < .80f)
            seam += .02f;
        const float root = .815f;
        const float height = std::clamp(seam + .38f, .875f, .98f) + lift;
        Path rail;
        const float low = std::clamp(seam + .005f, .532f, .60f);
        for (int j = 0; j < 13; ++j) {
            const float t = j / 13.f;
            auto q =
                Vec3f{std::lerp(.44f, root, t), side * (.043f + .054f * (1.f - t)), std::lerp(1.f, low, smooth(t))};
            rail.push_back({outside(src, head + q * R, emit.margin + .022f * R), unit(q), {}, .026f * R});
        }
        float depth = root;
        for (int j = 0; j <= 40; ++j) {
            const float u = j / 40.f;
            const float up = std::min(1.f, u / .36f), down = std::max(0.f, (u - .36f) / .64f);
            const float y = side * (.043f + .142f * up * up + spread * down + .032f * std::sin(2.f * pi * down));
            const float z = std::lerp(low, height, smooth(up)) - .49f * down * (1.26f - .26f * down);
            float lip = 0.f;
            for (int k = -2; k <= 2; ++k)
                lip = std::max(lip, curtain_depth(y + k * .026f, z) - std::abs(k) * .012f);
            if (lip > .5f)
                depth += std::clamp(lip - depth, -.038f, .065f);
            float x = std::lerp(root, std::max(.92f - .14f * down, depth) + relief, smooth(up * 1.17f));
            for (int it = 0; it < 13; ++it) {
                bool free = true;
                for (int k : {-1, 0, 1})
                    free &= !emit.occupancy.empty(head + Vec3f{x, y + .027f * k, z} * R);
                if (free)
                    break;
                x -= .016f;
            }
            const auto q = Vec3f{x, y, z};
            rail.push_back({head + q * R, unit(Vec3f{1.f, y * .54f, (z - .71f) * .9f}), {}, .052f * R});
        }
        for (int k = 0; k < 4; ++k)
            fair(rail, .56f);
        rail = resample(rail, stations(rail), 21);
        for (int k = 0; k < 3; ++k)
            fair(rail, .44f);
        return rail;
    }

    // Occlusion from the *settled* overhangs. A strip can turn in and
    // out of the shadow along its length. Do not darken the outer crest.
    void shade_under_rolls(const std::set<U32> &rolled) {
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (rolled.contains(id) || p.columns != 3)
                continue;
            const auto first = emit.out.cards[id].first_vertex;
            for (U32 j = 0; j < p.rows.size(); ++j) {
                const auto q = (p.rows[j].position[1] - head) * (1.f / R);
                float shadow = 0;
                if (q.x > .34f && q.x < 1.32f && q.z > .18f && q.z < .94f && std::abs(q.y) < .78f) {
                    for (auto lock : rolled)
                        for (const auto &row : emit.courses[lock].rows) {
                            const auto d = (row.position[1] - p.rows[j].position[1]) * (1.f / R);
                            const float arc = smooth((.19f - std::abs(d.y)) / .13f) * smooth((.48f - d.z) / .22f);
                            shadow = std::max(shadow, arc * smooth((d.x - .025f) / .14f) * smooth(d.z / .115f));
                        }
                    shadow *= smooth((q.z - .18f) / .15f) * smooth((.94f - q.z) / .22f);
                }
                const float recess = p.role == AH_CARD_LAYER_LINING
                                         ? smooth((.72f - std::hypot(q.x, q.y)) / .28f) * smooth((q.z - .78f) / .23f)
                                         : 0.f;
                const float gain = 1.f - std::max(.57f * shadow, .41f * recess);
                if (gain < 1.f)
                    for (int k = 0; k < 3; ++k)
                        for (int ch = 0; ch < 3; ++ch)
                            emit.out.vertices[first + 3 * j + k].linear_rgba[ch] *= gain;
            }
        }
    }

    // Spare triangles buy a separate accent. At the budget limit refit a
    // nearby frontal blade instead, including its pin and motion binding.
    bool fit_curtain(Path rail, const std::vector<std::pair<float, U32>> &candidates, std::set<U32> &rolled) {
        auto &c = emit.clearance;
        const auto basis = lock_frames(rail, false);
        if (emit.left() >= 80) {
            for (int j = 0; j <= 20; ++j)
                rail[j].width = R * (.014f + .045f * smooth((j - 4) / 6.f)) * (1.f - .89f * smooth((j - 14) / 6.f));
            if (sculpt_lock(rail, false, AH_CARD_LAYER_BREAKUP)) {
                rolled.insert(U32(emit.courses.size() - 1));
                return true;
            }
            return false;
        }
        const auto pin = e.anchor(rail.front().p, FeatureKind::bang);
        for (const auto &[error, id] : candidates) {
            const auto &p = emit.courses[id];
            if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const auto hits = c.added();
            for (float size : {1.f, .83f, .67f, .53f}) {
                auto fit = p;
                fit.strand = pin;
                for (int j = 0; j <= 20; ++j) {
                    const auto &b = basis[j];
                    const float w =
                        std::max(.043f * smooth((6.f - j) / 2.f), (.019f + .044f * smooth((j - 4) / 6.f)) * size) * R *
                        (1.f - .89f * smooth((j - 14) / 6.f));
                    for (int k = 0; k < 3; ++k) {
                        const float u = float(k - 1);
                        fit.rows[j].position[k] = outside(src, rail[j].p + (b.b * u - b.n * (.37f * u * u)) * w,
                                                          emit.margin + (j < 5 ? .025f : .009f) * R);
                        fit.normals[j][k] = unit(b.n + b.b * (.62f * u));
                    }
                }
                if (accept_join(id, fit, hits + 38, true)) {
                    emit.bindings[id].pin = pin.pin;
                    emit.bindings[id].component = pin.component;
                    emit.bindings[id].attachment = pin.attachment;
                    emit.out.cards[id].component_id = pin.component;
                    rolled.insert(id);
                    return true;
                }
            }
        }
        return false;
    }

    void launch_curtain(int side, std::set<U32> &rolled) {
        std::vector<std::pair<float, U32>> candidates;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.role != AH_CARD_LAYER_BODY || p.strand.feature != FeatureKind::bang || p.rows.size() != 21 ||
                p.columns != 3 || rolled.contains(id))
                continue;
            const auto a = (p.rows[10].position[1] - head) * (1.f / R);
            const auto b = (p.rows.back().position[1] - head) * (1.f / R);
            if (a.x < .40f || a.z < .76f || a.y * side < -.08f || b.z < .05f)
                continue;
            candidates.emplace_back(std::abs(b.y) + .45f * std::abs(a.y) - .5f * side * a.y, id);
        }
        std::sort(candidates.begin(), candidates.end());
        for (float lift : {.074f, .047f, .023f, 0.f, -.046f})
            for (float spread : {.70f, .60f, .81f, .51f})
                for (float relief : {.089f, .054f, .021f, -.024f})
                    if (fit_curtain(curtain_roll(side, spread, relief, lift), candidates, rolled))
                        return;
    }

    // All of these moves may include a blade. Recheck the entire strip
    // and shorten the displacement if its pin, clearance or bend fails.
    void settle_curtain(U32 id, PlannedRibbon &fit, U32 allowance, int count, float decay) {
        const auto &p = emit.courses[id];
        for (int trial = 0; trial < count; ++trial) {
            if (accept_join(id, fit, allowance, true))
                return;
            for (U32 j = 0; j < p.rows.size(); ++j)
                for (int k = 0; k < 3; ++k)
                    fit.rows[j].position[k] = blend(p.rows[j].position[k], fit.rows[j].position[k], decay);
        }
    }

    void lift_curtains(const std::set<U32> &rolled) {
        auto &c = emit.clearance;
        for (auto id : rolled) {
            const auto &p = emit.courses[id];
            int valley = 0, peak = 0;
            for (int j = 1; j <= 9; ++j)
                if (p.rows[j].position[1].z < p.rows[valley].position[1].z)
                    valley = j;
            for (int j = valley; j < 20; ++j)
                if (p.rows[j].position[1].z > p.rows[peak].position[1].z || peak < valley)
                    peak = j;
            for (int pass = 1; pass < 4; ++pass) {
                if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                    continue;
                const auto contacts = c.added();
                auto fit = p;
                for (int j = 0; j <= 20; ++j) {
                    const auto &v = p.rows[j].position;
                    const float x = (v[1].x - head.x) / R;
                    const float arm = smooth(1.f - std::abs(j - peak) / 5.f);
                    for (int k = 0; k < 3; ++k) {
                        auto &q = fit.rows[j].position[k];
                        if (pass == 3) {
                            const float w = smooth(1.f - std::abs(j - valley) / 3.6f);
                            q = outside(src, q + Vec3f{.016f, 0.f, -.061f} * (w * R), emit.margin + .006f * R);
                        }
                        if (pass == 1) {
                            q.z += R * arm * .093f * smooth((1.45f - x) / .42f);
                            q.x += R * arm * .031f * smooth((1.32f - x) / .26f);
                        }
                        if (pass == 2) {
                            q.x += .061f * R * arm * smooth((1.17f - x) / .19f);
                        }
                    }
                }
                settle_curtain(id, fit, contacts + 9, 6, .68f);
            }
        }
    }

    void recess_temples(const std::set<U32> &rolled) {
        auto &c = emit.clearance;
        // Keep the returning temple lock below the front lip. A sudden
        // doubling of the width here forms a ledge across the whole brow.
        if (crest.shallow() > .5f)
            for (U32 id = 0; id < emit.courses.size(); ++id) {
                const auto &p = emit.courses[id];
                if (p.columns != 3 || p.role != AH_CARD_LAYER_BODY || p.strand.collar || rolled.contains(id) ||
                    (p.strand.feature != FeatureKind::sheet && p.strand.feature != FeatureKind::bang))
                    continue;
                auto fit = p;
                bool changed = false;
                for (U32 j = 1; j + 1 < p.rows.size(); ++j) {
                    const auto &v = p.rows[j].position;
                    const auto q = (v[1] - head) * (1.f / R);
                    if (q.x < .59f || q.z < .42f || q.z > 1.10f || std::abs(q.y) > .66f)
                        continue;
                    const auto &next = p.rows[j + 1].position;
                    const float width = length(v[2] - v[0]);
                    const float expand = std::min(.103f * R, .67f * length(next[2] - next[0])) / width;
                    const float inset = p.strand.feature == FeatureKind::sheet
                                            ? smooth((q.x - .74f) / .19f) * smooth((.56f - std::abs(q.y)) / .22f) *
                                                  smooth((q.z - .42f) / .18f) * smooth((1.08f - q.z) / .26f)
                                            : 0.f;
                    for (int k = 0; k < 3; ++k) {
                        auto &u = fit.rows[j].position[k];
                        u = blend(v[1], v[k], std::clamp(expand, 1.f, 1.7f) - .25f * inset);
                        u.x -= .132f * R * inset;
                        changed |= length(u - v[k]) > .0005f * R;
                    }
                }
                if (changed && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id)) {
                    settle_curtain(id, fit, c.added() + 12, 5, .75f);
                }
            }
    }

    void line_curtains(const std::set<U32> &rolled) {
        auto &c = emit.clearance;
        const bool shallow = crest.shallow() > .5f;
        // Back the hollow with the recessed surface. Leave the turning
        // edges free, so the exposed ribbon passes in front of the temple.
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.collar || rolled.contains(id) || p.strand.feature == FeatureKind::ahoge)
                continue;
            auto fit = p;
            bool changed = false;
            const auto tail = (p.rows.back().position[1] - head) * (1.f / R);
            const bool returning = p.strand.feature == FeatureKind::bang && tail.z > .14f && tail.z < .32f &&
                                   std::abs(tail.y) < .64f && tail.x > .66f && p.rows.size() == 21;
            if (returning) {
                for (int j = shallow ? 14 : 16; j <= 20; ++j) {
                    const float drop = shallow ? .151f * smooth((j - 14) / 5.f) : .109f * ((j - 16) * .25f);
                    for (int k = 0; k < 3; ++k) {
                        auto &v = fit.rows[j].position[k];
                        v.z -= drop * R;
                        v = outside(src, v, emit.margin + .012f * R);
                    }
                }
                changed = true;
            }
            const auto pin = (p.rows.front().position[1] - head) * (1.f / R);
            const bool brow = shallow && p.role == AH_CARD_LAYER_BASE && pin.x > .72f && pin.z < .865f &&
                              std::abs(pin.y) < .11f;
            for (auto &row : fit.rows) {
                const auto q = (row.position[1] - head) * (1.f / R);
                // Wrap the inner edge around the opening, away from the low seam.
                if (brow) {
                    for (int k = 0; k < 3; ++k) {
                        auto &v = row.position[k];
                        const auto a = (v - head) * (1.f / R);
                        const float w = smooth((.38f - std::abs(a.y)) / .11f) * smooth((std::abs(a.y) - .04f) / .11f) *
                                        smooth((.90f - a.z) / .1f) * smooth((a.z - .52f) / .16f);
                        v.y += std::copysign(w * .025f * R, a.y);
                        changed |= w > .001f;
                    }
                }
                const float lining = crest.shallow() <= .5f && p.role == AH_CARD_LAYER_LINING &&
                                             std::hypot(q.x, q.y) < .67f && q.z > .85f
                                         ? 1.f
                                         : 0.f;
                const float w = smooth((q.x - .59f) / .24f) * smooth((.71f - std::abs(q.y)) / .27f) *
                                smooth((std::abs(q.y) - .025f) / .14f) * smooth((q.z - .38f) / .20f) *
                                smooth((.92f - q.z) / .25f);
                if (!lining && (w < .01f || layer_rank(p.role) < 2))
                    continue;
                const float lip = w > .01f ? curtain_depth(q.y, q.z) : 0.f;
                const float cut = w * std::clamp(q.x - lip + .072f, 0.f, .075f);
                const auto center = row.position[1];
                for (int k = 0; k < 3; ++k) {
                    auto &v = row.position[k];
                    v = blend(center, v, 1.f + .15f * lining - .09f * w);
                    v.x -= cut * R;
                    if (w > .01f)
                        v = outside(src, v, emit.margin + .007f * R);
                }
                changed = true;
            }
            if (changed && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id)) {
                const U32 extra = brow ? 10 : p.role == AH_CARD_LAYER_LINING ? 3 : 0;
                settle_curtain(id, fit, c.added() + extra, 5, .72f);
            }
            // Taper over both sides of the last bend so the narrowing
            // return never leaves a wide, square ledge at the temple.
            if (shallow && returning) {
                auto taper = p;
                for (int j : {17, 18}) {
                    const auto &v = p.rows[j].position;
                    const float target = j == 17 ? .194f : .133f;
                    const float ratio = std::clamp(target * R / length(v[2] - v[0]), .70f, 1.20f);
                    for (int k : {0, 2})
                        taper.rows[j].position[k] = blend(v[1], v[k], ratio);
                }
                if (c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                    settle_curtain(id, taper, c.added() + 5, 5, .78f);
            }
        }
    }

    std::set<U32> curtain_lips;

    void form_curtains() {
        auto &rolled = curtain_lips;
        for (int side : {-1, 1})
            launch_curtain(side, rolled);
        lift_curtains(rolled);
        recess_temples(rolled);
        line_curtains(rolled);
        shade_under_rolls(rolled);
    }

    // Test the complete perspective fan through the forehead. Work on a
    // plane at the hairline to keep the two halves registered as the camera
    // moves. The reciprocal distance to this plane is affine on a triangle.
    struct BrowView {
        static constexpr int scale = 160, half = 74, height = 160;
        Vec3f eye;
        std::vector<std::array<float, 2>> wall;
        Vec3f project(Vec3f p) const {
            const float w = (eye.x - .92f) / (eye.x - p.x);
            const auto q = eye + (p - eye) * w;
            return {half + scale * q.y, scale * q.z, w};
        }
        int crossing(Vec3f a, Vec3f b, Vec3f c, bool lining) const {
            if (std::max({a.x, b.x, c.x}) < .20f || std::min({a.z, b.z, c.z}) > 1.05f ||
                std::max({a.z, b.z, c.z}) < .05f)
                return 0;
            const auto p = project(a), u = project(b) - p, v = project(c) - p;
            const auto det = u.x * v.y - u.y * v.x;
            if (std::abs(det) < 1e-7f)
                return 0;
            const int xmin = std::max(0, int(std::ceil(p.x + std::min({0.f, u.x, v.x}))));
            const int xmax = std::min(2 * half, int(std::floor(p.x + std::max({0.f, u.x, v.x}))));
            const int ymin = std::max(0, int(std::ceil(p.y + std::min({0.f, u.y, v.y}))));
            const int ymax = std::min(height - 1, int(std::floor(p.y + std::max({0.f, u.y, v.y}))));
            int count = 0;
            for (int y = ymin; y <= ymax; ++y)
                for (int x = xmin; x <= xmax; ++x) {
                    const float s = ((x - p.x) * v.y - (y - p.y) * v.x) / det;
                    const float t = ((y - p.y) * u.x - (x - p.x) * u.y) / det;
                    if (s >= 0 && t >= 0 && s + t <= 1 &&
                        p.z + s * u.z + t * v.z > wall[y * (2 * half + 1) + x][lining])
                        ++count;
                }
            return count;
        }
    };
    using Brow = std::array<BrowView, 3>;

    Brow brow_views(const Sky &sky) const {
        Brow result;
        for (int i = 0; i < 3; ++i) {
            auto &view = result[i];
            const auto eye = view.eye = sky[i].center + sky[i].look * sky[i].distance;
            view.wall.assign((2 * view.half + 1) * view.height, {INFINITY, INFINITY});
            for (int x = -view.half; x <= view.half; ++x) {
                const float y = float(x) / view.scale;
                std::array<float, BrowView::height> lip{};
                float high = -INFINITY;
                for (int j = 22; j < view.height; ++j) {
                    const Vec3f target{.92f, y, float(j) / view.scale};
                    const auto ray = unit(target - eye);
                    const auto start = head + eye * R;
                    float near = -INFINITY;
                    for (const auto *tree : {&src.exterior_bvh, &src.cavity_barrier_bvh})
                        if (const auto hit = ray_cast(src.mesh, *tree, start, ray, (sky[i].distance + 4.f) * R))
                            near = std::max(near, (hit->position.x - head.x) / R);
                    lip[j] = near;
                    high = std::max(high, near);
                }
                // Locate the rim on that same ray column, including
                // foreshortened locks that never reach the brow plane.
                for (int j = 22; j < view.height; ++j) {
                    const auto ray = unit(Vec3f{.92f, y, float(j) / view.scale} - eye);
                    const float near = lip[j];
                    if (near >= std::min(.90f, high - .017f))
                        break;
                    // Reserve headroom for the width pass. The final lining
                    // fit can use all but .001 R of the .10 R depth budget.
                    const auto bound = [&](float clearance) {
                        const float limit = std::max(.20f, near - clearance * ray.x);
                        return (eye.x - .92f) / (eye.x - limit);
                    };
                    view.wall[j * (2 * view.half + 1) + x + view.half] = {bound(.087f), bound(.099f)};
                }
            }
        }
        return result;
    }

    int brow_crossings(const PlannedRibbon &p, const Brow &brow, bool lining = false) const {
        int count = 0;
        for (U32 j = 1; j < p.rows.size(); ++j)
            for (int k = 0; k < 2; ++k) {
                const auto &v = p.rows[j - 1].position, &u = p.rows[j].position;
                const auto a = (v[k] - head) * (1.f / R), b = (v[k + 1] - head) * (1.f / R);
                const auto c = (u[k + 1] - head) * (1.f / R), d = (u[k] - head) * (1.f / R);
                for (const auto &view : brow)
                    count += view.crossing(a, b, c, lining) + view.crossing(a, c, d, lining);
            }
        return count;
    }

    // A uniform cubic B-spline evaluated at its knots, with extrapolated
    // end controls. Keep all shape and ceiling constraints on the control
    // polygon. The three rails always use one C2 centreline.
    static std::vector<Vec3f> wave_spline(const std::vector<Vec3f> &control) {
        auto sample = control;
        for (int j = 1; j + 1 < int(control.size()); ++j)
            sample[j] = (control[j - 1] + control[j] * 4.f + control[j + 1]) * (1.f / 6.f);
        return sample;
    }

    // Carry the measured wing (including its sign) in a Bishop frame.
    // The angle about that frame is the only roll degree of freedom.
    static std::vector<Section> wave_frames(const PlannedRibbon &p, const std::vector<Vec3f> &curve, int last,
                                           float roll = .056f, float relax = 2.9f * pi / 180.f) {
        const int end = int(curve.size()) - 1;
        std::vector<Section> basis(end + 1);
        std::vector<float> phase(end + 1);
        for (int j = 0; j <= end; ++j) {
            auto &f = basis[j];
            f.t = unit(curve[std::min(end, j + 1)] - curve[std::max(0, j - 1)]);
            const auto &row = p.rows[j].position;
            const auto target = perpendicular(f.t, row[2] - row[0]);
            f.b = j ? transport_section(basis[j - 1].b, basis[j - 1].t, f.t) : target;
            f.n = unit(cross(f.b, f.t));
            const float a = std::atan2(dot(f.n, target), dot(f.b, target));
            if (j)
                phase[j] = phase[j - 1] + std::remainder(a - phase[j - 1], circle);
        }
        // Project the original banks onto a bounded angular velocity
        // in both directions. The root is not a privileged reference.
        for (int pass = 0; pass < 32; ++pass)
            for (int i = 0; i < end; ++i) {
                const int j = pass % 2 ? end - 1 - i : i;
                const float limit = j < last ? relax : 19.f * pi / 180.f;
                const float d = phase[j + 1] - phase[j];
                const float step = .5f * (d - std::clamp(d, -limit, limit));
                phase[j] += step;
                phase[j + 1] -= step;
            }
        for (int j = 0; j <= end; ++j) {
            auto &f = basis[j];
            if (j && j <= last)
                phase[j] = phase[j - 1] + std::clamp(phase[j] - phase[j - 1], -roll, roll);
            f.b = unit(f.b * std::cos(phase[j]) + f.n * std::sin(phase[j]));
            f.n = unit(cross(f.b, f.t));
        }
        return basis;
    }

    void fit_wave_crest(U32 id, const Sky &sky, const Brow &brow) {
        const auto &p = emit.courses[id];
        if (p.columns != 3 || p.rows.size() < 3 || p.strand.collar || p.strand.feature == FeatureKind::ahoge)
            return;
        const int end = int(p.rows.size()) - 1;
        const bool hero = curtain_lips.contains(id);
        std::vector<Vec3f> orig;
        std::vector<float> width;
        bool central = hero, brow_lock = false;
        int last = 0;
        for (const auto &row : p.rows) {
            const auto &v = row.position;
            const auto q = ((v[0] + v[1] + v[2]) * (1.f / 3.f) - head) * (1.f / R);
            orig.push_back(q);
            width.push_back(length(v[2] - v[0]) / R);
            central |= layer_rank(p.role) >= 2 && q.z > .965f && std::abs(q.y) < .43f;
            brow_lock |= q.x > .66f && q.x < 1.15f && std::abs(q.y) < .40f && q.z > .18f && q.z < .65f;
            if (q.z > .32f)
                last = int(orig.size()) - 1;
        }
        const int initial = brow_crossings(p, brow);
        if (!central && !initial && !(crest.shallow() > .5f && brow_lock))
            return;
        last = std::min(end, last + 2);
        const bool bang = p.strand.feature == FeatureKind::bang;
        auto &c = emit.clearance;
        const bool shallow = crest.shallow() > .5f;
        const float side = orig.back().y > 0 ? 1.f : -1.f;
        const bool high = !shallow && orig.back().z > .9f;
        float best_score = INFINITY;
        PlannedRibbon best;
        // Search neighbouring bank offsets at full width first, then
        // progressively narrower sections and alternate banking angles.
        // Reject folded panels or scalp crossings before scoring the fit.
        for (int trial = 0; trial < (hero ? 24 : 28); ++trial) {
            const bool reserve = !hero && trial >= 12;
            if (reserve && !best.rows.empty() && best_score < 100.f)
                break;
            const int variant = trial % 4;
            const float size = trial < 4 ? 1.f : trial < 8 ? .88f : .78f;
            auto control = orig;
            std::vector<float> span = width;
            for (int j = 0; j <= last; ++j) {
                const auto q = orig[j];
                const float y = std::abs(q.y);
                const float fade = smooth((q.z - .16f) / .28f) * smooth((.99f - q.z) / .28f);
                const float weight = smooth((q.x - .51f) / .27f) * smooth((.70f - y) / .30f);
                const float roll = fade * weight;
                if (hero) {
                    const float arch = smooth((q.x - .82f) / .13f) * smooth((q.z - .54f) / .21f);
                    const float bias = (variant - 1.5f) * .019f;
                    const float seam = smooth((q.x - .63f) / .16f) * smooth((.81f - q.z) / .16f);
                    control[j].y += side * arch * (side > 0 ? shallow ? .068f : .036f : .003f);
                    control[j].z += smooth((q.x - .79f) / .15f) * smooth((q.z - .56f) / .20f) *
                                    (shallow    ? .013f
                                     : side > 0 ? .046f
                                                : .001f);
                    control[j].x += arch * (shallow ? side > 0 ? -.008f : .028f : .022f);
                    control[j].y += side * seam * (bias + (shallow ? std::clamp(j - 7, -2, 2) * .012f : 0.f));
                    control[j].x += seam * ((shallow ? .003f : .011f) + .6f * bias);
                    control[j].z -= seam * (shallow ? .048f : .026f);
                    span[j] = std::max(span[j], .096f * arch * smooth((end - j) / 5.f));
                    span[j] *= 1.f - .56f * seam;
                    if (shallow && side < 0)
                        span[j] *= 1.f - .14f * arch;
                    if (shallow) {
                        const float throat = smooth(1.f - std::abs(j - 7) / 4.f);
                        control[j].y -= side * (side > 0 ? .019f : .025f) * throat;
                        control[j].z -= (side > 0 ? .012f : .006f) * throat;
                        if (side < 0) {
                            control[j].x += .015f * smooth(1.f - std::abs(j - 8) / 2.f);
                            control[j].z += .010f * smooth(1.f - std::abs(j - 7) / 1.5f);
                        }
                        span[j] = std::max(span[j], (.089f - .005f * variant) * std::sqrt(throat));
                    }
                } else if (initial || (shallow && brow_lock && side > 0 && bang)) {
                    const float sign = y > .02f ? std::copysign(1.f, q.y) : side;
                    const float scale = (variant == 0   ? .38f
                                         : variant == 1 ? .68f
                                         : variant == 2 ? 1.f
                                                        : 1.32f) *
                                        (shallow ? 1.f : .47f) * smooth(j / 5.f);
                    const float flank = weight * smooth((.92f - q.z) / .28f) * smooth((.35f + q.z) / .55f);
                    const float front = smooth((1.38f - q.x) / .38f);
                    control[j].y += sign * scale * flank * (.08f + .107f * front);
                    control[j].z += scale * roll * (.082f + .112f * front);
                    control[j].x -= scale * flank * .035f;
                    span[j] *= 1.f - .24f * roll;
                    if (shallow && side > 0 && bang && std::abs(orig.back().y) < .66f) {
                        const float arc = smooth((q.x - .69f) / .18f);
                        control[j].y = q.y + .135f * arc * smooth((1.f - q.z) / .36f);
                        control[j].z = q.z + .198f * roll;
                        control[j].x = q.x - .045f * flank;
                        span[j] = width[j] * (1.f - .38f * roll);
                    }
                    if (shallow && p.role == AH_CARD_LAYER_BASE && side > 0) {
                        control[j].y = q.y + flank * .05f;
                        control[j].z = q.z - .058f * smooth((.68f - q.z) / .24f);
                        control[j].x = q.x - flank * scale * .061f;
                        span[j] = width[j] * (1.f - .16f * roll);
                    }
                }
                if (shallow && central && !hero && q.x < .095f && q.y < -.045f && q.z > .94f &&
                    p.role == AH_CARD_LAYER_BODY)
                    span[j] = std::max(span[j], .049f);
                if (q.z > .94f && central && !hero)
                    span[j] =
                        std::clamp(span[j], p.role == AH_CARD_LAYER_BODY && width[j] > .056f ? .092f : .0f, .100f);
                span[j] *= std::lerp(1.f, size, smooth((q.z - .58f) / .35f));
                if (!shallow && central && !hero && q.z < .94f && (width[j] > .095f || q.x < -.28f) && !reserve)
                    span[j] *= 1.f + .16f * smooth((.94f - q.z) / .20f) * smooth((q.z - .18f) / .28f);
                if (!shallow && central && !high && q.x < .06f && std::abs(q.y) < .41f && q.z > .95f)
                    span[j] = std::max(span[j], .047f);
                if (central && !hero) {
                    const auto n = unit(q);
                    const float shift = variant == 1 ? .018f : variant == 2 ? -.014f : variant == 3 ? .030f : 0.f;
                    control[j] = control[j] + n * (smooth((q.z - .65f) / .37f) * shift);
                    if (!shallow && !reserve && q.x > 1.05f && q.y < 0 && !initial)
                        control[j].z += .047f * smooth((q.z - .64f) / .32f);
                    if (!shallow && !high && !reserve) {
                        // Preserve the source's high return over the back of
                        // the part and the longer descending shoulder.
                        if (q.y > .26f && q.x > 0 && q.x < .34f)
                            control[j].z += .068f * smooth((q.z - 1.f) / .26f) * smooth((q.y - .26f) / .18f);
                        if (q.x < -.28f && q.z > 1.1f)
                            control[j].z += .10f * smooth((q.z - 1.18f) / .14f);
                        if (orig[0].x < 0.f && q.y < -.45f && q.x > -.46f)
                            control[j].z += .055f * smooth((-q.y - .45f) / .28f) * smooth((q.z - .6f) / .22f);
                        if (orig[0].x >= 0.f && q.y < -.35f && q.x > -.46f && q.x < .4f) {
                            const float return_lift = .089f + .118f * smooth((-q.x - .125f) / .13f);
                            control[j].z += return_lift * smooth((-q.y - .35f) / .27f) * smooth((q.z - .65f) / .24f);
                        }
                        if (q.x > .93f && q.y < -.21f)
                            control[j].y -= .035f * smooth((q.z - .8f) / .29f);
                        if (q.x > .40f && q.x < .72f && q.y < -.36f)
                            control[j].y -= .038f * smooth((q.z - .88f) / .21f) * smooth((-q.y - .36f) / .19f);
                    }
                    if (high && q.x < -.15f)
                        control[j].z -= .046f * smooth((-q.x - .15f) / .15f) * smooth((q.y + .52f) / .20f);
                    if (high && q.x > .06f && q.x < .32f && orig.back().x < 0.f)
                        control[j].y += .013f * smooth((q.x - .06f) / .12f);
                    if (shallow && q.x < -.20f && q.y < 0)
                        control[j].x += .053f * smooth((-q.y - .11f) / .17f) * smooth((q.z - .6f) / .30f);
                }
            }
            for (int k = 0; k < (hero || reserve || high ? 1 : 2 + trial / 8); ++k)
                control = wave_spline(control);
            if (shallow && central && !hero && orig[0].x < -.08f && orig[0].x > -.36f && orig.back().z < -.38f &&
                orig.back().y < 0.f && control[1].z > control[0].z + .018f)
                control[0].z -= .025f;
            if (shallow && central && !hero && orig[0].z > .98f && std::abs(orig[0].x) < .50f &&
                orig.back().z < -.38f && control[1].z > control[0].z + .028f) {
                // Preserve a steep launch without a corner in the second
                // control. The first span turns into the exterior wave.
                const auto a = control[0], b = control[1];
                control[0] = blend(a, b, orig.back().y > 0 ? .64f : .42f);
                control[0].z = a.z - (orig.back().y > 0 ? .063f : .049f);
                control[1] = blend(a, b, .89f);
                control[1].z = b.z + .011f;
            }
            auto fit = p;
            for (int pass = 0; pass < 9; ++pass) {
                auto curve = wave_spline(control);
                for (int j = last + 1; j <= end; ++j)
                    curve[j] = orig[j];
                auto frames = wave_frames(p, curve, last);
                if (shallow && !hero && central && !reserve && p.role == AH_CARD_LAYER_BODY && orig[0].x > .05f &&
                    orig.back().z < -.38f) {
                    float tilt = 0;
                    for (int j = 0; j < last && curve[j].z > .94f; ++j)
                        tilt += dot(frames[j].b, curve[j]) * dot(frames[j].n, curve[j]);
                    for (auto &f : frames) {
                        f.b = unit(f.b + f.n * std::copysign(.147f, tilt));
                        f.n = unit(cross(f.b, f.t));
                    }
                }
                if (hero || trial >= 16) {
                    const float angle = (hero             ? ((trial / 4 + 1) / 2) * (trial / 4 % 2 ? 1.f : -1.f)
                                         : trial / 4 == 4 ? 1.f
                                         : trial / 4 == 5 ? -1.f
                                                          : 2.f) *
                                        .54f;
                    for (auto &f : frames) {
                        f.b = f.b * std::cos(angle) + f.n * std::sin(angle);
                        f.n = unit(cross(f.b, f.t));
                    }
                }
                std::vector<Vec3f> correction(end + 1);
                bool done = true;
                for (int j = 0; j <= std::min(end, last + 3); ++j) {
                    const auto &f = frames[j];
                    const float fade = j <= last ? 1.f : smooth((last + 4 - j) / 4.f);
                    const float camber = central ? .15f : .085f;
                    float drop = -INFINITY, old_gap = INFINITY;
                    Vec3f lift{};
                    for (int k = 0; k < 3; ++k) {
                        const float u = float(k - 1);
                        const auto offset = f.b * (.5f * u) + f.n * (camber * (2.f / 3.f - u * u));
                        auto q = head + (curve[j] + offset * span[j]) * R;
                        const auto &v = p.rows[j].position;
                        fit.rows[j].position[k] = blend(v[k], q, fade);
                        fit.normals[j][k] = unit(blend(p.normals[j][k], unit(f.n + f.b * (.63f * u)), fade));
                        if (curve[j].z > .80f)
                            for (const auto &s : sky) {
                                drop = std::max(drop, s.excess(curve[j] + offset * span[j], .001f));
                                old_gap = std::min(old_gap, -s.excess((v[k] - head) * (1.f / R), 0.f));
                            }
                        if (j <= last && curve[j].z > .24f) {
                            const auto d = (outside(src, q, emit.margin + .008f * R) - q) * (1.f / R);
                            if (length(d) > length(lift))
                                lift = d;
                        }
                    }
                    if (!shallow && central && !high && p.role == AH_CARD_LAYER_BODY && orig[0].x > -.04f &&
                        curve[j].x < -.16f && curve[j].x > -.42f && curve[j].y < -.38f && curve[j].z > .96f &&
                        drop < -.012f && drop > -.18f)
                        drop = std::max(-.023f, drop + .011f);
                    else if (drop < 0.f)
                        drop = old_gap < .045f && !(high && curve[j].x < -.23f)
                                   ? std::min(0.f, std::max(-.014f, drop + .60f * std::max(0.f, old_gap)))
                                   : 0.f;
                    correction[j] = lift - Vec3f{0, 0, drop};
                    done &= length(correction[j]) < .001f;
                }
                // A notch can lie between adjacent rows, even between
                // the two wings of one section. Accumulate constraints
                // from the entire panel before changing a control.
                for (int j = 0; j <= last; ++j) {
                    if (curve[j].z < .70f)
                        continue;
                    const auto &v = fit.rows[j].position;
                    auto bound = [&](int k, int i, int h) {
                        const auto a = (v[k] - head) * (1.f / R);
                        const auto b = (fit.rows[i].position[h] - head) * (1.f / R);
                        const int steps = int(length(a - b) * 180.f) + 1;
                        for (int m = 1; m < steps; ++m) {
                            const float t = float(m) / steps;
                            const auto q = blend(a, b, t);
                            for (const auto &s : sky) {
                                const float excess = s.excess(q, .001f);
                                if (excess <= 0)
                                    continue;
                                correction[j].z = std::min(correction[j].z, -excess * (1.33f - t));
                                correction[i].z = std::min(correction[i].z, -excess * (.33f + t));
                                done &= excess <= .001f;
                            }
                        }
                    };
                    for (int k = 0; k < 3; ++k) {
                        if (k < 2)
                            bound(k, j, k + 1);
                        if (j < last) {
                            bound(k, j + 1, k);
                            if (k < 2)
                                bound(k, j + 1, k + 1);
                        }
                    }
                }
                // Retain the settled shoulder silhouette when transporting
                // a long lock through its first lateral turn. The outward
                // edge can move noticeably even on an unchanged centreline.
                if (!hero && central && !initial && !reserve && !high) {
                    for (int j = 0; j <= last; ++j) {
                        const auto q = curve[j];
                        if (std::abs(q.y) < .60f || q.z < .25f)
                            continue;
                        const auto &v = p.rows[j].position, &w = fit.rows[j].position;
                        for (const auto &s : sky) {
                            const auto lateral = s.right * std::copysign(1.f, q.y);
                            const float reach = dot(q, lateral);
                            if (reach < .76f)
                                continue;
                            float old = -INFINITY, now = -INFINITY;
                            for (int k = 0; k < 3; ++k) {
                                old = std::max(old, dot(v[k] - head, lateral) / R);
                                now = std::max(now, dot(w[k] - head, lateral) / R);
                            }
                            const float t = smooth((reach - .76f) / .20f) * smooth((1.22f - q.z) / .26f);
                            const float drift = t * (old - now) - dot(correction[j], lateral);
                            correction[j] = correction[j] + lateral * (drift * .72f);
                        }
                        correction[j].z += (orig[j].z - q.z) * smooth((1.06f - q.z) / .33f) * .67f;
                        done &= length(correction[j]) < .001f;
                    }
                }
                if (!hero && central && !reserve && !high) {
                    for (int j = 0; j <= last; ++j) {
                        const auto q = curve[j];
                        if (q.z < .35f)
                            continue;
                        for (const auto &s : sky) {
                            const float x = dot(q, s.right);
                            const float sign = std::copysign(1.f, x);
                            for (int k = 0; k < 3; ++k) {
                                const auto u = (fit.rows[j].position[k] - head) * (1.f / R);
                                const float y = dot(u, s.right), h = dot(u, s.up);
                                if ((shallow || q.x < .95f) && std::abs(y) > .61f && h > .44f && h < 1.12f) {
                                    const float gap = sign * y - s.side_limit(u, sign > 0) - .011f;
                                    if (gap > 0)
                                        correction[j] = correction[j] - s.right * (sign * std::min(.035f, gap) * .64f);
                                }
                                if ((shallow || (s.right.x < -.2f && q.x < 0.f)) && std::abs(y) < .73f && q.z > .96f) {
                                    const float i = s.mid + s.scale * y;
                                    const float cap = std::lerp(s.parallel[int(i)], s.parallel[int(i) + 1], i - int(i));
                                    if (cap > .8f && h > cap + .001f)
                                        correction[j].z =
                                            std::min(correction[j].z,
                                                     cap - h - (shallow && std::abs(s.right.x) < .01f ? .005f : 0.f));
                                }
                            }
                        }
                    }
                }
                if (hero && pass < 7) {
                    for (int j = 1; j <= last; ++j) {
                        const auto &a = fit.rows[j - 1], &b = fit.rows[j];
                        if (emit.occupancy.clear(a, b, 3, false))
                            continue;
                        for (int i : {j - 1, j}) {
                            const auto q = curve[i];
                            if (q.z > .76f)
                                correction[i].x -= .016f;
                            else
                                correction[i].z += .016f;
                            span[i] *= .91f;
                            done = false;
                        }
                    }
                }
                if (shallow && central && !hero && orig.back().y > 0 && orig.back().z < -.38f && orig[0].x > .08f &&
                    orig[0].x < .47f && curve[1].z > curve[0].z + .033f && pass < 7) {
                    const auto d = curve[1] - curve[0];
                    if (orig[0].x > .16f && orig[0].x < .37f && control[2].z > control[1].z &&
                        curve[2].z - curve[0].z < .133f) {
                        correction[0].z -= .012f;
                        correction[2].z += .006f;
                    }
                    if (d.z < .82f * length(d)) {
                        correction[0].x += .12f * d.x;
                        correction[0].y += .12f * d.y;
                        correction[1].z += .007f;
                        done = false;
                    }
                }
                if (done && (reserve || high || (hero ? !shallow || pass >= 2 : pass >= 4)))
                    break;
                for (int j = 0; j <= last; ++j) {
                    const auto adj = correction[std::max(0, j - 1)] + correction[std::min(end, j + 1)];
                    control[j] = control[j] + correction[j] * .78f + adj * .245f;
                    if (j > 0 && j < last && pass < 6) {
                        const auto l = curve[j - 1], q = curve[j], r = curve[j + 1];
                        if (dot(unit(q - l), unit(r - q)) < (reserve || high || (hero && !shallow) ? .76f
                                                             : shallow && !hero                    ? .865f
                                                                                                   : .86f))
                            control[j] = blend(control[j], (l + r) * .5f, reserve || (hero && !shallow) ? .25f : .40f);
                    }
                }
            }
            U32 bad = 0;
            const auto status = certify(fit, bad, true);
            if (status != Fit::clear || !c.admit(fit.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const int crossings = brow_crossings(fit, brow);
            float sharp = 0;
            for (int j = 1; j < last; ++j) {
                const auto center = [&](int i) {
                    const auto &v = fit.rows[i].position;
                    return v[0] + v[1] + v[2];
                };
                sharp = std::max(sharp, .54f - dot(unit(center(j) - center(j - 1)), unit(center(j + 1) - center(j))));
            }
            float loss = 0;
            if (hero) {
                int low = 0, peak = 0;
                auto mid = [&](int j) {
                    const auto &v = fit.rows[j].position;
                    return ((v[0] + v[1] + v[2]) * (1.f / 3.f) - head) * (1.f / R);
                };
                for (int j = 1; j < end / 2; ++j)
                    if (mid(j).z < mid(low).z)
                        low = j;
                peak = low;
                for (int j = low; j <= end; ++j)
                    if (mid(j).z > mid(peak).z)
                        peak = j;
                const auto rise = mid(peak) - mid(low);
                loss = 900.f * (std::max(0.f, .23f - rise.z) + std::max(0.f, .122f - rise.x));
            }
            const float score = loss + 100.f * crossings + 190.f * sharp + c.added() + (1.f - size) * 41.f +
                                variant * (initial ? 5.f : .15f);
            if (score < best_score && emit.occupancy.accepts(fit) && (!fit.strand.attached || emit.rooted(fit, id))) {
                best_score = score;
                best = std::move(fit);
            }
        }
        if (!best.rows.empty())
            accept_join(id, best, std::nullopt, true);
    }

    // Symmetric contraction leaves the transported wing and crown rail intact.
    void ease_wave_contacts() {
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            auto &c = emit.clearance;
            if (p.columns != 3 || curtain_lips.contains(id) || p.rows[0].position[1].z < head.z + .76f * R ||
                !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id) || c.added() < 4)
                continue;
            const U32 hits = c.added();
            auto fit = p;
            for (auto &row : fit.rows) {
                auto &v = row.position;
                const auto center = (v[0] + v[1] + v[2]) * (1.f / 3.f);
                const auto q = (center - head) * (1.f / R);
                const float w = (layer_rank(p.role) < 2 ? .24f : .141f) * smooth((q.z - .62f) / .24f) *
                                smooth((std::abs(q.y) + std::abs(q.x) - .28f) / .15f);
                for (int k = 0; k < 3; ++k)
                    v[k] = blend(v[k], center, w);
            }
            accept_join(id, fit, hits - 1, true);
        }
    }

    void wrap_wave_lining(const Brow &brow) {
        // Continue the short lining roots underneath the two separated
        // banks. Keep the inner wings clear of the lower forehead.
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || layer_rank(p.role) >= 2)
                continue;
            const auto start = (p.rows.front().position[1] - head) * (1.f / R);
            const float bank = std::copysign(1.f, p.rows.back().position[1].y - head.y);
            for (int pass = 0; pass < 6; ++pass) {
                auto fit = p;
                bool moved = false;
                for (int j = 0; j < int(fit.rows.size()); ++j) {
                    auto &v = fit.rows[j].position;
                    const auto q = (v[1] - head) * (1.f / R);
                    if (q.x < .71f || std::abs(q.y) > .7f)
                        continue;
                    for (int k = 0; k < 3; ++k) {
                        auto a = (v[k] - head) * (1.f / R);
                        if (pass == 0 && q.x > .75f && bank * a.y < .32f)
                            a.y += bank * .071f * smooth((.866f - a.z) / .13f) * smooth((.34f - bank * a.y) / .11f);
                        if ((pass == 1 || pass == 2) && start.x > .76f && std::abs(start.y) < .16f && start.z > .78f) {
                            const float arc = smooth(1.f - j / 5.f);
                            a.y -= bank * (pass == 1 ? .055f : .036f) * arc;
                            if (start.z < .86f) {
                                a.x += (pass == 1 ? .077f : .034f) * arc;
                                a.z += .014f * arc;
                            }
                        }
                        if (pass == 3 && q.y < -.30f && q.z < .60f && p.role == AH_CARD_LAYER_LINING) {
                            const float t =
                                smooth((.60f - q.z) / .24f) * smooth((.54f + a.y) / .13f) * smooth((q.z - .06f) / .12f);
                            a.y += .089f * t;
                            a.x += .014f * t;
                        }
                        if (pass == 4 && q.y > .28f && q.x > .74f && q.z < .54f) {
                            const float t = smooth((.55f - q.z) / .16f) * smooth((.69f - q.y) / .12f);
                            a.z -= .077f * t;
                            a.x -= .054f * t;
                        }
                        if (pass == 5 && q.y > .28f && q.x > .72f && q.z < .49f) {
                            const float t = smooth((.49f - q.z) / .13f) * smooth((.65f - q.y) / .13f);
                            a.y -= .016f * t * smooth((a.y - .37f) / .046f);
                            a.x -= .009f * t;
                            a.z -= .004f * t;
                        }
                        if (length(a - (v[k] - head) * (1.f / R)) > 1e-5f) {
                            moved = true;
                            v[k] = outside(src, head + a * R, emit.margin + .004f * R);
                        }
                    }
                }
                if (moved && brow_crossings(fit, brow, pass == 5) <= brow_crossings(p, brow, pass == 5))
                    accept_join(id, fit, std::nullopt, true);
            }
        }
    }

    void relieve_lining_contacts() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || layer_rank(p.role) >= 2 || p.rows.front().position[1].z <= head.z + .55f * R ||
                (crest.shallow() > .5f ? (p.rows.front().position[1].x > head.x - .15f * R &&
                                          p.rows.front().position[1].x < head.x + .25f * R)
                                       : p.role != AH_CARD_LAYER_BASE))
                continue;
            auto fit = p;
            if (c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id) && c.added() >= 4)
                trim_contact(id, fit, c.added(), crest.shallow() > .5f ? .285f : .155f);
        }
    }

    void shape_wave_pinch(const Brow &brow) {
        // Close the gap at the pinch with the two primary locks, leaving
        // the under-arch air and the transported angle of each wing intact.
        for (auto id : curtain_lips) {
            const auto &p = emit.courses[id];
            for (float amount : {.64f, .58f, .52f, .35f, .19f, .10f}) {
                auto fit = p;
                for (int j = 0; j < int(fit.rows.size()); ++j) {
                    auto &v = fit.rows[j].position;
                    const auto m = (v[0] + v[1] + v[2]) * (1.f / 3.f);
                    const float weight = smooth(1.f - std::abs(j - 7) / 4.f);
                    for (int k = 0; k < 3; ++k) {
                        v[k] = blend(m, v[k], 1.f + amount * weight);
                        v[k].y -= std::copysign(.014f * amount * R * weight, p.rows.back().position[1].y - head.y);
                    }
                }
                if (!brow_crossings(fit, brow) && accept_join(id, fit, std::nullopt, true)) {
                    break;
                }
            }
        }
    }

    void ease_wave_flanks() {
        // Keep the valley wings fixed. Only trim contacts on the hidden
        // or descending flanks where the guide has already turned away.
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || curtain_lips.contains(id) || p.strand.collar ||
                p.strand.feature != FeatureKind::sheet || p.rows.front().position[1].z < head.z + .58f * R ||
                !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id) || c.added() < 3)
                continue;
            auto fit = p;
            const auto hits = c.added();
            for (auto &row : fit.rows) {
                auto &v = row.position;
                const auto m = (v[0] + v[1] + v[2]) * (1.f / 3.f);
                const auto q = (m - head) * (1.f / R);
                const float amount = .20f * smooth((std::abs(q.y) - .37f) / .23f) * smooth((q.z - .25f) / .22f) *
                                     smooth((1.04f - q.z) / .14f);
                for (int k = 0; k < 3; ++k)
                    v[k] = blend(v[k], m, amount);
            }
            accept_join(id, fit, hits - 1, true);
        }
    }

    // Register followers by the shoulder they actually cross. A normalized
    // fraction of the whole hair length mixes a short forelock with the
    // hanging skirt and can put the first visible sample beyond the crest.
    struct ScrollGuide {
        Path path;
        Vec3f peak, shoulder;
    };
    std::array<std::vector<ScrollGuide>, 2> scroll_guides() const {
        std::array<std::vector<ScrollGuide>, 2> banks;
        for (const auto &curve : std::span(g.draft.curves).subspan(g.draft.guide_curve_count)) {
            if (curve.points.count < 6 || curve.pin.triangle < 0 || curve.layer == MTG_LAYER_UNDERCOAT ||
                curve.kind == CurveKind::conformal_undercoat || curve.kind == CurveKind::posterior_undercoat ||
                g.draft_kind(curve) == FeatureKind::ahoge || sculpted(g.draft_kind(curve)))
                continue;
            const auto cv = g.controls(curve);
            const auto root = (cv.front().sample.position - head) * (1.f / R);
            if (root.x < .26f || root.z < .45f || std::abs(root.y) > .38f)
                continue;
            auto path = g.evaluate(curve);
            for (auto &k : path)
                k.p = (k.p - head) * (1.f / R);
            // Evaluate in the same parameterization as GuidePopulation::evaluate.
            // The pin-to-gather route may be higher than the actual turnover.
            const auto first =
                std::min<std::size_t>(cv.size() - 1, std::max(curve.scalp_gather_end, curve.authored_shell_entry));
            const auto begin = path.begin() + first * (path.size() - 1) / (cv.size() - 1);
            const auto higher = [](const Knot &a, const Knot &b) { return a.p.z < b.p.z; };
            const auto apex = std::max_element(begin, path.end(), higher);
            const auto launch = std::min_element(begin, apex + 1, higher);
            if (apex->p.x < .42f || apex->p.z < .73f || std::abs(apex->p.y) > .56f)
                continue;
            const auto shoulder = std::find_if(apex, path.end(), [](const Knot &k) { return k.p.z <= .55f; });
            if (shoulder == path.end() || shoulder->p.x < .52f || std::abs(shoulder->p.y) < .31f ||
                std::abs(shoulder->p.y) > 1.14f || shoulder->p.y * apex->p.y < -.04f)
                continue;
            const auto end = std::find_if(shoulder, path.end(), [](const Knot &k) { return k.p.z < .02f; });
            if (end - shoulder < 3)
                continue;
            Path fall(apex, shoulder + 1), wave(shoulder, end);
            Path rise(launch, apex + 1);
            auto rail =
                rise.size() > 1 && apex->p.z - launch->p.z > .012f ? resample(rise, stations(rise), 7) : Path(7, *apex);
            const auto roll = resample(fall, stations(fall), 9);
            rail.insert(rail.end(), roll.begin() + 1, roll.end());
            auto tail = resample(wave, stations(wave), 7);
            rail.insert(rail.end(), tail.begin() + 1, tail.end());
            banks[shoulder->p.y > 0].push_back({std::move(rail), apex->p, shoulder->p});
        }
        return banks;
    }

    // Average only near neighbours on the same bank. Match the turnover
    // and the first S wave separately so their extrema survive averaging.
    static Path scroll_bundle(const std::vector<ScrollGuide> &bank, float station) {
        std::vector<std::pair<float, U32>> distances;
        for (U32 i = 0; i < bank.size(); ++i) {
            const auto &a = bank[i];
            const float score = std::abs(std::abs(a.shoulder.y) - station) + .32f * std::abs(a.peak.z - 1.f) -
                                .27f * a.shoulder.x - .18f * a.peak.x -
                                .65f * std::min(.26f, a.peak.z - a.path.front().p.z);
            distances.emplace_back(score, i);
        }
        const auto count = std::min<std::size_t>(distances.size(), 8);
        std::partial_sort(distances.begin(), distances.begin() + count, distances.end());
        Path result;
        for (U32 i = 0; i < count; ++i) {
            const auto &path = bank[distances[i].second].path;
            if (!i)
                result = path;
            else
                for (U32 j = 0; j < path.size(); ++j)
                    result[j].p = blend(result[j].p, path[j].p, 1.f / (i + 1));
        }
        return result;
    }

    std::vector<Vec3f> scroll_centers(const PlannedRibbon &p) const {
        std::vector<Vec3f> centers;
        centers.reserve(p.rows.size());
        for (const auto &row : p.rows) {
            const auto &v = row.position;
            centers.push_back(((v[0] + v[1] + v[2]) * (1.f / 3.f) - head) * (1.f / R));
        }
        return centers;
    }

    // A three-column prism about the transported tangent. Keep the centroid
    // at the sampled knot so that adding camber does not move the crest.
    bool scroll_section(PlannedRibbon &fit, int j, const Section &frame, Vec3f center, float width, float bank,
                        const Sky *sky = nullptr) const {
        const auto b = frame.b * std::cos(bank) + frame.n * std::sin(bank);
        const auto n = unit(cross(b, frame.t));
        bool clear = true;
        for (int k = 0; k < 3; ++k) {
            const float u = float(k - 1);
            const auto q = center + (b * (.5f * u) + n * (.16f * (2.f / 3.f - u * u))) * width;
            if (sky)
                for (const auto &view : *sky)
                    clear &= view.excess(q, .004f) <= 0.f;
            fit.rows[j].position[k] = head + q * R;
            fit.normals[j][k] = unit(n + b * (.78f * u));
        }
        return clear;
    }

    // A lock has three landmarks: the scalp turn, lateral crest and first
    // descending shoulder. Fit between these, preserving the measured
    // pocket on the underside and the free outward turn of the followers.
    std::vector<Vec3f> scroll_path(const PlannedRibbon &under, const Path &guide, float side, float lane, float relief,
                                   float fullness) const {
        auto rail = scroll_centers(under);
        int low = 0;
        for (int j = 1; j < 10; ++j)
            if (rail[j].z < rail[low].z)
                low = j;
        int peak = low;
        for (int j = low; j <= 20; ++j)
            if (rail[j].z > rail[peak].z)
                peak = j;
        if (!low || peak <= low || peak == 20)
            return {};
        const float projection = rail[peak].x - rail[low].x;
        const float lift = .076f + (crest.shallow() > .5f ? .147f : .185f) * lane;
        const float depth = smooth((projection - .14f) / .18f);
        for (int j = 0; j <= 20; ++j) {
            Vec3f &q = rail[j];
            const float rise = smooth(float(j - low) / (peak - low));
            const float fall = float(std::max(j - peak, 0)) / (20 - peak);
            const float step = std::clamp(float(j - low) / (peak - low), 0.f, 1.f);
            // Six spans up, eight to the shoulder and six on the return.
            const float u = step * 6.f + fall * 14.f;
            const int span = std::min(19, int(u));
            const auto donor = blend(guide[span].p, guide[span + 1].p, u - span);
            const float approach = smooth(float(j) / low);
            const float opening = 1.f - smooth(fall * 1.65f);
            const float release = smooth(fall * 1.25f);
            const float exit = (1.f - approach) * (.065f + .12f * lane);
            const auto start = q;
            q.y += side * (exit + .035f * approach * (1.f - rise) + (.021f + .101f * lane) * rise - .086f * release);
            q.z += (1.f - rise) * (.015f + .06f * lane) * approach + rise * lift * opening;
            q.x += approach * (relief * (.2f + .8f * rise) - (.085f + .136f * lane) * rise - .02f);
            q.x -= depth * (release * (.18f + .17f * lane) + rise * std::max(.0f, relief - .044f));
            q.z += release * (.04f + .09f * lane);
            // Register rising follicles to the low seam, even when the
            // neighbouring gathered hairs only contain the descending wave.
            const auto bend = donor - blend(guide.front().p, guide[6].p, step);
            if (j >= low && j < peak)
                q = q + bend * std::min(.62f, .052f / std::max(.001f, length(bend)));
            const auto d = donor - q;
            q.x += std::clamp(d.x, -.14f, .14f) * (.18f * rise + .35f * release);
            q.y += std::clamp(d.y, -.16f, .16f) * (.16f * rise + .44f * release);
            q.z += std::clamp(d.z, -.27f, .14f) * (.12f * rise + .56f * release);
            q = blend(start, (outside(src, head + q * R, emit.margin + .016f * R) - head) * (1.f / R), fullness);
        }
        const auto fair = wave_spline(rail);
        for (int j = 1; j < 20; ++j)
            rail[j] = blend(rail[j], fair[j], .80f * fullness);
        for (int pass = 0; pass < 16; ++pass) {
            const auto smoothed = wave_spline(rail);
            bool changed = false;
            for (int j = 1; j < 20; ++j)
                if (dot(unit(rail[j] - rail[j - 1]), unit(rail[j + 1] - rail[j])) < .85f) {
                    rail[j] = smoothed[j];
                    changed = true;
                }
            if (!changed)
                break;
        }
        // The route from the scalp pin to the seam belongs to motion_route.
        // Spend the samples on the exposed turnover instead.
        const auto path = rail;
        int enter = low;
        while (enter > 0 && latitude(emit.clearance.head, head + rail[enter] * R) < .858f)
            --enter;
        for (int j = 0; j <= 20; ++j) {
            const float t = std::lerp(float(enter), 20.f, j / 20.f);
            const int a = std::min(19, int(t));
            rail[j] = blend(path[a], path[a + 1], t - a);
        }
        return rail;
    }

    bool fit_scroll(U32 id, const PlannedRibbon &under, const Path &guide, float side, float lane, const Sky &sky,
                    const Brow &brow) {
        const auto &p = emit.courses[id];
        auto &c = emit.clearance;
        PlannedRibbon best;
        float cost = INFINITY;
        for (float fullness : {1.f, .81f, .64f, .45f, .29f, .16f})
            for (float relief : {.06f, .12f, .0f, -.06f, .18f}) {
                auto curve = scroll_path(under, guide, side, lane, relief, fullness);
                if (curve.empty())
                    return false;
                float turn = 1.f;
                for (int j = 1; j < 20; ++j)
                    turn = std::min(turn, dot(unit(curve[j] - curve[j - 1]), unit(curve[j + 1] - curve[j])));
                if (turn < .51f)
                    continue;
                auto fit = p;
                fit.course = PlannedRibbon::Course::blade;
                const int last = int(curve.size()) - 1;
                const auto basis = wave_frames(under, curve, last);
                for (float bank : {.0f, .34f, -.36f, .66f, -.66f}) {
                    bool clear = true;
                    for (int j = 0; j <= last; ++j) {
                        const float width = (.081f + lane * .019f) * (.24f + .76f * smooth(float(j) / 7.f)) *
                                            (1.f - .91f * smooth((j - 14) / 6.f));
                        clear &= scroll_section(fit, j, basis[j], curve[j], width, side * bank, &sky);
                    }
                    U32 bad = 0;
                    if (!clear || certify(fit, bad, true) != Fit::clear || brow_crossings(fit, brow) ||
                        !emit.occupancy.accepts(fit) ||
                        !c.admit(fit.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                        continue;
                    const float score = c.added() + std::abs(bank) * 5.f + 42.f * std::abs(relief) +
                                        42.f * (1.f - turn) + 65.f * (1.f - fullness);
                    if (score < cost) {
                        cost = score;
                        best = fit;
                    }
                }
            }

        if (best.rows.empty())
            return false;

        // Rebind the physical driver even when an existing redundant
        // strip supplies the triangle allocation for the new visible lock.
        const auto seed = e.anchor(best.rows.front().position[1], FeatureKind::bang);
        best.strand = seed;
        if (seed.pin.triangle < 0)
            return false;
        if (emit.left() >= best.cost()) {
            parameterize(best);
            if (!emit.emit_planned_ribbon(best))
                return false;
            curtain_lips.insert(U32(emit.courses.size() - 1));
            return true;
        }
        if (!accept_join(id, best, std::nullopt, true))
            return false;
        auto &binding = emit.bindings[id];
        binding.pin = seed.pin;
        emit.out.cards[id].feature_role = card_v2_feature_role(seed.feature);
        binding.component = emit.out.cards[id].component_id = seed.component;
        binding.attachment = seed.attachment;
        curtain_lips.insert(id);
        return true;
    }

    bool scroll_banks(const Sky &sky, const Brow &brow) {
        if (curtain_lips.empty())
            return false;
        const auto guides = scroll_guides();
        if (guides[0].empty() || guides[1].empty())
            return false;
        // Reallocate redundant returns only when the full budget is already in use.
        std::vector<std::pair<float, U32>> spare;
        // All fitted scrolls share the 21 three-column rows of curtain_roll.
        constexpr U32 cost = 20 * 4;
        if (emit.left() < cost * 2 * curtain_lips.size()) {
            for (U32 id = 0; id < emit.courses.size(); ++id) {
                const auto &p = emit.courses[id];
                if (p.role != AH_CARD_LAYER_BODY || p.strand.feature != FeatureKind::cheek_petal ||
                    p.rows.size() != 21 || p.strand.collar || p.paired || p.buried ||
                    p.rows.front().position[1].z > head.z - .45f * R)
                    continue;
                float nearest = INFINITY;
                for (U32 other_id = id + 1; other_id < emit.courses.size(); ++other_id) {
                    const auto &other = emit.courses[other_id];
                    if (other.role != p.role || other.strand.feature != p.strand.feature ||
                        other.rows.size() != p.rows.size())
                        continue;
                    float error = 0.f;
                    for (int j = 0; j <= 20; j += 4)
                        error += length(p.rows[j].position[1] - other.rows[j].position[1]);
                    nearest = std::min(nearest, error);
                }
                if (nearest < 1.7f * R)
                    spare.emplace_back(nearest, id);
            }
            std::sort(spare.begin(), spare.end(), std::greater<>());
        }
        const auto lips = curtain_lips;
        bool changed = false;
        for (const auto lip : lips) {
            const auto under = emit.courses[lip];
            const float side = under.rows.back().position[1].y > head.y ? 1.f : -1.f;
            const auto &bank = guides[side > 0];
            if (under.columns != 3 || under.rows.size() != 21)
                continue;
            auto support = under;
            bool has_seam = false;
            for (auto &row : support.rows) {
                auto &v = row.position;
                const auto mid = (v[0] + v[1] + v[2]) * (1.f / 3.f);
                const auto q = (mid - head) * (1.f / R);
                has_seam |= q.x > .70f && std::abs(q.y) < .16f;
                const float size = std::min(1.f, .098f * R / length(v[2] - v[0]));
                for (int k = 0; k < 3; ++k)
                    v[k] = blend(mid, v[k], size);
            }
            if (!has_seam)
                continue;
            if (!brow_crossings(support, brow))
                accept_join(lip, support, std::nullopt, true);
            std::vector<std::pair<float, U32>> candidates;
            for (U32 id = 0; id < emit.courses.size(); ++id) {
                const auto &p = emit.courses[id];
                if (curtain_lips.contains(id) || p.columns != 3 || p.rows.size() != 21 || layer_rank(p.role) < 2 ||
                    (p.strand.feature != FeatureKind::bang && p.role != AH_CARD_LAYER_BREAKUP))
                    continue;
                const auto tip = (p.rows.back().position[1] - head) * (1.f / R);
                const auto start = (p.rows.front().position[1] - head) * (1.f / R);
                if (tip.z < -.32f || tip.z > .59f || side * tip.y < .40f || tip.x < .50f || start.z < .90f)
                    continue;
                float width = 0.f;
                for (const auto &row : p.rows)
                    width = std::max(width, length(row.position[2] - row.position[0]));
                candidates.emplace_back(-width, id);
            }
            std::sort(candidates.begin(), candidates.end());
            const int count = std::min(2, int(candidates.size()));
            for (int i = 0; i < count; ++i) {
                const float lane = (i + .40f) / count;
                const auto guide = scroll_bundle(bank, .51f + .35f * lane);
                auto id = candidates[i].second;
                if (emit.left() < cost) {
                    if (spare.empty())
                        break;
                    id = spare.back().second;
                    spare.pop_back();
                }
                changed |= fit_scroll(id, under, guide, side, lane, sky, brow);
            }
        }
        return changed;
    }

    // A higher course behind the lip should rise out of the same
    // longitudinal part, not bridge it with a straight roof line.
    void fan_scroll(U32 id, const Sky &sky, const Brow &brow) {
        const auto &p = emit.courses[id];
        auto &c = emit.clearance;
        const auto path = scroll_centers(p);
        const auto start = path.front();
        if (std::abs(start.y) > .34f || start.x < .1f || start.z < 1.f || std::abs(path.back().y) < .38f ||
            !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
            return;
        const auto hits = c.added();
        const float side = std::copysign(1.f, path.back().y);
        const float seam = (g.banks.part.at(head.x + start.x * R).y - head.y) / R;
        for (float strength : {1.f, .76f, .54f, .35f}) {
            auto curve = path;
            for (int j = 0; j <= 10; ++j) {
                const float u = std::min(1.f, j / 5.f), fade = 1.f - smooth((j - 4) / 6.f);
                auto q = curve[j];
                q.y = std::lerp(seam + side * .04f, q.y + side * .055f, smooth(u));
                q.z -= std::clamp(start.z - .96f, .10f, .215f) * (1.f - smooth(u));
                q.x += .052f * (1.f - u);
                curve[j] = blend(curve[j], (outside(src, head + q * R, emit.margin + .036f * R) - head) * (1.f / R),
                                 fade * strength);
            }
            for (int k = 0; k < 3; ++k) {
                const auto smoothed = wave_spline(curve);
                for (int j = 1; j <= 10; ++j)
                    curve[j] = blend(curve[j], smoothed[j], .65f);
            }
            const auto basis = wave_frames(p, curve, 20);
            for (float bank : {.0f, .28f, -.28f}) {
                auto fit = p;
                bool clear = true;
                for (int j = 0; j <= 20; ++j) {
                    const auto &v = p.rows[j].position;
                    const float width = std::min(length(v[2] - v[0]) / R, .098f) * (.67f + .33f * smooth(j / 3.f));
                    clear &= scroll_section(fit, j, basis[j], curve[j], width, bank, j < 11 ? &sky : nullptr);
                }
                if (clear && !brow_crossings(fit, brow) && accept_join(id, fit, hits + 4, true))
                    return;
            }
        }
    }

    void shape_scroll_support(const Sky &sky, const Brow &brow) {
        // Tuck the former supporting sheets into the grooves, retaining
        // their far ends as coverage under the falling wave.
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || curtain_lips.contains(id) || layer_rank(p.role) < 2 || p.rows.size() != 21 ||
                p.rows.front().position[1].z < head.z + .89f * R ||
                (p.strand.feature != FeatureKind::bang && p.role != AH_CARD_LAYER_BREAKUP))
                continue;
            const auto tip = (p.rows.back().position[1] - head) * (1.f / R);
            if (tip.x < .50f || tip.z < -.32f || tip.z > .68f)
                continue;
            fan_scroll(id, sky, brow);
            auto fit = p;
            for (auto &row : fit.rows) {
                auto &v = row.position;
                const auto mid = (v[0] + v[1] + v[2]) * (1.f / 3.f);
                const auto q = (mid - head) * (1.f / R);
                const float ratio = std::lerp(1.f, std::min(1.f, .098f * R / length(v[2] - v[0])),
                                              smooth((std::abs(q.y) - .31f) / .135f));
                for (int k = 0; k < 3; ++k)
                    v[k] = blend(mid, v[k], ratio);
            }
            if (!brow_crossings(fit, brow))
                accept_join(id, fit, std::nullopt, true);
        }
    }

    void settle_scroll_support(const Brow &brow) {
        // Restore the shoulder backing exposed by the split.
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || (p.role != AH_CARD_LAYER_LINING &&
                                   (p.role != AH_CARD_LAYER_BODY || p.rows.front().position[1].z > head.z + .34f * R)))
                continue;
            auto &c = emit.clearance;
            if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            auto fit = p;
            for (auto &row : fit.rows) {
                auto &v = row.position;
                const auto q = (v[1] - head) * (1.f / R);
                const float w = p.role == AH_CARD_LAYER_LINING ? 1.f + .08f * (1.f - smooth((q.x - .50f) / .26f)) +
                                                                     .13f * smooth((.57f - q.z) / .32f)
                                                               : 1.f + .045f * smooth((.18f - q.x) / .42f);
                for (int k : {0, 2})
                    v[k] = blend(v[1], v[k], w);
            }
            if (!brow_crossings(fit, brow))
                accept_join(id, fit, c.added() + (p.role == AH_CARD_LAYER_LINING ? 1 : 0), true);
        }
        auto &contacts = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (layer_rank(p.role) >= 2 || p.columns != 3 || p.rows[0].position[1].z < head.z + .5f * R)
                continue;
            if (contacts.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id) && contacts.added() >= 4) {
                auto fit = p;
                const auto hits = contacts.added();
                std::erase_if(contacts.witnesses, [&](const auto &pair) {
                    const auto q = (p.rows[pair.first / 4].position[1] - head) * (1.f / R);
                    return std::hypot(q.x, q.y) < .56f || q.z < .42f;
                });
                if (!contacts.witnesses.empty())
                    trim_contact(id, fit, hits, .34f);
            }
        }
        // Ease the contact as a symmetric section so the transported
        // cross-section retains its angle and the centreline stays put.
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.collar || p.rows.front().position[1].z < head.z + .42f * R ||
                !contacts.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id) || contacts.added() < 4)
                continue;
            const auto hits = contacts.added();
            auto fit = p;
            if (layer_rank(p.role) < 2) {
                if (crest.shallow() > .5f && separate_local(fit, true, id, true) && !brow_crossings(fit, brow))
                    accept_join(id, fit, hits - 1);
                continue;
            }
            if (p.strand.feature == FeatureKind::ahoge || sculpted(p.strand.feature))
                continue;
            std::vector<float> pinch(fit.rows.size());
            for (auto [local, other] : contacts.witnesses) {
                const int j = local / 4;
                for (int k = std::max(0, j - 1); k <= std::min(j + 2, int(pinch.size()) - 1); ++k)
                    pinch[k] = std::max(pinch[k], (k == j || k == j + 1) ? .245f : .11f);
            }
            for (U32 j = 0; j < fit.rows.size(); ++j) {
                auto &v = fit.rows[j].position;
                const auto m = (v[0] + v[1] + v[2]) * (1.f / 3.f);
                const auto q = (m - head) * (1.f / R);
                const auto w = length(v[2] - v[0]) / R;
                const float limit = curtain_lips.contains(id) ? .069f : .081f;
                if (w <= limit)
                    continue;
                const float weight = std::min(pinch[j], 1.f - limit / w) * smooth((q.z - .44f) / .21f) *
                                     smooth((std::hypot(q.x, q.y) - .36f) / .23f) *
                                     (crest.shallow() > .5f ? 1.f : smooth((q.x - .38f) / .33f));
                for (int k = 0; k < 3; ++k)
                    v[k] = blend(v[k], m, weight);
            }
            if (!brow_crossings(fit, brow))
                accept_join(id, fit, hits - 1, true);
        }
    }

    // Register the visible throat to the measured central hairline.
    // A correctly curved lock can still float above a low widow's peak.
    void seat_scroll_seams(const Brow &brow) {
        for (auto id : curtain_lips) {
            const auto &p = emit.courses[id];
            if (p.rows.size() != 21 || p.columns != 3)
                continue;
            const auto orig = scroll_centers(p);
            const float side = std::copysign(1.f, orig.back().y);
            const auto low =
                int(std::min_element(orig.begin(), orig.begin() + 10, [](auto a, auto b) { return a.z < b.z; }) -
                    orig.begin());
            if (low < 3 || orig[low].z > .69f)
                continue;
            const float seam = curtain_seam(side);
            if (seam > .51f)
                continue;
            const auto bezier = [](Vec3f a, Vec3f b, Vec3f c, Vec3f d, float u) {
                return blend(blend(blend(a, b, u), blend(b, c, u), u), blend(blend(b, c, u), blend(c, d, u), u), u);
            };
            auto &c = emit.clearance;
            if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const auto hits = c.added();
            PlannedRibbon best;
            float cost = INFINITY;
            const auto end = orig[16];
            const float depth = smooth((.46f - seam) / .06f);
            // The buried approach, exposed ascent and return share their
            // tangents at the hairline and crest. Project once per path
            // before trying different amounts of forward relief.
            const auto approach = [&](float dz, float gap, float shift, float spread) {
                auto curve = orig;
                const auto launch = Vec3f{.89f + shift, side * (.042f + spread), seam + .025f + dz};
                const auto peak =
                    Vec3f{orig[low + 4].x + .035f + shift * .4f, side * (.242f + spread), .821f + .2f * dz};
                const auto axis = Vec3f{.075f, .078f * side, 0};
                const auto roll = Vec3f{.008f, .102f * side, .0f};
                for (int j = 1; j < 16; ++j) {
                    auto &q = curve[j];
                    if (j <= 6)
                        q = bezier(orig[0], orig[0] + Vec3f{.34f, side * .12f, -.12f}, launch - axis, launch, j / 6.f);
                    else if (j <= 12)
                        q = bezier(launch, launch + axis, peak - roll, peak, (j - 6) / 6.f);
                    else
                        q = bezier(peak, peak + roll, end - (orig[17] - orig[15]) * .65f, end, (j - 12) / 4.f);
                    if (j > 11)
                        q = blend(q, orig[j], smooth((j - 11) / 3.f));
                    q = (outside(src, head + q * R, emit.margin + gap * R) - head) * (1.f / R);
                }
                for (int pass = 0; pass < 12; ++pass) {
                    const auto fair = wave_spline(curve);
                    for (int j = 1; j < 17; ++j)
                        if (!pass || dot(unit(curve[j] - curve[j - 1]), unit(curve[j + 1] - curve[j])) < .81f)
                            curve[j] = blend(curve[j], fair[j], .69f);
                }
                for (int j = 1; j < 11; ++j)
                    curve[j] = (outside(src, head + curve[j] * R, emit.margin + gap * .85f * R) - head) * (1.f / R);
                const auto fair = wave_spline(curve);
                curve[1] = blend(curve[1], fair[1], .45f);
                return curve;
            };
            const auto consider = [&](std::vector<Vec3f> curve, float shift, float relief, float splay) {
                // Lift and turn the crest without pulling the fitted
                // hairline outward or moving the descending wave.
                for (int j = 8; j < 16; ++j) {
                    const float u = smooth((j - 8) / 4.f) * (1.f - smooth((j - 12) / 4.f));
                    curve[j].x += relief * u;
                    curve[j].z +=
                        (relief * .9f + .010f * depth) * smooth((j - 8) / 3.f) * (1.f - smooth((j - 12) / 2.f));
                    curve[j].y += side * splay * depth * u;
                }
                const auto crown = wave_spline(curve);
                for (int j = 10; j < 15; ++j)
                    curve[j] = blend(curve[j], crown[j], .62f * depth);
                curve[7] = blend(curve[7], crown[7], .072f * depth);
                int tight = 0;
                float turn = 1.f;
                for (int j = 1; j < 20; ++j) {
                    const auto d = dot(unit(curve[j] - curve[j - 1]), unit(curve[j + 1] - curve[j]));
                    tight += d < .82f;
                    turn = std::min(turn, d);
                }
                int trough = 5;
                for (int j = 6; j <= 8; ++j)
                    if (curve[j].z < curve[trough].z)
                        trough = j;
                const auto crest_it =
                    std::max_element(curve.begin() + trough, curve.end(), [](auto a, auto b) { return a.z < b.z; });
                if (crest_it->x < curve[trough].x + .067f || curve[trough].z > seam + .117f ||
                    std::abs(curve[trough].y) > .07f)
                    return;
                if (turn < .51f)
                    return;
                const auto frames = wave_frames(p, curve, 20);
                for (float bank : {0.f, .32f, -.32f, .66f, -.66f, .94f, -.94f, 1.21f, -1.21f, 1.51f, -1.51f}) {
                    auto fit = p;
                    for (int j = 0; j <= 20; ++j) {
                        const auto &v = p.rows[j].position;
                        const float onset = smooth((j - 5) / 3.f);
                        const float w = std::max((.075f - .0095f * depth) * onset * (1.f - smooth((j - 13) / 6.f)),
                                                 length(v[2] - v[0]) / R * (.18f + .82f * smooth(j / 2.f)) *
                                                     (1.f - .65f * smooth((j - 2) / 3.f) * (1.f - onset)) *
                                                     (1.f - .3f * smooth((j - 9) / 5.f)));
                        scroll_section(fit, j, frames[j], curve[j], w, bank);
                    }
                    U32 bad{};
                    if (certify(fit, bad, true) != Fit::clear || brow_crossings(fit, brow) ||
                        !emit.occupancy.accepts(fit) ||
                        !c.admit(fit.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                        continue;
                    const float score = c.added() + std::abs(bank) * 8.f + 95.f * std::abs(shift) +
                                        1100.f * std::max(.0f, .888f - curve[trough].x) +
                                        500.f * std::abs(std::abs(curve[trough].y) - .052f) * depth +
                                        550.f * std::abs(curve[6].z - (seam + .056f)) + 30.f * (1.f - turn) +
                                        55.f * std::max(0, tight - 2);
                    if (score < cost && c.added() <= hits + 20) {
                        best = std::move(fit);
                        cost = score;
                    }
                }
            };
            for (float dz : {-.04f, .0f, .035f})
                for (float gap : {.029f, .048f, .066f})
                    for (float shift : {.0f, -.023f, -.05f})
                        for (float spread : {.0f, -.016f, -.008f}) {
                            const auto curve = approach(dz, gap, shift, spread);
                            for (float relief : {.0f, .016f, .021f, .026f}) {
                                consider(curve, shift, relief, 0.f);
                                if (depth >= .001f)
                                    consider(curve, shift, relief, -.014f);
                            }
                        }
            if (!best.rows.empty())
                accept_join(id, best, hits + 20, true);
        }
    }

    // In a high forelock a long S-wave may run diagonally across the
    // launch. Start its lateral sweep before the fold, so it joins its
    // own bank without a near-vertical drop at the centre of the face.
    void part_crossing_waves(const Brow &brow) {
        if (crest.shallow() > .5f)
            return;
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.feature != FeatureKind::sheet || p.strand.collar ||
                curtain_lips.contains(id) || layer_rank(p.role) < 2)
                continue;
            const auto original = scroll_centers(p);
            if (std::abs(original.back().y) < .20f || std::ranges::none_of(original, [](Vec3f q) {
                    return q.x > .75f && std::abs(q.y) < .12f && q.z > .96f && q.z < 1.29f;
                }))
                continue;
            if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const auto hits = c.added();
            const float side = std::copysign(1.f, original.back().y);
            const int last = int(original.size()) - 1;
            std::vector<Vec3f> offset(original.size());
            for (int j = 1; j < last; ++j) {
                const auto q = original[j];
                const float turn = smooth((q.x - .42f) / .42f) * smooth((1.32f - q.x) / .46f) *
                                   smooth((q.z - .75f) / .29f) * smooth((.48f - std::abs(q.y)) / .30f);
                offset[j] = Vec3f{0.f, side, 1.f} * turn;
            }
            offset = wave_spline(offset);
            const std::vector<float> keep_width(original.size(), 1.f);
            const auto roll = [&](float sweep, float rise, float setback = 0.f) {
                auto fit = p;
                auto curve = original;
                for (int j = 0; j <= last; ++j) {
                    curve[j].x -= offset[j].z * setback;
                    curve[j].y += offset[j].y * sweep;
                    curve[j].z += offset[j].z * rise;
                }
                bend_course(fit, original, curve, wave_frames(p, curve, last), keep_width);
                return !brow_crossings(fit, brow) && accept_join(id, fit, hits + 3, true);
            };
            for (float sweep : {.17f, .125f, .080f}) {
                if (roll(sweep, .023f) || roll(sweep, 0.f) || roll(sweep, .054f) ||
                    roll(sweep, -.05f, .07f) || roll(sweep, .014f, .09f))
                    break;
            }
        }
    }

    // Widen the continuous courses on the scalp, behind the narrow rolls.
    // Follow the same signed section all the way round each S-bend. A new
    // wing may overlap in projection without increasing its contact count.
    void shingle_crown(const Sky &sky, const Brow &brow) {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.collar || curtain_lips.contains(id) ||
                (p.strand.feature != FeatureKind::sheet && p.strand.feature != FeatureKind::bang) ||
                layer_rank(p.role) < 2)
                continue;
            const auto path = scroll_centers(p);
            std::vector<float> add(path.size());
            for (U32 j = 0; j < path.size(); ++j) {
                const auto q = path[j];
                const float w = smooth((q.z - .82f) / .32f) * smooth((q.x + .03f) / .25f) *
                                smooth((1.15f - q.x) / .40f) * smooth((.96f - std::abs(q.y)) / .34f);
                const auto &v = p.rows[j].position;
                const float width = length(v[2] - v[0]) / R;
                add[j] = w * std::clamp(.158f / std::max(.01f, width) - 1.f, 0.f, .86f);
            }
            if (*std::ranges::max_element(add) < .07f ||
                !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const auto hits = c.added();
            for (float strength : {1.f, .66f, .36f, .17f}) {
                auto fit = p;
                bool clear = true;
                for (U32 j = 0; j < path.size() && clear; ++j) {
                    if (add[j] <= 0.f)
                        continue;
                    const auto mid = head + path[j] * R;
                    for (int k = 0; k < 3; ++k) {
                        auto &v = fit.rows[j].position[k];
                        const auto orig = (v - head) * (1.f / R);
                        v = blend(mid, v, 1.f + strength * add[j]);
                        const auto q = (v - head) * (1.f / R);
                        for (const auto &view : sky)
                            if (view.excess(q, .002f) > std::max(0.f, view.excess(orig, .002f)))
                                clear = false;
                    }
                }
                if (clear && !brow_crossings(fit, brow) && accept_join(id, fit, hits, true))
                    break;
            }
        }
    }

    // A low lip is insufficient if the courses above it run straight
    // across the part. Fold the entire stack about the same longitudinal
    // seam, carrying the release into the first outward sweep. Bound the
    // shoulder lift by the measured shell, including both oblique views.
    void roll_parting(const Sky &sky, const Brow &brow) {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.feature == FeatureKind::ahoge || sculpted(p.strand.feature))
                continue;
            const bool lip = curtain_lips.contains(id);
            const bool outer = layer_rank(p.role) >= 2;
            const auto original = scroll_centers(p);
            const bool low = crest.shallow() > .5f;
            if (std::ranges::none_of(original, [](Vec3f q) {
                    return q.x > .46f && q.z > .64f && std::abs(q.y) < .58f;
                }))
                continue;
            const int last = int(original.size()) - 1;
            std::vector<Vec3f> delta(original.size());
            float amount = 0.f;
            for (int j = 0; j <= last; ++j) {
                const auto q = original[j];
                const float y = std::abs(q.y);
                const float face = smooth((q.x - .39f) / .36f);
                const float upper = smooth((q.z - .66f) / .30f) * face;
                const float cleft = smooth(1.f - y / .17f);
                const float turn = smooth((y - .16f) / .13f) * smooth((.61f - y) / .26f);
                const float release = smooth((q.z - .44f) / .38f) * smooth((1.39f - q.x) / .28f);
                const float bank = lip ? .086f : .051f * smooth((1.28f - q.z) / .19f);
                const float rise = outer ? bank * turn * face * release : 0.f;
                const float dip = cleft * upper * (lip ? .09f : outer ? .056f : .052f * smooth((q.x - .69f) / .17f));
                auto &d = delta[j];
                // Preserve the high transverse ridge behind the roll.
                const float fold = dip * (1.f - .92f * smooth((q.z - 1.16f) / .20f));
                d.z = rise - fold;
                d.x = rise * (lip ? .72f : .38f) - fold * .20f;
                if (low && lip) {
                    // Keep the buried launch fixed. Use the full descending
                    // return to release the lift on a shallow arch.
                    const float roll = smooth((y - .13f) / .19f) * smooth((.83f - y) / .49f) *
                                       face * smooth((q.z - .40f) / .32f);
                    d.z = .074f * roll;
                    d.x = .014f * roll;
                }
                if (d.z > 0.f) {
                    float excess = 0.f;
                    for (int k = 0; k < 3; ++k) {
                        const auto v = (p.rows[j].position[k] - head) * (1.f / R);
                        for (const auto &view : sky)
                            excess = std::max(excess, view.excess(v + d, .004f));
                    }
                    d = d * std::max(0.f, 1.f - excess / d.z);
                }
                amount = std::max(amount, length(d));
            }
            if (amount < .003f || !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const auto hits = c.added();
            delta = wave_spline(delta);
            for (float strength : {1.f, .73f, .46f, .24f}) {
                auto curve = original;
                for (int j = 0; j <= last; ++j)
                    curve[j] = curve[j] + delta[j] * strength;
                bool fair = true;
                for (int j = 1; j < last; ++j)
                    if (dot(unit(curve[j] - curve[j - 1]), unit(curve[j + 1] - curve[j])) < .51f)
                        fair = false;
                if (!fair)
                    continue;
                auto fit = p;
                const auto basis =
                    low && lip ? wave_frames(p, curve, last, .058f, .058f) : wave_frames(p, curve, last);
                std::vector<float> scale(curve.size(), 1.f);
                if (lip)
                    for (int j = 0; j <= last; ++j) {
                        const auto &v = p.rows[j].position;
                        const float breadth = length(v[2] - v[0]) / R;
                        const float grow = (low ? .16f : .24f) * strength * smooth(length(delta[j]) / .07f);
                        scale[j] = std::max(1.f, std::min(.108f / breadth, 1.f + grow));
                    }
                bend_course(fit, original, curve, basis, scale);
                if (!brow_crossings(fit, brow, !outer) && accept_join(id, fit, hits + (lip ? 12 : 3), true))
                    break;
            }
        }
    }

    // A single occluded end of a course must not set its width all
    // the way over the crest. Grow the connected broad section from the
    // roll outwards. Each step rechecks the two adjoining swept faces.
    void open_bank(U32 id, const Brow &brow, const Sky &sky, bool curtain) {
        const auto &p = emit.courses[id];
        if (p.columns != 3 || p.strand.collar)
            return;
        const auto path = scroll_centers(p);
        const int end = int(path.size()) - 1;
        int low = 0;
        if (curtain)
            for (int j = 1; j < std::min(10, end); ++j)
                if (path[j].z < path[low].z)
                    low = j;
        int peak = low;
        for (int j = low; j <= end; ++j)
            if (path[j].z > path[peak].z)
                peak = j;
        if (peak == end || (curtain && peak <= low + 1))
            return;
        auto &c = emit.clearance;
        if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
            return;
        const U32 cost = c.added();
        auto fit = p;
        const int baseline = brow_crossings(p, brow);
        const bool tall = sky[1].parallel[SkyView::mid] > 1.30f;
        bool changed = false;
        for (int step = 0; step <= end; ++step)
            for (int direction : {1, -1}) {
                const int j = peak + direction * step;
                if ((!step && direction < 0) || j <= low || j >= end)
                    continue;
                const auto q = path[j];
                const float w = curtain ? smooth(float(j - low) / (peak - low - 1)) * smooth((end - j) / 4.f)
                                        : smooth((q.z - .87f) / .24f) * smooth((.97f - std::abs(q.y)) / .28f) *
                                              smooth((q.x + .60f) / .35f) * smooth((1.25f - q.x) / .35f) *
                                              smooth(j / 2.f) * smooth((end - j) / 3.f);
                const auto &source = p.rows[j].position;
                const float width = length(source[2] - source[0]) / R;
                const float target = (curtain ? .153f : .141f) * w;
                if (target <= width || (!curtain && std::abs(q.y) < (tall ? .32f : .245f)))
                    continue;
                const auto mid = head + q * R;
                auto &row = fit.rows[j].position;
                const float grow = target / width;
                bool valid = true;
                for (int k = 0; k < 3; ++k) {
                    row[k] = blend(mid, source[k], grow);
                    const auto point = (row[k] - head) * (1.f / R);
                    for (const auto &view : sky) {
                        valid &= view.excess(point, .001f) <= 0.f;
                        const float x = dot(point, view.right);
                        if (curtain && std::abs(x) > 1.f)
                            valid &= std::abs(x) <= view.side_limit(point, x > 0.f) + .009f;
                    }
                }
                U32 bad{};
                if (!valid || certify(fit, bad, true) != Fit::clear || !emit.occupancy.accepts(fit) ||
                    brow_crossings(fit, brow) > baseline ||
                    (!curtain && (!c.admit(fit.rows, 3, p.role, p.strand.feature, p.buried, false, id) ||
                                  c.added() > cost + (!tall && p.role == AH_CARD_LAYER_BODY && q.z > .96f ? 1 : 0)))) {
                    row = source;
                    continue;
                }
                changed = true;
            }
        if (!changed)
            return;
        // Propagate a constrained station into its neighbours so the
        // ribbon has a continuous taper even at a grazing contact.
        for (int direction : {1, -1})
            for (int i = 1; i < end; ++i) {
                const int j = direction == 1 ? i : end - i;
                auto &v = fit.rows[j].position;
                const auto &a = fit.rows[j - direction].position;
                const auto &src_row = p.rows[j].position;
                const float width = length(v[2] - v[0]);
                const float limit = std::max(length(src_row[2] - src_row[0]), 1.72f * length(a[2] - a[0]));
                if (width > limit)
                    for (int k = 0; k < 3; ++k)
                        v[k] = blend(head + path[j] * R, v[k], limit / width);
            }
        accept_join(id, fit, std::nullopt, true);
    }

    void shingle_banks(const Sky &sky, const Brow &brow) {
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (curtain_lips.contains(id) || p.columns != 3 || layer_rank(p.role) < 2 ||
                (p.strand.feature != FeatureKind::bang && p.strand.feature != FeatureKind::sheet))
                continue;
            if (std::ranges::any_of(p.rows, [&](const auto &r) { return r.position[1].z > head.z + .97f * R; }))
                open_bank(id, brow, sky, false);
        }
        for (auto id : curtain_lips)
            open_bank(id, brow, sky, true);
    }

    // The perimeter of the part belongs to the whole shell. Use the same
    // smooth height field for the exposed courses and the underlying roof,
    // so a transverse return cannot draw a second skyline over the seam.
    void part_skyline(const SkyView &view) {
        const float ceiling = view.roof[SkyView::mid];
        if (ceiling <= 0.f)
            return;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.collar || curtain_lips.contains(id))
                continue;
            const auto original = scroll_centers(p);
            auto path = original;
            const int end = int(path.size()) - 1;
            float displacement = 0.f;
            for (int j = 0; j <= end; ++j) {
                const auto q = original[j];
                const auto screen = view.project(q);
                const float h = (ceiling - screen.y) / screen.z;
                const float lateral = q.y / .114f;
                const float recess = .114f + .015f * smooth((1.35f - view.parallel[SkyView::mid]) / .085f) *
                                                   smooth((.115f - std::abs(q.y)) / .075f);
                const float depth = recess * std::exp(-lateral * lateral) * smooth((.20f - h) / .16f);
                path[j].z -= depth;
                displacement = std::max(displacement, depth);
            }
            if (displacement < .001f)
                continue;
            for (int j = 1; j < end; ++j) {
                const auto a = path[j] - path[j - 1], b = path[j + 1] - path[j];
                if (dot(unit(a), unit(b)) < .57f)
                    path[j] = blend(path[j], blend(path[j - 1], path[j + 1], length(a) / (length(a) + length(b))), .40f);
            }
            auto fit = p;
            bend_course(fit, original, path, wave_frames(p, path, end), std::vector<float>(path.size(), 1.f));
            if (!accept_join(id, fit, std::nullopt, true)) {
                // The fold can approach a buried scalp pin. Preserve the
                // pin and release the projecting section over two spans.
                for (int j = 0; j <= end; ++j)
                    path[j] = blend(original[j], path[j], smooth(j * .5f));
                fit = p;
                bend_course(fit, original, path, wave_frames(p, path, end), std::vector<float>(path.size(), 1.f));
                accept_join(id, fit, std::nullopt, true);
            }
        }
    }

    // Carry the width of the hidden shingle through the turn at the
    // whorl. Two oblique lines of sight can miss the same narrow root even
    // with an opaque texture. Limit growth to the supported inner rail.
    void back_whorl() {
        auto &clearance = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || layer_rank(p.role) >= 2 || p.strand.collar)
                continue;
            const auto path = scroll_centers(p);
            if (!std::ranges::any_of(path, [](Vec3f q) {
                    return q.z > 1.04f && std::abs(q.x) < .39f && std::abs(q.y) < .25f;
                }) || !clearance.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const auto hits = clearance.added();
            auto fit = p;
            bool wider = false;
            for (int j = 1; j < int(path.size()); ++j) {
                const auto q = path[j];
                const float support = smooth((q.z - .98f) / .08f) * smooth((.55f - std::abs(q.x + .10f)) / .18f) *
                                      smooth((.38f - std::abs(q.y)) / .15f);
                const auto &src_row = p.rows[j].position;
                const float width = length(src_row[2] - src_row[0]) / R;
                const float grow = std::min(1.75f, .185f * support / width);
                if (grow <= 1.f)
                    continue;
                auto &v = fit.rows[j].position;
                for (int k = 0; k < 3; ++k)
                    v[k] = blend(head + q * R, src_row[k], grow);
                U32 bad{};
                if (certify(fit, bad, true) != Fit::clear ||
                    !clearance.admit(fit.rows, 3, p.role, p.strand.feature, p.buried, false, id) ||
                    clearance.added() > hits + 1) {
                    v = src_row;
                    continue;
                }
                wider = true;
            }
            if (wider)
                accept_join(id, fit, hits + 1, true);
        }
    }

    // Fit the root under the part, and use both oblique silhouettes to
    // seat the flared edge of the outermost wave.
    void seat_parting(const Sky &sky) {
        const auto &front = sky[1];
        const float shallow = smooth((1.35f - front.parallel[SkyView::mid]) / .085f);
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.collar)
                continue;
            const auto original = scroll_centers(p);
            const int end = int(original.size()) - 1;
            if (end < 4)
                continue;
            const bool lip = curtain_lips.contains(id);
            auto path = original;
            bool changed = false;
            if (layer_rank(p.role) >= 2) {
                for (int j = 1; j < end; ++j) {
                    const auto q = path[j];
                    const float y = std::abs(q.y);
                    if (q.x > 1.05f && q.z > .42f && q.z < 1.30f) {
                        const auto &view = sky[q.y < 0.f ? 2 : 0];
                        const float side = std::copysign(1.f, q.y);
                        const float flank = smooth((side * dot(q, view.right) - .80f) / .22f) *
                                            smooth((q.x - 1.05f) / .20f) * smooth((q.z - .42f) / .24f);
                        path[j] = path[j] - view.right * (side * .017f * flank);
                        changed |= flank > 0.f;
                    }
                    if (shallow > 0.f && !lip && y > .36f && y < .82f && q.z > 1.02f && q.x > .03f && q.x < .38f) {
                        const int bin = SkyView::mid + int(std::round(q.y * SkyView::scale));
                        const float space = front.parallel[bin] - dot(q, front.up);
                        const float support = smooth((y - .32f) / .15f) * smooth((.76f - y) / .14f);
                        float lift = shallow * support * smooth((.075f - space) / .040f) *
                                     std::clamp(space - .004f, 0.f, .018f);
                        for (const auto &view : sky)
                            for (int k = 0; k < 3; ++k) {
                                const auto edge = (p.rows[j].position[k] - head) * (1.f / R);
                                lift = std::min(lift, std::max(0.f, -view.excess(edge, -.005f)));
                            }
                        path[j].z += lift;
                        changed |= lift > 0.f;
                    }
                }
            }
            const auto a = original.front();
            const bool pin = !lip && a.x > -.15f && a.x < 1.05f && std::abs(a.y) < .24f &&
                             a.z > .76f && (a.x > .68f || (a.z > 1.f && layer_rank(p.role) >= 2));
            std::vector<float> width(path.size(), 1.f);
            if (pin) {
                // Seat a small, steep root in the furrow. Leave the
                // contact with the original scalp within one root span.
                const float span = length(original[1] - a);
                const auto tuck = unit(Vec3f{.30f + std::max(0.f, a.x), .35f * a.y, 1.f}) *
                                  std::min(.035f, .48f * span);
                path[0] = path[0] - tuck;
                path[1] = path[1] - tuck * .36f;
                width[0] = .54f;
                width[1] = .78f;
                changed = true;
            }
            // Fair tight folds in arclength while retaining the exposed
            // curvature and the incoming and outgoing tangents.
            if (!lip && shallow > 0.f && layer_rank(p.role) >= 2 &&
                std::ranges::any_of(path, [](Vec3f q) { return q.z > .98f && std::abs(q.y) < .40f; })) {
                const auto before = path;
                for (int j = 1; j < end && before[j].z > .35f; ++j) {
                    const auto u = before[j] - before[j - 1], v = before[j + 1] - before[j];
                    const float amount = .40f * smooth((.89f - dot(unit(u), unit(v))) / .13f);
                    if (amount <= 0.f)
                        continue;
                    const auto chord = blend(before[j - 1], before[j + 1], length(u) / (length(u) + length(v)));
                    path[j] = blend(before[j], chord, amount);
                    changed = true;
                }
            }
            if (!changed)
                continue;
            auto &clearance = emit.clearance;
            if (!clearance.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const U32 limit = clearance.added() + (lip ? 14u : 0u);
            auto fit = p;
            if (lip || (shallow > 0.f && layer_rank(p.role) >= 2))
                bend_course(fit, original, path, wave_frames(p, path, end), width);
            else
                for (int j = 0; j <= end; ++j)
                    for (int k = 0; k < 3; ++k)
                        fit.rows[j].position[k] = blend(head + original[j] * R, p.rows[j].position[k], width[j]) +
                                                  (path[j] - original[j]) * R;
            if (accept_join(id, fit, limit, true) || !lip)
                continue;
            // Across a tight return carry the existing transported frame
            // as one rigid section through the short ascending turn.
            fit = p;
            for (int j = 0; j <= end; ++j)
                for (int k = 0; k < 3; ++k)
                    fit.rows[j].position[k] = p.rows[j].position[k] + (path[j] - original[j]) * R;
            accept_join(id, fit, std::nullopt, true);
        }
    }

    // A returning forelock can run along an isolated sliver of the scan
    // below the arched opening. Sweep its whole bundle into the temple,
    // including the continuation that starts under the first shoulder.
    void clear_arch() {
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.collar || curtain_lips.contains(id))
                continue;
            const auto original = scroll_centers(p);
            const auto under = std::ranges::find_if(original, [](Vec3f q) {
                return q.x > 1.21f && std::abs(q.y) < .47f && q.z < .37f && q.z > -.65f;
            });
            if (under == original.end())
                continue;
            const float side = std::copysign(1.f, under->y);
            auto curve = original;
            for (auto &q : curve) {
                const float amount = smooth((.78f - q.z) / .60f) * smooth((q.z + 1.1f) / .55f) *
                                     smooth((q.x - .92f) / .30f);
                q.y += side * amount * (.26f + .32f * (.47f - side * q.y));
                q.x -= amount * .23f;
            }
            const int end = int(curve.size()) - 1;
            auto fit = p;
            bend_course(fit, original, curve, wave_frames(p, curve, end), std::vector<float>(curve.size(), 1.f));
            accept_join(id, fit, std::nullopt, true);
        }
    }

    // A transverse backing root belongs to the bank it feeds. Terminate it
    // behind that bank, and let the two rising lips define the opening.
    // For a crown course, bend the first two spans down into the scalp
    // along the local radial direction. Keep the shingle above it fixed.
    void recess_wave_roots() {
        auto &clearance = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.rows.size() < 5 || p.strand.collar || p.strand.feature == FeatureKind::ahoge)
                continue;
            const auto original = scroll_centers(p);
            const auto a = original[0], b = original[1], c = original[2];
            const bool transverse = p.role == AH_CARD_LAYER_BASE && a.x > .75f && a.z > .77f && a.z < .91f &&
                                    std::abs(a.y) < .12f && std::abs(c.y) > .12f && std::abs(c.y - a.y) > .14f;
            const bool crown = a.x > -.35f && a.x < .81f && a.z > .95f && std::abs(a.y) < .26f;
            if ((!transverse && !crown) || !clearance.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const auto hits = clearance.added();
            auto path = original;
            auto fit = p;
            if (transverse) {
                const float side = std::copysign(1.f, c.y);
                path[0] = {a.x - .063f, side * .052f, std::max(.79f, a.z - .063f)};
                path[1] = {b.x - .023f, std::lerp(path[0].y, c.y, .48f), std::max(.79f, b.z - .013f)};
                for (int j = 0; j < 2; ++j)
                    for (int k = 0; k < 3; ++k)
                        fit.rows[j].position[k] = head + path[j] * R +
                                                  (p.rows[j].position[k] - (head + original[j] * R)) *
                                                      (j ? .83f : .52f);
            } else {
                const auto radial = unit(Vec3f{a.x, .35f * a.y, a.z});
                const float span = length(b - a);
                const float slope = dot(unit(b - a), radial);
                // A descending pin already runs into the furrow. Don't
                // flatten its tangent by displacing the root below it.
                const float seat = std::min(.069f, .67f * span) * smooth((slope + .29f) / .38f);
                path[0] = a - radial * seat;
                path[1] = b - radial * (.34f * seat);
                bool fair = true;
                for (int j = 1; j <= 2; ++j) {
                    const auto angle = [j](const auto &q) {
                        return dot(unit(q[j] - q[j - 1]), unit(q[j + 1] - q[j]));
                    };
                    fair &= angle(path) >= std::min(.84f, angle(original));
                }
                if (!fair)
                    continue;
                std::vector<float> width(path.size(), 1.f);
                const bool outer = layer_rank(p.role) >= 2;
                width[0] = outer ? .48f : .78f;
                width[1] = outer ? .76f : .94f;
                const auto basis = wave_frames(p, path, int(path.size()) - 1);
                bend_course(fit, original, path, basis, width);
                for (U32 j = 3; j < path.size(); ++j) {
                    fit.rows[j] = p.rows[j];
                    fit.normals[j] = p.normals[j];
                }
            }
            U32 bad{};
            if (certify(fit, bad, true) != Fit::clear ||
                !clearance.admit(fit.rows, 3, p.role, p.strand.feature, p.buried, false, id) ||
                (!transverse && clearance.added() > hits))
                continue;
            if (fit.strand.path.size() == path.size())
                for (int j = 0; j < 2; ++j)
                    fit.strand.path[j].p = head + path[j] * R;
            emit.bindings[id].hidden = motion_route(src, fit.strand, head + path[0] * R);
            commit_course(id, std::move(fit));
        }
    }

    void fair_wave_crests(const Sky &sky) {
        const auto brow = brow_views(sky);
        for (U32 id = 0; id < emit.courses.size(); ++id)
            fit_wave_crest(id, sky, brow);
        if (crest.shallow() > .5f) {
            ease_wave_contacts();
            wrap_wave_lining(brow);
        }
        relieve_lining_contacts();
        if (crest.shallow() > .5f) {
            shape_wave_pinch(brow);
            ease_wave_flanks();
        }
        // Keep the backing wrapped around the recess even where a broad
        // forelock used to hide its inner edge. The dark whorl remains
        // behind the crest as its supporting courses fan out.
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || layer_rank(p.role) >= 2)
                continue;
            auto fit = p;
            bool changed = false;
            for (auto &row : fit.rows) {
                auto &v = row.position;
                const auto q = (v[1] - head) * (1.f / R);
                const float crown = smooth((.48f - std::abs(q.x)) / .21f) * smooth((.60f - std::abs(q.y)) / .28f);
                const float fan = smooth((q.z - .62f) / .30f) * smooth((.95f - std::abs(q.y)) / .28f);
                const float front =
                    smooth((q.x - .63f) / .16f) * smooth((.55f - std::abs(q.y)) / .20f) * smooth((.97f - q.z) / .20f);
                if (fan <= 0.f && front <= 0.f)
                    continue;
                for (int k : {0, 2})
                    v[k] = blend(v[1], v[k], 1.f + (crest.shallow() > .5f ? .08f + .34f * crown : .24f) * fan);
                for (int k = 0; k < 3; ++k) {
                    auto &a = v[k];
                    const float y = (a.y - head.y) / R;
                    const float d = smooth((.25f - std::abs(y)) / .07f);
                    a.y += std::copysign(.054f * R * front * d, q.y);
                }
                changed = true;
            }
            auto &c = emit.clearance;
            if (changed && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id) &&
                !brow_crossings(fit, brow))
                accept_join(id, fit, c.added() + (crest.shallow() > .5f ? 2 : 5), true);
        }
        // Back the shoulders on both sides of the whorl, below the visible
        // crest. Keep this local to the undercoat, clear of the temple recess.
        if (crest.shallow() > .5f) {
            auto &c = emit.clearance;
            for (U32 id = 0; id < emit.courses.size(); ++id) {
                const auto &p = emit.courses[id];
                if (p.columns != 3 || p.role != AH_CARD_LAYER_LINING)
                    continue;
                const auto root = (p.rows.front().position[1] - head) * (1.f / R);
                if (root.z < .95f || std::abs(root.x - .16f) > .19f ||
                    !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                    continue;
                const auto hits = c.added();
                auto fit = p;
                for (auto &row : fit.rows) {
                    auto &v = row.position;
                    const auto q = (v[1] - head) * (1.f / R);
                    const float w = smooth((q.z - .28f) / .26f) * smooth((1.04f - q.z) / .15f) *
                                    smooth((std::abs(q.y) - .31f) / .18f);
                    for (int k : {0, 2})
                        v[k] = blend(v[1], v[k], 1.f + .125f * w);
                }
                if (!brow_crossings(fit, brow))
                    accept_join(id, fit, hits + 2, true);
            }
        }
        if (scroll_banks(sky, brow)) {
            if (crest.shallow() > .5f)
                ease_wave_contacts();
            shape_scroll_support(sky, brow);
            settle_scroll_support(brow);
            seat_scroll_seams(brow);
            roll_parting(sky, brow);
            part_crossing_waves(brow);
            shingle_crown(sky, brow);
            clear_arch();
            part_skyline(sky[1]);
            seat_parting(sky);
            if (sky[1].parallel[SkyView::mid] > 1.30f)
                back_whorl();
            shingle_banks(sky, brow);
            // Overlapping leaves must not force the backing through the
            // roll. Separate only the buried surface, preserving the lip.
            std::vector<U32> under;
            for (U32 id = 0; id < emit.courses.size(); ++id) {
                const auto &p = emit.courses[id];
                if (p.columns == 3 && layer_rank(p.role) < 2 && !p.strand.collar &&
                    p.rows.front().position[1].z > head.z + .60f * R)
                    under.push_back(id);
            }
            separate_courses(under);
            relieve_lining_contacts();
            recess_wave_roots();
        }
    }

    // A height field can account for the shadow below an overhang, but
    // cannot distinguish its exposed, rising face from the wall behind
    // it. Relight the continuous roll from its own exterior pigment after
    // cavity shading. Cast the opening's shadow onto the deep inner wall.
    void light_curtains() {
        if (curtain_lips.empty())
            return;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.support_tier)
                continue;
            const bool rolled = curtain_lips.contains(id);
            int trench = 0;
            if (rolled)
                for (int i = 1; i < std::min(10, int(p.rows.size())); ++i)
                    if (p.rows[i].position[1].z < p.rows[trench].position[1].z)
                        trench = i;
            const bool inner = layer_rank(p.role) < 2;
            const auto first = emit.out.cards[id].first_vertex;
            for (U32 j = 0; j < p.rows.size(); ++j) {
                const auto &row = p.rows[j];
                const auto q = (row.position[1] - head) * (1.f / R);
                if (q.z < -.35f)
                    continue;
                float wall = 0.f;
                if (inner && q.x < .14f && q.z < .90f) {
                    for (const auto &view : emit.occupancy.views) {
                        const float h = dot(q, view.up);
                        const float lateral = std::abs(dot(q, view.right));
                        const float deep = smooth((-.28f - dot(q, view.look)) / .32f);
                        wall = std::max(wall, deep * smooth((.96f - lateral) / .30f) * smooth((1.f - h) / .27f));
                    }
                    wall *= smooth((.14f - q.x) / .26f) * smooth((q.z + .35f) / .47f);
                    // A rear base lock can also be the exterior surface.
                    // Only its buried part receives the lining's shadow.
                    if (p.role != AH_CARD_LAYER_LINING)
                        wall *= .65f * smooth((.93f - std::hypot(q.x, q.y)) / .19f);
                }
                const float lit = rolled ? smooth((int(j) - trench + 1) / 2.f) * smooth((q.x - .54f) / .17f) *
                                               smooth((1.05f - std::abs(q.y)) / .26f)
                                         : 0.f;
                const float fan = !inner && !rolled ? smooth((q.z - .2f) / .33f) * smooth((q.x - .03f) / .40f) : 0.f;
                // The inner approach is under the projecting lip. Give
                // the rising face the highlight and shade the pin route.
                const float occlusion = rolled ? smooth((trench - float(j)) / 2.f) : 0.f;
                const float ridge = inner ? 0.f : smooth((q.z - .78f) / .32f);
                // Both initial sections lie under the neighbouring shingle.
                // The buried approach and the underside of a deep roll see
                // indirect light until the rising face clears the opening.
                const float root = smooth((2.5f - float(j)) / 1.5f) * smooth((q.z - .68f) / .16f) *
                                   smooth((.39f - std::abs(q.y)) / .14f) * smooth((q.x + .45f) / .21f);
                const float underside = rolled ? smooth((.735f - q.z) / .16f) *
                                                     smooth((.215f - std::abs(q.y)) / .085f) *
                                                     smooth((q.x - .70f) / .16f)
                                               : 0.f;
                const float groove = !rolled && q.x > .48f
                                         ? smooth((q.z - .23f) / .22f) * smooth((.88f - q.z) / .16f) *
                                               smooth((.80f - std::abs(q.y)) / .27f) * smooth((1.02f - q.x) / .14f)
                                         : 0.f;
                if (std::max({wall, lit, ridge, groove, fan, occlusion, root, underside}) == 0.f)
                    continue;
                for (int k = 0; k < 3; ++k) {
                    auto *rgb = emit.out.vertices[first + j * 3 + k].linear_rgba;
                    // Preserve the indirect bounce already baked into dark fibres.
                    const float diffuse = .2126f * rgb[0] + .7152f * rgb[1] + .0722f * rgb[2];
                    const float shade = smooth((diffuse - .045f) / .10f);
                    const float gain =
                        (1.f - .94f * wall) * (1.f - .26f * groove * shade) * (1.f - .33f * occlusion * shade) *
                        (1.f + fan * (k == 1 ? .47f : -.68f * shade)) * (1.f + ridge * (k == 1 ? .38f : -.17f * shade));
                    for (int ch = 0; ch < 3; ++ch) {
                        const float front = emit.dye.typical[ch] * (k == 1 ? 1.86f : .45f);
                        rgb[ch] = std::min(
                            1.f, std::lerp(rgb[ch] * gain, (k == 1 ? std::max(rgb[ch], front) : front), lit * .96f));
                    }
                    if (root > 0.f || underside > 0.f) {
                        const float luma = .2126f * rgb[0] + .7152f * rgb[1] + .0722f * rgb[2];
                        const float bounce = .021f / std::max(.021f, luma);
                        const float ao = std::max(bounce, (1.f - .48f * root) * (1.f - .40f * underside));
                        for (int ch = 0; ch < 3; ++ch)
                            rgb[ch] *= ao;
                    }
                }
            }
        }
    }

    // A rolled lip often crosses behind the next one in projection. Constrain
    // only the exposed edges of that lip to the measured pair of crests.
    void register_fountain() {
        if (crest.cleft_depth < .015f)
            return;
        auto &c = emit.clearance;
        const auto &view = crest.bounds[CrestSurface::frontal_section];
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.strand.collar || p.columns != 3 || p.strand.feature == FeatureKind::ahoge)
                continue;
            auto fit = p;
            bool changed = false;
            for (auto &row : fit.rows)
                for (int k = 0; k < 3; ++k) {
                    auto &v = row.position[k];
                    const auto q = (v - head) * (1.f / R);
                    if (q.z < .86f || std::abs(q.y) > .85f)
                        continue;
                    const float trough = smooth(1.f - std::abs(q.y - crest.cleft_y) / .158f);
                    const float peak = smooth(
                        1.f - std::min(std::abs(q.y - crest.banks_y[0]), std::abs(q.y - crest.banks_y[1])) / .205f);
                    const float h = dot(q, view.up);
                    const int bin = 80 + int(std::round(q.y * 50));
                    const float bound = *std::max_element(view.high.begin() + bin - 1, view.high.begin() + bin + 2);
                    const float exposed = smooth((h - bound + .19f) / .14f);
                    const float rise = peak * std::clamp(bound + .04f - h, 0.f, .091f);
                    const float sink = trough * std::clamp(h - crest.cleft_lip + .046f, 0.f, .098f);
                    // The outer brow can overhang a lower lock. Use the
                    // observed longitudinal profile as an upper bound there.
                    const int x = std::clamp(80 + int(std::round(60.f * q.x)), 1, 159);
                    const float lip = crest.profile[x];
                    const float brow = smooth((std::abs(q.x) - .36f) / .26f) * smooth((.62f - std::abs(q.y)) / .18f);
                    const float down = lip > .65f ? brow * std::clamp(q.z - lip + .032f, 0.f, .21f) : 0.f;
                    const int y = 80 + int(std::round(q.y * 60.f));
                    float ridge = 0.f;
                    for (int i = std::max(0, x - 3); i <= std::min(160, x + 3); ++i) {
                        auto start = crest.z.begin() + i * CrestSurface::n + y;
                        ridge = std::max(ridge, *std::max_element(start - 3, start + 4));
                    }
                    const float curl = smooth((q.x - .45f) / .16f) * smooth((std::abs(q.y) - .09f) / .15f) *
                                       smooth((q.z - ridge + .23f) / .11f) * std::clamp(ridge - q.z, 0.f, .12f);
                    const float falloff = smooth((.93f - std::abs(q.x)) / .35f) * smooth((.70f - std::abs(q.y)) / .34f);
                    const float groove = smooth(1.f - std::abs(q.y - crest.valley[x]) / .122f);
                    const float dip = groove * std::min(.096f, .73f * crest.relief[x]) * falloff;
                    const float lower = std::clamp(q.z - src.cranial.head_radii.z / R - .078f, 0.f, .19f);
                    const float flank = smooth((std::abs(q.y) - .12f) / .18f);
                    const float right = smooth((-q.x + .14f) / .4f);
                    const float outer = right * flank * std::clamp(q.z - ridge + .016f, 0.f, .096f);
                    const float dz = layer_rank(p.role) < 2 ? -lower * falloff
                                                            : exposed * (rise - sink) - down + 1.45f * curl -
                                                                  dip * crest.shallow() - outer;
                    if (std::abs(dz) > .001f) {
                        v.z += R * dz;
                        changed = true;
                    }
                }
            if (changed && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                settle_change(id, fit, c.added() + 15, 6, .72f);
        }
    }
    // The end of an overhang can be narrower than a sample interval
    // along an entire lock. Pull the projecting turn in toward its own
    // source maximum, independently of the long, already seated return.
    void seat_rolled_tips() {
        auto &c = emit.clearance;
        std::array<float, CrestSurface::n> contour{};
        for (int i = 56; i < 148; ++i) {
            const auto first = crest.skin.begin() + i * CrestSurface::n + 49;
            contour[i] = *std::max_element(first, first + 63);
        }
        const auto high = std::max_element(contour.begin() + 114, contour.begin() + 138);
        const float apex = (high - contour.begin() - 80) / 60.f;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || layer_rank(p.role) < 2 || p.strand.collar || p.strand.feature == FeatureKind::ahoge)
                continue;
            auto fit = p;
            bool moved = false;
            for (U32 j = 1; j < p.rows.size(); ++j) {
                auto &row = fit.rows[j].position;
                const auto q = (row[1] - head) * (1.f / R);
                if (q.z < 1.04f || std::abs(q.y) > .48f || q.x < -.31f || q.x > apex)
                    continue;
                const int x = 80 + int(std::round(q.x * 60));
                const auto first = contour.begin() + x;
                const float bound = *std::min_element(first - 3, first + 4);
                const float near =
                    smooth((q.x - .40f) / .16f) * smooth((apex - q.x) / .19f) * smooth((.48f - std::abs(q.y)) / .19f);
                const float turn = near * std::clamp(q.z - bound + .02f, 0.f, .073f) *
                                   smooth((.31f - std::abs(q.y)) / .19f) * smooth((q.z - 1.13f) / .12f);
                const float center = smooth((.26f - std::abs(q.x)) / .17f) * smooth((.26f - std::abs(q.y)) / .17f);
                const float up = p.role == AH_CARD_LAYER_BREAKUP ? center * smooth((q.z - 1.18f) / .13f) *
                                                                       std::clamp(crest.profile[x] - q.z, 0.f, .052f)
                                                                 : 0.f;
                // When a narrow hero rises over the part, its rolled edges
                // must leave the adjacent trough open to the recessed lining.
                const float taper = p.role == AH_CARD_LAYER_BREAKUP
                                        ? center * smooth((q.z - crest.profile[x] + .155f) / .095f) * std::min(.38f, 4.f * crest.relief[x])
                                        : 0.f;
                if (std::abs(up - turn) < .001f && taper < .001f)
                    continue;
                const auto shift = Vec3f{0.f, 0.f, up - turn} * R;
                const auto core = row[1];
                for (int k = 0; k < 3; ++k)
                    row[k] = blend(row[k], core, taper) + shift;
                moved = true;
            }
            if (moved && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                settle_change(id, fit, c.added() + 21, 6, .72f);
        }
    }

    // A ridge can project across the part from much farther back. Fit the
    // two lips and the floor of the same saddle in several azimuths. A
    // transverse sample of the scalp alone cannot see this occlusion.
    struct PartView {
        Vec3f across, up;
        std::array<float, CrestSurface::n> height{};
        int valley{}, left{}, right{};
        float depth{};
    };
    std::array<PartView, 3> part_views() const {
        std::array<PartView, 3> views{};
        for (int j = -1; j <= 1; ++j) {
            auto &view = views[j + 1];
            const float yaw = j * .56f;
            view.across = {-std::sin(yaw), std::cos(yaw), 0};
            view.up = unit(Vec3f{-view.across.y, view.across.x, j ? 5.7f : 9.5f});
            auto &h = view.height;
            for (const auto &v : src.mesh.vertices) {
                const auto q = (v - head) * (1.f / R);
                if (q.z < .56f || q.z > crest.limit)
                    continue;
                const int k = 80 + int(std::round(60 * dot(q, view.across)));
                if (k >= 0 && k < int(h.size()))
                    h[k] = std::max(h[k], dot(q, view.up));
            }
            const auto raw = h;
            for (int i = 2; i < 159; ++i)
                h[i] = (raw[i - 2] + 2.f * raw[i - 1] + 3.f * raw[i] + 2.f * raw[i + 1] + raw[i + 2]) / 9.f;
            for (int k = 60; k <= 100; ++k) {
                const auto a = h.begin() + k;
                const int l = int(std::max_element(a - 29, a - 5) - h.begin());
                const int r = int(std::max_element(a + 6, a + 30) - h.begin());
                const float drop = std::min(h[l], h[r]) - h[k];
                if (drop > view.depth && h[k] > .84f) {
                    view.depth = drop;
                    view.valley = k;
                    view.left = l;
                    view.right = r;
                }
            }
        }
        return views;
    }

    void model_arch_sections(const std::array<PartView, 3> &views) {
        const float shallow = crest.shallow();
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.collar || p.strand.feature == FeatureKind::ahoge ||
                p.rows.front().position[1].z < head.z + .40f * R)
                continue;
            const bool inner = layer_rank(p.role) < 2;
            const float recess = inner ? .080f + .012f * shallow : .035f + .021f * shallow;
            const U32 allowance = shallow > .5f ? (inner ? 2 : 8) : (inner ? 1 : 5);
            auto fit = p;
            bool changed = false;
            for (U32 j = 0; j < fit.rows.size(); ++j) {
                auto &row = fit.rows[j].position;
                const auto q = (row[1] - head) * (1.f / R);
                if (q.z < .74f || std::abs(q.x) > 1.05f || std::abs(q.y) > 1.2f)
                    continue;
                const int x = 80 + int(std::round(q.x * 60));
                const int y = 80 + int(std::round(q.y * 60));
                const float valley = crest.valley[x];
                const float distance = q.y - valley;
                const float sign = std::copysign(1.f, distance);
                const float high = smooth((q.z - .74f) / .30f);
                const float root = smooth(1.f - std::abs(distance) / .15f);
                const auto section = crest.skin.begin() + x * CrestSurface::n;
                const int mid = std::clamp(80 + int(std::round(valley * 60)), 26, 134);
                float floor = INFINITY;
                for (int i = mid - 3; i <= mid + 3; ++i)
                    if (section[i] > .73f)
                        floor = std::min(floor, section[i]);
                float sink = root * std::clamp(q.z - floor + (inner ? .072f : .009f), 0.f, inner ? .080f : .040f);
                float lift = 0.f;
                for (const auto &view : views) {
                    if (view.depth < .014f)
                        continue;
                    const float key = 80.f + 60.f * dot(q, view.across);
                    if (key < 18 || key > 142)
                        continue;
                    const float z = dot(q, view.up);
                    const int k = int(key);
                    const float top = std::lerp(view.height[k], view.height[k + 1], key - k);
                    const float notch = smooth(1.f - std::abs(key - view.valley) / (8.f + 2.f * shallow));
                    const float lip =
                        smooth(1.f - std::min(std::abs(key - view.left), std::abs(key - view.right)) / 11.f);
                    sink = std::max(sink, notch * std::clamp(z - top + recess, 0.f, .095f));
                    if (!inner)
                        lift = std::max(lift, lip * smooth((z - top + .17f) / .12f) *
                                                  std::clamp(top + .018f - z, 0.f, .050f));
                }
                // Search for the last supported shoulder at the height of
                // this return. Preserve the underside when the surface rolls
                // back underneath the high point.
                const float flank = smooth((std::abs(distance) - .16f) / .32f) * smooth((.99f - std::abs(q.y)) / .18f);
                float run = 0.f, top = 0.f;
                if (!inner && flank > 0.f) {
                    for (int k = 0; k <= 8; ++k) {
                        const int b = std::clamp(y + int(sign) * k, 23, 137);
                        const float h =
                            std::max({section[b], section[b - CrestSurface::n], section[b + CrestSurface::n]});
                        if (h > q.z - .042f)
                            run = k / 60.f;
                        top = std::max(top, h);
                    }
                    lift =
                        std::max(lift, flank * std::clamp(top - q.z, 0.f, .062f) * smooth((q.z - top + .21f) / .12f));
                }
                const float flare = sign * flank * std::min(.069f, .72f * run);
                // Reject a forward chord under an actual overhang. Only the
                // lower return is recessed, leaving its upper lip in place.
                float pocket = 0.f;
                if (q.x > .65f && std::abs(q.y) < .56f && q.z < 1.26f) {
                    const float surface = front(q.y, q.z);
                    if (std::isfinite(surface))
                        pocket = smooth((1.26f - q.z) / .18f) * std::clamp(q.x - surface + .017f, 0.f, .089f);
                }
                const Vec3f delta{-pocket, flare, sink > .001f ? -sink : lift};
                if (length(delta) > .001f) {
                    for (int k = 0; k < 3; ++k)
                        row[k] = row[k] + delta * (R * high);
                    changed = true;
                }
            }
            if (changed && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                settle_change(id, fit, c.added() + allowance, 6, .73f);
        }
    }

    // Split along the longitudinal spine, keeping both long returns. The
    // two halves have their own frames, pigment, emergence and motion rod.
    // There is no termination edge partway down a wave.
    void split_rolled_locks() {
        auto &c = emit.clearance;
        const U32 count = U32(emit.courses.size());
        refresh_contacts();
        for (U32 id = 0; id < count && emit.courses.size() < 426; ++id) {
            auto old = emit.courses[id];
            if (old.columns != 3 || old.role != AH_CARD_LAYER_BODY || old.strand.collar ||
                old.strand.feature == FeatureKind::ahoge || old.recessed || old.paired || old.cost() > emit.left() ||
                old.rows.front().position[1].z < head.z + .72f * R)
                continue;
            int broad = 0;
            for (const auto &r : old.rows)
                if (r.position[1].z > head.z + .74f * R && length(r.position[2] - r.position[0]) > .16f * R)
                    ++broad;
            // Do not bifurcate the deep, inward-facing S-return. Its
            // two sides have already converged into a single lobe.
            const auto end = (old.rows.back().position[1] - head) * (1.f / R);
            if (broad < 2 || (end.x < -1.f && end.z < -1.f))
                continue;
            auto half = [&](int side) {
                auto p = old;
                p.course = PlannedRibbon::Course::arch;
                for (U32 j = 0; j < p.rows.size(); ++j) {
                    const auto &v = old.rows[j].position;
                    const float t = float(j) / (p.rows.size() - 1);
                    const auto n = old.normals[j][1];
                    const float w = length(v[2] - v[0]);
                    const auto peak = v[1] - n * (.048f * w);
                    const auto a = side < 0 ? v[0] : peak;
                    const auto b = side < 0 ? peak : v[2];
                    const auto axis = unit(b - a);
                    const auto normal = unit(n - axis * dot(axis, n));
                    const float width = length(b - a);
                    const float crestward = smooth(((v[1].z - head.z) / R - .45f) / .40f);
                    const float gap = std::min(.047f * width, .006f * R);
                    const auto center = (a + b) * .5f + axis * (gap * side);
                    const float ridge = std::lerp(.105f, .158f, crestward);
                    const float relief = .035f * side * std::sin(2.f * pi * t);
                    for (int k = 0; k < 3; ++k) {
                        const float u = float(k - 1);
                        p.rows[j].position[k] = center + axis * (u * (.5f * width - .65f * gap)) +
                                                normal * (width * (ridge * (1.f - u * u) + relief));
                        p.normals[j][k] = unit(normal + axis * (.55f * u));
                    }
                }
                parameterize(p);
                return p;
            };
            auto a = half(-1), b = half(1);
            U32 bad{};
            if (certify(a, bad, true) != Fit::clear || certify(b, bad, true) != Fit::clear ||
                !c.admit(old.rows, 3, old.role, old.strand.feature, old.buried, false, id))
                continue;
            // Both children must clear. Snapshot the parent admission so
            // rollback cannot itself be rejected by a fresh fitting pass.
            const auto &card = emit.out.cards[id];
            const auto first = card.first_vertex;
            const auto original = std::span(emit.out.vertices).subspan(first, card.vertex_count);
            const std::vector colors(original.begin(), original.end());
            const auto signature = c.candidate;
            const bool crown = c.crown, lateral = c.lateral;
            auto faces = c.pending;
            auto hidden = emit.bindings[id].hidden;
            b.tile = card_v2_tile_for_lock(g.ctx, b.role, U32(emit.courses.size()));
            if (!accept_join(id, a, c.added() + 2))
                continue;
            if (!emit.emit_planned_ribbon(b)) {
                c.candidate = signature;
                c.crown = crown;
                c.lateral = lateral;
                c.pending = std::move(faces);
                std::copy(colors.begin(), colors.end(), emit.out.vertices.begin() + first);
                emit.bindings[id].hidden = std::move(hidden);
                commit_course(id, std::move(old));
            }
        }
    }

    // Find a coherent clump through a sequence of transverse sections.
    // A patch of the source can carry both an outward lip and an inward
    // return. Preserve the order of the sampled draft tangents in each
    // section, instead of taking a maximum height at a fixed azimuth.
    void drape_arch(PlannedRibbon &fit, const BundleSupport &support) const {
        const auto &path = fit.strand.path;
        const int last = int(path.size()) - 1;
        const int apex = int(std::ranges::max_element(path, {}, [](const auto &k) { return k.p.z; }) - path.begin());
        if (apex >= last)
            return;
        std::vector<Vec3f> target(last + 1), slope(last + 1);
        for (int j = 0; j <= last; ++j) {
            const auto &v = fit.rows[j].position;
            const auto p = v[1];
            const auto q = (p - head) * (1.f / R);
            const auto axis = unit(v[2] - v[0]);
            const auto t = unit(path[std::min(last, j + 1)].p - path[std::max(0, j - 1)].p);
            const auto n = unit(cross(axis, t));
            slope[j] = n;
            if (q.z < .31f || j == 0 || j == last)
                continue;
            const auto f = support.frame(p, t, n);
            const float arc = .5f * length(path[j + 1].p - path[j - 1].p);
            // The preceding station predicts the next sheet. Keep normal
            // and lateral residuals, with no change to the arc phase.
            const auto advance = (f.t - t * dot(t, f.t)) * std::min(arc, .13f * R);
            const auto predicted = p + target[j - 1] * .36f + advance * .80f;
            const auto normal = unit(n + f.n * .52f);
            float w = 0, tilt = 0, variance = 0;
            Vec3f sum{};
            const float width = length(v[2] - v[0]);
            const float outer = smooth((std::abs(q.y) - .23f) / .32f);
            const float strength = smooth((q.z - .32f) / .28f);
            for (int k = -2; k <= 2; ++k) {
                const float u = k * std::clamp(.22f * width, .019f * R, .044f * R);
                const auto base = predicted + axis * u;
                const auto hit =
                    ray_cast(src.mesh, src.exterior_bvh, base + normal * (.205f * R), normal * -1.f, .35f * R);
                if (!hit)
                    continue;
                const float h = dot(hit->position - base, normal);
                const float wt = smooth(1.f - std::abs(h) / (.194f * R)) / (1.f + .30f * k * k);
                sum = sum + (hit->position - axis * u - p) * wt;
                w += wt;
                tilt += u * h * wt;
                variance += u * u * wt;
            }
            if (w < .34f)
                continue;
            const float bank = std::clamp(tilt / std::max(variance, .0001f * R * R), -.83f, .83f);
            slope[j] = unit(normal - axis * bank);
            const auto delta = sum * (1.f / w);
            const float lift = dot(delta, normal);
            const auto change =
                delta - normal * lift + normal * std::clamp(lift, -.006f * R, (.015f + .085f * outer) * R);
            target[j] = change * (strength * (j < apex ? .12f : .59f));
        }
        for (int j = 1; j < last; ++j) {
            auto &row = fit.rows[j].position;
            const auto q = (row[1] - head) * (1.f / R);
            if (q.z < .34f)
                continue;
            const auto n = fit.normals[j][1];
            const auto axis = unit(row[2] - row[0]);
            const auto d = (target[j - 1] + target[j] * 3.f + target[j + 1]) * .20f;
            const auto s = unit(slope[j - 1] + slope[j] * 2.f + slope[j + 1]);
            const float bank = std::clamp(dot(s, axis), -.39f, .39f) * smooth((q.z - .34f) / .31f);
            const auto b = unit(axis - n * bank);
            const auto normal = unit(n + axis * bank);
            const float width = length(row[2] - row[0]);
            const auto top = row[1] + d;
            for (int k = 0; k < 3; ++k) {
                const float u = float(k - 1);
                row[k] = top + (b * (.5f * u) - normal * (.157f * u * u)) * width;
                fit.normals[j][k] = unit(normal + b * (.62f * u));
            }
        }
    }

    // Track exposed returns missed by the first set of bundles. Start at
    // the unsupported outer shoulder, then follow its connected sheet both
    // up towards the bank and down into the wave. Samples lie in 3-D and
    // can roll back under the preceding station.
    Path shoulder_lock(Vec3f shoulder, const BundleSupport &support, int side) const {
        const auto q = (shoulder - head) * (1.f / R);
        const float x = std::clamp(.58f * q.x, -.48f, .50f);
        const int ix = 80 + int(std::round(x * 60.f));
        const float y = crest.valley[ix] + .022f * side;
        const auto bank = head + Vec3f{x, y, .86f} * R;
        const auto root =
            outside(src, head + Vec3f{x, y, std::max(.73f, crest.surface(bank) - .125f)} * R, emit.margin + .021f * R);
        const auto out = unit(Vec3f{q.x - x, q.y - y, 0.f});
        const float reach = dot(shoulder - root, out);
        if (reach < .54f * R)
            return {};
        Path arc;
        Vec3f p = shoulder, t{0, 0, -1};
        for (int i = 0; i <= 22; ++i) {
            const float a = .5f * pi * i / 22.f;
            const auto cross_section = unit(out * std::cos(a) + Vec3f{0, 0, std::sin(a)});
            const auto along = unit(out * std::sin(a) - Vec3f{0, 0, std::cos(a)});
            const auto f = support.frame(p, unit(t + along), cross_section);
            const auto axis = unit(cross(along, cross_section));
            const auto expected = unit(along * .69f + f.t * .68f + t * .33f);
            const auto next = p - expected * (.068f * R);
            if (i) {
                float best = INFINITY;
                Vec3f chosen{};
                for (int k = -3; k <= 3; ++k) {
                    const auto seed = next + axis * (.021f * k * R);
                    const auto h = ray_cast(src.mesh, src.exterior_bvh, seed + cross_section * (.23f * R),
                                            cross_section * -1.f, .43f * R);
                    if (!h || (h->position.y - root.y) * side < .025f * R)
                        continue;
                    const auto delta = (h->position - next) * (1.f / R);
                    const float score = length(delta) - .43f * dot(delta, cross_section) + .003f * std::abs(k);
                    if (score < best && length(h->position - p) < .185f * R) {
                        best = score;
                        chosen = h->position;
                    }
                }
                if (!std::isfinite(best))
                    break;
                t = unit(p - chosen);
                p = chosen;
            }
            arc.push_back({p, unit(cross_section + f.n * .6f), {}, .064f * R});
            if (dot(p - root, out) < .19f * R || (i > 10 && t.z > .31f))
                break;
        }
        if (arc.size() < 8 || dot(p - root, out) > .66f * R || p.z < root.z + .075f * R)
            return {};
        std::reverse(arc.begin(), arc.end());
        Path trace;
        const auto rise = p.z - root.z;
        for (int k = 0; k < 8; ++k) {
            const float a = k * pi / 16.f;
            const auto delta =
                Vec3f{0, 0, rise * std::sin(a)} + Vec3f{p.x - root.x, p.y - root.y, 0} * (1.f - std::cos(a));
            trace.push_back({root + delta, unit(out * (-std::cos(a)) + Vec3f{0, 0, std::sin(a)}), {}, .04f * R});
        }
        trace.insert(trace.end(), arc.begin(), arc.end());
        p = shoulder;
        t = unit(shoulder - arc[arc.size() - 3].p);
        for (int k = 0; k < 16; ++k) {
            const auto f = support.frame(p, t, out);
            const auto next = p + unit(t + f.t + Vec3f{0, 0, -.65f}) * (.079f * R);
            const auto h = nearest_exterior(src, next, .125f * R, SurfaceFilter{out, -.10f});
            if (!h)
                break;
            const auto pos = blend(next, h->position, .80f);
            t = unit(pos - p);
            trace.push_back({pos, unit(out + f.n), {}, .06f * R});
            p = pos;
        }
        if (p.z > head.z + .06f * R)
            return {};
        for (int pass = 0; pass < 3; ++pass)
            fair(trace, .56f);
        auto rail = fair_lock(trace, 16);
        for (int i = 0; i <= 20; ++i) {
            const float a = i / 20.f;
            rail[i].width = R * (.026f + .053f * smooth(a / .32f)) * (1.f - .94f * smooth((a - .70f) / .30f));
            rail[i].p = outside(src, rail[i].p, emit.margin + .014f * R);
        }
        return rail;
    }

    // A folded lobe can be inside the vertical roof but still extend far
    // outside the profile seen from the temple. Intersect the mesh edges
    // with horizontal strips in the same transverse frames as the part.
    // Each half has an independent support function, including undercuts.
    struct ShoulderView {
        Vec3f across, up;
        std::array<std::array<float, 137>, 2> reach{};
        void edge(Vec3f a, Vec3f b) {
            float u = 100.f * dot(a, up), v = 100.f * dot(b, up);
            if (u > v) {
                std::swap(u, v);
                std::swap(a, b);
            }
            if (v < 20.f || u > 136.f || v <= u)
                return;
            const float x = dot(a, across), dx = (dot(b, across) - x) / (v - u);
            for (int k = std::max(20, int(std::ceil(u))); k <= std::min(136, int(v)); ++k) {
                const float y = x + dx * (k - u);
                auto &r = reach[y > 0.f][k];
                r = std::max(r, std::abs(y));
            }
        }
        Vec3f correction(Vec3f q, bool tight) const {
            const float h = dot(q, up) * 100.f, y = dot(q, across);
            if (h < 30.f || h > 117.f || std::abs(y) < .37f)
                return {};
            const auto &bank = reach[y > 0.f];
            // A shoulder may roll underneath another crest. Bound the
            // reach over one local section rather than projecting to the
            // higher of two conflicting slopes.
            const int i = int(std::round(h));
            if (bank[i] < .32f)
                return {};
            const float blend = smooth((h - 30.f) / 14.f) * smooth((117.f - h) / 11.f);
            // A compact support filter limits changes of slope across
            // sharp undercuts without bridging the original opening.
            const float slope = std::clamp((bank[i + 5] - bank[i - 5]) / .10f, -1.25f, 0.f);
            const float r = .5f * bank[i] + .25f * (bank[i - 1] + bank[i + 1]);
            const auto normal = across * std::copysign(1.f, y) - up * slope;
            const float error = std::abs(y) - r;
            if (tight && std::abs(across.x) > .40f && std::abs(q.y) > .40f && std::abs(q.x) > .16f &&
                across.x * y * q.x > 0.f) {
                const auto direction = Vec3f{std::copysign(1.5f, q.x), std::copysign(q.x > 0.f ? .05f : .19f, y), 0.f} -
                                       up * (.75f * slope);
                return direction * (-blend * std::max(0.f, error - .013f) / dot(normal, direction));
            }
            return normal * (-blend * std::max(0.f, error - (tight ? .009f : .019f)) / dot(normal, normal));
        }
    };

    void bind_shoulders(const std::array<PartView, 3> &part) {
        std::array<ShoulderView, 3> views;
        for (size_t i = 0; i < views.size(); ++i)
            views[i] = {part[i].across, part[i].up};
        for (const auto &tri : src.mesh.triangles) {
            const auto &v = src.mesh.vertices;
            if (std::max({v[tri[0]].z, v[tri[1]].z, v[tri[2]].z}) < head.z - .24f * R)
                continue;
            for (int i = 0; i < 3; ++i) {
                const auto a = (v[tri[i]] - head) * (1.f / R);
                const auto b = (v[tri[(i + 1) % 3]] - head) * (1.f / R);
                for (auto &view : views)
                    view.edge(a, b);
            }
        }
        auto &c = emit.clearance;
        // Distribute an overrun inside a span to its two stations. Sampling
        // only the vertices misses a long edge spanning a concave return.
        for (int iteration = 0; iteration < 8; ++iteration) {
            for (U32 id = 0; id < emit.courses.size(); ++id) {
                const auto &p = emit.courses[id];
                if (p.columns != 3 || p.strand.collar || p.strand.feature == FeatureKind::ahoge ||
                    sculpted(p.strand.feature))
                    continue;
                const int last = int(p.rows.size()) - 1;
                std::vector<std::array<Vec3f, 3>> move(last + 1);
                for (int j = 0; j < last; ++j) {
                    for (int k = 0; k < 3; ++k) {
                        const auto a = (p.rows[j].position[k] - head) * (1.f / R);
                        const auto b = (p.rows[j + 1].position[k] - head) * (1.f / R);
                        if (std::max(a.z, b.z) < .05f)
                            continue;
                        for (int u = 0; u <= 12; ++u) {
                            const float f = u / 12.f;
                            const auto q = blend(a, b, f);
                            for (const auto &view : views) {
                                const auto delta = view.correction(q, crest.shallow() > .5f);
                                if (length(delta) < .003f)
                                    continue;
                                for (int index : {j, j + 1}) {
                                    const auto d = delta * (index == j ? 1.f - f : f);
                                    if (length(d) > length(move[index][k]))
                                        move[index][k] = d;
                                }
                            }
                        }
                    }
                }
                auto fit = p;
                float change = 0.f;
                for (int j = 0; j <= last; ++j) {
                    const auto mid = (move[j][0] + move[j][1] + move[j][2]) * (1.f / 3.f);
                    for (int k = 0; k < 3; ++k) {
                        auto d = move[j][k] * .58f + mid * .22f +
                                 (move[std::max(0, j - 1)][k] + move[std::min(last, j + 1)][k]) * .10f;
                        const auto q = (p.rows[j].position[k] - head) * (1.f / R);
                        if (iteration < 5 && crest.shallow() > .5f) {
                            const float h = dot(q, views[1].up);
                            if (h > .31f && h < 1.10f && std::abs(q.y) > .50f && layer_rank(p.role) >= 2) {
                                const float gap = views[1].reach[q.y > 0.f][int(std::round(h * 100))] - std::abs(q.y);
                                const float outside = smooth((.175f - gap) / .095f) * smooth((h - .31f) / .13f);
                                if (gap > .014f && length(d) < .003f)
                                    d.y += std::copysign(outside * std::min(.021f, gap * .43f), q.y);
                            }
                            if (h > 1.05f && std::abs(q.y) < .50f) {
                                const float y = 80.f + q.y * 60.f;
                                const float notch = smooth(1.f - std::abs(y - part[1].valley) / 7.f);
                                d.z -= notch * std::clamp(h - part[1].height[part[1].valley] + .008f, 0.f, .009f);
                            }
                        }
                        if (iteration < 3 && crest.shallow() < .5f && q.z > 1.28f && std::abs(q.x) < .15f &&
                            std::abs(q.y) < .2f) {
                            const int ix = 80 + int(std::round(60.f * q.x));
                            const auto begin = crest.skin.begin() + ix * CrestSurface::n;
                            const float top = *std::max_element(begin + 67, begin + 94);
                            d.z += std::clamp(top - q.z - .012f, 0.f, .011f) * smooth((.15f - std::abs(q.x)) / .11f);
                        }
                        if (iteration < 3 && crest.shallow() < .5f && q.x < -.26f && q.z > 1.02f) {
                            float excess = 0.f;
                            for (const auto &view : part) {
                                const float key = 80.f + 60.f * dot(q, view.across);
                                if (key < 25.f || key > 135.f)
                                    continue;
                                const int ix = int(key);
                                const float top = std::lerp(view.height[ix], view.height[ix + 1], key - ix);
                                if (top > .93f)
                                    excess = std::max(excess, dot(q, view.up) - top);
                            }
                            d.z -= smooth((-q.x - .26f) / .30f) * std::clamp(excess - .030f, 0.f, .019f);
                        }
                        const float extent = length(d);
                        change = std::max(change, extent);
                        if (extent < .0001f)
                            continue;
                        fit.rows[j].position[k] = fit.rows[j].position[k] + d * (R * std::min(.95f, .061f / extent));
                    }
                }
                if (change < .004f || !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                    continue;
                const auto hits = c.added();
                if (crest.shallow() > .5f) {
                    const auto &occ = emit.occupancy;
                    for (int j = 0; j < last; ++j) {
                        auto &a = fit.rows[j], &b = fit.rows[j + 1];
                        bool valid = occ.clear(a, b, 3, layer_rank(p.role) < 2);
                        for (int k = 0; k < 2 && valid; ++k)
                            valid = !occ.intrudes(a.position[k], a.position[k + 1], b.position[k + 1]) &&
                                    !occ.intrudes(a.position[k], b.position[k + 1], b.position[k]);
                        if (!valid) {
                            a = p.rows[j];
                            b = p.rows[j + 1];
                        }
                    }
                }
                U32 bad{};
                if (iteration > 1 && change > .013f &&
                    (certify(fit, bad, true) != Fit::clear ||
                     !c.admit(fit.rows, 3, p.role, p.strand.feature, p.buried, false, id) || c.added() > hits + 18)) {
                    auto smooth_fit = p;
                    for (int j = 0; j <= last; ++j) {
                        Vec3f shift{};
                        for (int s = std::max(0, j - 2); s <= std::min(last, j + 2); ++s)
                            for (int k = 0; k < 3; ++k) {
                                const auto diff =
                                    (fit.rows[s].position[k] - p.rows[s].position[k]) * (1.f - .33f * std::abs(j - s));
                                if (length(diff) > length(shift))
                                    shift = diff;
                            }
                        for (int k = 0; k < 3; ++k)
                            smooth_fit.rows[j].position[k] = smooth_fit.rows[j].position[k] + shift * .65f;
                    }
                    if (accept_join(id, smooth_fit, hits + 17))
                        continue;
                }
                settle_change(id, fit, hits + 16, 6, .61f);
            }
            if (iteration == 1 || iteration == 4 || iteration == 6)
                separate_roof(true);
        }
        if (crest.shallow() > .5f) {
            separate_roof(true);
            space_banks();
            seat_returns(views);
            recover_front(views);
            finish_whorl();
            space_banks(true);
        }
    }

    // Re-seat the inner wings removed at contacts. Widen below the
    // visible part, following the settled normal, without bridging its lips.
    void finish_whorl() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.collar || sculpted(p.strand.feature) ||
                p.strand.feature == FeatureKind::ahoge || p.rows.front().position[1].z < head.z + .45f * R ||
                !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const U32 cost = c.added();
            auto fit = p;
            bool changed = false;
            const int last = int(p.rows.size()) - 1;
            const bool inner = layer_rank(p.role) < 2;
            for (int j = 0; j <= last; ++j) {
                auto &v = fit.rows[j].position;
                const auto q = (v[1] - head) * (1.f / R);
                const float weight =
                    smooth(((inner ? .51f : .86f) - std::hypot(q.x - .14f, q.y)) / .19f) * smooth((q.z - .80f) / .15f);
                if (weight < .01f)
                    continue;
                const float w = length(v[2] - v[0]) / R;
                if (inner) {
                    if (p.course == PlannedRibbon::Course::trench)
                        continue;
                    if (w >= .18f)
                        continue;
                    for (int k : {0, 2})
                        v[k] = blend(v[1], v[k], 1.f + weight * std::min(1.15f, .18f / w - 1.f));
                    changed = true;
                } else {
                    const auto base =
                        orient(p.strand.path[std::min(j + 1, last)].p - p.strand.path[std::max(0, j - 1)].p, q);
                    const auto b = unit(v[2] - v[0]);
                    if (dot(base.b, b) < .72f || std::abs(dot(b, base.n)) > .54f)
                        continue;
                    const float angle = std::copysign(.32f * weight, dot(b, base.n));
                    for (int k : {0, 2}) {
                        const auto d = v[k] - v[1];
                        const float a = dot(d, base.b), h = dot(d, base.n);
                        v[k] = v[k] + base.b * ((std::cos(angle) - 1.f) * a - std::sin(angle) * h) +
                               base.n * (std::sin(angle) * a + (std::cos(angle) - 1.f) * h);
                    }
                    changed = true;
                }
            }
            if (changed)
                settle_change(id, fit, cost + (inner ? 1 : 3), 5, .70f);
        }
        // Fit entire courses at a common clearance. At a shallow part
        // independent row displacements tend to fold the two sides of a
        // narrow seam together and expose the whorl through that seam.
        for (const auto &[id, position] : trench_profiles)
            seat_lining(id, position ? position : .030f);
    }

    // Turn the central return across the part to join its neighbours.
    // Search over the landing span before raising a whole course into
    // the arch. A wide course must clear every scalp triangle.
    void seat_lining(U32 id, float across) {
        auto &c = emit.clearance;
        const auto &p = emit.courses[id];
        if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
            return;
        const auto cost = c.added();
        for (float h : {.022f, .030f, .041f, .056f, .074f, .095f, .119f, .145f, .171f})
            for (float shift : {0.f, .022f, -.022f, .044f, -.044f})
                for (float half : {.124f, .113f, .102f, .092f}) {
                    const float angle = std::max(.395f, 4.23f * half);
                    auto fit = p;
                    for (size_t j = 0; j < fit.rows.size(); ++j) {
                        const float u = float(j) / (fit.rows.size() - 1);
                        for (int k = 0; k < 3; ++k) {
                            auto &n = fit.normals[j][k];
                            const auto q =
                                lining_surface(std::lerp(-angle, angle, u), across + shift + (k - 1) * half, true, n);
                            fit.rows[j].position[k] = q + n * (h * R);
                        }
                    }
                    if (accept_join(id, fit, cost + 110))
                        return;
                }
    }

    // At a fold there can be multiple distinct crests at the same
    // inclination. Retain every longitudinal bin and follow one lobe
    // in both directions from the most exposed part of its ridge.
    void recover_front(const std::array<ShoulderView, 3> &views) {
        const auto &front = views[1];
        ShoulderView now{front.across, front.up};
        for (const auto &p : emit.courses)
            for (int k = 0; k < 3; ++k)
                for (size_t j = 1; j < p.rows.size(); ++j)
                    now.edge((p.rows[j - 1].position[k] - head) * (1.f / R),
                             (p.rows[j].position[k] - head) * (1.f / R));
        auto &c = emit.clearance;
        // Give the lower turn room to move along X before moving it
        // outward, keeping its support in the other two projections.
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || layer_rank(p.role) < 2 || p.strand.collar || sculpted(p.strand.feature) ||
                p.strand.feature == FeatureKind::ahoge)
                continue;
            auto fit = p;
            bool changed = false;
            for (auto &row : fit.rows) {
                const auto q = (row.position[1] - head) * (1.f / R);
                const int j = int(std::round(dot(q, front.up) * 100.f));
                if (j < 24 || j > 69 || std::abs(q.y) < .85f || std::abs(q.x) > .5f)
                    continue;
                const int side = q.y > 0.f;
                const float outer = now.reach[side][j], gap = front.reach[side][j] - outer;
                const float d = smooth((j - 24.f) / 12.f) * smooth((69.f - j) / 8.f) *
                                smooth((std::abs(q.y) - outer + .105f) / .075f) * std::clamp(gap, .0f, .055f);
                if (d < .006f)
                    continue;
                const Vec3f shift{-std::copysign(1.75f * d, q.x), std::copysign(d, q.y), 0.f};
                for (int k = 0; k < 3; ++k)
                    row.position[k] = row.position[k] + shift * R;
                changed = true;
            }
            if (changed && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                settle_change(id, fit, c.added() + 3, 4, .68f);
        }
        refresh_contacts();
        for (int side : {-1, 1}) {
            if (emit.left() < 80)
                break;
            const int bank = side > 0;
            // Only add an independent lobe for a sustained deficit. A
            // single absent sample can be the interior of a real cleft.
            float loss = 0.f;
            for (int j = 45; j <= 105; ++j)
                loss += std::max(0.f, front.reach[bank][j] - now.reach[bank][j]);
            if (loss < 1.27f)
                continue;
            struct Cell {
                float r{};
                Vec3f q{};
            };
            std::array<std::array<Cell, 53>, 37> ring{};
            for (auto v : src.mesh.vertices) {
                const auto q = (v - head) * (1.f / R);
                if (q.y * side < .10f || std::abs(q.x) > .78f || q.z < -.44f)
                    continue;
                const int i = int(std::round(std::atan2(q.y * side, q.z) * 20.f));
                const int k = 26 + int(std::round(q.x / .03f));
                if (i < 3 || i > 36)
                    continue;
                auto &cell = ring[i][k];
                const float r = std::hypot(q.y, q.z);
                if (r > cell.r)
                    cell = {r, q};
            }
            std::vector<std::pair<float, std::pair<int, int>>> peaks;
            for (int i = 9; i <= 26; ++i)
                for (int k = 2; k <= 50; ++k) {
                    const auto &s = ring[i][k];
                    const int j = int(std::round(100.f * dot(s.q, front.up)));
                    if (j < 43 || j > 106 || !s.r)
                        continue;
                    const float gap = s.q.y * side - now.reach[bank][j];
                    if (gap > .026f && s.r >= ring[i][k - 1].r && s.r >= ring[i][k + 1].r)
                        peaks.push_back({gap, {i, k}});
                }
            std::sort(peaks.rbegin(), peaks.rend());
            std::vector<Vec3f> tried;
            for (const auto &peak : peaks) {
                const auto [i, k] = peak.second;
                const auto origin = ring[i][k].q;
                if (std::ranges::any_of(tried, [&](Vec3f p) { return length(p - origin) < .045f; }))
                    continue;
                tried.push_back(origin);
                std::array<Vec3f, 37> path{};
                path[i] = origin;
                for (int sign : {-1, 1}) {
                    Vec3f t{};
                    for (int j = i + sign; j >= 3 && j <= 36; j += sign) {
                        const auto prev = path[j - sign];
                        float best = -INFINITY;
                        for (const auto &s : ring[j]) {
                            const auto delta = s.q - prev;
                            if (!s.r || length(delta) > .245f)
                                continue;
                            const float score = s.r - .47f * length(delta) - .48f * length(delta - t);
                            if (score > best) {
                                best = score;
                                path[j] = s.q;
                            }
                        }
                        if (!std::isfinite(best))
                            break;
                        t = blend(t, path[j] - prev, .74f);
                    }
                }
                Path trace;
                for (auto q : path)
                    if (length(q) > .1f)
                        trace.push_back({head + q * R, unit(q), {}, .044f * R});
                if (trace.size() < 16)
                    continue;
                for (int it = 0; it < 3; ++it)
                    fair(trace, .48f);
                auto rail = fair_lock(trace, 16);
                for (int j = 0; j <= 20; ++j) {
                    const float f = j * .05f;
                    const auto q = rail[j].p - head;
                    const int h = int(std::round(dot(q, front.up) * 100.f / R));
                    const float inset = h >= 36 && h <= 110
                                            ? std::clamp(std::abs(q.y) / R - front.reach[bank][h] + .015f, 0.f, .034f)
                                            : 0.f;
                    rail[j].p.y -= side * R * inset;
                    rail[j].p = outside(src, rail[j].p + unit(q) * (.006f * R), emit.margin + .014f * R);
                    rail[j].width = R * (.023f + .021f * smooth(f / .22f)) * (1.f - .94f * smooth((f - .77f) / .23f));
                }
                if (sculpt_lock(rail, false, AH_CARD_LAYER_BODY, side) ||
                    sculpt_lock(rail, false, AH_CARD_LAYER_BREAKUP, side)) {
                    separate_courses({U32(emit.courses.size() - 1)});
                    break;
                }
            }
        }
    }

    void space_banks(bool preserve = false) {
        auto &c = emit.clearance;
        for (int pass = 0; pass < 3; ++pass) {
            for (U32 id = 0; id < emit.courses.size(); ++id) {
                const auto &p = emit.courses[id];
                if (p.columns != 3 || p.strand.collar || sculpted(p.strand.feature) ||
                    p.strand.feature == FeatureKind::ahoge || p.rows.front().position[1].z < head.z + .42f * R ||
                    !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                    continue;
                const U32 hits = c.added();
                if (hits < 3 || (preserve && (p.course == PlannedRibbon::Course::trench || layer_rank(p.role) >= 2)))
                    continue;
                auto fit = p;
                if (trim_contact(id, fit, hits, pass == 0 ? .195f : .135f))
                    continue;
                fit = p;
                if (separate_local(fit, layer_rank(p.role) < 2, id, true))
                    accept_join(id, fit, hits - 1);
            }
        }
    }

    // Near a rolled undercut a local step along the support normal can
    // collide with the mouth of the same curl. Try sliding a continuous
    // section along the other surface directions, testing the entire strip.
    void seat_returns(const std::array<ShoulderView, 3> &views) {
        auto &c = emit.clearance;
        struct Miss {
            float score{}, worst{}, at{};
            Vec3f axis{}, up{};
        };
        auto evaluate = [&](const PlannedRibbon &p) {
            Miss m;
            for (int j = 1; j < int(p.rows.size()); ++j)
                for (int k = 0; k < 3; ++k) {
                    const auto a = (p.rows[j - 1].position[k] - head) * (1.f / R);
                    const auto b = (p.rows[j].position[k] - head) * (1.f / R);
                    if (std::max(a.z, b.z) < .12f)
                        continue;
                    for (int l = 0; l < 8; ++l) {
                        const auto q = blend(a, b, .125f * l);
                        for (auto &view : views) {
                            const float h = dot(q, view.up), y = dot(q, view.across);
                            if (h < .40f || h > 1.09f || std::abs(y) < .34f)
                                continue;
                            const int ix = int(std::round(100.f * h));
                            const auto &bank = view.reach[y > 0.f];
                            const float gap = std::abs(y) - bank[ix] - .012f;
                            if (gap <= 0.f)
                                continue;
                            m.score += gap * gap;
                            if (gap > m.worst) {
                                m.worst = gap;
                                m.at = j - 1 + .125f * l;
                                m.axis = view.across * std::copysign(1.f, y);
                                m.up = view.up;
                            }
                        }
                    }
                }
            return m;
        };
        // Restore the leading edge of the front projection with a
        // translation towards the source, subject to both oblique views.
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || layer_rank(p.role) < 2 || p.strand.collar || sculpted(p.strand.feature) ||
                p.strand.feature == FeatureKind::ahoge)
                continue;
            const auto initial = evaluate(p);
            if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const auto hits = c.added();
            for (auto shift : {1.65f, .75f, .0f, -.72f}) {
                auto fit = p;
                float biggest = 0.f;
                for (int j = 1; j < int(fit.rows.size()); ++j) {
                    auto &v = fit.rows[j].position;
                    const auto q = (v[1] - head) * (1.f / R);
                    const float h = dot(q, views[1].up);
                    if (h < .28f || h > 1.09f || std::abs(q.y) < .43f)
                        continue;
                    const float gap = views[1].reach[q.y > 0.f][int(std::round(h * 100.f))] - std::abs(q.y);
                    const float d = smooth((.19f - gap) / .09f) * smooth((h - .28f) / .16f) *
                                    std::clamp(gap * .70f - .003f, 0.f, .068f);
                    biggest = std::max(biggest, d);
                    for (int k = 0; k < 3; ++k)
                        v[k] = v[k] + Vec3f{shift * d, std::copysign(d, q.y), 0.f} * R;
                }
                if (biggest < .014f)
                    break;
                const auto m = evaluate(fit);
                if (m.score <= initial.score + .001f && accept_join(id, fit, hits + 5))
                    break;
            }
        }
        for (int pass = 0; pass < 4; ++pass) {
            for (U32 id = 0; id < emit.courses.size(); ++id) {
                const auto &p = emit.courses[id];
                if (p.columns != 3 || p.strand.collar || sculpted(p.strand.feature) ||
                    p.strand.feature == FeatureKind::ahoge)
                    continue;
                const auto start = evaluate(p);
                if (start.score < .0012f || start.worst < .014f ||
                    !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                    continue;
                const U32 cost = c.added();
                auto best = p;
                float score = start.score;
                const auto x = Vec3f{std::copysign(1.f, start.axis.x), 0, 0};
                const auto y = Vec3f{0, std::copysign(1.f, start.axis.y), 0};
                for (auto n : {start.axis, start.axis + start.up, start.up, x, y, x - y * .31f, y - x * .31f,
                               x + y * .22f + start.up * .44f}) {
                    if (score < start.score * .045f)
                        break;
                    for (float scale : {1.f, .52f, .30f}) {
                        for (float trim : {0.f, .26f}) {
                            auto fit = p;
                            const auto shift = unit(n) * (-scale * R * std::clamp(1.3f * start.worst, .036f, .112f));
                            for (int j = 0; j < int(fit.rows.size()); ++j) {
                                const float t = smooth((4.7f - std::abs(j - start.at)) / 3.5f);
                                if (!t)
                                    continue;
                                auto &v = fit.rows[j].position;
                                for (int k : {0, 2})
                                    v[k] = blend(v[k], v[1], t * trim);
                                for (int k = 0; k < 3; ++k)
                                    v[k] = v[k] + shift * t;
                            }
                            U32 bad{};
                            if (certify(fit, bad, (layer_rank(p.role) < 2 || p.fitted_lock()) && g.banks.inferred) !=
                                Fit::clear)
                                continue;
                            const auto error = evaluate(fit);
                            if (error.score >= score || !emit.occupancy.accepts(fit) ||
                                !c.admit(fit.rows, 3, p.role, p.strand.feature, p.buried, false, id) ||
                                c.added() > cost + 8)
                                continue;
                            best = std::move(fit);
                            score = error.score;
                        }
                    }
                }
                if (score < start.score)
                    accept_join(id, best, cost + 8);
            }
        }
    }

    // Bank the outer three-rail sections about their own longitudinal
    // tangent. The transverse gradient of the source picks the high wing.
    // Carry the choice through local minima rather than flipping a strip
    // each time a probe straddles the next groove.
    void bank_ridges() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.collar || p.strand.feature == FeatureKind::ahoge ||
                sculpted(p.strand.feature) || p.rows.size() < 4)
                continue;
            const bool inner = layer_rank(p.role) < 2;
            auto fit = p;
            const int last = int(p.rows.size()) - 1;
            float tilt = 0.f, exposure = 0.f;
            for (int j = 0; j <= last; ++j) {
                const auto &v = p.rows[j].position;
                const auto q = (v[1] - head) * (1.f / R);
                if (q.z < .78f)
                    continue;
                const auto t = p.strand.path[std::min(last, j + 1)].p - p.strand.path[std::max(0, j - 1)].p;
                const auto base = orient(t, q);
                const auto b = unit(v[2] - v[0]);
                if (dot(base.b, b) < .45f)
                    continue;
                const auto probe = [&](float sign) {
                    const auto a = v[1] + base.b * (sign * .045f * R) + base.n * (.145f * R);
                    const auto h = ray_cast(src.mesh, src.exterior_bvh, a, base.n * -1.f, .30f * R);
                    return h ? .145f - h->distance / R : 0.f;
                };
                tilt += .66f * dot(b, base.n) + std::clamp((probe(1.f) - probe(-1.f)) * 7.f, -.63f, .63f);
                exposure += 1.f;
            }
            if (!exposure || !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const U32 hits = c.added();
            for (int j = 0; j <= last; ++j) {
                auto &v = fit.rows[j].position;
                const auto q = (v[1] - head) * (1.f / R);
                const float high = smooth((q.z - .70f) / .24f);
                if (!high)
                    continue;
                const auto t = p.strand.path[std::min(last, j + 1)].p - p.strand.path[std::max(0, j - 1)].p;
                const auto base = orient(t, q);
                const auto axis = unit(v[2] - v[0]);
                const float width = length(v[2] - v[0]);
                if (inner) {
                    const float bed = smooth((.90f - std::hypot(q.x, q.y)) / .44f);
                    for (int k : {0, 2})
                        v[k] = blend(v[1], v[k], 1.f + .21f * bed * high);
                    continue;
                }
                if (dot(base.b, axis) < .42f)
                    continue;
                const float angle = std::copysign(.755f + .08f * std::min(1.f, std::abs(tilt) / exposure), tilt);
                const auto target = base.b * std::cos(angle) + base.n * std::sin(angle);
                const auto b = unit(blend(axis, target, high * .94f));
                const auto normal = unit(cross(b, base.t));
                const float w = std::lerp(width, std::min(width, .096f * R), high);
                const auto ridge = v[1] + base.n * (.002f * high * R);
                for (int k = 0; k < 3; ++k) {
                    const float u = float(k - 1);
                    v[k] = blend(v[k], ridge + (b * (.5f * u) - normal * (.155f * u * u)) * w, high);
                    fit.normals[j][k] = unit(blend(fit.normals[j][k], normal + b * (.59f * u), high));
                }
            }
            settle_change(id, fit, hits + (inner ? 4 : 11), 5, .70f);
        }
    }

    // A turn can prevent a whole ribbon from rolling in one step. In
    // that case pull the two wings towards the spine along the existing
    // facets. This keeps their handedness and leaves the lip in place.
    void trim_crest_spans() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (layer_rank(p.role) < 2 || p.columns != 3 || p.strand.collar || sculpted(p.strand.feature) ||
                p.strand.feature == FeatureKind::ahoge)
                continue;
            auto fit = p;
            bool changed = false;
            for (auto &row : fit.rows) {
                auto &v = row.position;
                const float w = length(v[2] - v[0]) / R;
                const float z = (v[1].z - head.z) / R;
                if (z < .71f || w <= .098f)
                    continue;
                const float scale = std::lerp(1.f, .098f / w, smooth((z - .71f) / .23f));
                for (int k : {0, 2})
                    v[k] = blend(v[1], v[k], scale);
                changed = true;
            }
            if (changed && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                settle_change(id, fit, c.added() + 2, 5, .67f);
        }
    }

    // Blend a narrow rolled crest into its much wider return. Bound
    // changes of span and curvature at that join. The upper surface of a
    // suspended curl is measured independently of its dark underside.
    void ease_wave_transitions() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || layer_rank(p.role) < 2 || p.strand.collar || sculpted(p.strand.feature) ||
                p.strand.feature == FeatureKind::ahoge)
                continue;
            const int last = int(p.rows.size()) - 1;
            auto fit = p;
            bool changed = false;
            std::vector<float> drop(last + 1);
            for (int j = 1; j + 2 < last; ++j) {
                auto &v = fit.rows[j].position;
                const auto q = (v[1] - head) * (1.f / R);
                if (q.z < .46f || q.x < .48f)
                    continue;
                const auto &path = p.strand.path;
                const auto a = path[j].p - path[j - 1].p, b = path[j + 1].p - path[j].p;
                const auto turn = unit(b) - unit(a);
                auto shift = turn * (std::min(length(a), length(b)) * .17f * smooth((length(turn) - .51f) / .19f));
                const float width = length(v[2] - v[0]);
                const auto &next = p.rows[j + 1].position;
                const float span = std::min(.72f * length(next[2] - next[0]), width * 1.46f);
                if (q.z > 1.13f)
                    shift = {};
                if (q.z <= 1.13f && span > width && span > .083f * R) {
                    for (int k : {0, 2})
                        v[k] = blend(v[1], v[k], span / width);
                    changed = true;
                }
                if (q.x > .50f && q.x < 1.00f && q.z > 1.01f && std::abs(q.y) < .24f && crest.shallow() < .5f) {
                    float high = 0.f;
                    for (int u = -20; u <= 20; ++u) {
                        const auto base = head + Vec3f{q.x, .026f * u, 1.85f} * R;
                        const auto h = ray_cast(src.mesh, src.exterior_bvh, base, {0, 0, -1}, .94f * R);
                        if (h)
                            high = std::max(high, (h->position.z - head.z) / R);
                    }
                    if (high > .93f)
                        drop[j] = std::clamp(q.z - high - .038f, 0.f, p.role == AH_CARD_LAYER_BREAKUP ? .048f : .026f);
                }
                if (length(shift) > .001f * R) {
                    changed = true;
                    for (int k = 0; k < 3; ++k)
                        v[k] = v[k] + shift;
                }
            }
            const bool patch = *std::max_element(drop.begin(), drop.end()) > .01f;
            if (patch) {
                changed = true;
                for (int j = 0; j <= last; ++j) {
                    float z = 0.f;
                    for (int u = 0; u <= last; ++u)
                        z = std::max(z, drop[u] * smooth((7.f - std::abs(j - u)) * .25f));
                    for (int k = 0; k < 3; ++k) {
                        if (p.role == AH_CARD_LAYER_BREAKUP)
                            fit.rows[j].position[k] = p.rows[j].position[k];
                        fit.rows[j].position[k].z -= R * z;
                    }
                }
            }
            if (changed && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id)) {
                settle_change(id, fit, c.added() + (patch ? 54 : 6), 5, .68f);
            }
        }
    }

    // A folded shoulder is multi-valued over the scalp. Compare lateral
    // support in vertical sections of the *settled volume*. Move all
    // neighbouring layers with one smooth displacement so a wide returning
    // lock does not have to cross the one above it to reach the lobe.
    void fit_bank_volume() {
        constexpr int nx = 39, nz = 23;
        struct Bin {
            float shell{}, cards{};
        };
        std::array<std::array<Bin, nx * nz>, 2> support{};
        auto record = [&](Vec3f v, bool shell) {
            const auto q = (v - head) * (1.f / R);
            const int i = int(std::round(q.x * 16)) + nx / 2;
            const int j = int(std::round(q.z * 20)) - 4;
            if (i < 0 || i >= nx || j < 0 || j >= nz)
                return;
            auto &b = support[q.y > 0][j * nx + i];
            auto &h = shell ? b.shell : b.cards;
            h = std::max(h, std::abs(q.y));
        };
        for (auto p : src.mesh.vertices)
            record(p, true);
        for (const auto &p : emit.courses)
            for (U32 j = 1; j < p.rows.size(); ++j)
                for (int col = 0; col < 3; ++col)
                    for (int k = 0; k <= 6; ++k)
                        record(blend(p.rows[j - 1].position[col], p.rows[j].position[col], k / 6.f), false);
        std::vector<U32> moved;
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.collar || p.strand.feature == FeatureKind::ahoge ||
                sculpted(p.strand.feature))
                continue;
            auto fit = p;
            float largest = 0;
            for (U32 j = 1; j + 1 < p.rows.size(); ++j) {
                for (int col = 0; col < 3; ++col) {
                    auto &v = fit.rows[j].position;
                    const auto q = (v[col] - head) * (1.f / R);
                    if (q.z < .23f || q.z > 1.26f || std::abs(q.y) < .38f || std::abs(q.x) > 1.08f)
                        continue;
                    const auto &grid = support[q.y > 0];
                    const float x = q.x * 16 + nx / 2, z = q.z * 20 - 4;
                    float delta = 0, weight = 0;
                    for (int b = std::max(0, int(z) - 2); b <= std::min(nz - 1, int(z) + 3); ++b)
                        for (int a = std::max(0, int(x) - 3); a <= std::min(nx - 1, int(x) + 4); ++a) {
                            float h = 0, card = 0;
                            for (int k = std::max(0, b - 1); k <= std::min(nz - 1, b + 1); ++k)
                                for (int i = std::max(0, a - 1); i <= std::min(nx - 1, a + 1); ++i) {
                                    const auto &u = grid[k * nx + i];
                                    h = std::max(h, u.shell);
                                    card = std::max(card, u.cards);
                                }
                            if (h < .37f || card < .35f)
                                continue;
                            const float w = std::exp(-.17f * (a - x) * (a - x) - .34f * (b - z) * (b - z));
                            const float outside = smooth((std::abs(q.y) - card + .39f) / .30f);
                            delta += w * outside * std::clamp(h - card + .022f, 0.f, .21f);
                            weight += w;
                        }
                    const float f = smooth((q.z - .23f) / .22f) * smooth((1.26f - q.z) / .22f) *
                                    smooth((std::abs(q.y) - .38f) / .23f);
                    const float move = 1.43f * f * delta / std::max(weight, .01f);
                    largest = std::max(largest, move);
                    v[col].y += std::copysign(move * R, q.y);
                }
            }
            if (largest <= .006f || !c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const auto cost = c.added();
            settle_change(id, fit, cost + 4, 6, .74f);
            moved.push_back(id);
        }
        separate_courses(moved);
    }

    // A rolled lip can end on the crest when its original guide vanishes
    // into an overhang. Follow the end on the same exterior lobe before
    // re-sampling the taper, keeping the buried launch and first turn.
    void carry_lip(U32 id, const BundleSupport &support) {
        const auto &p = emit.courses[id];
        if (p.columns != 3 || p.role != AH_CARD_LAYER_BODY || p.paired || p.recessed)
            return;
        const int last = int(p.rows.size()) - 1;
        if (last < 5)
            return;
        auto tip = p.strand.path.back().p;
        auto q = (tip - head) * (1.f / R);
        if (q.z < .92f || q.x < .10f || std::abs(q.y) < .35f)
            return;
        auto &c = emit.clearance;
        if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
            return;
        const auto contacts = c.added();
        const int start = last * 3 / 5;
        Path route;
        for (int j = start; j <= last; ++j)
            route.push_back({p.rows[j].position[1], p.normals[j][1], {}, 0});
        const float side = std::copysign(1.f, q.y);
        auto t = unit(tip - route[route.size() - 4].p);
        if (side * t.y < .24f)
            return;
        for (int k = 0; k < 16; ++k) {
            const auto n = unit(Vec3f{.18f * q.x, q.y, q.z - .35f});
            const auto down = unit(Vec3f{0.f, side * (q.z - .35f), -std::abs(q.y)});
            const auto frame = support.frame(tip, unit(t + down), n);
            const auto next = tip + unit(t * .72f + down * 1.5f + frame.t * .36f) * (.070f * R);
            const auto lateral = unit(cross(down, n));
            float best = INFINITY;
            Vec3f hit{};
            for (int u = -3; u <= 3; ++u) {
                const auto probe = next + n * (.23f * R) + lateral * (.022f * R * u);
                const auto h = ray_cast(src.mesh, src.exterior_bvh, probe, n * -1.f, .46f * R);
                if (!h || length(h->position - tip) > .205f * R || dot(h->position - tip, down) < .013f * R)
                    continue;
                const auto d = (h->position - next) * (1.f / R);
                const float score = length(d) - .63f * dot(d, n);
                if (score < best) {
                    hit = h->position + n * (.009f * R);
                    best = score;
                }
            }
            if (!std::isfinite(best))
                break;
            t = unit(hit - tip);
            tip = hit;
            route.push_back({tip, n, {}, 0});
            q = (tip - head) * (1.f / R);
            if (q.z < .80f)
                break;
        }
        if (route.size() < size_t(last - start + 5))
            return;
        for (int k = 0; k < 3; ++k)
            fair(route, .62f);
        auto rail = resample(route, stations(route), last - start + 1);
        auto fit = p;
        const auto &row0 = p.rows[start].position;
        auto previous = orient(rail[1].p - rail[0].p, p.normals[start][1]);
        for (int j = start + 1; j <= last; ++j) {
            const int u = j - start;
            const auto tangent = unit(rail[std::min(last - start, u + 1)].p - rail[u - 1].p);
            const auto b = orient(tangent, blend(transport_section(previous.n, previous.t, tangent), rail[u].n, .43f));
            const float w =
                .5f * length(row0[2] - row0[0]) * (1.f - .93f * smooth((float(u) / (last - start) - .68f) / .32f));
            // Keep the exposed face of the lip clear of the inward return.
            const float lip = smooth((rail[u].p.z - head.z - R * .95f) / (.24f * R));
            const auto crestward = Vec3f{.049f * lip, 0, 0} * (R * smooth(u * .4f));
            for (int k = 0; k < 3; ++k) {
                const float x = float(k - 1);
                fit.rows[j].position[k] = rail[u].p + crestward + (b.b * x - b.n * (.32f * x * x)) * w;
                fit.normals[j][k] = unit(b.n + b.b * (.6f * x));
            }
            previous = b;
        }
        settle_change(id, fit, contacts + 18, 5, .75f);
    }

    void roll_shoulders(const BundleSupport &support) {
        auto &c = emit.clearance;
        std::vector<U32> group;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.course != PlannedRibbon::Course::arch || p.paired || p.recessed)
                continue;
            if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            auto fit = p;
            drape_arch(fit, support);
            settle_change(id, fit, c.added(), 5, .68f);
            group.push_back(id);
        }
        // Bin the support of each bank in a fan of horizontal directions.
        // Retain the actual support point, including longitudinal offsets.
        constexpr int views = 9, levels = 13;
        struct Rib {
            Vec3f p{};
            float reach{}, current{};
        };
        std::array<std::array<Rib, levels>, views * 2> ribs{};
        std::array<Vec3f, views * 2> rays{};
        for (int i = 0; i < views * 2; ++i) {
            const float a = (i % views - 4) * .18f;
            rays[i] = {std::sin(a), std::cos(a) * (i < views ? -1.f : 1.f), 0};
        }
        auto measure = [&](Vec3f p, bool source) {
            const auto q = (p - head) * (1.f / R);
            if (q.z < .413f || q.z > 1.09f || std::abs(q.y) < .41f)
                return;
            const int k = int(std::round((q.z - .45f) * 20.f));
            if (k < 0 || k >= levels)
                return;
            const int base = q.y > 0.f ? views : 0;
            for (int i = base; i < base + views; ++i) {
                auto &rib = ribs[i][k];
                const float d = dot(q, rays[i]);
                if (source && d > rib.reach) {
                    rib.p = p;
                    rib.reach = d;
                } else if (!source)
                    rib.current = std::max(rib.current, d);
            }
        };
        for (auto p : src.mesh.vertices)
            measure(p, true);
        auto record = [&](const PlannedRibbon &p) {
            for (U32 j = 1; j < p.rows.size(); ++j)
                for (int k = 0; k < 3; ++k)
                    for (int a = 0; a <= 6; ++a)
                        measure(blend(p.rows[j - 1].position[k], p.rows[j].position[k], a / 6.f), false);
        };
        for (const auto &p : emit.courses)
            record(p);
        refresh_contacts();
        c.crossing_limit = .114f;
        std::vector<Vec3f> tried;
        // A second addition before re-seating this bank would use stale
        // support and contact data over the same shoulder.
        for (int attempt = 0; attempt < 46 && emit.left() >= 80; ++attempt) {
            Vec3f seed{};
            float worst = .045f;
            for (const auto &view : ribs)
                for (const auto &rib : view) {
                    const float gap = rib.reach - rib.current;
                    if (gap <= worst ||
                        std::ranges::any_of(tried, [&](Vec3f p) { return length(p - rib.p) < .095f * R; }))
                        continue;
                    worst = gap;
                    seed = rib.p;
                }
            if (worst <= .045f)
                break;
            tried.push_back(seed);
            const int side = seed.y < head.y ? -1 : 1;
            auto rail = shoulder_lock(seed, support, side);
            if (rail.empty())
                continue;
            if (sculpt_lock(rail, false, AH_CARD_LAYER_BODY, side) ||
                sculpt_lock(rail, false, AH_CARD_LAYER_BREAKUP, side)) {
                group.push_back(U32(emit.courses.size() - 1));
                break;
            }
        }
        separate_courses(group);
    }

    // Taper the width correction into each long wave. A narrow high crest
    // can continue into a wider S-bend without a step in its two wings.
    void shape_shoulders() {
        const float shallow = crest.shallow();
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.collar || p.strand.feature == FeatureKind::ahoge)
                continue;
            const bool inner = layer_rank(p.role) < 2;
            const float limit = R * (inner ? .175f : .128f);
            const float trim = inner ? .10f * (1.f - shallow) : .38f;
            auto fit = p;
            bool changed = false;
            for (U32 j = 1; j + 1 < p.rows.size(); ++j) {
                auto &v = fit.rows[j].position;
                const auto mid = (v[0] + v[2]) * .5f;
                const float width = length(v[2] - v[0]);
                const float z = (mid.z - head.z) / R;
                const float high = shallow > .5f ? smooth((z - .77f) / .25f) : smooth((z - .66f) / .29f);
                if (high <= 0.f || width < .063f * R)
                    continue;
                const float amount = high * std::min(trim, std::max(0.f, 1.f - limit / width));
                const auto normal = p.normals[j][1];
                const float lift = inner ? .0f
                                         : high * std::clamp(.155f * (1.f - amount) * width - dot(v[1] - mid, normal),
                                                             -.012f * R, .019f * R);
                if (amount < .001f && std::abs(lift) < .001f * R)
                    continue;
                v[0] = blend(v[0], mid, amount) - normal * (.70f * lift);
                v[1] = v[1] + normal * (.30f * lift);
                v[2] = blend(v[2], mid, amount) - normal * (.70f * lift);
                changed = true;
            }
            if (changed && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                settle_change(id, fit, c.added(), 5, .74f);
        }
    }

    void fair_bends() {
        if (crest.bounds.empty() && flow.tail_ties.empty())
            return;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (sculpted(p.strand.feature) || p.role != AH_CARD_LAYER_BODY || p.strand.collar)
                continue;
            auto fit = p;
            bool changed = false;
            for (U32 j = 1; j + 2 < p.rows.size(); ++j) {
                const auto &a = p.rows[j - 1].position, &b = p.rows[j].position, &d = p.rows[j + 1].position;
                if (b[1].z > head.z + (crest.arched ? 1.52f : 1.04f) * R || b[1].z < head.z - 1.1f * R)
                    continue;
                const float twist = dot(unit(b[1] - a[1]), unit(d[1] - b[1]));
                const float w = length(b[2] - b[0]), wa = length(a[2] - a[0]), wd = length(d[2] - d[0]);
                if (twist > .86f && w > .61f * std::max(wa, wd) && w < 1.59f * std::min(wa, wd))
                    continue;
                for (int k = 0; k < 3; ++k)
                    fit.rows[j].position[k] = blend(b[k], blend(a[k], d[k], .5f), .48f);
                changed = true;
            }
            auto &c = emit.clearance;
            if (changed && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                settle_change(id, fit, c.added() + 1, 4, .65f);
        }
    }

    // Reserve the relief of the mounted plait. A loose temple lock is
    // allowed to run beside it, but a transverse lock must pass underneath.
    void seat_crossings() {
        struct Lobe {
            Vec3f point, tangent, normal;
            float radius;
        };
        std::vector<Lobe> lobes;
        for (const auto &p : emit.courses) {
            if (p.strand.feature != FeatureKind::braid_lobe || p.strand.plait != invalid_id)
                continue;
            for (U32 j = 1; j + 1 < p.rows.size(); ++j) {
                const auto &row = p.rows[j].position;
                const auto d = p.rows[j + 1].position[1] - p.rows[j - 1].position[1];
                lobes.push_back(
                    {row[1], unit(d), dome_normal(src.cranial, row[1]), .5f * length(row[2] - row[0]) + .052f * R});
            }
        }
        if (lobes.empty())
            return;
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (layer_rank(p.role) < 2 || p.paired || sculpted(p.strand.feature) || p.strand.collar)
                continue;
            auto fit = p;
            bool changed = false;
            for (U32 j = 0; j < p.rows.size(); ++j) {
                auto &row = fit.rows[j].position;

                float recess = 0.f;
                Vec3f n{};
                for (const auto &k : lobes) {
                    const auto d = row[1] - k.point;
                    const float depth = dot(d, k.normal);
                    if (depth < -.045f * R || depth > .24f * R)
                        continue;
                    const float gap = length(d - k.normal * depth);
                    const float w = smooth((k.radius + .085f * R - gap) / (.102f * R));
                    const float push = w * std::min(.15f * R, depth + .071f * R);
                    if (push > recess) {
                        recess = push;
                        n = k.normal;
                    }
                }
                if (recess < .003f * R)
                    continue;
                for (int k = 0; k < 3; ++k)
                    row[k] = outside(src, row[k] - n * recess, emit.margin + .009f * R);
                changed = true;
            }
            if (changed && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                settle_change(id, fit, c.added(), 4, .68f);
        }
    }

    // Follow the end of a rolled cheek lock where the source turns forward
    // almost horizontally. A vertical station fit stops at the bend and can
    // discard the entire return. Keep the launch and the long shank fixed.
    void return_cheek_tips(const BrowRim &rim) {
        if (compact || flow.has_updo_bun || gathered_sides || !flow.tail_ties.empty() ||
            blade_profiles.empty() || !rim.cupped())
            return;
        for (float sign : {-1.f, 1.f}) {
            std::vector<U32> nearby;
            for (U32 i = 0; i < emit.courses.size(); ++i) {
                const auto &p = emit.courses[i];
                if (p.role != AH_CARD_LAYER_BODY || p.strand.feature != FeatureKind::cheek_petal ||
                    p.columns != 3 || p.rows.size() < 17)
                    continue;
                const auto tip = (p.rows.back().position[1] - head) * (1.f / R);
                if (tip.z < -2.31f && tip.y * sign > .30f && tip.y * sign < .94f && tip.x > .13f)
                    nearby.push_back(i);
            }
            if (nearby.size() < 2)
                continue;
            std::ranges::sort(nearby, {}, [&](U32 i) { return emit.courses[i].rows.back().position[1].z; });
            const auto tip = scroll_centers(emit.courses[nearby.front()]).back();
            std::vector<float> reach, levels, lateral;
            for (auto v : src.mesh.vertices) {
                const auto q = (v - head) * (1.f / R);
                if (q.x < tip.x - .09f || q.x > tip.x + .57f || std::abs(q.z - tip.z) > .16f ||
                    std::abs(q.y - tip.y) > .37f)
                    continue;
                reach.push_back(q.x);
                levels.push_back(q.z);
                lateral.push_back(q.y * sign);
            }
            if (reach.size() < 60 || quantile(reach, .80f, tip.x) < tip.x + .20f)
                continue;
            for (size_t lane = 0; lane < std::min<size_t>(3, nearby.size()); ++lane) {
                const auto id = nearby[lane];
                const auto &p = emit.courses[id];
                const auto path = scroll_centers(p);
                const int end = int(path.size()) - 1, root = end - 6;
                const auto goal = Vec3f{quantile(reach, lane == 2 ? .67f : .95f, tip.x),
                                        sign * quantile(lateral, lane == 0 ? .20f : lane == 1 ? .83f : .46f, .6f),
                                        quantile(levels, lane == 0 ? .30f : lane == 1 ? .56f : .76f, tip.z)};
                if (std::abs(goal.z - path.back().z) > .22f)
                    continue;
                for (float strength : {1.f, .85f, .68f}) {
                    auto fit = p;
                    auto curve = path;
                    const auto apex = blend(path.back(), goal, strength);
                    const auto start = path[root], elbow = path[root + 3];
                    const auto a = start + (elbow - start) * 1.22f;
                    const auto b = Vec3f{elbow.x, std::lerp(elbow.y, apex.y, .22f),
                                         std::min(path.back().z, apex.z) - .095f};
                    for (int j = 1; j <= 6; ++j) {
                        const float u = j / 6.f;
                        curve[root + j] = blend(blend(blend(start, a, u), blend(a, b, u), u),
                                                blend(blend(a, b, u), blend(b, apex, u), u), u);
                    }
                    const auto frames = wave_frames(p, curve, end, .21f, .17f);
                    for (int j = root; j <= end; ++j) {
                        const float t = (j - root) / 6.f;
                        // The final fan lies across the curl, rather than along Z.
                        auto f = frames[j];
                        auto axis = perpendicular(f.t, {0, 1, 0});
                        if (dot(f.b, axis) < 0.f)
                            axis = axis * -1.f;
                        f.b = unit(blend(f.b, axis, smooth(t)));
                        const float width = (.153f + .045f * t) * (1.f - .87f * smooth((t - .70f) / .30f));
                        scroll_section(fit, j, f, curve[j], width, 0.f);
                    }
                    if (accept_join(id, fit, 75, true))
                        break;
                }
            }
        }
    }

    // A rear course crossing the centre at the height of a parting can
    // present a bright edge directly under the arch. Follow its root bank
    // down the far side of the cranium until the overlap is behind the wall.
    void recess_arch_back() {
        if (!crest.arched || !g.banks.inferred || compact)
            return;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            auto &p = emit.courses[id];
            // A rear lock can inherit the arch tag when its broad root is
            // split. Only exclude actual front lips and their inset courses.
            if (p.columns != 3 || p.role != AH_CARD_LAYER_BODY || p.strand.feature != FeatureKind::sheet ||
                curtain_lips.contains(id) || p.support_tier || p.strand.collar)
                continue;
            const auto path = scroll_centers(p);
            if (path.front().z < .78f || path.front().x > -.12f || path.back().z > 0.f ||
                !std::ranges::any_of(path, [](Vec3f q) {
                    return q.x < -.63f && std::abs(q.y) < .065f && q.z < .73f && q.z > .30f;
                }))
                continue;
            p.behind_arch = true;
            auto &c = emit.clearance;
            if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const auto hits = c.added();
            // Let the return descend along the posterior surface as it
            // moves aside. A translation in XY lifts the rear wall above
            // the crown silhouette when seen from an elevated orbit.
            for (float offset : {.22f, .24f, .20f, .17f}) {
                auto fit = p;
                const float sign = std::copysign(1.f, path.front().y);
                for (int j = 0; j < int(path.size()); ++j) {
                    const auto q = path[j];
                    const float sweep = smooth((.87f - q.z) / .34f) * smooth((q.z + .14f) / .55f);
                    const Vec3f shift{-.083f, sign * offset, -.15f};
                    for (int k = 0; k < 3; ++k)
                        fit.rows[j].position[k] = p.rows[j].position[k] + shift * (R * sweep);
                }
                if (accept_join(id, fit, hits + 3, true))
                    break;
            }
        }
    }

    // Fit the last five sections as a rounded, swept cap. Measure against
    // the widest part of this lock, not the narrower pitch at the brow.
    void finish_cups(const BrowRim &rim) {
        if (!rim.cupped() || !flow.has_updo_bun || e.axes.empty() || compact)
            return;
        const float side = std::copysign(1.f, flow.updo_gather.y - head.y);
        for (const auto &profile : blade_profiles) {
            const auto id = profile.id;
            const auto &p = emit.courses[id];
            if (p.role != AH_CARD_LAYER_BODY || p.rows.size() != 21)
                continue;
            const auto path = scroll_centers(p);
            if (path.back().x < .9f || std::abs(path[16].y) > .83f)
                continue;
            if (std::abs(path.back().z - rim.height) > .14f)
                continue;
            float peak = 0.f;
            for (const auto &row : p.rows)
                peak = std::max(peak, length(row.position[2] - row.position[0]) / R);
            const float hook = std::clamp(side * (path.back().y - path[15].y), 0.f, .23f);
            auto &c = emit.clearance;
            if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            const auto hits = c.added();
            for (float amount : {1.f, .64f, .34f, 0.f}) {
                auto fit = p;
                fit.petal = true;
                auto curve = path;
                for (int j = 8; j <= 20; ++j) {
                    const float t = (j - 8) / 12.f;
                    // Hold the belly on the inside of the chord. Release the
                    // lateral sweep at the same time as the sagittal return.
                    const float sag = (.029f + .10f * hook) * std::sin(pi * t);
                    curve[j].y += side * amount * (.038f * smooth((t - .55f) / .45f) - sag);
                }
                const auto frames = wave_frames(p, curve, 20, .037f, .036f);
                for (int j = 8; j <= 20; ++j) {
                    const auto &v = p.rows[j].position;
                    const float old = length(v[2] - v[0]) / R;
                    const float cap = .226f + .048f * smooth(hook / .16f);
                    const float fade = smooth((j - 15.7f) / 4.3f);
                    const float width = peak * std::lerp(.798f, cap, fade * fade);
                    scroll_section(fit, j, frames[j], curve[j], std::lerp(old, width, smooth((j - 13.f) / 3.f)), 0.f);
                }
                if (amount > 0.f)
                    seat_blade(fit, {}, .48f);
                if (accept_join(id, fit, hits + 24, true))
                    break;
            }
        }
    }

    // Carry the tip frame around the small return at the bottom of the cup.
    // Do this after seating the three rails so a near-facing edge cannot
    // spread the cap back out to its full shoulder width.
    void round_cup_ends(const BrowRim &rim) {
        if (!rim.cupped())
            return;
        const float sign = std::copysign(1.f, flow.updo_gather.y - head.y);
        for (const auto &profile : blade_profiles) {
            const auto id = profile.id;
            const auto &p = emit.courses[id];
            if (p.role != AH_CARD_LAYER_BODY || p.rows.size() != 21)
                continue;
            const auto path = scroll_centers(p);
            if (std::abs(path.back().z - rim.height) > .14f || std::abs(path[16].y) > .83f)
                continue;
            auto curve = path;
            float peak = 0.f;
            for (const auto &row : p.rows)
                peak = std::max(peak, length(row.position[2] - row.position[0]));
            std::vector<float> scale(21, 1.f);
            for (int j = 16; j <= 20; ++j) {
                const auto &v = p.rows[j].position;
                const float t = (j - 15.6f) / 4.4f;
                curve[j] = path[j] + Vec3f{-.006f, .018f * sign, 0} * (t * t);
                const float cap = std::lerp(.80f, .246f, smooth(t) * smooth(t));
                scale[j] = std::min(1.f, peak * cap / length(v[2] - v[0]));
            }
            auto fit = p;
            const auto basis = wave_frames(p, curve, 20, .037f, .036f);
            bend_course(fit, path, curve, basis, scale);
            auto &c = emit.clearance;
            if (c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                accept_join(id, fit, c.added() + 7, true);
        }
    }

    // Reuse the two cropped under-locks rooted in the dimple. Follow the
    // anterior surface through the intervals on either side of the short
    // outer C. Stop at a source opening rather than bridging the face.
    void sweep_brow_returns() {
        const float sign = std::copysign(1.f, flow.updo_gather.y - head.y);
        float high = -INFINITY, low = -INFINITY;
        for (const auto &blade : blade_profiles) {
            const auto &p = emit.courses[blade.id];
            if (p.role != AH_CARD_LAYER_BODY || p.rows.size() != 21)
                continue;
            const auto mid = scroll_centers(p)[16];
            const float y = sign * mid.y;
            if (y > high) {
                low = high;
                high = y;
            } else
                low = std::max(low, y);
        }
        const float pitch = high - low;
        if (!(pitch > .27f && pitch < .68f))
            return;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &base = emit.courses[id];
            if (base.strand.feature != FeatureKind::bang || base.role != AH_CARD_LAYER_BASE ||
                base.columns != 3 || base.rows.size() != 21 || base.support_tier)
                continue;
            const auto path = scroll_centers(base);
            if (path.front().z < .86f || std::abs(path.back().z) > .20f || path.back().x < 1.1f)
                continue;
            const bool flank = sign * path.back().y > high;
            const float lane = flank ? high + .41f * pitch : std::lerp(low, high, .56f);
            const float width = std::clamp((flank ? .64f : .57f) * pitch, .18f, .285f);
            // Trace each lock to the local rim at a progressively more
            // lateral tip. The terminal samples turn back into the forehead.
            for (int trial = 0; trial < 15; ++trial) {
                const float slide = (trial % 3 - 1) * .036f;
                const float stop = (flank ? -.70f : -.43f) + (trial / 3) * .105f;
                auto fit = base;
                fit.course = PlannedRibbon::Course::blade;
                fit.role = AH_CARD_LAYER_LINING;
                fit.tile = card_v2_tile_for_lock(g.ctx, fit.role, id);
                fit.support_tier = 1;
                fit.buried = fit.petal = true;
                auto curve = path;
                for (int j = 8; j <= 20; ++j) {
                    const float u = float(j - 7) / 13.f;
                    auto &q = curve[j];
                    q.z = std::lerp(path[7].z, stop, .40f * u + .60f * u * u);
                    const float release = smooth((u - .65f) / .35f);
                    q.y = std::lerp(path[7].y, sign * (lane + slide), smooth(u / .82f)) +
                          sign * (.29f * pitch * release - .038f * std::sin(pi * u));
                    std::vector<float> hits;
                    for (int k = -3; k <= 3; ++k) {
                        const float x = front(q.y + k * .14f * width, q.z);
                        if (x > .89f)
                            hits.push_back(x);
                    }
                    const float d = quantile(hits, .52f, curve[j - 1].x);
                    q.x = std::lerp(q.x, d - .031f - .055f * release * release, smooth(u / .42f));
                }
                for (int it = 0; it < 4; ++it)
                    curve = wave_spline(curve);
                const auto frame = wave_frames(base, curve, 20, .088f, .078f);
                for (int j = 0; j <= 20; ++j) {
                    const auto &v = base.rows[j].position;
                    const float t = float(j) / 20.f;
                    const float fill = 1.f + (flank ? .14f : .26f) * smooth((.58f - curve[j].z) / .56f);
                    const float w = width * fill * (1.f - .102f * (trial / 3)) *
                        (1.f - .18f * smooth((t - .69f) / .13f) - .58f * smooth((t - .82f) / .18f));
                    scroll_section(fit, j, frame[j], curve[j],
                                   std::lerp(length(v[2] - v[0]) / R, w, smooth((t - .34f) / .28f)), 0.f);
                }
                // Seat the dimple lining below the outer cap, fading the inset
                // out before the swept, source-fitted brow.
                for (int j = 1; j <= 20; ++j) {
                    auto &row = fit.rows[j].position;
                    const auto q = ((row[0] + row[1] + row[2]) * (1.f / 3.f) - head) * (1.f / R);
                    const float inset = .030f * smooth(j / 4.f) * smooth((q.z - .52f) / .38f);
                    const auto shift = unit(q) * (inset * R);
                    for (int k = 0; k < 3; ++k)
                        row[k] = row[k] - shift;
                }
                if (!accept_join(id, fit, 85u, true))
                    continue;
                auto &card = emit.out.cards[id];
                card.layer_role = emit.courses[id].role;
                card.tile_index = emit.courses[id].tile;
                card.tip_archetype = AH_CARD_V2_TIP_UNOBSERVED;
                break;
            }
        }
    }

    // The carrier pairs are already interleaved. Sculpt their exposed
    // knuckles together after the rest of the groom has taken its seats.
    // Each sector shares its border and waist with the next sector.
    void scallop_plait() {
        for (const auto &[id, turns] : plait_lobes) {
            const auto &p = emit.courses[id];
            const int end = int(p.rows.size() - 1);
            auto fit = p;
            for (int j = 0; j <= end; ++j) {
                const float u = float(j * turns) / end;
                const float f = u - std::floor(u);
                const float belly = std::sin(pi * std::pow(f, 1.14f));
                auto &v = fit.rows[j].position;
                // Read the ply radius from the two sector edges. All three
                // rails follow the local azimuth, preserving the V at the join.
                const float radius = std::hypot(v[2].x - v[0].x, v[2].y - v[0].y);
                const float relief = .148f * belly - .062f * (1.f - belly);
                for (int k = 0; k < 3; ++k)
                    v[k] = v[k] + fit.normals[j][k] * (radius * relief);
            }
            U32 bad{};
            auto &c = emit.clearance;
            if (certify(fit, bad, true) != Fit::clear || !emit.occupancy.accepts(fit) ||
                !c.admit(fit.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                continue;
            parameterize(fit);
            for (int j = 0; j <= end; ++j)
                fit.strand.path[j].braid = p.strand.path[j].braid;
            commit_course(id, std::move(fit));
        }
    }

    // The bulk ellipsoid misses the outermost turns of an asymmetric bun.
    // Rank parallel returns by how much of the original mesh lies just
    // beyond them. Remove covered samples after each accepted turn.
    void return_coils() {
        Vec3f center{};
        int count = 0;
        std::vector<U32> arcs;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.strand.feature != FeatureKind::updo_coil || p.role != AH_CARD_LAYER_BODY)
                continue;
            arcs.push_back(id);
            for (const auto &row : p.rows) {
                center = center + row.position[1];
                ++count;
            }
        }
        if (count == 0)
            return;
        center = center * (1.f / count);
        std::vector<Vec3f> samples;
        for (auto v : src.mesh.vertices) {
            const auto d = (v - center) * (1.f / R);
            if (d.z < -.73f || length(d) > 1.25f || length(d) < .50f)
                continue;
            if (!std::isfinite(emit.seat(v, .055f * R).distance))
                samples.push_back(v);
        }
        struct Turn {
            PlannedRibbon strip;
            std::vector<std::pair<size_t, float>> hits;
        };
        std::vector<Turn> candidates;
        for (auto id : arcs) {
            for (float lift : {.114f, .155f, .197f, .085f}) {
                auto arc = emit.courses[id];
                for (auto &row : arc.rows) {
                    const auto shift = unit(row.position[1] - center) * (lift * R);
                    for (int k = 0; k < 3; ++k)
                        row.position[k] = row.position[k] + shift;
                    row.color = e.tint(row.position[1]);
                }
                U32 bad{};
                if (certify(arc, bad, true) != Fit::clear)
                    continue;
                auto &candidate = candidates.emplace_back();
                for (size_t n = 0; n < samples.size(); ++n) {
                    float distance = .09f * R;
                    for (const auto &row : arc.rows) {
                        const auto &a = row.position;
                        const auto dq = samples[n] - a[1];
                        if (dot(dq, dq) > .115f * R * R)
                            continue;
                        for (int k : {0, 2}) {
                            const auto edge = a[k] - a[1];
                            const float u = std::clamp(dot(dq, edge) / std::max(1e-10f, dot(edge, edge)), 0.f, 1.f);
                            distance = std::min(distance, length(dq - edge * u));
                        }
                    }
                    if (distance < .09f * R)
                        candidate.hits.emplace_back(n, smooth(1.f - distance / (.09f * R)));
                }
                parameterize(arc);
                candidate.strip = std::move(arc);
            }
        }
        std::vector<float> covered(samples.size());
        const auto gain = [&](const Turn &turn) {
            float value = 0.f;
            for (const auto &[i, weight] : turn.hits)
                value += std::max(0.f, weight - covered[i]);
            return value;
        };
        while (!candidates.empty() && emit.courses.size() < 430 && emit.left() >= 64) {
            auto best = std::ranges::max_element(candidates, {}, gain);
            if (gain(*best) < 2.f)
                break;
            auto &arc = best->strip;
            arc.tile = card_v2_tile_for_lock(g.ctx, arc.role, U32(emit.courses.size()));
            if (emit.emit_planned_ribbon(arc))
                for (const auto &[i, weight] : best->hits)
                    covered[i] = std::max(covered[i], std::min(1.f, weight * 2.2f));
            candidates.erase(best);
        }
    }

    // Accumulate source-to-card distances on the *settled* surfaces. A
    // closest-point pull in the reverse direction alone would seat a coil
    // inside its own shell and never see a neighbouring loose outer turn.
    void conform_gather_returns() {
        auto &c = emit.clearance;
        RibbonSurface ribbons(emit);
        SourceAnalysis surface{};
        surface.mesh = std::move(ribbons.mesh);
        surface.exterior_bvh = std::move(ribbons.bvh);
        struct Pull {
            Vec3f delta{};
            float weight{};
        };
        std::vector<std::vector<Pull>> samples(emit.courses.size());
        const auto project = [&](Vec3f q) {
            const auto hit = nearest_exterior(surface, q, .225f * R);
            if (!hit)
                return;
            const auto face = U32(hit->ref.face);
            const auto id = c.faces[face].owner;
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.collar || p.fitted_lock() || layer_rank(p.role) < 2)
                return;
            const auto kind = p.strand.feature;
            const bool coil = kind == FeatureKind::updo_coil;
            const bool tassel = kind == FeatureKind::braid_lobe && p.strand.plait >= 0 &&
                                p.rows.front().position[1].z < head.z - 2.45f * R;
            const bool loose = (kind == FeatureKind::posterior || kind == FeatureKind::sheet ||
                                kind == FeatureKind::cheek_petal) && p.role == AH_CARD_LAYER_BREAKUP &&
                               p.rows.back().position[1].z < head.z - .88f * R;
            if (!coil && !tassel && !loose)
                return;
            const float row = float((face - emit.out.cards[id].first_index / 3) / 4) + .5f;
            if (samples[id].empty())
                samples[id].resize(p.rows.size());
            // A softly saturated error weight lets the sparse ends move
            // while retaining the nearby supporting surface.
            const float gain = .065f + std::pow(std::min(1.f, hit->distance / (.08f * R)), 2.4f);
            for (int j = 0; j < int(p.rows.size()); ++j) {
                const float t = (j - row) / 1.82f;
                const float w = gain * std::exp(-.5f * t * t);
                auto &a = samples[id][j];
                a.delta = a.delta + (q - hit->position) * w;
                a.weight += w;
            }
        };
        for (auto v : src.mesh.vertices)
            project(v);
        for (const auto &f : src.mesh.triangles)
            project((src.mesh.vertices[f[0]] + src.mesh.vertices[f[1]] + src.mesh.vertices[f[2]]) * (1.f / 3.f));

        refresh_contacts();
        for (U32 id = 0; id < samples.size(); ++id) {
            if (samples[id].empty() || c.touched >= .109f * c.faces.size())
                continue;
            const auto &p = emit.courses[id];
            const int end = int(p.rows.size()) - 1;
            const auto kind = p.strand.feature;
            const bool coil = kind == FeatureKind::updo_coil, tassel = kind == FeatureKind::braid_lobe;
            const bool sculpt = coil || tassel;
            std::vector<Vec3f> shift;
            for (int j = 0; j <= end; ++j) {
                const auto &a = samples[id][j];
                const auto delta = a.delta * (1.f / (.40f + a.weight));
                const float limit = sculpt ? .055f : .112f;
                const float step = std::min(1.f, limit * R / std::max(.001f * R, length(delta)));
                shift.push_back(delta * (step * smooth(4.f * j / end) * (coil ? .78f : 1.f)));
            }
            for (int pass = 0; pass < 4; ++pass) {
                const auto prev = shift;
                for (int j = 1; j < end; ++j)
                    shift[j] = (prev[j - 1] + prev[j] * 2.f + prev[j + 1]) * .25f;
            }
            if (!c.admit(p.rows, 3, p.role, kind, p.buried, false, id))
                continue;
            const auto initial = c.added();
            for (float fraction : {1.f, .58f}) {
                auto fit = p;
                for (int j = 1; j <= end; ++j) {
                    auto &v = fit.rows[j].position;
                    const auto center = (v[0] + v[1] + v[2]) * (1.f / 3.f);
                    const float open = (tassel ? .28f : coil ? 0.f : .089f) * smooth(3.8f * j / end);
                    for (int k = 0; k < 3; ++k)
                        v[k] = v[k] + (shift[j] + (v[k] - center) * open) * fraction;
                }
                if (!sculpt) {
                    if (accept_join(id, fit, initial + 5))
                        break;
                    continue;
                }
                U32 bad{};
                if (certify(fit, bad, true) != Fit::clear || !emit.occupancy.accepts(fit) ||
                    !c.admit(fit.rows, 3, p.role, kind, p.buried, false, id) || c.added() > initial + 10)
                    continue;
                // Same topology, pin, braid phase and longitudinal texture
                // coordinate. Only the exposed geometry moves.
                const auto arc = fit.arc;
                parameterize(fit);
                fit.arc = arc;
                for (int j = 0; j <= end; ++j)
                    fit.strand.path[j].braid = p.strand.path[j].braid;
                commit_course(id, std::move(fit));
                break;
            }
            if ((id + 1) % 16 == 0)
                refresh_contacts();
        }
    }

    void close_gather() {
        if (compact || !flow.has_updo_bun || e.axes.empty())
            return;
        // Seat the cheek launch on the temple side of the crossing. Keep
        // the lower S and its free end exactly where the guide placed them.
        const float side = std::copysign(1.f, flow.updo_gather.y - head.y);
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.strand.feature != FeatureKind::cheek_petal || p.role != AH_CARD_LAYER_BODY ||
                p.columns != 3 || p.rows.size() < 6)
                continue;
            const auto q = scroll_centers(p);
            if (q[0].z < .30f || q[0].z > .66f || q[0].y * side < .43f || q[0].x < .65f ||
                q.back().z > -.85f)
                continue;
            for (float shift : {.044f, .052f, .036f}) {
                auto fit = p;
                for (int j = 0; j < 4; ++j)
                    for (int k = 0; k < 3; ++k)
                        fit.rows[j].position[k].y += side * shift * R * smooth(1.f - j / 4.f);
                if (accept_join(id, fit, std::nullopt, true))
                    break;
            }
        }
        // Spread the existing gather-side lining over the shoulder while
        // keeping both ends seated. Radial projection preserves scalp clearance.
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.role != AH_CARD_LAYER_LINING || p.strand.feature != FeatureKind::sheet || p.columns != 3)
                continue;
            const auto path = scroll_centers(p);
            if (path.front().z < .96f || path.front().y * side < .018f || path.back().x > -.73f ||
                side * path.back().y < .19f || side * path.back().y > .45f)
                continue;
            for (float shift : {.143f, .118f, .085f}) {
                auto fit = p;
                for (int j = 0; j < int(path.size()); ++j) {
                    const float t = smooth(1.f - std::abs(path[j].x + .34f) / .45f);
                    auto &row = fit.rows[j].position;
                    for (int k = 0; k < 3; ++k) {
                        auto q = (row[k] - head) * (1.f / R);
                        const float r = length(q);
                        q.y += t * (shift * side + .32f * (q.y - path[j].y));
                        row[k] = outside(src, head + unit(q) * (R * r), emit.margin + .003f * R);
                    }
                }
                if (accept_join(id, fit, 68, true))
                    break;
            }
        }
        refresh_contacts();
        emit.clearance.crossing_limit = .1105f;
        emit.foundation_budget = budget(g.ctx) * 34 / 100;
        for (const auto &core : plait_cores)
            if (emit.courses.size() < 430)
                emit.emit_planned_ribbon(core);
        return_coils();
        conform_gather_returns();
    }

    void tuck_gather_sheets() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            // A transverse temple return under the plait can emerge at
            // the junction. Seat its belly in the shell, keeping both
            // joins stationary and leaving the descending plies outside.
            if (p.columns == 3 && p.role == AH_CARD_LAYER_BODY && p.strand.feature == FeatureKind::sheet) {
                const auto path = scroll_centers(p);
                const auto a = path.front(), b = path.back();
                if (a.x > .35f && a.x < .80f && a.z > .15f && a.z < .45f && std::abs(a.y) > .60f &&
                    b.x < 0.f && std::abs(b.y) > 1.1f && a.y * b.y > 0.f) {
                    auto support = p;
                    for (U32 j = 1; j + 1 < path.size(); ++j) {
                        const float f = std::sin(pi * j / (path.size() - 1));
                        const auto d = Vec3f{.019f, std::copysign(.077f, b.y), .031f} * (R * f * f);
                        for (int k = 0; k < 3; ++k)
                            support.rows[j].position[k] = outside(src, p.rows[j].position[k] - d, emit.margin);
                    }
                    settle_change(id, support, U32(-1), 2, .65f);
                }
                continue;
            }

        }
    }

    // The wrap can push previously separated undercoat wings back into
    // one another. Trim only the contacting edge, after the braid is seated.
    void separate_gather_support() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (p.columns != 3 || p.strand.collar || p.paired || p.strand.feature != FeatureKind::sheet ||
                (layer_rank(p.role) >= 2 && !p.recessed))
                continue;
            if (c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id) && c.added() >= 4) {
                auto fit = p;
                trim_contact(id, fit, c.added(), .18f);
            }
        }
    }

    void finish_wind_tips() {
        if (flow.has_updo_bun || !flow.tail_ties.empty() || !crest.bounds.empty())
            return;
        // Find an elevated, nearly level free end swept out behind the
        // ear. Shorter returns below it form the rest of the same fan.
        for (float side : {-1.f, 1.f}) {
            auto right = emit.occupancy.crown.right;
            right.y *= side;
            const auto high = [&](const PlannedRibbon &p) {
                const auto a = (p.rows.front().position[1] - head) * (1.f / R);
                const auto b = (p.rows.back().position[1] - head) * (1.f / R);
                return a.z > .0f && b.z > -.15f && std::abs(b.z - a.z) < .36f && b.x < -.8f &&
                       dot(b, right) > 2.35f && dot(b - a, right) > .46f;
            };
            if (!std::ranges::any_of(emit.courses, high))
                continue;
            for (U32 id = 0; id < emit.courses.size(); ++id) {
                const auto &p = emit.courses[id];
                const auto root = p.rows.front().position[1];
                const auto q = (root - head) * (1.f / R);
                if (q.z < -.5f || q.z > .6f || q.y * side < 1.f || sculpted(p.strand.feature) || p.paired)
                    continue;
                // A short forward return seen edge-on can leave only its
                // middle showing beyond the temple. Tuck it into the bank.
                const auto tip = (p.rows.back().position[1] - head) * (1.f / R);
                const bool edge_on = q.x > .35f && q.z > 0.f && tip.z > -.85f &&
                                     std::abs(dot(tip - q, emit.occupancy.crown.right)) < .19f;
                if (edge_on) {
                    auto fit = p;
                    fit.wind_tip = true;
                    for (U32 j = 0; j < p.rows.size(); ++j) {
                        const float t = float(j) / (p.rows.size() - 1);
                        auto &v = fit.rows[j].position;
                        for (int k : {0, 2})
                            v[k] = blend(v[1], v[k], .78f - .48f * smooth(t));
                        for (int k = 0; k < 3; ++k)
                            v[k].y -= side * R * (.34f - .28f * smooth(t));
                    }
                    auto &c = emit.clearance;
                    if (c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                        settle_change(id, fit, c.added() + 8, 5, .82f);
                    continue;
                }
                float reach = 0.f;
                for (const auto &row : p.rows)
                    reach = std::max(reach, dot(row.position[1] - head, right) / R);
                if (reach < 2.15f || reach - dot(q, right) < .36f)
                    continue;
                // Neighbouring wisps can be detached together. Seat the
                // prefix on a substantial interior lock, never on its twin.
                const bool lifted = high(p);
                Vec3f shift{};
                if (lifted) {
                    float best = .64f * R;
                    for (const auto &carrier : emit.courses) {
                        if (layer_rank(carrier.role) < 2 || high(carrier))
                            continue;
                        for (const auto &row : carrier.rows) {
                            const auto &v = row.position;
                            const auto d = v[1] - root;
                            if (dot(v[1] - head, right) < 1.78f * R && length(v[2] - v[0]) > .086f * R &&
                                length(d) < best) {
                                shift = d;
                                best = length(d);
                            }
                        }
                    }
                }
                auto fit = p;
                for (U32 j = 0; j < p.rows.size(); ++j) {
                    auto &v = fit.rows[j].position;
                    const float t = float(j) / (p.rows.size() - 1);
                    const float lateral = dot(v[1] - head, right) / R;
                    const float fan = smooth((lateral - 1.64f) / .80f);
                    const float envelope = lifted ? .84f : 1.f - .83f * fan;
                    const float width = length(v[2] - v[0]) / R;
                    const float limit = std::lerp(lifted ? .115f : .126f, .007f, smooth((t - .22f) / .78f));
                    const float scale = std::min({1.f, envelope, limit / std::max(width, .001f)});
                    for (int k : {0, 2})
                        v[k] = blend(v[1], v[k], scale);
                    // Stagger the lower turns by their measured departure
                    // angle. Coincident return bends otherwise read as one
                    // square end even when every individual tip is narrow.
                    const float fall = smooth((q.x + 1.04f) / .76f);
                    const auto bend = Vec3f{0.f, -side * (.09f + .15f * fall), -.40f * fall};
                    const auto offset = lifted ? shift * (1.f - smooth(t / .87f)) : bend * (fan * t * R);
                    for (int k = 0; k < 3; ++k)
                        v[k] = v[k] + offset;
                }
                fit.wind_tip = true;
                auto &c = emit.clearance;
                if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                    continue;
                const auto allowance = c.added() + 5;
                if (lifted) {
                    settle_change(id, fit, allowance + 7, 4, .87f);
                } else if (!accept_join(id, fit, allowance)) {
                    // Keep the taper if the outer bend touches a neighbour.
                    for (U32 j = 0; j < p.rows.size(); ++j) {
                        auto &v = fit.rows[j].position;
                        const auto delta = p.rows[j].position[1] - v[1];
                        for (int k = 0; k < 3; ++k)
                            v[k] = v[k] + delta;
                    }
                    settle_change(id, fit, allowance, 3, .76f);
                }
            }
        }
    }

    void finish_silhouette() {
        auto &c = emit.clearance;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            const auto &p = emit.courses[id];
            if (sculpted(p.strand.feature) || p.paired)
                continue;
            auto fit = p;
            const int last = int(p.rows.size()) - 1;
            bool changed = false;
            std::vector<float> scale(last + 1, 1.f);
            for (int i = 0; i <= last; ++i) {
                const auto &v = p.rows[i].position;
                const auto d = p.rows[std::min(i + 1, last)].position[1] - p.rows[std::max(i - 1, 0)].position[1];
                scale[i] = emit.occupancy.supported_width(v[1], v[2] - v[0], d);
                const auto q = (v[1] - head) * (1.f / R);
                // A short highlight lock may start on an isolated surface
                // filament. Roll its root into the supported shoulder.
                if (crest.bounds.empty() && crest.thickness() > .22f && !flow.has_updo_bun && flow.tail_ties.empty() &&
                    std::abs(q.y) > 1.62f && q.z > -.68f && p.rows.front().position[1].z < head.z + .49f * R &&
                    p.rows.back().position[1].z > head.z - 1.1f * R) {
                    const float sink = .17f * smooth((std::abs(q.y) - 1.62f) / .32f) * smooth((q.z + .68f) / .69f);
                    for (int k = 0; k < 3; ++k)
                        fit.rows[i].position[k].y -= R * std::copysign(sink, q.y);
                    changed |= sink > .001f;
                }
            }
            for (int i = 0; i <= last; ++i) {
                auto &v = fit.rows[i].position;
                float f = scale[i];
                if (flow.has_updo_bun && layer_rank(p.role) < 2) {
                    const auto q = (v[1] - head) * (1.f / R);
                    const float support = smooth((-q.x + .04f) / .34f) * smooth((q.z - .23f) / .33f) *
                                          smooth((std::abs(q.y) - .22f) / .22f);
                    if (support > .01f && f == 1.f) {
                        for (int k : {0, 2})
                            v[k] = blend(v[1], v[k], 1.f + .28f * support);
                        changed = true;
                    }
                }
                for (int j = std::max(0, i - 3); j <= std::min(i + 3, last); ++j)
                    f = std::min(f, scale[j] + .19f * std::abs(j - i));
                if (f < 1.f) {
                    for (int k : {0, 2})
                        v[k] = blend(v[1], v[k], f);
                    changed = true;
                }
            }
            if (changed && c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, p.strand.collar, id))
                settle_change(id, fit, c.added() + 2, 3, .60f);
        }
    }

    // Preserve the material coordinate along the projected curtain lip.

    void finish_bound_arcs() {
        const bool waves = crest.arched && g.banks.inferred;
        if (!waves)
            return;
        for (U32 id = 0; id < emit.courses.size(); ++id) {
            auto &p = emit.courses[id];
            if (p.columns != 3 || p.rows.size() < 10 || layer_rank(p.role) < 2)
                continue;
            const auto original = scroll_centers(p);
            const int end = int(original.size()) - 1;
            const auto a = original.front(), b = original.back();
            auto path = original;
            if (curtain_lips.contains(id) && original[6].z < .58f && std::abs(original[6].y) < .14f) {
                // Anchor the low turn to this bank's projecting hairline.
                // Translate both legs together, then release the constraint
                // along the ascent, before the outward sweep of the crest.
                const float side = std::copysign(1.f, b.y);
                const float seam = curtain_seam(side);
                const auto launch = original[6];
                const Vec3f seat{.006f, side * .033f - launch.y, std::clamp(seam + .045f - launch.z, -.018f, 0.f)};
                for (int j = 1; j < end; ++j) {
                    const float s = 20.f * j / end;
                    path[j] = path[j] + seat * (smooth((s - .5f) / 3.5f) * smooth((11.5f - s) / 4.5f));
                }
            } else if (waves && p.role == AH_CARD_LAYER_BREAKUP && a.x > .01f && a.x < .30f &&
                       a.y > .01f && b.y > .80f && b.z > .45f && b.z < .90f) {
                // Let the high return roll outward along its oblique
                // tangent, without lifting a peak over the part.
                for (int j = 1; j < end; ++j) {
                    const float y = path[j].y;
                    path[j] = path[j] + Vec3f{.032f, .020f, .003f} *
                                            (smooth((y - .50f) / .11f) * smooth((.88f - y) / .13f));
                }
            } else if (waves && a.z > 1.f && std::abs(a.y) < .30f) {
                // Tucking a pin changes the tangent of the first spans.
                // Re-project only those whose transported rails now twist.
                bool twist = false;
                Vec3f prior{}, axis{};
                for (int j = 0; j <= 3; ++j) {
                    const auto &row = p.rows[j].position;
                    const auto t = unit(path[j + 1] - path[std::max(0, j - 1)]);
                    const auto side = perpendicular(t, row[2] - row[0]);
                    if (j && dot(side, transport_section(axis, prior, t)) < .99825f)
                        twist = true;
                    axis = side;
                    prior = t;
                }
                if (!twist)
                    continue;
            } else
                continue;
            auto fit = p;
            bend_course(fit, original, path, wave_frames(p, path, end), std::vector<float>(path.size(), 1.f));

            // These are outward displacements of an already certified
            // shell. Check both diagonals against the old orientation and
            // reject any span whose swept surface would cut the scalp.
            bool clear = true;
            for (int j = 1; clear && j <= end; ++j)
                for (int k = 0; k < 2; ++k) {
                    const auto quad = [&](const PlannedRibbon &strip) {
                        const auto &u = strip.rows[j - 1].position, &v = strip.rows[j].position;
                        return std::array<Vec3f, 4>{u[k], u[k + 1], v[k + 1], v[k]};
                    };
                    const auto before = quad(p), after = quad(fit);
                    for (int m = 0; m < 4; ++m) {
                        const int l = (m + 1) % 4, h = (m + 2) % 4;
                        const auto normal = [&](const auto &v) { return unit(cross(v[l] - v[m], v[h] - v[m])); };
                        if (dot(normal(before), normal(after)) < .35f ||
                            !clear_triangle(src, after[m], after[l], after[h], emit.margin)) {
                            clear = false;
                            break;
                        }
                    }
                }
            if (!clear)
                continue;
            const auto first = emit.out.cards[id].first_vertex;
            for (int j = 0; j <= end; ++j) {
                if (fit.strand.path.size() == path.size())
                    fit.strand.path[j].p = head + path[j] * R;
                for (int k = 0; k < 3; ++k)
                    emit.vertices[first + 3 * j + k] = {fit.rows[j].position[k], fit.normals[j][k]};
            }
            p = std::move(fit);
        }
    }

    // Allocate the existing undercoat budget to the gaps between exposed
    // locks. Keep the complete outer shell (including the seam) fixed. The
    // child has its own pin, visible rows, section frames and motion route.
    bool under_arch(U32 id, const std::vector<Vec3f> &path) const {
        // The longest overhang can be the temple continuation of the
        // leading lip. Either is a valid roof for a recessed arch.
        const auto a = path.front(), b = path.back();
        return curtain_lips.contains(id) ||
               (a.z > .82f && a.x > .38f && std::abs(a.y) < .32f && b.x > .57f &&
                std::abs(b.y) > .51f && b.z < .51f && b.z > -.41f);
    }

    bool inset_course(U32 id, U32 parent, int tier, float hand, const BundleSupport &support,
                      const Brow *brow = nullptr) {
        const auto &p = emit.courses[parent];
        const auto &old = emit.courses[id];
        const bool fringe = !brow;
        const int end = int(old.rows.size()) - 1;
        const auto path = scroll_centers(p);
        const bool arch = !fringe && under_arch(parent, path);
        const float last = float(path.size() - 1);
        // A lining starts below the roll's launch, out of the parting.
        // Try both offsets, then reduce phase and span on crowded banks.
        const bool bowl = fringe && flow.has_updo_bun && !e.axes.empty();
        for (int attempt = 0; attempt < (bowl ? 20 : 8); ++attempt) {
            const float stop = bowl ? (attempt < 8 ? .966f : attempt < 14 ? .904f : .852f)
                                    : fringe ? (gathered_sides ? .90f : .954f) : arch ? .995f : .968f;
            const float start = bowl ? (attempt < 4 ? .49f : attempt < 14 ? .435f : .395f) :
                                fringe ? (attempt < 4 ? .48f : .41f) :
                                arch ? (attempt < 4 ? .41f : .365f) : .025f;
            auto fit = old;
            fit.course = fringe ? PlannedRibbon::Course::blade :
                         arch ? PlannedRibbon::Course::arch : PlannedRibbon::Course::free;
            fit.role = AH_CARD_LAYER_LINING;
            if (old.role != fit.role)
                fit.tile = card_v2_tile_for_lock(g.ctx, fit.role, id);
            fit.support_tier = tier;
            fit.buried = true;
            fit.recessed = fit.wind_tip = fit.paired = false;
            fit.petal = fringe;
            const float offset = (attempt % 2 ? -hand : hand) *
                                 (bowl ? (.53f + .23f * ((attempt / 2 + 2) % 3)) : attempt < 4 ? 1.f : .70f);
            const float width_scale = bowl && attempt >= 8 ? (attempt % 4 < 2 ? .70f : .49f)
                                                          : attempt < 2 ? 1.f : attempt < 6 ? .79f : .62f;
            std::vector<Vec3f> curve;
            std::vector<float> widths;
            for (int j = 0; j <= end; ++j) {
                const float t = float(j) / end;
                const float s = std::lerp(start, stop, t) * last;
                const int k = int(s);
                const auto center = blend(path[k], path[k + 1], s - k);
                const auto tangent = unit(path[k + 1] - path[k]);
                const auto &a = p.rows[k].position, &b = p.rows[k + 1].position;
                const auto edge = blend(a[2] - a[0], b[2] - b[0], s - k) * (1.f / R);
                const float pitch = std::clamp(length(edge), fringe ? .095f : arch ? .143f : .174f, .285f);
                const float turn = smooth(t / .22f) * smooth((1.f - t) / .16f);
                const float phase = pitch * offset * (tier == 2 ? .32f : .47f) * (.67f + .33f * turn);
                const auto radial = fringe ? Vec3f{1, 0, 0} : unit(Vec3f{center.x, center.y, 0});
                const auto side = fringe ? Vec3f{0, 1, 0} : Vec3f{-radial.y, radial.x, 0};
                const float recess = fringe ? .029f : tier == 1 ? .056f : .115f;
                auto q = center + side * phase - radial * recess;
                // Follow the nearest recessed source sheet and the local
                // draft direction without ever reversing the radial order.
                const auto site = head + q * R;
                const auto flow = support.frame(site, tangent, radial);
                const auto hit = nearest_exterior(src, site, .145f * R);
                const float correction = hit ? dot(hit->position - site, radial) / R : 0.f;
                const float band = fringe ? .005f : .018f;
                const float depth = recess - std::clamp(.26f * correction + .044f * dot(flow.t - tangent, radial),
                                                         -band, band);
                if (fringe) {
                    q.x = center.x - depth;
                } else {
                    const auto dir = unit(Vec3f{q.x, q.y, 0});
                    q = dir * (std::hypot(center.x, center.y) - depth) + Vec3f{0, 0, center.z};
                    if (arch) {
                        // A visible return runs *under* its own rolling edge,
                        // not down into the face opening. Protect both banks.
                        q.z -= (.012f * tier) * turn;
                        if (std::abs(q.y) < .205f && q.z < .75f)
                            q.y = std::copysign(.205f, center.y);
                    }
                }
                curve.push_back(q);
                widths.push_back(pitch * width_scale * (fringe ? .68f : arch ? .99f : 1.04f) *
                                 (.36f + .64f * smooth(t / .16f)) * (1.f - .87f * smooth((t - .78f) / .22f)));
                for (int c = 0; c < 3; ++c)
                    fit.rows[j].position[c] = blend(a[c], b[c], s - k);
            }
            if (arch && attempt >= 4)
                curve = wave_spline(curve);
            const auto frames = wave_frames(fit, curve, end, .15f, .13f);
            for (int j = 0; j <= end; ++j)
                scroll_section(fit, j, frames[j], curve[j], widths[j], 0.f);
            if (brow && arch && brow_crossings(fit, *brow, true))
                continue;
            fit.strand = e.anchor(fit.rows.front().position[1], fringe ? FeatureKind::bang : FeatureKind::sheet);
            fit.strand.attached = true;
            if (fit.strand.pin.triangle < 0 || !accept_join(id, fit, bowl ? 64u : fringe ? 21u : arch ? 10u : 39u, true))
                continue;
            const auto &course = emit.courses[id];
            auto &binding = emit.bindings[id];
            binding.pin = course.strand.pin;
            binding.component = course.strand.component;
            binding.attachment = course.strand.attachment;
            binding.sections.assign(course.rows.size(), invalid_id);
            auto &card = emit.out.cards[id];
            card.component_id = binding.component;
            card.layer_role = course.role;
            card.tile_index = course.tile;
            card.feature_role = card_v2_feature_role(course.strand.feature);
            card.tip_archetype = AH_CARD_V2_TIP_UNOBSERVED;
            return true;
        }
        return false;
    }

    void layer_locks(const BundleSupport &support) {
        const bool waves = crest.arched && g.banks.inferred && !curtain_lips.empty();
        if (compact || (!waves && blade_profiles.empty()))
            return;
        std::vector<std::pair<float, U32>> backing, parents;
        for (U32 i = 0; i < emit.courses.size(); ++i) {
            const auto &p = emit.courses[i];
            if (p.columns != 3 || sculpted(p.strand.feature) || p.strand.collar || p.paired ||
                p.strand.feature == FeatureKind::ahoge || p.strand.plait != invalid_id)
                continue;
            const auto curve = scroll_centers(p);
            if (layer_rank(p.role) < 2) {
                const bool brow = p.strand.feature == FeatureKind::bang && !waves;
                if (!brow && (curve.front().z > .32f || p.role != AH_CARD_LAYER_LINING))
                    continue;
                // Prefer densely backed sheets with redundant neighbours.
                float nearest = INFINITY;
                for (U32 j = 0; j < emit.courses.size(); ++j) {
                    if (j == i || emit.courses[j].columns != 3)
                        continue;
                    const auto &q = emit.courses[j].rows;
                    float d = 0.f;
                    for (int k = 1; k <= 3; ++k)
                        d += length(p.rows[k * p.rows.size() / 4].position[1] - q[k * q.size() / 4].position[1]);
                    nearest = std::min(nearest, d);
                }
                const float length_bias = .34f * std::abs(curve.front().z - curve.back().z);
                // Prefer a redundant lining over a unique source-facing
                // strip. Assess nearby cover on both rails, not just the
                // distance between two root stations.
                float open = 0.f;
                for (U32 j = 2; j + 1 < p.rows.size(); j += 3)
                    for (int c : {0, 2})
                        if (!std::isfinite(emit.seat(p.rows[j].position[c], .055f * R, i).distance))
                            open += .15f;
                backing.emplace_back(nearest / R + length_bias + open - (brow ? 4.f : 0.f), i);
            } else if (p.role == AH_CARD_LAYER_BODY) {
                if (!waves) {
                    if (p.course == PlannedRibbon::Course::blade && p.strand.feature == FeatureKind::bang)
                        parents.emplace_back(curve[13].y, i);
                } else if (under_arch(i, curve)) {
                    parents.emplace_back(curtain_lips.contains(i) ? -10.f : -9.f, i);
                } else if (curve.front().z > -1.12f && curve.front().z < .64f && curve.back().z < -.68f &&
                           curve.front().x > .20f && std::abs(curve.front().y) > .45f) {
                    const auto mid = curve[curve.size() / 2];
                    const float reach = std::min(3.f, curve.front().z - curve.back().z);
                    parents.emplace_back(std::abs(mid.y) - .37f * reach - .51f * mid.x, i);
                }
            }
        }
        std::ranges::sort(backing);
        const bool bowl = !waves && flow.has_updo_bun && !e.axes.empty();
        if (bowl) {
            const float side = std::copysign(1.f, flow.updo_gather.y - head.y);
            for (auto &[score, parent] : parents)
                score = std::abs(score * side - .075f);
        }
        std::ranges::sort(parents);
        const auto brow = waves ? brow_views(fountain_sky()) : Brow{};
        int filled[2][2]{};
        size_t next = 0;
        for (auto [score, parent] : parents) {
            const auto &p = emit.courses[parent];
            const auto q = scroll_centers(p);
            const int side = q[q.size() / 2].y > 0.f;
            const float sign = side ? 1.f : -1.f;
            const bool arch = waves && under_arch(parent, q);
            if (!waves && (std::abs(q[13].y) > .76f || filled[side][0] >= 3))
                continue;
            if (waves && filled[side][arch] >= (arch ? 1 : 5))
                continue;
            if (next >= backing.size())
                break;
            if (bowl && next >= 2)
                break;
            if (bowl) {
                for (size_t trial = next; trial < std::min(backing.size(), next + 4); ++trial)
                    if (inset_course(backing[trial].second, parent, 1, -sign, support)) {
                        std::swap(backing[trial], backing[next]);
                        ++next;
                        ++filled[side][0];
                        break;
                    }
            } else if (inset_course(backing[next].second, parent, 1, arch ? sign : -sign, support, waves ? &brow : nullptr)) {
                ++next;
                ++filled[side][arch];
                if (waves && next < backing.size() &&
                    inset_course(backing[next].second, parent, 2, sign, support, &brow))
                    ++next;
            }
        }
    }

    void run() {
        emit.plait_axes = e.axes;
        StrandBundles pool(g);
        const U32 target = std::min(426u, budget(g.ctx) / 70u);
        auto &all = pool.bundles;
        BundleSupport support(g.dye);
        support.index(pool);
        for (auto &b : all) {
            if (b.tier != 1 && b.lock.path.back().p.z > head.z + .72f * R &&
                std::ranges::any_of(b.lock.path, [&](const Knot &k) { return k.p.z - head.z > crest.limit * R; }))
                b.lock.feature = FeatureKind::ahoge;
            support.collect(b);
            b.score = (.92f + .24f * b.depth) * std::min(1.f, b.span / 1.35f) *
                      (1.f + .5f * smooth((head.z - b.lock.path.back().p.z) / R - 3.05f));
        }
        enum Course { outer, inner, accent };
        std::vector<bool> used(all.size());
        auto choose = [&](Course course, U32 count) {
            support.record(emit);
            const U32 stop = U32(emit.out.cards.size()) + count;
            using Entry = std::pair<float, U32>;
            std::priority_queue<Entry> heap, constrained;
            const auto merit = [&](const Bundle &b) {
                float value = 0;
                for (auto id : b.footprint) {
                    const auto &w = support.cloud[id];
                    value += w.weight * (1.f + .8f * smooth((head.z - w.p.z) / R - 1.5f));
                }
                return b.score * (value + 1.f) / std::pow(8.f + float(b.footprint.size()), .28f);
            };
            for (U32 i = 0; i < all.size(); ++i) {
                if (used[i])
                    continue;
                auto &b = all[i];
                const auto &s = b.lock;
                if (s.feature == FeatureKind::ahoge)
                    continue;
                if (course != inner && b.tier == 1)
                    continue;
                if (course == outer && b.tier == 0)
                    continue;
                if (course == outer) {
                    const auto tip = (s.path.back().p - head) * (1.f / R);
                    if (tip.x < std::abs(tip.y) + .04f && tip.z > -.54f && tip.z < .68f &&
                        s.path.front().p.z > head.z + .60f * R)
                        continue;
                }
                if (course == inner && b.tier > 2)
                    continue;
                if (course == accent && (b.span < 1.24f || b.tier < 3))
                    continue;
                heap.push({merit(b), i});
            }
            // Prefer the measured envelope. A narrower fit for a crowded flank
            // competes only after all full-width candidates had their turn.
            while ((!heap.empty() || !constrained.empty()) && emit.out.cards.size() < stop && emit.left() >= 64) {
                const bool narrow = heap.empty();
                auto &queue = narrow ? constrained : heap;
                auto [prior, i] = queue.top();
                queue.pop();
                auto &b = all[i];
                const float score = merit(b);
                if (score < prior * .999f) {
                    queue.push({score, i});
                    continue;
                }
                const auto role = course == accent  ? AH_CARD_LAYER_BREAKUP
                                  : course != inner ? AH_CARD_LAYER_BODY
                                                    : AH_CARD_LAYER_LINING;
                auto strand = fit(b, role);
                if (course != accent) {
                    const float splay = std::max(crest.thickness(), smooth((crest.fall - 4.15f) / .74f));
                    for (int step = 0; step < (splay > .5f ? 4 : 2); ++step)
                        support.conform(strand.path, splay);
                }
                if (narrow)
                    for (auto &k : strand.path)
                        k.width *= .72f;
                if (release(strand, role)) {
                    used[i] = true;
                    support.record(emit);
                } else if (!narrow && course == outer && stop == target && crest.long_waves() &&
                           flow.tail_ties.empty()) {
                    const auto tip = strand.path.back().p - head;
                    if (std::abs(tip.y) > std::abs(tip.x))
                        constrained.emplace(score, i);
                }
            }
        };
        U32 stems = raised_island();
        std::vector<std::pair<float, U32>> raised;
        for (U32 i = 0; i < all.size(); ++i) {
            const auto &b = all[i];
            if (b.tier == 1 || b.lock.feature != FeatureKind::ahoge || flow.has_updo_bun)
                continue;
            float high = 0;
            for (auto &k : b.lock.path)
                high = std::max(high, k.p.z - head.z);
            raised.emplace_back(-high, i);
        }
        std::ranges::sort(raised);
        if (!flow.has_updo_bun && !stems)
            for (U32 i = 0; i < g.draft.guide_curve_count; ++i) {
                const auto &guide = g.draft.curves[i];
                if (!guide.stem_routed || guide.points.count < 4)
                    continue;
                auto path = g.evaluate(guide);
                if (path.size() < 3 || std::ranges::max_element(path, {}, [](auto &k) { return k.p.z; })->p.z <
                                           head.z + (crest.shell + .24f) * R)
                    continue;
                Strand stem{guide.pin, guide.source_component, guide.attachment_component, FeatureKind::ahoge, path};
                stem.feature_fit = true;
                auto basis = frames(path);
                for (U32 j = 0; j < path.size(); ++j) {
                    auto &k = stem.path[j];
                    k.n = j ? transport_section(stem.path[j - 1].n, basis[j - 1].t, basis[j].t) : basis[j].n;
                    k.width = .067f * R * (1.f - .88f * smooth((float(j) / (path.size() - 1) - .78f) / .22f));
                }
                if (emit.emit(stem, AH_CARD_LAYER_BODY))
                    ++stems;
            }
        for (auto [z, i] : raised) {
            auto stem = fit(all[i], AH_CARD_LAYER_BODY);
            stem.feature_fit = true;
            if (emit.emit(std::move(stem), AH_CARD_LAYER_BODY) && ++stems >= 4)
                break;
        }
        emit.clearance.crossing_limit = .159f;
        bun();
        emit.clearance.crossing_limit = .080f;
        if (!crest.bounds.empty()) {
            emit.foundation_budget = budget(g.ctx) * 30 / 100;
            transverse_undercoat(-1, true);
            transverse_undercoat(1, true);
        }
        emit.clearance.crossing_limit = .128f;
        mounted();
        emit.clearance.crossing_limit = .080f;
        if (flow.has_updo_bun || !flow.tail_ties.empty()) {
            emit.clearance.crossing_limit = .14f;
            emit.foundation_budget = budget(g.ctx) * 30 / 100;
            transverse_undercoat(flow.has_updo_bun ? -1 : 1);
            emit.clearance.crossing_limit = .080f;
        }
        if (flow.has_updo_bun)
            crown_bed();
        if (!crest.bounds.empty()) {
            if (crest.shallow() < .5f) {
                brow_turns();
                forelock();
            }
            rolled_crests();
            crown_bed();
        }
        if (!crest.bounds.empty() && (crest.arched || crest.shallow() < .5f))
            rolled_lips();
        gathered_sides = half_twins();
        emit.clearance.crossing_limit = .14f;
        fringe_blades(support);
        shade_brow(!blade_profiles.empty() && crest.thickness() > .5f && !flow.has_updo_bun && flow.tail_ties.empty());
        emit.clearance.crossing_limit = .080f;
        if (gathered_sides) {
            crown_bed();
        }
        distribute_roots(all, target);
        if (crest.arched) {
            emit.clearance.crossing_limit = .159f;
            fountain_locks(all, support, target);
        }

        emit.clearance.crossing_limit = .112f;
        if (crest.shallow() >= .5f)
            forelock();
        rolled_flanks();
        if (!needs_long_return())
            emit.clearance.crossing_limit = .105f;
        if (!crest.bounds.empty()) {
            transverse_undercoat(1);
            part_returns();
            transverse_undercoat(-1);
        } else {
            part_returns();
            end_fan();
        }

        emit.clearance.crossing_limit = .138f;
        emit.cover.seal();
        emit.reserve_foundation();
        for (const auto &axis : e.axes) {
            emit.clearance.crossing_limit = .157f;
            hanging(axis);
            emit.clearance.crossing_limit = .138f;
        }
        if (!flow.tail_ties.empty()) {
            emit.clearance.crossing_limit = .157f;
            collars();
            emit.clearance.crossing_limit = .138f;
            emit.reserve_foundation();
            crown_bed();
        }
        facial_bundles(all, used, target);

        if (!flow.tail_ties.empty())
            returning_locks(all, used, support);
        cheek_sections(support);
        const U32 accents = std::max(3u, target * 7 / 100);
        const float distal = flow.tail_ties.empty() ? smooth((crest.fall - 4.f) / 1.f) : 0.f;
        const U32 inner_count = U32(target * (.14f - .055f * distal));
        emit.reserve_foundation();
        if (emit.out.cards.size() + inner_count + accents < target)
            fill_lobes(support,
                       std::min(target * 35 / 100, target - inner_count - accents - U32(emit.out.cards.size())));
        if (emit.out.cards.size() + inner_count + accents < target)
            choose(outer, target - inner_count - accents - U32(emit.out.cards.size()));
        emit.reserve_foundation();
        choose(accent, accents);
        emit.reserve_foundation();
        U32 paired = 0;
        for (const auto id : emit.outer_locks) {
            const auto &parent = emit.courses[id];
            if (parent.fitted_lock())
                continue;
            if (paired >= target / 27)
                break;
            if (std::ranges::any_of(parent.rows, [&](const auto &row) {
                    const auto q = (row.position[1] - head) * (1.f / R);
                    return std::abs(q.y) > 1.48f;
                }))
                continue;
            if (underlock(parent, .043f) || underlock(parent, .022f)) {
                emit.courses[id].paired = true;
                ++paired;
            }
        }

        const auto before = emit.courses.size();
        nape_returns();
        const U32 spent = paired + U32(emit.courses.size() - before);
        if (spent < inner_count)
            choose(inner, inner_count - spent);
        if (emit.left() >= 80 && emit.out.cards.size() < target)
            choose(outer, target - U32(emit.out.cards.size()));
        if (emit.left() >= 80 && emit.out.cards.size() < target)
            fill_lobes(support,target-U32(emit.out.cards.size()));
        register_waves();
        relax_courses(support);
        complete_banks();
        register_sections(support);
        support_returns();
        settle_tops();
        finish_relief();
        if (!crest.bounds.empty()) {
            finish_relief();
            register_roof();
            fit_shoulders();
            settle_lips();
            refine_part();
            if (crest.shallow() > .5f) {
                for (int pass = 0; pass < 2; ++pass)
                    fit_brow();
            } else {
                wrap_hairline();
                drape_brow();
            }
            separate_roof();
            if (crest.shallow() < .5f) {
                settle_overhangs();
                restore_ridges();
                settle_valleys();
                fit_rear_curls();
                seat_rolls();
                std::vector<U32> backing;
                for (U32 id = 0; id < emit.courses.size(); ++id) {
                    const auto &p = emit.courses[id];
                    if (layer_rank(p.role) < 2 && p.rows[0].position[1].z > head.z + .46f * R)
                        backing.push_back(id);
                }
                separate_courses(backing);
                for (U32 id = 0; id < emit.courses.size(); ++id) {
                    const auto &p = emit.courses[id];
                    auto &c = emit.clearance;
                    if (p.strand.collar || p.strand.feature == FeatureKind::ahoge ||
                        p.rows[0].position[1].z < head.z + .44f * R || p.strand.feature == FeatureKind::bang)
                        continue;
                    if (!c.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id))
                        continue;
                    const auto hits = c.added();
                    if (hits < 6)
                        continue;
                    auto fit = p;
                    trim_contact(id, fit, hits, layer_rank(p.role) < 2 ? .18f : .102f);
                }
                register_tapers();
            }
        }
        if (!crest.bounds.empty() && crest.shallow() < .5f) {
            fit_shoulders(true);
            settle_valleys();
        }
        lift_banks();
        contour_banks();
        fair_bends();
        if (!flow.tail_ties.empty() || (!crest.bounds.empty() && crest.shallow() > .5f))
            separate_roof();
        if (!crest.bounds.empty()) {
            refine_part();
            if (crest.shallow() < .5f) {
                separate_roof();
                contour_banks(true);
            } else
                seat_part_backing();
        }
        if (crest.arched)
            register_fountain();
        if (crest.arched || !flow.tail_ties.empty())
            separate_roof();
        if (flow.has_updo_bun && emit.brow_span) {
            seat_brow_lining();
            separate_roof();
        }
        seat_crossings();
        finish_silhouette();
        finish_wind_tips();
        finish_blades();
        const auto rim = blade_profiles.empty() ? BrowRim{} : measure_brow();
        if (!blade_profiles.empty()) {
            separate_fringe_returns(rim);
            fit_fringe(rim);
        }

        if (flow.has_updo_bun) {
            separate_gather_support();
            tuck_gather_sheets();
        }
        if (gathered_sides) {
            for (U32 id = 0; id < emit.courses.size(); ++id) {
                const auto &p = emit.courses[id];
                if (p.role != AH_CARD_LAYER_BODY || p.paired || p.recessed || p.fitted_lock() ||
                    p.rows.front().position[1].z < head.z + .68f * R)
                    continue;
                const auto q = (p.strand.path.back().p - head) * (1.f / R);
                if (q.z > -.43f && q.z < .24f && std::abs(q.y) > .71f)
                    extend_hem(id);
            }
        }
        if (gathered_sides || (!blade_profiles.empty() && !flow.has_updo_bun && flow.tail_ties.empty()))
            separate_roof();
        if (std::ranges::any_of(blade_profiles, &BladeProfile::hero)) {
            // The shortened backing can expose contacts on the inside of
            // the brow dome. Resolve these without disturbing the petals.
            auto &clearance = emit.clearance;
            for (U32 id = 0; id < emit.courses.size(); ++id) {
                const auto &p = emit.courses[id];
                if (p.columns != 3 || layer_rank(p.role) >= 2 || p.fitted_lock() ||
                    p.rows.front().position[1].z < head.z + .7f * R)
                    continue;
                if (clearance.admit(p.rows, 3, p.role, p.strand.feature, p.buried, false, id) && clearance.added() >= 4) {
                    auto fit = p;
                    trim_contact(id, fit, clearance.added(), .22f);
                }
            }
        }
        if (crest.arched && g.banks.inferred) {
            emit.foundation_budget = U32(emit.used() * .342f);
            refresh_contacts();
            emit.clearance.crossing_limit = .111f;
            trace_lips();
            trench_lining();
            separate_roof();
            if (crest.shallow() < .5f)
                seat_rolled_tips();
            const auto part = part_views();
            model_arch_sections(part);
            split_rolled_locks();
            shape_shoulders();
            separate_roof(crest.shallow() > .5f);
            if (crest.shallow() < .5f)
                trench_lining(true);
            fit_bank_volume();
            roll_shoulders(support);
            for (U32 i = 0; i < emit.courses.size(); ++i)
                carry_lip(i, support);
            separate_roof(true);
            bank_ridges();
            trim_crest_spans();
            refresh_contacts();
            if (crest.shallow() < .5f) {
                trench_lining(false, .17f);
                trench_lining(false, -.16f);
            } else {
                emit.clearance.crossing_limit = .158f;
                trench_lining(false, 0.f, .49f);
                trench_lining(false, 0.f, .26f);
                emit.clearance.crossing_limit = .112f;
            }
            separate_roof(true);
            bind_shoulders(part);
            if (crest.shallow() < .5f)
                separate_roof(true);
            ease_wave_transitions();
            const auto shoulders = emit.courses;
            follow_wave_bundles(all);
            auto sky = fountain_sky();
            const auto front = U32(emit.courses.size());
            recover_wave_lip(sky[1]);
            const bool has_front = emit.courses.size() > front;
            recover_wave_lip(sky[0]);
            if (crest.shallow() > .5f)
                recover_wave_lip(sky[2]);
            seat_skyline(sky, shoulders);
            form_curtains();
            trace_wave_shoulders(sky);
            if (has_front)
                offset_front_roll(front);
            fair_wave_crests(sky);
        }
        finish_bound_arcs();
        if (!compact && flow.has_updo_bun && !e.axes.empty()) {
            scallop_plait();
            refresh_contacts();
            emit.clearance.crossing_limit = .1105f;
            finish_cups(rim);
        }
        layer_locks(support);
        if (!compact && flow.has_updo_bun && !e.axes.empty()) {
            round_cup_ends(rim);
            sweep_brow_returns();
        }
        close_gather();
        return_cheek_tips(rim);
        recess_arch_back();
    }
};
// A proper crossing must straddle both planes by more than eps. Coplanar
// sheets instead need positive in-plane overlap on every edge normal.
// Local coordinates keep the signed distances accurate for small triangles.
bool cards_triangles_cross(Vec3f a0, Vec3f a1, Vec3f a2, Vec3f b0, Vec3f b1, Vec3f b2, float eps) {
    a1 = a1 - a0;
    a2 = a2 - a0;
    b0 = b0 - a0;
    b1 = b1 - a0;
    b2 = b2 - a0;
    const auto na = cross(a1, a2), nb = cross(b1 - b0, b2 - b0);
    const float la = length(na), lb = length(nb);
    if (la <= eps * eps || lb <= eps * eps)
        return false;
    const float d0 = dot(b0, na), d1 = dot(b1, na), d2 = dot(b2, na);
    const float lo = std::min({d0, d1, d2}), hi = std::max({d0, d1, d2});
    if (lo > eps * la || hi < -eps * la)
        return false;
    const std::array<Vec3f, 3> ea{a1, a2 - a1, a2 * -1.f};
    const std::array<Vec3f, 3> eb{b1 - b0, b2 - b1, b0 - b2};
    const auto separated = [&](Vec3f axis) {
        const float norm = length(axis);
        if (norm == 0.f)
            return false;
        const float x = dot(a1, axis), y = dot(a2, axis);
        const float u = dot(b0, axis), v = dot(b1, axis), w = dot(b2, axis);
        const float depth =
            std::min(std::max({0.f, x, y}) - std::min({u, v, w}), std::max({u, v, w}) - std::min({0.f, x, y}));
        return depth <= eps * norm;
    };
    if (lo >= -eps * la && hi <= eps * la && length(cross(na, nb)) <= 1e-5f * la * lb) {
        // Parallel but offset sheets have no penetration. Allow only roundoff
        // at the scale of these edges when deciding whether to use planar SAT.
        const auto on_plane = [&](Vec3f p, float distance) {
            const float magnitude = std::abs(p.x * na.x) + std::abs(p.y * na.y) + std::abs(p.z * na.z);
            return std::abs(distance) <= 8.f * std::numeric_limits<float>::epsilon() * magnitude;
        };
        if (!on_plane(b0, d0) || !on_plane(b1, d1) || !on_plane(b2, d2))
            return false;
        for (const auto &edge : ea)
            if (separated(cross(na, edge)))
                return false;
        for (const auto &edge : eb)
            if (separated(cross(na, edge)))
                return false;
        return true;
    }
    if (lo >= -eps * la || hi <= eps * la || separated(nb))
        return false;
    for (const auto &a : ea)
        for (const auto &b : eb)
            if (separated(cross(a, b)))
                return false;
    return true;
}

Vec3f vertex_position(const AhCardsV2Vertex &v) {
    return {v.position[0], v.position[1], v.position[2]};
}

// Project the light admitted by the opening onto the settled posterior
// surface. Trace through the first few alpha layers, not through the whole
// head. Shared receivers get one spatially continuous irradiance field.
void shade_cavity(OpenRibbonEmitter &emit) {
    const auto &src = emit.src;
    const float R = emit.radius;
    const auto head = src.cranial.head_center;
    const RibbonSurface shell(emit);
    std::vector<float> shade(emit.vertices.size());
    // The deep wave banks have two-sided ribbons sharing the inner wall
    // with the sunlit outer surface. Restore diffuse bounce on the open
    // locks, retaining hue and respecting the linear gamut.
    if (!emit.crest.bounds.empty())
        for (auto &v : emit.out.vertices) {
            auto *rgb = v.linear_rgba;
            const float peak = std::max({rgb[0], rgb[1], rgb[2]});
            const float gain = .976f / std::max(.775f, peak);
            for (int channel = 0; channel < 3; ++channel)
                rgb[channel] *= gain;
        }
    for (const auto &v : emit.occupancy.views) {
        for (int x = -34; x <= 34; ++x)
            for (int y = -78; y <= 38; ++y) {
                const auto depth = emit.occupancy.first(v, 2 * x, 2 * y);
                if (depth > .48f || !std::isfinite(depth))
                    continue;
                const float u = x / 40.f, h = y / 40.f;
                const float rim =
                    smooth((.72f - std::abs(u)) / .21f) * smooth((h + 1.94f) / .34f) * smooth((1.05f - h) / .46f);
                auto start = head + (v.up * h + v.right * u + v.look * .48f) * R;
                for (int n = 0; n < 2; ++n) {
                    auto hit = ray_cast(shell.mesh, shell.bvh, start, v.look * -1.f, 3.8f * R);
                    if (!hit)
                        break;
                    const auto q = (hit->position - head) * (1.f / R);
                    const float d = dot(q, v.look);
                    const float w = rim * smooth((.33f - d) / .51f) * smooth((.36f - q.x) / .48f);
                    for (auto i : shell.mesh.triangles[hit->ref.face])
                        shade[i] = std::max(shade[i], w);
                    start = hit->position - v.look * (.002f * R);
                }
            }
    }
    for (U32 id = 0; id < emit.courses.size(); ++id) {
        const auto &course = emit.courses[id];
        const auto &card = emit.out.cards[id];
        // A free pendant can project onto the far cheek. Its *entire*
        // bound bundle is side-lit, including the fibres around each lobe.
        if (emit.out.motion_guides[id].group_kind == AH_CARD_MOTION_BRAID ||
            sculpted(course.strand.feature))
            continue;
        for (U32 i = 0; i < course.rows.size(); ++i) {
            const auto index = card.first_vertex + i * course.columns;
            const auto q = (course.rows[i].position[1] - head) * (1.f / R);
            const bool waves = emit.crest.arched && emit.banks.inferred;
            if (course.support_tier) {
                // Diffuse bounce is multiplicative in linear colour. A
                // recessed surface retains its local pigment and hue.
                const float tier = !waves ? .72f : course.support_tier == 1 ? .69f : .445f;
                for (U32 k = 0; k < course.columns; ++k) {
                    const float gain = tier * (k == 1 ? 1.07f : .94f);
                    for (int ch = 0; ch < 3; ++ch)
                        emit.out.vertices[index + k].linear_rgba[ch] =
                            std::clamp(course.rows[i].color[ch] * gain, 0.f, 1.f);
                }
                continue;
            }
            // Under a returning roll the light is cut off at the lip, even
            // where a frontal ray still sees the underside. Integrate the
            // elevation of the source horizon in a forward fan. An open
            // ridge has no higher foreground samples and keeps its pigment.
            if (emit.crest.arched && q.x > .32f && q.x < 1.13f && q.z > .29f && q.z < 1.37f && std::abs(q.y) < .76f) {
                const int x = 80 + int(std::round(60.f * q.x));
                const int y = 80 + int(std::round(60.f * q.y));
                float blocked = 0.f;
                for (int slope : {-1, 0, 1}) {
                    float horizon = 0.f;
                    for (int k = 3; k <= 22 && x + k < CrestSurface::n; k += 2) {
                        const float z = emit.crest.skin[(x + k) * CrestSurface::n + y + slope * (k / 2)];
                        horizon = std::max(horizon, (z - q.z - .033f) * (60.f / k));
                    }
                    blocked += smooth((horizon - .12f) / .92f);
                }
                const float falloff = smooth((.76f - std::abs(q.y)) / .21f) * smooth((q.x - .32f) / .24f);
                const float shadow = 1.f - (waves ? .078f : .23f) * blocked * falloff;
                for (U32 k = 0; k < course.columns; ++k)
                    for (int ch = 0; ch < 3; ++ch)
                        emit.out.vertices[index + k].linear_rgba[ch] *= shadow;
            }
            if (course.petal && emit.ctx.analysis.flow.has_updo_bun && q.x > .48f)
                continue;
            float weight = 0.f;
            for (int j = -1; j <= 1; ++j) {
                if (int(i) + j < 0 || int(i) + j >= int(course.rows.size()))
                    continue;
                for (U32 k = 0; k < course.columns; ++k)
                    weight = std::max(weight, shade[index + j * course.columns + k] * (j ? .54f : 1.f));
            }
            const bool rear = q.x < -.62f && std::abs(q.y) < .52f;
            if (rear && (course.behind_arch || emit.ctx.analysis.flow.has_updo_bun)) {
                const float wall = smooth((.52f - std::abs(q.y)) / .24f) * smooth((.88f - q.z) / .14f);
                weight = std::max(weight, wall);
            }
            if (weight <= 0.f)
                continue;
            weight *= smooth((.85f - q.z) / .25f) * smooth((q.z + 2.29f) / .55f);
            // Reserve deep occlusion for a true posterior wall, never a
            // side cascade seen through the opening at an oblique angle.
            const float wall = smooth((.04f - q.x) / .30f) * smooth((.82f - std::abs(q.y)) / .24f);
            const float sky = waves ? std::lerp(layer_rank(course.role) < 2 ? .44f : .68f, .125f, wall)
                                    : .034f + .046f * smooth((-q.z - .66f) / 1.69f);
            for (U32 k = 0; k < course.columns; ++k) {
                auto &v = emit.out.vertices[index + k];
                for (int ch = 0; ch < 3; ++ch)
                    v.linear_rgba[ch] = std::lerp(v.linear_rgba[ch], (waves ? std::lerp(v.linear_rgba[ch], emit.dye.typical[ch], wall) : emit.dye.typical[ch]) * sky, weight);
            }
        }
    }
}

// Bind once. The hidden route belongs to the scalp, while
// visible knots, their arc and the row dimensions belong to the settled mesh.
void finalize_ribbons(OpenRibbonEmitter &emit) {
    const auto &src = emit.src;
    const auto &frame = src.frame;
    auto &out = emit.out;
    const float radius = emit.radius;
    for (U32 id = 0; id < out.cards.size(); ++id) {
        const auto &card = out.cards[id];
        auto &binding = emit.bindings[id];
        const U32 columns = binding.columns;
        const auto count = U32(binding.sections.size());
        auto vertices = std::span(out.vertices).subspan(card.first_vertex, card.vertex_count);
        const auto fit = std::span<const RibbonVertex>(emit.vertices).subspan(card.first_vertex, card.vertex_count);
        for (U32 i = 0; i < vertices.size(); ++i)
            write(vertices[i].position, frame.world_position(fit[i].position));

        // Keep the dense atlas core through the raised banks and braids.
        // A swept bang releases the lateral feathering at its tip. Use
        // identical corner coordinates for rendering and motion export.
        const bool dense = layer_rank(card.layer_role) < 2;
        const bool fringe = emit.courses[id].strand.feature == FeatureKind::bang;
        const bool blade = emit.courses[id].course == PlannedRibbon::Course::blade && !dense;
        const bool plait = emit.courses[id].strand.feature == FeatureKind::braid_lobe;
        const bool cap = card.layer_role == AH_CARD_LAYER_BODY &&
                         (emit.ctx.analysis.flow.has_updo_bun || !emit.crest.bounds.empty());
        const bool wind = emit.courses[id].wind_tip;
        const bool braided = plait && emit.ctx.analysis.flow.has_updo_bun;
        if (dense || fringe || cap || plait || wind) {
            const auto &tile = emit.ctx.tiles[card.tile_index];
            auto narrow = [&](auto &uv, const auto &indices, U32 first, U32 size) {
                for (U32 j = first; j < first + size; ++j) {
                    const U32 row = (indices[j] - card.first_vertex) / columns;
                    const float z =
                        (fit[indices[j] - card.first_vertex].position.z - src.cranial.head_center.z) / radius;
                    const float rim = (dense    ? .36f
                                       : fringe ? (emit.ctx.analysis.flow.has_updo_bun ? .61f : .42f)
                                                : 0.f) *
                                      smooth((1.f - float(row) / float(count - 1)) / .15f);
                    const float body = cap ? .25f * std::clamp((z - .19f) * 2.6f, 0.f, 1.f) : 0.f;
                    // Keep the exposed fan on the connected body of the
                    // tile. Its actual wings supply the fine terminal point.
                    if (wind || braided) {
                        const float t = (uv[2 * j + 1] - tile.v0) / (tile.v1 - tile.v0);
                        uv[2 * j + 1] = std::lerp(tile.v0, tile.v1, .14f + .62f * t);
                    }
                    const float core = wind ? .48f : braided ? .59f : plait ? .26f : 0.f;
                    float w = std::max(rim + (1.f - rim) * body, core);
                    if (blade) {
                        // The prism already tapers to a point. Keep the last
                        // stations on the connected fibres of the same tile;
                        // a second, early alpha taper blunts the measured tip.
                        const float v = (uv[2 * j + 1] - tile.v0) / (tile.v1 - tile.v0);
                        const bool petal = emit.courses[id].petal;
                        uv[2 * j + 1] -= (tile.v1 - tile.v0) * (petal ? .60f : .24f) * std::max(0.f, v - .39f);
                        w += (petal ? .21f + .37f * smooth((v - .52f) / .28f) : .13f) * (1.f - w);
                    }
                    if (emit.crest.arched && (dense || cap))
                        w += (1.f - w) * (dense ? .18f : .10f) * emit.crest.shallow() * smooth((z - .60f) / .33f);
                    if (emit.crest.arched && !wind) {
                        w += (1.f - w) * (dense ? .22f : .34f) * smooth((z - .48f) / .44f);
                        // Broad overlapping courses carry their own silhouette.
                        // Keep the whorl on the connected core of the tile.
                        if (emit.banks.inferred)
                            w = std::max(w, .79f * smooth((z - .72f) / .36f));
                    }
                    uv[2 * j] = std::lerp(uv[2 * j], (tile.u0 + tile.u1) * .5f, w);
                }
            };
            narrow(out.index_uv, out.indices, card.first_index, card.index_count);
            narrow(out.quad_index_uv, out.quad_indices, card.first_quad_index, card.quad_index_count);
        }
        // Equal face weights prevent a long adjacent span from owning a short
        // folded tip. Retain the fitted outward bevel as a smooth shading prior.
        std::vector<Vec3f> normals(vertices.size());
        const auto indices = std::span(out.indices).subspan(card.first_index, card.index_count);
        for (U32 k = 0; k < indices.size(); k += 3) {
            const U32 a = indices[k] - card.first_vertex, b = indices[k + 1] - card.first_vertex,
                      c = indices[k + 2] - card.first_vertex;
            const auto p = vertex_position(vertices[a]);
            const auto face = cross(vertex_position(vertices[b]) - p, vertex_position(vertices[c]) - p);
            const auto expected = cross(fit[b].position - fit[a].position, fit[c].position - fit[a].position);
            if (!(dot(face, frame.world_direction(expected)) > 0.f) || !std::isfinite(length(face)))
                throw SolveError(MTG_LIMIT_EXCEEDED, "Settled ribbon loses triangle winding in float world units");
            const auto n = unit(expected);
            for (auto j : {a, b, c})
                normals[j] = normals[j] + n;
        }

        // Keep the physical polyline in canonical units until publication.
        // A translation must not alter which rows land on the sparse rod.
        Path path(count);
        for (U32 i = 0; i < count; ++i) {
            const auto first = i * columns;
            auto &k = path[i];
            const auto left = fit[first].position;
            Vec3f offsets{};
            const float raised = emit.crest.arched && columns == 3 && !wind
                                     ? smooth(((left.z - src.cranial.head_center.z) / radius - .56f) / .32f)
                                     : 0.f;
            for (U32 j = first; j < first + columns; ++j) {
                if (emit.courses[id].fitted_lock() || raised > 0.f) {
                    // The convex crown of the lock receives direct light.
                    // Shade both shoulders where adjacent clumps occlude it.
                    const bool spine = j == first + 1;
                    const float base = emit.courses[id].fitted_lock() ? (spine ? 1.21f : .64f) : 1.f;
                    const bool open_petal = blade && emit.courses[id].petal && emit.ctx.analysis.flow.has_updo_bun;
                    const float gain =
                        open_petal ? (spine ? 1.69f : .73f)
                        : blade    ? (spine ? 1.36f : .42f)
                                   : std::lerp(base, spine ? (dense ? 1.06f : 1.37f) : (dense ? .66f : .44f), raised);
                    for (int c = 0; c < 3; ++c)
                        vertices[j].linear_rgba[c] = std::min(1.f, vertices[j].linear_rgba[c] * gain);
                }
                // Round the centre of each overpass and shade the tucked
                // edges so adjacent plies retain their individual relief.
                if (braided) {
                    const auto a = fit[(i > 3 ? i - 3 : 0) * columns + 1].position;
                    const auto b = fit[std::min(i + 3, count - 1) * columns + 1].position;
                    const float relief = dot(fit[first + 1].position - (a + b) * .5f, fit[first + 1].outward);
                    const float gain = (j == first + 1 ? 1.37f : .85f) *
                                       (1.f + .30f * std::clamp(relief / (.045f * radius), -1.f, 1.f));
                    for (int c = 0; c < 3; ++c)
                        vertices[j].linear_rgba[c] = std::min(1.f, vertices[j].linear_rgba[c] * gain);
                }
                const auto surface = unit(normals[j]);
                auto n = unit(blend(surface, fit[j].outward, .25f));
                if (columns == 3 && (emit.courses[id].fitted_lock() || raised > 0.f) && !dense) {
                    // A sampled cylindrical normal field is steeper at the
                    // shoulders than the chord of either half of the prism.
                    const auto axis = unit(fit[first + 2].position - left);
                    const auto spine = fit[first + 1].outward;
                    const float side = float(j - first) - 1.f;
                    const auto bevel = unit(spine + axis * ((blade ? 1.18f : .91f + .22f * raised) * side));
                    const float base = emit.courses[id].fitted_lock() ? .68f : 0.f;
                    if (dot(n, bevel) > .48f)
                        n = unit(blend(n, bevel, blade ? .87f : std::lerp(base, .85f, raised)));
                    // Preserve the azimuth of the rounded bevel, but limit its
                    // tilt relative to the actual settled face fan. At a tight
                    // return the two prism shoulders can have different limits.
                    const float max_slope = blade ? .393f : .386f; // Stay inside the geometric normal cone.
                    const float cosine = dot(surface, n);
                    if (cosine < 1.f / std::sqrt(1.f + max_slope * max_slope)) {
                        auto direction = unit(n - surface * cosine);
                        // At a hooked tip the chord can contain a longitudinal
                        // component. Open the bevel across the two face fans.
                        if (blade && side != 0.f) {
                            const auto opposite = unit(normals[first + (j == first ? 2 : 0)]);
                            const auto away = surface * dot(opposite, surface) - opposite;
                            if (dot(away, direction) > .12f)
                                direction = unit(blend(direction, unit(away), .80f));
                        }
                        n = unit(surface + direction * max_slope);
                    }
                }
                write(vertices[j].normal, frame.world_direction(n));
                k.n = k.n + n;
                offsets = offsets + (fit[j].position - left);
            }
            k.p = left + offsets * (1.f / columns);
            k.n = unit(k.n);
            k.braid = binding.sections[i];
        }

        AhCardsMotionGuide guide{};
        guide.first_point = U32(out.motion_points.size());
        guide.structural_lock_id = id;
        guide.component_id = binding.component;
        guide.attachment_component_id = binding.attachment;
        guide.feature_role = card.feature_role;
        guide.scalp_triangle = binding.pin.triangle;
        write(guide.scalp_barycentric, binding.pin.barycentric);
        guide.throat_index = invalid_id;

        auto &route = binding.hidden;
        // A coincident pin and emergence share one station, always at the pin.
        if (length(route.back().p - path.front().p) == 0.f)
            route.pop_back();
        guide.emergence_index = U32(route.size());
        if (binding.collar) {
            guide.group_kind = AH_CARD_MOTION_TAIL;
            guide.throat_index = int(guide.emergence_index);
        }
        route.push_back(path.front());
        const auto prefix = stations(route);
        const auto arc = stations(path);
        const float start = prefix.back(), total = start + arc.back();
        const auto add = [&](const Knot &k, const Section &s, float u) {
            AhCardsMotionPoint point{};
            const bool pin = out.motion_points.size() == guide.first_point;
            write(point.position, pin && src.scalp.is_explicit
                                      ? explicit_scalp_world_pin_position(src.scalp, binding.pin)
                                      : frame.world_position(k.p));
            write(point.tangent, frame.world_direction(s.t));
            write(point.normal, frame.world_direction(s.n));
            write(point.binormal, frame.world_direction(s.b));
            point.scalp_arc_u = u;
            point.braid_section = k.braid;
            out.motion_points.push_back(point);
        };
        for (U32 i = 0; i < guide.emergence_index; ++i) {
            const auto tangent = route[i + 1].p - route[i].p;
            add(route[i], orient(tangent, i ? route[i].n : path.front().n), prefix[i] / total);
        }

        const auto knots = visible_knots(arc, radius);
        Path rod;
        rod.reserve(knots.size());
        for (const auto i : knots)
            rod.push_back(path[i]);
        const auto basis = frames(rod);
        for (U32 j = 0; j < knots.size(); ++j)
            add(rod[j], basis[j], (start + arc[knots[j]]) / total);

        for (U32 i = 0, j = 0; i < count; ++i) {
            if (i == knots[j + 1] && i + 1 < count)
                ++j;
            const float a = arc[knots[j]], b = arc[knots[j + 1]];
            const float fraction = (arc[i] - a) / (b - a);
            const U32 first = i * columns;
            const auto left = vertex_position(vertices[first]);
            const auto across = vertex_position(vertices[first + columns - 1]) - left;
            const float thickness =
                columns == 3 ? length((vertex_position(vertices[first + 1]) - left) - across * .5f) : 0.f;
            out.motion_rows.push_back({card.first_vertex + first, columns, id, id, 0, card.layer_role,
                                       guide.emergence_index + j, fraction, (start + arc[i]) / total, length(across),
                                       thickness});
        }
        guide.point_count = U32(out.motion_points.size()) - guide.first_point;
        out.motion_guides.push_back(guide);
    }
}
} // namespace

void build_realistic_cards_v2(const CardV2Context &ctx, const GroomDraft &draft, const PointStorage &points,
                              CardV2Geometry &out) {
    Exposure exposure(ctx.analysis.source);
    const GuidePopulation guides(ctx, draft, points, exposure);

    const FeatureGeometry features{guides};
    CrestSurface crest(guides);
    OpenRibbonEmitter emit{ctx, out, guides.banks, guides.dye, crest};
    BundlePlanner plan{features, emit};
    plan.run();
    finalize_ribbons(emit);
    finish_realistic_motion(ctx, out, emit.plaits);
    shade_cavity(emit);
    if (crest.arched && guides.banks.inferred)
        plan.light_curtains();
}
} // namespace mtg
#endif
