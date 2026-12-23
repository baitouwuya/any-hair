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
namespace {
using namespace structural_math;
using U32 = std::uint32_t;

U32 budget(const CardV2Context &ctx) { return std::min(ctx.options.triangle_budget, card_v2_triangle_ceiling); }

float smooth(float x) {
    x = std::clamp(x, 0.f, 1.f);
    return x * x * (3.f - 2.f * x);
}
Vec3f blend(Vec3f a, Vec3f b, float t) { return a + (b - a) * t; }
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

bool sculpted(FeatureKind kind) { return kind == FeatureKind::braid_lobe || kind == FeatureKind::updo_coil; }

struct Strand {
    ScalpPin pin;
    ComponentId component, attachment;
    FeatureKind feature;
    Path path;
    bool stray{};
    std::span<const DraftPoint> route{}; // Hidden motion prefix, never swept as optical rows.
    FaceId plait{invalid_id};
    bool course{}; // An uninterrupted structural patch, with buried ends.
    bool collar{};
    std::vector<Vec3f> continuation; // Hidden follow-through down a measured lumen.
    bool coverage_rescue{}; // Candidate selected by the exterior coverage completer.
    bool crown_cap{};       // Primary analytical crown roof strip (spaced at 1.0*pitch).
    bool pinhole_seal{};    // Targeted crown-ray pinhole seal (at most 8 recessed lining strips).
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
    const PartingProfile &part = src.parting;
    const float r = src.cranial.skull_radius;
    const float gap = std::clamp(src.frame.scene_mm(.28f), .0022f * r, .0048f * r);
    const float below = std::max(.18f * r, src.frame.scene_mm(8));
    const float above = .34f * r;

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
        std::array<float, 4> stamps{INFINITY, INFINITY, INFINITY, INFINITY};

        bool covered(float depth, float tolerance) const {
            return std::ranges::any_of(
                stamps, [&](float stamp) { return std::isfinite(stamp) && std::abs(stamp - depth) <= tolerance; });
        }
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

    // Stamp only the dense cores of committed strips. A failed sweep or a
    // translucent flyaway must never occlude a later candidate in the queue.
    void record(std::span<const CardV2Row> rows, U32 columns, float core_pad = .18f, float axial_pad = .10f) {
        const float core_span = std::max(.1f, 1.f - 2.f * core_pad);
        const float axial_span = std::max(.1f, 1.f - 2.f * axial_pad);
        for (std::size_t i = 1; i < rows.size(); ++i) {
            const auto &a = rows[i - 1].position, &b = rows[i].position;
            const auto end = columns - 1;
            const float span = std::max(length(b[0] - a[0]), length(b[end] - a[end]));

            const int steps = 1 + int(std::min(2.f * span / pitch, float(size)));
            for (int j = 0; j < steps; ++j) {
                const float u = axial_pad + axial_span * (j + .5f) / steps;
                const auto left = blend(a[0], b[0], u), right = blend(a[end], b[end], u);
                const int count = 1 + int(std::min(length(right - left) / pitch, float(size)));
                for (int k = 0; k < count; ++k) {
                    const auto d = blend(left, right, core_pad + core_span * (k + .5f) / count) - center;
                    for (auto &view : views) {
                        const int index = pixel(view, d);
                        if (index < 0)
                            continue;
                        auto &c = view.cells[index];
                        const float depth = dot(d, view.n);
                        if (c.lo <= c.hi) {
                            const float span = std::max(.001f * r, c.hi - c.lo);
                            const int band = std::clamp(int(4.f * (depth - c.lo) / span), 0, 3);
                            c.stamps[std::size_t(band)] = depth;
                        }
                    }
                }
            }
        }
    }

    // Remaining projected room at the measured front or back surface.
    // Unobserved cells do not request material.
    float deficit(Vec3f p) const {
        const auto d = p - center;
        float value = 0.f;
        for (const auto &view : views) {
            const int index = pixel(view, d);
            if (index < 0)
                continue;
            const auto &c = view.cells[index];
            if (c.lo > c.hi)
                continue;
            const float z = dot(d, view.n);
            const float front = smooth(1.f - (c.hi - z) / (.16f * r));
            const float back = smooth(1.f - (z - c.lo) / (.16f * r));
            const float need = c.covered(z, .018f * r) ? 0.f : front + back;
            value += need;
        }
        return value;
    }
};

struct GuidePopulation {
    const CardV2Context &ctx;
    const GroomDraft &draft;
    const PointStorage &points;
    const Exposure &exposure;
    const SourceAnalysis &src = ctx.analysis.source;
    const FlowAndFeatures &flow = ctx.analysis.flow;
    const float radius = src.cranial.skull_radius;

    const CrownBanks banks{src, diverging_banks(ctx, draft)};

    std::vector<std::vector<U32>> followers;
    std::span<const DraftPoint> controls(const DraftCurve &c) const {
        return std::span(draft.points).subspan(c.points.first, c.points.count);
    }
    GuidePopulation(const CardV2Context &context, const GroomDraft &d, const PointStorage &p, const Exposure &e)
        : ctx(context), draft(d), points(p), exposure(e), followers(d.guide_curve_count) {
        for (U32 i = d.guide_curve_count; i < d.curves.size(); ++i) {
            auto id = d.curves[i].guide_curve_index;
            if (id >= 0 && U32(id) < followers.size())
                followers[id].push_back(i);
        }
    }
    // A gather is an attachment, not a face witness. A route can continue
    // well past it before reaching the correct island. Conversely a free
    // curl can have no witnesses at all. In that case keep its exposed arc,
    // tucking its launch slightly back into the overlapping layer so hanging
    // curls never start as detached floating tips in open air.
    U32 emergence(const DraftCurve &c) const {
        const auto path = std::span(draft.points).subspan(c.points.first, c.points.count);
        const U32 join = std::max(c.scalp_gather_end, c.authored_shell_entry);
        if (c.stem_routed || c.authored_shell_entry)
            return join;
        U32 first = c.points.count;
        U32 first_open = c.points.count;
        for (U32 j = join; j < path.size(); ++j) {
            const auto &q = path[j].sample;
            if (q.support.face >= 0) {
                first = j;
                break;
            }
            if (exposure.measure(q.position) < .22f)
                continue;
            first_open = std::min(first_open, j);
            if (nearest_exterior(src, q.position, .075f * radius, {{}, -1.f, c.source_component})) {
                first = j;
                break;
            }
        }
        if (first >= path.size())
            first = first_open;
        if (first + 1 >= path.size())
            return c.points.count;
        const bool updo_feature = c.braid_bundle >= 0 || c.updo_region == MTG_UPDO_COIL ||
                                  c.updo_region == MTG_UPDO_PLAIT || flow.relief_lobe(c.source_component);
        if (!updo_feature && flow.has_updo_bun && first > 0) {
            // Do not chop off visibly exposed swept-cap / side-wall segments
            // solely because the draft loses a scalp witness at the braid
            // shoulder. The source exterior is the authority here; the coarse
            // exposure stamp is only a conservative fallback.
            const auto exterior_backed = [&](const auto &sample) {
                if (sample.support.face >= 0 || exposure.measure(sample.position) >= .22f)
                    return true;
                return nearest_exterior(src, sample.position, .11f * radius, {{}, -1.f, c.source_component})
                    .has_value();
            };
            float ext_backed = 0.f;
            while (first > 0 && ext_backed < .48f * radius) {
                const auto &prev = path[first - 1].sample;
                if (!exterior_backed(prev))
                    break;
                ext_backed += length(path[first].sample.position - prev.position);
                --first;
            }
        }
        if (!updo_feature && first > join) {
            const auto center = src.cranial.head_center;
            const auto rel_first = (path[first].sample.position - center) * (1.f / radius);
            const bool anterior_bang = c.foreground_tier == MTG_TIER_FRINGE ||
                                       (c.feature >= 0 && flow.features[c.feature].kind == FeatureKind::bang) ||
                                       (rel_first.x > .32f && std::abs(rel_first.y) < .75f && rel_first.z > -.25f &&
                                        rel_first.z < .95f);
            const bool low_launch = path[first].sample.position.z < center.z - .18f * radius;
            const float tuck_limit = anterior_bang ? .36f * radius : low_launch ? .26f * radius : .06f * radius;
            float backed = 0.f;
            while (first > join && backed < tuck_limit) {
                const float step = length(path[first].sample.position - path[first - 1].sample.position);
                if (backed > 0.f && backed + step > tuck_limit)
                    break;
                if (anterior_bang) {
                    const auto &prev = path[first - 1].sample;
                    const bool near_ext =
                        prev.support.face >= 0 || exposure.measure(prev.position) >= .16f ||
                        nearest_exterior(src, prev.position, .15f * radius, {{}, -1.f, c.source_component})
                            .has_value();
                    if (!near_ext)
                        break;
                }
                --first;
                backed += step;
                if (!anterior_bang && low_launch &&
                    (exposure.measure(path[first].sample.position) < .12f ||
                     path[first].sample.position.z >= center.z - .10f * radius))
                    break;
            }
            if (!anterior_bang && first > join && path[first].sample.position.z < center.z - .35f * radius) {
                float rem = 0.f;
                for (U32 j = first + 1; j < path.size(); ++j)
                    rem += length(path[j].sample.position - path[j - 1].sample.position);
                if (rem < .32f * radius && exposure.measure(path[first].sample.position) > .24f)
                    return c.points.count;
            }
        }
        return first;
    }

    Path read(const DraftCurve &curve, U32 first, U32 end, bool with_color = true) const {
        Path path;
        path.reserve(end - first);
        for (U32 j = first; j < end; ++j) {
            const auto idx = curve.points.first + j;
            const auto &sample = draft.points[idx].sample;
            const float *n = points.surf_normal_xyz.data() + 3 * idx;
            const float *rgb = points.source_color_rgba.data() + 4 * idx;
            const auto face = sample.support.face;
            LinearRgb color{rgb[0], rgb[1], rgb[2]};
            // A routed curve can have no surface witness at all. Recover its
            // albedo before clustering, or the launch fallback bleeds into
            // every interpolated row. Never brighten an authored dark texel.
            if (with_color && face < 0 && color == ctx.solve.fallback_color) {
                auto hit = nearest_exterior(src, sample.position, .45f * radius, {{}, -1.f, curve.source_component});
                if (!hit)
                    hit = nearest_exterior(src, sample.position, radius);
                if (hit)
                    color = sample_base_color(ctx.mesh, hit->ref, color);
            }
            const int section =
                face >= 0 && !flow.braids.section_by_face.empty() ? flow.braids.section_by_face[face] : invalid_id;
            path.push_back({sample.position, src.frame.canonical_direction({n[0], n[1], n[2]}), color, 0.f, section});
        }
        return path;
    }

    Path evaluate(const DraftCurve &curve, U32 first) const {
        auto cv = controls(curve);
        auto knots = read(curve, 0, curve.points.count, false);
        if (cv.size() < 4)
            return Path(knots.begin() + first, knots.end());
        Path result;
        // Map the measured departure onto the actual spline, not a Bezier
        // span index. A macro control is generally not on the evaluated rail.
        float closest = INFINITY;
        std::size_t begin = 0;
        for (U32 i = 0; i + 3 < cv.size(); ++i) {
            const auto [a, b, c, d] = guide_bezier_span(cv, i);
            for (int k = i ? 1 : 0; k <= 4; ++k) {
                float u = k * .25f, v = 1.f - u;
                const auto p = (a * v + b * (3 * u)) * (v * v) + (c * (3 * v) + d * u) * (u * u);
                float t = (i + u) * (cv.size() - 1) / (cv.size() - 3);
                U32 j = std::min(U32(t), U32(cv.size() - 2));
                auto knot = between(knots[j], knots[j + 1], t - j);
                knot.p = p;
                if (first && i <= first + 1 && length(p - knots[first].p) < closest) {
                    closest = length(p - knots[first].p);
                    begin = result.size();
                }
                result.push_back(knot);
            }
        }
        result.erase(result.begin(), result.begin() + begin);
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
    if (length(exit - route.back().p) > 0.f)
        route.push_back({exit, {}, {}});
    return route;
}

void bind_rows(const SourceAnalysis &src, const Strand &strand, const Path &path, const Path &route,
               std::span<const float> prefix, std::span<const Section> basis, std::span<const CardV2Row> rows,
               U32 columns, CardV2Geometry &out) {
    const auto &frame = src.frame;
    const auto &card = out.cards.back();
    const auto id = U32(out.motion_guides.size());
    AhCardsMotionGuide guide{};
    guide.first_point = U32(out.motion_points.size());
    guide.structural_lock_id = id;
    guide.component_id = strand.component;
    guide.attachment_component_id = strand.attachment;
    guide.feature_role = card.feature_role;
    guide.scalp_triangle = strand.pin.triangle;
    write(guide.scalp_barycentric, strand.pin.barycentric);
    guide.throat_index = invalid_id;
    const float start = prefix.back();
    auto arc = stations(path);
    const float total = arc.back() + start;
    const auto add = [&](Vec3f p, const Section &s, float u, int braid) {
        AhCardsMotionPoint point{};
        write(point.position, frame.world_position(p));
        write(point.tangent, frame.world_direction(s.t));
        write(point.normal, frame.world_direction(s.n));
        write(point.binormal, frame.world_direction(s.b));
        point.scalp_arc_u = u;
        point.braid_section = braid;
        out.motion_points.push_back(point);
    };
    guide.emergence_index = U32(route.size() - 1);
    for (U32 i = 0; i < guide.emergence_index; ++i) {
        const auto tangent = route[i + 1].p - route[i].p;
        add(route[i].p, orient(tangent, i ? route[i].n : basis.front().n), prefix[i] / total, invalid_id);
        if (!i && src.scalp.is_explicit)
            write(out.motion_points.back().position, explicit_scalp_world_pin_position(src.scalp, strand.pin));
    }
    // Space the physical rod by arc, not by optical tessellation. Closely
    // packed particles soften the chain and overload transverse braid links.
    const float intervals = std::max(6.f, std::round(arc.back() / (.6f * src.cranial.skull_radius)));
    const float pitch = arc.back() / intervals;
    U32 segment = guide.emergence_index, begin = 0, end = 0;
    for (U32 i = 0; i < path.size(); ++i) {
        const float u = (start + arc[i]) / total;
        if (i == end) {
            add(path[i].p, basis[i], u, path[i].braid);
            if (i + 1 < path.size()) {
                if (i)
                    ++segment;
                begin = i;
                const float next = (std::floor(arc[i] / pitch) + 1.f) * pitch;
                do {
                    ++end;
                } while (end + 1 < path.size() && arc[end] < next);
            }
        }
        const float fraction = (arc[i] - arc[begin]) / (arc[end] - arc[begin]);
        const auto &v = rows[i].position;
        const float width = length(v[columns - 1] - v[0]);
        const float thickness = columns == 3 ? length(v[1] - (v[0] + v[2]) * .5f) : 0.f;
        out.motion_rows.push_back({card.first_vertex + columns * i, columns, U32(out.cards.size() - 1), id, 0,
                                   card.layer_role, segment, fraction, u, frame.world_length(width),
                                   frame.world_length(thickness)});
    }
    guide.point_count = U32(out.motion_points.size()) - guide.first_point;
    out.motion_guides.push_back(guide);
}

struct RibbonOccupancy {
    Vec3f p{}, t{};
    float width{};
    int layer{};
};

// The projected Exposure grid is intentionally permissive and cannot tell a
// real exterior hole from a hidden view.  This ledger is a separate 3-D witness
// over source-face centroids.  It is used only to spend the triangles left by
// the primary shingling plan on genuinely novel source surface, never to make
// another parallel copy of an already covered lock.
Vec3f face_center(const CanonicalMesh&, FaceId);

struct ExteriorCoverageLedger {
    struct Sample {
        Vec3f p{};
        FaceId face{invalid_id};
    };
    const SourceAnalysis *source{};
    float radius{}, cell{};
    std::vector<Sample> samples;
    std::vector<unsigned char> covered;
    std::size_t uncovered_count{};
    std::unordered_map<std::uint64_t, std::vector<FaceId>> grid;
    mutable std::vector<U32> scratch;
    mutable U32 stamp{};

    static float segment_distance_sq(Vec3f p, Vec3f a, Vec3f b) {
        const auto d = b - a;
        const float dd = dot(d, d);
        const float u = dd > 1e-20f ? std::clamp(dot(p - a, d) / dd, 0.f, 1.f) : 0.f;
        const auto q = a + d * u;
        return dot(p - q, p - q);
    }
    static float triangle_distance_sq(Vec3f p, Vec3f a, Vec3f b, Vec3f c) {
        const auto n = cross(b - a, c - a);
        const float nn = dot(n, n);
        if (nn > 1e-20f) {
            const auto q = p - n * (dot(p - a, n) / nn);
            const auto ab = b - a, ac = c - a, aq = q - a;
            const float d00 = dot(ab, ab), d01 = dot(ab, ac), d11 = dot(ac, ac);
            const float d20 = dot(aq, ab), d21 = dot(aq, ac);
            const float denom = d00 * d11 - d01 * d01;
            if (denom > 1e-20f) {
                const float v = (d11 * d20 - d01 * d21) / denom;
                const float w = (d00 * d21 - d01 * d20) / denom;
                if (v >= 0.f && w >= 0.f && v + w <= 1.f)
                    return dot(p - q, p - q);
            }
        }
        return std::min({segment_distance_sq(p, a, b), segment_distance_sq(p, b, c),
                         segment_distance_sq(p, c, a)});
    }
    std::tuple<int, int, int> cell_of(Vec3f p) const {
        const auto q = (p - source->cranial.head_center) * (1.f / std::max(cell, 1e-20f));
        return {int(std::floor(q.x)), int(std::floor(q.y)), int(std::floor(q.z))};
    }
    std::uint64_t key(int x, int y, int z) const {
        const auto ux = static_cast<std::uint64_t>(static_cast<std::int64_t>(x) + (1LL << 20));
        const auto uy = static_cast<std::uint64_t>(static_cast<std::int64_t>(y) + (1LL << 20));
        const auto uz = static_cast<std::uint64_t>(static_cast<std::int64_t>(z) + (1LL << 20));
        return (ux << 42) ^ (uy << 21) ^ uz;
    }
    void init(const SourceAnalysis &src) {
        source = &src;
        radius = src.cranial.skull_radius;
        cell = .055f * radius;
        samples.clear();
        grid.clear();
        covered.assign(src.faces.size(), 0);
        constexpr std::size_t max_ledger_faces = 18000;
        std::size_t exterior_faces = 0;
        for (const auto &face : src.faces)
            exterior_faces += face.classification == FaceClass::exterior;
        const std::size_t stride = std::max<std::size_t>(1, (exterior_faces + max_ledger_faces - 1) / max_ledger_faces);
        samples.reserve(std::min<std::size_t>(exterior_faces, max_ledger_faces));
        std::size_t exterior_index = 0;
        for (FaceId f = 0; f < FaceId(src.faces.size()); ++f) {
            if (src.faces[f].classification != FaceClass::exterior)
                continue;
            if ((exterior_index++ % stride) != 0)
                continue;
            const auto tri = src.mesh.triangles[f];
            const auto centroid = (src.mesh.vertices[tri[0]] + src.mesh.vertices[tri[1]] + src.mesh.vertices[tri[2]]) * (1.f / 3.f);
            samples.push_back({centroid, f});
            const auto [x, y, z] = cell_of(centroid);
            grid[key(x, y, z)].push_back(f);
        }
        uncovered_count = samples.size();
        scratch.assign(src.faces.size(), 0);
        stamp = 0;
    }
    template <typename Fn> void for_near(Vec3f lo, Vec3f hi, float pad, Fn &&fn) const {
        const auto [x0, y0, z0] = cell_of(lo - Vec3f{pad, pad, pad});
        const auto [x1, y1, z1] = cell_of(hi + Vec3f{pad, pad, pad});
        for (int x = x0; x <= x1; ++x)
            for (int y = y0; y <= y1; ++y)
                for (int z = z0; z <= z1; ++z) {
                    const auto it = grid.find(key(x, y, z));
                    if (it == grid.end())
                        continue;
                    for (const FaceId face : it->second)
                        fn(face);
                }
    }
    bool is_anterior_bang(Vec3f p) const {
        if (!source)
            return false;
        const auto rel = (p - source->cranial.head_center) * (1.f / std::max(radius, 1e-20f));
        return rel.x > .32f && std::abs(rel.y) < .76f && rel.z > -.58f && rel.z < .98f;
    }
    void mark_triangle(Vec3f a, Vec3f b, Vec3f c, bool is_lining = false) {
        if (!source)
            return;
        const float tol = .050f * radius;
        const float bang_tol = .024f * radius;
        const auto lo = Vec3f{std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
        const auto hi = Vec3f{std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
        for_near(lo, hi, tol, [&](FaceId face) {
            if (covered[face])
                return;
            const auto tri = source->mesh.triangles[face];
            const auto p = (source->mesh.vertices[tri[0]] + source->mesh.vertices[tri[1]] +
                            source->mesh.vertices[tri[2]]) * (1.f / 3.f);
            const bool bang_face = is_anterior_bang(p);
            // A recessed skull LINING strip behind the forehead never covers hanging bangs.
            if (is_lining && bang_face)
                return;
            const float face_tol = bang_face ? bang_tol : tol;
            if (std::min({triangle_distance_sq(source->mesh.vertices[tri[0]], a, b, c),
                          triangle_distance_sq(source->mesh.vertices[tri[1]], a, b, c),
                          triangle_distance_sq(source->mesh.vertices[tri[2]], a, b, c),
                          triangle_distance_sq(p, a, b, c)}) <= face_tol * face_tol) {
                covered[face] = 1;
                if (uncovered_count > 0)
                    --uncovered_count;
            }
        });
    }
    void mark_rows(std::span<const CardV2Row> rows, U32 columns, bool is_lining = false) {
        for (std::size_t i = 1; i < rows.size(); ++i)
            for (U32 j = 0; j + 1 < columns; ++j) {
                const auto a = rows[i - 1].position[j], b = rows[i - 1].position[j + 1];
                const auto c = rows[i].position[j + 1], d = rows[i].position[j];
                mark_triangle(a, b, c, is_lining);
                mark_triangle(a, c, d, is_lining);
            }
    }
    U32 novelty(const Path &path, bool bang_only = false) const {
        if (!source || path.size() < 2)
            return 0;
        ++stamp;
        if (!stamp) {
            std::fill(scratch.begin(), scratch.end(), 0);
            stamp = 1;
        }
        U32 result = 0;
        const float tol = (bang_only ? .024f : .050f) * radius;
        for (std::size_t i = 1; i < path.size(); ++i) {
            const auto a = path[i - 1].p, b = path[i].p;
            const float pad = tol + std::max(path[i - 1].width, path[i].width);
            const auto lo = Vec3f{std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
            const auto hi = Vec3f{std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
            for_near(lo, hi, pad, [&](FaceId face) {
                if (covered[face] || scratch[face] == stamp)
                    return;
                const auto tri = source->mesh.triangles[face];
                const auto p = (source->mesh.vertices[tri[0]] + source->mesh.vertices[tri[1]] +
                                source->mesh.vertices[tri[2]]) * (1.f / 3.f);
                const bool bang_face = is_anterior_bang(p);
                if (bang_only && !bang_face)
                    return;
                if (std::min({segment_distance_sq(source->mesh.vertices[tri[0]], a, b),
                              segment_distance_sq(source->mesh.vertices[tri[1]], a, b),
                              segment_distance_sq(source->mesh.vertices[tri[2]], a, b),
                              segment_distance_sq(p, a, b)}) <= pad * pad) {
                    scratch[face] = stamp;
                    result += (bang_only ? 1u : (bang_face ? 3u : 1u));
                }
            });
        }
        return result;
    }
    std::size_t uncovered() const { return uncovered_count; }
    FaceId best_uncovered(const FlowAndFeatures *flow = nullptr, std::span<const unsigned char> skipped = {},
                          bool bang_only = false) const {
        FaceId best = invalid_id;
        float score = -INFINITY;
        for (const auto &s : samples) {
            if (covered[s.face] || (!skipped.empty() && skipped[s.face]) ||
                (flow && (s.face < 0 || flow->feature_by_face[s.face] < 0)))
                continue;
            const bool bang_face = is_anterior_bang(s.p);
            if (bang_only && !bang_face)
                continue;
            const auto &face = source->faces[s.face];
            const float z = (s.p.z - source->cranial.head_center.z) / std::max(radius, 1e-20f);
            float candidate = .25f * face.twice_area * std::max(0.1f, 1.f + .35f * z) +
                              (z > .25f ? .001f * z : 0.f);
            if (bang_face)
                candidate *= 2.5f;
            if (candidate > score) {
                score = candidate;
                best = s.face;
            }
        }
        return best;
    }
    std::vector<FaceId> cluster(FaceId seed, float reach) const {
        std::vector<FaceId> result;
        if (seed < 0 || !source)
            return result;
        const auto p = face_center(source->mesh, seed);
        for_near(p, p, reach, [&](FaceId face) {
            if (!covered[face])
                result.push_back(face);
        });
        return result;
    }
};

std::uint64_t ribbon_occupancy_key(int x, int y, int z) {
    const auto ux = static_cast<std::uint64_t>(static_cast<std::int64_t>(x) + (1LL << 20));
    const auto uy = static_cast<std::uint64_t>(static_cast<std::int64_t>(y) + (1LL << 20));
    const auto uz = static_cast<std::uint64_t>(static_cast<std::int64_t>(z) + (1LL << 20));
    return (ux << 42) ^ (uy << 21) ^ uz;
}

struct OpenRibbonEmitter {
    const CardV2Context &ctx;
    CardV2Geometry &out;
    Exposure &exposure;
    const CrownBanks &banks;
    const SourceAnalysis &src = ctx.analysis.source;
    const float radius = src.cranial.skull_radius;
    const float margin = src.frame.canonical_mm(ctx.solve.head_clearance_mm);

    U32 used() const { return U32(out.indices.size() / 3); }
    U32 left() const { return budget(ctx) - used(); }
    U32 inner{};
    std::vector<FaceId> plaits;
    // A compact occupancy witness for the emitted optical ribbons. It is
    // intentionally independent of the final card index buffers so rejected
    // candidates never poison the deficit ledger or the motion mapping.
    std::vector<RibbonOccupancy> occupancy;
    std::unordered_map<std::uint64_t, std::vector<U32>> occupancy_grid;
    ExteriorCoverageLedger coverage;
    static constexpr float occupancy_cell = .18f;

    void init_coverage() { coverage.init(src); }

    int optical_layer(U32 role) const {
        if (role == AH_CARD_LAYER_LINING)
            return 0;
        if (role == AH_CARD_LAYER_BASE)
            return 1;
        return 2; // BODY and BREAKUP share the visible optical lane.
    }
    std::uint64_t occupancy_key(Vec3f p) const {
        const auto q = (p - src.cranial.head_center) * (1.f / (occupancy_cell * radius));
        return ribbon_occupancy_key(int(std::floor(q.x)), int(std::floor(q.y)), int(std::floor(q.z)));
    }
    bool redundant(const Path &path, U32 role, bool rescue = false, bool crown_cap = false, bool bang = false) const {
        if (path.size() < 3 || occupancy.empty())
            return false;
        const int layer = optical_layer(role);
        constexpr int samples = 9;
        int matched = 0;
        for (int sample = 0; sample < samples; ++sample) {
            const float u = float(sample) / float(samples - 1) * float(path.size() - 1);
            const std::size_t i = std::min<std::size_t>(path.size() - 1, std::size_t(std::lround(u)));
            const std::size_t lo = i ? i - 1 : i;
            const std::size_t hi = std::min(path.size() - 1, i + 1);
            const Vec3f tangent = unit(path[hi].p - path[lo].p);
            const float radius_cells = std::max(1.f, path[i].width / (occupancy_cell * radius) + 1.f);
            const auto q = (path[i].p - src.cranial.head_center) * (1.f / (occupancy_cell * radius));
            const int cx = int(std::floor(q.x)), cy = int(std::floor(q.y)), cz = int(std::floor(q.z));
            if (rescue && !bang) {
                auto self_it = occupancy_grid.find(ribbon_occupancy_key(cx, cy, cz));
                if (self_it != occupancy_grid.end()) {
                    int same_cell = 0;
                    for (U32 id : self_it->second)
                        same_cell += occupancy[id].layer == layer;
                    if (same_cell >= 16)
                        return true;
                }
            }
            bool covered = false;
            for (int x = cx - int(std::ceil(radius_cells)); x <= cx + int(std::ceil(radius_cells)) && !covered; ++x)
                for (int y = cy - int(std::ceil(radius_cells)); y <= cy + int(std::ceil(radius_cells)) && !covered; ++y)
                    for (int z = cz - int(std::ceil(radius_cells)); z <= cz + int(std::ceil(radius_cells)) && !covered; ++z) {
                        auto it = occupancy_grid.find(ribbon_occupancy_key(x, y, z));
                        if (it == occupancy_grid.end())
                            continue;
                        for (U32 id : it->second) {
                            const auto &old = occupancy[id];
                            if (old.layer != layer || std::abs(dot(tangent, old.t)) < .85f)
                                continue;
                            const float factor = (crown_cap && role == AH_CARD_LAYER_BODY) ? .52f
                                                 : bang                                    ? .58f
                                                                                           : .82f;
                            const float clearance = factor * std::max(path[i].width, old.width);
                            if (length(path[i].p - old.p) <= clearance) {
                                covered = true;
                                break;
                            }
                        }
                    }
            matched += covered;
        }
        return matched >= (rescue && !bang ? 5 : 6);
    }
    void record_occupancy(const Path &path, U32 role) {
        const int layer = optical_layer(role);
        constexpr int samples = 9;
        for (int sample = 0; sample < samples; ++sample) {
            const float u = float(sample) / float(samples - 1) * float(path.size() - 1);
            const std::size_t i = std::min<std::size_t>(path.size() - 1, std::size_t(std::lround(u)));
            const std::size_t lo = i ? i - 1 : i;
            const std::size_t hi = std::min(path.size() - 1, i + 1);
            const auto t = unit(path[hi].p - path[lo].p);
            const U32 id = U32(occupancy.size());
            occupancy.push_back({path[i].p, t, path[i].width, layer});
            occupancy_grid[occupancy_key(path[i].p)].push_back(id);
        }
    }
    // A common directional stencil for the three optical depths. Primary
    // courses establish the field; secondary layers may not cut across it.
    struct Cell {
        Vec3f dir{};
    };
    std::map<std::tuple<int, int, int>, Cell> comb;
    bool compatible(const Path &path, bool commit) {
        for (std::size_t i = 1; i < path.size(); ++i) {
            const auto a = path[i - 1].p, b = path[i].p;
            auto p = (a + b) * .5f;
            auto q = (p - src.cranial.head_center) * (1.f / radius);
            if (q.z < .48f || length(q) > 1.48f || std::abs(q.y) > .91f)
                continue;
            // Near a radial whorl pole, tangents legitimately radiate across all
            // 360 degrees; enforcing a single cell average there carves a bald ring.
            if (!banks.split && !ctx.analysis.flow.has_updo_bun && q.x * q.x + q.y * q.y < .34f * .34f)
                continue;
            auto n = dome_normal(src.cranial, p);
            auto dir = unit((b - a) - n * dot(b - a, n));
            int side = banks.split ? (src.parting.distance(p) < 0 ? -1 : 1) : 0;
            int x = int(std::floor(q.x * 9)), y = int(std::floor(q.y * 9));
            if (commit) {
                auto &cell = comb[{side, x, y}];
                cell.dir = cell.dir + dir;
            } else {
                Vec3f ref{};
                for (int u = x - 1; u <= x + 1; ++u)
                    for (int v = y - 1; v <= y + 1; ++v) {
                        auto it = comb.find({side, u, v});
                        if (it != comb.end())
                            ref = ref + unit(it->second.dir) * (u == x && v == y ? 3.f : 1.f);
                    }
                if (length(ref) > .5f && dot(dir, unit(ref)) < .62f)
                    return false;
            }
        }
        return true;
    }
    bool sweep(Path &path, std::vector<Section> &basis, std::span<CardV2Row> rows,
               std::span<std::array<Vec3f, 4>> normals, U32 columns, float arch, float floor, bool foundation,
               bool relief, bool coverage_rescue) const {
        const U32 segments = U32(path.size()) - 1;
        // Retry only from the unshifted rail, never accumulating edge offsets.
        // A moved row affects both neighboring spans and their transported
        // frames, so certify the entire candidate again before committing it.
        const int repair_limit = coverage_rescue ? 8 : 3;
        std::vector<float> width_floor(path.size(), 0.f);
        if (coverage_rescue)
            for (std::size_t i = 0; i < path.size(); ++i)
                width_floor[i] = std::max(.006f * radius, .08f * path[i].width);
        for (int pass = 0;; ++pass) {
            basis = frames(path);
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
                        path[j].width = coverage_rescue ? std::max(width_floor[j], fitted) : fitted;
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
                // A transverse launch can be wide *along* the crease. Fit
                // the root section to its polyline instead of pinching the
                // strip to a point. Leave room for its internal knot extrema.
                if (foundation && banks.near(k.p, k.width)) {
                    const auto &part = src.parting;
                    const float d = part.distance(k.p), side = std::copysign(1.f, d);
                    const float fit = smooth(1.f - std::abs(d) / (.28f * radius));
                    for (U32 j = 0; j < columns; ++j) {
                        auto &p = row.position[j];
                        p.y = std::lerp(p.y, part.at(p.x).y + d, fit);
                        if (j) {
                            const float room = banks.edge_room(row.position[j - 1], p, side);
                            shift.y = side * std::max(std::abs(shift.y), banks.gap * 1.1f - room);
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
                if (!banks.clear_span(rows[i], rows[i + 1], columns)) {
                    if (pass >= repair_limit) {
                        return false;
                    }
                    path[i].width = coverage_rescue ? std::max(width_floor[i], .55f * path[i].width) : .55f * path[i].width;
                    path[i + 1].width = coverage_rescue ? std::max(width_floor[i + 1], .55f * path[i + 1].width)
                                                        : .55f * path[i + 1].width;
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
                        k.width = coverage_rescue ? std::max(width_floor[index], fitted) : fitted;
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
                if (length(d) < .9f || dot(side, prevSide) < .24f || (i > 1 && dot(last, d) < .50f))
                    return false;
                last = d;
            }
            prevSide = side;
        }
        basis = frames(path);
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
    bool open_bank(Path &path, float band) const {
        if (!banks.split)
            return true;
        const auto &part = src.parting;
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
        const float lip = banks.gap + (.0008f + .0016f * band) * radius;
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
            // The lining is fitted directly to the seam in sweep().
            if (band > 0.f)
                k.width = std::min(k.width, 1.5f * (d - banks.gap) + .020f * radius);
        }
        return true;
    }

    bool emit(Strand strand, U32 role) {
        const bool foundation = role == AH_CARD_LAYER_LINING;
        if (strand.pin.triangle < 0 || left() < 16 || strand.path.size() < 2)
            return false;
        const bool base = role == AH_CARD_LAYER_BASE || role == AH_CARD_LAYER_LINING;
        const bool body = role == AH_CARD_LAYER_BODY;
        const bool relief = sculpted(strand.feature);
        const bool feature = relief || strand.feature == FeatureKind::ahoge ||
                             strand.feature == FeatureKind::decorative_curl || strand.feature == FeatureKind::drill;
        auto &raw = strand.path;
        const float band = foundation ? 0.f : base ? 1.f : body ? 2.f : strand.stray ? 4.f : 3.f;
        // The draft already contains loft, layer depth and oriented normals.
        // Clearance is a one-sided lower bound in sweep(), not a target shell.
        // Keep the optical bands radially ordered: the former floor only cleared the scalp,
        // so broad outer cards could still dip back through inner shingles.
        const float band_lift = foundation ? 0.f : (.002f + .0035f * band);
        const float floor = margin + (feature ? .008f : .010f) * radius + band_lift * radius;
        const bool is_bang = strand.feature == FeatureKind::bang || strand.feature == FeatureKind::cheek_petal;
        if (!strand.coverage_rescue && !open_bank(raw, strand.course ? 0.f : band))
            return false;
        if (!strand.pinhole_seal && redundant(raw, role, strand.coverage_rescue, strand.crown_cap, is_bang))
            return false;
        auto arc = stations(raw);
        const float span = arc.back();
        if (!(span > .065f * radius) || !std::isfinite(span))
            return false;
        const bool broad = base || relief || strand.course || strand.feature == FeatureKind::ahoge;
        const U32 columns = broad || (body && span < 2.45f * radius) ? 3u : 2u;
        float turn = 0;
        auto axes = frames(raw);
        for (std::size_t i = 1; i < axes.size(); ++i)
            turn += length(axes[i].t - axes[i - 1].t);
        const float detail = strand.course && !strand.collar ? 2.6f + 1.16f * span / radius + 1.21f * turn
                                                             : 3.5f + 1.5f * span / radius + 1.65f * turn;
        const U32 segments = strand.coverage_rescue
                                 ? std::clamp(U32(std::lround(detail * 1.35f)), columns == 2 ? 16u : 10u, 20u)
                                 : std::clamp(U32(std::lround(detail)), columns == 2 ? 14u : 8u, 20u);
        const U32 cost = 2 * segments * (columns - 1);
        // Fund backing from already committed outer triangles only; even
        // early termination or wholesale rejection cannot break inner < 35%.
        if (cost > left() || (base && 2 * (inner + cost) > used() - inner))
            return false;
        auto path = curvature_resample(raw, segments + 1);
        fair(path, .16f);
        std::vector<CardV2Row> rows(path.size());
        std::vector<std::array<Vec3f, 4>> normals(path.size());
        const float arch = relief ? .48f : strand.collar ? .34f : foundation ? .095f : base ? .14f : .19f;
        std::vector<Section> basis;
        bool swept = sweep(path, basis, rows, normals, columns, arch, floor,
                           foundation || (strand.course && !relief && !strand.collar), relief, strand.coverage_rescue);
        if (!swept && strand.coverage_rescue) {
            // A rescue ribbon is allowed to lose width, not its entire curl.
            // Rebuild from the untouched rail between attempts so a failed
            // clearance repair never accumulates a crooked half-shift.
            for (int retry = 1; retry <= 3 && !swept; ++retry) {
                path = curvature_resample(raw, segments + 1);
                fair(path, .16f);
                for (auto &k : path) {
                    k.width *= std::pow(.68f, float(retry));
                    k.p = k.p + k.n * (.006f * radius * retry);
                }
                swept = sweep(path, basis, rows, normals, columns, arch, floor,
                              foundation || (strand.course && !relief && !strand.collar), relief, true);
            }
        }
        if (!swept)
            return false;
        bool roof = !relief && !strand.collar && strand.feature != FeatureKind::ahoge;
        float path_deficit = 0.f;
        for (std::size_t i = 0; i < path.size(); i += 3)
            path_deficit += exposure.deficit(path[i].p);
        path_deficit /= std::max<std::size_t>(1, (path.size() + 2) / 3);
        // Directional comb rejection is useful on already covered roof lanes,
        // but it must not veto the only candidate crossing a measured hole.
        if (roof && !compatible(path, false) && path_deficit < .42f && !strand.coverage_rescue &&
            !strand.pinhole_seal && !coverage.novelty(path))
            return false;
        AhCardsV2CardRange range{};
        range.structural_lock_id = U32(out.motion_guides.size());
        range.component_id = strand.component;
        range.feature_role = card_v2_feature_role(strand.feature);
        range.flags = AH_CARD_V2_RANGE_WIDTH_UNOBSERVED | AH_CARD_V2_RANGE_DEPTH_UNOBSERVED;
        range.tip_archetype = foundation ? AH_CARD_V2_TIP_UNOBSERVED : AH_CARD_V2_TIP_TAPERED;
        range.layer_role = role;
        range.is_closed_tube = 0;
        range.tile_index = role == AH_CARD_LAYER_BREAKUP
                               ? realistic_breakup_tile(ctx, range.structural_lock_id, strand.stray)
                               : card_v2_tile_for_lock(ctx, role, range.structural_lock_id);
        // The UV interval is optical only. Never shorten the motion domain.
        arc = stations(path);
        const auto &tile = ctx.tiles[range.tile_index];
        const float start_u = strand.course ? .135f : foundation ? .10f : feature ? .055f : 0.f;
        // Collar and transition ribbons must finish on the real tail domain.  A
        // shortened common UV end makes every collar look like one horizontal shelf.
        const float end = strand.collar ? 1.f : strand.course ? .77f : foundation ? .90f : base ? .96f : 1.f;
        const float total = arc.back();
        const auto route = motion_route(src, strand, path.front().p);
        const auto prefix = stations(route);
        float previous = -1.f, last_motion = -1.f;
        for (auto &u : arc) {
            const float motion = (prefix.back() + u) / (prefix.back() + total);
            if (!(motion > last_motion))
                return false;
            last_motion = motion;
            // Keep both optical endpoints. On the short recessed course
            // localise the feather to the launch, so it does not expose a
            // scalp-wide stripe under the already tapered body roots.
            float t = u / total;
            if (foundation && banks.split)
                t += .18f * (1.f - t) * (1.f - t) * (1.f - std::exp(-18.f * t));
            u = std::lerp(start_u, end, t);
            const float v = std::lerp(tile.v0, tile.v1, u);
            if (!(v > previous))
                return false;
            previous = v;
        }
        if (!append_card_v2_grid(ctx, rows, columns, range, out))
            return false;
        const auto &card = out.cards.back();
        if (strand.coverage_rescue)
            out.coverage_rescue_cards.push_back(U32(out.cards.size() - 1));
        for (U32 i = 0; i <= segments; ++i)
            for (U32 j = 0; j < columns; ++j)
                write(out.vertices[card.first_vertex + columns * i + j].normal,
                      src.frame.world_direction(normals[i][j]));
        map_ribbon_strip_arc(tile, arc, columns, card, out);
        bind_rows(src, strand, path, route, prefix, basis, rows, columns, out);
        plaits.push_back(strand.plait);
        if (base)
            inner += cost;
        record_occupancy(path, role);
        // Transparent wispy BREAKUP cards (hero 35% / stray 12%) must never mark exterior
        // holes as "covered", otherwise missing bang chunks get masked by 1 stray fiber.
        if (role != AH_CARD_LAYER_BREAKUP)
            coverage.mark_rows(rows, columns, foundation);
        if (base || body) {
            exposure.record(rows, columns, base ? .16f : .28f, .09f);
            // Only let cap courses lock comb directions when a true split
            // parting or updo sweep owns the crown; on radial whorls let the
            // real measured locks establish each quadrant's flow direction.
            const bool allow_commit = !strand.course || banks.split || ctx.analysis.flow.has_updo_bun;
            if (roof && allow_commit)
                compatible(path, true);
        }
        return true;
    }
};

Vec3f face_center(const CanonicalMesh &mesh, FaceId id) {
    const auto t = mesh.triangles[id];
    return (mesh.vertices[t[0]] + mesh.vertices[t[1]] + mesh.vertices[t[2]]) * (1.f / 3.f);
}

std::optional<Strand> groom_prefix(const GuidePopulation &groom, Vec3f top, FeatureKind kind) {
    const float r = groom.radius;
    const bool plait = kind == FeatureKind::braid_lobe;
    const DraftCurve *best = nullptr;
    U32 prefix = 0;
    float closest = .50f * r;
    for (const auto &curve : groom.draft.curves) {
        if (curve.pin.triangle < 0 || curve.kind == CurveKind::macro_guide)
            continue;
        const auto path = std::span(groom.draft.points).subspan(curve.points.first, curve.points.count);
        for (U32 j = 1; j < path.size(); ++j) {
            const auto p = path[j].sample.position;
            if (p.z < top.z + .04f * r || p.z > top.z + closest)
                continue;
            const float score = length(p - top) + (plait == (curve.braid_bundle >= 0) ? 0.f : .16f * r);
            if (score < closest) {
                closest = score;
                best = &curve;
                prefix = j + 1;
            }
        }
    }
    if (!best)
        return {};
    Strand lock{best->pin, best->source_component, best->attachment_component, kind, {}};
    lock.route = std::span(groom.draft.points).subspan(best->points.first, prefix);
    return lock;
}
// A hook can descend alongside its stem. Use connected geodesic sections,
// not horizontal averages that would bridge the gap between the two limbs.
void island_lock(const GuidePopulation &groom, OpenRibbonEmitter &emit, FaceId tip, bool crest) {
    const auto &src = groom.src;
    const float r = groom.radius;
    const float roof = src.scalp.bvh.root_bounds.max.z;
    const auto center = [&](FaceId id) { return face_center(src.mesh, id); };
    const auto component = src.faces[tip].component;
    const auto apex = center(tip);
    std::vector<FaceId> island{tip};
    std::vector<float> dist(src.faces.size(), -1.f);
    dist[tip] = INFINITY;
    auto adjacent = [&](FaceId f, auto visit) {
        for (int j = 0; j < 3; ++j) {
            const auto twin = src.topology.twin[3 * std::size_t(f) + j];
            if (twin >= 0)
                visit(twin / 3);
        }
    };
    float area = 0.f, nearest = .82f * r;
    ScalpPin pin;
    FaceId stem = invalid_id;
    for (std::size_t i = 0; i < island.size(); ++i) {
        const auto f = island[i];
        const auto p = center(f);
        area += .5f * src.faces[f].twice_area;
        if (area > (crest ? 1.25f : 4.f) * r * r)
            return;
        if (!crest) {
            if (stem < 0 || p.z > center(stem).z)
                stem = f;
        } else if (const auto root = pin_to_scalp(src.scalp, p, nearest)) {
            nearest = length(scalp_pin_position(src.scalp, *root) - p);
            pin = *root;
            stem = f;
        }
        adjacent(f, [&](FaceId j) {
            const auto q = center(j);
            if (dist[j] < 0 && src.faces[j].component == component && (!crest || q.z > roof - .31f * r) &&
                std::hypot(q.x - apex.x, q.y - apex.y) < 1.2f * r) {
                dist[j] = INFINITY;
                island.push_back(j);
            }
        });
    }
    if (stem < 0 || island.size() < 12 || std::abs(apex.z - center(stem).z) < .24f * r)
        return;
    std::optional<Strand> prefix;
    if (!crest) {
        prefix = groom_prefix(groom, center(stem), FeatureKind::decorative_curl);
        if (!prefix)
            return;
        pin = prefix->pin;
    }
    using Entry = std::pair<float, FaceId>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<>> queue;
    dist[stem] = 0.f;
    queue.emplace(0.f, stem);
    float span = 0.f;
    while (!queue.empty()) {
        const auto [d, f] = queue.top();
        queue.pop();
        if (d > dist[f])
            continue;
        span = d;
        adjacent(f, [&](FaceId j) {
            const float next = d + length(center(j) - center(f));
            if (next < dist[j]) {
                dist[j] = next;
                queue.emplace(next, j);
            }
        });
    }
    if (!(span > .25f * r))
        return;
    Strand lock{pin,
                component,
                prefix ? prefix->attachment : component,
                crest ? FeatureKind::ahoge : FeatureKind::decorative_curl,
                {}};
    for (int i = 0; i <= 24; ++i) {
        const float u = float(i) / 24.f;
        Vec3f p{};
        float weight = 0.f, best = 0.f, moment = 0.f;
        FaceId support = invalid_id;
        for (auto f : island) {
            const float w = src.faces[f].twice_area * std::max(0.f, 1.f - std::abs(u - dist[f] / span) * 15.f);
            const auto delta = center(f) - apex;
            p = p + delta * w;
            moment += dot(delta, delta) * w;
            weight += w;
            if (w > best) {
                best = w;
                support = f;
            }
        }
        if (support < 0)
            continue;
        const auto color =
            sample_base_color(groom.ctx.mesh, {support, {1.f / 3, 1.f / 3, 1.f / 3}}, groom.ctx.solve.fallback_color);
        const auto mean = p * (1.f / weight);
        const float spread = std::sqrt(std::max(0.f, moment / weight - dot(mean, mean)));
        const float width = crest ? .068f * r : std::clamp(spread, .086f * r, .164f * r);
        lock.path.push_back({apex + mean, {}, color, width * (1.f - .74f * smooth((u - .68f) / .32f))});
    }
    if (lock.path.size() < 6)
        return;
    // The geodesic island starts at its first measured face, not at the
    // scalp. Ground a raised stem with a narrow base, not a floating cap.
    for (auto &k : lock.path)
        k.n = dome_normal(src.cranial, k.p);
    if (prefix) {
        // Bridge the detached lower curl smoothly back into its parent lock
        // instead of leaving an abrupt floating root in mid-air.
        const auto &rt = prefix->route;
        if (!rt.empty()) {
            std::size_t tuck = rt.size() - 1;
            float backed = 0.f;
            while (tuck > 0 && backed < .36f * r) {
                backed += length(rt[tuck].sample.position - rt[tuck - 1].sample.position);
                --tuck;
            }
            Path bridge;
            const auto &first_k = lock.path.front();
            const std::size_t count = rt.size() - tuck;
            bridge.reserve(count + 2);
            for (std::size_t j = tuck; j < rt.size(); ++j) {
                const auto p = rt[j].sample.position;
                const float t = count > 1 ? float(j - tuck) / float(count - 1) : 1.f;
                const float w = first_k.width * std::lerp(.45f, .92f, t);
                bridge.push_back({p, dome_normal(src.cranial, p), first_k.rgb, w});
            }
            if (!bridge.empty()) {
                const auto gap = length(first_k.p - bridge.back().p);
                if (gap > .08f * r) {
                    const auto mid_p = blend(bridge.back().p, first_k.p, .5f);
                    bridge.push_back({mid_p, dome_normal(src.cranial, mid_p), first_k.rgb, first_k.width * .96f});
                }
                lock.path.insert(lock.path.begin(), bridge.begin(), bridge.end());
            }
            lock.route = rt.first(tuck);
        } else {
            lock.route = rt;
        }
    } else {
        const auto root = scalp_pin_position(src.scalp, lock.pin);
        if (length(root - lock.path.front().p) > .02f * r)
            lock.path.insert(lock.path.begin(),
                             {root, scalp_normal(src.scalp, lock.pin), lock.path.front().rgb, .032f * r});
    }
    emit.emit(lock, AH_CARD_LAYER_BODY);
    for (auto &k : lock.path)
        k.width *= .55f;
    emit.emit(std::move(lock), AH_CARD_LAYER_BREAKUP);
}

// Two gaps cannot be solved by allocating more children: off-axis crests
// beyond the raised detector and detached terminal curls without a guide.
void isolated_features(const GuidePopulation &groom, OpenRibbonEmitter &emit) {
    const auto &src = groom.src;
    const float r = groom.radius;
    float peak = src.scalp.bvh.root_bounds.max.z + .27f * r;
    for (const auto &p : groom.draft.points)
        peak = std::max(peak, p.sample.position.z + .16f * r);
    FaceId crest = invalid_id;
    struct Island {
        FaceId low{invalid_id};
        float height{-INFINITY}, area{}, groom_end{INFINITY};
    };
    std::map<ComponentId, Island> islands;
    for (const auto &c : groom.draft.curves) {
        auto &island = islands[c.source_component];
        const auto tip = groom.draft.points[c.points.first + c.points.count - 1].sample.position;
        island.groom_end = std::min(island.groom_end, tip.z);
    }
    for (FaceId f = 0; f < FaceId(src.faces.size()); ++f) {
        const auto &face = src.faces[f];
        if (face.classification != FaceClass::exterior)
            continue;
        const auto p = face_center(src.mesh, f);
        if (p.z > peak && raised_region(src, groom.flow, f) < 0) {
            peak = p.z;
            crest = f;
        }
        auto &island = islands[face.component];
        island.height = std::max(island.height, p.z);
        island.area += .5f * face.twice_area;
        if (island.low < 0 || p.z < face_center(src.mesh, island.low).z)
            island.low = f;
    }
    if (crest >= 0)
        island_lock(groom, emit, crest, true);
    std::vector<std::pair<float, FaceId>> curls;
    for (const auto &[id, island] : islands) {
        if (island.low < 0 || island.area < .028f * r * r)
            continue;
        const auto low = face_center(src.mesh, island.low);
        const auto d = low - src.cranial.head_center;
        if (d.x > .10f * r && d.z < -.83f * r && island.height - low.z > .35f * r &&
            island.groom_end - low.z > .24f * r)
            curls.emplace_back(island.area, island.low);
    }
    std::ranges::sort(curls, std::greater{});
    for (std::size_t i = 0; i < std::min<std::size_t>(curls.size(), 4); ++i)
        island_lock(groom, emit, curls[i].second, false);
}

// Thin raised locks can lose all render children during rooting. Follow the
// original, measured raised-region track rather than widening a nearby bang.
void raised_locks(const GuidePopulation &groom, OpenRibbonEmitter &emit) {
    const auto &flow = groom.flow;
    const auto &src = groom.src;
    const auto &analysis = groom.ctx.analysis;
    std::map<int, std::vector<FaceId>> regions;
    for (FaceId f = 0; f < FaceId(src.faces.size()); ++f) {
        const int region = raised_region(src, flow, f);
        if (region >= 0 && flow.feature_by_face[f] >= 0 && std::isfinite(analysis.field.distance[f]))
            regions[region].push_back(f);
    }
    if (regions.empty())
        return;
    const auto field = card_directed_field(analysis, groom.ctx.solve);
    const auto limit = emit.used() + budget(groom.ctx) / 18;
    for (auto &[region, faces] : regions) {
        if (emit.used() >= limit)
            break;
        const auto apex = *std::max_element(faces.begin(), faces.end(), [&](FaceId a, FaceId b) {
            return analysis.field.distance[a] < analysis.field.distance[b];
        });
        auto rail = trace_card_flow(analysis, field, {apex, {1.f / 3, 1.f / 3, 1.f / 3}}, false, faces);
        if (!rail || rail->route.pin.triangle < 0)
            continue;
        Strand lock{rail->route.pin,
                    rail->lane.component,
                    src.faces[flow.raised_stems[region]].component,
                    FeatureKind::ahoge,
                    {}};
        for (std::size_t i = 0; i < rail->lane.points.size(); ++i) {
            const auto &sample = rail->lane.points[i];
            const auto color = sample_base_color(groom.ctx.mesh, sample.support, groom.ctx.solve.fallback_color);
            const float u = float(i) / float(rail->lane.points.size() - 1);
            lock.path.push_back({sample.position, rail->frames[i].frame.normal, color,
                                 groom.radius * (.050f - .035f * smooth((u - .55f) / .45f))});
        }
        // The crest may be the sole surviving witness. Layer displaced
        // sections along its transported frame instead of duplicating a plane.
        if (lock.path.size() < 3)
            continue;
        auto basis = frames(lock.path);
        for (float d : {0.f, -.65f, .65f, -1.f, 1.f}) {
            auto blade = lock;
            for (std::size_t j = 0; j < blade.path.size(); ++j) {
                auto &k = blade.path[j];
                k.p = k.p + (basis[j].b * d + basis[j].n * (.31f - .35f * d * d)) * k.width;
                k.width *= .95f - .35f * std::abs(d);
            }
            emit.emit(std::move(blade), d == 0 ? AH_CARD_LAYER_BASE : AH_CARD_LAYER_BODY);
        }
    }
}

// A guide supplies the trajectory. Its children measure transverse size;
// they are never independently drawn as competing crown trajectories.
struct SectionEvidence {
    struct Rail {
        Strand strip;
        float weight;
        unsigned family;
    };
    const GuidePopulation &g;
    const SourceAnalysis &src = g.src;
    const FlowAndFeatures &flow = g.flow;
    float R = g.radius;
    Vec3f head = src.cranial.head_center;
    std::vector<Rail> rails;
    std::vector<PlaitAxis> axes;
    std::array<std::array<Vec3f, 21>, 21> roof{};
    int cell(float x) const { return std::clamp(int(std::lround(x * 9 / R)) + 10, 0, 20); }
    Vec3f direction(Vec3f p, Vec3f fallback) const {
        int x = cell(p.x - head.x), y = cell(p.y - head.y);
        Vec3f t{};
        for (int i = std::max(x - 2, 0); i <= std::min(20, x + 2); ++i)
            for (int j = std::max(y - 2, 0); j <= std::min(20, y + 2); ++j) {
                auto a = unit(roof[i][j]);
                float weight = std::max(.0f, dot(a, fallback));
                t = t + a * (weight / (1 + (x - i) * (x - i) + (y - j) * (y - j)));
            }
        return unit(fallback + unit(t) * .48f);
    }
    explicit SectionEvidence(const GuidePopulation &population)
        : g(population), axes(measured_plait_axes(g.ctx.analysis, g.draft)) {
        for (U32 id = 0; id < g.draft.guide_curve_count; ++id) {
            auto &c = g.draft.curves[id];
            if (c.pin.triangle < 0 || c.points.count < 3)
                continue;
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
            if (flow.relief_lobe(c.source_component) || (kind == FeatureKind::updo_coil && flow.has_updo_bun))
                continue;
            if (kind == FeatureKind::braid_lobe && !axes.empty())
                continue;
            const auto start = g.emergence(c);
            if (start + 1 >= c.points.count)
                continue;
            auto raw = g.evaluate(c, start);
            if (raw.size() < 2)
                continue;
            float span = stations(raw).back();
            if (span < .115f * R)
                continue;
            auto path = resample(raw, stations(raw), 33);
            const bool fine = kind == FeatureKind::ahoge;
            const bool fringe = kind == FeatureKind::bang || kind == FeatureKind::cheek_petal;
            const auto tip = (path.back().p - head) * (1.f / R);
            const bool fall = tip.z < -1.5f;
            auto basis = frames(path);
            std::array<std::vector<float>, 9> offsets;
            auto &children = g.followers[id];
            // Closest compatible station rather than equal control indices:
            // followers may have a different buried prefix or a shorter hem.
            for (std::size_t n = 0; n < children.size(); n += std::max<std::size_t>(1, children.size() / 32)) {
                auto &child = g.draft.curves[children[n]];
                if (child.source_component != c.source_component)
                    continue;
                auto pts = g.controls(child);
                for (int j = 0; j <= 8; ++j) {
                    const int k = j * 4;
                    float best = .32f * R;
                    Vec3f sample{};
                    for (U32 i = std::max(child.scalp_gather_end, child.authored_shell_entry); i < pts.size(); ++i) {
                        auto d = pts[i].sample.position - path[k].p;
                        if (length(d) < best) {
                            best = length(d);
                            sample = d;
                        }
                    }
                    if (best < .32f * R)
                        offsets[j].push_back(std::abs(dot(sample, basis[k].b)));
                }
            }
            const float pitch = R * (fine ? .056f : fringe ? .073f : fall ? .109f : .102f);
            std::array<float, 9> widths;
            for (int i = 0; i <= 8; ++i)
                widths[i] = std::clamp(.64f * pitch + .68f * quantile(offsets[i], .78f, .6f * pitch), .74f * pitch,
                                       1.5f * pitch);
            float outer = 0;
            for (int i = 0; i <= 32; ++i) {
                auto &k = path[i];
                auto q = k.p - head;
                k.width = std::lerp(widths[i / 4], widths[std::min(8, i / 4 + 1)], (i % 4) * .25f);
                if (i % 4 == 0)
                    outer += g.exposure.measure(k.p) / 9.f;
                if (q.z > .42f * R && length(q) < 1.46f * R && !fine && !sculpted(kind)) {
                    roof[cell(q.x)][cell(q.y)] = roof[cell(q.x)][cell(q.y)] + basis[i].t;
                    k.n = dome_normal(src.cranial, k.p);
                }
            }
            unsigned family = fine ? 0 : fringe ? 1 : fall ? 2 : kind == FeatureKind::decorative_curl ? 3 : 4;
            float weight = (.32f + outer) * std::sqrt(std::clamp(span / R, .35f, 4.f)) *
                           (1.f + .13f * std::log1p(float(children.size())));
            Strand lock{c.pin, c.source_component,        c.attachment_component, kind, std::move(path),
                        false, g.controls(c).first(start)};
            rails.push_back({std::move(lock), weight, family});
        }

        // The guide prefix is deliberately sparse. Recover high-deficit exterior
        // lanes from the render suffix. The emitter's 3D occupancy gate keeps
        // only spatially novel candidates, spending freed triangles on holes.
        std::size_t seeded = 0;
        for (U32 id = g.draft.guide_curve_count; id < g.draft.curves.size() && seeded < 32; ++id) {
            auto &c = g.draft.curves[id];
            if (c.pin.triangle < 0 || c.points.count < 3 || c.kind == CurveKind::macro_guide ||
                c.kind == CurveKind::posterior_undercoat || c.kind == CurveKind::conformal_undercoat ||
                c.guide_curve_index < 0)
                continue;
            auto kind = c.feature >= 0 ? flow.features[c.feature].kind : FeatureKind::sheet;
            if (c.stem_routed)
                kind = FeatureKind::ahoge;
            else if (c.foreground_tier == MTG_TIER_FRINGE)
                kind = FeatureKind::bang;
            else if (c.foreground_tier == MTG_TIER_CHEEK)
                kind = FeatureKind::cheek_petal;
            const auto start = g.emergence(c);
            auto raw = g.evaluate(c, start);
            if (raw.size() < 4)
                continue;
            const float span = stations(raw).back();
            if (span < .11f * R)
                continue;
            auto path = resample(raw, stations(raw), 25);
            const bool fine = kind == FeatureKind::ahoge;
            const bool fringe = kind == FeatureKind::bang || kind == FeatureKind::cheek_petal;
            const auto tip = (path.back().p - head) * (1.f / R);
            const bool fall = tip.z < -1.5f;
            const float pitch = R * (fine ? .056f : fringe ? .073f : fall ? .109f : .102f);
            float deficit = 0.f, outer = 0.f;
            for (std::size_t i = 0; i < path.size(); i += 3) {
                deficit += g.exposure.deficit(path[i].p);
                outer += g.exposure.measure(path[i].p);
                if (path[i].p.z > head.z + .42f * R && length(path[i].p - head) < 1.46f * R && !sculpted(kind))
                    path[i].n = dome_normal(src.cranial, path[i].p);
                path[i].width = std::clamp(.68f * pitch, .74f * pitch, 1.5f * pitch);
            }
            deficit /= std::max<std::size_t>(1, (path.size() + 2) / 3);
            if (deficit < .18f)
                continue;
            const unsigned family = fine ? 0 : fringe ? 1 : fall ? 2 : kind == FeatureKind::decorative_curl ? 3 : 4;
            Strand lock{c.pin, c.source_component, c.attachment_component, kind, std::move(path),
                        false, g.controls(c).first(start)};
            rails.push_back({std::move(lock), (.35f + outer) * std::sqrt(std::clamp(span / R, .35f, 4.f)) *
                                                (1.f + 1.7f * deficit), family});
            ++seeded;
        }

    }
    // Find a real rooted driver for a free optical patch. The hidden route
    // stops at the nearest upstream station, not at the distal endpoint.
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
    LinearRgb tint(Vec3f p, SurfaceRef fallback = {}) const {
        auto hit = nearest_exterior(src, p, .21f * R);
        if (hit)
            fallback = hit->ref;
        return fallback.face < 0 ? g.ctx.solve.fallback_color
                                 : sample_base_color(g.ctx.mesh, fallback, g.ctx.solve.fallback_color);
    }
};

struct CoveragePlan {
    const SectionEvidence &e;
    OpenRibbonEmitter &emit;
    const GuidePopulation &g = e.g;
    const SourceAnalysis &src = g.src;
    const FlowAndFeatures &flow = g.flow;
    float R = e.R;
    Vec3f head = e.head;
    float lod = std::sqrt(float(budget(g.ctx)) / card_v2_triangle_ceiling);
    bool compact = budget(g.ctx) < 11000;
    std::vector<Strand> crown;

    // Integrate one signed streamline family for the whole cap. All three
    // courses share the same lateral seed order and measured roof heights.
    void cap() {
        const auto &part = src.parting;
        bool split = g.banks.split;
        float lo = split ? part.knots.front().x : head.y - .84f * R;
        float hi = split ? part.knots.back().x : head.y + .84f * R;
        int count = std::clamp(int(std::ceil((hi - lo) / R * (9 + 5 * lod))), 10, 34);
        float pitch = (hi - lo) / count;
        for (int i = 0; i <= count; ++i)
            for (int sign : {-1, 1}) {
                if (!split && sign < 0)
                    continue;
                float seed = lo + pitch * i;
                Vec3f p =
                    split ? Vec3f{seed, part.at(seed).y, part.at(seed).z} : Vec3f{head.x + .91f * R, seed, head.z + R};
                Path rail;
                for (int j = 0; j <= 32; ++j) {
                    const float u = j / 32.f;
                    Vec3f dir = split ? Vec3f{0, float(sign), 0} : Vec3f{-1, 0, 0};
                    if (split && !flow.tail_ties.empty())
                        dir.x = -.55f * smooth(u);
                    if (!split && flow.has_updo_bun)
                        dir.y = std::clamp((flow.updo_gather.y - p.y) / R, -.6f, .6f) * (.25f + .7f * u);
                    if (!split && part.mode == MTG_PART_WHORL)
                        dir.y = .32f * std::sin(circle * u);
                    auto t = e.direction(p, unit(dir));
                    if (split) {
                        if (j)
                            p.x += .03f * R * smooth(u * 4) * std::clamp(t.x, -.7f, .7f);
                        p.y =
                            part.at(p.x).y + sign * (g.banks.gap * 1.8f + (.94f + .06f * std::sin(2.37f * i)) * u * R);
                    } else {
                        p.x = head.x + (.91f - 1.88f * u) * R;
                        if (j)
                            p.y += .059f * R * std::clamp(t.y, -.55f, .55f);
                    }
                    auto q = p - head;
                    auto r = src.cranial.head_radii;
                    const float rho = q.x * q.x / (r.x * r.x) + q.y * q.y / (r.y * r.y);
                    float z = head.z + r.z * std::sqrt(std::max(.08f, 1.07f - rho));
                    auto bed = crown_bed_hit(src, p.x, p.y);
                    if (!bed && rho > 1.f) {
                        if (rail.empty())
                            continue;
                        break;
                    }
                    p.z = bed ? std::clamp(bed->position.z - (split ? .032f : .042f) * R, z, z + .20f * R)
                              : z + .045f * R;
                    if (!rail.empty())
                        p.z = std::clamp(p.z, rail.back().p.z - .08f * R, rail.back().p.z + .08f * R);
                    auto color = bed ? sample_base_color(g.ctx.mesh, bed->ref, g.ctx.solve.fallback_color) : e.tint(p);
                    rail.push_back(
                        {p, dome_normal(src.cranial, p), color,
                         std::clamp(1.52f * pitch, .078f * R, .16f * R) * (1 - .43f * smooth((u - .71f) / .29f))});
                }
                if (rail.size() < 7)
                    continue;
                for (int k = 0; k < 6; ++k)
                    fair(rail, .65f);
                auto strand = e.anchor(rail.front().p, FeatureKind::sheet);
                if (auto pin = pin_to_scalp(src.scalp, rail.front().p, .5f * R)) {
                    strand.pin = *pin;
                    strand.route = {};
                }
                strand.course = true;
                strand.crown_cap = true;
                strand.path = std::move(rail);
                auto lining_seed = strand;
                for (int j = 0; j < 3; ++j) {
                    if (emit.emit(strand, AH_CARD_LAYER_BODY))
                        break;
                    for (auto &k : strand.path) {
                        k.p.z += .024f * R;
                        k.width *= .86f;
                    }
                }
                crown.push_back(std::move(lining_seed));
            }
    }
    void lining() {
        const bool radial_whorl = !g.banks.split && !flow.has_updo_bun;
        for (auto strand : crown) {
            for (auto &k : strand.path) {
                k.p = k.p - k.n * ((radial_whorl ? .014f : .032f) * R);
                k.width *= radial_whorl ? 1.44f : 1.28f;
            }
            if (!emit.emit(strand, AH_CARD_LAYER_LINING)) {
                for (auto &k : strand.path)
                    k.p.z += .024f * R;
                emit.emit(std::move(strand), AH_CARD_LAYER_LINING);
            }
        }
    }

    void hanging(const PlaitAxis &axis) {
        const auto &a = axis.stations;
        const int end = int(axis.hem);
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
            if (!a[j].peak && !(j && j < end && a[j].radius > 1.07f * std::max(a[j - 1].radius, a[j + 1].radius)))
                continue;
            if (!peaks.empty() && j - peaks.back() < 3) {
                if ((a[j].peak && !a[peaks.back()].peak) || a[j].radius > a[peaks.back()].radius)
                    peaks.back() = j;
            } else
                peaks.push_back(j);
        }
        std::vector<int> cuts{0};
        for (std::size_t j = 1; j < peaks.size(); ++j) {
            int k = peaks[j - 1] + 1;
            for (int i = k + 1; i < peaks[j]; ++i)
                if (a[i].radius < a[k].radius)
                    k = i;
            cuts.push_back(k);
        }
        cuts.push_back(end);
        for (std::size_t j = 1; j < cuts.size(); ++j)
            while (cuts[j] - cuts[j - 1] > 6)
                cuts.insert(cuts.begin() + j, cuts[j - 1] + 4);
        // Every interval gets a complete turn of coverage before the next
        // course. A waist is shared, but the two crossing strands have
        // opposite handedness and different over/under depth.
        int lanes = std::max(4, int(11 * lod));
        for (int layer = 0; layer < 2; ++layer) {
            if (layer && lod < .8f)
                break;
            int n = layer ? std::max(4, lanes / 2) : lanes;
            for (std::size_t segment = 1; segment < cuts.size(); ++segment) {
                int l = cuts[segment - 1], h = cuts[segment];
                float span = float(h - l);
                float widest = 0;
                for (int j = l; j <= h; ++j)
                    widest = std::max(widest, a[j].radius);
                for (int lane = 0; lane < n; ++lane) {
                    auto patch = root;
                    patch.course = true;
                    patch.crown_cap = true;
                    for (int j = 0; j < l; ++j)
                        patch.continuation.push_back(a[j].center);
                    float phase = circle * ((lane + .45f * layer) / n + float(segment % 3) / 3.f);
                    float turn = (segment % 2 ? 1.f : -1.f);
                    const auto tangent = unit(a[h].center - a[l].center);
                    const auto x = perpendicular(tangent, {1, 0, 0}), y = cross(x, tangent);
                    for (int j = 0; j <= 24; ++j) {
                        float u = j / 24.f;
                        float t = std::lerp(l - .23f * span, h + .23f * span, u);
                        auto q = sample(t);
                        if (t < 0)
                            q.center = q.center + tangent * (t * .12f * R);
                        if (t > float(a.size() - 1))
                            q.center = q.center + tangent * ((t - (a.size() - 1)) * .12f * R);
                        float pear = std::sin(.5f * circle * std::pow(u, 1.27f));
                        float theta = phase + turn * (u - .5f) * (layer ? .48f : 1.52f);
                        auto normal = x * std::cos(theta) + y * std::sin(theta);
                        float relief = .07f * std::cos(3 * theta + turn * circle * u);
                        float rad =
                            std::lerp(q.radius, widest, .32f) * ((layer ? .58f : .68f) + (.24f + relief) * pear);
                        float width = widest * (layer ? .92f : .59f) * (.64f + .49f * pear);
                        auto p = q.center + normal * rad;
                        patch.path.push_back({p, normal, e.tint(p, q.support), width, q.section});
                    }
                    for (int pass = 0; pass < 4; ++pass)
                        fair(patch.path, .72f);
                    if (!emit.emit(patch, layer ? AH_CARD_LAYER_BASE : AH_CARD_LAYER_BODY) && !layer) {
                        for (auto &k : patch.path)
                            k.width *= .72f;
                        emit.emit(std::move(patch), AH_CARD_LAYER_BODY);
                    }
                }
            }
        }

        // Three phase-shifted locks travel through successive waists. A
        // half-turn per lobe puts a different lock over the last one and
        // buries its return on the inside. These long arcs break up the
        // horizontal boundaries of the shorter filling courses.
        if (lod > .80f) {
            auto facing = unit(Vec3f{a.front().center.x - head.x, a.front().center.y - head.y, 0});
            if (length(facing) < .5f)
                facing = {-1, 0, 0};
            auto across = cross(facing, {0, 0, 1});
            for (int strand = 0; strand < 3; ++strand)
                for (int lane = -1; lane <= 1; lane += 2) {
                    for (int l = 0; l < end; l += 6) {
                        auto patch = root;
                        patch.course = true;
                        patch.crown_cap = true;
                        for (int j = 0; j < l; ++j)
                            patch.continuation.push_back(a[j].center);
                        for (int i = 0; i <= 36; ++i) {
                            float t = std::lerp(float(l) - .8f, std::min(float(end) + .55f, l + 6.8f), i / 36.f);
                            auto q = sample(t);
                            float u = t / end;
                            float angle = strand * circle / 3.f + u * circle * (cuts.size() - 1) / 3.f + .15f * lane;
                            auto n =
                                unit(across * std::sin(angle) + facing * (.77f * std::sin(2 * angle) + .18f * lane));
                            auto p = q.center + (across * (.85f * std::sin(angle)) +
                                                 facing * (.78f * std::sin(2 * angle) + .10f * lane)) *
                                                    q.radius;
                            if (t < 0)
                                p.z -= t * .12f * R;
                            patch.path.push_back({p, n, e.tint(p, q.support), q.radius * .51f, q.section});
                        }
                        for (int pass = 0; pass < 4; ++pass)
                            fair(patch.path, .52f);
                        emit.emit(std::move(patch), AH_CARD_LAYER_BODY);
                    }
                }
        }
        if (a.size() <= axis.hem + 1)
            return;
        for (int i = 0; i < lanes + 4; ++i) {
            auto tuft = root;
            tuft.crown_cap = true;
            for (int j = 0; j + 1 < end; ++j)
                tuft.continuation.push_back(a[j].center);
            for (int j = 0; j <= 24; ++j) {
                float u = j / 24.f, t = std::lerp(float(end) - 1.f, float(a.size() - 1) - .23f * (i % 5), u);
                auto q = sample(t);
                float angle = circle * i / (lanes + 4) + u * .52f;
                Vec3f radial{std::cos(angle), std::sin(angle), 0};
                auto p = q.center + radial * (q.radius * (.55f + .28f * std::sin(u * 3.f)));
                tuft.path.push_back({p, radial, e.tint(p, q.support),
                                     q.radius * .56f * (1 - .90f * smooth((u - .64f) / .36f)), q.section});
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
            if (flow.relief_lobe(id))
                group[id].push_back(face_center(src.mesh, i));
        }
        for (auto &[id, cloud] : group) {
            auto axis = unit(flow.relief_axes[id]);
            Vec3f center{};
            for (auto p : cloud)
                center = center + p * (1.f / cloud.size());
            Vec3f n = perpendicular(axis, dome_normal(src.cranial, center)), b = cross(axis, n);
            std::vector<float> axial, side, depth;
            for (auto p : cloud) {
                auto d = p - center;
                axial.push_back(dot(d, axis));
                side.push_back(std::abs(dot(d, b)));
                depth.push_back(std::abs(dot(d, n)));
            }
            float lo = quantile(axial, .01f, 0), hi = quantile(axial, .99f, 0);
            float width = std::max(.027f * R, quantile(side, .94f, 0)), rise = quantile(depth, .91f, 0);
            auto root = e.anchor(center + axis * lo, FeatureKind::braid_lobe, id);
            root.course = true;
            for (float lane : {0.f, -.56f, .56f}) {
                if (compact && lane != 0.f)
                    break;
                auto patch = root;
                for (int i = 0; i <= 16; ++i) {
                    float u = i / 16.f;
                    float belly = std::sin(u * circle * .5f);
                    auto p = center + axis * std::lerp(lo, hi, u) + b * (lane * width * (.64f + .35f * belly)) +
                             n * (rise * (.84f - .5f * std::abs(lane)) * belly);
                    patch.path.push_back({p, unit(n + b * lane), e.tint(p), width * (.38f + .41f * belly)});
                }
                emit.emit(std::move(patch), AH_CARD_LAYER_BODY);
            }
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

        // Fit a recessed continuous bed, then sweep the outside in broad
        // meridional locks. Pole tilt and changing azimuth carry the wrap
        // over the crown instead of stacking horizontal latitude rings.
        auto pole = unit(flow.updo_center - flow.updo_gather);
        auto east = perpendicular(pole, {0, 1, 0}), north = cross(pole, east);
        int n = std::max(13, int(36 * lod));
        for (int layer = 0; layer < 3; ++layer) {
            if ((compact && layer > 0) || (layer == 1 && lod < .80f))
                continue;
            int count = layer == 0 ? n : layer == 1 ? int(.68f * n) : n;
            for (int lane = 0; lane < count; ++lane) {
                auto patch = root;
                float phi = circle * (lane + .37f * layer) / count;
                const float endpoint_phase = .055f * std::sin(phi * 2.1f + 1.7f * float(layer));
                for (int j = 0; j <= 32; ++j) {
                    float u = j / 32.f, lat = std::lerp(3.03f, .045f, u);
                    float theta =
                        phi + (layer == 1 ? .49f : 1.42f) * u + .23f * std::sin(phi * 3 + .5f) * std::sin(lat) +
                        endpoint_phase * smooth((u - .70f) / .30f);
                    if (layer == 2)
                        theta += .41f * std::sin(2.6f * u);
                    auto spoke = east * std::cos(theta) + north * std::sin(theta);
                    auto v = pole * std::cos(lat) + spoke * std::sin(lat);
                    if (layer == 2) {
                        // Wrap a second lock around the first, not a second
                        // copy of the same pole. The crown turns over smoothly.
                        float sweep = std::lerp(-1.36f, 1.49f, u);
                        float latitude =
                            (float(lane) / (count - 1) - .5f) * 2.35f + .16f * std::sin(sweep * 1.7f + phi);
                        auto axis = unit(east * .72f + north * .65f + pole * .26f);
                        auto front = perpendicular(axis, pole);
                        v = axis * std::sin(latitude) +
                            (front * std::cos(sweep) + cross(axis, front) * std::sin(sweep)) * std::cos(latitude);
                    }
                    Vec3f delta{v.x * r.x, v.y * r.y, v.z * r.z};
                    auto normal = unit({v.x / r.x, v.y / r.y, v.z / r.z});
                    float lobe = std::sin(3 * phi + 1.2f * u) * std::sin(lat);
                    auto p = center + delta * ((layer == 1 ? .86f : layer == 2 ? 1.085f : .985f) + .058f * lobe);
                    if (auto hit = nearest_exterior(src, p, .22f * R)) {
                        if (dot(hit->normal, normal) > .18f)
                            p = p + normal * (.48f * dot(hit->position - p, normal));
                    }
                    float w = (layer == 2 ? .68f : 1.35f) * circle * std::max(r.x, r.y) / count;
                    patch.path.push_back({p, normal, e.tint(p), w * (.34f + .66f * std::sin(lat))});
                }
                for (int pass = 0; pass < 6; ++pass)
                    fair(patch.path, .62f);
                if (!emit.emit(patch, layer == 1 ? AH_CARD_LAYER_BASE : AH_CARD_LAYER_BODY) && layer == 0) {
                    for (auto &k : patch.path)
                        k.width *= .74f;
                    emit.emit(std::move(patch), AH_CARD_LAYER_BODY);
                }
            }
        }
    }
    void collars() {
        for (auto &tie : flow.tail_ties) {
            const auto peak = head + tie.center;
            const auto neck = peak - tie.axis * (.52f * R);
            auto start = neck - tie.axis * (.26f * R);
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
            for (auto &rail : e.rails)
                if (rail.family == 2)
                    for (auto &k : rail.strip.path)
                        observe(k.p);
            for (auto &c : std::span(g.draft.curves).subspan(g.draft.guide_curve_count)) {
                auto pts = g.controls(c);
                if (pts.empty() || pts.back().sample.position.z > head.z - R)
                    continue;
                for (auto &q : pts)
                    observe(q.sample.position);
            }
            float w = std::clamp(quantile(transverse, .84f, .19f) * R, 1.45f * tie.radius, .34f * R);
            float lengthOut = std::clamp(quantile(reach, .72f, .47f), .36f, .63f) * R;
            float descent = std::clamp(quantile(drop, .76f, .70f), .57f, .85f) * R;
            auto root = e.anchor(start, FeatureKind::sheet);
            root.course = root.collar = true;
            const int count = std::max(10, int(18 * lod));
            for (int layer = 0; layer < 2; ++layer)
                for (int i = 0; i < count; ++i) {
                    auto patch = root;
                    float theta = circle * (i + .5f * layer) / count;
                    // Offset each lane's exit by a small, deterministic phase so
                    // adjacent collar cards dissolve into the hanging tail instead
                    // of terminating on one ruler-straight line.
                    const float lane_phase = std::sin(theta * 2.0f + .71f * float(layer));
                    const float exit_scale = 1.f + .075f * lane_phase;
                    const float exit_drop = 1.f + .045f * std::cos(theta * 3.0f - .43f * float(layer));
                    auto center = [&](float t) {
                        // Common tangent at the apex; ordered travel never
                        // traverses the scalp route backwards into the exit.
                        auto apex = peak - Vec3f{0, 0, 1} * (tie.radius * .71f);
                        Vec3f a, b, c, d;
                        if (t < .5f) {
                            a = start;
                            b = neck + Vec3f{0, 0, .105f * R};
                            c = apex - out * (.21f * R);
                            d = apex;
                        } else {
                            a = apex;
                            b = apex + out * (.21f * R);
                            d = apex + out * (lengthOut * exit_scale) - Vec3f{0, 0, descent * exit_drop};
                            c = d + Vec3f{0, 0, descent * exit_drop * .64f};
                        }
                        float u = t < .5f ? 2 * t : 2 * t - 1, v = 1 - u;
                        return (a * v + b * (3 * u)) * (v * v) + (c * (3 * v) + d * u) * (u * u);
                    };
                    for (int j = 0; j <= 32; ++j) {
                        float u = j / 32.f;
                        auto t = unit(center(u + .002f) - center(u - .002f));
                        auto b = perpendicular(t, side);
                        auto n = unit(cross(b, t));
                        float width = std::lerp(.93f * tie.radius, w, .52f + .48f * smooth(std::abs(u - .38f) * 3));
                        // Taper only into the distal tail, never to zero at the
                        // collar apex; the feathered atlas handles the final tip.
                        width *= 1.f - .12f * smooth((u - .70f) / .30f);
                        auto radial = b * (width * std::sin(theta)) +
                                      n * (tie.radius * (1.08f + .5f * smooth((u - .54f) / .46f)) * std::cos(theta));
                        auto p = center(u) + radial * (layer ? .55f : .96f);
                        patch.path.push_back({p, unit(radial), e.tint(p), std::max(.055f * R, 5.9f * width / count)});
                    }
                    for (int j = 0; j < 4; ++j)
                        fair(patch.path, .62f);
                    emit.emit(std::move(patch), layer ? AH_CARD_LAYER_BASE : AH_CARD_LAYER_BODY);
                }
        }
    }

    // On a swept cap the natural transverse coordinate is azimuth around
    // the gather, not world Y. Each azimuth follows one meridian from the
    // hairline over the parietal wall, converging into the same mount.
    void gatheredCap() {
        const auto pole = unit(flow.updo_gather - head);
        auto east = perpendicular(pole, {0, 1, 0}), north = cross(pole, east);
        const int n = std::max(21, int(56 * lod));
        for (int course = 0; course < 2; ++course) {
            if (course && lod < .80f)
                break;
            for (int i = 0; i < n; ++i) {
                float theta = circle * (i + .47f * course) / n;
                Path path;
                // Slightly different distal angles tuck the cap into the headband
                // lip and remove the shared diagonal shelf at the lower edge.
                const float distal_angle = .075f + .050f * std::sin(theta * 1.7f + .9f * float(course));
                for (int j = 0; j <= 44; ++j) {
                    float u = j / 44.f, angle = std::lerp(2.91f, distal_angle, u);
                    float rot = theta + .24f * std::sin(angle) + .10f * std::cos(2 * theta) * u;
                    auto radial = east * std::cos(rot) + north * std::sin(rot);
                    auto d = pole * std::cos(angle) + radial * std::sin(angle);
                    // Do not bridge across the face or project the coil
                    // itself onto the underlying cranial shell.
                    if (d.z < -.84f || (d.x > .21f && d.z < .75f * d.x - .10f)) {
                        path.clear();
                        continue;
                    }
                    auto hit = ray_cast(src.mesh, src.exterior_bvh, head + d * (1.54f * R), d * (-1.f), .59f * R);
                    float radius = 1.18f * R;
                    bool usable = hit && !flow.relief_lobe(src.faces[hit->ref.face].component) &&
                                  (flow.plait_by_face.empty() || flow.plait_by_face[hit->ref.face] < 0);
                    if (usable)
                        radius = std::clamp(length(hit->position - head), 1.11f * R, 1.38f * R);
                    else if (path.empty() && d.z < .08f)
                        continue;
                    if (!path.empty())
                        radius = std::clamp(radius, length(path.back().p - head) - .066f * R,
                                            length(path.back().p - head) + .066f * R);
                    auto p = head + d * radius;
                    float width =
                        std::max(.065f * R, (compact ? 1.02f : 1.26f) * circle * radius * std::sin(angle) / n);
                    path.push_back(
                        {p, d, usable ? sample_base_color(g.ctx.mesh, hit->ref, g.ctx.solve.fallback_color) : e.tint(p),
                         width});
                }
                if (path.size() < 7)
                    continue;
                for (int j = 0; j < 7; ++j)
                    fair(path, .64f);
                for (auto &k : path)
                    k.p = k.p - k.n * ((course ? .006f : .066f) * R);
                auto strand = e.anchor(path.front().p, FeatureKind::sheet);
                strand.path = std::move(path);
                strand.course = true;
                strand.crown_cap = course == 0;
                if (!course && i % 2 == 0)
                    crown.push_back(strand);
                if (!emit.emit(strand, AH_CARD_LAYER_BODY)) {
                    for (auto &k : strand.path) {
                        k.width *= .82f;
                        k.p = k.p + k.n * (.036f * R);
                    }
                    emit.emit(std::move(strand), AH_CARD_LAYER_BODY);
                }
            }
        }
    }
    void sweptWalls() {
        if (flow.tail_ties.empty())
            return;
        for (float sign : {-1.f, 1.f}) {
            Vec3f target;
            {
                auto it = std::ranges::find_if(flow.tail_ties, [&](const auto &t) { return t.center.y * sign > 0; });
                if (it == flow.tail_ties.end())
                    continue;
                target = head + it->center - it->axis * (.43f * R);
            }
            int n = std::max(9, int(18 * lod));
            for (int i = 0; i < n; ++i) {
                float h = (i + .5f) / n;
                Path path;
                for (int j = 0; j <= 24; ++j) {
                    float u = j / 24.f;
                    float phi = std::lerp(1.08f, 2.30f, u);
                    float lat = std::lerp(-.70f + 1.02f * h, .34f + .56f * h, smooth(u));
                    Vec3f normal{std::cos(phi) * std::cos(lat), sign * std::sin(phi) * std::cos(lat), std::sin(lat)};
                    auto rad = src.cranial.head_radii;
                    auto p = head + Vec3f{rad.x * normal.x, rad.y * normal.y, rad.z * normal.z} + normal * (.13f * R);
                    p = blend(p, target, .46f * smooth((u - .60f) / .4f));
                    auto hit = nearest_exterior(src, p, .27f * R);
                    if (!hit)
                        continue;
                    p = p + normal * (.72f * dot(hit->position - p, normal));
                    path.push_back(
                        {p, normal, sample_base_color(g.ctx.mesh, hit->ref, g.ctx.solve.fallback_color), .122f * R});
                }
                if (path.size() < 12)
                    continue;
                for (int k = 0; k < 6; ++k)
                    fair(path, .66f);
                auto strand = e.anchor(path.front().p, FeatureKind::sheet);
                strand.path = std::move(path);
                strand.course = true;
                emit.emit(std::move(strand), AH_CARD_LAYER_BODY);
            }
        }
    }

    bool shingle(const SectionEvidence::Rail &rail, int pass, U32 role) {
        auto strand = rail.strip;
        bool fine = role == AH_CARD_LAYER_BREAKUP, base = role == AH_CARD_LAYER_BASE;
        strand.stray = fine && pass % 2 == 0;
        auto &path = strand.path;
        // Reject tiny upstream micro-fragments (e.g. 4-point apex stubs on H35)
        // from spawning dot-like breakup clutter on the crown apex.
        const float rail_span = stations(path).back();
        if (fine && rail_span < .16f * R && path.front().p.z > head.z + .55f * R)
            return false;
        const bool delicate = strand.feature == FeatureKind::bang ||
                              strand.feature == FeatureKind::decorative_curl ||
                              strand.feature == FeatureKind::cheek_petal ||
                              strand.feature == FeatureKind::thin_wisp ||
                              strand.feature == FeatureKind::ahoge;
        auto basis = frames(path);
        // Reserve wide alternating shingle offsets for broad crown/posterior
        // sheets. On bangs, temple locks, and curls, alternating lateral offsets
        // duplicate locks into chunky stair-steps and cross-grain blotches.
        float lateral = pass == 0 ? 0.f : ((pass % 2) ? -1 : 1) * (.56f + .22f * (pass / 2));
        if (delicate)
            lateral *= (strand.feature == FeatureKind::bang || strand.feature == FeatureKind::decorative_curl)
                           ? .18f
                           : .24f;
        const bool is_bang = strand.feature == FeatureKind::bang;
        for (std::size_t j = 0; j < path.size(); ++j) {
            float u = float(j) / (path.size() - 1);
            auto &k = path[j];
            float depth = base ? -.28f : fine ? .34f : .07f + .08f * (pass % 3);
            if (delicate && !base)
                depth *= .55f;
            float width = k.width;
            float fan = .65f + .35f * smooth(u * 3.f);
            k.p = k.p + (basis[j].b * (lateral * fan) + basis[j].n * depth) * width;
            k.width = width * (base ? 1.18f : fine ? (strand.stray ? .15f : .32f) : is_bang ? .98f : .85f);
            const float root_w = is_bang ? (.90f + .10f * smooth(u / .12f)) : (.63f + .37f * smooth(u / .13f));
            const float tip_drop = base ? .62f : is_bang ? .68f : .93f;
            k.width *= root_w * (1 - tip_drop * smooth((u - .77f) / .23f));
        }
        // Only trim conflicting proximal cap launches on broad sheets when a
        // true directional cap (split parting or gathered updo) owns the crown.
        // Never scalp bangs, curls, or 360-degree radial whorl locks (which
        // otherwise carve a bald ring around the crown apex or temple notches).
        std::size_t cut = 0;
        const bool directional_cap = g.banks.split || flow.has_updo_bun;
        if (directional_cap && !delicate) {
            for (std::size_t j = 1; j + 5 < path.size(); ++j) {
                if (path[j].p.z < head.z + .37f * R || length(path[j].p - head) > 1.55f * R)
                    continue;
                if (!emit.compatible(Path{path[j - 1], path[j]}, false))
                    cut = j;
            }
        }
        // Keep a 2-station proximal overlap into the cap so trimmed sheets
        // transition seamlessly instead of leaving a bald seam or notch.
        if (cut > 2)
            cut -= 2;
        else
            cut = 0;
        if (cut) {
            for (std::size_t j = 0; j < cut; ++j)
                strand.continuation.push_back(path[j].p);
            path.erase(path.begin(), path.begin() + cut);
        }
        return emit.emit(std::move(strand), role);
    }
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
    std::optional<Strand> uncovered_draft_strand(U32 id) const {
        if (id >= g.draft.curves.size())
            return std::nullopt;
        const auto &c = g.draft.curves[id];
        if (c.pin.triangle < 0 || c.points.count < 4 || c.kind == CurveKind::posterior_undercoat ||
            c.kind == CurveKind::conformal_undercoat)
            return std::nullopt;
        const auto kind = draft_kind(c);
        const U32 start = g.emergence(c);
        if (start + 1 >= c.points.count)
            return std::nullopt;
        auto raw = g.evaluate(c, start);
        if (raw.size() < 4 || stations(raw).back() < .085f * R)
            return std::nullopt;
        const bool fine = kind == FeatureKind::ahoge;
        const bool fringe = kind == FeatureKind::bang || kind == FeatureKind::cheek_petal;
        const auto tip = (raw.back().p - head) * (1.f / R);
        const bool fall = tip.z < -1.5f;
        const float pitch = R * (fine ? .054f : fringe ? .072f : fall ? .100f : .092f);
        std::vector<float> radii;
        for (const auto &q : g.controls(c))
            if (q.radius > .001f * R && std::isfinite(q.radius))
                radii.push_back(q.radius);
        const float measured = radii.empty() ? pitch : quantile(radii, .65f, pitch);
        const float width = std::clamp(std::max(.74f * pitch, 1.45f * measured), .70f * pitch, 1.45f * pitch);
        auto path = curvature_resample(raw, 17);
        for (auto &k : path) {
            k.width = width;
            if (k.p.z > head.z + .38f * R && length(k.p - head) < 1.5f * R && !sculpted(kind))
                k.n = dome_normal(src.cranial, k.p);
        }
        Strand result{c.pin, c.source_component, c.attachment_component, kind, std::move(path), c.thin_tier,
                      g.controls(c).first(start)};
        result.coverage_rescue = true;
        return result;
    }
    void harvest_uncovered_draft_curves() {
        // Exact CELF lazy-greedy submodular maximization over all draft curves:
        // novelty(path) is monotonically non-increasing as exterior faces become covered,
        // so re-evaluating only the priority-queue head finds the exact highest-novelty
        // uncovered curve each round in O(1) amortized evaluations.
        struct Candidate {
            Strand strand;
            U32 id{};
        };
        std::vector<Candidate> pool;
        pool.reserve(std::min<std::size_t>(g.draft.curves.size(), 2048));
        struct Entry {
            U32 score{};
            U32 index{};
            bool operator<(const Entry &o) const { return score < o.score; }
        };
        std::priority_queue<Entry> pq;
        for (U32 id = 0; id < g.draft.curves.size(); ++id) {
            auto cand = uncovered_draft_strand(id);
            if (!cand)
                continue;
            const U32 score = emit.coverage.novelty(cand->path);
            if (score < 7u)
                continue;
            const U32 idx = U32(pool.size());
            pool.push_back({std::move(*cand), id});
            pq.push({score, idx});
        }
        int emitted_count = 0;
        while (!pq.empty() && emitted_count < 115 && emit.left() >= 32 && emit.coverage.uncovered()) {
            const auto top = pq.top();
            pq.pop();
            const U32 fresh = emit.coverage.novelty(pool[top.index].strand.path);
            if (fresh < 7u)
                continue;
            if (!pq.empty() && fresh < pq.top().score) {
                pq.push({fresh, top.index});
                continue;
            }
            if (emit.emit(std::move(pool[top.index].strand), AH_CARD_LAYER_BODY))
                ++emitted_count;
        }
    }
    void patch_uncovered_clusters() {
        const auto field = card_directed_field(g.ctx.analysis, g.ctx.solve);
        std::vector<unsigned char> skipped(src.faces.size(), 0);
        for (int round = 0; round < 24 && emit.left() >= 32 && emit.coverage.uncovered(); ++round) {
            const FaceId seed = emit.coverage.best_uncovered(&flow, skipped);
            if (seed < 0)
                break;
            // Mark a small local neighborhood as visited so failed seeds never stall the loop.
            for (const FaceId nf : emit.coverage.cluster(seed, .08f * R))
                skipped[nf] = 1;
            skipped[seed] = 1;
            // Trace freely across the exterior flow field first (unclipped by a tiny cluster)
            // so detached tips, side-ponytail plumes, and arched ahoge loops trace full locks.
            auto rail = trace_card_flow(g.ctx.analysis, field, {seed, {1.f / 3, 1.f / 3, 1.f / 3}}, false, {});
            if (!rail || rail->lane.points.size() < 4) {
                auto faces = emit.coverage.cluster(seed, .28f * R);
                const SculptedCardTip tip{{seed, {1.f / 3, 1.f / 3, 1.f / 3}}, field[seed], 1.f, false};
                rail = trace_sculpted_card_tip(g.ctx.analysis, field, tip, faces);
            }
            if (!rail || rail->route.pin.triangle < 0 || rail->lane.points.size() < 5)
                continue;
            Strand patch{rail->route.pin, rail->lane.component, src.faces[seed].component, FeatureKind::decorative_curl,
                         {}};
            patch.coverage_rescue = true;
            patch.path.reserve(rail->lane.points.size());
            for (std::size_t i = 0; i < rail->lane.points.size(); ++i) {
                const auto &q = rail->lane.points[i];
                const float u = float(i) / float(rail->lane.points.size() - 1);
                patch.path.push_back({q.position, rail->frames[i].frame.normal,
                                      sample_base_color(g.ctx.mesh, q.support, g.ctx.solve.fallback_color),
                                      std::lerp(.072f * R, .036f * R, smooth((u - .60f) / .40f))});
            }
            if (stations(patch.path).back() < .16f * R)
                continue;
            if (emit.coverage.novelty(patch.path) < 5u)
                continue;
            emit.emit(std::move(patch), AH_CARD_LAYER_BODY);
        }
    }
    bool seal_crown_pinholes() {
        if (emit.left() < 32)
            return false;
        const auto &frame = src.frame;
        const Vec3f radii = src.cranial.head_radii;
        const Vec3f w_center = frame.world_position(head);
        const Vec3f w_rad_dir = frame.world_direction(radii);
        const Vec3f w_radii{frame.world_length(std::abs(w_rad_dir.x)), frame.world_length(std::abs(w_rad_dir.y)),
                            frame.world_length(std::abs(w_rad_dir.z))};
        const float max_wr = std::max({w_radii.x, w_radii.y, w_radii.z});
        const float ray_len = 3.f * max_wr;
        const auto &out = emit.out;

        // Match exact world-space front cardinal axis from MotionBuild / crown_ray_coverage.
        const Vec3f wf_raw = frame.world_direction({1.f, 0.f, 0.f});
        const Vec3f w_front = std::abs(wf_raw.x) >= std::abs(wf_raw.y)
                                  ? Vec3f{wf_raw.x >= 0.f ? 1.f : -1.f, 0.f, 0.f}
                                  : Vec3f{0.f, wf_raw.y >= 0.f ? 1.f : -1.f, 0.f};

        struct Tri {
            Vec3f a, b, c;
        };
        std::vector<Tri> tris;
        const auto append_card_tris = [&](std::size_t first_idx, std::size_t idx_count) {
            const float z_cut = w_center.z + .15f * w_radii.z;
            for (std::size_t k = first_idx; k + 2 < first_idx + idx_count; k += 3) {
                const auto &va = out.vertices[out.indices[k]];
                const auto &vb = out.vertices[out.indices[k + 1]];
                const auto &vc = out.vertices[out.indices[k + 2]];
                const Vec3f a{va.position[0], va.position[1], va.position[2]};
                const Vec3f b{vb.position[0], vb.position[1], vb.position[2]};
                const Vec3f c{vc.position[0], vc.position[1], vc.position[2]};
                if (std::max({a.z, b.z, c.z}) < z_cut)
                    continue;
                tris.push_back({a, b, c});
            }
        };
        append_card_tris(0, out.indices.size());

        const auto ray_hits = [&](Vec3f orig, Vec3f dir, float tmax, std::size_t start_tri) -> bool {
            const float eps = 1e-7f * max_wr;
            for (std::size_t ti = start_tri; ti < tris.size(); ++ti) {
                const auto &tr = tris[ti];
                const Vec3f e1 = tr.b - tr.a, e2 = tr.c - tr.a;
                const Vec3f pvec = cross(dir, e2);
                const float det = dot(e1, pvec);
                if (std::abs(det) < 1e-12f)
                    continue;
                const float inv_det = 1.f / det;
                const Vec3f tvec = orig - tr.a;
                const float u = dot(tvec, pvec) * inv_det;
                if (u < -1e-4f || u > 1.0001f)
                    continue;
                const Vec3f qvec = cross(tvec, e1);
                const float v = dot(dir, qvec) * inv_det;
                if (v < -1e-4f || u + v > 1.0001f)
                    continue;
                const float t = dot(e2, qvec) * inv_det;
                if (t >= -eps && t <= tmax + eps)
                    return true;
            }
            return false;
        };

        struct Probe {
            Vec3f target_canon, orig_w, dir_w;
            bool covered{};
        };
        std::vector<Probe> probes;
        const std::array<Vec3f, 3> dirs{
            Vec3f{0.f, 0.f, 1.f},
            unit(Vec3f{0.f, 0.f, 1.f} + w_front * .88f),
            unit(Vec3f{0.f, 0.f, 1.f} - w_front * .88f),
        };
        for (int ix = 0; ix < 25; ++ix) {
            const float gx = -0.71f + 1.42f * float(ix) / 24.f;
            for (int iy = 0; iy < 25; ++iy) {
                const float gy = -0.71f + 1.42f * float(iy) / 24.f;
                const float r2 = gx * gx + gy * gy;
                if (r2 > .71f * .71f)
                    continue;
                const float gz = std::sqrt(std::max(0.f, 1.f - r2));
                const Vec3f u_pt{gx, gy, gz};
                const Vec3f target_w = w_center + Vec3f{gx * w_radii.x, gy * w_radii.y, gz * w_radii.z};
                for (const auto &d : dirs) {
                    if (dot({u_pt.x / w_radii.x, u_pt.y / w_radii.y, u_pt.z / w_radii.z}, d) <= 0.f)
                        continue;
                    const Vec3f orig = target_w + d * ray_len;
                    const Vec3f rd = d * -1.f;
                    if (!ray_hits(orig, rd, ray_len, 0)) {
                        const Vec3f target_c = frame.canonical_position(target_w);
                        // Respect the intentional open +/-gap parting valley on split crowns.
                        if (g.banks.split && target_c.x >= src.parting.knots.front().x &&
                            target_c.x <= src.parting.knots.back().x &&
                            std::abs(src.parting.distance(target_c)) <= g.banks.gap * 3.f)
                            continue;
                        probes.push_back({target_c, orig, rd, false});
                    }
                }
            }
        }
        if (probes.empty())
            return false;

        bool any_emitted = false;
        // Seal up to 12 uncovered crown pinhole clusters with recessed LINING strips.
        for (int attempt = 0; attempt < 12 && emit.left() >= 32; ++attempt) {
            int seed_idx = -1;
            for (int i = 0; i < int(probes.size()); ++i)
                if (!probes[i].covered) {
                    seed_idx = i;
                    break;
                }
            if (seed_idx < 0)
                break;
            // Average nearby uncovered probes into a tight local cluster center.
            Vec3f cluster{};
            int cnt = 0;
            for (const auto &pr : probes) {
                if (!pr.covered && length(pr.target_canon - probes[seed_idx].target_canon) < .14f * R) {
                    cluster = cluster + pr.target_canon;
                    ++cnt;
                }
            }
            const Vec3f center = cluster * (1.f / float(std::max(1, cnt)));
            probes[seed_idx].covered = true;

            const Vec3f u_center = unit(Vec3f{(center.x - head.x) / radii.x,
                                              (center.y - head.y) / radii.y,
                                              (center.z - head.z) / radii.z});
            const bool near_split = g.banks.split && g.banks.near(center, .24f * R);
            const float split_side = g.banks.split && src.parting.distance(center) < 0.f ? -1.f : 1.f;
            Vec3f fallback = std::abs(center.x - head.x) > .35f * R ? Vec3f{0.f, 1.f, 0.f} : Vec3f{-1.f, 0.f, 0.f};
            if (near_split)
                fallback = Vec3f{0.f, split_side, 0.f};
            Vec3f primary_dir =
                near_split ? perpendicular(u_center, fallback) : perpendicular(u_center, e.direction(center, fallback));
            if (length(primary_dir) < 1e-4f)
                primary_dir = perpendicular(u_center, fallback);
            primary_dir = unit(primary_dir);
            const std::array<Vec3f, 2> try_dirs{primary_dir, unit(cross(u_center, primary_dir))};

            const std::size_t before_idx = out.indices.size();
            const std::size_t before_tris = tris.size();
            bool emitted = false;
            for (const float seal_w : {near_split ? .135f * R : .175f * R, near_split ? .085f * R : .115f * R}) {
                for (int di = 0; di < 2 && !emitted; ++di) {
                    const Vec3f &arc_dir = try_dirs[std::size_t(di)];
                    const bool one_sided = near_split && di == 0;
                    Path rail;
                    // Near a split parting, march one-sided outward from the probe away
                    // from the valley so open_bank() and clear_span() never veto the seal.
                    const float ang0 = one_sided ? 0.f : -.19f;
                    const float ang1 = one_sided ? .34f : .19f;
                    for (int j = 0; j <= 12; ++j) {
                        const float ang = std::lerp(ang0, ang1, float(j) / 12.f);
                        const Vec3f u_pt = unit(u_center * std::cos(ang) + arc_dir * std::sin(ang));
                        Vec3f p = head + Vec3f{u_pt.x * radii.x, u_pt.y * radii.y, u_pt.z * radii.z};
                        const Vec3f n = dome_normal(src.cranial, p);
                        p = p + n * (.055f * R);
                        rail.push_back({p, n, e.tint(p), seal_w});
                    }
                    for (int pass = 0; pass < 3; ++pass)
                        fair(rail, .55f);

                    auto strand = e.anchor(rail.front().p, FeatureKind::sheet);
                    if (auto pin = pin_to_scalp(src.scalp, rail.front().p, .5f * R)) {
                        strand.pin = *pin;
                        strand.route = {};
                    }
                    strand.course = true;
                    strand.pinhole_seal = true;
                    strand.path = std::move(rail);

                    for (int tries = 0; tries < 4; ++tries) {
                        if (emit.emit(strand, AH_CARD_LAYER_LINING)) {
                            emitted = true;
                            break;
                        }
                        for (auto &k : strand.path)
                            k.p = k.p + k.n * (.022f * R);
                    }
                }
            }
            if (emitted && out.indices.size() > before_idx) {
                any_emitted = true;
                append_card_tris(before_idx, out.indices.size() - before_idx);
                for (auto &pr : probes)
                    if (!pr.covered && ray_hits(pr.orig_w, pr.dir_w, ray_len, before_tris))
                        pr.covered = true;
            }
        }
        return any_emitted;
    }
    void complete_anterior_bangs() {
        // Forehead bangs hang over the empty face cavity (no scalp/LINING behind them),
        // so any missing lock or semi-transparent root/edge opens straight to black void.
        // Run exact CELF lazy-greedy coverage over all anterior draft curves BEFORE pass 1..9
        // spends budget on the back hair, plus a recessed BASE undercoat behind the main bang locks.
        struct Candidate {
            Strand strand;
            U32 id{};
        };
        std::vector<Candidate> pool;
        pool.reserve(512);
        struct Entry {
            U32 score{};
            U32 index{};
            bool operator<(const Entry &o) const { return score < o.score; }
        };
        std::priority_queue<Entry> pq;
        for (U32 id = 0; id < g.draft.curves.size(); ++id) {
            const auto &c = g.draft.curves[id];
            if (c.pin.triangle < 0 || c.points.count < 4 || c.kind == CurveKind::posterior_undercoat ||
                c.kind == CurveKind::conformal_undercoat)
                continue;
            const auto pts = g.controls(c);
            bool touches_bangs = c.foreground_tier == MTG_TIER_FRINGE ||
                                 (c.feature >= 0 && flow.features[c.feature].kind == FeatureKind::bang);
            if (!touches_bangs) {
                for (std::size_t j = 0; j < pts.size(); j += 3)
                    if (emit.coverage.is_anterior_bang(pts[j].sample.position)) {
                        touches_bangs = true;
                        break;
                    }
            }
            if (!touches_bangs)
                continue;
            auto cand = uncovered_draft_strand(id);
            if (!cand)
                continue;
            cand->feature = FeatureKind::bang;
            // Full-bodied bang width with solid forehead roots and gently tapered feathered tips.
            for (std::size_t j = 0; j < cand->path.size(); ++j) {
                const float u = float(j) / float(std::max<std::size_t>(1, cand->path.size() - 1));
                const float root_w = .92f + .08f * smooth(u / .12f);
                const float tip_w = 1.f - .62f * smooth((u - .78f) / .22f);
                cand->path[j].width = std::clamp(cand->path[j].width * 1.12f, .055f * R, .125f * R) * root_w * tip_w;
            }
            const U32 score = emit.coverage.novelty(cand->path, true);
            if (score < 5u)
                continue;
            const U32 idx = U32(pool.size());
            pool.push_back({std::move(*cand), id});
            pq.push({score, idx});
        }
        const U32 reserve_floor = budget(g.ctx) / 5u;
        int emitted_body = 0;
        int emitted_base = 0;
        while (!pq.empty() && emitted_body < 38 && emit.left() >= std::max(32u, reserve_floor)) {
            const auto top = pq.top();
            pq.pop();
            const U32 fresh = emit.coverage.novelty(pool[top.index].strand.path, true);
            if (fresh < 5u)
                continue;
            if (!pq.empty() && fresh < pq.top().score) {
                pq.push({fresh, top.index});
                continue;
            }
            auto strand = std::move(pool[top.index].strand);
            auto backing = strand;
            if (emit.emit(std::move(strand), AH_CARD_LAYER_BODY)) {
                ++emitted_body;
                // Back high-impact bang locks with a slightly recessed dense BASE strip so
                // 50%-alpha BODY roots & 6%-alpha feathered edges never leak black void over the face.
                if (emitted_base < 14 && fresh >= 10u && emit.left() >= reserve_floor &&
                    emit.inner < .26f * std::max(1u, emit.used())) {
                    for (auto &k : backing.path) {
                        k.p = k.p - k.n * (.013f * R);
                        k.width *= 1.05f;
                    }
                    if (emit.emit(std::move(backing), AH_CARD_LAYER_BASE))
                        ++emitted_base;
                }
            }
        }

        // Flow-field fallback for any remaining anterior bang exterior clusters where draft
        // curves were sparse or stopped short of the forehead hairline.
        const auto field = card_directed_field(g.ctx.analysis, g.ctx.solve);
        std::vector<unsigned char> skipped(src.faces.size(), 0);
        for (int round = 0; round < 12 && emit.left() >= std::max(32u, reserve_floor); ++round) {
            const FaceId seed = emit.coverage.best_uncovered(&flow, skipped, true);
            if (seed < 0)
                break;
            for (const FaceId nf : emit.coverage.cluster(seed, .06f * R))
                skipped[nf] = 1;
            skipped[seed] = 1;
            auto rail = trace_card_flow(g.ctx.analysis, field, {seed, {1.f / 3, 1.f / 3, 1.f / 3}}, false, {});
            if (!rail || rail->lane.points.size() < 4) {
                auto faces = emit.coverage.cluster(seed, .24f * R);
                const SculptedCardTip tip{{seed, {1.f / 3, 1.f / 3, 1.f / 3}}, field[seed], 1.f, false};
                rail = trace_sculpted_card_tip(g.ctx.analysis, field, tip, faces);
            }
            if (!rail || rail->route.pin.triangle < 0 || rail->lane.points.size() < 4)
                continue;
            Strand patch{rail->route.pin, rail->lane.component, src.faces[seed].component, FeatureKind::bang, {}};
            patch.coverage_rescue = true;
            patch.path.reserve(rail->lane.points.size());
            for (std::size_t i = 0; i < rail->lane.points.size(); ++i) {
                const auto &q = rail->lane.points[i];
                const float u = float(i) / float(rail->lane.points.size() - 1);
                patch.path.push_back({q.position, rail->frames[i].frame.normal,
                                      sample_base_color(g.ctx.mesh, q.support, g.ctx.solve.fallback_color),
                                      std::lerp(.088f * R, .042f * R, smooth((u - .68f) / .32f))});
            }
            if (stations(patch.path).back() < .12f * R)
                continue;
            const U32 nov = emit.coverage.novelty(patch.path, true);
            if (nov < 5u)
                continue;
            auto backing = patch;
            if (emit.emit(std::move(patch), AH_CARD_LAYER_BODY) && emitted_base < 16 && nov >= 10u &&
                emit.left() >= reserve_floor && emit.inner < .26f * std::max(1u, emit.used())) {
                for (auto &k : backing.path) {
                    k.p = k.p - k.n * (.013f * R);
                    k.width *= 1.05f;
                }
                if (emit.emit(std::move(backing), AH_CARD_LAYER_BASE))
                    ++emitted_base;
            }
        }
    }
    void complete_exterior_coverage() {
        harvest_uncovered_draft_curves();
        patch_uncovered_clusters();
    }

    void fill() {
        // Deficit re-ranking balances sparse silhouette families with the
        // shared projected ledger. Limit each pass to a single child per rail.
        struct Choice {
            float score;
            std::size_t index;
        };
        const U32 cap = budget(g.ctx);
        U32 breakup = 0;
        bool lined = false;
        std::vector<unsigned char> rail_emissions(e.rails.size(), 0);
        for (int pass = 0; pass < 10 && emit.left() >= 24; ++pass) {
            std::array<std::vector<Choice>, 5> bins;
            for (std::size_t i = 0; i < e.rails.size(); ++i) {
                const auto &rail = e.rails[i];
                float need = 0;
                for (std::size_t j = 0; j < rail.strip.path.size(); j += 4)
                    need += g.exposure.deficit(rail.strip.path[j].p);
                bins[rail.family].push_back({rail.weight * (1.f + .18f * need), i});
            }
            for (auto &bin : bins)
                std::stable_sort(bin.begin(), bin.end(), [](auto &a, auto &b) { return a.score > b.score; });
            std::array<U32, 5> spent{};
            constexpr float share[]{.025f, .20f, .36f, .085f, .33f};
            std::array<std::size_t, 5> next{};
            while (emit.left() >= 24) {
                int pick = -1;
                float lowest = INFINITY;
                for (int j = 0; j < 5; ++j)
                    if (next[j] < bins[j].size() && spent[j] / share[j] < lowest) {
                        lowest = spent[j] / share[j];
                        pick = j;
                    }
                if (pick < 0)
                    break;
                auto idx = bins[pick][next[pick]++].index;
                if (rail_emissions[idx] >= 2)
                    continue;
                auto &rail = e.rails[idx];
                auto before = emit.used();
                const bool is_bang_rail = rail.strip.feature == FeatureKind::bang;
                bool base = emit.inner < .24f * before && 2 * (emit.inner + 64) < before - emit.inner;
                bool fine = pass > 0 && breakup < .19f * before && (!is_bang_rail || pass >= 2) &&
                            ((idx + pass) % 4 == 0 || pass == 2 || emit.left() < cap / 10);
                U32 role = base ? AH_CARD_LAYER_BASE : fine ? AH_CARD_LAYER_BREAKUP : AH_CARD_LAYER_BODY;
                if (shingle(rail, pass, role)) {
                    ++rail_emissions[idx];
                    spent[pick] += emit.used() - before;
                    if (role == AH_CARD_LAYER_BREAKUP)
                        breakup += emit.used() - before;
                }
            }
            // Emit crown LINING and complete the frontal bang curtain right after pass 0
            // so short/long hairstyles never starve the crown cap or forehead bangs.
            if (!lined) {
                lining();
                complete_anterior_bangs();
                lined = true;
            }
        }
        if (!lined)
            lining();
        complete_exterior_coverage();
    }
    void run() {
        if (flow.has_updo_bun && !g.banks.split)
            gatheredCap();
        else
            cap();
        collars();
        for (auto &axis : e.axes)
            hanging(axis);
        mounted();
        bun();
        sweptWalls();
        raised_locks(g, emit);
        isolated_features(g, emit);
        fill();
    }
};
} // namespace


Vec3f read3(const float (&v)[3]) { return {v[0], v[1], v[2]}; }
void write3(float (&v)[3], Vec3f p) {
    v[0] = p.x;
    v[1] = p.y;
    v[2] = p.z;
}

// Narrow-phase card clearance. The emitter already certifies each ribbon against
// the scalp; this pass resolves card-to-card crossings using per-row outward
// surface normals and longitudinal smoothing so curved ribbons glide cleanly over
// inner layers without opening holes in foundation/base scalp sheets or ballooning.
bool sat_separated(Vec3f a0, Vec3f a1, Vec3f a2, Vec3f b0, Vec3f b1, Vec3f b2, Vec3f axis, float eps) {
    const float len2 = dot(axis, axis);
    if (len2 < 1e-18f)
        return false;
    const float pad = eps * std::sqrt(len2);
    const float a_lo = std::min({dot(a0, axis), dot(a1, axis), dot(a2, axis)});
    const float a_hi = std::max({dot(a0, axis), dot(a1, axis), dot(a2, axis)});
    const float b_lo = std::min({dot(b0, axis), dot(b1, axis), dot(b2, axis)});
    const float b_hi = std::max({dot(b0, axis), dot(b1, axis), dot(b2, axis)});
    return a_hi < b_lo - pad || b_hi < a_lo - pad;
}

bool cards_triangles_cross(Vec3f a0, Vec3f a1, Vec3f a2, Vec3f b0, Vec3f b1, Vec3f b2, float eps) {
    const Vec3f ea0 = a1 - a0, ea1 = a2 - a1;
    if (sat_separated(a0, a1, a2, b0, b1, b2, cross(ea0, ea1), eps))
        return false;
    const Vec3f eb0 = b1 - b0, eb1 = b2 - b1;
    if (sat_separated(a0, a1, a2, b0, b1, b2, cross(eb0, eb1), eps))
        return false;
    const std::array<Vec3f, 3> ea{ea0, ea1, a0 - a2};
    const std::array<Vec3f, 3> eb{eb0, eb1, b0 - b2};
    for (const auto &a : ea)
        for (const auto &b : eb)
            if (sat_separated(a0, a1, a2, b0, b1, b2, cross(a, b), eps))
                return false;
    return true;
}

std::uint64_t hash_cell_xyz(int x, int y, int z) {
    const auto ux = static_cast<std::uint64_t>(static_cast<std::int64_t>(x) + (1LL << 20));
    const auto uy = static_cast<std::uint64_t>(static_cast<std::int64_t>(y) + (1LL << 20));
    const auto uz = static_cast<std::uint64_t>(static_cast<std::int64_t>(z) + (1LL << 20));
    return (ux << 42) ^ (uy << 21) ^ uz;
}

void deinterpenetrate_realistic_cards(const CardV2Context &ctx, CardV2Geometry &out) {
    const std::size_t n_cards = out.cards.size();
    if (n_cards < 2 || out.indices.size() < 6 || out.motion_guides.empty())
        return;
    const float R = ctx.analysis.source.cranial.skull_radius;
    const Vec3f head_center = ctx.analysis.source.cranial.head_center;

    struct CardMeta {
        U32 first_vertex{}, vertex_count{}, first_index{}, index_count{}, columns{}, rows{}, layer{};
        U32 row_offset{};
        Vec3f lo{}, hi{}, center{};
        float radial{};
    };

    std::vector<CardMeta> meta(n_cards);
    U32 total_rows = 0;
    for (U32 id = 0; id < n_cards; ++id) {
        const auto &r = out.cards[id];
        auto &m = meta[id];
        m.first_vertex = r.first_vertex;
        m.vertex_count = r.vertex_count;
        m.first_index = r.first_index;
        m.index_count = r.index_count;
        m.columns = r.index_count == (r.vertex_count / 2 - 1) * 6 ? 2u : 3u;
        m.rows = std::max(1u, r.vertex_count / m.columns);
        m.layer = r.layer_role;
        m.row_offset = total_rows;
        total_rows += m.rows;
    }

    // Track per-row cumulative outward lift and per-side (left/right wing) lateral
    // retraction so piercing edges pull cleanly out of neighboring cards without
    // opening gaps on non-intersecting sides or shrinking LINING/BASE scalp sheets.
    std::vector<float> cum_lift(total_rows, 0.f);
    std::vector<float> cum_left(total_rows, 1.f);
    std::vector<float> cum_right(total_rows, 1.f);
    std::vector<Vec3f> row_normals(total_rows);
    std::vector<Vec3f> row_centers(total_rows);
    std::vector<float> row_push(total_rows);
    std::vector<float> row_push_tmp(total_rows);
    std::vector<float> row_roll(total_rows); // signed wing tilt: -1 lifts left edge, +1 lifts right edge
    std::vector<float> row_left_req(total_rows);
    std::vector<float> row_right_req(total_rows);
    std::vector<float> row_wing_tmp(total_rows);
    std::vector<Vec3f> row_deltas(total_rows);

    // Map card_id -> slice of motion_rows indices once (avoids O(cards * motion_rows)).
    std::vector<std::vector<U32>> card_motion_rows(n_cards);
    for (U32 i = 0; i < out.motion_rows.size(); ++i)
        if (out.motion_rows[i].card_id < n_cards)
            card_motion_rows[out.motion_rows[i].card_id].push_back(i);

    const auto layer_rank = [](U32 layer) -> U32 {
        // NOTE: AH_CARD_LAYER_LINING == 3 in ABI, yet optically it is the innermost
        // recessed scalp layer (0: LINING < 1: BASE < 2: BODY < 3: BREAKUP).
        switch (layer) {
        case AH_CARD_LAYER_LINING:
            return 0u;
        case AH_CARD_LAYER_BASE:
            return 1u;
        case AH_CARD_LAYER_BODY:
            return 2u;
        case AH_CARD_LAYER_BREAKUP:
            return 3u;
        default:
            return 4u;
        }
    };
    const auto max_lift = [&](U32 layer) {
        const U32 rank = layer_rank(layer);
        // Keep LINING locked on the scalp foundation and BASE tightly anchored so
        // BASE never chases BODY outward, giving BODY/BREAKUP clean stratification headroom.
        return R * (rank == 0u ? 0.f
                    : rank == 1u ? .011f
                    : rank == 2u ? .038f
                    : rank == 3u ? .048f
                    : .052f);
    };
    const auto min_side_trim = [&](U32 layer) {
        // Non-destructive coverage policy: NEVER chew widths on LINING or BASE, and
        // keep BODY/BREAKUP near full width (tiny distal-tip taper only when lift saturates)
        // so bangs, temples, crowns, and curled waves never look chipped or patchy.
        const U32 rank = layer_rank(layer);
        if (rank <= 1u)
            return 1.f;
        return rank == 2u ? .90f : .86f;
    };

    const float cell = std::max(.012f * R, .18f * R);
    const float eps = 1e-7f * R;
    std::unordered_map<std::uint64_t, std::vector<U32>> grid;
    grid.reserve(n_cards * 6);
    std::vector<std::uint64_t> pair_keys;
    pair_keys.reserve(n_cards * 16);

    for (int iteration = 0; iteration < 10; ++iteration) {
        grid.clear();
        pair_keys.clear();
        std::fill(row_push.begin(), row_push.end(), 0.f);
        std::fill(row_roll.begin(), row_roll.end(), 0.f);
        std::copy(cum_left.begin(), cum_left.end(), row_left_req.begin());
        std::copy(cum_right.begin(), cum_right.end(), row_right_req.begin());

        for (U32 id = 0; id < n_cards; ++id) {
            auto &m = meta[id];
            m.lo = {INFINITY, INFINITY, INFINITY};
            m.hi = {-INFINITY, -INFINITY, -INFINITY};
            Vec3f sum{};
            for (U32 r = 0; r < m.rows; ++r) {
                Vec3f rc{}, rn{};
                for (U32 c = 0; c < m.columns; ++c) {
                    const auto &v = out.vertices[m.first_vertex + r * m.columns + c];
                    const auto p = read3(v.position);
                    m.lo.x = std::min(m.lo.x, p.x); m.lo.y = std::min(m.lo.y, p.y); m.lo.z = std::min(m.lo.z, p.z);
                    m.hi.x = std::max(m.hi.x, p.x); m.hi.y = std::max(m.hi.y, p.y); m.hi.z = std::max(m.hi.z, p.z);
                    rc = rc + p;
                    rn = rn + read3(v.normal);
                }
                rc = rc * (1.f / float(m.columns));
                sum = sum + rc;
                if (length(rn) < 1e-4f)
                    rn = rc - head_center;
                row_centers[m.row_offset + r] = rc;
                row_normals[m.row_offset + r] = unit(rn);
            }
            m.center = sum * (1.f / float(m.rows));
            m.radial = length(m.center - head_center);

            const auto cell_of = [&](float x) { return int(std::floor(x / cell)); };
            const int x0 = cell_of(m.lo.x), x1 = cell_of(m.hi.x), y0 = cell_of(m.lo.y), y1 = cell_of(m.hi.y),
                      z0 = cell_of(m.lo.z), z1 = cell_of(m.hi.z);
            for (int x = x0; x <= x1; ++x)
                for (int y = y0; y <= y1; ++y)
                    for (int z = z0; z <= z1; ++z)
                        grid[hash_cell_xyz(x, y, z)].push_back(id);
        }

        for (const auto &[_, ids] : grid) {
            const std::size_t k = ids.size();
            for (std::size_t i = 0; i < k; ++i) {
                for (std::size_t j = i + 1; j < k; ++j) {
                    const U32 lo = std::min(ids[i], ids[j]);
                    const U32 hi = std::max(ids[i], ids[j]);
                    pair_keys.push_back((std::uint64_t(lo) << 32) | std::uint64_t(hi));
                }
            }
        }
        std::sort(pair_keys.begin(), pair_keys.end());
        pair_keys.erase(std::unique(pair_keys.begin(), pair_keys.end()), pair_keys.end());

        // Precompute per-triangle AABBs once per iteration for rapid inner-loop culling.
        const std::size_t n_tris = out.indices.size() / 3;
        std::vector<Vec3f> tri_lo(n_tris), tri_hi(n_tris);
        for (std::size_t t = 0; t < n_tris; ++t) {
            const auto p0 = read3(out.vertices[out.indices[t * 3]].position);
            const auto p1 = read3(out.vertices[out.indices[t * 3 + 1]].position);
            const auto p2 = read3(out.vertices[out.indices[t * 3 + 2]].position);
            tri_lo[t] = {std::min({p0.x, p1.x, p2.x}), std::min({p0.y, p1.y, p2.y}), std::min({p0.z, p1.z, p2.z})};
            tri_hi[t] = {std::max({p0.x, p1.x, p2.x}), std::max({p0.y, p1.y, p2.y}), std::max({p0.z, p1.z, p2.z})};
        }

        for (const auto key : pair_keys) {
            const U32 ia = U32(key >> 32), ib = U32(key & 0xffffffffu);
            const auto &a = meta[ia];
            const auto &b = meta[ib];
            if (a.hi.x < b.lo.x || b.hi.x < a.lo.x || a.hi.y < b.lo.y || b.hi.y < a.lo.y ||
                a.hi.z < b.lo.z || b.hi.z < a.lo.z)
                continue;

            // Deterministic optical priority: outer rank glides over inner rank;
            // within the same rank, the slightly more outward (or higher-ID) shingle moves.
            const U32 ra = layer_rank(a.layer), rb = layer_rank(b.layer);
            bool a_moves = false;
            if (ra != rb)
                a_moves = ra > rb;
            else if (std::abs(a.radial - b.radial) > 1e-4f * R)
                a_moves = a.radial > b.radial;
            else
                a_moves = ia > ib;
            const U32 mover = a_moves ? ia : ib;
            const auto &mm = meta[mover];
            const U32 mrank = layer_rank(mm.layer);
            const U32 tris_per_seg_a = 2u * (a.columns - 1u);
            const U32 tris_per_seg_b = 2u * (b.columns - 1u);
            const float step = R * (.0024f + .0016f * mrank);
            const float step_cap = 2.0f * step;

            const U32 ta0 = a.first_index / 3u, ta1 = (a.first_index + a.index_count) / 3u;
            const U32 tb0 = b.first_index / 3u, tb1 = (b.first_index + b.index_count) / 3u;
            std::uint64_t hit_mask = 0;
            std::uint64_t hit_left_mask = 0;
            std::uint64_t hit_right_mask = 0;

            for (U32 ta = ta0; ta < ta1; ++ta) {
                const auto &alo = tri_lo[ta], &ahi = tri_hi[ta];
                if (ahi.x < b.lo.x || b.hi.x < alo.x || ahi.y < b.lo.y || b.hi.y < alo.y ||
                    ahi.z < b.lo.z || b.hi.z < alo.z)
                    continue;
                const auto a0 = read3(out.vertices[out.indices[ta * 3]].position);
                const auto a1 = read3(out.vertices[out.indices[ta * 3 + 1]].position);
                const auto a2 = read3(out.vertices[out.indices[ta * 3 + 2]].position);
                for (U32 tb = tb0; tb < tb1; ++tb) {
                    const auto &blo = tri_lo[tb], &bhi = tri_hi[tb];
                    if (ahi.x < blo.x || bhi.x < alo.x || ahi.y < blo.y || bhi.y < alo.y ||
                        ahi.z < blo.z || bhi.z < alo.z)
                        continue;
                    const auto b0 = read3(out.vertices[out.indices[tb * 3]].position);
                    const auto b1 = read3(out.vertices[out.indices[tb * 3 + 1]].position);
                    const auto b2 = read3(out.vertices[out.indices[tb * 3 + 2]].position);
                    if (!cards_triangles_cross(a0, a1, a2, b0, b1, b2, eps))
                        continue;
                    const U32 local_idx = a_moves ? (ta - ta0) : (tb - tb0);
                    const U32 tps = a_moves ? tris_per_seg_a : tris_per_seg_b;
                    const U32 seg = local_idx / tps;
                    if (seg < 62u) {
                        const std::uint64_t bit = std::uint64_t(3u) << seg;
                        hit_mask |= bit;
                        if (mm.columns == 3u) {
                            if ((local_idx % 4u) < 2u)
                                hit_left_mask |= bit;
                            else
                                hit_right_mask |= bit;
                        } else {
                            hit_left_mask |= bit;
                            hit_right_mask |= bit;
                        }
                    }
                    if (a_moves)
                        break;
                }
            }
            if (hit_mask == 0)
                continue;
            const float trim_floor = min_side_trim(mm.layer);
            const float cap_lift = max_lift(mm.layer);
            const bool same_rank = ra == rb;
            for (U32 r = 0; r < mm.rows && r < 63u; ++r) {
                if (((hit_mask >> r) & 1u) == 0u)
                    continue;
                const U32 gi = mm.row_offset + r;
                row_push[gi] = std::min(step_cap, row_push[gi] + step);
                const bool lhit = ((hit_left_mask >> r) & 1u) != 0u;
                const bool rhit = ((hit_right_mask >> r) & 1u) != 0u;
                if (lhit && !rhit)
                    row_roll[gi] = std::clamp(row_roll[gi] - .55f, -1.f, 1.f);
                else if (rhit && !lhit)
                    row_roll[gi] = std::clamp(row_roll[gi] + .55f, -1.f, 1.f);
                // Only apply gentle distal-half edge retraction after radial lift is already
                // mostly saturated so silhouettes stay full and non-patchy.
                if (trim_floor < .999f && cum_lift[gi] >= .60f * cap_lift) {
                    const float u = mm.rows > 1 ? float(r) / float(mm.rows - 1) : 1.f;
                    const float w_distal = smooth((u - .42f) / .38f);
                    if (w_distal > .02f) {
                        const float delta_trim = (same_rank ? .032f : .024f) * w_distal;
                        if (lhit)
                            row_left_req[gi] = std::min(row_left_req[gi], std::max(trim_floor, cum_left[gi] - delta_trim));
                        if (rhit)
                            row_right_req[gi] = std::min(row_right_req[gi], std::max(trim_floor, cum_right[gi] - delta_trim));
                    }
                }
            }
        }

        bool changed = false;
        for (U32 id = 0; id < n_cards; ++id) {
            const auto &m = meta[id];
            const U32 off = m.row_offset;
            bool any_hit = false;
            for (U32 r = 0; r < m.rows; ++r) {
                if (row_push[off + r] > 0.f ||
                    row_left_req[off + r] < cum_left[off + r] - 1e-5f ||
                    row_right_req[off + r] < cum_right[off + r] - 1e-5f) {
                    any_hit = true;
                    break;
                }
            }
            if (!any_hit)
                continue;

            // Smooth longitudinal lift, roll & wing-retraction profiles so curved ribbons stay
            // silky smooth with zero kinks, twist reversals, or jagged width steps.
            for (int pass = 0; pass < 3; ++pass) {
                for (U32 r = 0; r < m.rows; ++r) {
                    const U32 rp = r > 0 ? r - 1 : 0;
                    const U32 rn_i = r + 1 < m.rows ? r + 1 : m.rows - 1;
                    row_push_tmp[off + r] = .25f * row_push[off + rp] + .50f * row_push[off + r] + .25f * row_push[off + rn_i];
                    row_wing_tmp[off + r] = .25f * row_roll[off + rp] + .50f * row_roll[off + r] + .25f * row_roll[off + rn_i];
                }
                for (U32 r = 0; r < m.rows; ++r) {
                    row_push[off + r] = row_push_tmp[off + r];
                    row_roll[off + r] = row_wing_tmp[off + r];
                }
            }
            if (min_side_trim(m.layer) < .999f) {
                for (auto *req : {&row_left_req, &row_right_req}) {
                    for (U32 r = 0; r < m.rows; ++r) {
                        const U32 rp = r > 0 ? r - 1 : 0;
                        const U32 rn_i = r + 1 < m.rows ? r + 1 : m.rows - 1;
                        row_wing_tmp[off + r] = .25f * (*req)[off + rp] + .50f * (*req)[off + r] + .25f * (*req)[off + rn_i];
                    }
                    for (U32 r = 0; r < m.rows; ++r)
                        (*req)[off + r] = std::min((*req)[off + r], row_wing_tmp[off + r]);
                }
            }

            // Keep row 0 softly anchored near the scalp while still allowing small
            // non-zero separation at crown/tie roots.
            const U32 rank = layer_rank(m.layer);
            const float root_scale = rank == 0u ? .35f : rank == 1u ? .55f : .72f;
            row_push[off] *= root_scale;
            if (m.rows > 1)
                row_push[off + 1] *= .5f * (root_scale + 1.f);

            const float cap_lift = max_lift(m.layer);
            for (U32 r = 0; r < m.rows; ++r) {
                const U32 gi = off + r;
                const float avail = std::max(0.f, cap_lift - cum_lift[gi]);
                row_push[gi] = std::min(avail, row_push[gi]);
            }
            // Enforce local slope continuity so differential lift on short/tightly-curved
            // segments can never kink a ribbon past the bend contract.
            for (int pass = 0; pass < 2; ++pass) {
                for (U32 r = 1; r < m.rows; ++r) {
                    const float seg = length(row_centers[off + r] - row_centers[off + r - 1]);
                    const float max_diff = .18f * seg;
                    const float diff = row_push[off + r] - row_push[off + r - 1];
                    if (diff > max_diff)
                        row_push[off + r] = row_push[off + r - 1] + max_diff;
                    else if (diff < -max_diff)
                        row_push[off + r - 1] = row_push[off + r] + max_diff;
                }
            }

            // Verify candidate row centers (including both lift and asymmetric wing retraction)
            // never introduce a bend cusp (> ~81 deg) on tightly-curved curls/ahoge.
            for (U32 r = 0; r < m.rows; ++r)
                row_deltas[off + r] = row_normals[off + r] * row_push[off + r];
            auto compute_candidate_centers = [&](bool allow_wing, std::vector<Vec3f> &cand) {
                cand.resize(m.rows);
                for (U32 r = 0; r < m.rows; ++r) {
                    const U32 gi = off + r;
                    const float new_left = allow_wing ? std::min(cum_left[gi], row_left_req[gi]) : cum_left[gi];
                    const float new_right = allow_wing ? std::min(cum_right[gi], row_right_req[gi]) : cum_right[gi];
                    const float lf = new_left / std::max(1e-4f, cum_left[gi]);
                    const float rf = new_right / std::max(1e-4f, cum_right[gi]);
                    const Vec3f rn = row_normals[gi];
                    const Vec3f delta = row_deltas[gi];
                    if (m.columns == 3u) {
                        const Vec3f p0 = read3(out.vertices[m.first_vertex + r * 3u].position);
                        const Vec3f p1 = read3(out.vertices[m.first_vertex + r * 3u + 1u].position);
                        const Vec3f p2 = read3(out.vertices[m.first_vertex + r * 3u + 2u].position);
                        auto sw = [&](Vec3f p, float f) {
                            if (f >= .9999f)
                                return p;
                            const Vec3f rel = p - p1;
                            const Vec3f np = rn * dot(rel, rn);
                            return p1 + np + (rel - np) * f;
                        };
                        cand[r] = (sw(p0, lf) + p1 + sw(p2, rf)) * (1.f / 3.f) + delta;
                    } else {
                        cand[r] = row_centers[gi] + delta;
                    }
                }
            };
            auto has_bad_bend = [&](const std::vector<Vec3f> &cand) {
                for (U32 r = 1; r + 1 < m.rows; ++r) {
                    const Vec3f t0 = unit(cand[r] - cand[r - 1]);
                    const Vec3f t1 = unit(cand[r + 1] - cand[r]);
                    if (dot(t0, t1) < .16f) // > ~80.8 deg
                        return true;
                }
                return false;
            };
            bool allow_wing = true;
            if (m.rows > 2) {
                std::vector<Vec3f> cand;
                compute_candidate_centers(true, cand);
                if (has_bad_bend(cand)) {
                    allow_wing = false;
                    compute_candidate_centers(false, cand);
                    if (has_bad_bend(cand)) {
                        float min_push = row_push[off];
                        for (U32 r = 1; r < m.rows; ++r)
                            min_push = std::min(min_push, row_push[off + r]);
                        for (U32 r = 0; r < m.rows; ++r) {
                            row_push[off + r] = min_push * .5f;
                            row_deltas[off + r] = row_normals[off + r] * row_push[off + r];
                        }
                        compute_candidate_centers(false, cand);
                        if (has_bad_bend(cand)) {
                            for (U32 r = 0; r < m.rows; ++r) {
                                row_push[off + r] = 0.f;
                                row_deltas[off + r] = {};
                            }
                        }
                    }
                }
            }

            bool card_moved = false;
            for (U32 r = 0; r < m.rows; ++r) {
                const U32 gi = off + r;
                const float dl = row_push[gi];
                cum_lift[gi] += dl;
                const float new_left = allow_wing ? std::min(cum_left[gi], row_left_req[gi]) : cum_left[gi];
                const float new_right = allow_wing ? std::min(cum_right[gi], row_right_req[gi]) : cum_right[gi];
                const float lf = new_left / std::max(1e-4f, cum_left[gi]);
                const float rf = new_right / std::max(1e-4f, cum_right[gi]);
                cum_left[gi] = new_left;
                cum_right[gi] = new_right;
                const Vec3f rn = row_normals[gi];
                const Vec3f delta = row_deltas[gi];
                if (dl <= 1e-9f && lf >= .9999f && rf >= .9999f)
                    continue;
                card_moved = true;
                changed = true;
                if (m.columns == 3u) {
                    auto &v0 = out.vertices[m.first_vertex + r * 3u];
                    auto &v1 = out.vertices[m.first_vertex + r * 3u + 1u];
                    auto &v2 = out.vertices[m.first_vertex + r * 3u + 2u];
                    const Vec3f p1 = read3(v1.position);
                    auto scale_wing = [&](Vec3f p, float factor) {
                        if (factor >= .9999f)
                            return p;
                        const Vec3f rel = p - p1;
                        const Vec3f normal_part = rn * dot(rel, rn);
                        const Vec3f lat_part = rel - normal_part;
                        return p1 + normal_part + lat_part * factor;
                    };
                    // Cross-section roll alignment: gently lift the piercing wing over its
                    // neighbor while clamping differential tilt to <= 22% of row width so
                    // adjacent rows can never twist or flip their lateral width axis.
                    const Vec3f p0_raw = read3(v0.position);
                    const Vec3f p2_raw = read3(v2.position);
                    const float row_w = length(p2_raw - p0_raw);
                    const float roll_cap = .18f * row_w;
                    const float roll_off = std::clamp(dl * .22f * row_roll[gi], -roll_cap, roll_cap);
                    write3(v0.position, scale_wing(p0_raw, lf) + rn * (dl - roll_off));
                    write3(v1.position, p1 + delta);
                    write3(v2.position, scale_wing(p2_raw, rf) + rn * (dl + roll_off));
                } else {
                    const Vec3f rc = row_centers[gi];
                    const float wf = .5f * (lf + rf);
                    for (U32 c = 0; c < m.columns; ++c) {
                        auto &v = out.vertices[m.first_vertex + r * m.columns + c];
                        auto p = read3(v.position);
                        if (wf < .9999f) {
                            const Vec3f rel = p - rc;
                            const Vec3f normal_part = rn * dot(rel, rn);
                            const Vec3f lat_part = rel - normal_part;
                            p = rc + normal_part + lat_part * wf;
                        }
                        write3(v.position, p + delta);
                    }
                }
            }
            if (!card_moved)
                continue;

            // Recompute exact rest_width on motion_rows directly from final vertices so it can never drift.
            for (const U32 mr_idx : card_motion_rows[id]) {
                auto &mr = out.motion_rows[mr_idx];
                if (mr.vertex_count >= 2 && mr.first_vertex + mr.vertex_count <= out.vertices.size()) {
                    const auto left_p = read3(out.vertices[mr.first_vertex].position);
                    const auto right_p = read3(out.vertices[mr.first_vertex + mr.vertex_count - 1].position);
                    mr.rest_width = ctx.analysis.source.frame.world_length(length(right_p - left_p));
                }
            }

            const auto &range = out.cards[id];
            if (range.structural_lock_id < out.motion_guides.size()) {
                const auto &guide = out.motion_guides[range.structural_lock_id];
                for (U32 i = 0; i < guide.point_count; ++i) {
                    auto &mp = out.motion_points[guide.first_point + i];
                    const float f = std::clamp(mp.scalp_arc_u, 0.f, 1.f) * float(m.rows - 1);
                    const U32 r0 = U32(std::floor(f)), r1 = std::min(m.rows - 1u, r0 + 1u);
                    const float t = f - float(r0);
                    const Vec3f d = blend(row_deltas[off + r0], row_deltas[off + r1], t);
                    write3(mp.position, read3(mp.position) + d);
                }
            }
        }
        if (!changed)
            break;
    }
}

void build_realistic_cards_v2(const CardV2Context &ctx, const GroomDraft &draft, const PointStorage &points,
                              CardV2Geometry &out) {
    Exposure exposure(ctx.analysis.source);
    const GuidePopulation guides(ctx, draft, points, exposure);
    const SectionEvidence evidence(guides);
    OpenRibbonEmitter emit{ctx, out, exposure, guides.banks};
    emit.init_coverage();
    CoveragePlan plan{evidence, emit};
    plan.run();
    finish_realistic_motion(ctx, out, emit.plaits);
    deinterpenetrate_realistic_cards(ctx, out);
    if (plan.seal_crown_pinholes())
        finish_realistic_motion(ctx, out, emit.plaits);
}
} // namespace mtg
#endif
