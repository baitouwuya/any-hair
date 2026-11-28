#include "groom_internal.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <unordered_map>

namespace mtg {
void parallel_ranges(std::size_t, std::uint32_t, std::size_t,
                     const std::function<void(std::size_t, std::size_t)> &);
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
float length(Vec3f v) {
    return std::sqrt(dot(v, v));
}
Vec3f unit(Vec3f v) {
    return v * (1.f / std::max(length(v), 1e-20f));
}
Vec3f mix(Vec3f a, Vec3f b, float t) {
    return a + (b - a) * t;
}
float ease(float x) {
    x = std::clamp(x, 0.f, 1.f);
    return x * x * x * (10 + x * (-15 + 6 * x));
}
SurfaceFilter filter_for(const SourceAnalysis &a, const FlowAndFeatures &f, const DraftCurve &c,
                         const PathSample &p) {
    auto face = p.support.face;
    return {p.outward, .60f, face >= 0 ? a.faces[face].component : c.source_component,
            face >= 0 ? f.feature_by_face[face] : c.feature, f.feature_by_face};
}
PathSample interpolate(const PathSample &a, const PathSample &b, float t) {
    auto r = t < .5f ? a.support : b.support;
    if (a.support.face == b.support.face)
        r.barycentric = mix(a.support.barycentric, b.support.barycentric, t);
    return {mix(a.position, b.position, t), unit(mix(a.outward, b.outward, t)), r};
}
// Interpolate the original polyline, including support provenance. Radius and
// layer parameters keep their authored root-to-tip profiles at the new knots.
PathSample at_index(std::span<const DraftPoint> p, float x) {
    x = std::clamp(x, 0.f, float(p.size() - 1));
    auto j = std::min(std::size_t(x), p.size() - 2);
    return interpolate(p[j].sample, p[j + 1].sample, x - float(j));
}
struct RimValue {
    float z, slope, x;
};
struct RimSpline {
    std::span<const RimKnot> knots;
    std::vector<float> slopes;
    explicit RimSpline(std::span<const RimKnot> k) : knots(k), slopes(k.size()) {
        auto n = k.size();
        std::vector<float> h(n - 1), s(n - 1);
        for (std::size_t i = 0; i + 1 < n; ++i) {
            h[i] = k[i + 1].y - k[i].y;
            s[i] = (k[i + 1].z - k[i].z) / h[i];
        }
        if (n == 2) {
            slopes[0] = slopes[1] = s.front();
            return;
        }
        auto end = [](float a, float b, float d, float e) {
            float m = ((2 * a + b) * d - a * e) / (a + b);
            if (m * d <= 0)
                return 0.f;
            if (d * e < 0 && std::abs(m) > 3 * std::abs(d))
                return 3 * d;
            return m;
        };
        slopes.front() = end(h[0], h[1], s[0], s[1]);
        slopes.back() = end(h[n - 2], h[n - 3], s[n - 2], s[n - 3]);
        for (std::size_t i = 1; i + 1 < n; ++i) {
            if (s[i - 1] * s[i] <= 0)
                continue;
            float w1 = 2 * h[i] + h[i - 1], w2 = h[i] + 2 * h[i - 1];
            slopes[i] = (w1 + w2) / (w1 / s[i - 1] + w2 / s[i]);
        }
    }
    std::optional<RimValue> eval(float y) const {
        if (y < knots.front().y || y > knots.back().y)
            return {};
        auto hi = std::lower_bound(knots.begin() + 1, knots.end(), y,
                                   [](const RimKnot &k, float v) { return k.y < v; });
        auto j = std::size_t(hi - knots.begin()) - 1;
        auto a = knots[j], b = knots[j + 1];
        float h = b.y - a.y, t = (y - a.y) / h, t2 = t * t, t3 = t * t2;
        return RimValue{(2 * t3 - 3 * t2 + 1) * a.z + (t3 - 2 * t2 + t) * h * slopes[j] +
                            (-2 * t3 + 3 * t2) * b.z + (t3 - t2) * h * slopes[j + 1],
                        (6 * t2 - 6 * t) * (a.z - b.z) / h + (3 * t2 - 4 * t + 1) * slopes[j] +
                            (3 * t2 - 2 * t) * slopes[j + 1],
                        std::lerp(a.x, b.x, t)};
    }
};

bool support_at(const SourceAnalysis &a, Vec3f p, const SurfaceFilter &filter, float tolerance) {
    auto plane = compatible_plane(a, p, tolerance * 2, filter);
    return plane.confidence > 0 && std::abs(plane.signed_gap) <= tolerance &&
           nearest_exterior(a, p, tolerance, filter).has_value();
}
void fit_tip(const SourceAnalysis &a, const FlowAndFeatures &f, const DraftCurve &c, std::span<DraftPoint> p,
             const std::vector<RimSpline> &splines) {
    const float mm = a.frame.canonical_mm(1);
    const auto n = p.size();
    const auto &tip = p.back().sample;
    auto direction = unit(tip.position - p[n - 3].sample.position);
    if (direction.z >= -.35f || tip.support.face < 0)
        return;
    const RimSpline *rim = nullptr;
    float best_depth = 3 * mm;
    for (const auto &run : splines)
        if (auto r = run.eval(tip.position.y); r && std::abs(r->slope) < 1.35f) {
            float depth = std::abs(tip.position.x - r->x);
            if (depth <= best_depth) {
                best_depth = depth;
                rim = &run;
            }
        }
    if (!rim)
        return;
    auto gap = [&](Vec3f v) {
        auto r = rim->eval(v.y);
        return r ? v.z - r->z + .5f * mm : std::numeric_limits<float>::quiet_NaN();
    };
    float d = gap(tip.position);
    if (std::abs(d) > 4 * mm || std::abs(d) < .35f * mm)
        return;
    std::vector<PathSample> candidate(n);
    float trim = 0;
    const auto filter = filter_for(a, f, c, tip);
    for (std::size_t j = 0; j < n; ++j)
        candidate[j] = p[j].sample;
    if (d < 0) {
        std::size_t j = n - 1;
        while (j > 1 && n - j <= 8 && gap(p[j - 1].sample.position) < 0)
            --j;
        auto a0 = p[j - 1].sample.position, b = p[j].sample.position;
        if (!(gap(a0) >= 0 && gap(b) < 0))
            return;
        float lo = 0, hi = 1;
        for (int k = 0; k < 14; ++k) {
            float t = .5f * (lo + hi);
            float g = gap(mix(a0, b, t));
            if (!std::isfinite(g))
                return;
            if (g >= 0)
                lo = t;
            else
                hi = t;
        }
        trim = float(n - 1) - (float(j - 1) + .5f * (lo + hi));
        if (trim > .45f * float(n - 1) / 1.875f)
            return;
        for (std::size_t k = 1; k < n; ++k)
            candidate[k] = at_index(p, float(k) - trim * ease((float(k) / float(n - 1) - .55f) / .45f));
    } else {
        float lo = 0, hi = 16 * mm;
        if (!(gap(tip.position + direction * hi) <= 0))
            return;
        for (int k = 0; k < 14; ++k) {
            float t = .5f * (lo + hi);
            float g = gap(tip.position + direction * t);
            if (!std::isfinite(g))
                return;
            if (g > 0)
                lo = t;
            else
                hi = t;
        }
        auto delta = direction * (.5f * (hi + lo));
        if (std::abs(delta.y) > 4 * mm)
            return;
        for (int k = 1; k <= 5; ++k)
            if (!support_at(a, tip.position + delta * (float(k) / 5), filter, 2.4f * mm))
                return;
        for (std::size_t k = 1; k < n; ++k)
            candidate[k].position =
                candidate[k].position + delta * ease((float(k) / float(n - 1) - .60f) / .40f);
    }
    for (std::size_t j = 1; j < n; ++j) {
        if (length(candidate[j].position - p[j].sample.position) < 1e-8f)
            continue;
        auto local = filter_for(a, f, c, candidate[j]);
        if (!support_at(a, candidate[j].position, local, 2.4f * mm) ||
            !support_at(a, mix(candidate[j - 1].position, candidate[j].position, .5f), local, 2.8f * mm) ||
            crosses_cavity(a, candidate[j - 1].position, candidate[j].position))
            return;
    }
    for (std::size_t j = n - 1; j > 0; --j) {
        if (trim > 0 && c.parent_lock_id >= 0) {
            const float station = float(j) - trim * ease((float(j) / float(n - 1) - .55f) / .45f);
            const auto k = std::min(n - 2, std::size_t(station));
            p[j].parent_u = std::lerp(p[k].parent_u, p[k + 1].parent_u, station - float(k));
        }
        p[j].sample = candidate[j];
    }
}
} // namespace

void open_ahoge_tips(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &, GroomDraft &d,
                     MtgSolveStats &stats) {
    for (const auto &c : d.curves) {
        if (f.features[c.feature].kind != FeatureKind::ahoge)
            continue;
        auto p = std::span(d.points).subspan(c.points.first, c.points.count);
        const auto n = p.size();
        auto apex = std::size_t(
            std::max_element(p.begin(), p.end(),
                             [](auto &x, auto &y) { return x.sample.position.z < y.sample.position.z; }) -
            p.begin());
        float h = p[apex].sample.position.z - p.back().sample.position.z;
        if (apex < 2 || apex + 2 >= n || h < .13f * a.cranial.skull_radius)
            continue;
        // A return tail approaches the ascending arm. An already open hook is retained.
        float gap = INFINITY;
        for (std::size_t i = 0; i < apex; ++i)
            gap = std::min(gap, length(p[i].sample.position - p.back().sample.position));
        if (gap > std::max(.18f * a.cranial.skull_radius, .45f * h))
            continue;
        const float cut = float(apex) + .30f * float(n - 1 - apex);
        // Traverse backwards because the interpolant uses earlier source controls.
        for (std::size_t j = n - 1; j > 0; --j) {
            const float station = float(j) * cut / float(n - 1);
            p[j].sample = at_index(p, station);
            if (c.parent_lock_id >= 0) {
                const auto k = std::min(n - 2, std::size_t(station));
                p[j].parent_u = std::lerp(p[k].parent_u, p[k + 1].parent_u, station - float(k));
            }
        }
        ++stats.opened_ahoge_count;
    }
}

void snap_bang_rim(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &o, GroomDraft &d) {
    std::vector<RimSpline> splines;
    for (auto run : a.bang_rim.runs) {
        if (run.count < 2)
            continue;
        auto k = std::span(a.bang_rim.knots).subspan(run.first, run.count);
        if (std::adjacent_find(k.begin(), k.end(), [](auto p, auto q) { return !(p.y < q.y); }) == k.end())
            splines.emplace_back(k);
    }
    if (splines.empty())
        return;
    parallel_ranges(d.curves.size(), o.thread_count, 32, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            auto &c = d.curves[i];
            if (c.kind != CurveKind::macro_guide && f.features[c.feature].kind == FeatureKind::bang && c.points.count >= 3)
                fit_tip(a, f, c, std::span(d.points).subspan(c.points.first, c.points.count), splines);
        }
    });
}

void cohere_clumps(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &o, GroomDraft &d) {
    const float mm = a.frame.canonical_mm(1);
    parallel_ranges(d.curves.size(), o.thread_count, 48, [&](auto first, auto last) {
        for (auto row = first; row < last; ++row) {
            const auto &c = d.curves[row];
            if (c.kind == CurveKind::macro_guide || c.kind == CurveKind::posterior_undercoat)
                continue;
            auto p = std::span(d.points).subspan(c.points.first, c.points.count);
            // Fair each route on its own sheet. Correct only normal ripple;
            // lateral station offsets and depth strata belong to the lock.
            if (p.size() < 3)
                continue;
            auto left = p.front().sample.position;
            for (std::size_t k = 1; k + 1 < p.size(); ++k) {
                const auto q = p[k].sample;
                const auto right = p[k + 1].sample.position;
                if (q.support.face >= 0 && !aperture_zone(a, q.position)) {
                    const auto n = unit(p[k - 1].sample.outward + q.outward + p[k + 1].sample.outward);
                    const auto along = dot((left + right) * .5f - q.position, n);
                    if (std::abs(along) > .12f * mm) {
                        const auto plane = compatible_plane(a, q.position, mm * 2.8f, filter_for(a, f, c, q));
                        if (plane.confidence > .25f && dot(plane.normal, n) > .68f) {
                            const auto move = std::clamp(along * .26f, -.31f * mm, .31f * mm);
                            p[k].sample.position = q.position + plane.normal * move;
                        }
                    }
                }
                left = q.position;
            }
        }
    });
}

namespace {
struct Cell {
    int x, y, z;
    FeatureId feature;
    bool operator==(const Cell &) const = default;
};
struct CellHash {
    std::size_t operator()(Cell c) const noexcept {
        return std::uint32_t(c.x) * 73856093u ^ std::uint32_t(c.y) * 19349663u ^
               std::uint32_t(c.z) * 83492791u ^ std::uint32_t(c.feature) * 2654435761u;
    }
};
struct Station {
    Vec3f p;
    CurveId row;
    float index;
    FeatureId feature;
};
class CrownGrid {
    float step_;
    std::unordered_map<Cell, Station, CellHash> cells_;
    Cell cell(Vec3f x, FeatureId feature) const {
        return {int(std::floor(x.x / step_)), int(std::floor(x.y / step_)), int(std::floor(x.z / step_)),
                feature};
    }

  public:
    explicit CrownGrid(float step) : step_(step) {}
    void add(Station s) {
        cells_.try_emplace(cell(s.p, s.feature), s);
    }
    std::optional<Station> nearest(Vec3f x, float radius, FeatureId feature) const {
        auto c = cell(x, feature);
        int m = int(std::ceil(radius / step_));
        float best = radius * radius;
        std::optional<Station> found;
        for (int z = -m; z <= m; ++z)
            for (int y = -m; y <= m; ++y)
                for (int i = -m; i <= m; ++i) {
                    auto j = cells_.find({c.x + i, c.y + y, c.z + z, feature});
                    if (j == cells_.end() || j->second.feature != feature)
                        continue;
                    auto delta = x - j->second.p;
                    float ds = dot(delta, delta);
                    if (ds < best) {
                        best = ds;
                        found = j->second;
                    }
                }
        return found;
    }
};
} // namespace

void bridge_crown_gaps(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &o, GroomDraft &d,
                       MtgSolveStats &stats) {
    const auto budget = o.strand_count ? o.strand_count : (a.faces.size() >= 500000 ? 125000u : 62000u);
    const float mm = a.frame.canonical_mm(1), radius = a.cranial.skull_radius;
    const auto h = a.cranial.head_center;
    auto crown = [&](Vec3f x, Vec3f normal) {
        return x.z > h.z + .43f * radius && std::hypot(x.x - h.x, x.y - h.y) < 1.10f * radius &&
               normal.z > .47f;
    };
    auto part = [&](Vec3f p) { return p.y - a.parting.offset_y - a.parting.slope * p.x; };
    auto side_ok = [&](Vec3f x, Vec3f seed) {
        if (a.parting.mode == MTG_PART_WHORL) {
            Vec3f v{x.x - a.parting.whorl_center.x, x.y - a.parting.whorl_center.y, 0};
            return length(v) > 2 * mm &&
                   dot(v, {seed.x - a.parting.whorl_center.x, seed.y - a.parting.whorl_center.y, 0}) > 0;
        }
        return part(x) * std::copysign(1.f, part(seed)) > std::max(2 * mm, a.parting.half_width * .55f);
    };
    CrownGrid existing(1.25f * mm), field(4 * mm);
    for (std::size_t row = 0; row < d.curves.size(); ++row) {
        auto &c = d.curves[row];
        auto p = std::span(d.points).subspan(c.points.first, c.points.count);
        for (std::size_t j = 1; j < p.size(); ++j) {
            auto s = p[j - 1].sample, e = p[j].sample;
            if (!crown(e.position, e.outward) || e.support.face < 0)
                continue;
            auto feature = f.feature_by_face[e.support.face];
            auto steps = std::max(1, int(std::ceil(length(e.position - s.position) / (1.4f * mm))));
            for (int k = 1; k <= steps; ++k) {
                float t = float(k) / float(steps);
                Station st{mix(s.position, e.position, t), CurveId(row), float(j - 1) + t, feature};
                if (c.kind == CurveKind::macro_guide)
                    field.add(st);
                else
                    existing.add(st);
            }
        }
    }
    struct Seed {
        const SurfaceSample *s;
        Station donor;
        float gap;
    };
    std::vector<Seed> candidates;
    const auto &cloud = a.exterior_cloud.samples;
    auto stride = std::max<std::size_t>(1, cloud.size() / 50000);
    for (std::size_t i = 0; i < cloud.size(); i += stride) {
        auto &s = cloud[i];
        if (!crown(s.position, s.normal) || !side_ok(s.position, s.position))
            continue;
        auto feature = f.feature_by_face[s.ref.face];
        if (feature < 0 || f.features[feature].kind != FeatureKind::sheet)
            continue;
        if (existing.nearest(s.position, 1.35f * mm, feature))
            continue;
        auto donor = field.nearest(s.position, 12 * mm, feature);
        if (!donor)
            continue;
        if (!side_ok(donor->p, s.position))
            continue;
        candidates.push_back({&s, *donor, length(donor->p - s.position)});
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](auto &x, auto &y) { return x.gap > y.gap; });
    std::vector<DraftPoint> bridge(o.points_per_curve);
    for (auto &seed : candidates) {
        if (d.curves.size() - d.guide_curve_count >= budget)
            break;
        auto &sample = *seed.s;
        auto id = f.feature_by_face[sample.ref.face];
        if (existing.nearest(sample.position, 1.22f * mm, id))
            continue;
        auto c = d.curves[seed.donor.row];
        c.feature = id;
        c.source_component = a.faces[sample.ref.face].component;
        auto parent = std::span(d.points).subspan(c.points.first, c.points.count);
        const float knot = seed.donor.index;
        float lo = knot, hi = knot;
        // Window length is measured along the donor, not in fixed knot counts.
        for (float run = 0; lo > 0 && run < 11 * mm;) {
            float q = std::max(0.f, lo - 1);
            run += length(at_index(parent, lo).position - at_index(parent, q).position);
            lo = q;
        }
        for (float run = 0; hi < float(parent.size() - 1) && run < 11 * mm;) {
            float q = std::min(float(parent.size() - 1), hi + 1);
            run += length(at_index(parent, hi).position - at_index(parent, q).position);
            hi = q;
        }
        if (!(lo < knot && knot < hi))
            continue;
        std::vector<float> arc(parent.size());
        for (std::size_t j = 1; j < parent.size(); ++j)
            arc[j] = arc[j - 1] + length(parent[j].sample.position - parent[j - 1].sample.position);
        bool safe = true;
        for (std::size_t j = 0; j < bridge.size(); ++j) {
            float u = float(j) / float(bridge.size() - 1);
            float index = u < .5f ? std::lerp(lo, knot, 2 * u) : std::lerp(knot, hi, 2 * u - 1);
            auto ref = at_index(parent, index);
            float bell = ease(1 - std::abs(2 * u - 1));
            auto trial = ref.position + (sample.position - seed.donor.p) * bell;
            SurfaceFilter filter{ref.outward, .65f, c.source_component, id, f.feature_by_face};
            auto hit = nearest_exterior(a, trial, 2.0f * mm, filter);
            if (!hit || !side_ok(hit->position, sample.position) || !crown(hit->position, hit->normal)) {
                safe = false;
                break;
            }
            auto x = hit->position + hit->normal * (.30f * mm);
            if (j && (crosses_cavity(a, bridge[j - 1].sample.position, x) ||
                      !support_at(a, mix(x, bridge[j - 1].sample.position, .5f), filter, 1.6f * mm))) {
                safe = false;
                break;
            }
            const auto segment = std::min(std::size_t(index), arc.size() - 2);
            const float u_on_parent = std::lerp(arc[segment], arc[segment + 1], index - float(segment)) / arc.back();
            bridge[j] = {{x, hit->normal, hit->ref},
                         std::clamp(parent[std::size_t(index)].radius * .8f, .24f * mm, .52f * mm) *
                             (.24f + .76f * ease(std::min(u, 1 - u) / .22f)),
                         .62f,
                         index / float(parent.size() - 1)};
        }
        if (!safe || !existing.nearest(bridge.front().sample.position, 3 * mm, id) ||
            !existing.nearest(bridge.back().sample.position, 3 * mm, id))
            continue;
        c.kind = CurveKind::crown_bridge;
        c.parent_lock_id = c.lock_id;
        c.pin = {};
        c.parent_u = bridge.front().parent_u;
        c.layer = MTG_LAYER_BODY;
        c.points = {std::uint32_t(d.points.size()), std::uint32_t(bridge.size())};
        for (auto &p : bridge)
            existing.add({p.sample.position, CurveId(d.curves.size()), 0, id});
        d.points.insert(d.points.end(), bridge.begin(), bridge.end());
        d.curves.push_back(c);
        ++stats.crown_bridge_curve_count;
    }
}
} // namespace mtg
