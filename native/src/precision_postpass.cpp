#include "groom_internal.hpp"

#include <bit>
#include <chrono>
#include <ostream>
#include <numbers>
#include <unordered_map>
#if defined(MTG_USE_TBB)
#  include <oneapi/tbb/parallel_for.h>
#  include <oneapi/tbb/task_arena.h>
#endif

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>

namespace mtg {
bool inside_inferred_head(const SourceAnalysis &, Vec3f);
bool explicit_head_clear(const SourceAnalysis &, Vec3f, float);
Vec3f head_clearance_offset(const SourceAnalysis &, Vec3f, float);
bool distal_tube_contains(const SourceAnalysis &, Vec3f, const SurfaceHit &, float);
void parallel_ranges(std::size_t, std::uint32_t, std::size_t,
                     const std::function<void(std::size_t, std::size_t)> &);
namespace {
// Keep the inferred guard for open barriers. Closed barriers constrain the
// final spline tube, after source-driven refinement.
bool open_head_normal_supported(const SourceAnalysis &a, const SurfaceHit &hit) {
    const auto p = hit.position;
    auto outward = Vec3f{p.x - a.cranial.head_center.x, p.y - a.cranial.head_center.y, p.z - a.cranial.head_center.z};
    if (a.cranial.neck && p.z < a.cranial.neck->z_top && p.z > a.cranial.neck->z_bottom) {
        const auto xy = a.cranial.neck->center_xy;
        outward = {p.x - xy.x, p.y - xy.y, 0.f};
    }
    const auto alignment = local_sheet_side(outward, {}, hit.normal);
    return alignment > .25f * std::sqrt(outward.x * outward.x + outward.y * outward.y + outward.z * outward.z);
}

inline bool open_head_edit_blocked(const SourceAnalysis &a, Vec3f p) {
    if (!a.explicit_head || a.explicit_head->closed_oriented || !inside_inferred_head(a, p))
        return false;
    const auto hit = project_open_head(a, p, .08f * a.cranial.skull_radius);
    return !hit || !open_head_normal_supported(a, *hit) || local_sheet_side(p, hit->position, hit->normal) < 0.f;
}

struct CellKey {
    int x, y, z, bank;
    bool operator==(const CellKey &) const = default;
};
struct CellHasher {
    std::size_t operator()(CellKey c) const noexcept {
        auto hash = std::uint32_t(c.x) * 0x9e3779b1u;
        hash ^= std::rotl(std::uint32_t(c.y) * 0x85ebca6bu, 11);
        hash ^= std::rotl(std::uint32_t(c.z) * 0xc2b2ae35u, 22);
        return hash ^ (c.bank ? 0x27d4eb2du : 0u);
    }
};
CellKey cell_at(Vec3f p, float pitch, bool bank) {
    return {int(std::floor(p.x / pitch)), int(std::floor(p.y / pitch)), int(std::floor(p.z / pitch)), int(bank)};
}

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
Vec3f cross(Vec3f a, Vec3f b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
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
    for (std::size_t j = 1; j < n; ++j)
        p[j].sample = candidate[j];
}
bool raised_curve(const FlowAndFeatures &f, const DraftCurve &c) {
    return c.stem_routed || (c.feature >= 0 && f.features[c.feature].kind == FeatureKind::ahoge);
}

// A tip can descend below the highest scalp vertex and still be free on the
// far side of the crown. Find where the terminal arc reaches a local bed or
// returns to its ascending stem, keeping the descending arc up to that point.
struct AhogeReturn {
    std::size_t apex;
    float station;
};

std::optional<AhogeReturn> ahoge_return_cut(const SourceAnalysis &a, const FlowAndFeatures &f,
                                           const DraftCurve &c, std::span<const DraftPoint> path, unsigned join) {
    const auto last = path.size() - 1;
    const auto pos = [&](std::size_t j) { return path[j].sample.position; };
    if (last <= join + 2 || c.braid_bundle >= 0 || c.updo_region >= 0 || pos(last).z >= pos(last - 1).z)
        return {};
    const auto apex = std::size_t(std::max_element(path.begin(), path.end(), [](const auto &p, const auto &q) {
        return p.sample.position.z < q.sample.position.z;
    }) - path.begin());
    const float r = a.cranial.skull_radius;
    const auto peak = pos(apex), stem = pos(0);
    const float rise = peak.z - stem.z, drop = peak.z - pos(last).z;
    if (apex < 2 || apex <= join || apex + 1 >= last || drop < .065f * r)
        return {};

    const bool typed = raised_curve(f, c);
    if (!typed) {
        const float roof = a.scalp.bvh.nodes.front().bounds.max.z;
        if (peak.z <= roof + .16f * r || stem.z <= roof - .18f * r || rise <= .12f * r ||
            rise >= .35f * r || length(peak - stem) >= .57f * r || drop <= .24f * r)
            return {};
    }

    const float phase = c.kind == CurveKind::macro_guide ? .5f : c.flyaway_key;
    const float stem_clearance = std::lerp(.10f, .14f, phase) * r;
    const float bed_clearance = std::lerp(.036f, .062f, phase) * r;
    const auto clearance = [&](Vec3f p) {
        float gap = INFINITY;
        for (std::size_t j = 1; j < apex; ++j) {
            const auto start = pos(j - 1), segment = pos(j) - start;
            const float squared = dot(segment, segment);
            if (squared > 0.f) {
                const float u = std::clamp(dot(p - start, segment) / squared, 0.f, 1.f);
                gap = std::min(gap, length(p - (start + segment * u)) / stem_clearance);
            }
        }
        // Use the underlying crown sheet as the contact surface for a
        // descending tip on the side away from its stem.
        if (const auto bed = crown_bed_hit(a, p.x, p.y); bed && bed->normal.z > .18f) {
            const auto face = bed->ref.face;
            const auto feature = f.feature_by_face[face];
            if (raised_region(a, f, face) < 0 && feature >= 0 && f.features[feature].kind != FeatureKind::ahoge)
                gap = std::min(gap, (p.z - bed->position.z) * bed->normal.z / bed_clearance);
        }
        return gap;
    };
    if (clearance(pos(last)) >= 1.f)
        return {};
    for (auto j = last; j > apex; --j) {
        if (clearance(pos(j - 1)) < 1.f)
            continue;
        float lo = 0.f, hi = 1.f;
        for (unsigned k = 0; k < 5; ++k) {
            const float mid = .5f * (lo + hi);
            if (clearance(mix(pos(j - 1), pos(j), mid)) >= 1.f)
                lo = mid;
            else
                hi = mid;
        }
        const float station = float(j - 1) + lo;
        if (station > float(apex))
            return AhogeReturn{apex, station};
        break;
    }
    return {};
}
} // namespace

void open_ahoge_tips(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &, GroomDraft &d,
                     MtgSolveStats &stats) {
    for (const auto &c : d.curves) {
        auto path = std::span(d.points).subspan(c.points.first, c.points.count);
        const auto last = path.size() - 1;
        const auto cut = ahoge_return_cut(a, f, c, path, 0);
        if (!cut)
            continue;
        const auto apex = cut->apex;
        // Keep the stem and crest controls, and resample only the descending
        // tail. Traverse backwards to keep the source controls available.
        for (auto j = last; j > apex; --j) {
            const float u = float(j - apex) / float(last - apex);
            path[j].sample = at_index(path, std::lerp(float(apex), cut->station, u));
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
            if (c.kind != CurveKind::macro_guide && !c.stem_routed &&
                c.feature >= 0 && f.features[c.feature].kind == FeatureKind::bang && c.points.count >= 3)
                fit_tip(a, f, c, std::span(d.points).subspan(c.points.first, c.points.count), splines);
        }
    });
}

namespace {
bool crown_sheet_zone(const SourceAnalysis &a, Vec3f p) {
    const auto q = p - a.cranial.head_center;
    const float r = a.cranial.skull_radius;
    return q.z > .40f * r && std::hypot(q.x, q.y) < 1.45f * r;
}

bool distal_lock_zone(const SourceAnalysis &a, Vec3f p) {
    const auto q = p - a.cranial.head_center;
    const float r = a.cranial.skull_radius;
    return q.z < -2.05f * r && std::abs(q.y) > .48f * r;
}

// A nearest triangle can be the edge of an overlapping shingle. Resolve
// its signed gap on the outer radial channel before moving an entire lock.
float crown_excess(const SourceAnalysis &a, Vec3f p, float local_gap, float mm) {
    if (local_gap <= .85f * mm)
        return 0.f;
    const auto radial = unit(p - a.cranial.head_center);
    const float start = .86f * a.cranial.skull_radius;
    const auto roof = ray_cast(a.mesh, a.exterior_bvh, p + radial * start, radial * -1.f,
                               start + .53f * a.cranial.skull_radius);
    return roof ? std::max(0.f, roof->distance - start) : local_gap;
}

// Check the closest wall without a bank-facing filter: a filter can discard
// the inner wall of a curl and incorrectly license a chord in the open air.
bool exterior_point_supported(const SourceAnalysis &a, Vec3f p, float mm, bool distal,
                              ComponentId component = invalid_id) {
    const float reach = (distal ? 18.f : 29.f) * mm;
    const auto hit = nearest_exterior(a, p, reach, {{}, -1.f, component});
    if (!hit)
        return false;
    const float signed_gap = dot(p - hit->position, hit->normal);
    if (signed_gap > (distal ? .85f : 1.25f) * mm)
        return false;
    return !distal || hit->distance <= 3.3f * mm || distal_tube_contains(a, p, *hit, reach);
}

bool exterior_edit_supported(const SourceAnalysis &a, Vec3f from, Vec3f to, float mm, bool check_distal = true) {
    const auto probe = [&](Vec3f p) {
        if (check_distal && distal_lock_zone(a, p))
            return exterior_point_supported(a, p, mm, true);
        return !crown_sheet_zone(a, p) || exterior_point_supported(a, p, mm, false);
    };
    if (!probe(to) || !probe(mix(from, to, .5f)))
        return false;
    if (length(to - from) <= 9.f * mm)
        return true;
    return probe(mix(from, to, .25f)) && probe(mix(from, to, .75f));
}

class CrownContinuations {
    const SourceAnalysis &a;
    const GroomDraft &d;
    const float mm, radius, graft_pitch;
    const Vec3f center;
    struct Downstream {
        std::uint32_t guide, station;
        float fraction;
        Vec3f direction;
    };
    std::unordered_multimap<CellKey, Downstream, CellHasher> downstream;

    std::span<const DraftPoint> path_of(unsigned i) const {
        const auto &range = d.curves[i].points;
        return std::span<const DraftPoint>(d.points).subspan(range.first, range.count);
    }
    DraftPoint entry_at(const Downstream &link) const {
        const auto path = path_of(link.guide);
        auto entry = path[link.station];
        if (link.fraction > 0.f) {
            const auto &next = path[link.station + 1];
            entry.sample = interpolate(entry.sample, next.sample, link.fraction);
            entry.radius = std::lerp(entry.radius, next.radius, link.fraction);
        }
        return entry;
    }

public:
    CrownContinuations(const SourceAnalysis &a, const FlowAndFeatures &f, const GroomDraft &d, bool rooted)
        : a(a), d(d), mm(a.frame.canonical_mm(1)), radius(a.cranial.skull_radius), graft_pitch(18.f * mm),
          center(a.cranial.head_center) {
        for (unsigned i = 0; i < d.guide_curve_count; ++i) {
            const auto path = path_of(i);
            const auto &c = d.curves[i];
            if (raised_curve(f, c) || c.braid_bundle >= 0 || path.size() < 4)
                continue;
            const auto tip = path.back().sample.position;
            if (tip.z > center.z + .33f * radius)
                continue;
            float remaining = 0.f;
            for (std::size_t j = path.size() - 1; j-- > (rooted ? c.scalp_gather_end : 0u);) {
                const auto p = path[j].sample.position, q = path[j + 1].sample.position;
                remaining += length(q - p);
                if (remaining < 52.f * mm || p.z < center.z - .34f * radius || length(p - center) > 1.80f * radius)
                    continue;
                const auto direction = unit(q - p);
                if (length(direction) < .8f)
                    continue;
                const unsigned slots = rooted ? std::max(1u, unsigned(std::ceil(length(q - p) / (8.f * mm)))) : 1u;
                for (unsigned slot = 0; slot < slots; ++slot) {
                    const float t = float(slot) / slots;
                    const auto point = mix(p, q, t);
                    downstream.emplace(cell_at(point, graft_pitch, a.parting.distance(point) >= 0.f),
                                       Downstream{i, unsigned(j), t, direction});
                }
            }
        }
    }

    bool graft(std::vector<DraftPoint> &points, const DraftPoint &seat, Vec3f forward, bool bank,
               float depth, float root_radius, bool rooted = false, bool resume_bank = false) const {
        if (downstream.empty())
            return false;
        const auto p = seat.sample.position;
        const auto key = cell_at(p, graft_pitch, bank);
        const auto face = seat.sample.support.face;
        const auto component = face >= 0 ? a.faces[face].component : invalid_id;
        struct Choice { const Downstream *link{}; float cost = INFINITY; };
        std::array<Choice, 8> choices{};
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    const auto [start, end] = downstream.equal_range({key.x + dx, key.y + dy, key.z + dz, key.bank});
                    for (auto it = start; it != end; ++it) {
                        const auto &link = it->second;
                        const auto sample = entry_at(link).sample;
                        const auto offset = sample.position - p;
                        const float gap = length(offset);
                        const auto donor_face = sample.support.face;
                        if (gap > (rooted ? 18.f : 21.f) * mm || gap < 1.5f * mm || dot(offset, forward) < -.10f * gap ||
                            dot(offset, link.direction) < -.20f * gap || dot(forward, link.direction) < .32f ||
                            dot(seat.sample.outward, sample.outward) < .28f ||
                            (component >= 0 && donor_face >= 0 && a.faces[donor_face].component != component &&
                             (!rooted || gap > 9.f * mm || dot(seat.sample.outward, sample.outward) < .63f)))
                            continue;
                        if (resume_bank && on_part(a, sample.position) &&
                            std::abs(a.parting.distance(sample.position)) <
                                std::max(5.f * mm, std::abs(a.parting.distance(p)) - 1.f * mm))
                            continue;
                        const float score = gap + (1.f - dot(forward, link.direction)) * (12.f * mm) +
                            (1.f - dot(unit(offset), forward)) * (9.f * mm) +
                            (1.f - dot(unit(offset), link.direction)) * (6.f * mm);
                        if (score < choices.back().cost) {
                            auto where = choices.end() - 1;
                            while (where != choices.begin() && score < (where - 1)->cost) {
                                *where = *(where - 1);
                                --where;
                            }
                            *where = {&link, score};
                        }
                    }
                }
        for (const auto &choice : choices) {
            if (!choice.link)
                break;
            const auto &link = *choice.link;
            const auto entry_point = entry_at(link);
            const auto &entry = entry_point.sample;
            const auto tail = path_of(link.guide).subspan(link.station + 1);
            const float gap = length(entry.position - p);
            auto last = p;
            bool clear = true;
            const auto donor_component = entry.support.face >= 0 ? a.faces[entry.support.face].component : component;
            const auto sheet = rooted && donor_component != component ? invalid_id : component;
            const auto in_sheet = [&](Vec3f from, Vec3f to) {
                if (crosses_part(a, from, to) || crosses_cavity(a, from, to))
                    return false;
                for (float t : {.25f, .5f, .75f, 1.f})
                    if (!exterior_point_supported(a, mix(from, to, t), mm, false, sheet))
                        return false;
                return true;
            };
            std::array<DraftPoint, 3> handoff;
            for (unsigned j = 0; j < handoff.size(); ++j) {
                const float u = float(j + 1) / float(handoff.size() + 1), v = 1.f - u;
                auto q = interpolate(seat.sample, entry, ease(u));
                q.position = mix(p, entry.position, u * u * (3.f - 2.f * u)) +
                    (forward * v - link.direction * u) * (gap * u * v * .85f);
                if (!in_sheet(last, q.position)) {
                    clear = false;
                    break;
                }
                handoff[j] = {q, root_radius, depth};
                last = q.position;
            }
            if (!clear || !in_sheet(last, entry.position))
                continue;
            const auto start = points.size();
            if (points.empty())
                points.push_back(seat);
            points.insert(points.end(), handoff.begin(), handoff.end());
            points.push_back(entry_point);
            points.back().volume_depth = depth;
            for (auto k : tail) {
                k.volume_depth = depth;
                points.push_back(k);
            }
            return points.size() > start + 3;
        }
        return false;
    }
};
} // namespace

void bridge_crown_gaps(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &o, GroomDraft &d,
                       MtgSolveStats &stats) {
    const auto budget = o.render_budget();
    const auto count = std::min(budget / 5u, budget - d.guide_curve_count);
    if (!count)
        return;
    const float mm = a.frame.canonical_mm(1), radius = a.cranial.skull_radius;
    const auto center = a.cranial.head_center;
    const auto &cap = a.scalp.mesh;
    auto part = [&](Vec3f p) { return a.parting.distance(p); };
    auto within_part = [&](Vec3f p) { return on_part(a, p); };
    auto scalp_at = [&](Vec3f dir) {
        return ray_cast(cap, a.scalp.bvh, center, dir, 2.f * radius);
    };
    auto shell_at = [&](Vec3f dir, float skin) -> std::optional<SurfaceHit> {
        const auto valid = [&](const SurfaceHit &hit) {
            const auto q = hit.position - center;
            return dot(a.faces[hit.ref.face].normal, dir) > .18f &&
                (!aperture_zone(a, hit.position) || q.z > .48f * radius || std::abs(q.y) > .61f * radius);
        };
        // The cap can lie well below a stylized shell. Search the full
        // measured radial channel, including scans whose first sheet faces in.
        const float lo = skin - .032f * radius, hi = skin + .82f * radius;
        float begin = lo;
        for (int pass = 0; pass < 5 && begin < hi; ++pass) {
            auto hit = ray_cast(a.mesh, a.exterior_bvh, center + dir * begin, dir, hi - begin);
            if (!hit)
                break;
            if (valid(*hit)) {
                hit->distance = begin + hit->distance - skin;
                return hit;
            }
            begin += hit->distance + .008f * radius;
        }
        // A thick, swept lock can sit well beyond the cavity liner. Probe
        // from outside as well so the first interior fold cannot hide it.
        const float outer = skin + 1.40f * radius;
        if (auto hit = ray_cast(a.mesh, a.exterior_bvh, center + dir * outer, dir * -1.f, outer - lo);
            hit && valid(*hit)) {
            hit->distance = outer - hit->distance - skin;
            return hit;
        }
        // A narrow ray can miss between overlapping locks. Require nearby
        // outward hair to license an undercoat across such a discontinuity.
        const auto seed = center + dir * (skin + .17f * radius);
        if (auto hit = nearest_exterior(a, seed, .21f * radius, {dir, .38f}); hit && valid(*hit)) {
            hit->distance = dot(hit->position - center, dir) - skin;
            return hit;
        }
        return {};
    };

    const CrownContinuations downstream(a, f, d, false);
    const auto path_of = [&](unsigned i) {
        const auto &range = d.curves[i].points;
        return std::span<const DraftPoint>(d.points).subspan(range.first, range.count);
    };
    struct Patch {
        ScalpFaceId face;
        double end;
    };
    std::vector<unsigned> occupancy(cap.triangles.size());
    // Count visible rail stations on the cap. A patch without stations has
    // priority even if its closest stream belongs to a different source lock.
    for (std::size_t row = 0; row < d.guide_curve_count; ++row) {
        const auto &c = d.curves[row];
        auto path = std::span(d.points).subspan(c.points.first, c.points.count);
        for (const auto &p : path) {
            const auto v = p.sample.position - center;
            if (v.z < -.35f * radius || length(v) > 1.55f * radius)
                continue;
            if (const auto q = scalp_at(unit(v)); q && length(p.sample.position - q->position) < .23f * radius)
                ++occupancy[q->ref.face];
        }
    }
    // The triangular cap is a UV chart, not an equal-area parameterization.
    // Stratify by surface area and the nearby coverage deficit.
    struct Support {
        SurfaceHit shell;
        Vec3f radial;
        float area{};
        bool covered{};
    };
    std::vector<Support> support(cap.triangles.size());
    auto hairline = [&](Vec3f p) {
        const auto q = p - center;
        return !aperture_zone(a, p) || q.z > .43f * radius || std::abs(q.y) > .60f * radius;
    };
    parallel_ranges(support.size(), o.thread_count, 64, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            const auto t = cap.triangles[i];
            const auto p = cap.vertices[t[0]], q = cap.vertices[t[1]], s = cap.vertices[t[2]];
            const auto x = (p + q + s) * (1.f / 3.f);
            const auto v = x - center;
            auto &out = support[i];
            out.radial = unit(v);
            if (out.radial.z < -.49f || !hairline(x))
                continue;
            const auto u = q - p, w = s - p;
            out.area = std::sqrt(std::max(0.f, dot(u, u) * dot(w, w) - dot(u, w) * dot(u, w)));
            if (const auto shell = shell_at(out.radial, length(v))) {
                out.shell = *shell;
                out.covered = true;
            }
        }
    });
    // Small gaps between measured sheets inherit nearby flow and pigment.
    // A sector must see support on its own side of the part.
    auto adjacent = support;
    parallel_ranges(support.size(), o.thread_count, 64, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            auto &out = adjacent[i];
            if (out.covered || out.area <= 0.f)
                continue;
            const auto dir = out.radial;
            const auto local = scalp_at(dir);
            if (!local)
                continue;
            const auto x = local->position;
            const auto side = unit(Vec3f{-dir.y, dir.x, 0.f});
            const auto down = unit(Vec3f{0, 0, -1.f} + dir * dir.z);
            unsigned neighbors = 0;
            float best = INFINITY;
            for (const auto tilt : {side, side * -1.f, down, down * -1.f}) {
                if (const auto foot = scalp_at(unit(dir + tilt * .16f))) {
                    const auto &q = support[foot->ref.face];
                    if (!q.covered || (within_part(x) && part(x) * part(foot->position) < 0.f))
                        continue;
                    ++neighbors;
                    const float distance = length(q.shell.position - x);
                    if (distance < best) {
                        best = distance;
                        out.shell = q.shell;
                    }
                }
            }
            out.covered = neighbors >= 1 && (neighbors >= 2 || occupancy[i] > 0);
        }
    });
    support.swap(adjacent);
    auto bank_weight = [&](Vec3f p) {
        if (!a.parting.split())
            return 0.f;
        const auto &knots = a.parting.knots;
        const auto end = std::min(p.x - knots.front().x, knots.back().x - p.x);
        return ease((end + 12.f * mm) / (28.f * mm)) * ease(1.f - std::abs(part(p)) / (.40f * radius));
    };
    std::vector<Patch> patches;
    double total = 0;
    for (std::size_t i = 0; i < support.size(); ++i) {
        if (support[i].covered) {
            const auto t = cap.triangles[i];
            const auto centroid = (cap.vertices[t[0]] + cap.vertices[t[1]] + cap.vertices[t[2]]) * (1.f / 3.f);
            const float rim_weight = 1.f + 1.15f * ease((.54f - support[i].radial.z) / .78f);
            // The UV-area allocation alone under-samples the narrow bank
            // where there are few traced exterior rails to carry density.
            const float bank = bank_weight(centroid);
            total += support[i].area * ((.45 + 1.30 / std::sqrt(1. + occupancy[i])) * rim_weight + 12.f * bank);
            patches.push_back({ScalpFaceId(i), total});
        }
    }
    if (patches.empty())
        return;
    auto random = [&](std::uint32_t x) {
        x ^= o.seed;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        return float(x >> 8) * (1.f / 16777216.f);
    };
    struct Bank {
        DraftCurve curve;
        std::vector<DraftPoint> points;
    };
    // Oversample the area distribution before committing the budget. A
    // blocked route at the hairline should not leave its share of the groom
    // empty, or give all that share to the first scalp sector.

    // Reconnect measured cap fragments too. Otherwise the regular emitter
    // can leave broken trace ends over the junction even after crown refill.
    const auto initial_curves = d.curves.size();
    const float roof_floor = center.z + .43f * radius;
    std::vector<Bank> repaired(initial_curves);
    parallel_ranges(initial_curves, o.thread_count, 64, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            const auto &c = d.curves[i];
            const auto path = path_of(unsigned(i));
            if (c.stem_routed || c.braid_bundle >= 0 || path.size() < 4 ||
                path.back().sample.position.z < roof_floor || path.front().sample.position.z < roof_floor)
                continue;
            float extent = 0.f;
            bool raised = false;
            for (std::size_t j = 1; j < path.size(); ++j) {
                extent += length(path[j].sample.position - path[j-1].sample.position);
                raised |= path[j].sample.position.z > center.z + 1.16f * radius;
            }
            if (raised || extent >= 1.26f * radius)
                continue;
            auto &out = repaired[i].points;
            out.assign(path.begin(), path.end());
            bool connected = false;
            for (unsigned attempt = 0; attempt < 5 && out.size() > 3; ++attempt) {
                const auto seat = out.back();
                const auto p = seat.sample.position;
                const auto dir = unit(p - out[out.size() - 3].sample.position);
                if (downstream.graft(out, seat, dir, part(p) >= 0.f, seat.volume_depth, out.front().radius)) {
                    connected = true;
                    break;
                }
                out.pop_back();
            }
            if (!connected)
                out.clear();
        }
    });
    const auto candidates = count + count / 3u;
    std::vector<Bank> fibers(candidates + candidates / 4u);
    const auto &parting = a.parting;
    const auto &cap_bounds = a.scalp.bvh.nodes.front().bounds;
    const auto valley_samples = parting.split() && !f.has_updo_bun ? fibers.size() / 5u : 0u;
    parallel_ranges(fibers.size(), o.thread_count, 64, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            auto &out = fibers[i];
            const auto key = std::uint32_t(i) * 17u;
            const auto k = std::lower_bound(patches.begin(), patches.end(),
                (double(i) + random(key + 1)) * total / double(fibers.size()),
                [](const Patch &p, double x) { return p.end < x; });
            auto face = std::min(k, patches.end() - 1)->face;
            auto t = cap.triangles[face];
            const float u = std::sqrt(random(key + 2)), v = random(key + 3);
            Vec3f bary{1.f - u, u * (1.f - v), u * v};
            auto pin = cap.vertices[t[0]] * bary.x + cap.vertices[t[1]] * bary.y + cap.vertices[t[2]] * bary.z;
            bool valley_seed = false;
            if (i < valley_samples) {
                // Give both banks follicles along the entire measured groove.
                // Area stratification alone leaves gaps between cap patches.
                const auto &knots = parting.knots;
                const float station = (float(i / 2) + random(key + 8)) / float((valley_samples + 1) / 2);
                const float x = std::lerp(knots.front().x, knots.back().x, station);
                const auto knot = parting.at(x);
                const float half_width = std::lerp(.35f, 3.8f, random(key + 9)) * mm;
                const float y = knot.y + (i % 2 ? 1.f : -1.f) * half_width;
                const auto hit = ray_cast(cap, a.scalp.bvh, {x, y, cap_bounds.max.z + mm}, {0.f, 0.f, -1.f},
                                          cap_bounds.max.z - cap_bounds.min.z + 2.f * mm);
                if (hit && support[hit->ref.face].covered && hairline(hit->position) &&
                    hit->position.z > knot.z - .25f * radius) {
                    face = hit->ref.face;
                    t = cap.triangles[face];
                    bary = hit->ref.barycentric;
                    pin = hit->position;
                    valley_seed = true;
                }
            }
            std::optional<ScalpPin> explicit_pin;
            if (a.scalp.is_explicit) {
                const auto normal = unit(cross(cap.vertices[t[1]] - cap.vertices[t[0]], cap.vertices[t[2]] - cap.vertices[t[0]]));
                const auto hit = project_explicit_scalp(a.scalp, pin, .12f * mm,
                    {a.scalp.face_binding[face].island, normal, .65f, .05f * mm});
                if (!hit)
                    continue;
                explicit_pin = hit->pin;
                face = hit->pin.triangle;
                pin = hit->position;
            }
            auto dir = unit(pin - center);
            const float side = std::copysign(1.f, part(pin));
            const bool part_bank = bank_weight(pin) > .015f;
            const float phase = random(key + 4);
            const float depth = std::lerp(.20f, .65f, random(key + 5));
            const float root_radius = std::min(o.root_radius_mm, .40f) * mm * std::lerp(.82f, 1.12f, phase);
            const float tip_radius = std::min(root_radius, o.tip_radius_mm * mm);
            const float extension = .86f + .36f * random(key + 6);
            auto shell = support[face].shell;
            if (valley_seed) {
                // Start the transition at the measured shoulder and connect
                // it to a downstream lock while heading out of the part.
                for (float lane : {11.f, 16.f, 21.f}) {
                    const auto seam = parting.at(pin.x);
                    const auto from = Vec3f{pin.x, seam.y + side * lane * mm, seam.z + .24f * radius};
                    const auto lip = ray_cast(a.mesh, a.exterior_bvh, from, {0.f, 0.f, -1.f}, .49f * radius);
                    if (!lip || lip->normal.z < .33f || lip->position.z < pin.z - 5.f * mm)
                        continue;
                    const auto flow = f.flow[lip->ref.face].tangent_axis;
                    const auto lateral = Vec3f{0.f, side, 0.f};
                    const auto away = unit(lateral - lip->normal * dot(lateral, lip->normal));
                    const auto advance = unit(mix(away, flow, dot(away, flow) > .2f ? .48f : .0f));
                    const auto seat = DraftPoint{{lip->position + lip->normal * (.28f * mm), lip->normal, lip->ref},
                                                  root_radius, depth};
                    if (crosses_cavity(a, pin, seat.sample.position) ||
                        !downstream.graft(out.points, seat, advance, side > 0.f, depth, root_radius, false, true))
                        continue;
                    out.curve.feature = f.feature_by_face[lip->ref.face];
                    out.curve.source_component = a.faces[lip->ref.face].component;
                    break;
                }
            }
            const bool joined_lock = !out.points.empty();
            int unsupported_stations = 0;
            float previous_height = 0.f;
            Vec3f forward{};
            constexpr float step = .055f;
            for (int j = 1; !joined_lock && j <= int(extension / step); ++j) {
                const auto p = center + dir * radius;
                const auto &witness = f.flow[shell.ref.face];
                auto field = unit(witness.tangent_axis - dir * dot(witness.tangent_axis, dir));
                const auto down = Vec3f{0.f, 0.f, -1.f} + dir * dir.z;
                const auto part_weight = bank_weight(center + dir * length(pin - center));
                const auto slope = (a.parting.at(p.x + 4.f * mm).y - a.parting.at(p.x - 4.f * mm).y) / (8.f * mm);
                const Vec3f rail{-.16f - side * slope, side, 0.f};
                const auto away = unit(rail - dir * dot(rail, dir));
                const auto radial = unit(p - a.cranial.crown_center);
                const auto fan = unit(down * .7f + radial - dir * dot(radial, dir));
                if (length(field) < .5f)
                    field = fan;
                const float bank = part_weight * (1.f - ease((float(j) - 2.f) / 9.f));
                field = unit(mix(field, away, bank * .84f));
                if (dot(field, forward) < -.14f)
                    field = unit(mix(forward, field, .30f));
                forward = unit(field * .44f + (forward - dir * dot(forward, dir)) * .56f);
                if (length(forward) < .5f)
                    break;
                dir = unit(dir + forward * step);
                const auto foot = scalp_at(dir);
                if (foot && within_part(foot->position) && part(foot->position) * side < 0.f)
                    break;  // Graft along the last supported bank station below.
                if (!foot) {
                    // Leave the cap at a measured temple or nape and let
                    // the undercoat drape into the lower lock. Near-edge
                    // follicles can use this same route from their own pin.
                    const bool launched = !out.points.empty();
                    const auto last = launched ? out.points.back().sample.position : pin;
                    const auto radial = unit(last - center);
                    const auto along = out.points.size() > 1 ?
                        unit(last - out.points[out.points.size() - 2].sample.position) : forward;
                    const auto fall = unit(mix(along, {0.f, 0.f, -1.f}, .34f));
                    auto p = last;
                    if (!launched) {
                        out.curve.feature = f.feature_by_face[shell.ref.face];
                        out.curve.source_component = a.faces[shell.ref.face].component;
                    }
                    const int steps = launched ? 5 : 7;
                    for (int k = 0; k < steps; ++k) {
                        const auto outward = radial * (!launched && k < 3 ? (.020f - .0045f * k) * radius : 0.f);
                        const auto q = p + fall * (.044f * radius) + outward;
                        if (!hairline(q) || crosses_cavity(a, p, q))
                            break;
                        const auto hit = nearest_exterior(a, q, .28f * radius, {radial, .20f});
                        if (hit && dot(q - hit->position, hit->normal) > 1.9f * mm)
                            break;
                        if (!hit && (k >= 5 || dot(shell.position - q, radial) < 0.f))
                            break;
                        if (!source_span_supported(a, p, q, 3.6f * mm))
                            break;
                        out.points.push_back({{q, radial, hit ? hit->ref : shell.ref}, root_radius, depth});
                        p = q;
                    }
                    break;
                }
                const auto &witness_at_foot = support[foot->ref.face];
                if (witness_at_foot.covered) {
                    shell = witness_at_foot.shell;
                    unsupported_stations = 0;
                } else if (!hairline(foot->position) || ++unsupported_stations > 5) {
                    break;
                }
                if (j < 3)
                    continue;
                // Cap both the part launch and its shoulder on the ray of
                // this station. A neighboring chart triangle can face a
                // higher tier and is unsuitable as a local ceiling.
                const auto local_wall = shell_at(dir, length(foot->position - center));
                if (!local_wall || local_wall->distance < .25f * mm)
                    break;
                shell = *local_wall;
                const float gap = local_wall->distance;
                const float arch = std::lerp(.042f, .097f, depth) * radius;
                float height = std::clamp(gap * .86f + .010f * radius, .013f * radius, 1.42f * arch);
                if (part_bank) {
                    const auto scene_mm = a.frame.scene_mm(1.f);
                    const float relief = std::cos(6.2831853f * (pin.x / (26.f * scene_mm) +
                                                               side * .13f + (phase - .5f) * .15f));
                    const float wavelength = std::lerp(42.f, 62.f, phase) * scene_mm;
                    const float u = std::clamp(float(j) * step * radius / wavelength, 0.f, 1.f);
                    const float shoulder = 4.f * u * (1.f - u);
                    // The broad crest has zero slope and curvature at the
                    // ends. Vary the shoulder with the sculpted tuft and layer.
                    const float arch_height = (9.7f + 1.45f * relief + 2.2f * (depth - .42f) +
                                               3.2f * shoulder * shoulder * shoulder) * scene_mm;
                    const float measured = std::min(gap + 1.3f * mm, arch_height + .12f * radius);
                    const float exposed = ease(float(j - 2) / 5.f) * bank_weight(pin);
                    float shoulder_height = measured;
                    const auto &parting = a.parting;
                    const auto crease = parting.at(foot->position.x);
                    const float cross_bank = parting.distance(foot->position);
                    if (dir.z > .48f && std::abs(cross_bank) < .45f * radius) {
                        // The first radial hit can be the inside wall of a
                        // swept bang. Survey the visible crown shoulder from
                        // above so its loft follows the measured roof.
                        auto from = foot->position;
                        from.z = std::max(from.z, crease.z) + .28f * radius;
                        const auto roof = ray_cast(a.mesh, a.exterior_bvh, from, {0.f, 0.f, -1.f}, .47f * radius);
                        if (roof && roof->normal.z > .30f && roof->position.z > foot->position.z &&
                            roof->position.z < crease.z + .16f * radius) {
                            const float target = (roof->position.z - foot->position.z) / dir.z + .38f * mm;
                            shoulder_height = std::max(shoulder_height, std::min(target, arch_height + .14f * radius));
                        }
                    }
                    height = std::lerp(arch_height, std::max(arch_height, shoulder_height), .92f * exposed);
                    height = std::lerp(height, std::max(height, gap * .91f),
                                       .67f * ease((float(j) - 5.f) / 9.f));
                }
                if (previous_height > 0.f)
                    height = std::lerp(previous_height, height, part_bank ? .56f : .26f);
                if (const auto lining = ray_cast(a.mesh, a.cavity_barrier_bvh, foot->position, dir, height))
                    height = std::max(.55f * lining->distance, lining->distance - .006f * radius);
                height = std::min(height, gap - .20f * mm);
                const auto x = foot->position + dir * height;
                if (!hairline(x) || !exterior_point_supported(a, x, mm, false) || (!out.points.empty() &&
                    (!scalp_approach_supported(a, out.points.back().sample.position, x) ||
                     !exterior_edit_supported(a, out.points.back().sample.position, x, mm, false))))
                    break;
                if (out.points.empty()) {
                    out.curve.feature = f.feature_by_face[shell.ref.face];
                    out.curve.source_component = a.faces[shell.ref.face].component;
                }
                out.points.push_back({{x, dir, shell.ref}, root_radius, depth});
                previous_height = height;
            }
            // Every refill follows a measured downstream guide when a
            // supported handoff exists. Search back through the last few cap
            // stations if the trim boundary arrived before the uncut lock.
            bool grafted = false;
            for (unsigned retry = 0; out.points.size() >= 3 && retry < 4; ++retry) {
                const auto seat = out.points.back();
                const auto heading = unit(seat.sample.position - out.points[out.points.size() - 2].sample.position);
                if (downstream.graft(out.points, seat, heading, side > 0.f, depth, root_radius)) {
                    grafted = true;
                    break;
                }
                if ((seat.sample.position - center).z < .33f * radius)
                    break;
                out.points.pop_back();
            }
            if (!grafted && !out.points.empty() &&
                out.points.back().sample.position.z > center.z + .35f * radius) {
                out.points.clear();
                continue;
            }
            if (out.points.size() < 4 || out.curve.feature < 0) {
                out.points.clear();
                continue;
            }
            for (int pass = 0; pass < 1; ++pass) {
                for (std::size_t j = 1; j + 1 < out.points.size(); ++j) {
                    const auto prev = out.points[j - 1].sample.position;
                    const auto next = out.points[j + 1].sample.position;
                    auto &p = out.points[j].sample.position;
                    const auto q = mix(p, mix(prev, next, .5f), .40f);
                    if (scalp_approach_supported(a, prev, q) && scalp_approach_supported(a, q, next) &&
                        exterior_edit_supported(a, prev, q, mm, false) && exterior_edit_supported(a, q, next, mm, false))
                        p = q;
                }
            }
            for (std::size_t j = 0; j < out.points.size(); ++j) {
                const float t = float(j) / float(out.points.size() - 1);
                out.points[j].radius = std::lerp(root_radius, tip_radius, ease((t - .38f) / .62f));
            }
            const auto &uv = a.scalp.vertex_uv;
            auto &c = out.curve;
            c.pin = explicit_pin ? *explicit_pin : ScalpPin{face, bary,
                {uv[t[0]].x * bary.x + uv[t[1]].x * bary.y + uv[t[2]].x * bary.z,
                 uv[t[0]].y * bary.x + uv[t[1]].y * bary.y + uv[t[2]].y * bary.z}};
            c.kind = CurveKind::crown_bridge;
            c.layer = depth < .36f ? MTG_LAYER_UNDERCOAT : MTG_LAYER_BODY;
            c.foreground_tier = MTG_TIER_BODY;
            if (f.has_updo_bun)
                c.updo_region = MTG_UPDO_CAP;
            c.density_key = phase;
            c.flyaway_key = random(key + 7);
            c.feather_tip = 1;
        }
    });
    for (std::size_t i = 0; i < repaired.size(); ++i) {
        auto &points = repaired[i].points;
        if (points.empty())
            continue;
        if (d.points.size() + points.size() > INT32_MAX)
            throw SolveError(MTG_LIMIT_EXCEEDED, "Crown continuation exceeds Blender's point domain");
        d.curves[i].points = {std::uint32_t(d.points.size()), std::uint32_t(points.size())};
        d.points.insert(d.points.end(), points.begin(), points.end());
    }
    std::vector<CurveId> guide_for_patch(cap.triangles.size(), invalid_id);
    CurveId slots = 0;
    const auto viable = std::count_if(fibers.begin(), fibers.end(), [](const Bank &b) { return !b.points.empty(); });
    std::size_t visited = 0, selected = 0;
    const auto limit = std::min(std::size_t(candidates), std::size_t(viable));
    for (auto &fiber : fibers) {
        if (fiber.points.empty())
            continue;
        if (++visited * limit / std::size_t(viable) == selected)
            continue;
        ++selected;
        auto c = fiber.curve;
        auto &slot = guide_for_patch[c.pin.triangle];
        if (slot < 0) {
            // Use independent masters for differently directed scalp patches.
            // A very small strand budget has fewer slots than scalp faces.
            if (std::uint32_t(slots) >= d.guide_curve_count)
                continue;
            slot = slots++;
        }
        c.guide_curve_index = slot;
        c.points = {std::uint32_t(d.points.size()), std::uint32_t(fiber.points.size())};
        d.points.insert(d.points.end(), fiber.points.begin(), fiber.points.end());
        d.curves.push_back(c);
        ++stats.crown_bridge_curve_count;
    }
}

namespace {
constexpr unsigned refinement_iterations = 6;
constexpr unsigned max_curve_controls = 56;
constexpr unsigned max_gather_controls = 8;
constexpr std::size_t point_budget = 2400000;

struct FlowWitness {
    Vec3f position{}, tangent{}, normal{};
    LockId lock{invalid_id};
    unsigned count{};
};
using CrownFlow = std::unordered_map<CellKey, FlowWitness, CellHasher>;

bool crown_station(const SourceAnalysis &a, const DraftCurve &curve, Vec3f p) {
    const auto q = p - a.cranial.head_center;
    const auto r = a.cranial.skull_radius;
    return !curve.stem_routed && curve.braid_bundle < 0 && curve.updo_region != MTG_UPDO_COIL &&
        q.z > .39f * r && q.z < 1.40f * r && std::hypot(q.x, q.y) < 1.44f * r;
}

struct ArcStations {
    std::vector<float> distance;
    void set(std::span<const DraftPoint> path) {
        distance.resize(path.size());
        distance.front() = 0.f;
        for (std::size_t i = 1; i < path.size(); ++i)
            distance[i] = distance[i - 1] + length(path[i].sample.position - path[i - 1].sample.position);
    }
    DraftPoint sample_at(std::span<const DraftPoint> path, float s, std::size_t &j) const {
        while (j + 2 < path.size() && distance[j + 1] < s)
            ++j;
        const float width = distance[j + 1] - distance[j];
        const float t = width > 0.f ? std::clamp((s - distance[j]) / width, 0.f, 1.f) : 0.f;
        const auto &p = path[j], &q = path[j + 1];
        return {interpolate(p.sample, q.sample, t), std::lerp(p.radius, q.radius, t),
                std::lerp(p.volume_depth, q.volume_depth, t), std::lerp(p.stream_u, q.stream_u, t)};
    }
    DraftPoint sample_at(std::span<const DraftPoint> path, float s) const {
        const auto it = std::upper_bound(distance.begin(), distance.end(), s);
        auto segment = std::size_t(std::clamp<std::ptrdiff_t>(it - distance.begin() - 1, 0, path.size() - 2));
        return sample_at(path, s, segment);
    }
};

float turning(Vec3f p, Vec3f q) {
    const Vec3f cross{p.y * q.z - p.z * q.y, p.z * q.x - p.x * q.z, p.x * q.y - p.y * q.x};
    return std::atan2(length(cross), dot(p, q));
}

// The snapshot is limited to the crown portion of each authored curve.
// A circular segment supplies a finite-radius alternative when a single
// cubic cannot enter and leave a tight curl with the measured tangents.
struct CircularSpan {
    Vec3f start{}, axis{}, side{}, end{};
    float sweep{}, radius{}, arc{};

    CircularSpan(Vec3f from, Vec3f forward, Vec3f to) : start(from), axis(forward), end(to) {
        const auto delta = to - from;
        const float along = dot(delta, forward);
        const auto across = delta - forward * along;
        const float lift = length(across);
        const float chord = length(delta);
        if (lift <= 1e-4f * chord) {
            arc = along > 0.f ? chord : 0.f;
            return;
        }
        side = unit(across);
        sweep = 2.f * std::atan2(lift, along);
        radius = chord * chord / (2.f * lift);
        arc = sweep * radius;
    }
    Vec3f at(float t) const {
        if (sweep == 0.f)
            return mix(start, end, t);
        const float angle = sweep * t;
        return start + axis * (radius * std::sin(angle)) + side * (radius * (1.f - std::cos(angle)));
    }
};

struct CrownReference {
    float station{};
    Vec3f direction{}, normal{};
};
using CrownDirections = std::array<CrownReference, 8>;

CrownReference measured_flow(const SourceAnalysis &source, const FlowAndFeatures &flow, const CrownFlow &crown,
                             const DraftCurve &curve, const PathSample &p, Vec3f along, Vec3f guide, float mm) {
    if (!crown_station(source, curve, p.position))
        return {};
    const auto face = p.support.face;
    const auto axis = face >= 0 ? flow.flow[face].tangent_axis : Vec3f{};
    const auto bank = source.parting.distance(p.position) >= 0.f;
    const auto key = cell_at(p.position, 5.f * mm, bank);
    const bool has_guide = length(guide) > .5f;
    const auto reference = has_guide ? guide : axis;
    Vec3f sum = reference + axis * (has_guide ? .12f : .38f);
    Vec3f normals = p.outward;
    // Probe the touching cell on each side of the sample in three axes.
    const auto gather = [&](CellKey cell) {
        const auto it = crown.find(cell);
        if (it == crown.end())
            return;
        const auto &w = it->second;
        const float distance = length(w.position - p.position);
        if (distance >= 5.f * mm || dot(w.normal, p.outward) < .61f ||
            dot(w.tangent, length(reference) > .5f ? reference : along) < .60f)
            return;
        const float weight = (1.f - distance / (5.f * mm)) * (w.lock == curve.lock_id ? 2.6f : 1.f);
        sum = sum + w.tangent * weight;
        normals = normals + w.normal * weight;
    };
    gather(key);
    gather({key.x - 1, key.y, key.z, key.bank});
    gather({key.x + 1, key.y, key.z, key.bank});
    gather({key.x, key.y - 1, key.z, key.bank});
    gather({key.x, key.y + 1, key.z, key.bank});
    gather({key.x, key.y, key.z - 1, key.bank});
    gather({key.x, key.y, key.z + 1, key.bank});
    const auto direction = length(sum) > .25f ? unit(sum) : Vec3f{};
    return dot(direction, along) > .30f ? CrownReference{0.f, direction, unit(normals)} : CrownReference{};
}


float curve_residual(std::span<const DraftPoint> path, unsigned join, float mm, bool physical = true);
DraftPoint at_stream(std::span<const DraftPoint> path, float u);

// Shorten a crown arch to a supported bridge, holding the root and the
// incoming and outgoing tangents at the edges of the repair.
bool reseat_crown_span(const SourceAnalysis &a, std::span<const DraftPoint> path, unsigned join,
                       float mm, std::vector<DraftPoint> &out, unsigned &new_join) {
    const auto position = [&](unsigned j) { return path[j].sample.position; };
    const auto gap = [&](Vec3f p) {
        if (!crown_sheet_zone(a, p))
            return 0.f;
        const auto wall = nearest_exterior(a, p, 31.f * mm);
        return wall ? crown_excess(a, p, dot(p - wall->position, wall->normal), mm) / mm : 0.f;
    };
    const auto unsupported = [&](Vec3f p, Vec3f q) {
        return std::max({gap(mix(p, q, .25f)), gap(mix(p, q, .5f)), gap(mix(p, q, .75f)), gap(q)});
    };
    const unsigned end = unsigned(path.size() - 1);
    unsigned first = end, last = 0;
    float peak = 0.f;
    for (unsigned j = 0; j < end; ++j) {
        const float air = unsupported(position(j), position(j + 1));
        if (air > 1.65f) {
            first = std::min(first, j);
            last = j + 1;
            peak = std::max(peak, air);
        }
    }
    if (peak < 2.2f || last == end)
        return false;
    ArcStations arc;
    arc.set(path);
    const float physical = curve_residual(path, join, mm);
    const auto center = a.cranial.head_center;
    for (unsigned padding : {0u, 1u, 2u, 3u, 5u}) {
        const unsigned left = first > padding ? first - padding : 0u;
        const unsigned right = std::min(end - 1, last + padding);
        const float old_arc = arc.distance[right] - arc.distance[left];
        if (old_arc > 155.f * mm || right <= join)
            continue;
        const auto p = position(left), q = position(right);
        const float reach = length(q - p);
        if (reach < 9.f * mm || reach > 95.f * mm)
            continue;
        const auto outgoing = unit(position(right + 1) - q);
        const auto incoming = left ? unit(p - position(left - 1)) : unit(mix(unit(position(1) - p), unit(q - p), .58f));
        const bool crosses_bank = crosses_part(a, p, q);
        const auto launch_direction = unit(q - p);
        const auto inward = unit(center - mix(p, q, .5f));
        const unsigned pieces = std::max(3u, unsigned(std::ceil(reach / (8.6f * mm))));
        if (left + pieces + path.size() - right > max_curve_controls)
            continue;
        const auto ratio = (arc.distance[join] - arc.distance[left]) / old_arc;
        const unsigned candidate_join = join <= left ? join :
            left + std::clamp(unsigned(std::round(pieces * ratio)), 2u, pieces - 1);
        if (candidate_join > max_gather_controls)
            continue;
        for (float tension : {.29f, .45f, .18f}) {
            const auto enter = left ? incoming : unit(mix(incoming, launch_direction, .35f));
            const auto c0 = p + enter * (reach * tension);
            const auto c1 = q - outgoing * (reach * tension);
            for (float inset : {0.f, 3.f, 6.f, 10.f, 15.f}) {
                out.assign(path.begin(), path.begin() + left + 1);
                auto previous = p;
                auto tangent = incoming;
                for (unsigned j = 1; j <= pieces; ++j) {
                    const float u = float(j) / pieces, v = 1.f - u;
                    auto sample = arc.sample_at(path, std::lerp(arc.distance[left], arc.distance[right], u));
                    const float profile = 4.f * u * v;
                    sample.sample.position = p * (v * v * v) + c0 * (3.f * v * v * u) +
                        c1 * (3.f * v * u * u) + q * (u * u * u) + inward * (inset * mm * profile * profile);
                    const auto x = sample.sample.position;
                    const auto step = x - previous;
                    const float width = length(step) / mm;
                    if (width < (left + j > candidate_join ? 2.01f : .12f) || width > 25.98f ||
                        (left + j > 1 && turning(tangent, step) > .725f) ||
                        unsupported(previous, x) > 1.35f || (!crosses_bank && crosses_part(a, previous, x)) ||
                        crosses_cavity(a, previous, x) || open_head_edit_blocked(a, x))
                        break;
                    out.push_back(sample);
                    previous = x;
                    tangent = step;
                }
                if (out.size() != left + pieces + 1 || turning(tangent, outgoing) > .725f)
                    continue;
                out.insert(out.end(), path.begin() + right + 1, path.end());
                if (curve_residual(out, candidate_join, mm, false) <= 1.f &&
                    curve_residual(out, candidate_join, mm) <= std::max(1.f, physical) + .025f) {
                    new_join = candidate_join;
                    return true;
                }
            }
        }
    }
    return false;
}

// The integrated rotation distinguishes a compact reversal from opposing
// bends in an S. Compactness only selects spans for a source-support test.
template <class Position, class Visit>
void compact_returns(unsigned count, unsigned join, float mm, Position pos, Visit visit) {
    if (count <= join + 4)
        return;
    std::vector<float> distance(count);
    std::vector<Vec3f> rotation(count);
    auto before = unit(pos(join + 1) - pos(join));
    distance[join + 1] = length(pos(join + 1) - pos(join));
    for (unsigned j = join + 1; j + 1 < count; ++j) {
        const auto step = pos(j + 1) - pos(j);
        const float chord = length(step);
        const auto after = unit(step);
        const Vec3f axis{before.y * after.z - before.z * after.y, before.z * after.x - before.x * after.z,
                         before.x * after.y - before.y * after.x};
        rotation[j] = rotation[j - 1] + unit(axis) * turning(before, after);
        distance[j + 1] = distance[j] + chord;
        before = after;
    }
    for (unsigned left = join; left + 4 < count; ++left)
        for (unsigned right = left + 4; right < count; ++right) {
            const float walked = distance[right] - distance[left];
            if (walked > 106.f * mm)
                break;
            const float sweep = length(rotation[right - 1] - rotation[left]);
            if (sweep < 2.80f || walked < 11.f * mm)
                continue;
            const float closure = length(pos(right) - pos(left)) / walked;
            if (closure < .48f)
                visit(left, right, sweep, closure);
        }
}

// A supported return can keep all of its bend. Use the measured departure
// from the shell as the contact allowance, including authored layer depth.
void return_support_reaches(const SourceAnalysis &a, std::span<const DraftPoint> path, unsigned join,
                            float mm, std::span<float> reaches) {
    std::fill(reaches.begin(), reaches.end(), 0.f);
    const auto pos = [&](unsigned j) { return path[j].sample.position; };
    compact_returns(unsigned(path.size()), join, mm, pos, [&](unsigned left, unsigned right, float, float) {
        for (unsigned j = left; j <= right; ++j) {
            if (reaches[j] != 0.f)
                continue;
            const auto seat = nearest_exterior(a, pos(j), 12.f * mm);
            reaches[j] = seat ? std::max(1.8f * mm, seat->distance + .55f * mm) : INFINITY;
        }
    });
}

struct UnsupportedReturn {
    unsigned first{}, last{};
};

UnsupportedReturn unsupported_return(const SourceAnalysis &a, std::span<const DraftPoint> path,
                                     std::span<const DraftPoint> authored, unsigned join, float mm) {
    UnsupportedReturn result;
    float score = 0.f;
    const auto pos = [&](unsigned j) { return path[j].sample.position; };
    std::array<float, max_curve_controls> gaps{}, losses{};
    gaps.fill(-1.f);
    compact_returns(unsigned(path.size()), join, mm, pos, [&](unsigned left, unsigned right, float sweep, float closure) {
        const float priority = sweep * (1.f - closure);
        if (sweep < 3.20f || priority <= score)
            return;
        unsigned missed = 0, lost = 0;
        bool detached = false;
        for (unsigned j = left + 1; j <= right; ++j) {
            if (gaps[j] < 0.f) {
                const auto midpoint = mix(pos(j - 1), pos(j), .5f);
                const auto u = std::midpoint(path[j - 1].stream_u, path[j].stream_u);
                const auto anchor = at_stream(authored, u).sample;
                const auto component = anchor.support.face >= 0 ? a.faces[anchor.support.face].component : invalid_id;
                const SurfaceFilter filter{{}, -1.f, component};
                const auto seat = nearest_exterior(a, anchor.position, 7.f * mm, filter);
                const auto hit = nearest_exterior(a, midpoint, 7.f * mm, filter);
                gaps[j] = hit ? hit->distance : 7.f * mm;
                losses[j] = seat ? gaps[j] - seat->distance : 0.f;
            }
            missed += gaps[j] > 2.5f * mm;
            detached |= gaps[j] > 4.2f * mm;
            lost += gaps[j] > 1.8f * mm && losses[j] > .65f * mm;
        }
        if (lost >= 2 || (missed >= 2 && (detached || 2 * missed >= right - left))) {
            result = {left, right};
            score = priority;
        }
    });
    return result;
}

// Refit the unsupported detour in place. Keep the measured exit and both
// untouched shoulders, or move the gather onto the new bridge when the
// detour begins at the launch. Every replacement edge must have a witness.
bool reseat_unsupported_return(const SourceAnalysis &a, std::span<const DraftPoint> path,
                              std::span<const DraftPoint> authored, unsigned join, float mm,
                              std::vector<DraftPoint> &out, unsigned &new_join) {
    if (path.size() <= join + 5 || path.size() > max_curve_controls)
        return false;
    const auto turn = unsupported_return(a, path, authored, join, mm);
    if (!turn.last)
        return false;
    ArcStations arc;
    arc.set(path);
    const auto pos = [&](unsigned j) { return path[j].sample.position; };
    const unsigned end = unsigned(path.size() - 1);
    for (unsigned pad = 0; pad <= 6; ++pad) {
        const unsigned left = turn.first - std::min(turn.first, pad);
        for (unsigned right = turn.last; right <= std::min(end, turn.last + 6); ++right) {
            const auto p = pos(left), q = pos(right);
            const float span = length(q - p);
            if (span < 5.f * mm || span > .76f * (arc.distance[right] - arc.distance[left]))
                continue;
            const auto axis = unit(q - p);
            const auto enter = left ? unit(p - pos(left - 1)) : axis;
            const auto exit = right < end ? unit(pos(right + 1) - q) : axis;
            const unsigned base = std::max(3u, unsigned(std::ceil(span / (7.f * mm))));
            for (unsigned pieces : {base, base + 2, base + 4}) {
                if (left + pieces + path.size() - right > max_curve_controls)
                    continue;
                for (float handle : {.38f, .23f, .54f, .70f}) {
                    const auto c0 = p + enter * (span * handle), c1 = q - exit * (span * handle);
                    out.assign(path.begin(), path.begin() + left + 1);
                    unsigned departure = left < join ? std::max(2u, left + 1) : join;
                    auto prior = p;
                    for (unsigned j = 1; j <= pieces; ++j) {
                        const float t = float(j) / pieces, u = 1.f - t;
                        const auto pt = j == pieces ? q : p * (u * u * u) + c0 * (3.f * u * u * t) +
                            c1 * (3.f * u * t * t) + q * (t * t * t);
                        const auto surface = nearest_exterior(a, pt, 3.25f * mm);
                        if (left < join && left + j > departure && left + j <= std::min(join, max_gather_controls) &&
                            (!surface || !source_span_supported(a, prior, pt, 3.25f * mm)))
                            departure = left + j;
                        const bool shell = left + j > departure;
                        if (crosses_part(a, prior, pt) || crosses_cavity(a, prior, pt) ||
                            open_head_edit_blocked(a, pt) ||
                            (shell ? !surface || !source_span_supported(a, prior, pt, 3.25f * mm) : !scalp_approach_supported(a, prior, pt)))
                            break;
                        auto point = j == pieces ? path[right] :
                            arc.sample_at(path, std::lerp(arc.distance[left], arc.distance[right], t));
                        point.sample.position = pt;
                        if (j < pieces && shell) {
                            point.sample.outward = surface->normal;
                            point.sample.support = surface->ref;
                        }
                        out.push_back(point);
                        prior = pt;
                    }
                    if (out.size() != left + pieces + 1 || departure >= left + pieces)
                        continue;
                    out.insert(out.end(), path.begin() + right + 1, path.end());
                    if (curve_residual(out, departure, mm, false) <= 1.f) {
                        new_join = departure;
                        return true;
                    }
                }
            }
        }
        if (left == 0)
            break;
    }
    return false;
}

bool trim_free_tip(std::span<const DraftPoint> path, const ArcStations &arc, unsigned join, float end,
                   float mm, std::vector<DraftPoint> &out, bool compact = false) {
    const auto split = std::upper_bound(arc.distance.begin(), arc.distance.end(), end);
    const auto count = std::size_t(split - arc.distance.begin());
    if (count <= join + (compact ? 1u : 2u) || end >= arc.distance.back())
        return false;
    out.assign(path.begin(), path.begin() + count);
    const auto tip = arc.sample_at(path, end);
    if (length(tip.sample.position - out.back().sample.position) >= 2.02f * mm)
        out.push_back(tip);
    const float taper = std::min(22.f * mm, .18f * (end - arc.distance[join]));
    out.back().radius = path.back().radius;
    for (auto i = out.size() - 2; i > join && end - arc.distance[i] < taper; --i)
        out[i].radius = std::lerp(path.back().radius, out[i].radius, ease((end - arc.distance[i]) / taper));
    out.back().stream_u = 1.f;
    return true;
}

// A tight terminal return can leave no room to round the bend
// while retaining its original endpoint. End the free fiber at the fold.
bool release_folded_tip(const SourceAnalysis &a, std::span<const DraftPoint> path, unsigned join,
                        float mm, std::vector<DraftPoint> &out) {
    if (join == 0 || curve_residual(path, join, mm, false) <= 1.f)
        return false;
    ArcStations arc;
    arc.set(path);
    for (unsigned j = join; j + 1 < path.size(); ++j) {
        const auto p = path[j].sample.position;
        const auto incoming = unit(p - path[j - 1].sample.position);
        const auto outgoing = unit(path[j + 1].sample.position - p);
        if (turning(incoming, outgoing) <= .734f)
            continue;
        if (arc.distance.back() - arc.distance[j] > 18.f * mm)
            return false;
        out.assign(path.begin(), path.begin() + j + 1);
        if (j == join) {
            // Retain a real exterior chord after the pinned gather.
            auto tip = path[j + 1];
            const auto measured = tip.sample.position;
            const bool crosses_liner = crosses_cavity(a, p, measured);
            const float chord = std::clamp(length(measured - p), 2.025f * mm, 6.f * mm);
            for (float toward : {.65f, .79f, .51f, .34f}) {
                const auto step = unit(mix(incoming, outgoing, toward)) * chord;
                tip.sample.position = p + step;
                const auto wall = nearest_exterior(a, tip.sample.position, 3.4f * mm);
                // The last gather point can lie on an interior liner.
                // Preserve a short measured exit on that liner when the
                // exterior-only tree cannot witness the sub-mm adjustment.
                const bool supported = wall ?
                    dot(tip.sample.position - wall->position, wall->normal) <= 1.05f * mm :
                    length(tip.sample.position - measured) <= 1.02f * mm;
                if (!supported || turning(incoming, step) > .725f ||
                    (!crosses_liner && crosses_cavity(a, p, tip.sample.position)) ||
                    open_head_edit_blocked(a, tip.sample.position))
                    continue;
                out.push_back(tip);
                if (curve_residual(out, join, mm, false) <= 1.f)
                    break;
                out.pop_back();
            }
            if (out.size() == j + 1)
                return false;
        }
        out.back().radius = path.back().radius;
        out.back().stream_u = 1.f;
        return curve_residual(out, join, mm, false) <= 1.f;
    }
    return false;
}

// End a strand at its last supported hem before it picks up another tier.
// An enclosing tube can back a strand even deep below its visible surface.
bool release_unsupported_tail(const SourceAnalysis &a, std::span<const DraftPoint> path, unsigned join,
                              float mm, std::vector<DraftPoint> &out) {
    const auto foot = a.cranial.head_center.z - .82f * a.cranial.skull_radius;
    if (path.size() < join + 5 || path.back().sample.position.z > foot)
        return false;
    ArcStations arc;
    arc.set(path);
    const float end = arc.distance.back();
    const float start = std::max(end - 122.f * mm, std::lerp(arc.distance[join], end, .67f));
    float lost_at = end;
    const auto probes = unsigned(std::ceil((end - start) / (3.f * mm)));
    for (unsigned i = 0; i <= probes; ++i) {
        const float s = std::lerp(start, end, float(i) / std::max(1u, probes));
        const auto q = arc.sample_at(path, s).sample.position;
        const auto wall = nearest_exterior(a, q, 22.f * mm);
        const bool live = q.z > foot || (wall && (wall->distance <= 2.7f * mm ||
            (dot(q - wall->position, wall->normal) < .25f * mm && distal_tube_contains(a, q, *wall, 22.f * mm))));
        if (live)
            lost_at = end;
        else if (lost_at == end)
            lost_at = s;
    }
    // Only release an unsupported terminal run. A later supported section
    // is a continuation, even when the handoff crosses a thin surface gap.
    return end - lost_at >= 12.f * mm && trim_free_tip(path, arc, join, lost_at - 3.f * mm, mm, out);
}

// A near-antiparallel pair of overlapping edges indicates a return onto
// the same lock. Compare segments, since sparse fitted controls can straddle
// an entire contact even when no pair of control positions is close.
unsigned distal_retrace_cap(const SourceAnalysis &a, std::span<const DraftPoint> path, unsigned join, float mm) {
    const unsigned end = unsigned(path.size() - 1);
    for (unsigned j = join + 4; j < end; ++j) {
        const auto &p = path[j].sample;
        const auto &q = path[j + 1].sample;
        if (!distal_lock_zone(a, p.position))
            continue;
        const auto dir = unit(q.position - p.position);
        float walked = length(p.position - path[j - 1].sample.position);
        for (unsigned k = j - 2; k > join && walked < 78.f * mm; --k) {
            const auto &before = path[k].sample;
            const auto &after = path[k + 1].sample;
            const auto edge = after.position - before.position;
            const auto along = unit(edge);
            walked += length(edge);
            if (walked < 9.f * mm || dot(along, dir) > -.81f)
                continue;
            for (float t : {.10f, .32f, .55f, .78f, .94f}) {
                const auto witness = mix(p.position, q.position, t);
                const float u = dot(witness - before.position, along) / std::max(1e-10f, length(edge));
                if (u < 0.f || u > 1.f || length(witness - mix(before.position, after.position, u)) > 5.f * mm)
                    continue;
                // Overlapping limbs of a routed fiber can have different
                // support ids at a welded contact. The reversal and overlap
                // in 3D are the witness, even after the fit changes stations.
                // Keep the distal extremum on the incoming axis. If the
                // match is at a single turn without a return arm, leave it.
                unsigned cap = k + 1;
                for (unsigned i = k + 2; i <= j; ++i)
                    if (dot(path[i].sample.position - path[cap].sample.position, along) > 0.f)
                        cap = i;
                if (cap > k + 1 && cap < j)
                    return cap;
            }
        }
    }
    return end;
}

// A low return may be the exposed end of a lock. Test the whole removed
// arm, since a fixed number of controls depends on the fit's sampling.
bool supported_distal_hook(const SourceAnalysis &a, std::span<const DraftPoint> path,
                           const ArcStations &arc, unsigned join, unsigned cut, float mm) {
    if (a.scalp.is_explicit || cut <= join || cut + 1 >= path.size())
        return false;
    const float r = a.cranial.skull_radius;
    const float floor = a.cranial.head_center.z - 1.65f * r;
    const auto pos = [&](unsigned i) { return path[i].sample.position; };
    if (pos(cut).z > floor || arc.distance.back() - arc.distance[cut] < 7.f * mm)
        return false;
    const auto base = arc.sample_at(path, std::max(arc.distance[join], arc.distance[cut] - 15.f * mm)).sample.position;
    const auto incoming = unit(pos(cut) - base);
    float low = pos(cut).z, rise = 0.f, separation = 0.f;
    for (unsigned j = cut + 1; j < path.size(); ++j) {
        const auto p = pos(j);
        if (p.z > floor || (p.y - a.cranial.head_center.y) * (pos(cut).y - a.cranial.head_center.y) <= 0.f)
            return false;
        low = std::min(low, p.z);
        rise = std::max(rise, p.z - low);
        separation = std::max(separation, length(cross(incoming, p - pos(cut))));
    }
    if (rise < 2.4f * mm || separation < 6.f * mm)
        return false;
    const float reach = 4.5f * mm;
    const auto anchor = nearest_exterior(a, pos(cut), reach);
    if (!anchor)
        return false;
    auto component = a.faces[anchor->ref.face].component;
    for (unsigned j = cut + 1; j < path.size(); ++j) {
        const auto from = pos(j - 1), to = pos(j);
        if (crosses_cavity(a, from, to) || crosses_part(a, from, to) || open_head_edit_blocked(a, to))
            return false;
        if (source_span_supported(a, from, to, reach, component) &&
            nearest_exterior(a, to, reach, {{}, -1.f, component}))
            continue;
        const auto next = nearest_exterior(a, to, reach);
        if (!next)
            return false;
        const auto next_component = a.faces[next->ref.face].component;
        if (next_component == component)
            return false;
        // A seam can change component only where both source witnesses
        // overlap. This keeps a disconnected or airborne return ineligible.
        const auto cross_station = mix(from, to, .5f);
        if (!source_span_supported(a, from, cross_station, reach, component) ||
            !source_span_supported(a, cross_station, to, reach, next_component) ||
            !nearest_exterior(a, cross_station, reach, {{}, -1.f, component}) ||
            !nearest_exterior(a, cross_station, reach, {{}, -1.f, next_component}))
            return false;
        component = next_component;
    }
    return true;
}

// Find a coherent spatial return. Opposite bends of an S cancel in the
// rotation vector; projecting into any fixed view would conflate the two.
bool open_compact_crown_return(const SourceAnalysis &a, const DraftCurve &curve,
                               std::span<const DraftPoint> path, const ArcStations &arc,
                               unsigned join, float mm, std::vector<DraftPoint> &out) {
    if (length(curve.plume_width_axis) > .5f || curve.braid_bundle >= 0 ||
        curve.updo_region == MTG_UPDO_COIL || path.size() < join + 4)
        return false;
    const float r = a.cranial.skull_radius;
    if (arc.distance.back() - arc.distance[join] > .70f * r || arc.distance.back() > 1.12f * r)
        return false;
    const auto pos = [&](unsigned j) { return path[j].sample.position; };
    unsigned apex = join;
    for (unsigned j = join + 1; j < path.size(); ++j)
        if (pos(j).z > pos(apex).z)
            apex = j;
    const auto tail = unsigned(path.size() - 1);
    const auto roof = a.scalp.bvh.nodes.front().bounds.max.z;
    // The gather can end high on the rising side. Use the whole rooted
    // approach to identify the arch and require the tip to land back at its base.
    if (apex <= join || apex + 1 >= tail || pos(apex).z < roof + .075f * r ||
        pos(apex).z - pos(join).z < .027f * r || pos(apex).z - pos(0).z < .115f * r ||
        pos(apex).z - pos(tail).z < .126f * r || pos(tail).z > pos(0).z + .045f * r ||
        length(pos(tail) - pos(0)) > .255f * r || unit(pos(tail) - pos(tail - 1)).z > -.45f)
        return false;
    const float cap = std::lerp(arc.distance[apex], arc.distance[apex + 1],
                                std::lerp(.20f, .50f, curve.flyaway_key));
    return trim_free_tip(path, arc, join, cap, mm, out, true);
}

float closed_return_station(const SourceAnalysis &a, std::span<const DraftPoint> path,
                            const ArcStations &arc, unsigned join, bool raised, float mm, float phase) {
    const float end = arc.distance.back();
    const auto pos = [&](unsigned j) { return path[j].sample.position; };
    std::array<Vec3f, max_curve_controls> tangents{}, rotation{};
    for (unsigned j = join; j + 1 < path.size(); ++j) {
        tangents[j] = unit(pos(j + 1) - pos(j));
        if (j > join) {
            const auto before = tangents[j - 1], after = tangents[j];
            const Vec3f axis{before.y * after.z - before.z * after.y, before.z * after.x - before.x * after.z,
                             before.x * after.y - before.y * after.x};
            rotation[j] = unit(axis) * turning(before, after);
        }
    }
    const float r = a.cranial.skull_radius;
    const float foot = a.cranial.head_center.z - 1.80f * r;
    float cap = end;
    if (end - arc.distance[join] < 1.15f * r) {
        unsigned apex = join;
        for (unsigned j = join + 1; j < path.size(); ++j)
            if (pos(j).z > pos(apex).z)
                apex = j;
        const auto peak = pos(apex);
        const float rise = peak.z - pos(join).z;
        const auto scalp_top = a.scalp.bvh.nodes.front().bounds.max.z;
        if (apex > join && rise > .035f * r && rise < .37f * r &&
            peak.z > scalp_top + (raised ? .055f : .105f) * r) {
            for (unsigned j = apex + 2; j < path.size(); ++j) {
                if (peak.z - pos(j).z < .031f * r)
                    continue;
                for (unsigned k = join; k < apex; ++k) {
                    const auto walked = arc.distance[j] - arc.distance[k];
                    if (walked > 8.f * mm && walked < .73f * r &&
                        length(pos(j) - pos(k)) < .34f * walked && dot(tangents[k], tangents[j - 1]) < -.38f) {
                        const float cap_station = std::lerp(arc.distance[apex], arc.distance[j],
                                                           std::lerp(.12f, .36f, phase));
                        return cap_station;
                    }
                }
            }
        }
    }
    if (!raised) {
        unsigned low = join;
        for (unsigned j = join + 1; j < path.size(); ++j) {
            if (pos(j).z <= pos(low).z) {
                low = j;
                continue;
            }
            const bool outer = std::abs(pos(j).y - a.cranial.head_center.y) > 1.33f * r;
            if (pos(j).z > foot || pos(j).z - pos(low).z < (outer ? .18f : .26f) * r || low < join + 3)
                continue;
            for (unsigned k = low - 1; k > join && arc.distance[j] - arc.distance[k] < 3.30f * r; --k) {
                const float walked = arc.distance[j] - arc.distance[k];
                if (walked < 1.03f * r || pos(k).z - pos(low).z < .29f * r ||
                    length(pos(j) - pos(k)) > std::min(.66f * r, .43f * walked) ||
                    dot(tangents[k], tangents[j - 1]) > .18f)
                    continue;
                cap = std::lerp(arc.distance[low], arc.distance[j], std::lerp(.14f, .46f, phase));
                break;
            }
            if (cap < end)
                break;
        }
    }
    for (unsigned j = join + 4; j < path.size() && arc.distance[j] < cap; ++j) {
        if (!raised && pos(j).z > a.cranial.head_center.z - .64f * r)
            continue;
        Vec3f total{};
        for (unsigned k = j - 1; k > join; --k) {
            total = total + rotation[k];
            const float walked = arc.distance[j] - arc.distance[k - 1];
            if (walked > (raised ? 82.f * mm : 3.8f * r))
                break;
            if (walked < 20.f * mm)
                continue;
            const auto span = pos(j) - pos(k - 1);
            const float bend = length(total);
            if (bend >= 3.98f && length(span) <= .43f * walked) {
                const float far = walked > 1.25f * r ? .76f : .84f;
                return std::lerp(arc.distance[k - 1], arc.distance[j], std::lerp(far - .15f, far, phase));
            }
            const auto lateral = std::min(std::abs(pos(j).y - a.cranial.head_center.y),
                                          std::abs(pos(k - 1).y - a.cranial.head_center.y));
            if (raised || pos(j).z > foot || lateral < 1.13f * r || walked < 1.12f * r || bend < 3.18f ||
                length(span) > .53f * walked || dot(span, tangents[k - 1]) > .21f * walked)
                continue;
            float unsigned_bend = 0.f;
            for (auto turn = k; turn < j; ++turn)
                unsigned_bend += length(rotation[turn]);
            if (bend >= .81f * unsigned_bend)
                return std::lerp(arc.distance[k - 1], arc.distance[j], std::lerp(.72f, .87f, phase));
        }
    }
    return cap;
}

// Release narrow overlapping groups at nearby arc stations and converge the
// cross-section toward their lane guide. All edited chords must remain in
// the source lock and satisfy the same physical envelope as the fitted fiber.
bool feather_terminal(const SourceAnalysis &a, const DraftCurve &curve, std::span<const DraftPoint> path,
                      std::span<const DraftPoint> guide, unsigned join, float mm, bool has_plait,
                      bool paired_tails, std::vector<DraftPoint> &out, bool preserve_hooks = true) {
    const auto head = a.cranial.head_center;
    const float radius = a.cranial.skull_radius;
    const auto tip = path.back().sample.position;
    if (curve.kind == CurveKind::macro_guide || guide.size() < 4 || tip.z > head.z - 1.10f * radius)
        return false;
    ArcStations arc;
    arc.set(path);
    const float full = arc.distance.back(), exterior = full - arc.distance[join];
    if (exterior < 72.f * mm)
        return false;
    // The tuft of a plait loses the regular lobe structure measured at its
    // mount. Keep that identification through the end of the hanging bundle.
    const auto relative = tip - head;
    const bool plait = has_plait && relative.z < -1.53f * radius &&
        std::abs(relative.y) > 1.03f * radius && relative.x < .40f * radius;
    const float lay = std::clamp(.78f * curve.flyaway_key + .22f * curve.density_key, 0.f, 1.f);
    const float capacity = std::min(.12f * exterior, (plait ? 27.f : 16.f) * mm);
    float end = full - capacity * ease((lay - .16f) / .84f);
    if (paired_tails && exterior > 3.8f * radius) {
        const auto at = [&](float station) { return arc.sample_at(path, station).sample.position; };
        const auto direction = [&](float station) {
            return unit(at(std::min(full, station + 8.f * mm)) -
                        at(std::max(arc.distance[join], station - 8.f * mm)));
        };
        const float floor = head.z + .69f * (a.exterior_bvh.nodes.front().bounds.min.z - head.z);
        float descent = 0.f;
        float drop_start = full;
        for (float station = arc.distance[join] + 9.f * mm; station + 8.f * mm < full; station += 5.f * mm) {
            const auto p = at(station);
            const auto heading = direction(station);
            const float side = p.y - head.y;
            if (p.z > floor)
                continue;
            if (heading.z < -.53f && std::abs(side) > 1.06f * radius) {
                if (descent == 0.f)
                    drop_start = station;
                descent = std::min(70.f * mm, descent + 5.f * mm);
                continue;
            }
            if (descent < 30.f * mm || heading.z < -.35f || heading.y * side >= -.22f * std::abs(side)) {
                descent = std::max(0.f, descent - 3.f * mm);
                continue;
            }
            // Find where the falling shaft turns inward. End on the first J
            // sweep before a sculpted cap can flip up or roll across the tail.
            float far = std::min(full, station + 38.f * mm);
            for (float t = station + 5.f * mm; t < far; t += 4.f * mm) {
                const auto forward = direction(t);
                if (forward.z > .18f || dot(forward, heading) < .66f || forward.y * side >= 0.f) {
                    far = t;
                    break;
                }
            }
            const float near = std::max(drop_start, station - 41.f * mm);
            end = std::min(end, std::lerp(near, far, std::pow(1.f - lay, .68f)));
            break;
        }
        // A few lanes take a second dive toward the open midline after the
        // primary sweep. Their broken descent can evade the shaft run above.
        const auto released_tip = at(end);
        const float tip_side = released_tip.y - head.y;
        if (released_tip.z < floor && std::abs(tip_side) < 1.04f * radius && direction(end).z < -.54f) {
            const float search_start = std::max(arc.distance[join] + 10.f * mm, end - 1.60f * radius);
            for (float station = end - .32f * radius; station > search_start; station -= 4.f * mm) {
                const auto p = at(station);
                const float side = p.y - head.y;
                if (p.z > floor || p.z - released_tip.z < .27f * radius || side * tip_side <= 0.f ||
                    std::abs(side) < 1.04f * radius || std::abs(side) > 1.85f * radius)
                    continue;
                const auto heading = direction(station);
                if (heading.z > -.33f && heading.y * side < -.57f * std::abs(side)) {
                    end = std::min(end, station + std::lerp(2.f, 8.f, lay) * mm);
                    break;
                }
            }
        }
        // The paired-tail cut is a silhouette heuristic. A supported upward
        // turn must keep its full run after the ordinary retrace tests.
        const auto cut = unsigned(std::upper_bound(arc.distance.begin(), arc.distance.end(), end) -
                                  arc.distance.begin() - 1);
        if (preserve_hooks && supported_distal_hook(a, path, arc, join, cut, mm) &&
            distal_retrace_cap(a, path, join, mm) + 1 == path.size())
            return false;
        if (end >= full - 2.f * mm || !trim_free_tip(path, arc, join, end, mm, out))
            return false;
        // Keep the lane spacing of the J. Feathering the free length and
        // radius lets sub-locks taper without squeezing them into one tip.
        for (unsigned j = join + 1; j + 1 < out.size(); ++j) {
            const float taper = ease((end - arc.distance[j]) / (51.f * mm));
            out[j].radius = std::lerp(path.back().radius, out[j].radius, taper);
        }
        return true;
    }
    if (plait && exterior > 95.f * mm) {
        const auto at = [&](float s) { return arc.sample_at(path, s).sample.position; };
        for (float s = std::max(arc.distance[join] + 29.f * mm, full - 88.f * mm); s + 18.f * mm < full; s += 5.f * mm) {
            if ((at(s).z - head.z) > -1.63f * radius)
                continue;
            const auto incoming = unit(at(s) - at(s - 20.f * mm));
            const auto outgoing = unit(at(s + 18.f * mm) - at(s));
            if (dot(incoming, outgoing) < .48f && outgoing.z > -.48f) {
                end = std::min(end, s + std::lerp(21.f, -3.f, lay) * mm);
                break;
            }
        }
    }
    if (end < full - 2.f * mm) {
        if (!trim_free_tip(path, arc, join, end, mm, out))
            return false;
    } else {
        out.assign(path.begin(), path.end());
    }
    if (plait) {
        const float taper = 33.f * mm;
        const float tip_radius = path.back().radius;
        for (unsigned j = join + 1; j + 1 < out.size(); ++j) {
            const float edge = ease((end - arc.distance[j]) / taper);
            out[j].radius = std::lerp(tip_radius, out[j].radius, std::lerp(.12f, 1.f, edge));
        }
    }
    const float original = curve_residual(out, join, mm);
    const float shoulder = std::min((plait ? 42.f : 61.f) * mm, .37f * exterior);
    auto result = out;
    bool edited = plait || out.size() != path.size() ||
        length(out.back().sample.position - tip) > .05f * mm;
    for (unsigned j = join + 1; j < out.size(); ++j) {
        const float u = j + 1 == out.size() ? 1.f : ease((arc.distance[j] - (end - shoulder)) / shoulder);
        if (u <= 0.f)
            continue;
        const auto p = out[j].sample.position;
        const auto axis = unit(p - out[j - 1].sample.position);
        float best = 8.5f * mm;
        Vec3f target = p;
        for (unsigned k = 1; k < guide.size(); ++k) {
            const auto base = guide[k - 1].sample.position;
            const auto edge = guide[k].sample.position - base;
            const float h = length(edge);
            if (h <= 0.f || dot(axis, edge) < .80f * h)
                continue;
            const float t = dot(p - base, edge) / (h * h);
            if (t < 0.f || t > 1.f)
                continue;
            const auto point = base + edge * t;
            const float error = length(point - p);
            if (error < best) {
                best = error;
                target = point;
            }
        }
        if (best >= 8.5f * mm)
            continue;
        const auto delta = target - p;
        const auto transverse = delta - axis * dot(axis, delta);
        const auto q = p + transverse * (u * std::lerp(.44f, .76f, curve.density_key));
        if (length(q - p) < .07f * mm || !exterior_edit_supported(a, result[j - 1].sample.position, q, mm) ||
            (j + 1 < out.size() && !exterior_edit_supported(a, q, out[j + 1].sample.position, mm)))
            continue;
        result[j].sample.position = q;
    }
    if (curve_residual(result, join, mm, false) <= 1.f &&
        curve_residual(result, join, mm) <= original + .015f) {
        edited |= length(result.back().sample.position - tip) > .05f * mm;
        out.swap(result);
    }
    return edited;
}

bool continue_distal_tip(const SourceAnalysis &a, const FlowAndFeatures &flow, const DraftCurve &curve,
                         std::span<const DraftPoint> path, unsigned join, float mm, std::vector<DraftPoint> &out) {
    const auto tip = path.back().sample.position;
    const auto q = tip - a.cranial.head_center;
    const auto r = a.cranial.skull_radius;
    if (path.size() < join + 6 || path.size() + 2 > max_curve_controls || q.z > -2.1f * r ||
        curve.kind == CurveKind::macro_guide || curve.flyaway_key < .16f)
        return false;
    out.assign(path.begin(), path.end());
    const float original = curve_residual(path, join, mm);
    const auto terminal_radius = out.back().radius;
    const unsigned steps = unsigned(std::lerp(5.f, 12.f, curve.flyaway_key));
    for (unsigned step = 0; step < steps && out.size() < max_curve_controls; ++step) {
        auto last = out.back();
        const auto p = last.sample.position;
        const auto incoming = unit(p - out[out.size() - 2].sample.position);
        const auto side = last.sample.outward;
        const auto wall = nearest_exterior(a, p, 7.f * mm, {side, .12f});
        if (!wall)
            break;
        const float depth = std::clamp(dot(p - wall->position, wall->normal), -4.8f * mm, .60f * mm);
        const auto tangent = unit(incoming - wall->normal * dot(incoming, wall->normal));
        auto axis = flow.flow[wall->ref.face].tangent_axis;
        if (dot(axis, tangent) < 0.f)
            axis = axis * -1.f;
        const auto heading = dot(axis, tangent) > .54f ? unit(mix(tangent, axis, .25f)) : tangent;
        if (dot(heading, incoming) < .71f)
            break;
        std::optional<DraftPoint> continuation;
        for (const float pitch : {6.7f, 4.6f}) {
            const auto query = p + heading * (pitch * mm);
            const auto next = nearest_exterior(a, query - wall->normal * depth, 3.3f * mm, {wall->normal, .24f});
            if (!next)
                continue;
            const auto target = next->position + next->normal * depth;
            const auto edge = target - p;
            const auto dir = unit(edge);
            const auto next_axis = flow.flow[next->ref.face].tangent_axis;
            if (length(edge) < 3.15f * mm || dot(dir, incoming) < .83f || std::abs(dot(dir, next_axis)) < .55f ||
                !exterior_edit_supported(a, p, target, mm))
                continue;
            unsigned previous = 0;
            for (; previous + 4 < out.size(); ++previous) {
                if (length(out[previous].sample.position - target) < 4.f * mm)
                    break;
            }
            if (previous + 4 < out.size())
                continue;
            last.sample = {target, next->normal, next->ref};
            continuation = last;
            break;
        }
        if (!continuation)
            break;
        out.back().radius = std::min(out[out.size() - 2].radius, terminal_radius * 1.8f);
        out.push_back(*continuation);
    }
    if (out.size() <= path.size() || curve_residual(out, join, mm, false) > 1.f ||
        curve_residual(out, join, mm) > original + .045f)
        return false;
    ArcStations arc;
    arc.set(out);
    const auto anchor = unsigned(path.size() - 2);
    const float start = arc.distance[anchor], end = arc.distance.back();
    const float u = out[anchor].stream_u;
    const float shaft_radius = out[anchor].radius;
    for (unsigned j = anchor + 1; j < out.size(); ++j) {
        const float t = (arc.distance[j] - start) / (end - start);
        out[j].stream_u = std::lerp(u, 1.f, t);
        out[j].radius = std::lerp(shaft_radius, terminal_radius, ease(t));
    }
    return true;
}

bool bed_short_crown_tip(const SourceAnalysis &a, const DraftCurve &curve, std::span<const DraftPoint> path,
                         unsigned join, float mm, std::vector<DraftPoint> &out) {
    const auto tip = path.back().sample.position;
    const auto r = a.cranial.skull_radius;
    if (!crown_station(a, curve, tip) || tip.z < a.cranial.head_center.z + .56f * r ||
        (a.parting.split() && on_part(a, tip) && std::abs(a.parting.distance(tip)) < 8.f * mm))
        return false;
    ArcStations arc;
    arc.set(path);
    const float end = arc.distance.back(), exterior = end - arc.distance[join];
    if (exterior > .92f * r)
        return false;
    const float reach = std::min(34.f * mm, .77f * exterior);
    const float original = curve_residual(path, join, mm);
    for (float weight : {1.f, .60f}) {
        out.assign(path.begin(), path.end());
        bool edited = false;
        for (unsigned j = join + 1; j < path.size(); ++j) {
            const float fade = ease((arc.distance[j] - end + reach) / reach);
            if (fade < .015f)
                continue;
            const auto p = path[j].sample.position;
            const auto radial = unit(p - a.cranial.head_center);
            auto wall = ray_cast(a.mesh, a.exterior_bvh, p + radial * (9.f * mm), radial * -1.f, 17.f * mm);
            if (!wall || dot(radial, wall->normal) < .48f)
                wall = nearest_exterior(a, p, 6.f * mm, {path[j].sample.outward, .36f});
            if (!wall)
                continue;
            const float gap = dot(p - wall->position, wall->normal);
            if (gap < -3.1f * mm)
                continue;
            const auto q = p - wall->normal * (fade * weight * std::clamp(gap + 3.1f * mm, 0.f, 5.f * mm));
            if (open_head_edit_blocked(a, q) || crosses_cavity(a, out[j - 1].sample.position, q) ||
                (j + 1 < path.size() && crosses_cavity(a, q, path[j + 1].sample.position)))
                continue;
            out[j].sample = {q, unit(mix(path[j].sample.outward, wall->normal, fade)), wall->ref};
            out[j].radius = std::lerp(path[j].radius, path.back().radius, .74f * fade);
            edited = true;
        }
        if (edited && curve_residual(out, join, mm, false) <= 1.f &&
            curve_residual(out, join, mm) <= original + .025f)
            return true;
    }
    return false;
}

struct ShaftPeer {
    Vec3f position, tangent;
    CurveId guide;
};
using ShaftField = std::unordered_map<CellKey, std::vector<ShaftPeer>, CellHasher>;

bool neck_zone(const SourceAnalysis &a, Vec3f p) {
    const auto q = p - a.cranial.head_center;
    const auto r = a.cranial.skull_radius;
    return q.z < -.63f * r && q.z > -2.95f * r && q.x > -.52f * r && std::abs(q.y) < 1.24f * r;
}

bool supported_by_peers(const ShaftField &field, Vec3f p, Vec3f axis, CurveId guide, float mm,
                        float reach, unsigned minimum) {
    const auto cell = cell_at(p, 7.f * mm, false);
    unsigned peers = 0;
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const auto near = field.find({cell.x + dx, cell.y + dy, cell.z + dz, false});
                if (near == field.end())
                    continue;
                for (const auto &peer : near->second) {
                    if (peer.guide == guide || dot(peer.tangent, axis) < .74f || length(peer.position - p) > reach)
                        continue;
                    if (++peers >= minimum)
                        return true;
                }
            }
    return false;
}

bool lower_return_zone(const SourceAnalysis &a, Vec3f p) {
    const auto h = a.cranial.head_center;
    const float r = a.cranial.skull_radius;
    // The isolated inside turns are deep within the lower bank of a
    // multi-layer curl. Side tufts and the main release of long tails stay.
    return p.z < h.z - 2.8f * r && p.x < h.x - 1.68f * r && std::abs(p.y - h.y) < 2.45f * r;
}

bool release_sparse_return(const SourceAnalysis &a, const DraftCurve &curve, std::span<const DraftPoint> path,
                           unsigned join, float mm, const ShaftField &field, std::vector<DraftPoint> &out) {
    const auto tip = path.back().sample.position;
    if (path.size() < join + 7 || !lower_return_zone(a, tip))
        return false;
    ArcStations arc;
    arc.set(path);
    const float end = arc.distance.back();
    unsigned bottom = unsigned(path.size() - 1);
    for (unsigned j = bottom; j > join + 2 && end - arc.distance[j] <= 71.f * mm; --j)
        if (path[j].sample.position.z < path[bottom].sample.position.z)
            bottom = j;
    const float foot = arc.distance[bottom];
    if (end - foot < 18.f * mm || tip.z - path[bottom].sample.position.z < 9.f * mm)
        return false;
    const auto heading = [&](float station) {
        return unit(arc.sample_at(path, std::min(end, station + 3.f * mm)).sample.position -
                    arc.sample_at(path, std::max(arc.distance[join], station - 4.f * mm)).sample.position);
    };
    if (dot(heading(foot - 18.f * mm), heading(end)) > .20f)
        return false;
    for (float s = end - 2.f * mm; s > foot + 9.f * mm; s -= 5.f * mm) {
        if (supported_by_peers(field, arc.sample_at(path, s).sample.position, heading(s), curve.guide_curve_index,
                               mm, 3.6f * mm, 9))
            return false;
    }
    const float cap = foot + std::lerp(2.5f, 9.f, curve.flyaway_key) * mm;
    return trim_free_tip(path, arc, join, cap, mm, out);
}

bool release_isolated_neck(const SourceAnalysis &a, const DraftCurve &curve, std::span<const DraftPoint> path,
                           unsigned join, float mm, const ShaftField &neck, std::vector<DraftPoint> &out) {
    const auto q = path.back().sample.position - a.cranial.head_center;
    const auto r = a.cranial.skull_radius;
    if (path.size() < join + 4 || !neck_zone(a, path.back().sample.position) || q.z > -1.48f * r ||
        q.x < .02f * r || std::abs(q.y) > 1.10f * r ||
        unit(path.back().sample.position - path[path.size() - 2].sample.position).z > -.54f)
        return false;
    ArcStations arc;
    arc.set(path);
    const float end = arc.distance.back(), start = arc.distance[join];
    if (end - start < 1.28f * r)
        return false;
    float last_shared = end;
    float last_tested = end;
    const auto floor = std::max(start + 21.f * mm, end - 1.82f * r);
    for (float s = end; s > floor; s -= 5.f * mm) {
        const auto p = arc.sample_at(path, s).sample.position;
        if (!neck_zone(a, p))
            break;
        last_tested = s;
        const auto dir = unit(arc.sample_at(path, std::min(end, s + 3.f * mm)).sample.position -
                              arc.sample_at(path, s - 4.f * mm).sample.position);
        if (supported_by_peers(neck, p, dir, curve.guide_curve_index, mm, 4.6f * mm, 5)) {
            last_shared = s;
            break;
        }
    }
    // The whole search interval can be isolated. In that case release at
    // its upper station only after a full neck-scale unsupported run.
    if (last_shared == end && end - last_tested >= 1.02f * r)
        last_shared = last_tested;
    return end - last_shared >= 29.f * mm && trim_free_tip(path, arc, join, last_shared + 2.5f * mm, mm, out);
}

// A compact lifted wisp can run off the top and re-enter the sheet even
// when it was too small to be detected as a separate raised component.
bool release_compact_crest(const SourceAnalysis &a, const DraftCurve &curve, std::span<const DraftPoint> path,
                            unsigned join, float mm, std::vector<DraftPoint> &out) {
    if (path.size() <= join + 3 || length(curve.plume_width_axis) > .5f)
        return false;
    const auto head = a.cranial.head_center;
    const float r = a.cranial.skull_radius;
    const auto peak = std::max_element(path.begin() + join + 1, path.end(), [](const auto &p, const auto &q) {
        return p.sample.position.z < q.sample.position.z;
    });
    const unsigned apex = unsigned(peak - path.begin());
    const auto p = peak->sample.position - head;
    const auto start = path.front().sample.position - head;
    if (apex + 1 >= path.size() || p.z < 1.34f * r || p.z > 1.54f * r ||
        std::hypot(p.x, p.y) > .67f * r || length(p - start) > .53f * r ||
        p.z - start.z < .092f * r || peak->sample.position.z - path.back().sample.position.z < .075f * r)
        return false;
    ArcStations arc;
    arc.set(path);
    if (arc.distance[apex] - arc.distance[join] > .68f * r)
        return false;
    const float level = peak->sample.position.z - std::lerp(.036f, .074f, curve.flyaway_key) * r;
    for (unsigned j = apex + 1; j < path.size(); ++j) {
        const float z = path[j].sample.position.z;
        if (z >= level)
            continue;
        const float previous = path[j - 1].sample.position.z;
        const float u = (previous - level) / (previous - z);
        const float end = std::lerp(arc.distance[j - 1], arc.distance[j], u);
        return trim_free_tip(path, arc, join, end, mm, out);
    }
    return false;
}

bool round_terminal_crest(const SourceAnalysis &a, const DraftCurve &curve, std::span<const DraftPoint> path,
                           unsigned join, float mm, std::vector<DraftPoint> &out) {
    if (path.size() < join + 6 || !curve.stem_routed)
        return false;
    const auto pos = [&](unsigned j) { return path[j].sample.position; };
    const auto head = a.cranial.head_center;
    const auto r = a.cranial.skull_radius;
    unsigned apex = join;
    for (unsigned j = join + 1; j < path.size(); ++j)
        if (pos(j).z > pos(apex).z)
            apex = j;
    if (apex < join + 3 || apex + 1 >= path.size() || pos(apex).z < head.z + 1.48f * r ||
        pos(apex).z - path.back().sample.position.z < .063f * r)
        return false;
    ArcStations arc;
    arc.set(path);
    const float start = arc.distance[join], peak = arc.distance[apex], end = arc.distance.back();
    if (peak - start < .63f * (end - start) || end - start > 1.62f * r)
        return false;
    const auto before = arc.sample_at(path, peak - 14.f * mm).sample.position;
    const auto after = arc.sample_at(path, std::min(end, peak + 12.f * mm)).sample.position;
    if (turning(pos(apex) - before, after - pos(apex)) < .36f)
        return false;
    const float phase = curve.kind == CurveKind::macro_guide ? .5f : curve.flyaway_key;
    const float cap = std::min(end, peak + std::lerp(11.f, 18.f, phase) * mm);
    const auto tip = arc.sample_at(path, cap);
    const auto after_cap = arc.sample_at(path, std::min(end, cap + 3.f * mm)).sample.position;
    const auto before_cap = arc.sample_at(path, cap - 4.f * mm).sample.position;
    const auto depart = unit(after_cap - before_cap);
    const float error = curve_residual(path, join, mm);
    const SurfaceFilter filter{{}, -1.f, curve.source_component};
    for (unsigned left = apex - 1; left > join; --left) {
        const float window = cap - arc.distance[left];
        if (window < 20.f * mm)
            continue;
        if (window > 56.f * mm)
            break;
        const auto base = pos(left);
        const auto enter = unit(base - pos(left - 1));
        const auto target = tip.sample.position;
        const auto span = target - base;
        const float chord = length(span);
        if (chord < 8.f * mm || chord < .45f * window)
            continue;
        const unsigned steps = std::max(3u, unsigned(std::ceil(window / (7.5f * mm))));
        if (left + steps + 1 > max_curve_controls)
            continue;
        for (float handles : {.34f, .47f, .25f}) {
            const auto first = base + enter * (chord * handles);
            const auto exit = unit(mix(unit(span), depart, .75f));
            const auto last = target - exit * (chord * handles);
            out.assign(path.begin(), path.begin() + left + 1);
            for (unsigned j = 1; j <= steps; ++j) {
                const float u = float(j) / steps, v = 1.f - u;
                auto station = arc.sample_at(path, std::lerp(arc.distance[left], cap, u));
                const auto q = base * (v * v * v) + first * (3.f * v * v * u) +
                    last * (3.f * v * u * u) + target * (u * u * u);
                const auto previous = out.back().sample.position;
                if (length(q - station.sample.position) > 6.f * mm || !nearest_exterior(a, q, 5.2f * mm, filter) ||
                    !source_span_supported(a, previous, q, 5.2f * mm, curve.source_component) || crosses_cavity(a, previous, q))
                    break;
                station.sample.position = q;
                station.radius = std::lerp(station.radius, path.back().radius, ease((u - .26f) / .74f));
                out.push_back(station);
            }
            if (out.size() != left + steps + 1 || curve_residual(out, join, mm, false) > 1.f ||
                curve_residual(out, join, mm) > error + .025f)
                continue;
            out.back().stream_u = 1.f;
            return true;
        }
    }
    return end - cap > 3.f * mm && trim_free_tip(path, arc, join, cap, mm, out);
}

bool fair_raised_crest(const SourceAnalysis &a, const DraftCurve &curve, std::span<const DraftPoint> path,
                       unsigned join, float mm, std::vector<DraftPoint> &out) {
    if (path.size() < join + 4)
        return false;
    ArcStations arc;
    arc.set(path);
    const auto pos = [&](unsigned j) { return path[j].sample.position; };
    const float end = arc.distance.back();
    const auto r = a.cranial.skull_radius;
    const auto crest = a.cranial.head_center.z + 1.15f * r;
    const bool short_crest = end - arc.distance[join] < 1.50f * r;
    const float motion = (short_crest ? 5.3f : 3.2f) * mm;
    const float fit_reach = (short_crest ? 5.6f : 4.2f) * mm;
    const auto initial = curve_residual(path, join, mm);
    out.assign(path.begin(), path.end());
    bool edited = false;
    for (unsigned j = join + 1; j + 1 < path.size(); ++j) {
        if (pos(j).z < crest)
            continue;
        const auto s = arc.distance[j];
        const float h = std::min({(short_crest ? 22.f : 13.f) * mm, s - arc.distance[join], end - s});
        if (h < 4.f * mm)
            continue;
        const auto before = arc.sample_at(path, s - h).sample.position;
        const auto after = arc.sample_at(path, s + h).sample.position;
        const float angle = turning(pos(j) - before, after - pos(j));
        if (angle < .36f)
            continue;
        const auto midpoint = mix(before, after, .5f);
        auto offset = (midpoint - pos(j)) * ((short_crest ? .97f : .65f) * ease((angle - .24f) / .55f));
        const float move = length(offset);
        if (move > motion)
            offset = offset * (motion / move);
        if (move < .10f * mm)
            continue;
        const SurfaceFilter filter{{}, -1.f, curve.source_component};
        for (float weight : {1.f, .56f}) {
            const auto q = pos(j) + offset * weight;
            if (!nearest_exterior(a, q, fit_reach, filter) ||
                !source_span_supported(a, out[j - 1].sample.position, q, fit_reach, curve.source_component) ||
                !source_span_supported(a, q, pos(j + 1), fit_reach, curve.source_component) ||
                crosses_cavity(a, out[j - 1].sample.position, q) || crosses_cavity(a, q, pos(j + 1)))
                continue;
            out[j].sample.position = q;
            edited = true;
            break;
        }
    }
    return edited && curve_residual(out, join, mm, false) <= 1.f &&
        curve_residual(out, join, mm) <= initial + .02f;
}

class CurveRefiner {
    const SourceAnalysis &source;
    const GeodesicField &geodesic;
    const float mm;
    ArcStations arc;
    std::vector<DraftPoint> authored, work;
    std::vector<Vec3f> proposal, comb, comb_target;
    std::vector<float> measure, bending, diagonal, lower, second, return_reach;
    bool preserve_return_support{};

    bool return_supported(Vec3f position, float reach) const {
        return reach == 0.f || !std::isfinite(reach) || nearest_exterior(source, position, reach).has_value();
    }
    std::vector<DraftPoint> controls;
    std::vector<unsigned> sites;
    static constexpr unsigned chord_choices = 12;
    struct Chord {
        Vec3f direction;
        float length_mm{};
        float cost{INFINITY};
        unsigned previous{}, count{}, prefix_count{};
    };
    std::vector<std::array<Chord, chord_choices>> incoming;

    bool barrier_clear(Vec3f a, Vec3f b) const {
        return !crosses_cavity(source, a, b) && !open_head_edit_blocked(source, b);
    }

    bool fit_span(Vec3f a, Vec3f b) const {
        return barrier_clear(a, b) && exterior_edit_supported(source, a, b, mm);
    }

    // Project into a tube about the measured lane. Its tighter normal bound
    // preserves the outer silhouette and the cross-section of raised ribbons.
    Vec3f limit_motion(Vec3f candidate, unsigned j, float reach, float normal_reach) const {
        const auto &seat = authored[j].sample;
        if (distal_lock_zone(source, seat.position)) {
            reach = std::min(reach, 2.8f * mm);
            normal_reach = std::min(normal_reach, 1.05f * mm);
        }
        auto delta = candidate - seat.position;
        const float n = dot(delta, seat.outward);
        delta = delta + seat.outward * (std::clamp(n, -normal_reach, normal_reach) - n);
        const float magnitude = length(delta);
        if (magnitude > reach)
            delta = delta * (reach / magnitude);
        return seat.position + delta;
    }

    void trim_return(const DraftCurve &curve, unsigned pre, bool preserve_hooks) {
        if (curve.stem_routed || curve.braid_bundle >= 0 || curve.updo_region == MTG_UPDO_COIL)
            return;
        // Reversing along the same stroke after a sharp turn is an ambiguous
        // return into another layer. A continuous hook has a finite turn radius
        // and its two arms diverge. Keep the first, sculpted hem when the arms
        // instead retrace each other or the turn leaves the measured sheet.
        auto support_cap = distal_retrace_cap(source, work, pre, mm);
        const auto head = source.cranial.head_center;
        const float radius = source.cranial.skull_radius;
        const auto &box = source.exterior_bvh.nodes.front().bounds;
        const float route_reach = std::min(1.54f * (box.max.z - box.min.z), 1195.f * mm);
        arc.set(work);
        const float full_length = arc.distance.back();
        const float exterior_length = full_length - arc.distance[pre];
        const bool extended = exterior_length > 4.8f * radius;
        const bool exceeds_reach = full_length > route_reach;
        float best = -INFINITY;
        unsigned terminal = unsigned(work.size() - 1);
        float farthest = -INFINITY;
        unsigned high_station = pre;
        float high_walked = arc.distance[pre];
        unsigned outer_hem = pre;
        float outermost = 0.f;
        const auto progress = [&](unsigned i) {
            const auto face = work[i].sample.support.face;
            return face >= 0 ? geodesic.distance[face] : INFINITY;
        };
        const auto preserves_auto_hook = [&](unsigned pivot, unsigned future_i) {
            if (preserve_hooks && support_cap + 1 == work.size() &&
                supported_distal_hook(source, work, arc, pre, pivot, mm))
                return true;
            if (source.scalp.is_explicit || pivot == 0 || future_i >= work.size())
                return false;
            const auto &pivot_sample = work[pivot].sample;
            const auto incoming = unit(pivot_sample.position - work[pivot - 1].sample.position);
            const auto first_return = unit(work[pivot + 1].sample.position - pivot_sample.position);
            const auto future = work[future_i].sample.position;
            const auto return_dir = unit(future - pivot_sample.position);
            const auto component = pivot_sample.support.face >= 0 ?
                source.faces[pivot_sample.support.face].component : invalid_id;
            for (unsigned k = pivot + 1; k <= future_i; ++k) {
                const auto &from = work[k - 1].sample;
                const auto &to = work[k].sample;
                if (crosses_cavity(source, from.position, to.position) ||
                    !source_span_supported(source, from.position, to.position, 4.5f * mm, component))
                    return false;
            }
            return dot(return_dir, first_return) > .45f &&
                length(cross(incoming, future - pivot_sample.position)) > .18f * radius;
        };
        // A paired return through the same tube can have little change in
        // global potential. Match oppositely directed strokes across its
        // interior, then retain the first cap on the incoming axis.
        for (unsigned j = pre + 5; j < work.size() && j <= support_cap + 3; ++j) {
            const auto &q = work[j].sample;
            if (!distal_lock_zone(source, q.position) || q.support.face < 0)
                continue;
            const auto heading = unit(q.position - work[j - 2].sample.position);
            for (unsigned k = j - 4; k > pre + 1 && arc.distance[j] - arc.distance[k] < 78.f * mm; --k) {
                const auto &p = work[k].sample;
                if (p.support.face < 0 || arc.distance[j] - arc.distance[k] < 19.f * mm)
                    continue;
                const auto incoming = unit(work[k + 1].sample.position - work[k - 1].sample.position);
                const auto across = q.position - p.position;
                const float gap = length(across);
                const bool retraces = gap < 6.f * mm && dot(heading, incoming) < -.78f;
                if (gap > 22.f * mm || dot(heading, incoming) > -.68f ||
                    std::abs(dot(across, incoming)) > .62f * gap || (!retraces && dot(p.outward, q.outward) > .28f))
                    continue;
                const auto component = source.faces[p.support.face].component;
                if (source.faces[q.support.face].component != component)
                    continue;
                if (!retraces) {
                    const auto center = mix(p.position, q.position, .5f);
                    const auto wall = nearest_exterior(source, center, 16.f * mm, {{}, -1.f, component});
                    if (!wall || !distal_tube_contains(source, center, *wall, 18.f * mm))
                        continue;
                }
                unsigned cap = k + 1;
                for (unsigned i = k + 2; i < j; ++i)
                    if (dot(work[i].sample.position - work[cap].sample.position, incoming) > 0.f)
                        cap = i;
                if (cap > k + 1 && cap + 1 < j) {
                    support_cap = std::min(support_cap, cap);
                    break;
                }
            }
        }
        for (unsigned j = pre + 2; j + 3 < work.size(); ++j) {
            const auto &a = work[j - 2].sample;
            const auto &b = work[j].sample;
            const auto &c = work[j + 2].sample;
            const float walked = arc.distance[j];
            if (b.position.z > head.z + .32f * radius || walked < .18f * radius)
                continue;
            const auto u = unit(b.position - a.position);
            const auto v = unit(c.position - b.position);
            const float alignment = dot(u, v);
            const float station = progress(j);
            if (exceeds_reach && b.position.z < head.z - 2.2f * radius && walked > 3.f * radius) {
                const auto q = b.position - head;
                const float lateral = std::hypot(q.x, q.y);
                if (lateral > outermost) {
                    outermost = lateral;
                    outer_hem = j;
                } else if (j >= outer_hem + 4 && outermost > lateral + .30f * radius &&
                           work[outer_hem].sample.position.z < b.position.z + .75f * radius &&
                           !preserves_auto_hook(outer_hem, j + 5)) {
                    // The descent has ended and the rail is walking back
                    // across the hem. Keep the outer lock that it followed.
                    terminal = outer_hem;
                    break;
                }
            }
            if (std::isfinite(station)) {
                if (station > farthest + 1.5f * mm) {
                    high_station = j;
                    high_walked = walked;
                    farthest = station;
                } else if (exceeds_reach && j > high_station + 5 && high_station > pre + 8 &&
                           station + .16f * radius < farthest && alignment < .83f &&
                           work[high_station].sample.position.z < head.z - .16f * radius) {
                    if (high_walked > 2.3f * radius && high_walked < route_reach - .17f * radius) {
                        terminal = high_station;
                        break;
                    }
                }
            }
            const bool new_lock = a.support.face >= 0 && c.support.face >= 0 &&
                source.faces[a.support.face].component != source.faces[c.support.face].component;
            const float separation = length(c.position - a.position);
            const bool retrace = alignment < -.44f && separation < (extended ? 7.f : 2.5f) * mm &&
                dot(u, unit(work[j + 3].sample.position - b.position)) < -.62f;
            if (alignment < -.22f && walked > .84f * radius && j + 4 < work.size() &&
                work.size() - j <= 20 && b.position.z < head.z - .22f * radius && std::isfinite(station)) {
                unsigned reverse_contacts = 0;
                const auto stop = std::min(unsigned(work.size()), j + 8);
                for (unsigned k = j + 3; k < stop; ++k) {
                    const auto &next = work[k].sample;
                    const auto reverse = unit(next.position - work[k - 1].sample.position);
                    if (dot(reverse, u) > -.45f || progress(k) + 3.f * mm > station)
                        continue;
                    const unsigned first = std::max(pre + 1, j > 11 ? j - 11 : pre + 1);
                    for (unsigned l = first; l + 2 <= j; ++l) {
                        const auto origin = work[l - 1].sample.position;
                        const auto span = work[l].sample.position - origin;
                        const float t = std::clamp(dot(next.position - origin, span) /
                                                   std::max(1e-12f, dot(span, span)), 0.f, 1.f);
                        if (length(next.position - (origin + span * t)) < 5.1f * mm &&
                            dot(unit(span), reverse) < -.70f && dot(work[l].sample.outward, next.outward) > .48f) {
                            ++reverse_contacts;
                            break;
                        }
                    }
                }
                if (reverse_contacts >= 3) {
                    terminal = j;
                    break;
                }
            }
            // The long axial descent into a hem can be followed by a sweep
            // onto another sheet without revisiting the same 7 mm tube. A
            // broad change in heading after that descent is also a return
            // when the downstream direction heads back over the lower lock.
            const bool terminal_return = exceeds_reach && b.position.z < head.z - 2.2f * radius &&
                walked > 3.0f * radius && j + 8 < work.size() &&
                dot(unit(b.position - work[j - 4].sample.position),
                    unit(work[j + 8].sample.position - b.position)) < -.20f;
            if (((retrace && (extended || (new_lock && dot(a.outward, c.outward) < .20f))) || terminal_return) &&
                !preserves_auto_hook(j, j + 5)) {
                if (!exceeds_reach || walked < route_reach - .10f * radius) {
                    terminal = j;
                    break;
                }
            }
            // Excessive routes can continue around a neighboring wall after
            // the first measured terminal bend. Prefer a distal low point
            // where the incoming lock turns upward and loses progress.
            if (exceeds_reach && walked < route_reach - .35f * radius && walked > 2.0f * radius &&
                b.position.z < head.z - .22f * radius &&
                ((u.z < -.08f && v.z > .08f && alignment < .78f) ||
                 (alignment < .12f && separation < 12.f * mm))) {
                // An Auto path can contain a real C-shaped distal return. Keep it
                // only when the rising arm separates from the incoming axis and
                // every intervening chord remains source-supported and cavity-clear.
                // Folded-back sheet retraces stay on the incoming axis and still
                // take the terminal heuristic below.
                const float score = walked + (.8f - alignment) * radius - (b.position.z - head.z) * .20f;
                if (score > best && !preserves_auto_hook(j, j + 5)) {
                    terminal = j;
                    best = score;
                }
            }
        }
        // The first supported cap and the route reach are independent
        // bounds. A later contact cannot revive a previously rejected arm.
        terminal = std::min(terminal, support_cap);
        if (terminal + 1 < work.size()) {
            const auto current = work[terminal].radius;
            const auto taper = work.back().radius;
            const auto begin = terminal > 7 ? std::max(unsigned(pre), terminal - 7) : pre;
            for (unsigned j = begin; j <= terminal; ++j) {
                work[j].radius *= std::lerp(1.f, taper / std::max(current, 1e-9f),
                                            ease(float(j - begin) / (terminal - begin)));
            }
            work[terminal].stream_u = 1.f;
            work.resize(terminal + 1);
        }
    }

    void remove_repeated_stroke(unsigned pre, bool ribbon) {
        if (ribbon)
            return;
        for (unsigned j = pre + 2; j + 5 < work.size(); ++j) {
            const auto before = work[j - 1].sample.position;
            const auto p = work[j].sample.position;
            const auto tangent = unit(p - before);
            const auto through = unit(work[j + 2].sample.position - p);
            if (dot(tangent, through) > .65f)
                continue;
            unsigned target = 0;
            for (unsigned k = j + 4; k < std::min(j + 28, unsigned(work.size()) - 1); ++k) {
                const auto q = work[k].sample.position;
                const auto v = q - p;
                const auto distance = length(v);
                if (distance > 9.5f * mm || distance < 1.8f * mm || dot(tangent, v) < .75f * distance)
                    continue;
                const auto end = unit(work[k + 1].sample.position - q);
                if (dot(tangent, end) < .72f || dot(end, v) < .74f * distance ||
                    dot(work[j].sample.outward, work[k].sample.outward) < .54f ||
                    !source_span_supported(source, p, q, 4.f * mm) || !barrier_clear(p, q))
                    continue;
                target = k;
                break;
            }
            if (target)
                work.erase(work.begin() + j + 1, work.begin() + target);
        }
    }

    void fit_bends(unsigned pre, bool ribbon) {
        const auto n = unsigned(work.size());
        if (n < 5)
            return;
        const auto position = [&](unsigned j) { return work[j].sample.position; };
        const auto bend_at = [&](unsigned j) {
            const auto u = position(j) - position(j - 1), v = position(j + 1) - position(j);
            return turning(u, v) * (2.f * mm / std::max(length(u) + length(v), .30f * mm));
        };
        for (unsigned j = 1; j + 1 < n; ++j) {
            const float limit = j > pre + .78f * (n - 1 - pre) ? .124f : .083f;
            if (bend_at(j) < limit || ribbon)
                continue;
            for (unsigned radius : {3u, 4u, 5u, 7u}) {
                const unsigned lo = j > radius ? j - radius : 0;
                const unsigned hi = std::min(n - 1, j + radius);
                if (hi - lo < 4)
                    continue;
                const auto a = position(lo), b = position(hi);
                const auto delta = b - a;
                const auto d = length(delta);
                if (d < (hi - lo) * (2.05f * mm))
                    continue;
                const auto entry = lo ? unit(position(lo + 1) - position(lo - 1)) : unit(position(1) - a);
                const auto exit = hi + 1 < n ? unit(position(hi + 1) - position(hi - 1)) : unit(b - position(hi - 1));
                if (dot(delta, entry) < -.15f * d || dot(delta, exit) < -.15f * d)
                    continue;
                const float t = .94f + .060f * float(radius - 3);
                const auto h0 = unit(mix(entry, unit(delta), .12f)) * (t * d);
                const auto h1 = unit(mix(exit, unit(delta), .12f)) * (t * d);
                const auto step = float(hi - lo);
                const auto adjust = [&](unsigned i) {
                    const float t = float(i - lo) / step, u = 1.f - t;
                    return mix(a, b, t * t * (3.f - 2.f * t)) + (h0 * u - h1 * t) * (t * u);
                };
                bool clear = true;
                auto previous = a;
                float peak = 0.f, original = 0.f;
                Vec3f old_chord{};
                for (unsigned i = lo + 1; i <= hi; ++i) {
                    const auto q = i == hi ? b : adjust(i);
                    const auto chord = q - previous;
                    if (i < hi) {
                        const auto &anchor = authored[i].sample;
                        auto offset = q - anchor.position;
                        // Compare to the nearby supporting stroke, allowing
                        // the station to slide longitudinally in its tube.
                        if (length(offset) > 4.2f * mm) {
                            for (auto k = i > lo + 2 ? i - 2 : lo; k < std::min(hi, i + 3); ++k) {
                                const auto p = authored[k].sample.position;
                                const auto v = authored[k + 1].sample.position - p;
                                const auto fraction = std::clamp(dot(q - p, v) / std::max(dot(v, v), 1e-12f), 0.f, 1.f);
                                const auto candidate = q - (p + v * fraction);
                                if (dot(candidate, candidate) < dot(offset, offset))
                                    offset = candidate;
                            }
                        }
                        if (length(q - anchor.position) > 21.f * mm || length(offset) > 9.4f * mm ||
                            std::abs(dot(offset, anchor.outward)) > 7.5f * mm || crosses_part(source, anchor.position, q)) {
                            clear = false;
                            break;
                        }
                        const auto face = anchor.support.face;
                        if (i > pre && face >= 0 && length(offset) > 4.f * mm &&
                            !nearest_exterior(source, q, 8.6f * mm, {anchor.outward, .15f, source.faces[face].component})) {
                            clear = false;
                            break;
                        }
                    }
                    if (!barrier_clear(previous, q) ||
                        (i > pre && !exterior_edit_supported(source, previous, q, mm))) {
                        clear = false;
                        break;
                    }
                    if (i > lo + 1) {
                        peak = std::max(peak, turning(old_chord, chord) * (2.f * mm / std::max(length(old_chord) + length(chord), .30f * mm)));
                        original = std::max(original, bend_at(i - 1));
                    }
                    old_chord = chord;
                    previous = q;
                }
                if (!clear || peak > std::max(limit * 1.04f, .78f * original))
                    continue;
                for (unsigned i = lo + 1; i < hi; ++i)
                    work[i].sample.position = adjust(i);
                break;
            }
        }
    }



    // Solve the banded elastic-bending energy for severe intervals. Weight
    // second differences where the rod has a discontinuity and use the
    // measured lane as the positional constraint. The tridiagonal product
    // leaves a pentadiagonal system shared by all three coordinates.
    void relax_elastic(unsigned pre, bool ribbon) {
        const auto n = unsigned(work.size());
        if (n < 5 || ribbon)
            return;
        bending.assign(n, 0.f);
        bool any = false;
        for (unsigned j = 1; j + 1 < n; ++j) {
            const auto p = work[j].sample.position;
            const auto u = p - work[j - 1].sample.position;
            const auto v = work[j + 1].sample.position - p;
            const auto turn = turning(u, v);
            const auto density = 2.f * mm * turn / std::max(length(u) + length(v), .4f * mm);
            const auto required = j > pre + .78f * (n - pre) ? .109f : .071f;
            const float strength = 76.f * ease((density - required) / .16f);
            if (strength < .3f)
                continue;
            any = true;
            for (unsigned k = j > 3 ? j - 3 : 1u; k <= std::min(j + 3, n - 2); ++k)
                bending[k] = std::max(bending[k], strength / (1 + float(std::abs(int(j) - int(k)))));
        }
        if (!any)
            return;
        diagonal.assign(n, 1.f);
        lower.assign(n, 0.f);
        second.assign(n, 0.f);
        for (unsigned j = 1; j + 1 < n; ++j) {
            const float w = bending[j];
            diagonal[j - 1] += w;
            diagonal[j] += 4.f * w;
            diagonal[j + 1] += w;
            lower[j] -= 2.f * w;
            lower[j + 1] -= 2.f * w;
            second[j + 1] += w;
        }
        proposal.resize(n);
        for (unsigned j = 0; j < n; ++j)
            proposal[j] = work[j].sample.position;
        // Eliminate fixed root and tip before factorizing. Control the arc
        // departure by its station ID, which is retained throughout fitting.
        proposal[1] = proposal[1] - proposal.front() * lower[1];
        proposal[2] = proposal[2] - proposal.front() * second[2];
        proposal[n - 2] = proposal[n - 2] - proposal.back() * lower[n - 1];
        proposal[n - 3] = proposal[n - 3] - proposal.back() * second[n - 1];
        lower[1] = second[2] = 0.f;
        for (unsigned j = 1; j + 1 < n; ++j) {
            if (j > 2)
                second[j] /= diagonal[j - 2];
            else
                second[j] = 0.f;
            if (j > 1)
                lower[j] = (lower[j] - second[j] * lower[j - 1]) / diagonal[j - 1];
            diagonal[j] = std::sqrt(std::max(1e-7f, diagonal[j] - lower[j] * lower[j] - second[j] * second[j]));
            if (j > 2)
                proposal[j] = proposal[j] - proposal[j - 2] * second[j];
            if (j > 1)
                proposal[j] = proposal[j] - proposal[j - 1] * lower[j];
            proposal[j] = proposal[j] * (1.f / diagonal[j]);
        }
        for (unsigned j = n - 1; --j > 0;) {
            if (j + 2 < n - 1)
                proposal[j] = proposal[j] - proposal[j + 2] * second[j + 2];
            if (j + 1 < n - 1)
                proposal[j] = proposal[j] - proposal[j + 1] * lower[j + 1];
            proposal[j] = proposal[j] * (1.f / diagonal[j]);
        }
        for (unsigned parity = 0; parity < 2; ++parity)
            for (unsigned j = 1 + parity; j + 1 < n; j += 2) {
                const auto &anchor = authored[j].sample;
                const auto q = limit_motion(proposal[j], j, 14.f * mm, 8.0f * mm);
                auto &position = work[j].sample.position;
                if (length(q - position) < .035f * mm || crosses_part(source, position, q) ||
                    !barrier_clear(work[j - 1].sample.position, q) || !barrier_clear(q, work[j + 1].sample.position))
                    continue;
                if (j > pre && (!exterior_edit_supported(source, work[j - 1].sample.position, q, mm) ||
                                !exterior_edit_supported(source, q, work[j + 1].sample.position, mm)))
                    continue;
                if (j > pre && anchor.support.face >= 0 && length(q - anchor.position) > 5.f * mm &&
                    !nearest_exterior(source, q, 8.8f * mm,
                                      {anchor.outward, .10f, source.faces[anchor.support.face].component}))
                    continue;
                if (return_supported(q, return_reach[j]))
                    position = q;
            }
    }

    // Search the arc-station lattice in order. A state owns the two ends of
    // one chord, so adjacent tangents, physical curvature and prefix length
    // can be evaluated before committing the next control.
    unsigned choose_stations(unsigned gather, float spacing, bool ribbon, bool tight_budget = false) {
        const auto last = unsigned(work.size() - 1);
        incoming.clear();
        incoming.resize(work.size());
        const auto pos = [&](unsigned j) { return work[j].sample.position; };
        for (unsigned j = 1; j <= last; ++j) {
            const unsigned lower = j > gather ? gather : 0u;
            for (unsigned span = 1; span <= chord_choices && j >= lower + span; ++span) {
                const unsigned i = j - span;
                const bool exterior = i >= gather;
                if (exterior && arc.distance[j] - arc.distance[i] > 39.f * mm)
                    break;
                const Vec3f v = pos(j) - pos(i);
                const float chord = length(v) / mm;
                const float min_chord = exterior ? 2.015f : .045f;
                if (chord < min_chord || chord > (exterior ? 26.0f : 37.f))
                    continue;
                auto &edge = incoming[j][span - 1];
                edge.direction = v * (1.f / (chord * mm));
                edge.length_mm = chord;
                float deviation = 0.f;
                for (unsigned k = i + 1; k < j; ++k) {
                    const auto q = pos(k) - pos(i);
                    const auto projection = std::clamp(dot(q, edge.direction), 0.f, chord * mm);
                    deviation = std::max(deviation, length(q - edge.direction * projection) / mm);
                }
                const auto from_head = pos(i) - source.cranial.head_center;
                const bool crown = from_head.z > .43f * source.cranial.skull_radius &&
                    std::hypot(from_head.x, from_head.y) < 1.35f * source.cranial.skull_radius;
                const bool curl = exterior && !ribbon && distal_lock_zone(source, pos(i));
                const float tube = ribbon ? 1.05f : curl && !tight_budget ? 1.10f :
                                   tight_budget ? 4.8f : crown ? 1.40f : 3.15f;
                if (deviation > tube || !barrier_clear(pos(i), pos(j)))
                    continue;
                // Prefer longer spans where the supported curve is straight.
                const float pitch_cost = std::max(0.f, (chord * mm - spacing) / spacing);
                const bool misses_wall = curl && chord > 6.f &&
                    !exterior_point_supported(source, mix(pos(i), pos(j), .5f), mm, true);
                const float weight = (tight_budget ? 22.f : 1.f) + .12f * deviation * deviation +
                    .55f * pitch_cost * pitch_cost + (misses_wall ? 42.f : 0.f);
                if (!i) {
                    edge.cost = weight;
                    edge.count = edge.prefix_count = 1;
                    continue;
                }
                for (unsigned prev = 0; prev < chord_choices && prev < i; ++prev) {
                    const auto &from = incoming[i][prev];
                    if (!std::isfinite(from.cost) || from.count + 1 >= max_curve_controls ||
                        (!exterior && from.prefix_count >= max_gather_controls))
                        continue;
                    // The root stub must contain an interior control.
                    if (i == gather && from.prefix_count < 2)
                        continue;
                    const float density = i > gather + .78f * (last - gather) ? .119f : .074f;
                    const float cap = std::min(.648f, density * .5f * (edge.length_mm + from.length_mm));
                    const float cosine = dot(edge.direction, from.direction);
                    const float residual = std::max(0.f, std::cos(cap) - cosine);
                    const float guard = tight_budget ? .18f : 1.f;
                    const float cost = from.cost + weight + guard * (78.f * residual + 280.f * residual * residual);
                    if (cost < edge.cost) {
                        edge.cost = cost;
                        edge.previous = prev;
                        edge.count = from.count + 1;
                        edge.prefix_count = from.prefix_count + !exterior;
                    }
                }
            }
        }
        const auto &end = incoming.back();
        const auto best = std::min_element(end.begin(), end.end(), [](const Chord &a, const Chord &b) {
            return a.cost < b.cost;
        });
        if (!std::isfinite(best->cost))
            return 0;
        sites.clear();
        unsigned edge = unsigned(best - end.begin());
        for (unsigned j = last; j > 0;) {
            sites.push_back(j);
            const auto previous = incoming[j][edge].previous;
            j -= edge + 1;
            edge = previous;
        }
        sites.push_back(0);
        std::reverse(sites.begin(), sites.end());
        return best->prefix_count;
    }

    void relax_controls(unsigned join, bool ribbon) {
        const auto last = unsigned(sites.size() - 1);
        const auto position = [&](unsigned j) { return work[sites[j]].sample.position; };
        const auto witness = [&](unsigned j, Vec3f q) {
            const auto &anchor = authored[sites[j]].sample;
            const auto delta = q - anchor.position;
            if (crosses_part(source, anchor.position, q))
                return false;
            if (j <= join || anchor.support.face < 0 || length(delta) <= 4.f * mm)
                return true;
            return nearest_exterior(source, q, 9.f * mm,
                {anchor.outward, .10f, source.faces[anchor.support.face].component}).has_value();
        };
        const auto safe_segment = [&](Vec3f p, Vec3f q, unsigned j) {
            if (!barrier_clear(p, q))
                return false;
            const auto span = length(q - p);
            return j < join ? span > .035f * mm : span >= 2.005f * mm && span <= 26.f * mm;
        };
        // Project excessive angular strain onto all three participating
        // controls. Sharing the displacement avoids pinching the elbow into
        // one small chord and preserves more of the radius at tight curl tips.
        for (unsigned pass = 0; pass < 6; ++pass) {
            bool edited = false;
            for (unsigned k = 1; k < last; ++k) {
                const unsigned j = (pass & 1) ? last - k : k;
                const auto p = position(j - 1), q = position(j), r = position(j + 1);
                const auto u = q - p, v = r - q;
                const float h = length(u), l = length(v);
                if (std::min(h, l) < .02f * mm)
                    continue;
                const auto t = u * (1.f / h), w = v * (1.f / l);
                const bool distal = j > join + .78f * (last - join);
                const auto density = distal ? .108f : .078f;
                const auto angular_cap = distal ? .661f : .652f;
                const auto turn_window = distal ? 1.53f : 1.12f;
                const float length_coefficient = density * .5f / mm;
                const float density_cap = length_coefficient * (h + l);
                float allowed = std::min(angular_cap, density_cap);
                if (j >= join && h + l < 15.f * mm) {
                    float around = 0.f;
                    if (j > 1) {
                        const auto prior = p - position(j - 2);
                        if (h + l + length(prior) < 15.f * mm)
                            around += turning(prior, u);
                    }
                    if (j + 1 < last) {
                        const auto ahead = position(j + 2) - r;
                        if (h + l + length(ahead) < 15.f * mm)
                            around += turning(v, ahead);
                    }
                    allowed = std::min(allowed, std::max(.28f, turn_window - around));
                }
                const auto angle = turning(t, w);
                if (angle < allowed + .012f)
                    continue;
                const auto cosine = std::clamp(dot(t, w), -.9995f, .9995f);
                const auto sine = std::max(std::sin(angle), .035f);
                const auto kappa_gradient = allowed == density_cap ? length_coefficient : 0.f;
                const auto du = (t * cosine - w) * (1.f / (sine * h)) - t * kappa_gradient;
                const auto dv = (w * cosine - t) * (1.f / (sine * l)) - w * kappa_gradient;
                const std::array<Vec3f, 3> gradient{du * -1.f, du - dv, dv};
                const std::array<float, 3> weight{j > 1 ? .60f : 0.f, 1.f, j + 1 < last ? .60f : 0.f};
                const float norm2 = weight[0] * dot(gradient[0], gradient[0]) + weight[1] * dot(gradient[1], gradient[1]) +
                                     weight[2] * dot(gradient[2], gradient[2]);
                if (!(norm2 > 1e-10f))
                    continue;
                const auto shift = [&](Vec3f a, unsigned i, unsigned k, float factor) {
                    if (!weight[k])
                        return a;
                    const float correction = (allowed - angle) / norm2;
                    const auto delta = gradient[k] * (correction * factor * weight[k]);
                    const auto p = a + delta;
                    const float reach = ribbon ? 2.8f : 15.f;
                    const float normal = ribbon ? 2.2f : 8.4f;
                    return limit_motion(p, sites[i], reach * mm, normal * mm);
                };
                for (float factor : {1.0f, .52f, .25f}) {
                    const auto a = shift(p, j - 1, 0, factor);
                    const auto b = shift(q, j, 1, factor);
                    const auto c = shift(r, j + 1, 2, factor);
                    const auto before = j > 1 ? position(j - 2) : p;
                    const auto after = j + 1 < last ? position(j + 2) : r;
                    const auto strain = [&](Vec3f x, Vec3f y, Vec3f z) {
                        const auto left = y - x, right = z - y;
                        const auto limit = std::max(.09f, std::min(.69f, length_coefficient * (length(left) + length(right))));
                        const auto excess = std::max(0.f, turning(left, right) - limit);
                        return excess * excess;
                    };
                    const auto total_strain = [&](Vec3f x, Vec3f y, Vec3f z) {
                        return strain(x, y, z) + (j > 1 ? strain(before, x, y) : 0.f) +
                            (j + 1 < last ? strain(y, z, after) : 0.f);
                    };
                    if (turning(b - a, c - b) >= angle - .008f ||
                        total_strain(a, b, c) > total_strain(p, q, r) + .002f ||
                        !safe_segment(a, b, j - 1) || !safe_segment(b, c, j) ||
                        (j > 1 && !safe_segment(position(j - 2), a, j - 2)) ||
                        (j + 1 < last && !safe_segment(c, position(j + 2), j + 1)) ||
                        !witness(j - 1, a) || !witness(j, b) || !witness(j + 1, c))
                        continue;
                    work[sites[j - 1]].sample.position = a;
                    work[sites[j]].sample.position = b;
                    work[sites[j + 1]].sample.position = c;
                    edited = true;
                    break;
                }
            }
            if (!edited)
                break;
        }
    }


    void redistribute_residual_chords(unsigned &join, bool ribbon) {
        const auto p = [&](unsigned j) { return controls[j].sample.position; };
        // Move stations along the authored polyline around surplus or short
        // spans. This preserves the control budget even on the longest locks.
        for (unsigned end = join + 1; end < controls.size(); ++end) {
            const float span = length(p(end) - p(end - 1));
            if (span >= 2.005f * mm && span <= 26.f * mm)
                continue;
            for (unsigned reach : {2u, 3u, 4u, 6u, 8u}) {
                const unsigned lo = std::max(join, end > reach ? end - reach : 0u);
                const unsigned hi = std::min(end + reach - 1, unsigned(controls.size() - 1));
                if (hi - lo < 2)
                    continue;
                const auto count = hi - lo;
                const auto section = std::span<const DraftPoint>(controls).subspan(lo, count + 1);
                arc.set(section);
                const auto pitch = arc.distance.back() / float(count);
                if (pitch < 2.08f * mm || pitch > 25.997f * mm)
                    continue;
                std::size_t cursor = 0;
                std::array<DraftPoint, 16> replacement;
                auto previous = p(lo);
                bool valid = true;
                for (unsigned j = 1; j <= count; ++j) {
                    const unsigned first_edge = unsigned(cursor);
                    const auto sample = arc.sample_at(section, j * pitch, cursor);
                    const auto q = sample.sample.position;
                    const auto chord = q - previous;
                    const auto distance = length(chord);
                    if (distance < 2.006f * mm || distance > 26.f * mm || crosses_part(source, previous, q) ||
                        !barrier_clear(previous, q)) {
                        valid = false;
                        break;
                    }
                    for (unsigned k = first_edge + 1; k <= cursor; ++k) {
                        if (arc.distance[k] <= (j - 1) * pitch)
                            continue;
                        const auto delta = section[k].sample.position - previous;
                        const float u = std::clamp(dot(delta, chord) / (distance * distance), 0.f, 1.f);
                        if (length(delta - chord * u) > (ribbon ? 1.f : 2.5f) * mm) {
                            valid = false;
                            break;
                        }
                    }
                    if (!valid)
                        break;
                    if (j < count)
                        replacement[j - 1] = sample;
                    previous = q;
                }
                if (valid) {
                    std::copy_n(replacement.begin(), count - 1, controls.begin() + lo + 1);
                    break;
                }
            }
        }
        // Handle terminal remainders with their adjacent exterior station.
        // A single exposed tip can be shorter than the physical pitch; move
        // the existing handoff along that same rooted approach, if clear.
        for (unsigned j = join + 1; j < controls.size();) {
            if (length(p(j) - p(j - 1)) >= 2.003f * mm) {
                ++j;
                continue;
            }
            if (j + 1 < controls.size() && barrier_clear(p(j-1), p(j+1)) &&
                length(p(j+1) - p(j-1)) <= 26.f * mm) {
                controls.erase(controls.begin() + j);
            } else if (j > join + 1 && j + 1 == controls.size() && barrier_clear(p(j-2), p(j)) &&
                       length(p(j) - p(j-2)) <= 26.f * mm) {
                controls.erase(controls.begin() + j - 1);
                --j;
            } else if (j == join + 1 && j + 1 == controls.size() && join >= 2) {
                const auto tip = p(j);
                // Move the station up the actual approach to split the last
                // exposed arc. Retain the pin, tip, and master bind station.
                for (unsigned before = join; before-- > 0;) {
                    const auto base = p(before);
                    const float span = length(tip - base);
                    if (span <= 2.3f * mm || span > 29.f * mm || !barrier_clear(base, tip))
                        continue;
                    const auto q = mix(tip, base, (2.12f * mm) / span);
                    if (length(q - p(join)) > 3.2f * mm || crosses_part(source, p(join), q))
                        continue;
                    if (before == 0 && join > 1) {
                        if (!barrier_clear(p(1), q) || length(p(1) - q) < .04f * mm)
                            continue;
                    } else if (before + 1 < join) {
                        controls.erase(controls.begin() + before + 1, controls.begin() + join);
                        join = before + 1;
                    }
                    controls[join].sample.position = q;
                    break;
                }
                if (length(controls.back().sample.position - p(join)) < 2.003f * mm) {
                    const auto previous = p(join - 1);
                    const auto current = p(join);
                    const auto back = unit(previous - current);
                    const auto offset = current - tip;
                    const float radius = 2.05f * mm;
                    const float projection = dot(offset, back);
                    const float step = std::sqrt(std::max(0.f, projection * projection + radius * radius - dot(offset, offset))) - projection;
                    const auto q = current + back * step;
                    if (step > 0.f && step + .1f * mm < length(previous - current) &&
                        !crosses_part(source, current, q) && barrier_clear(previous, q) && barrier_clear(q, tip)) {
                        controls[join].sample.position = q;
                    } else if (!ribbon) {
                        const auto advance = unit(tip - current);
                        const auto normal = controls.back().sample.outward;
                        auto &terminal = controls.back().sample;
                        const auto component = terminal.support.face >= 0 ? source.faces[terminal.support.face].component : invalid_id;
                        for (float lift : {0.f, .23f, .46f, .70f}) {
                            for (const auto heading : {advance, unit(mix(advance, unit(current - previous), .47f))}) {
                                const auto q = current + unit(heading + normal * lift) * radius;
                                if (length(q - tip) > 1.9f * mm || crosses_part(source, current, q) ||
                                    !barrier_clear(current, q) ||
                                    !nearest_exterior(source, q, 3.5f * mm, {normal, .15f, component}))
                                    continue;
                                terminal.position = q;
                                break;
                            }
                            if (length(terminal.position - current) >= 2.003f * mm)
                                break;
                        }
                    }
                }
                j = join + 2;
            } else {
                ++j;
            }
        }
        // A near-terminal bend can block both reallocation and merging. Move
        // the interior station along an adjoining span before re-fairing it.
        for (unsigned j = join + 1; j < controls.size(); ++j) {
            if (length(p(j) - p(j - 1)) >= 2.005f * mm)
                continue;
            for (unsigned k : {j - 1, j}) {
                if (k == 0 || k + 1 == controls.size())
                    continue;
                const auto fixed = p(k == j ? k - 1 : k + 1), origin = p(k);
                const auto steer = unit(origin - fixed);
                const auto other = unit(p(k == j ? k + 1 : k - 1) - origin);
                const auto up = controls[k].sample.outward;
                bool moved = false;
                for (auto dir : {steer, unit(steer + other), other, unit(steer + up * .7f), unit(steer - up * .7f)}) {
                    const auto offset = origin - fixed;
                    const float proj = dot(offset, dir);
                    const float step = std::sqrt(std::max(0.f, proj * proj + (2.035f * mm) * (2.035f * mm) -
                                                          dot(offset, offset))) - proj;
                    const auto q = origin + dir * step;
                    if (step <= 0.f || step > 2.f * mm || crosses_part(source, origin, q) ||
                        !barrier_clear(p(k - 1), q) || !barrier_clear(q, p(k + 1)))
                        continue;
                    const float l = length(q - p(k - 1)), r = length(p(k + 1) - q);
                    if (l < (k > join ? 2.005f : .18f) * mm || r < (k >= join ? 2.005f : .18f) * mm ||
                        (k > join && l > 25.995f * mm) || (k >= join && r > 25.995f * mm))
                        continue;
                    controls[k].sample.position = q;
                    moved = true;
                    break;
                }
                if (moved)
                    break;
            }
        }
        for (unsigned j = join + 1; j < controls.size(); ++j) {
            const auto a = p(j - 1), b = p(j);
            const float chord = length(b - a);
            if (chord <= 26.f * mm)
                continue;
            if (controls.size() >= max_curve_controls) {
                // Give the station to a long chord from a nearby almost
                // straight run. Never remove a control holding a bend.
                unsigned spare = 0;
                float error = (ribbon ? .65f : 2.35f) * mm;
                for (unsigned k = join + 1; k + 1 < controls.size(); ++k) {
                    if (k + 1 >= j && k <= j + 1)
                        continue;
                    const auto u = p(k) - p(k-1), v = p(k+1) - p(k);
                    const auto d = u + v;
                    const auto ell = length(d);
                    if (ell < 2.01f * mm || ell > 26.f * mm || turning(u, v) > (ribbon ? .26f : .43f))
                        continue;
                    const auto offset = length(u - d * (dot(u, d) / (ell * ell)));
                    const auto before = k > join + 1 ? p(k - 1) - p(k - 2) : u;
                    const auto after = k + 2 < controls.size() ? p(k + 2) - p(k + 1) : v;
                    const float old_turn = std::max(turning(before, u), turning(v, after));
                    const float new_turn = std::max(turning(before, d), turning(d, after));
                    if (offset < error && new_turn <= std::max(.51f, old_turn) &&
                        barrier_clear(p(k - 1), p(k + 1))) {
                        spare = k;
                        error = offset;
                    }
                }
                if (!spare)
                    continue;
                controls.erase(controls.begin() + spare);
                j -= spare < j;
            }
            if (!barrier_clear(a, b))
                continue;
            const auto &from = controls[j - 1], &to = controls[j];
            const auto middle = DraftPoint{interpolate(from.sample, to.sample, .5f),
                std::lerp(from.radius, to.radius, .5f), std::lerp(from.volume_depth, to.volume_depth, .5f),
                std::lerp(from.stream_u, to.stream_u, .5f)};
            controls.insert(controls.begin() + j, middle);
            --j;
        }
    }

    void fair_residual_bends(unsigned &gather, bool recover = false, bool ribbon = false) {
        const auto position = [&](unsigned j) { return controls[j].sample.position; };
        const auto strain = [&](Vec3f p, Vec3f q, Vec3f r, bool tip) {
            const auto incoming = q - p, outgoing = r - q;
            const float radians = turning(incoming, outgoing);
            const float span = length(incoming) + length(outgoing);
            return radians / std::clamp(.5f * (tip ? .126f : .083f) * span / mm, .12f, .70f);
        };
        const bool part_launch = recover && on_part(source, position(0)) &&
            std::abs(source.parting.distance(position(0))) < 23.f * source.frame.scene_mm(1.f);
        for (unsigned k = recover && !ribbon ? 1u : gather + 1; k + 1 < controls.size(); ++k) {
            const bool tip = k >= .78f * (controls.size() - 1);
            float current_strain = strain(position(k - 1), position(k), position(k + 1), tip);
            if (recover && k + 2 < controls.size() && k + 1 >= gather) {
                const auto u = position(k) - position(k - 1);
                const auto v = position(k + 1) - position(k);
                const auto w = position(k + 2) - position(k + 1);
                const float span = length(u) + length(v);
                const float turns = turning(u, v) + turning(v, w);
                const float limit = tip ? 1.605f : 1.183f;
                if (span <= 12.f * mm)
                    current_strain = std::max(current_strain, turns / limit);
                if (k + 3 < controls.size() && span + length(w) <= 15.f * mm)
                    current_strain = std::max(current_strain, (turns + turning(w, position(k + 3) - position(k + 2))) / limit);
            }
            if (current_strain < (recover ? 1.012f : 1.08f))
                continue;
            bool fitted = false;
            for (unsigned reach : {2u, 3u, 4u, 6u, 8u}) {
                if (reach > 6u && !recover)
                    break;
                const unsigned lo = std::max(recover && !ribbon ? 0u : gather, k > reach ? k - reach : 0u);
                const unsigned hi = std::min(k + reach, unsigned(controls.size() - 1));
                if (hi - lo < 2)
                    continue;
                const auto start = position(lo), end = position(hi);
                const float span = length(end - start);
                if (span < 4.2f * mm || span > 125.f * mm)
                    continue;
                const auto axis = (end - start) * (1.f / span);
                const bool meets_gather = lo < gather && hi > gather;
                const bool keep_gather = lo < gather && hi <= gather;
                const auto entering = lo ? unit(start - position(lo - 1)) :
                    unit(mix(unit(position(1) - start), axis, recover ? .72f : 0.f));
                const auto leaving = hi + 1 < controls.size() ? unit(position(hi + 1) - end) :
                    unit(mix(unit(end - position(hi - 1)), axis, recover ? .72f : 0.f));
                float old_peak = 0.f;
                for (unsigned j = lo; j <= std::min(hi, unsigned(controls.size() - 2)); ++j)
                    if (j)
                        old_peak = std::max(old_peak, strain(position(j - 1), position(j), position(j + 1), tip));
                const float target = std::max(.995f, .81f * old_peak);
                const unsigned old_segments = hi - lo;
                const auto outward = unit(controls[lo].sample.outward + controls[k].sample.outward +
                                          controls[hi].sample.outward);
                struct Fit { float enter, leave, loft, follow; };
                std::array<Fit, 13> fits{{{1.06f, 1.06f, 0.f, .87f}, {.69f, .69f, 0.f, .87f},
                    {1.38f, 1.38f, 0.f, .87f}, {.91f, .91f, 2.2f, .87f}, {1.18f, 1.18f, 4.2f, .87f},
                    {.91f, .91f, -1.7f, .87f}, {.86f, .86f, 0.f, .50f}, {1.30f, 1.30f, 0.f, .67f},
                    {1.05f, .65f, 0.f, .75f}, {.65f, 1.05f, 0.f, .75f}, {.92f, .92f, 0.f, .34f},
                    {1.f, 1.f, 0.f, .07f}, {.85f, .85f, 0.f, .78f}}};
                if (recover) {
                    // Fit the two independently scaled tangent handles to
                    // the measured stations. A single length for both ends
                    // overconstrains the join of a shallow arch and steep curl.
                    std::array<float, max_curve_controls> abscissa{};
                    for (unsigned j = lo + 1; j <= hi; ++j)
                        abscissa[j - lo] = abscissa[j - lo - 1] + length(position(j) - position(j - 1));
                    const float arc = abscissa[old_segments];
                    const float follow = fits.back().follow;
                    const auto enter = unit(mix(axis, entering, follow));
                    const auto leave = unit(mix(axis, leaving, follow));
                    float xx = .004f, xy = 0.f, yy = .004f, xr = .004f * span, yr = xr;
                    for (unsigned j = lo + 1; j < hi; ++j) {
                        const float t = abscissa[j - lo] / arc, u = 1.f - t;
                        const auto l = enter * (u * u * t), r = leave * (-u * t * t);
                        const auto rest = position(j) - mix(start, end, t * t * (3.f - 2.f * t));
                        xx += dot(l, l);
                        xy += dot(l, r);
                        yy += dot(r, r);
                        xr += dot(l, rest);
                        yr += dot(r, rest);
                    }
                    const float area = (xx * yy - xy * xy) * span;
                    fits.back().enter = std::clamp((yy * xr - xy * yr) / area, .30f, 1.85f);
                    fits.back().leave = std::clamp((xx * yr - xy * xr) / area, .30f, 1.85f);
                }
                for (unsigned fit_index = 0; fit_index < (recover ? fits.size() + 2u : 6u); ++fit_index) {
                    const bool joined_arcs = fit_index >= fits.size();
                    const auto &fit = fits[std::min<std::size_t>(fit_index, fits.size() - 1)];
                    const float follow = joined_arcs ? (fit_index == fits.size() ? .92f : .67f) : fit.follow;
                    const auto entrance = unit(mix(axis, entering, follow));
                    const auto exit = unit(mix(axis, leaving, follow));
                    const auto d0 = entrance * (fit.enter * span);
                    const auto d1 = exit * (fit.leave * span);
                    const auto construct = [&] {
                        if (!joined_arcs)
                            return std::array{CircularSpan(start, axis, end), CircularSpan(end, axis * -1.f, start)};
                        const auto displacement = end - start;
                        const float b = dot(displacement, entrance + exit);
                        const float a = 2.f * (1.f - std::clamp(dot(entrance, exit), -1.f, 1.f));
                        const float d = span * span / std::max(1e-8f, b + std::sqrt(b * b + a * span * span));
                        const auto middle = mix(start + entrance * d, end - exit * d, .5f);
                        return std::array{CircularSpan(start, entrance, middle), CircularSpan(end, exit * -1.f, middle)};
                    };
                    const auto spans = construct();
                    const float biarc = spans[0].arc + spans[1].arc;
                    if (joined_arcs && (spans[0].arc <= 0.f || spans[1].arc <= 0.f || biarc > 2.2f * span ||
                        std::max(spans[0].sweep, spans[1].sweep) > 3.15f))
                        continue;
                    const auto evaluate = [&](float t) {
                        if (joined_arcs) {
                            const float station = t * biarc;
                            return station <= spans[0].arc ? spans[0].at(station / spans[0].arc) :
                                spans[1].at((biarc - station) / spans[1].arc);
                        }
                        const float u = 1.f - t, shoulder = t * u;
                        const float blend = recover ? t * t * (3.f - 2.f * t) : ease(t);
                        return mix(start, end, blend) + (d0 * u - d1 * t) * shoulder +
                               outward * (fit.loft * mm * 16.f * shoulder * shoulder);
                    };
                    // Use physical arc stations on the cubic. Uniform t
                    // under-samples the curve where its speed is highest.
                    constexpr unsigned probe = 20;
                    std::array<float, probe + 1> arclength{}, density{};
                    auto last = start;
                    auto heading = unit(d0);
                    float gather_arc = 0.f, gather_gap = INFINITY;
                    for (unsigned i = 1; i <= probe; ++i) {
                        const auto q = evaluate(float(i) / probe);
                        const auto chord = q - last;
                        const float step = length(chord);
                        const float turn = turning(heading, chord);
                        arclength[i] = arclength[i - 1] + step;
                        density[i] = density[i - 1] + std::max(step, turn * (23.f * mm));
                        heading = unit(chord);
                        if (meets_gather) {
                            const auto delta = position(gather) - last;
                            const float t = std::clamp(dot(delta, chord) / std::max(1e-16f, dot(chord, chord)), 0.f, 1.f);
                            const float gap = length(delta - chord * t);
                            if (gap < gather_gap) {
                                gather_gap = gap;
                                gather_arc = std::lerp(arclength[i - 1], arclength[i], t);
                            }
                        }
                        last = q;
                    }
                    const auto distance = arclength.back();
                    if (meets_gather && recover && lo == 0 && distance >= 5.7f * mm)
                        gather_arc = std::clamp(gather_arc, 2.1f * mm, distance - 2.35f * mm);
                    if (meets_gather && (gather_gap > 4.5f * mm || gather_arc < .85f * mm ||
                                          distance - gather_arc < 2.13f * mm))
                        continue;
                    const unsigned fewest = std::max(2u, unsigned(std::ceil(distance / (25.8f * mm))));
                    const unsigned most = std::min<unsigned>({14u, unsigned(distance / (2.1f * mm)),
                        unsigned(max_curve_controls + old_segments - controls.size())});
                    if (fewest > most)
                        continue;
                    const std::array<unsigned, 6> counts{
                        std::clamp(old_segments, fewest, most),
                        std::clamp(unsigned(std::ceil(distance / (11.f * mm))), fewest, most),
                        std::clamp(old_segments + 2, fewest, most), fewest,
                        std::clamp(unsigned(std::ceil(density.back() / (9.0f * mm))), fewest, most),
                        std::clamp(unsigned(std::ceil(density.back() / (6.5f * mm))), fewest, most)};
                    for (unsigned plan = 0; plan < (recover ? counts.size() : 4u); ++plan) {
                        const unsigned segments = counts[plan];
                        const auto &stations = plan < 4u ? arclength : density;
                        const auto total = stations.back();
                        auto gather_station = gather_arc;
                        if (meets_gather && plan >= 4u) {
                            const auto right = std::upper_bound(arclength.begin(), arclength.end(), gather_arc);
                            const auto i = std::min<unsigned>(unsigned(right - arclength.begin()), probe);
                            const auto t = (gather_arc - arclength[i - 1]) / std::max(1e-8f, arclength[i] - arclength[i - 1]);
                            gather_station = std::lerp(density[i - 1], density[i], t);
                        }
                        std::array<DraftPoint, 14> interior;
                        const auto sample_position = [&](float j, unsigned &cursor) {
                            const float station = j * total / segments;
                            while (cursor < probe && stations[cursor] < station)
                                ++cursor;
                            const float u = (station - stations[cursor - 1]) /
                                std::max(stations[cursor] - stations[cursor - 1], 1e-9f);
                            return evaluate((float(cursor - 1) + u) / probe);
                        };
                        if (keep_gather && segments != old_segments)
                            continue;
                        unsigned gather_sample = 0;
                        if (meets_gather) {
                            // Keep the master launch station while replacing
                            // clustered scalp samples by arc-length stations.
                            const unsigned min_prefix = std::max(1u, 2u - std::min(2u, lo));
                            const unsigned max_prefix = std::min(max_gather_controls - lo, segments - 1);
                            if (min_prefix > max_prefix)
                                continue;
                            gather_sample = std::clamp(unsigned(std::round(segments * gather_station / total)),
                                                       min_prefix, max_prefix);
                        }
                        const unsigned new_gather = meets_gather ? lo + gather_sample : gather;
                        unsigned cursor = 1;
                        auto previous = start, before = lo ? position(lo - 1) : start;
                        bool supported = true;
                        for (unsigned j = 1; j <= segments; ++j) {
                            const float at = !meets_gather ? float(j) : j <= gather_sample ?
                                (gather_station / total) * (float(j) / gather_sample) * segments :
                                std::lerp(gather_station / total, 1.f,
                                          float(j - gather_sample) / (segments - gather_sample)) * segments;
                            const auto q = j == segments ? end : sample_position(at, cursor);
                            const float chord = length(q - previous);
                            const bool exterior = lo + j > new_gather;
                            if (chord < (exterior || !recover ? 2.006f : .85f) * mm || chord > 26.f * mm ||
                                ((lo || j > 1) && strain(before, previous, q, tip) > target) || crosses_part(source, previous, q)) {
                                supported = false;
                                break;
                            }
                            if (j != segments) {
                                float step = INFINITY, fraction = 0.f;
                                unsigned edge = lo;
                                for (unsigned e = lo; e < hi; ++e) {
                                    const auto from = position(e), v = position(e + 1) - from;
                                    const float u = std::clamp(dot(q - from, v) / std::max(dot(v, v), 1e-12f), 0.f, 1.f);
                                    const float gap = length(q - (from + v * u));
                                    if (gap < step) {
                                        edge = e;
                                        fraction = u;
                                        step = gap;
                                    }
                                }
                                const auto &l = controls[edge], &r = controls[edge + 1];
                                auto sample = interpolate(l.sample, r.sample, fraction);
                                const bool part_prefix = part_launch && lo + j <= new_gather;
                                const float lateral = ribbon ? 2.5f : part_prefix ? 4.5f : 9.f;
                                const float normal = ribbon ? 1.65f : part_prefix ? 2.5f : 6.2f;
                                if (step > lateral * mm || std::abs(dot(q - sample.position, sample.outward)) > normal * mm ||
                                    (step > 3.6f * mm && sample.support.face >= 0 &&
                                     !nearest_exterior(source, q, 9.f * mm,
                                         {sample.outward, .12f, source.faces[sample.support.face].component}))) {
                                    supported = false;
                                    break;
                                }
                                sample.position = q;
                                const float stream = keep_gather ? controls[lo + j].stream_u : !meets_gather ?
                                    std::lerp(controls[lo].stream_u, controls[hi].stream_u, float(j) / segments) :
                                    j <= gather_sample ? std::lerp(controls[lo].stream_u, controls[gather].stream_u,
                                                                  float(j) / gather_sample) :
                                    std::lerp(controls[gather].stream_u, controls[hi].stream_u,
                                              float(j - gather_sample) / (segments - gather_sample));
                                interior[j - 1] = {sample, std::lerp(l.radius, r.radius, fraction),
                                    std::lerp(l.volume_depth, r.volume_depth, fraction), stream};
                            }
                            before = previous;
                            previous = q;
                        }
                        if (!supported || (hi + 1 < controls.size() && strain(before, end, position(hi + 1), tip) > target))
                            continue;
                        previous = start;
                        for (unsigned j = 1; j <= segments; ++j) {
                            const auto q = j == segments ? end : interior[j - 1].sample.position;
                            if (!barrier_clear(previous, q) || (part_launch && lo + j <= new_gather &&
                                !scalp_approach_supported(source, previous, q))) {
                                supported = false;
                                break;
                            }
                            previous = q;
                        }
                        if (!supported)
                            continue;
                        if (recover) {
                            // Keep the reverse envelope as well. A candidate
                            // cannot shortcut a tight loop just because its
                            // new stations happen to be close to one wall.
                            const float room = (ribbon ? 1.5f : 5.6f) * mm;
                            for (unsigned j = lo + 1; supported && j < hi; ++j) {
                                const auto original = position(j);
                                float nearest = INFINITY;
                                auto left = start;
                                for (unsigned v = 1; v <= segments; ++v) {
                                    const auto right = v == segments ? end : interior[v - 1].sample.position;
                                    const auto d = right - left;
                                    const float t = std::clamp(dot(original - left, d) / std::max(dot(d, d), 1e-16f), 0.f, 1.f);
                                    nearest = std::min(nearest, length(original - (left + d * t)));
                                    left = right;
                                }
                                supported = nearest <= room;
                            }
                            if (!supported)
                                continue;
                        }
                        if (preserve_return_support && lo + segments >= new_gather + 1) {
                            const auto added = segments - 1;
                            const auto size = unsigned(controls.size()) - (hi - lo - 1) + added;
                            const auto trial = [&](unsigned j) {
                                if (j <= lo)
                                    return position(j);
                                if (j < lo + segments)
                                    return interior[j - lo - 1].sample.position;
                                return position(j - (lo + segments) + hi);
                            };
                            compact_returns(size, new_gather, mm, trial, [&](unsigned left, unsigned right, float, float) {
                                for (unsigned j = std::max(lo + 1, left); supported && j <= std::min(right, lo + added); ++j) {
                                    const auto &knot = interior[j - lo - 1];
                                    const auto anchor = at_stream(controls, knot.stream_u).sample.position;
                                    const auto seat = nearest_exterior(source, anchor, 12.f * mm);
                                    if (seat)
                                        supported = return_supported(trial(j), std::max(1.8f * mm, seat->distance + .55f * mm));
                                }
                            });
                            if (!supported)
                                continue;
                        }
                        controls.erase(controls.begin() + lo + 1, controls.begin() + hi);
                        controls.insert(controls.begin() + lo + 1, interior.begin(), interior.begin() + segments - 1);
                        gather = new_gather;
                        k = std::min(k, lo + segments - 1);
                        fitted = true;
                        break;
                    }
                    if (fitted)
                        break;
                }
                if (fitted)
                    break;
            }
        }
    }

    // The discrete search has finite spacing. Give a capped strand a final
    // continuous allocation when a coarse station would leave a long chord.
    // Both ends and the scalp prefix remain fixed.
    void redistribute_long_strand(unsigned join, bool ribbon) {
        bool needs_stations = false;
        for (unsigned j = join + 1; j < controls.size(); ++j)
            needs_stations |= length(controls[j].sample.position - controls[j - 1].sample.position) > 26.f * mm;
        if (!needs_stations)
            return;
        const auto section = std::span<const DraftPoint>(controls).subspan(join);
        arc.set(section);
        const float total = arc.distance.back();
        const unsigned count = max_curve_controls - join - 1;
        if (total > 25.96f * mm * count)
            return;
        measure.resize(section.size());
        for (float emphasis : {1.f, .62f, .25f, 0.f}) {
            measure.front() = 0.f;
            for (unsigned j = 1; j < section.size(); ++j) {
                const auto before = section[j - 1].sample.position, after = section[j].sample.position;
                const float angular = j + 1 < section.size() ?
                    turning(after - before, section[j + 1].sample.position - after) : 0.f;
                measure[j] = measure[j - 1] + (arc.distance[j] - arc.distance[j - 1]) +
                    emphasis * angular * (26.f * mm);
            }
            std::array<DraftPoint, max_curve_controls> stations;
            float prior = 0.f;
            std::size_t density = 1, edge = 0;
            auto previous = section.front().sample.position;
            bool valid = true;
            for (unsigned i = 1; i <= count; ++i) {
                const float target = measure.back() * float(i) / count;
                while (density + 1 < measure.size() && measure[density] < target)
                    ++density;
                const float u = (target - measure[density - 1]) / std::max(measure[density] - measure[density - 1], 1e-9f);
                const float preferred = std::lerp(arc.distance[density - 1], arc.distance[density], u);
                const float lo = std::max(prior + 2.03f * mm, total - (count - i) * (25.96f * mm));
                const float hi = std::min(prior + 25.96f * mm, total - (count - i) * (2.03f * mm));
                if (lo > hi + 1e-6f * mm) {
                    valid = false;
                    break;
                }
                const float station = i == count ? total : std::clamp(preferred, std::min(lo, hi), hi);
                const auto before = edge;
                auto sample = i == count ? section.back() : arc.sample_at(section, station, edge);
                if (i == count)
                    edge = section.size() - 1;
                const auto q = sample.sample.position, delta = q - previous;
                const float span = length(delta);
                if (span < 2.004f * mm || span > 26.f * mm || !barrier_clear(previous, q) ||
                    crosses_part(source, previous, q)) {
                    valid = false;
                    break;
                }
                for (std::size_t j = before + 1; j <= edge; ++j) {
                    const auto position = section[j].sample.position - previous;
                    const float u = std::clamp(dot(position, delta) / (span * span), 0.f, 1.f);
                    if (length(position - delta * u) > (ribbon ? 1.f : 3.8f) * mm) {
                        valid = false;
                        break;
                    }
                }
                if (!valid)
                    break;
                stations[i - 1] = sample;
                previous = q;
                prior = station;
            }
            if (!valid)
                continue;
            controls.resize(join + 1);
            controls.insert(controls.end(), stations.begin(), stations.begin() + count);
            return;
        }
    }

    // Relax a short window as a coupled rod. A bend constraint pulls on
    // both of its chords, so a tight station cannot absorb all of the motion.
    void relax_emitted_bends(unsigned gather, bool ribbon, bool recover = false) {
        if (controls.size() < 3)
            return;
        const unsigned last = unsigned(controls.size() - 1);
        const unsigned first_ext = std::max(1u, gather - 1);
        const bool launch = source.parting.split() && on_part(source, controls.front().sample.position) &&
            std::abs(source.parting.distance(controls.front().sample.position)) < 23.f * source.frame.scene_mm(1.f);
        const float inverse_mm = 1.f / mm;
        std::array<Vec3f, max_curve_controls> position, original, previous;
        for (unsigned j = 0; j <= last; ++j)
            position[j] = original[j] = controls[j].sample.position * inverse_mm;
        const auto span = [&](unsigned edge) { return length(position[edge + 1] - position[edge]); };
        const auto distal = [&](unsigned j) { return j >= .78f * last; };
        const auto cap = [&](unsigned j, float mean) {
            return j < first_ext ? .716f : std::min(.716f, (distal(j) ? .134f : .087f) * mean);
        };
        const auto bend = [&](unsigned j) {
            return j >= first_ext && j < last ? turning(position[j] - position[j - 1], position[j + 1] - position[j]) : 0.f;
        };
        const auto energy = [&] {
            float strain = 0.f;
            const auto add = [&](float violation) { strain += std::max(0.f, violation) * std::max(0.f, violation); };
            for (unsigned j = 1; j < last; ++j) {
                const float chord = span(j), prior = span(j - 1);
                const float turn = turning(position[j] - position[j - 1], position[j + 1] - position[j]);
                add(turn - cap(j, .5f * (chord + prior)));
                add(1.7f * (turn - .716f));
                if (prior + chord <= 12.f)
                    add(bend(j) + bend(j + 1) - (distal(j) ? 1.565f : 1.145f));
                if (j + 2 <= last && prior + chord + span(j + 1) <= 15.f)
                    add(bend(j) + bend(j + 1) + bend(j + 2) - (distal(j) ? 1.565f : 1.145f));
            }
            for (unsigned j = gather; j < last; ++j) {
                add(.45f * (2.008f - span(j)));
                add(.45f * (span(j) - 25.995f));
            }
            return strain;
        };
        float strain = energy();
        if (strain < 1e-6f)
            return;
        std::array<float, max_curve_controls> support_radius{};
        support_radius.fill(9.f * mm);
        std::array<float, max_curve_controls> return_support{};
        if (preserve_return_support)
            return_support_reaches(source, controls, gather, mm, return_support);
        const auto mobility = [&](unsigned j) {
            if (j == 0 || j == last)
                return 0.f;
            return j <= gather && launch ? .45f : 1.f;
        };
        const auto move = [&](unsigned j, Vec3f delta) {
            const auto &anchor = controls[j].sample;
            auto displacement = position[j] + delta - original[j];
            const float reach = ribbon ? 2.8f : j <= gather && launch ? 3.5f : 15.f;
            const float normal_reach = ribbon ? 1.7f : j <= gather && launch ? 1.8f : recover ? 8.f : 6.1f;
            const float normal = dot(displacement, anchor.outward);
            displacement = displacement + anchor.outward * (std::clamp(normal, -normal_reach, normal_reach) - normal);
            position[j] = original[j] + displacement * std::min(1.f, reach / std::max(1e-6f, length(displacement)));
        };
        // A turn window couples at most five controls. The least-squares
        // system is banded even with all angle, curvature and length terms.
        constexpr unsigned half_band = 14;
        constexpr unsigned components = 3 * (max_curve_controls - 2);
        using Band = std::array<float, half_band + 1>;
        std::array<Band, components> stiffness;
        std::array<float, components> force;
        const unsigned unknowns = 3 * (last - 1);
        const auto constraint = [&](unsigned first, std::span<const Vec3f> gradient, float error, float weight = 1.f) {
            if (error < -.012f)
                return;
            std::array<float, 15> row{};
            const unsigned start = std::max(1u, first), end = std::min(last, first + unsigned(gradient.size()));
            for (unsigned j = start; j < end; ++j) {
                const auto g = gradient[j - first];
                const unsigned k = 3 * (j - start);
                row[k] = g.x;
                row[k + 1] = g.y;
                row[k + 2] = g.z;
            }
            const unsigned base = 3 * (start - 1);
            for (unsigned j = 0; j < 3 * (end - start); ++j) {
                const float weighted = row[j] * (weight * (1.f + 2.f * error * error));
                force[base + j] -= weighted * std::max(0.f, error);
                for (unsigned k = 0; k <= j; ++k)
                    stiffness[base + j][j - k] += weighted * row[k];
            }
        };
        const auto solve = [&] {
            for (unsigned j = 0; j < unknowns; ++j) {
                const auto first = j > half_band ? j - half_band : 0u;
                auto &row = stiffness[j];
                for (unsigned k = first; k < j; ++k) {
                    float value = row[j - k];
                    const auto &other = stiffness[k];
                    for (unsigned l = first; l < k; ++l)
                        value -= row[j - l] * other[k - l];
                    row[j - k] = value / other[0];
                    row[0] -= row[j - k] * row[j - k];
                    force[j] -= row[j - k] * force[k];
                }
                row[0] = std::sqrt(std::max(1e-12f, row[0]));
                force[j] /= row[0];
            }
            for (unsigned j = unknowns; j-- > 0;) {
                for (unsigned k = j + 1; k < std::min(unknowns, j + half_band + 1); ++k)
                    force[j] -= stiffness[k][k - j] * force[k];
                force[j] /= stiffness[j][0];
            }
        };
        const auto add_bend = [&](unsigned j, std::span<Vec3f, 3> gradient, bool physical_cap) {
            const auto u = position[j] - position[j - 1], v = position[j + 1] - position[j];
            const float h = std::max(.05f, length(u)), l = std::max(.05f, length(v));
            const auto t = u * (1.f / h), w = v * (1.f / l);
            const float turn = turning(t, w), c = dot(t, w), s = std::max(.03f, std::sin(turn));
            const float slope = j >= first_ext && physical_cap && cap(j, .5f * (h + l)) < .716f ?
                .5f * (distal(j) ? .134f : .087f) : 0.f;
            const auto a = (t * c - w) * (1.f / (s * h)) - t * slope;
            const auto b = (w * c - t) * (1.f / (s * l)) - w * slope;
            gradient[0] = gradient[0] - a;
            gradient[1] = gradient[1] + a - b;
            gradient[2] = gradient[2] + b;
            return physical_cap ? turn - cap(j, .5f * (h + l)) : turn;
        };
        const auto admissible = [&](unsigned j) {
            const auto chord = span(j);
            const auto prior = length(previous[j + 1] - previous[j]);
            if (j >= gather && (chord < std::min(2.004f, prior) || chord > std::max(25.9995f, prior)))
                return false;
            if (j < gather && chord < std::min(.20f, prior))
                return false;
            if (length(position[j] - previous[j]) < .001f && length(position[j + 1] - previous[j + 1]) < .001f)
                return true;
            const auto p = position[j] * mm, q = position[j + 1] * mm;
            const auto &seat = controls[j + 1].sample;
            if (!barrier_clear(p, q) || crosses_part(source, seat.position, q) ||
                !return_supported(p, return_support[j]) || !return_supported(q, return_support[j + 1]))
                return false;
            if (j < gather || seat.support.face < 0 || length(position[j + 1] - original[j + 1]) <= 3.8f)
                return true;
            const SurfaceFilter filter{seat.outward, .18f, source.faces[seat.support.face].component};
            auto &reach = support_radius[j + 1];
            if (reach == 9.f * mm && !nearest_exterior(source, q, reach, filter)) {
                const auto original_support = nearest_exterior(source, seat.position, 22.f * mm, filter);
                reach = original_support ? std::max(9.001f * mm, original_support->distance + 2.7f * mm) : 9.001f * mm;
            }
            return nearest_exterior(source, q, reach, filter).has_value() &&
                (reach <= 11.f * mm || source_span_supported(source, p, q, reach, filter.component));
        };
        const auto project_chords = [&] {
            for (unsigned pass = 0; pass < 4; ++pass)
                for (unsigned i = gather; i < last; ++i) {
                    const unsigned j = pass % 2 ? last + gather - 1 - i : i;
                    const auto chord = position[j + 1] - position[j];
                    const auto distance = length(chord);
                    const float correction = distance - std::clamp(distance, 2.008f, 25.995f);
                    if (correction == 0.f)
                        continue;
                    const float left = mobility(j), right = mobility(j + 1);
                    const auto shift = chord * (correction / (std::max(.02f, distance) * (left + right)));
                    if (left > 0.f)
                        move(j, shift * left);
                    if (right > 0.f)
                        move(j + 1, shift * -right);
                }
        };
        const auto slide_contacts = [&] {
            for (unsigned pass = 0; pass < 2; ++pass) {
                for (unsigned j = 0; j < last; ++j) {
                    if (length(position[j] - previous[j]) < .03f && length(position[j + 1] - previous[j + 1]) < .03f)
                        continue;
                    const auto from = position[j] * mm, to = position[j + 1] * mm;
                    const auto chord = to - from;
                    const auto len = length(chord);
                    const auto eps = std::min(.0008f * len, .025f * mm);
                    if (len < .09f * mm)
                        continue;
                    const auto axis = chord * (1.f / len);
                    const auto hit = ray_cast(source.mesh, source.cavity_barrier_bvh, from + axis * eps, axis, len - 2.f * eps);
                    if (!hit)
                        continue;
                    const auto contact = hit->position * inverse_mm;
                    const auto middle = mix(previous[j], previous[j + 1], std::clamp((hit->distance + eps) / len, 0.f, 1.f));
                    const auto normal = hit->normal * std::copysign(1.f, dot(middle - contact, hit->normal));
                    for (unsigned k : {j, j + 1}) {
                        if (!mobility(k))
                            continue;
                        const float depth = dot(position[k] - contact, normal);
                        if (depth < .08f && depth >= -4.f)
                            move(k, normal * (.08f - depth));
                    }
                }
            }
        };
        for (unsigned pass = 0; pass < refinement_iterations + 2; ++pass) {
            previous = position;
            for (unsigned j = 0; j < unknowns; ++j) {
                stiffness[j].fill(0.f);
                stiffness[j][0] = .00065f / mobility(j / 3 + 1);
                force[j] = 0.f;
            }
            for (unsigned j = 1; j < last; ++j) {
                std::array<Vec3f, 3> gradient{};
                const auto error = add_bend(j, gradient, true);
                constraint(j - 1, gradient, error);
                if (bend(j) > .70f || j < first_ext) {
                    std::array<Vec3f, 3> angle_gradient{};
                    const auto angle = add_bend(j, angle_gradient, false);
                    constraint(j - 1, angle_gradient, angle - .716f, 2.5f);
                }
                const float pair = span(j - 1) + span(j);
                for (unsigned bends = 2; bends <= 3; ++bends) {
                    if (j + bends - 2 >= last || pair + (bends == 3 ? span(j + 1) : 0.f) > (bends == 2 ? 12.f : 15.f))
                        continue;
                    float excess = distal(j) ? -1.565f : -1.145f;
                    std::array<Vec3f, 5> window{};
                    for (unsigned k = 0; k < bends && j + k < last; ++k)
                        if (j + k >= first_ext)
                            excess += add_bend(j + k, std::span<Vec3f, 3>(window.data() + k, 3), false);
                    constraint(j - 1, std::span(window).first(std::min(bends + 2, last + 2 - j)), excess);
                }
            }
            for (unsigned j = gather; j < last; ++j) {
                const auto chord = position[j + 1] - position[j];
                const float distance = length(chord);
                const auto direction = unit(chord);
                if (distance < 2.35f)
                    constraint(j, std::array{direction, direction * -1.f}, std::max(0.f, 2.06f - distance), .16f);
                if (distance > 25.62f)
                    constraint(j, std::array{direction * -1.f, direction}, std::max(0.f, distance - 25.95f), .16f);
            }
            solve();
            bool accepted = false;
            for (const auto step : {1.f, .52f, .24f, .10f}) {
                position = previous;
                for (unsigned j = 1; j < last; ++j) {
                    const unsigned k = 3 * (j - 1);
                    const Vec3f delta{force[k], force[k + 1], force[k + 2]};
                    move(j, delta * (step * std::min(1.f, 7.f / std::max(.01f, length(delta)))));
                }
                if (recover)
                    slide_contacts();
                project_chords();
                // An immovable edge at a cut must not prevent improving a
                // disjoint bend on the same long curl.
                bool restored;
                do {
                    restored = false;
                    for (unsigned j = 0; j < last; ++j) {
                        const bool moved = length(position[j] - previous[j]) > 1e-5f ||
                                           length(position[j + 1] - previous[j + 1]) > 1e-5f;
                        if (moved && !admissible(j)) {
                            position[j] = previous[j];
                            position[j + 1] = previous[j + 1];
                            restored = true;
                        }
                    }
                } while (restored);
                const auto error = energy();
                if (error < strain - 1e-7f) {
                    strain = error;
                    accepted = true;
                    break;
                }
            }
            if (!accepted) {
                position = previous;
                if (!recover)
                    break;
                for (unsigned k = 1; k < last; ++k) {
                    const unsigned j = pass % 2 ? last - k : k;
                    const unsigned at = 3 * (j - 1);
                    const auto normal = controls[j].sample.outward;
                    const Vec3f delta{force[at], force[at + 1], force[at + 2]};
                    if (length(delta) < .001f)
                        continue;
                    const auto toward = delta * std::min(1.f, 5.f / length(delta));
                    const auto tangent = toward - normal * dot(toward, normal);
                    for (const auto motion : {toward * .45f, tangent * .75f, toward * .14f, tangent * .20f}) {
                        move(j, motion);
                        if (admissible(j - 1) && admissible(j)) {
                            const auto error = energy();
                            if (error + 1e-7f < strain) {
                                strain = error;
                                accepted = true;
                                previous[j] = position[j];
                                break;
                            }
                        }
                        position[j] = previous[j];
                    }
                }
                if (!accepted)
                    break;
            }
            if (strain < 1e-6f)
                break;
        }
        for (unsigned j = 1; j < last; ++j)
            if (length(position[j] - original[j]) >= .001f)
                controls[j].sample.position = position[j] * mm;
    }

    // Refit the visible scalp launch after station selection. Taking a chord
    // through a densely sampled launch flattens the bend where it emerges and
    // exposes a row of apparent cut ends along the part. Keep the follicle
    // and the measured shaft intact and fit the bend between them.
    unsigned roll_part_launch(const DraftCurve &curve, unsigned gather) {
        const auto &part = source.parting;
        if (!part.split() || curve.stem_routed || curve.braid_bundle >= 0 ||
            curve.updo_region == MTG_UPDO_COIL || curve.updo_region == MTG_UPDO_CAP)
            return gather;
        const auto root = controls.front();
        const auto p = root.sample.position;
        const float scene_mm = source.frame.scene_mm(1.f);
        const float bank_distance = part.distance(p);
        const float from_end = std::min(p.x - part.knots.front().x, part.knots.back().x - p.x);
        const float end_weight = ease((from_end + 8.f * mm) / (16.f * mm));
        const float blend = end_weight * ease((17.f * mm - std::abs(bank_distance)) / (10.f * mm));
        if (end_weight < .12f || std::abs(bank_distance) > 37.f * mm ||
            p.z < part.at(p.x).z - 25.f * mm || p.z > part.at(p.x).z + 5.f * mm)
            return gather;
        unsigned resume = 0;
        const float root_side = std::copysign(1.f, bank_distance);
        // A trace can climb back to the seam, double over, and then follow
        // the same bank downhill. Join the descending stroke directly when
        // the two arms are close and the turn runs back into the part.
        for (unsigned k = gather + 1; k + 3 < std::min(gather + 12, unsigned(controls.size())); ++k) {
            const auto u = controls[k - 1].sample.position;
            const auto q = controls[k].sample.position;
            const auto v = controls[k + 2].sample.position;
            const float bend = root_side * part.distance(q);
            if ((!on_part(source, q) && q.z < p.z) || std::abs(bend) > 12.f * mm ||
                std::min(root_side * part.distance(u), root_side * part.distance(v)) < bend + 5.f * mm ||
                dot(unit(q - u), unit(v - q)) > -.45f)
                continue;
            resume = k + 2;
            break;
        }
        if (!resume && blend < .12f)
            return gather;

        const float tangent_probe = 5.f * scene_mm;
        const float slope = (part.at(p.x + tangent_probe).y - part.at(p.x - tangent_probe).y) /
            (2.f * tangent_probe);
        const auto seam_axis = unit(Vec3f{1.f, slope, 0.f});
        const auto transverse = Vec3f{-seam_axis.y, seam_axis.x, 0.f};
        const auto &scalp = source.scalp;
        const auto &bounds = scalp.bvh.nodes.front().bounds;
        const float ray_top = bounds.max.z + scene_mm;
        const auto above_scalp = [&](Vec3f q) {
            const auto skin = ray_cast(scalp.mesh, scalp.bvh, {q.x, q.y, ray_top}, {0.f, 0.f, -1.f},
                                       ray_top - bounds.min.z + scene_mm);
            return !skin || q.z >= skin->position.z - .16f * scene_mm;
        };
        const auto gather_u = controls[gather].stream_u;
        const unsigned first_exit = resume ? resume : gather;
        for (unsigned exit = first_exit; exit <= first_exit + 2 && exit + 2 < controls.size(); ++exit) {
            const auto end = controls[exit];
            const auto q = end.sample.position;
            const auto delta = q - p;
            const auto span = length(delta);
            if (span > 37.f * mm)
                break;
            const auto forward = unit(controls[exit + 1].sample.position - q);
            const float side = std::copysign(1.f, part.distance(q));
            const auto away = transverse * side;
            const float across = dot(delta, away);
            if (span < 6.f * mm || (!resume && across < .30f * span) || dot(delta, forward) < .34f * span ||
                side * bank_distance < -4.5f * scene_mm || (resume && side != root_side))
                continue;
            // The first handle lifts off the skin. The second matches the
            // measured shaft without putting a handle back across the valley.
            const float follow = std::clamp(dot(delta, seam_axis) / span, -.55f, .55f);
            const auto raise = unit(Vec3f{0.f, 0.f, 1.f} + away * .13f + seam_axis * (.32f * follow));
            const float lift = std::clamp(.48f * across + .32f * std::max(0.f, delta.z), 3.f * mm, 12.f * mm);
            const auto first = p + raise * lift;
            const auto last = q - forward * (.38f * span);
            if (dot(last - first, away) < 0.f || dot(q - last, away) < -.12f * span)
                continue;
            const auto evaluate = [&](float t) {
                const float u = 1.f - t;
                return p * (u * u * u) + first * (3.f * u * u * t) + last * (3.f * u * t * t) + q * (t * t * t);
            };
            const auto axis_at = [&](float t) {
                const float u = 1.f - t;
                return unit((first - p) * (u * u) + (last - first) * (2.f * u * t) + (q - last) * (t * t));
            };
            constexpr unsigned probes = 20;
            std::array<float, probes + 1> metric{};
            auto previous = p;
            auto tangent = axis_at(0.f);
            for (unsigned j = 1; j <= probes; ++j) {
                const float t = float(j) / probes;
                const auto point = evaluate(t), heading = axis_at(t);
                metric[j] = metric[j - 1] + std::max(length(point - previous) / (5.2f * mm),
                                                     turning(tangent, heading) / .38f);
                previous = point;
                tangent = heading;
            }
            const unsigned samples = std::clamp(unsigned(std::ceil(metric.back())), 4u, 8u);
            if (samples + controls.size() - exit > max_curve_controls)
                continue;
            std::array<DraftPoint, max_gather_controls + 1> launch;
            launch.front() = root;
            launch[samples] = end;
            launch[samples].stream_u = gather_u;
            bool clear = true;
            float furthest = side * bank_distance;
            unsigned cursor = 1;
            for (unsigned i = 1; i <= samples; ++i) {
                const float measure = metric.back() * float(i) / samples;
                while (cursor < probes && metric[cursor] < measure)
                    ++cursor;
                const float t = i == samples ? 1.f : (float(cursor - 1) +
                    (measure - metric[cursor - 1]) / std::max(metric[cursor] - metric[cursor - 1], 1e-8f)) / probes;
                const auto arch = evaluate(t);
                const float station = t * end.stream_u;
                const auto next = std::lower_bound(controls.begin() + 1, controls.begin() + exit + 1, station,
                    [](const DraftPoint &a, float s) { return a.stream_u < s; });
                const auto &right = next == controls.begin() + exit + 1 ? end : *next;
                const auto &left = *(next - 1);
                const float alpha = std::clamp((station - left.stream_u) /
                    std::max(right.stream_u - left.stream_u, 1e-8f), 0.f, 1.f);
                const auto authored = interpolate(left.sample, right.sample, alpha);
                const auto v = i == samples ? q : mix(authored.position, arch, resume ? 1.f : blend);
                const auto previous = launch[i - 1].sample.position;
                const float signed_distance = side * part.distance(v);
                if (length(v - previous) < 1.65f * mm || signed_distance < furthest - .85f * scene_mm || !above_scalp(v) ||
                    !above_scalp(mix(previous, v, .5f)) || !barrier_clear(previous, v) ||
                    !exterior_edit_supported(source, previous, v, mm, false) ||
                    (resume ? !scalp_approach_supported(source, previous, v) :
                              length(v - authored.position) > 6.f * mm)) {
                    clear = false;
                    break;
                }
                furthest = std::max(furthest, signed_distance);
                if (i < samples) {
                    auto sample = authored;
                    sample.position = v;
                    launch[i] = {sample, std::lerp(left.radius, right.radius, alpha),
                                 std::lerp(root.volume_depth, end.volume_depth, t), t * gather_u};
                }
            }
            if (!clear)
                continue;
            if (exit != gather) {
                for (unsigned i = exit + 1; i < controls.size(); ++i) {
                    const float t = (controls[i].stream_u - end.stream_u) / (1.f - end.stream_u);
                    controls[i].stream_u = std::lerp(gather_u, 1.f, t);
                }
            }
            controls.erase(controls.begin(), controls.begin() + exit + 1);
            controls.insert(controls.begin(), launch.begin(), launch.begin() + samples + 1);
            return samples;
        }
        return gather;
    }

    // Round visibly polygonal corners where both adjacent chords have enough
    // room for a real fillet. Arc radius and chord length are physical, so a
    // tighter station count alone cannot make an unsupported corner acceptable.
    void round_supported_corners(unsigned &gather, bool ribbon) {
        for (unsigned j = 1; j + 1 < controls.size(); ++j) {
            const auto before = controls[j - 1], pivot = controls[j], after = controls[j + 1];
            const auto p = before.sample.position, q = pivot.sample.position, r = after.sample.position;
            const auto u = unit(q - p), v = unit(r - q);
            const float turn = turning(u, v);
            if (turn <= .708f || turn >= 2.85f)
                continue;
            const bool approaches = j <= gather;
            const bool bind = j == gather;
            const float peak_room = (ribbon ? 1.6f : approaches ? 4.5f : 7.6f) * mm;
            const float available = std::min(length(q - p), length(r - q)) - 2.1f * mm;
            const float tangent_factor = std::tan(.5f * turn);
            const float maximum = available / tangent_factor;
            const float minimum = j >= .78f * (controls.size() - 1) ? 8.4f : 11.3f;
            if (maximum < minimum * mm)
                continue;
            const unsigned steps = std::max(2u, unsigned(std::ceil(turn / .48f)));
            const unsigned segments = steps + (bind && (steps & 1));
            if (controls.size() + segments > max_curve_controls ||
                (approaches && gather + (bind ? segments / 2 : segments) > max_gather_controls))
                continue;
            const auto section_component = pivot.sample.support.face >= 0 ?
                source.faces[pivot.sample.support.face].component : invalid_id;
            const SurfaceFilter filter{pivot.sample.outward, .14f, section_component};
            for (const float target : {16.f, 13.f, minimum}) {
                const float radius = std::min(maximum, target * mm);
                const float cut = radius * tangent_factor;
                const float shift = radius * (1.f / std::cos(.5f * turn) - 1.f);
                if (shift > peak_room || radius < minimum * mm)
                    continue;
                const auto left = q - u * cut, right = q + v * cut;
                const CircularSpan round(left, u, right);
                if (round.arc <= 0.f || round.arc / segments <= 2.08f * mm)
                    continue;
                const auto begin_u = std::lerp(pivot.stream_u, before.stream_u, cut / length(q - p));
                const auto end_u = std::lerp(pivot.stream_u, after.stream_u, cut / length(r - q));
                std::array<DraftPoint, 10> arc_points;
                auto previous = p;
                bool clear = true;
                for (unsigned k = 0; k <= segments; ++k) {
                    const float t = float(k) / segments;
                    const auto x = round.at(t);
                    const auto along = t < .5f ? mix(left, q, 2.f * t) : mix(q, right, 2.f * t - 1.f);
                    const float chord = length(x - previous);
                    if (chord < 2.005f * mm || chord > 25.995f * mm || !barrier_clear(previous, x) ||
                        crosses_part(source, along, x) ||
                        (length(x - along) > 3.8f * mm && !nearest_exterior(source, x, 10.f * mm, filter))) {
                        clear = false;
                        break;
                    }
                    auto point = pivot;
                    point.sample.position = x;
                    point.stream_u = t <= .5f ? std::lerp(begin_u, pivot.stream_u, 2.f * t) :
                                                std::lerp(pivot.stream_u, end_u, 2.f * t - 1.f);
                    if (t <= .5f) {
                        point.radius = std::lerp(before.radius, pivot.radius, 1.f - cut / length(q - p) * (1.f - 2.f * t));
                        point.volume_depth = std::lerp(before.volume_depth, pivot.volume_depth, 1.f - cut / length(q - p) * (1.f - 2.f * t));
                    } else {
                        point.radius = std::lerp(pivot.radius, after.radius, cut / length(r - q) * (2.f * t - 1.f));
                        point.volume_depth = std::lerp(pivot.volume_depth, after.volume_depth, cut / length(r - q) * (2.f * t - 1.f));
                    }
                    arc_points[k] = point;
                    previous = x;
                }
                if (!clear || length(r - previous) < 2.005f * mm || !barrier_clear(previous, r))
                    continue;
                controls.erase(controls.begin() + j);
                controls.insert(controls.begin() + j, arc_points.begin(), arc_points.begin() + segments + 1);
                if (approaches)
                    gather += bind ? segments / 2 : segments;
                j += segments;
                break;
            }
        }
    }

    // Fit a C2 curve to a remaining rough span. Convolving the arc-length
    // polyline with a triangular kernel rounds each change of slope with a
    // cubic of finite support. Odd reflection preserves the two end positions.
    unsigned filter_residual(std::span<const DraftPoint> path, unsigned gather, bool ribbon,
                             float &best, std::vector<DraftPoint> &result) {
        ArcStations input;
        input.set(path);
        const unsigned last = unsigned(path.size() - 1);
        const float entry = input.distance[gather], total = input.distance.back();
        const unsigned prefix = std::max(2u, unsigned(std::ceil(entry / (1.8f * mm))));
        float entry_bend = 0.f;
        for (unsigned j = 1; j <= gather; ++j)
            entry_bend = std::max(entry_bend, turning(path[j].sample.position - path[j - 1].sample.position,
                                                     path[j + 1].sample.position - path[j].sample.position));
        const unsigned suffix = std::max(2u, unsigned(std::ceil((total - entry) / (1.8f * mm))));
        std::array<Vec3f, max_curve_controls> velocity_change{};
        for (unsigned j = 1; j < last; ++j)
            velocity_change[j] = unit(path[j + 1].sample.position - path[j].sample.position) -
                                 unit(path[j].sample.position - path[j - 1].sample.position);
        const bool launch = !ribbon && source.parting.split() && on_part(source, path.front().sample.position) &&
            std::abs(source.parting.distance(path.front().sample.position)) < 23.f * source.frame.scene_mm(1.f);
        const auto distance_to_lane = [](Vec3f p, std::span<const DraftPoint> lane) {
            float nearest = INFINITY;
            for (unsigned i = 1; i < lane.size(); ++i) {
                const auto d = lane[i].sample.position - lane[i - 1].sample.position;
                const auto q = p - lane[i - 1].sample.position;
                const auto t = std::clamp(dot(q, d) / std::max(1e-16f, dot(d, d)), 0.f, 1.f);
                nearest = std::min(nearest, dot(q - d * t, q - d * t));
            }
            return std::sqrt(nearest);
        };
        const auto supported = [&](std::span<const DraftPoint> fit, unsigned join) {
            const float room = (ribbon ? 2.4f : 9.f) * mm;
            for (unsigned j = 1; j < fit.size(); ++j) {
                const auto p = fit[j - 1].sample.position, q = fit[j].sample.position;
                const auto &seat = fit[j].sample;
                const bool original_prefix = join == gather && j <= join &&
                    length(p - path[j - 1].sample.position) < .001f * mm &&
                    length(q - path[j].sample.position) < .001f * mm;
                if (original_prefix)
                    continue;
                if (!barrier_clear(p, q) || (launch && j <= join && !scalp_approach_supported(source, p, q)))
                    return false;
                const auto along = at_stream(path, fit[j].stream_u).sample;
                const auto delta = q - along.position;
                const float gap = length(delta);
                if (crosses_part(source, along.position, q) || (launch && j <= join && gap > 5.f * mm) ||
                    distance_to_lane(q, path) > room || distance_to_lane(mix(p, q, .5f), path) > room)
                    return false;
                if (j > join && gap > 3.f * mm && seat.support.face >= 0) {
                    const auto component = source.faces[seat.support.face].component;
                    const SurfaceFilter filter{along.outward, .12f, component};
                    const float reach = (ribbon ? 6.f : 11.f) * mm;
                    if (!nearest_exterior(source, q, reach, filter)) {
                        const auto old = nearest_exterior(source, along.position, 20.f * mm, filter);
                        if (!old || !nearest_exterior(source, q, old->distance + 2.5f * mm, filter))
                            return false;
                    }
                }
            }
            for (const auto &station : path)
                if (distance_to_lane(station.sample.position, fit) > room)
                    return false;
            return true;
        };
        unsigned best_join = 0;
        const bool protect_prefix = entry_bend <= .70f;
        for (float width : {14.f, 24.f, 34.f, 46.f, 58.f}) {
            if ((ribbon && width > 34.f) || width * mm > total)
                break;
            const float half_width = width * mm;
            const auto kernel = [&](float d) {
                const float w = std::max(0.f, 1.f - std::abs(d) / half_width);
                return (half_width / 6.f) * w * w * w;
            };
            work.clear();
            work.reserve(prefix + suffix + 1);
            std::size_t edge = 0;
            for (unsigned j = 0; j <= prefix + suffix; ++j) {
                const float s = j <= prefix ? (entry * j) / prefix :
                    std::lerp(entry, total, float(j - prefix) / suffix);
                auto p = input.sample_at(path, s, edge);
                Vec3f displacement{};
                if (!protect_prefix || j > prefix) {
                    const float start = protect_prefix ? entry : 0.f;
                    for (unsigned k = protect_prefix ? gather + 1 : 1; k < last; ++k) {
                        const float sk = input.distance[k];
                        const float weight = kernel(s - sk) - kernel(s + sk - 2.f * start) - kernel(s + sk - 2.f * total);
                        displacement = displacement + velocity_change[k] * weight;
                    }
                }
                const float room = (ribbon ? 2.0f : launch && j <= prefix ? 4.0f : 9.f) * mm;
                p.sample.position = p.sample.position + displacement * std::min(1.f, room / std::max(1e-8f, length(displacement)));
                work.push_back(p);
            }
            work.front() = path.front();
            work[prefix].stream_u = path[gather].stream_u;
            work.back() = path.back();
            arc.set(work);
            for (float target_turn : {.42f, .32f}) {
                measure.assign(work.size(), 0.f);
                for (unsigned j = 1; j < work.size(); ++j) {
                    const auto v = work[j].sample.position - work[j - 1].sample.position;
                    const float bend = j + 1 < work.size() ? turning(v, work[j + 1].sample.position - work[j].sample.position) : 0.f;
                    measure[j] = measure[j - 1] + std::max(length(v) / (23.f * mm), bend / target_turn);
                }
                unsigned pre_count = protect_prefix ? gather :
                    std::clamp(unsigned(std::ceil(measure[prefix])), 2u, max_gather_controls);
                const unsigned post_count = std::max(1u, unsigned(std::ceil(measure.back() - measure[prefix])));
                if (pre_count + post_count >= max_curve_controls)
                    continue;
                controls.clear();
                controls.push_back(work.front());
                std::size_t k = 0;
                const auto emit = [&](unsigned first, unsigned end, unsigned count) {
                    for (unsigned i = 1; i < count; ++i) {
                        const float t = std::lerp(measure[first], measure[end], float(i) / count);
                        while (k + 1 < end && measure[k + 1] < t)
                            ++k;
                        const auto fraction = (t - measure[k]) / std::max(1e-8f, measure[k + 1] - measure[k]);
                        controls.push_back(arc.sample_at(work, std::lerp(arc.distance[k], arc.distance[k + 1], fraction), k));
                    }
                    controls.push_back(work[end]);
                    k = end;
                };
                if (protect_prefix) {
                    controls.assign(path.begin(), path.begin() + gather + 1);
                    k = prefix;
                } else {
                    emit(0, prefix, pre_count);
                }
                emit(prefix, unsigned(work.size() - 1), post_count);
                float strain = curve_residual(controls, pre_count, mm);
                if (strain > std::max(1.85f, best + .32f) || !supported(controls, pre_count))
                    continue;
                if (strain > 1.f) {
                    redistribute_residual_chords(pre_count, ribbon);
                    relax_emitted_bends(pre_count, ribbon, true);
                    strain = curve_residual(controls, pre_count, mm);
                    if (!supported(controls, pre_count))
                        continue;
                }
                if (strain + .0001f < best) {
                    best = strain;
                    best_join = pre_count;
                    result.assign(controls.begin(), controls.end());
                }
                if (best <= 1.f)
                    return best_join;
            }
        }
        return best_join;
    }

    // Give the elastic fit room to move on each side of a compressed turn.
    // Extra stations are constrained by the same tube and physical chord
    // limits as the main fit. Unchanged straight spans pay for them at the cap.
    unsigned expand_bending_span(std::span<const DraftPoint> path, unsigned join, bool ribbon,
                                 std::vector<DraftPoint> &output) {
        const unsigned last = unsigned(path.size() - 1);
        std::array<float, max_curve_controls> activity{}, lengths{}, turns{};
        auto position = [&](unsigned j) { return path[j].sample.position; };
        for (unsigned j = 0; j < last; ++j) {
            lengths[j] = length(position(j + 1) - position(j)) / mm;
            if (j)
                turns[j] = turning(position(j) - position(j - 1), position(j + 1) - position(j));
        }
        const auto first = std::max(1u, join - 1);
        const auto ext = [&](unsigned j) { return j >= first ? turns[j] : 0.f; };
        for (unsigned j = 1; j < last; ++j) {
            float demand = turns[j];
            const auto adjacent = lengths[j - 1] + lengths[j];
            if (adjacent <= 12.f && ext(j) + ext(j + 1) > 1.23f)
                demand = std::max(demand, .75f * (ext(j) + ext(j + 1)));
            if (j + 2 <= last && adjacent + lengths[j + 1] <= 15.f && ext(j) + ext(j + 1) + ext(j + 2) > 1.23f)
                demand = std::max(demand, .75f * (ext(j) + ext(j + 1) + ext(j + 2)));
            if (demand > .665f) {
                for (unsigned k = j > 2 ? j - 2 : 0; k < std::min(last, j + 3); ++k)
                    activity[k] = std::max(activity[k], demand / (1.f + .3f * float(std::abs(int(k) - int(j)))));
            }
        }
        const auto before = curve_residual(path, join, mm, false);
        auto best = before;
        unsigned best_join = 0;
        std::vector<DraftPoint> fit;
        const auto max_motion = (ribbon ? 2.6f : 8.2f) * mm;
        for (float spacing : {6.5f, 4.5f, 9.f, 3.15f, 7.75f, 5.5f}) {
            std::array<unsigned, max_curve_controls> additions{};
            std::array<bool, max_curve_controls> omitted{};
            unsigned added = 0, prefix = join;
            for (unsigned j = 0; j < last; ++j) {
                if (activity[j] <= .35f)
                    continue;
                const auto chord = length(position(j + 1) - position(j)) / mm;
                if (chord < 4.4f || (j < join && prefix == max_gather_controls))
                    continue;
                const unsigned extra = std::min(unsigned(std::floor(chord / spacing)), j < join ?
                    std::min(1u, max_gather_controls - prefix) : 3u);
                additions[j] = extra;
                added += extra;
                prefix += j < join ? extra : 0;
            }
            if (!added)
                continue;
            for (unsigned j = join + 1; path.size() + added > max_curve_controls && j < last; ++j) {
                if (activity[j - 1] > 0.f || activity[j] > 0.f || omitted[j - 1])
                    continue;
                const auto p = position(j - 1), q = position(j), r = position(j + 1);
                const auto chord = length(r - p);
                if (chord < 2.1f * mm || chord > 25.9f * mm || turning(q - p, r - q) > .125f ||
                    !barrier_clear(p, r))
                    continue;
                omitted[j] = true;
                --added;
            }
            if (path.size() + added > max_curve_controls)
                continue;
            controls.clear();
            for (unsigned j = 0; j <= last; ++j) {
                if (omitted[j])
                    continue;
                controls.push_back(path[j]);
                for (unsigned k = 1; k <= additions[j]; ++k) {
                    const float t = float(k) / (additions[j] + 1);
                    const auto &a = path[j], &b = path[j + 1];
                    controls.push_back({interpolate(a.sample, b.sample, t), std::lerp(a.radius, b.radius, t),
                        std::lerp(a.volume_depth, b.volume_depth, t), std::lerp(a.stream_u, b.stream_u, t)});
                }
            }
            fit = controls;
            relax_emitted_bends(prefix, ribbon, true);
            const float strain = curve_residual(controls, prefix, mm, false);
            if (strain + .0001f >= best || curve_residual(controls, prefix, mm) >
                    std::max(1.f, 1.05f * curve_residual(path, join, mm)))
                continue;
            bool clear = true;
            for (unsigned j = 1; j < controls.size(); ++j) {
                const auto p = controls[j - 1].sample.position, q = controls[j].sample.position;
                const auto old = fit[j].sample.position;
                if (length(q - old) > max_motion || crosses_part(source, old, q) ||
                    (j > prefix && (length(q - p) < 2.003f * mm || length(q - p) > 26.f * mm))) {
                    clear = false;
                    break;
                }
            }
            if (!clear)
                continue;
            best = strain;
            best_join = prefix;
            output.assign(controls.begin(), controls.end());
            if (best <= 1.f)
                break;
        }
        return best_join;
    }

public:
    CurveRefiner(const SourceAnalysis &a, const GeodesicField &g)
        : source(a), geodesic(g), mm(a.frame.canonical_mm(1.f)) {}

    void resume_bending(std::span<DraftPoint> path, unsigned gather) {
        controls.assign(path.begin(), path.end());
        relax_emitted_bends(gather, false);
        std::copy(controls.begin(), controls.end(), path.begin());
    }

    unsigned recover(std::span<const DraftPoint> path, unsigned join, bool ribbon,
                     std::vector<DraftPoint> &result) {
        controls.assign(path.begin(), path.end());
        float best = curve_residual(path, join, mm);
        const unsigned input_join = join;
        unsigned best_join = 0;
        const float reach = (ribbon ? 2.8f : 9.f) * mm;
        const auto near = [&](Vec3f p, std::span<const DraftPoint> targets, unsigned first) {
            float gap = INFINITY;
            for (unsigned i = first + 1; i < targets.size(); ++i) {
                const auto from = targets[i - 1].sample.position;
                const auto axis = targets[i].sample.position - from;
                const auto t = std::clamp(dot(p - from, axis) / std::max(1e-15f, dot(axis, axis)), 0.f, 1.f);
                gap = std::min(gap, length(p - from - axis * t));
            }
            return gap <= reach;
        };
        for (unsigned pass = 0; pass < 2 && best > 1.f; ++pass) {
            // A local cubic gives the rod room when a neighboring short
            // chord locks a bend. Keep both sides of the authored envelope.
            round_supported_corners(join, ribbon);
            fair_residual_bends(join, true, ribbon);
            redistribute_residual_chords(join, ribbon);
            redistribute_long_strand(join, ribbon);
            relax_emitted_bends(join, ribbon, true);
            const float score = curve_residual(controls, join, mm);
            if (score >= best - .001f)
                break;
            bool supported = true;
            for (unsigned j = join; supported && j < controls.size(); ++j) {
                if (j > join) {
                    const float span = length(controls[j].sample.position - controls[j - 1].sample.position);
                    supported = span >= 2.f * mm && span <= 26.0001f * mm;
                }
                supported &= near(controls[j].sample.position, path, 0u);
            }
            for (const auto &station : path)
                if (supported)
                    supported = near(station.sample.position, controls, 0u);
            if (!supported)
                break;
            result.assign(controls.begin(), controls.end());
            best = score;
            best_join = join;
        }
        if (best > 1.f) {
            if (auto filtered = filter_residual(path, input_join, ribbon, best, result))
                best_join = filtered;
            const auto fit = result.empty() ? path : std::span<const DraftPoint>(result);
            const auto fit_join = result.empty() ? input_join : best_join;
            std::vector<DraftPoint> expanded;
            auto candidate = fit;
            auto candidate_join = fit_join;
            for (unsigned pass = 0; pass < 2 && curve_residual(candidate, candidate_join, mm, false) > 1.f; ++pass) {
                if (const auto expanded_join = expand_bending_span(candidate, candidate_join, ribbon, expanded)) {
                    result.swap(expanded);
                    candidate = result;
                    candidate_join = best_join = expanded_join;
                    expanded.clear();
                } else {
                    break;
                }
            }
        }
        return best_join;
    }

    // sample_cap is shared by the budget allocator with a lower density in
    // large solves. The geometric maximum takes priority over this target.
    unsigned run(const DraftCurve &curve, std::span<const DraftPoint> path, float base_spacing,
                 const CrownDirections &directions, std::vector<DraftPoint> &output, bool preserve_hooks = true) {
        const unsigned gather = std::clamp(curve.scalp_gather_end, 1u, unsigned(path.size() - 2));
        const bool ribbon = curve.stem_routed || length(curve.plume_width_axis) > .5f;
        arc.set(path);
        const float entry = arc.distance[gather], total = arc.distance.back();
        const unsigned pre = std::max(2u, unsigned(std::ceil(entry / (5.5f * mm))));
        const float grid_pitch = total - entry > 7.8f * source.cranial.skull_radius ? 3.58f : 4.5f;
        unsigned post = std::max(1u, unsigned(std::ceil((total - entry) / (grid_pitch * mm))));
        work.clear();
        work.reserve(pre + post + 1);
        std::size_t edge = 0;
        for (unsigned i = 0; i <= pre; ++i)
            work.push_back(arc.sample_at(path, entry * (float(i) / pre), edge));
        for (unsigned i = 1; i <= post; ++i)
            work.push_back(arc.sample_at(path, std::lerp(entry, total, float(i) / post), edge));
        work.front() = path.front();
        work.back() = path.back();
        trim_return(curve, pre, preserve_hooks);
        if (curve.braid_bundle < 0 && curve.updo_region != MTG_UPDO_COIL)
            remove_repeated_stroke(pre, ribbon);
        post = unsigned(work.size() - pre - 1);
        authored = work;
        preserve_return_support = !ribbon && curve.braid_bundle < 0 && curve.updo_region < 0;
        return_reach.assign(work.size(), 0.f);
        if (preserve_return_support)
            return_support_reaches(source, authored, pre, mm, return_reach);
        proposal.resize(work.size());
        comb.assign(work.size(), {});
        if (!ribbon && length(directions.front().direction) > .5f) {
            for (unsigned j = pre; j + 1 < work.size() && j < pre + 18; ++j) {
                if (!crown_station(source, curve, work[j].sample.position))
                    continue;
                const float u = work[j].stream_u;
                unsigned right = 1;
                while (right < directions.size() && length(directions[right].direction) > .5f &&
                       directions[right].station < u)
                    ++right;
                const auto &left = directions[right - 1];
                if (right < directions.size() && length(directions[right].direction) > .5f) {
                    const auto &next = directions[right];
                    const auto t = std::clamp((u - left.station) / std::max(next.station - left.station, 1e-6f), 0.f, 1.f);
                    comb[j] = unit(mix(left.direction, next.direction, t));
                    auto &sample = work[j].sample;
                    sample.outward = unit(mix(sample.outward, unit(mix(left.normal, next.normal, t)), .32f));
                } else if (u <= left.station + .06f) {
                    comb[j] = left.direction;
                    auto &sample = work[j].sample;
                    sample.outward = unit(mix(sample.outward, left.normal, .32f));
                }
            }
        }
        // Integrate the directed reference over each contiguous crown run.
        // Center it on the authored lane so a uniform heading correction
        // can rotate the run without translating the entire sheet.
        comb_target.assign(work.size(), {});
        for (unsigned first = pre; first + 2 < work.size();) {
            if (length(comb[first]) < .5f) {
                ++first;
                continue;
            }
            unsigned last = first;
            while (last + 1 < work.size() && length(comb[last + 1]) > .5f)
                ++last;
            if (last - first >= 2) {
                auto integrated = work[first].sample.position;
                Vec3f drift{};
                for (unsigned j = first + 1; j <= last; ++j) {
                    const auto authored_step = work[j].sample.position - work[j - 1].sample.position;
                    const auto heading = unit(comb[j] + comb[j - 1]);
                    const auto turned = unit(mix(unit(authored_step), heading, .44f));
                    integrated = integrated + turned * length(authored_step);
                    comb_target[j] = integrated - work[j].sample.position;
                    drift = drift + comb_target[j];
                }
                const auto mean = drift * (1.f / float(last - first + 1));
                for (unsigned j = first; j <= last; ++j)
                    comb_target[j] = comb_target[j] - mean;
            }
            first = last + 1;
        }
        // Pre-validate invariant comb targets once instead of re-querying the BVH every Jacobi iteration.
        for (unsigned j = pre; j + 1 < work.size(); ++j) {
            const float mag = length(comb_target[j]);
            if (mag <= .12f * mm)
                continue;
            const auto correction = comb_target[j] * std::min(1.f, 5.f * mm / mag);
            const auto combed = authored[j].sample.position + correction;
            const auto &seat = authored[j].sample;
            if (!crosses_part(source, seat.position, combed) &&
                exterior_edit_supported(source, seat.position, combed, mm, false))
                comb_target[j] = correction;
            else
                comb_target[j] = {};
        }
        // Jacobi relaxation is local to a strand. Arc-length weights avoid
        // dragging a short bend toward the endpoint of a longer adjacent span.
        for (unsigned iteration = 0; iteration < refinement_iterations; ++iteration) {
            for (unsigned j = 1; j + 1 < work.size(); ++j) {
                const auto p = work[j - 1].sample.position;
                const auto q = work[j].sample.position;
                const auto r = work[j + 1].sample.position;
                proposal[j] = q;
                const float l = length(q - p), h = length(r - q);
                if (l + h < 1e-8f)
                    continue;
                const float bend = turning(q - p, r - q);
                const float allowance = j > pre + .78f * post ? .122f : .078f; // radians per mm
                const float density = bend * (2.f * mm / (l + h));
                const float excess = std::clamp((density - .40f * allowance) / allowance, 0.f, 1.f);
                const float stiff = j <= pre + 3 ? .22f : .14f;
                auto target = mix(q, mix(p, r, l / (l + h)), stiff + .64f * excess);
                if (excess > .30f && j > 1 && j + 2 < work.size()) {
                    const auto left = work[j - 2].sample.position;
                    const auto right = work[j + 2].sample.position;
                    const float u = length(p - left) + l, v = length(right - r) + h;
                    target = mix(target, mix(left, right, u / std::max(u + v, 1e-8f)), .46f * excess);
                }
                if (j >= pre && length(comb_target[j]) > .12f * mm) {
                    const auto combed = authored[j].sample.position + comb_target[j];
                    target = mix(target, combed, .56f);
                }
                const float reach = (ribbon ? 2.2f : j <= pre + 2 ? 12.f : 9.5f) * mm;
                const float normal = (ribbon ? 1.65f : j <= pre + 2 ? 7.f : 5.5f) * mm;
                target = limit_motion(target, j, reach, normal);
                if (length(target - q) > .025f * mm && !barrier_clear(q, target))
                    target = q;
                proposal[j] = target;
            }
            // Use alternating sites so both accepted edges see the actual
            // positions of their endpoints. Fixed endpoints include the pin.
            for (unsigned parity = 0; parity != 2; ++parity)
                for (unsigned j = 1 + parity; j + 1 < work.size(); j += 2) {
                    const auto q = proposal[j];
                    auto &current = work[j].sample.position;
                    if (length(q - current) > .025f * mm &&
                        return_supported(q, return_reach[j]) &&
                        barrier_clear(work[j - 1].sample.position, q) &&
                        barrier_clear(q, work[j + 1].sample.position) &&
                        (j <= pre || exterior_edit_supported(source, work[j - 1].sample.position, q, mm)) &&
                        (j < pre || exterior_edit_supported(source, q, work[j + 1].sample.position, mm)))
                        current = q;
                }
        }

        relax_elastic(pre, ribbon);
        fit_bends(pre, ribbon);

        // Redistribute with a physical length/turn metric. Curve-index
        // decimation hides corners and does not bound physical chord lengths.
        arc.set(work);
        measure.assign(work.size(), 0.f);
        for (unsigned j = 1; j < work.size(); ++j) {
            const auto p = work[j - 1].sample.position, q = work[j].sample.position;
            const float angle = j + 1 < work.size() ? turning(q - p, work[j + 1].sample.position - q) : 0.f;
            const float chord = arc.distance[j] - arc.distance[j - 1];
            const bool crown = !ribbon && crown_station(source, curve, p) && j > pre;
            const float bend = std::min(chord / (2.7f * mm), angle / (crown ? .19f : .29f));
            const float curvature = angle / std::max(.1f * mm, chord);
            const float pitch = !ribbon && j > pre && distal_lock_zone(source, p) && curvature > 0.f ?
                std::clamp(std::sqrt(8.f * .70f * mm / curvature), 3.5f * mm, base_spacing) : base_spacing;
            measure[j] = measure[j - 1] + std::max(chord / pitch, bend);
        }
        const unsigned prefix = std::clamp(unsigned(std::ceil(measure[pre])), 2u,
                                           std::min(pre, max_gather_controls));
        const auto minimum = unsigned(std::ceil((arc.distance.back() - arc.distance[pre]) / (24.f * mm)));
        const unsigned suffix = std::clamp(std::max(minimum, unsigned(std::ceil(measure.back() - measure[pre]))),
                                            ribbon ? 15u : 1u, max_curve_controls - prefix - 1);
        sites.clear();
        sites.push_back(0);
        const auto redistribute = [&](unsigned first, unsigned last, unsigned count) {
            unsigned cursor = first;
            for (unsigned i = 1; i < count; ++i) {
                const float wanted = std::lerp(measure[first], measure[last], float(i) / count);
                while (cursor + 1 < last && measure[cursor] < wanted)
                    ++cursor;
                if (cursor > std::max(first + 1, sites.back() + 1) && wanted - measure[cursor - 1] < measure[cursor] - wanted)
                    --cursor;
                if (cursor <= sites.back())
                    continue;
                auto a = work[sites.back()].sample.position;
                auto b = work[cursor].sample.position;
                if (length(b - a) < 2.05f * mm && first >= pre)
                    continue;
                sites.push_back(cursor);
            }
            sites.push_back(last);
        };
        redistribute(0, pre, prefix);
        unsigned join = unsigned(sites.size() - 1);
        redistribute(pre, unsigned(work.size() - 1), suffix);

        // Certify redistributed chords along the relaxed lane. Put controls
        // back on spans with a geometric or barrier witness that needs one.
        for (unsigned j = 1; j < sites.size(); ++j) {
            const auto l = sites[j - 1], r = sites[j];
            const auto p = work[l].sample.position, q = work[r].sample.position;
            const float chord = length(q - p);
            const bool exterior = j > join;
            if (r - l < 2 || sites.size() >= max_curve_controls || (!exterior && join >= max_gather_controls))
                continue;
            float deviation = 0.f;
            unsigned split = 0;
            float split_balance = INFINITY;
            for (unsigned k = l + 1; k < r; ++k) {
                const auto offset = work[k].sample.position - p;
                const float t = std::clamp(dot(offset, q - p) / std::max(chord * chord, 1e-20f), 0.f, 1.f);
                const float gap = length(offset - (q - p) * t);
                const float from = length(offset), to = length(work[k].sample.position - q);
                if (exterior && std::min(from, to) < 2.05f * mm)
                    continue;
                deviation = std::max(deviation, gap);
                const float balance = std::max(from, to) - .5f * gap;
                if (balance < split_balance) {
                    split = k;
                    split_balance = balance;
                }
            }
            const bool curl = exterior && !ribbon && distal_lock_zone(source, p);
            const bool skips_shell = split && exterior && chord > 6.f * mm && deviation > .45f * mm &&
                !fit_span(p, q);
            if (split && ((exterior && chord > 26.f * mm) || !barrier_clear(p, q) || skips_shell ||
                          deviation > (ribbon ? .90f : curl ? 1.12f : 1.65f) * mm)) {
                sites.insert(sites.begin() + j, split);
                join += !exterior;
                --j;
            }
        }
        // The final station is the measured end. Merge a short remnant into
        // the preceding segment instead of stacking controls at the tip.
        for (unsigned j = join + 1; j < sites.size(); ++j) {
            const auto point = [&](unsigned k) { return work[sites[k]].sample.position; };
            if (length(point(j) - point(j - 1)) >= 2.05f * mm)
                continue;
            const unsigned remove = j + 1 == sites.size() ? j - 1 : j;
            if (remove > join && length(point(remove + 1) - point(remove - 1)) <= 26.f * mm &&
                barrier_clear(point(remove - 1), point(remove + 1)))
                sites.erase(sites.begin() + remove), --j;
        }
        bool needs_lattice = false;
        for (unsigned j = 1; j < sites.size() && !needs_lattice; ++j) {
            const auto position = [&](unsigned i) { return work[sites[i]].sample.position; };
            const auto u = position(j) - position(j - 1);
            const float chord = length(u) / mm;
            needs_lattice = j > join && (chord > 26.f || chord < 2.0f ||
                (chord > 7.f && distal_lock_zone(source, position(j - 1)) && !fit_span(position(j - 1), position(j))));
            if (j + 1 < sites.size()) {
                const auto v = position(j + 1) - position(j);
                const auto turn = turning(u, v);
                const float density = j > join + .78f * (sites.size() - 1 - join) ? .122f : .081f;
                needs_lattice |= turn > .70f || (j + 1 >= join && turn > density * .5f * (chord + length(v) / mm));
            }
        }
        if (needs_lattice) {
            auto refined = choose_stations(pre, base_spacing, ribbon);
            if (!refined)
                refined = choose_stations(pre, base_spacing, ribbon, true);
            if (refined)
                join = refined;
            relax_controls(join, ribbon);
        }
        controls.clear();
        for (const auto j : sites)
            controls.push_back(work[j]);
        redistribute_residual_chords(join, ribbon);
        redistribute_long_strand(join, ribbon);
        if (!ribbon) {
            fair_residual_bends(join);
            join = roll_part_launch(curve, join);
        }
        relax_emitted_bends(join, ribbon);
        redistribute_residual_chords(join, ribbon);
        const auto begin = output.size();
        output.insert(output.end(), controls.begin(), controls.end());
        // Keep the handoff's master-u anchor and the authored root-to-tip
        // mapping, including the scalp prefix lifted from the original fiber.
        output[begin].stream_u = 0.f;
        output.back().stream_u = 1.f;
        for (std::size_t j = output.size() - 2; j > begin; --j)
            output[j].stream_u = std::min(output[j].stream_u, std::nextafter(output[j + 1].stream_u, 0.f));
        return join;
    }
};

float curve_residual(std::span<const DraftPoint> path, unsigned join, float mm, bool physical) {
    // The final physical chord subdivision can exceed the fitter's work budget.
    std::array<float, 2 * max_curve_controls> scratch{};
    std::vector<float> overflow;
    if (path.size() > max_curve_controls)
        overflow.resize(2 * path.size());
    auto samples = overflow.empty() ? std::span<float>(scratch) : std::span<float>(overflow);
    auto chords = samples.first(path.size()), angle = samples.subspan(path.size(), path.size());
    float score = 1.f;
    Vec3f previous{};
    const unsigned last = unsigned(path.size() - 1);
    for (unsigned j = 0; j < last; ++j) {
        const auto chord = path[j + 1].sample.position - path[j].sample.position;
        chords[j] = length(chord) / mm;
        angle[j] = j ? turning(previous, chord) : 0.f;
        previous = chord;
        if (j >= join)
            score = std::max({score, chords[j] / 26.f, 2.f / std::max(.001f, chords[j])});
        score = std::max(score, angle[j] / .734f);
    }
    const auto first = std::max(1u, join - 1);
    for (unsigned j = first > 2 ? first - 2 : 1u; j < last; ++j) {
        const bool distal = j >= .78f * last;
        const auto turn = [&](unsigned k) { return k >= first ? angle[k] : 0.f; };
        const float pair = chords[j - 1] + chords[j];
        if (physical && angle[j] > .139626f && j >= first) {
            const float cap = distal ? .139626f : .090757f;
            score = std::max(score, angle[j] / (std::max(.05f, .5f * pair) * cap));
        }
        const float limit = physical ? (distal ? 1.6057f : 1.1868f) : 1.610f;
        if (pair <= 12.f)
            score = std::max(score, (turn(j) + turn(j + 1)) / limit);
        if (j + 2 <= last && pair + chords[j + 1] <= 15.f)
            score = std::max(score, (turn(j) + turn(j + 1) + turn(j + 2)) / limit);
    }
    return score;
}


// Leave room for conversion to float32 world positions and check the gather exit.
constexpr float min_exterior_mm = 2.001f, max_exterior_mm = 25.999f;
constexpr float turn_limit_cos = .744f;

struct SamplingFault {
    unsigned station{};
    float error{};
};
SamplingFault sampling_fault(std::span<const DraftPoint> path, unsigned join, float mm,
                             unsigned first = 0, unsigned last = UINT_MAX) {
    SamplingFault fault;
    Vec3f before{};
    for (unsigned j = std::max(1u, first); j < path.size() && j <= last + (last != UINT_MAX); ++j) {
        const auto step = path[j].sample.position - path[j - 1].sample.position;
        const float chord = length(step) / mm;
        const auto direction = unit(step);
        const auto note = [&](float error) {
            if (error > fault.error)
                fault = {j - 1, error};
        };
        if (j > join)
            note(std::max(chord / max_exterior_mm, min_exterior_mm / std::max(.001f, chord)) - 1.f);
        if (j > std::max(1u, first) && (j > join ||
            (path[j - 2].radius > 0.f && path[j - 1].radius > 0.f && path[j].radius > 0.f)))
            note(2.f * (turn_limit_cos - dot(before, direction)));
        before = direction;
    }
    return fault;
}

DraftPoint blend_control(const DraftPoint &p, const DraftPoint &q, float t) {
    return {interpolate(p.sample, q.sample, t), std::lerp(p.radius, q.radius, t),
            std::lerp(p.volume_depth, q.volume_depth, t), std::lerp(p.stream_u, q.stream_u, t)};
}

// Fair a local neighborhood with fixed entry/exit directions. Additional
// samples resolve tight turns without resampling or shrinking the whole lock.
bool finish_sampling(const SourceAnalysis &a, std::span<const DraftPoint> input, unsigned &join,
                     float mm, std::vector<DraftPoint> &out) {
    out.clear();
    out.push_back(input.front());
    for (unsigned j = 1; j < input.size(); ++j) {
        const auto &p = input[j - 1], &q = input[j];
        const auto chord = length(q.sample.position - p.sample.position);
        const unsigned count = j > join && chord > max_exterior_mm * mm ?
            unsigned(std::ceil(chord / (25.8f * mm))) : 1;
        for (unsigned k = 1; k < count; ++k)
            out.push_back(blend_control(p, q, float(k) / count));
        out.push_back(q);
    }
    unsigned departure = join;
    std::vector<DraftPoint> trial, best;
    for (unsigned pass = 0; pass < 12; ++pass) {
        const auto fault = sampling_fault(out, departure, mm);
        if (fault.error == 0.f) {
            join = departure;
            return true;
        }
        const auto j = fault.station;
        const auto tail = unsigned(out.size() - 1);
        float best_cost = INFINITY;
        unsigned best_join = departure;
        for (unsigned width = 1; width <= 5; ++width) {
            const unsigned lo = j > width ? j - width : 0, hi = std::min(tail, j + width + 1);
            const auto p = out[lo].sample.position, q = out[hi].sample.position;
            const auto direct = unit(q - p);
            const auto entry = lo ? unit(p - out[lo - 1].sample.position) : direct;
            const auto exit = hi < tail ? unit(out[hi + 1].sample.position - q) : direct;
            float arc = 0.f;
            for (unsigned k = lo; k < hi; ++k)
                arc += length(out[k + 1].sample.position - out[k].sample.position);
            const float gap = length(q - p);
            if (gap < .1f * mm)
                continue;
            const auto base = std::max(1u, unsigned(std::ceil(gap / (25.f * mm))));
            for (unsigned edges = base; edges <= std::min(12u, base + 7); ++edges) {
                const auto size = lo + edges + tail - hi + 1;
                if (size < 4 || size > std::max(std::size_t(max_curve_controls), out.size()))
                    continue;
                unsigned next_join = departure;
                if (hi <= departure)
                    next_join = departure - (hi - lo) + edges;
                else if (lo < departure)
                    next_join = std::clamp(lo + unsigned(std::round(float(edges * (departure - lo)) / (hi - lo))), 2u, size - 2);
                if (next_join < 2 || next_join + 1 >= size)
                    continue;
                for (float softness : {.55f, .34f, .19f}) {
                    trial.assign(out.begin(), out.begin() + lo + 1);
                    for (unsigned k = 1; k < edges; ++k) {
                        const float t = float(k) / edges, v = 1.f - t;
                        const float handle = softness * std::min(arc, gap * 1.75f);
                        auto control = blend_control(out[lo], out[hi], t);
                        control.sample.position = p * (v * v * (1.f + 2.f * t)) + q * (t * t * (3.f - 2.f * t)) +
                            (entry * v - exit * t) * (3.f * v * t * handle);
                        trial.push_back(control);
                    }
                    trial.insert(trial.end(), out.begin() + hi, out.end());
                    if (sampling_fault(trial, next_join, mm, lo, lo + edges).error > 0.f)
                        continue;
                    float deviation = 0.f;
                    bool feasible = true;
                    for (unsigned k = lo; k < lo + edges; ++k) {
                        const auto x = trial[k].sample.position, y = trial[k + 1].sample.position;
                        const auto mid = mix(x, y, .5f);
                        if (crosses_cavity(a, x, y) || open_head_edit_blocked(a, mid) || open_head_edit_blocked(a, y)) {
                            feasible = false;
                            break;
                        }
                        float nearest = INFINITY;
                        for (unsigned v = lo; v < hi; ++v) {
                            const auto u = out[v].sample.position, leg = out[v + 1].sample.position - u;
                            const float t = std::clamp(dot(mid - u, leg) / std::max(1e-20f, dot(leg, leg)), 0.f, 1.f);
                            nearest = std::min(nearest, length(mid - (u + leg * t)) / mm);
                        }
                        deviation = std::max(deviation, nearest);
                    }
                    const float cost = deviation + .30f * width + .03f * edges;
                    if (feasible && cost < best_cost && deviation <= 7.f) {
                        best = trial;
                        best_cost = cost;
                        best_join = next_join;
                    }
                }
            }
            if (best_cost < 1.5f)
                break;
        }
        if (!std::isfinite(best_cost))
            break;
        out.swap(best);
        departure = best_join;
    }
    return false;
}

DraftPoint at_stream(std::span<const DraftPoint> path, float u) {
    const auto hi = std::upper_bound(path.begin() + 1, path.end(), u,
        [](float u, const DraftPoint &p) { return u < p.stream_u; });
    const auto j = std::min(std::size_t(hi - path.begin()), path.size() - 1);
    const auto &l = path[j - 1], &r = path[j];
    const float t = std::clamp((u - l.stream_u) / std::max(1e-10f, r.stream_u - l.stream_u), 0.f, 1.f);
    return {interpolate(l.sample, r.sample, t), std::lerp(l.radius, r.radius, t),
            std::lerp(l.volume_depth, r.volume_depth, t), u};
}

// Transfer only the coherent part of a neighboring fit. The six offset
// anchors are local to the authored curve, so this retains its scalp pin,
// terminal location, and position within the lock's cross-section.
bool align_with_sibling(const SourceAnalysis &a, std::span<const DraftPoint> path, unsigned join,
                        std::span<const DraftPoint> sibling, unsigned sibling_join, float mm, bool preserve_launch,
                        std::vector<DraftPoint> &result) {
    const float gather_u = path[join].stream_u;
    const float sibling_u = sibling[sibling_join].stream_u;
    const auto station = [&](float u) {
        return u <= sibling_u ? u * gather_u / std::max(sibling_u, 1e-10f) :
            std::lerp(gather_u, 1.f, (u - sibling_u) / std::max(1.f - sibling_u, 1e-10f));
    };
    const std::array<float, 6> stations{0.f, sibling_u, std::lerp(sibling_u, 1.f, .25f),
                                      std::lerp(sibling_u, 1.f, .50f), std::lerp(sibling_u, 1.f, .75f), 1.f};
    std::array<Vec3f, 6> offsets;
    for (unsigned i = preserve_launch ? 1 : 0; i < stations.size(); ++i) {
        const auto donor = at_stream(sibling, stations[i]);
        const auto own = at_stream(path, station(stations[i]));
        offsets[i] = own.sample.position - donor.sample.position;
        if (length(offsets[i]) > (i == 0 || i == 5 ? 8.f : 12.f) * mm ||
            (i && dot(donor.sample.outward, own.sample.outward) < .23f))
            return false;
    }
    if (preserve_launch && join + sibling.size() - sibling_join > max_curve_controls)
        return false;
    result.assign(path.begin(), path.begin() + (preserve_launch ? join + 1 : 1));
    for (unsigned i = preserve_launch ? sibling_join + 1 : 1; i < sibling.size(); ++i) {
        const auto &sample = sibling[i];
        const auto u = sample.stream_u;
        const auto next = std::upper_bound(stations.begin() + 1, stations.end(), u);
        const auto j = std::min(std::size_t(next - stations.begin()), stations.size() - 1);
        const float t = std::clamp((u - stations[j - 1]) / std::max(1e-10f, stations[j] - stations[j - 1]), 0.f, 1.f);
        auto own = at_stream(path, station(u));
        auto q = sample.sample.position + mix(offsets[j - 1], offsets[j], ease(t));
        if (i + 1 == sibling.size())
            q = path.back().sample.position;
        if (length(q - own.sample.position) > (i < sibling_join ? 8.f : 10.f) * mm ||
            crosses_part(a, q, own.sample.position) || crosses_cavity(a, result.back().sample.position, q) ||
            open_head_edit_blocked(a, q))
            return false;
        if (i > sibling_join && !exterior_edit_supported(a, result.back().sample.position, q, mm))
            return false;
        own.sample.position = q;
        result.push_back(own);
    }
    return true;
}
} // namespace

namespace {
using PostpassClock = std::chrono::steady_clock;
struct RefineDiagnostics {
    double refine_ms{}, clearance_ms{};
    std::uint32_t adjusted{}, trimmed{}, blocked_roots{}, rejected{}, rejected_render{};
    std::uint32_t contact_launches{}, invalid_scalp_pins{}, surviving_scalp_roots{};
};
thread_local RefineDiagnostics refine_diagnostics;

double refine_elapsed(PostpassClock::time_point start) {
    return std::chrono::duration<double, std::milli>(PostpassClock::now() - start).count();
}

struct TubePoint {
    Vec3f center;
    float radius;
};

TubePoint tube_mix(const TubePoint &a, const TubePoint &b, float t) {
    return {mix(a.center, b.center, t), std::lerp(a.radius, b.radius, t)};
}

using TubeSpan = std::array<TubePoint, 4>;

TubeSpan spline_span(std::span<const DraftPoint> path, unsigned span) {
    // Blossom the endpoint-clamped, uniform order-4 B-spline used for the
    // Blender curves. The same positive weights interpolate point radii.
    TubeSpan controls, bezier;
    for (unsigned j = 0; j < 4; ++j)
        controls[j] = {path[span + j].sample.position, path[span + j].radius};
    const auto knot = [last = int(path.size()) - 3](int i) { return std::clamp(i - 3, 0, last); };
    for (int end = 0; end < 4; ++end) {
        auto work = controls;
        for (int r = 1; r < 4; ++r) {
            const int u = int(span) + (r > 3 - end);
            for (int j = 3; j >= r; --j) {
                const int k = int(span) + j;
                const auto lo = knot(k), hi = knot(k + 4 - r);
                work[j] = tube_mix(work[j - 1], work[j], float(u - lo) / float(hi - lo));
            }
        }
        bezier[end] = work.back();
    }
    return bezier;
}

struct SpanContact {
    Vec3f offset{};
    float station{};
};

// The convex hull of the position/radius control pairs bounds the entire
// swept tube. A clear enclosing ball certifies the interval; subdivision
// tightens the bound near the head without relying on fixed sample spacing.
bool certify_span(const SourceAnalysis &a, const TubeSpan &span, float padding,
                  float from, float to, unsigned depth, SpanContact &contact) {
    const auto ab = tube_mix(span[0], span[1], .5f), bc = tube_mix(span[1], span[2], .5f),
               cd = tube_mix(span[2], span[3], .5f);
    const auto left = tube_mix(ab, bc, .5f), right = tube_mix(bc, cd, .5f);
    const auto middle = tube_mix(left, right, .5f);
    float extent = 0.f;
    for (const auto &point : span)
        extent = std::max(extent, length(point.center - middle.center) + point.radius);
    const auto status = test_explicit_head_band(a, middle.center, extent + padding, middle.radius + padding);
    if (status == HeadBandStatus::clear)
        return true;
    const float station = (from + to) * .5f;
    if (depth == 0 || status == HeadBandStatus::inside_or_touching) {
        const float radius = depth == 0 ? extent : middle.radius;
        contact = {head_clearance_offset(a, middle.center, radius + 4.f * padding), station};
        return false;
    }
    return certify_span(a, {span[0], ab, left, middle}, padding, from, station, depth - 1, contact) &&
           certify_span(a, {middle, right, cd, span[3]}, padding, station, to, depth - 1, contact);
}

enum class TubeClearance { clear, adjusted, trimmed, blocked_pin, no_clear_prefix };

TubeClearance clear_curve_tube(const SourceAnalysis &a, const SolveOptions &o, std::span<DraftPoint> path,
                               std::vector<Vec3f> &offsets, std::vector<unsigned> &votes, unsigned &kept) {
    const float mm = a.frame.canonical_mm(1.f);
    // Leave room for recomputing point zero from world-space float scalp
    // vertices and for interpolation in Blender after the native solve.
    const float padding = .055f * mm;
    if (!explicit_head_clear(a, path.front().sample.position, path.front().radius + padding))
        return TubeClearance::blocked_pin;
    const float settle = std::max(o.head_clearance_mm, .35f) * mm;
    for (unsigned pass = 0; pass <= 12; ++pass) {
        offsets.assign(path.size(), {});
        votes.assign(path.size(), 0);
        bool clear = true;
        for (unsigned i = 0; i + 3 < path.size(); ++i) {
            SpanContact contact;
            if (certify_span(a, spline_span(path, i), padding, 0.f, 1.f, 9, contact))
                continue;
            clear = false;
            const float mag = length(contact.offset);
            if (mag <= 0.f)
                continue;
            auto move = contact.offset * (1.f + settle / mag);
            if (i == 0) {
                // The root's basis weight is (1-t)^3 on the first span.
                const float t = 1.f - contact.station;
                move = move * (1.f / std::max(.12f, 1.f - t * t * t));
            }
            for (unsigned j = std::max(1u, i); j <= i + 3; ++j) {
                offsets[j] = offsets[j] + move;
                ++votes[j];
            }
        }
        if (clear)
            return pass ? TubeClearance::adjusted : TubeClearance::clear;
        if (pass == 12)
            break;
        for (unsigned j = 1; j < path.size(); ++j)
            if (votes[j])
                offsets[j] = offsets[j] * (1.f / votes[j]);
        for (unsigned j = 1; j < path.size(); ++j) {
            auto move = offsets[j];
            if (!votes[j])
                move = (offsets[j - 1] + offsets[std::min<unsigned>(j + 1, unsigned(path.size() - 1))]) * .35f;
            path[j].sample.position = path[j].sample.position + move;
        }
    }
    // Adjacent contact corrections can cancel where the head crosses a lock.
    // Resolve the remaining contacts sequentially and check them again.
    for (unsigned sweep = 0; sweep < 10; ++sweep) {
        bool clear = true;
        for (unsigned span = 0; span + 3 < path.size(); ++span) {
            SpanContact contact;
            if (certify_span(a, spline_span(path, span), padding, 0.f, 1.f, 9, contact))
                continue;
            clear = false;
            const float distance = length(contact.offset);
            if (distance <= 0.f)
                continue;
            const auto shift = contact.offset * (1.f + settle / distance);
            for (unsigned j = std::max(1u, span); j <= span + 3; ++j)
                path[j].sample.position = path[j].sample.position + shift;
        }
        if (clear)
            return TubeClearance::adjusted;
    }

    // Keep the longest safe prefix when the distal geometry cannot be seated.
    // Removing a tail changes the final knot spans, so certify the clamped
    // prefix again before using it. Point zero stays at its original pin.
    const float tip_radius = path.back().radius;
    for (unsigned size = unsigned(path.size()) - 1; size >= 4; --size) {
        auto prefix = path.first(size);
        prefix.back().radius = std::min(prefix.back().radius, tip_radius);
        bool clear = true;
        for (unsigned span = 0; span + 3 < size; ++span) {
            SpanContact contact;
            if (!certify_span(a, spline_span(prefix, span), padding, 0.f, 1.f, 9, contact)) {
                clear = false;
                break;
            }
        }
        if (clear) {
            kept = size;
            prefix.back().stream_u = 1.f;
            return TubeClearance::trimmed;
        }
    }
    return TubeClearance::no_clear_prefix;
}

// Only the launch needs a face-filtered query. The ordinary sheet queries
// use the solver BVHs, including the full radius at nonlocal triangles.
struct LaunchPatch {
    SurfaceHit seat;
    std::vector<FaceId> faces;
    float seating_tolerance{};
    bool active() const { return seat.ref.face >= 0; }
};

float ball_box_gap2(Vec3f p, const Aabb &b) {
    const auto x = std::max({0.f, b.min.x - p.x, p.x - b.max.x});
    const auto y = std::max({0.f, b.min.y - p.y, p.y - b.max.y});
    const auto z = std::max({0.f, b.min.z - p.z, p.z - b.max.z});
    return x*x + y*y + z*z;
}

template <class Visit>
bool any_face_near(const TriangleBvh &bvh, Vec3f p, float radius, Visit visit) {
    if (bvh.nodes.empty())
        return false;
    const auto radius2 = radius * radius;
    std::array<std::uint32_t, 64> stack{0};
    unsigned size = 1;
    while (size) {
        const auto &node = bvh.nodes[stack[--size]];
        if (ball_box_gap2(p, node.bounds) > radius2)
            continue;
        if (node.count) {
            for (auto i = node.first; i < node.first + node.count; ++i)
                if (visit(bvh.primitives[i]))
                    return true;
        } else {
            stack[size++] = node.first;
            stack[size++] = node.first + 1;
        }
    }
    return false;
}

Vec3f face_normal(const CanonicalMesh &mesh, FaceId id) {
    const auto &t = mesh.triangles[id];
    return unit(cross(mesh.vertices[t[1]] - mesh.vertices[t[0]], mesh.vertices[t[2]] - mesh.vertices[t[0]]));
}

bool face_touches_ball(const CanonicalMesh &mesh, FaceId id, Vec3f center, float radius) {
    const auto &t = mesh.triangles[id];
    const std::array p{mesh.vertices[t[0]], mesh.vertices[t[1]], mesh.vertices[t[2]]};
    const auto n = face_normal(mesh, id);
    if (std::abs(local_sheet_side(center, p[0], n)) > radius)
        return false;
    bool interior = true;
    for (int k = 0; k < 3; ++k) {
        const auto edge = p[(k + 1) % 3] - p[k];
        const auto rel = center - p[k];
        const auto foot = rel - edge * std::clamp(dot(rel, edge) / dot(edge, edge), 0.f, 1.f);
        if (dot(foot, foot) <= radius * radius)
            return true;
        interior &= dot(cross(edge, rel), n) >= 0.f;
    }
    return interior;
}

bool shares_sheet_edge(const CanonicalMesh &mesh, FaceId a, FaceId b, bool split_uv_seams) {
    // The scalp chart duplicates geometric vertices at UV seams. Require an
    // oppositely directed edge, even when its endpoints have different IDs.
    const auto same_vertex = [&](VertexId a, VertexId b) {
        if (a == b)
            return true;
        if (!split_uv_seams)
            return false;
        const auto p = mesh.vertices[a], q = mesh.vertices[b];
        return p.x == q.x && p.y == q.y && p.z == q.z;
    };
    const auto &u = mesh.triangles[a], &v = mesh.triangles[b];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            if (same_vertex(u[i], v[(j + 1) % 3]) && same_vertex(u[(i + 1) % 3], v[j]))
                return true;
    return false;
}

LaunchPatch make_launch_patch(const CanonicalMesh &mesh, const TriangleBvh &bvh, const SurfaceHit &seat,
                              Vec3f root, float reach, float seating_tolerance, const ScalpSurface *scalp = nullptr) {
    LaunchPatch patch{seat, {seat.ref.face}, seating_tolerance};
    std::vector<FaceId> candidates;
    any_face_near(bvh, root, reach, [&](FaceId face) {
        if (face != seat.ref.face && (!scalp || scalp->face_binding[face].island ==
                                              scalp->face_binding[seat.ref.face].island) &&
            face_touches_ball(mesh, face, root, reach) && dot(face_normal(mesh, face), seat.normal) >= .75f)
            candidates.push_back(face);
        return false;
    });
    if (scalp) {
        // Chart vertex IDs may be split at a UV seam.
        for (std::size_t next = 0; next < patch.faces.size() && !candidates.empty(); ++next) {
            const auto face = patch.faces[next];
            const auto disconnected = std::remove_if(candidates.begin(), candidates.end(), [&](FaceId neighbor) {
                if (!shares_sheet_edge(mesh, face, neighbor, true))
                    return false;
                patch.faces.push_back(neighbor);
                return true;
            });
            candidates.erase(disconnected, candidates.end());
        }
    } else {
        // Index edges once instead of scanning the dense local head patch per face.
        const auto edge_key = [](VertexId a, VertexId b) {
            return (std::uint64_t(a) << 32) | std::uint32_t(b);
        };
        struct Edge {
            std::uint64_t key;
            std::size_t candidate;
        };
        std::vector<Edge> edges;
        edges.reserve(3 * candidates.size());
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            const auto &t = mesh.triangles[candidates[i]];
            for (unsigned k = 0; k < 3; ++k)
                edges.push_back({edge_key(t[k], t[(k + 1) % 3]), i});
        }
        std::sort(edges.begin(), edges.end(), [](const Edge &a, const Edge &b) { return a.key < b.key; });
        for (std::size_t next = 0; next < patch.faces.size(); ++next) {
            const auto &t = mesh.triangles[patch.faces[next]];
            for (unsigned k = 0; k < 3; ++k) {
                const auto key = edge_key(t[(k + 1) % 3], t[k]);
                const auto edge = std::lower_bound(edges.begin(), edges.end(), key,
                    [](const Edge &entry, std::uint64_t target) { return entry.key < target; });
                if (edge == edges.end() || edge->key != key ||
                    (edge + 1 != edges.end() && (edge + 1)->key == key))
                    continue;
                auto &face = candidates[edge->candidate];
                if (face != invalid_id) {
                    patch.faces.push_back(face);
                    face = invalid_id;
                }
            }
        }
    }
    std::sort(patch.faces.begin(), patch.faces.end());
    return patch;
}

struct LaunchChecks {
    LaunchPatch scalp, head;
    Vec3f root;
    float length{}, padding{};
    ComponentId island{invalid_id};
};

struct LaunchState {
    bool scalp_departed{}, head_departed{};
    float travel{};
};

Vec2f inferred_neck_radii(const NeckFit &neck, float z, float extent) {
    const auto depth = neck.z_top - neck.z_bottom;
    const float lo = std::clamp((z - extent - neck.z_bottom) / depth, 0.f, 1.f);
    const float hi = std::clamp((z + extent - neck.z_bottom) / depth, 0.f, 1.f);
    const auto max_radius = [&](float bottom, float top) {
        return std::max(std::lerp(bottom, top, lo), std::lerp(bottom, top, hi));
    };
    return {max_radius(neck.bottom_radii_xy.x, neck.top_radii_xy.x),
            max_radius(neck.bottom_radii_xy.y, neck.top_radii_xy.y)};
}

bool clears_inferred_volume(const SourceAnalysis &a, Vec3f p, float extent) {
    const auto &fit = a.cranial;
    const auto d = p - fit.head_center;
    const auto r = fit.head_radii;
    const auto minimum_radius = std::min({r.x, r.y, r.z});
    // (||diag(1/r) d|| - 1) * min(r) is a lower bound on the outside distance.
    if ((length({d.x / r.x, d.y / r.y, d.z / r.z}) - 1.f) * minimum_radius <= extent)
        return false;
    if (!fit.neck || p.z - extent > fit.neck->z_top || p.z + extent < fit.neck->z_bottom)
        return true;
    const auto &neck = *fit.neck;
    const auto rxy = inferred_neck_radii(neck, p.z, extent);
    const auto radial = std::hypot((p.x - neck.center_xy.x) / rxy.x, (p.y - neck.center_xy.y) / rxy.y);
    return (radial - 1.f) * std::min(rxy.x, rxy.y) > extent;
}

bool outward_interval(const TubeSpan &span, Vec3f normal) {
    // Bernstein derivative controls bound the signed derivative everywhere.
    for (unsigned i = 1; i < span.size(); ++i)
        if (dot(span[i].center - span[i - 1].center, normal) <
            std::max(0.f, span[i].radius - span[i - 1].radius))
            return false;
    return dot(span.back().center - span.front().center, normal) > 0.f;
}

bool clears_other_faces(const CanonicalMesh &mesh, const TriangleBvh &bvh, const LaunchPatch &patch,
                        const LaunchChecks &checks, const TubeSpan &span, Vec3f center, float extent,
                        bool allow_contact) {
    if (!patch.active())
        return false;
    if (allow_contact && (local_sheet_side(span.front().center, patch.seat.position, patch.seat.normal) <
                           -patch.seating_tolerance || !outward_interval(span, patch.seat.normal)))
        return false;
    return !any_face_near(bvh, center, extent, [&](FaceId face) {
        if (!face_touches_ball(mesh, face, center, extent))
            return false;
        if (!std::binary_search(patch.faces.begin(), patch.faces.end(), face))
            return true;
        const auto normal = face_normal(mesh, face);
        const auto vertex = mesh.vertices[mesh.triangles[face][0]];
        const auto separated = std::all_of(span.begin(), span.end(), [&](const TubePoint &p) {
            return local_sheet_side(p.center, vertex, normal) > p.radius + checks.padding;
        });
        // The actual seat bounds burial. Neighboring tangent planes can lie
        // above that seat on a convex surface. Each touched face still needs
        // outward tube motion during launch or full-radius separation later.
        return !separated && (!allow_contact || !outward_interval(span, normal));
    });
}

std::pair<TubeSpan, TubeSpan> split_tube(const TubeSpan &span) {
    const auto a = tube_mix(span[0], span[1], .5f), b = tube_mix(span[1], span[2], .5f),
               c = tube_mix(span[2], span[3], .5f);
    const auto l = tube_mix(a, b, .5f), r = tube_mix(b, c, .5f), middle = tube_mix(l, r, .5f);
    return {{span[0], a, l, middle}, {middle, r, c, span[3]}};
}

bool clears_inferred_or_authored(const SourceAnalysis &a, const LaunchChecks &checks, Vec3f center, float extent) {
    if ((a.explicit_head && a.explicit_head->closed_oriented) || clears_inferred_volume(a, center, extent))
        return true;
    // A nearby measured sheet supersedes the approximate fit on its exterior
    // side. Away from the sheet, keep the inferred skull and finite neck.
    if (checks.scalp.active()) {
        const auto collar = .12f * a.cranial.skull_radius;
        if (extent < collar) {
            const auto hit = project_explicit_scalp(a.scalp, center, collar - extent,
                {checks.island, checks.scalp.seat.normal, .35f, 0.f});
            if (hit && hit->signed_side > extent)
                return true;
        }
    }
    if (a.explicit_head) {
        const auto collar = .08f * a.cranial.skull_radius;
        if (extent < collar) {
            const auto hit = project_open_head(a, center, collar - extent);
            if (hit && open_head_normal_supported(a, *hit) && local_sheet_side(center, hit->position, hit->normal) > extent)
                return true;
        }
    }
    return false;
}

struct AuthoredContact {
    Vec3f center{};
    float station{}, radius{};
    bool scalp{}, head{}, inferred{}, scalp_launch_pending{}, head_launch_pending{};
};

bool certify_authored_span(const SourceAnalysis &a, const LaunchChecks &checks, LaunchState &state,
                           const TubeSpan &span, unsigned depth, float from, float to, AuthoredContact *contact) {
    const auto [first, last] = split_tube(span);
    const auto middle = first.back();
    const auto center = middle.center;
    const auto radius = middle.radius + checks.padding;
    const auto station = (from + to) * .5f;
    float extent = radius;
    for (const auto &control : span)
        extent = std::max(extent, length(control.center - center) + control.radius + checks.padding);
    const bool scalp_clear = !explicit_scalp_sheet_intersects(a.scalp, center, center, extent) ||
        (state.scalp_departed && clears_other_faces(a.scalp.mesh, a.scalp.bvh, checks.scalp,
                                                    checks, span, center, extent, false));
    const bool closed_head = a.explicit_head && a.explicit_head->closed_oriented;
    const auto head_band = closed_head ? test_explicit_head_band(a, center, extent, radius) : HeadBandStatus::clear;
    const bool head_clear = (closed_head ? head_band == HeadBandStatus::clear
        : !open_head_sheet_intersects(a, center, center, extent)) ||
        (state.head_departed && checks.head.active() &&
         (!closed_head || explicit_head_clear(a, center, 0.f)) &&
         clears_other_faces(a.explicit_head->mesh, a.explicit_head->bvh, checks.head,
                            checks, span, center, extent, false));
    const bool scalp_pending = checks.scalp.active() && !state.scalp_departed;
    const bool head_pending = checks.head.active() && !state.head_departed;
    const auto arc_bound = length(span[1].center - span[0].center) +
                           length(span[2].center - span[1].center) + length(span[3].center - span[2].center);
    const bool in_launch_range = (scalp_pending || head_pending) && state.travel + arc_bound <= checks.length;
    const bool scalp_launch = !scalp_clear && scalp_pending && in_launch_range &&
        clears_other_faces(a.scalp.mesh, a.scalp.bvh, checks.scalp, checks, span, center, extent, true);
    const bool head_launch = !head_clear && head_pending && in_launch_range &&
        clears_other_faces(a.explicit_head->mesh, a.explicit_head->bvh, checks.head, checks, span, center, extent, true);
    const bool inferred_clear = scalp_launch || head_launch || clears_inferred_or_authored(a, checks, center, extent);
    if ((scalp_clear || scalp_launch) && (head_clear || head_launch) && inferred_clear) {
        const auto end = span.back();
        const auto end_radius = end.radius + checks.padding;
        const bool scalp_exit = scalp_launch && !explicit_scalp_sheet_intersects(a.scalp, end.center, end.center, end_radius);
        const bool head_exit = head_launch && explicit_head_clear(a, end.center, end_radius);
        // Split if an endpoint or midpoint first clears the actual tube. The
        // next interval then uses ordinary clearance, including these faces.
        const bool scalp_mid_exit = depth && scalp_launch && !scalp_exit &&
            !explicit_scalp_sheet_intersects(a.scalp, center, center, radius);
        const bool head_mid_exit = depth && head_launch && !head_exit &&
            (closed_head ? head_band != HeadBandStatus::inside_or_touching :
             !open_head_sheet_intersects(a, center, center, radius));
        if (!depth || !(scalp_exit || head_exit || scalp_mid_exit || head_mid_exit)) {
            state.scalp_departed |= scalp_clear || scalp_exit;
            state.head_departed |= head_clear || head_exit;
            state.travel += arc_bound;
            return true;
        }
    }

    // Away from launch, an actual midpoint collision can stop subdivision
    // early. Use this witness for correction rather than the larger hull ball.
    if (!scalp_pending && !head_pending) {
        const bool head_hit = !head_clear && (closed_head ? head_band == HeadBandStatus::inside_or_touching :
            (depth <= 7 && open_head_sheet_intersects(a, center, center, radius)));
        const bool scalp_hit = !scalp_clear && depth <= 7 && explicit_scalp_sheet_intersects(a.scalp, center, center, radius);
        const bool inferred_hit = !inferred_clear && depth <= 7 && !clears_inferred_or_authored(a, checks, center, radius);
        if (head_hit || scalp_hit || inferred_hit) {
            if (contact)
                *contact = {center, station, radius, scalp_hit, head_hit, inferred_hit};
            return false;
        }
    }
    if (!depth) {
        if (contact)
            *contact = {center, station, extent, !scalp_clear && !scalp_launch, !head_clear && !head_launch,
                        !inferred_clear, scalp_pending, head_pending};
        return false;
    }
    return certify_authored_span(a, checks, state, first, depth - 1, from, station, contact) &&
           certify_authored_span(a, checks, state, last, depth - 1, station, to, contact);
}

Vec3f sheet_clearance_offset(Vec3f point, Vec3f seat, Vec3f normal, float margin) {
    const auto delta = point - seat;
    const auto distance = length(delta);
    if (dot(delta, normal) < 0.f)
        return normal * margin - delta;
    return (distance > 1e-7f ? delta * (1.f / distance) : normal) * std::max(0.f, margin - distance);
}

Vec3f inferred_clearance_offset(const SourceAnalysis &a, Vec3f point, float margin, Vec3f outward) {
    const auto radial_offset = [margin](Vec3f delta, Vec3f r, Vec3f fallback) {
        const auto scaled_length = [r](Vec3f v) { return length({v.x / r.x, v.y / r.y, v.z / r.z}); };
        const auto current = scaled_length(delta);
        const auto target = 1.f + margin / std::min({r.x, r.y, r.z});
        if (current > 1e-6f)
            return delta * std::max(0.f, target / current - 1.f);
        const auto direction = length(fallback) > 1e-6f ? fallback : Vec3f{0.f, 0.f, 1.f};
        return direction * (target / scaled_length(direction)) - delta;
    };
    const auto &fit = a.cranial;
    const auto skull = radial_offset(point - fit.head_center, fit.head_radii, outward);
    const auto p = point + skull;
    if (!fit.neck || p.z - margin > fit.neck->z_top || p.z + margin < fit.neck->z_bottom)
        return skull;
    const auto &neck = *fit.neck;
    const auto r = inferred_neck_radii(neck, p.z, margin);
    auto lateral = Vec3f{outward.x, outward.y, 0.f};
    if (length(lateral) <= 1e-6f)
        lateral = {1.f, 0.f, 0.f};
    return skull + radial_offset({p.x - neck.center_xy.x, p.y - neck.center_xy.y, 0.f},
                                  {r.x, r.y, std::max(r.x, r.y)}, lateral);
}

Vec3f authored_clearance_offset(const SourceAnalysis &a, const AuthoredContact &contact, float settle,
                                float reach, Vec3f outward, Vec3f before) {
    const auto point = contact.center;
    const auto margin = contact.radius + settle;
    Vec3f move{};
    const auto propose = [&](Vec3f offset) {
        if (dot(offset, offset) > dot(move, move))
            move = offset;
    };
    if (contact.head) {
        if (a.explicit_head->closed_oriented) {
            propose(head_clearance_offset(a, point, margin));
        } else if (const auto hit = project_open_head(a, point, reach)) {
            // An open bust has no global inside. Prefer the known outward
            // side of a reliable face, otherwise the incoming curve's side.
            auto normal = hit->normal;
            if (!open_head_normal_supported(a, *hit) && dot(before - hit->position, normal) < 0.f)
                normal = normal * -1.f;
            propose(sheet_clearance_offset(point, hit->position, normal, margin));
        }
    }
    if (contact.scalp) {
        const auto hit = project_explicit_scalp(a.scalp, point, reach,
            {invalid_id, {}, -1.f, std::numeric_limits<float>::infinity(), false});
        if (hit)
            propose(sheet_clearance_offset(point, hit->position, hit->normal, margin));
    }
    if (contact.inferred)
        propose(inferred_clearance_offset(a, point, margin, outward));
    return move;
}

struct AuthoredClearance {
    TubeClearance result;
    bool invalid_pin{}, head_launch{};
};

AuthoredClearance clear_authored_tube(const SourceAnalysis &a, const DraftCurve &curve,
                                      std::span<DraftPoint> path, std::vector<Vec3f> &offsets,
                                      std::vector<unsigned> &votes, unsigned &kept) {
    const float mm = a.frame.canonical_mm(1.f), scene_mm = a.frame.scene_mm(1.f);
    LaunchChecks checks;
    checks.padding = .055f * mm;
    const auto gauge = path.front().radius + checks.padding;
    const auto pin_tolerance = std::min(.06f * scene_mm, .25f * gauge);
    checks.root = path.front().sample.position;
    float head_patch_reach = 0.f;
    if (a.scalp.is_explicit) {
        const auto face = curve.pin.triangle;
        const auto w = curve.pin.barycentric;
        const auto &scalp = a.scalp;
        if (face < 0 || std::size_t(face) >= scalp.face_binding.size() || !(w.x >= 0.f && w.y >= 0.f && w.z >= 0.f) ||
            std::abs(w.x + w.y + w.z - 1.f) > 1e-6f)
            return {TubeClearance::blocked_pin, true};
        checks.island = scalp.face_binding[face].island;
        checks.root = scalp_pin_position(scalp, curve.pin);
        const auto normal = face_normal(scalp.mesh, face);
        const auto verified = project_explicit_scalp(scalp, checks.root, .12f * mm,
            {checks.island, normal, .65f, pin_tolerance});
        if (!verified || verified->distance > .01f * mm)
            return {TubeClearance::blocked_pin, true};
        path.front().sample.position = checks.root;
        path.front().sample.outward = normal;
        const auto chord = length(path[1].sample.position - checks.root);
        checks.length = std::max(4.f * gauge, std::clamp(chord + gauge, 5.f * scene_mm, 7.f * scene_mm));
        checks.scalp = make_launch_patch(scalp.mesh, scalp.bvh, {{face, w}, checks.root, normal, 0.f},
                                         checks.root, checks.length + gauge, pin_tolerance, &scalp);
        if (!explicit_head_clear(a, checks.root, gauge)) {
            const auto &head = *a.explicit_head;
            // Asset fitting error is measured in scene units. Keep the scalp
            // pin check at its smaller numerical tolerance.
            const auto seating = head.closed_oriented ? std::max(2.2f * scene_mm, 2.5f * gauge) : pin_tolerance;
            const auto local = local_head_contact(a, curve.pin, seating + gauge, .70f);
            if (!local || (local->distance > seating && local->distance > gauge) ||
                local_sheet_side(checks.root, local->position, local->normal) < -seating)
                return {TubeClearance::blocked_pin};
            head_patch_reach = std::min(checks.length + gauge,
                std::max(2.5f * scene_mm + gauge, local->distance + 2.f * gauge));
            checks.head = make_launch_patch(head.mesh, head.bvh, *local, checks.root, head_patch_reach, seating);
        }
    } else if (!explicit_head_clear(a, checks.root, gauge)) {
        return {TubeClearance::blocked_pin};
    }

    const auto root_clear = [&](const CanonicalMesh &mesh, const TriangleBvh &bvh, const LaunchPatch &patch) {
        return !any_face_near(bvh, checks.root, gauge, [&](FaceId face) {
            return !std::binary_search(patch.faces.begin(), patch.faces.end(), face) &&
                   face_touches_ball(mesh, face, checks.root, gauge);
        });
    };
    if ((checks.scalp.active() && !root_clear(a.scalp.mesh, a.scalp.bvh, checks.scalp)) ||
        (checks.head.active() && !root_clear(a.explicit_head->mesh, a.explicit_head->bvh, checks.head)))
        return {TubeClearance::blocked_pin};

    const auto launch_normal = checks.scalp.active()
        ? unit(checks.scalp.seat.normal + (checks.head.active() ? checks.head.seat.normal : Vec3f{}))
        : path.front().sample.outward;
    const auto lift_launch = [&](const AuthoredContact &contact, unsigned pass) {
        const auto first = path[1].sample.position;
        const auto target = 1.45f * gauge + std::min(.75f, .2f * pass) * scene_mm;
        float shift = 0.f;
        const auto lift = [&](const LaunchPatch &patch) {
            const auto side = local_sheet_side(first, patch.seat.position, patch.seat.normal);
            shift = std::max(shift, (target - side) / dot(launch_normal, patch.seat.normal));
        };
        if (contact.scalp_launch_pending)
            lift(checks.scalp);
        if (contact.head_launch_pending)
            lift(checks.head);
        return launch_normal * shift;
    };

    // Collect one contact per affected span. The prefix must be certified in
    // order until both launches are over. After that, shaft spans are independent.
    constexpr unsigned max_passes = 6;
    const auto settle = std::max(3.f * checks.padding, .22f * scene_mm);
    const auto step_limit = std::max(3.f * scene_mm, 2.f * gauge);
    bool adjusted = false;
    for (unsigned pass = 0; pass <= max_passes; ++pass) {
        LaunchState state;
        bool clear = true, any_move = false, expanded = false;
        for (unsigned i = 0; i + 3 < path.size(); ++i) {
            AuthoredContact contact;
            const auto span = spline_span(path, i);
            if (certify_authored_span(a, checks, state, span, 11, 0.f, 1.f, &contact))
                continue;
            clear = false;
            if (pass == max_passes)
                break;
            const bool launch_pending = contact.scalp_launch_pending || contact.head_launch_pending;
            const auto launch_move = launch_pending ? lift_launch(contact, pass) : Vec3f{};
            const bool lifting = dot(launch_move, launch_move) > 0.f;
            if (contact.head_launch_pending && contact.head && head_patch_reach < checks.length + gauge &&
                length(contact.center - checks.root) + contact.radius > head_patch_reach) {
                const auto &head = *a.explicit_head;
                head_patch_reach = checks.length + gauge;
                checks.head = make_launch_patch(head.mesh, head.bvh, checks.head.seat, checks.root,
                                                head_patch_reach, checks.head.seating_tolerance);
                expanded = true;
                if (!lifting)
                    break;
            }
            const auto outward = path[i + 1].sample.outward;
            auto move = lifting ? launch_move : authored_clearance_offset(a, contact, settle,
                std::max(2.5f * scene_mm, contact.radius + settle), outward, span.front().center);
            if (!lifting && i == 0) {
                const auto u = 1.f - contact.station;
                move = move * (1.f / std::max(.16f, 1.f - u * u * u));
            }
            const auto distance = length(move);
            if (distance > 0.f) {
                move = move * std::min(1.f, step_limit / distance);
                if (!any_move) {
                    offsets.assign(path.size(), {});
                    votes.assign(path.size(), 0);
                    any_move = true;
                }
                if (lifting) {
                    // Lift the first free control and feather that correction
                    // into the next two. Keep the pin and its radius immutable.
                    constexpr std::array feather{1.f, .65f, .30f};
                    for (unsigned j = 1; j <= feather.size(); ++j) {
                        offsets[j] = offsets[j] + move * feather[j - 1];
                        ++votes[j];
                    }
                } else {
                    for (unsigned j = std::max(1u, i); j <= i + 3; ++j) {
                        offsets[j] = offsets[j] + move;
                        ++votes[j];
                    }
                }
            }
            if (launch_pending)
                break;
        }
        if (clear) {
            const bool scalp_pending = checks.scalp.active() && !state.scalp_departed;
            const bool head_pending = checks.head.active() && !state.head_departed;
            if (!scalp_pending && !head_pending)
                return {adjusted ? TubeClearance::adjusted : TubeClearance::clear, false, checks.head.active()};
            if (pass == max_passes)
                break;
            // A short fiber can satisfy the launch conditions to its tip and
            // still fail to emerge. Use the tip as the departure witness.
            const auto &tip = path.back();
            const AuthoredContact contact{tip.sample.position, 1.f, tip.radius + checks.padding,
                                          scalp_pending, head_pending};
            const auto move = authored_clearance_offset(a, contact, settle,
                std::max(2.5f * scene_mm, contact.radius + settle), launch_normal, checks.root);
            const auto distance = length(move);
            if (distance > 0.f) {
                const auto shift = move * std::min(1.f, step_limit / distance);
                for (unsigned j = 1; j < path.size(); ++j)
                    path[j].sample.position = path[j].sample.position + shift * (float(j) / float(path.size() - 1));
                adjusted = true;
                continue;
            }
        }
        if (!any_move) {
            if (expanded)
                continue;
            break;
        }
        for (unsigned j = 1; j < path.size(); ++j)
            if (votes[j])
                offsets[j] = offsets[j] * (1.f / votes[j]);
        for (unsigned j = 1; j < path.size(); ++j) {
            const auto after = std::min<unsigned>(j + 1, unsigned(path.size() - 1));
            const auto move = votes[j] ? offsets[j] : (offsets[j - 1] + offsets[after]) * .35f;
            path[j].sample.position = path[j].sample.position + move;
        }
        adjusted = true;
    }

    // Truncation changes the endpoint knot spans. Certify the new spline.
    const auto tip_radius = path.back().radius;
    const auto minimum_keep = std::max(4u, curve.authored_shell_entry + 2);
    for (auto size = unsigned(path.size()) - 1; size >= minimum_keep; --size) {
        auto prefix = path.first(size);
        prefix.back().radius = std::min(prefix.back().radius, tip_radius);
        LaunchState state;
        bool clear = true;
        for (unsigned i = 0; i + 3 < size; ++i) {
            if (!certify_authored_span(a, checks, state, spline_span(prefix, i), 11, 0.f, 1.f, nullptr)) {
                clear = false;
                break;
            }
        }
        if (clear && (!checks.scalp.active() || state.scalp_departed) && (!checks.head.active() || state.head_departed)) {
            kept = size;
            prefix.back().stream_u = 1.f;
            return {TubeClearance::trimmed, false, checks.head.active()};
        }
    }
    return {TubeClearance::no_clear_prefix};
}
} // namespace

void append_refinement_stats(std::ostream &json, const SourceAnalysis &a) {
    json << ",\"rejected_render_curves\":" << refine_diagnostics.rejected_render;
    if (a.scalp.is_explicit)
        json << ",\"explicit_scalp_surviving_pins\":" << refine_diagnostics.surviving_scalp_roots
             << ",\"explicit_scalp_invalid_pins\":" << refine_diagnostics.invalid_scalp_pins
             << ",\"explicit_scalp_head_contact_launches\":" << refine_diagnostics.contact_launches;
    if (!a.explicit_head && !a.scalp.is_explicit)
        return;
    json << ",\"rooted_refinement_ms\":" << refine_diagnostics.refine_ms
         << ",\"head_spline_clearance_ms\":" << refine_diagnostics.clearance_ms
         << ",\"head_clearance_adjusted_curves\":" << refine_diagnostics.adjusted
         << ",\"head_clearance_trimmed_curves\":" << refine_diagnostics.trimmed
         << ",\"head_clearance_blocked_pins\":" << refine_diagnostics.blocked_roots
         << ",\"head_clearance_rejected_curves\":" << refine_diagnostics.rejected;
}

double refine_rooted_curves(const SourceAnalysis &a, const FlowAndFeatures &f, const GeodesicField &g,
                           const SolveOptions &o, GroomDraft &d) {
    refine_diagnostics = {};
    const auto refine_start = PostpassClock::now();
#if defined(MTG_USE_TBB)
    oneapi::tbb::task_arena arena(o.thread_count ? int(o.thread_count) : oneapi::tbb::task_arena::automatic);
#endif
    const auto for_batches = [&](std::size_t count, const auto &run) {
#if defined(MTG_USE_TBB)
        arena.execute([&] { oneapi::tbb::parallel_for(std::size_t(0), count, run); });
#else
        parallel_ranges(count, o.thread_count, 1, [&](auto first, auto last) {
            for (auto j = first; j < last; ++j)
                run(j);
        });
#endif
    };
    const auto mm = a.frame.canonical_mm(1.f);
    const auto path_of = [&](const DraftCurve &c) { return std::span<const DraftPoint>(d.points).subspan(c.points.first, c.points.count); };
    const auto keep_authored_path = [&](const DraftCurve &c) {
        return c.authored_shell_entry || (a.scalp.is_explicit && c.layer == MTG_LAYER_UNDERCOAT &&
            (c.kind == CurveKind::macro_guide || c.kind == CurveKind::conformal_undercoat));
    };
    const CrownContinuations downstream(a, f, d, true);
    const auto start = std::chrono::steady_clock::now();
    const auto count = d.curves.size();
    constexpr unsigned batch_size = 192;
    const auto batch_count = (count + batch_size - 1) / batch_size;
    CrownFlow crown;
    // Macro guides supply the reference field before any parent is edited.
    // A separate bin per part bank prevents matching opposing launch arches.
    for (unsigned i = 0; i < d.guide_curve_count; ++i) {
        const auto &c = d.curves[i];
        if (keep_authored_path(c))
            continue;
        const auto path = path_of(c);
        for (unsigned j = c.scalp_gather_end; j + 1 < path.size() && j < c.scalp_gather_end + 12; ++j) {
            const auto &p = path[j].sample;
            if (raised_curve(f, c) || !crown_station(a, c, p.position))
                continue;
            const auto heading = unit(path[j + 1].sample.position - p.position);
            const auto axis = p.support.face >= 0 ? f.flow[p.support.face].tangent_axis : heading;
            if (dot(axis, heading) < .48f)
                continue;
            auto &w = crown[cell_at(p.position, 5.f * mm, a.parting.distance(p.position) >= 0.f)];
            if (w.count && (dot(w.tangent, heading) < .65f || dot(w.normal, p.outward) < .50f))
                continue;
            const float weight = 1.f / float(++w.count);
            w.position = mix(w.position, p.position, weight);
            w.tangent = unit(mix(w.tangent, heading, weight));
            w.normal = unit(mix(w.normal, p.outward, weight));
            w.lock = c.lock_id;
        }
    }
    std::vector<CrownDirections> reference(count);
    for_batches(batch_count, [&](std::size_t batch) {
        const auto lo = batch * batch_size, hi = std::min(count, lo + batch_size);
        for (std::size_t i = lo; i < hi; ++i) {
            const auto &c = d.curves[i];
            const auto path = path_of(c);
            const auto &guide = d.curves[c.guide_curve_index];
            const auto master = path_of(guide);
            unsigned sample = 0;
            for (unsigned j = c.scalp_gather_end; j + 1 < path.size() && sample < reference[i].size(); ++j) {
                const auto &p = path[j];
                if (raised_curve(f, c) || !crown_station(a, c, p.sample.position))
                    continue;
                const auto axis = unit(path[j + 1].sample.position - p.sample.position);
                const auto at = at_stream(master, p.stream_u);
                Vec3f lock_axis{};
                if (length(at.sample.position - p.sample.position) <= 5.f * mm &&
                    a.parting.distance(at.sample.position) * a.parting.distance(p.sample.position) >= 0.f &&
                    dot(at.sample.outward, p.sample.outward) > .60f) {
                    const auto next = at_stream(master, std::min(1.f, p.stream_u + .027f));
                    const auto t = unit(next.sample.position - at.sample.position);
                    const auto face = p.sample.support.face;
                    if (face < 0 || dot(t, f.flow[face].tangent_axis) > .35f)
                        lock_axis = t;
                }
                auto hint = measured_flow(a, f, crown, c, p.sample, axis, lock_axis, mm);
                if (length(hint.direction) > .5f) {
                    hint.station = p.stream_u;
                    reference[i][sample++] = hint;
                }
            }
        }
    });
    double crown_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    struct Batch {
        std::vector<DraftPoint> points;
        std::vector<IndexRange> spans;
        std::vector<unsigned> joins;
    };
    std::vector<Batch> batches(batch_count);
    const auto fit = [&](std::size_t batch, float spacing) {
        auto &out = batches[batch];
        const auto first = batch * batch_size, last = std::min(first + batch_size, count);
        out.points.clear();
        out.spans.resize(last - first);
        out.joins.resize(last - first);
        out.points.reserve((last - first) * 30);
        CurveRefiner refine(a, g);
        std::vector<DraftPoint> continued;
        for (auto i = first; i < last; ++i) {
            const auto offset = out.points.size();
            const auto &c = d.curves[i];
            auto path = path_of(c);
            if (c.kind == CurveKind::conformal_undercoat || c.thin_tier || keep_authored_path(c)) {
                out.points.insert(out.points.end(), path.begin(), path.end());
                out.joins[i - first] = c.scalp_gather_end;
                out.spans[i - first] = {std::uint32_t(offset), std::uint32_t(path.size())};
                continue;
            }
            const float radius = a.cranial.skull_radius;
            const auto tip = path.back().sample.position;
            const float crown_floor = a.cranial.head_center.z + .40f * radius;
            if (!raised_curve(f, c) && c.braid_bundle < 0 && c.updo_region != MTG_UPDO_COIL && tip.z > crown_floor) {
                float arc = 0.f;
                for (unsigned j = 1; j < path.size(); ++j)
                    arc += length(path[j].sample.position - path[j - 1].sample.position);
                const auto &part = a.parting;
                const bool return_to_part = part.split() && on_part(a, tip) &&
                    std::abs(part.distance(tip)) < 8.f * mm &&
                    std::abs(part.distance(path[path.size() - 2].sample.position)) > std::abs(part.distance(tip));
                const auto anterior = part.split() ? part.knots.back() : CrownPartKnot{};
                const bool fringe_junction = part.split() &&
                    length(tip - Vec3f{anterior.x, anterior.y, anterior.z}) < .47f * radius;
                if (arc < (return_to_part ? 1.6f : 1.36f) * radius) {
                    const unsigned join = c.scalp_gather_end;
                    const auto stitch = [&](unsigned last, Vec3f advance, bool resume_bank) {
                        const auto &seat = path[last];
                        const bool bank = part.distance(seat.sample.position) >= 0.f;
                        continued.assign(path.begin(), path.begin() + last + 1);
                        return downstream.graft(continued, seat, advance, bank, seat.volume_depth,
                                                path.front().radius, true, resume_bank);
                    };
                    bool attached = false;
                    for (unsigned j = unsigned(path.size() - 1); j > join && (!attached); --j) {
                        const auto &seat = path[j].sample;
                        if (!return_to_part && j + 6 < path.size())
                            break;
                        const auto advance = unit(seat.position - path[j - 2].sample.position);
                        if (!return_to_part || std::abs(part.distance(seat.position)) >=
                            std::abs(part.distance(path[j - 2].sample.position)))
                            attached = stitch(j, advance, return_to_part);
                    }
                    const bool short_bank = crown_station(a, c, tip) && arc < 1.06f * radius;
                    if (!attached && (return_to_part || fringe_junction || short_bank)) {
                        for (unsigned j = join; !attached && j < std::min(join + 6, unsigned(path.size() - 1)); ++j) {
                            const auto &seat = path[j].sample;
                            const auto side = std::copysign(1.f, part.distance(seat.position));
                            const auto radial = fringe_junction ? Vec3f{.66f, .34f * side, -.62f} : Vec3f{-.10f, side, -.34f};
                            const auto face = seat.support.face;
                            const auto axis = face >= 0 ? f.flow[face].tangent_axis : Vec3f{};
                            const auto forward = unit(mix(radial, axis, dot(radial, axis) > .2f ? .54f : 0.f));
                            const auto bank_heading = unit(forward - seat.outward * dot(forward, seat.outward));
                            attached = stitch(j, bank_heading, return_to_part || short_bank);
                        }
                    }
                    if (attached) {
                        const float enter = path[join].stream_u;
                        float arc = 0.f;
                        for (unsigned j = join + 1; j < continued.size(); ++j) {
                            arc += length(continued[j].sample.position - continued[j - 1].sample.position);
                            continued[j].stream_u = arc;
                        }
                        for (unsigned j = join + 1; j < continued.size(); ++j)
                            continued[j].stream_u = std::lerp(enter, 1.f, continued[j].stream_u / arc);
                        continued.back().stream_u = 1.f;
                        path = std::span<const DraftPoint>(continued);
                    }
                }
            }
            out.joins[i - first] = refine.run(c, path, spacing, reference[i], out.points);
            out.spans[i - first] = {std::uint32_t(offset), std::uint32_t(out.points.size() - offset)};
        }
    };
    const auto parallel_fit = [&](float spacing) {
        for_batches(batches.size(), [&](std::size_t batch) { fit(batch, spacing); });
        std::size_t points = 0;
        for (std::size_t i = d.guide_curve_count; i < count; ++i)
            points += batches[i / batch_size].spans[i % batch_size].count;
        return points;
    };
    const auto parents = count - d.guide_curve_count;
    float fit_spacing = std::min(24.f, 14.f + float(parents) / 9500.f) * mm;
    std::size_t points = parallel_fit(fit_spacing);
    if (points > point_budget && parents * 2 < point_budget) {
        fit_spacing = 25.f * mm;
        points = parallel_fit(fit_spacing);
    }
    const auto fitted_path = [&](std::size_t i) {
        const auto &batch = batches[i / batch_size];
        const auto span = batch.spans[i % batch_size];
        return std::span<const DraftPoint>(batch.points).subspan(span.first, span.count);
    };
    const auto fitted_join = [&](std::size_t i) { return batches[i / batch_size].joins[i % batch_size]; };
    // Rectify the small number of fitted shafts that still enter a locally
    // coherent sheet at an angle. The field is read-only during each edit.
    const auto comb_start = std::chrono::steady_clock::now();
    struct SheetDirection {
        FlowWitness witness;
        ComponentId component{invalid_id};
    };
    const float comb_pitch = 4.f * mm;
    const float comb_reach = 5.f * mm;
    std::vector<std::vector<Vec3f>> crown_anchors(batch_count);
    for_batches(batch_count, [&](std::size_t batch) {
        const auto &points = batches[batch].points;
        auto &anchors = crown_anchors[batch];
        anchors.reserve(points.size());
        for (const auto &point : points)
            anchors.push_back(point.sample.position);
    });
    for (unsigned sweep = 0; sweep < 4; ++sweep) {
        std::unordered_map<CellKey, std::array<SheetDirection, 3>, CellHasher> sheets;
        const auto field_key = [&](Vec3f p) { return cell_at(p, comb_pitch, a.parting.distance(p) >= 0.f); };
        for (std::size_t i = 0; i < count; ++i) {
            const auto &curve = d.curves[i];
            if (keep_authored_path(curve) || curve.stem_routed || curve.braid_bundle >= 0 ||
                length(curve.plume_width_axis) > .5f)
                continue;
            const auto path = fitted_path(i);
            const auto join = fitted_join(i);
            for (unsigned j = join; j + 1 < path.size() && j < join + 12; ++j) {
                const auto &p = path[j].sample;
                if (!crown_station(a, curve, p.position) || p.support.face < 0)
                    continue;
                const auto heading = unit(path[j + 1].sample.position - p.position);
                auto &modes = sheets[field_key(p.position)];
                const auto component = a.faces[p.support.face].component;
                for (auto &mode : modes) {
                    auto &w = mode.witness;
                    if (w.count && (mode.component != component || dot(w.normal, p.outward) < .69f ||
                        dot(w.tangent, heading) < .68f))
                        continue;
                    const float weight = 1.f / float(++w.count);
                    mode.component = component;
                    w.position = mix(w.position, p.position, weight);
                    w.normal = unit(mix(w.normal, p.outward, weight));
                    w.tangent = unit(mix(w.tangent, heading, weight));
                    break;
                }
            }
        }
        const auto &sheet_field = std::as_const(sheets);
        for_batches(batch_count, [&](std::size_t batch_index) {
            auto &batch = batches[batch_index];
            const auto first = batch_index * batch_size;
            CurveRefiner refiner(a, g);
            for (unsigned row = 0; row < batch.spans.size(); ++row) {
                const auto &curve = d.curves[first + row];
                if (keep_authored_path(curve) || curve.stem_routed || curve.braid_bundle >= 0 ||
                    length(curve.plume_width_axis) > .5f)
                    continue;
                const auto indices = batch.spans[row];
                auto path = std::span(batch.points).subspan(indices.first, indices.count);
                const auto join = batch.joins[row];
                const auto last = unsigned(path.size() - 1);
                std::array<Vec3f, max_curve_controls> correction{};
                std::array<float, max_curve_controls> weight{};
                bool turn = false;
                for (unsigned j = join; j < last && j < join + 12; ++j) {
                    auto &p = path[j].sample;
                    if (!crown_station(a, curve, p.position) || p.support.face < 0)
                        continue;
                    const auto along = path[j + 1].sample.position - p.position;
                    const auto heading = unit(along);
                    const auto intrinsic = f.flow[p.support.face].tangent_axis;
                    const auto component = a.faces[p.support.face].component;
                    const auto key = field_key(p.position);
                    Vec3f votes{}, normal{};
                    float mass = 0.f;
                    struct Vote { const FlowWitness *witness; float mass; };
                    std::array<Vote, 81> local_votes;
                    unsigned vote_count = 0;
                    // Look across cell boundaries. A witness has to occupy the
                    // same bank, physical support and compatible surface layer.
                    const auto gather_modes = [&](CellKey cell) {
                        const auto it = sheet_field.find(cell);
                        if (it == sheet_field.end())
                            return;
                        for (const auto &mode : it->second) {
                            const auto &w = mode.witness;
                            const float normal_agreement = dot(w.normal, p.outward);
                            if (w.count < 3 || mode.component != component || normal_agreement < .51f)
                                continue;
                            const auto reach = length(w.position - p.position) / comb_reach;
                            const auto align = dot(w.tangent, intrinsic);
                            if (reach >= 1.f || (dot(w.tangent, heading) < -.30f && align < .45f))
                                continue;
                            const float kernel = 1.f - reach;
                            const float value = kernel * kernel * float(w.count) * std::clamp(.76f + .55f * align, .28f, 1.3f);
                            local_votes[vote_count++] = {&w, value};
                            votes = votes + w.tangent * value;
                            mass += value;
                        }
                    };
                    for (int x = -1; x <= 1; ++x)
                        for (int y = -1; y <= 1; ++y)
                            for (int z = -1; z <= 1; ++z)
                                gather_modes({key.x + x, key.y + y, key.z + z, key.bank});
                    if (mass < 2.f || length(votes) < .48f * mass)
                        continue;
                    const auto consensus = unit(votes);
                    votes = {};
                    float supporting_mass = 0.f;
                    for (unsigned k = 0; k < vote_count; ++k) {
                        const auto &vote = local_votes[k];
                        if (dot(vote.witness->tangent, consensus) < .68f)
                            continue;
                        votes = votes + vote.witness->tangent * vote.mass;
                        normal = normal + vote.witness->normal * vote.mass;
                        supporting_mass += vote.mass;
                    }
                    const float clarity = length(votes);
                    if (supporting_mass < .61f * mass || clarity < 1.8f)
                        continue;
                    const auto direction = unit(votes);
                    p.outward = unit(mix(p.outward, unit(normal), .35f));
                    const float disagreement = dot(heading, direction);
                    if (disagreement > .95f || disagreement < -.65f)
                        continue;
                    const float confidence = std::clamp(clarity / 8.f, .25f, 1.f);
                    const auto desired = unit(mix(heading, direction, confidence));
                    correction[j] = desired * length(along) - along;
                    weight[j] = 4.f + 7.f * confidence;
                    turn = true;
                }
                if (!turn)
                    continue;
                // Solve for displacements of the whole run at once. Assigning
                // every heading independently trades one combed edge for an
                // elbow on the following edge.
                std::array<Vec3f, max_curve_controls> shift{}, position{};
                std::array<float, max_curve_controls> diagonal{}, lower{};
                const auto part_launch = a.parting.split() && on_part(a, path.front().sample.position) &&
                    std::abs(a.parting.distance(path.front().sample.position)) < 23.f * a.frame.scene_mm(1.f);
                for (unsigned j = 1; j < last; ++j) {
                    const float left = 2.5f + weight[j - 1], right = 2.5f + weight[j];
                    lower[j] = j > 1 ? -left / diagonal[j - 1] : 0.f;
                    diagonal[j] = (part_launch && j <= join ? 6.f : .53f) + left + right + lower[j] * left;
                    const auto pull = correction[j - 1] * weight[j - 1] - correction[j] * weight[j];
                    shift[j] = pull - shift[j - 1] * lower[j];
                }
                for (unsigned j = last; --j > 0;) {
                    shift[j] = (shift[j] + shift[j + 1] * (2.5f + weight[j])) * (1.f / diagonal[j]);
                }
                for (unsigned j = 1; j < last; ++j) {
                    const auto n = path[j].sample.outward;
                    const float normal = dot(n, shift[j]), side = part_launch && j <= join ? 2.3f : 5.f;
                    shift[j] = shift[j] + n * (std::clamp(normal, -side * mm, side * mm) - normal);
                }
                const float old_strain = curve_residual(path, join, mm);
                for (const auto blend : {1.f, .58f, .25f}) {
                    for (unsigned j = 0; j <= last; ++j) {
                        const float reach = part_launch && j <= join ? 3.f : 8.f;
                        const auto delta = shift[j] * (blend * std::min(1.f, reach * mm / std::max(1e-9f, length(shift[j]))));
                        position[j] = path[j].sample.position + delta;
                        const auto anchor = crown_anchors[batch_index][indices.first + j];
                        const auto total = position[j] - anchor;
                        if (length(total) > reach * mm)
                            position[j] = anchor + unit(total) * (reach * mm);
                    }
                    bool clear = true;
                    for (unsigned j = 0; j < last; ++j) {
                        const auto &seat = path[j + 1].sample;
                        if (length(position[j + 1] - seat.position) < .045f * mm &&
                            length(position[j] - path[j].sample.position) < .045f * mm)
                            continue;
                        const auto q = position[j + 1], p = position[j];
                        const auto authored = crown_anchors[batch_index][indices.first + j + 1];
                        const auto step = length(q - p);
                        if ((j >= join && (step < 2.005f * mm || step > 26.f * mm)) || step < .18f * mm ||
                            crosses_cavity(a, p, q) || crosses_part(a, authored, q) ||
                            open_head_edit_blocked(a, q) ||
                            (j >= join && !exterior_edit_supported(a, p, q, mm, false))) {
                            clear = false;
                            break;
                        }
                    }
                    if (!clear)
                        continue;
                    std::array<DraftPoint, max_curve_controls> candidate;
                    for (unsigned j = 0; j <= last; ++j) {
                        candidate[j] = path[j];
                        candidate[j].sample.position = position[j];
                    }
                    auto trial = std::span(candidate).first(path.size());
                    const float max_strain = std::max(1.f, old_strain + .008f);
                    const float strain = curve_residual(trial, join, mm);
                    if (strain > max_strain) {
                        if (strain > max_strain + .24f || blend < .5f)
                            continue;
                        refiner.resume_bending(trial, join);
                        if (curve_residual(trial, join, mm) > max_strain)
                            continue;
                        for (unsigned j = 1; j < last && clear; ++j) {
                            const auto anchor = crown_anchors[batch_index][indices.first + j];
                            const auto move = trial[j].sample.position - anchor;
                            const float reach = part_launch && j <= join ? 3.f : 8.f;
                            clear = length(move) <= reach * mm && !crosses_part(a, anchor, trial[j].sample.position) &&
                                (j < join || exterior_edit_supported(a, trial[j - 1].sample.position,
                                                                     trial[j].sample.position, mm, false));
                        }
                        if (!clear)
                            continue;
                    }
                    std::copy(trial.begin(), trial.end(), path.begin());
                    break;
                }
            }
        });
    }
    crown_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - comb_start).count();
    std::vector<float> residual(count);
    parallel_ranges(count, o.thread_count, 128, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i)
            residual[i] = curve_residual(fitted_path(i), fitted_join(i), mm);
    });
    struct SiblingKey {
        LockId lock;
        ComponentId component;
        bool operator==(const SiblingKey &) const = default;
    };
    struct SiblingHash {
        std::size_t operator()(SiblingKey p) const noexcept {
            return std::uint32_t(p.lock) * 0x9e3779b1u ^ std::uint32_t(p.component) * 0x85ebca6bu;
        }
    };
    std::unordered_map<SiblingKey, std::vector<unsigned>, SiblingHash> siblings;
    for (unsigned i = 0; i < d.curves.size(); ++i) {
        const auto &c = d.curves[i];
        if (residual[i] <= 1.02f && !c.stem_routed && !keep_authored_path(c))
            siblings[{c.lock_id, c.source_component}].push_back(i);
    }
    struct Refit { std::vector<DraftPoint> path; unsigned join{}; };
    std::vector<Refit> extras(count);
    parallel_ranges(count, o.thread_count, 128, [&](auto first, auto last) {
        std::vector<DraftPoint> proposal;
        CurveRefiner refine(a, g);
        for (auto i = first; i < last; ++i) {
            const auto &c = d.curves[i];
            if (residual[i] <= 1.f || c.kind == CurveKind::conformal_undercoat || c.thin_tier || keep_authored_path(c))
                continue;
            const auto path = fitted_path(i);
            const auto join = fitted_join(i);
            auto &extra = extras[i];
            const bool ribbon = c.stem_routed || length(c.plume_width_axis) > .5f;
            extra.join = refine.recover(path, join, ribbon, extra.path);
            float best = extra.path.empty() ? residual[i] : curve_residual(extra.path, extra.join, mm);
            if (best < 1.02f || ribbon)
                continue;
            // The donor corrects shaft geometry. It cannot replace the
            // curve's individually fitted emergence from the parting bed.
            const bool preserve_launch = a.parting.split() && on_part(a, path.front().sample.position) &&
                std::abs(a.parting.distance(path.front().sample.position)) < 23.f * a.frame.scene_mm(1.f);
            float elastic = extra.path.empty() ? curve_residual(path, join, mm, false) :
                                                curve_residual(extra.path, extra.join, mm, false);
            const auto attempt = [&](unsigned donor) {
                if (donor == i || residual[donor] >= best || d.curves[donor].authored_shell_entry ||
                    d.curves[donor].braid_bundle != c.braid_bundle)
                    return;
                const auto sample = fitted_path(donor);
                const auto donor_join = fitted_join(donor);
                if (!align_with_sibling(a, path, join, sample, donor_join, mm, preserve_launch, proposal))
                    return;
                const auto candidate_join = preserve_launch ? join : donor_join;
                for (unsigned j = candidate_join + 1; j < proposal.size(); ++j) {
                    const auto gap = length(proposal[j].sample.position - proposal[j - 1].sample.position);
                    if (gap < 2.005f * mm || gap > 26.f * mm)
                        return;
                }
                const float error = curve_residual(proposal, candidate_join, mm);
                const float hard = curve_residual(proposal, candidate_join, mm, false);
                if (hard < elastic - .001f ? error <= best * 1.025f : hard <= elastic && error < best * .97f) {
                    best = error;
                    elastic = hard;
                    extra.path.swap(proposal);
                    extra.join = candidate_join;
                }
            };
            if (c.guide_curve_index >= 0 && unsigned(c.guide_curve_index) < d.guide_curve_count)
                attempt(unsigned(c.guide_curve_index));
            if (best <= 1.f)
                continue;
            const auto &table = std::as_const(siblings);
            const auto it = table.find({c.lock_id, c.source_component});
            if (it == table.end())
                continue;
            const auto nearby = [&](unsigned j) {
                const auto other = fitted_path(j);
                return length(other.front().sample.position - path.front().sample.position) +
                    length(other.back().sample.position - path.back().sample.position);
            };
            std::array<std::pair<float, unsigned>, 6> best_match;
            best_match.fill({16.f * mm, unsigned(count)});
            for (unsigned donor : it->second) {
                const std::pair candidate{nearby(donor), donor};
                auto where = std::lower_bound(best_match.begin(), best_match.end(), candidate);
                if (where != best_match.end()) {
                    std::move_backward(where, best_match.end() - 1, best_match.end());
                    *where = candidate;
                }
            }
            for (auto [gap, donor] : best_match) {
                if (donor == count || best <= 1.f)
                    break;
                attempt(donor);
            }
        }
    });
    const auto polish_residual_angles = [&](std::span<const DraftPoint> src, unsigned src_join,
                                            std::vector<DraftPoint> &out_buf, unsigned &out_join,
                                            bool raised) -> bool {
        constexpr float cos_goal = 0.7478f; // cos(41.6 deg) > cos(42.1 deg)
        const auto joint_cos = [](const DraftPoint &a_pt, const DraftPoint &b_pt, const DraftPoint &c_pt) {
            return dot(unit(b_pt.sample.position - a_pt.sample.position),
                       unit(c_pt.sample.position - b_pt.sample.position));
        };
        const auto worst_joint = [&](std::span<const DraftPoint> pts, unsigned &idx) {
            float worst = 1.f;
            idx = 0;
            for (unsigned j = 1; j + 1 < pts.size(); ++j) {
                if (!(pts[j - 1].radius > 0.f && pts[j].radius > 0.f && pts[j + 1].radius > 0.f))
                    continue;
                const float c_val = joint_cos(pts[j - 1], pts[j], pts[j + 1]);
                if (c_val < worst) {
                    worst = c_val;
                    idx = j;
                }
            }
            return worst;
        };
        unsigned bad_j = 0;
        if (src.size() < 3 || worst_joint(src, bad_j) >= cos_goal)
            return false;

        const auto lerp_dp = [](const DraftPoint &p0, const DraftPoint &p1, float t) {
            return DraftPoint{interpolate(p0.sample, p1.sample, t),
                              std::lerp(p0.radius, p1.radius, t),
                              std::lerp(p0.volume_depth, p1.volume_depth, t),
                              std::lerp(p0.stream_u, p1.stream_u, t)};
        };
        bool orig_gather_cav_free = true;
        bool orig_ext_cav_free = true;
        for (unsigned s = 1; s < src.size(); ++s) {
            if (crosses_cavity(a, src[s - 1].sample.position, src[s].sample.position)) {
                if (s - 1 < src_join)
                    orig_gather_cav_free = false;
                else
                    orig_ext_cav_free = false;
            }
        }
        bool relax_cavity = false;
        const auto valid_seg = [&](Vec3f p, Vec3f q, bool ext, bool check_cav = true) {
            const float d_len = length(q - p);
            if (ext ? (d_len < 2.001f * mm || d_len > 26.001f * mm) : (d_len < 0.10f * mm))
                return false;
            if (!relax_cavity && check_cav && (ext ? orig_ext_cav_free : orig_gather_cav_free) && crosses_cavity(a, p, q))
                return false;
            if (open_head_edit_blocked(a, q) || open_head_edit_blocked(a, mix(p, q, 0.5f)))
                return false;
            if (!ext || !check_cav)
                return true;
            const auto m = mix(p, q, .5f);
            if (crown_sheet_zone(a, m) && d_len > 5.f * mm)
                return exterior_point_supported(a, m, mm, false);
            if (distal_lock_zone(a, m) && d_len > 9.f * mm)
                return exterior_point_supported(a, m, mm, true);
            return true;
        };

        const auto sync_stream_u = [](std::vector<DraftPoint> &pts) {
            if (pts.size() < 2)
                return;
            std::vector<float> cum(pts.size(), 0.f);
            for (std::size_t s = 1; s < pts.size(); ++s)
                cum[s] = cum[s - 1] + length(pts[s].sample.position - pts[s - 1].sample.position);
            const float tot = std::max(cum.back(), 1e-8f);
            pts.front().stream_u = 0.f;
            pts.back().stream_u = 1.f;
            for (std::size_t s = 1; s + 1 < pts.size(); ++s)
                pts[s].stream_u = std::clamp(cum[s] / tot, 1e-6f, 0.999999f);
            for (std::size_t s = 1; s + 1 < pts.size(); ++s)
                if (!(pts[s].stream_u > pts[s - 1].stream_u))
                    pts[s].stream_u = std::nextafter(pts[s - 1].stream_u, 1.f);
            for (std::size_t s = pts.size() - 1; s-- > 1;)
                if (!(pts[s].stream_u < pts[s + 1].stream_u))
                    pts[s].stream_u = std::nextafter(pts[s + 1].stream_u, 0.f);
        };

        // A short terminal cap needs to be reparameterized as a whole.
        // Moving the highest-turn control alone can make the next chord
        // too short. Refit the tip arc with both end stations fixed.
        const auto round_cap = [&](std::span<const DraftPoint> path, unsigned j, unsigned join,
                                   std::vector<DraftPoint> &out) {
            if (j <= join || j + 5 < path.size())
                return false;
            const auto tip = path.back();
            for (unsigned back : {2u, 3u, 4u, 5u}) {
                if (j <= back || j - back < join)
                    continue;
                const auto k = j - back;
                const auto start = path[k].sample.position;
                const auto tangent = unit(start - path[k - 1].sample.position);
                const CircularSpan cap(start, tangent, tip.sample.position);
                if (!(cap.arc > 2.1f * mm && cap.arc < 42.f * mm) || cap.sweep > 2.6f)
                    continue;
                for (unsigned n = 2; n <= 6 && k + n < max_curve_controls; ++n) {
                    out.assign(path.begin(), path.begin() + k + 1);
                    for (unsigned step = 1; step <= n; ++step) {
                        const float u = float(step) / float(n);
                        auto q = step == n ? tip : lerp_dp(path[k], tip, u);
                        if (step < n)
                            q.sample.position = cap.at(u);
                        const auto p = out.back().sample.position;
                        const auto midpoint = mix(p, q.sample.position, .5f);
                        float deviation = INFINITY;
                        for (unsigned i = k + 1; i < path.size(); ++i) {
                            const auto l = path[i - 1].sample.position, r = path[i].sample.position;
                            const auto edge = r - l;
                            const float t = std::clamp(dot(midpoint - l, edge) / std::max(1e-15f, dot(edge, edge)), 0.f, 1.f);
                            deviation = std::min(deviation, length(midpoint - l - edge * t));
                        }
                        // This support test remains active during cavity
                        // relaxation. The local arc cannot wander from the
                        // authored end into the next lock.
                        if (deviation > (raised ? 1.90f : 2.85f) * mm ||
                            !valid_seg(p, q.sample.position, true, false) ||
                            !exterior_edit_supported(a, p, q.sample.position, mm) ||
                            joint_cos(out[out.size() - 2], out.back(), q) < cos_goal)
                            break;
                        out.push_back(q);
                    }
                    unsigned worst = 0;
                    if (out.size() == k + n + 1 && worst_joint(out, worst) >= cos_goal)
                        return true;
                }
            }
            return false;
        };
        if (round_cap(src, bad_j, src_join, out_buf)) {
            out_join = src_join;
            return true;
        }
        std::vector<DraftPoint> buf(src.begin(), src.end());
        unsigned join = src_join;
        for (int iter = 0; iter < 64; ++iter) {
            if (iter == 32)
                relax_cavity = true;
            unsigned j = 0;
            const float cur_worst = worst_joint(buf, j);
            if (cur_worst >= cos_goal || j == 0)
                break;
            bool progressed = false;

            // 0. Reclaim a redundant straight-shaft control point when near the 56-control ceiling.
            if (buf.size() >= max_curve_controls - 2) {
                float best_straight = cos_goal;
                unsigned best_k = 0;
                for (unsigned k = join + 1; k + 1 < buf.size(); ++k) {
                    if (k + 2 >= j && k <= j + 2)
                        continue;
                    if (buf.size() - 1 < 4 || join + 2 > buf.size() - 1)
                        continue;
                    const float c_here = joint_cos(buf[k - 1], buf[k], buf[k + 1]);
                    if (c_here <= best_straight)
                        continue;
                    if (!valid_seg(buf[k - 1].sample.position, buf[k + 1].sample.position, true))
                        continue;
                    if (k >= 2 && joint_cos(buf[k - 2], buf[k - 1], buf[k + 1]) < cos_goal)
                        continue;
                    if (k + 2 < buf.size() && joint_cos(buf[k - 1], buf[k + 1], buf[k + 2]) < cos_goal)
                        continue;
                    best_straight = c_here;
                    best_k = k;
                }
                if (best_k > join)
                    buf.erase(buf.begin() + best_k);
                j = 0;
                if (worst_joint(buf, j) >= cos_goal || j == 0)
                    break;
            }

            // 1. Symmetric or asymmetric real-chord bevel on any >41.6 deg joint where adjacent spans have room.
            if (buf.size() < max_curve_controls) {
                for (unsigned pass_cand = 0; pass_cand < 2 && !progressed; ++pass_cand) {
                    for (unsigned cand_j = 1; cand_j + 1 < buf.size() && !progressed; ++cand_j) {
                        if (pass_cand == 0 && cand_j != j)
                            continue;
                        if (!(buf[cand_j - 1].radius > 0.f && buf[cand_j].radius > 0.f && buf[cand_j + 1].radius > 0.f))
                            continue;
                        if (joint_cos(buf[cand_j - 1], buf[cand_j], buf[cand_j + 1]) >= cos_goal)
                            continue;
                        const float l0 = length(buf[cand_j].sample.position - buf[cand_j - 1].sample.position);
                        const float l1 = length(buf[cand_j + 1].sample.position - buf[cand_j].sample.position);
                        float cut0 = 0.f, cut1 = 0.f;
                        unsigned new_join = join;
                        bool can_split = false;
                        if (cand_j > join && l0 >= 4.15f * mm && l1 >= 4.15f * mm) {
                            cut0 = cut1 = std::clamp(0.36f * std::min(l0, l1), 2.05f * mm, 6.0f * mm);
                            can_split = (l0 - cut0 >= 2.005f * mm) && (l1 - cut1 >= 2.005f * mm);
                        } else if (cand_j > join && l0 >= 2.08f * mm && l1 >= 4.25f * mm) {
                            cut0 = std::min(0.45f * l0, l0 - 2.015f * mm);
                            cut1 = std::clamp(2.25f * mm, 2.05f * mm, l1 - 2.015f * mm);
                            can_split = (cut0 > 0.04f * mm) && (l1 - cut1 >= 2.005f * mm);
                        } else if (cand_j > join && l1 >= 2.08f * mm && l0 >= 4.25f * mm) {
                            cut1 = std::min(0.45f * l1, l1 - 2.015f * mm);
                            cut0 = std::clamp(2.25f * mm, 2.05f * mm, l0 - 2.015f * mm);
                            can_split = (cut1 > 0.04f * mm) && (l0 - cut0 >= 2.005f * mm);
                        } else if (cand_j < join && join < max_gather_controls && l0 >= 0.22f * mm && l1 >= 0.22f * mm) {
                            cut0 = std::clamp(0.38f * l0, 0.105f * mm, std::min(2.5f * mm, l0 - 0.105f * mm));
                            cut1 = std::clamp(0.38f * l1, 0.105f * mm, std::min(2.5f * mm, l1 - 0.105f * mm));
                            new_join = join + 1;
                            can_split = (l0 - cut0 >= 0.102f * mm) && (l1 - cut1 >= 0.102f * mm);
                        } else if (cand_j == join && join < max_gather_controls && l0 >= 0.22f * mm && l1 >= 2.25f * mm) {
                            cut0 = std::clamp(0.38f * l0, 0.105f * mm, std::min(2.5f * mm, l0 - 0.105f * mm));
                            cut1 = std::clamp(0.32f * l1, 0.15f * mm, std::min(4.0f * mm, l1 - 2.02f * mm));
                            new_join = join + 1;
                            can_split = (l0 - cut0 >= 0.102f * mm) && (l1 - cut1 >= 2.005f * mm);
                        } else if (cand_j == join && l0 >= 0.25f * mm && l1 >= 4.15f * mm) {
                            cut0 = std::clamp(0.38f * l0, 0.105f * mm, std::min(2.5f * mm, l0 - 0.105f * mm));
                            cut1 = std::clamp(0.36f * l1, 2.05f * mm, 6.0f * mm);
                            can_split = (l1 - cut1 >= 2.005f * mm);
                        }
                        if (can_split && new_join >= 2 && new_join + 2 <= buf.size() + 1) {
                            const auto before = lerp_dp(buf[cand_j], buf[cand_j - 1], cut0 / l0);
                            const auto after = lerp_dp(buf[cand_j], buf[cand_j + 1], cut1 / l1);
                            if (valid_seg(buf[cand_j - 1].sample.position, before.sample.position, (cand_j - 1) >= new_join) &&
                                valid_seg(before.sample.position, after.sample.position, cand_j >= new_join) &&
                                valid_seg(after.sample.position, buf[cand_j + 1].sample.position, (cand_j + 1) >= new_join) &&
                                joint_cos(buf[cand_j - 1], before, after) > cur_worst + 1e-3f &&
                                joint_cos(before, after, buf[cand_j + 1]) > cur_worst + 1e-3f) {
                                buf[cand_j] = before;
                                buf.insert(buf.begin() + cand_j + 1, after);
                                if (!(buf[cand_j].stream_u > buf[cand_j - 1].stream_u &&
                                      buf[cand_j + 1].stream_u > buf[cand_j].stream_u &&
                                      buf[cand_j + 1].stream_u < buf[cand_j + 2].stream_u))
                                    sync_stream_u(buf);
                                join = new_join;
                                progressed = true;
                            }
                        }
                    }
                }
            }
            if (progressed)
                continue;

            // 2. Guarded local Laplacian midpoint relaxation around the sharp joint.
            const unsigned k_lo = j > 2 ? j - 2 : 1u;
            const unsigned k_hi = std::min<unsigned>(unsigned(buf.size() - 2), j + 2);
            for (unsigned pass = 0; pass < 3; ++pass) {
                for (unsigned k = k_lo; k <= k_hi; ++k) {
                    const auto orig = buf[k].sample.position;
                    const auto mid = mix(buf[k - 1].sample.position, buf[k + 1].sample.position, 0.5f);
                    const auto local_min_cos = [&]() {
                        float m = 1.f;
                        const unsigned a_idx = k > 1 ? k - 1 : 1u;
                        const unsigned b_idx = std::min<unsigned>(unsigned(buf.size() - 2), k + 1);
                        for (unsigned q = a_idx; q <= b_idx; ++q)
                            m = std::min(m, joint_cos(buf[q - 1], buf[q], buf[q + 1]));
                        return m;
                    };
                    const float before_cos = local_min_cos();
                    const auto n_out = unit(buf[k].sample.outward);
                    for (float lift : {0.f, 0.35f, 0.85f, -0.35f}) {
                        if (progressed)
                            break;
                        for (float alpha : {0.46f, 0.30f, 0.18f, 0.09f}) {
                            buf[k].sample.position = mix(orig, mid, alpha) + n_out * (lift * mm * alpha);
                            if (valid_seg(buf[k - 1].sample.position, buf[k].sample.position, (k - 1) >= join) &&
                                valid_seg(buf[k].sample.position, buf[k + 1].sample.position, k >= join) &&
                                local_min_cos() > before_cos + 1e-4f) {
                                progressed = true;
                                break;
                            }
                            buf[k].sample.position = orig;
                        }
                    }
                }
            }
            if (progressed)
                continue;

            // 3. Coupled local window fairing + equal-arc resampling (resolves short-chord + sharp-turn pairs).
            for (unsigned rad : {1u, 2u, 3u, 5u, 9u, 18u, 32u, 64u}) {
                if (progressed)
                    break;
                const bool pure_ext = j > join;
                const unsigned wa = pure_ext ? (j > join + rad ? j - rad : join) : 0u;
                const unsigned wb = std::min<unsigned>(unsigned(buf.size() - 1), (pure_ext ? j : join) + rad);
                if (wb <= wa + 1)
                    continue;
                constexpr unsigned N_SUB = 64;
                std::vector<DraftPoint> dense(N_SUB + 1);
                std::vector<float> src_cum(wb - wa + 1, 0.f);
                for (unsigned s = wa + 1; s <= wb; ++s)
                    src_cum[s - wa] = src_cum[s - wa - 1] + length(buf[s].sample.position - buf[s - 1].sample.position);
                const float raw_L = src_cum[wb - wa];
                if (raw_L <= 0.3f * mm)
                    continue;
                unsigned cur_seg = 0;
                for (unsigned s = 0; s <= N_SUB; ++s) {
                    const float target_d = raw_L * float(s) / float(N_SUB);
                    while (cur_seg + 1 < wb - wa && src_cum[cur_seg + 1] < target_d)
                        ++cur_seg;
                    const float seg_d = std::max(src_cum[cur_seg + 1] - src_cum[cur_seg], 1e-8f);
                    const float t = std::clamp((target_d - src_cum[cur_seg]) / seg_d, 0.f, 1.f);
                    dense[s] = lerp_dp(buf[wa + cur_seg], buf[wa + cur_seg + 1], t);
                }
                for (int smooth_iters : {8, 28, 90, 240, 480}) {
                    if (progressed)
                        break;
                    auto base_work = dense;
                    std::vector<Vec3f> nxt(N_SUB + 1);
                    for (int it = 0; it < smooth_iters; ++it) {
                        nxt[0] = base_work[0].sample.position;
                        nxt[N_SUB] = base_work[N_SUB].sample.position;
                        for (unsigned s = 1; s < N_SUB; ++s)
                            nxt[s] = mix(base_work[s].sample.position,
                                         mix(base_work[s - 1].sample.position, base_work[s + 1].sample.position, 0.5f), 0.5f);
                        for (unsigned s = 1; s < N_SUB; ++s)
                            base_work[s].sample.position = nxt[s];
                    }
                    for (float lift_mm : {0.f, 0.55f, 1.25f, -0.45f}) {
                        if (progressed)
                            break;
                        auto work = base_work;
                        if (lift_mm != 0.f) {
                            for (unsigned s = 1; s < N_SUB; ++s) {
                                const float bell = std::sin(std::numbers::pi_v<float> * float(s) / float(N_SUB));
                                work[s].sample.position = work[s].sample.position + unit(work[s].sample.outward) * (lift_mm * mm * bell);
                            }
                        }
                        std::vector<float> d_cum(N_SUB + 1, 0.f);
                        for (unsigned s = 1; s <= N_SUB; ++s)
                            d_cum[s] = d_cum[s - 1] + length(work[s].sample.position - work[s - 1].sample.position);
                        float smooth_L = d_cum[N_SUB];
                        if (!pure_ext && wb + 1 == buf.size() && wb > join && smooth_L < 2.35f * mm) {
                            const auto ext_dir = unit(work[N_SUB].sample.position - work[0].sample.position);
                            if (length(ext_dir) > 0.5f) {
                                const float grow = 2.38f * mm - smooth_L;
                                for (unsigned s = 1; s <= N_SUB; ++s)
                                    work[s].sample.position = work[s].sample.position + ext_dir * (grow * float(s) / float(N_SUB));
                                for (unsigned s = 1; s <= N_SUB; ++s)
                                    d_cum[s] = d_cum[s - 1] + length(work[s].sample.position - work[s - 1].sample.position);
                                smooth_L = d_cum[N_SUB];
                            }
                        }
                        const auto sample_work = [&](float dist) {
                            dist = std::clamp(dist, 0.f, smooth_L);
                            unsigned idx_s = 0;
                            while (idx_s + 1 < N_SUB && d_cum[idx_s + 1] < dist)
                                ++idx_s;
                            const float span_d = std::max(d_cum[idx_s + 1] - d_cum[idx_s], 1e-8f);
                            return lerp_dp(work[idx_s], work[idx_s + 1], std::clamp((dist - d_cum[idx_s]) / span_d, 0.f, 1.f));
                        };

                        const auto accept_cand = [&](std::vector<DraftPoint> &cand, unsigned cand_join, unsigned tail_rem) -> bool {
                            if (cand.size() < 4 || cand.size() > max_curve_controls ||
                                cand_join < 2 || cand_join > max_gather_controls || cand_join + 2 > cand.size())
                                return false;
                            const unsigned cand_wb = unsigned(cand.size() - 1 - tail_rem);
                            if (cand_wb > wa + 1 && cand[cand_wb].stream_u > cand[wa].stream_u) {
                                float win_arc = 0.f;
                                for (unsigned s = wa + 1; s <= cand_wb; ++s)
                                    win_arc += length(cand[s].sample.position - cand[s - 1].sample.position);
                                float acc = 0.f;
                                for (unsigned s = wa + 1; s < cand_wb; ++s) {
                                    acc += length(cand[s].sample.position - cand[s - 1].sample.position);
                                    const float frac = std::clamp(acc / std::max(win_arc, 1e-8f), 1e-4f, 0.9999f);
                                    cand[s].stream_u = std::max(std::nextafter(cand[s - 1].stream_u, 1.f),
                                                                std::lerp(cand[wa].stream_u, cand[cand_wb].stream_u, frac));
                                }
                            }
                            bool mono = (cand.front().stream_u == 0.f && cand.back().stream_u == 1.f);
                            for (unsigned s = 1; mono && s < cand.size(); ++s)
                                mono = (cand[s].stream_u > cand[s - 1].stream_u);
                            if (!mono)
                                sync_stream_u(cand);
                            for (unsigned s = 1; s < cand.size(); ++s) {
                                const bool modified_seg = (s > wa) && (s + tail_rem < cand.size());
                                if (!(cand[s].stream_u > cand[s - 1].stream_u) ||
                                    !valid_seg(cand[s - 1].sample.position, cand[s].sample.position, (s - 1) >= cand_join, modified_seg))
                                    return false;
                            }
                            unsigned dummy_j = 0;
                            if (worst_joint(cand, dummy_j) <= cur_worst + 1e-3f)
                                return false;
                            buf.swap(cand);
                            join = cand_join;
                            return true;
                        };

                        for (float curv_gain : {0.f, 8.f, 20.f}) {
                            if (progressed)
                                break;
                            std::vector<float> w_cum(N_SUB + 1, 0.f);
                            for (unsigned s = 1; s <= N_SUB; ++s) {
                                const float ds = d_cum[s] - d_cum[s - 1];
                                float turn_boost = 0.f;
                                if (curv_gain > 0.f && s < N_SUB) {
                                    const float c_ang = std::clamp(joint_cos(work[s - 1], work[s], work[s + 1]), -1.f, 1.f);
                                    turn_boost = curv_gain * std::acos(c_ang) / std::max(ds / mm, 0.2f);
                                }
                                w_cum[s] = w_cum[s - 1] + ds * (1.f + turn_boost);
                            }
                            const auto map_weighted_arc = [&](float a_dist, float b_dist, unsigned m_segs, std::vector<float> &out_d) {
                                out_d.resize(m_segs + 1);
                                out_d[0] = a_dist;
                                out_d[m_segs] = b_dist;
                                if (m_segs <= 1)
                                    return;
                                auto w_at = [&](float dist) {
                                    unsigned idx_s = 0;
                                    while (idx_s + 1 < N_SUB && d_cum[idx_s + 1] < dist)
                                        ++idx_s;
                                    const float span_d = std::max(d_cum[idx_s + 1] - d_cum[idx_s], 1e-8f);
                                    return std::lerp(w_cum[idx_s], w_cum[idx_s + 1], std::clamp((dist - d_cum[idx_s]) / span_d, 0.f, 1.f));
                                };
                                const float wa_w = w_at(a_dist), wb_w = w_at(b_dist);
                                unsigned idx_s = 0;
                                for (unsigned s = 1; s < m_segs; ++s) {
                                    const float tw = std::lerp(wa_w, wb_w, float(s) / float(m_segs));
                                    while (idx_s + 1 < N_SUB && w_cum[idx_s + 1] < tw)
                                        ++idx_s;
                                    const float span_w = std::max(w_cum[idx_s + 1] - w_cum[idx_s], 1e-8f);
                                    out_d[s] = std::lerp(d_cum[idx_s], d_cum[idx_s + 1], std::clamp((tw - w_cum[idx_s]) / span_w, 0.f, 1.f));
                                }
                                // Project adjacent arc gaps into [2.08 mm, 25.35 mm] via forward-backward clamping.
                                const float min_step = 2.08f * mm, max_step = 25.35f * mm;
                                for (int pass_c = 0; pass_c < 6; ++pass_c) {
                                    for (unsigned s = 1; s < m_segs; ++s) {
                                        const float lo = std::max(out_d[s - 1] + min_step, b_dist - float(m_segs - s) * max_step);
                                        const float hi = std::min(out_d[s - 1] + max_step, b_dist - float(m_segs - s) * min_step);
                                        if (lo <= hi)
                                            out_d[s] = std::clamp(out_d[s], lo, hi);
                                    }
                                }
                            };

                            for (int delta_pts : {0, -1, 1, -2, 2, -3, -4, 4, 7}) {
                                if (progressed)
                                    break;
                                std::vector<DraftPoint> cand;
                                std::vector<float> arc_targets;
                                const unsigned tail_rem = unsigned(buf.size() - 1 - wb);
                                if (pure_ext) {
                                    const unsigned m_lo = std::max(1u, unsigned(std::ceil(smooth_L / (25.35f * mm))));
                                    const unsigned m_hi_phys = unsigned(std::floor(smooth_L / (2.03f * mm)));
                                    const unsigned max_avail = max_curve_controls > (wa + tail_rem + 1) ? max_curve_controls - wa - tail_rem - 1 : 0u;
                                    const unsigned m_hi = std::min(m_hi_phys, max_avail);
                                    if (m_lo > m_hi)
                                        break;
                                    const int raw_m = int(wb - wa) + delta_pts;
                                    if (raw_m < int(m_lo) || raw_m > int(m_hi))
                                        continue;
                                    const unsigned m_pref = unsigned(raw_m);
                                    map_weighted_arc(0.f, smooth_L, m_pref, arc_targets);
                                    cand.insert(cand.end(), buf.begin(), buf.begin() + wa + 1);
                                    for (unsigned s = 1; s < m_pref; ++s)
                                        cand.push_back(sample_work(arc_targets[s]));
                                    cand.insert(cand.end(), buf.begin() + wb, buf.end());
                                    if (accept_cand(cand, join, tail_rem)) {
                                        progressed = true;
                                        break;
                                    }
                                } else {
                                    for (int gat_delta : {0, 1, -1, -2}) {
                                        if (progressed)
                                            break;
                                        const int m_gat_raw = int(join) + gat_delta;
                                        if (m_gat_raw < 2 || m_gat_raw > int(max_gather_controls))
                                            continue;
                                        const unsigned m_gat = unsigned(m_gat_raw);
                                        const float min_gat = 0.14f * float(m_gat) * mm;
                                        if (wb == join) {
                                            if (smooth_L < min_gat || tail_rem < 1)
                                                continue;
                                            cand.clear();
                                            cand.push_back(buf[0]);
                                            for (unsigned s = 1; s < m_gat; ++s)
                                                cand.push_back(sample_work(smooth_L * float(s) / float(m_gat)));
                                            cand.insert(cand.end(), buf.begin() + wb, buf.end());
                                            if (accept_cand(cand, m_gat, tail_rem)) {
                                                progressed = true;
                                                break;
                                            }
                                        } else {
                                            const unsigned max_avail = max_curve_controls > (m_gat + tail_rem + 1) ? max_curve_controls - m_gat - tail_rem - 1 : 0u;
                                            const int raw_m_ext = int(wb - join) + delta_pts;
                                            if (raw_m_ext < 1 || raw_m_ext > int(max_avail))
                                                continue;
                                            const unsigned m_ext = unsigned(raw_m_ext);
                                            const float min_ext = 2.16f * float(m_ext) * mm;
                                            const float max_ext = 25.30f * float(m_ext) * mm;
                                            if (smooth_L < min_gat + 2.04f * float(m_ext) * mm)
                                                continue;
                                            const float orig_gat_frac = std::clamp(src_cum[join] / raw_L, 0.08f, 0.90f);
                                            const float gat_hi = std::max(min_gat, smooth_L - std::min(min_ext, smooth_L - min_gat));
                                            const float gat_lo = std::max(min_gat, smooth_L - max_ext);
                                            if (gat_lo > gat_hi)
                                                continue;
                                            for (float target_frac : {orig_gat_frac, 0.22f, 0.48f}) {
                                                const float gat_L = std::clamp(smooth_L * target_frac, gat_lo, gat_hi);
                                                cand.clear();
                                                cand.push_back(buf[0]);
                                                for (unsigned s = 1; s <= m_gat; ++s)
                                                    cand.push_back(sample_work(gat_L * float(s) / float(m_gat)));
                                                map_weighted_arc(gat_L, smooth_L, m_ext, arc_targets);
                                                for (unsigned s = 1; s < m_ext; ++s)
                                                    cand.push_back(sample_work(arc_targets[s]));
                                                cand.insert(cand.end(), buf.begin() + wb, buf.end());
                                                if (accept_cand(cand, m_gat, tail_rem)) {
                                                    progressed = true;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (!progressed && j + 2 == buf.size() && buf.size() >= 4) {
                // Free distal tip hook: align last segment gently toward incoming tangent while preserving chord length.
                const auto p_prev2 = buf[j - 1].sample.position;
                const auto p_prev1 = buf[j].sample.position;
                const auto orig_tip = buf[j + 1].sample.position;
                const float tip_len = length(orig_tip - p_prev1);
                const auto dir_in = unit(p_prev1 - p_prev2);
                const auto dir_out = unit(orig_tip - p_prev1);
                const auto n_out = unit(buf[j + 1].sample.outward);
                for (float lift : {0.f, 0.25f, -0.25f}) {
                    if (progressed)
                        break;
                    for (float alpha : {0.35f, 0.55f, 0.75f, 0.90f, 0.98f}) {
                        const auto new_dir = unit(mix(dir_out, dir_in, alpha) + n_out * lift);
                        const auto cand_tip = p_prev1 + new_dir * tip_len;
                        if (valid_seg(p_prev1, cand_tip, j >= join)) {
                            buf[j + 1].sample.position = cand_tip;
                            if (joint_cos(buf[j - 1], buf[j], buf[j + 1]) > cur_worst + 1e-3f) {
                                progressed = true;
                                break;
                            }
                            buf[j + 1].sample.position = orig_tip;
                        }
                    }
                }
            }
            if (!progressed && !raised && j > join + 1 && j + 4 >= buf.size()) {
                const auto tip = buf.back().sample.position;
                const auto before = buf[j - 1].sample.position;
                const auto incoming = unit(before - buf[j - 2].sample.position);
                const auto outgoing = unit(tip - buf[j].sample.position);
                const float width = length(tip - before);
                if (width < 8.f * mm && dot(incoming, outgoing) < .10f) {
                    buf.resize(j);
                    buf.back().stream_u = 1.f;
                    progressed = true;
                }
            }
            if (!progressed) {
                if (!relax_cavity) {
                    relax_cavity = true;
                    continue;
                }
                break;
            }
        }
        unsigned check_j = 0;
        if (worst_joint(buf, check_j) <= worst_joint(src, bad_j))
            return false;
        out_buf.swap(buf);
        out_join = join;
        return true;
    };
    // Keep inboard movement local to the unsupported span. Resolve its
    // chord and turning constraints at the same time as its shell contact.
    const auto fit_envelope = [&](std::span<const DraftPoint> input, unsigned join, bool raised,
                                  std::vector<DraftPoint> &result, bool finish_joint = false,
                                  bool roof_only = false) {
        const auto correction = [&](Vec3f p, bool exterior) {
            const bool crown = crown_sheet_zone(a, p);
            if (roof_only && !crown)
                return Vec3f{};
            const bool distal = exterior && !raised && distal_lock_zone(a, p);
            const bool underneath = exterior && !raised && p.z < a.cranial.head_center.z - 1.12f * a.cranial.skull_radius;
            if (!crown && !distal && !underneath)
                return Vec3f{};
            const auto wall = nearest_exterior(a, p, (crown ? 31.f : 23.f) * mm, {});
            if (!wall)
                return Vec3f{};
            const auto offset = p - wall->position;
            const float gap = dot(offset, wall->normal);
            if (roof_only) {
                const float excess = crown_excess(a, p, gap, mm);
                return excess > .95f * mm ? unit(a.cranial.head_center - p) * (excess - .35f * mm) : Vec3f{};
            }
            const float tolerance = (crown ? 1.30f : distal ? 2.05f : 3.45f) * mm;
            if (gap > tolerance && (crown || distal || gap > .60f * wall->distance)) {
                if (crown) {
                    const auto radial = unit(p - a.cranial.head_center);
                    const float outward = dot(radial, wall->normal);
                    // Crossing a facet boundary can change the tangential
                    // component of the nearest hit. Move inboard along the
                    // radial channel when that still closes the local gap.
                    if (outward > .43f)
                        return radial * (-std::min(19.f * mm, (gap - .32f * mm) / outward));
                }
                return offset * (-(gap - .48f * mm) / gap);
            }
            if (distal && wall->distance > 4.f * mm && !distal_tube_contains(a, p, *wall, 23.f * mm))
                return offset * (-1.f + (1.1f * mm) / wall->distance);
            return Vec3f{};
        };
        const auto span_error = [&](std::span<const DraftPoint> path) {
            float error = 0.f;
            for (unsigned i = 1; i < path.size(); ++i) {
                const auto p = path[i - 1].sample.position, q = path[i].sample.position;
                for (float t : {.25f, .5f, .75f, 1.f})
                    error = std::max(error, length(correction(mix(p, q, t), i > join)) / mm);
            }
            return error;
        };
        const float initial_error = span_error(input);
        const float initial_bend = curve_residual(input, join, mm);
        // The second fit is for a geometric arch. Small roof offsets are
        // already handled by the first, curvature-constrained fit.
        if (!finish_joint && (roof_only ? initial_error < 1.85f : initial_error == 0.f))
            return false;
        result.assign(input.begin(), input.end());
        const unsigned last = unsigned(result.size() - 1);
        const auto at = [&](unsigned j) -> Vec3f & { return result[j].sample.position; };
        thread_local std::vector<std::uint32_t> ver;
        thread_local std::vector<std::pair<std::uint32_t, std::uint32_t>> seg_clean;
        ver.assign(result.size(), 1u);
        seg_clean.assign(result.size(), {0u, 0u});
        bool any_moved = false;
        const auto move = [&](unsigned j, Vec3f step) {
            if (!j || length(step) < .003f * mm)
                return;
            const auto old = at(j);
            auto q = old + step;
            const auto seat = input[j].sample.position;
            const float reach = (roof_only ? 22.f : finish_joint ? 5.f : raised ? 2.f : j < join ? 10.f : 20.f) * mm;
            const auto displacement = q - seat;
            if (length(displacement) > reach)
                q = seat + unit(displacement) * reach;
            if (crosses_cavity(a, old, q) || open_head_edit_blocked(a, q) ||
                (j <= join && crosses_part(a, old, q)))
                return;
            if (q.x != old.x || q.y != old.y || q.z != old.z) {
                at(j) = q;
                ++ver[j];
                any_moved = true;
            }
        };
        for (unsigned pass = 0; pass < (roof_only ? 74u : finish_joint ? 120u : initial_error > 3.1f ? 42u : 18u); ++pass) {
            any_moved = false;
            if (!finish_joint) {
                for (unsigned i = 1; i <= last; ++i) {
                    const auto v0 = ver[i - 1], v1 = ver[i];
                    if (seg_clean[i].first == v0 && seg_clean[i].second == v1)
                        continue;
                    for (float t : {.25f, .50f, .75f, 1.f}) {
                        const auto delta = correction(mix(at(i - 1), at(i), t), i > join);
                        const float u = 1.f - t;
                        const float w = .47f / (t * t + u * u);
                        move(i - 1, delta * (w * u));
                        move(i, delta * (w * t));
                    }
                    if (ver[i - 1] == v0 && ver[i] == v1)
                        seg_clean[i] = {v0, v1};
                }
            }
            for (unsigned i = 1; i < last; ++i) {
                const auto d0 = at(i) - at(i - 1), d1 = at(i + 1) - at(i);
                const float l0 = length(d0), l1 = length(d1);
                if (std::min(l0, l1) < 1e-8f)
                    continue;
                const auto t0 = d0 * (1.f / l0), t1 = d1 * (1.f / l1);
                const float mean = .5f * (l0 + l1) / mm;
                const float curvature_limit = (i >= .78f * last ? .137f : .089f) * mean;
                const float limit = finish_joint ? .710f : std::min(.712f, std::max(.135f, curvature_limit));
                const float target = std::cos(limit), actual = dot(t0, t1);
                if (actual >= target)
                    continue;
                // Project the tangent constraint in the masses of all
                // three stations. Moving only the pivot shortens both
                // chords and can lock the bend at the length bound.
                const auto left = (t0 * actual - t1) * (1.f / l0);
                const auto right = (t0 - t1 * actual) * (1.f / l1);
                const auto pivot = (left + right) * -1.f;
                const float w0 = i > 1 ? .64f : 0.f, w1 = i + 1 < last ? .64f : .12f;
                const float sum = dot(pivot, pivot) + w0 * dot(left, left) + w1 * dot(right, right);
                if (sum <= 1e-12f)
                    continue;
                const float strength = .86f * (target - actual) / sum;
                move(i - 1, left * (w0 * strength));
                move(i, pivot * strength);
                move(i + 1, right * (w1 * strength));
            }
            for (unsigned i = join + 1; i <= last; ++i) {
                const auto delta = at(i) - at(i - 1);
                const float span = length(delta);
                const float clipped = std::clamp(span, 2.016f * mm, 25.984f * mm);
                if (span == clipped)
                    continue;
                const auto stretch = unit(delta) * (.48f * (clipped - span));
                move(i, stretch);
                move(i - 1, stretch * -1.f);
            }
            if (!any_moved)
                break;
        }
        const float after = span_error(result);
        const float bending = curve_residual(result, join, mm);
        float peak_turn = 0.f;
        for (unsigned i = 1; i < last; ++i)
            peak_turn = std::max(peak_turn, turning(at(i) - at(i - 1), at(i + 1) - at(i)));
        if (finish_joint ? (peak_turn > .732f || after > std::max(1.8f, initial_error + .48f)) :
            (after >= initial_error - .20f || peak_turn > .732f ||
             ((roof_only || initial_error < 4.5f) && bending > std::max(1.f, initial_bend) + .012f)))
            return false;
        for (unsigned i = 1; i <= last; ++i) {
            const auto p = at(i - 1), q = at(i);
            const float span = length(q - p);
            if (span < .045f * mm || (i > join && (span < 2.002f * mm || span > 26.f * mm)) ||
                (crosses_cavity(a, p, q) && !crosses_cavity(a, input[i - 1].sample.position, input[i].sample.position)))
                return false;
        }
        return true;
    };
    ShaftField shaft_field;
    const auto peer_zone = [&](Vec3f p) { return neck_zone(a, p) || lower_return_zone(a, p); };
    for (std::size_t i = d.guide_curve_count; i < count; ++i) {
        const auto path = fitted_path(i);
        for (unsigned j = fitted_join(i); j + 1 < path.size(); ++j) {
            const auto p = path[j].sample.position, q = path[j + 1].sample.position;
            if (!peer_zone(p) && !peer_zone(q))
                continue;
            const auto direction = unit(q - p);
            const auto samples = std::max(1u, unsigned(std::ceil(length(q - p) / (6.f * mm))));
            for (unsigned k = 0; k < samples; ++k) {
                const auto station = mix(p, q, (float(k) + .5f) / samples);
                if (peer_zone(station))
                    shaft_field[cell_at(station, 7.f * mm, false)].push_back({station, direction, d.curves[i].guide_curve_index});
            }
        }
    }
    const bool has_plait = std::any_of(f.features.begin(), f.features.end(), [](const FeatureRegion &region) {
        return region.kind == FeatureKind::braid_lobe;
    });
    // A wide empty midline between two descending banks identifies a paired
    // tail silhouette independently of its fore-aft tilt and resolution.
    const auto head = a.cranial.head_center;
    const float tail_slice = head.z - 3.2f * a.cranial.skull_radius;
    std::array<unsigned, 3> tail_banks{};
    for (std::size_t i = 0; i < d.guide_curve_count; ++i) {
        const auto path = fitted_path(i);
        for (unsigned j = fitted_join(i); j + 1 < path.size(); ++j) {
            const auto p = path[j].sample.position;
            const auto q = path[j + 1].sample.position;
            if (p.z < tail_slice || q.z >= tail_slice)
                continue;
            const float side = (mix(p, q, (p.z - tail_slice) / (p.z - q.z)).y - head.y) / a.cranial.skull_radius;
            ++tail_banks[side < -1.05f ? 0 : (side > 1.05f ? 2 : 1)];
            break;
        }
    }
    const auto tail_bank = std::min(tail_banks.front(), tail_banks.back());
    const bool paired_tails = tail_bank >= 8 && tail_banks[1] * 8 <= tail_bank;
    parallel_ranges(count, o.thread_count, 128, [&](auto first, auto last) {
        std::vector<DraftPoint> repaired, polished;
        for (auto i = first; i < last; ++i) {
            auto span = extras[i].path.empty() ? fitted_path(i) : std::span<const DraftPoint>(extras[i].path);
            const unsigned cur_join = extras[i].path.empty() ? fitted_join(i) : extras[i].join;
            const auto &curve = d.curves[i];
            if (curve.kind == CurveKind::conformal_undercoat || curve.thin_tier || keep_authored_path(curve))
                continue;
            const bool raised = raised_curve(f, curve);
            if (curve.braid_bundle < 0 && curve.updo_region != MTG_UPDO_COIL) {
                const auto cap = distal_retrace_cap(a, span, cur_join, mm);
                if (cap + 1 < span.size()) {
                    repaired.assign(span.begin(), span.begin() + cap + 1);
                    repaired.back().stream_u = 1.f;
                    extras[i].path.swap(repaired);
                    extras[i].join = cur_join;
                    span = extras[i].path;
                }
            }
            if (fit_envelope(span, cur_join, raised, repaired)) {
                extras[i].path.assign(repaired.begin(), repaired.end());
                extras[i].join = cur_join;
                span = extras[i].path;
            }
            unsigned new_join = cur_join;
            if (polish_residual_angles(span, cur_join, polished, new_join, raised)) {
                extras[i].path = polished;
                extras[i].join = new_join;
                span = extras[i].path;
            }
            if (curve_residual(span, new_join, mm, false) > 1.f &&
                fit_envelope(span, new_join, raised, repaired, true)) {
                extras[i].path.assign(repaired.begin(), repaired.end());
                extras[i].join = new_join;
                span = extras[i].path;
            }
            if (!raised && curve.braid_bundle < 0 && curve.updo_region != MTG_UPDO_COIL) {
                if (reseat_crown_span(a, span, new_join, mm, repaired, new_join) ||
                    fit_envelope(span, new_join, raised, repaired, false, true)) {
                    extras[i].path.swap(repaired);
                    extras[i].join = new_join;
                    span = extras[i].path;
                }
                if (curve.updo_region >= 0)
                    continue;
                if (release_unsupported_tail(a, span, new_join, mm, repaired)) {
                    extras[i].path.swap(repaired);
                    extras[i].join = new_join;
                    span = extras[i].path;
                }
                if (release_folded_tip(a, span, new_join, mm, repaired)) {
                    extras[i].path.swap(repaired);
                    extras[i].join = new_join;
                    span = extras[i].path;
                }
            }
            if (curve.updo_region == MTG_UPDO_COIL || curve.updo_region == MTG_UPDO_CAP)
                continue;
            if (!raised && !paired_tails && !has_plait && curve.braid_bundle < 0 && curve.updo_region < 0 &&
                continue_distal_tip(a, f, curve, span, new_join, mm, repaired)) {
                extras[i].path.swap(repaired);
                extras[i].join = new_join;
                span = extras[i].path;
            }
            if (!raised && curve.braid_bundle < 0 && curve.updo_region < 0 &&
                (release_isolated_neck(a, curve, span, new_join, mm, shaft_field, repaired) ||
                 release_sparse_return(a, curve, span, new_join, mm, shaft_field, repaired))) {
                extras[i].path.swap(repaired);
                extras[i].join = new_join;
                span = extras[i].path;
            }
            ArcStations terminal;
            terminal.set(span);
            const float phase = curve.kind == CurveKind::macro_guide ? .5f : curve.flyaway_key;
            const auto cut = ahoge_return_cut(a, f, curve, span, new_join);
            float cap;
            if (cut) {
                const auto j = std::size_t(cut->station);
                cap = std::lerp(terminal.distance[j], terminal.distance[j + 1], cut->station - float(j));
            } else {
                cap = closed_return_station(a, span, terminal, new_join, raised, mm, phase);
            }
            if ((!cut && open_compact_crown_return(a, curve, span, terminal, new_join, mm, repaired)) ||
                (cap < terminal.distance.back() && trim_free_tip(span, terminal, new_join, cap, mm, repaired, cut.has_value()))) {
                extras[i].path.swap(repaired);
                extras[i].join = new_join;
                span = extras[i].path;
            }
            if (release_compact_crest(a, curve, span, new_join, mm, repaired)) {
                extras[i].path.swap(repaired);
                extras[i].join = new_join;
                span = extras[i].path;
            }
            if (!raised && bed_short_crown_tip(a, curve, span, new_join, mm, repaired)) {
                extras[i].path.swap(repaired);
                extras[i].join = new_join;
                span = extras[i].path;
            }
            if ((raised && (round_terminal_crest(a, curve, span, new_join, mm, repaired) ||
                            fair_raised_crest(a, curve, span, new_join, mm, repaired))) ||
                (!raised && feather_terminal(a, curve, span, fitted_path(curve.guide_curve_index), new_join, mm, has_plait, paired_tails, repaired))) {
                extras[i].path.swap(repaired);
                extras[i].join = new_join;
            }
        }
    });
    for (std::size_t i = 0; i < count; ++i) {
        if (extras[i].path.empty())
            continue;
        if (i >= d.guide_curve_count) {
            const auto updated = points - fitted_path(i).size() + extras[i].path.size();
            if (updated <= point_budget || updated <= points)
                points = updated;
            else
                extras[i].path.clear();
        }
    }
    // Hard constraints are resolved after the optional silhouette edits and
    // their point budget. The parent and guide counts are fixed at this stage.
    parallel_ranges(count, o.thread_count, 96, [&](auto first, auto last) {
        std::vector<DraftPoint> finished, polished;
        for (auto i = first; i < last; ++i) {
            if (d.curves[i].authored_shell_entry)
                continue; // Gap geometry has its own sampling and support checks.
            auto &extra = extras[i];
            auto path = extra.path.empty() ? fitted_path(i) : std::span<const DraftPoint>(extra.path);
            unsigned join = extra.path.empty() ? fitted_join(i) : extra.join;
            if (sampling_fault(path, join, mm).error == 0.f)
                continue;
            const auto solve = [&](std::span<const DraftPoint> candidate, unsigned departure) {
                if (sampling_fault(candidate, departure, mm).error == 0.f) {
                    finished.assign(candidate.begin(), candidate.end());
                } else if (!finish_sampling(a, candidate, departure, mm, finished)) {
                    if (candidate.size() > max_curve_controls ||
                        !polish_residual_angles(candidate, departure, polished, departure, raised_curve(f, d.curves[i])))
                        return false;
                    if (sampling_fault(polished, departure, mm).error == 0.f)
                        finished.swap(polished);
                    else if (!finish_sampling(a, polished, departure, mm, finished))
                        return false;
                }
                // Recovery from the dense rooted rail still has to fit the Auto control budget.
                if (!a.scalp.is_explicit && finished.size() > max_curve_controls)
                    return false;
                extra.path.swap(finished);
                extra.join = departure;
                return true;
            };
            if (solve(path, join))
                continue;
            const auto &curve = d.curves[i];
            if (!extra.path.empty() && solve(fitted_path(i), fitted_join(i)))
                continue;
            // The pre-edit rooted span has the same pin and authored lock.
            // It provides a second fit when a later edit overconstrains the
            // scalp exit or a very tight bend.
            const auto original = path_of(curve);
            if (solve(original, curve.scalp_gather_end))
                continue;
            std::vector<DraftPoint> shifted;
            bool matched = false;
            if (const auto found = siblings.find({curve.lock_id, curve.source_component}); found != siblings.end()) {
                const auto start = path[join].sample.position;
                std::vector<std::pair<float, unsigned>> candidates;
                for (const auto row : found->second) {
                    if (row == i || d.curves[row].kind == CurveKind::conformal_undercoat)
                        continue;
                    const auto donor = fitted_path(row);
                    const auto d0 = start - donor[fitted_join(row)].sample.position;
                    const auto d1 = path.back().sample.position - donor.back().sample.position;
                    candidates.emplace_back(dot(d0, d0) + dot(d1, d1), row);
                }
                std::sort(candidates.begin(), candidates.end());
                const auto attempts = std::min(candidates.size(), std::size_t(12));
                for (std::size_t k = 0; k < attempts; ++k) {
                    const auto row = candidates[k].second;
                    if (align_with_sibling(a, path, join, fitted_path(row), fitted_join(row), mm, false, shifted) &&
                        solve(shifted, fitted_join(row))) {
                        matched = true;
                        break;
                    }
                }
            }
            if (matched)
                continue;
            const auto fault = sampling_fault(path, join, mm);
            if (fault.station > join + 1 && fault.station + 5 >= path.size()) {
                polished.assign(path.begin(), path.begin() + fault.station);
                if (polished.size() >= join + 2) {
                    polished.back().radius = path.back().radius;
                    polished.back().stream_u = 1.f;
                    if (sampling_fault(polished, join, mm).error == 0.f) {
                        extra.path.swap(polished);
                        extra.join = join;
                    }
                }
            }
        }
    });
    parallel_ranges(count, o.thread_count, 96, [&](auto first, auto last) {
        std::vector<DraftPoint> reseated;
        for (auto i = first; i < last; ++i) {
            const auto &curve = d.curves[i];
            if (keep_authored_path(curve) || raised_curve(f, curve) || curve.braid_bundle >= 0 || curve.updo_region >= 0)
                continue;
            auto &extra = extras[i];
            const auto path = extra.path.empty() ? fitted_path(i) : std::span<const DraftPoint>(extra.path);
            const unsigned join = extra.path.empty() ? fitted_join(i) : extra.join;
            unsigned departure = join;
            if (reseat_unsupported_return(a, path, path_of(curve), join, mm, reseated, departure) &&
                sampling_fault(reseated, departure, mm).error == 0.f) {
                extra.path.swap(reseated);
                extra.join = departure;
            }
        }
    });
    const auto final_path = [&](std::size_t row) {
        return extras[row].path.empty() ? fitted_path(row) : std::span<const DraftPoint>(extras[row].path);
    };
    const auto final_join = [&](std::size_t row) { return extras[row].path.empty() ? fitted_join(row) : extras[row].join; };
    // A folded launch can make the local boundary conditions incompatible.
    // Refit that slot from a nearby lane in the same measured lock. This
    // fallback still reconciles an actual pin and validates every new chord.
    std::vector<std::size_t> unresolved;
    for (std::size_t row = 0; row < count; ++row)
        if (sampling_fault(final_path(row), final_join(row), mm).error > 0.f)
            unresolved.push_back(row);
    std::vector<DraftPoint> alternate;
    for (const auto row : unresolved) {
        auto &curve = d.curves[row];
        const auto path = final_path(row);
        const auto join = final_join(row);
        if (keep_authored_path(curve)) {
            ++d.unresolved_sampling_curves;
            continue;
        }
        const auto mid = at_stream(path, .55f).sample.position;
        std::vector<std::pair<float, std::size_t>> candidates;
        for (std::size_t id = 0; id < count; ++id) {
            const auto &near = d.curves[id];
            if (id == row || near.authored_shell_entry || near.source_component != curve.source_component ||
                near.braid_bundle != curve.braid_bundle || near.updo_region != curve.updo_region ||
                near.stem_routed != curve.stem_routed || (near.kind == CurveKind::conformal_undercoat))
                continue;
            const auto donor = final_path(id);
            const float root_gap = length(path.front().sample.position - donor.front().sample.position) / mm;
            const float tip_gap = length(path.back().sample.position - donor.back().sample.position) / mm;
            if (root_gap > 12.f || tip_gap > 21.f)
                continue;
            const float center_gap = length(mid - at_stream(donor, .55f).sample.position) / mm;
            if (center_gap > 17.f || sampling_fault(donor, final_join(id), mm).error > 0.f)
                continue;
            const float score = root_gap + 1.4f * tip_gap + 1.7f * center_gap +
                (curve.lock_id == near.lock_id ? 0.f : 4.f) + (curve.feature == near.feature ? 0.f : 6.f);
            candidates.emplace_back(score, id);
        }
        std::sort(candidates.begin(), candidates.end());
        bool recovered = false;
        for (const auto &[score, id] : candidates) {
            const auto donor = final_path(id);
            if (align_with_sibling(a, path, join, donor, final_join(id), mm, false, alternate) &&
                sampling_fault(alternate, final_join(id), mm).error == 0.f) {
                extras[row].path.swap(alternate);
                extras[row].join = final_join(id);
                recovered = true;
                break;
            }
        }
        if (recovered)
            continue;
        if (!a.scalp.is_explicit && a.explicit_head && a.explicit_head->closed_oriented) {
            // Keep the follicle at its authored scalp coordinate.
            ++d.unresolved_sampling_curves;
            continue;
        }
        for (const auto &[score, id] : candidates) {
            const auto &near = d.curves[id];
            const auto donor = final_path(id);
            const auto start = donor.front().sample.position;
            const auto direction = unit(donor[1].sample.position - start);
            const auto normal = donor.front().sample.outward;
            const Vec3f lateral{direction.y * normal.z - direction.z * normal.y,
                                direction.z * normal.x - direction.x * normal.z,
                                direction.x * normal.y - direction.y * normal.x};
            const auto seed = start + unit(lateral) * (.28f * mm);
            std::optional<ScalpPin> root_pin;
            if (a.scalp.is_explicit) {
                if (curve.pin.triangle < 0 || near.pin.triangle < 0)
                    continue;
                const auto island = a.scalp.face_binding[curve.pin.triangle].island;
                if (a.scalp.face_binding[near.pin.triangle].island != island)
                    continue;
                const auto hit = project_explicit_scalp(a.scalp, seed, .7f * mm,
                    {island, face_normal(a.scalp.mesh, near.pin.triangle), .65f, a.frame.scene_mm(.06f)});
                if (hit)
                    root_pin = hit->pin;
            } else {
                root_pin = pin_to_scalp(a.scalp, seed);
            }
            if (!root_pin)
                continue;
            const auto root = scalp_pin_position(a.scalp, *root_pin);
            const auto radial = a.scalp.is_explicit ? face_normal(a.scalp.mesh, root_pin->triangle)
                                                    : unit(root - a.cranial.head_center);
            const auto origin = a.scalp.is_explicit ? root : root - radial * (.33f * mm);
            if (!ray_cast(a.mesh, a.exterior_bvh, origin, radial, .63f * a.cranial.skull_radius))
                continue;
            alternate.assign(donor.begin(), donor.end());
            const auto departure = final_join(id);
            bool clear = true;
            for (unsigned j = 0; j < alternate.size(); ++j) {
                auto &point = alternate[j];
                const float u = point.stream_u;
                point.sample.position = a.scalp.is_explicit && j == 0 ? root :
                    point.sample.position + (root - start) * (1.f - ease(u / .14f));
                point.radius = at_stream(path, u).radius;
                if (j && (crosses_cavity(a, alternate[j - 1].sample.position, point.sample.position) ||
                          open_head_edit_blocked(a, point.sample.position))) {
                    clear = false;
                    break;
                }
            }
            if (!clear || sampling_fault(alternate, departure, mm).error > 0.f)
                continue;
            curve.pin = *root_pin;
            curve.attachment_component = near.attachment_component;
            extras[row].path.swap(alternate);
            extras[row].join = departure;
            recovered = true;
            break;
        }
        if (!recovered && !a.scalp.is_explicit && !curve.stem_routed && curve.braid_bundle < 0 &&
            curve.updo_region < 0 && curve.kind != CurveKind::conformal_undercoat && !curve.thin_tier &&
            path.back().sample.position.z < head.z - 1.65f * a.cranial.skull_radius) {
            // Retry the narrower silhouette only after the preserved hook has exhausted
            // the normal sampling repairs. The existing scalp pin stays on this lane.
            CurveRefiner refit(a, g);
            std::vector<DraftPoint> original, feathered;
            auto departure = refit.run(curve, path_of(curve), fit_spacing, reference[row], original, false);
            if (feather_terminal(a, curve, original, fitted_path(curve.guide_curve_index), departure, mm,
                                 has_plait, paired_tails, feathered, false))
                original.swap(feathered);
            if (sampling_fault(original, departure, mm).error > 0.f &&
                finish_sampling(a, original, departure, mm, alternate) && alternate.size() <= max_curve_controls)
                original.swap(alternate);
            if (original.size() <= max_curve_controls && sampling_fault(original, departure, mm).error == 0.f) {
                extras[row].path.swap(original);
                extras[row].join = departure;
                recovered = true;
            }
        }
        d.unresolved_sampling_curves += !recovered;
    }
    // Retain local coverage where a recessed shell patch falls between the
    // refined lanes. Move a few nearby filaments through that measured patch
    // while keeping their roots, handoff tangents, and lock silhouettes.
    struct SeamStation { std::uint32_t row, edge; Vec3f position; float t; };
    const float r = a.cranial.skull_radius;
    const float pitch = 7.7f * mm;
    const auto relative = [&](Vec3f p) { return (p - a.cranial.head_center) * (1.f / r); };
    const auto rear = [](Vec3f q) {
        return q.x < -.77f && q.z > -1.31f && q.z < .75f && std::abs(q.y) < .54f;
    };
    const auto crown_seam = [&](Vec3f p, Vec3f q) {
        return q.z > .68f && q.z < 1.48f && std::hypot(q.x, q.y) < 1.04f &&
            (a.parting.split() ? std::abs(a.parting.distance(p)) < .32f * r : std::abs(q.y) < .30f);
    };
    std::unordered_map<CellKey, std::vector<SeamStation>, CellHasher> shafts;
    for (std::size_t i = d.guide_curve_count; i < count; ++i) {
        const auto &curve = d.curves[i];
        if (keep_authored_path(curve) || curve.braid_bundle >= 0 || curve.updo_region == MTG_UPDO_COIL ||
            curve.thin_tier || raised_curve(f, curve))
            continue;
        const auto path = final_path(i);
        for (unsigned j = final_join(i) + 1; j + 1 < path.size(); ++j) {
            const auto x = path[j].sample.position, y = path[j + 1].sample.position;
            const auto q = relative(mix(x, y, .5f));
            if (!rear(q) && !crown_seam(mix(x, y, .5f), q))
                continue;
            const auto stations = std::max(1u, unsigned(std::ceil(length(y - x) / (2.2f * mm))));
            for (unsigned step = 0; step <= stations; ++step) {
                const auto t = float(step) / stations;
                const auto at = mix(x, y, t);
                auto &cell = shafts[cell_at(at, pitch, false)];
                // Keep a spatially varied set of neighbors even in dense cells.
                if (cell.size() < 48) {
                    cell.push_back({std::uint32_t(i), j, at, t});
                } else {
                    // Rotate the bounded sample through the occupied cell.
                    // This retains contributions across multiple locks.
                    const auto slot = (std::uint32_t(i) * 3299u + j * 3511u + step * 3019u) % 103u;
                    if (slot < cell.size())
                        cell[slot] = {std::uint32_t(i), j, at, t};
                }
            }
        }
    }
    std::vector<bool> reseated(count);
    std::unordered_map<CellKey, unsigned, CellHasher> filled;
    std::vector<DraftPoint> seam;
    const auto shell_pitch = 1.8f * mm;
    const auto max_reseat = std::min(std::size_t(1050), (count - d.guide_curve_count) / 48);
    std::array<std::size_t, 2> stitched{};
    std::vector<std::uint32_t> visited(count);
    std::uint32_t sample_id = 0;
    for (const auto &sample : a.exterior_cloud.samples) {
        if (stitched[0] >= max_reseat && stitched[1] >= max_reseat)
            break;
        const auto q = relative(sample.position);
        const bool back = rear(q) && sample.normal.x < -.35f;
        if (stitched[back] >= max_reseat || (!back && (!crown_seam(sample.position, q) || sample.normal.z < .27f)) ||
            aperture_zone(a, sample.position))
            continue;
        const auto tile = cell_at(sample.position, shell_pitch, false);
        if (const auto seen = filled.find(tile); seen != filled.end() && seen->second >= 12)
            continue;
        const auto cell = cell_at(sample.position, pitch, false);
        const auto component = a.faces[sample.ref.face].component;
        const auto target = sample.position - sample.normal * (.24f * mm);
        std::vector<std::pair<float, SeamStation>> neighbors;
        unsigned covered = 0;
        ++sample_id;
        for (int z = -1; z <= 1; ++z)
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x) {
                    const auto found = shafts.find({cell.x + x, cell.y + y, cell.z + z, false});
                    if (found == shafts.end())
                        continue;
                    for (const auto &site : found->second) {
                        if (reseated[site.row] || d.curves[site.row].source_component != component)
                            continue;
                        const auto path = final_path(site.row);
                        const auto left = path[site.edge].sample.position;
                        const auto chord = path[site.edge + 1].sample.position - left;
                        const auto t = std::clamp(dot(target - left, chord) / std::max(1e-20f, dot(chord, chord)), 0.f, 1.f);
                        const auto on_edge = left + chord * t;
                        const auto gap = length(target - on_edge);
                        if (gap < .94f * mm) {
                            if (visited[site.row] != sample_id) {
                                ++covered;
                                visited[site.row] = sample_id;
                            }
                            continue;
                        }
                        if (gap > (back ? 8.4f : 6.1f) * mm)
                            continue;
                        if (dot(path[site.edge].sample.outward, sample.normal) < .43f ||
                            (back && std::abs(path[site.edge + 1].sample.position.z - path[site.edge].sample.position.z) <
                                .33f * length(path[site.edge + 1].sample.position - path[site.edge].sample.position)))
                            continue;
                        neighbors.emplace_back(gap + (d.curves[site.row].kind == CurveKind::conformal_undercoat ? 0.f : .35f * mm),
                                               SeamStation{site.row, site.edge, on_edge, t});
                    }
                }
        if (covered >= 8 || neighbors.empty())
            continue;
        std::stable_sort(neighbors.begin(), neighbors.end(), [](const auto &x, const auto &y) { return x.first < y.first; });
        unsigned accepted = 0;
        for (const auto &[distance, site] : neighbors) {
            if (reseated[site.row])
                continue;
            const auto path = final_path(site.row);
            const auto join = final_join(site.row);
            ArcStations arc;
            arc.set(path);
            const float station = std::lerp(arc.distance[site.edge], arc.distance[site.edge + 1], site.t);
            const float width = std::min({35.f * mm, station - arc.distance[join], arc.distance.back() - station + 4.f * mm});
            if (width < 10.f * mm)
                continue;
            const auto phase = d.curves[site.row].density_key;
            const auto shift = target - site.position + sample.normal * (std::lerp(-.23f, .26f, phase) * mm);
            seam.assign(path.begin(), path.end());
            unsigned first = unsigned(seam.size()), last = 0;
            bool valid = true;
            for (unsigned j = join + 1; j < path.size(); ++j) {
                const float weight = ease(1.f - std::abs(arc.distance[j] - station) / width);
                if (weight <= 0.f)
                    continue;
                const auto p = path[j].sample.position, moved = p + shift * weight;
                if (crosses_part(a, p, moved) || crosses_cavity(a, p, moved)) {
                    valid = false;
                    break;
                }
                seam[j].sample.position = moved;
                first = std::min(first, j);
                last = j;
            }
            if (!valid || last == 0 || sampling_fault(seam, join, mm).error > 0.f ||
                curve_residual(seam, join, mm) > std::max(1.015f, curve_residual(path, join, mm)))
                continue;
            for (unsigned j = first; j <= std::min(last + 1, unsigned(path.size() - 1)); ++j) {
                const auto from = seam[j - 1].sample.position, to = seam[j].sample.position;
                if (crosses_cavity(a, from, to) || !source_span_supported(a, from, to, 4.2f * mm, component) ||
                    open_head_edit_blocked(a, to)) {
                    valid = false;
                    break;
                }
            }
            if (!valid)
                continue;
            extras[site.row].path.swap(seam);
            extras[site.row].join = join;
            reseated[site.row] = true;
            ++stitched[back];
            if (++accepted >= 12 - covered || stitched[back] >= max_reseat)
                break;
        }
        if (accepted)
            filled[tile] += accepted;
    }
    points = 0;
    for (std::size_t i = 0; i < count; ++i)
        points += final_path(i).size();
    if (points > INT32_MAX)
        throw SolveError(MTG_LIMIT_EXCEEDED, "Refined groom exceeds Blender's point domain");
    std::vector<DraftPoint> packed;
    packed.reserve(points);
    for (std::size_t i = 0; i < count; ++i) {
        auto &c = d.curves[i];
        const auto &extra = extras[i];
        const auto span = extra.path.empty() ? fitted_path(i) : std::span<const DraftPoint>(extra.path);
        c.points = {std::uint32_t(packed.size()), std::uint32_t(span.size())};
        c.scalp_gather_end = extra.path.empty() ? fitted_join(i) : extra.join;
        packed.insert(packed.end(), span.begin(), span.end());
    }
    d.points.swap(packed);
    refine_diagnostics.refine_ms = refine_elapsed(refine_start);
    if (a.explicit_head || a.scalp.is_explicit) {
        const auto clearance_start = PostpassClock::now();
        const bool authored_clearance = a.scalp.is_explicit || !a.explicit_head->closed_oriented;
        std::vector<TubeClearance> results(count);
        std::vector<std::uint8_t> pin_diagnostics(authored_clearance ? count : 0);
        std::vector<unsigned> keeps(count);
        parallel_ranges(count, o.thread_count, 128, [&](auto first, auto last) {
            std::vector<Vec3f> offsets;
            std::vector<unsigned> votes;
            for (auto i = first; i < last; ++i) {
                const auto &curve = d.curves[i];
                const auto path = std::span(d.points).subspan(curve.points.first, curve.points.count);
                if (authored_clearance) {
                    const auto result = clear_authored_tube(a, curve, path, offsets, votes, keeps[i]);
                    results[i] = result.result;
                    if (curve.authored_shell_entry && (result.result == TubeClearance::adjusted ||
                                                       result.result == TubeClearance::trimmed)) {
                        bool valid = authored_root_prefix_supported(a, curve.pin, path.first(curve.authored_shell_entry + 1));
                        const auto size = keeps[i] ? keeps[i] : path.size();
                        for (std::size_t j = curve.authored_shell_entry + 1; valid && j < size; ++j) {
                            const auto &from = path[j - 1].sample;
                            const auto &to = path[j].sample;
                            if (j <= curve.scalp_gather_end) {
                                valid = scalp_approach_supported(a, from.position, to.position) &&
                                    !crosses_part(a, from.position, to.position);
                            } else {
                                const auto component = to.support.face >= 0 ? a.faces[to.support.face].component : invalid_id;
                                valid = !crosses_cavity(a, from.position, to.position) &&
                                    source_span_supported(a, from.position, to.position, 4.5f * mm, component);
                            }
                        }
                        if (!valid)
                            results[i] = TubeClearance::no_clear_prefix;
                    }
                    pin_diagnostics[i] = std::uint8_t(result.invalid_pin) | (std::uint8_t(result.head_launch) << 1);
                } else {
                    results[i] = clear_curve_tube(a, o, path, offsets, votes, keeps[i]);
                }
            }
        });
        for (const auto result : results) {
            refine_diagnostics.adjusted += result == TubeClearance::adjusted;
            refine_diagnostics.trimmed += result == TubeClearance::trimmed;
            refine_diagnostics.blocked_roots += result == TubeClearance::blocked_pin;
        }
        const auto blocked = [](TubeClearance result) {
            return result == TubeClearance::blocked_pin || result == TubeClearance::no_clear_prefix;
        };
        if (a.scalp.is_explicit) {
            for (std::size_t i = 0; i < count; ++i) {
                refine_diagnostics.invalid_scalp_pins += (pin_diagnostics[i] & 1) != 0;
                if (blocked(results[i]) || blocked(results[d.curves[i].guide_curve_index]))
                    continue;
                refine_diagnostics.contact_launches += (pin_diagnostics[i] & 2) != 0;
                refine_diagnostics.surviving_scalp_roots += d.curves[i].pin.triangle >= 0;
            }
        }
        const bool reject = std::any_of(results.begin(), results.end(), blocked);
        if (refine_diagnostics.trimmed || reject) {
            std::vector<CurveId> guide_remap(d.guide_curve_count, invalid_id);
            std::vector<LockId> lock_remap(d.guide_curve_count, invalid_id);
            CurveId guides = 0;
            LockId locks = 0;
            std::size_t points_written = 0, curves_written = 0;
            for (std::size_t i = 0; i < count; ++i) {
                auto curve = d.curves[i];
                if (blocked(results[i]) || (i >= d.guide_curve_count && guide_remap[curve.guide_curve_index] < 0))
                    continue;
                if (i < d.guide_curve_count) {
                    guide_remap[i] = guides++;
                    if (lock_remap[curve.lock_id] < 0)
                        lock_remap[curve.lock_id] = locks++;
                }
                const auto size = keeps[i] ? keeps[i] : curve.points.count;
                const auto first = d.points.begin() + curve.points.first;
                if (points_written != curve.points.first)
                    std::move(first, first + size, d.points.begin() + points_written);
                curve.points = {std::uint32_t(points_written), size};
                curve.scalp_gather_end = std::min(curve.scalp_gather_end, size - 2);
                curve.guide_curve_index = guide_remap[curve.guide_curve_index];
                if (reject)
                    curve.lock_id = lock_remap[curve.lock_id];
                points_written += size;
                d.curves[curves_written++] = curve;
            }
            if (!guides || curves_written == std::size_t(guides))
                throw SolveError(MTG_NO_GROOM, a.scalp.is_explicit ?
                    "Explicit scalp and collision guards leave insufficient supported roots" :
                    "Head barrier leaves no complete pinned groom");
            refine_diagnostics.rejected = std::uint32_t(count - curves_written);
            refine_diagnostics.rejected_render = refine_diagnostics.rejected - (d.guide_curve_count - guides);
            d.guide_curve_count = guides;
            d.curves.resize(curves_written);
            d.points.resize(points_written);
        }
        refine_diagnostics.clearance_ms = refine_elapsed(clearance_start);
    }
    return crown_ms;
}
} // namespace mtg
