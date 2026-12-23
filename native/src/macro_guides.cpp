// SPDX-License-Identifier: Apache-2.0
// Sparse controls for the *finished* head groom. All fitting distances are in
// skull radii. Only the final pin, support samples and collision tests use the
// canonical mesh frame. Nothing here edits a render control or its provenance.
#include "precision_internal.hpp"

#include <map>
#include <queue>
#include <tuple>

namespace mtg {
namespace {
using namespace precision_detail;
using Line = std::vector<Vec3f>;
using Path = std::vector<DraftPoint>;
using Domain = std::array<int, 5>; // bank, updo, plait, foreground tier, scalp island
constexpr int max_controls = 24;
constexpr int max_masters = 640;
constexpr int stations = 25;
constexpr int edges = stations - 1;
constexpr float radians = std::numbers::pi_v<float> / 180.f;
float sq(Vec3f v) { return dot(v, v); }

// Rotate the transverse axis with the fitted cap, not the hair's bounding box
// (which can include a very long asymmetric tail). Interpolate the same ridge
// in that frame for follicle assignment, prefix routing and cubic validation.
struct Chart {
    const SourceAnalysis &a;
    Vec3f center, side;
    float radius, mm;
    explicit Chart(const SourceAnalysis &source) : a(source), center(a.cranial.head_center),
        radius(a.cranial.skull_radius), mm(a.frame.scene_mm(1) / radius) {
        Vec3d sum{};
        for (auto v : a.scalp.mesh.vertices) {
            sum.y += v.y - center.y;
            sum.z += v.z - center.z;
        }
        side = sum.z > 0 ? unit({0, float(sum.z), -float(sum.y)}) : Vec3f{0, 1, 0};
    }
    Vec3f local(Vec3f p) const { return (p - center) * (1.f / radius); }
    Vec3f canonical(Vec3f p) const { return center + p * radius; }
    float distance(Vec3f p) const {
        const auto q = canonical(p);
        const auto k = a.parting.at(q.x);
        return dot(side, q - Vec3f{k.x, k.y, k.z}) / radius;
    }
    int bank(Vec3f p) const { return a.parting.split() && distance(p) >= 0.f; }
    Vec3f normal(const ScalpPin &pin) const {
        const auto &m = a.scalp.mesh;
        const auto [i, j, k] = m.triangles[pin.triangle];
        const auto p = m.vertices[i];
        auto n = unit(cross(m.vertices[j] - p, m.vertices[k] - p));
        return !a.scalp.is_explicit && dot(n, p - center) < 0.f ? n * -1.f : n;
    }
};

float resample(std::span<const Vec3f> p, std::span<Vec3f> q) {
    float arc = 0;
    for (std::size_t j = 1; j < p.size(); ++j)
        arc += length(p[j] - p[j - 1]);
    q.front() = p.front();
    q.back() = p.back();
    std::size_t j = 1;
    float start = 0.f, width = length(p[1] - p[0]);
    for (std::size_t i = 1; i + 1 < q.size(); ++i) {
        const float s = arc * float(i) / float(q.size() - 1);
        while (j + 1 < p.size() && s > start + width) {
            start += width;
            ++j;
            width = length(p[j] - p[j - 1]);
        }
        q[i] = mix(p[j - 1], p[j], std::clamp((s - start) / std::max(width, 1e-12f), 0.f, 1.f));
    }
    return arc;
}

void evaluate(const Chart &c, std::span<const DraftPoint> path, int steps, Line &out) {
    out.clear();
    out.push_back(c.local(path[0].sample.position));
    for (unsigned i = 0; i + 3 < path.size(); ++i) {
        const auto [a, b, d, e] = guide_bezier_span(path, i);
        for (int j = 1; j <= steps; ++j) {
            const float v = float(j) / steps, u = 1.f - v;
            out.push_back(c.local((a * u + b * (3.f * v)) * (u * u) + (d * (3.f * u) + e * v) * (v * v)));
        }
    }
}

struct Track {
    std::array<Vec3f, stations> p;
    std::array<Vec3f, edges> t;
    float arc{};
    void set(std::span<const Vec3f> line) {
        resample(line, p);
        arc = 0;
        for (int i = 0; i < edges; ++i) {
            t[i] = unit(p[i + 1] - p[i]);
            arc += length(p[i + 1] - p[i]);
        }
    }
};

struct Lane {
    Track track;
    int domain{}, group{};
    bool clean{}, ahoge{}, tied{};
};
struct Master {
    DraftCurve curve;
    Path path;
    Track track;
    Vec3f launch;
    int domain{};
    float quality{};
    bool forward{}, ahoge{};
};

// Solve (I + .39 D2^T D2) q = p with Dirichlet endpoints. Eliminate the
// endpoints first; the remaining Cholesky factor has just two subdiagonals.
void smooth_controls(Line &q) {
    const int end = int(q.size()) - 1;
    constexpr float w = .39f;
    std::array<float, max_controls> diag{}, sub{}, second{};
    q[1] = q[1] + q[0] * (2 * w);
    q[2] = q[2] - q[0] * w;
    q[end - 1] = q[end - 1] + q[end] * (2 * w);
    q[end - 2] = q[end - 2] - q[end] * w;
    for (int i = 1; i < end; ++i) {
        if (i > 2) {
            second[i] = w / diag[i - 2];
            q[i] = q[i] - q[i - 2] * second[i];
        }
        if (i > 1) {
            sub[i] = (-4 * w - second[i] * sub[i - 1]) / diag[i - 1];
            q[i] = q[i] - q[i - 1] * sub[i];
        }
        const float d = 1.f + (i == 1 || i == end - 1 ? 5 : 6) * w;
        diag[i] = std::sqrt(d - sub[i] * sub[i] - second[i] * second[i]);
        q[i] = q[i] * (1.f / diag[i]);
    }
    for (int i = end - 1; i > 0; --i) {
        if (i + 2 < end)
            q[i] = q[i] - q[i + 2] * second[i + 2];
        q[i] = (q[i] - q[i + 1] * sub[i + 1]) * (1.f / diag[i]);
    }
}

// Pitch is elevation from the tangent plane, measured against the actual pin
// triangle. Diffuse excess bend before projecting the remaining tangent cones.
Line fair(std::span<const Vec3f> line, Vec3f normal) {
    float arc = 0;
    for (std::size_t j = 1; j < line.size(); ++j)
        arc += length(line[j] - line[j - 1]);
    // Give short wisps 14 CVs; reserve the extra knots for long free curls.
    const int n = arc < .35f ? 13 : int(std::clamp(std::ceil(arc / .268f), 15.f, float(max_controls - 1)));
    Line target(n + 1), q(n + 1), t(n);
    resample(line, target);
    auto smoothed = target;
    smooth_controls(smoothed);
    const float step = resample(smoothed, q) / n;
    for (int i = 0; i < n; ++i)
        t[i] = unit(q[i + 1] - q[i]);
    const float vertical = dot(t[0], normal);
    const auto tangent = unit(t[0] - normal * vertical);
    const float lift = std::clamp(vertical, .265f, .761f);
    t[0] = tangent * std::sqrt(1.f - lift * lift) + normal * lift;
    for (int pass = 0; pass < 7; ++pass) {
        bool sharp = false;
        for (int i = 1; i < n; ++i)
            sharp |= dot(t[i - 1], t[i]) < .76f;
        if (!sharp)
            break;
        auto prev = t[0];
        for (int i = 1; i < n; ++i) {
            const auto cur = t[i];
            t[i] = unit(cur * .52f + (prev + t[std::min(i + 1, n - 1)]) * .24f);
            prev = cur;
        }
    }
    Vec3f sum{};
    float fit = 0, weight = 0;
    constexpr float cone = .747f; // 41.7 degrees, below the visible Finish gate.
    for (int i = 0; i < n; ++i) {
        if (i && dot(t[i - 1], t[i]) < cone) {
            const auto prev = t[i - 1];
            const auto ortho = unit(t[i] - prev * dot(prev, t[i]));
            t[i] = prev * cone + ortho * std::sqrt(1 - cone * cone);
        }
        sum = sum + t[i];
        fit += dot(sum, target[i + 1] - target.front());
        weight += sq(sum);
    }
    const float spacing = std::clamp(fit / std::max(weight, 1e-8f), .94f * step, 1.06f * step);
    for (int i = 0; i < n; ++i)
        q[i + 1] = q[i] + t[i] * spacing;
    return q;
}

// Rebuild only a proposed master. Interpolate the donor's real support,
// radius and depth rather than copying a render row's point indices.
bool finish_master(const Chart &c, const DraftCurve &source, std::span<const DraftPoint> donor,
                   const ScalpPin &pin, const Line &q, float fraction, Master &m) {
    const int n = int(q.size()) - 1;
    const int join = std::clamp(int(std::lround(fraction * n)), 2, std::min(8, n - 1));
    const auto normal = c.normal(pin), launch = unit(q[1] - q[0]);
    const auto pitch = dot(normal, launch);
    if (!(pitch > .26f && pitch < .765f))
        return false;
    float prefix = 0, turn = 0, arc = 0;
    auto prev = launch;
    for (int i = 0; i < n; ++i) {
        const auto u = unit(q[i + 1] - q[i]);
        const float cosine = dot(prev, u);
        if (!(cosine > .744f) || (i < join + 4 && dot(u, launch) < -.195f))
            return false;
        if (i) {
            const float bend = std::acos(std::min(1.f, cosine));
            turn += bend;
            if (i <= join + 2)
                prefix += bend;
        }
        arc += length(q[i + 1] - q[i]);
        prev = u;
    }
    // An individually smooth launch can still double back cumulatively.
    // Test the control polygon, allowing intentional wraps in the coil.
    const float min_chord = turn > 269.5f * radians ? .455f : .405f;
    if (prefix > 109.5f * radians || arc < .1f ||
        (source.updo_region != MTG_UPDO_COIL && length(q.back() - q.front()) < min_chord * arc))
        return false;
    m.curve = source;
    m.curve.kind = CurveKind::macro_guide;
    m.curve.pin = pin;
    m.curve.pin.uv = scalp_pin_uv(c.a.scalp, pin.triangle, pin.barycentric);
    m.curve.scalp_gather_end = unsigned(join);
    m.curve.authored_shell_entry = 0;
    m.launch = unit(launch - normal * pitch);
    m.quality = std::exp(-.0028f * prefix / radians);
    m.path.resize(q.size());
    ArcStations along;
    along.set(donor);
    std::size_t j = 0;
    for (int i = 0; i <= n; ++i) {
        auto &point = m.path[i];
        point = along.sample_at(donor, along.distance.back() * (float(i) / n), j);
        point.sample.position = c.canonical(q[i]);
        if (m.forward && i < join) {
            point.sample.outward = unit(q[i]);
            point.sample.support = {};
        }
    }
    m.path.front().sample.position = scalp_pin_position(c.a.scalp, pin);
    Line samples;
    evaluate(c, m.path, 18, samples);
    const auto side = c.bank(q.front());
    if (c.a.parting.split())
        for (auto p : samples)
            if (sq(p) < 1.321f * 1.321f && c.bank(p) != side)
                return false;
    if (!guide_tube_clear(c.a, m.curve, m.path))
        return false;
    evaluate(c, m.path, 4, samples);
    m.track.set(samples);
    return true;
}

// Counter-based sampling: changing the range scheduler or thread count must
// never change a reservoir, a tie-break, or an accumulation order.
float draw(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return float((x >> 9) + 1) / 8388609.f;
}

struct Population {
    const Chart &c;
    const GroomDraft &d;
    std::vector<Lane> lanes;
    std::vector<Domain> domains;
    std::vector<std::vector<int>> groups, render;

    std::span<const DraftPoint> path(int i) const {
        const auto range = d.curves[i].points;
        return std::span(d.points).subspan(range.first, range.count);
    }
    Population(const Chart &chart, const FlowAndFeatures &flow, const GroomDraft &draft, unsigned threads)
        : c(chart), d(draft), lanes(d.curves.size()) {
        parallel_ranges(lanes.size(), threads, 96, [&](auto first, auto last) {
            Line line;
            for (auto i = first; i < last; ++i) {
                auto &x = lanes[i].track;
                evaluate(c, path(int(i)), 4, line);
                x.set(line);
                const auto &curve = d.curves[i];
                const float pitch = dot(x.t[0], c.normal(curve.pin));
                bool ok = x.arc > .29f && pitch > -.4f && pitch < .965f &&
                    (curve.updo_region == MTG_UPDO_COIL || length(x.p.back() - x.p[0]) > .39f * x.arc);
                for (int j = 1; j < edges && ok; ++j)
                    ok = dot(x.t[j - 1], x.t[j]) > -.174f && (j > 4 || dot(x.t[0], x.t[j]) > -.55f);
                lanes[i].clean = ok;
                if (!flow.retain_braid_graph && !flow.tail_ties.empty() && !d.tracked_plaits && x.arc > .85f) {
                    const auto exit = path(int(i))[curve.scalp_gather_end].sample.position - c.center;
                    lanes[i].tied = std::ranges::any_of(flow.tail_ties, [&](const TailTie &tie) {
                        return length(exit - tie.center) <= tie.radius;
                    });
                }
                lanes[i].ahoge = (curve.stem_routed && length(curve.plume_width_axis) > .5f) ||
                                  (curve.feature >= 0 && flow.features[curve.feature].kind == FeatureKind::ahoge);
            }
        });
        std::map<Domain, int> partition;
        std::map<std::tuple<int, LockId, ComponentId, bool>, int> cells;
        for (int i = 0; i < int(lanes.size()); ++i) {
            const auto &curve = d.curves[i];
            auto &lane = lanes[i];
            const auto &scalp = c.a.scalp;
            const int island = scalp.is_explicit ? scalp.face_binding[curve.pin.triangle].island : 0;
            Domain key{c.bank(lane.track.p[0]), curve.updo_region, curve.braid_bundle, curve.foreground_tier, island};
            auto [it, fresh] = partition.try_emplace(key, int(domains.size()));
            if (fresh) {
                domains.push_back(key);
                render.emplace_back();
            }
            lane.domain = it->second;
            if (unsigned(i) >= d.guide_curve_count)
                render[lane.domain].push_back(i);
            const auto cell = std::tuple(lane.domain, curve.lock_id, curve.source_component, lane.ahoge);
            auto [g, added] = cells.try_emplace(cell, int(groups.size()));
            if (added)
                groups.emplace_back();
            lane.group = g->second;
            groups[lane.group].push_back(i);
        }
    }

    // Anchored, tangent-gated Frechet estimate. Even at a common tie, two
    // different winding phases are never averaged. A singleton is a medoid.
    bool fit(int row, Master &m) const {
        const auto &lane = lanes[row];
        const auto &x = lane.track;
        const auto &curve = d.curves[row];
        const auto donor = path(row);
        // A long tail can spend less than one uniform master interval on
        // the whole neck. Preserve its native collar and early arch as
        // separate knots, then fit the remaining length at coarser spacing.
        if (lane.tied && donor.size() > curve.scalp_gather_end + 5) {
            Line q(max_controls);
            const auto join = curve.scalp_gather_end;
            q[0] = x.p[0];
            q[1] = c.local(donor[join / 2].sample.position);
            q[2] = c.local(donor[join].sample.position);
            q[3] = c.local(donor[join + 2].sample.position);
            Line distal;
            for (std::size_t i = join + 4; i < donor.size(); ++i)
                distal.push_back(c.local(donor[i].sample.position));
            resample(distal, std::span(q).subspan(4));
            smooth_controls(q);
            q[2] = mix(q[2], c.local(donor[join].sample.position), .54f);
            for (int pass = 0; pass < 6; ++pass)
                for (int i = 1; i + 1 < max_controls; ++i)
                    if (i != 2 && dot(unit(q[i] - q[i - 1]), unit(q[i + 1] - q[i])) < .76f)
                        q[i] = mix(q[i], (q[i - 1] + q[i + 1]) * .5f, .36f);
            m.forward = true;
            if (finish_master(c, curve, donor, curve.pin, q, 2.f / (max_controls - 1), m)) {
                m.domain = lane.domain;
                return true;
            }
            return false;
        }
        const auto &group = groups[lane.group];
        std::vector<std::pair<float, int>> near;
        for (auto j : group) {
            const auto &y = lanes[j].track;
            if (!lanes[j].clean || std::abs(x.arc - y.arc) >= .23f * x.arc)
                continue;
            const float delta = sq(x.p[0] - y.p[0]) + .4225f * sq(x.p[8] - y.p[8]) +
                                .2025f * sq(x.p.back() - y.p.back());
            near.emplace_back(delta, j);
        }
        const auto count = std::min<std::size_t>(near.size(), 24);
        std::partial_sort(near.begin(), near.begin() + count, near.end());
        std::array<Vec3f, stations> mean{};
        float total = 0;
        int support = 0;
        for (std::size_t k = 0; k < count; ++k) {
            const auto &y = lanes[near[k].second].track;
            float cosine = 0, peak = 0, distance = 0;
            for (int i = 0; i < edges; ++i) {
                const auto co = dot(x.t[i], y.t[i]);
                if (co < .72f) {
                    cosine = 0;
                    break;
                }
                cosine += co / edges;
            }
            if (cosine < .895f)
                continue;
            for (int i = 0; i < stations; ++i) {
                const float diff = length(x.p[i] - y.p[i]);
                peak = std::max(diff, peak);
                distance += diff / stations;
            }
            if (peak > .07f + .16f * x.arc)
                continue;
            const float w = std::exp(-distance / (.035f + .043f * x.arc) - 4.f * (1.f - cosine));
            for (int i = 0; i < stations; ++i)
                mean[i] = mean[i] + y.p[i] * w;
            total += w;
            ++support;
        }
        if (!support)
            return false;
        const auto offset = x.p[0] - mean[0] * (1.f / total);
        for (int i = 0; i < stations; ++i) {
            const float u = 1.f - float(i) / edges;
            mean[i] = mix(x.p[i], mean[i] * (1.f / total) + offset * (u * u * u * u), .68f);
        }
        mean[0] = x.p[0];
        auto q = fair(mean, c.normal(curve.pin));
        std::array<Vec3f, stations> check;
        resample(q, check);
        float cost = 0;
        for (int i = 0; i < stations; ++i) {
            const float err = length(check[i] - x.p[i]) / x.arc;
            if (err > .28f)
                return false;
            cost += err / stations;
        }
        ArcStations arc;
        arc.set(donor);
        const float fraction = arc.distance[curve.scalp_gather_end] / arc.distance.back();
        if (cost > .097f || !finish_master(c, curve, donor, curve.pin, q, fraction, m))
            return false;
        m.domain = lane.domain;
        m.ahoge = lane.ahoge;
        m.quality *= (.67f + .33f * std::min(1.f, std::log10(1.f + support))) * std::exp(-5 * cost);
        return true;
    }

    // Some minor braid phases have only ridge-straddling exemplars. Search
    // nearby triangles on the original bank for the least displaced launch
    // that clears the cap before winding over the part. Preserve the measured
    // distal phase instead of reflecting it or borrowing the other braid.
    bool boundary_medoid(int row, Master &m) const {
        const auto &lane = lanes[row];
        const auto &curve = d.curves[row];
        const auto &x = lane.track;
        ArcStations arc;
        arc.set(path(row));
        const float fraction = arc.distance[curve.scalp_gather_end] / arc.distance.back();
        if (finish_master(c, curve, path(row), curve.pin, fair(x.p, c.normal(curve.pin)), fraction, m)) {
            m.domain = lane.domain;
            m.ahoge = lane.ahoge;
            return true;
        }
        if (curve.braid_bundle < 0 || !c.a.parting.split() || c.a.scalp.is_explicit)
            return false;
        const auto &mesh = c.a.scalp.mesh;
        const auto bank = domains[lane.domain][0];
        std::vector<std::pair<float, int>> sites;
        for (int i = 0; i < int(mesh.triangles.size()); ++i) {
            const auto &tri = mesh.triangles[i];
            const auto root = c.local((mesh.vertices[tri[0]] + mesh.vertices[tri[1]] + mesh.vertices[tri[2]]) * (1.f / 3));
            const float dist = length(root - x.p[0]);
            if (dist < .32f && std::all_of(tri.begin(), tri.end(), [&](int j) { return c.bank(c.local(mesh.vertices[j])) == bank; }))
                sites.emplace_back(dist, i);
        }
        std::sort(sites.begin(), sites.end());
        float best = INFINITY;
        for (auto [distance, face] : sites) {
            const ScalpPin pin{face, {1.f / 3, 1.f / 3, 1.f / 3}};
            const auto root = c.local(scalp_pin_position(c.a.scalp, pin));
            for (float shell : {1.37f, 1.45f, 1.53f}) {
                for (int handoff : {1, 4, 6, 9}) {
                    auto line = x.p;
                    for (int i = 0; i < handoff; ++i)
                        line[i] = mix(root, x.p[handoff], float(i) / handoff);
                    for (int i = 1; i < stations; ++i)
                        line[i] = unit(line[i]) * std::max(shell, length(line[i]));
                    const auto q = fair(line, c.normal(pin));
                    Master trial;
                    if (!finish_master(c, curve, path(row), pin, q, fraction, trial))
                        continue;
                    float cost = .45f * distance;
                    for (int j = 0; j < stations; ++j)
                        cost += length(trial.track.p[j] - x.p[j]) / stations;
                    if (cost < best) {
                        m = std::move(trial);
                        m.domain = lane.domain;
                        best = cost;
                    }
                }
            }
        }
        return std::isfinite(best);
    }

    std::vector<Master> candidates(int budget, const SolveOptions &o) const {
        std::vector<std::pair<float, int>> order;
        for (int i = 0; i < int(lanes.size()); ++i) {
            const auto &lane = lanes[i];
            if (!lane.clean || render[lane.domain].empty())
                continue;
            const float weight = lane.tied ? 2.4f : unsigned(i) < d.guide_curve_count ? 2.6f : 1.f;
            order.emplace_back(-std::log(draw(o.seed + unsigned(i))) * std::sqrt(float(groups[lane.group].size())) / weight, i);
        }
        const auto size = std::min(order.size(), std::size_t(budget * 19));
        std::partial_sort(order.begin(), order.begin() + size, order.end());
        std::vector<Master> pool(size);
        parallel_ranges(size, o.thread_count, 32, [&](auto first, auto last) {
            for (auto i = first; i < last; ++i)
                if (!fit(order[i].second, pool[i]))
                    pool[i].path.clear();
        });
        std::erase_if(pool, [](const auto &m) { return m.path.empty(); });
        std::vector<int> count(domains.size());
        for (const auto &m : pool)
            ++count[m.domain];
        for (int k = 0; k < int(domains.size()); ++k) {
            if (count[k] || render[k].empty())
                continue;
            // Search a stratified set even if the rare cell lost every draw.
            const auto &rows = render[k];
            const auto step = std::max<std::size_t>(1, rows.size() / 48);
            for (std::size_t i = 0; i < rows.size() && count[k] < 16; i += step) {
                Master m;
                if (boundary_medoid(rows[i], m)) {
                    pool.push_back(std::move(m));
                    ++count[k];
                }
            }
        }
        return pool;
    }
};

struct Segment { Vec3f start, direction; float size; };
// Closest pair on finite chords (including endpoint/edge contacts).
bool contact(const Segment &a, const Segment &b, float limit) {
    const float co = dot(a.direction, b.direction);
    if (co > .001f || co < -.767f)
        return false;
    const auto delta = a.start - b.start;
    const float da = dot(delta, a.direction), db = dot(delta, b.direction);
    float s = std::clamp((co * db - da) / (1.f - co * co), 0.f, a.size);
    const float t = std::clamp(db + s * co, 0.f, b.size);
    s = std::clamp(co * t - da, 0.f, a.size);
    return sq(delta + a.direction * s - b.direction * t) <= limit * limit;
}

// Lazy conflict graph. Only a candidate reaching the head of the queue needs
// to be flattened, and it need only be compared to already accepted splines.
struct Selection {
    const Chart &chart;
    float mm, pitch;
    std::vector<Master> chosen;
    std::unordered_map<CellKey, std::vector<Segment>, CellHasher> grid;
    explicit Selection(const Chart &c) : chart(c), mm(std::clamp(c.mm, .0005f, .025f)), pitch(10.f * mm) {}

    void flatten(Vec3f a, Vec3f b, Vec3f c, Vec3f d, std::vector<Segment> &out, int depth = 0) const {
        const auto v = d - a;
        const float l = length(v), flat = .035f * mm;
        if (depth < 18 && (l > 7.5f * mm || sq(b - a - v * (1.f / 3)) > flat * flat ||
                          sq(c - a - v * (2.f / 3)) > flat * flat)) {
            const auto p = (a + b) * .5f, q = (b + c) * .5f, r = (c + d) * .5f;
            const auto left = (p + q) * .5f, right = (q + r) * .5f, middle = (left + right) * .5f;
            flatten(a, p, left, middle, out, depth + 1);
            flatten(middle, right, r, d, out, depth + 1);
        } else if (l > 1e-9f)
            out.push_back({a, v * (1 / l), l});
    }
    CellKey cell(const Segment &s) const {
        return cell_at(s.start + s.direction * (.5f * s.size), pitch, false);
    }
    bool accept(Master &m) {
        for (const auto &x : chosen) {
            const float gap = length(x.track.p[0] - m.track.p[0]);
            if (gap < .016f || (x.domain == m.domain && gap < 6.01f * mm && dot(x.launch, m.launch) < -.498f))
                return false;
        }
        std::vector<Segment> segments;
        for (unsigned i = 0; i + 3 < m.path.size(); ++i) {
            const auto [a, b, c, d] = guide_bezier_span(m.path, i);
            flatten(chart.local(a), chart.local(b), chart.local(c), chart.local(d), segments);
        }
        // Midpoints of conflicting chords are at most (7.5 + 1.5) mm apart.
        for (const auto &s : segments) {
            auto k = cell(s);
            for (int x = -1; x <= 1; ++x)
                for (int y = -1; y <= 1; ++y)
                    for (int z = -1; z <= 1; ++z) {
                        const auto it = grid.find({k.x + x, k.y + y, k.z + z, 0});
                        if (it != grid.end())
                            for (const auto &other : it->second)
                                if (contact(s, other, 1.51f * mm))
                                    return false;
                    }
        }
        for (const auto &s : segments)
            grid[cell(s)].push_back(s);
        chosen.push_back(std::move(m));
        return true;
    }
};

// Squared shape distance in the same normalized-arc representation used by
// binding. A cheaper projection suffices for the facility-location graph.
float shape_distance(const Track &a, const Track &b) {
    float cost = .27f * sq(a.p[0] - b.p[0]) + sq(a.p.back() - b.p.back()) / 7.f;
    for (int i = 0; i < edges; i += 4)
        cost += sq(a.p[i] - b.p[i]) / 7.f + .018f * sq(a.t[i] - b.t[i]);
    return cost;
}

void select_spines(const Population &pop, int budget, const SolveOptions &o, Selection &result) {
    auto pool = pop.candidates(budget, o);
    std::vector<std::vector<int>> eligible(pop.domains.size());
    for (int i = 0; i < int(pool.size()); ++i)
        eligible[pool[i].domain].push_back(i);
    // Stratified, saturating coverage of dense *render* trajectories. Top-36
    // sparsification is only for selection, never for the final assignment.
    const auto first_render = pop.d.guide_curve_count;
    const auto stride = std::max<std::size_t>(1, (pop.lanes.size() - first_render) / 6000);
    using Offers = std::vector<std::pair<float, int>>;
    std::vector<Offers> graph((pop.lanes.size() - first_render + stride - 1) / stride);
    parallel_ranges(graph.size(), o.thread_count, 32, [&](auto first, auto last) {
        Offers offers;
        for (auto i = first; i < last; ++i) {
            const auto &lane = pop.lanes[first_render + i * stride];
            offers.clear();
            for (auto j : eligible[lane.domain])
                offers.emplace_back(shape_distance(lane.track, pool[j].track), j);
            if (offers.size() > 36) {
                std::nth_element(offers.begin(), offers.begin() + 36, offers.end());
                offers.resize(36);
            }
            for (auto [cost, j] : offers)
                graph[i].emplace_back(std::exp(-std::sqrt(cost) / .29f), j);
        }
    });
    struct Score {
        float gain{}, root{1e6f}, shape{1e6f};
        Offers served;
    };
    std::vector<Score> score(pool.size());
    std::vector<float> best(graph.size());
    for (int i = 0; i < int(graph.size()); ++i)
        for (auto [v, j] : graph[i]) {
            score[j].gain += v;
            score[j].served.emplace_back(v, i);
        }
    std::vector<int> covered(pop.domains.size());
    std::vector<bool> has_ahoge(pop.domains.size());
    std::vector<float> balance(pop.domains.size());
    std::vector<int> live(pool.size());
    std::iota(live.begin(), live.end(), 0);
    while (!live.empty() && int(result.chosen.size()) < budget) {
        for (int k = 0; k < int(balance.size()); ++k) {
            const float demand = (float(pop.render[k].size()) + 80) / (covered[k] + 2);
            balance[k] = std::clamp(std::pow(demand / 115, .18f), .5f, 1.75f);
        }
        float high = -1;
        std::size_t pick = 0;
        for (std::size_t j = 0; j < live.size(); ++j) {
            const int i = live[j], k = pool[i].domain;
            const auto &s = score[i];
            const float diversity = .15f + std::min(.9f, std::sqrt(s.shape)) + .45f * std::min(.30f, std::sqrt(s.root));
            float value = (.55f + .45f * pool[i].quality) * diversity * balance[k] *
                (.47f + std::pow(std::clamp(s.gain, 0.f, 12.f), .69f));
            if (pool[i].forward)
                value *= 1.48f;
            // Secure rare banks and phases before a common cell can exclude
            // their only admissible roots by Poisson or cubic conflicts.
            if (!covered[k])
                value += 100.f + 100.f / float(eligible[k].size());
            if (pool[i].ahoge && !has_ahoge[k])
                value += 20.f;
            if (value > high) {
                high = value;
                pick = j;
            }
        }
        const auto id = live[pick];
        live[pick] = live.back();
        live.pop_back();
        if (!result.accept(pool[id]))
            continue;
        const auto &selected = result.chosen.back();
        ++covered[selected.domain];
        if (selected.ahoge)
            has_ahoge[selected.domain] = true;
        for (auto [value, i] : score[id].served) {
            if (value <= best[i])
                continue;
            for (auto [other, j] : graph[i])
                score[j].gain -= std::max(0.f, std::min(value, other) - best[i]);
            best[i] = value;
        }
        std::erase_if(live, [&](int j) {
            auto &s = score[j];
            const auto &x = pool[j];
            s.root = std::min(s.root, sq(x.track.p[0] - selected.track.p[0]));
            if (s.root < .016f * .016f)
                return true;
            if (selected.domain == x.domain)
                s.shape = std::min(s.shape, shape_distance(x.track, selected.track));
            return false;
        });
    }
}

float quantile(std::vector<float> values, float f) {
    const auto mid = values.begin() + std::ptrdiff_t(f * float(values.size() - 1));
    std::nth_element(values.begin(), mid, values.end());
    return *mid;
}
Vec3f median(const Line &p) {
    std::vector<float> x, y, z;
    for (auto v : p) {
        x.push_back(v.x);
        y.push_back(v.y);
        z.push_back(v.z);
    }
    return {quantile(x, .5f), quantile(y, .5f), quantile(z, .5f)};
}
float width(const Line &p, Vec3f center, float f) {
    std::vector<float> distances;
    for (auto v : p)
        distances.push_back(length(v - center));
    return quantile(std::move(distances), f);
}
struct Throat {
    int domain;
    Vec3f anchor;
};

// An elevated gather index alone is not evidence of a tie. Test convergence
// on the first outward shell crossing, then require a reopening distal fan.
std::vector<Throat> detect_throats(const Population &pop, const FlowAndFeatures &flow) {
    std::vector<Throat> out;
    const auto count = pop.d.guide_curve_count;
    for (int k = 0; k < int(pop.domains.size()); ++k) {
        const auto &domain = pop.domains[k];
        const int bank = domain[0], region = domain[1], braid = domain[2], tier = domain[3];
        const bool coil = region == MTG_UPDO_COIL && flow.has_updo_bun;
        const bool tail = region < 0 && braid < 0;
        if (tier != MTG_TIER_BODY || (!coil && !tail && braid < 0))
            continue;
        std::vector<const Track *> tracks;
        Line tips;
        std::vector<float> lengths;
        for (unsigned i = 0; i < count; ++i) {
            const auto &x = pop.lanes[i];
            if (x.domain != k || x.ahoge || (tail && (x.track.arc < 3.3f || length(x.track.p.back()) < 2.2f)))
                continue;
            tracks.push_back(&x.track);
            tips.push_back(x.track.p.back());
            lengths.push_back(x.track.arc);
        }
        if (tracks.size() < 15 || (tail && tracks.size() < .045f * count))
            continue;
        float spread = .22f;
        Vec3f anchor = pop.c.local(flow.updo_gather);
        if (!coil) {
            // A compact crown ribbon is not a hanging bundle.
            if (braid >= 0 && length(median(tips)) < 1.48f)
                continue;
            const float min_arc = tail ? 0.f : quantile(lengths, .48f);
            spread = 1e6f;
            for (int band = 0; band < (tail ? 1 : 7); ++band) {
                const float r = tail ? 1.35f : 1.12f + band * .06f;
                Line exits;
                int eligible = 0;
                for (auto x : tracks) {
                    if (x->arc < min_arc)
                        continue;
                    ++eligible;
                    for (int j = 0; j < stations; ++j) {
                        const auto p = x->p[j];
                        if (sq(p) < r * r)
                            continue;
                        const auto prev = x->p[std::max(0, j - 1)];
                        const float t = (r - length(prev)) / std::max(1e-6f, length(p) - length(prev));
                        exits.push_back(mix(prev, p, std::clamp(t, 0.f, 1.f)));
                        break;
                    }
                }
                if (exits.size() < (tail ? .78f : .67f) * eligible)
                    continue;
                const auto center = median(exits);
                const float w = width(exits, center, tail ? .70f : .65f);
                if (w < spread) {
                    anchor = center;
                    spread = w;
                }
            }
            if (spread >= (tail ? .255f : .30f) || (tail && width(tips, median(tips), .65f) <= 2.4f * spread))
                continue;
        }
        if (pop.c.bank(anchor) != bank)
            continue;
        int support = 0;
        for (auto x : tracks) {
            const auto &p = x->p;
            const auto it = std::min_element(p.begin(), p.end(), [&](auto l, auto r) { return sq(l - anchor) < sq(r - anchor); });
            support += it - p.begin() < 18 && length(*it - anchor) < std::clamp(2.7f * spread, .24f, .55f);
        }
        if (support >= 12)
            out.push_back({k, anchor});
    }
    return out;
}

// Build a shortest-path forest on the actual cap. Cut entire triangles along
// the ridge, not just edges, so interpolating a new pin cannot jump the part.
struct Forest {
    const Chart &c;
    Line vertices;
    std::vector<float> distance;
    std::vector<int> next, faces;
    int target{-1};
    Forest(const Chart &chart, Vec3f anchor, const Domain &domain) : c(chart) {
        const auto &mesh = c.a.scalp.mesh;
        const auto n = mesh.vertices.size();
        std::vector<std::vector<int>> graph(n);
        for (auto v : mesh.vertices)
            vertices.push_back(c.local(v));
        float best = INFINITY;
        for (int i = 0; i < int(mesh.triangles.size()); ++i) {
            const auto &tri = mesh.triangles[i];
            if (c.a.scalp.is_explicit && c.a.scalp.face_binding[i].island != domain[4])
                continue;
            if (std::any_of(tri.begin(), tri.end(), [&](int j) { return c.bank(vertices[j]) != domain[0]; }))
                continue;
            faces.push_back(i);
            for (auto j : tri) {
                for (auto k : tri)
                    if (j != k)
                        graph[j].push_back(k);
                const float gap = sq(vertices[j] - anchor);
                if (gap < best) {
                    best = gap;
                    target = j;
                }
            }
        }
        if (target < 0)
            return;
        using Node = std::pair<float, int>;
        std::priority_queue<Node, std::vector<Node>, std::greater<>> queue;
        distance.assign(n, INFINITY);
        next.assign(n, -1);
        distance[target] = 0;
        queue.emplace(0.f, target);
        while (!queue.empty()) {
            const auto [s, i] = queue.top();
            queue.pop();
            if (s > distance[i])
                continue;
            for (auto j : graph[i]) {
                const float cost = s + length(vertices[i] - vertices[j]);
                if (cost < distance[j]) {
                    distance[j] = cost;
                    next[j] = i;
                    queue.emplace(cost, j);
                }
            }
        }
    }
    Line route(const ScalpPin &pin) const {
        const auto root = c.local(scalp_pin_position(c.a.scalp, pin));
        const auto &tri = c.a.scalp.mesh.triangles[pin.triangle];
        const auto cost = [&](int i) { return distance[i] + length(vertices[i] - root); };
        int j = *std::min_element(tri.begin(), tri.end(), [&](int a, int b) { return cost(a) < cost(b); });
        if (cost(j) < .26f || cost(j) > 1.9f)
            return {};
        Line path{root};
        for (; j >= 0; j = next[j])
            path.push_back(vertices[j]);
        Line q(24);
        resample(path, q);
        for (int pass = 0; pass < 4; ++pass) {
            const auto old = q;
            for (int i = 1; i < 23; ++i)
                q[i] = old[i] * .5f + (old[i - 1] + old[i + 1]) * .25f;
        }
        for (int i = 1; i < 24; ++i)
            q[i] = q[i] + unit(q[i]) * (.055f * std::sin(1.82f * i / 23));
        return q;
    }
};

struct Entry {
    int owner, at;
    Vec3f leaving;
};

// Quintic Hermite bridge: match both tangent jets with zero second
// derivatives at the end of each straight approach. The subsequent clamped
// spline is C2 through the whole throat. Keep the individual lane phase.
void transition(Line &line, Vec3f end, Vec3f incoming, Vec3f outgoing) {
    const auto start = line.back();
    const float scale = length(end - start);
    for (int j = 1; j < 12; ++j) {
        const float t = j / 12.f, u = 1 - t;
        const float a = t * u * u * u * (1 + 3 * t), b = u * t * t * t * (1 + 3 * u);
        line.push_back(mix(start, end, ease(t)) + (incoming * a - outgoing * b) * scale);
    }
    line.push_back(end);
}

bool splice(const Chart &c, const Throat &h, const Master &owner, const Entry &entry,
            const ScalpPin &pin, const Line &route, Master &m) {
    const auto &p = owner.track.p;
    const auto neck = mix(h.anchor, p[entry.at], .4f);
    const auto offset = neck - p[entry.at];
    const auto tail = [&](int j) {
        const float u = float(j - entry.at) / (edges - entry.at);
        return p[j] + offset * (1.f - ease(u));
    };
    const auto start = route[19], end = tail(entry.at + 1);
    const auto axis = unit(end - start);
    const auto incoming = unit(start - route[16]), outgoing = unit(tail(entry.at + 2) - end);
    if (dot(incoming, outgoing) < -.48f || dot(axis, incoming) < -.1f || dot(axis, outgoing) < -.1f)
        return false;
    Line line(route.begin(), route.begin() + 20);
    float join = 0, arc = 0;
    transition(line, end, incoming, outgoing);
    for (int j = entry.at + 2; j <= edges; ++j)
        line.push_back(tail(j));
    float best = INFINITY;
    for (std::size_t i = 1; i < line.size(); ++i) {
        arc += length(line[i] - line[i - 1]);
        if (sq(line[i] - h.anchor) < best) {
            best = sq(line[i] - h.anchor);
            join = arc;
        }
    }
    auto q = fair(line, c.normal(pin));
    m.forward = true;
    m.domain = h.domain;
    if (!finish_master(c, owner.curve, owner.path, pin, q, join / arc, m))
        return false;
    Line check;
    evaluate(c, m.path, 10, check);
    int at = 0;
    for (int i = 1; i < int(check.size()); ++i)
        if (sq(check[i] - h.anchor) < sq(check[at] - h.anchor))
            at = i;
    const float gap = length(check[at] - h.anchor);
    if (at < 2 || at + 4 >= int(check.size()) || gap > .28f)
        return false;
    for (int i = 1; i <= at; ++i)
        if (sq(check[i] - h.anchor) > sq(check[i - 1] - h.anchor) + 1e-6f ||
            c.bank(check[i]) != c.bank(check.front()))
            return false;
    const auto approach = unit(check[at] - check[std::max(0, at - 5)]);
    if (dot(approach, unit(check[at + 4] - check[at])) < .1f)
        return false;
    std::array<Vec3f, stations> reference;
    resample(line, reference);
    float err = 0.f;
    for (int i = 0; i < stations; ++i)
        err += length(reference[i] - m.track.p[i]) / stations;
    if (err > .115f || length(m.track.p.back() - p.back()) > .32f)
        return false;
    m.quality *= std::exp(-3.3f * (err + .37f * gap));
    return true;
}

float separation(Vec3f root, const Selection &selection) {
    float dist = INFINITY;
    for (const auto &m : selection.chosen)
        dist = std::min(dist, sq(root - m.track.p[0]));
    return std::sqrt(dist);
}

// A returning tail cannot always share a uniform grid with its ascending
// rear approach. In that case give the scalp sheet its own collar control,
// ending at the real tie rather than folding back down the free shaft. The
// complete long medoid remains in the selection to drive the distal run.
bool collar(const Chart &c, const Throat &h, const Master &owner, const Entry &entry,
            const ScalpPin &pin, const Line &route, Master &m) {
    Line line(route.begin(), route.begin() + 20);
    const auto start = line.back();
    const auto end = mix(h.anchor, owner.track.p[entry.at], .38f);
    const auto arrival = unit(start - route[15]);
    const auto axis = unit(end - start);
    const auto tangent = unit(axis + entry.leaving * .55f);
    if (dot(axis, arrival) < -.05f)
        return false;
    transition(line, end, arrival, tangent);
    m.forward = true;
    m.domain = h.domain;
    auto q = fair(line, c.normal(pin));
    if (!finish_master(c, owner.curve, owner.path, pin, q, 1.f, m))
        return false;
    Line check;
    evaluate(c, m.path, 10, check);
    float previous = length(route[0] - h.anchor);
    for (auto p : check) {
        if (c.bank(p) != c.bank(route[0]))
            return false;
        const float gap = length(p - h.anchor);
        if (gap > previous + 1e-5f)
            return false;
        previous = gap;
    }
    m.quality *= .62f;
    return previous < .20f;
}

float binding_cost(const Track &x, const Track &y, float launch_weight) {
    float position = 0, tangent = 0;
    for (int i = 0; i < stations; ++i)
        position += sq(x.p[i] - y.p[i]);
    for (int i = 0; i < edges; ++i)
        tangent += sq(x.t[i] - y.t[i]);
    // Keep close but counter-winding tracks from winning on positions alone.
    const float drift = tangent / edges;
    const float opposition = std::max(0.f, .5f * drift - .42f);
    return position / stations + .2025f * (drift + sq(x.p[0] - y.p[0])) +
        launch_weight * std::max(0.f, drift - .20f) + 3.f * opposition * opposition;
}

void gather(const Population &pop, const Throat &h, const SolveOptions &o, int budget, Selection &selection) {
    const auto &c = pop.c;
    std::vector<Entry> entries;
    for (int i = 0; i < int(selection.chosen.size()); ++i) {
        const auto &m = selection.chosen[i];
        if (m.domain != h.domain || m.forward || m.ahoge || m.track.arc < .67f)
            continue;
        const auto &p = m.track.p;
        int at = 0;
        for (int j = 1; j < stations; ++j)
            if (sq(p[j] - h.anchor) < sq(p[at] - h.anchor))
                at = j;
        if (at <= 13 && length(p[at] - h.anchor) < .39f)
            entries.push_back({i, at, unit(p[at + 2] - p[at])});
    }
    if (entries.empty() || budget <= 0)
        return;
    Forest forest(c, h.anchor, pop.domains[h.domain]);
    struct Trial { Master master; float gap{}; bool rear{}; };
    // A high-resolution authored scalp can have millions of triangles. Bound
    // the candidate buffer independently of that tessellation.
    std::vector<Trial> trials(std::min<std::size_t>(forest.faces.size(), 4096));
    parallel_ranges(trials.size(), o.thread_count, 32, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            const auto face = forest.faces[i * forest.faces.size() / trials.size()];
            const unsigned seed = unsigned(face) * 73 + o.seed;
            const float u = std::sqrt(draw(seed)), v = draw(seed + 1);
            const ScalpPin pin{face, {1 - u, u * (1 - v), u * v}};
            const auto root = c.local(scalp_pin_position(c.a.scalp, pin));
            if (root.x > std::max(.45f, h.anchor.x + .95f) || dot(root, unit(h.anchor)) < -.24f)
                continue;
            const float gap = separation(root, selection);
            if (gap < .087f)
                continue;
            const auto route = forest.route(pin);
            if (route.empty())
                continue;
            const auto arrival = unit(h.anchor - route[18]);
            auto &trial = trials[i];
            const auto start = std::size_t(draw(seed + 2) * entries.size());
            for (std::size_t j = 0; j < std::min<std::size_t>(entries.size(), 12); ++j) {
                const auto &entry = entries[(start + j) % entries.size()];
                Master m;
                const auto &owner = selection.chosen[entry.owner];
                if (!(dot(entry.leaving, arrival) > -.42f && splice(c, h, owner, entry, pin, route, m)) &&
                    !(root.x < 0.f && root.z < .35f && collar(c, h, owner, entry, pin, route, m)))
                    continue;
                if (trial.master.path.empty() || m.quality > trial.master.quality)
                    trial = {std::move(m), gap, root.x < 0 && root.z < .35f};
            }
        }
    });
    // Add sparse controls for missing follicles, never sacrifice their distal
    // exemplars. The same hard conflict graph covers both sets of controls.
    const int target = std::min(budget, std::max(4, int(std::lround(.27 * entries.size()))));
    for (int n = 0; n < target;) {
        Trial *pick = nullptr;
        float high = 0;
        for (auto &trial : trials) {
            if (trial.gap < .087f)
                continue;
            const float score = std::min(.58f, trial.gap) * trial.master.quality * (trial.rear ? 3.5f : 1.f);
            if (score > high) {
                high = score;
                pick = &trial;
            }
        }
        if (!pick)
            break;
        pick->gap = 0;
        if (!selection.accept(pick->master))
            continue;
        ++n;
        const auto root = selection.chosen.back().track.p[0];
        for (auto &trial : trials)
            if (trial.gap > 0)
                trial.gap = std::min(trial.gap, length(root - trial.master.track.p[0]));
    }
}

void rest_stations(std::span<DraftPoint> path) {
    path.front().stream_u = 0.f;
    float total = 0.f;
    for (std::size_t i = 1; i < path.size(); ++i) {
        total += length(path[i].sample.position - path[i - 1].sample.position);
        path[i].stream_u = total;
    }
    for (std::size_t i = 1; i + 1 < path.size(); ++i)
        path[i].stream_u = std::max(std::nextafter(path[i - 1].stream_u, 1.f), path[i].stream_u / total);
    path.back().stream_u = 1.f;
    for (std::size_t i = path.size() - 1; i-- > 1;)
        path[i].stream_u = std::min(path[i].stream_u, std::nextafter(path[i + 1].stream_u, 0.f));
}

void rebind(const Population &pop, const Selection &selection, const SolveOptions &o, GroomDraft &d) {
    const auto start = d.guide_curve_count;
    const auto &chosen = selection.chosen;
    std::vector<std::vector<int>> bank(pop.domains.size()), crests(pop.domains.size());
    std::vector<bool> gathered(bank.size());
    for (int i = 0; i < int(chosen.size()); ++i) {
        bank[chosen[i].domain].push_back(i);
        if (chosen[i].ahoge)
            crests[chosen[i].domain].push_back(i);
        if (chosen[i].forward)
            gathered[chosen[i].domain] = true;
    }
    // Atomic fallback on pathological geometry: never cross a semantic
    // boundary or discard a certified follower to make the budget fit.
    for (std::size_t k = 0; k < bank.size(); ++k)
        if (bank[k].empty() && !pop.render[k].empty())
            return;
    std::vector<int> binding(d.curves.size() - start);
    parallel_ranges(binding.size(), o.thread_count, 64, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            const auto &x = pop.lanes[start + i];
            // Short gathers can share a tie (small position error) while
            // approaching it from opposite directions. Penalize disagreement
            // below mean cosine .90, tapering back to the ordinary full-track
            // metric on long tails. No assignments are forced to fill slots.
            const float weight = gathered[x.domain] ? 2.25f * std::exp(-.25f * x.track.arc * x.track.arc) : 0.f;
            float cost = INFINITY;
            const auto &drivers = x.ahoge && !crests[x.domain].empty() ? crests[x.domain] : bank[x.domain];
            for (int j : drivers) {
                const auto value = binding_cost(x.track, chosen[j].track, weight);
                if (value < cost) {
                    cost = value;
                    binding[i] = j;
                }
            }
        }
    });
    std::vector<int> remap(chosen.size(), -1);
    for (int id : binding)
        remap[id] = 0;
    // Compact only the prefix. Reuse the existing multi-million-point
    // allocation and slide its complete render suffix once, byte for byte.
    const auto retained = unsigned(std::count(remap.begin(), remap.end(), 0));
    if (!retained || retained >= start)
        return;
    const auto base = d.curves[start].points.first;
    unsigned offset = 0;
    for (std::size_t i = 0; i < chosen.size(); ++i)
        if (remap[i] >= 0)
            offset += unsigned(chosen[i].path.size());
    if (offset <= base)
        d.points.erase(d.points.begin(), d.points.begin() + (base - offset));
    else
        d.points.insert(d.points.begin(), offset - base, DraftPoint{});
    d.curves.erase(d.curves.begin(), d.curves.begin() + (start - retained));
    d.guide_curve_count = retained;
    unsigned index = 0, point = 0;
    std::map<int, int> locks;
    for (int i = 0; i < int(chosen.size()); ++i) {
        if (remap[i] < 0)
            continue;
        const auto &m = chosen[i];
        auto guide = m.curve;
        remap[i] = guide.guide_curve_index = int(index);
        guide.lock_id = retained <= o.max_macro_locks ? guide.guide_curve_index :
            locks.try_emplace(guide.lock_id, int(locks.size())).first->second;
        guide.points = {point, unsigned(m.path.size())};
        d.curves[index++] = guide;
        std::copy(m.path.begin(), m.path.end(), d.points.begin() + point);
        point += guide.points.count;
        d.postpass.forward_gathers += m.forward;
    }
    parallel_ranges(d.curves.size(), o.thread_count, 128, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            auto &curve = d.curves[i];
            if (i >= retained) {
                curve.guide_curve_index = remap[binding[i - retained]];
                curve.lock_id = d.curves[curve.guide_curve_index].lock_id;
                curve.points.first = offset + (curve.points.first - base);
            }
            rest_stations(std::span(d.points).subspan(curve.points.first, curve.points.count));
        }
    });
}
} // namespace

void synthesize_macro_guides(const SourceAnalysis &a, const FlowAndFeatures &flow, const SolveOptions &o, GroomDraft &d) {
    // Square-root density gives the usual 64k groom 582 spines, with room
    // for up to 58 extra coverage controls. Small solves scale down too.
    const auto renders = d.curves.size() - d.guide_curve_count;
    const int budget = std::clamp(int(std::lround(2.30 * std::sqrt(double(renders)))), 16, max_masters);
    if (d.guide_curve_count <= unsigned(budget) || !renders || !a.strips.empty())
        return;
    const Chart chart(a);
    const Population pop(chart, flow, d, o.thread_count);
    Selection selection(chart);
    // Certified ring medoids already include the approach. Do not splice
    // a second, independently inferred throat into these same tracks.
    const bool tied = !flow.retain_braid_graph && !flow.tail_ties.empty() && !d.tracked_plaits;
    select_spines(pop, std::min(max_masters, budget + (tied ? budget / 48 : 0)), o, selection);
    if (tied) {
        d.postpass.macro_throats = flow.tail_ties.size();
    } else {
        const auto throats = detect_throats(pop, flow);
        d.postpass.macro_throats = throats.size();
        for (auto throat : throats)
            gather(pop, throat, o, std::min(budget / 16, max_masters - int(selection.chosen.size())), selection);
    }
    rebind(pop, selection, o, d);
}
} // namespace mtg
