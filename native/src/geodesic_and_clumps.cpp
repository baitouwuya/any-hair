#include "groom_internal.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <queue>
#include <unordered_set>
#include <unordered_map>

namespace mtg {
// Group-local scheduler in c_api.cpp. Each range writes independent output rows.
void parallel_ranges(std::size_t, std::uint32_t, std::size_t,
                     const std::function<void(std::size_t, std::size_t)> &);
namespace {
Vec3f operator+(Vec3f a, Vec3f b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
Vec3f operator-(Vec3f a, Vec3f b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
Vec3f operator*(Vec3f a, float s) {
    return {a.x * s, a.y * s, a.z * s};
}
float dot(Vec3f a, Vec3f b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
Vec3f cross(Vec3f a, Vec3f b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float length(Vec3f a) {
    return std::sqrt(dot(a, a));
}
Vec3f unit(Vec3f a) {
    return a * (1.f / std::max(length(a), 1e-20f));
}
Vec3f mix(Vec3f a, Vec3f b, float t) {
    return a + (b - a) * t;
}
float smooth(float t) {
    t = std::clamp(t, 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}
constexpr Vec3f center_bary{1.f / 3, 1.f / 3, 1.f / 3};
Vec3f position(const SourceAnalysis &a, SurfaceRef r) {
    const auto &t = a.mesh.triangles[r.face];
    const auto &v = a.mesh.vertices;
    return v[t[0]] * r.barycentric.x + v[t[1]] * r.barycentric.y + v[t[2]] * r.barycentric.z;
}
PathSample sample(const SourceAnalysis &a, SurfaceRef r) {
    return {position(a, r), a.faces[r.face].normal, r};
}
PathSample blend(const PathSample &a, const PathSample &b, float t) {
    auto ref = t < .5f ? a.support : b.support;
    if (a.support.face == b.support.face)
        ref.barycentric = mix(a.support.barycentric, b.support.barycentric, t);
    return {mix(a.position, b.position, t), unit(mix(a.outward, b.outward, t)), ref};
}
std::uint32_t hash32(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
float random01(std::uint32_t seed) {
    return static_cast<float>(hash32(seed) >> 8) * 0x1p-24f;
}
FeatureKind kind(const FlowAndFeatures &f, FeatureId id) {
    return f.features.at(id).kind;
}
bool accent(FeatureKind k) {
    return k != FeatureKind::sheet && k != FeatureKind::posterior;
}
bool active(const SourceAnalysis &a, FaceId i) {
    return i >= 0 && std::size_t(i) < a.faces.size() && a.faces[i].classification == FaceClass::exterior;
}
HalfEdgeId neighbor(const SourceAnalysis &a, const FlowAndFeatures &f, FaceId i, int k) {
    const auto h = a.topology.twin[3 * std::size_t(i) + k];
    if (h < 0 || (f.flow[i].cut_edges & (1u << k)) || (f.flow[h / 3].cut_edges & (1u << (h % 3))))
        return -1;
    return h;
}
struct Arc {
    std::vector<float> s;
    explicit Arc(std::span<const PathSample> path) : s(path.size()) {
        for (std::size_t i = 1; i < s.size(); ++i)
            s[i] = s[i - 1] + length(path[i].position - path[i - 1].position);
    }
    PathSample at(std::span<const PathSample> path, float u) const {
        const float d = std::clamp(u, 0.f, 1.f) * s.back();
        const auto it = std::lower_bound(s.begin() + 1, s.end(), d);
        const std::size_t i = std::min<std::size_t>(s.size() - 1, it - s.begin());
        return blend(path[i - 1], path[i],
                     std::clamp((d - s[i - 1]) / std::max(s[i] - s[i - 1], 1e-20f), 0.f, 1.f));
    }
};
struct LinkEnd {
    FaceId other;
    std::int32_t link;
};
using QueueItem = std::pair<float, FaceId>;

SurfaceRef across(const SourceAnalysis &a, SurfaceRef source, HalfEdgeId twin, int k) {
    const FaceId other = twin / 3;
    const int j = twin % 3;
    const auto &t = a.mesh.triangles[source.face];
    const auto &dst = a.mesh.triangles[other];
    std::array<float, 3> w{source.barycentric.x, source.barycentric.y, source.barycentric.z}, out{};
    bool same = a.topology.welded_vertex[t[(k + 1) % 3]] == a.topology.welded_vertex[dst[(j + 1) % 3]];
    out[(j + 1) % 3] = w[(k + (same ? 1 : 2)) % 3];
    out[(j + 2) % 3] = 1 - out[(j + 1) % 3];
    return {other, {out[0], out[1], out[2]}};
}
// The potential supplies a preferred orientation at the seed. The integrator
// never visits a graph parent or requires the potential to decrease at a crossing.
Vec3f tangent(Vec3f v, Vec3f n) { return v - n * dot(v, n); }

std::vector<Vec3f> directed_field(const SourceAnalysis &a, const FlowAndFeatures &f, const GeodesicField &g,
                                 const SolveOptions &o) {
    std::vector<Vec3f> field(a.faces.size());
    parallel_ranges(field.size(), o.thread_count, 4096, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            if (f.feature_by_face[i] < 0)
                continue;
            const auto n = a.faces[i].normal;
            const auto p = position(a, {FaceId(i), center_bary});
            const auto &tri = a.mesh.triangles[i];
            Vec3f gradient{};
            if (std::isfinite(g.distance[i]))
                for (int k = 0; k < 3; ++k) {
                    const auto h = neighbor(a, f, FaceId(i), k);
                    if (h < 0 || !std::isfinite(g.distance[h / 3]))
                        continue;
                    const auto e = a.mesh.vertices[tri[(k + 2) % 3]] - a.mesh.vertices[tri[(k + 1) % 3]];
                    gradient = gradient + unit(cross(e, n)) * (g.distance[h / 3] - g.distance[i]);
                }
            const float r = a.cranial.skull_radius;
            const auto head = a.cranial.head_center;
            const bool forehead = p.x > head.x + .40f * r && std::abs(p.y - head.y) < .86f * r;
            auto down = unit(tangent({0, 0, -1}, n));
            const auto from_crown = unit(tangent(p - a.cranial.crown_center, n));
            const auto reference = unit(from_crown * .62f + down * (.12f + .52f * (1 - std::abs(n.z))));
            auto axis = f.flow[i].tangent_axis;
            if (dot(axis, reference) < 0)
                axis = axis * -1;
            if (forehead && length(down) > .1f && p.z < a.cranial.crown_center.z - .22f * r) {
                if (dot(axis, down) < 0)
                    axis = axis * -1;
                const float curl = .34f + .33f * f.flow[i].coherence;
                axis = unit(mix(down, axis, curl));
            } else if (length(reference) > .1f) {
                axis = unit(mix(reference, axis, .60f + .32f * f.flow[i].coherence));
            }
            const auto sign_reference = reference + unit(gradient) * .26f;
            field[i] = dot(axis, sign_reference) < 0 ? axis * -1 : axis;
        }
    });
    return field;
}

struct Exit {
    int edge{-1};
    float distance{};
    Vec3f derivative;
};

Exit triangle_exit(const SourceAnalysis &a, SurfaceRef ref, Vec3f heading, int entered) {
    const auto &tri = a.mesh.triangles[ref.face];
    const auto &v = a.mesh.vertices;
    const auto &info = a.faces[ref.face];
    std::array<float, 3> w{ref.barycentric.x, ref.barycentric.y, ref.barycentric.z}, dw{};
    Exit out{-1, INFINITY, {}};
    for (int k = 0; k < 3; ++k) {
        const auto e = v[tri[(k + 2) % 3]] - v[tri[(k + 1) % 3]];
        dw[k] = dot(cross(info.normal, e), heading) / info.twice_area;
        if (dw[k] < -1e-7f) {
            if (k == entered)
                return {};
            float t = -w[k] / dw[k];
            if (t >= 0 && t < out.distance) {
                out.edge = k;
                out.distance = t;
            }
        }
    }
    out.derivative = {dw[0], dw[1], dw[2]};
    return out;
}

// Integrate each open arm through real hinge crossings. Barycentric edge
// fractions are carried into the receiving triangle without rounding to an
// edge midpoint. Keep the transported heading through low-confidence turns.
std::vector<PathSample> trace_arm(const SourceAnalysis &a, const FlowAndFeatures &f,
                                  std::span<const Vec3f> field, SurfaceRef ref, float sign, float limit) {
    const float radius = a.cranial.skull_radius;
    auto heading = field[ref.face] * sign;
    std::vector<PathSample> path{sample(a, ref)};
    path.reserve(48);
    float traveled = 0, saved = 0;
    int entered = -1;
    const Vec3f seed = path.front().position;
    const float spacing = .020f * radius;
    for (int step = 0; step < 2304 && traveled < limit; ++step) {
        auto line = field[ref.face];
        if (dot(line, heading) < 0)
            line = line * -1;
        auto dir = step ? unit(mix(heading, line, .34f + .28f * f.flow[ref.face].coherence)) : heading;
        auto exit = triangle_exit(a, ref, dir, entered);
        if (exit.edge < 0) {
            dir = heading;
            exit = triangle_exit(a, ref, dir, entered);
        }
        if (exit.edge < 0)
            break;
        const float advance = std::min(exit.distance, limit - traveled);
        auto bary = ref.barycentric + exit.derivative * advance;
        std::array<float, 3> w{std::max(0.f, bary.x), std::max(0.f, bary.y), std::max(0.f, bary.z)};
        const bool last = advance < exit.distance;
        if (!last)
            w[exit.edge] = 0;
        const auto sum = w[0] + w[1] + w[2];
        if (!(sum > 0))
            break;
        const SurfaceRef hit{ref.face, {w[0] / sum, w[1] / sum, w[2] / sum}};
        auto p = sample(a, hit);
        const auto h = last ? invalid_id : neighbor(a, f, ref.face, exit.edge);
        traveled += advance;
        // Stop a closed curl before it wraps onto the seed. The tips remain open.
        const bool closed = traveled > .27f * radius && length(p.position - seed) < .022f * radius &&
                            dot(dir, field[path.front().support.face] * sign) > .35f;
        if (traveled - saved >= spacing || h < 0 || closed) {
            if (length(p.position - path.back().position) > 1e-8f) {
                path.push_back(p);
                saved = traveled;
            }
        }
        if (h < 0 || closed)
            break;
        heading = hinge_transport(a, 3 * ref.face + exit.edge, dir);
        ref = across(a, hit, h, exit.edge);
        entered = h % 3;
    }
    return path;
}

struct Cell {
    int x, y, z;
    bool operator==(const Cell &) const = default;
};
struct CellHash {
    std::size_t operator()(Cell c) const noexcept {
        return hash32(std::uint32_t(c.x) ^ hash32(std::uint32_t(c.y) ^ hash32(std::uint32_t(c.z))));
    }
};
Cell cell_at(Vec3f p, float inverse) {
    return {int(std::floor(p.x * inverse)), int(std::floor(p.y * inverse)), int(std::floor(p.z * inverse))};
}
SurfaceRef area_seed(FaceId f, std::uint32_t seed) {
    const float u = std::sqrt(.003f + .994f * random01(seed)), v = .003f + .994f * random01(seed + 1);
    return {f, {1 - u, u * (1 - v), u * v}};
}
} // namespace

GeodesicField solve_geodesic(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &) {
    const auto n = a.faces.size();
    GeodesicField g;
    g.distance.assign(n, std::numeric_limits<float>::infinity());
    std::vector<Vec3f> centers(n);
    for (std::size_t i = 0; i < n; ++i)
        centers[i] = position(a, {FaceId(i), center_bary});
    std::unordered_map<FaceId, std::vector<LinkEnd>> links;
    for (std::size_t i = 0; i < f.links.size(); ++i) {
        const auto &l = f.links[i];
        if (!active(a, l.a.face) || !active(a, l.b.face) || !(l.cost > 0))
            continue;
        if (crosses_cavity(a, position(a, l.a), position(a, l.b)))
            continue;
        links[l.a.face].push_back({l.b.face, int(i)});
        links[l.b.face].push_back({l.a.face, int(i)});
    }
    std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<>> q;
    for (std::size_t i = 0; i < f.seeds.size(); ++i) {
        const auto &s = f.seeds[i];
        FaceId face = s.surface.face;
        if (s.kind == SeedKind::crown && active(a, face) && g.distance[face] > 0) {
            g.distance[face] = 0;
            q.emplace(0.f, face);
        }
    }
    auto flood = [&] {
        while (!q.empty()) {
            const auto [dist, face] = q.top();
            q.pop();
            if (dist != g.distance[face])
                continue;
            auto relax = [&](FaceId j, float cost) {
                const float alt =
                    std::max(dist + cost, std::nextafter(dist, std::numeric_limits<float>::infinity()));
                if (alt >= g.distance[j])
                    return;
                g.distance[j] = alt;
                q.emplace(alt, j);
            };
            for (int k = 0; k < 3; ++k) {
                auto h = neighbor(a, f, face, k);
                if (h < 0)
                    continue;
                const auto j = h / 3;
                if (g.distance[j] <= dist)
                    continue;
                auto delta = centers[j] - centers[face];
                float d = length(delta);
                float alignment =
                    std::min(1.f, std::abs(dot(delta, f.flow[face].tangent_axis)) / std::max(d, 1e-20f));
                float weight = 1.f + 1.65f * f.flow[face].coherence * (1 - alignment);
                // Traveling sideways/upwards on a fringe below the crown is costly.
                if (f.feature_by_face[j] >= 0 && kind(f, f.feature_by_face[j]) == FeatureKind::bang &&
                    centers[j].z < a.cranial.crown_center.z - .2f * a.cranial.skull_radius)
                    weight += 3.f * std::max(0.f, .20f + delta.z / std::max(d, 1e-20f));
                relax(j, std::max(d * weight, 1e-10f));
            }
            if (!links.empty())
                if (auto it = links.find(face); it != links.end())
                    for (const auto &l : it->second)
                        relax(l.other, f.links[l.link].cost);
        }
    };
    flood();
    // Disjoint cut patches may have no crown seed. Find the nearest proximal
    // face within each unreachable connected patch. Only a short measured
    // scalp launch is eligible; never connect opposite sides of the aperture.
    std::vector<std::uint8_t> seen(n);
    std::vector<FaceId> stack;
    for (std::size_t i = 0; i < n; ++i) {
        if (seen[i] || std::isfinite(g.distance[i]) || !active(a, FaceId(i)))
            continue;
        FaceId best = FaceId(i);
        float score = std::numeric_limits<float>::infinity();
        stack.push_back(best);
        seen[i] = 1;
        while (!stack.empty()) {
            const FaceId j = stack.back();
            stack.pop_back();
            auto delta = centers[j] - a.cranial.crown_center;
            float d = dot(delta, delta);
            if (d < score) {
                best = j;
                score = d;
            }
            for (int k = 0; k < 3; ++k) {
                auto h = neighbor(a, f, j, k);
                if (h < 0)
                    continue;
                auto v = h / 3;
                if (!seen[v] && !std::isfinite(g.distance[v])) {
                    seen[v] = 1;
                    stack.push_back(v);
                }
            }
        }
        auto pin = pin_to_scalp(a.scalp, centers[best]);
        if (!pin)
            continue;
        auto p = scalp_pin_position(a.scalp, *pin);
        if (length(p - centers[best]) > .48f * a.cranial.skull_radius || crosses_cavity(a, p, centers[best]))
            continue;
        g.distance[best] = 0;
        q.emplace(0.f, best);
        flood();
    }
    return g;
}

TraceSet trace_geodesic_paths(const SourceAnalysis &a, const FlowAndFeatures &f, const GeodesicField &g,
                              const SolveOptions &o) {
    const bool dense = a.faces.size() >= 500000;
    const auto budget = o.strand_count ? o.strand_count : (dense ? 125000u : 62000u);
    const std::uint32_t cap = o.flow_precision == MTG_FLOW_COARSE ? 3600u : dense ? 14800u : 9400u;
    const auto count = std::min(cap, std::max(1u, budget / 5u));
    const float radius = a.cranial.skull_radius;
    const auto field = directed_field(a, f, g, o);
    std::vector<FaceId> faces;
    std::vector<double> area;
    faces.reserve(a.faces.size());
    area.reserve(a.faces.size());
    double total = 0;
    for (std::size_t i = 0; i < a.faces.size(); ++i) {
        if (f.feature_by_face[i] < 0)
            continue;
        total += a.faces[i].twice_area;
        faces.push_back(FaceId(i));
        area.push_back(total);
    }
    if (faces.empty())
        return {};

    auto stratified = [&](std::uint32_t n, std::uint32_t salt) {
        std::vector<SurfaceRef> samples;
        samples.reserve(n);
        for (std::uint32_t row = 0; row < n; ++row) {
            const auto key = hash32(row ^ o.seed ^ salt);
            double q = (double(row) + random01(key)) * total / n;
            auto i = std::min<std::size_t>(area.size() - 1, std::upper_bound(area.begin(), area.end(), q) - area.begin());
            samples.push_back(area_seed(faces[i], key + 1));
        }
        return samples;
    };

    TraceSet result;
    auto integrate = [&](const std::vector<SurfaceRef> &seeds) {
        std::vector<std::vector<PathSample>> paths(seeds.size());
        parallel_ranges(seeds.size(), o.thread_count, 24, [&](auto first, auto last) {
            for (auto i = first; i < last; ++i) {
                const auto seed = seeds[i];
                const auto p = position(a, seed);
                const auto rel = p - a.cranial.head_center;
                const auto type = kind(f, f.feature_by_face[seed.face]);
                const bool long_lock = rel.z < -.48f * radius && std::abs(rel.y) > .55f * radius;
                const float variation = random01(hash32(std::uint32_t(i) ^ std::uint32_t(seed.face)));
                const float upstream = radius * (long_lock ? 1.65f : .84f) * (.76f + .24f * variation);
                const float downstream = radius * (long_lock ? 1.12f : .71f) * (.76f + .24f * variation);
                auto back = trace_arm(a, f, field, seed, -1, upstream);
                auto ahead = trace_arm(a, f, field, seed, 1, downstream);
                auto &path = paths[i];
                path.reserve(back.size() + ahead.size() - 1);
                path.insert(path.end(), back.rbegin(), back.rend());
                path.insert(path.end(), ahead.begin() + 1, ahead.end());
                if (path.size() < 2 || Arc(path).s.back() < radius * (type == FeatureKind::thin_wisp ? .009f : .014f))
                    path.clear();
            }
        });
        for (std::size_t i = 0; i < paths.size(); ++i) {
            auto &path = paths[i];
            if (path.empty())
                continue;
            const auto face = seeds[i].face;
            if (result.samples.size() + path.size() > INT32_MAX)
                throw SolveError(MTG_LIMIT_EXCEEDED, "Trace sample limit exceeded");
            result.paths.push_back({{std::uint32_t(result.samples.size()), std::uint32_t(path.size())},
                                    f.feature_by_face[face], a.faces[face].component});
            result.samples.insert(result.samples.end(), path.begin(), path.end());
        }
    };

    auto seeds = stratified(count, 0x1bc7fa31u);
    // Narrow extremities can have too little area for a uniform draw.
    for (const auto &reg : f.features) {
        if (seeds.size() >= count + count / 6)
            break;
        if (reg.representative < 0 || reg.kind == FeatureKind::sheet || reg.kind == FeatureKind::posterior)
            continue;
        const auto extent = reg.bounds.max - reg.bounds.min;
        if (length(extent) > .09f * radius)
            seeds.push_back({reg.representative, center_bary});
    }
    for (const auto &knot : a.bang_rim.knots) {
        const auto hit = nearest_exterior(a, {knot.x, knot.y, knot.z}, .021f * radius,
                                          SurfaceFilter{{1, 0, 0}, .16f});
        if (hit)
            seeds.push_back(hit->ref);
    }
    integrate(seeds);

    // Refill real 3D deficits after tracing. A different surface normal in
    // the same cell is a separate coverage stratum, such as an overlapped petal.
    const float inverse = 1 / (.037f * radius);
    struct Mark { Vec3f normal; unsigned count; };
    std::unordered_multimap<Cell, Mark, CellHash> coverage;
    auto mark = [&](const PathSample &p, bool insert) {
        const auto key = cell_at(p.position, inverse);
        auto [it, end] = coverage.equal_range(key);
        for (; it != end; ++it)
            if (dot(it->second.normal, p.outward) > .58f) {
                if (insert)
                    ++it->second.count;
                return it->second.count;
            }
        if (insert)
            coverage.emplace(key, Mark{p.outward, 1});
        return 0u;
    };
    for (const auto &path : result.paths) {
        const auto last = path.samples.first + path.samples.count;
        for (auto j = path.samples.first; j < last; ++j)
            mark(result.samples[j], true);
    }
    std::vector<SurfaceRef> refill;
    for (const auto &r : stratified(count * 3u, 0x53f4a871u)) {
        if (refill.size() >= count / 2)
            break;
        auto p = sample(a, r);
        if (mark(p, false) >= 2)
            continue;
        const float offset = .002f * radius;
        if (ray_cast(a.mesh, a.exterior_bvh, p.position + p.outward * offset, p.outward, 2.6f * radius, r.face)) {
            Vec3f side{0, std::copysign(.8f, p.position.y - a.cranial.head_center.y), .20f};
            auto oblique = unit(p.outward + side);
            if (ray_cast(a.mesh, a.exterior_bvh, p.position + oblique * offset, oblique, 2.6f * radius, r.face))
                continue;
        }
        refill.push_back(r);
        mark(p, true);
    }
    auto initial = result.paths.size();
    integrate(refill);
    result.refill_paths = std::uint32_t(result.paths.size() - initial);
    return result;
}

namespace {
struct Lane {
    FeatureId feature;
    ComponentId component;
    std::vector<PathSample> points;
    std::vector<float> depth;
    LockId lock{-1};
    bool posterior{};
};

// Midpoints protect the aperture even if both controls lie on different
// valid rims. There is no forward span unless hair supports its interior.
bool supported_chord(const SourceAnalysis &a, const PathSample &l, const PathSample &r, float embedded) {
    const auto mid = mix(l.position, r.position, .5f);
    if (!aperture_zone(a, mid))
        return true;
    if (l.support.face < 0 || r.support.face < 0 || crosses_cavity(a, l.position, r.position))
        return false;
    const auto &src = a.faces[r.support.face];
    const auto n = unit(l.outward + r.outward);
    const auto tolerance = a.frame.canonical_mm(1.1) + embedded;
    const SurfaceFilter filter{n, .28f, src.component};
    if (!nearest_exterior(a, mid, tolerance, filter))
        return false;
    // A diagonal chord in a V-notch can have a close rim laterally while
    // showing fabric across the opening along the frontal viewing ray.
    const auto h = a.cranial.head_center;
    const float radius = a.cranial.skull_radius;
    if (mid.x > h.x + .36f * radius && std::abs(mid.y - h.y) < .64f * radius) {
        auto front = ray_cast(a.mesh, a.exterior_bvh, mid + Vec3f{.36f * radius, 0, 0}, {-1, 0, 0},
                              .36f * radius + tolerance);
        if (!front || std::abs(front->position.x - mid.x) > tolerance + .013f * radius)
            return false;
    }
    return true;
}

Lane prepare_lane(const SourceAnalysis &a, std::span<const PathSample> raw, FeatureId feature,
                  ComponentId component, bool posterior, const SolveOptions &o) {
    Lane lane{feature, component, {}, {}, -1, posterior};
    // Keep the longest contiguous supported span. A far end of a trace can
    // stop at an iris-sized notch without losing the rest of the lane.
    std::size_t first = 0, best = 0, count = 1;
    for (std::size_t j = 1; j < raw.size(); ++j) {
        if (!supported_chord(a, raw[j - 1], raw[j], 0))
            first = j;
        if (j - first + 1 > count) {
            best = first;
            count = j - first + 1;
        }
    }
    if (count < 2)
        return lane;
    raw = raw.subspan(best, count);
    Arc arc(raw);
    const auto n = std::max(3u, o.points_per_curve);
    const float mm = a.frame.canonical_mm(1);
    lane.points.resize(n);
    lane.depth.resize(n);
    for (std::uint32_t j = 0; j < n; ++j)
        lane.points[j] = arc.at(raw, float(j) / float(n - 1));
    const auto stride = std::min(4u, n - 1);
    for (std::uint32_t j = 0;;) {
        const auto &p = lane.points[j];
        const auto hit = ray_cast(a.mesh, a.exterior_bvh, p.position - p.outward * (.13f * mm),
                                  p.outward * -1, mm * 15, p.support.face);
        const auto slab = hit ? (dot(hit->normal, p.outward) < -.10f ? hit->distance * .62f : mm * .9f)
                              : mm * 2.9f;
        lane.depth[j] = std::clamp(slab, .20f * mm, 4.5f * mm);
        if (j == n - 1)
            break;
        j = std::min(j + stride, n - 1);
    }
    for (std::uint32_t j = 0; j < n - 1; j += stride) {
        const auto end = std::min(j + stride, n - 1);
        for (auto k = j + 1; k < end; ++k)
            lane.depth[k] = std::lerp(lane.depth[j], lane.depth[end], float(k - j) / float(end - j));
    }
    return lane;
}

// The undercoat follows the actual rear wall. Keep its silhouette open where
// the scan has a split or no wall, particularly between ponytails.
std::vector<Lane> posterior_columns(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &o) {
    std::vector<Lane> out;
    if (a.cavity.posterior_curtain.size() < 2)
        return out;
    const auto h = a.cranial.head_center;
    const float r = a.cranial.skull_radius;
    const float back = a.exterior_bvh.nodes.front().bounds.min.x - .05f * r;
    for (int i = -68; i <= 68; ++i) {
        const float y = h.y + .84f * r * float(i) / 68.f;
        std::vector<PathSample> run;
        auto finish = [&] {
            if (run.size() >= 4) {
                const auto face = run[run.size() / 2].support.face;
                auto lane = prepare_lane(a, run, f.feature_by_face[face], a.faces[face].component, true, o);
                if (!lane.points.empty())
                    out.push_back(std::move(lane));
            }
            run.clear();
        };
        const auto &slices = a.cavity.posterior_curtain;
        for (auto it = slices.rbegin(); it != slices.rend(); ++it) {
            if (y < it->y_min || y > it->y_max || (!run.empty() && run.back().position.z - it->z > .11f * r))
                finish();
            if (y < it->y_min || y > it->y_max)
                continue;
            auto hit = ray_cast(a.mesh, a.exterior_bvh, {h.x - .14f * r, y, it->z}, {-1, 0, 0}, 2.6f * r);
            if (!hit)
                hit = ray_cast(a.mesh, a.exterior_bvh, {back, y, it->z}, {1, 0, 0}, h.x - back - .055f * r);
            if (!hit || hit->position.x > h.x - .055f * r || f.feature_by_face[hit->ref.face] < 0 ||
                (!run.empty() && (length(hit->position - run.back().position) > .20f * r ||
                 a.faces[hit->ref.face].component != a.faces[run.back().support.face].component))) {
                finish();
                continue;
            }
            run.push_back({hit->position, hit->normal, hit->ref});
        }
        finish();
    }
    return out;
}

// Center-out columns miss rear lobes separated by a center part or a gap.
// A supported rear lane also supplies a continuous undercoat route there.
void fill_posterior_lobes(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &o,
                          const std::vector<Lane> &exterior, std::vector<Lane> &undercoat) {
    constexpr std::size_t target = 112;
    if (undercoat.size() >= target)
        return;
    const float r = a.cranial.skull_radius;
    const float inverse = 1.f / (.10f * r);
    const auto h = a.cranial.head_center;
    std::unordered_set<Cell, CellHash> covered;
    const auto cell = [&](const Lane &lane) { return cell_at(lane.points[lane.points.size() / 2].position, inverse); };
    for (const auto &lane : undercoat)
        covered.emplace(cell(lane));
    for (const auto &lane : exterior) {
        if (lane.points.empty())
            continue;
        const auto type = kind(f, lane.feature);
        if (accent(type))
            continue;
        std::size_t begin = 0, best = 0, count = 0;
        for (std::size_t j = 0; j < lane.points.size(); ++j) {
            const auto &p = lane.points[j];
            const auto rel = p.position - h;
            const bool rear = rel.x < -.12f * r && std::abs(rel.y) < 1.22f * r &&
                              p.position.z > a.cavity.z_min - .15f * r && p.position.z < a.cavity.z_max;
            if (!rear || p.support.face < 0) {
                begin = j + 1;
                continue;
            }
            if (j - begin + 1 > count) {
                best = begin;
                count = j - begin + 1;
            }
        }
        if (count < 4)
            continue;
        const auto span = std::span(lane.points).subspan(best, count);
        if (length(span.back().position - span.front().position) < .13f * r ||
            covered.contains(cell_at(span[count / 2].position, inverse)))
            continue;
        auto fill = prepare_lane(a, span, lane.feature, lane.component, true, o);
        if (fill.points.empty())
            continue;
        covered.emplace(cell(fill));
        undercoat.push_back(std::move(fill));
        if (undercoat.size() >= target)
            break;
    }
}

float lock_score(const Lane &a, const Lane &b, float reach) {
    if (a.component != b.component || a.posterior != b.posterior)
        return INFINITY;
    float worst = 0;
    for (float u : {.04f, .24f, .52f, .78f, .96f}) {
        auto i = std::min(a.points.size() - 2, std::size_t(u * float(a.points.size() - 1)));
        const auto &pa = a.points[i];
        const auto &pb = b.points[i];
        const auto ta = unit(a.points[i + 1].position - pa.position);
        const auto tb = unit(b.points[i + 1].position - pb.position);
        if (dot(ta, tb) < .70f || dot(pa.outward, pb.outward) < .55f)
            return INFINITY;
        worst = std::max(worst, length(pa.position - pb.position));
        if (worst > reach)
            return INFINITY;
    }
    return worst;
}

struct GuideLane {
    ScalpPin pin;
    std::vector<PathSample> points;
    float surface_start{};
};

GuideLane guide_from_lane(const SourceAnalysis &a, const Lane &lane, std::uint32_t count) {
    const auto front = lane.points.front();
    const auto pin = pin_to_scalp(a.scalp, front.position);
    if (!pin)
        throw SolveError(MTG_NO_GROOM, "Could not bind a macro lock to the fitted scalp");
    const auto root = scalp_pin_position(a.scalp, *pin);
    // A hidden guide can reach a distal region from its nearest scalp rail.
    // Place a waypoint behind the silhouette rather than cutting across the face.
    const auto h = a.cranial.head_center;
    const float r = a.cranial.skull_radius;
    std::vector<PathSample> path{{root, front.outward, {}}};
    if (length(front.position - root) > .32f * r) {
        auto bend = mix(root, front.position, .54f);
        if (aperture_zone(a, bend))
            bend.x = std::min(bend.x, h.x - .18f * r);
        path.push_back({bend, front.outward, {}});
    }
    if (length(front.position - path.back().position) < 1e-7f)
        path.pop_back();
    const auto prefix = path.size();
    path.insert(path.end(), lane.points.begin(), lane.points.end());
    Arc arc(path);
    GuideLane guide{*pin, {}, arc.s[prefix] / arc.s.back()};
    guide.points.resize(count);
    auto split = std::clamp(std::uint32_t(std::lround(guide.surface_start * (count - 1))), 1u, count - 2);
    if (!prefix)
        split = 0;
    for (std::uint32_t j = 0; j < count; ++j) {
        const float u = j < split ? guide.surface_start * float(j) / float(split)
                                 : std::lerp(guide.surface_start, 1.f, float(j - split) / float(count - 1 - split));
        guide.points[j] = arc.at(path, u);
    }
    guide.points.front() = {root, front.outward, {}};
    const Arc emitted(guide.points);
    guide.surface_start = emitted.s[split] / emitted.s.back();
    return guide;
}
} // namespace

GroomDraft synthesize_clumps(const SourceAnalysis &a, const FlowAndFeatures &f, const TraceSet &traces,
                             const SolveOptions &o, MtgSolveStats &stats) {
    const auto budget = o.strand_count ? o.strand_count : (a.faces.size() >= 500000 ? 125000u : 62000u);
    std::vector<Lane> lanes(traces.paths.size());
    parallel_ranges(lanes.size(), o.thread_count, 20, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            const auto &route = traces.paths[i];
            auto raw = std::span(traces.samples).subspan(route.samples.first, route.samples.count);
            lanes[i] = prepare_lane(a, raw, route.feature, route.component, false, o);
        }
    });
    auto undercoat = posterior_columns(a, f, o);
    fill_posterior_lobes(a, f, o, lanes, undercoat);
    lanes.insert(lanes.end(), std::make_move_iterator(undercoat.begin()), std::make_move_iterator(undercoat.end()));
    std::vector<std::size_t> representative, eligible;
    std::unordered_multimap<Cell, LockId, CellHash> nearby;
    const float reach = std::min(a.frame.canonical_mm(8), .115f * a.cranial.skull_radius);
    const float inverse = 1.f / reach;
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        auto &lane = lanes[i];
        if (lane.points.empty())
            continue;
        const auto c = cell_at(lane.points[lane.points.size() / 2].position, inverse);
        float best = INFINITY;
        for (int z = -1; z <= 1; ++z)
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x) {
                    auto [it, end] = nearby.equal_range({c.x + x, c.y + y, c.z + z});
                    for (; it != end; ++it) {
                        const auto id = it->second;
                        const auto score = lock_score(lane, lanes[representative[id]], reach);
                        if (score < best) {
                            best = score;
                            lane.lock = id;
                        }
                    }
                }
        if (lane.lock < 0) {
            if (representative.size() >= std::min(budget, o.max_macro_locks))
                continue;
            lane.lock = LockId(representative.size());
            representative.push_back(i);
            nearby.emplace(c, lane.lock);
        }
        eligible.push_back(i);
    }
    GroomDraft draft;
    draft.guide_curve_count = std::uint32_t(representative.size());
    if (!draft.guide_curve_count)
        throw SolveError(MTG_NO_GROOM, "No supported lanes on the hair exterior");
    const auto reserve = std::min({budget / 100u, 1400u, budget - draft.guide_curve_count});
    const auto render_count = budget - reserve;
    const auto count = std::uint64_t(render_count) + draft.guide_curve_count;
    if (count * o.points_per_curve > INT32_MAX)
        throw SolveError(MTG_LIMIT_EXCEEDED, "Requested groom exceeds Blender's point domain");
    draft.curves.resize(std::size_t(count));
    draft.points.resize(std::size_t(count) * o.points_per_curve);

    std::vector<GuideLane> guide_lanes(draft.guide_curve_count);
    parallel_ranges(guide_lanes.size(), o.thread_count, 24, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i)
            guide_lanes[i] = guide_from_lane(a, lanes[representative[i]], o.points_per_curve);
    });

    std::vector<double> cumulative;
    double total = 0;
    for (auto index : eligible) {
        const auto &lane = lanes[index];
        // Local lanes retain their area allocation even when several share a lock.
        const float arc = Arc(lane.points).s.back() / a.cranial.skull_radius;
        total += lane.posterior ? 3.4 : std::clamp(.80f + .42f * arc, .92f, 1.46f);
        cumulative.push_back(total);
    }
    const float mm = a.frame.canonical_mm(1);
    parallel_ranges(draft.curves.size(), o.thread_count, 48, [&](auto first, auto last) {
        for (auto row = first; row < last; ++row) {
            const bool guide = row < draft.guide_curve_count;
            const auto k = guide ? row : row - draft.guide_curve_count;
            const double q = (double(k) + .5) / render_count;
            const auto &lane = lanes[guide ? representative[k] : eligible[std::size_t(
                std::lower_bound(cumulative.begin(), cumulative.end(), q * total) - cumulative.begin())]];
            const auto &guide_lane = guide_lanes[lane.lock];
            const auto type = kind(f, lane.feature);
            const bool lateral = type == FeatureKind::cheek_petal;
            auto &c = draft.curves[row];
            c.kind = guide ? CurveKind::macro_guide : lane.posterior ? CurveKind::posterior_undercoat
                                  : lateral ? CurveKind::lateral_fill : CurveKind::fiber;
            c.guide_curve_index = c.lock_id = lane.lock;
            c.feature = lane.feature;
            c.source_component = lane.component;
            c.foreground_tier = type == FeatureKind::bang ? MTG_TIER_FRINGE : lateral ? MTG_TIER_CHEEK : MTG_TIER_BODY;
            if (type == FeatureKind::braid_lobe) {
                c.braid_bundle = lane.feature;
                c.updo_region = MTG_UPDO_PLAIT;
            }
            const auto seed = hash32(o.seed ^ std::uint32_t(row));
            auto rand = [&](unsigned j) { return random01(seed + j); };
            const float roll = rand(0);
            c.layer = lane.posterior ? MTG_LAYER_UNDERCOAT : roll < .16f ? 0 : roll < .50f ? 1 : roll < .88f ? 2 : 3;
            c.density_key = rand(1);
            c.flyaway_key = rand(2);
            c.feather_tip = rand(3) < .22f;
            if (guide)
                c.pin = guide_lane.pin;
            else
                c.parent_lock_id = lane.lock;
            const float depth = lane.posterior ? .24f : std::min(.98f, .25f + .20f * c.layer + .14f * rand(4));
            const float width = (rand(5) * 2 - 1) * mm * (type == FeatureKind::thin_wisp ? .41f : 1.13f);
            const float phase = rand(6) * 6.2831853f;
            const float start = guide ? 0.f : .077f * rand(7);
            const bool shaped_tip = type == FeatureKind::bang || type == FeatureKind::cheek_petal || accent(type);
            const float end = guide || rand(10) < (shaped_tip ? .65f : .22f) ? 1.f : 1.f - .065f * rand(8);
            const float thickness = (.86f + .27f * rand(9)) * mm;
            c.points = {std::uint32_t(row * o.points_per_curve), o.points_per_curve};
            for (std::uint32_t j = 0; j < c.points.count; ++j) {
                const float u = float(j) / float(c.points.count - 1);
                const float v = std::lerp(start, end, u);
                const float s = v * float(lane.points.size() - 1);
                const std::size_t k0 = std::min(std::size_t(s), lane.points.size() - 2);
                const auto t = s - float(k0);
                auto p = guide ? guide_lane.points[j] : blend(lane.points[k0], lane.points[k0 + 1], t);
                if (!guide) {
                    const auto side = unit(cross(p.outward, lane.points[k0 + 1].position - lane.points[k0].position));
                    const bool aperture = aperture_zone(a, p.position);
                    const float envelope = .25f + .75f * smooth(u / .16f) * (1 - smooth((u - .80f) / .20f));
                    const float slab = std::lerp(lane.depth[k0], lane.depth[k0 + 1], t);
                    const float layer = std::min(slab * (1 - depth) * o.volume_loft,
                                                 std::max(0.f, solid_gap(a, p.position) - o.head_clearance_mm * mm));
                    const float weave = width * (.90f + .10f * std::sin(phase + 4 * v)) * envelope;
                    p.position = p.position + side * (weave * (aperture ? .36f : 1.f)) -
                                 p.outward * (aperture ? std::min(layer, mm * .6f) : layer);
                }
                auto &out = draft.points[c.points.first + j];
                out.sample = p;
                out.volume_depth = depth;
                const float taper = std::pow(std::max(0.f, 1 - u * u), 1.12f);
                out.radius = thickness * std::lerp(o.tip_radius_mm, o.root_radius_mm, taper);
                if (!guide)
                    out.parent_u = std::lerp(guide_lane.surface_start, 1.f, v);
            }
        }
    });
    stats.macro_lock_count = stats.guide_curve_count = draft.guide_curve_count;
    stats.render_curve_count = render_count;
    return draft;
}

void finalize_parent_bindings(const SourceAnalysis &a, const FlowAndFeatures &, const SolveOptions &o,
                              GroomDraft &d) {
    struct Parent {
        std::vector<float> arc;
    };
    std::vector<Parent> parents(d.guide_curve_count);
    for (std::size_t i = 0; i < parents.size(); ++i) {
        const auto &c = d.curves[i];
        auto p = std::span(d.points).subspan(c.points.first, c.points.count);
        auto &arc = parents[i].arc;
        arc.resize(p.size());
        for (std::size_t j = 1; j < p.size(); ++j)
            arc[j] = arc[j - 1] + length(p[j].sample.position - p[j - 1].sample.position);
        if (!(arc.back() > 0))
            throw SolveError(MTG_NO_GROOM, "Collapsed macro guide");
    }
    std::vector<std::uint8_t> valid(d.curves.size(), 1);
    parallel_ranges(d.curves.size(), o.thread_count, 32, [&](std::size_t first, std::size_t last) {
        for (auto row = first; row < last; ++row) {
            auto &c = d.curves[row];
            auto p = std::span(d.points).subspan(c.points.first, c.points.count);
            const auto &arc = parents.at(c.lock_id).arc;
            const auto &guide = d.curves.at(c.lock_id);
            const auto gp = std::span(d.points).subspan(guide.points.first, guide.points.count);
            const float mm = a.frame.canonical_mm(1);
            std::size_t begin = 0, best = 0, longest = 1;
            for (std::size_t j = 1; j < p.size(); ++j) {
                const auto &left = p[j - 1].sample;
                const auto &right = p[j].sample;
                if (length(left.position - right.position) < 1e-8f ||
                    (row >= d.guide_curve_count && !supported_chord(a, left, right, .92f * mm)))
                    begin = j;
                if (j - begin + 1 > longest) {
                    best = begin;
                    longest = j - begin + 1;
                }
            }
            if (longest < 2 || (row < d.guide_curve_count && longest != p.size())) {
                valid[row] = 0;
                continue;
            }
            if (longest != p.size()) {
                c.points.first += std::uint32_t(best);
                c.points.count = std::uint32_t(longest);
                p = p.subspan(best, longest);
                p.back().radius = std::min(p.back().radius, mm * o.tip_radius_mm);
            }
            if (c.parent_lock_id < 0)
                continue;
            // Project near the authored rest station. Bounding station drift by
            // adjacent authored stations avoids jumping to another wrap of a curl.
            const float eps = 2e-6f;
            float previous = -eps;
            for (std::size_t j = 0, k = 1; j < p.size(); ++j) {
                const float prior = std::clamp(p[j].parent_u, 0.f, 1.f);
                const auto pos = p[j].sample.position;
                const auto hi = j + 1 < p.size() ? std::lerp(prior, p[j + 1].parent_u, .46f) : 1.f;
                const auto lo = std::min(hi, std::max(std::nextafter(previous, 1.f), prior - .055f));
                const auto end = std::clamp(prior + .055f, lo, hi);
                while (k + 1 < arc.size() && arc[k] / arc.back() < lo)
                    ++k;
                float station = std::clamp(prior, lo, hi), best_cost = INFINITY;
                for (auto q = k; q < arc.size() && arc[q - 1] / arc.back() <= end; ++q) {
                    const float u0 = arc[q - 1] / arc.back(), u1 = arc[q] / arc.back();
                    const auto x = gp[q - 1].sample.position;
                    const auto seg = gp[q].sample.position - x;
                    const float lower = std::max(lo, u0), upper = std::min(end, u1);
                    if (u1 <= u0 || lower > upper)
                        continue;
                    const auto target = std::clamp(std::lerp(u0, u1, dot(pos - x, seg) / dot(seg, seg)), lower, upper);
                    const auto dx = pos - mix(x, gp[q].sample.position, (target - u0) / (u1 - u0));
                    const float du = (target - prior) * arc.back() * .42f;
                    const float cost = dot(dx, dx) + du * du;
                    if (cost < best_cost) {
                        best_cost = cost;
                        station = target;
                    }
                }
                p[j].parent_u = station;
                previous = station;
            }
            c.parent_u = p.front().parent_u;
            c.pin = {};
        }
    });
    // Remove failed curves and their dependents together. Remap row and lock
    // indices in one pass, retaining the dense authored-guide prefix.
    std::vector<LockId> remap(parents.size(), -1);
    std::uint32_t guides = 0;
    for (std::size_t i = 0; i < parents.size(); ++i)
        if (valid[i])
            remap[i] = LockId(guides++);
    std::size_t curves = 0, points = 0;
    for (std::size_t i = 0; i < d.curves.size(); ++i) {
        auto c = d.curves[i];
        auto lock = remap.at(c.lock_id);
        if (!valid[i] || lock < 0)
            continue;
        c.guide_curve_index = c.lock_id = lock;
        if (c.parent_lock_id >= 0)
            c.parent_lock_id = lock;
        if (points != c.points.first)
            std::move(d.points.begin() + c.points.first, d.points.begin() + c.points.first + c.points.count,
                      d.points.begin() + points);
        c.points.first = std::uint32_t(points);
        points += c.points.count;
        d.curves[curves++] = c;
    }
    if (!guides || curves == guides)
        throw SolveError(MTG_NO_GROOM, "No clearance-valid render curves");
    d.guide_curve_count = guides;
    d.curves.resize(curves);
    d.points.resize(points);
}
} // namespace mtg
