#include "groom_internal.hpp"
#include <numbers>

#include <algorithm>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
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
            const auto feat = kind(f, f.feature_by_face[i]);
            const bool forehead = p.x > head.x + .40f * r && std::abs(p.y - head.y) < .86f * r;
            auto down = unit(tangent({0, 0, -1}, n));
            const auto from_crown = unit(tangent(p - a.cranial.crown_center, n));
            auto reference = unit(from_crown * .62f + down * (.12f + .52f * (1 - std::abs(n.z))));
            auto axis = f.flow[i].tangent_axis;
            if (f.has_updo_bun && feat == FeatureKind::updo_coil) {
                const auto swirl = unit(tangent(cross({0, 1, 0}, p - f.updo_gather), n));
                const auto coil_ref = length(gradient) > 1e-6f ? unit(gradient) : (length(swirl) > .1f ? swirl : reference);
                field[i] = dot(axis, coil_ref) < 0 ? axis * -1 : axis;
                continue;
            }
            const bool pulled_updo_sheet =
                f.has_updo_bun && (feat == FeatureKind::sheet || feat == FeatureKind::posterior) &&
                p.x < head.x + .42f * r && p.z > head.z - 1.32f * r;
            if (pulled_updo_sheet) {
                const auto to_bun = unit(tangent(f.updo_gather - p, n));
                if (length(to_bun) > .1f)
                    reference = to_bun;
            }
            if (dot(axis, reference) < 0)
                axis = axis * -1;
            if (!pulled_updo_sheet && forehead && length(down) > .1f && p.z < a.cranial.crown_center.z - .22f * r) {
                if (dot(axis, down) < 0)
                    axis = axis * -1;
                const float curl = .34f + .33f * f.flow[i].coherence;
                axis = unit(mix(down, axis, curl));
            } else if (length(reference) > .1f) {
                const float trust = pulled_updo_sheet ? (.70f + .26f * f.flow[i].coherence)
                                                      : (.60f + .32f * f.flow[i].coherence);
                axis = unit(mix(reference, axis, trust));
            }
            const auto sign_reference =
                pulled_updo_sheet ? reference : (reference + unit(gradient) * .26f);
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
    for (int step = 0; step < 8192 && traveled < limit; ++step) {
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
bool cavity_clear(const SourceAnalysis &, Vec3f from, Vec3f to);
Vec3f inset_core(const SourceAnalysis &, const PathSample &);

// Low-poly braids may consist of overlapping but disconnected lobes. The
// exterior line field must not jump between them. The interior route can
// cross at a measured contact, including a chain of successive plait lobes.
void connect_core_islands(const SourceAnalysis &a, std::span<const Vec3f> centers, GeodesicField &g) {
    const auto n = g.upstream.size();
    std::vector<int> island(n, -1);
    std::vector<FaceId> pending;
    int groups = 1; // 0 is the already rooted forest.
    auto visit = [&](FaceId from, auto &&accept) {
        for (int k = 0; k < 3; ++k) {
            const auto edge = a.topology.twin[3 * std::size_t(from) + k];
            if (edge >= 0)
                accept(edge / 3, from);
        }
    };
    for (std::size_t i = 0; i < n; ++i) {
        if (g.upstream[i] >= 0) {
            island[i] = 0;
            continue;
        }
        if (island[i] >= 0 || !active(a, FaceId(i)))
            continue;
        const int group = groups++;
        island[i] = group;
        pending.assign(1, FaceId(i));
        for (std::size_t j = 0; j < pending.size(); ++j)
            visit(pending[j], [&](FaceId to, FaceId) {
                if (g.upstream[to] < 0 && island[to] < 0) {
                    island[to] = group;
                    pending.push_back(to);
                }
            });
    }
    if (groups == 1)
        return;

    const auto r = a.cranial.skull_radius;
    const auto reach = std::min(.34f * r, a.frame.canonical_mm(32));
    const auto width = .5f * reach, inverse = 1.f / width;
    struct Site {
        FaceId face;
        float center_distance;
    };
    std::unordered_map<Cell, std::vector<Site>, CellHash> sites;
    for (const auto &entry : a.exterior_cloud.samples) {
        const auto face = entry.ref.face;
        if (island[face] < 0)
            continue;
        const auto p = centers[face];
        const auto cell = cell_at(p, inverse);
        const auto center = Vec3f{cell.x + .5f, cell.y + .5f, cell.z + .5f} * width;
        const auto distance = length(p - center);
        auto &bucket = sites[cell];
        auto i = std::find_if(bucket.begin(), bucket.end(), [&](Site site) { return island[site.face] == island[face]; });
        if (i == bucket.end())
            bucket.push_back({face, distance});
        else if (std::pair{distance, face} < std::pair{i->center_distance, i->face})
            *i = {face, distance};
    }
    struct Contact {
        FaceId a, b;
        float cost;
    };
    std::map<std::pair<int, int>, Contact> contacts;
    for (const auto &[cell, bucket] : sites)
        for (const auto site : bucket) {
            const auto from = site.face;
            if (island[from] == 0)
                continue;
            for (int z = -2; z <= 2; ++z)
                for (int y = -2; y <= 2; ++y)
                    for (int x = -2; x <= 2; ++x) {
                        const auto it = sites.find({cell.x + x, cell.y + y, cell.z + z});
                        if (it == sites.end())
                            continue;
                        for (const auto other : it->second) {
                            const auto to = other.face;
                            if (island[to] >= island[from])
                                continue;
                            const auto p = centers[from], q = centers[to];
                            const auto delta = q - p;
                            const auto d = length(delta);
                            if (d > reach || d < 1e-8f)
                                continue;
                            const auto np = a.faces[from].normal, nq = a.faces[to].normal;
                            // Contacts fit into one local lock or tie. Reject
                            // a front-facing shot out through opposing walls.
                            if (dot(delta, np - nq) > .95f * d && d > .036f * r)
                                continue;
                            const auto cost = d + std::max(0.f, d - .045f * r) * 1.5f;
                            const auto key = std::pair{island[to], island[from]};
                            const auto best = contacts.find(key);
                            if (best != contacts.end() &&
                                std::tuple{cost, to, from} >= std::tuple{best->second.cost, best->second.a, best->second.b})
                                continue;
                            const auto mid_pq = mix(p, q, .5f);
                            if (aperture_zone(a, mid_pq) &&
                                (p.y - a.cranial.head_center.y) * (q.y - a.cranial.head_center.y) < 0.f &&
                                std::abs(p.y - q.y) > .16f * r)
                                continue;
                            if (solid_gap(a, mid_pq) < -.065f * r || crosses_cavity(a, p, q))
                                continue;
                            const auto core_a = inset_core(a, {p, np, {from, center_bary}});
                            const auto core_b = inset_core(a, {q, nq, {to, center_bary}});
                            if (length(core_b - core_a) > reach * 1.35f || !cavity_clear(a, core_a, core_b))
                                continue;
                            contacts.insert_or_assign(key, Contact{to, from, cost});
                        }
                    }
        }
    std::vector<std::vector<Contact>> graph(groups);
    for (const auto &[key, link] : contacts) {
        graph[key.first].push_back(link);
        graph[key.second].push_back({link.b, link.a, link.cost});
    }
    using Step = std::tuple<float, FaceId, FaceId>;
    std::priority_queue<Step, std::vector<Step>, std::greater<>> queue;
    auto push = [&](int group, float distance) {
        for (auto link : graph[group])
            if (g.upstream[link.b] < 0)
                queue.emplace(distance + link.cost, link.a, link.b);
    };
    push(0, 0.f);
    while (!queue.empty()) {
        const auto [cost, from, to] = queue.top();
        queue.pop();
        if (g.upstream[to] >= 0)
            continue;
        const int group = island[to];
        g.upstream[to] = from;
        pending.assign(1, to);
        for (std::size_t j = 0; j < pending.size(); ++j)
            visit(pending[j], [&](FaceId next, FaceId prev) {
                if (island[next] == group && g.upstream[next] < 0) {
                    g.upstream[next] = prev;
                    pending.push_back(next);
                }
            });
        push(group, cost);
    }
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
    g.upstream.assign(n, invalid_id);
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
            g.upstream[face] = face;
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
                g.upstream[j] = face;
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
        g.upstream[best] = best;
        q.emplace(0.f, best);
        flood();
    }
    // A crease cuts the exterior integrator. Inside a continuous shell it can
    // still carry a root route. Extend only into faces the flow flood missed.
    std::queue<FaceId> core_front;
    auto extend = [&](FaceId face) {
        auto reach = [&](FaceId next) {
            if (g.upstream[next] < 0) {
                g.upstream[next] = face;
                core_front.push(next);
            }
        };
        for (int k = 0; k < 3; ++k) {
            const auto edge = a.topology.twin[3 * std::size_t(face) + k];
            if (edge >= 0)
                reach(edge / 3);
        }
        if (const auto it = links.find(face); it != links.end())
            for (auto link : it->second)
                reach(link.other);
    };
    for (std::size_t face = 0; face < n; ++face)
        if (std::isfinite(g.distance[face]))
            extend(FaceId(face));
    while (!core_front.empty()) {
        extend(core_front.front());
        core_front.pop();
    }
    connect_core_islands(a, centers, g);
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
                const bool short_feature = type == FeatureKind::bang || type == FeatureKind::cheek_petal ||
                                           type == FeatureKind::ahoge;
                const float upstream = radius * (short_feature ? 1.35f : long_lock ? 5.3f : 3.0f);
                const float downstream = radius * (short_feature ? .86f : long_lock ? 4.4f : 2.85f) *
                                         (.84f + .16f * variation);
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
    const auto refill_cap = f.has_updo_bun ? (count * 3u) / 4u : count / 2u;
    for (const auto &r : stratified(count * 3u, 0x53f4a871u)) {
        if (refill.size() >= refill_cap)
            break;
        auto p = sample(a, r);
        const auto feat = kind(f, f.feature_by_face[r.face]);
        const unsigned min_cov =
            (f.has_updo_bun && (feat == FeatureKind::sheet || feat == FeatureKind::posterior)) ? 3u : 2u;
        if (mark(p, false) >= min_cov)
            continue;
        const float offset = .002f * radius;
        if (ray_cast(a.mesh, a.exterior_bvh, p.position + p.outward * offset, p.outward, 2.6f * radius, r.face)) {
            const float sy = std::copysign(1.f, p.position.y - a.cranial.head_center.y);
            Vec3f side{0, .8f * sy, .20f};
            auto oblique = unit(p.outward + side);
            auto rear_lat = unit(p.outward * .45f + Vec3f{-.35f, .92f * sy, 0.f});
            if (ray_cast(a.mesh, a.exterior_bvh, p.position + oblique * offset, oblique, 2.6f * radius, r.face) &&
                ray_cast(a.mesh, a.exterior_bvh, p.position + rear_lat * offset, rear_lat, 2.6f * radius, r.face))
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
struct StreamFrame {
    Vec3f normal, binormal, tangent;

    Vec3f coordinates(Vec3f v) const { return {dot(v, normal), dot(v, binormal), dot(v, tangent)}; }
    Vec3f offset(Vec3f v) const { return normal * v.x + binormal * v.y + tangent * v.z; }
};

Vec3f transport_section(Vec3f vector, Vec3f from, Vec3f to) {
    const auto axis = cross(from, to);
    const float cosine = dot(from, to);
    if (cosine < -.999f)
        return unit(vector - to * dot(vector, to));
    return unit(vector + cross(axis, vector) + cross(axis, cross(axis, vector)) * (1.f / (1.f + cosine)));
}

struct Lane {
    FeatureId feature;
    ComponentId component;
    std::vector<PathSample> points;
    std::vector<float> depth;
    LockId lock{-1};
    bool posterior{};
};

struct StreamSection {
    StreamFrame frame;
    Vec3f outward, lateral; // Measured cross-section directions in the transported frame.
};

std::vector<StreamSection> stream_sections(const Lane &lane) {
    std::vector<StreamSection> sections;
    sections.reserve(lane.points.size());
    for (std::size_t i = 0; i < lane.points.size(); ++i) {
        const auto &p = lane.points[i];
        const auto tangent = unit(lane.points[std::min(i + 1, lane.points.size() - 1)].position -
                                  lane.points[i > 0 ? i - 1 : i].position);
        const auto side = unit(cross(p.outward, tangent));
        const auto normal = i == 0 ? unit(cross(tangent, side)) :
                            transport_section(sections.back().frame.normal, sections.back().frame.tangent, tangent);
        const StreamFrame frame{normal, unit(cross(tangent, normal)), tangent};
        sections.push_back({frame, frame.coordinates(p.outward), frame.coordinates(side)});
    }
    return sections;
}

bool visible_rim(const SourceAnalysis &a, Vec3f point) {
    const auto relative = point - a.cranial.head_center;
    const auto r = a.cranial.skull_radius;
    if (!aperture_zone(a, point) || relative.x < .18f * r || std::abs(relative.y) > .59f * r)
        return true;
    const auto mm = a.frame.canonical_mm(1);
    const auto tolerance = 1.85f * mm + .017f * r;
    const auto front = ray_cast(a.mesh, a.exterior_bvh, point + Vec3f{.42f * r, 0, 0}, {-1, 0, 0},
                                .42f * r + tolerance);
    return front && front->normal.x >= .05f && std::abs(front->position.x - point.x) <= tolerance;
}

// Midpoints protect the aperture even if both controls lie on different
// valid rims. There is no forward span unless hair supports its interior.
bool supported_chord(const SourceAnalysis &a, const PathSample &l, const PathSample &r, float embedded) {
    const auto mid = mix(l.position, r.position, .5f);
    if (!visible_rim(a, mid))
        return false;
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
    if (raw.size() < 2)
        return lane;
    Arc arc(raw);
    const auto n = std::max(o.points_per_curve, std::min(76u, 1u + static_cast<unsigned>(
        std::ceil(arc.s.back() / (.078f * a.cranial.skull_radius)))));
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

// A positive, sub-filament radius encodes the hidden control prefix in ABI
// 100. The Blender bridge masks it before rendering; exporters still get a
// continuous, positive-width polyline.

bool cavity_clear(const SourceAnalysis &a, Vec3f from, Vec3f to) {
    if (crosses_cavity(a, from, to))
        return false;
    // An open scan has no reliable global inside/outside test. At the mouth
    // and cheeks demand local inward support, even in gaps in the lining BVH.
    const float mm = a.frame.canonical_mm(1), r = a.cranial.skull_radius;
    const auto hc = a.cranial.head_center;
    for (float t : {.25f, .5f, .75f}) {
        const auto p = mix(from, to, t);
        if (!aperture_zone(a, p))
            continue;
        if (!visible_rim(a, p))
            return false;
        if (p.z > hc.z + .22f * r)
            continue;
        if (const auto sp = pin_to_scalp(a.scalp, p);
            sp && length(scalp_pin_position(a.scalp, *sp) - p) <= 6.5f * mm)
            continue;
        const auto h = nearest_exterior(a, p, 16.f * mm, {});
        if (h && dot(p - h->position, h->normal) <= .55f * mm && !crosses_cavity(a, p, h->position))
            continue;
        const auto wall = ray_cast(a.mesh, a.exterior_bvh, p, {1, 0, 0}, .36f * r);
        if (wall && wall->normal.x >= .12f && !crosses_cavity(a, p, wall->position))
            continue;
        if (std::abs(p.y - hc.y) > .26f * r) {
            const Vec3f lat{0.f, p.y >= hc.y ? 1.f : -1.f, 0.f};
            const auto side_wall = ray_cast(a.mesh, a.exterior_bvh, p, lat, .28f * r);
            if (side_wall && dot(side_wall->normal, lat) >= .18f && !crosses_cavity(a, p, side_wall->position))
                continue;
        }
        return false;
    }
    return true;
}

bool inside_segment(const SourceAnalysis &a, Vec3f from, Vec3f to) {
    const auto d = to - from;
    const auto len = length(d);
    const auto eps = a.frame.canonical_mm(.08f);
    return cavity_clear(a, from, to) && (len <= 2 * eps ||
           !ray_cast(a.mesh, a.exterior_bvh, from + d * (eps / len), d * (1 / len), len - 2 * eps));
}

Vec3f inset_core(const SourceAnalysis &a, const PathSample &p) {
    const float mm = a.frame.canonical_mm(1), r = a.cranial.skull_radius;
    const auto n = p.outward;
    const auto opposite = ray_cast(a.mesh, a.exterior_bvh, p.position - n * (.10f * mm),
                                   n * -1.f, .42f * r, p.support.face);
    float depth = .85f * mm;
    if (opposite)
        depth = dot(opposite->normal, n) < -.25f ? .39f * (opposite->distance + .1f * mm)
                                                 : std::min(depth, .30f * opposite->distance);
    if (aperture_zone(a, p.position))
        depth = std::min(depth, 2.2f * mm);
    depth = std::clamp(depth, .09f * mm, .105f * r);
    auto core = p.position - n * depth;
    if (crosses_cavity(a, p.position, core))
        core = p.position - n * (.09f * mm);
    return core;
}

float turn_cos(Vec3f a, Vec3f b, Vec3f c) {
    return dot(unit(b - a), unit(c - b));
}

void fair_core(const SourceAnalysis &a, std::vector<Vec3f> &path) {
    const auto mm = a.frame.canonical_mm(1);
    for (std::size_t j = 1; j + 1 < path.size();) {
        const auto l = path[j - 1], p = path[j], r = path[j + 1];
        if (turn_cos(l, p, r) >= .25f) {
            ++j;
            continue;
        }
        // A dual-graph walk is a staircase. Remove a dogleg when its chord
        // stays inside the measured shell, including around short backtracks.
        const float turn = turn_cos(l, p, r);
        const bool local_backtrack = turn < -.72f &&
            std::min(length(p - l), length(r - p)) < 4 * mm && cavity_clear(a, l, r);
        if (length(r - l) > .12f * mm && (inside_segment(a, l, r) || local_backtrack)) {
            path.erase(path.begin() + j);
            j = std::max(std::size_t(1), j - 1);
            continue;
        }
        auto left = mix(l, p, .57f), right = mix(r, p, .57f);
        // Cut the corner within that local corridor, retaining its end stations.
        if (length(left - right) > .12f * mm && inside_segment(a, left, right) &&
            inside_segment(a, l, left) && inside_segment(a, right, r)) {
            const auto center = mix(mix(left, right, .5f), p, .28f);
            if (inside_segment(a, left, center) && inside_segment(a, center, right) &&
                turn_cos(left, center, right) > turn_cos(l, p, r)) {
                path[j] = left;
                path.insert(path.begin() + j + 1, {center, right});
                j += 3;
                continue;
            }
        }
        ++j;
    }
    // Bevel the remaining dual-graph hairpin doglegs in the measured corridor.
    for (int pass = 0; pass < 3; ++pass) {
        for (std::size_t j = 1; j + 1 < path.size();) {
            const auto l = path[j - 1], p = path[j], r = path[j + 1];
            const float turn = turn_cos(l, p, r);
            if (turn >= -.88f) {
                ++j;
                continue;
            }
            if (length(r - l) > .10f * mm &&
                std::min(length(p - l), length(r - p)) < 8.f * mm && cavity_clear(a, l, r)) {
                path.erase(path.begin() + j);
                j = std::max(std::size_t(1), j - 1);
                continue;
            }
            const auto left = mix(l, p, .55f), right = mix(r, p, .55f);
            const auto center = mix(mix(left, right, .5f), p, .20f);
            if (length(left - l) > .05f * mm && length(center - left) > .05f * mm &&
                length(right - center) > .05f * mm && length(r - right) > .05f * mm &&
                cavity_clear(a, l, left) && cavity_clear(a, left, center) &&
                cavity_clear(a, center, right) && cavity_clear(a, right, r) &&
                turn_cos(left, center, right) > turn) {
                path[j] = left;
                path.insert(path.begin() + j + 1, {center, right});
                j += 3;
                continue;
            }
            ++j;
        }
    }
}

// Route around a peeled fold when all direct chords hit it. Use a bounded
// cross-section of the local lock and require a measured inward support
// at the bypass, so it cannot become a chord bridging two remote locks.
std::optional<Vec3f> core_bypass(const SourceAnalysis &a, Vec3f from, Vec3f to, Vec3f normal) {
    const float mm = a.frame.canonical_mm(1), r = a.cranial.skull_radius;
    const auto delta = to - from;
    const auto dir = unit(delta);
    if (length(delta) > .20f * r)
        return {};
    auto u = unit(cross(dir, normal));
    if (length(u) < .1f)
        u = unit(cross(dir, std::abs(dir.z) < .8f ? Vec3f{0,0,1} : Vec3f{1,0,0}));
    const auto v = cross(dir, u);
    const auto center = mix(from, to, .5f);
    for (float radius : {1.1f * mm, 2.4f * mm, 4.2f * mm, 7.f * mm, .12f * r}) {
        for (int k = 0; k < 12; ++k) {
            const float angle = k * .52359878f;
            const auto probe = center + (u * std::cos(angle) + v * std::sin(angle)) * radius;
            const auto hit = nearest_exterior(a, probe, std::max(3.f * mm, .10f * r), {});
            if (!hit || dot(probe - hit->position, hit->normal) > .15f * mm ||
                solid_gap(a, probe) < -.08f * r)
                continue;
            if (cavity_clear(a, from, probe) && cavity_clear(a, probe, to))
                return probe;
        }
    }
    return {};
}

ScalpRoute scalp_route(const SourceAnalysis &a, const GeodesicField &g, PathSample front) {
    const float r = a.cranial.skull_radius, mm = a.frame.canonical_mm(1);
    auto face = front.support.face;
    if (!active(a, face))
        return {};
    std::vector<Vec3f> core{inset_core(a, front)};
    auto previous = front.position;
    bool connected = g.upstream[face] >= 0;
    // Keep the face chain through real hinges and measured ties. Cursor samples
    // are independent of triangle density. Insert a nearer station at a crease
    // where a coarse chord would leave the shell.
    if (connected) {
        std::vector<PathSample> section{front};
        // A coarse centerline chord can clip a deeply folded cavity wall.
        // Subdivide along the original face chain before trying a shallower
        // route along the same sheet. Never jump across the peeled lining.
        auto append = [&](auto &&self, std::size_t left, std::size_t right) -> bool {
            const auto &from = section[left];
            const auto &to = section[right];
            const auto end = inset_core(a, to);
            auto add = [&](Vec3f p) {
                if (length(p - core.back()) > .12f * mm)
                    core.push_back(p);
            };
            if (cavity_clear(a, core.back(), end)) {
                add(end);
                return true;
            }
            if (right - left > 1) {
                const auto middle = left + (right - left) / 2;
                return self(self, left, middle) && self(self, middle, right);
            }
            auto shallow_from = from.position - from.outward * (.13f * mm);
            auto shallow_to = to.position - to.outward * (.13f * mm);
            const bool shallow_start = cavity_clear(a, core.back(), shallow_from);
            if (shallow_start && cavity_clear(a, shallow_from, shallow_to)) {
                add(shallow_from);
                add(shallow_to);
                return true;
            }
            const auto &tri = a.mesh.triangles[from.support.face];
            for (int k = 0; k < 3; ++k) {
                const auto edge = a.topology.twin[3 * std::size_t(from.support.face) + k];
                if (edge < 0 || edge / 3 != to.support.face)
                    continue;
                const auto hinge = mix(a.mesh.vertices[tri[(k + 1) % 3]], a.mesh.vertices[tri[(k + 2) % 3]], .5f);
                const auto q = hinge - unit(from.outward + to.outward) * (.13f * mm);
                if (shallow_start && cavity_clear(a, shallow_from, q) && cavity_clear(a, q, shallow_to)) {
                    add(shallow_from);
                    add(q);
                    add(shallow_to);
                    return true;
                }
            }
            for (const auto &target : {end, shallow_to}) {
                const auto bypass = core_bypass(a, core.back(), target, from.outward);
                if (bypass) {
                    add(*bypass);
                    add(target);
                    return true;
                }
            }
            return false;
        };
        while (g.upstream[face] != face) {
            face = g.upstream[face];
            const auto p = sample(a, {face, center_bary});
            section.push_back(p);
            const bool terminal = g.upstream[face] == face;
            if (terminal || length(p.position - previous) >= .065f * r) {
                auto x = inset_core(a, p);
                if (!inside_segment(a, core.back(), x) && section.size() > 2) {
                    const auto near = inset_core(a, section[section.size() - 2]);
                    if (length(near - core.back()) > .18f * mm && cavity_clear(a, core.back(), near) &&
                        cavity_clear(a, near, x)) {
                        core.push_back(near);
                        if (length(x - near) > .12f * mm)
                            core.push_back(x);
                    } else if (!append(append, 0, section.size() - 1)) {
                        break;
                    }
                } else if (!append(append, 0, section.size() - 1)) {
                    break;
                }
                section.assign(1, p);
                previous = p.position;
            }
        }
    }
    auto pin = pin_to_scalp(a.scalp, core.back());
    if (!pin)
        return {};
    auto root = scalp_pin_position(a.scalp, *pin);
    // Disconnected P2 hair strips/waves may sit up to 0.48*r outside the scalp cap.
    if (length(root - core.back()) > (connected ? .58f : .48f) * r)
        return {};
    if (!cavity_clear(a, root, core.back())) {
        bool bridged = false;
        if (const auto wp = core_bypass(a, root, core.back(), front.outward)) {
            if (length(*wp - core.back()) > .18f * mm)
                core.push_back(*wp);
            bridged = true;
        }
        if (!bridged) {
            const float sy = std::copysign(1.f, core.back().y - a.cranial.head_center.y);
            for (Vec3f lift : {Vec3f{0, 0, .18f * r}, Vec3f{-.10f * r, 0, .24f * r},
                               Vec3f{-.14f * r, .16f * r * sy, .16f * r}, Vec3f{0, .20f * r * sy, .14f * r}}) {
                const auto alt_pin = pin_to_scalp(a.scalp, core.back() + lift);
                if (!alt_pin)
                    continue;
                const auto alt_root = scalp_pin_position(a.scalp, *alt_pin);
                if (length(alt_root - core.back()) > .68f * r)
                    continue;
                if (cavity_clear(a, alt_root, core.back())) {
                    pin = alt_pin;
                    root = alt_root;
                    bridged = true;
                    break;
                }
                const auto mid_arch = mix(alt_root, core.back(), .5f) + lift * .45f;
                if (cavity_clear(a, alt_root, mid_arch) && cavity_clear(a, mid_arch, core.back())) {
                    pin = alt_pin;
                    root = alt_root;
                    if (length(mid_arch - core.back()) > .18f * mm)
                        core.push_back(mid_arch);
                    bridged = true;
                    break;
                }
            }
        }
        if (!bridged)
            return {};
    }
    while (!core.empty() && length(core.back() - root) <= .18f * mm)
        core.pop_back();
    core.push_back(root);
    std::reverse(core.begin(), core.end());

    // Limit the shortcut to a short slab around the measured route, even when
    // a long segment in the air could miss every triangle of an open scan.
    std::vector<Vec3f> reduced{root};
    for (std::size_t i = 0; i + 1 < core.size();) {
        auto next = i + 1;
        for (std::size_t j = i + 2; j < core.size() && j <= i + 4; ++j) {
            if (length(core[j] - core[i]) > .19f * r || !inside_segment(a, core[i], core[j]))
                break;
            next = j;
        }
        reduced.push_back(core[next]);
        i = next;
    }
    // Round corners in the channel. Interior checks keep a shortcut from
    // rounding out through the bend of a coil or the outside of a plait.
    for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t j = 1; j + 1 < reduced.size(); ++j) {
            const auto p = reduced[j];
            const auto q = mix(p, mix(reduced[j - 1], reduced[j + 1], .5f), .45f);
            if (length(q - p) < .045f * r && inside_segment(a, reduced[j - 1], q) &&
                inside_segment(a, q, reduced[j + 1]))
                reduced[j] = q;
        }
    }
    fair_core(a, reduced);
    return {*pin, std::move(reduced)};
}

// Each jet is differentiated with respect to the same physical station, so
// adjacent pieces share position, tangent and curvature. Sampling is deliberately
// independent of the number and spacing of the authored exterior controls.
struct FollicleJet {
    Vec3f position, tangent, curvature;
};

Vec3f follicle_section(const FollicleJet &a, const FollicleJet &b, float length, float t) {
    const float u = 1.f - t;
    const float t2 = t * t, t3 = t2 * t, u2 = u * u, u3 = u2 * u;
    const auto da = a.tangent * length, db = b.tangent * length;
    const auto dda = a.curvature * (length * length), ddb = b.curvature * (length * length);
    return mix(a.position, b.position, t3 * (10.f + t * (-15.f + 6.f * t))) +
           da * (t * u3 * (1.f + 3.f * t)) - db * (u * t3 * (1.f + 3.f * u)) +
           dda * (.5f * t2 * u3) + ddb * (.5f * t3 * u2);
}

Vec3f scalp_normal(const SourceAnalysis &a, ScalpPin pin) {
    const auto t = a.scalp.mesh.triangles[pin.triangle];
    const auto &n = a.scalp.vertex_normals;
    return unit(n[t[0]] * pin.barycentric.x + n[t[1]] * pin.barycentric.y + n[t[2]] * pin.barycentric.z);
}

Vec3f scalp_flow(const SourceAnalysis &a, Vec3f p, Vec3f n) {
    const auto &part = a.parting;
    Vec3f direction;
    if (part.mode == MTG_PART_WHORL) {
        const Vec3f radial{p.x - part.whorl_center.x, p.y - part.whorl_center.y, 0.f};
        direction = radial + cross(Vec3f{0.f, 0.f, 1.f}, radial) * .55f;
    } else {
        const float side = std::copysign(1.f, p.y - part.offset_y - part.slope * p.x);
        direction = {-.23f - side * part.slope, side, 0.f};
    }
    return unit(direction - n * dot(direction, n));
}

// Extend a stream spine over the scalp. The last scalp section meets the
// supported exterior spine with the same position, tangent, and curvature.
std::optional<ScalpPin> grow_master_from_scalp(const SourceAnalysis &a, const ScalpRoute &route,
                                      std::span<const DraftPoint> surface, const DraftCurve &curve,
                                      std::vector<DraftPoint> &out) {
    if (route.core.size() < 2)
        return {};
    const float mm = a.frame.canonical_mm(1), r = a.cranial.skull_radius;
    const auto takeoff = route.core[0];
    const auto normal = scalp_normal(a, route.pin);
    const auto advance = route.core[1] - takeoff;
    const auto projected = advance - normal * dot(advance, normal);
    const auto flow = unit(projected + scalp_flow(a, takeoff, normal) * (4.f * mm));
    const auto cross_flow = unit(cross(normal, flow));
    const auto &front = surface.front();
    const auto edge = surface[1].sample.position - front.sample.position;
    const auto tangent = unit(edge);
    Vec3f curvature{};
    if (surface.size() > 2) {
        const auto next = surface[2].sample.position - surface[1].sample.position;
        const auto turn = unit(next) - tangent;
        curvature = (turn - tangent * dot(turn, tangent)) * (2.f / (length(edge) + length(next)));
    }
    const FollicleJet end{front.sample.position, tangent, curvature};
    const float entry_distance = length(advance);
    const bool tied = curve.braid_bundle >= 0 || curve.updo_region >= 0 || curve.attachment_component >= 0;
    const float gather = std::clamp(.55f * entry_distance, (tied ? .14f : .065f) * r,
                                    (tied ? .35f : .26f) * r);
    const float width = std::clamp(.48f * gather, 1.2f * mm, .10f * r);
    const float stagger = .75f + .55f * curve.density_key;
    const auto radius = front.radius;
    std::vector<Vec3f> knots, samples;
    std::vector<FollicleJet> jets;
    knots.reserve(route.core.size() + 4);
    jets.reserve(route.core.size() + 4);
    samples.reserve(route.core.size() * 3 + 12);
    // The scalp boundary and cavity restrict which side of the takeoff a root
    // can occupy. Search the local patch for a valid flow line.
    for (float reach : {1.f, .55f, -.55f}) {
        const auto guess = takeoff - flow * (reach * gather * stagger) +
                           cross_flow * ((2.f * curve.flyaway_key - 1.f) * width);
        const auto root_pin = pin_to_scalp(a.scalp, guess);
        if (!root_pin)
            continue;
        const auto root = scalp_pin_position(a.scalp, *root_pin);
        if (length(takeoff - root) < .8f * mm)
            continue;
        const auto rn = scalp_normal(a, *root_pin);
        const auto scalp_center = a.cranial.head_center;
        const auto start_direction = unit(root - scalp_center);
        const auto end_direction = unit(takeoff - scalp_center);
        const auto along = unit(takeoff - root);
        // A tributary follows the curved scalp from its own root. Its
        // tangential parting bias tapers before the shared takeoff at the tie.
        const auto part = scalp_flow(a, root, rn);
        const auto comb_side = part - along * dot(part, along);
        const auto loft = std::min(.018f * r, .3f * entry_distance);
        std::array<Vec3f, 2> comb;
        bool combed = true;
        for (std::size_t k = 0; k < comb.size(); ++k) {
            const float t = float(k + 1) / float(comb.size() + 1);
            const auto dir = unit(mix(start_direction, end_direction, t));
            const float elevation = std::lerp(length(root - scalp_center), length(takeoff - scalp_center), t);
            const auto probe = scalp_center + dir * elevation + comb_side * (.12f * gather * std::sin(std::numbers::pi_v<float> * t));
            const auto pin = pin_to_scalp(a.scalp, probe);
            if (!pin) {
                combed = false;
                break;
            }
            comb[k] = scalp_pin_position(a.scalp, *pin) + scalp_normal(a, *pin) * (loft * smooth(t));
        }
        if (!combed)
            continue;
        const auto departure = takeoff + normal * loft;
        const auto emergence = unit(unit(comb.front() - root) + rn * .24f);
        // Keep the supported inland route through folds and knots. The last
        // section can start at any of the terminal knots in the same channel.
        for (std::size_t keep = route.core.size(); keep >= 1; --keep) {
            knots.assign({root, comb[0], comb[1], departure});
            for (std::size_t k = 1; k < keep; ++k) {
                if (length(route.core[k] - knots.back()) > .75f * mm)
                    knots.push_back(route.core[k]);
            }
            while (knots.size() > 4 && length(end.position - knots.back()) < 1.25f * mm)
                knots.pop_back();
            const float transition_length = length(end.position - knots.back());
            if (transition_length < .15f * mm || transition_length > .62f * r)
                continue;
            knots.push_back(end.position);
            jets.clear();
            jets.push_back({root, emergence, {}});
            for (std::size_t k = 1; k + 1 < knots.size(); ++k) {
                const auto in = unit(knots[k] - knots[k - 1]);
                const auto out = unit(knots[k + 1] - knots[k]);
                jets.push_back({knots[k], (in + out) * .5f, {}});
            }
            jets.push_back(end);
            samples.assign(1, root);
            bool clear = true;
            for (std::size_t k = 1; k < jets.size() && clear; ++k) {
                const auto &left = jets[k - 1], &right = jets[k];
                const float chord = length(right.position - left.position);
                // Invert a sampled arc-length map, then check the actual
                // emitted chords against the cavity and for backwards turns.
                constexpr int table_count = 16;
                std::array<float, table_count + 1> arc{};
                auto previous = left.position;
                for (int j = 1; j <= table_count; ++j) {
                    const auto p = follicle_section(left, right, chord, float(j) / table_count);
                    arc[j] = arc[j - 1] + length(p - previous);
                    previous = p;
                }
                const int steps = std::max(2, int(std::ceil(arc.back() / std::max(3.0f * mm, .042f * r))));
                int hi = 1;
                for (int j = 1; j <= steps && clear; ++j) {
                    const float distance = arc.back() * (float(j) / steps);
                    while (hi < table_count && arc[hi] < distance)
                        ++hi;
                    const float t = (float(hi - 1) + (distance - arc[hi - 1]) /
                                     std::max(1e-12f, arc[hi] - arc[hi - 1])) / table_count;
                    const auto p = j == steps ? right.position : follicle_section(left, right, chord, t);
                    clear = length(p - samples.back()) > .035f * mm && cavity_clear(a, samples.back(), p) &&
                            (samples.size() < 2 || turn_cos(samples[samples.size() - 2], samples.back(), p) > -.80f);
                    if (clear)
                        samples.push_back(p);
                }
            }
            if (!clear || turn_cos(samples[samples.size() - 2], end.position, surface[1].sample.position) < -.80f)
                continue;
            for (std::size_t k = 0; k + 1 < samples.size(); ++k)
                out.push_back({{samples[k], front.sample.outward, {}}, radius, front.volume_depth});
            return root_pin;
        }
    }
    return {};
}

// Repair the span in place by adding projected stations. This avoids moving
// a whole bank of lateral/weave points to the nearest sheet of a spiral.
bool append_surface(const SourceAnalysis &a, const DraftPoint &left, const DraftPoint &right,
                    unsigned remaining, std::vector<DraftPoint> &out) {
    if (length(right.sample.position - left.sample.position) < 1e-8f)
        return true;
    const float mm = a.frame.canonical_mm(1);
    if (supported_chord(a, left.sample, right.sample, .92f * mm)) {
        out.push_back(right);
        return true;
    }
    if (!remaining || right.sample.support.face < 0)
        return false;
    auto mid = blend(left.sample, right.sample, .5f);
    const SurfaceFilter filter{mid.outward, .45f, a.faces[right.sample.support.face].component};
    auto projection = nearest_exterior(a, mid.position, 5 * mm, filter);
    if (!projection) {
        // Clamped rim bridge: preserve both exterior endpoints. A point
        // behind the measured rim may reach both without crossing the lining.
        if (crosses_cavity(a, left.sample.position, right.sample.position))
            return false;
        const auto back = mid.position - mid.outward * (.85f * mm);
        if (!cavity_clear(a, left.sample.position, back) || !cavity_clear(a, back, right.sample.position))
            return false;
        mid.position = back;
        out.push_back({mid, std::min(left.radius, right.radius),
                       std::lerp(left.volume_depth, right.volume_depth, .5f)});
        out.push_back(right);
        return true;
    }
    mid = {projection->position, projection->normal, projection->ref};
    DraftPoint p{mid, std::lerp(left.radius, right.radius, .5f),
                 std::lerp(left.volume_depth, right.volume_depth, .5f)};
    if (length(p.sample.position - left.sample.position) < .06f * mm ||
        length(p.sample.position - right.sample.position) < .06f * mm)
        return false;
    return append_surface(a, left, p, remaining - 1, out) && append_surface(a, p, right, remaining - 1, out);
}
// An extreme reversal from a cut/offset control is usually a short excursion
// through a fold. Try a local chord correction on the same aperture sheet.
// Preserve the exterior endpoints and the station count.
bool repair_surface_turns(const SourceAnalysis &a, std::vector<DraftPoint> &points) {
    const auto mm = a.frame.canonical_mm(1);
    auto supported = [&](const PathSample &left, const PathSample &right) {
        return supported_chord(a, left, right, .92f * mm) &&
               !crosses_cavity(a, left.position, right.position);
    };
    for (int pass = 0; pass < 3; ++pass) {
        for (std::size_t j = 1; j + 1 < points.size();) {
            const auto left = points[j - 1].sample;
            const auto right = points[j + 1].sample;
            auto &current = points[j].sample;
            const auto angle = turn_cos(left.position, current.position, right.position);
            if (angle >= .20f) {
                ++j;
                continue;
            }
            const auto mm_step = std::min(length(current.position - left.position),
                                          length(right.position - current.position));
            const auto midpoint = mix(left.position, right.position, .5f);
            if (angle < -.42f && mm_step < 2.8f * mm &&
                length(right.position - left.position) > .13f * mm && supported(left, right)) {
                points.erase(points.begin() + j);
                continue;
            }
            auto candidate = current;
            candidate.position = mix(current.position, midpoint, .64f);
            if (length(candidate.position - current.position) <= 2.7f * mm &&
                supported(left, candidate) && supported(candidate, right) &&
                turn_cos(left.position, candidate.position, right.position) > angle)
                current = candidate;
            ++j;
        }
    }
    for (std::size_t j = 1; j + 1 < points.size(); ++j)
        if (turn_cos(points[j - 1].sample.position, points[j].sample.position, points[j + 1].sample.position) < -.90f)
            return false;
    return true;
}


} // namespace

namespace {
// An interface holds a station on a second rail. Continuations overlap the
// first rail tangentially; the distance from crown must advance at both ends.
// Arc length is evaluated after merging, so the visible end of a rail is never
// a consequence of a fixed integration distance or a UV/curvature cut.
struct RailJoin {
    std::size_t rail{};
    std::size_t station{};
    float score{INFINITY};
};

float rail_progress(const SourceAnalysis &a, const GeodesicField &g, const PathSample &p) {
    const auto q = p.position - a.cranial.head_center;
    const auto r = a.cranial.skull_radius;
    const float axial = std::max(0.f, .60f * r - q.z);
    if (p.support.face < 0 || !std::isfinite(g.distance[p.support.face]))
        return axial;
    return .62f * axial + .38f * g.distance[p.support.face];
}

Vec3f rail_direction(const Lane &rail, std::size_t i) {
    const auto first = i > 1 ? i - 2 : 0;
    const auto last = std::min(i + 2, rail.points.size() - 1);
    return unit(rail.points[last].position - rail.points[first].position);
}

void extend_rails(const SourceAnalysis &a, const FlowAndFeatures &f, const GeodesicField &g,
                  const SolveOptions &o, std::vector<Lane> &lanes) {
    struct Station { std::uint32_t lane, point; };
    using Bank = std::vector<Station>;
    const auto r = a.cranial.skull_radius;
    const auto mm = a.frame.canonical_mm(1);
    const float reach = .155f * r;
    const float inverse = 1.f / reach;
    std::unordered_map<Cell, Bank, CellHash> cells;
    std::vector<std::array<float, 2>> extent(lanes.size());
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        auto &l = lanes[i];
        if (l.points.empty())
            continue;
        auto front = rail_progress(a, g, l.points.front());
        auto back = rail_progress(a, g, l.points.back());
        if (front - back > .28f * r) {
            std::reverse(l.points.begin(), l.points.end());
            std::reverse(l.depth.begin(), l.depth.end());
            std::swap(front, back);
        }
        extent[i] = {front, back};
        for (std::size_t j = 0; j < l.points.size(); j += 3)
            cells[cell_at(l.points[j].position, inverse)].push_back({std::uint32_t(i), std::uint32_t(j)});
    }
    std::vector<std::array<RailJoin, 2>> joins(lanes.size());
    parallel_ranges(lanes.size(), o.thread_count, 16, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            const auto &rail = lanes[i];
            if (rail.points.empty())
                continue;
            const auto lkind = kind(f, rail.feature);
            for (int side = 0; side < 2; ++side) {
                if (side && (lkind == FeatureKind::bang || lkind == FeatureKind::ahoge ||
                             lkind == FeatureKind::cheek_petal))
                    continue; // These features have a measured, open rim.
                const auto end = side ? rail.points.size() - 1 : 0;
                const auto &p = rail.points[end];
                const auto direction = rail_direction(rail, end) * (side ? 1.f : -1.f);
                const auto query = cell_at(p.position, inverse);
                auto &best = joins[i][side];
                for (int z = -1; z <= 1; ++z)
                    for (int y = -1; y <= 1; ++y)
                        for (int x = -1; x <= 1; ++x) {
                            auto it = std::as_const(cells).find({query.x + x, query.y + y, query.z + z});
                            if (it == cells.end())
                                continue;
                            for (const auto &[index, j] : it->second) {
                                if (i == index)
                                    continue;
                                const auto &other = lanes[index];
                                const auto okind = kind(f, other.feature);
                                if (rail.posterior != other.posterior ||
                                    (side && okind != lkind && accent(okind)))
                                    continue;
                                const auto new_arc = (extent[index][side] - extent[i][side]) * (side ? 1.f : -1.f);
                                if (new_arc < .11f * r || (side && j + 3 >= other.points.size()) || (!side && j < 3))
                                    continue;
                                const auto &q = other.points[j];
                                const auto delta = q.position - p.position;
                                const float distance = length(delta);
                                if (distance > reach || distance < .09f * mm ||
                                    dot(delta, direction) < -.21f * distance ||
                                    dot(p.outward, q.outward) < .30f)
                                    continue;
                                if (std::abs(rail_progress(a, g, q) - extent[i][side]) > .30f * r)
                                    continue; // Parallel turns can be close in space but far along the lock.
                                const auto outgoing = rail_direction(other, j) * (side ? 1.f : -1.f);
                                const float flow = dot(direction, outgoing);
                                if (flow < .57f || dot(outgoing, delta) < -.28f * distance)
                                    continue;
                                const bool discontinuity = p.support.face < 0 || q.support.face < 0 ||
                                    a.faces[p.support.face].component != a.faces[q.support.face].component;
                                const float score = distance / r + .17f * (1 - flow) +
                                    (discontinuity ? .045f : 0.f) - .095f * std::min(1.4f, new_arc / r);
                                if (score >= best.score)
                                    continue;
                                if (!supported_chord(a, p, q, mm) ||
                                    (!inside_segment(a, inset_core(a, p), inset_core(a, q)) &&
                                     (distance > .052f * r || crosses_cavity(a, p.position, q.position))))
                                    continue;
                                best = {index, j, score};
                            }
                        }
            }
        }
    });
    std::vector<Lane> whole(lanes.size());
    parallel_ranges(lanes.size(), o.thread_count, 16, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            if (lanes[i].points.empty())
                continue;
            std::vector<PathSample> before, after;
            for (int side = 0; side < 2; ++side) {
                auto &out = side ? after : before;
                auto row = i;
                for (int hop = 0; hop < 8; ++hop) {
                    const auto link = joins[row][side];
                    if (!std::isfinite(link.score) || link.rail == i)
                        break;
                    const auto &p = lanes[link.rail].points;
                    if (side)
                        out.insert(out.end(), p.begin() + link.station, p.end());
                    else
                        out.insert(out.end(), p.rbegin() + (p.size() - 1 - link.station), p.rend());
                    row = link.rail;
                }
            }
            if (before.empty() && after.empty())
                continue;
            const auto &own = lanes[i];
            std::vector<PathSample> path;
            path.reserve(before.size() + own.points.size() + after.size());
            path.insert(path.end(), before.rbegin(), before.rend());
            path.insert(path.end(), own.points.begin(), own.points.end());
            path.insert(path.end(), after.begin(), after.end());
            // Fair short junctions before uniform sampling. Restrict the edit to
            // the local shell, especially at the inside of a ringlet.
            auto original = path;
            for (std::size_t j = 1; j + 1 < path.size(); ++j) {
                const auto &p = original[j];
                const auto q = mix(original[j - 1].position, original[j + 1].position, .5f);
                const auto edited = mix(p.position, q, .32f);
                if (length(edited - p.position) > 1.1f * mm)
                    continue;
                if (supported_chord(a, original[j - 1], {edited, p.outward, p.support}, mm) &&
                    supported_chord(a, {edited, p.outward, p.support}, original[j + 1], mm))
                    path[j].position = edited;
            }
            whole[i] = prepare_lane(a, path, own.feature, own.component, own.posterior, o);
        }
    });
    for (std::size_t i = 0; i < lanes.size(); ++i)
        if (!whole[i].points.empty())
            lanes[i] = std::move(whole[i]);
}
} // namespace

GroomDraft synthesize_clumps(const SourceAnalysis &a, const FlowAndFeatures &f, const GeodesicField &g,
                             const TraceSet &traces, const SolveOptions &o, MtgSolveStats &stats) {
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
    extend_rails(a, f, g, o, lanes);
    GroomDraft draft;
    draft.scalp_routes.resize(lanes.size());
    parallel_ranges(lanes.size(), o.thread_count, 16, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i)
            if (!lanes[i].points.empty())
                draft.scalp_routes[i] = scalp_route(a, g, lanes[i].points.front());
    });
    const auto join_reach = .26f * a.cranial.skull_radius;
    const auto join_inverse = 1.f / join_reach;
    std::unordered_multimap<Cell, std::size_t, CellHash> rooted;
    for (std::size_t i = 0; i < lanes.size(); ++i)
        if (!draft.scalp_routes[i].core.empty())
            rooted.emplace(cell_at(lanes[i].points.front().position, join_inverse), i);
    parallel_ranges(lanes.size(), o.thread_count, 24, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            const auto &lane = lanes[i];
            auto &route = draft.scalp_routes[i];
            if (lane.points.empty() || !route.core.empty())
                continue;
            const auto &front = lane.points.front();
            const auto here = inset_core(a, front);
            const auto cell = cell_at(front.position, join_inverse);
            float best = join_reach;
            std::size_t donor = lanes.size();
            for (int z = -1; z <= 1; ++z)
                for (int y = -1; y <= 1; ++y)
                    for (int x = -1; x <= 1; ++x) {
                        const auto [begin, end] = std::as_const(rooted).equal_range({cell.x + x, cell.y + y, cell.z + z});
                        for (auto it = begin; it != end; ++it) {
                            const auto k = it->second;
                            const auto &other = lanes[k];
                            const float min_dot = lane.component == other.component ? .45f : .28f;
                            if (dot(front.outward, other.points.front().outward) < min_dot)
                                continue;
                            if (aperture_zone(a, mix(front.position, other.points.front().position, .5f)) &&
                                (front.position.y - a.cranial.head_center.y) *
                                        (other.points.front().position.y - a.cranial.head_center.y) < 0.f &&
                                std::abs(front.position.y - other.points.front().position.y) > .14f * a.cranial.skull_radius)
                                continue;
                            const auto there = draft.scalp_routes[k].core.back();
                            const float distance = length(here - there);
                            const bool ok_seg = lane.component == other.component
                                                    ? (inside_segment(a, there, here) ||
                                                       (distance <= a.frame.canonical_mm(14) && cavity_clear(a, there, here)))
                                                    : (distance <= .22f * a.cranial.skull_radius && cavity_clear(a, there, here));
                            if (std::pair{distance, k} < std::pair{best, donor} && ok_seg) {
                                donor = k;
                                best = distance;
                            }
                        }
                    }
            if (donor < lanes.size()) {
                route = draft.scalp_routes[donor];
                if (best > a.frame.canonical_mm(.12f))
                    route.core.push_back(here);
                fair_core(a, route.core);
            }
        }
    });
    std::vector<std::size_t> representative, eligible;
    std::unordered_multimap<Cell, LockId, CellHash> nearby;
    const float reach = std::min(a.frame.canonical_mm(8), .115f * a.cranial.skull_radius);
    const float inverse = 1.f / reach;
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        auto &lane = lanes[i];
        if (draft.scalp_routes[i].core.empty())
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
    draft.guide_curve_count = std::uint32_t(representative.size());
    if (!draft.guide_curve_count)
        throw SolveError(MTG_NO_GROOM, "No supported lanes on the hair exterior");
    const auto reserve = std::min({budget / 100u, 1400u, budget - draft.guide_curve_count});
    const auto render_count = budget - reserve;
    const auto count = std::uint64_t(render_count) + draft.guide_curve_count;
    draft.curves.resize(std::size_t(count));

    std::vector<double> cumulative;
    double total = 0;
    for (auto index : eligible) {
        const auto &lane = lanes[index];
        // Local lanes retain their area allocation even when several share a lock.
        const float arc = Arc(lane.points).s.back() / a.cranial.skull_radius;
        const auto ltype = kind(f, lane.feature);
        const double updo_boost =
            (f.has_updo_bun && (ltype == FeatureKind::sheet || ltype == FeatureKind::posterior)) ? 1.45 : 1.0;
        total += (lane.posterior ? 3.4 : std::clamp(.80f + .42f * arc, .92f, 1.46f)) * updo_boost;
        cumulative.push_back(total);
    }
    std::vector<std::size_t> lane_by_curve;
    lane_by_curve.reserve(draft.curves.size());
    std::size_t point_count = 0;
    for (std::size_t row = 0; row < draft.curves.size(); ++row) {
        const bool guide = row < draft.guide_curve_count;
        const auto k = guide ? row : row - draft.guide_curve_count;
        const double q = (double(k) + .5) / render_count;
        const auto lane_row = guide ? representative[k] : eligible[std::size_t(
            std::lower_bound(cumulative.begin(), cumulative.end(), q * total) - cumulative.begin())];
        const auto length = lanes[lane_row].points.size();
        if (point_count + length > INT32_MAX)
            throw SolveError(MTG_LIMIT_EXCEEDED, "Requested groom exceeds Blender's point domain");
        lane_by_curve.push_back(lane_row);
        draft.curves[row].points = {std::uint32_t(point_count), std::uint32_t(length)};
        point_count += length;
    }
    draft.points.resize(point_count);
    const float mm = a.frame.canonical_mm(1);
    std::vector<std::vector<StreamSection>> sections(lanes.size());
    parallel_ranges(lanes.size(), o.thread_count, 16, [&](std::size_t first, std::size_t last) {
        for (std::size_t i = first; i < last; ++i)
            sections[i] = stream_sections(lanes[i]);
    });
    parallel_ranges(draft.curves.size(), o.thread_count, 48, [&](auto first, auto last) {
        for (auto row = first; row < last; ++row) {
            const bool guide = row < draft.guide_curve_count;
            const auto lane_row = lane_by_curve[row];
            const auto &lane = lanes[lane_row];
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
            } else if (type == FeatureKind::updo_coil) {
                c.updo_region = MTG_UPDO_COIL;
            } else if (f.has_updo_bun && (type == FeatureKind::sheet || type == FeatureKind::posterior)) {
                const auto q = lane.points[lane.points.size() / 2].position - a.cranial.head_center;
                const auto r = a.cranial.skull_radius;
                // The swept lateral cap is tied back into the bun rather
                // than hanging past the mount like a temple strand.
                if (q.x < .24f * r && q.z > -1.09f * r && length(q) < 1.76f * r)
                    c.updo_region = MTG_UPDO_CAP;
            }
            const auto seed = hash32(o.seed ^ std::uint32_t(row));
            auto rand = [&](unsigned j) { return random01(seed + j); };
            const float roll = rand(0);
            c.layer = lane.posterior ? MTG_LAYER_UNDERCOAT : roll < .16f ? 0 : roll < .50f ? 1 : roll < .88f ? 2 : 3;
            c.density_key = rand(1);
            c.flyaway_key = rand(2);
            c.feather_tip = rand(3) < .22f;
            c.scalp_route = std::uint32_t(lane_row);
            const float depth = lane.posterior ? .24f : std::min(.98f, .25f + .20f * c.layer + .14f * rand(4));
            const float width = (rand(5) * 2 - 1) * mm *
                                (type == FeatureKind::thin_wisp
                                     ? .41f
                                     : (f.has_updo_bun && (type == FeatureKind::sheet || type == FeatureKind::posterior)
                                            ? 1.42f
                                            : 1.13f));
            const float phase = rand(6) * 6.2831853f;
            const float start = guide ? 0.f : .077f * rand(7);
            const bool shaped_tip = type == FeatureKind::bang || type == FeatureKind::cheek_petal || accent(type);
            const float end = guide || rand(10) < (shaped_tip ? .65f : .22f) ? 1.f : 1.f - .065f * rand(8);
            const float thickness = (.86f + .27f * rand(9)) * mm;
            for (std::uint32_t j = 0; j < c.points.count; ++j) {
                const float u = float(j) / float(c.points.count - 1);
                const float v = std::lerp(start, end, u);
                const float s = v * float(lane.points.size() - 1);
                const std::size_t k0 = std::min(std::size_t(s), lane.points.size() - 2);
                const auto t = s - float(k0);
                auto p = blend(lane.points[k0], lane.points[k0 + 1], t);
                if (!guide) {
                    const auto &left = sections[lane_row][k0], &right = sections[lane_row][k0 + 1];
                    const auto tangent = unit(mix(left.frame.tangent, right.frame.tangent, t));
                    const auto normal = transport_section(left.frame.normal, left.frame.tangent, tangent);
                    const StreamFrame frame{normal, unit(cross(tangent, normal)), tangent};
                    const bool aperture = aperture_zone(a, p.position);
                    const float envelope = .25f + .75f * smooth(u / .16f) * (1 - smooth((u - .80f) / .20f));
                    const float slab = std::lerp(lane.depth[k0], lane.depth[k0 + 1], t);
                    const float layer = std::min(slab * (1 - depth) * o.volume_loft,
                                                 std::max(0.f, solid_gap(a, p.position) - o.head_clearance_mm * mm));
                    const float weave = width * (.90f + .10f * std::sin(phase + 4 * v)) * envelope;
                    const auto lateral = unit(mix(left.lateral, right.lateral, t));
                    const auto inward = unit(mix(left.outward, right.outward, t)) * -1.f;
                    const auto local = lateral * (weave * (aperture ? .36f : 1.f)) +
                                       inward * (aperture ? std::min(layer, mm * .6f) : layer);
                    p.position = p.position + frame.offset(local);
                }
                auto &out = draft.points[c.points.first + j];
                out.sample = p;
                out.volume_depth = depth;
                const float taper = std::pow(std::max(0.f, 1 - u * u), 1.12f);
                const bool tucked_updo =
                    f.has_updo_bun &&
                    (type == FeatureKind::sheet || type == FeatureKind::posterior || type == FeatureKind::updo_coil);
                const float tip_r = tucked_updo ? std::max(o.tip_radius_mm, .58f * o.root_radius_mm) : o.tip_radius_mm;
                out.radius = thickness * std::lerp(tip_r, o.root_radius_mm, taper);
            }
        }
    });
    stats.macro_lock_count = stats.guide_curve_count = draft.guide_curve_count;
    stats.render_curve_count = render_count;
    return draft;
}

namespace {
// Hair Dynamics takes at least one proxy for every lock, so local clump
// exemplars cannot each own a physical lock. Cluster whole trajectories while
// keeping the representative rows for export, editing and guide selection.
void group_motion_locks(const SourceAnalysis &a, GroomDraft &draft) {
    struct Signature {
        std::array<Vec3f, 4> points;
        int tier, region, side;
    };
    const auto count = draft.guide_curve_count;
    std::vector<Signature> signatures;
    signatures.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto &curve = draft.curves[i];
        const auto path = std::span(draft.points).subspan(curve.points.first, curve.points.count);
        std::vector<float> stations(path.size());
        for (std::size_t j = 1; j < path.size(); ++j)
            stations[j] = stations[j - 1] + length(path[j].sample.position - path[j - 1].sample.position);
        Signature sign{};
        for (std::size_t j = 0; j < sign.points.size(); ++j) {
            const auto station = stations.back() * (float(j) + .26f) / (float(sign.points.size()) - .74f);
            const auto index = std::min<std::size_t>(stations.size() - 1,
                        std::lower_bound(stations.begin() + 1, stations.end(), station) - stations.begin());
            const auto u = (station - stations[index - 1]) / (stations[index] - stations[index - 1]);
            sign.points[j] = mix(path[index - 1].sample.position, path[index].sample.position, u);
        }
        sign.tier = curve.foreground_tier;
        sign.region = curve.updo_region;
        const auto tip = sign.points.back() - a.cranial.head_center;
        sign.side = std::abs(tip.y) < .32f * a.cranial.skull_radius ? 0 : tip.y > 0 ? 1 : -1;
        signatures.push_back(sign);
    }
    std::vector<LockId> lock_for_guide(count);
    float reach = .21f * a.cranial.skull_radius;
    for (;;) {
        std::vector<std::size_t> exemplars;
        std::unordered_multimap<Cell, LockId, CellHash> grid;
        const auto inverse = 1.f / reach;
        for (std::size_t i = 0; i < count; ++i) {
            const auto &sign = signatures[i];
            const auto cell = cell_at(sign.points[2], inverse);
            auto best = LockId(-1);
            float score = reach * reach * 4;
            for (int z = -1; z <= 1; ++z)
                for (int y = -1; y <= 1; ++y)
                    for (int x = -1; x <= 1; ++x) {
                        const auto [begin, end] = grid.equal_range({cell.x + x, cell.y + y, cell.z + z});
                        for (auto it = begin; it != end; ++it) {
                            const auto &candidate = signatures[exemplars[it->second]];
                            if (candidate.tier != sign.tier || candidate.region != sign.region || candidate.side != sign.side)
                                continue;
                            float distance = 0;
                            for (std::size_t j = 0; j < sign.points.size(); ++j) {
                                const auto delta = sign.points[j] - candidate.points[j];
                                distance += dot(delta, delta);
                            }
                            if (distance < score) {
                                score = distance;
                                best = it->second;
                            }
                        }
                    }
            if (best < 0) {
                best = LockId(exemplars.size());
                exemplars.push_back(i);
                grid.emplace(cell, best);
            }
            lock_for_guide[i] = best;
        }
        if (exemplars.size() <= 768)
            break;
        reach *= 1.24f;
    }
    for (auto &curve : draft.curves)
        curve.lock_id = lock_for_guide[curve.guide_curve_index];
}
} // namespace

namespace {

struct MasterStream {
    DraftCurve curve;
    std::vector<DraftPoint> points;
    std::vector<float> arc;
    std::vector<FollicleJet> jets;
    std::vector<StreamFrame> frames;

    std::pair<Vec3f, StreamFrame> evaluate(float distance) const {
        auto hi = std::lower_bound(arc.begin() + 1, arc.end(), distance);
        const auto j = std::min<std::size_t>(hi - arc.begin(), arc.size() - 1);
        const auto h = arc[j] - arc[j - 1];
        const auto t = std::clamp((distance - arc[j - 1]) / h, 0.f, 1.f);
        const auto p = follicle_section(jets[j - 1], jets[j], h, t);
        // Interpolate the rotation-minimizing frames with a C2 basis. The
        // frame at every control is the parallel transport of its predecessor.
        const auto w = t * t * t * (10.f + t * (-15.f + 6.f * t));
        const auto &left = frames[j - 1], &right = frames[j];
        const auto tangent = unit(mix(left.tangent, right.tangent, w));
        const auto normal = mix(left.normal, right.normal, w);
        const auto binormal = unit(cross(tangent, normal));
        return {p, {unit(cross(binormal, tangent)), binormal, tangent}};
    }
};

bool repair_stream(const SourceAnalysis &a, std::span<const DraftPoint> input,
                   std::vector<DraftPoint> &output) {
    output.assign(1, input.front());
    for (std::size_t j = 1; j < input.size(); ++j)
        if (!append_surface(a, input[j - 1], input[j], 3, output))
            return false;
    return output.size() > 1 && repair_surface_turns(a, output);
}

void initialize_master(const SourceAnalysis &a, MasterStream &stream) {
    auto &points = stream.points;
    stream.arc.resize(points.size());
    stream.jets.reserve(points.size());
    stream.frames.reserve(points.size());
    for (std::size_t j = 1; j < points.size(); ++j)
        stream.arc[j] = stream.arc[j - 1] + length(points[j].sample.position - points[j - 1].sample.position);
    for (std::size_t j = 0; j < points.size(); ++j) {
        const auto p = points[j].sample.position;
        const auto before = j > 0 ? j - 1 : j;
        const auto after = std::min(j + 1, points.size() - 1);
        const auto left = unit(p - points[before].sample.position);
        const auto right = unit(points[after].sample.position - p);
        const auto tangent = unit(left + right);
        const auto normal = j == 0 ? scalp_normal(a, stream.curve.pin) :
            transport_section(stream.frames.back().normal, stream.frames.back().tangent, tangent);
        const auto binormal = unit(cross(tangent, normal));
        stream.frames.push_back({unit(cross(binormal, tangent)), binormal, tangent});
        const auto change = right - left;
        const auto curvature = before == j || after == j ? Vec3f{} :
            (change - tangent * dot(tangent, change)) * (2.f / (stream.arc[after] - stream.arc[before]));
        stream.jets.push_back({p, tangent, curvature});
        points[j].stream_u = stream.arc[j] / stream.arc.back();
    }
    points.back().stream_u = 1.f;
}

// Evaluate a full-span offset field on a master stream. Source witnesses fix
// the exterior sections, while the UV pin fixes the section at the scalp.
// Both are constraints on the same field, with one station from root to tip.
std::optional<ScalpPin> grow_with_stream(const SourceAnalysis &a, const MasterStream &stream,
                                        std::span<const DraftPoint> exterior, DraftCurve &curve,
                                        std::vector<DraftPoint> &result) {
    const auto &root = stream.points.front().sample.position;
    const auto &frame = stream.frames.front();
    const auto up = scalp_normal(a, stream.curve.pin);
    const auto along = unit(frame.tangent - up * dot(up, frame.tangent));
    const auto across = unit(cross(up, along));
    const float radius = a.cranial.skull_radius;
    const auto seed = root + along * ((curve.density_key - .5f) * .065f * radius) +
                            across * ((curve.flyaway_key - .5f) * .043f * radius);
    const auto pin = pin_to_scalp(a.scalp, seed);
    if (!pin)
        return {};
    const auto pinned = scalp_pin_position(a.scalp, *pin);
    const auto gather = stream.curve.scalp_gather_end;
    const auto full_length = stream.arc.back();
    // A feathered render fiber can start farther along the exterior than its
    // master. Locate its first supported witness in the same part of the
    // master stream, rather than sliding it longitudinally through the frame.
    auto gather_count = gather;
    const auto front = exterior.front().sample.position;
    auto takeoff = stream.arc[gather];
    auto best = length(front - stream.points[gather].sample.position);
    for (std::size_t j = gather + 1; j + 1 < stream.points.size() &&
         stream.arc[j] - stream.arc[gather] < .14f * (full_length - stream.arc[gather]); ++j) {
        const auto distance = length(front - stream.points[j].sample.position);
        if (distance < best) {
            best = distance;
            takeoff = stream.arc[j];
            gather_count = j;
        }
    }
    const auto sweep = full_length - takeoff;
    std::vector<float> stations(exterior.size());
    for (std::size_t k = 1; k < exterior.size(); ++k)
        stations[k] = stations[k - 1] + length(exterior[k].sample.position - exterior[k - 1].sample.position);
    const auto source_length = stations.back();
    if (!(source_length > 0.f && sweep > 0.f))
        return {};
    for (auto &s : stations)
        s = takeoff + (s / source_length) * sweep;
    stations.back() = full_length;
    std::vector<FollicleJet> offsets;
    offsets.reserve(1 + exterior.size());
    offsets.push_back({frame.coordinates(pinned - root), {}, {}});
    for (std::size_t j = 0; j < exterior.size(); ++j) {
        const auto [p, section] = stream.evaluate(stations[j]);
        offsets.push_back({section.coordinates(exterior[j].sample.position - p), {}, {}});
    }
    // Chord-limited derivatives of the local offset field retain supported
    // source controls and avoid extrapolating one micro-knot across the scalp.
    std::vector<float> knots;
    knots.reserve(stations.size() + 1);
    knots.push_back(0.f);
    knots.insert(knots.end(), stations.begin(), stations.end());
    for (std::size_t k = 1; k + 1 < offsets.size(); ++k) {
        const auto before = knots[k] - knots[k - 1], after = knots[k + 1] - knots[k];
        if (!(before > 0.f && after > 0.f))
            return {};
        const auto left = (offsets[k].position - offsets[k - 1].position) * (1.f / before);
        const auto right = (offsets[k + 1].position - offsets[k].position) * (1.f / after);
        for (auto axis : {&Vec3f::x, &Vec3f::y, &Vec3f::z}) {
            const auto l = left.*axis, r = right.*axis;
            if (l * r > 0.f)
                offsets[k].tangent.*axis = 2.f * l * r / (l + r);
        }
    }
    const auto start = result.size();
    curve.scalp_gather_end = std::uint32_t(gather_count);
    auto interval = std::size_t{1};
    for (std::size_t k = 0; k < gather_count + exterior.size(); ++k) {
        const float distance = k < gather_count ? stream.arc[k] : stations[k - gather_count];
        while (interval + 1 < knots.size() && knots[interval] < distance)
            ++interval;
        const auto span = knots[interval] - knots[interval - 1];
        const auto local = follicle_section(offsets[interval - 1], offsets[interval], span,
                                            (distance - knots[interval - 1]) / span);
        const auto [center, section] = stream.evaluate(distance);
        auto point = exterior[k < gather_count ? 0 : k - gather_count];
        point.sample.position = k == 0 ? pinned : center + section.offset(local);
        if (k > 0) {
            const auto p = point.sample.position, previous = result.back().sample.position;
            const bool reversed = k > 1 && turn_cos(result[result.size() - 2].sample.position, previous, p) < -.92f;
            if (reversed || length(p - previous) < a.frame.canonical_mm(.015f) ||
                (k <= gather_count && !cavity_clear(a, previous, p))) {
                result.resize(start);
                return {};
            }
        }
        if (k < gather_count) {
            point.sample.support = {};
            if (auto hit = nearest_exterior(a, point.sample.position, .34f * radius)) {
                point.sample.support = hit->ref;
                point.sample.outward = hit->normal;
            }
        }
        point.stream_u = distance / full_length;
        result.push_back(point);
    }
    result.back().stream_u = 1.f;
    return pin;
}

} // namespace

void root_groom(const SourceAnalysis &a, const GeodesicField &g, const SolveOptions &o, GroomDraft &d) {
    const auto n = d.curves.size();
    const auto render_candidates = n - d.guide_curve_count;
    const auto bridge_offset = d.scalp_routes.size();
    auto stream_of = [bridge_offset](const DraftCurve &curve) {
        return curve.kind == CurveKind::crown_bridge ? bridge_offset + std::size_t(curve.guide_curve_index) :
            std::size_t(curve.scalp_route);
    };
    std::vector<std::vector<std::size_t>> lanes(bridge_offset + d.guide_curve_count);
    for (std::size_t i = 0; i < n; ++i)
        lanes[stream_of(d.curves[i])].push_back(i);
    std::vector<MasterStream> streams(lanes.size());
    parallel_ranges(streams.size(), o.thread_count, 8, [&](std::size_t first, std::size_t last) {
        std::vector<DraftPoint> exterior;
        for (std::size_t i = first; i < last; ++i) {
            auto &stream = streams[i];
            for (const auto index : lanes[i]) {
                const auto &candidate = d.curves[index];
                const auto input = std::span(d.points).subspan(candidate.points.first, candidate.points.count);
                if (!repair_stream(a, input, exterior) || exterior.size() < 2)
                    continue;
                ScalpRoute bridge;
                if (i >= bridge_offset)
                    bridge = scalp_route(a, g, exterior.front().sample);
                const auto &route = i < bridge_offset ? d.scalp_routes[i] : bridge;
                auto pin = grow_master_from_scalp(a, route, exterior, candidate, stream.points);
                if (!pin && i < bridge_offset) {
                    bridge = scalp_route(a, g, exterior.front().sample);
                    pin = grow_master_from_scalp(a, bridge, exterior, candidate, stream.points);
                }
                if (!pin)
                    continue;
                stream.curve = candidate;
                stream.curve.kind = CurveKind::macro_guide;
                stream.curve.pin = *pin;
                stream.curve.scalp_gather_end = std::uint32_t(stream.points.size());
                for (auto &point : stream.points) {
                    if (auto hit = nearest_exterior(a, point.sample.position, .34f * a.cranial.skull_radius)) {
                        point.sample.support = hit->ref;
                        point.sample.outward = hit->normal;
                    }
                }
                stream.points.insert(stream.points.end(), exterior.begin(), exterior.end());
                initialize_master(a, stream);
                break;
            }
        }
    });

    constexpr std::size_t batch_size = 256;
    struct Batch {
        std::vector<DraftCurve> curves;
        std::vector<DraftPoint> points;
    };
    std::vector<Batch> batches((render_candidates + batch_size - 1) / batch_size);
    parallel_ranges(batches.size(), o.thread_count, 1, [&](std::size_t begin, std::size_t end) {
        std::vector<DraftPoint> exterior;
        for (auto batch = begin; batch < end; ++batch) {
            auto &b = batches[batch];
            const auto first = d.guide_curve_count + batch * batch_size;
            const auto last = std::min(first + batch_size, n);
            b.curves.reserve(last - first);
            b.points.reserve((last - first) * (o.points_per_curve + 12));
            for (auto i = first; i < last; ++i) {
                auto curve = d.curves[i];
                const auto stream = stream_of(curve);
                if (streams[stream].points.empty())
                    continue;
                const auto input = std::span(d.points).subspan(curve.points.first, curve.points.count);
                if (!repair_stream(a, input, exterior))
                    continue;
                const auto start = b.points.size();
                const auto pin = grow_with_stream(a, streams[stream], exterior, curve, b.points);
                if (!pin)
                    continue;
                curve.pin = *pin;
                curve.guide_curve_index = LockId(stream);
                curve.points = {std::uint32_t(start), std::uint32_t(b.points.size() - start)};
                b.curves.push_back(curve);
            }
        }
    });
    d.scalp_routes.clear();
    std::vector<DraftPoint>().swap(d.points);
    d.curves.clear();
    std::vector<bool> used_stream(streams.size());
    std::size_t point_count = 0;
    for (const auto &batch : batches) {
        point_count += batch.points.size();
        for (const auto &curve : batch.curves)
            used_stream[curve.guide_curve_index] = true;
    }
    for (std::size_t i = 0; i < streams.size(); ++i)
        if (used_stream[i])
            point_count += streams[i].points.size();
    if (point_count > INT32_MAX)
        throw SolveError(MTG_LIMIT_EXCEEDED, "Rooted groom exceeds Blender's point domain");
    d.points.reserve(point_count);
    d.curves.reserve(n);
    auto emit = [&](DraftCurve curve, LockId guide, std::span<const DraftPoint> points) {
        curve.lock_id = curve.guide_curve_index = guide;
        curve.points = {std::uint32_t(d.points.size()), std::uint32_t(points.size())};
        d.points.insert(d.points.end(), points.begin(), points.end());
        d.curves.push_back(curve);
    };
    std::vector<LockId> remap(streams.size(), invalid_id);
    d.guide_curve_count = 0;
    for (std::size_t i = 0; i < streams.size(); ++i) {
        if (!used_stream[i])
            continue;
        const auto id = LockId(d.guide_curve_count++);
        remap[i] = id;
        emit(streams[i].curve, id, streams[i].points);
    }
    for (const auto &batch : batches)
        for (const auto &curve : batch.curves)
            emit(curve, remap[curve.guide_curve_index], std::span(batch.points).subspan(curve.points.first, curve.points.count));
    if (!d.guide_curve_count || d.curves.size() == d.guide_curve_count)
        throw SolveError(MTG_NO_GROOM, "No complete scalp-to-tip streams with cavity clearance");
    group_motion_locks(a, d);
    d.rejected_render_curves = std::uint32_t(render_candidates - (d.curves.size() - d.guide_curve_count));
}

} // namespace mtg
