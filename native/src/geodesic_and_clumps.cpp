#include "groom_internal.hpp"
#include <numbers>
#if defined(MTG_BUILD_CARDS_V2) && !defined(__EMSCRIPTEN__)
#include "structural_evidence.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <ostream>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <unordered_set>
#include <unordered_map>

namespace mtg {
bool explicit_head_clear(const SourceAnalysis &, Vec3f, float);
float available_solid_room(const SourceAnalysis &, Vec3f, float, float);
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
    if (h < 0 || (f.flow[i].cut_edges & (1u << k)) || (f.flow[h / 3].cut_edges & (1u << (h % 3))) ||
        (!f.raised_region_by_face.empty() && f.raised_region_by_face[i] != f.raised_region_by_face[h / 3]))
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

// A tube has two varying normal directions and one nearly null direction.
// Estimate that axis across the section, not from the texture or gravity at
// a single face. The component key keeps adjacent, crossing locks separate.
struct TubeSection {
    ComponentId component;
    std::array<float, 6> tensor{};
    Vec3f axis{};
    float confidence{};
};
using TubeSections = std::unordered_map<Cell, std::vector<TubeSection>, CellHash>;

void fit_tube_axis(TubeSection &section, const std::array<float, 6> &m) {
    const float mass = m[0] + m[3] + m[5];
    if (mass <= 0.f)
        return;
    float a[3][3] = {{m[0], m[1], m[2]}, {m[1], m[3], m[4]}, {m[2], m[4], m[5]}};
    Vec3f axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sweep = 0; sweep < 5; ++sweep) {
        for (int i = 0; i < 2; ++i) {
            for (int j = i + 1; j < 3; ++j) {
                const float p = a[i][j];
                if (std::abs(p) < 1e-5f * mass)
                    continue;
                const float t = (a[j][j] - a[i][i]) / (2.f * p);
                const float h = std::copysign(1.f / (std::abs(t) + std::hypot(1.f, t)), t);
                const float c = 1.f / std::hypot(1.f, h), sn = h * c;
                const int k = 3 - i - j;
                const float x = a[k][i], y = a[k][j];
                a[k][i] = a[i][k] = c * x - sn * y;
                a[k][j] = a[j][k] = sn * x + c * y;
                a[i][i] -= h * p;
                a[j][j] += h * p;
                a[i][j] = a[j][i] = 0.f;
                const auto previous = axes[i];
                axes[i] = previous * c - axes[j] * sn;
                axes[j] = previous * sn + axes[j] * c;
            }
        }
    }
    const float eig[3] = {a[0][0], a[1][1], a[2][2]};
    const int first = int(std::min_element(eig, eig + 3) - eig);
    const float small = std::max(0.f, eig[first] / mass);
    const float middle = std::min(eig[(first + 1) % 3], eig[(first + 2) % 3]) / mass;
    section.axis = axes[first];
    section.confidence = smooth((middle - .075f) / .125f) * smooth((.57f - small / std::max(middle, .01f)) / .42f);
}

TubeSections measure_tube_axes(const SourceAnalysis &a, const FlowAndFeatures &f, float inverse_pitch) {
    TubeSections cells;
    const auto head = a.cranial.head_center;
    const float radius = a.cranial.skull_radius;
    for (std::size_t i = 0; i < a.faces.size(); ++i) {
        if (f.feature_by_face[i] < 0)
            continue;
        const auto p = position(a, {FaceId(i), center_bary});
        if (p.z > head.z + .10f * radius)
            continue;
        const auto &face = a.faces[i];
        auto &sections = cells[cell_at(p, inverse_pitch)];
        auto it = std::find_if(sections.begin(), sections.end(), [&](const TubeSection &s) { return s.component == face.component; });
        if (it == sections.end())
            it = sections.insert(sections.end(), TubeSection{face.component});
        const auto n = face.normal;
        const std::array<float, 6> terms{n.x * n.x, n.x * n.y, n.x * n.z, n.y * n.y, n.y * n.z, n.z * n.z};
        for (std::size_t j = 0; j < terms.size(); ++j)
            it->tensor[j] += face.twice_area * terms[j];
    }
    for (auto &[cell, sections] : cells) {
        for (auto &section : sections) {
            std::array<float, 6> tensor{};
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const auto near = cells.find({cell.x + dx, cell.y + dy, cell.z + dz});
                        if (near == cells.end())
                            continue;
                        const float weight = 1.f / (1.f + float(dx * dx + dy * dy + dz * dz));
                        for (const auto &neighbor : near->second) {
                            if (neighbor.component == section.component)
                                for (std::size_t j = 0; j < tensor.size(); ++j)
                                    tensor[j] += weight * neighbor.tensor[j];
                        }
                    }
                }
            }
            fit_tube_axis(section, tensor);
        }
    }
    return cells;
}

std::vector<Vec3f> directed_field(const SourceAnalysis &a, const FlowAndFeatures &f, const GeodesicField &g,
                                 const SolveOptions &o) {
    const float inverse_pitch = 1.f / a.frame.canonical_mm(9.f);
    const auto tube = measure_tube_axes(a, f, inverse_pitch);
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
            const auto intrinsic = unit(tangent(gradient, n));
            const auto follow_tube = [&](Vec3f axis) {
                if (p.z >= head.z - .37f * r)
                    return axis;
                const auto cell = tube.find(cell_at(p, inverse_pitch));
                if (cell != tube.end()) {
                    for (const auto &section : cell->second) {
                        if (section.component != a.faces[i].component || section.confidence <= .05f)
                            continue;
                        auto longitudinal = unit(tangent(section.axis, n));
                        const float projection = length(tangent(section.axis, n));
                        if (projection < .62f)
                            break;
                        // Prefer the attachment gradient to orient the line,
                        // even where the tube rises or levels in world space.
                        const float sign = dot(longitudinal, intrinsic);
                        if ((std::abs(sign) > .34f ? sign : dot(longitudinal, axis)) < 0.f)
                            longitudinal = longitudinal * -1.f;
                        if (dot(axis, longitudinal) < 0.f)
                            axis = axis * -1.f;
                        const float weight = feat == FeatureKind::braid_lobe ? .83f : .91f;
                        axis = unit(mix(axis, longitudinal, weight * section.confidence));
                        break;
                    }
                }
                return axis;
            };
            if (feat == FeatureKind::ahoge || feat == FeatureKind::thin_wisp || feat == FeatureKind::drill ||
                (forehead && std::abs(axis.z) < .52f && f.flow[i].coherence > .52f)) {
                if (dot(axis, intrinsic) < 0.f)
                    axis = axis * -1.f;
                // The gradient supplies longitudinal direction through a
                // horizontal arch or hooked end where projected gravity is transverse.
                axis = length(intrinsic) > .5f ? unit(mix(axis, intrinsic, feat == FeatureKind::ahoge ? .90f : .60f)) : axis;
                field[i] = feat == FeatureKind::ahoge ? axis : follow_tube(axis);
                continue;
            }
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
            axis = dot(axis, sign_reference) < 0 ? axis * -1 : axis;
            if (!pulled_updo_sheet && feat != FeatureKind::braid_lobe) {
                const auto &part = a.parting;
                const float distance = part.distance(p);
                const float mm = a.frame.canonical_mm(1);
                const float crown = smooth((p.z - head.z - .45f * r) / (.45f * r));
                if (length(intrinsic) > .5f && crown > 0.f) {
                    const float align = dot(axis, intrinsic);
                    if (align < 0.f)
                        axis = axis * -1.f;
                    const float anomalous = 1.f - smooth(std::abs(align) / .58f);
                    axis = unit(mix(axis, intrinsic, crown * (.24f + .52f * anomalous +
                                                             .16f * (1.f - f.flow[i].coherence))));
                }
                if (part.split() && crown > 0.f && std::abs(distance) < .66f * r) {
                    const float from_end = std::min(p.x - part.knots.front().x, part.knots.back().x - p.x);
                    const float end_fade = smooth((from_end + 10.f * mm) / (28.f * mm));
                    const float slope = (part.at(p.x + 4.f * mm).y - part.at(p.x - 4.f * mm).y) / (8.f * mm);
                    const float side = std::copysign(1.f, distance);
                    const auto bank = unit(tangent({-.16f - side * slope, side, 0.f}, n));
                    const float weight = end_fade * crown * (1.f - smooth(std::abs(distance) / (.66f * r)));
                    if (dot(axis, bank) < 0.f && weight > .5f)
                        axis = axis * -1.f;
                    axis = unit(mix(axis, bank, weight));
                } else if (part.mode == MTG_PART_WHORL && n.z > .35f && p.z > head.z + .82f * r) {
                    const Vec3f radial{p.x - part.whorl_center.x, p.y - part.whorl_center.y, 0.f};
                    if (length(radial) < .48f * r && length(radial) > 1e-5f) {
                        const auto fan = unit(tangent(radial + cross({0.f, 0.f, 1.f}, radial) * .24f, n));
                        if (dot(axis, fan) < 0.f)
                            axis = axis * -1.f;
                        axis = unit(mix(axis, fan, .82f * (1.f - smooth(length(radial) / (.48f * r)))));
                    }
                }
            }
            if (!pulled_updo_sheet)
                axis = follow_tube(axis);
            field[i] = axis;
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
std::vector<PathSample> trace_arm(const SourceAnalysis &a, const FlowAndFeatures &f, const GeodesicField &g,
                                  std::span<const Vec3f> field, SurfaceRef ref, float sign, float limit,
#if defined(MTG_BUILD_CARDS_V2) && !defined(__EMSCRIPTEN__)
                                  bool axial, bool card_flow = false) {
#else
                                  bool axial) {
#endif
    const float radius = a.cranial.skull_radius;
    auto heading = field[ref.face] * sign;
    std::vector<PathSample> path{sample(a, ref)};
    path.reserve(48);
    float traveled = 0, saved = 0;
    int entered = -1;
    const float spacing = std::min(.014f * radius, a.frame.canonical_mm(1.4f));
    std::vector<float> stations{0.f};
    float farthest = sign * g.distance[ref.face];
    auto axial_end = path.size();
    float axial_station = 0.f;
    unsigned crown_end = 0;
    float crown_progress = -INFINITY, crown_station = 0.f;
    unsigned handoffs = 0;
    for (int step = 0; step < 8192 && traveled < limit; ++step) {
        auto line = field[ref.face];
        if (dot(line, heading) < 0)
            line = line * -1;
        auto dir = step ? unit(mix(heading, line, .34f + .28f * f.flow[ref.face].coherence)) : heading;
#if defined(MTG_BUILD_CARDS_V2) && !defined(__EMSCRIPTEN__)
        const bool plait = card_flow && !f.braids.section_by_face.empty() && f.braids.section_by_face[ref.face] >= 0;
        if (plait && step) {
            // Where the plait has an observed axis, preserve the signed
            // longitudinal direction rather than following a return around a lobe.
            const auto axial = field[ref.face] * sign;
            if (dot(axial, dir) > -.42f)
                dir = unit(mix(dir, axial, .67f));
        }
#endif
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
        if (!f.has_updo_bun && raised_region(a, f, ref.face) < 0 &&
            kind(f, f.feature_by_face[ref.face]) != FeatureKind::ahoge &&
#if defined(MTG_BUILD_CARDS_V2) && !defined(__EMSCRIPTEN__)
            crosses_part(a, path.back().position, p.position)) {
            if (card_flow && sign < 0.f) {
                const auto start = sample(a, ref);
                const float from = a.parting.distance(start.position);
                const float to = a.parting.distance(p.position);
                if (from * to <= 0.f && std::abs(from - to) > 1e-8f) {
                    const auto seam = sample(a, {ref.face, mix(ref.barycentric, hit.barycentric,
                                                               std::clamp(from / (from - to), 0.f, 1.f))});
                    if (length(seam.position - path.back().position) > 1e-8f)
                        path.push_back(seam);
                }
            }
            break;
        }
        auto h = last ? invalid_id : neighbor(a, f, ref.face, exit.edge);
        if (card_flow && h < 0 && !last) {
            // A segmentation boundary may cut a continuous sheet. Cross only
            // a real welded hinge with compatible surface normals and flow.
            const auto twin = a.topology.twin[3 * std::size_t(ref.face) + exit.edge];
            if (twin >= 0 && f.feature_by_face[twin / 3] >= 0 &&
                raised_region(a, f, ref.face) == raised_region(a, f, twin / 3) &&
                dot(a.faces[ref.face].normal, a.faces[twin / 3].normal) > .42f &&
                std::abs(dot(hinge_transport(a, 3 * ref.face + exit.edge, dir), field[twin / 3])) > .58f)
                h = twin;
        }
#else
            crosses_part(a, path.back().position, p.position))
            break;
        const auto h = last ? invalid_id : neighbor(a, f, ref.face, exit.edge);
#endif
        traveled += advance;
        if (traveled - saved >= spacing || h < 0) {
            bool returned = false;
            const float clearance = std::min(.009f * radius, a.frame.canonical_mm(.65f));
            for (std::size_t j = 0; j + 3 < path.size() && traveled - stations[j + 1] > .072f * radius; ++j) {
                const auto span = path[j + 1].position - path[j].position;
                const auto relative = p.position - path[j].position;
                const float t = std::clamp(dot(relative, span) / dot(span, span), 0.f, 1.f);
                if (length(relative - span * t) < clearance) {
                    returned = true;
                    break;
                }
            }
            if (returned)
                break;
            if (length(p.position - path.back().position) > 1e-8f) {
                path.push_back(p);
                stations.push_back(traveled);
                saved = traveled;
                const auto relative = p.position - a.cranial.head_center;
                const auto feature = kind(f, f.feature_by_face[ref.face]);
                const bool regular_crown = !f.has_updo_bun && raised_region(a, f, ref.face) < 0 &&
                    (feature == FeatureKind::sheet || feature == FeatureKind::posterior || feature == FeatureKind::bang) &&
                    relative.z > .43f * radius && relative.z < 1.30f * radius &&
                    std::hypot(relative.x, relative.y) < 1.37f * radius;
                if (regular_crown && std::isfinite(g.distance[ref.face])) {
                    const float progress = sign * g.distance[ref.face];
                    if (progress >= crown_progress) {
                        crown_progress = progress;
                        crown_station = traveled;
                        crown_end = unsigned(path.size());
                    } else if (crown_end > 2 && traveled - crown_station > .15f * radius &&
                               crown_progress - progress > .12f * radius && dot(dir, field[ref.face] * sign) < -.45f) {
                        // A coherent opposing heading combined with sustained
                        // potential loss identifies a return into a neighboring
                        // crown stroke. Preserve the supported turning arm.
                        path.resize(crown_end);
                        break;
                    }
                } else {
                    crown_end = 0;
                    crown_progress = -INFINITY;
                }
                if (axial && std::isfinite(g.distance[ref.face])) {
                    const float station = sign * g.distance[ref.face];
                    if (!std::isfinite(farthest) || station >= farthest) {
                        farthest = station;
                        axial_end = path.size();
                        axial_station = traveled;
                    } else if (sign > 0.f && axial_end > 3 && relative.z < -1.9f * radius &&
                               feature != FeatureKind::drill && traveled - axial_station > a.frame.canonical_mm(6.f) &&
                               farthest - station > a.frame.canonical_mm(2.5f)) {
                        // On a rounded tip, the descending geodesic can wrap
                        // onto the other wall without travelling a skull-scale
                        // distance. Require a nearby, opposing stroke across
                        // the tube before ending at the last distal station.
                        const float mm = a.frame.canonical_mm(1.f);
                        const auto step_axis = unit(p.position - path[path.size() - 3].position);
                        bool repeats = false;
                        for (std::size_t j = axial_end - 1; j > 2 && traveled - stations[j] < 83.f * mm; --j) {
                            if (traveled - stations[j] < 15.f * mm)
                                continue;
                            const auto offset = p.position - path[j].position;
                            const float gap = length(offset);
                            const auto prior = unit(path[j].position - path[j - 2].position);
                            if (gap < 24.f * mm && dot(prior, step_axis) < -.58f &&
                                std::abs(dot(offset, prior)) < .62f * gap &&
                                dot(path[j].outward, p.outward) < .55f &&
                                a.faces[path[j].support.face].component == a.faces[p.support.face].component) {
                                repeats = true;
                                break;
                            }
                        }
                        if (repeats || (traveled - axial_station > .24f * radius && farthest - station > .14f * radius)) {
                            path.resize(axial_end);
                            break;
                        }
                    } else if (axial_end > 3 && traveled - axial_station > .24f * radius &&
                               farthest - station > .14f * radius) {
                        // A curl can turn in world Z. A sustained return in
                        // attachment distance revisits the same lock instead.
                        path.resize(axial_end);
                        break;
                    }
                }
            }
        }
        if (h < 0) {
#if defined(MTG_BUILD_CARDS_V2) && !defined(__EMSCRIPTEN__)
            const bool can_resume = card_flow && p.position.z < a.cranial.head_center.z - .25f * radius;
            if (last || handoffs >= (card_flow ? 8u : 3u) || path.size() < 4 ||
                (!can_resume && (sign < 0.f || p.position.z > a.cranial.head_center.z - .65f * radius ||
                 a.topology.twin[3 * std::size_t(ref.face) + exit.edge] >= 0)))
                break;
#else
            if (last || sign < 0.f || handoffs >= 3 || path.size() < 4 ||
                p.position.z > a.cranial.head_center.z - .65f * radius ||
                a.topology.twin[3 * std::size_t(ref.face) + exit.edge] >= 0)
                break;
#endif
            const float mm = a.frame.canonical_mm(1.f);
            const auto &wall = a.faces[ref.face];
            std::optional<SurfaceHit> continuation;
            for (float step : {2.6f, 4.5f, 6.4f}) {
                const auto q = nearest_exterior(a, p.position + dir * (step * mm), 1.8f * mm,
                                                {wall.normal, .18f});
                if (!q || q->ref.face == ref.face || length(q->position - p.position) < 1.6f * mm ||
                    f.feature_by_face[q->ref.face] < 0)
                    continue;
                const auto chord = unit(q->position - p.position);
                const auto axis = field[q->ref.face];
                if (dot(chord, dir) < .86f || std::abs(dot(axis, chord)) < .69f ||
                    crosses_cavity(a, p.position, q->position) ||
                    !source_span_supported(a, p.position, q->position, 2.2f * mm))
                    continue;
                if (std::any_of(path.begin(), path.end() - 2, [&](const PathSample &prior) {
                        return length(prior.position - q->position) < 1.3f * mm;
                    }))
                    continue;
                continuation = q;
                break;
            }
#if defined(MTG_BUILD_CARDS_V2) && !defined(__EMSCRIPTEN__)
            if (!continuation && can_resume) {
                // At a fold, the transported heading may only see the wall
                // it just left. Probe a forward cone and require support
                // between the two source faces over the entire short turn.
                const auto lateral = unit(cross(wall.normal, dir));
                for (float reach : {3.2f, 5.8f, 8.4f}) {
                    float best = 0.f;
                    for (float side : {0.f, -.37f, .37f, -.68f, .68f}) {
                        const auto probe = p.position + unit(dir + lateral * side) * (reach * mm);
                        const auto q = nearest_exterior(a, probe, 1.85f * mm, {wall.normal, -.15f});
                        if (!q || q->ref.face == ref.face || f.feature_by_face[q->ref.face] < 0 ||
                            raised_region(a, f, ref.face) != raised_region(a, f, q->ref.face))
                            continue;
                        const auto span = q->position - p.position;
                        const auto chord = unit(span);
                        const float forward = dot(chord, dir);
                        const float agreement = dot(chord, field[q->ref.face] * sign);
                        const float progress = sign * (g.distance[q->ref.face] - g.distance[ref.face]);
                        if (forward < .68f || agreement < .52f || progress < -1.5f * mm ||
                            length(span) < 1.6f * mm || crosses_cavity(a, p.position, q->position) ||
                            !source_span_supported(a, p.position, q->position, 1.65f * mm) ||
                            std::ranges::any_of(path, [&](const auto &prior) {
                                return length(prior.position - q->position) < 1.3f * mm;
                            }))
                            continue;
                        const float score = forward + agreement;
                        if (score > best) {
                            best = score;
                            continuation = q;
                        }
                    }
                    if (continuation)
                        break;
                }
            }
#endif
            if (!continuation)
                break;
            const auto &q = *continuation;
            ref = {q.ref.face, mix(q.ref.barycentric, center_bary, .012f)};
            heading = unit(tangent(dir, a.faces[ref.face].normal));
            traveled += length(q.position - p.position);
            entered = -1;
            ++handoffs;
            continue;
        }
        heading = hinge_transport(a, 3 * ref.face + exit.edge, dir);
        ref = across(a, hit, h, exit.edge);
        entered = h % 3;
    }
    return path;
}

bool cavity_clear(const SourceAnalysis &, Vec3f from, Vec3f to);
Vec3f scalp_normal(const SourceAnalysis &, ScalpPin);

std::optional<ScalpPin> region_pin(const SourceAnalysis &a, Vec3f point, float reach,
                                   Vec3f hint = {}, const ScalpPin *previous = nullptr) {
    if (!a.scalp.is_explicit)
        return pin_to_scalp(a.scalp, point);
    ScalpProjectionFilter filter;
    filter.backface_tolerance = a.frame.scene_mm(.05f);
    if (previous) {
        filter.island = a.scalp.face_binding[previous->triangle].island;
        filter.normal_hint = scalp_normal(a, *previous);
        filter.min_normal_dot = .45f;
        // A tangent prediction can land just beneath a curved authored patch.
        filter.backface_tolerance = std::min(.15f * reach, a.frame.scene_mm(.45f));
    } else if (length(hint) > .5f) {
        filter.normal_hint = unit(hint);
        filter.min_normal_dot = .12f;
    }
    const auto hit = project_explicit_scalp(a.scalp, point, reach, filter);
    return hit ? std::optional(hit->pin) : std::nullopt;
}

bool open_barrier_crossed(const SourceAnalysis &a, Vec3f from, Vec3f to) {
    if (!a.scalp.is_explicit && (!a.explicit_head || a.explicit_head->closed_oriented))
        return false;
    const auto delta = to - from;
    const auto distance = length(delta);
    if (distance <= 1e-8f)
        return false;
    // Endpoints may be authored contact. The final swept-spline check owns
    // the finite-radius exception and excludes only the matching local patch.
    const auto eps = std::min(distance * .001f, a.frame.scene_mm(.01f));
    return open_head_sheet_intersects(a, from + delta * (eps / distance), to, 0.f) ||
           explicit_scalp_sheet_intersects(a.scalp, from + delta * (eps / distance), to, 0.f);
}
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
                            if (length(core_b - core_a) > reach * 1.35f || !scalp_approach_supported(a, core_a, core_b))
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
        if (raised_region(a, f, l.a.face) >= 0 || raised_region(a, f, l.b.face) >= 0 ||
            !scalp_approach_supported(a, position(a, l.a), position(a, l.b)))
            continue;
        links[l.a.face].push_back({l.b.face, int(i)});
        links[l.b.face].push_back({l.a.face, int(i)});
    }
    std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<>> q;
    for (std::size_t i = 0; i < f.seeds.size(); ++i) {
        const auto &s = f.seeds[i];
        FaceId face = s.surface.face;
        if (s.kind == SeedKind::crown && active(a, face) && g.distance[face] > 0) {
            const auto region = raised_region(a, f, face);
            if (region >= 0 && f.raised_stems[region] != face)
                continue;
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
            const auto region = raised_region(a, f, face);
            for (int k = 0; k < 3; ++k) {
                const auto h = region >= 0 ? a.topology.twin[3 * std::size_t(face) + k] : neighbor(a, f, face, k);
                if (h < 0 || !active(a, h / 3))
                    continue;
                const auto j = h / 3;
                if (g.distance[j] <= dist || (region >= 0 && raised_region(a, f, j) != region))
                    continue;
                auto delta = centers[j] - centers[face];
                float d = length(delta);
                float alignment =
                    std::min(1.f, std::abs(dot(delta, f.flow[face].tangent_axis)) / std::max(d, 1e-20f));
                float weight = region >= 0
                    ? 1.f : 1.f + 1.65f * f.flow[face].coherence * (1 - alignment);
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
        if (raised_region(a, f, best) >= 0)
            continue;
        const float reach = (a.scalp.is_explicit ? authored_roof_reach : .48f) * a.cranial.skull_radius;
        auto pin = region_pin(a, centers[best], reach);
        if (!pin)
            continue;
        const auto p = scalp_pin_position(a.scalp, *pin);
        if (length(p - centers[best]) > reach || (!scalp_approach_supported(a, p, centers[best]) &&
            !(a.scalp.is_explicit && authored_root_entry_supported(a, *pin, sample(a, {best, center_bary})))))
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

namespace {
bool lifted_crown(const SourceAnalysis &a, Vec3f p) {
    const float r = a.cranial.skull_radius;
    const auto q = p - a.cranial.head_center;
    const float roof = a.scalp.is_explicit ? a.source_crown_roof_z : a.scalp.bvh.nodes.front().bounds.max.z;
    return p.z > roof + .265f * r && std::hypot(q.x, q.y) < 1.10f * r;
}

// The low end of a curl can be its distal tip. Use measured connectivity
// and distance to the root bed before any height-based cap conditioning.
void orient_from_stem(const SourceAnalysis &a, const GeodesicField &g, std::span<PathSample> path) {
    const float r = a.cranial.skull_radius;
    auto score = [&](const PathSample &p) {
        const auto pin = region_pin(a, p.position, (a.scalp.is_explicit ? authored_roof_reach : .36f) * r, p.outward);
        const auto root = pin ? scalp_pin_position(a.scalp, *pin) : Vec3f{};
        const bool stem = pin && ((length(p.position - root) < .34f * r && scalp_approach_supported(a, root, p.position)) ||
            (a.scalp.is_explicit && authored_root_entry_supported(a, *pin, p)));
        const auto face = p.support.face;
        const float distance = face >= 0 ? g.distance[face] : INFINITY;
        return std::pair{!stem, std::isfinite(distance) ? distance : 8.f * r + length(root - p.position)};
    };
    if (score(path.back()) < score(path.front()))
        std::reverse(path.begin(), path.end());
}
} // namespace

void rectify_directed_flow(const SourceAnalysis &a, FlowAndFeatures &f, const GeodesicField &g,
                           const SolveOptions &o) {
    auto directed = directed_field(a, f, g, o);
    const auto n = a.faces.size();
    const float pitch = a.frame.canonical_mm(3.5f);
    const float crown_floor = a.cranial.head_center.z + .33f * a.cranial.skull_radius;
    std::vector<std::array<int, 3>> cells(n);
    std::vector<FaceId> region(n, invalid_id);
    parallel_ranges(n, o.thread_count, 4096, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            if (f.feature_by_face[i] < 0 || raised_region(a, f, FaceId(i)) >= 0)
                continue;
            const auto type = kind(f, f.feature_by_face[i]);
            if (type == FeatureKind::braid_lobe || type == FeatureKind::updo_coil ||
                type == FeatureKind::ahoge || type == FeatureKind::drill || type == FeatureKind::thin_wisp)
                continue;
            const auto p = position(a, {FaceId(i), center_bary});
            cells[i] = {int(std::floor(p.x / pitch)), int(std::floor(p.y / pitch)), int(std::floor(p.z / pitch))};
            region[i] = FaceId(i);
        }
    });
    const auto representative = [&](FaceId i) {
        while (region[i] != i) {
            region[i] = region[region[i]];
            i = region[i];
        }
        return i;
    };
    // A cell may contain multiple layers. Contract only reciprocal uncut
    // edges and keep each connected layer as a separate diffusion node.
    for (FaceId i = 0; i < FaceId(n); ++i) {
        if (region[i] < 0)
            continue;
        for (int k = 0; k < 3; ++k) {
            const auto edge = neighbor(a, f, i, k);
            if (edge < 0)
                continue;
            const auto j = edge / 3;
            if (j < i && region[j] >= 0 && cells[i] == cells[j]) {
                const auto u = representative(i), v = representative(j);
                region[std::max(u, v)] = std::min(u, v);
            }
        }
    }
    struct Node {
        Vec3f tangent{}, normal{}, seed{}, center{}, direction{};
        float potential{}, area{}, certainty{};
    };
    std::vector<Node> nodes;
    std::vector<int> node_for(n, invalid_id);
    std::vector<std::pair<int, int>> edges;
    for (FaceId i = 0; i < FaceId(n); ++i) {
        if (region[i] < 0)
            continue;
        const auto root = representative(i);
        if (root == i) {
            node_for[i] = int(nodes.size());
            nodes.emplace_back();
        } else {
            node_for[i] = node_for[root];
        }
        auto &node = nodes[node_for[i]];
        const auto weight = a.faces[i].twice_area;
        node.tangent = node.tangent + directed[i] * (weight * (.35f + .65f * f.flow[i].coherence));
        node.normal = node.normal + a.faces[i].normal * weight;
        if (std::isfinite(g.distance[i])) {
            node.center = node.center + position(a, {i, center_bary}) * weight;
            node.potential += g.distance[i] * weight;
            node.area += weight;
        }
        for (int k = 0; k < 3; ++k) {
            const auto edge = neighbor(a, f, i, k);
            if (edge >= 0 && edge / 3 < i && node_for[edge / 3] >= 0 && node_for[edge / 3] != node_for[i])
                edges.emplace_back(std::min(node_for[edge / 3], node_for[i]), std::max(node_for[edge / 3], node_for[i]));
        }
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    for (auto &node : nodes) {
        node.normal = unit(node.normal);
        node.seed = node.tangent = unit(tangent(node.tangent, node.normal));
        if (node.area > 0.f) {
            node.center = node.center * (1.f / node.area);
            node.potential /= node.area;
        }
    }
    // Measure the gradient again on spatially aggregated nodes. Face-level
    // distance differences at a saddle are sensitive to triangle aspect ratio
    // and the individual Dijkstra entry edge.
    struct Gradient { Vec3f vector{}; float variation{}; };
    std::vector<Gradient> gradient(nodes.size());
    for (auto [i, j] : edges) {
        const auto &left = nodes[i], &right = nodes[j];
        if (left.area <= 0.f || right.area <= 0.f || dot(left.normal, right.normal) < .58f)
            continue;
        const auto offset = right.center - left.center;
        const float span = length(offset);
        if (span < .25f * pitch || span > 2.6f * pitch || crosses_part(a, left.center, right.center))
            continue;
        const float slope = std::clamp((right.potential - left.potential) / span, -1.6f, 1.6f);
        const auto step = offset * (slope / span);
        for (auto k : {i, j}) {
            gradient[k].vector = gradient[k].vector + step;
            gradient[k].variation += std::abs(slope);
        }
    }
    const auto skull = a.cranial.skull_radius;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        auto &node = nodes[i];
        const auto q = node.center - a.cranial.head_center;
        if (q.z < .38f * skull || q.z > 1.38f * skull || std::hypot(q.x, q.y) > 1.44f * skull)
            continue;
        const auto step = tangent(gradient[i].vector, node.normal);
        const float strength = length(step) / std::max(.3f, gradient[i].variation);
        if (strength < .29f)
            continue;
        const auto heading = unit(step);
        const float agree = dot(node.seed, heading);
        // The bank launch at the part and saddle remains authored. Across
        // the rest of a crown patch, replace transverse islands when the
        // gradient away from the root has a coherent direction.
        const float bank = smooth((std::abs(a.parting.distance(node.center)) - 12.f * a.frame.canonical_mm(1)) /
                                  (23.f * a.frame.canonical_mm(1)));
        node.direction = heading;
        node.certainty = bank * smooth((strength - .29f) / .43f);
        const float blend = node.certainty * (.28f + .52f * (1.f - std::abs(agree)));
        if (agree < -.22f && node.certainty > .52f)
            node.seed = node.seed * -1.f;
        node.seed = node.tangent = unit(mix(node.seed, heading, blend));
    }
    std::vector<Vec3f> next(nodes.size());
    for (int pass = 0; pass < 6; ++pass) {
        for (std::size_t i = 0; i < nodes.size(); ++i)
            next[i] = nodes[i].tangent + nodes[i].seed * (.45f + .38f * nodes[i].certainty);
        for (auto [i, j] : edges) {
            const auto &left = nodes[i], &right = nodes[j];
            const auto u = left.tangent, v = right.tangent;
            const float facing = dot(left.normal, right.normal);
            if (facing <= .48f)
                continue;
            // The shortest rotation between the two normals transports the
            // tangent while keeping the bend of its source sheet.
            const auto rotation = (left.normal + right.normal) * (1.f / (1.f + facing));
            const auto to_left = v - rotation * dot(v, left.normal);
            const auto to_right = u - rotation * dot(u, right.normal);
            if (dot(u, to_left) > -.28f) {
                next[i] = next[i] + to_left;
                next[j] = next[j] + to_right;
            }
        }
        for (std::size_t i = 0; i < nodes.size(); ++i)
            nodes[i].tangent = unit(tangent(next[i], nodes[i].normal));
    }
    parallel_ranges(n, o.thread_count, 4096, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            auto axis = directed[i];
            if (node_for[i] >= 0) {
                const auto &node = nodes[node_for[i]];
                const auto laminar = unit(tangent(node.tangent, a.faces[i].normal));
                if (length(laminar) > .5f) {
                    const auto p = position(a, {FaceId(i), center_bary});
                    // Regular shafts get the same physical footprint. Keep
                    // more of the local direction on the layered curl walls.
                    const float crown = smooth((p.z - crown_floor + .09f * a.cranial.skull_radius) /
                                               (.18f * a.cranial.skull_radius));
                    const float mix_weight = std::lerp(.51f, .76f, crown);
                    if (node.certainty > .57f && dot(laminar, node.direction) > .64f && dot(axis, laminar) < -.28f)
                        axis = axis * -1.f;
                    const auto coherence = dot(axis, laminar);
                    axis = unit(mix(axis, laminar, coherence > -.4f ? mix_weight : .36f));
                }
            }
            f.flow[i].tangent_axis = axis;
        }
    });
}

namespace {
using SectionEdges = std::vector<std::array<Vec3f, 2>>;

// Level sets of distance from a stem can contain several disjoint lobes. A
// perpendicular cut follows the connected section nearest the previous one.
// Preserve the cut edges as well as its center for ribbon cross sections.
struct RaisedSection {
    Vec3f center{};
    SectionEdges edges;
};

RaisedSection raised_section(const SourceAnalysis &a, std::span<const FaceId> faces, Vec3f p, Vec3f tangent) {
    struct Segment {
        FaceId face;
        Vec3f a, b;
        std::array<int, 2> edge;
        bool seen{};
    };
    const float reach = .30f * a.cranial.skull_radius;
    std::vector<Segment> cuts;
    for (const auto face : faces) {
        const auto &tri = a.mesh.triangles[face];
        const std::array<Vec3f, 3> v{a.mesh.vertices[tri[0]] - p, a.mesh.vertices[tri[1]] - p, a.mesh.vertices[tri[2]] - p};
        std::array<Vec3f, 2> ends{};
        std::array<int, 2> edges{};
        unsigned count = 0;
        for (int k = 0; k < 3; ++k) {
            const int i = (k + 1) % 3, j = (k + 2) % 3;
            const float x = dot(v[i], tangent), y = dot(v[j], tangent);
            if ((x < 0.f) != (y < 0.f)) {
                ends[count] = mix(v[i], v[j], x / (x - y));
                edges[count++] = k;
            }
        }
        if (count == 2 && std::max(length(ends[0]), length(ends[1])) < reach &&
            length(ends[0] - ends[1]) > 1e-7f)
            cuts.push_back({face, ends[0], ends[1], edges});
    }
    RaisedSection section;
    std::vector<std::size_t> group;
    float best = INFINITY;
    for (std::size_t i = 0; i < cuts.size(); ++i) {
        if (cuts[i].seen)
            continue;
        group.assign(1, i);
        cuts[i].seen = true;
        Vec3f mean{};
        float perimeter = 0.f;
        for (std::size_t j = 0; j < group.size(); ++j) {
            const auto &e = cuts[group[j]];
            const float w = length(e.a - e.b);
            mean = mean + (e.a + e.b) * (.5f * w);
            perimeter += w;
            for (int k : e.edge) {
                const auto twin = a.topology.twin[3 * std::size_t(e.face) + k];
                if (twin < 0)
                    continue;
                const auto it = std::lower_bound(cuts.begin(), cuts.end(), FaceId(twin / 3),
                    [](const Segment &seg, FaceId f) { return seg.face < f; });
                if (it != cuts.end() && it->face == twin / 3 && !it->seen) {
                    it->seen = true;
                    group.push_back(std::size_t(it - cuts.begin()));
                }
            }
        }
        mean = mean * (1.f / perimeter);
        const float cost = length(mean) + .035f * reach * reach / std::max(perimeter, .06f * reach);
        if (cost >= best)
            continue;
        best = cost;
        section.center = p + mean;
        section.edges.clear();
        for (const auto j : group)
            section.edges.push_back({cuts[j].a, cuts[j].b});
    }
    return section;
}

std::vector<PathSample> walk_raised_sections(const SourceAnalysis &a, std::span<const FaceId> faces,
                                             FaceId stem, float spacing) {
    const float r = a.cranial.skull_radius;
    auto start = sample(a, {stem, center_bary});
    const auto component = a.faces[stem].component;
    const auto launch = unit(mix(unit(start.position - a.cranial.head_center), {0.f, 0.f, 1.f}, .75f));
    auto heading = launch;
    // The anchor lies on the skin. Center the initial section before
    // measuring the continuation of the medial rail.
    const auto first = raised_section(a, faces, start.position + launch * spacing, launch);
    if (!first.edges.empty() && length(first.center - start.position) < .20f * r) {
        if (const auto wall = nearest_exterior(a, first.center, .13f * r, {{}, -1.f, component}))
            start = {first.center, wall->normal, wall->ref};
    }
    std::vector<PathSample> rail{start};
    float arc = 0.f;
    while (arc < 2.3f * r) {
        const auto p = rail.back().position;
        auto cut = raised_section(a, faces, p + heading * spacing, heading);
        if (cut.edges.empty() || length(cut.center - p) > 3.3f * spacing)
            break;
        const auto wall = nearest_exterior(a, cut.center, .13f * r, {{}, -1.f, component});
        if (!wall)
            break;
        const auto q = cut.center;
        const auto chord = q - p;
        if (rail.size() > 9 && std::any_of(rail.begin(), rail.end() - 8, [&](const PathSample &e) {
                return length(e.position - q) < 1.2f * spacing;
            }))
            break;
        rail.push_back({q, wall->normal, wall->ref});
        arc += length(chord);
        const auto tail = rail[rail.size() - std::min<std::size_t>(rail.size(), 4)].position;
        const auto course = unit(q - tail);
        heading = unit(mix(heading, course, .63f));
    }
    if (rail.size() > 2) {
        // The final cut may miss the last tapered section. Continue only
        // into the adjacent tip, with no chord across an empty section.
        auto &last = rail.back();
        const auto direction = unit(last.position - rail[rail.size() - 2].position);
        if (const auto hit = ray_cast(a.mesh, a.exterior_bvh, last.position, direction, 2.2f * spacing);
            hit && a.faces[hit->ref.face].component == component && hit->distance > .4f * spacing)
            rail.push_back({hit->position, hit->normal, hit->ref});
    }
    return rail;
}
} // namespace

TraceSet trace_geodesic_paths(const SourceAnalysis &a, const FlowAndFeatures &f, const GeodesicField &g,
                              const SolveOptions &o, std::optional<std::uint32_t> legacy_render_budget) {
    const bool dense = a.faces.size() >= 500000;
    const std::uint32_t cap = o.flow_precision == MTG_FLOW_COARSE ? 3600u : dense ? 14800u : 9400u;
    const auto count = legacy_render_budget ? std::min(cap, std::max(1u, *legacy_render_budget / 5u)) : cap;
    const float radius = a.cranial.skull_radius;
    std::vector<Vec3f> field(f.flow.size());
    parallel_ranges(field.size(), o.thread_count, 4096, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i)
            field[i] = f.flow[i].tangent_axis;
    });
    const auto limits = exterior_lane_limits(a);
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
                if (raised_region(a, f, seed.face) >= 0)
                    continue; // This component is emitted only on its longitudinal rail.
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
                const bool axial = !short_feature && !f.has_updo_bun &&
                    (long_lock || (rel.z < -.20f * radius && g.distance[seed.face] > .75f * radius));
                auto back = trace_arm(a, f, g, field, seed, -1, upstream, axial);
                auto ahead = trace_arm(a, f, g, field, seed, 1, downstream, axial);
                auto &path = paths[i];
                path.reserve(back.size() + ahead.size() - 1);
                path.insert(path.end(), back.rbegin(), back.rend());
                path.insert(path.end(), ahead.begin() + 1, ahead.end());
                const bool lifted = type == FeatureKind::ahoge || std::any_of(path.begin(), path.end(),
                    [&](const PathSample &q) { return lifted_crown(a, q.position); });
                if (lifted) {
                    orient_from_stem(a, g, path);
                    const float extent = Arc(path).s.back();
                    const float rise = std::max_element(path.begin(), path.end(), [](const auto &l, const auto &r) {
                        return l.position.z < r.position.z;
                    })->position.z - path.front().position.z;
                    if (extent < .30f * radius || rise < .10f * radius) {
                        path.clear();
                        continue;
                    }
                } else if (!allows_ascending_tip(a, f, f.feature_by_face[seed.face], p)) {
                    const auto range = exterior_lane_range(limits, std::span<const PathSample>(path));
                    path.resize(range.first + range.count);
                    path.erase(path.begin(), path.begin() + range.first);
                    if (range.reverse)
                        std::reverse(path.begin(), path.end());
                }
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
    // Area-weighted sections of a single stem geodesic form one full rail
    // through a raised lock. Only faces in that welded component participate.
    struct Section { Vec3f centroid{}; float weight{}; };
    std::vector<std::vector<Section>> sections(f.raised_stems.size());
    std::vector<std::vector<FaceId>> raised_faces(f.raised_stems.size());
    const float spacing = .023f * radius;
    for (FaceId i = 0; i < FaceId(a.faces.size()); ++i) {
        const auto &face = a.faces[i];
        const auto region = raised_region(a, f, i);
        if (!active(a, i) || region < 0 || !std::isfinite(g.distance[i]))
            continue;
        auto &part = sections[region];
        raised_faces[region].push_back(i);
        const auto section = std::min<std::size_t>(511, std::size_t(g.distance[i] / spacing));
        if (part.size() <= section)
            part.resize(section + 1);
        auto &q = part[section];
        q.centroid = q.centroid + position(a, {i, center_bary}) * face.twice_area;
        q.weight += face.twice_area;
    }
    for (std::int32_t region = 0; region < std::int32_t(sections.size()); ++region) {
        const auto &part = sections[region];
        if (part.size() < 5)
            continue;
        const auto stem = f.raised_stems[region];
        const auto component = a.faces[stem].component;
        std::vector<PathSample> rail{sample(a, {stem, center_bary})};
        for (int j = 0; j < int(part.size()); ++j) {
            Vec3f mean{};
            float weight = 0.f;
            // Smooth across neighboring geodesic stations to suppress
            // the side changes introduced by the triangulated tube bands.
            for (int k = std::max(0, j - 4); k <= std::min(int(part.size()) - 1, j + 4); ++k) {
                const float w = float(5 - std::abs(k - j));
                mean = mean + part[k].centroid * w;
                weight += part[k].weight * w;
            }
            if (weight <= 0.f)
                continue;
            const auto p = mean * (1.f / weight);
            const auto support = nearest_exterior(a, p, .065f * radius, {{}, -1.f, component});
            if (!support || length(p - rail.back().position) < .7f * spacing)
                continue;
            const auto &last = rail.back();
            const float reach = a.frame.canonical_mm(4.1f);
            if (!source_span_supported(a, last.position, p, reach, component))
                continue;
            rail.push_back({p, support->normal, support->ref});
        }
        const bool discontinuous = std::adjacent_find(rail.begin(), rail.end(), [&](const PathSample &p, const PathSample &q) {
            return length(q.position - p.position) > 3.5f * spacing;
        }) != rail.end();
        auto connected = walk_raised_sections(a, raised_faces[region], stem, .86f * spacing);
        if (connected.size() >= 5) {
            const float walked = Arc(connected).s.back();
            const float bucketed = Arc(rail).s.back();
            if (discontinuous || rail.size() < 5 || (walked >= .76f * bucketed && walked <= 1.42f * bucketed))
                rail.swap(connected);
        }
        // Fair the medial curve over a physical window. Consecutive plane
        // cuts can change apparent width abruptly at a triangulated apex.
        const auto measured = rail;
        const float reach = a.frame.canonical_mm(4.1f);
        const float window = a.frame.canonical_mm(11.f);
        for (int pass = 0; pass < 4; ++pass) {
            const auto copy = rail;
            const Arc arc(copy);
            for (std::size_t j = 1; j + 1 < rail.size(); ++j) {
                const float station = arc.s[j];
                const float span = std::min({window, station, arc.s.back() - station});
                const auto center = mix(arc.at(copy, (station - span) / arc.s.back()).position,
                                        arc.at(copy, (station + span) / arc.s.back()).position, .5f);
                const auto p = mix(copy[j].position, center, .58f);
                if (length(p - measured[j].position) < .83f * reach &&
                    source_span_supported(a, rail[j - 1].position, p, reach, component) &&
                    source_span_supported(a, p, rail[j + 1].position, reach, component))
                    rail[j].position = p;
            }
        }
        if (rail.size() < 5)
            continue;
        result.paths.push_back({{std::uint32_t(result.samples.size()), std::uint32_t(rail.size())},
                                f.feature_by_face[stem], component, region});
        result.samples.insert(result.samples.end(), rail.begin(), rail.end());
    }
    return result;
}

Vec3f transport_section(Vec3f vector, Vec3f from, Vec3f to) {
    const auto axis = cross(from, to);
    const float cosine = dot(from, to);
    if (cosine < -.999f)
        return unit(vector - to * dot(vector, to));
    return unit(vector + cross(axis, vector) + cross(axis, cross(axis, vector)) * (1.f / (1.f + cosine)));
}

Vec3f StreamFrame::coordinates(Vec3f v) const { return {dot(v, normal), dot(v, binormal), dot(v, tangent)}; }
Vec3f StreamFrame::offset(Vec3f v) const { return normal * v.x + binormal * v.y + tangent * v.z; }

Vec3f PlumeSection::offset(float width_u, float depth_u) const {
    const float station = width_u * float(slices - 1);
    const auto i = std::min(std::size_t(station), slices - 2);
    const float u = station - float(i);
    const float low = std::lerp(depth[i].x, depth[i + 1].x, u);
    const float high = std::lerp(depth[i].y, depth[i + 1].y, u);
    return axis * std::lerp(left, right, width_u) + cross(tangent, axis) * std::lerp(low, high, depth_u);
}

namespace {
using Lane = StructuralLane;

std::vector<StreamSection> stream_sections(const Lane &lane) {
    std::vector<StreamSection> sections;
    sections.reserve(lane.points.size());
    for (std::size_t i = 0; i < lane.points.size(); ++i) {
        const auto &p = lane.points[i];
        const auto tangent = unit(lane.points[std::min(i + 1, lane.points.size() - 1)].position -
                                  lane.points[i > 0 ? i - 1 : i].position);
        const auto side = unit(cross(p.outward, tangent));
        const auto seed = length(side) > .1f ? side : unit(cross(
            std::abs(tangent.z) < .8f ? Vec3f{0, 0, 1} : Vec3f{1, 0, 0}, tangent));
        const auto normal = i == 0 ? unit(cross(tangent, seed)) :
                            transport_section(sections.back().frame.normal, sections.back().frame.tangent, tangent);
        const StreamFrame frame{normal, unit(cross(tangent, normal)), tangent};
        sections.push_back({frame, frame.coordinates(p.outward), frame.coordinates(side)});
    }
    return sections;
}

// A plane cut of the stem's own geodesic neighborhood. The axial band
// disambiguates nearby turns of the same component, including open hooks.
SectionEdges cut_plume_section(const SourceAnalysis &a, const GeodesicField &g, const PathSample &p,
                               Vec3f tangent, std::span<const FaceId> faces) {
    const float station = g.distance[p.support.face];
    const float reach = .42f * a.cranial.skull_radius;
    std::vector<FaceId> local;
    for (auto face : faces)
        if (std::abs(g.distance[face] - station) <= reach)
            local.push_back(face);
    return raised_section(a, local, p.position, tangent).edges;
}

PlumeEnvelope measure_plume(const SourceAnalysis &a, const GeodesicField &g, const Lane &lane,
                            std::span<const StreamSection> frames, std::span<const FaceId> faces,
                            bool retain_measured_cuts) {
    PlumeEnvelope plume;
    const auto n = lane.points.size();
    if (n < 3)
        return plume;
    std::vector<SectionEdges> cuts(n);
    std::vector<Vec2f> principal_line(n);
    float strength_max = 0.f;
    float angle = 0.f;
    for (std::size_t j = 0; j < n; ++j) {
        const auto &frame = frames[j].frame;
        auto &edges = cuts[j] = cut_plume_section(a, g, lane.points[j], frame.tangent, faces);
        // The doubled angle of the principal line has no sign ambiguity in
        // the transported basis. Its weight vanishes for round sections.
        Vec2f mean{};
        float mass = 0.f, xx = 0.f, yy = 0.f, xy = 0.f;
        for (const auto &edge : edges) {
            const float weight = .5f * length(edge[1] - edge[0]);
            for (const auto end : edge) {
                const auto q = frame.coordinates(end);
                mean.x += q.x * weight;
                mean.y += q.y * weight;
                xx += q.x * q.x * weight;
                yy += q.y * q.y * weight;
                xy += q.x * q.y * weight;
                mass += weight;
            }
        }
        if (mass <= 0.f)
            continue;
        const float diff = (xx - yy - (mean.x * mean.x - mean.y * mean.y) / mass) / mass;
        const float shear = 2.f * (xy - mean.x * mean.y / mass) / mass;
        principal_line[j] = {diff, shear};
        strength_max = std::max(strength_max, std::hypot(diff, shear));
    }
    if (strength_max <= 0.f)
        return plume;
    const auto first_shape = std::find_if(principal_line.begin(), principal_line.end(), [&](Vec2f q) {
        return std::hypot(q.x, q.y) > .012f * strength_max;
    });
    angle = .5f * std::atan2(first_shape->y, first_shape->x);
    plume.stations.resize(n);
    if (retain_measured_cuts)
        plume.measured.resize(n);
    std::vector<bool> measured(n);
    for (std::size_t j = 0; j < n; ++j) {
        const auto &frame = frames[j].frame;
        auto &section = plume.stations[j];
        section.tangent = frame.tangent;
        const auto &previous = principal_line[j ? j - 1 : j];
        const auto &current = principal_line[j];
        const auto &next = principal_line[std::min(j + 1, n - 1)];
        const Vec2f line{previous.x + 4.f * current.x + next.x, previous.y + 4.f * current.y + next.y};
        if (std::hypot(line.x, line.y) > .02f * strength_max) {
            const float measured_angle = .5f * std::atan2(line.y, line.x);
            const float change = std::remainder(measured_angle - angle, std::numbers::pi_v<float>);
            angle += std::clamp(change, -.32f, .32f);
        }
        section.axis = unit(frame.normal * std::cos(angle) + frame.binormal * std::sin(angle));
        if (j && dot(section.axis, plume.stations[j - 1].axis) <= 0.f) {
            const auto &last = plume.stations[j - 1];
            section.axis = transport_section(last.axis, last.tangent, section.tangent);
        }
        const auto normal = cross(section.tangent, section.axis);
        if (cuts[j].empty())
            continue;
        std::vector<std::array<Vec2f, 2>> projected;
        projected.reserve(cuts[j].size());
        section.left = INFINITY;
        section.right = -INFINITY;
        for (const auto &edge : cuts[j]) {
            auto &e = projected.emplace_back();
            for (int k = 0; k < 2; ++k) {
                e[k] = {dot(edge[k], section.axis), dot(edge[k], normal)};
                section.left = std::min(section.left, e[k].x);
                section.right = std::max(section.right, e[k].x);
            }
        }
        std::array<bool, PlumeSection::slices> has_depth{};
        std::uint32_t paired_depth_mask{};
        const float depth_epsilon = a.frame.canonical_mm(.05f);
        for (std::size_t k = 0; k < section.slices; ++k) {
            const float x = std::lerp(section.left, section.right, float(k) / float(section.slices - 1));
            float low = INFINITY, high = -INFINITY;
            std::array<float, 3> crossings{};
            std::size_t crossing_count = 0;
            auto record_crossing = [&](float y) {
                if (retain_measured_cuts && crossing_count < crossings.size() &&
                    std::none_of(crossings.begin(), crossings.begin() + crossing_count,
                                 [&](float previous) { return std::abs(previous - y) <= depth_epsilon; }))
                    crossings[crossing_count++] = y;
            };
            for (const auto &e : projected) {
                const auto &left = e[0].x <= e[1].x ? e[0] : e[1];
                const auto &right = e[0].x <= e[1].x ? e[1] : e[0];
                if (x < left.x || x > right.x)
                    continue;
                if (right.x - left.x < 1e-8f) {
                    low = std::min({low, left.y, right.y});
                    high = std::max({high, left.y, right.y});
                    record_crossing(left.y);
                    record_crossing(right.y);
                } else {
                    const auto y = std::lerp(left.y, right.y, (x - left.x) / (right.x - left.x));
                    low = std::min(low, y);
                    high = std::max(high, y);
                    record_crossing(y);
                }
            }
            if (low <= high) {
                section.depth[k] = {low, high};
                has_depth[k] = true;
                // Three or more distinct intersections can span a gap or a
                // neighboring lobe. The legacy extrema cannot certify that slice.
                if (crossing_count == 2)
                    paired_depth_mask |= std::uint32_t(1) << k;
            }
        }
        if (retain_measured_cuts) {
            auto &evidence = plume.measured[j];
            evidence.cut = section;
            evidence.lateral_observed = section.left < section.right;
            evidence.paired_depth_mask = paired_depth_mask;
        }
        // An open scan can have missing depth witnesses. Interpolate between
        // measured slices instead of pulling the fibers into the rail.
        std::size_t left = 0;
        for (std::size_t right = 1; right < section.slices; ++right) {
            if (!has_depth[right])
                continue;
            for (auto k = left + 1; k < right; ++k) {
                const float t = float(k - left) / float(right - left);
                section.depth[k] = {std::lerp(section.depth[left].x, section.depth[right].x, t),
                                    std::lerp(section.depth[left].y, section.depth[right].y, t)};
            }
            left = right;
        }
        measured[j] = true;
        plume.widest = std::max(plume.widest, section.right - section.left);
    }
    // Fair measured coordinates along the rail in the shared Bishop frame.
    // The distal end stays the measured edge, with no width floor or finish ramp.
    // A missing cut at an open end decays to the path endpoint.
    const auto raw = plume.stations;
    for (std::size_t j = 0; j < n; ++j) {
        auto &section = plume.stations[j];
        PlumeSection average{};
        float mass = 0.f;
        const auto first = j ? j - 1 : 0;
        const auto last = std::min(n - 1, j + 1);
        for (auto k = first; k <= last; ++k) {
            if (!measured[k])
                continue;
            if (k != j && (j == n - 1 || (measured[j] && k == n - 1) || dot(section.axis, raw[k].axis) < .90f))
                continue;
            const float w = k == j ? 4.f : 1.f;
            average.left += raw[k].left * w;
            average.right += raw[k].right * w;
            for (std::size_t i = 0; i < section.slices; ++i) {
                average.depth[i].x += raw[k].depth[i].x * w;
                average.depth[i].y += raw[k].depth[i].y * w;
            }
            mass += w;
        }
        if (mass > 0.f) {
            section.left = average.left / mass;
            section.right = average.right / mass;
            for (std::size_t k = 0; k < section.slices; ++k)
                section.depth[k] = {average.depth[k].x / mass, average.depth[k].y / mass};
        }
    }
    const auto &points = lane.points;
    const Arc arc(points);
    const auto apex = std::size_t(std::max_element(points.begin(), points.end(), [](const PathSample &p, const PathSample &q) {
        return p.position.z < q.position.z;
    }) - points.begin());
    const float full = arc.s.back();
    const float r = a.cranial.skull_radius;
    if (full > 0.f && full < 1.67f * r && apex >= 2 && apex + 1 < n) {
        const float peak = arc.s[apex];
        const auto before = arc.at(points, (peak - 12.f * a.frame.canonical_mm(1.f)) / full).position;
        const auto after = arc.at(points, (peak + 12.f * a.frame.canonical_mm(1.f)) / full).position;
        const auto top = points[apex].position;
        const float turn = dot(unit(top - before), unit(after - top));
        if (turn < .91f && peak > .57f * full && top.z - points.back().position.z > .052f * r)
            plume.taper_from = std::max(.26f, (peak - .32f * r) / full);
    }
    return plume;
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
    if (!aperture_zone(a, mid)) {
        const auto mm = a.frame.canonical_mm(1.f);
        const auto component = r.support.face >= 0 ? a.faces[r.support.face].component : invalid_id;
        return source_span_supported(a, l.position, r.position, 3.2f * mm + embedded, component);
    }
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
    const auto n = std::max(o.points_per_curve, std::min(100u, 1u + static_cast<unsigned>(
        std::ceil(arc.s.back() / (.053f * a.cranial.skull_radius)))));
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
            const auto outside = ray_cast(a.mesh, a.exterior_bvh, {back, y, it->z}, {1, 0, 0}, h.x - back - .055f * r);
            auto hit = ray_cast(a.mesh, a.exterior_bvh, {h.x - .14f * r, y, it->z}, {-1, 0, 0}, 2.6f * r);
            if (!hit || (std::abs(y - h.y) < .50f * r && outside && outside->normal.x < -.43f &&
                a.faces[outside->ref.face].component == a.faces[hit->ref.face].component &&
                hit->position.x - outside->position.x < .47f * r &&
                (run.empty() || !crosses_cavity(a, run.back().position, outside->position))))
                hit = outside;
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
        const auto station = [u](const Lane &lane) {
            return std::min(lane.points.size() - 2, std::size_t(u * float(lane.points.size() - 1)));
        };
        const auto i = station(a), j = station(b);
        const auto &pa = a.points[i];
        const auto &pb = b.points[j];
        const auto ta = unit(a.points[i + 1].position - pa.position);
        const auto tb = unit(b.points[j + 1].position - pb.position);
        if (dot(ta, tb) < .70f || dot(pa.outward, pb.outward) < .55f)
            return INFINITY;
        worst = std::max(worst, length(pa.position - pb.position));
        if (worst > reach)
            return INFINITY;
    }
    return worst;
}

bool cavity_clear(const SourceAnalysis &a, Vec3f from, Vec3f to) {
    if (crosses_cavity(a, from, to) || open_barrier_crossed(a, from, to))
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
        if (near_scalp(a.scalp, p, 6.5f * mm))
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

// A skin-tight scalp can sit farther below the source shell than the Auto cap.
// This is a search bound only: the landing still needs a clear supported route.
constexpr float authored_loft_min_scene_mm = 12.f;

std::optional<ScalpPin> local_scalp_pin(const SourceAnalysis &a, const PathSample &front, Vec3f inset) {
    const auto pin = region_pin(a, front.position,
        (a.scalp.is_explicit ? authored_roof_reach : .45f) * a.cranial.skull_radius, front.outward);
    if (!pin)
        return {};
    const auto root = scalp_pin_position(a.scalp, *pin);
    const auto delta = front.position - root;
    const auto distance = length(delta);
    // The buried stem can run through overlapping hair sheets. Its chord
    // still has to leave the scalp on the outside and clear the cavity wall.
    if (distance <= 1.18f * a.cranial.skull_radius && dot(delta, scalp_normal(a, *pin)) >= .14f * distance &&
        cavity_clear(a, root, inset) && scalp_approach_supported(a, root, front.position))
        return pin;
    auto entry = front;
    entry.position = inset;
    return a.scalp.is_explicit && authored_root_entry_supported(a, *pin, entry) ? pin : std::nullopt;
}

ScalpRoute scalp_route(const SourceAnalysis &a, const GeodesicField &g, PathSample front, bool stem = false,
                       bool shallow = false, bool allow_raised_entry = false) {
    const float r = a.cranial.skull_radius, mm = a.frame.canonical_mm(1);
    auto face = front.support.face;
    if (!active(a, face))
        return {};
    auto route_point = [&](const PathSample &p) {
        return shallow ? p.position - p.outward * (.12f * mm) : inset_core(a, p);
    };
    const auto inset = route_point(front);
    const auto stem_landing = [&](const ScalpPin &pin, PathSample entry, Vec3f inset_position) {
        if (!stem || length(scalp_pin_position(a.scalp, pin) - entry.position) < .19f * r)
            return true;
        entry.position = inset_position;
        return a.scalp.is_explicit && authored_root_entry_supported(a, pin, entry);
    };
    if (const auto pin = local_scalp_pin(a, front, inset); pin && stem_landing(*pin, front, inset))
        return {*pin, {scalp_pin_position(a.scalp, *pin), inset}, front.support};
    // A raised lock's side-wall normal need not match the scalp normal.
    // Retry the measured stem seat with the same corridor used by stem detection.
    if (stem && allow_raised_entry && a.scalp.is_explicit) {
        if (const auto pin = region_pin(a, front.position, authored_roof_reach * r);
            pin && authored_root_entry_supported(a, *pin, front))
            return {*pin, {scalp_pin_position(a.scalp, *pin), inset}, front.support};
    }
    std::vector<Vec3f> core{inset};
    auto shell_entry = front.support;
    std::optional<ScalpPin> local_landing;
    bool bridged_lining = false;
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
            const auto end = route_point(to);
            auto add = [&](Vec3f p, SurfaceRef ref) {
                if (length(p - core.back()) > .12f * mm) {
                    core.push_back(p);
                    shell_entry = ref;
                }
            };
            auto supported = [&](Vec3f p, Vec3f q) {
                return scalp_approach_supported(a, p, q);
            };
            if (supported(core.back(), end)) {
                add(end, to.support);
                return true;
            }
            if (right - left > 1) {
                const auto middle = left + (right - left) / 2;
                return self(self, left, middle) && self(self, middle, right);
            }
            auto shallow_from = from.position - from.outward * (.13f * mm);
            auto shallow_to = to.position - to.outward * (.13f * mm);
            const bool shallow_start = supported(core.back(), shallow_from);
            if (shallow_start && supported(shallow_from, shallow_to)) {
                add(shallow_from, from.support);
                add(shallow_to, to.support);
                return true;
            }
            const auto &tri = a.mesh.triangles[from.support.face];
            for (int k = 0; k < 3; ++k) {
                const auto edge = a.topology.twin[3 * std::size_t(from.support.face) + k];
                if (edge < 0 || edge / 3 != to.support.face)
                    continue;
                const auto hinge = mix(a.mesh.vertices[tri[(k + 1) % 3]], a.mesh.vertices[tri[(k + 2) % 3]], .5f);
                const auto q = hinge - unit(from.outward + to.outward) * (.13f * mm);
                if (shallow_start && supported(shallow_from, q) && supported(q, shallow_to)) {
                    add(shallow_from, from.support);
                    add(q, from.support);
                    add(shallow_to, to.support);
                    return true;
                }
            }
            for (const auto &target : {end, shallow_to}) {
                const auto bypass = core_bypass(a, core.back(), target, from.outward);
                if (bypass && supported(core.back(), *bypass) && supported(*bypass, target)) {
                    add(*bypass, from.support);
                    add(target, to.support);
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
            if (terminal || length(p.position - previous) >= (shallow ? .031f : .065f) * r) {
                const auto x = route_point(p);
                if (!inside_segment(a, core.back(), x) && section.size() > 2) {
                    const auto near = route_point(section[section.size() - 2]);
                    if (length(near - core.back()) > .18f * mm && scalp_approach_supported(a, core.back(), near) &&
                        scalp_approach_supported(a, near, x)) {
                        core.push_back(near);
                        shell_entry = section[section.size() - 2].support;
                        if (length(x - near) > .12f * mm) {
                            core.push_back(x);
                            shell_entry = p.support;
                        }
                    } else if (!append(append, 0, section.size() - 1)) {
                        break;
                    }
                } else if (!append(append, 0, section.size() - 1)) {
                    break;
                }
                local_landing = local_scalp_pin(a, p, core.back());
                if (local_landing && stem_landing(*local_landing, p, core.back())) {
                    if (a.scalp.is_explicit && !scalp_approach_supported(a, scalp_pin_position(a.scalp, *local_landing), core.back())) {
                        auto entry = p;
                        entry.position = core.back();
                        bridged_lining = authored_root_entry_supported(a, *local_landing, entry);
                    }
                    break;
                }
                local_landing.reset();
                section.assign(1, p);
                previous = p.position;
            }
        }
    }
    if (stem && !local_landing)
        return {};
    const float fallback_reach = a.scalp.is_explicit ? authored_roof_reach * r : (connected ? .42f : .36f) * r;
    auto pin = local_landing ? local_landing : region_pin(a, core.back(), fallback_reach);
    if (!pin)
        return {};
    auto root = scalp_pin_position(a.scalp, *pin);
    const float max_fallback_gap = a.scalp.is_explicit ? authored_roof_reach * r : (connected ? .58f : .48f) * r;
    // Disconnected P2 hair strips/waves may sit up to 0.48*r outside the scalp cap.
    if (!local_landing && length(root - core.back()) > max_fallback_gap)
        return {};
    if (!bridged_lining && a.scalp.is_explicit && !scalp_approach_supported(a, root, core.back())) {
        auto terminal_entry = sample(a, {face, center_bary});
        terminal_entry.position = core.back();
        bridged_lining = authored_root_entry_supported(a, *pin, terminal_entry);
    }
    if (bridged_lining) {
        // The terminal sample is the only exception. Keep the measured rail
        // assembled above, including its strict checks between shell stations.
        core.push_back(root);
        std::reverse(core.begin(), core.end());
        return {*pin, std::move(core), shell_entry};
    }
    if (!scalp_approach_supported(a, root, core.back())) {
        if (stem)
            return {};
        bool bridged = false;
        if (const auto wp = core_bypass(a, root, core.back(), front.outward);
            wp && scalp_approach_supported(a, root, *wp) && scalp_approach_supported(a, *wp, core.back())) {
            if (length(*wp - core.back()) > .18f * mm)
                core.push_back(*wp);
            bridged = true;
        }
        if (!bridged) {
            const float sy = std::copysign(1.f, core.back().y - a.cranial.head_center.y);
            for (Vec3f lift : {Vec3f{0, 0, .18f * r}, Vec3f{-.10f * r, 0, .24f * r},
                               Vec3f{-.14f * r, .16f * r * sy, .16f * r}, Vec3f{0, .20f * r * sy, .14f * r}}) {
                const auto alt_pin = region_pin(a, core.back() + lift, .30f * r, {}, &*pin);
                if (!alt_pin)
                    continue;
                const auto alt_root = scalp_pin_position(a.scalp, *alt_pin);
                if (length(alt_root - core.back()) > .68f * r)
                    continue;
                if (scalp_approach_supported(a, alt_root, core.back())) {
                    pin = alt_pin;
                    root = alt_root;
                    bridged = true;
                    break;
                }
                const auto mid_arch = mix(alt_root, core.back(), .5f) + lift * .45f;
                if (scalp_approach_supported(a, alt_root, mid_arch) && scalp_approach_supported(a, mid_arch, core.back())) {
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
            if (length(core[j] - core[i]) > .19f * r || !inside_segment(a, core[i], core[j]) ||
                !scalp_approach_supported(a, core[i], core[j]))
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
                inside_segment(a, q, reduced[j + 1]) && scalp_approach_supported(a, reduced[j - 1], q) &&
                scalp_approach_supported(a, q, reduced[j + 1]))
                reduced[j] = q;
        }
    }
    auto faired = reduced;
    fair_core(a, faired);
    auto supported = [&](const std::vector<Vec3f> &path) {
        for (std::size_t j = 1; j < path.size(); ++j)
            if (!scalp_approach_supported(a, path[j - 1], path[j]))
                return false;
        return true;
    };
    if (!supported(faired)) {
        if (!supported(reduced))
            return {};
        return {*pin, std::move(reduced), shell_entry};
    }
    return {*pin, std::move(faired), shell_entry};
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
        direction = radial + cross(Vec3f{0.f, 0.f, 1.f}, radial) * .24f;
    } else {
        const float side = std::copysign(1.f, part.distance(p));
        direction = {-.23f - side * part.slope, side, 0.f};
    }
    return unit(direction - n * dot(direction, n));
}

// Repair the span in place by adding projected stations. This avoids moving
// a whole bank of lateral/weave points to the nearest sheet of a spiral.
bool append_surface(const SourceAnalysis &a, const DraftPoint &left, const DraftPoint &right,
                    unsigned remaining, std::vector<DraftPoint> &out) {
    if (length(right.sample.position - left.sample.position) < 1e-8f)
        return true;
    const float mm = a.frame.canonical_mm(1);
    if (supported_chord(a, left.sample, right.sample, .35f * mm)) {
        out.push_back(right);
        return true;
    }
    if (!remaining || right.sample.support.face < 0)
        return false;
    auto mid = blend(left.sample, right.sample, .5f);
    const SurfaceFilter filter{mid.outward, .45f, a.faces[right.sample.support.face].component};
    auto projection = nearest_exterior(a, mid.position, 5 * mm, filter);
    if (!projection)
        return false;
    mid = {projection->position, projection->normal, projection->ref};
    DraftPoint p{mid, std::lerp(left.radius, right.radius, .5f),
                 std::lerp(left.volume_depth, right.volume_depth, .5f)};
    if (length(p.sample.position - left.sample.position) < .06f * mm ||
        length(p.sample.position - right.sample.position) < .06f * mm)
        return false;
    return append_surface(a, left, p, remaining - 1, out) && append_surface(a, p, right, remaining - 1, out);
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
    return g.distance[p.support.face];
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
        if (l.points.empty() || l.raised_region >= 0)
            continue;
        auto front = rail_progress(a, g, l.points.front());
        auto back = rail_progress(a, g, l.points.back());
        if (front - back > .28f * r &&
            allows_ascending_tip(a, f, l.feature, l.points[l.points.size() / 2].position) &&
            kind(f, l.feature) != FeatureKind::ahoge) {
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
            if (rail.points.empty() || rail.raised_region >= 0)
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
                                if (rail.component != other.component || rail.posterior != other.posterior ||
                                    (side && okind != lkind && accent(okind)))
                                    continue;
                                const auto new_arc = (extent[index][side] - extent[i][side]) * (side ? 1.f : -1.f);
                                if (new_arc < .11f * r || (side && j + 3 >= other.points.size()) || (!side && j < 3))
                                    continue;
                                const auto &q = other.points[j];
                                const auto delta = q.position - p.position;
                                const float distance = length(delta);
                                if (distance > (side ? std::min(reach, 5.f * mm) : reach) || distance < .09f * mm ||
                                    dot(delta, direction) < -.21f * distance ||
                                    dot(p.outward, q.outward) < .30f)
                                    continue;
                                const auto advance = (rail_progress(a, g, q) - extent[i][side]) * (side ? 1.f : -1.f);
                                // Two turns of a hook can overlap in height. Continue only
                                // from the corresponding intrinsic station on the lock.
                                if (advance < -.075f * r || advance > std::max(.10f * r, 2.1f * distance))
                                    continue;
                                const auto outgoing = rail_direction(other, j) * (side ? 1.f : -1.f);
                                const float flow = dot(direction, outgoing);
                                const float forward = side ? .62f : .08f;
                                if (flow < (side ? .87f : .62f) || dot(outgoing, delta) < forward * distance ||
                                    dot(delta, direction) < forward * distance)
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
    const auto limits = exterior_lane_limits(a);
    const auto &shell = a.exterior_bvh.nodes.front().bounds;
    // Reserve the root approach before attaching remote fragments. A chain
    // that already spans the coat can still be rooted in its own lock.
    const float rail_budget = std::min(1.46f * (shell.max.z - shell.min.z), 1160.f * mm);
    parallel_ranges(lanes.size(), o.thread_count, 16, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            if (lanes[i].points.empty())
                continue;
            std::vector<PathSample> before, after;
            const auto &own_path = lanes[i].points;
            float used = 0.f;
            for (std::size_t j = 1; j < own_path.size(); ++j)
                used += length(own_path[j].position - own_path[j-1].position);
            for (int side = 0; side < 2; ++side) {
                auto &out = side ? after : before;
                auto row = i;
                auto progress = extent[i][side];
                for (int hop = 0; hop < (side ? 1 : 8); ++hop) {
                    const auto link = joins[row][side];
                    if (!std::isfinite(link.score) || link.rail == i)
                        break;
                    const auto &p = lanes[link.rail].points;
                    const auto sign = side ? 1.f : -1.f;
                    const auto end = side ? p.size() : 0;
                    const auto n = side ? end - link.station : link.station + 1;
                    auto furthest = sign * progress;
                    const auto &current = lanes[row].points;
                    auto previous = side ? current.back().position : current.front().position;
                    float addition = 0.f;
                    bool repeated = false;
                    for (std::size_t j = 0; j < n; ++j) {
                        const auto k = side ? link.station + j : link.station - j;
                        addition += length(p[k].position - previous);
                        previous = p[k].position;
                        if (used + addition > rail_budget) {
                            repeated = true;
                            break;
                        }
                        const auto station = sign * rail_progress(a, g, p[k]);
                        if (station + .25f * r < furthest) {
                            repeated = true;
                            break;
                        }
                        furthest = std::max(furthest, station);
                    }
                    if (repeated)
                        break;
                    used += addition;
                    progress = sign * furthest;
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
            if (!allows_ascending_tip(a, f, own.feature, own.points[own.points.size() / 2].position)) {
                const auto range = exterior_lane_range(limits, std::span<const PathSample>(path));
                path.resize(range.first + range.count);
                path.erase(path.begin(), path.begin() + range.first);
                if (range.reverse)
                    std::reverse(path.begin(), path.end());
            }
            whole[i] = prepare_lane(a, path, own.feature, own.component, own.posterior, o);
        }
    });
    for (std::size_t i = 0; i < lanes.size(); ++i)
        if (!whole[i].points.empty())
            lanes[i] = std::move(whole[i]);
}
} // namespace

#if defined(MTG_BUILD_CARDS_V2) && !defined(__EMSCRIPTEN__)
void extend_card_flow_potential(StructuralAnalysis &analysis) {
    const auto &source = analysis.source;
    auto &field = analysis.field;
    // The attachment forest includes supported transitions past the flow
    // segmentation cuts. Extend the scalar orientation to those faces.
    std::vector<FaceId> prefix;
    for (FaceId face = 0; face < FaceId(field.distance.size()); ++face) {
        if (std::isfinite(field.distance[face]) || field.upstream[face] < 0)
            continue;
        auto cursor = face;
        prefix.clear();
        while (!std::isfinite(field.distance[cursor]) && field.upstream[cursor] >= 0 &&
               field.upstream[cursor] != cursor) {
            prefix.push_back(cursor);
            cursor = field.upstream[cursor];
        }
        if (!std::isfinite(field.distance[cursor]))
            continue;
        auto center = position(source, {cursor, center_bary});
        for (auto i = prefix.rbegin(); i != prefix.rend(); ++i) {
            const auto next = *i;
            const auto point = position(source, {next, center_bary});
            field.distance[next] = field.distance[cursor] + length(point - center);
            cursor = next;
            center = point;
        }
    }
}

std::vector<Vec3f> card_directed_field(const StructuralAnalysis &analysis, const SolveOptions &options) {
    auto field = directed_field(analysis.source, analysis.flow, analysis.field, options);
    const auto &source = analysis.source;
    const auto &braids = analysis.flow.braids;
    std::vector<Vec3f> braid_axis(braids.sections.size());
    for (const auto &link : braids.links) {
        if (link.kind == BraidSectionLinkKind::counter_winding_pair)
            continue;
        const auto along = unit(braids.sections[link.to].center - braids.sections[link.from].center);
        braid_axis[link.to] = braid_axis[link.to] + along;
        braid_axis[link.from] = braid_axis[link.from] + along;
    }
    for (std::size_t i = 0; i < field.size(); ++i) {
        const auto refined = analysis.flow.flow[i].tangent_axis;
        if (dot(refined, field[i]) > .5f)
            field[i] = unit(mix(field[i], refined, .65f));
        const auto upstream = analysis.field.upstream[i];
        if (upstream < 0 || upstream == FaceId(i) || analysis.flow.feature_by_face[i] < 0)
            continue;
        const auto point = position(source, {FaceId(i), center_bary});
        const auto prior = position(source, {upstream, center_bary});
        const auto guide = unit(tangent(point - prior, source.faces[i].normal));
        const auto height = point.z - source.cranial.head_center.z;
        if (height < -.38f * source.cranial.skull_radius && std::abs(dot(guide, field[i])) > .55f &&
            length(point - prior) < .12f * source.cranial.skull_radius && dot(guide, field[i]) < 0.f)
            field[i] = field[i] * -1.f;
        const auto band = braids.section_by_face.empty() ? invalid_id : braids.section_by_face[i];
        if (band >= 0) {
            const auto axial = tangent(unit(braid_axis[band]), source.faces[i].normal);
            if (length(axial) > .48f) {
                const auto direction = unit(axial);
                const auto oriented = dot(direction, field[i]) < 0.f ? field[i] * -1.f : field[i];
                field[i] = unit(mix(oriented, direction, .59f));
            }
        }
    }
    return field;
}

bool route_card_rail(const StructuralAnalysis &analysis, CardFlowRail &rail) {
    if (rail.lane.points.size() < 2 || rail.lane.feature < 0 ||
        std::size_t(rail.lane.feature) >= analysis.flow.features.size())
        return false;
    if (rail.route.core.empty())
        rail.route = scalp_route(analysis.source, analysis.field, rail.lane.points.front(), false, true, false);
    rail.frames = stream_sections(rail.lane);
    return !rail.route.core.empty() && rail.route.shell_entry.face >= 0 &&
           rail.frames.size() == rail.lane.points.size();
}

static std::optional<CardFlowRail> trace_card_flow_impl(const StructuralAnalysis &analysis, std::span<const Vec3f> field,
    SurfaceRef seed, bool origin, std::span<const FaceId> raised_faces, const SculptedCardTip *sculpted) {
    const auto &a = analysis.source;
    const auto &f = analysis.flow;
    const auto &g = analysis.field;
    if (seed.face < 0 || f.feature_by_face[seed.face] < 0 || !std::isfinite(g.distance[seed.face]) ||
        length(field[seed.face]) < .5f)
        return {};
    const float radius = a.cranial.skull_radius;
    const auto type = kind(f, f.feature_by_face[seed.face]);
    const auto origin_relative = position(a, seed) - a.cranial.head_center;
    const bool axial = !f.has_updo_bun && type != FeatureKind::ahoge && type != FeatureKind::drill &&
                       origin_relative.z > -.45f * radius;
    const bool at_origin = origin && (!a.parting.split() ||
        std::abs(a.parting.distance(position(a, seed))) < a.frame.canonical_mm(.7f));
    const auto back = at_origin ? std::vector{sample(a, seed)} : trace_arm(a, f, g, field, seed, -1, 12.f * radius, axial, true);
    const auto ahead = sculpted ? std::vector{sample(a, sculpted->apex)} :
        trace_arm(a, f, g, field, seed, 1, 12.f * radius, axial, true);
    CardFlowRail result;
    auto &points = result.lane.points;
    points.reserve(back.size() + ahead.size() - 1);
    points.insert(points.end(), back.rbegin(), back.rend());
    points.insert(points.end(), ahead.begin() + 1, ahead.end());
    if (sculpted) {
        const auto &apex = ahead.front();
        points.pop_back(); // The integration began infinitesimally inside the incident face.
        const float step = a.frame.canonical_mm(.85f);
        while (points.size() > 1 && length(points.back().position - apex.position) < step)
            points.pop_back();
        if (points.empty() || dot(unit(apex.position - points.back().position), sculpted->direction) < -.12f)
            return {};
        points.push_back(apex);
    }
    if (points.size() < 5)
        return {};

    const auto root = points.front();
    const auto tip = points.back();
    const auto root_distance = g.distance[root.support.face];
    const auto tip_distance = g.distance[tip.support.face];
    const auto region = raised_region(a, f, seed.face);
    result.stem = type == FeatureKind::ahoge || region >= 0;
    const float extent = Arc(points).s.back();
    if (extent < (sculpted && sculpted->braid_lobe ? .065f : result.stem ? .13f : .24f) * radius ||
        (!sculpted && !result.stem && tip_distance < root_distance + .10f * radius && origin_relative.z > -.6f * radius))
        return {};
    // Reject crown dead ends and return strokes. An elevated stem is measured
    // as a separate feature and is allowed to terminate above the crown.
    const auto end = tip.position - a.cranial.head_center;
    if (!result.stem && end.z > .58f * radius && std::hypot(end.x, end.y) < 1.04f * radius &&
        g.distance[tip.support.face] < .65f * radius)
        return {};
    result.route = scalp_route(a, g, root, result.stem, true, region >= 0);
    if (result.route.core.empty())
        return {};
    result.lane.feature = f.feature_by_face[seed.face];
    const auto &braid_sections = f.braids.section_by_face;
    if (!braid_sections.empty() && std::ranges::any_of(points, [&](const auto &p) {
            return braid_sections[p.support.face] >= 0 && kind(f, f.feature_by_face[p.support.face]) == FeatureKind::braid_lobe;
        })) {
        const auto it = std::ranges::find_if(points, [&](const auto &p) {
            return kind(f, f.feature_by_face[p.support.face]) == FeatureKind::braid_lobe;
        });
        result.lane.feature = f.feature_by_face[it->support.face];
    }
    result.lane.component = a.faces[seed.face].component;
    result.lane.raised_region = region;
    // Preserve measured hinge samples and the exact endpoints while bounding the rig size.
    if (points.size() > 64) {
        std::vector<PathSample> stations;
        stations.reserve(64);
        for (std::size_t i = 0; i < 64; ++i)
            stations.push_back(points[i * (points.size() - 1) / 63]);
        points = std::move(stations);
    }
    result.frames = stream_sections(result.lane);
    // Lay the blades in the measured tangent plane. Parallel transport alone
    // accumulates roll around a curl and can turn a wide card edge-on.
    for (std::size_t i = 0; i < result.frames.size(); ++i) {
        auto &section = result.frames[i];
        const auto t = section.frame.tangent;
        auto outward = points[i].outward * 2.f;
        if (i > 0)
            outward = outward + points[i - 1].outward;
        if (i + 1 < points.size())
            outward = outward + points[i + 1].outward;
        const auto normal = unit(tangent(outward, t));
        if (length(normal) > .5f)
            section.frame = {normal, unit(cross(t, normal)), t};
    }
    if (!raised_faces.empty())
        result.cuts = measure_plume(a, g, result.lane, result.frames, raised_faces, true).measured;
    return result;
}

std::optional<CardFlowRail> trace_card_flow(const StructuralAnalysis &analysis, std::span<const Vec3f> field,
    SurfaceRef seed, bool origin, std::span<const FaceId> raised_faces) {
    return trace_card_flow_impl(analysis, field, seed, origin, raised_faces, nullptr);
}

std::optional<CardFlowRail> trace_sculpted_card_tip(const StructuralAnalysis &analysis, std::span<const Vec3f> field,
    const SculptedCardTip &tip, std::span<const FaceId> raised_faces) {
    auto seed = tip.apex;
    seed.barycentric = mix(seed.barycentric, center_bary, .015f);
    return trace_card_flow_impl(analysis, field, seed, false, raised_faces, &tip);
}
#endif

StructuralLockSet build_structural_locks(const StructuralAnalysis &analysis, const SolveOptions &o,
                                         std::uint32_t lock_limit, bool retain_measured_cuts) {
    const auto &[a, f, g, traces] = analysis;
    StructuralLockSet locks;
    auto &lanes = locks.lanes;
    lanes.resize(traces.paths.size());
    parallel_ranges(lanes.size(), o.thread_count, 20, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            const auto &route = traces.paths[i];
            auto raw = std::span(traces.samples).subspan(route.samples.first, route.samples.count);
            lanes[i] = prepare_lane(a, raw, route.feature, route.component, false, o);
            lanes[i].raised_region = route.raised_region;
        }
    });
    auto undercoat = posterior_columns(a, f, o);
    fill_posterior_lobes(a, f, o, lanes, undercoat);
    lanes.insert(lanes.end(), std::make_move_iterator(undercoat.begin()), std::make_move_iterator(undercoat.end()));
    extend_rails(a, f, g, o, lanes);
    auto &scalp_routes = locks.scalp_routes;
    auto &stem_lanes = locks.stem_lanes;
    scalp_routes.resize(lanes.size());
    stem_lanes.resize(lanes.size());
    parallel_ranges(lanes.size(), o.thread_count, 16, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            const auto &lane = lanes[i];
            if (lane.points.empty())
                continue;
            stem_lanes[i] = lane.raised_region >= 0 || kind(f, lane.feature) == FeatureKind::ahoge ||
                std::any_of(lane.points.begin(), lane.points.end(),
                    [&](const PathSample &q) { return lifted_crown(a, q.position); });
            auto &route = scalp_routes[i];
            const bool raised_entry = lane.raised_region >= 0;
            route = scalp_route(a, g, lane.points.front(), stem_lanes[i], false, raised_entry);
            if (route.core.empty())
                route = scalp_route(a, g, lane.points.front(), stem_lanes[i], true, raised_entry);
        }
    });
    const auto join_reach = .26f * a.cranial.skull_radius;
    const auto join_inverse = 1.f / join_reach;
    std::unordered_multimap<Cell, std::size_t, CellHash> rooted;
    for (std::size_t i = 0; i < lanes.size(); ++i)
        if (!scalp_routes[i].core.empty())
            rooted.emplace(cell_at(lanes[i].points.front().position, join_inverse), i);
    parallel_ranges(lanes.size(), o.thread_count, 24, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            const auto &lane = lanes[i];
            auto &route = scalp_routes[i];
            if (lane.points.empty() || !route.core.empty() || stem_lanes[i])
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
                            if (other.raised_region >= 0 || lane.component != other.component ||
                                dot(front.outward, other.points.front().outward) < .50f ||
                                dot(unit(lane.points[1].position - front.position),
                                    unit(other.points[1].position - other.points.front().position)) < .50f)
                                continue;
                            if (aperture_zone(a, mix(front.position, other.points.front().position, .5f)) &&
                                (front.position.y - a.cranial.head_center.y) *
                                        (other.points.front().position.y - a.cranial.head_center.y) < 0.f &&
                                std::abs(front.position.y - other.points.front().position.y) > .14f * a.cranial.skull_radius)
                                continue;
                            const auto there = scalp_routes[k].core.back();
                            const float distance = length(here - there);
                            const bool ok_seg = inside_segment(a, there, here) ||
                                (distance <= a.frame.canonical_mm(14) && scalp_approach_supported(a, there, here));
                            if (std::pair{distance, k} < std::pair{best, donor} && ok_seg) {
                                donor = k;
                                best = distance;
                            }
                        }
                    }
            if (donor < lanes.size()) {
                route = scalp_routes[donor];
                if (best > a.frame.canonical_mm(.12f))
                    route.core.push_back(here);
                fair_core(a, route.core);
            }
        }
    });
    auto &representative = locks.representative;
    auto &eligible = locks.eligible;
    std::unordered_multimap<Cell, StructuralLockId, CellHash> nearby;
    const float reach = std::min(a.frame.canonical_mm(8), .115f * a.cranial.skull_radius);
    const float inverse = 1.f / reach;
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        auto &lane = lanes[i];
        if (scalp_routes[i].core.empty())
            continue;
        const auto c = cell_at(lane.points[lane.points.size() / 2].position, inverse);
        float best = INFINITY;
        for (int z = -1; z <= 1; ++z)
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x) {
                    auto [it, end] = nearby.equal_range({c.x + x, c.y + y, c.z + z});
                    for (; it != end; ++it) {
                        const auto id = it->second;
                        const auto &other = lanes[representative[id]];
                        if (lane.raised_region != other.raised_region)
                            continue;
                        const auto score = lock_score(lane, other, reach);
                        if (score < best) {
                            best = score;
                            lane.structural_lock_id = id;
                        }
                    }
                }
        if (lane.structural_lock_id < 0) {
            if (representative.size() >= lock_limit)
                continue;
            lane.structural_lock_id = StructuralLockId(representative.size());
            representative.push_back(i);
            nearby.emplace(c, lane.structural_lock_id);
        }
        eligible.push_back(i);
    }
    if (representative.empty())
        throw SolveError(MTG_NO_GROOM, a.scalp.is_explicit ? "Explicit scalp has no supported hair lanes"
                                                            : "No supported lanes on the hair exterior");

    std::vector<std::vector<FaceId>> plume_faces(f.raised_stems.size());
    for (FaceId id = 0; id < FaceId(a.faces.size()); ++id) {
        const auto region = raised_region(a, f, id);
        if (active(a, id) && region >= 0 && std::isfinite(g.distance[id]))
            plume_faces[region].push_back(id);
    }
    locks.sections.resize(lanes.size());
    locks.plumes.resize(lanes.size());
    parallel_ranges(lanes.size(), o.thread_count, 16, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            locks.sections[i] = stream_sections(lanes[i]);
            const auto region = lanes[i].raised_region;
            if (region >= 0)
                locks.plumes[i] = measure_plume(a, g, lanes[i], locks.sections[i], plume_faces[region], retain_measured_cuts);
        }
    });
    return locks;
}

GroomDraft synthesize_clumps(const StructuralAnalysis &analysis, const SolveOptions &o,
                             StructuralLockSet &locks, MtgSolveStats &stats, CardWitnesses *card_witnesses) {
    const auto &a = analysis.source;
    const auto &f = analysis.flow;
    const auto &lanes = locks.lanes;
    const auto &stem_lanes = locks.stem_lanes;
    const auto &sections = locks.sections;
    const auto &plumes = locks.plumes;
    const auto &representative = locks.representative;
    const auto &eligible = locks.eligible;
    const auto budget = o.render_budget();
    GroomDraft draft;
    draft.scalp_routes = std::move(locks.scalp_routes);
    draft.guide_curve_count = std::uint32_t(representative.size());
    const auto reserve = std::min(budget / 5u, budget - draft.guide_curve_count);
    // Some area samples do not admit a continuous, supported launch. Keep
    // spare candidates on either side of these cuts, then thin after fitting.
    const auto nominal = budget - reserve;
    const auto render_count = nominal + (a.parting.split() ? nominal * 9u / 10u : nominal / 3u);
    const auto count = std::uint64_t(render_count) + draft.guide_curve_count;
    draft.curves.resize(std::size_t(count));

    if (card_witnesses) {
        card_witnesses->resize(lanes.size());
        parallel_ranges(lanes.size(), o.thread_count, 16, [&](auto first, auto last) {
            for (auto i = first; i < last; ++i) {
                auto &witnesses = (*card_witnesses)[i];
                const auto &stations = plumes[i].stations;
                witnesses.reserve(stations.size());
                for (std::size_t j = 0; j < stations.size(); ++j) {
                    const auto &section = stations[j];
                    const auto middle = section.depth[PlumeSection::slices / 2];
                    witnesses.push_back({lanes[i].points[j], section.axis, section.tangent,
                                         section.left, section.right, middle.y - middle.x, section.depth,
                                         lanes[i].raised_region});
                }
            }
        });
    }
    std::vector<double> cumulative;
    double total = 0;
    for (auto index : eligible) {
        const auto &lane = lanes[index];
        // Local lanes retain their area allocation even when several share a lock.
        const float arc = Arc(lane.points).s.back() / a.cranial.skull_radius;
        const auto ltype = kind(f, lane.feature);
        const double updo_boost =
            (f.has_updo_bun && (ltype == FeatureKind::sheet || ltype == FeatureKind::posterior)) ? 1.45 : 1.0;
        const float axial_weight = lane.raised_region >= 0 ?
            25.f * std::clamp(plumes[index].widest / a.frame.canonical_mm(4.f), 1.f, 5.5f) : 1.f;
        total += (lane.posterior ? 3.4 : std::clamp(.80f + .42f * arc, .92f, 1.46f)) * updo_boost * axial_weight;
        cumulative.push_back(total);
    }
    std::vector<std::size_t> lane_by_curve, allocation_by_curve;
    lane_by_curve.reserve(draft.curves.size());
    allocation_by_curve.reserve(draft.curves.size());
    std::size_t point_count = 0;
    for (std::size_t row = 0; row < draft.curves.size(); ++row) {
        const bool guide = row < draft.guide_curve_count;
        const auto k = guide ? row : row - draft.guide_curve_count;
        const double q = (double(k) + .5) / render_count;
        const auto allocation = guide ? 0 : std::size_t(
            std::lower_bound(cumulative.begin(), cumulative.end(), q * total) - cumulative.begin());
        const auto lane_row = guide ? representative[k] : eligible[allocation];
        allocation_by_curve.push_back(allocation);
        const auto length = lanes[lane_row].points.size();
        if (point_count + length > INT32_MAX)
            throw SolveError(MTG_LIMIT_EXCEEDED, "Requested groom exceeds Blender's point domain");
        lane_by_curve.push_back(lane_row);
        draft.curves[row].points = {std::uint32_t(point_count), std::uint32_t(length)};
        point_count += length;
    }
    draft.points.resize(point_count);
    const float mm = a.frame.canonical_mm(1);
    parallel_ranges(draft.curves.size(), o.thread_count, 48, [&](auto first, auto last) {
        for (auto row = first; row < last; ++row) {
            const bool guide = row < draft.guide_curve_count;
            const auto lane_row = lane_by_curve[row];
            const auto &lane = lanes[lane_row];
            const auto &plume_envelope = plumes[lane_row];
            const auto &plume = plume_envelope.stations;
            const auto type = kind(f, lane.feature);
            const bool lateral = type == FeatureKind::cheek_petal;
            auto &c = draft.curves[row];
            c.kind = guide ? CurveKind::macro_guide : lane.posterior ? CurveKind::posterior_undercoat
                                  : lateral ? CurveKind::lateral_fill : CurveKind::fiber;
            c.guide_curve_index = c.lock_id = lane.structural_lock_id;
            c.feature = lane.feature;
            c.source_component = lane.component;
            c.foreground_tier = type == FeatureKind::bang ? MTG_TIER_FRINGE : lateral ? MTG_TIER_CHEEK : MTG_TIER_BODY;
            if (type == FeatureKind::braid_lobe) {
                c.braid_bundle = lane.feature;
                c.updo_region = MTG_UPDO_PLAIT;
            } else if (type == FeatureKind::updo_coil) {
                c.updo_region = MTG_UPDO_COIL;
            } else if (f.has_updo_bun && (type == FeatureKind::sheet || type == FeatureKind::posterior)) {
                if (allows_ascending_tip(a, f, lane.feature, lane.points[lane.points.size() / 2].position))
                    c.updo_region = MTG_UPDO_CAP;
            }
            const auto seed = hash32(o.seed ^ std::uint32_t(row));
            auto rand = [&](unsigned j) { return random01(seed + j); };
            const float roll = rand(0);
            c.layer = lane.posterior ? MTG_LAYER_UNDERCOAT : roll < .16f ? 0 : roll < .50f ? 1 : roll < .88f ? 2 : 3;
            c.density_key = rand(1);
            c.flyaway_key = rand(2);
            const bool halo = !guide && c.layer == MTG_LAYER_HALO;
            c.feather_tip = rand(3) < (halo ? .72f : .22f);
            c.scalp_route = std::uint32_t(lane_row);
            c.stem_routed = stem_lanes[lane_row];
            float width_u = .5f;
            if (!plume.empty()) {
                c.plume_width_axis = plume.front().axis;
                if (!guide) {
                    const auto i = allocation_by_curve[row];
                    const auto from = i ? cumulative[i - 1] : 0.;
                    const auto q = (double(row - draft.guide_curve_count) + .5) / render_count;
                    width_u = std::clamp(float((q * total - from) / (cumulative[i] - from)), 0.f, 1.f);
                }
            }
            const float depth = lane.posterior ? .24f : std::min(.98f, .25f + .20f * c.layer + .14f * rand(4));
            const float width = (rand(5) * 2 - 1) * mm *
                                (type == FeatureKind::thin_wisp
                                     ? .41f
                                     : (f.has_updo_bun && (type == FeatureKind::sheet || type == FeatureKind::posterior)
                                            ? 1.42f
                                            : (c.layer >= MTG_LAYER_CANOPY ? 1.92f : 1.43f)));
            const float phase = rand(6) * 6.2831853f;
            const float start = (guide || c.stem_routed) ? 0.f : .077f * rand(7);
            const bool shaped_tip = type == FeatureKind::bang || type == FeatureKind::cheek_petal || accent(type);
            float end = 1.f;
            if (!plume.empty() && !guide) {
                if (rand(10) > .12f)
                    end -= (.028f + .050f * std::abs(2.f * width_u - 1.f)) * rand(8);
            } else if (!guide && !c.stem_routed && rand(10) >= (shaped_tip ? .54f : .22f)) {
                end -= (halo ? .11f : .077f) * rand(8);
            }
            const float thickness = (.84f + .31f * rand(9)) * (halo ? .86f : 1.f) * mm;
            for (std::uint32_t j = 0; j < c.points.count; ++j) {
                const float u = float(j) / float(c.points.count - 1);
                const float v = std::lerp(start, end, u);
                const float s = v * float(lane.points.size() - 1);
                const std::size_t k0 = std::min(std::size_t(s), lane.points.size() - 2);
                const auto t = s - float(k0);
                auto p = blend(lane.points[k0], lane.points[k0 + 1], t);
                if (!guide && !plume.empty()) {
                    const auto left = plume[k0].offset(width_u, rand(11));
                    const auto right = plume[k0 + 1].offset(width_u, rand(11));
                    // Start inside the cranial attachment, then converge to
                    // the actual cross-section. No reset at the gather exit.
                    const float open = std::lerp(.80f, 1.f, smooth(v / .085f));
                    const float taper = plume_envelope.taper_from < 1.f ?
                        std::lerp(1.f, .28f, smooth((v - plume_envelope.taper_from) / (1.f - plume_envelope.taper_from))) : 1.f;
                    p.position = p.position + mix(left, right, t) * (open * taper);
                } else if (!guide) {
                    const auto &left = sections[lane_row][k0], &right = sections[lane_row][k0 + 1];
                    const auto tangent = unit(mix(left.frame.tangent, right.frame.tangent, t));
                    const auto normal = transport_section(left.frame.normal, left.frame.tangent, tangent);
                    const StreamFrame frame{normal, unit(cross(tangent, normal)), tangent};
                    const bool aperture = aperture_zone(a, p.position);
                    const float envelope = .25f + .75f * smooth(u / .16f) * (1 - smooth((u - .80f) / .20f));
                    const float slab = std::lerp(lane.depth[k0], lane.depth[k0 + 1], t);
                    const float inset = std::lerp(.92f, .60f, smooth((u - .55f) / .45f));
                    const float layer = available_solid_room(a, p.position, o.head_clearance_mm * mm,
                        slab * (1 - depth) * inset * o.volume_loft);
                    const float weave = width * (.88f + .12f * std::sin(phase + 4 * v)) * envelope;
                    const auto lateral = unit(mix(left.lateral, right.lateral, t));
                    const auto inward = unit(mix(left.outward, right.outward, t)) * -1.f;
                    const auto local = lateral * (weave * (aperture ? .46f : 1.f)) +
                                       inward * (aperture ? std::min(layer, mm * .6f) : layer);
                    p.position = p.position + frame.offset(local);
                }
                auto &out = draft.points[c.points.first + j];
                out.sample = p;
                out.volume_depth = depth;
                const float taper = std::pow(std::max(0.f, 1 - u * u), 1.45f);
                const float body_r = std::min(o.root_radius_mm, .43f);
                const float tip_r = std::min(o.tip_radius_mm, body_r);
                out.radius = thickness * std::lerp(tip_r, body_r, taper);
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

// Per-fiber witnesses bound where the fit may depart from a measured rail.
// A plait or a suspended accent can carry tighter turns than a loose sheet.
struct FiberProfile {
    float corner_cos;
    float return_clearance;
    float repair_reach;
    bool ascending_feature;
    bool stem;
    bool scalp_fill;
};

FiberProfile fiber_profile(const SourceAnalysis &a, const FlowAndFeatures &flow, const DraftCurve &curve,
                           std::span<const DraftPoint> points) {
    const float r = a.cranial.skull_radius;
    const auto q = points.back().sample.position - a.cranial.head_center;
    const auto p = points.front().sample.position - a.cranial.head_center;
    const auto start_face = points.front().sample.support.face;
    const auto end_face = points.back().sample.support.face;
    const bool mounted = start_face >= 0 && end_face >= 0 && std::abs(q.y) > .60f * r &&
        length(q - p) < 1.20f * r && a.faces[start_face].component != a.faces[end_face].component;
    const bool sculpted = curve.braid_bundle >= 0 || curve.updo_region == MTG_UPDO_COIL || mounted ||
        (q.z > .94f * r && length(q) > 1.20f * r);
    const float mm = a.frame.canonical_mm(1);
    const bool stem = curve.stem_routed || kind(flow, curve.feature) == FeatureKind::ahoge;
    const bool ascending = stem || curve.updo_region == MTG_UPDO_COIL;
    const bool scalp_fill = curve.kind == CurveKind::crown_bridge;
    return sculpted || stem ? FiberProfile{.04f, .25f * mm, 3.5f * mm, ascending, stem, scalp_fill}
                           : FiberProfile{.24f, .45f * mm, 6.5f * mm, ascending, stem, scalp_fill};
}

DraftPoint interpolate(const DraftPoint &a, const DraftPoint &b, float t) {
    return {blend(a.sample, b.sample, t), std::lerp(a.radius, b.radius, t),
            std::lerp(a.volume_depth, b.volume_depth, t)};
}

// Closest points on the two finite segments. Clamp again after projecting
// onto an endpoint, including the near-parallel case.
float segment_gap_sq(Vec3f a, Vec3f b, Vec3f c, Vec3f d) {
    const auto u = b - a, v = d - c, w = a - c;
    const float uu = dot(u, u), vv = dot(v, v), uv = dot(u, v);
    const float uw = dot(u, w), vw = dot(v, w), det = uu * vv - uv * uv;
    float s = det > uu * vv * 1e-5f ? std::clamp((uv * vw - vv * uw) / det, 0.f, 1.f) : 0.f;
    const float t = std::clamp((vw + s * uv) / vv, 0.f, 1.f);
    s = std::clamp((t * uv - uw) / uu, 0.f, 1.f);
    const auto gap = w + u * s - v * t;
    return dot(gap, gap);
}

// Treat close opposed passes during emergence as folds even when their
// individual turns are well sampled. This extra clearance applies only
// in the cranial cap, before the strand commits to a sculpted exterior.
struct CrownFold {
    Vec3f center;
    float radius{};
    float clearance{};
    std::size_t gather{};
};

std::optional<std::array<std::size_t, 2>> near_return(std::span<const DraftPoint> points,
                                                      float clearance, CrownFold fold = {}) {
    const float crown = fold.center.z + .65f * fold.radius;
    const float crown_extent_sq = 1.75f * fold.radius * fold.radius;
    for (std::size_t i = 0; i + 3 < points.size(); ++i) {
        const auto a = points[i].sample.position, b = points[i + 1].sample.position;
        const auto u = b - a;
        const auto len = length(u);
        const auto center = mix(a, b, .5f);
        const auto radial = center - fold.center;
        const bool proximal_crown = i < fold.gather && center.z > crown && dot(radial, radial) < crown_extent_sq;
        // Separate real returns from merely adjacent samples on a tight bend.
        float arc = 0.f;
        for (std::size_t j = i + 2; j + 1 < points.size(); ++j) {
            const auto c = points[j].sample.position, d = points[j + 1].sample.position;
            arc += length(c - points[j - 1].sample.position);
            if (arc < 4.f * clearance)
                continue;
            const auto v = d - c;
            const auto width = length(v);
            const auto other = mix(c, d, .5f);
            const auto q = other - fold.center;
            const bool opposed = proximal_crown && j <= fold.gather + 2 && other.z > crown &&
                dot(q, q) < crown_extent_sq && arc < .26f * fold.radius && dot(u, v) < -.70f * len * width;
            const auto gap = opposed ? fold.clearance : clearance;
            const auto reach = .5f * (len + width) + gap;
            const auto delta = other - center;
            if (dot(delta, delta) < reach * reach && segment_gap_sq(a, b, c, d) < gap * gap)
                return std::array{i, j};
        }
    }
    return {};
}

CrownFold fold_zone(const SourceAnalysis &a, std::size_t gather) {
    return {a.cranial.head_center, a.cranial.skull_radius, a.frame.canonical_mm(1.25f), gather};
}

// Shorten an inland excursion before building shared jets. The first
// exterior witness cannot be removed by this repair.
void shorten_gather(const SourceAnalysis &a, std::vector<DraftPoint> &knots, std::size_t &join,
                    float clearance) {
    for (int pass = 0; pass < 2; ++pass) {
        const auto prefix = std::span(knots).first(std::min(knots.size(), join + 4));
        const auto fold = near_return(prefix, clearance, fold_zone(a, join));
        if (!fold || (*fold)[0] >= join)
            return;
        const auto lo = (*fold)[0];
        const auto hi = std::min((*fold)[1] + 1, join);
        const auto from = knots[lo].sample.position, to = knots[hi].sample.position;
        if (hi <= lo + 1 || length(to - from) < a.frame.canonical_mm(.4f) || !cavity_clear(a, from, to))
            return;
        knots.erase(knots.begin() + lo + 1, knots.begin() + hi);
        join -= hi - lo - 1;
    }
}

// Close a local gap only inside the compatible 3D support corridor. In a
// fold, the component and normal reject shortcuts onto its opposing sheet.
bool rail_chord(const SourceAnalysis &a, const PathSample &p, const PathSample &q, float reach) {
    if (!cavity_clear(a, p.position, q.position))
        return false;
    if (p.support.face < 0 || q.support.face < 0)
        return source_span_supported(a, p.position, q.position, reach);
    if (a.faces[p.support.face].component != a.faces[q.support.face].component || dot(p.outward, q.outward) < -.35f)
        return false;
    return source_span_supported(a, p.position, q.position, reach, a.faces[p.support.face].component);
}

// Remove short excursions, then cut the remaining corners in physical units.
// If a gap cannot be bridged, the caller can reuse its lane's rooted master.
bool condition_knots(const SourceAnalysis &a, std::vector<DraftPoint> &points,
                     const FiberProfile &profile, bool exterior) {
    const float mm = a.frame.canonical_mm(1);
    auto chord = [&](const DraftPoint &p, const DraftPoint &q) {
        return exterior ? rail_chord(a, p.sample, q.sample, profile.repair_reach)
                        : cavity_clear(a, p.sample.position, q.sample.position);
    };
    for (int pass = 0; pass < 3; ++pass) {
        const auto loop = near_return(points, profile.return_clearance);
        if (!loop)
            break;
        const auto [i, j] = *loop;
        if (!chord(points[i], points[j + 1]))
            return false;
        points.erase(points.begin() + i + 1, points.begin() + j + 1);
    }
    for (int pass = 0; pass < 3; ++pass) {
        bool changed = false;
        for (std::size_t j = 1; j + 1 < points.size(); ++j) {
            const auto left = points[j - 1], current = points[j], right = points[j + 1];
            const auto p = left.sample.position, q = current.sample.position, s = right.sample.position;
            const float bend = turn_cos(p, q, s);
            if (bend >= profile.corner_cos)
                continue;
            const float h0 = length(q - p), h1 = length(s - q);
            const float trim = std::min({.46f * h0, .46f * h1, profile.repair_reach});
            if (std::min(h0, h1) < 3.2f * mm && length(s - p) > .16f * mm &&
                chord(left, right)) {
                points.erase(points.begin() + j--);
                changed = true;
                continue;
            }
            const auto entry = interpolate(current, left, trim / h0);
            const auto exit = interpolate(current, right, trim / h1);
            if (length(exit.sample.position - entry.sample.position) > .12f * mm && chord(entry, exit)) {
                points[j] = entry;
                points.insert(points.begin() + ++j, exit);
                changed = true;
            }
        }
        if (!changed)
            break;
    }
    return points.size() > 1;
}

bool repair_stream(const SourceAnalysis &a, std::span<const DraftPoint> input, const DraftCurve &curve,
                   const ExteriorLaneLimits &limits, const FiberProfile &profile, std::vector<DraftPoint> &output) {
    const bool keep_shape = profile.stem ||
                           curve.updo_region == MTG_UPDO_COIL || curve.updo_region == MTG_UPDO_CAP;
    const auto range = keep_shape ? ExteriorLaneRange{0, input.size(), false} :
                                    exterior_lane_range(limits, input, curve.pin.triangle >= 0);
    auto sample_at = [&](std::size_t j) {
        auto point = input[range.first + (range.reverse ? range.count - 1 - j : j)];
        if (range.count != input.size() || range.reverse) {
            // Preserve the root-to-tip radius profile when redirecting the path.
            const float station = float(j) * float(input.size() - 1) / float(range.count - 1);
            const auto i = std::min(std::size_t(station), input.size() - 2);
            point.radius = std::lerp(input[i].radius, input[i + 1].radius, station - float(i));
        }
        return point;
    };
    output.assign(1, sample_at(0));
    const float mm = a.frame.canonical_mm(1);
    for (std::size_t j = 1; j < range.count; ++j) {
        const auto previous = output.back();
        const auto next = sample_at(j);
        const float gap = length(next.sample.position - previous.sample.position);
        if (gap < .14f * mm)
            continue;
        if (!profile.scalp_fill && !profile.stem && output.size() >= 4 && previous.sample.support.face >= 0 &&
            next.sample.support.face >= 0) {
            const auto incoming = previous.sample.position - output[output.size() - 2].sample.position;
            const bool changes_lock = a.faces[previous.sample.support.face].component !=
                                      a.faces[next.sample.support.face].component;
            if ((changes_lock || gap > 9.f * mm) && dot(incoming, next.sample.position - previous.sample.position) < 0 &&
                !rail_chord(a, previous.sample, next.sample, 3.f * mm)) {
                output.back().radius = input.back().radius;
                return true;
            }
        }
        if (profile.scalp_fill ? scalp_approach_supported(a, previous.sample.position, next.sample.position) :
            (supported_chord(a, previous.sample, next.sample, 1.1f * mm) ||
             rail_chord(a, previous.sample, next.sample, profile.repair_reach))) {
            output.push_back(next);
            continue;
        }
        if (profile.scalp_fill) {
            return output.size() >= 5 && condition_knots(a, output, profile, false);
        }
        const auto count = output.size();
        if (!append_surface(a, previous, next, 3, output)) {
            output.resize(count);
            // Prefer a local reroute to losing the full lane. Do not bridge an
            // entire disjoint lock if several consecutive witnesses fail.
            if (profile.stem || gap > .18f * a.cranial.skull_radius)
                return false;
        }
    }
    return output.size() >= 2 && length(output.back().sample.position - sample_at(range.count - 1).sample.position) <=
        profile.repair_reach && condition_knots(a, output, profile, !profile.scalp_fill);
}

struct RootedFiber {
    std::vector<DraftPoint> points;
    std::uint32_t gather{};
    std::uint32_t surface_rail_start{};
    std::uint32_t authored_shell_entry{};
};
bool compact_authored_entry(const SourceAnalysis &a, ScalpPin pin, RootedFiber &fiber);

bool fiber_edit_span(const SourceAnalysis &a, const PathSample &from, const PathSample &to,
                     bool inland, bool root_bed);

// Keep a fitted exterior sample on its measured sheet. The support sample
// retains its original face and normal, including on the back of a blade.
bool seat_fitted_sample(const SourceAnalysis &a, std::span<const DraftPoint> prefix, DraftPoint &sample) {
    const auto &previous = prefix.back().sample;
    const auto &current = sample.sample;
    if (current.support.face < 0)
        return false;
    const float mm = a.frame.scene_mm(1.f);
    const auto component = a.faces[current.support.face].component;
    const auto delta = current.position - previous.position;
    const auto mid = previous.position + delta * .5f;
    const auto normal = unit(previous.outward + current.outward);
    const SurfaceFilter filter{normal, .35f, component};
    const float reach = std::min(3.5f * mm, a.frame.canonical_mm(4.5f));
    if (has_exterior_within(a, mid, reach, filter))
        return length(delta) <= 2.f * a.frame.canonical_mm(4.5f);
    const auto wall = nearest_exterior(a, mid, 7.f * mm, filter);
    if (!wall)
        return false;
    auto candidate = current;
    // Move only the new point. The fitted anchor and the earlier stations
    // are shared with the same cranial route.
    const auto toward = unit(wall->position - mid);
    const float step = std::min(3.5f * mm, 2.f * (wall->distance - 2.6f * mm));
    for (float scale : {1.f, .5f}) {
        candidate.position = current.position + toward * (step * scale);
        if (prefix.size() > 1 && turn_cos(prefix[prefix.size() - 2].sample.position,
                                          previous.position, candidate.position) < .55f)
            continue;
        if (fiber_edit_span(a, previous, candidate, false, false)) {
            sample.sample = candidate;
            return false;
        }
    }
    return false;
}

std::optional<SurfaceHit> crown_skin_at(const SourceAnalysis &a, float x, float y) {
    const auto &bounds = a.scalp.bvh.nodes.front().bounds;
    const float padding = .01f * a.cranial.skull_radius;
    return ray_cast(a.scalp.mesh, a.scalp.bvh, {x, y, bounds.max.z + padding}, {0.f, 0.f, -1.f},
                    bounds.max.z - bounds.min.z + 2.f * padding);
}

struct CrownArch {
    Vec3f first, last; // Bezier handles of the convex launch, in canonical space.
};

// A single quintic fit uses shared tangent and curvature jets, including at
// the exterior join. Jets are in length units. The arc table controls sampling
// density independently of the spacing of the incoming support witnesses.
bool fit_fiber(const SourceAnalysis &a, ScalpPin pin, std::span<const DraftPoint> knots,
               std::size_t join, const FiberProfile &profile, RootedFiber &fiber, bool tight = false,
               const CrownArch *arch = nullptr, bool shell_entry = false) {
    fiber.authored_shell_entry = 0;
    const float mm = a.frame.canonical_mm(1);
    const float step = std::max(3.6f * mm, .039f * a.cranial.skull_radius);
    const auto n = knots.size();
    if (join < 1 || join + 1 >= n)
        return false;
    thread_local std::vector<float> chord;
    thread_local std::vector<FollicleJet> jets;
    chord.assign(n, 0.f);
    jets.assign(n, FollicleJet{});
    for (std::size_t j = 0; j < n; ++j) {
        jets[j].position = knots[j].sample.position;
        if (j) {
            chord[j] = length(jets[j].position - jets[j - 1].position);
            if (chord[j] < .055f * mm)
                return false;
        }
    }
    const auto normal = scalp_normal(a, pin);
    const auto root = knots.front().sample.position;
    const auto &part = a.parting;
    const float root_distance = part.distance(root);
    const float scene_mm = a.frame.scene_mm(1.f);
    const bool valley = !profile.ascending_feature && normal.z > .46f && on_part(a, root) &&
                        std::abs(root_distance) < 7.f * scene_mm;
    if (valley && !arch && dot(unit(knots[1].sample.position - root), normal) < .91f)
        return false;
    for (std::size_t j = 0; j < n; ++j) {
        const auto p = jets[j].position;
        const auto left = j ? (p - jets[j - 1].position) * (1.f / chord[j]) : Vec3f{};
        const auto right = j + 1 < n ? (jets[j + 1].position - p) * (1.f / chord[j + 1]) : Vec3f{};
        auto tangent = unit(left + right);
        if (!j)
            tangent = unit(right + normal * .50f);
        jets[j].tangent = tangent * (tight ? .32f : .83f);
        if (j && j + 1 < n) {
            const auto turn = right - left;
            const auto curvature = (turn - tangent * dot(turn, tangent)) * (2.f / (chord[j] + chord[j + 1]));
            const float limit = .75f / std::max(chord[j], chord[j + 1]);
            jets[j].curvature = curvature * std::min(tight ? .24f : 1.f, limit / std::max(length(curvature), 1e-12f));
        }
    }
    if (arch) {
        // A quintic with these endpoint derivatives reproduces the single
        // cubic exactly. The exterior shares the same tangent and curvature.
        const auto p = jets[0].position, q = jets[1].position;
        const float h = chord[1];
        jets[0].tangent = (arch->first - p) * (3.f / h);
        jets[0].curvature = (arch->last - arch->first * 2.f + p) * (6.f / (h * h));
        jets[1].tangent = (q - arch->last) * (3.f / h);
        jets[1].curvature = (q - arch->last * 2.f + arch->first) * (6.f / (h * h));
    }
    auto &points = fiber.points;
    points.assign(1, knots.front());
    const float r = a.cranial.skull_radius;
    const float crown_z = (a.scalp.is_explicit ? a.source_crown_roof_z : a.scalp.bvh.nodes.front().bounds.max.z) - .28f * r;
    const float return_height = .17f * r;
    float highest = points.front().sample.position.z;
    float dip = highest;
    bool check_skin = !profile.stem && on_part(a, root) && std::abs(root_distance) < 9.f * scene_mm;
    const float bank_side = std::copysign(1.f, part.distance(knots[join].sample.position));
    float farthest = std::max(0.f, bank_side * root_distance);
    for (std::size_t j = 1; j < n; ++j) {
        constexpr int resolution = 8;
        std::array<float, resolution + 1> arc{};
        auto previous = jets[j - 1].position;
        for (int q = 1; q <= resolution; ++q) {
            const auto p = follicle_section(jets[j - 1], jets[j], chord[j], float(q) / resolution);
            arc[q] = arc[q - 1] + length(p - previous);
            previous = p;
        }
        const auto direction = unit(jets[j].position - jets[j - 1].position);
        const bool bent = dot(unit(jets[j - 1].tangent), direction) < .84f ||
                          dot(unit(jets[j].tangent), direction) < .84f;
        const int minimum = bent ? 3 : (j == join || j + 1 == n ? 2 : 1);
        const bool gap_span = shell_entry && j == 1;
        const float spacing = arch && j <= join && !gap_span ? 2.2f * scene_mm : j <= join ? step : 1.65f * step;
        const int steps = gap_span ? std::clamp(int(std::ceil(arc.back() / (.16f * r))), 3, 6) :
            std::max(minimum, int(std::ceil(arc.back() / spacing)));
        int hi = 1;
        for (int q = 1; q <= steps; ++q) {
            const float distance = arc.back() * float(q) / steps;
            while (hi < resolution && arc[hi] < distance)
                ++hi;
            const float t = q == steps ? 1.f : (float(hi - 1) + (distance - arc[hi - 1]) /
                std::max(1e-12f, arc[hi] - arc[hi - 1])) / resolution;
            auto point = interpolate(knots[j - 1], knots[j], t);
            point.sample.position = q == steps ? jets[j].position : follicle_section(jets[j - 1], jets[j], chord[j], t);
            const bool supported_short_span = j > join && (j + 1 < n || q < steps) &&
                !profile.stem && !profile.scalp_fill && seat_fitted_sample(a, points, point);
            const auto p = point.sample.position, last = points.back().sample.position;
            if (length(p - last) <= .012f * mm)
                return false;
            if (valley && points.size() == 1 && dot(unit(p - root), normal) < .90f)
                return false;
            if (check_skin) {
                // A follicle bordering the part cannot use the hidden interior
                // channel. Test the curved launch against the actual scalp.
                const auto skin = crown_skin_at(a, p.x, p.y);
                if (skin && p.z < skin->position.z - .30f * scene_mm)
                    return false;
                check_skin = bank_side * (part.distance(p) - root_distance) < 8.f * scene_mm;
            }
            if (!profile.ascending_feature) {
                if (highest - dip > return_height && p.z > crown_z && p.z - dip > return_height)
                    return false;
                if (p.z > highest) {
                    highest = p.z;
                    dip = p.z;
                } else
                    dip = std::min(dip, p.z);
            }
            const auto mid = mix(last, p, .5f);
            // The part separates the flow above the recessed cap. Allow
            // overlapping follicles in the valley and keep buried routes out
            // of this test. Block only a visible return across a settled bank.
            if (!profile.ascending_feature && j <= join && on_part(a, mid) &&
                std::abs(part.distance(mid)) < .31f * r) {
                const auto skin = crown_skin_at(a, mid.x, mid.y);
                if (!skin || mid.z > skin->position.z + 1.8f * scene_mm) {
                    const float across = bank_side * part.distance(p);
                    if (across < -3.7f * scene_mm || across < farthest - 6.8f * scene_mm)
                        return false;
                    farthest = std::max(farthest, across);
                }
            }
            if (points.size() > 1 && turn_cos(points[points.size() - 2].sample.position, last, p) <= .025f)
                return false;
            if (j > join && q < steps && length(p - mix(jets[j - 1].position, jets[j].position, t)) >
                profile.repair_reach)
                return false;
            if (!gap_span && !cavity_clear(a, last, p))
                return false;
            if (j > join && !profile.scalp_fill) {
                const auto face = point.sample.support.face;
                const auto component = face >= 0 ? a.faces[face].component : invalid_id;
                if (!supported_short_span && !source_span_supported(a, last, p, 4.5f * mm, component))
                    return false;
            } else if (!gap_span && !scalp_approach_supported(a, last, p, false)) {
                return false;
            }
            if (j <= join && q < steps)
                point.sample.support = {};
            points.push_back(point);
        }
        if (gap_span) {
            if (!authored_root_prefix_supported(a, pin, points))
                return false;
            fiber.authored_shell_entry = std::uint32_t(points.size() - 1);
        }
        if (j == join)
            fiber.gather = fiber.surface_rail_start = std::uint32_t(points.size() - 1);
    }
    return !near_return(points, profile.return_clearance, fold_zone(a, fiber.gather));
}

std::optional<ScalpPin> radial_pin(const SourceAnalysis &a, Vec3f direction, const ScalpPin *anchor = nullptr) {
    if (a.scalp.is_explicit) {
        // A radial half-line can hit a different island or the underside.
        // Use the already seated station's radius as the local seed scale.
        const auto origin = a.cranial.head_center;
        const auto radius = length(scalp_pin_position(a.scalp, *anchor) - origin);
        return region_pin(a, origin + direction * radius, .18f * a.cranial.skull_radius, {}, anchor);
    }
    const auto hit = ray_cast(a.scalp.mesh, a.scalp.bvh, a.cranial.head_center, direction,
                              2.5f * a.cranial.skull_radius);
    if (!hit)
        return {};
    const auto face = hit->ref.face;
    const auto w = hit->ref.barycentric;
    const auto tri = a.scalp.mesh.triangles[face];
    const auto &uv = a.scalp.vertex_uv;
    return ScalpPin{face, w, {uv[tri[0]].x * w.x + uv[tri[1]].x * w.y + uv[tri[2]].x * w.z,
                              uv[tri[0]].y * w.x + uv[tri[1]].y * w.y + uv[tri[2]].y * w.z}};
}

// Fit the hidden approach into a measured entry without changing shaft routing.
bool grow_authored_entry(const SourceAnalysis &a, ScalpPin pin, std::span<const Vec3f> core,
                         std::span<const DraftPoint> exterior, const FiberProfile &profile, RootedFiber &fiber) {
    if (!a.scalp.is_explicit || profile.scalp_fill)
        return false;
    const auto root = scalp_pin_position(a.scalp, pin);
    const auto tri = a.scalp.mesh.triangles[pin.triangle];
    const auto &vertices = a.scalp.mesh.vertices;
    const auto normal = unit(cross(vertices[tri[1]] - vertices[tri[0]], vertices[tri[2]] - vertices[tri[0]]));
    const float mm = a.frame.canonical_mm(1.f);
    const auto &front = exterior.front();
    const auto try_entry = [&](std::span<const Vec3f> rail) {
        auto entry = front.sample;
        if (!rail.empty()) {
            if (front.sample.support.face < 0)
                return false;
            const auto point = rail.front();
            const auto component = a.faces[front.sample.support.face].component;
            const auto witness = nearest_exterior(a, point,
                std::min(.085f * a.cranial.skull_radius, a.frame.scene_mm(7.f)), {{}, -1.f, component});
            if (!witness)
                return false;
            entry = {point, witness->normal, witness->ref};
        }
        if ((cavity_clear(a, root, entry.position) && scalp_approach_supported(a, root, entry.position, false)) ||
            !authored_root_entry_supported(a, pin, entry))
            return false;
        thread_local std::vector<DraftPoint> knots;
        knots.clear();
        knots.reserve(exterior.size() + rail.size() + 1);
        knots.push_back({{root, normal, {}}, front.radius, front.volume_depth});
        if (!rail.empty()) {
            knots.push_back({entry, front.radius, front.volume_depth});
            for (const auto p : rail.subspan(1))
                if (length(p - knots.back().sample.position) > .20f * mm)
                    knots.push_back({{p, entry.outward, {}}, front.radius, front.volume_depth});
            while (knots.size() > 2 && length(knots.back().sample.position - front.sample.position) < .55f * mm)
                knots.pop_back();
            if (length(entry.position - front.sample.position) < .55f * mm) {
                knots.resize(1);
            }
        }
        const auto join = knots.size();
        knots.insert(knots.end(), exterior.begin(), exterior.end());
        const auto chord = knots[1].sample.position - root;
        const float span = length(chord);
        const auto axis = unit(chord);
        const auto next = unit(knots[2].sample.position - knots[1].sample.position);
        const auto launch = unit(normal + axis * .48f);
        const auto exit = unit(axis * 1.05f + next);
        // Keep the hidden leg near the proven outward column, then turn
        // into the source tangent at the actual entry, below the exterior.
        for (const float scale : {1.f, .68f, .43f}) {
            const auto arch = CrownArch{root + launch * (span * .33f * scale),
                                       knots[1].sample.position - exit * (span * .28f * scale)};
            if (fit_fiber(a, pin, knots, join, profile, fiber, true, &arch, true) &&
                compact_authored_entry(a, pin, fiber))
                return true;
        }
        return false;
    };
    return try_entry({}) || (!core.empty() && try_entry(core));
}

// The ordinary tributary follows the scalp by radial projection, with a
// crown lift graded by layer and relaxed near temples and measured ties.
bool grow_rooted(const SourceAnalysis &a, const DraftCurve &curve, ScalpPin pin, ScalpPin landing,
                 std::span<const Vec3f> core, std::span<const DraftPoint> exterior,
                 const FiberProfile &profile, RootedFiber &fiber, bool channel = false) {
    const auto root = scalp_pin_position(a.scalp, pin);
    const auto normal = scalp_normal(a, pin);
    const auto &front = exterior.front();
    const auto target = scalp_pin_position(a.scalp, landing);
    const float r = a.cranial.skull_radius, mm = a.frame.canonical_mm(1);
    const auto h = a.cranial.head_center;
    const float travel = length(target - root);
    if (crosses_part(a, root, target))
        return false;
    if (a.scalp.is_explicit && grow_authored_entry(a, pin, core, exterior, profile, fiber))
        return true;
    const float layer = std::clamp(front.volume_depth, 0.f, 1.f);
    const float loft = std::min(.106f * r, (4.2f + 4.1f * layer) * mm) *
        std::lerp(.53f, 1.f, smooth((normal.z - .12f) / .54f)) *
        (.83f + .30f * curve.flyaway_key) * (curve.kind == CurveKind::crown_bridge ? .60f : 1.f);
    thread_local std::vector<DraftPoint> knots;
    knots.clear();
    knots.reserve(exterior.size() + core.size() + 4);
    auto add = [&](Vec3f p, Vec3f outward) {
        if (knots.empty() || length(p - knots.back().sample.position) > .24f * mm)
            knots.push_back({{p, outward, {}}, front.radius, layer});
    };
    add(root, normal);
    if (a.scalp.is_explicit) {
        const auto &mesh = a.scalp.mesh;
        const auto &triangle = mesh.triangles[pin.triangle];
        const auto base = mesh.vertices[triangle[0]];
        const auto launch = unit(cross(mesh.vertices[triangle[1]] - base, mesh.vertices[triangle[2]] - base));
        const auto lift = std::max(.25f * mm, 1.6f * front.radius);
        add(root + launch * lift, launch);
    }
    if (!channel && travel > 2.5f * mm) {
        const auto up = unit(root - h), down = unit(target - h);
        const float peak = std::min(.38f * travel, loft);
        const float end_height = core.empty() ? std::clamp(dot(front.sample.position - target,
                                                               scalp_normal(a, landing)), 0.f, .13f * r) : 0.f;
        for (float u : {.28f, .62f}) {
            const auto foot = radial_pin(a, unit(mix(up, down, u)), &pin);
            const auto surface = foot ? scalp_pin_position(a.scalp, *foot) : mix(root, target, u);
            const auto n = foot ? scalp_normal(a, *foot) : unit(mix(up, down, u));
            const float height = peak * std::sin(std::numbers::pi_v<float> * u) + end_height * u * u * u;
            if (crosses_part(a, root, surface))
                return false;
            add(surface + n * height, n);
        }
    }
    if (channel && travel > .55f * mm) {
        const auto outward = scalp_normal(a, landing);
        add(a.scalp.is_explicit ? target + outward * std::max(.25f * mm, 1.6f * front.radius) : target, outward);
    }
    for (const auto p : core)
        add(p, front.sample.outward);
    while (knots.size() > 1 && length(knots.back().sample.position - front.sample.position) < .55f * mm)
        knots.pop_back();
    // Condition the bend into the measured exterior as part of the same rail.
    // Keep the first authored exterior witness when a tight junction can be
    // rounded on its inbound side.
    auto join = knots.size();
    knots.insert(knots.end(), exterior.begin(), exterior.end());
    for (std::size_t j = 1; j <= join && j + 1 < knots.size(); ++j) {
        const auto left = knots[j - 1], middle = knots[j], right = knots[j + 1];
        if (turn_cos(left.sample.position, middle.sample.position, right.sample.position) > .13f)
            continue;
        const float h0 = length(middle.sample.position - left.sample.position);
        const float h1 = length(right.sample.position - middle.sample.position);
        if (j < join && cavity_clear(a, left.sample.position, right.sample.position)) {
            knots.erase(knots.begin() + j--);
            --join;
        } else {
            const float cut = std::min({.62f * h0, .62f * h1, profile.repair_reach});
            auto before = interpolate(middle, left, cut / h0);
            auto after = interpolate(middle, right, cut / h1);
            if (length(after.sample.position - before.sample.position) < .09f * mm)
                return false;
            knots[j] = before;
            knots.insert(knots.begin() + j + 1, after);
            ++join;
            break;
        }
    }
    shorten_gather(a, knots, join, profile.return_clearance);
    if (fit_fiber(a, pin, knots, join, profile, fiber))
        return true;
    if (channel && fit_fiber(a, pin, knots, join, profile, fiber, true))
        return true;
    if (!channel)
        return false;
    // A crease can admit the measured centerline but not the wider quintic.
    // Route blocked proximal chords through a supported cross section and
    // tighten all jets together so the join still has shared derivatives.
    for (std::size_t j = 1; j <= join; ++j) {
        const auto &p = knots[j - 1].sample;
        const auto &q = knots[j].sample;
        if (cavity_clear(a, p.position, q.position))
            continue;
        const auto bypass = core_bypass(a, p.position, q.position, p.outward);
        if (!bypass)
            return false;
        knots.insert(knots.begin() + j, DraftPoint{{*bypass, p.outward, {}}, front.radius, layer});
        ++join;
        ++j;
    }
    return fit_fiber(a, pin, knots, join, profile, fiber, true);
}

// In a narrow tie, use the actual inland cross section. Test increasingly
// short terminal chords from the same measured channel and keep the first
// route that admits the continuous fit.
std::optional<ScalpPin> narrow_takeoff(const SourceAnalysis &a, const ScalpRoute &route,
                                      std::span<const DraftPoint> exterior, const DraftCurve &curve,
                                      const FiberProfile &profile, RootedFiber &fiber) {
    if (route.core.size() < 2)
        return {};
    const float mm = a.frame.canonical_mm(1), r = a.cranial.skull_radius;
    const auto takeoff = route.core[0];
    const auto normal = scalp_normal(a, route.pin);
    const auto advance = route.core[1] - takeoff;
    const auto flow = unit(tangent(advance, normal) + scalp_flow(a, takeoff, normal) * (4.f * mm));
    const auto across = unit(cross(normal, flow));
    const auto gather = std::clamp(.55f * length(advance), .065f * r, .26f * r);
    const auto &front = exterior.front();
    const auto h = a.cranial.head_center;
    thread_local std::vector<DraftPoint> knots;
    knots.clear();
    knots.reserve(route.core.size() + exterior.size() + 4);
    thread_local std::vector<DraftPoint> prefix;
    for (float reach : {1.f, .55f, -.55f, 0.f}) {
        const auto seed = takeoff - flow * (reach * gather * (.75f + .55f * curve.density_key)) +
            across * ((2.f * curve.flyaway_key - 1.f) * .48f * gather);
        const auto pin = region_pin(a, seed, .09f * r, {}, &route.pin);
        if (!pin)
            continue;
        const auto root = scalp_pin_position(a.scalp, *pin);
        if (crosses_part(a, root, takeoff))
            continue;
        prefix.clear();
        auto push = [&](Vec3f p, Vec3f n) {
            if (prefix.empty() || length(p - prefix.back().sample.position) > .32f * mm)
                prefix.push_back({{p, n, {}}, front.radius, front.volume_depth});
        };
        push(root, scalp_normal(a, *pin));
        const float loft = std::min(.018f * r, .3f * length(advance));
        for (float u : {1.f / 3.f, 2.f / 3.f}) {
            const auto dir = unit(mix(unit(root - h), unit(takeoff - h), u));
            if (const auto foot = radial_pin(a, dir, &*pin)) {
                const auto n = scalp_normal(a, *foot);
                push(scalp_pin_position(a.scalp, *foot) + n * (loft * smooth(u)), n);
            }
        }
        push(takeoff + normal * loft, normal);
        const auto first = prefix.size();
        for (std::size_t j = 1; j < route.core.size(); ++j)
            push(route.core[j], front.sample.outward);
        for (auto keep = prefix.size(); keep >= first; --keep) {
            const auto last = prefix[keep - 1].sample.position;
            const auto span = length(front.sample.position - last);
            if (span < .12f * mm || span > .62f * r || !cavity_clear(a, last, front.sample.position))
                continue;
            knots.assign(prefix.begin(), prefix.begin() + keep);
            knots.push_back(front);
            if (!condition_knots(a, knots, profile, false))
                continue;
            auto join = knots.size() - 1;
            knots.insert(knots.end(), exterior.begin() + 1, exterior.end());
            shorten_gather(a, knots, join, profile.return_clearance);
            if (fit_fiber(a, *pin, knots, join, profile, fiber, true))
                return pin;
        }
    }
    return {};
}

std::optional<ScalpPin> crown_pin(const SourceAnalysis &a, float x, float y) {
    const auto hit = crown_skin_at(a, x, y);
    return hit ? region_pin(a, hit->position, a.frame.scene_mm(.10f), hit->normal) : std::nullopt;
}

// Fit a single convex launch across the part to the measured bank. The
// handle lengths are scaled with the span. Derivatives match at handoff.
std::optional<ScalpPin> part_takeoff(const SourceAnalysis &a, const DraftCurve &curve,
                                     std::span<const DraftPoint> exterior, const FiberProfile &profile,
                                     RootedFiber &fiber) {
    const auto first = exterior.front().sample.position;
    const float mm = a.frame.scene_mm(1.f), r = a.cranial.skull_radius;
    const auto &part = a.parting;
    const auto pinned_root = curve.pin.triangle >= 0 ? scalp_pin_position(a.scalp, curve.pin) : first;
    if (!part.split() || curve.braid_bundle >= 0 || curve.updo_region == MTG_UPDO_COIL ||
        curve.updo_region == MTG_UPDO_CAP)
        return {};
    const auto end_weight = [&](Vec3f p) {
        const auto knot = part.at(p.x);
        const float from_end = std::min(p.x - part.knots.front().x, part.knots.back().x - p.x);
        return smooth((from_end + 14.f * mm) / (32.f * mm)) *
               smooth((p.z - knot.z + .30f * r) / (.16f * r));
    };
    const float bank_weight = std::max(end_weight(first), end_weight(pinned_root));
    if (bank_weight < .02f || std::abs(part.distance(first)) > .63f * r)
        return {};
    const float initial = part.distance(first);
    const float side = std::copysign(1.f, initial);
    const float scatter = 2.f * curve.flyaway_key - 1.f;
    const float x = first.x + 4.5f * scatter * mm;
    const float sweep = std::lerp(17.f, 31.f, curve.density_key) * mm;
    // Stagger follicles without forming periodic rows or planting them on the
    // opposite bank. The end weight still blends the pin into the fringe.
    const float valley_foot = std::lerp(.16f, 2.7f, curve.flyaway_key) * mm;
    const float bank = std::max(valley_foot, std::abs(initial) - sweep + 2.8f * scatter * mm);
    const auto foot = curve.pin.triangle >= 0 ? std::optional{curve.pin} :
        crown_pin(a, x, std::lerp(first.y, part.at(x).y + side * bank, bank_weight));
    if (!foot)
        return {};
    const auto root = scalp_pin_position(a.scalp, *foot);
    const auto normal = scalp_normal(a, *foot);
    if (normal.z < .48f || end_weight(root) < .01f)
        return {};
    const auto &front = exterior.front();
    const float bank_side = curve.pin.triangle >= 0 ? std::copysign(1.f, part.distance(root)) : side;
    const float launch_tilt = std::lerp(.11f, .32f, curve.flyaway_key);
    const float min_span = std::min(30.f * mm, .30f * r);
    const float max_span = std::min(56.f * mm, .73f * r);
    thread_local std::vector<DraftPoint> knots;
    knots.clear();
    knots.reserve(exterior.size() + 1);
    float remaining = 0.f;
    for (std::size_t j = 1; j < exterior.size(); ++j)
        remaining += length(exterior[j].sample.position - exterior[j - 1].sample.position);
    for (std::size_t j = 0; j + 2 < exterior.size(); ++j) {
        if (j)
            remaining -= length(exterior[j].sample.position - exterior[j - 1].sample.position);
        if (remaining < .23f * r)
            break;
        const auto join = exterior[j].sample.position;
        const auto delta = join - root;
        const float span = length(delta);
        if (length(join - first) > .60f * r)
            break;
        const float across = bank_side * (part.distance(join) - part.distance(root));
        if (span < min_span || span > max_span || across < .52f * span ||
            std::abs(delta.x) > .85f * across + 4.f * mm)
            continue;
        const auto advance = unit(exterior[j + 1].sample.position - join);
        if (dot(unit(delta), advance) < .56f)
            continue;
        const auto lateral = unit(tangent(delta, normal));
        const auto launch = unit(normal + lateral * launch_tilt);
        const auto axis = unit(cross(normal, lateral));
        if (length(axis) < .5f)
            continue;
        for (const float scale : {1.f, .78f, .57f}) {
            const auto arch = CrownArch{root + launch * (span * .55f * scale),
                                       join - advance * (span * .39f * scale)};
            const auto a0 = arch.first - root, a1 = arch.last - arch.first, a2 = join - arch.last;
            if (dot(cross(a0, a1), axis) <= 0.f || dot(cross(a0, a2), axis) <= 0.f ||
                dot(cross(a1, a2), axis) <= 0.f)
                continue;
            knots.assign(1, DraftPoint{{root, normal, {}}, front.radius, front.volume_depth});
            knots.insert(knots.end(), exterior.begin() + j, exterior.end());
            if (fit_fiber(a, *foot, knots, 1, profile, fiber, false, &arch))
                return foot;
        }
    }
    return {};
}

std::optional<ScalpPin> root_on_route(const SourceAnalysis &a, const ScalpRoute &route,
                                     std::span<const DraftPoint> exterior, const DraftCurve &curve,
                                     const FiberProfile &profile, RootedFiber &fiber) {
    const auto front = exterior.front().sample.position;
    const float radius = a.cranial.skull_radius;
    const float mm = a.frame.canonical_mm(1);
    const auto heading = unit(exterior[1].sample.position - front);
    fiber.authored_shell_entry = 0;
    if (profile.stem) {
        if (route.core.size() < 2)
            return {};
        if (length(curve.plume_width_axis) > .5f && curve.kind != CurveKind::macro_guide) {
            const auto stem = position(a, exterior.front().sample.support);
            const auto root = scalp_pin_position(a.scalp, route.pin);
            const auto displacement = (front - stem) * .78f;
            std::vector<Vec3f> core(route.core.begin() + 1, route.core.end());
            for (auto &point : core)
                point = point + displacement;
            if (const auto pin = region_pin(a, root + displacement, .12f * radius, {}, &route.pin);
                pin && grow_rooted(a, curve, *pin, *pin, core, exterior, profile, fiber, true))
                return pin;
        }
        if (grow_rooted(a, curve, route.pin, route.pin, std::span(route.core).subspan(1), exterior,
                        profile, fiber, true))
            return route.pin;
        return {};
    }
    if (const auto pin = part_takeoff(a, curve, exterior, profile, fiber))
        return pin;
    // A short rail ending on the crown is a broken patch of a lock. Its
    // endpoint sticks out as stubble if attached to an artificial root here.
    if (!profile.scalp_fill && curve.updo_region < 0 && on_part(a, front) &&
        on_part(a, exterior.back().sample.position) && length(exterior.back().sample.position - front) < .31f * radius)
        return {};
    if (curve.pin.triangle >= 0) {
        auto landing = a.scalp.is_explicit ? region_pin(a, front, authored_roof_reach * radius, {}, &curve.pin)
                                          : radial_pin(a, unit(front - a.cranial.head_center), &curve.pin);
        if (!landing && !a.scalp.is_explicit)
            landing = pin_to_scalp(a.scalp, front);
        if (landing && (grow_rooted(a, curve, curve.pin, *landing, {}, exterior, profile, fiber) ||
                        grow_rooted(a, curve, curve.pin, *landing, {}, exterior, profile, fiber, true)))
            return curve.pin;
        return {};
    }
    auto attempt = [&](ScalpPin landing, Vec3f forward, float reach, std::span<const Vec3f> core)
        -> std::optional<ScalpPin> {
        const auto p = scalp_pin_position(a.scalp, landing);
        const auto n = scalp_normal(a, landing);
        auto along = unit(tangent(forward, n));
        const auto flow = scalp_flow(a, p, n);
        if (length(along) < .5f)
            along = flow;
        const auto lateral = unit(cross(n, along));
        const float scatter = (2.f * curve.flyaway_key - 1.f);
        const float lead = .58f + .88f * curve.density_key;
        // Search both sides of the preferred tributary while holding the part
        // and cavity boundaries. Narrowing is a last resort near a hairline.
        for (float scale : {1.f, .58f, -.45f, 0.f}) {
            const auto seed = p - along * (scale * lead * reach) + lateral * (scale * scatter * .80f * reach);
            const auto pin = region_pin(a, seed, std::min(.13f * radius, reach), {}, &landing);
            if (pin && grow_rooted(a, curve, *pin, landing, core, exterior, profile, fiber))
                return pin;
        }
        return {};
    };
    // Use the local projection before following the interior channel. Spread
    // neighboring follicles along the scalp without moving the emergence.
    const auto inset = inset_core(a, exterior.front().sample);
    if (const auto direct = local_scalp_pin(a, exterior.front().sample, inset)) {
        if (const auto pin = attempt(*direct, heading, .15f * radius, {}))
            return pin;
        if (grow_rooted(a, curve, *direct, *direct, {}, exterior, profile, fiber, true))
            return direct;
    }
    if (route.core.size() < 2)
        return {};
    const auto takeoff = route.core.front();
    const auto rail = std::span(route.core).subspan(1);
    auto reach = std::lerp(.21f, .39f, curve.density_key) * radius;
    // First try a shorter arch into a compatible witness along the measured
    // route. Retain the full channel when a tight fold blocks that shortcut.
    for (std::size_t skip : {std::min<std::size_t>(rail.size(), 3), std::size_t(0)}) {
        if (skip && (length(front - takeoff) > .36f * radius ||
                     !cavity_clear(a, takeoff, skip < rail.size() ? rail[skip] : front)))
            continue;
        if (const auto pin = attempt(route.pin, rail.front() - takeoff, std::max(reach, 8.f * mm), rail.subspan(skip)))
            return pin;
    }
    if (grow_rooted(a, curve, route.pin, route.pin, rail, exterior, profile, fiber, true))
        return route.pin;
    return narrow_takeoff(a, route, exterior, curve, profile, fiber);
}

// Certify each edited chord against the measured envelope. The cranial
// bed and the inland route have their own support rules, since the guide can
// be underneath a closed lock before it meets the authored exterior rail.
// A closed section licenses a medial route but must have opposing walls in
// two independent directions. A crease or two nearby curls are not a tube.
bool enclosed_fiber_probe(const SourceAnalysis &a, Vec3f p, const SurfaceHit &wall, float reach,
                          ComponentId component = invalid_id) {
    if (dot(p - wall.position, wall.normal) >= -a.frame.scene_mm(.08f))
        return false;
    const auto wall_in_direction = [&](Vec3f direction) {
        auto hit = ray_cast(a.mesh, a.exterior_bvh, p, direction, reach);
        // Closed thick sections retain their measured inner wall in the
        // cavity tree after peeling. It still belongs to the same blade.
        if (component >= 0 && !a.cavity_barrier_bvh.nodes.empty()) {
            const auto back_wall = ray_cast(a.mesh, a.cavity_barrier_bvh, p, direction, hit ? hit->distance : reach);
            if (back_wall && a.faces[back_wall->ref.face].component == component)
                hit = back_wall;
        }
        return hit;
    };
    std::optional<Vec3f> first_axis;
    for (const auto axis : {wall.normal, Vec3f{1, 0, 0}, Vec3f{0, 1, 0}, Vec3f{0, 0, 1}}) {
        if (first_axis && std::abs(dot(*first_axis, axis)) > .94f)
            continue;
        const auto front = wall_in_direction(axis);
        if (!front || dot(front->normal, axis) <= .22f ||
            (component >= 0 && a.faces[front->ref.face].component != component))
            continue;
        const auto back = wall_in_direction(axis * -1.f);
        if (back && dot(back->normal, axis) < -.22f &&
            (component < 0 || a.faces[back->ref.face].component == component)) {
            if (first_axis)
                return true;
            first_axis = axis;
        }
    }
    return false;
}

// The measured exterior cannot jump to an opposing sheet. Unattributed
// inland controls have a scalp-bed or enclosed-volume witness instead.
bool fiber_probe_supported(const SourceAnalysis &a, Vec3f p, Vec3f normal, ComponentId component, bool inland) {
    const float reach = a.frame.scene_mm(3.8f);
    if (nearest_exterior(a, p, reach, {normal, inland ? -1.f : .28f, component}))
        return true;
    if (inland) {
        const float bed = std::max(a.frame.scene_mm(12.f), .083f * a.cranial.skull_radius);
        const auto &bounds = a.scalp.bvh.nodes.front().bounds;
        if (p.z > bounds.min.z - bed && p.z < bounds.max.z + bed &&
            p.y > bounds.min.y - bed && p.y < bounds.max.y + bed &&
            p.x > bounds.min.x - bed && p.x < bounds.max.x + bed) {
            const auto foot = region_pin(a, p, bed);
            if (foot && length(scalp_pin_position(a.scalp, *foot) - p) <= bed)
                return true;
        }
        const auto depth = .32f * a.cranial.skull_radius;
        if (const auto wall = nearest_exterior(a, p, depth, {}))
            return enclosed_fiber_probe(a, p, *wall, depth);
        return false;
    }
    const float blade = a.frame.scene_mm(3.5f);
    const float depth = std::min(.19f * a.cranial.skull_radius, a.frame.scene_mm(28.f));
    const auto wall = nearest_exterior(a, p, depth, {{}, -1.f, component});
    if (!wall || dot(p - wall->position, wall->normal) > a.frame.scene_mm(.08f))
        return false;
    if (wall->distance <= blade) {
        const auto front = ray_cast(a.mesh, a.exterior_bvh, p, normal, blade);
        if (front && dot(front->normal, normal) > .35f &&
            (component < 0 || a.faces[front->ref.face].component == component)) {
            const auto back = ray_cast(a.mesh, a.exterior_bvh, p, normal * -1.f, blade);
            if (back && front->distance + back->distance <= blade && dot(back->normal, normal) < -.35f &&
                (component < 0 || a.faces[back->ref.face].component == component))
                return true;
        }
    }
    // A broad lock can have its medial samples farther from either wall
    // than a thin-ribbon tolerance. Require independent enclosing sections
    // on the same source component before accepting such a chord.
    return enclosed_fiber_probe(a, p, *wall, depth, component);
}

bool fiber_edit_span(const SourceAnalysis &a, const PathSample &from, const PathSample &to, bool inland,
                     bool root_bed = false) {
    if (root_bed)
        return scalp_approach_supported(a, from.position, to.position);
    if (!cavity_clear(a, from.position, to.position))
        return false;
    const auto left = from.support.face, right = to.support.face;
    const auto component = inland ? invalid_id : right >= 0 ? a.faces[right].component :
        left >= 0 ? a.faces[left].component : invalid_id;
    if (!inland && left >= 0 && a.faces[left].component != component)
        return false;
    const auto span = to.position - from.position;
    const auto probe = [&](float u) {
        return fiber_probe_supported(a, from.position + span * u,
            unit(mix(from.outward, to.outward, u)), component, inland);
    };
    if (!probe(.5f) || !probe(.25f) || !probe(.75f))
        return false;
    const int density = int(std::ceil(length(span) / a.frame.scene_mm(22.f)));
    for (int j = 0; density > 2 && j < density; ++j)
        if (!probe((j + .5f) / density))
            return false;
    return true;
}

// Shorten the bind region on channels whose surface witness is already
// distal. Keep the stations that actually belong to the cranial launch.
void locate_gather_exit(const SourceAnalysis &a, RootedFiber &fiber) {
    const auto &points = fiber.points;
    const auto original = fiber.gather;
    const float mm = a.frame.scene_mm(1.f);
    float approach = 0.f;
    for (std::size_t j = 1; j <= original; ++j)
        approach += length(points[j].sample.position - points[j - 1].sample.position);
    if (approach < 68.f * mm)
        return;
    float arc = 0.f;
    const float departure = std::max(12.f * mm, .095f * a.cranial.skull_radius);
    for (std::size_t j = 1; j < original; ++j) {
        const auto p = points[j].sample.position;
        arc += length(p - points[j - 1].sample.position);
        if (j < 4 || arc < 22.f * mm)
            continue;
        if (!near_scalp(a.scalp, p, departure) || arc > 50.f * mm) {
            fiber.gather = std::uint32_t(j);
            return;
        }
    }
}

// Bring dense off-surface witnesses back toward their original sheet before
// fairing. Leave points already supported by a scalp or medial section alone.
void seat_fiber(const SourceAnalysis &a, RootedFiber &fiber, const FiberProfile &profile) {
    if (profile.scalp_fill)
        return;
    auto &path = fiber.points;
    const float mm = a.frame.scene_mm(1.f);
    const auto rail = fiber.surface_rail_start;
    for (std::size_t j = fiber.gather + 1; j + 1 < path.size(); ++j) {
        auto &sample = path[j].sample;
        const bool inland = j < rail;
        const auto face = sample.support.face;
        const auto component = inland || face < 0 ? invalid_id : a.faces[face].component;
        const float normal_limit = inland ? -1.f : .25f;
        const SurfaceFilter filter{sample.outward, normal_limit, component};
        if (face >= 0 && dot(a.faces[face].normal, sample.outward) >= normal_limit) {
            const auto &t = a.mesh.triangles[face];
            const auto v0 = a.mesh.vertices[t[0]], v1 = a.mesh.vertices[t[1]], v2 = a.mesh.vertices[t[2]];
            const auto w = sample.support.barycentric;
            const auto ref_p = v0 * w.x + v1 * w.y + v2 * w.z;
            if (length(ref_p - sample.position) < 2.9f * mm)
                continue;
        }
        if (has_exterior_within(a, sample.position, 2.9f * mm, filter))
            continue;
        const auto anchor = nearest_exterior(a, sample.position, 16.f * mm, filter);
        if (!anchor || anchor->distance < 2.9f * mm ||
            (inland && fiber_probe_supported(a, sample.position, sample.outward, component, true)))
            continue;
        const auto p = path[j - 1].sample.position, q = path[j + 1].sample.position;
        const auto &x = sample.position;
        const auto delta = anchor->position - x;
        const auto step = delta * (1.f - 1.55f * mm / anchor->distance);
        for (float scale : {1.f, .66f, .33f}) {
            const auto y = x + step * scale;
            if (turn_cos(p, y, q) <= .03f ||
                (j > 1 && turn_cos(path[j - 2].sample.position, p, y) <= .03f) ||
                (j + 2 < path.size() && turn_cos(y, q, path[j + 2].sample.position) <= .03f) ||
                !cavity_clear(a, p, y) || !cavity_clear(a, y, q))
                continue;
            sample.position = y;
            break;
        }
    }
}

// Remove staircase oscillations before measuring curvature. On the compact
// path the same pass rounds a residual corner without shifting the follicle.
void fair_fiber(const SourceAnalysis &a, RootedFiber &fiber, const FiberProfile &profile, bool compacted) {
    auto &path = fiber.points;
    const auto gather = std::size_t(fiber.gather);
    const auto rail = std::size_t(fiber.surface_rail_start);
    const float mm = a.frame.scene_mm(1.f);
    const auto position = [&](std::size_t i) { return path[i].sample.position; };
    const auto supported = [&](std::size_t end, const PathSample &p, const PathSample &q) {
        return fiber_edit_span(a, p, q, end <= rail, end <= gather || profile.scalp_fill);
    };
    for (int pass = 0; pass < 3; ++pass) {
        for (std::size_t offset = 1; offset + 1 < path.size(); ++offset) {
            const auto j = pass == 1 ? path.size() - 1 - offset : offset;
            if (!compacted && j < gather)
                continue;
            const auto pivot = position(j), left = position(j - 1), right = position(j + 1);
            const auto bend = turn_cos(left, pivot, right);
            if (bend >= (compacted ? .78f : .94f))
                continue;
            const bool pinned = j <= 1 || j == gather;
            auto k = pinned ? j + 1 : j;
            if (k == gather) {
                if (j <= 2)
                    continue;
                k = j - 1;
            }
            if (k + 1 >= path.size())
                continue;
            const auto p = position(k), before = position(k - 1), after = position(k + 1);
            const auto h0 = length(p - before), h1 = length(after - p);
            const auto balanced = mix(before, after, h0 / (h0 + h1));
            const auto desired = pinned ? pivot + unit(right - left) * h0 :
                compacted ? before * .25f + p * .5f + after * .25f : mix(p, balanced, .62f);
            const auto joints = [&](Vec3f q) {
                return std::array{k > 1 ? turn_cos(position(k - 2), before, q) : 1.f,
                                  turn_cos(before, q, after),
                                  k + 2 < path.size() ? turn_cos(q, after, position(k + 2)) : 1.f};
            };
            const auto prior = joints(p);
            const float old_min = *std::min_element(prior.begin(), prior.end());
            auto sample = path[k].sample;
            for (const auto q : {desired, mix(p, balanced, .55f)}) {
                const auto delta = q - p;
                const auto step = delta * std::min(1.f, (compacted ? 5.f : 2.8f) * mm /
                    std::max(length(delta), 1e-12f));
                bool accepted = false;
                for (float scale : {1.f, .5f, .25f}) {
                    sample.position = p + step * scale;
                    const auto next = joints(sample.position);
                    if (next[j + 1 - k] <= bend || *std::min_element(next.begin(), next.end()) <
                        std::max(.015f, old_min - .005f))
                        continue;
                    if (supported(k, path[k - 1].sample, sample) && supported(k + 1, sample, path[k + 1].sample)) {
                        path[k].sample = sample;
                        accepted = true;
                        break;
                    }
                }
                if (accepted || !compacted)
                    break;
            }
        }
    }
}

constexpr std::size_t max_fiber_controls = 52;
constexpr std::size_t max_gather_index = 6;

// Fitting and fairing may still leave dense neighbors straddling a narrow
// shell gap. Seat the two handles of that edge together. A shortest point
// projection alone tends to fold one control in front of its neighbor.
void seat_remaining_spans(const SourceAnalysis &a, RootedFiber &fiber, const FiberProfile &profile,
                          bool allocate_control = false) {
    if (profile.scalp_fill)
        return;
    auto &path = fiber.points;
    const auto gather = std::size_t(fiber.gather);
    const auto rail = std::size_t(fiber.surface_rail_start);
    const float mm = a.frame.scene_mm(1.f);
    const auto position = [&](std::size_t j) { return path[j].sample.position; };
    const auto valid = [&](std::size_t start) {
        return fiber_edit_span(a, path[start].sample, path[start + 1].sample,
                               start + 1 <= rail, start < gather);
    };
    for (std::size_t j = gather; j + 1 < path.size(); ++j) {
        if (valid(j))
            continue;
        auto &left = path[j].sample;
        auto &right = path[j + 1].sample;
        const auto p = left.position, q = right.position;
        const bool inland = j + 1 <= rail;
        const auto l_face = left.support.face, r_face = right.support.face;
        const auto component = inland ? invalid_id : r_face >= 0 ? a.faces[r_face].component :
            l_face >= 0 ? a.faces[l_face].component : invalid_id;
        const bool before = j && valid(j - 1);
        const bool after = j + 2 < path.size() && valid(j + 1);
        for (float u : {.50f, .25f, .75f}) {
            const auto x = mix(p, q, u);
            const auto n = unit(mix(left.outward, right.outward, u));
            if (fiber_probe_supported(a, x, n, component, inland))
                continue;
            auto delta = Vec3f{};
            auto gap = std::numeric_limits<float>::infinity();
            if (const auto hit = nearest_exterior(a, x, 13.f * mm, {n, inland ? -1.f : .23f, component})) {
                gap = hit->distance - 2.3f * mm;
                delta = unit(hit->position - x) * gap;
            }
            if (inland) {
                const auto bed = std::max(12.f * mm, .083f * a.cranial.skull_radius);
                if (const auto pin = region_pin(a, x, 6.f * mm)) {
                    const auto foot = scalp_pin_position(a.scalp, *pin);
                    const auto v = foot - x;
                    const float depth = length(v) - bed + .6f * mm;
                    if (depth > 0.f && depth < std::min(gap, 8.f * mm)) {
                        gap = depth;
                        delta = unit(v) * depth;
                    }
                }
            }
            if (gap > 11.f * mm || gap <= 0.f)
                continue;
            const float l = j == gather ? 0.f : 1.f - u;
            const float r = j + 2 == path.size() ? 0.f : u;
            const float size = l * (1.f - u) + r * u;
            if (size <= 0.f)
                continue;
            for (float extra : {1.f, 1.25f, 1.6f}) {
                left.position = p + delta * (extra * l / size);
                right.position = q + delta * (extra * r / size);
                bool monotonic = true;
                for (auto k = std::max<std::size_t>(j - 1, 1); k <= j + 2 && k + 1 < path.size(); ++k)
                    monotonic &= turn_cos(position(k - 1), position(k), position(k + 1)) >= .024f;
                if (monotonic && valid(j) && (!before || valid(j - 1)) && (!after || valid(j + 1)))
                    break;
                left.position = p;
                right.position = q;
            }
            if (length(left.position - p) + length(right.position - q) > 0.f)
                break;
        }
        if (!allocate_control || inland || component < 0 || path.size() >= max_fiber_controls || valid(j))
            continue;
        // If moving an endpoint would bend neighboring spans, keep the
        // endpoints and add a station on the compatible wall of this curl.
        const auto delta = q - p;
        const auto direction = unit(delta);
        std::optional<DraftPoint> station;
        float penalty = std::numeric_limits<float>::infinity();
        for (const float u : {.5f, .36f, .64f, .25f, .75f}) {
            auto point = interpolate(path[j], path[j + 1], u);
            const auto center = point.sample.position;
            const auto normal = point.sample.outward;
            const auto wall = nearest_exterior(a, center, 15.f * mm, {normal, .35f, component});
            if (!wall || !cavity_clear(a, center, wall->position))
                continue;
            for (const float inset : {.55f, 1.2f, .15f}) {
                point.sample = {wall->position - wall->normal * (inset * mm), wall->normal, wall->ref};
                const auto v = point.sample.position;
                const float cost = length(v - center);
                if (cost >= penalty || dot(unit(v - p), direction) < .70f || dot(unit(q - v), direction) < .70f ||
                    turn_cos(p, v, q) < .75f ||
                    (j && turn_cos(position(j - 1), p, v) < .75f) ||
                    (j + 2 < path.size() && turn_cos(v, q, position(j + 2)) < .75f) ||
                    !fiber_edit_span(a, left, point.sample, false, false) ||
                    !fiber_edit_span(a, point.sample, right, false, false))
                    continue;
                penalty = cost;
                station = point;
            }
        }
        if (station) {
            path.insert(path.begin() + j + 1, *station);
            ++j;
        }
    }
}

// The greedy queue can remove a useful witness before discovering that a
// neighboring run cannot be simplified. Search alternative combinations
// of dense stations when a lock exceeds the budget. An arriving edge is the
// state, so every path through it retains the same admissible next turns.
std::vector<std::size_t> find_compact_route(const SourceAnalysis &a, std::span<const DraftPoint> points,
                                           std::span<const float> arc, std::size_t gather, std::size_t rail,
                                           const FiberProfile &profile, std::size_t budget, float min_turn,
                                           bool preserve_witness = true) {
    struct Arrival {
        std::size_t previous;
        std::size_t parent;
        std::size_t count;
        Vec3f tangent;
        float error;
    };
    const auto end = points.size() - 1;
    const float mm = a.frame.scene_mm(1.f);
    std::vector<Arrival> arrivals;
    std::vector<std::vector<std::size_t>> at(points.size());
    const auto position = [&](std::size_t j) { return points[j].sample.position; };
    arrivals.push_back({0, 0, 2, unit(position(1) - position(0)), 0.f});
    at[1].push_back(0);
    for (std::size_t j = 1; j < end; ++j) {
        if (at[j].empty())
            continue;
        // Once sorted, the first compatible arrival is the exact optimum
        // for every outgoing edge from this station.
        std::sort(at[j].begin(), at[j].end(), [&](auto l, auto r) {
            return std::tuple{arrivals[l].count, arrivals[l].error, l} <
                   std::tuple{arrivals[r].count, arrivals[r].error, r};
        });
        const auto limit = std::min(j + (preserve_witness ? 40 : 160),
                                    j < gather ? gather : j < rail && preserve_witness ? rail : end);
        for (auto k = limit; k > j; --k) {
            const auto delta = position(k) - position(j);
            const float span = arc[k] - arc[j];
            const float direct = length(delta);
            const auto ratio = preserve_witness ? .67f : k <= rail ? .15f : .43f;
            if (direct < .05f * mm || (k > j + 1 && direct < ratio * span))
                continue;
            const auto tangent = delta * (1.f / direct);
            std::size_t best = arrivals.size();
            for (auto index : at[j]) {
                const auto &prior = arrivals[index];
                if (prior.count >= (k <= gather ? 7 : budget))
                    break;
                if (dot(tangent, prior.tangent) >= min_turn) {
                    best = index;
                    break;
                }
            }
            if (best == arrivals.size())
                continue;
            const bool interior = k <= rail || profile.scalp_fill;
            if (k > j + 1 && !fiber_edit_span(a, points[j].sample, points[k].sample, interior, k <= gather || profile.scalp_fill))
                continue;
            const float error = arrivals[best].error + (span - direct) + .002f * span * span / mm;
            arrivals.push_back({j, best, arrivals[best].count + 1, tangent, error});
            at[k].push_back(arrivals.size() - 1);
        }
    }
    if (at[end].empty())
        return {};
    auto best = *std::min_element(at[end].begin(), at[end].end(), [&](auto l, auto r) {
        return std::pair{arrivals[l].count, arrivals[l].error} < std::pair{arrivals[r].count, arrivals[r].error};
    });
    std::vector<std::size_t> result{end};
    for (; best; best = arrivals[best].parent)
        result.push_back(arrivals[best].previous);
    result.push_back(0);
    std::reverse(result.begin(), result.end());
    return result;
}

// Fair a short approach with its scalp point and exit fixed. On the part
// banks keep the initial direction and a single convex bend into the lock.
void fair_crown_handoff(const SourceAnalysis &a, RootedFiber &fiber, const FiberProfile &profile) {
    auto &path = fiber.points;
    const auto end = std::size_t(fiber.gather);
    if (end < 3 || end + 1 >= path.size())
        return;
    const auto root = path.front().sample.position, first = path[1].sample.position;
    const auto q = path[end].sample.position;
    const auto initial = unit(first - root);
    const auto forward = unit(path[end + 1].sample.position - q);
    const auto delta = q - root;
    const float mm = a.frame.scene_mm(1.f), span = length(delta);
    const bool bank = on_part(a, root) && !profile.stem;
    if (span < 3.f * mm || span > .63f * a.cranial.skull_radius)
        return;
    constexpr float target_turn = .750f;
    bool sharp = end > max_gather_index;
    for (std::size_t j = 1; j <= end; ++j)
        sharp |= turn_cos(path[j - 1].sample.position, path[j].sample.position,
                          path[j + 1].sample.position) < target_turn;
    if (!sharp)
        return;
    const auto count = std::min(end, max_gather_index);
    std::array<DraftPoint, max_gather_index + 1> prefix{};
    for (std::size_t j = 0; j <= count; ++j)
        prefix[j] = path[j * end / count];
    const auto close_to_approach = [&](Vec3f p) {
        const float limit = std::min(13.f * mm, .27f * span);
        for (std::size_t j = 1; j <= end; ++j) {
            const auto l = path[j - 1].sample.position;
            const auto d = path[j].sample.position - l;
            const auto t = std::clamp(dot(p - l, d) / std::max(dot(d, d), 1e-18f), 0.f, 1.f);
            if (length(p - (l + d * t)) < limit)
                return true;
        }
        return false;
    };
    const auto accept = [&] {
        for (std::size_t j = 1; j <= count; ++j) {
            const auto p0 = prefix[j - 1].sample.position, p1 = prefix[j].sample.position;
            const auto next = j < count ? prefix[j + 1].sample.position : path[end + 1].sample.position;
            if (turn_cos(p0, p1, next) < target_turn || length(p1 - p0) < .05f * mm ||
                !close_to_approach(p1) || (bank && crosses_part(a, p0, p1)) || !scalp_approach_supported(a, p0, p1))
                return false;
        }
        std::copy_n(prefix.begin() + 1, count, path.begin() + 1);
        path.erase(path.begin() + count + 1, path.begin() + end + 1);
        fiber.gather = std::uint32_t(count);
        fiber.surface_rail_start -= std::uint32_t(end - count);
        return true;
    };
    // Fit one cubic, sampling its turning rate as well as its arc length.
    // Closely spaced controls are needed on the bend, not the straight part.
    constexpr std::size_t samples = 48;
    for (const float tilt : {0.f, .25f, .50f, .78f, 1.f}) {
        if (bank && tilt > 0.f)
            break;
        const auto launch = unit(mix(initial, unit(delta), tilt));
        const auto axis = unit(cross(launch, forward));
        for (const float lo : {.36f, .52f, .22f, .72f})
            for (const float hi : {.32f, .48f, .18f, .70f}) {
                const auto h0 = root + launch * (span * lo), h1 = q - forward * (span * hi);
                const auto d0 = h0 - root, d1 = h1 - h0, d2 = q - h1;
                if (bank && length(axis) > .5f &&
                    (dot(cross(d0, d1), axis) < 0.f || dot(cross(d1, d2), axis) < 0.f))
                    continue;
                const auto bezier = [&](float t) {
                    const float u = 1.f - t;
                    return root * (u*u*u) + h0 * (3.f*u*u*t) + h1 * (3.f*u*t*t) + q * (t*t*t);
                };
                std::array<float, samples + 1> stations{};
                auto last = root;
                auto direction = launch;
                for (std::size_t j = 1; j <= samples; ++j) {
                    const auto point = bezier(float(j) / samples);
                    const auto edge = point - last;
                    const auto tangent = unit(edge);
                    stations[j] = stations[j - 1] + length(edge) + .16f * span * length(tangent - direction);
                    last = point;
                    direction = tangent;
                }
                auto next = std::size_t(1);
                for (std::size_t j = 1; j < count; ++j) {
                    const auto station = stations.back() * float(j) / count;
                    while (next < samples && stations[next] < station)
                        ++next;
                    const auto fraction = (station - stations[next - 1]) /
                        std::max(stations[next] - stations[next - 1], 1e-12f);
                    prefix[j].sample.position = bezier((float(next - 1) + fraction) / samples);
                }
                if (bank && dot(unit(prefix[1].sample.position - root), initial) < .965f)
                    continue;
                if (accept())
                    return;
            }
    }
}

// Long traced routes can run around a fold and return to an earlier
// station of the same lock. Remove only a measured, forward reconnection.
// Leave the cranial launch, rail entry, and terminal hook as fitted.
void shorten_repeated_runs(const SourceAnalysis &a, RootedFiber &fiber, const FiberProfile &profile) {
    auto &path = fiber.points;
    if (profile.stem || profile.scalp_fill || path.size() < 65)
        return;
    const auto gather = std::size_t(fiber.gather), rail = std::size_t(fiber.surface_rail_start);
    const float mm = a.frame.scene_mm(1.f), inverse = 1.f / (12.f * mm);
    thread_local std::vector<float> arc;
    arc.resize(path.size());
    arc[0] = 0.f;
    for (std::size_t i = 1; i < path.size(); ++i)
        arc[i] = arc[i - 1] + length(path[i].sample.position - path[i - 1].sample.position);
    if (arc.back() - arc[gather] < 300.f * mm)
        return;
    struct StationEntry {
        int x, y, z;
        std::size_t index;
    };
    thread_local std::vector<StationEntry> stations;
    stations.clear();
    stations.reserve(path.size());
    for (auto i = gather + 1; i + 1 < path.size() && arc.back() - arc[i] > 38.f * mm; ++i) {
        const auto c = cell_at(path[i].sample.position, inverse);
        stations.push_back({c.x, c.y, c.z, i});
    }
    std::sort(stations.begin(), stations.end(), [](const StationEntry &u, const StationEntry &v) {
        if (u.x != v.x) return u.x < v.x;
        if (u.y != v.y) return u.y < v.y;
        if (u.z != v.z) return u.z < v.z;
        return u.index > v.index;
    });
    thread_local std::vector<DraftPoint> retained;
    retained.clear();
    retained.reserve(path.size());
    for (std::size_t i = 0; i < path.size(); ++i) {
        if (i == gather)
            fiber.gather = std::uint32_t(retained.size());
        if (i == rail)
            fiber.surface_rail_start = std::uint32_t(retained.size());
        retained.push_back(path[i]);
        if (i <= gather || i == rail || i + 5 >= path.size())
            continue;
        const auto &start = path[i].sample;
        const auto heading = unit(start.position - retained[retained.size() - 2].sample.position);
        const auto center = cell_at(start.position, inverse);
        const auto limit = i < rail ? rail : path.size() - 1;
        auto next = i + 1;
        for (int x = -1; x <= 1; ++x)
            for (int y = -1; y <= 1; ++y)
                for (int z = -1; z <= 1; ++z) {
                    const int tx = center.x + x, ty = center.y + y, tz = center.z + z;
                    auto hit = std::lower_bound(
                        stations.begin(), stations.end(), StationEntry{tx, ty, tz, 0},
                        [](const StationEntry &u, const StationEntry &v) {
                            if (u.x != v.x) return u.x < v.x;
                            if (u.y != v.y) return u.y < v.y;
                            return u.z < v.z;
                        });
                    for (; hit != stations.end() && hit->x == tx && hit->y == ty && hit->z == tz; ++hit) {
                        const auto k = hit->index;
                        if (k <= next)
                            break; // Sorted descending by index within each cell.
                        if (k >= limit || arc[k] - arc[i] < 68.f * mm)
                            continue;
                        const auto &finish = path[k].sample;
                        const auto delta = finish.position - start.position;
                        const float chord = length(delta);
                        if (chord > 11.5f * mm || chord < .18f * mm ||
                            dot(start.outward, finish.outward) < .48f)
                            continue;
                        const auto incoming = delta * (1.f / chord);
                        const auto outgoing = unit(path[k + 1].sample.position - finish.position);
                        if (dot(heading, incoming) < .72f || dot(incoming, outgoing) < .72f ||
                            !fiber_edit_span(a, start, finish, i < rail, false))
                            continue;
                        next = k;
                    }
                }
        i = next - 1;
    }
    path.assign(retained.begin(), retained.end());
}

// Fit the incoming and outgoing handles of a fixed emergence together.
// The shared tangent and second derivative keep the launch continuous
// without moving either the pinned follicle or the emergence.
void fair_fixed_handoff(const SourceAnalysis &a, RootedFiber &fiber, const FiberProfile &profile) {
    auto &path = fiber.points;
    const auto join = std::size_t(fiber.gather);
    const auto rail = std::size_t(fiber.surface_rail_start);
    constexpr float target = .75f;
    if (join < 3 || join + 2 >= path.size())
        return;
    const auto position = [&](std::size_t j) { return path[j].sample.position; };
    if (turn_cos(position(join - 1), position(join), position(join + 1)) >= target)
        return;
    const float mm = a.frame.scene_mm(1.f);
    for (const auto left : {2u, 3u, 4u}) {
        if (left >= join)
            continue;
        const auto lo = join - left;
        for (const auto right : {2u, 3u, 4u}) {
            const auto hi = join + right;
            if (hi >= path.size() || (rail > join && rail < hi))
                continue;
            const auto p = position(lo), q = position(join), r = position(hi);
            const auto in = unit(q - p), out = unit(r - q);
            const auto t0 = unit(p - position(lo - 1));
            const auto t2 = hi + 1 == path.size() ? unit(r - position(hi - 1)) : unit(position(hi + 1) - r);
            const float first = length(q - p), last = length(r - q);
            if (dot(t0, in) < .10f || dot(t2, out) < .10f || std::min(first, last) < .3f * mm)
                continue;
            for (float blend : {.50f, .32f, .68f}) {
                const auto t1 = unit(mix(in, out, blend));
                if (dot(t1, in) < .55f || dot(t1, out) < .55f)
                    continue;
                std::array<DraftPoint, 9> fit;
                for (auto j = lo; j <= hi; ++j)
                    fit[j - lo] = path[j];
                for (const auto reach : {.82f, .54f, 1.f}) {
                    const FollicleJet start{p, t0 * reach, {}}, pivot{q, t1 * reach, {}}, end{r, t2 * reach, {}};
                    for (auto j = lo + 1; j < join; ++j)
                        fit[j - lo].sample.position = follicle_section(start, pivot, first, float(j - lo) / left);
                    for (auto j = join + 1; j < hi; ++j)
                        fit[j - lo].sample.position = follicle_section(pivot, end, last, float(j - join) / right);
                    const auto at = [&](std::size_t j) { return fit[j - lo].sample.position; };
                    bool valid = turn_cos(position(lo - 1), p, at(lo + 1)) >= target &&
                        (hi + 1 == path.size() || turn_cos(at(hi - 1), r, position(hi + 1)) >= target);
                    for (auto j = lo + 1; valid && j < hi; ++j)
                        valid = length(at(j) - position(j)) <= 5.5f * mm &&
                            turn_cos(at(j - 1), at(j), at(j + 1)) >= target;
                    for (auto j = lo + 1; valid && j <= hi; ++j)
                        valid = fiber_edit_span(a, fit[j - lo - 1].sample, fit[j - lo].sample,
                                                j <= rail, j <= join || profile.scalp_fill);
                    if (valid) {
                        std::copy(fit.begin() + 1, fit.begin() + (hi - lo), path.begin() + lo + 1);
                        return;
                    }
                }
            }
        }
    }
}

// A residual corner on a supported fold can require moving more than one
// control. Refit a short window with shared boundary directions and accept
// it only if every changed segment stays inside the envelope.
void refit_corner_windows(const SourceAnalysis &a, RootedFiber &fiber, const FiberProfile &profile) {
    auto &path = fiber.points;
    constexpr float target_turn = .750f;
    const auto mm = a.frame.scene_mm(1.f);
    const auto pos = [&](std::size_t i) { return path[i].sample.position; };
    for (std::size_t j = 1; j + 1 < path.size(); ++j) {
        if (turn_cos(pos(j - 1), pos(j), pos(j + 1)) >= target_turn)
            continue;
        bool repaired = false;
        for (const auto &wing : {std::array{1u, 2u}, std::array{2u, 1u}, std::array{2u, 2u},
                                 std::array{2u, 3u}, std::array{3u, 2u}, std::array{3u, 3u},
                                 std::array{3u, 4u}, std::array{4u, 3u}, std::array{4u, 4u}}) {
            const auto l = j > wing[0] ? j - wing[0] : 0;
            const auto h = std::min(path.size() - 1, j + wing[1]);
            if (h - l < 2 || (l == 0 && on_part(a, path.front().sample.position)) ||
                (l < fiber.gather && h > fiber.gather) ||
                (l < fiber.surface_rail_start && h > fiber.surface_rail_start))
                continue;
            const auto p = pos(l), q = pos(h);
            const auto left = l ? unit(p - pos(l - 1)) : unit(pos(1) - p);
            const auto right = h + 1 < path.size() ? unit(pos(h + 1) - q) : unit(q - pos(h - 1));
            const auto span = length(q - p);
            std::array<float, 9> arc{};
            for (std::size_t k = l + 1; k <= h; ++k)
                arc[k - l] = arc[k - l - 1] + length(pos(k) - pos(k - 1));
            const auto old_length = arc[h - l];
            if (span < .10f * mm || span > 125.f * mm || span < .5f * old_length)
                continue;
            const bool bed = h <= fiber.gather || profile.scalp_fill;
            const bool inland = h <= fiber.surface_rail_start;
            const auto direction = unit(q - p);
            if (dot(left, direction) < -.25f || dot(right, direction) < -.25f)
                continue;
            std::array<DraftPoint, 9> fit;
            fit[0] = path[l];
            fit[h - l] = path[h];
            for (float reach : {.31f, .43f, .22f, .57f}) {
                const auto a0 = p + left * (reach * span), a1 = q - right * (reach * span);
                for (float parameter : {.65f, .33f, 0.f, 1.f}) {
                    for (std::size_t k = l + 1; k < h; ++k) {
                        const float t = std::lerp(float(k - l) / float(h - l), arc[k - l] / old_length, parameter);
                        const float s = 1.f - t;
                        fit[k - l] = path[k];
                        fit[k - l].sample.position = p * (s * s * s) + a0 * (3.f * s * s * t) +
                            a1 * (3.f * s * t * t) + q * (t * t * t);
                    }
                    const auto before = l ? pos(l - 1) : p - left * span;
                    const auto after = h + 1 < path.size() ? pos(h + 1) : q + right * span;
                    bool valid = turn_cos(before, p, fit[1].sample.position) >= target_turn &&
                        turn_cos(fit[h - l - 1].sample.position, q, after) >= target_turn;
                    for (std::size_t k = l + 1; valid && k < h; ++k) {
                        const auto x = fit[k - l].sample.position;
                        valid = length(x - pos(k)) <= (bed ? 4.5f : 7.f) * mm &&
                            turn_cos(fit[k - l - 1].sample.position, x, fit[k - l + 1].sample.position) >= target_turn;
                    }
                    for (std::size_t k = 1; valid && k <= h - l; ++k)
                        valid = fiber_edit_span(a, fit[k - 1].sample, fit[k].sample, inland, bed);
                    if (!valid)
                        continue;
                    std::copy(fit.begin() + 1, fit.begin() + (h - l), path.begin() + l + 1);
                    repaired = true;
                    break;
                }
                if (repaired)
                    break;
            }
            if (repaired)
                break;
        }
    }
}

// Use the existing follicle and emergence as interpolation constraints. A
// nonuniform partition puts controls where the launch changes direction,
// including a short tangent sample at either end of the cranial route.
void refit_gather_launch(const SourceAnalysis &a, const FiberProfile &profile, RootedFiber &fiber) {
    auto &path = fiber.points;
    const auto gather = std::size_t(fiber.gather);
    if (gather < 2 || gather > max_gather_index || gather + 1 >= path.size())
        return;
    const auto p = path.front().sample.position, q = path[gather].sample.position;
    const auto delta = q - p;
    const float mm = a.frame.scene_mm(1.f);
    const float span = length(delta);
    if (span < 1.f * mm)
        return;
    constexpr float target = .752f;
    float original_arc = 0.f;
    bool sharp = false;
    for (std::size_t j = 1; j <= gather; ++j) {
        const auto left = path[j - 1].sample.position, center = path[j].sample.position;
        original_arc += length(center - left);
        sharp |= turn_cos(left, center, path[j + 1].sample.position) < target;
    }
    if (!sharp)
        return;
    const auto root_direction = unit(path[1].sample.position - p);
    const auto exit_direction = unit(path[gather + 1].sample.position - q);
    const auto axis = unit(delta);
    const bool keep_tangent = profile.stem || on_part(a, p);
    const auto max_controls = std::min(max_gather_index, max_fiber_controls + gather -
        std::min(path.size(), max_fiber_controls));
    std::array<DraftPoint, max_gather_index + 1> prefix{};
    for (std::size_t count = std::max(gather, std::size_t(3)); count <= max_controls; ++count) {
        for (const auto launch_weight : {1.f, .82f, .62f}) {
            if (keep_tangent && launch_weight != 1.f)
                continue;
            const auto initial = unit(mix(axis, root_direction, launch_weight));
            for (const auto tangent_weight : {1.f, .82f, .65f}) {
                const auto tangent = unit(mix(axis, exit_direction, tangent_weight));
                if (dot(tangent, exit_direction) < .87f)
                    continue;
                for (const auto handles : {std::array{.37f, .34f}, std::array{.27f, .27f},
                                           std::array{.17f, .34f}, std::array{.36f, .17f},
                                           std::array{.44f, .42f}, std::array{.17f, .17f}}) {
                    const auto h0 = p + initial * (span * handles[0]);
                    const auto h1 = q - tangent * (span * handles[1]);
                    prefix[0] = path.front();
                    prefix[count] = path[gather];
                    for (std::size_t j = 1; j < count; ++j) {
                        const float t = float(j) / float(count), u = 1.f - t;
                        prefix[j] = interpolate(path.front(), path[gather], t);
                        // The first segment is the follicle jet itself.
                        prefix[j].sample.position = j == 1 ? p + initial * (span * std::min(.18f, 1.8f * handles[0] / count)) :
                            p * (u * u * u) + h0 * (3.f * u * u * t) + h1 * (3.f * u * t * t) + q * (t * t * t);
                    }
                    float arc = 0.f;
                    bool supported = true;
                    for (std::size_t j = 1; j <= count && supported; ++j) {
                        const auto prev = prefix[j - 1].sample.position, knot = prefix[j].sample.position;
                        const auto next = j < count ? prefix[j + 1].sample.position : path[gather + 1].sample.position;
                        arc += length(knot - prev);
                        supported = turn_cos(prev, knot, next) >= target &&
                            (!keep_tangent || !crosses_part(a, prev, knot)) &&
                            scalp_approach_supported(a, prev, knot);
                    }
                    if (!supported || arc < .70f * original_arc || arc > 1.10f * original_arc)
                        continue;
                    path.erase(path.begin() + 1, path.begin() + gather);
                    path.insert(path.begin() + 1, prefix.begin() + 1, prefix.begin() + count);
                    fiber.gather = std::uint32_t(count);
                    fiber.surface_rail_start += std::uint32_t(count - gather);
                    return;
                }
            }
        }
    }
}
// Fit supported shortcuts and fillets together. Each graph transition
// accounts for the controls needed to turn through its shared station.
void fit_supported_corners(const SourceAnalysis &a, const FiberProfile &profile, RootedFiber &fiber) {
    constexpr float smooth_cos = .750f;
    constexpr std::size_t reach = 12;
    const auto &path = fiber.points;
    const auto n = path.size(), gather = std::size_t(fiber.gather), rail = std::size_t(fiber.surface_rail_start);
    if (gather < 2 || gather >= rail + 1 || rail >= n || n < gather + 2)
        return;
    const float mm = a.frame.scene_mm(1.f);
    const auto position = [&](std::size_t index) { return path[index].sample.position; };
    const auto supported = [&](const DraftPoint &left, const DraftPoint &right, std::size_t end, bool crosses_rail = false) {
        const bool root_bed = end <= gather || profile.scalp_fill;
        if (end <= gather && on_part(a, path.front().sample.position) &&
            crosses_part(a, left.sample.position, right.sample.position))
            return false;
        return fiber_edit_span(a, left.sample, right.sample, end <= rail && !crosses_rail, root_bed);
    };
    struct Corner {
        std::array<DraftPoint, 3> points{};
        std::size_t count{};
        std::size_t gather_site{};
    };
    const auto round_corner = [&](std::size_t l, std::size_t j, std::size_t r) {
        const auto incoming = position(j) - position(l), outgoing = position(r) - position(j);
        const float turn = j ? dot(unit(incoming), unit(outgoing)) : 1.f;
        if (turn >= smooth_cos)
            return Corner{{path[j]}, 1, 0};
        if (turn < -.42f)
            return Corner{};
        const float left = length(incoming), right = length(outgoing);
        const float largest = std::min({.38f * left, .38f * right, 3.8f * mm});
        const bool at_gather = j == gather;
        for (const float factor : {1.f, .66f, .4f, .23f, .12f}) {
            const float trim = largest * factor;
            if (trim < .048f * mm)
                break;
            auto entry = interpolate(path[j], path[l], trim / left);
            auto exit = interpolate(path[j], path[r], trim / right);
            if (at_gather) {
                // Keep the cranial bind station fixed and rotate the two
                // handles together. Such a fillet need not move the pin.
                const auto tangent = unit(unit(incoming) + unit(outgoing));
                entry.sample.position = position(j) - tangent * (.61f * trim);
                exit.sample.position = position(j) + tangent * (.61f * trim);
            } else if (turn_cos(position(l), entry.sample.position, exit.sample.position) >= smooth_cos &&
                       turn_cos(entry.sample.position, exit.sample.position, position(r)) >= smooth_cos &&
                       supported(entry, exit, j, j == rail)) {
                return Corner{{entry, exit}, 2, 0};
            }
            auto middle = path[j];
            if (!at_gather)
                middle.sample.position = (entry.sample.position + exit.sample.position) * .25f + position(j) * .5f;
            if (turn_cos(position(l), entry.sample.position, middle.sample.position) >= smooth_cos &&
                turn_cos(entry.sample.position, middle.sample.position, exit.sample.position) >= smooth_cos &&
                turn_cos(middle.sample.position, exit.sample.position, position(r)) >= smooth_cos &&
                supported(entry, middle, j, j == rail && !at_gather) &&
                supported(middle, exit, at_gather ? j + 1 : j, j == rail))
                return Corner{{entry, middle, exit}, 3, at_gather ? 1u : 0u};
        }
        return Corner{};
    };
    struct Arrival {
        float score = std::numeric_limits<float>::infinity();
        std::size_t controls{};
        std::size_t parent{};
        std::size_t new_gather{};
        Corner corner;
    };
    std::vector<std::array<Arrival, reach + 1>> arrivals(n);
    arrivals[0][0].score = 0.f;
    for (std::size_t j = 0; j + 1 < n; ++j) {
        const auto &current = arrivals[j];
        if (std::none_of(current.begin(), current.end(), [](const Arrival &state) { return std::isfinite(state.score); }))
            continue;
        const auto next_limit = j == 0 ? 1 : std::min(n - 1, j + reach);
        for (auto r = j + 1; r <= next_limit && !(j < gather && r > gather) && !(j < rail && r > rail); ++r) {
            const auto span = position(r) - position(j);
            const float span_sq = dot(span, span);
            if (span_sq < .0023f * mm * mm)
                continue;
            float deviation = 0.f;
            for (auto k = j + 1; k < r; ++k) {
                const auto offset = position(k) - position(j);
                const float u = std::clamp(dot(offset, span) / span_sq, 0.f, 1.f);
                deviation = std::max(deviation, length(offset - span * u));
            }
            const float limit = (r <= gather ? 3.8f : profile.stem ? 1.7f : 4.8f) * mm;
            if (r > j + 1 && (deviation > limit || !supported(path[j], path[r], r)))
                continue;
            auto &destination = arrivals[r][r - j];
            for (std::size_t distance = j ? 1 : 0; distance <= std::min(j, reach); ++distance) {
                const auto &prior = current[distance];
                if (!std::isfinite(prior.score) || prior.controls + 2 > max_fiber_controls)
                    continue;
                const auto corner = round_corner(j - distance, j, r);
                if (!corner.count)
                    continue;
                const auto controls = prior.controls + corner.count;
                const auto new_gather = j == gather ? prior.controls + corner.gather_site : prior.new_gather;
                if ((j < gather && controls > max_gather_index) || new_gather > max_gather_index ||
                    controls + 1 + (j >= gather && new_gather < 3 ? 3 - new_gather : 0) > max_fiber_controls)
                    continue;
                const auto &begin = corner.points.front();
                if (j && (corner.count > 1 || prior.corner.count > 1)) {
                    const auto &end = prior.corner.points[prior.corner.count - 1];
                    if (!supported(end, begin, j))
                        continue;
                    const auto &previous = prior.corner.points[prior.corner.count > 1 ? prior.corner.count - 2 : 0];
                    const auto &after = corner.points[corner.count > 1 ? 1 : 0];
                    if ((prior.corner.count > 1 && turn_cos(previous.sample.position, end.sample.position,
                                                             begin.sample.position) < smooth_cos) ||
                        (corner.count > 1 && turn_cos(end.sample.position, begin.sample.position,
                                                       after.sample.position) < smooth_cos))
                        continue;
                }
                const float score = prior.score + float(corner.count) + .09f * deviation / mm;
                if (score < destination.score)
                    destination = {score, controls, distance, new_gather, corner};
            }
        }
    }
    std::size_t arrival = 0;
    for (std::size_t i = 1; i <= reach; ++i) {
        const auto &state = arrivals.back()[i];
        if (!std::isfinite(state.score))
            continue;
        if (state.corner.count > 1 && !supported(state.corner.points[state.corner.count - 1], path.back(), n - 1))
            continue;
        if (state.score < arrivals.back()[arrival].score)
            arrival = i;
    }
    if (!arrival)
        return;
    std::vector<DraftPoint> fitted{path.back()};
    const auto gather_at = arrivals.back()[arrival].new_gather;
    auto rail_from_tip = rail + 1 == n ? std::size_t(1) : 0;
    for (auto j = n - 1; j != 0;) {
        const auto &state = arrivals[j][arrival];
        j -= arrival;
        for (auto k = state.corner.count; k > 0; --k)
            fitted.push_back(state.corner.points[k - 1]);
        if (j == rail)
            rail_from_tip = fitted.size() - (rail == gather ? state.corner.gather_site : 0);
        arrival = state.parent;
    }
    if (!rail_from_tip)
        return;
    const auto rail_at = fitted.size() - rail_from_tip;
    std::reverse(fitted.begin(), fitted.end());
    for (std::size_t j = 1; j + 1 < fitted.size(); ++j)
        if (turn_cos(fitted[j - 1].sample.position, fitted[j].sample.position,
                     fitted[j + 1].sample.position) < smooth_cos)
            return;
    fiber.gather = std::uint32_t(gather_at);
    fiber.surface_rail_start = std::uint32_t(rail_at);
    fiber.points = std::move(fitted);
}
// When the last cranial edge is very short, fitting the two sides of
// emergence independently can leave a sharp turn at their common knot.
void fair_emergence(const SourceAnalysis &a, RootedFiber &fiber, const FiberProfile &profile) {
    auto &path = fiber.points;
    const auto join = std::size_t(fiber.gather);
    if (join < 2 || join + 2 >= path.size())
        return;
    const float mm = a.frame.scene_mm(1.f);
    constexpr float target = .752f;
    const auto at = [&](std::size_t i) { return path[i].sample.position; };
    const auto turn = [&](std::size_t i) { return turn_cos(at(i - 1), at(i), at(i + 1)); };
    const auto begin = std::max<std::size_t>(1, join > 3 ? join - 3 : 1);
    const auto end = std::min(path.size() - 2, join + 2);
    const auto emergence = at(join);
    const bool preserve_tangent = profile.stem || on_part(a, at(0));
    const auto deviation = [&](std::size_t first, std::size_t last) {
        float cost = 0.f;
        for (auto i = first; i <= last; ++i) {
            const float excess = std::max(0.f, target - turn(i));
            cost += excess * excess;
        }
        return cost;
    };
    const auto support = [&](std::size_t i) {
        const auto &p = path[i - 1].sample, &q = path[i].sample;
        return (!preserve_tangent || i > join || !crosses_part(a, p.position, q.position)) &&
            fiber_edit_span(a, p, q, i <= fiber.surface_rail_start, i <= join || profile.scalp_fill);
    };
    for (int pass = 0; pass < 4 && deviation(begin, end) > 0.f; ++pass) {
        bool improved = false;
        for (auto j = begin; j <= end; ++j) {
            if (turn(j) >= target)
                continue;
            const auto pivot = at(j);
            const auto left = at(j - 1), right = at(j + 1);
            const float len0 = length(pivot - left), len1 = length(right - pivot);
            const auto tangent = unit(unit(pivot - left) + unit(right - pivot));
            for (const auto k : {j, j > 1 ? j - 1 : j, j + 1}) {
                if (k + 1 >= path.size() || (k == 1 && preserve_tangent) || (k == join && profile.stem))
                    continue;
                auto &sample = path[k].sample;
                const auto p = sample.position;
                const auto previous = at(k - 1), next = at(k + 1);
                const float x = length(p - previous), y = length(next - p);
                const auto balanced = mix(previous, next, x / std::max(x + y, 1e-12f));
                const auto desired = k == j ? balanced : pivot + tangent * (k < j ? -len0 : len1);
                const auto delta = desired - p;
                const float maximum = (k == join ? 1.0f : k < join ? 2.2f : 2.8f) * mm;
                const auto move = delta * std::min(1.f, maximum / std::max(length(delta), 1e-12f));
                const auto first = std::max<std::size_t>(1, k - 1);
                const auto last = std::min(k + 1, path.size() - 2);
                const float cost = deviation(first, last);
                for (const float t : {1.f, .80f, .62f, .44f, .25f}) {
                    sample.position = p + move * t;
                    if (k == join && length(sample.position - emergence) > mm) {
                        sample.position = p;
                        continue;
                    }
                    bool monotone = true;
                    for (auto i = first; i <= last; ++i)
                        monotone &= turn(i) > .020f;
                    if (monotone && deviation(first, last) < cost - 1e-6f && support(k) && support(k + 1)) {
                        improved = true;
                        break;
                    }
                    sample.position = p;
                }
            }
        }
        if (!improved)
            break;
    }
}
// Some corners can only be rounded by moving two or more neighbors at once.
// Search a small set of displacements on either side of each sharp joint.
// An arriving segment is the state because the next turn depends on it.
bool refit_corner_corridor(const SourceAnalysis &a, const FiberProfile &profile, RootedFiber &fiber) {
    auto &path = fiber.points;
    const auto n = path.size();
    const auto gather = std::size_t(fiber.gather);
    const float mm = a.frame.scene_mm(1.f);
    constexpr float target = .750f;
    const auto position = [&](std::size_t i) { return path[i].sample.position; };
    const bool part = on_part(a, position(0));
    std::vector<std::size_t> bad;
    for (std::size_t i = 1; i + 1 < n; ++i)
        if (turn_cos(position(i - 1), position(i), position(i + 1)) < target)
            bad.push_back(i);
    if (bad.empty())
        return true;
    struct Candidate {
        PathSample sample;
        float cost;
    };
    std::vector<std::vector<Candidate>> candidates(n);
    for (std::size_t i = 0; i < n; ++i)
        candidates[i].push_back({path[i].sample, 0.f});
    const auto add = [&](std::size_t i, Vec3f q) {
        if (i == 0 || i == gather || i + 1 >= n || candidates[i].size() >= 36)
            return;
        const auto initial = path[i].sample;
        const auto delta = q - initial.position;
        if (i == 1 && (part || profile.stem) && dot(unit(q - position(0)), unit(position(1) - position(0))) < .9999f)
            return;
        if (length(delta) > (profile.stem ? 2.7f : i <= gather ? 5.2f : 6.4f) * mm)
            return;
        for (const auto &entry : candidates[i])
            if (length(q - entry.sample.position) <= .06f * mm)
                return;
        auto sample = initial;
        sample.position = q;
        if (i > gather && i > fiber.surface_rail_start && initial.support.face >= 0 &&
            !fiber_probe_supported(a, q, initial.outward, a.faces[initial.support.face].component, false))
            return;
        candidates[i].push_back({sample, dot(delta, delta) / (mm * mm)});
    };
    std::vector<bool> active(n);
    for (auto j : bad) {
        const auto p = position(j), previous = position(j - 1), next = position(j + 1);
        const float left = length(p - previous), right = length(next - p);
        const auto tangent = unit(unit(p - previous) + unit(next - p));
        for (auto k = std::max<std::size_t>(1, j > 2 ? j - 2 : 1); k <= j + 2 && k + 1 < n; ++k)
            active[k] = true;
        for (const float amount : {.30f, .55f, .80f, 1.f}) {
            add(j - 1, mix(previous, p - tangent * left, amount));
            add(j + 1, mix(next, p + tangent * right, amount));
        }
    }
    for (std::size_t i = 1; i + 1 < n; ++i) {
        if (!active[i] || i == gather)
            continue;
        const auto p = position(i), before = position(i - 1), after = position(i + 1);
        const float h0 = length(p - before), h1 = length(after - p);
        const auto target_point = mix(before, after, h0 / std::max(h0 + h1, 1e-12f));
        const auto side = unit(cross(unit(after - before), path[i].sample.outward));
        for (const float amount : {.26f, .50f, .76f, 1.f}) {
            const auto q = mix(p, target_point, amount);
            add(i, mix(p, before, .52f * amount));
            add(i, mix(p, after, .52f * amount));
            add(i, q);
            add(i, q + side * (.72f * mm));
            add(i, q - side * (.72f * mm));
            if (i > gather) {
                const auto normal = path[i].sample.outward;
                const auto face = path[i].sample.support.face;
                const auto component = face >= 0 ? a.faces[face].component : invalid_id;
                if (const auto hit = nearest_exterior(a, q, 6.5f * mm, {normal, .28f, component}))
                    add(i, hit->position + hit->normal * (1.4f * mm));
            }
        }
    }
    struct Arrival {
        float cost = std::numeric_limits<float>::infinity();
        std::size_t previous{};
    };
    std::vector<std::vector<Arrival>> states(n);
    states[0].resize(1);
    states[0][0].cost = 0.f;
    for (std::size_t i = 1; i < n; ++i) {
        const auto &from = candidates[i - 1];
        const auto &to = candidates[i];
        const auto &last = i > 1 ? candidates[i - 2] : candidates[0];
        states[i].resize(from.size() * to.size());
        bool reachable = false;
        for (std::size_t j = 0; j < from.size(); ++j) {
            const auto &left = from[j].sample;
            for (std::size_t k = 0; k < to.size(); ++k) {
                const auto &right = to[k].sample;
                if (length(right.position - left.position) < .055f * mm)
                    continue;
                auto &best = states[i][k * from.size() + j];
                for (std::size_t l = 0; l < last.size(); ++l) {
                    const auto &prior = states[i - 1][j * last.size() + l];
                    const float cost = prior.cost + to[k].cost;
                    if (cost >= best.cost || (i > 1 && turn_cos(last[l].sample.position, left.position, right.position) < target))
                        continue;
                    best = {cost, l};
                }
                if (!std::isfinite(best.cost))
                    continue;
                if ((j || k) && ((part && i <= gather && crosses_part(a, left.position, right.position)) ||
                    !fiber_edit_span(a, left, right, i <= fiber.surface_rail_start, i <= gather || profile.scalp_fill))) {
                    best = {};
                    continue;
                }
                reachable = true;
            }
        }
        if (!reachable)
            return false;
    }
    const auto &last = states.back();
    const auto best = std::min_element(last.begin(), last.end(), [](const auto &left, const auto &right) {
        return left.cost < right.cost;
    });
    std::size_t j = std::size_t(best - last.begin()), k = 0;
    for (std::size_t i = n - 1; i; --i) {
        path[i].sample = candidates[i][k].sample;
        const auto previous = states[i][k * candidates[i - 1].size() + j].previous;
        k = j;
        j = previous;
    }
    return true;
}
// A submillimetre step can carry most of the curvature of an otherwise
// smooth run. Collapse the cluster only when its replacement is supported
// and its two boundary turns are still smooth.
void merge_micro_steps(const SourceAnalysis &a, const FiberProfile &profile, RootedFiber &fiber) {
    auto &path = fiber.points;
    const float mm = a.frame.scene_mm(1.f);
    constexpr float smooth_cos = .750f;
    const bool hold_jet = profile.stem || on_part(a, path.front().sample.position);
    const auto p = [&](std::size_t i) { return path[i].sample.position; };
    const auto support = [&](const PathSample &from, const PathSample &to, std::size_t end) {
        return (!hold_jet || end > fiber.gather || !crosses_part(a, from.position, to.position)) &&
            fiber_edit_span(a, from, to, end <= fiber.surface_rail_start, end <= fiber.gather || profile.scalp_fill);
    };
    for (int pass = 0; pass < 3; ++pass) {
        bool changed = false;
        for (std::size_t j = 1; j + 1 < path.size(); ++j) {
            const float bend = turn_cos(p(j - 1), p(j), p(j + 1));
            const bool proximal = j < fiber.gather && fiber.gather > max_gather_index;
            const bool budget = path.size() > max_fiber_controls;
            if (bend >= smooth_cos && !proximal && !budget)
                continue;
            const float short_side = std::min(length(p(j) - p(j - 1)), length(p(j + 1) - p(j)));
            if (short_side > .80f * mm && !proximal && !budget)
                continue;
            bool repaired = false;
            for (const auto window : {std::array{1u, 1u}, std::array{2u, 1u}, std::array{1u, 2u},
                                      std::array{2u, 2u}, std::array{3u, 2u}, std::array{2u, 3u}}) {
                const auto lo = j > window[0] ? j - window[0] : 0;
                const auto hi = std::min(path.size() - 1, j + window[1]);
                if ((hold_jet && lo == 0) || (lo < fiber.gather && hi > fiber.gather) ||
                    (lo < fiber.surface_rail_start && hi > fiber.surface_rail_start) ||
                    (hi <= fiber.gather && fiber.gather < hi - lo + 2) || path.size() - (hi - lo - 1) < 18)
                    continue;
                const auto l = p(lo), r = p(hi);
                const auto span = r - l;
                const float len = length(span);
                if (len < .08f * mm || (!budget && !proximal && len > 35.f * mm) ||
                    (lo && turn_cos(p(lo - 1), l, r) < smooth_cos) ||
                    (hi + 1 < path.size() && turn_cos(l, r, p(hi + 1)) < smooth_cos))
                    continue;
                const auto axis = span * (1.f / len);
                const float limit = (budget || proximal ? 3.5f : 2.f) * mm;
                bool traces_lock = true;
                for (auto k = lo + 1; k < hi; ++k) {
                    const auto x = p(k) - l;
                    traces_lock &= length(x - axis * std::clamp(dot(x, axis), 0.f, len)) <= limit;
                }
                if (!traces_lock || !support(path[lo].sample, path[hi].sample, hi))
                    continue;
                const auto removed = std::uint32_t(hi - lo - 1);
                path.erase(path.begin() + lo + 1, path.begin() + hi);
                if (hi <= fiber.gather)
                    fiber.gather -= removed;
                if (hi <= fiber.surface_rail_start)
                    fiber.surface_rail_start -= removed;
                j = lo;
                changed = repaired = true;
                break;
            }
            if (repaired || short_side > .80f * mm)
                continue;
            // Keep the station when eliminating it would bypass the rail.
            // Instead, move one handle a fraction of a millimetre.
            for (const auto k : {j, j > 1 ? j - 1 : j, j + 1}) {
                if ((hold_jet && k == 1) || k == fiber.gather || k + 1 >= path.size())
                    continue;
                const auto original = p(k), before = p(k - 1), after = p(k + 1);
                const float d0 = length(original - before), d1 = length(after - original);
                const auto delta = mix(before, after, d0 / std::max(d0 + d1, 1e-12f)) - original;
                const auto displacement = delta * std::min(1.f, .8f * mm / std::max(length(delta), 1e-12f));
                auto moved = path[k].sample;
                for (const float t : {1.f, .77f, .53f, .30f}) {
                    const auto q = moved.position = original + displacement * t;
                    if (turn_cos(before, q, after) < smooth_cos ||
                        (k > 1 && turn_cos(p(k - 2), before, q) < smooth_cos) ||
                        (k + 2 < path.size() && turn_cos(q, after, p(k + 2)) < smooth_cos) ||
                        !support(path[k - 1].sample, moved, k) || !support(moved, path[k + 1].sample, k + 1))
                        continue;
                    path[k].sample = moved;
                    changed = repaired = true;
                    break;
                }
                if (repaired)
                    break;
            }
        }
        if (!changed)
            break;
    }
}
// Refit an unsupported run as a group. Project neighboring stations to
// the measured sheet together, testing the joins to both fixed handles.
void refit_unsupported_runs(const SourceAnalysis &a, RootedFiber &fiber, const FiberProfile &profile) {
    if (profile.scalp_fill)
        return;
    auto &path = fiber.points;
    const auto n = path.size(), gather = std::size_t(fiber.gather), rail = std::size_t(fiber.surface_rail_start);
    if (n < gather + 3)
        return;
    const float mm = a.frame.scene_mm(1.f);
    constexpr float smooth_cos = .750f;
    const auto supported = [&](const PathSample &p, const PathSample &q, std::size_t end) {
        return fiber_edit_span(a, p, q, end <= rail, end <= gather);
    };
    const auto valid = [&](std::size_t i) {
        return supported(path[i - 1].sample, path[i].sample, i);
    };
    struct Candidate {
        PathSample sample;
        float cost;
    };
    struct Arrival {
        float cost{std::numeric_limits<float>::infinity()};
        std::size_t previous{};
    };
    const auto refit = [&](std::size_t first, std::size_t last) {
        const auto count = last + 1 - first;
        std::vector<std::vector<Candidate>> stations(count);
        for (std::size_t j = first; j <= last; ++j) {
            const auto &sample = path[j].sample;
            auto &choices = stations[j - first];
            choices.push_back({sample, 0.f});
            if (j == first || j == last || j == gather)
                continue;
            const auto add = [&](PathSample q) {
                const auto delta = q.position - sample.position;
                const float movement = length(delta);
                if (movement < .09f * mm || movement > 19.f * mm || !cavity_clear(a, sample.position, q.position))
                    return;
                if (std::any_of(choices.begin(), choices.end(), [&](const Candidate &entry) {
                    return length(entry.sample.position - q.position) < .10f * mm;
                }))
                    return;
                choices.push_back({q, dot(delta, delta) / (mm * mm)});
            };
            const auto p = path[j - 1].sample.position, q = path[j + 1].sample.position;
            const float before = length(sample.position - p), after = length(q - sample.position);
            const auto fair = mix(p, q, before / std::max(before + after, 1e-12f));
            const auto component = sample.support.face >= 0 ? a.faces[sample.support.face].component : invalid_id;
            const auto limits = SurfaceFilter{sample.outward, .28f, component};
            for (const auto target : {sample.position, mix(sample.position, fair, .65f),
                                      mix(sample.position, p, .28f), mix(sample.position, q, .28f), fair}) {
                auto moved = sample;
                moved.position = target;
                add(moved);
                const auto hit = nearest_exterior(a, target, 19.f * mm, limits);
                if (!hit)
                    continue;
                for (const float inset : {.25f, 1.20f, 2.25f}) {
                    const auto seated = hit->position - hit->normal * (inset * mm);
                    add({seated, hit->normal, hit->ref});
                    moved.position = mix(target, seated, .65f);
                    add(moved);
                }
            }
        }
        std::vector<std::vector<Arrival>> arrivals(count);
        arrivals[0].resize(1);
        arrivals[0][0].cost = 0.f;
        for (std::size_t i = 1; i < count; ++i) {
            const auto &from = stations[i - 1], &to = stations[i];
            const auto &prefix = i < 2 ? stations.front() : stations[i - 2];
            auto &next = arrivals[i];
            next.resize(from.size() * to.size());
            bool reachable = false;
            for (std::size_t j = 0; j < from.size(); ++j)
                for (std::size_t k = 0; k < to.size(); ++k) {
                    const auto &left = from[j].sample, &right = to[k].sample;
                    const auto end = first + i;
                    if (length(right.position - left.position) < .055f * mm ||
                        (i == 1 && first && turn_cos(path[first - 1].sample.position, left.position, right.position) < smooth_cos) ||
                        (end == last && end + 1 < n && turn_cos(left.position, right.position, path[end + 1].sample.position) < smooth_cos))
                        continue;
                    auto &best = next[k * from.size() + j];
                    for (std::size_t l = 0; l < prefix.size(); ++l) {
                        const float cost = arrivals[i - 1][j * prefix.size() + l].cost + to[k].cost;
                        if (cost >= best.cost || (i > 1 && turn_cos(prefix[l].sample.position, left.position, right.position) < smooth_cos))
                            continue;
                        best = {cost, l};
                    }
                    if (std::isfinite(best.cost) && supported(left, right, end))
                        reachable = true;
                    else
                        best = {};
                }
            if (!reachable)
                return false;
        }
        const auto &end = arrivals.back();
        const auto best = std::min_element(end.begin(), end.end(), [](Arrival u, Arrival v) { return u.cost < v.cost; });
        std::size_t j = best - end.begin(), k = 0;
        for (std::size_t i = count - 1; i; --i) {
            path[first + i].sample = stations[i][k].sample;
            const auto previous = arrivals[i][k * stations[i - 1].size() + j].previous;
            k = j;
            j = previous;
        }
        return true;
    };
    for (auto j = gather + 1; j < n; ++j) {
        if (valid(j))
            continue;
        auto end = j + 1;
        while (end < n && !valid(end))
            ++end;
        for (const auto padding : {1u, 2u, 3u}) {
            const auto from = j > gather + padding ? j - 1 - padding : gather;
            const auto to = std::min(n - 1, end - 1 + padding);
            if (to > from + 1 && to <= from + 21 && refit(from, to))
                break;
        }
        j = end - 1;
    }
}
// Split an existing straight span to meet the minimum station count
// without creating a bend or moving the emergence.
void ensure_station_floor(RootedFiber &fiber) {
    auto &path = fiber.points;
    while (fiber.gather < 3 || path.size() < 18) {
        if (path.size() >= max_fiber_controls)
            return;
        const bool gather = fiber.gather < 3;
        const auto begin = gather ? 1u : fiber.gather + 1;
        const auto end = gather ? fiber.gather + 1 : path.size();
        std::size_t longest = begin;
        float span = 0.f;
        for (auto j = std::size_t(begin); j < end; ++j) {
            const auto d = length(path[j].sample.position - path[j - 1].sample.position);
            if (d > span) {
                span = d;
                longest = j;
            }
        }
        if (span <= 1e-8f)
            return;
        auto point = interpolate(path[longest - 1], path[longest], .5f);
        path.insert(path.begin() + longest, point);
        if (longest <= fiber.gather)
            ++fiber.gather;
        if (longest <= fiber.surface_rail_start)
            ++fiber.surface_rail_start;
    }
}
bool compact_authored_entry(const SourceAnalysis &a, ScalpPin pin, RootedFiber &fiber) {
    auto &path = fiber.points;
    const float mm = a.frame.canonical_mm(1.f);
    const auto remove = [&](std::size_t i) {
        path.erase(path.begin() + i);
        fiber.authored_shell_entry -= i < fiber.authored_shell_entry;
        fiber.gather -= i < fiber.gather;
        fiber.surface_rail_start = fiber.gather;
    };
    // Preserve the first free control and both measured handoffs. Remove
    // small redundant steps first and use the ordinary support checks beyond
    // the entry. The whole resulting prefix is checked again below.
    for (;;) {
        const bool proximal_budget = fiber.gather > max_gather_index;
        const bool total_budget = path.size() > max_fiber_controls;
        std::size_t best = path.size();
        float best_error = .9f * mm;
        for (std::size_t i = 2; i + 1 < path.size(); ++i) {
            if (i == fiber.authored_shell_entry || i == fiber.gather || (proximal_budget && i > fiber.gather))
                continue;
            const auto &left = path[i - 1].sample;
            const auto &right = path[i + 1].sample;
            const auto p = path[i].sample.position;
            const auto delta = right.position - left.position;
            const float span = length(delta);
            const float short_step = std::min(length(p - left.position), length(right.position - p));
            if ((!proximal_budget && !total_budget && (i < fiber.gather || short_step >= 2.015f * mm)) ||
                span < .055f * mm || (i > fiber.gather && (span < 2.015f * mm || span > 25.95f * mm)))
                continue;
            const auto direction = delta * (1.f / span);
            const auto creates_corner = [&](Vec3f before, Vec3f after) {
                return dot(unit(before), unit(after)) < .744f;
            };
            if (creates_corner(left.position - path[i - 2].sample.position, delta) ||
                (i + 2 < path.size() && creates_corner(delta, path[i + 2].sample.position - right.position)))
                continue;
            const float error = length(p - left.position - direction * std::clamp(dot(p - left.position, direction), 0.f, span));
            if (error >= best_error)
                continue;
            if (i > fiber.authored_shell_entry && !fiber_edit_span(a, left, right, i < fiber.gather, i < fiber.gather))
                continue;
            best = i;
            best_error = error;
        }
        if (best == path.size()) {
            if (proximal_budget || total_budget)
                return false;
            break;
        }
        remove(best);
    }
    return authored_root_prefix_supported(a, pin, std::span(path).first(fiber.authored_shell_entry + 1));
}

void compact_fiber(const SourceAnalysis &a, const SolveOptions &o, const FiberProfile &profile,
                   RootedFiber &fiber) {
    if (fiber.authored_shell_entry)
        return; // The entry and hidden approach have already been compacted and checked.
    if (!profile.stem)
        locate_gather_exit(a, fiber);
    shorten_repeated_runs(a, fiber, profile);
    seat_fiber(a, fiber, profile);
    if (!profile.stem)
        return;
    fair_fiber(a, fiber, profile, false);
    const auto &points = fiber.points;
    const auto n = points.size(), gather = std::size_t(fiber.gather);
    const auto rail = std::size_t(fiber.surface_rail_start);
    const float mm = a.frame.scene_mm(1.f);
    const auto p = [&](std::size_t i) { return points[i].sample.position; };
    const auto supported = [&](std::size_t l, std::size_t r) {
        return fiber_edit_span(a, points[l].sample, points[r].sample, r <= rail, r <= gather || profile.scalp_fill);
    };
    struct Control {
        std::size_t previous, next;
        std::uint32_t revision{};
        bool fixed{};
    };
    struct Removal {
        float error;
        std::size_t index;
        std::uint32_t revision;
        bool operator<(const Removal &other) const {
            return std::pair{error, index} > std::pair{other.error, other.index};
        }
    };
    std::vector<Control> controls(n);
    std::vector<float> arc(n);
    float turning = 0.f;
    for (std::size_t i = 0; i < n; ++i) {
        controls[i] = {i ? i - 1 : 0, std::min(i + 1, n - 1), 0,
                       i < 2 || i + 1 == n || i == gather || i == rail};
        if (i)
            arc[i] = arc[i - 1] + length(p(i) - p(i - 1));
        if (i > gather && i + 1 < n)
            turning += std::max(0.f, length(unit(p(i) - p(i - 1)) - unit(p(i + 1) - p(i))) - .18f);
    }
    const float extent = (arc.back() - arc[gather]) / std::max(mm, .95f * a.frame.canonical_mm(1.f));
    const float length_budget = 19.2f + .038f * std::min(180.f, extent) + .023f * std::max(0.f, extent - 180.f);
    auto target = std::size_t(std::clamp(std::round(float(o.points_per_curve) / 32.f *
                                                        (length_budget + .27f * turning)),
                                              profile.stem ? 35.f : 22.f, profile.stem ? 36.f : 44.f));
    if (profile.stem) {
        // Preserve the tight convex turn where a raised ribbon leaves its
        // attachment. The long loose locks use the regular length budget.
        target = std::max(target, std::size_t(40));
    }
    const auto gather_target = std::size_t(std::clamp(std::round(3.f + arc[gather] / (13.f * mm)), 3.f, 6.f));
    const auto shortcut_score = [&](std::size_t l, std::size_t r) {
        const auto left = controls[l].previous, right = controls[r].next;
        const auto delta = p(r) - p(l);
        const float d2 = std::max(dot(delta, delta), 1e-20f);
        float deviation = 0.f;
        for (auto j = l + 1; j < r; ++j) {
            const auto offset = p(j) - p(l);
            const float u = std::clamp(dot(offset, delta) / d2, 0.f, 1.f);
            deviation = std::max(deviation, length(offset - delta * u));
        }
        const auto joint = std::min(l ? turn_cos(p(left), p(l), p(r)) : 1.f,
                                    r + 1 < n ? turn_cos(p(l), p(r), p(right)) : 1.f);
        const float span = arc[r] - arc[l];
        const float penalty = 110.f * mm * std::max(0.f, .84f - joint);
        return std::pair{deviation + .075f * span + .24f * std::max(0.f, span - std::sqrt(d2)) + penalty, joint};
    };
    auto count = n, prefix = gather;
    auto erase_span = [&](std::size_t l, std::size_t r) {
        std::size_t removed = 0;
        for (auto j = controls[l].next; j < r; j = controls[j].next) {
            controls[j].fixed = true;
            ++removed;
        }
        controls[l].next = r;
        controls[r].previous = l;
        count -= removed;
        return removed;
    };
    auto reduce = [&](std::size_t begin, std::size_t end, std::size_t budget, std::size_t &remaining) {
        std::priority_queue<Removal> queue;
        auto enqueue = [&](std::size_t i) {
            if (i < begin || i >= end || controls[i].fixed)
                return;
            auto &control = controls[i];
            const auto [score, joint] = shortcut_score(control.previous, control.next);
            ++control.revision;
            // Cavity routing already resolved reversals in the dense path.
            // Avoid introducing a new one at either end of a replacement chord.
            if (joint >= .84f)
                queue.push({score, i, control.revision});
        };
        for (auto i = begin; i < end; ++i)
            enqueue(i);
        while (remaining > budget && !queue.empty()) {
            const auto next = queue.top();
            queue.pop();
            const auto i = next.index;
            auto &control = controls[i];
            if (control.fixed || control.revision != next.revision)
                continue;
            const auto l = control.previous, r = control.next;
            if (!supported(l, r))
                continue;
            remaining -= erase_span(l, r);
            for (auto k : {controls[l].previous, l, r, controls[r].next})
                enqueue(k);
        }
    };
    reduce(2, gather, gather_target, prefix);
    auto exterior = count - prefix - 1;
    const auto exterior_budget = std::clamp<std::size_t>(target > prefix + 1 ? target - prefix - 1 : 0, 16, 45);
    reduce(gather + 1, n - 1, exterior_budget, exterior);
    // A sawtooth may have no legal one-knot shortcut, even though a chord
    // through the whole local run is smooth. Revisit those runs as a unit.
    while (count > 49 || prefix > 6) {
        std::size_t left = 0, right = 0;
        float best = std::numeric_limits<float>::infinity();
        const bool proximal = prefix > 6;
        for (auto l = proximal ? 1 : gather; l + 2 < n; l = controls[l].next) {
            if (proximal && l >= gather)
                break;
            auto r = controls[l].next;
            for (int width = 1; width <= 8 && r + 1 < n && !controls[r].fixed; ++width) {
                r = controls[r].next;
                const auto [score, joint] = shortcut_score(l, r);
                const float rank = score / std::sqrt(float(width));
                if (joint >= .75f && rank < best && supported(l, r)) {
                    best = rank;
                    left = l;
                    right = r;
                }
            }
        }
        if (!right)
            break;
        const auto removed = erase_span(left, right);
        if (proximal)
            prefix -= removed;
    }
    std::vector<DraftPoint> result;
    result.reserve(std::max<std::size_t>(count, 52));
    auto recording_rail = true;
    const auto append = [&](auto i) {
        if (i == gather)
            fiber.gather = std::uint32_t(result.size());
        if (recording_rail && i >= rail) {
            fiber.surface_rail_start = std::uint32_t(result.size());
            recording_rail = false;
        }
        result.push_back(points[i]);
    };
    std::vector<std::size_t> alternative;
    std::size_t corners = 0;
    if (count >= 44) {
        for (auto j = controls[gather].next; j + 1 < n; j = controls[j].next)
            corners += turn_cos(p(controls[j].previous), p(j), p(controls[j].next)) < .714f;
    }
    if (count + corners > 51 || prefix > 6) {
        alternative = find_compact_route(a, points, arc, gather, rail, profile, 50, .750f);
        if (alternative.empty() && count + corners > max_fiber_controls)
            alternative = find_compact_route(a, points, arc, gather, rail, profile, max_fiber_controls, .750f, false);
        if (alternative.empty() && (count > max_fiber_controls || prefix > max_gather_index)) {
            // Refit off-sheet samples inward before attempting the same
            // strand again. Each proposed shortcut still needs a witness.
            auto reseated = fiber;
            seat_remaining_spans(a, reseated, profile);
            fair_fiber(a, reseated, profile, false);
            alternative = find_compact_route(a, reseated.points, arc, gather, rail, profile, max_fiber_controls, .750f, false);
            if (!alternative.empty())
                std::copy(reseated.points.begin(), reseated.points.end(), fiber.points.begin());
        }
    }
    if (alternative.empty()) {
        for (std::size_t i = 0;; i = controls[i].next) {
            append(i);
            if (i + 1 == n)
                break;
        }
    } else {
        for (const auto i : alternative)
            append(i);
    }
    fiber.points.swap(result);
    seat_remaining_spans(a, fiber, profile, true);
    fair_fiber(a, fiber, profile, true);

    // Eliminate the remaining corners with a local constrained adjustment.
    // In a narrow fold the best site to move can be one of the two handles
    // rather than the actual pivot.
    for (int pass = 0; pass < 3; ++pass) {
        auto &path = fiber.points;
        const auto pos = [&](std::size_t i) { return path[i].sample.position; };
        for (std::size_t j = 1; j + 1 < path.size(); ++j) {
            if (turn_cos(pos(j - 1), pos(j), pos(j + 1)) >= .715f)
                continue;
            const auto turn = [&](std::size_t k) { return turn_cos(pos(k - 1), pos(k), pos(k + 1)); };
            for (auto k : {j, j + 1, j - 1}) {
                if (k < 2 || k + 1 >= path.size() || k == fiber.gather || k == fiber.surface_rail_start)
                    continue;
                const auto previous = pos(k - 1), original = pos(k), next = pos(k + 1);
                const auto h0 = length(original - previous), h1 = length(next - original);
                Vec3f target;
                if (k == j) {
                    target = mix(previous, next, h0 / (h0 + h1));
                } else {
                    const auto axis = unit(unit(pos(j) - pos(j - 1)) + unit(pos(j + 1) - pos(j)));
                    target = pos(j) + axis * (k < j ? -h1 : h0);
                }
                const auto delta = target - original;
                const auto limit = 8.f * mm;
                const auto move = delta * std::min(1.f, limit / std::max(length(delta), 1e-10f));
                const auto first = std::max<std::size_t>(1, k - 1);
                const auto last = std::min(k + 1, path.size() - 2);
                std::array<float, 3> prior{};
                for (auto i = first; i <= last; ++i)
                    prior[i - first] = turn(i);
                auto &sample = path[k].sample;
                for (float t : {.95f, .78f, .57f, .36f, .20f}) {
                    sample.position = original + move * t;
                    const auto previous_joint = prior[j - first];
                    const auto required_gain = std::min(.04f, .715f - previous_joint);
                    auto improves = turn(j) >= previous_joint + required_gain;
                    for (auto i = first; i <= last; ++i)
                        improves &= turn(i) >= std::max(.025f, std::min(prior[i - first] - .006f, .715f));
                    if (improves && fiber_edit_span(a, path[k - 1].sample, sample, k <= fiber.surface_rail_start,
                                                    k <= fiber.gather || profile.scalp_fill) &&
                        fiber_edit_span(a, sample, path[k + 1].sample, k < fiber.surface_rail_start,
                                        k < fiber.gather || profile.scalp_fill))
                        break;
                    sample.position = original;
                }
                if (turn(j) >= .715f)
                    break;
            }
        }
    }

    // Keep an exact root, first tangent and emergence. Split sharp corners
    // inside the measured corridor, borrowing controls from flatter runs.
    auto &path = fiber.points;
    constexpr float rounded_cos = .750f;
    const bool protect_launch = profile.stem || on_part(a, path.front().sample.position);
    const auto position = [&](std::size_t j) { return path[j].sample.position; };
    const auto fixed = [&](std::size_t j) {
        return (j == 1 && protect_launch) || j == fiber.gather || j == fiber.surface_rail_start;
    };
    const auto supports = [&](const DraftPoint &p, const DraftPoint &q, std::size_t end) {
        return fiber_edit_span(a, p.sample, q.sample, end <= fiber.surface_rail_start,
                               end <= fiber.gather || profile.scalp_fill);
    };
    const auto supports_fillet = [&](const DraftPoint &p, const DraftPoint &q, std::size_t end) {
        if (supports(p, q, end))
            return true;
        const auto from = p.sample.position, to = q.sample.position;
        const float chord = length(to - from);
        const auto left = p.sample.support.face, right = q.sample.support.face;
        if (chord > 11.f * mm || (left < 0 && right < 0) || !cavity_clear(a, from, to))
            return false;
        const auto component = a.faces[right >= 0 ? right : left].component;
        if (left >= 0 && a.faces[left].component != component)
            return false;
        // A thin blade can present its reverse wall at a short turning
        // station. Prove the entire bevel is within the same mesh sheet,
        // using the distance bound between consecutive midpoint probes.
        const int tests = std::max(1, int(std::ceil(chord / (1.5f * mm))));
        const float reach = 3.8f * mm - .5f * chord / tests;
        for (int j = 0; j < tests; ++j)
            if (!nearest_exterior(a, mix(from, to, (j + .5f) / tests), reach, {{}, -1.f, component}))
                return false;
        return true;
    };
    const auto remove = [&](std::size_t j) {
        if (j < fiber.gather)
            --fiber.gather;
        if (j < fiber.surface_rail_start)
            --fiber.surface_rail_start;
        path.erase(path.begin() + j);
    };
    const auto can_remove = [&](std::size_t j, float turn) {
        if (!j || path.size() <= 4 || j + 1 >= path.size() || fixed(j) || (j < fiber.gather && fiber.gather <= 2))
            return false;
        const auto prev = position(j - 1), next = position(j + 1);
        return length(next - prev) > .07f * mm &&
            (j == 1 || turn_cos(position(j - 2), prev, next) >= turn) &&
            (j + 2 == path.size() || turn_cos(prev, next, position(j + 2)) >= turn) &&
            supports(path[j - 1], path[j + 1], j + 1);
    };
    const auto borrow = [&](std::size_t begin, std::size_t end, std::size_t avoid, float turn) {
        std::size_t best = path.size();
        float smallest = std::numeric_limits<float>::infinity();
        for (auto k = begin; k < end; ++k) {
            if (k + 2 >= avoid && k <= avoid + 2)
                continue;
            const auto q = position(k), p = position(k - 1), r = position(k + 1);
            const auto v = r - p;
            const auto length_sq = dot(v, v);
            if (length_sq < 1e-14f)
                continue;
            const auto delta = q - p;
            const auto deviation = length(delta - v * std::clamp(dot(delta, v) / length_sq, 0.f, 1.f));
            const auto cost = deviation + .034f * std::sqrt(length_sq);
            const float limit = (turn < .1f && k < fiber.surface_rail_start ? 5.5f : 3.f) * mm;
            if (deviation <= limit && cost < smallest && can_remove(k, turn)) {
                best = k;
                smallest = cost;
            }
        }
        return best;
    };
    while (path.size() > max_fiber_controls || fiber.gather > max_gather_index) {
        const bool proximal = fiber.gather > max_gather_index;
        const auto k = borrow(proximal ? 1 : fiber.gather + 1,
                              proximal ? fiber.gather : path.size() - 1, 0, .75f);
        if (k != path.size()) {
            remove(k);
            continue;
        }
        // A pair of short zigzag controls can block either individual
        // deletion. Fit the pair together, using the same two span proofs.
        std::size_t merged = path.size();
        DraftPoint replacement{};
        float best = std::numeric_limits<float>::infinity();
        const auto begin = proximal ? 2 : std::size_t(fiber.gather + 1);
        const auto end = proximal ? std::size_t(fiber.gather) : path.size() - 1;
        const auto deviation = [](Vec3f a, Vec3f b, Vec3f p) {
            const auto span = b - a, offset = p - a;
            const auto t = std::clamp(dot(span, offset) / dot(span, span), 0.f, 1.f);
            return length(offset - span * t);
        };
        for (auto j = begin; j + 1 < end; ++j) {
            if (fixed(j) || fixed(j + 1))
                continue;
            const auto p = position(j - 1), r = position(j + 2);
            const auto centre = interpolate(path[j], path[j + 1], .5f);
            const auto left = position(j), right = position(j + 1);
            const auto h0 = length(left - p), h1 = length(right - left), h2 = length(r - right);
            const auto middle = mix(p, r, (h0 + .5f * h1) / (h0 + h1 + h2));
            for (const float u : {.50f, .25f, .75f, 0.f, 1.f, -.45f, 1.45f}) {
                const auto original = mix(left, right, u);
                for (const float amount : {0.f, .24f, .48f, .72f, 1.f}) {
                    auto candidate = centre;
                    const auto q = candidate.sample.position = mix(original, middle, amount);
                    const float minimum = std::min({turn_cos(position(j - 2), p, q), turn_cos(p, q, r),
                        j + 3 < path.size() ? turn_cos(q, r, position(j + 3)) : 1.f});
                    if (minimum < .75f || std::min(length(q - p), length(r - q)) < .07f * mm)
                        continue;
                    const auto error = std::max(deviation(p, q, left), deviation(q, r, right));
                    const auto cost = error + .05f * (length(q - p) + length(r - q));
                    if (error <= 4.f * mm && cost < best && supports(path[j - 1], candidate, j) &&
                        supports(candidate, path[j + 2], j + 2)) {
                        best = cost;
                        merged = j;
                        replacement = candidate;
                    }
                }
            }
        }
        if (merged == path.size())
            break;
        path[merged] = replacement;
        remove(merged + 1);
    }
    for (int pass = 0; pass < 2; ++pass) {
        bool changed = false;
        for (std::size_t j = 1; j + 1 < path.size(); ++j) {
            const auto prev = path[j - 1], pivot = path[j], next = path[j + 1];
            const auto p = prev.sample.position, q = pivot.sample.position, r = next.sample.position;
            const auto turn = turn_cos(p, q, r);
            if (turn >= rounded_cos)
                continue;
            if (can_remove(j, rounded_cos)) {
                remove(j);
                --j;
                changed = true;
                continue;
            }
            // A very short handle beside a sharp joint may be the only
            // obstacle to a smooth turn. The anchored station stays exact.
            bool collapsed = false;
            for (const auto k : {j - 1, j + 1}) {
                if (k >= 2 && k + 1 < path.size() && length(position(k) - q) <= 2.2f * mm &&
                    can_remove(k, rounded_cos)) {
                    remove(k);
                    j -= k < j;
                    changed = collapsed = true;
                    break;
                }
            }
            if (collapsed)
                continue;
            const bool anchored = fixed(j);
            if (anchored && j >= fiber.gather && path.size() + 2 <= max_fiber_controls) {
                bool rounded = false;
                const float span = length(r - q);
                const auto incoming = unit(q - p), outgoing = unit(r - q);
                const auto first = unit(mix(incoming, outgoing, .38f));
                const auto second = unit(mix(incoming, outgoing, .70f));
                for (float size : {1.2f, .55f, .23f, .085f}) {
                    const float step = std::min(size * mm, .078f * span);
                    if (step < .01f * mm)
                        break;
                    auto a0 = interpolate(pivot, next, step / span);
                    auto a1 = interpolate(pivot, next, (step * 2.f) / span);
                    const auto e = a0.sample.position = q + first * step;
                    const auto x = a1.sample.position = e + second * step;
                    // Both new controls are distal to the fixed station.
                    // The gather index and pinned path are unchanged.
                    if (turn_cos(p, q, e) < rounded_cos || turn_cos(q, e, x) < rounded_cos ||
                        turn_cos(e, x, r) < rounded_cos ||
                        (j + 2 < path.size() && turn_cos(x, r, position(j + 2)) <
                            std::min(rounded_cos, turn_cos(q, r, position(j + 2)) - .005f)) ||
                        !supports_fillet(pivot, a0, j + 1) || !supports_fillet(a0, a1, j + 1) ||
                        !supports_fillet(a1, next, j + 1))
                        continue;
                    path.insert(path.begin() + j + 1, {a0, a1});
                    if (j < fiber.surface_rail_start)
                        fiber.surface_rail_start += 2;
                    rounded = changed = true;
                    j += 2;
                    break;
                }
                if (rounded)
                    continue;
            }
            const bool divide_three = !anchored && turn < .128f;
            const std::size_t extra = anchored || divide_three ? 2 : 1;
            const auto h0 = length(q - p), h1 = length(r - q);
            const auto incoming = unit(q - p), outgoing = unit(r - q);
            for (float reach : {3.5f, 1.5f, .6f, .22f, .08f, .03f}) {
                const float trim = std::min({.32f * h0, .32f * h1, reach * mm});
                if (trim < .009f * mm)
                    break;
                auto entry = interpolate(pivot, prev, trim / h0);
                auto exit = interpolate(pivot, next, trim / h1);
                auto middle = pivot;
                if (anchored) {
                    // Retain the anchor and distribute its heading change
                    // across the incoming, middle and outgoing joints.
                    const float angle = std::acos(std::clamp(turn, -1.f, 1.f)) / 3.f;
                    const float weight = std::sin(angle) / (std::sin(angle) + std::sin(2.f * angle));
                    const bool initial = j == 1 && protect_launch;
                    if (!initial)
                        entry.sample.position = q - unit(mix(incoming, outgoing, weight)) * trim;
                    const auto heading = initial ? unit(incoming + outgoing) : unit(mix(outgoing, incoming, weight));
                    exit.sample.position = q + heading * trim;
                } else if (divide_three) {
                    const float angle = std::acos(std::clamp(turn, -1.f, 1.f)) / 3.f;
                    const float weight = std::sin(angle) / (std::sin(angle) + std::sin(2.f * angle));
                    middle.sample.position = q + (outgoing - incoming) * (trim * weight);
                }
                const auto valid_fillet = [&](bool moved) {
                    const auto e = entry.sample.position, m = middle.sample.position, x = exit.sample.position;
                    const float minimum = extra == 2 ?
                        std::min({turn_cos(p, e, m), turn_cos(e, m, x), turn_cos(m, x, r)}) :
                        std::min(turn_cos(p, e, x), turn_cos(e, x, r));
                    if (minimum < rounded_cos || (j > 1 && turn_cos(position(j - 2), p, e) < .025f) ||
                        (j + 2 < path.size() && turn_cos(x, r, position(j + 2)) < .025f))
                        return false;
                    if ((anchored || moved) && (!supports(prev, entry, j) || !supports(exit, next, j + 1)))
                        return false;
                    return extra == 2 ? supports_fillet(entry, middle, j) && supports_fillet(middle, exit, j + 1) :
                        supports_fillet(entry, exit, j < fiber.surface_rail_start ? j : j + 1);
                };
                bool accepted = valid_fillet(false);
                if (!accepted && !anchored && !profile.stem) {
                    // On a blade, an otherwise smooth bevel can leave the
                    // measured sheet. Seat the whole fillet on its own wall.
                    const auto point = mix(entry.sample.position, exit.sample.position, .5f);
                    const auto face = pivot.sample.support.face;
                    const auto component = face >= 0 ? a.faces[face].component : invalid_id;
                    if (const auto wall = nearest_exterior(a, point, 7.f * mm, {pivot.sample.outward, .35f, component});
                        wall && wall->distance > 1.5f * mm) {
                        const auto shift = unit(wall->position - point) * std::min(3.f * mm, wall->distance - 1.5f * mm);
                        entry.sample.position = entry.sample.position + shift;
                        middle.sample.position = middle.sample.position + shift;
                        exit.sample.position = exit.sample.position + shift;
                        accepted = valid_fillet(true);
                    }
                }
                if (!accepted)
                    continue;
                const auto prefix_extra = j == fiber.gather ? 1 : j < fiber.gather ? extra : 0;
                if (fiber.gather + prefix_extra > max_gather_index || path.size() + extra > max_fiber_controls) {
                    const auto original_index = j;
                    std::optional<RootedFiber> saved;
                    bool room = true;
                    while (fiber.gather + prefix_extra > max_gather_index || path.size() + extra > max_fiber_controls) {
                        const bool proximal = fiber.gather + prefix_extra > max_gather_index;
                        const auto k = borrow(proximal ? 1 : fiber.gather + 1,
                                              proximal ? fiber.gather : path.size() - 1, j, rounded_cos);
                        if (k == path.size()) {
                            room = false;
                            break;
                        }
                        if (!saved && (path.size() + extra > max_fiber_controls + 1 ||
                                       fiber.gather + prefix_extra > max_gather_index + 1))
                            saved = fiber;
                        remove(k);
                        if (k < j)
                            --j;
                    }
                    if (!room) {
                        if (saved)
                            fiber = std::move(*saved);
                        j = original_index;
                        continue;
                    }
                }
                path[j] = entry;
                if (extra == 2)
                    path.insert(path.begin() + j + 1, {middle, exit});
                else
                    path.insert(path.begin() + j + 1, exit);
                const auto shift = [&](std::uint32_t &station) {
                    if (j < station)
                        station += std::uint32_t(extra);
                    else if (j == station)
                        ++station;
                };
                shift(fiber.gather);
                shift(fiber.surface_rail_start);
                j += extra;
                changed = true;
                break;
            }
        }
        if (!changed)
            break;
    }
    // A joint can remain sharp when neither neighbor can move alone. Rotate
    // both short handles together and test the resulting local path.
    for (int pass = 0; pass < 2; ++pass) {
        bool changed = false;
        for (std::size_t j = 2; j + 2 < path.size(); ++j) {
            const auto pivot = position(j), left = position(j - 1), right = position(j + 1);
            const float bend = turn_cos(left, pivot, right);
            if (bend >= rounded_cos)
                continue;
            const bool move_left = !fixed(j - 1), move_right = !fixed(j + 1);
            if (!move_left && !move_right)
                continue;
            auto p0 = path[j - 1], p1 = path[j + 1];
            const float l0 = length(pivot - left), l1 = length(right - pivot);
            const auto incoming = unit(pivot - left), outgoing = unit(right - pivot);
            const auto axis = unit(incoming + outgoing);
            const auto step0 = pivot - axis * l0 - left, step1 = pivot + axis * l1 - right;
            const auto cap_move = [&](Vec3f d) { return d * std::min(1.f, 3.f * mm / std::max(1e-12f, length(d))); };
            const auto first = move_left ? cap_move(step0) : Vec3f{};
            const auto last = move_right ? cap_move(step1) : Vec3f{};
            const auto outer_left = position(j - 2), outer_right = position(j + 2);
            const auto previous_turn = turn_cos(outer_left, left, pivot);
            const auto next_turn = turn_cos(pivot, right, outer_right);
            for (const float t : {1.f, .72f, .48f, .27f}) {
                p0.sample.position = left + first * t;
                p1.sample.position = right + last * t;
                const auto a0 = p0.sample.position, a1 = p1.sample.position;
                if (turn_cos(a0, pivot, a1) < rounded_cos ||
                    turn_cos(outer_left, a0, pivot) < std::min(rounded_cos, previous_turn) ||
                    turn_cos(pivot, a1, outer_right) < std::min(rounded_cos, next_turn) ||
                    (j > 2 && turn_cos(position(j - 3), outer_left, a0) <
                        std::min(rounded_cos, turn_cos(position(j - 3), outer_left, left))) ||
                    (j + 3 < path.size() && turn_cos(a1, outer_right, position(j + 3)) <
                        std::min(rounded_cos, turn_cos(right, outer_right, position(j + 3)))))
                    continue;
                if (move_left && (!supports(path[j - 2], p0, j - 1) || !supports(p0, path[j], j)))
                    continue;
                if (move_right && (!supports(path[j], p1, j + 1) || !supports(p1, path[j + 2], j + 2)))
                    continue;
                path[j - 1] = p0;
                path[j + 1] = p1;
                changed = true;
                break;
            }
        }
        if (!changed)
            break;
    }
    refit_corner_windows(a, fiber, profile);
    fair_fixed_handoff(a, fiber, profile);
    fair_crown_handoff(a, fiber, profile);
    merge_micro_steps(a, profile, fiber);
    const auto needs_fit = [&] {
        const auto &p = fiber.points;
        for (std::size_t j = 1; j + 1 < p.size(); ++j)
            if (turn_cos(p[j-1].sample.position, p[j].sample.position, p[j+1].sample.position) < .749f)
                return true;
        return false;
    };
    if (needs_fit() || fiber.gather > max_gather_index || fiber.points.size() > max_fiber_controls) {
        refit_gather_launch(a, profile, fiber);
        fair_emergence(a, fiber, profile);
        if (needs_fit())
            refit_unsupported_runs(a, fiber, profile);
        if (needs_fit())
            refit_corner_corridor(a, profile, fiber);
        if (needs_fit() || fiber.gather > max_gather_index || fiber.points.size() > max_fiber_controls)
            fit_supported_corners(a, profile, fiber);
    }
    ensure_station_floor(fiber);
}

bool offset_rooted_master(const SourceAnalysis &a, const RootedFiber &master, const DraftCurve &curve,
                          const FiberProfile &profile, float radius, float depth, RootedFiber &fiber) {
    if (profile.scalp_fill)
        return false;
    fiber = master;
    auto &points = fiber.points;
    const auto original = std::span(master.points);
    const float mm = a.frame.canonical_mm(1.f);
    const float lateral = (curve.flyaway_key - .5f) * 1.8f * mm;
    auto supported = [&](std::size_t i, Vec3f from, Vec3f to) {
        auto p = original[i - 1].sample, q = original[i].sample;
        p.position = from;
        q.position = to;
        return fiber_edit_span(a, p, q, i <= master.surface_rail_start, i <= master.gather);
    };
    bool diverged = false;
    for (std::size_t i = 1; i + 1 < points.size(); ++i) {
        if (i <= std::max(1u, master.authored_shell_entry) || i == master.gather)
            continue;
        const auto p = original[i].sample.position;
        const auto prev = points[i - 1].sample.position, next = original[i + 1].sample.position;
        const auto across = unit(cross(original[i].sample.outward, next - original[i - 1].sample.position));
        const auto q = p + across * (lateral * smooth(original[i].stream_u / .12f));
        if (length(q - p) > .025f * mm && supported(i, prev, q) && supported(i + 1, q, next) &&
            turn_cos(prev, q, next) >= .84f &&
            (i < 2 || turn_cos(points[i - 2].sample.position, prev, q) >= .84f) &&
            (i + 2 == points.size() || turn_cos(q, next, original[i + 2].sample.position) >= .84f)) {
            points[i].sample.position = q;
            diverged = true;
        }
    }
    const float scale = radius / std::max(original[master.gather].radius, 1e-12f);
    for (auto &p : points) {
        p.radius *= scale;
        p.volume_depth = depth;
    }
    return diverged && !near_return(points, profile.return_clearance, fold_zone(a, fiber.gather));
}

void bind_fiber(const SourceAnalysis &a, const SolveOptions &o, const DraftCurve &curve,
                RootedFiber &fiber, float gather_u) {
    auto &points = fiber.points;
    float arc = 0.f;
    for (std::size_t j = 1; j < points.size(); ++j) {
        arc += length(points[j].sample.position - points[j - 1].sample.position);
        points[j].stream_u = arc;
    }
    const float gather_length = points[fiber.gather].stream_u;
    const float mm = a.frame.canonical_mm(1);
    const float base = points[fiber.gather].radius;
    const float follicle = std::min(.25f * base, .16f * mm);
    const float gather_radius = std::min(.72f * base, .25f * mm);
    for (std::size_t j = 0; j < points.size(); ++j) {
        auto &p = points[j];
        const float distance = p.stream_u;
        if (j <= fiber.gather) {
            p.stream_u = gather_u * (distance / gather_length);
            const float shoulder = smooth(distance / (6.f * mm));
            p.radius = std::lerp(follicle, gather_radius, shoulder);
        } else {
            p.stream_u = std::lerp(gather_u, 1.f, (distance - gather_length) / (arc - gather_length));
            const float join_fade = smooth((distance - gather_length) / (4.5f * mm));
            p.radius *= std::lerp(gather_radius / base, 1.f, join_fade);
        }
        if (j >= fiber.gather && curve.feather_tip) {
            const float tail = smooth((arc - distance) / (11.f * mm));
            p.radius = std::lerp(std::min(p.radius, .60f * o.tip_radius_mm * mm), p.radius, tail);
        }
    }
    points.front().stream_u = 0.f;
    points.back().stream_u = 1.f;
    // Narrow parts of a taper can round to the same float32 station.
    for (std::size_t j = points.size() - 2; j > 0; --j)
        if (points[j].stream_u >= points[j + 1].stream_u)
            points[j].stream_u = std::nextafter(points[j + 1].stream_u, 0.f);
}

float gather_fraction(const RootedFiber &fiber) {
    float prefix = 0.f, whole = 0.f;
    for (std::size_t j = 1; j < fiber.points.size(); ++j) {
        whole += length(fiber.points[j].sample.position - fiber.points[j - 1].sample.position);
        if (j == fiber.gather)
            prefix = whole;
    }
    return prefix / whole;
}

bool fits_control_budget(const RootedFiber &fiber) {
    return fiber.points.size() >= 4 && fiber.points.size() <= max_fiber_controls &&
        fiber.gather >= 2 && fiber.gather <= max_gather_index && fiber.gather + 1 < fiber.points.size();
}

bool has_sharp_joint(std::span<const DraftPoint> path) {
    for (std::size_t j = 1; j + 1 < path.size(); ++j)
        if (turn_cos(path[j - 1].sample.position, path[j].sample.position, path[j + 1].sample.position) < .746f)
            return true;
    return false;
}

// Sample the measured ribbon in cross-sections of the axial guide. Arc
// fraction alone slides a wide ribbon's inner and outer edges longitudinally
// past one another around the hook.
bool rebuild_stem_offsets(const SourceAnalysis &a, const RootedFiber &master, const FiberProfile &profile,
                          RootedFiber &fiber, Vec3f measured_axis) {
    if (!fits_control_budget(master) || has_sharp_joint(master.points))
        return false;
    auto candidate = master;
    auto &path = candidate.points;
    const auto &measured = fiber.points;
    const auto gather = std::size_t(master.gather), source_gather = std::size_t(fiber.gather);
    const float mm = a.frame.scene_mm(1.f);
    std::vector<Vec3f> axes(path.size()), tangents(path.size()), section(path.size());
    std::vector<float> arc(path.size());
    for (std::size_t j = 0; j < path.size(); ++j) {
        const auto p = path[j].sample.position;
        const auto incoming = j ? unit(p - path[j - 1].sample.position) : Vec3f{};
        const auto outgoing = j + 1 < path.size() ? unit(path[j + 1].sample.position - p) : Vec3f{};
        const auto t = tangents[j] = unit(incoming + outgoing);
        auto seed = unit(tangent(measured_axis, t));
        if (length(seed) < .5f)
            seed = unit(cross(path[j].sample.outward, t));
        if (length(seed) < .5f)
            seed = unit(cross(std::abs(t.z) > .7f ? Vec3f{1, 0, 0} : Vec3f{0, 0, 1}, t));
        axes[j] = j ? transport_section(axes[j - 1], tangents[j - 1], t) : seed;
        if (j && dot(axes[j], axes[j - 1]) < 0.f)
            axes[j] = axes[j] * -1.f;
        if (j)
            arc[j] = arc[j - 1] + length(p - path[j - 1].sample.position);
    }
    float previous = 0.f;
    for (std::size_t j = 0; j < path.size(); ++j) {
        const auto p = path[j].sample.position, t = tangents[j];
        const auto end = j <= gather ? source_gather : measured.size() - 1;
        const auto begin = std::min(end - 1, std::size_t(previous));
        const bool anchor = !j || j == gather || j + 1 == path.size();
        DraftPoint sample = measured[!j ? 0 : end];
        if (!anchor) {
            float best = std::numeric_limits<float>::infinity();
            float coordinate = previous;
            for (std::size_t k = begin; k < end; ++k) {
                const auto from = measured[k].sample.position;
                const auto delta = measured[k + 1].sample.position - from;
                const float projected = dot(delta, t);
                if (projected <= .24f * length(delta))
                    continue;
                const auto u = std::clamp(dot(p - from, t) / projected,
                    std::clamp(previous - float(k), 0.f, 1.f), 1.f);
                const auto offset = from + delta * u - p;
                const float axial = dot(offset, t);
                const float score = dot(offset, offset) + 5.f * axial * axial;
                if (score < best) {
                    best = score;
                    coordinate = float(k) + u;
                    sample = interpolate(measured[k], measured[k + 1], u);
                }
            }
            if (!std::isfinite(best))
                return false;
            previous = coordinate;
        } else {
            previous = j ? float(end) : 0.f;
        }
        const auto basis = axes[j], depth = cross(t, basis);
        const auto offset = sample.sample.position - p;
        section[j] = {dot(offset, basis), dot(offset, depth), dot(offset, t)};
        path[j].sample.support = sample.sample.support;
        path[j].sample.outward = sample.sample.outward;
        path[j].radius = sample.radius;
        path[j].volume_depth = sample.volume_depth;
    }
    const auto matched = path;
    const auto exact = section;
    for (const float factor : {.28f, .48f, .68f}) {
        section = exact;
        for (int pass = 0; pass < 4; ++pass) {
            auto previous = section.front();
            for (std::size_t j = 1; j + 1 < section.size(); ++j) {
                const auto current = section[j];
                const float t = (arc[j] - arc[j - 1]) / (arc[j + 1] - arc[j - 1]);
                if (j != gather)
                    section[j] = mix(current, mix(previous, section[j + 1], t), factor);
                previous = current;
            }
        }
        path = matched;
        for (std::size_t j = 0; j < path.size(); ++j) {
            auto shift = section[j] - exact[j];
            // Bound the repair in the measured cross-section. The endpoints
            // and emergence still have the original offsets and pin.
            shift = shift * std::min(1.f, (2.8f * mm) / std::max(length(shift), 1e-12f));
            const auto offset = exact[j] + shift;
            path[j].sample.position = path[j].sample.position + axes[j] * offset.x +
                cross(tangents[j], axes[j]) * offset.y + tangents[j] * offset.z;
        }
        path.front() = measured.front();
        path[gather] = measured[source_gather];
        path.back() = measured.back();
        if (has_sharp_joint(path)) {
            refit_corner_windows(a, candidate, profile);
            fair_fixed_handoff(a, candidate, profile);
        }
        if (has_sharp_joint(path))
            continue;
        bool supported = true;
        for (std::size_t j = 1; supported && j < path.size(); ++j)
            supported = fiber_edit_span(a, path[j - 1].sample, path[j].sample, j <= candidate.surface_rail_start, j <= gather);
        if (supported) {
            fiber = std::move(candidate);
            return true;
        }
    }
    return false;
}

struct MasterStream {
    DraftCurve curve;
    RootedFiber fiber;
    std::vector<DraftPoint> exterior;
    std::optional<ScalpRoute> routed_channel;
    bool grafted{};
};

// Overlapping plait lobes can have a valid exterior stroke whose single
// geodesic parent chain cannot negotiate the buried tie. Continue the
// stroke from a nearby rooted rail with the same direction and surface layer.
void graft_distal_streams(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &o,
                          const GroomDraft &d, const ExteriorLaneLimits &limits,
                          std::span<const std::vector<std::size_t>> lanes, std::span<MasterStream> streams) {
    const auto head = a.cranial.head_center;
    const float mm = a.frame.canonical_mm(1.f), r = a.cranial.skull_radius;
    const float pitch = 15.f * mm;
    struct Site { std::size_t stream; unsigned station; Vec3f position, heading; };
    for (unsigned sweep = 0; sweep < 2; ++sweep) {
        std::unordered_map<Cell, std::vector<Site>, CellHash> field;
        for (std::size_t i = 0; i < streams.size(); ++i) {
            const auto &donor = streams[i];
            if (donor.curve.pin.triangle < 0 || donor.curve.stem_routed ||
                donor.curve.updo_region == MTG_UPDO_COIL)
                continue;
            const auto &points = donor.fiber.points;
            for (unsigned j = donor.fiber.gather + 1; j < points.size(); ++j) {
                const auto p = points[j].sample.position;
                if (p.z > head.z + .23f * r || std::abs(p.y - head.y) < .47f * r)
                    continue;
                const auto dir = unit(p - points[j - 1].sample.position);
                field[cell_at(p, 1.f / pitch)].push_back({i, j, p, dir});
            }
        }
        if (field.empty())
            return;
        // The lookup owns its immutable stations and refers only to streams
        // that were already valid at the beginning of this sweep.
        parallel_ranges(streams.size(), o.thread_count, 12, [&](std::size_t first, std::size_t last) {
            std::vector<DraftPoint> exterior;
            for (auto i = first; i < last; ++i) {
                auto &stream = streams[i];
                if (stream.curve.pin.triangle >= 0)
                    continue;
                unsigned attempted = 0;
                for (const auto row : lanes[i]) {
                    if (attempted >= 4)
                        break;
                    const auto &curve = d.curves[row];
                    if (curve.stem_routed || curve.updo_region == MTG_UPDO_COIL || curve.pin.triangle >= 0)
                        continue;
                    const auto input = std::span(d.points).subspan(curve.points.first, curve.points.count);
                    if (input.size() < 5 || input.back().sample.position.z > head.z - .93f * r)
                        continue;
                    ++attempted;
                    const auto profile = fiber_profile(a, f, curve, input);
                    if (!repair_stream(a, input, curve, limits, profile, exterior))
                        continue;
                    struct Choice { const Site *site{}; unsigned local{}; float cost = INFINITY; };
                    std::array<Choice, 6> choices{};
                    for (unsigned j = 0; j + 3 < exterior.size() && j < 9; ++j) {
                        const auto &seat = exterior[j].sample;
                        const auto p = seat.position;
                        const auto cell = cell_at(p, 1.f / pitch);
                        const auto advance = unit(exterior[j + 1].sample.position - p);
                        for (int dz = -1; dz <= 1; ++dz) {
                            for (int dy = -1; dy <= 1; ++dy) {
                                for (int dx = -1; dx <= 1; ++dx) {
                                    const auto near = field.find({cell.x + dx, cell.y + dy, cell.z + dz});
                                    if (near == field.end())
                                        continue;
                                    for (const auto &site : near->second) {
                                        const auto delta = p - site.position;
                                        const float gap = length(delta);
                                        const float align = dot(advance, site.heading);
                                        const auto &donor = streams[site.stream].fiber.points[site.station].sample;
                                        if (gap < 1.1f * mm || gap > 14.f * mm || align < .59f ||
                                            dot(site.heading, delta) < .45f * gap || dot(advance, delta) < .43f * gap ||
                                            dot(donor.outward, seat.outward) < .12f)
                                            continue;
                                        const float cost = gap + (1.f - align) * 9.f * mm + float(j) * .65f * mm;
                                        if (cost < choices.back().cost) {
                                            const auto at = std::upper_bound(choices.begin(), choices.end(), cost,
                                                [](float value, const Choice &entry) { return value < entry.cost; });
                                            std::move_backward(at, choices.end() - 1, choices.end());
                                            *at = {&site, j, cost};
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (const auto &choice : choices) {
                        if (!choice.site)
                            break;
                        const auto &site = *choice.site;
                        const auto &donor = streams[site.stream];
                        const auto &seat = exterior[choice.local].sample;
                        const auto &launch = donor.fiber.points[site.station].sample;
                        if (!fiber_edit_span(a, launch, seat, false, false) &&
                            (crosses_cavity(a, launch.position, seat.position) ||
                             !source_span_supported(a, launch.position, seat.position, 3.1f * mm)))
                            continue;
                        auto &fiber = stream.fiber;
                        fiber = donor.fiber;
                        fiber.points.resize(site.station + 1);
                        fiber.points.insert(fiber.points.end(), exterior.begin() + choice.local, exterior.end());
                        compact_fiber(a, o, profile, fiber);
                        if (fiber.points.size() < fiber.gather + 2 ||
                            has_sharp_joint(std::span(fiber.points).first(fiber.gather + 2)) ||
                            length(fiber.points.back().sample.position - exterior.back().sample.position) > 6.f * mm)
                            continue;
                        stream.curve = curve;
                        stream.curve.kind = CurveKind::macro_guide;
                        stream.curve.pin = donor.curve.pin;
                        stream.curve.scalp_gather_end = fiber.gather;
                        stream.curve.authored_shell_entry = fiber.authored_shell_entry;
                        stream.exterior = exterior;
                        stream.grafted = true;
                        bind_fiber(a, o, stream.curve, fiber, gather_fraction(fiber));
                        break;
                    }
                    if (stream.grafted)
                        break;
                }
            }
        });
    }
}

} // namespace

bool distal_tube_contains(const SourceAnalysis &a, Vec3f p, const SurfaceHit &wall, float reach) {
    return enclosed_fiber_probe(a, p, wall, reach, a.faces[wall.ref.face].component);
}

namespace {

// The cranial shell must actually cover the follicle. Use the radial column
// from the fitted head, so slanted scalp normals near a fade cannot borrow
// overhanging hair from an adjacent tier.
struct FollicleSeat {
    SurfaceHit wall;
    Vec3f axis;
    float thickness;
};

std::optional<FollicleSeat> follicle_seat(const SourceAnalysis &a, Vec3f root) {
    const auto axis = unit(root - a.cranial.head_center);
    const float r = a.cranial.skull_radius;
    const float mm = a.frame.canonical_mm(1);
    const float inset = .12f * mm;
    const auto wall = ray_cast(a.mesh, a.exterior_bvh, root - axis * inset, axis, .43f * r);
    if (!wall || dot(wall->normal, axis) < .18f || crosses_cavity(a, root, wall->position))
        return {};
    return FollicleSeat{*wall, axis, std::max(0.f, wall->distance - inset)};
}

// A roof witnesses coverage. A lining can lie between the follicle and the
// roof, so the actual strand path must check the lining independently.
std::optional<FollicleSeat> authored_roof(const SourceAnalysis &a, Vec3f root, Vec3f normal) {
    const float reach = authored_roof_reach * a.cranial.skull_radius;
    const float inset = a.frame.scene_mm(.08f);
    const auto column = [&](Vec3f axis) -> std::optional<FollicleSeat> {
        const auto accept = [&](const std::optional<SurfaceHit> &wall) -> std::optional<FollicleSeat> {
            if (!wall || dot(wall->normal, axis) <= .18f)
                return {};
            const float depth = dot(wall->position - root, axis);
            if (depth < -inset)
                return {};
            auto roof = *wall;
            roof.distance = std::max(0.f, depth);
            return FollicleSeat{roof, axis, roof.distance};
        };
        if (const auto wall = accept(ray_cast(a.mesh, a.exterior_bvh, root - axis * inset, axis, reach + inset)))
            return wall;
        // A back-facing inner wall can be the first hit looking out. Verify
        // the same column from outside before trying a second direction.
        return accept(ray_cast(a.mesh, a.exterior_bvh, root + axis * reach, axis * -1.f, reach + inset));
    };
    if (const auto wall = column(normal))
        return wall;
    const auto radial = unit(root - a.cranial.head_center);
    const float alignment = dot(normal, radial);
    return alignment >= .70f && alignment < .995f ? column(unit(normal + radial)) : std::nullopt;
}

std::optional<SurfaceHit> follicle_footprint(const SourceAnalysis &a, Vec3f root, const ScalpPin *pin = nullptr) {
    const auto axis = unit(root - a.cranial.head_center);
    const float mm = a.frame.canonical_mm(1);
    const float reach = .63f * a.cranial.skull_radius;
    if (a.scalp.is_explicit) {
        if (pin && pin->triangle >= 0) {
            const auto roof = authored_roof(a, root, scalp_normal(a, *pin));
            return roof ? std::optional(roof->wall) : std::nullopt;
        }
        const auto bed = project_explicit_scalp(a.scalp, root, .15f * mm,
            {invalid_id, {}, -1.f, .05f * mm});
        if (!bed)
            return {};
        const auto roof = authored_roof(a, bed->position, scalp_normal(a, bed->pin));
        return roof ? std::optional(roof->wall) : std::nullopt;
    }
    if (auto hit = ray_cast(a.mesh, a.exterior_bvh, root - axis * (.33f * mm), axis, reach))
        return hit;
    // The inset chart can start just past a faceted edge. Check the same
    // column in reverse so an uncovered neighboring column stays empty.
    return ray_cast(a.mesh, a.exterior_bvh, root + axis * (.45f * mm), axis * -1.f, 2.05f * mm);
}

// A fitted skin can sit well inside a thick side lock. Find that roof
// along the follicle column while keeping the face aperture bare.
std::optional<FollicleSeat> head_bed_seat(const SourceAnalysis &a, Vec3f root) {
    if (!a.explicit_head || !a.explicit_head->closed_oriented || aperture_zone(a, root))
        return {};
    const auto axis = unit(root - a.cranial.head_center);
    const float r = a.cranial.skull_radius;
    const float mm = a.frame.canonical_mm(1.f);
    const auto outside = root + axis * (.86f * r);
    const auto roof = ray_cast(a.mesh, a.exterior_bvh, outside, axis * -1.f, .86f * r);
    if (!roof || dot(roof->normal, axis) < .20f)
        return {};
    const auto height = dot(roof->position - root, axis);
    // The roof is a coverage witness. The fiber itself follows the scalp
    // and tests every step against the cavity barrier.
    if (height < 9.f * mm)
        return {};
    return FollicleSeat{*roof, axis, height};
}

bool covered_follicle(const SourceAnalysis &a, Vec3f root) {
    return follicle_footprint(a, root).has_value();
}

std::optional<FollicleSeat> isolated_thin_tier(const SourceAnalysis &a, Vec3f root, SurfaceHit local) {
    // A thin exterior lock well above authored skin is part of the loft,
    // not a short-hair tier sitting against the scalp.
    if (a.scalp.is_explicit && length(local.position - root) > a.frame.scene_mm(authored_loft_min_scene_mm))
        return {};
    const auto head = a.cranial.head_center;
    const float r = a.cranial.skull_radius;
    const float mm = a.frame.canonical_mm(1);
    const auto axis = unit(root - head);
    if (root.z > head.z + .73f * r)
        return {};

    const auto shell_depth = [&](const SurfaceHit &outer, float reach) -> float {
        const auto start = outer.position - outer.normal * (.12f * mm);
        auto inner = ray_cast(a.mesh, a.exterior_bvh, start, outer.normal * -1.f, reach, outer.ref.face);
        const auto lining = ray_cast(a.mesh, a.cavity_barrier_bvh, start, outer.normal * -1.f, reach);
        if (lining && (!inner || lining->distance < inner->distance))
            inner = lining;
        return inner && dot(inner->normal, outer.normal) < -.43f ? inner->distance + .12f * mm : 0.f;
    };

    // A grazing column can strike the closing lip instead of the sidewall.
    // Confirm a break above it and paired walls in a nearby lower column.
    if (axis.z < .55f && local.normal.z > .52f && dot(local.normal, axis) < .24f) {
        const float radius = length(local.position - head);
        const auto at = [&](float rise) {
            const auto ray = unit(axis + Vec3f{0, 0, rise});
            return ray_cast(a.mesh, a.exterior_bvh, head + ray * (radius + .16f * r), ray * -1.f, .31f * r);
        };
        const auto above = at(.085f);
        const auto above_far = at(.155f);
        if (!above || !above_far) {
            for (float dip : {.075f, .135f, .22f}) {
                const auto below = unit(axis - Vec3f{0, 0, dip});
                const auto outer = at(-dip);
                if (!outer || dot(outer->normal, below) < .30f || length(local.position - outer->position) > .28f * r)
                    continue;
                const float thickness = shell_depth(*outer, 6.25f * mm);
                if (thickness > 0.f)
                    return FollicleSeat{*outer, below, std::min(thickness, 4.1f * mm)};
            }
        }
    }

    // Measure near the shell. The fitted scalp may be much farther inboard
    // on one side of the head, and an oblique ray overstates thickness there.
    if (const auto outer = ray_cast(a.mesh, a.exterior_bvh,
                                    local.position + axis * (6.7f * mm), axis * -1.f, 7.4f * mm);
        outer && dot(outer->normal, axis) > .27f)
        local = *outer;
    if (dot(local.normal, axis) < .24f)
        return {};
    const float thickness = shell_depth(local, 4.35f * mm);
    if (thickness == 0.f)
        return {};
    const auto component = a.faces[local.ref.face].component;
    const float radius = length(local.position - head);
    for (float rise : {.13f, .25f, .39f, .53f}) {
        const auto ray = unit(axis + Vec3f{0, 0, rise});
        const auto wall = ray_cast(a.mesh, a.exterior_bvh, head + ray * (radius + .33f * r), ray * -1.f, .62f * r);
        if (!wall || a.faces[wall->ref.face].component != component)
            return FollicleSeat{local, axis, std::min(thickness, 4.1f * mm)};
    }
    return {};
}

// For a thick cover, fill against its outer layer when the whole radial
// column belongs to the same shell. A thin inner hit always caps the height.
FollicleSeat visible_seat(const SourceAnalysis &a, Vec3f root, FollicleSeat inner) {
    const float mm = a.frame.canonical_mm(1);
    const float r = a.cranial.skull_radius;
    if (inner.thickness < 4.2f * mm)
        return inner;
    const auto relative = root - a.cranial.head_center;
    const float reach = .80f * r;
    const auto from_outside = [&](Vec3f axis) -> std::optional<FollicleSeat> {
        const auto outer = ray_cast(a.mesh, a.exterior_bvh, root + axis * reach, axis * -1.f, reach);
        if (!outer || dot(outer->normal, axis) < .22f ||
            a.faces[outer->ref.face].component != a.faces[inner.wall.ref.face].component ||
            crosses_cavity(a, root, outer->position))
            return {};
        return FollicleSeat{*outer, axis, reach - outer->distance};
    };
    // The scalp is inset along an ellipsoid, while the authored cap may be
    // steep. Use the direction of its exposed wall for seam fill.
    if (relative.x < -.51f * r && std::abs(relative.y) < .64f * r && relative.z < .65f * r) {
        if (const auto rear = from_outside({-1, 0, 0}))
            return *rear;
    } else if (relative.z > .53f * r) {
        if (const auto top = from_outside({0, 0, 1}); top && top->thickness < .37f * r)
            return *top;
    }
    const auto outer = from_outside(inner.axis);
    return outer && outer->thickness > inner.thickness ? *outer : inner;
}

struct FollicleGrid {
    float inverse;
    std::unordered_map<Cell, std::vector<Vec3f>, CellHash> points;

    explicit FollicleGrid(float spacing) : inverse(1.f / spacing) {}

    bool clear(Vec3f p, float spacing) const {
        const auto c = cell_at(p, inverse);
        for (int z = -1; z <= 1; ++z)
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x) {
                    const auto it = points.find({c.x + x, c.y + y, c.z + z});
                    if (it != points.end())
                        for (const auto q : it->second)
                            if (dot(p - q, p - q) < spacing * spacing)
                                return false;
                }
        return true;
    }

    void add(Vec3f p) { points[cell_at(p, inverse)].push_back(p); }
};

struct UndercoatMatch {
    ScalpPin pin;
    FollicleSeat seat;
    std::uint32_t id;
    float priority;
    bool sparse;
    bool surface_seed{};
    bool head_bed{};
    bool authored_loft{};
};

// A recessed source witness sometimes sits alongside the scalp chart. A
// short oblique fiber can meet that witness without following a distant roof.
bool grow_recessed_bed(const SourceAnalysis &a, const SolveOptions &o, const UndercoatMatch &match,
                      float variation, RootedFiber &fiber) {
    const auto root = scalp_pin_position(a.scalp, match.pin);
    const auto &wall = match.seat.wall;
    const float mm = a.frame.canonical_mm(1);
    const auto end = wall.position - wall.normal * (std::lerp(.06f, .27f, variation) * mm);
    const auto distance = length(end - root) / mm;
    if (distance < 3.4f || distance > 12.f || !scalp_approach_supported(a, root, end))
        return false;
    const auto n = scalp_normal(a, match.pin);
    const auto &ref = wall.ref;
    fiber.gather = 2;
    const float radius = o.root_radius_mm * mm;
    fiber.points.clear();
    for (float u : {0.f, .18f, .36f, 1.f}) {
        const auto point = mix(root, end, u);
        if (u > 0.f && ((a.explicit_head && !explicit_head_clear(a, point, 0.f)) ||
            open_barrier_crossed(a, fiber.points.back().sample.position, point)))
            return false;
        fiber.points.push_back({{point, unit(mix(n, wall.normal, u)), ref},
                                u < 1.f ? radius : o.tip_radius_mm * mm, .55f, 0.f});
    }
    // Lay the remaining shaft along the measured wall. The oblique scalp
    // approach alone reaches the patch as a dot and leaves a visible seam.
    if (match.seat.thickness >= 4.2f * mm) {
        const auto component = a.faces[wall.ref.face].component;
        const auto visible_tip = o.tip_radius_mm * mm;
        const auto target = std::lerp(12.f, 22.f, variation) * mm;
        float exterior_length = length(fiber.points.back().sample.position - fiber.points[2].sample.position);
        for (unsigned j = 0; j < 8 && exterior_length < target; ++j) {
            const auto last = fiber.points.back().sample;
            const auto prior = fiber.points[fiber.points.size() - 2].sample.position;
            const auto before = last.position - prior;
            const auto advance = unit(before);
            const auto tangent = unit(advance - last.outward * dot(advance, last.outward));
            const SurfaceFilter filter{last.outward, .45f, component};
            bool extended = false;
            for (float stride : {4.3f, 3.2f, 2.35f}) {
                for (float bend : {.56f, .25f, .88f}) {
                    const auto aim = last.position + unit(mix(advance, tangent, bend)) * (stride * mm);
                    const auto seat = nearest_exterior(a, aim, 1.65f * mm, filter);
                    if (!seat)
                        continue;
                    const auto point = seat->position + seat->normal * (.12f * mm);
                    const auto step = point - last.position;
                    const float chord = length(step);
                    if (chord < 2.02f * mm || chord > 6.25f * mm || dot(advance, unit(step)) < .868f ||
                        crosses_part(a, last.position, point) || crosses_cavity(a, last.position, point) ||
                        !source_span_supported(a, last.position, point, 1.85f * mm, component) ||
                        (a.explicit_head && (!explicit_head_clear(a, point, 0.f) || !explicit_head_clear(a, mix(last.position, point, .5f), 0.f))))
                        continue;
                    fiber.points.back().radius = radius;
                    fiber.points.push_back({{point, seat->normal, seat->ref}, visible_tip, .55f, 0.f});
                    exterior_length += chord;
                    extended = true;
                    break;
                }
                if (extended)
                    break;
            }
            if (!extended)
                break;
        }
    }
    return true;
}

// A sparse patch on the shell needs a stroke through its actual surface
// witness. Start the follicle upstream so its rise and exterior tangent agree.
std::optional<ScalpPin> grow_wall_fill(const SourceAnalysis &a, const FlowAndFeatures &f,
                                      const SolveOptions &o, const UndercoatMatch &match,
                                      float variation, RootedFiber &fiber) {
    const float mm = a.frame.canonical_mm(1), r = a.cranial.skull_radius;
    const auto wall = match.seat.wall;
    const auto from_head = wall.position - a.cranial.head_center;
    const bool rear = from_head.x < -.61f * r && std::abs(from_head.y) < .52f * r;
    const bool thin = match.seat.thickness < 4.2f * mm;
    if ((thin && !match.surface_seed) || (!rear && from_head.z < .66f * r))
        return {};
    const auto project = [](Vec3f dir, Vec3f normal) { return unit(dir - normal * dot(dir, normal)); };
    auto tangent = project(f.flow[wall.ref.face].tangent_axis, wall.normal);
    const auto drift = rear ? project({-.24f, -.45f * from_head.y / r, -1.f}, wall.normal) :
        scalp_flow(a, wall.position, wall.normal);
    if (dot(tangent, drift) < 0.f)
        tangent = tangent * -1.f;
    tangent = unit(mix(drift, tangent, rear ? .28f : .58f));
    if (length(tangent) < .5f)
        return {};
    const auto comp = a.faces[wall.ref.face].component;
    const SurfaceFilter filter{{}, -1.f, comp};
    const auto seat = wall.position - wall.normal * (.38f * mm);
    const auto &source_pin = match.pin;
    const auto source_root = scalp_pin_position(a.scalp, source_pin);
    const auto depth = match.seat.thickness;
    const auto radius = o.root_radius_mm * mm;
    const auto allowed = [&](Vec3f from, Vec3f to) {
        return !crosses_cavity(a, from, to) && !crosses_part(a, from, to) && !open_barrier_crossed(a, from, to) &&
            (!a.explicit_head || (explicit_head_clear(a, to, 0.f) && explicit_head_clear(a, mix(from, to, .5f), 0.f)));
    };
    auto &path = fiber.points;
    const auto fair = [&](Vec3f next) {
        if (path.size() < 2)
            return true;
        const auto back = path.back().sample.position;
        const auto v = back - path[path.size() - 2].sample.position, w = next - back;
        const float chord = length(w);
        const float mean = .5f * (length(v) + chord) / mm;
        return chord >= 2.012f * mm && chord <= 25.98f * mm &&
            dot(unit(v), unit(w)) > std::cos(std::min(.69f, .088f * mean));
    };
    for (float pullback : {1.20f, 1.65f, .78f, .42f, 0.f}) {
        const auto upstream = region_pin(a, source_root - tangent * std::min(.23f * r, depth * pullback), .12f * r, {}, &source_pin);
        if (!upstream)
            continue;
        const auto root = scalp_pin_position(a.scalp, *upstream);
        const auto root_seat = follicle_seat(a, root);
        if (!allowed(root, seat))
            continue;
        if (match.surface_seed) {
            if (!covered_follicle(a, root) || !scalp_approach_supported(a, root, seat) ||
                (!thin && root_seat && root_seat->thickness < 4.2f * mm))
                continue;
        } else if (!root_seat || root_seat->thickness < 4.2f * mm ||
                   a.faces[root_seat->wall.ref.face].component != comp) {
            continue;
        }
        const auto delta = seat - root;
        const float gap = length(delta);
        if (gap < 5.f * mm || gap > .57f * r)
            continue;
        const auto normal = scalp_normal(a, *upstream);
        const auto initial = match.surface_seed ? unit(unit(delta) * .82f + normal * .18f) :
            unit(unit(delta) * .48f + normal * .52f);
        const auto first = initial * (.43f * gap), second = tangent * (.37f * gap);
        const unsigned controls = std::clamp(unsigned(std::ceil(gap / (6.2f * mm))), 2u, 7u);
        path.clear();
        path.push_back({{root, normal, wall.ref}, radius, .55f, 0.f});
        for (unsigned j = 1; j <= controls; ++j) {
            const float t = float(j) / controls, v = 1.f - t;
            const auto pos = root + delta * (t * t * (3.f - 2.f * t)) + (first * v - second * t) * (3.f * v * t);
            if (!allowed(path.back().sample.position, pos) || !fair(pos))
                break;
            path.push_back({{pos, unit(mix(normal, wall.normal, t)), wall.ref}, radius, .55f, 0.f});
        }
        if (path.size() != controls + 1)
            continue;
        fiber.gather = controls;
        auto heading = tangent;
        const float step = thin ? 2.85f * mm : (5.f + .8f * variation) * mm;
        const unsigned limit = thin ? 2u : rear ? unsigned(std::ceil(1.40f * r / step)) : 7u;
        for (unsigned j = 0; j < limit; ++j) {
            const auto &last = path.back().sample;
            const auto predicted = last.position + heading * step;
            auto hit = nearest_exterior(a, predicted, 2.9f * mm, filter);
            if (rear && heading.z < -.32f && predicted.z > a.cranial.head_center.z - 1.50f * r) {
                const auto front = Vec3f{a.cranial.head_center.x - 1.92f * r, predicted.y, predicted.z};
                const auto rear_wall = ray_cast(a.mesh, a.exterior_bvh, front, {1, 0, 0}, .77f * r);
                if (rear_wall && a.faces[rear_wall->ref.face].component == comp &&
                    length(rear_wall->position - predicted) < 3.1f * mm && rear_wall->normal.x < -.42f)
                    hit = rear_wall;
            }
            if (!hit || dot(hit->normal, last.outward) < .68f)
                break;
            const auto pos = hit->position - hit->normal * (.38f * mm);
            if (!fair(pos) || !allowed(last.position, pos) || !source_span_supported(a, last.position, pos, 2.6f * mm, comp))
                break;
            path.push_back({{pos, hit->normal, hit->ref}, radius, .55f, 0.f});
            heading = project(heading, hit->normal);
        }
        if (path.size() <= controls + 1)
            continue;
        for (unsigned j = controls; j < path.size(); ++j) {
            const auto t = float(j - controls) / float(path.size() - controls - 1);
            path[j].radius = std::lerp(radius, o.tip_radius_mm * mm, t * t);
        }
        return upstream;
    }
    return {};
}

// Continue down the outside of a continuous rear wall. A direct line from
// the scalp to a distal curtain would cut through the cavity. Keep the
// existing covered takeoff and certify each new segment along the shell.
void extend_rear_undercoat(const SourceAnalysis &a, Vec3f root, RootedFiber &fiber) {
    const float mm = a.frame.canonical_mm(1), r = a.cranial.skull_radius;
    const auto hc = a.cranial.head_center;
    const auto from_head = root - hc;
    if (from_head.x > -.51f * r || std::abs(from_head.y) > .58f * r)
        return;
    const auto root_seat = follicle_seat(a, root);
    if (!root_seat || root_seat->thickness < 4.2f * mm)
        return;
    auto &path = fiber.points;
    const float tip_radius = path.back().radius;
    const float base = path[fiber.gather].radius;
    const auto initial = path[fiber.gather].sample.position.z;
    const auto component = a.faces[path.back().sample.support.face].component;
    const SurfaceFilter filter{{}, -1.f, component};
    const std::array<float, 3> strides{5.6f, 4.3f, 3.1f};
    while (path.size() < 46) {
        const auto last = path.back().sample;
        const auto previous = path[path.size() - 2].sample.position;
        const auto delta = last.position - previous;
        const auto direction = unit(delta);
        if (last.position.x > hc.x - .78f * r || last.position.z < hc.z - 1.32f * r ||
            initial - last.position.z > 1.88f * r || direction.z > -.37f)
            break;
        bool extended = false;
        for (float stride : strides) {
            const float z = last.position.z - stride * mm;
            const float advance = (last.position.z - z) / -direction.z;
            const float along = direction.y * advance;
            const std::array y_steps{0.f, .30f * along, .65f * along, along,
                                     along + .8f * mm, along - .8f * mm, along + 1.65f * mm, along - 1.65f * mm};
            for (float lateral : y_steps) {
                const float y = last.position.y + lateral;
                const auto origin = Vec3f{hc.x - 2.03f * r, y, z};
                const auto wall = ray_cast(a.mesh, a.exterior_bvh, origin, {1, 0, 0}, 1.18f * r);
                if (!wall || wall->normal.x > -.32f || a.faces[wall->ref.face].component != component)
                    continue;
                // Allow a small outward seat when the shell and liner touch.
                for (float offset : {-.26f, .22f, .48f}) {
                    const auto point = wall->position + wall->normal * (offset * mm);
                    const auto step = point - last.position;
                    const float span = length(step) / mm;
                    if (span < 2.015f || span > 13.f ||
                        dot(direction, unit(step)) < std::cos(std::min(.68f, .088f * .5f * (span + length(delta) / mm))) ||
                        crosses_cavity(a, last.position, point) || !source_span_supported(a, last.position, point, 2.45f * mm, component))
                        continue;
                    if (a.explicit_head && !explicit_head_clear(a, point, 0.f))
                        continue;
                    path.back().radius = base;
                    path.push_back({{point, wall->normal, wall->ref}, tip_radius, .55f, 0.f});
                    extended = true;
                    break;
                }
                if (extended)
                    break;
            }
            if (extended)
                break;
        }
        if (!extended)
            break;
    }
}

bool grow_conformal_undercoat(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &o,
                             ScalpPin pin, const FollicleSeat &start, float variation, RootedFiber &fiber) {
    const float mm = a.frame.canonical_mm(1);
    const auto root = scalp_pin_position(a.scalp, pin);
    const auto n = scalp_normal(a, pin);
    const auto component = a.faces[start.wall.ref.face].component;
    const bool thin = start.thickness < 4.2f * mm;
    const auto p = root - a.cranial.head_center;
    const float r = a.cranial.skull_radius;
    const bool rear = p.x < -.58f * r && std::abs(p.y) < .64f * r;
    auto drift = scalp_flow(a, root, n);
    if (rear) {
        // Under the rear canopy follow the cap toward the nape.
        const Vec3f down{-.27f, -.34f * p.y / r, -1.f};
        drift = unit(down - n * dot(down, n));
    }
    auto heading = f.flow[start.wall.ref.face].tangent_axis;
    heading = unit(heading - n * dot(n, heading));
    if (dot(heading, drift) < 0.f)
        heading = heading * -1.f;
    const float follow = rear ? .28f : .60f;
    heading = unit(mix(drift, heading, follow) + cross(n, drift) * ((variation - .5f) * .40f));
    if (length(heading) < .5f)
        return false;

    const float spacing = (thin ? 2.65f : 3.9f) * mm;
    const float reach = thin ? 7.95f * mm : (rear ? std::lerp(.46f, .80f, variation) * r :
        std::min(42.f * mm, std::max(19.f * mm, start.thickness * std::lerp(1.5f, 2.2f, variation))));
    const unsigned steps = std::max(3u, unsigned(std::floor(reach / spacing)));
    auto &out = fiber.points;
    out.clear();
    out.push_back({{root, n, start.wall.ref}, o.root_radius_mm * mm, .55f, 0.f});
    fiber.gather = 2;
    Vec3f scalp_point = root;
    FollicleSeat prior = start;
    const auto valid_step = [&](Vec3f from, Vec3f to) {
        return !crosses_cavity(a, from, to) && !open_barrier_crossed(a, from, to) &&
            (!a.explicit_head || (explicit_head_clear(a, to, 0.f) && explicit_head_clear(a, mix(from, to, .5f), 0.f)));
    };
    const auto fair_step = [&](Vec3f next) {
        if (out.size() < 2)
            return true;
        const auto p = out.back().sample.position;
        const auto in = p - out[out.size() - 2].sample.position, step = next - p;
        const float mean = .5f * (length(in) + length(step)) / mm;
        const float max_turn = std::min(.68f, .089f * mean);
        return dot(unit(in), unit(step)) >= std::cos(max_turn);
    };
    for (unsigned j = 1; j <= steps; ++j) {
        const auto next_pin = region_pin(a, scalp_point + heading * spacing, spacing, {}, &pin);
        if (!next_pin)
            break;
        const auto next = scalp_pin_position(a.scalp, *next_pin);
        auto seat = follicle_seat(a, next);
        if (seat)
            *seat = visible_seat(a, next, *seat);
        const auto middle = region_pin(a, mix(scalp_point, next, .5f), spacing, {}, &pin);
        const auto mid_seat = middle ? follicle_seat(a, scalp_pin_position(a.scalp, *middle)) : std::nullopt;
        if (!seat || !mid_seat || a.faces[seat->wall.ref.face].component != component ||
            a.faces[mid_seat->wall.ref.face].component != component ||
            std::abs(seat->thickness - prior.thickness) > (thin ? 1.75f : 7.0f) * mm ||
            (thin && seat->thickness > 5.0f * mm))
            break;
        const float depth = (1.f - std::exp(-float(j) * (thin ? .92f : .78f))) * std::lerp(.94f, 1.f, variation);
        const float cap = thin ? std::min(seat->thickness, start.thickness) : seat->thickness;
        const auto point = next + seat->axis * (std::max(0.f, cap - .18f * mm) * depth);
        const auto back = out.back().sample.position;
        const float chord = length(point - back);
        if (chord < (j > fiber.gather ? 2.015f : .65f) * mm || chord > 25.95f * mm ||
            !valid_step(back, point) || crosses_part(a, scalp_point, next))
            break;
        if (!fair_step(point))
            break;
        out.push_back({{point, seat->wall.normal, seat->wall.ref}, o.root_radius_mm * mm, .55f, 0.f});
        scalp_point = next;
        prior = *seat;
        const auto normal = scalp_normal(a, *next_pin);
        heading = unit(heading - normal * dot(heading, normal));
    }
    // The fitted scalp ends at the nape. Continue short, already seated
    // rear fill on its own measured wall to cover the foot of the seam.
    if (rear && !thin && out.size() >= 4) {
        const SurfaceFilter filter{{}, -1.f, component};
        while (out.size() <= steps + 2) {
            const auto &last = out.back().sample;
            const auto incoming = unit(last.position - out[out.size() - 2].sample.position);
            const auto predicted = last.position + incoming * spacing;
            const auto wall = nearest_exterior(a, predicted, 3.6f * mm, filter);
            if (!wall || dot(wall->normal, last.outward) < .60f)
                break;
            const auto point = wall->position - wall->normal * std::lerp(.22f, .70f, variation) * mm;
            const auto delta = point - last.position;
            const float chord = length(delta);
            if (chord < 2.014f * mm || chord > 7.f * mm || !fair_step(point) ||
                !valid_step(last.position, point) || !source_span_supported(a, last.position, point, 3.6f * mm, component))
                break;
            out.push_back({{point, wall->normal, wall->ref}, o.root_radius_mm * mm, .55f, 0.f});
        }
    }
    if (out.size() < 4)
        return false;
    for (std::size_t j = fiber.gather; j < out.size(); ++j) {
        const float u = float(j - fiber.gather) / float(out.size() - 1 - fiber.gather);
        out[j].radius = mm * std::lerp(o.root_radius_mm * (thin ? .66f : .94f), o.tip_radius_mm, u * u);
    }
    return true;
}

bool grow_head_bed(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &o,
                   const UndercoatMatch &match, float phase, RootedFiber &fiber) {
    const float mm = a.frame.canonical_mm(1.f);
    const auto &head = *a.explicit_head;
    auto root = scalp_pin_position(a.scalp, match.pin);
    const auto component = a.faces[match.seat.wall.ref.face].component;
    auto normal = scalp_normal(a, match.pin);
    const auto drift = scalp_flow(a, root, normal);
    auto flow = unit(tangent(f.flow[match.seat.wall.ref.face].tangent_axis, normal));
    if (dot(flow, drift) < 0.f)
        flow = flow * -1.f;
    auto direction = unit(mix(drift, flow, .55f) + cross(normal, drift) * ((phase - .5f) * .30f));
    if (length(direction) < .5f)
        return false;
    auto &points = fiber.points;
    points.clear();
    points.push_back({{root, normal, match.seat.wall.ref}, o.root_radius_mm * mm, .50f, 0.f});
    fiber.gather = 2;
    const float step = std::lerp(3.2f, 4.2f, phase) * mm;
    const auto stages = unsigned(std::lerp(13.f, 19.f, phase));
    for (unsigned j = 1; j <= stages; ++j) {
        const auto predicted = root + direction * step;
        const auto next = region_pin(a, predicted, step, {}, &match.pin);
        auto target = next ? scalp_pin_position(a.scalp, *next) : root;
        auto next_normal = next ? scalp_normal(a, *next) : normal;
        if (dot(target - root, direction) < .6f * step) {
            // The chart's rim limits attachment, not the shaft. Follow the
            // neighboring head surface while source roof support continues.
            const auto hit = ray_cast(head.mesh, head.bvh, predicted + normal * (4.f * mm),
                                      normal * -1.f, 10.f * mm);
            if (!hit || dot(hit->normal, normal) < .65f)
                break;
            next_normal = hit->normal;
            target = hit->position + next_normal * ((o.root_radius_mm + 1.f) * mm);
        }
        const auto seat = head_bed_seat(a, target);
        if (!seat || crosses_part(a, root, target))
            break;
        if (a.faces[seat->wall.ref.face].component != component &&
            dot(seat->wall.normal, match.seat.wall.normal) < .55f)
            break;
        normal = next_normal;
        const auto rise = std::min(.28f * seat->thickness, std::lerp(6.f, 14.f, phase) * mm) * smooth(float(j) / 7.f);
        const auto point = target + seat->axis * rise;
        const auto previous = points.back().sample.position;
        const auto chord = length(point - previous);
        if (chord < 2.015f * mm || chord > 7.5f * mm || crosses_cavity(a, previous, point) ||
            open_barrier_crossed(a, previous, point) ||
            !explicit_head_clear(a, point, o.root_radius_mm * mm) ||
            !explicit_head_clear(a, mix(previous, point, .5f), o.root_radius_mm * mm))
            break;
        if (points.size() > 1 &&
            dot(unit(previous - points[points.size() - 2].sample.position), unit(point - previous)) < .79f)
            break;
        points.push_back({{point, normal, seat->wall.ref}, o.root_radius_mm * mm, .50f, 0.f});
        direction = unit(tangent(direction, normal));
        root = target;
    }
    if (points.size() < 6)
        return false;
    for (std::size_t j = 1; j < points.size(); ++j) {
        const float u = float(j) / float(points.size() - 1);
        points[j].radius = std::lerp(o.root_radius_mm, o.tip_radius_mm, u * u) * mm;
    }
    return true;
}

// Grow an inner layer from the scalp in the measured direction of the canopy.
// Roof and lining rays bound the available depth independently at each step.
// The chart is used here as a guide for this short layer; other shafts still
// follow the source hair exterior and can leave the selected root region.
float authored_loft_room(const SourceAnalysis &a, Vec3f scalp, const FollicleSeat &roof, float radius) {
    const float mm = a.frame.canonical_mm(1.f);
    const float eps = .08f * mm;
    float ceiling = roof.thickness;
    if (ceiling > eps) {
        const auto liner = ray_cast(a.mesh, a.cavity_barrier_bvh, scalp + roof.axis * eps, roof.axis, ceiling - eps);
        if (liner)
            ceiling = std::min(ceiling, liner->distance + eps);
    }
    return ceiling - std::max(2.f * radius, .55f * mm);
}

bool grow_authored_loft(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &o,
                        const UndercoatMatch &match, float phase, RootedFiber &fiber) {
    const float mm = a.frame.canonical_mm(1.f);
    const float spacing = std::lerp(3.1f, 4.4f, phase) * mm;
    const float radius = o.root_radius_mm * mm;
    const float launch_lift = std::max(a.frame.scene_mm(2.6f), 1.85f * radius);
    auto pin = match.pin;
    auto root = scalp_pin_position(a.scalp, pin);
    if (authored_loft_room(a, root, match.seat, radius) < launch_lift)
        return false;
    auto normal = scalp_normal(a, pin);
    const auto drift = scalp_flow(a, root, normal);
    auto flow = unit(tangent(f.flow[match.seat.wall.ref.face].tangent_axis, normal));
    if (dot(flow, drift) < 0.f)
        flow = flow * -1.f;
    auto direction = unit(mix(drift, flow, .55f) + cross(normal, drift) * ((phase - .5f) * .34f));
    if (length(direction) < .5f)
        return false;

    auto &points = fiber.points;
    points.clear();
    points.push_back({{root, normal, match.seat.wall.ref}, radius, .50f, 0.f});
    fiber.gather = 2;
    const auto component = a.faces[match.seat.wall.ref.face].component;
    const unsigned steps = unsigned(std::lerp(10.f, 17.f, phase));
    float height = 0.f;
    for (unsigned j = 1; j <= steps; ++j) {
        const auto next = region_pin(a, root + direction * spacing, spacing, {}, &pin);
        if (!next)
            break;
        const auto target = scalp_pin_position(a.scalp, *next);
        const auto next_normal = scalp_normal(a, *next);
        if (dot(target - root, direction) < .65f * spacing || aperture_zone(a, target) ||
            crosses_part(a, root, target))
            break;
        const auto roof = authored_roof(a, target, next_normal);
        if (!roof || (a.faces[roof->wall.ref.face].component != component &&
                      dot(roof->wall.normal, match.seat.wall.normal) < .55f))
            break;
        // Measure the roof and lining on the same axis used to lift the
        // strand. Roof depth alone would place it through a cavity liner.
        const auto axis = roof->axis;
        const float room = authored_loft_room(a, target, *roof, radius);
        if (room < launch_lift)
            break;
        const float loft = std::min(room * std::lerp(.28f, .64f, phase), 6.f * spacing);
        const float desired = std::lerp(launch_lift, std::max(launch_lift, loft), smooth(float(j - 1) / 8.f));
        const float next_height = std::min(room, std::clamp(desired, height - .38f * spacing, height + launch_lift));
        const auto point = target + axis * next_height;
        const auto previous = points.back().sample.position;
        const float chord = length(point - previous);
        if (chord < 2.015f * mm || chord > 2.1f * spacing || crosses_cavity(a, previous, point) ||
            open_barrier_crossed(a, previous, point) ||
            (a.explicit_head && (!explicit_head_clear(a, point, radius) ||
                (j > 1 && !explicit_head_clear(a, mix(previous, point, .5f), radius)))))
            break;
        if (j > 1 && dot(unit(previous - points[points.size() - 2].sample.position), unit(point - previous)) < .78f)
            break;
        points.push_back({{point, next_normal, roof->wall.ref}, radius, .50f, 0.f});
        auto local_flow = unit(tangent(f.flow[roof->wall.ref.face].tangent_axis, next_normal));
        if (dot(local_flow, direction) < 0.f)
            local_flow = local_flow * -1.f;
        direction = unit(mix(tangent(direction, next_normal), local_flow, .20f));
        if (length(direction) < .5f)
            break;
        height = next_height;
        root = target;
        pin = *next;
    }
    if (points.size() < 6)
        return false;
    for (std::size_t j = 1; j < points.size(); ++j) {
        const float u = float(j) / float(points.size() - 1);
        points[j].radius = std::lerp(o.root_radius_mm, o.tip_radius_mm, u * u) * mm;
    }
    return true;
}

// Sample scalp area, order candidates by measured canopy coverage, then match
// the best spaced follicles to that footprint. The sample stream and the tie
// order are independent of the worker count.
std::vector<UndercoatMatch> undercoat_matches(const SourceAnalysis &a, const SolveOptions &o,
                                             const std::unordered_map<Cell, unsigned, CellHash> &canopy,
                                             const std::unordered_map<Cell, unsigned, CellHash> &head_coverage,
                                             const std::unordered_map<Cell, unsigned, CellHash> &root_coverage,
                                             float coverage_pitch) {
    const auto &scalp = a.scalp;
    std::vector<double> area;
    double total = 0.;
    for (const auto &tri : scalp.mesh.triangles) {
        const auto x = scalp.mesh.vertices[tri[0]], y = scalp.mesh.vertices[tri[1]], z = scalp.mesh.vertices[tri[2]];
        total += length(cross(y - x, z - x));
        area.push_back(total);
    }
    const auto count = std::min(80000u, o.render_budget() * 2u);
    std::vector<std::optional<UndercoatMatch>> slots(count);
    const float r = a.cranial.skull_radius;
    const float mm = a.frame.canonical_mm(1);
    const float authored_loft_min_depth = a.frame.scene_mm(authored_loft_min_scene_mm);
    parallel_ranges(count, o.thread_count, 256, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            const auto seed = hash32(o.seed ^ (std::uint32_t(i) + 0xb8e6a951u));
            const auto face = std::min<std::size_t>(scalp.mesh.triangles.size() - 1,
                std::size_t(std::lower_bound(area.begin(), area.end(), total * (i + random01(seed)) / count) - area.begin()));
            const float t = std::sqrt(random01(seed + 1)), u = random01(seed + 2);
            const auto tri = scalp.mesh.triangles[face];
            const Vec3f w{1.f - t, t * u, t * (1.f - u)};
            const auto v0 = scalp.vertex_uv[tri[0]], v1 = scalp.vertex_uv[tri[1]], v2 = scalp.vertex_uv[tri[2]];
            ScalpPin pin{ScalpFaceId(face), w, {v0.x*w.x + v1.x*w.y + v2.x*w.z, v0.y*w.x + v1.y*w.y + v2.y*w.z}};
            if (scalp.is_explicit) {
                const auto sampled = scalp_pin_position(scalp, pin);
                const auto checked = region_pin(a, sampled, a.frame.scene_mm(.10f), {}, &pin);
                if (!checked)
                    continue;
                pin = *checked;
            }
            const auto root = scalp_pin_position(scalp, pin);
            const auto q = root - a.cranial.head_center;
            if (q.z < -.24f * r || aperture_zone(a, root))
                continue;
            if (scalp.is_explicit) {
                const auto roof = authored_roof(a, root, scalp_normal(a, pin));
                if (!roof)
                    continue;
                if (roof->thickness > authored_loft_min_depth) {
                    const auto cell = cell_at(root, 1.f / coverage_pitch);
                    unsigned roots = 0;
                    for (int z = -1; z <= 1; ++z)
                        for (int y = -1; y <= 1; ++y)
                            for (int x = -1; x <= 1; ++x)
                                if (const auto it = root_coverage.find({cell.x + x, cell.y + y, cell.z + z});
                                    it != root_coverage.end())
                                    roots += it->second;
                    const float priority = 1.f / std::sqrt(1.f + float(roots));
                    slots[i] = UndercoatMatch{pin, *roof, seed, priority, roots == 0, false, false, true};
                    continue;
                }
            }
            auto seat = follicle_seat(a, root);
            const auto deep = head_bed_seat(a, root);
            const bool head_bed = deep && (deep->thickness > .28f * r ||
                (q.z > .50f * r && !on_part(a, root)));
            if (head_bed)
                seat = deep;
            else if (seat)
                *seat = visible_seat(a, root, *seat);
            if (!seat || seat->thickness < .25f * mm)
                continue;
            const auto cell = cell_at(seat->wall.position, 1.f / coverage_pitch);
            unsigned density = 0;
            for (int z = -1; z <= 1; ++z)
                for (int y = -1; y <= 1; ++y)
                    for (int x = -1; x <= 1; ++x)
                        if (const auto found = canopy.find({cell.x + x, cell.y + y, cell.z + z}); found != canopy.end())
                            density += found->second * (x || y || z ? 1u : 3u);
            const float rear = smooth((-q.x / r - .43f) / .40f) * smooth(1.f - std::abs(q.y) / (.65f * r));
            const float crown = smooth((q.z / r - .40f) / .42f);
            const float thin = seat->thickness < 4.2f * mm ? .24f : 0.f;
            if (!head_bed && rear + crown + thin <= .03f)
                continue;
            const float part_relief = (a.parting.split() && q.z > .55f * r) ?
                smooth(1.f - std::abs(a.parting.distance(seat->wall.position)) / (.23f * r)) : 0.f;
            const bool sparse = density < 4;
            float priority = (rear * 1.28f + crown * .48f + part_relief * .32f + thin) / std::sqrt(1.f + density);
            if (head_bed) {
                const auto sector = cell_at(seat->axis * r, 1.f / coverage_pitch);
                unsigned shafts = 0;
                for (int z = -1; z <= 1; ++z)
                    for (int y = -1; y <= 1; ++y)
                        for (int x = -1; x <= 1; ++x)
                            if (const auto found = head_coverage.find({sector.x + x, sector.y + y, sector.z + z});
                                found != head_coverage.end())
                                shafts += found->second;
                priority = (1.f + .6f * smooth((seat->thickness / r - .38f) / .25f)) /
                    std::sqrt(1.f + .12f * shafts);
            }
            slots[i] = UndercoatMatch{pin, *seat, seed, priority, sparse, false, head_bed};
        }
    });
    std::vector<UndercoatMatch> matches;
    for (auto &slot : slots)
        if (slot)
            matches.push_back(*slot);
    const auto &samples = a.exterior_cloud.samples;
    std::vector<std::optional<UndercoatMatch>> measured(samples.size());
    parallel_ranges(samples.size(), o.thread_count, 256, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            const auto &sample = samples[i];
            const auto q = sample.position - a.cranial.head_center;
            const float part_dist = a.parting.split() ? std::abs(a.parting.distance(sample.position)) : std::abs(q.y);
            if (q.z < .66f * r || q.z > 1.38f * r || part_dist > .38f * r ||
                std::hypot(q.x, q.y) > .96f * r || dot(sample.normal, unit(q)) < .43f || aperture_zone(a, sample.position))
                continue;
            const auto cell = cell_at(sample.position, 1.f / coverage_pitch);
            unsigned density = 0;
            for (int z = -1; z <= 1; ++z)
                for (int y = -1; y <= 1; ++y)
                    for (int x = -1; x <= 1; ++x)
                        if (const auto found = canopy.find({cell.x + x, cell.y + y, cell.z + z}); found != canopy.end())
                            density += found->second * (x || y || z ? 1u : 3u);
            const auto pin = region_pin(a, sample.position, .30f * r, sample.normal);
            if (!pin)
                continue;
            const auto root = scalp_pin_position(scalp, *pin);
            const auto thickness = length(sample.position - root);
            if (thickness < 2.7f * mm || thickness > 16.f * mm ||
                !covered_follicle(a, root) || crosses_cavity(a, root, sample.position))
                continue;
            const auto radial = unit(root - a.cranial.head_center);
            const auto direct = follicle_seat(a, root);
            if (direct && length(direct->wall.position - sample.position) < 5.5f * mm)
                continue; // The ordinary footprint sampler already sees this wall.
            const auto seed = hash32(o.seed ^ (std::uint32_t(i) + 0xc815de37u));
            const SurfaceHit wall{sample.ref, sample.position, sample.normal, thickness};
            const float priority = (.95f - .53f * std::clamp(part_dist / (.40f * r), 0.f, 1.f)) /
                std::sqrt(2.f + density);
            measured[i] = UndercoatMatch{*pin, {wall, radial, thickness}, seed, priority, true, true};
        }
    });
    // A narrow recess can fall between the globally spaced source samples.
    // Refine each underrepresented wall tile in its own tangent plane, then
    // project back to the same sheet and verify the new follicle column.
    FollicleGrid wall_tiles(2.2f * mm);
    for (const auto &candidate : measured) {
        if (!candidate)
            continue;
        const auto match = *candidate;
        matches.push_back(match);
        const auto &wall = match.seat.wall;
        if (match.priority < .21f || !wall_tiles.clear(wall.position, 1.9f * mm))
            continue;
        wall_tiles.add(wall.position);
        const auto component = a.faces[wall.ref.face].component;
        const SurfaceFilter filter{wall.normal, .65f, component};
        const auto u = unit(cross(wall.normal, Vec3f{0.f, 1.f, 0.f}));
        const auto v = unit(cross(wall.normal, u));
        for (unsigned j = 0; j < 18; ++j) {
            const auto seed = hash32(match.id ^ (0x36fb9a61u + j));
            const float turn = (float(j) + random01(seed) * .65f) * 2.3999632f;
            const float spread = std::sqrt((float(j) + .5f) / 18.f) * (3.8f * mm);
            const auto probe = wall.position + (u * std::cos(turn) + v * std::sin(turn)) * spread;
            auto hit = nearest_exterior(a, probe, 1.6f * mm, filter);
            if (!hit || crosses_cavity(a, wall.position, hit->position) || crosses_part(a, wall.position, hit->position))
                continue;
            const auto pin = region_pin(a, hit->position, .22f * r, hit->normal);
            if (!pin)
                continue;
            const auto root = scalp_pin_position(scalp, *pin);
            const auto thickness = length(hit->position - root);
            if (thickness < 2.7f * mm || thickness > 16.f * mm || !covered_follicle(a, root) ||
                !scalp_approach_supported(a, root, hit->position) || crosses_cavity(a, root, hit->position))
                continue;
            const auto axis = unit(root - a.cranial.head_center);
            matches.push_back({*pin, {*hit, axis, thickness}, seed, match.priority * .98f, true, true});
        }
    }
    std::stable_sort(matches.begin(), matches.end(), [](const auto &x, const auto &y) { return x.priority > y.priority; });
    return matches;
}
} // namespace

namespace {
using RootClock = std::chrono::steady_clock;
struct RootDiagnostics {
    std::uint32_t footprint_ray_misses{}, thin_tier_regrowth_failures{}, head_bed_curves{};
    std::uint32_t authored_loft_curves{}, authored_loft_guides{}, guides_before_clearance{};
    std::uint32_t authored_shell_curves{}, authored_shell_guides{};
    double streams_ms{}, footprint_ms{}, refill_ms{};
};
thread_local RootDiagnostics root_diagnostics;

double root_elapsed(RootClock::time_point start) {
    return std::chrono::duration<double, std::milli>(RootClock::now() - start).count();
}
} // namespace

void append_root_stats(std::ostream &json, const SourceAnalysis &a) {
    json << ",\"footprint_ray_miss_rejections\":" << root_diagnostics.footprint_ray_misses
         << ",\"thin_tier_regrowth_rejections\":" << root_diagnostics.thin_tier_regrowth_failures;
    if (a.explicit_head)
        json << ",\"root_streams_ms\":" << root_diagnostics.streams_ms
             << ",\"root_footprint_ms\":" << root_diagnostics.footprint_ms
             << ",\"root_refill_ms\":" << root_diagnostics.refill_ms
             << ",\"head_bed_curves\":" << root_diagnostics.head_bed_curves;
    if (a.scalp.is_explicit)
        json << ",\"explicit_scalp_loft_curves_before_clearance\":" << root_diagnostics.authored_loft_curves
             << ",\"explicit_scalp_loft_guides_before_clearance\":" << root_diagnostics.authored_loft_guides
             << ",\"explicit_scalp_guides_before_clearance\":" << root_diagnostics.guides_before_clearance
             << ",\"explicit_scalp_shell_curves_before_clearance\":" << root_diagnostics.authored_shell_curves
             << ",\"explicit_scalp_shell_guides_before_clearance\":" << root_diagnostics.authored_shell_guides;
}

std::optional<SurfaceHit> card_follicle_footprint(const SourceAnalysis &a, Vec3f scalp_point) {
    return follicle_footprint(a, scalp_point);
}

void root_groom(const SourceAnalysis &a, const FlowAndFeatures &f, const GeodesicField &g,
                const SolveOptions &o, GroomDraft &d) {
    const auto limits = exterior_lane_limits(a);
    const auto n = d.curves.size();
    const auto render_candidates = n - d.guide_curve_count;
    root_diagnostics = {};
    auto stage = RootClock::now();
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
        for (auto i = first; i < last; ++i) {
            auto &stream = streams[i];
            for (const auto index : lanes[i]) {
                const auto &candidate = d.curves[index];
                const auto input = std::span(d.points).subspan(candidate.points.first, candidate.points.count);
                const auto profile = fiber_profile(a, f, candidate, input);
                stream.routed_channel.reset();
                if (!repair_stream(a, input, candidate, limits, profile, exterior))
                    continue;
                ScalpRoute fallback;
                if (i >= bridge_offset && candidate.pin.triangle < 0)
                    fallback = scalp_route(a, g, exterior.front().sample, profile.stem);
                const auto &route = i < bridge_offset ? d.scalp_routes[i] : fallback;
                auto pin = root_on_route(a, route, exterior, candidate, profile, stream.fiber);
                if (pin)
                    compact_fiber(a, o, profile, stream.fiber);
                if (!pin && i < bridge_offset) {
                    fallback = scalp_route(a, g, exterior.front().sample, profile.stem, true);
                    pin = root_on_route(a, fallback, exterior, candidate, profile, stream.fiber);
                    if (pin)
                        compact_fiber(a, o, profile, stream.fiber);
                    if (pin)
                        stream.routed_channel = std::move(fallback);
                }
                if (!pin)
                    continue;
                stream.curve = candidate;
                stream.curve.kind = CurveKind::macro_guide;
                stream.curve.pin = *pin;
                stream.curve.scalp_gather_end = stream.fiber.gather;
                stream.curve.authored_shell_entry = stream.fiber.authored_shell_entry;
                stream.exterior = exterior;
                bind_fiber(a, o, stream.curve, stream.fiber, gather_fraction(stream.fiber));
                break;
            }
        }
    });

    graft_distal_streams(a, f, o, d, limits, lanes, streams);

    constexpr std::size_t batch_size = 256;
    struct Batch {
        std::vector<DraftCurve> curves;
        std::vector<DraftPoint> points;
    };
    std::vector<Batch> batches((render_candidates + batch_size - 1) / batch_size);
    parallel_ranges(batches.size(), o.thread_count, 1, [&](std::size_t begin, std::size_t end) {
        std::vector<DraftPoint> exterior;
        RootedFiber fiber;
        for (auto batch = begin; batch < end; ++batch) {
            auto &b = batches[batch];
            const auto first = d.guide_curve_count + batch * batch_size;
            const auto last = std::min(first + batch_size, n);
            b.curves.reserve(last - first);
            b.points.reserve((last - first) * (o.points_per_curve + 20));
            for (auto i = first; i < last; ++i) {
                auto curve = d.curves[i];
                const auto stream_id = stream_of(curve);
                const auto &stream = streams[stream_id];
                if (stream.exterior.empty())
                    continue;
                const auto input = std::span(d.points).subspan(curve.points.first, curve.points.count);
                const auto profile = fiber_profile(a, f, curve, input);
                const ScalpRoute empty;
                const auto &route = stream.routed_channel ? *stream.routed_channel :
                    stream_id < bridge_offset ? d.scalp_routes[stream_id] : empty;
                std::optional<ScalpPin> pin;
                if (repair_stream(a, input, curve, limits, profile, exterior))
                    pin = root_on_route(a, route, exterior, curve, profile, fiber);
                if (pin)
                    compact_fiber(a, o, profile, fiber);
                if (!pin) {
                    exterior = stream.exterior;
                    const float offset = (curve.flyaway_key - .5f) * a.frame.canonical_mm(profile.stem ? .65f : 1.2f);
                    for (std::size_t j = 0; j < exterior.size(); ++j) {
                        auto &p = exterior[j];
                        const auto along = stream.exterior[std::min(j + 1, exterior.size() - 1)].sample.position -
                            stream.exterior[j ? j - 1 : 0].sample.position;
                        p.sample.position = p.sample.position + unit(cross(p.sample.outward, along)) * offset;
                        p.volume_depth = input.front().volume_depth;
                    }
                    pin = root_on_route(a, route, exterior, curve, profile, fiber);
                    if (pin)
                        compact_fiber(a, o, profile, fiber);
                }
                if (!pin && offset_rooted_master(a, stream.fiber, curve, profile, input.front().radius,
                                                 input.front().volume_depth, fiber))
                    pin = stream.curve.pin;
                if (!pin && stream.grafted) {
                    fiber = stream.fiber;
                    const float radius_scale = input.front().radius / std::max(fiber.points.front().radius, 1e-12f);
                    for (auto &p : fiber.points) {
                        p.radius *= radius_scale;
                        p.volume_depth = input.front().volume_depth;
                    }
                    pin = stream.curve.pin;
                }
                if (!pin)
                    continue;
                if (profile.stem && !fiber.authored_shell_entry && has_sharp_joint(fiber.points))
                    rebuild_stem_offsets(a, stream.fiber, profile, fiber, curve.plume_width_axis);
                if (a.scalp.is_explicit && a.scalp.face_binding[pin->triangle].island !=
                    a.scalp.face_binding[stream.curve.pin.triangle].island)
                    continue;
                curve.pin = *pin;
                curve.scalp_gather_end = fiber.gather;
                curve.authored_shell_entry = fiber.authored_shell_entry;
                const auto &binding = stream.fiber;
                bind_fiber(a, o, curve, fiber, binding.points[binding.gather].stream_u);
                curve.guide_curve_index = LockId(stream_id);
                curve.points = {std::uint32_t(b.points.size()), std::uint32_t(fiber.points.size())};
                b.points.insert(b.points.end(), fiber.points.begin(), fiber.points.end());
                b.curves.push_back(curve);
            }
        }
    });
    const auto budget = std::size_t(o.render_budget());
    const float mm = a.frame.canonical_mm(1);
    root_diagnostics.streams_ms = root_elapsed(stage);
    stage = RootClock::now();
    struct Rejections { unsigned ray_misses{}, thin_tier_failures{}; };
    std::vector<Rejections> rejected(batches.size());
    parallel_ranges(batches.size(), o.thread_count, 1, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            auto &batch = batches[i];
            RootedFiber short_fiber;
            std::erase_if(batch.curves, [&](DraftCurve &curve) {
                const auto root = batch.points[curve.points.first].sample.position;
                const auto cover = follicle_footprint(a, root, &curve.pin);
                if (!cover) {
                    ++rejected[i].ray_misses;
                    return true;
                }
                const auto thin = isolated_thin_tier(a, root, *cover);
                if (!thin)
                    return false;
                if (!grow_conformal_undercoat(a, f, o, curve.pin, *thin, curve.density_key, short_fiber)) {
                    ++rejected[i].thin_tier_failures;
                    return true;
                }
                curve.kind = CurveKind::conformal_undercoat;
                curve.layer = MTG_LAYER_UNDERCOAT;
                curve.thin_tier = true;
                curve.stem_routed = false;
                curve.plume_width_axis = {};
                curve.braid_bundle = curve.updo_region = invalid_id;
                curve.source_component = curve.attachment_component = a.faces[thin->wall.ref.face].component;
                curve.feature = f.feature_by_face[thin->wall.ref.face];
                curve.scalp_gather_end = short_fiber.gather;
                curve.authored_shell_entry = 0;
                bind_fiber(a, o, curve, short_fiber, gather_fraction(short_fiber));
                curve.points = {std::uint32_t(batch.points.size()), std::uint32_t(short_fiber.points.size())};
                batch.points.insert(batch.points.end(), short_fiber.points.begin(), short_fiber.points.end());
                return false;
            });
        }
    });
    for (const auto &batch : rejected) {
        root_diagnostics.footprint_ray_misses += batch.ray_misses;
        root_diagnostics.thin_tier_regrowth_failures += batch.thin_tier_failures;
    }
    d.footprint_rejections = root_diagnostics.footprint_ray_misses + root_diagnostics.thin_tier_regrowth_failures;
    root_diagnostics.footprint_ms = root_elapsed(stage);
    stage = RootClock::now();
    const auto viable = std::accumulate(batches.begin(), batches.end(), std::size_t{},
        [](std::size_t total, const Batch &b) { return total + b.curves.size(); });

    // Use the same measured lanes for orientation and guide binding. The
    // canopy density is read before allocating any new roots.
    const float coverage_pitch = 2.3f * mm;
    const float guide_pitch = .14f * a.cranial.skull_radius;
    const float inverse_guide = 1.f / guide_pitch;
    std::unordered_map<Cell, unsigned, CellHash> canopy;
    std::unordered_map<Cell, std::vector<std::size_t>, CellHash> near_guides;
    for (std::size_t i = 0; i < streams.size(); ++i) {
        const auto &stream = streams[i];
        if (stream.exterior.empty())
            continue;
        auto &pts = stream.fiber.points;
        const auto root = pts.front().sample.position;
        if (!follicle_footprint(a, root, &stream.curve.pin))
            continue;
        near_guides[cell_at(root, inverse_guide)].push_back(i);
        for (std::size_t j = stream.fiber.gather; j + 1 < pts.size(); ++j) {
            const auto p = pts[j].sample.position, q = pts[j + 1].sample.position;
            if (p.z < a.cranial.head_center.z - .30f * a.cranial.skull_radius)
                continue;
            const auto ns = std::max(1u, unsigned(std::ceil(length(q - p) / coverage_pitch)));
            for (unsigned k = 0; k < ns; ++k)
                ++canopy[cell_at(mix(p, q, float(k) / ns), 1.f / coverage_pitch)];
        }
    }
    // Count the shafts along viewing columns over the scalp. At the sides,
    // spatial density at the outer wall alone misses a gap between lock banks.
    std::unordered_map<Cell, unsigned, CellHash> head_coverage;
    if (a.explicit_head && a.explicit_head->closed_oriented) {
        const auto center = a.cranial.head_center;
        const auto r = a.cranial.skull_radius;
        for (const auto &batch : batches)
            for (const auto &curve : batch.curves) {
                const auto path = std::span(batch.points).subspan(curve.points.first, curve.points.count);
                for (unsigned i = curve.scalp_gather_end; i + 1 < path.size(); ++i) {
                    const auto p = path[i].sample.position - center, q = path[i + 1].sample.position - center;
                    if (p.z < -.25f * r || dot(p, p) > 3.7f * r * r)
                        continue;
                    const auto u = unit(p), v = unit(q);
                    const auto steps = std::max(1u, unsigned(std::ceil(length(u - v) * r / coverage_pitch)));
                    for (unsigned k = 0; k < steps; ++k)
                        ++head_coverage[cell_at(unit(mix(u, v, float(k) / steps)) * r, 1.f / coverage_pitch)];
                }
            }
    }
    std::unordered_map<Cell, unsigned, CellHash> root_coverage;
    std::size_t bridged_candidates = 0;
    if (a.scalp.is_explicit)
        for (const auto &batch : batches)
            for (const auto &curve : batch.curves) {
                const auto root = batch.points[curve.points.first].sample.position;
                ++root_coverage[cell_at(root, 1.f / coverage_pitch)];
                bridged_candidates += curve.authored_shell_entry != 0;
            }
    auto matches = undercoat_matches(a, o, canopy, head_coverage, root_coverage, coverage_pitch);
    Batch undercoat;
    const float spacing = 1.48f * mm;
    FollicleGrid fill_roots(spacing);
    RootedFiber fiber;
    const bool closed_head = a.explicit_head && a.explicit_head->closed_oriented;
    const auto source_stream_count = streams.size();
    auto live_guides = a.scalp.is_explicit ? std::count_if(streams.begin(), streams.end(), [](const auto &stream) {
        return !stream.exterior.empty() && !stream.fiber.points.empty();
    }) : 0;
    const auto undercoat_goal = std::max((closed_head || a.scalp.is_explicit) ? std::min(budget / 5u, std::size_t(12800)) :
        std::min(budget / 13u, std::size_t(4600)), budget - std::min(viable, budget));
    // As the measured outer lanes return, reserve less of their budget for
    // the separate inner layer. An unfillable outer slot still permits fill.
    const auto loft_budget = std::size_t(std::lerp(float(undercoat_goal),
        float(std::max(budget / 12u, budget - std::min(viable, budget))),
        float(bridged_candidates) / float(std::max(std::size_t(1), viable))));
    const auto emit_undercoat = [&](const UndercoatMatch &match) {
        if (match.authored_loft && root_diagnostics.authored_loft_curves >= loft_budget)
            return;
        const auto root = scalp_pin_position(a.scalp, match.pin);
        const float separation = match.head_bed ? spacing * .56f :
            match.surface_seed ? spacing * .62f : match.sparse ? spacing * .72f : spacing;
        if (!fill_roots.clear(root, separation))
            return;
        const auto component = a.faces[match.seat.wall.ref.face].component;
        const auto cell = cell_at(root, inverse_guide);
        std::size_t id = streams.size();
        float best = 4.f * guide_pitch;
        const int reach = match.head_bed ? 2 : 1;
        const auto same_island = [&](const DraftCurve &curve) {
            return a.scalp.face_binding[curve.pin.triangle].island == a.scalp.face_binding[match.pin.triangle].island;
        };
        for (int z = -reach; z <= reach; ++z)
            for (int y = -reach; y <= reach; ++y)
                for (int x = -reach; x <= reach; ++x) {
                    const auto found = near_guides.find({cell.x + x, cell.y + y, cell.z + z});
                    if (found == near_guides.end())
                        continue;
                    for (const auto k : found->second) {
                        const auto &guide = streams[k];
                        if (a.scalp.is_explicit && !same_island(guide.curve))
                            continue;
                        const float cost = length(root - guide.fiber.points.front().sample.position) +
                            (guide.curve.source_component == component ? 0.f : .42f * guide_pitch);
                        if (cost < best) {
                            id = k;
                            best = cost;
                        }
                    }
                }
        // A sparse patch needs a local guide of its own. Do not tie its
        // undercoat to a distant guide that steers a different scalp patch.
        const bool make_guide = match.authored_loft && live_guides < o.max_macro_locks &&
                                (id == streams.size() || best > .45f * guide_pitch);
        if (id == streams.size() && !make_guide)
            return;
        const auto variation = random01(match.id);
        std::optional<ScalpPin> pin;
        if (match.authored_loft) {
            if (grow_authored_loft(a, f, o, match, variation, fiber))
                pin = match.pin;
        } else if (match.head_bed) {
            if (grow_head_bed(a, f, o, match, variation, fiber))
                pin = match.pin;
        } else if (match.surface_seed && grow_recessed_bed(a, o, match, variation, fiber)) {
            pin = match.pin;
        } else {
            pin = grow_wall_fill(a, f, o, match, variation, fiber);
        }
        if (pin && !fill_roots.clear(scalp_pin_position(a.scalp, *pin), separation))
            pin.reset();
        if (!pin) {
            if (match.authored_loft || match.head_bed || match.surface_seed ||
                !grow_conformal_undercoat(a, f, o, match.pin, match.seat, variation, fiber))
                return;
            pin = match.pin;
        }
        DraftCurve curve;
        curve.kind = CurveKind::conformal_undercoat;
        curve.layer = MTG_LAYER_UNDERCOAT;
        curve.pin = *pin;
        curve.feature = f.feature_by_face[match.seat.wall.ref.face];
        curve.source_component = curve.attachment_component = component;
        if (make_guide)
            id = streams.size();
        curve.guide_curve_index = LockId(id);
        curve.scalp_gather_end = fiber.gather;
        curve.density_key = random01(match.id + 2);
        curve.flyaway_key = random01(match.id + 3);
        curve.feather_tip = true;
        if (match.seat.thickness >= 4.2f * mm && !match.surface_seed && !match.head_bed && !match.authored_loft)
            extend_rear_undercoat(a, scalp_pin_position(a.scalp, *pin), fiber);
        const float gather_u = make_guide ? gather_fraction(fiber) : streams[id].fiber.points[streams[id].fiber.gather].stream_u;
        bind_fiber(a, o, curve, fiber, gather_u);
        if (make_guide) {
            auto &stream = streams.emplace_back();
            stream.curve = curve;
            stream.curve.kind = CurveKind::macro_guide;
            stream.fiber = fiber;
            near_guides[cell].push_back(id);
            ++live_guides;
        }
        curve.points = {std::uint32_t(undercoat.points.size()), std::uint32_t(fiber.points.size())};
        undercoat.points.insert(undercoat.points.end(), fiber.points.begin(), fiber.points.end());
        undercoat.curves.push_back(curve);
        root_diagnostics.head_bed_curves += match.head_bed;
        root_diagnostics.authored_loft_curves += match.authored_loft;
        root_diagnostics.authored_loft_guides += make_guide;
        fill_roots.add(scalp_pin_position(a.scalp, *pin));
        d.thin_shell_curves += match.seat.thickness < 4.2f * mm;
    };
    // A radial column can overlook a recessed wall. Keep a share of the
    // undercoat for those measured patches before filling the general cap.
    const auto head_bed_budget = undercoat_goal * 3 / 4;
    std::size_t bed_cursor = 0;
    if (closed_head || a.scalp.is_explicit)
        for (; bed_cursor < matches.size() && undercoat.curves.size() < head_bed_budget; ++bed_cursor) {
            const auto &match = matches[bed_cursor];
            if (match.head_bed || match.authored_loft)
                emit_undercoat(match);
        }
    const auto recessed_budget = std::min(undercoat_goal, undercoat.curves.size() + undercoat_goal / 3);
    for (const auto &match : matches) {
        if (undercoat.curves.size() >= recessed_budget)
            break;
        if (match.surface_seed)
            emit_undercoat(match);
    }
    for (std::size_t i = 0; i < matches.size() && undercoat.curves.size() < undercoat_goal; ++i) {
        const auto &match = matches[i];
        if (!match.authored_loft || i >= bed_cursor)
            emit_undercoat(match);
    }
    d.undercoat_curves = std::uint32_t(undercoat.curves.size());

    // Match rooted candidates to a Poisson process on the covered cap. Retain
    // the existing lock proportions when the requested density exhausts the
    // spaced candidates, keeping the remaining authored streams available.
    const auto selected = std::min(viable, budget - undercoat.curves.size());
    if (selected < viable) {
        struct Candidate { std::size_t batch, curve; };
        std::vector<Candidate> candidates;
        candidates.reserve(viable);
        for (std::size_t i = 0; i < batches.size(); ++i)
            for (std::size_t j = 0; j < batches[i].curves.size(); ++j)
                candidates.push_back({i, j});
        const auto root_of = [&](std::size_t i) {
            const auto [b, c] = candidates[i];
            const auto &batch = batches[b];
            return batch.points[batch.curves[c].points.first].sample.position;
        };
        const float separation = .52f * mm;
        FollicleGrid roots(separation);
        for (const auto &c : undercoat.curves)
            roots.add(undercoat.points[c.points.first].sample.position);
        std::vector<std::size_t> order(viable);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](auto x, auto y) {
            return hash32(std::uint32_t(x) ^ o.seed) < hash32(std::uint32_t(y) ^ o.seed);
        });
        std::vector<bool> kept(viable);
        std::size_t spaced = 0;
        for (const auto i : order) {
            if (spaced == selected)
                break;
            const auto p = root_of(i);
            if (!roots.clear(p, separation))
                continue;
            roots.add(p);
            kept[i] = true;
            ++spaced;
        }
        const auto remaining = selected - spaced;
        std::size_t row = 0, seen = 0;
        for (auto &batch : batches)
            std::erase_if(batch.curves, [&](const DraftCurve &) {
                if (kept[row++])
                    return false;
                const auto previous = seen++;
                return std::uint64_t(seen) * remaining / (viable - spaced) ==
                       std::uint64_t(previous) * remaining / (viable - spaced);
            });
    }
    if (selected + undercoat.curves.size() < budget && selected) {
        // When the footprint rejects more than the oversampling reserve,
        // distribute the remaining slots around viable covered follicles.
        Batch reserve;
        std::vector<std::pair<std::size_t, std::size_t>> donors;
        for (std::size_t i = 0; i < batches.size(); ++i)
            for (std::size_t j = 0; j < batches[i].curves.size(); ++j)
                donors.emplace_back(i, j);
        const auto needed = budget - selected - undercoat.curves.size();
        FollicleGrid occupied(.30f * mm);
        for (const auto &[bi, ci] : donors)
            occupied.add(batches[bi].points[batches[bi].curves[ci].points.first].sample.position);
        for (const auto &curve : undercoat.curves)
            occupied.add(undercoat.points[curve.points.first].sample.position);
        std::vector<DraftPoint> offset;
        for (unsigned pass = 0; pass < 4 && reserve.curves.size() < needed; ++pass) {
            for (std::size_t i = 0; i < donors.size() && reserve.curves.size() < needed; ++i) {
                const auto [bi, ci] = donors[i];
                const auto &batch = batches[bi];
                auto curve = batch.curves[ci];
                const auto span = std::span(batch.points).subspan(curve.points.first, curve.points.count);
                const auto original = span.front().sample.position;
                const auto n = scalp_normal(a, curve.pin);
                const auto side = unit(cross(n, std::abs(n.z) < .8f ? Vec3f{0, 0, 1} : Vec3f{0, 1, 0}));
                const auto angle = 2.f * std::numbers::pi_v<float> * random01(o.seed ^ std::uint32_t(i + pass * donors.size()));
                const auto shift = (side * std::cos(angle) + cross(n, side) * std::sin(angle)) * ((.56f + .16f * pass) * mm);
                const auto pin = region_pin(a, original + shift, 1.5f * mm, {}, &curve.pin);
                if (!pin)
                    continue;
                const auto root = scalp_pin_position(a.scalp, *pin);
                if (!occupied.clear(root, .30f * mm))
                    continue;
                const auto cover = follicle_footprint(a, root, &*pin);
                if (!cover || (!curve.thin_tier && isolated_thin_tier(a, root, *cover)))
                    continue;
                offset.assign(span.begin(), span.end());
                bool clear = true;
                for (unsigned j = 0; j <= curve.scalp_gather_end; ++j) {
                    const auto fade = 1.f - smooth(float(j) / curve.scalp_gather_end);
                    offset[j].sample.position = offset[j].sample.position + (root - original) * fade;
                    if (j == 0) {
                        if (a.scalp.is_explicit)
                            offset[j].sample.position = root;
                        continue;
                    }
                    const auto from = offset[j - 1].sample.position, to = offset[j].sample.position;
                    if (j <= curve.authored_shell_entry)
                        continue; // The complete shifted approach is tested below.
                    if (length(to - from) < .25f * mm || crosses_cavity(a, from, to) ||
                        open_barrier_crossed(a, from, to) ||
                        (a.explicit_head && !explicit_head_clear(a, to, 0.f))) {
                        clear = false;
                        break;
                    }
                }
                if (!clear || (curve.authored_shell_entry && !authored_root_prefix_supported(a, *pin,
                    std::span(offset).first(curve.authored_shell_entry + 1))))
                    continue;
                curve.pin = *pin;
                curve.points = {std::uint32_t(reserve.points.size()), std::uint32_t(offset.size())};
                reserve.points.insert(reserve.points.end(), offset.begin(), offset.end());
                reserve.curves.push_back(curve);
                occupied.add(root);
            }
        }
        batches.push_back(std::move(reserve));
    }
    batches.push_back(std::move(undercoat));
    d.scalp_routes.clear();
    std::vector<DraftPoint>().swap(d.points);
    d.curves.clear();
    std::vector<bool> used_stream(streams.size());
    std::vector<bool> covered_stream(streams.size());
    for (std::size_t i = 0; i < streams.size(); ++i) {
        if (i >= source_stream_count) {
            covered_stream[i] = true;
            continue;
        }
        if (streams[i].exterior.empty() || streams[i].fiber.points.empty() || streams[i].curve.pin.triangle < 0)
            continue;
        const auto root = streams[i].fiber.points.front().sample.position;
        const auto cover = follicle_footprint(a, root, &streams[i].curve.pin);
        covered_stream[i] = cover && !isolated_thin_tier(a, root, *cover);
    }
    std::size_t point_count = 0;
    for (const auto &batch : batches) {
        for (const auto &curve : batch.curves) {
            point_count += curve.points.count;
            const auto id = curve.guide_curve_index;
            if (!covered_stream[id]) {
                auto &stream = streams[id];
                stream.curve = curve;
                stream.curve.kind = CurveKind::macro_guide;
                const auto span = std::span(batch.points).subspan(curve.points.first, curve.points.count);
                stream.fiber.points.assign(span.begin(), span.end());
                stream.fiber.gather = curve.scalp_gather_end;
                stream.fiber.authored_shell_entry = curve.authored_shell_entry;
                covered_stream[id] = true;
            }
            used_stream[id] = true;
        }
    }
    for (std::size_t i = 0; i < streams.size(); ++i)
        if (used_stream[i])
            point_count += streams[i].fiber.points.size();
    if (point_count > INT32_MAX)
        throw SolveError(MTG_LIMIT_EXCEEDED, "Rooted groom exceeds Blender's point domain");
    d.points.reserve(point_count);
    d.curves.reserve(n);
    auto emit = [&](DraftCurve curve, LockId guide, std::span<const DraftPoint> points) {
        if (curve.authored_shell_entry) {
            root_diagnostics.authored_shell_guides += curve.kind == CurveKind::macro_guide;
            root_diagnostics.authored_shell_curves += curve.kind != CurveKind::macro_guide;
        }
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
        emit(streams[i].curve, id, streams[i].fiber.points);
    }
    for (const auto &batch : batches)
        for (const auto &curve : batch.curves)
            emit(curve, remap[curve.guide_curve_index], std::span(batch.points).subspan(curve.points.first, curve.points.count));
    if (!d.guide_curve_count || d.curves.size() == d.guide_curve_count)
        throw SolveError(MTG_NO_GROOM, a.scalp.is_explicit ? "Explicit scalp has insufficient supported roots"
                                                            : "No complete scalp-to-tip streams with cavity clearance");
    group_motion_locks(a, d);
    root_diagnostics.guides_before_clearance = d.guide_curve_count;
    d.rejected_candidate_curves = std::uint32_t(render_candidates - viable);
    root_diagnostics.refill_ms = root_elapsed(stage);
}

} // namespace mtg
