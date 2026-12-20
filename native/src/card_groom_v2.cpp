#if defined(MTG_BUILD_CARDS_V2)
#include "card_v2_internal.hpp"
#include "precision_internal.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <queue>
#include <tuple>

namespace mtg {
namespace {
using namespace structural_math;
using U32 = std::uint32_t;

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

// Region is independent of the detector label: a fringe often contains
// sheet, cheek and wisp children, and a single sheet can run to the nape.
enum class Region { fringe, framing, mantle, fall, count };
constexpr float fringe_half_span = .78f;
using RegionWeights = std::array<float, std::size_t(Region::count)>;
Region region_of(const CranialFit &head, Vec3f tip, float hanging) {
    const auto d = (tip - head.head_center) * (1.f / head.skull_radius);
    if (hanging > .45f)
        return Region::fall;
    if (d.x > .48f && std::abs(d.y) < fringe_half_span && d.z > -1.25f && d.z < .68f)
        return Region::fringe;
    if (d.x > .12f && d.z < .68f)
        return Region::framing;
    return Region::mantle;
}

struct Strand {
    ScalpPin pin;
    ComponentId component, attachment;
    FeatureKind feature;
    Path path;
    Region region{Region::mantle};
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
void fair(Path &path, float amount) {
    auto prev = path.front();
    for (std::size_t i = 1; i + 1 < path.size(); ++i) {
        const auto mid = between(prev, path[i + 1], .5f);
        prev = path[i];
        path[i] = between(prev, mid, amount);
    }
}

// A guide can have siblings of different lengths or with a split distal
// section. Coalesce only spatially close siblings, never two semantic keys.
constexpr std::size_t sample_count = 7;
using Signature = std::array<Vec3f, sample_count>;
struct Cluster {
    U32 leader;
    Signature shape;
    float span;
    std::vector<U32> members;
    float separation{INFINITY}, distal_score{};
};
struct Family {
    FeatureKind feature{};
    Region region{};
    float weight{};
    U32 allocated{};
    std::vector<Cluster> clusters;
};
struct Layer {
    std::vector<Family> families;
    RegionWeights weights{}, spent{};
};
using Pools = std::array<Layer, 4>;
float distance2(const Signature &a, const Signature &b) {
    float sum = 0;
    for (std::size_t i = 0; i < sample_count; ++i) {
        const auto d = a[i] - b[i];
        sum += dot(d, d);
    }
    return sum / sample_count;
}

// Plaits articulate from the shoulder; a loose lock needs a longer fall
// to behave as a gathered tail. Scalp travel is not free length.
float hanging_weight(const CardV2Context &ctx, Vec3f tip) {
    const auto &head = ctx.analysis.source.cranial;
    const float drop = (head.head_center.z - tip.z) / head.skull_radius;
    const float release = ctx.analysis.flow.braids.sections.empty() ? 2.9f : 1.15f;
    return smooth(drop - release);
}

struct Groom {
    const CardV2Context &ctx;
    const GroomDraft &draft;
    const PointStorage &points;
    const SourceAnalysis &src = ctx.analysis.source;
    const FlowAndFeatures &flow = ctx.analysis.flow;
    const float radius = src.cranial.skull_radius;

    Path read(const DraftCurve &curve, bool with_color = true) const {
        Path path;
        path.reserve(curve.points.count);
        for (U32 j = 0; j < curve.points.count; ++j) {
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
            const int section = face >= 0 && !flow.braids.section_by_face.empty() ? flow.braids.section_by_face[face] : invalid_id;
            path.push_back({sample.position, src.frame.canonical_direction({n[0], n[1], n[2]}),
                            color, 0.f, section >= 0 ? section : curve.braid_bundle});
        }
        return path;
    }

    Pools partition() const {
        using FamilyKey = std::tuple<int, Region, ComponentId, int, int, FeatureKind>;
        using LaneKey = std::tuple<LockId, CurveId>;
        std::map<FamilyKey, std::map<LaneKey, std::vector<U32>>> hierarchy;
        for (U32 id = draft.guide_curve_count; id < draft.curves.size(); ++id) {
            const auto &c = draft.curves[id];
            if (c.pin.triangle < 0 || c.points.count < 2 || c.layer < 0 || c.layer > MTG_LAYER_HALO)
                continue;
            auto kind = c.feature >= 0 ? flow.features[c.feature].kind : FeatureKind::sheet;
            if (c.braid_bundle >= 0 || c.updo_region == MTG_UPDO_PLAIT)
                kind = FeatureKind::braid_lobe;
            else if (c.stem_routed)
                kind = FeatureKind::ahoge;
            else if (kind == FeatureKind::sheet && c.foreground_tier == MTG_TIER_CHEEK)
                kind = FeatureKind::cheek_petal;
            const auto tip = draft.points[c.points.first + c.points.count - 1].sample.position;
            const auto zone = region_of(src.cranial, tip, hanging_weight(ctx, tip));
            auto &lanes = hierarchy[{c.layer, zone, c.source_component, c.braid_bundle, c.updo_region, kind}];
            lanes[{c.lock_id, c.guide_curve_index}].push_back(id);
        }
        Pools pools;
        for (const auto &[key, lanes] : hierarchy) {
            auto [layer, zone, component, bundle, region, kind] = key;
            Family family;
            family.feature = kind;
            family.region = zone;
            const bool accent = kind == FeatureKind::braid_lobe || kind == FeatureKind::ahoge ||
                                kind == FeatureKind::decorative_curl || kind == FeatureKind::drill ||
                                kind == FeatureKind::cheek_petal;
            float total = 0;
            U32 mass = 0;
            for (const auto &[lane, members] : lanes) {
                const auto first = family.clusters.size();
                for (auto id : members) {
                    const auto path = read(draft.curves[id], false);
                    const auto arc = stations(path);
                    if (arc.back() < .08f * radius)
                        continue;
                    const auto samples = resample(path, arc, sample_count);
                    Signature shape;
                    for (std::size_t i = 0; i < sample_count; ++i)
                        shape[i] = samples[i].p;
                    ++mass;
                    total += arc.back() / radius;
                    auto &clusters = family.clusters;
                    std::size_t best = clusters.size();
                    float error = (.065f * radius) * (.065f * radius);
                    for (std::size_t i = first; i < clusters.size(); ++i) {
                        const float e = distance2(clusters[i].shape, shape);
                        if (e < error && length(shape.back() - clusters[i].shape.back()) < .10f * radius) {
                            error = e;
                            best = i;
                        }
                    }
                    if (best == clusters.size())
                        clusters.push_back({id, shape, arc.back(), {id}});
                    else
                        clusters[best].members.push_back(id);
                }
            }
            if (!mass)
                continue;
            // Sublinear volume apportions independent small locks without a
            // per-component minimum. Singleton scan dust cannot exhaust a tier.
            const float importance = kind == FeatureKind::ahoge ? 3.4f : kind == FeatureKind::braid_lobe ? 2.8f :
                                     accent ? 1.4f : region == MTG_UPDO_COIL ? 1.5f : 1.f;
            family.weight = std::pow(float(mass), .72f) * std::clamp(std::sqrt(total / mass), .85f, 1.65f) * importance;
            if (mass < 4 && !accent)
                family.weight *= .22f;
            pools[layer].weights[std::size_t(zone)] += mass;
            pools[layer].families.push_back(std::move(family));
        }
        // Apportion triangles per occupied zone, not per metre of fibre.
        // A free fall needs several times as many stations for articulation;
        // charge for that once here, not again in every exemplar score. Fade
        // out sparsely supported zones instead of forcing four fixed quotas.
        constexpr RegionWeights area{1.50f, .78f, 1.25f, 4.65f};
        for (auto &layer : pools) {
            for (std::size_t i = 0; i < area.size(); ++i) {
                auto &mass = layer.weights[i];
                mass = area[i] * std::pow(mass, .26f) * std::min(1.f, mass / 96.f);
            }
        }
        return pools;
    }

    Strand fit(const Cluster &cluster, const Family &family, U32 role) const {
        const auto kind = family.feature;
        const auto &curve = draft.curves[cluster.leader];
        Strand strand{curve.pin, curve.source_component, curve.attachment_component, kind, {}, family.region};
        auto &path = strand.path;
        constexpr U32 samples = 41;
        // Accumulate samples in normalized arc, not CV index: precision
        // refinement returns variable counts and nonuniform scalp prefixes.
        std::array<float, samples> variance{};
        U32 count = 0;
        for (auto id : cluster.members) {
            const auto raw = read(draft.curves[id]);
            const auto row = resample(raw, stations(raw), samples);
            ++count;
            if (count == 1) {
                path = row;
                continue;
            }
            for (U32 i = 0; i < samples; ++i) {
                const auto delta = row[i].p - path[i].p;
                path[i] = between(path[i], row[i], 1.f / count);
                variance[i] += dot(delta, row[i].p - path[i].p);
            }
        }
        const bool braid = kind == FeatureKind::braid_lobe;
        const bool fine = kind == FeatureKind::ahoge;
        const bool base = role == AH_CARD_LAYER_BASE, body = role == AH_CARD_LAYER_BODY;
        const bool fringe = family.region == Region::fringe;
        const bool mantle = family.region == Region::mantle;
        // Size sections in skull units. Long tails must not inflate the width
        // of unrelated bangs via the diagonal of the full sculpt's bounds.
        const bool wisp = kind == FeatureKind::thin_wisp;
        const bool curl = kind == FeatureKind::decorative_curl || kind == FeatureKind::drill;
        const bool bang = fringe || kind == FeatureKind::bang;
        const float pitch = fine ? .038f : wisp ? .048f : bang ? .070f :
                            (curl || braid) ? .082f : mantle ? .16f : .102f;
        const float layer = base ? 1.f : body ? .58f : .24f;
        const float size = std::clamp(cluster.span / radius, .60f, 1.f);
        const float overlap = std::clamp(std::pow(30000.f / ctx.options.triangle_budget, .32f), .84f, 1.65f);
        const float crown_width = (base ? .16f : .083f) * (fringe ? .62f : 1.f) * radius;
        const bool bed = base && mantle && !wisp && !fine && !bang && !curl && !braid;
        const float taper = (fine || wisp) ? .74f : bed ? .92f : base ? .87f : .80f;
        // On the uniform arc grid, damp changes in the second difference.
        // Preserve sustained bends, material samples and both endpoints.
        std::array<Vec3f, samples> bend{};
        for (U32 i = 1; i + 1 < samples; ++i)
            bend[i] = (path[i - 1].p + path[i + 1].p) * .5f - path[i].p;
        for (U32 i = 0; i < samples; ++i) {
            auto &k = path[i];
            if (i && i + 1 < samples)
                k.p = k.p + (bend[i] - (bend[i - 1] + bend[i + 1]) * .5f) * .14f;
            const float spread = std::sqrt(std::max(0.f, variance[i] / count));
            float half = layer * (pitch * radius * size * overlap + .75f * spread);
            const float u = float(i) / (samples - 1);
            const float crown = smooth(((k.p.z - src.cranial.head_center.z) / radius - .34f) / .55f);
            if (!fine && !wisp && (base || body))
                half = std::max(half, crown_width * crown * (1.f - smooth(u / .6f)));
            k.width = half * (1.f - (bed ? .61f : .93f) * smooth((u - taper) / (1.f - taper)));
        }
        if (base || body) {
            auto &root = path.front();
            const auto n = src.scalp.is_explicit ? scalp_normal(src.scalp, strand.pin) : dome_normal(src.cranial, root.p);
            const auto d = path[2].p - root.p;
            auto along = d - n * dot(d, n);
            const float crown = smooth((n.z - .28f) / .6f);
            root.n = n;
            const float extent = std::min(.28f * cluster.span, (base ? .075f + .18f * crown : .05f + .12f * crown) * radius);
            if (!fine && !wisp && length(along) > .22f * length(d)) {
                along = unit(along);
                const auto origin = root;
                for (float f : {.5f, 1.f}) {
                    auto k = origin;
                    k.p = origin.p - along * (extent * f);
                    k.n = n;
                    k.width *= 1.f + .18f * f;
                    path.insert(path.begin(), k);
                }
            }
        }
        return strand;
    }
};

// Select real exemplars rather than centroids between guide curves. The
// k-center radius is maintained incrementally within each semantic family.
Family *next_family(Layer &layer) {
    Family *chosen = nullptr;
    float lowest = INFINITY, best = -1.f;
    for (auto &family : layer.families) {
        if (family.allocated == family.clusters.size())
            continue;
        const auto zone = std::size_t(family.region);
        const float cost = layer.spent[zone] / layer.weights[zone];
        const float priority = family.weight / (.62f + family.allocated);
        if (cost < lowest || (cost == lowest && priority > best)) {
            lowest = cost;
            best = priority;
            chosen = &family;
        }
    }
    return chosen;
}
const Cluster &take_cluster(Family &family, std::size_t index) {
    auto &clusters = family.clusters;
    auto &chosen = clusters[family.allocated++];
    if (index != family.allocated - 1)
        std::swap(chosen, clusters[index]);
    for (auto it = clusters.begin() + family.allocated; it != clusters.end(); ++it)
        it->separation = std::min(it->separation, distance2(chosen.shape, it->shape));
    return chosen;
}
const Cluster &select_cluster(Family &family, float radius) {
    const auto &clusters = family.clusters;
    const auto score = [&](const Cluster &c) {
        const float spacing = family.allocated ? std::sqrt(c.separation) / radius : 1.f;
        const float support = 1.f + .25f * std::log(float(c.members.size()));
        return spacing * support * std::clamp(std::sqrt(c.span / radius), .8f, 1.45f);
    };
    auto best = std::max_element(clusters.begin() + family.allocated, clusters.end(),
                                 [&](const Cluster &a, const Cluster &b) { return score(a) < score(b); });
    return take_cluster(family, std::size_t(best - clusters.begin()));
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
    for (std::size_t i = 0; i < path.size(); ++i) {
        const auto &p = path[i];
        const auto before = i ? unit(p.p - path[i - 1].p) : Vec3f{};
        const auto after = i + 1 < path.size() ? unit(path[i + 1].p - p.p) : Vec3f{};
        const auto t = unit(before + after);
        auto n = perpendicular(t, p.n);
        if (i) {
            const auto &prev = result.back();
            const auto prior = transport_section(prev.n, prev.t, t);
            if (dot(n, prior) < 0.f)
                n = n * -1.f;
            n = blend(prior, n, .34f);
        }
        result.push_back(orient(t, n));
    }
    return result;
}

void write(float (&dst)[3], Vec3f value) {
    dst[0] = value.x;
    dst[1] = value.y;
    dst[2] = value.z;
}
void bind_rows(const SourceAnalysis &src, const Strand &strand, const Path &path, std::span<const Section> basis,
               std::span<const CardV2Row> rows, U32 columns, CardV2Geometry &out) {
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
    const auto pin = scalp_pin_position(src.scalp, strand.pin);
    const auto prefix = path.front().p - pin;
    const float start = length(prefix);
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
    if (start > 0.f) {
        guide.emergence_index = 1;
        add(pin, orient(prefix, basis.front().n), 0.f, invalid_id);
        if (src.scalp.is_explicit)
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
        const float thickness = columns == 3 ? length(v[1] - (v[0] + v[2]) * .5f) : 0.f;
        out.motion_rows.push_back({card.first_vertex + columns * i, columns, U32(out.cards.size() - 1), id, 0, card.layer_role,
            segment, fraction, u, frame.world_length(length(v[columns - 1] - v[0])), frame.world_length(thickness)});
    }
    guide.point_count = U32(out.motion_points.size()) - guide.first_point;
    out.motion_guides.push_back(guide);
}

struct Emitter {
    const CardV2Context &ctx;
    CardV2Geometry &out;
    const SourceAnalysis &src = ctx.analysis.source;
    const float radius = src.cranial.skull_radius;
    const float margin = src.frame.canonical_mm(ctx.solve.head_clearance_mm);

    U32 used() const { return U32(out.indices.size() / 3); }
    U32 left() const { return ctx.options.triangle_budget - used(); }

    bool sweep(Path &path, std::vector<Section> &basis, std::span<CardV2Row> rows,
               std::span<std::array<Vec3f, 3>> normals, U32 columns, float arch, float floor) const {
        const U32 segments = U32(path.size()) - 1;
        // Retry only from the unshifted rail, never accumulating edge offsets.
        // A moved row affects both neighboring spans and their transported
        // frames, so certify the entire candidate again before committing it.
        constexpr int repair_limit = 3;
        for (int pass = 0; ; ++pass) {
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
                // Bound the offset-curve Jacobian before the inner edge can reverse.
                for (auto j : {i - 1, i}) {
                    const auto &s = basis[j];
                    const float skew = std::abs(dot(s.b, along)) + (columns == 3 ? arch * std::abs(dot(s.n, along)) : 0.f);
                    path[j].width = std::min(path[j].width, .415f * extent / std::max(.001f, skew));
                }
            }
            if (degenerate) {
                if (pass >= repair_limit)
                    return false;
                continue;
            }
            for (U32 i = 0; i <= segments; ++i) {
                auto &row = rows[i];
                const auto &k = path[i];
                const auto &s = basis[i];
                row.color = k.rgb;
                Vec3f shift{};
                for (U32 j = 0; j < columns; ++j) {
                    const float side = 2.f * j / (columns - 1) - 1.f;
                    const float rise = columns == 3 ? (.45f - side * side) * arch : 0.f;
                    row.position[j] = k.p + (s.b * side + s.n * rise) * k.width;
                    normals[i][j] = unit(s.n + s.b * (side * arch));
                    const auto p = row.position[j] + shift;
                    shift = shift + (outside(src, p, floor) - p);
                }
                for (U32 j = 0; j < columns; ++j)
                    row.position[j] = row.position[j] + shift;
            }
            bool clear = true;
            for (U32 i = 0; i < segments; ++i) {
                const auto &a = rows[i].position, &b = rows[i + 1].position;
                const auto n = unit(basis[i].n + basis[i + 1].n);
                const auto &na = normals[i], &nb = normals[i + 1];
                for (U32 j = 0; j + 1 < columns; ++j) {
                    const auto p = a[j], q = a[j + 1], r = b[j + 1], s = b[j];
                    // Both diagonals must be forward and clear, even after
                    // importers retriangulate the quad.
                    const bool fold = dot(cross(q - p, r - p), na[j] + na[j + 1] + nb[j + 1]) <= 0.f ||
                                      dot(cross(r - p, s - p), na[j] + nb[j + 1] + nb[j]) <= 0.f ||
                                      dot(cross(q - p, s - p), n) <= 0.f || dot(cross(r - q, s - q), n) <= 0.f;
                    if (!fold && clear_triangle(src, p, q, r, margin) && clear_triangle(src, p, r, s, margin) &&
                        clear_triangle(src, p, q, s, margin) && clear_triangle(src, q, r, s, margin))
                        continue;
                    if (pass >= repair_limit)
                        return false;
                    clear = false;
                    for (auto index : {i, i + 1}) {
                        auto &k = path[index];
                        k.width *= fold ? .6f : .86f;
                        if (!fold) {
                            const auto normal = src.scalp.is_explicit ? unit(k.n) : dome_normal(src.cranial, k.p);
                            k.p = outside(src, k.p + normal * (.028f * radius), floor);
                        }
                    }
                    break;
                }
            }
            if (clear)
                break;
        }
        // Keep the motion rail on the translated section, including any
        // differential shifts required by the scalp at the section edges.
        for (U32 i = 0; i <= segments; ++i) {
            const auto &v = rows[i].position;
            path[i].p = (v[0] + v[columns - 1]) * .5f;
            if (columns == 3)
                path[i].p = blend(path[i].p, v[1], .55f);
        }
        return true;
    }

    // A broad undercoat benefits from a crowned section. Slim outer locks
    // use two rails with interpolated edge normals, spending their triangles
    // along the curl rather than on a nearly coplanar center rail.
    bool emit(Strand strand, U32 role) {
        const bool foundation = role == AH_CARD_LAYER_LINING;
        if (left() < 20 || strand.path.size() < 2)
            return false;
        const bool base = role == AH_CARD_LAYER_BASE || role == AH_CARD_LAYER_LINING;
        const bool body = role == AH_CARD_LAYER_BODY;
        const bool feature = strand.feature == FeatureKind::ahoge || strand.feature == FeatureKind::braid_lobe ||
                             strand.feature == FeatureKind::decorative_curl || strand.feature == FeatureKind::drill;
        auto &raw = strand.path;
        const float offset = base ? -.007f : body ? .002f : .010f;
        // Separate both the rail and the final section floors. Keep the
        // per-lock stagger below the pitch, independent of tessellation.
        const float band = foundation ? 0.f : base ? 1.f : body ? 2.f : 3.f;
        const float stagger = float(U32(out.cards.size()) * 2654435769u) * 0x1p-32f;
        const float floor = margin + (.019f + .009f * band + .003f * stagger) * radius;
        for (auto &k : raw) {
            if (!foundation) {
                // Preserve the measured drop line as the optical layers converge.
                const float fade = smooth(length(k.p - raw.back().p) / (.15f * radius));
                k.p = k.p + unit(k.n) * (offset * radius * fade);
            }
            k.p = outside(src, k.p, floor + .004f * radius);
        }
        // At a tucked gather the raw nearest face may be the side wall
        // of a crease. Anchor proximal frames to the convex scalp envelope
        // so a wide root cannot stand vertically like a fin.
        if (!foundation && !src.scalp.is_explicit && strand.feature != FeatureKind::ahoge) {
            for (auto &k : raw) {
                const auto d = k.p - src.cranial.head_center;
                const float cover = smooth((d.z / radius - .34f) / .56f) * smooth((1.52f - length(d) / radius) / .28f);
                k.n = unit(blend(k.n, dome_normal(src.cranial, k.p), .96f * cover));
            }
        }
        auto arc = stations(raw);
        const float span = arc.back();
        if (!(span > .065f * radius) || !std::isfinite(span))
            return false;
        float turn = 0.f;
        for (std::size_t i = 1; i + 1 < raw.size(); ++i) {
            const auto a = unit(raw[i].p - raw[i - 1].p), b = unit(raw[i + 1].p - raw[i].p);
            const float angle = std::min(1.4f, length(a - b));
            arc[i] += (turn + .5f * angle) * .18f * radius;
            turn += angle;
        }
        arc.back() += turn * .18f * radius;
        const bool broad = strand.region != Region::fringe && strand.feature != FeatureKind::thin_wisp &&
                           strand.feature != FeatureKind::ahoge;
        const U32 columns = base && broad ? 3 : 2;
        const float hanging = std::sqrt(hanging_weight(ctx, raw.back().p));
        const float detail = 3.1f + .93f * span / radius + (base ? .82f : 1.05f) * turn + (feature ? 2.f : 0.f);
        const float resolution = std::clamp(detail, 5.f, columns == 3 ? 15.f : 18.f) + 6.f * hanging;
        const auto segments = std::min(left() / (2 * (columns - 1)), U32(std::lround(resolution)));
        // Concentrate the additional rows on the swinging end, retaining
        // the curvature term through the shoulder and tie.
        const float weighted_span = arc.back();
        for (auto &distance : arc) {
            const float u = distance / weighted_span;
            distance *= 1.f + 1.45f * hanging * u * u;
        }
        auto path = resample(raw, arc, segments + 1);
        std::vector<CardV2Row> rows(path.size());
        std::vector<std::array<Vec3f, 3>> normals(path.size());
        const float arch = foundation ? .12f : body ? .30f : .23f;
        std::vector<Section> basis;
        if (!sweep(path, basis, rows, normals, columns, arch, floor))
            return false;
        AhCardsV2CardRange range{};
        range.structural_lock_id = U32(out.motion_guides.size());
        range.component_id = strand.component;
        range.feature_role = card_v2_feature_role(strand.feature);
        range.flags = AH_CARD_V2_RANGE_WIDTH_UNOBSERVED | AH_CARD_V2_RANGE_DEPTH_UNOBSERVED;
        range.tip_archetype = foundation ? AH_CARD_V2_TIP_UNOBSERVED : AH_CARD_V2_TIP_TAPERED;
        range.layer_role = role;
        range.tile_index = card_v2_tile_for_lock(ctx, role, range.structural_lock_id);
        // The UV interval is optical only. Never shorten the motion domain.
        // Map full feathered root (0.0) to full wispy tip (1.0) so cards dissolve
        // organically at both ends instead of showing square root patches or blunt tips.
        arc = stations(path);
        const auto &tile = ctx.tiles[range.tile_index];
        const float start_u = foundation ? .02f : 0.f;
        const float end = foundation ? .93f : base ? .98f : 1.f;
        const float total = arc.back();
        const float prefix = length(path.front().p - scalp_pin_position(src.scalp, strand.pin));
        float previous = -1.f, last_motion = -1.f;
        for (auto &u : arc) {
            const float motion = (prefix + u) / (prefix + total);
            if (!(motion > last_motion))
                return false;
            last_motion = motion;
            u = std::lerp(start_u, end, u / total);
            const float v = std::lerp(tile.v0, tile.v1, u);
            if (!(v > previous))
                return false;
            previous = v;
        }
        if (!append_card_v2_grid(ctx, rows, columns, range, out))
            return false;
        const auto &card = out.cards.back();
        for (U32 i = 0; i <= segments; ++i)
            for (U32 j = 0; j < columns; ++j)
                write(out.vertices[card.first_vertex + columns * i + j].normal, src.frame.world_direction(normals[i][j]));
        map_ribbon_strip_arc(tile, arc, columns, card, out);
        bind_rows(src, strand, path, basis, rows, columns, out);
        return true;
    }
};

// A sparse curl below the main fringe should not be averaged into its
// neighbors. Seed the lower contour from actual tip exemplars; leave the
// denser layers free to describe the volume behind these points.
void fringe_tips(const Groom &groom, Emitter &emit, Layer &layer) {
    const auto center = groom.src.cranial.head_center;
    constexpr int bins = 12;
    for (int bin = 0; bin < bins; ++bin) {
        Family *family = nullptr;
        U32 index = 0;
        float lowest = center.z;
        for (auto &f : layer.families) {
            if (f.region != Region::fringe)
                continue;
            for (U32 i = f.allocated; i < f.clusters.size(); ++i) {
                const auto tip = f.clusters[i].shape.back();
                const float u = .5f + (tip.y - center.y) / (2.f * fringe_half_span * groom.radius);
                if (int(u * bins) == bin && tip.z < lowest) {
                    lowest = tip.z;
                    family = &f;
                    index = i;
                }
            }
        }
        if (family) {
            const auto &chosen = take_cluster(*family, index);
            emit.emit(groom.fit(chosen, *family, AH_CARD_LAYER_BREAKUP), AH_CARD_LAYER_BREAKUP);
        }
    }
}

// A small number of long, returning curls can define the entire lower
// silhouette. Reserve dense representatives by distal separation in 3D,
// independently of component population. They are removed from the same
// cluster pools used for the rest of the solve, not layered duplicates.
void silhouette_locks(const Groom &groom, Emitter &emit, Pools &pools) {
    const float r = groom.radius;
    const auto center = groom.src.cranial.head_center;
    const auto limit = emit.used() + groom.ctx.options.triangle_budget / 10;
    for (auto &family : pools[MTG_LAYER_UNDERCOAT].families) {
        for (auto &c : family.clusters) {
            const auto tip = c.shape.back() - center;
            const float reach = std::max(-tip.z, .55f * length(tip));
            c.distal_score = reach > 1.15f * r ? reach * reach : 0.f;
        }
    }
    auto &pool = pools[MTG_LAYER_UNDERCOAT].families;
    while (emit.used() < limit && emit.left() >= 20) {
        Family *family = nullptr;
        std::size_t index = 0;
        float best = .14f * r * .14f * r;
        for (auto &f : pool) {
            for (std::size_t i = f.allocated; i < f.clusters.size(); ++i) {
                const auto &c = f.clusters[i];
                const float score = c.distal_score * std::clamp(c.span / r, 1.f, 6.f);
                if (score > best) {
                    best = score;
                    family = &f;
                    index = i;
                }
            }
        }
        if (!family)
            break;
        const auto &chosen = take_cluster(*family, index);
        auto strand = groom.fit(chosen, *family, AH_CARD_LAYER_BASE);
        if (!emit.emit(std::move(strand), AH_CARD_LAYER_BASE))
            continue;
        for (auto &f : pool) {
            for (std::size_t i = f.allocated; i < f.clusters.size(); ++i) {
                auto &c = f.clusters[i];
                const auto tip = c.shape.back() - chosen.shape.back();
                const auto bend = c.shape[sample_count - 2] - chosen.shape[sample_count - 2];
                c.distal_score = std::min(c.distal_score, dot(tip, tip) + .25f * dot(bend, bend));
            }
        }
    }
}

// A distance between two complete paths cannot tell whether their skirts
// still leave a slit. Track the cross section at each height on the four
// sides of the head. Only real, unselected children can close a deficit.
void cover_shell(const Groom &groom, Emitter &emit, const Pools &pools) {
    const auto &src = groom.src;
    const float r = groom.radius;
    constexpr int bins = 112, levels = 112;
    struct Cell {
        U32 demand{}, layers{}, last{~0u};
    };
    std::vector<Cell> cells(4 * bins * levels);
    const auto cell = [&](Vec3f p) -> Cell * {
        const auto d = (p - src.cranial.head_center) * (1.f / r);
        const bool sagittal = std::abs(d.x) > std::abs(d.y);
        const float depth = sagittal ? d.x : d.y;
        const float lateral = sagittal ? d.y : d.x;
        if (std::abs(depth) < .5f || std::abs(depth) > 3.f || std::abs(lateral) >= 2.f || d.z <= -3.f || d.z >= 1.f)
            return nullptr;
        const int side = 2 * int(sagittal) + int(depth > 0);
        const int x = int((lateral + 2.f) * (bins / 4.f));
        const int z = int((d.z + 3.f) * (levels / 4.f));
        return &cells[(side * levels + std::min(z, levels - 1)) * bins + std::min(x, bins - 1)];
    };
    // Stamp the *accepted* swept sections, not their nominal widths. A
    // distal point may have very little projected width after transport.
    std::size_t next = 0;
    const auto update = [&] {
        const auto &out = emit.out;
        // Sampling at half a cell resolves narrow, tilted sections. Clip
        // work for long spans that extend far outside the head charts.
        const auto steps_for = [&](float distance) {
            return 1 + int(std::min(distance / ((2.f / levels) * r), 2.f * levels));
        };
        const auto pos = [&](U32 id) {
            const auto &p = out.vertices[id].position;
            return src.frame.canonical_position({p[0], p[1], p[2]});
        };
        for (; next < out.motion_rows.size(); ++next) {
            const auto &b = out.motion_rows[next];
            if (!next || b.layer_id > AH_CARD_LAYER_BODY)
                continue;
            const auto &a = out.motion_rows[next - 1];
            if (a.card_id != b.card_id)
                continue;
            const auto p = pos(a.first_vertex), q = pos(a.first_vertex + a.vertex_count - 1);
            const auto u = pos(b.first_vertex), v = pos(b.first_vertex + b.vertex_count - 1);
            const int steps = steps_for(std::max(length(u - p), length(v - q)));
            for (int j = 0; j < steps; ++j) {
                const float f = float(j) / steps;
                // Sparse atlas margins do not occlude like the core. Give
                // dense base sections more credit than translucent body hair.
                const auto a0 = blend(p, u, f), b0 = blend(q, v, f);
                const float inset = b.layer_id == AH_CARD_LAYER_BODY ? .22f : .12f;
                const auto left = blend(a0, b0, inset), right = blend(b0, a0, inset);
                const int width = steps_for(length(right - left));
                for (int k = 0; k <= width; ++k)
                    if (auto *c = cell(blend(left, right, float(k) / width)); c && c->last != b.card_id) {
                        c->last = b.card_id;
                        ++c->layers;
                    }
            }
        }
    };
    struct Candidate {
        const Family &family;
        const Cluster &cluster;
        std::vector<Cell *> trace;
    };
    std::vector<Candidate> candidates;
    for (const auto &layer : pools) {
        for (const auto &family : layer.families) {
            for (U32 i = family.allocated; i < family.clusters.size(); ++i) {
                const auto &cluster = family.clusters[i];
                const auto range = groom.draft.curves[cluster.leader].points;
                Candidate candidate{family, cluster, {}};
                for (const auto &point : std::span(groom.draft.points).subspan(range.first, range.count)) {
                    auto *c = cell(point.sample.position);
                    if (c && (candidate.trace.empty() || candidate.trace.back() != c)) {
                        candidate.trace.push_back(c);
                        c->demand += U32(cluster.members.size());
                    }
                }
                if (!candidate.trace.empty())
                    candidates.push_back(std::move(candidate));
            }
        }
    }
    while (emit.left() >= 20) {
        update();
        Candidate *best = nullptr;
        float best_score = 0.f;
        for (auto &candidate : candidates) {
            float score = 0.f;
            for (auto *c : candidate.trace) {
                if (c->demand < 3 || c->layers >= 2)
                    continue;
                score += std::min(24u, c->demand) * (c->layers ? .28f : 1.f);
            }
            // Short locks have fewer samples but can cover a whole exposed
            // patch. Reward local coverage per unit of material, not CV count.
            score /= std::sqrt(std::max(1.f, candidate.cluster.span / r));
            if (score > best_score) {
                best_score = score;
                best = &candidate;
            }
        }
        if (!best)
            break;
        // A sparse flyaway can reinforce a gap, but is not a dense base.
        // Retire failed candidates too; they must never stall the scheduler.
        const auto &family = best->family;
        const bool fine = family.feature == FeatureKind::thin_wisp || family.feature == FeatureKind::ahoge;
        const auto role = fine ? AH_CARD_LAYER_BODY : AH_CARD_LAYER_BASE;
        emit.emit(groom.fit(best->cluster, family, role), role);
        best->trace.clear();
    }
}

// Fill the part from beneath with overlapping, scalp-bound foundation
// ribbons. Sample in angular coordinates so the strips also overlap around
// the curved shoulders. A missing authored scalp patch is not a hair root.
void part_underlap(Emitter &emit) {
    const auto &src = emit.src;
    const auto &h = src.cranial;
    const auto c = h.head_center;
    const auto r = h.head_radii;
    const int count = std::clamp(int(std::sqrt(emit.ctx.options.triangle_budget / 64.f)), 12, 26);
    const float pitch = 2.12f / (count - 1);
    constexpr int samples = 19;
    const auto lay = [&](float longitude, float latitude, float side) {
        Strand strip{{}, invalid_id, invalid_id, FeatureKind::sheet, {}};
        const bool front = side == 0.f;
        const float twist = src.parting.split() ? .025f * std::sin(4.f * longitude) : .24f * side;
        for (int j = 0; j < samples; ++j) {
            const float u = float(j) / (samples - 1);
            const float a = front ? std::lerp(.08f, .93f, u) : longitude + twist * u;
            const float b = front ? latitude : std::lerp(latitude - side * .24f, side * 1.24f, u);
            const auto q = Vec3f{std::sin(a) * std::cos(b), std::sin(b), std::cos(a) * std::cos(b)};
            const auto dir = Vec3f{r.x * q.x, r.y * q.y, r.z * q.z};
            const auto hit = ray_cast(src.scalp.mesh, src.scalp.bvh, c + dir * 2.f, unit(dir) * -1.f, 1.55f * length(dir));
            if (!hit && src.scalp.is_explicit)
                break;
            const auto p = hit && length(hit->position - c) > length(dir) ? hit->position : c + dir;
            const auto normal = unit(Vec3f{q.x / r.x, q.y / r.y, q.z / r.z});
            auto support = crown_bed_hit(src, p.x, p.y);
            if (!support || length(support->position - p) > .40f * emit.radius)
                support = nearest_exterior(src, p, .48f * emit.radius);
            if (!support)
                break;
            if (!j) {
                const auto pin = pin_to_scalp(src.scalp, p, .32f * emit.radius);
                if (!pin)
                    break;
                strip.pin = *pin;
                strip.component = strip.attachment = src.faces[support->ref.face].component;
            }
            const auto color = sample_base_color(emit.ctx.mesh, support->ref, emit.ctx.solve.fallback_color);
            const float cross_scale = front ? r.y : std::max(r.x, r.z) * std::max(.5f, std::cos(b));
            const float taper = front ? 1.f - .92f * smooth((u - .75f) * 4.f) : 1.f;
            const float width = std::max(.14f, pitch) * cross_scale * taper;
            strip.path.push_back({p + normal * (.032f * emit.radius), normal, color, width});
        }
        if (strip.path.size() >= 7) {
            fair(strip.path, .55f);
            emit.emit(std::move(strip), AH_CARD_LAYER_LINING);
        }
    };
    // Stop transverse parting travel on the crown. Forward of the part,
    // overlap it with sagittal, tip-tapered strips following the fringe.
    for (float a = -1.06f; a <= .32f; a += pitch) {
        const float x = c.x + r.x * std::sin(a);
        const float groove = src.parting.split() ? src.parting.at(x).y : src.parting.whorl_center.y;
        const float split = std::clamp((groove - c.y) / r.y, -.38f, .38f);
        for (const float side : {-1.f, 1.f})
            lay(a, split, side);
    }
    for (int i = 0; i < count; ++i)
        lay(0.f, -1.06f + i * pitch, 0.f);
}

std::optional<Strand> groom_prefix(const Groom &groom, Vec3f top, FeatureKind kind) {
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
    Strand lock{best->pin, best->source_component, best->attachment_component, kind, groom.read(*best)};
    lock.path.resize(prefix);
    for (auto &k : lock.path)
        k.width = (plait ? .10f : .068f) * r;
    return lock;
}

// A swept plait is often welded in short, disconnected lobes. Retain the
// closest *one* post-groom prefix for each measured sector and carry its
// pin and motion address into the distal continuation. No lock averaging.
void braid_tails(const Groom &groom, Emitter &emit) {
    const auto tracks = measured_plait_tracks(groom.ctx.analysis);
    if (tracks.empty())
        return;
    const float r = groom.radius;
    const auto limit = emit.used() + groom.ctx.options.triangle_budget / 10;
    // Visit widely separated sectors first, even at low LOD.
    std::size_t stride = tracks.size() / 3 + 1;
    while (std::gcd(stride, tracks.size()) != 1)
        ++stride;
    for (std::size_t i = 0; i < tracks.size() && emit.used() < limit; ++i) {
        const auto &track = tracks[i * stride % tracks.size()];
        const auto top = track.front().position;
        auto prefix = groom_prefix(groom, top, FeatureKind::braid_lobe);
        if (!prefix)
            continue;
        auto &lock = *prefix;
        for (const auto &sample : track) {
            const auto color = sample_base_color(groom.ctx.mesh, sample.support, groom.ctx.solve.fallback_color);
            const auto section = groom.flow.braids.section_by_face[sample.support.face];
            const float taper = smooth((sample.position.z - track.back().position.z) / (.45f * r));
            lock.path.push_back({sample.position, sample.outward, color, (.045f + .092f * taper) * r, section});
        }
        fair(lock.path, .24f);
        emit.emit(lock, AH_CARD_LAYER_BASE);
        for (auto &k : lock.path)
            k.width *= .72f;
        emit.emit(std::move(lock), AH_CARD_LAYER_BODY);
    }
}

Vec3f face_center(const CanonicalMesh &mesh, FaceId id) {
    const auto t = mesh.triangles[id];
    return (mesh.vertices[t[0]] + mesh.vertices[t[1]] + mesh.vertices[t[2]]) * (1.f / 3.f);
}

// A hook can descend alongside its stem. Use connected geodesic sections,
// not horizontal averages that would bridge the gap between the two limbs.
void island_lock(const Groom &groom, Emitter &emit, FaceId tip, bool crest) {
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
    Strand lock{pin, component, prefix ? prefix->attachment : component,
                crest ? FeatureKind::ahoge : FeatureKind::decorative_curl, {}};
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
        const auto color = sample_base_color(groom.ctx.mesh, {support, {1.f/3, 1.f/3, 1.f/3}}, groom.ctx.solve.fallback_color);
        const auto mean = p * (1.f / weight);
        const float spread = std::sqrt(std::max(0.f, moment / weight - dot(mean, mean)));
        const float width = crest ? .068f * r : std::clamp(spread, .086f * r, .164f * r);
        lock.path.push_back({apex + mean, {}, color, width * (1.f - .74f * smooth((u - .68f) / .32f))});
    }
    if (lock.path.size() < 6)
        return;
    fair(lock.path, .65f);
    fair(lock.path, .60f);
    const auto bend = crest ? apex : lock.path[lock.path.size() / 2].p;
    const auto plane = unit(cross(bend - lock.path.front().p, lock.path.back().p - bend));
    for (int j = 0; j < 4; ++j) {
        auto strand = lock;
        for (auto &k : strand.path) {
            const auto n = perpendicular(plane, k.p - src.cranial.head_center);
            k.n = unit(plane * std::cos(j * .76f) + n * std::sin(j * .76f));
            k.p = k.p + k.n * ((j - 1.5f) * .14f * k.width);
        }
        if (prefix) {
            strand.path.insert(strand.path.begin(), prefix->path.begin(), prefix->path.end());
            fair(strand.path, .48f);
        }
        emit.emit(std::move(strand), j % 2 ? AH_CARD_LAYER_BODY : AH_CARD_LAYER_BASE);
    }
}

// Two gaps cannot be solved by allocating more children: off-axis crests
// beyond the raised detector and detached terminal curls without a guide.
void isolated_features(const Groom &groom, Emitter &emit) {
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
void raised_locks(const Groom &groom, Emitter &emit) {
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
    const auto limit = emit.used() + groom.ctx.options.triangle_budget / 18;
    for (auto &[region, faces] : regions) {
        if (emit.used() >= limit)
            break;
        const auto apex = *std::max_element(faces.begin(), faces.end(), [&](FaceId a, FaceId b) {
            return analysis.field.distance[a] < analysis.field.distance[b];
        });
        auto rail = trace_card_flow(analysis, field, {apex, {1.f/3, 1.f/3, 1.f/3}}, false, faces);
        if (!rail || rail->route.pin.triangle < 0)
            continue;
        Strand lock{rail->route.pin, rail->lane.component, src.faces[flow.raised_stems[region]].component, FeatureKind::ahoge, {}};
        for (std::size_t i = 0; i < rail->lane.points.size(); ++i) {
            const auto &sample = rail->lane.points[i];
            const auto color = sample_base_color(groom.ctx.mesh, sample.support, groom.ctx.solve.fallback_color);
            const float u = float(i) / float(rail->lane.points.size() - 1);
            lock.path.push_back({sample.position, rail->frames[i].frame.normal, color,
                                 groom.radius * (.050f - .035f * smooth((u - .55f) / .45f))});
        }
        fair(lock.path, .55f);
        emit.emit(lock, AH_CARD_LAYER_BASE);
        for (auto &k : lock.path)
            k.width *= .76f;
        emit.emit(std::move(lock), AH_CARD_LAYER_BODY);
    }
}
} // namespace

void build_realistic_cards_v2(const CardV2Context &ctx, const GroomDraft &draft, const PointStorage &points,
                              CardV2Geometry &out) {
    const Groom groom{ctx, draft, points};
    Emitter emit{ctx, out};
    auto pools = groom.partition();
    part_underlap(emit);
    raised_locks(groom, emit);
    isolated_features(groom, emit);
    braid_tails(groom, emit);
    silhouette_locks(groom, emit, pools);
    fringe_tips(groom, emit, pools[MTG_LAYER_CANOPY]);
    // Deficit scheduling uses actual triangle costs, not rounded card
    // quotas. Rejected rails consume no budget; exhausted pools drop out.
    constexpr std::array<float, 4> shares{.37f, .42f, .16f, .05f};
    std::array<U32, 4> spent{};
    // Leave room for near-field gaps detected from the accepted sections.
    const U32 coverage_reserve = ctx.options.triangle_budget / 13;
    while (emit.left() >= 20 + coverage_reserve) {
        Family *family = nullptr;
        float lowest = INFINITY;
        U32 layer = 0;
        for (U32 i = 0; i < pools.size(); ++i) {
            const float cost = spent[i] / shares[i];
            if (cost < lowest) {
                if (auto *next = next_family(pools[i])) {
                    family = next;
                    lowest = cost;
                    layer = i;
                }
            }
        }
        if (!family)
            break;
        const auto &cluster = select_cluster(*family, groom.radius);
        const auto role = std::min(layer, U32(AH_CARD_LAYER_BREAKUP));
        auto strand = groom.fit(cluster, *family, role);
        const auto before = emit.used();
        emit.emit(std::move(strand), role);
        spent[layer] += emit.used() - before;
        pools[layer].spent[std::size_t(family->region)] += emit.used() - before;
    }
    if (emit.left() >= 20)
        cover_shell(groom, emit, pools);
    finish_realistic_motion(ctx, out);
}
} // namespace mtg
#endif
