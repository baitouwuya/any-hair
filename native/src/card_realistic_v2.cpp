#ifndef __EMSCRIPTEN__
#include "card_v2_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <queue>
#include <tuple>
#include <unordered_set>

namespace mtg {
namespace {
using namespace structural_math;
using U32 = std::uint32_t;
constexpr float tau = 2.f * std::numbers::pi_v<float>;

U32 hash32(U32 x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}
float noise(U32 key) { return float(hash32(key) >> 8) * 0x1p-24f; }
float sat(float x) { return std::clamp(x, 0.f, 1.f); }
float smooth(float x) {
    x = sat(x);
    return x * x * (3.f - 2.f * x);
}
std::uint8_t unorm(float x) { return std::uint8_t(sat(x) * 255.f + .5f); }

enum class Bundle { dense, body, hero, stray };
struct TileSpec {
    int x0, x1, y0, y1; // Exclusive ends; odd final column occupies its full height.
    int gx, gy;
    Bundle bundle;
    U32 roles, density;
    float rank; // Within the density band, dense to sparse.
};
TileSpec tile_spec(const CardV2Options &o, U32 i) {
    const U32 n = o.tile_count;
    if (!n || n > AH_CARDS_V2_MAX_TILES || i >= n)
        throw SolveError(MTG_INTERNAL_ERROR, "Invalid realistic tile domain");
    const U32 rows = n > 16 ? 2u : 1u, cols = (n + rows - 1) / rows;
    const U32 col = i / rows, row = i % rows, height_div = std::min(rows, n - col * rows);
    const int x0 = int(col * o.atlas_width / cols), x1 = int((col + 1) * o.atlas_width / cols);
    const int y0 = int(row * o.atlas_height / height_div), y1 = int((row + 1) * o.atlas_height / height_div);
    // Retain at least 3/4 of a narrow cell for fibers even on a 256px atlas.
    TileSpec t{x0,
               x1,
               y0,
               y1,
               std::min(10, (x1 - x0) / 8),
               std::min(10, (y1 - y0) / 8),
               Bundle::dense,
               AH_CARD_V2_TILE_BASE | AH_CARD_V2_TILE_LINING,
               AH_CARD_V2_DENSITY_DENSE,
               0};
    const U32 dense = std::max(1u, n * 3 / 10), stray = n == 1 ? 0u : std::max(1u, (n + 2) / 4);
    const U32 hero = n < 4 ? 0u : std::max(1u, n / 5), hero_start = n - stray - hero;
    U32 first = 0, end = dense;
    if (i >= n - stray) {
        t.bundle = Bundle::stray;
        t.density = AH_CARD_V2_DENSITY_LIGHT;
        t.roles = AH_CARD_V2_TILE_BREAKUP;
        first = n - stray;
        end = n;
    } else if (i >= hero_start) {
        t.bundle = Bundle::hero;
        t.density = AH_CARD_V2_DENSITY_LIGHT;
        t.roles = AH_CARD_V2_TILE_BREAKUP;
        first = hero_start;
        end = n - stray;
    } else if (i >= dense) {
        t.bundle = Bundle::body;
        t.density = AH_CARD_V2_DENSITY_MEDIUM;
        t.roles = AH_CARD_V2_TILE_BODY;
        first = dense;
        end = hero_start;
    }
    if (n <= 2 && i == 0)
        t.roles |= AH_CARD_V2_TILE_BODY;
    if (n == 1)
        t.roles |= AH_CARD_V2_TILE_BREAKUP;
    if (n == 3 && t.bundle == Bundle::body)
        t.roles |= AH_CARD_V2_TILE_BREAKUP;
    t.rank = end - first > 1 ? float(i - first) / float(end - first - 1) : .5f;
    return t;
}

constexpr float atlas_root_fade = .07f;
constexpr float dense_feather_start = .72f;

struct Fiber {
    float x, phase, amplitude, frequency, group_phase, group_wave, fork;
    float start, end, radius, id, shade, depth;
};

struct Clump {
    float end, skew;
};

float clump_profile(float local, const Clump &clump) {
    return smooth(1.f - 2.f * std::abs(local - clump.skew));
}

std::vector<Fiber> fibers_for(const TileSpec &t, U32 key, std::span<const Clump> clumps, int count) {
    const bool dense = t.bundle == Bundle::dense, body = t.bundle == Bundle::body,
               stray = t.bundle == Bundle::stray;
    const int groups = int(clumps.size());
    std::vector<Fiber> result;
    result.reserve(std::size_t(count));
    for (int i = 0; i < count; ++i) {
        const U32 k = hash32(key + U32(i));
        const float lane = (float(i) + .22f + .56f * noise(k)) / float(count);
        const float slot = lane * float(groups);
        const int group = std::min(groups - 1, int(slot));
        const float bank = (float(group) + .5f) / float(groups);
        const U32 g = hash32(key ^ U32(group + 200));
        const float x = dense ? .043f + .914f * lane : .095f + .81f * std::lerp(bank, lane, stray ? .78f : .53f);
        const float edge = std::abs(2.f * lane - 1.f);
        const float wave = dense ? .010f : body ? .050f : stray ? .089f : .065f;
        const float fork = (bank - .5f) * (dense ? .07f : .14f) +
                           (noise(k + 9) - .5f) * (dense ? .065f : .15f);
        const float amplitude = wave * (.32f + .68f * noise(k + 2));
        const float group_wave = dense ? .012f : .045f + .018f * noise(g + 2);
        const float room = std::min(x, 1.f - x) - (stray ? .05f : .025f);
        const float fit = std::min(1.f, room / (amplitude + group_wave + std::abs(fork)));
        const auto &clump = clumps[std::size_t(group)];
        const float crest = clump_profile(slot - float(group) - .5f, clump);
        const float end = dense ? std::min(.998f, clump.end - .085f * (1.f - crest) + .082f * noise(k + 5))
                          : stray ? .987f - .028f * edge * edge - .09f * noise(k + 5)
                                  : .997f - .07f * edge * edge - .18f * noise(g + 1) - .042f * noise(k + 5);
        const float radius_jitter = noise(k + 6);
        // Flyaway radii are in reference 2K pixels. The other bundles scale
        // with the usable tile width to preserve the density of their clumps.
        const float radius = stray ? std::lerp(1.25f, 2.25f, radius_jitter)
                                   : (dense ? 1.02f / float(count) : body ? .014f : .011f) *
                                     (.72f + .56f * radius_jitter);
        // Interleave the two halves of the ID range. Adjacent fibers get
        // visibly different IDs while each fiber keeps a stable, unique ID.
        const int id = i / 2 + (i % 2) * ((count + 1) / 2);
        result.push_back({x, tau * noise(k + 1), amplitude * fit,
                          .64f + .72f * noise(k + 3), tau * noise(g), group_wave * fit, fork * fit,
                          .002f + (dense ? .009f : .024f) * noise(k + 4), end, radius,
                          (float(id) + .5f) / float(count), std::lerp(-.088f, .052f, noise(k + 7)), noise(k + 8)});
    }
    return result;
}

// Integral from the center of a strip with a solid core and a linear edge.
// Its difference at the texel edges keeps the core stable at subpixel offsets.
float feather_integral(float x, float radius, float feather) {
    const float d = std::abs(x);
    const float edge = std::clamp(d - radius, 0.f, feather);
    return std::copysign(std::min(d, radius) + edge * (1.f - .5f * edge / feather), x);
}

using Rgba = std::array<std::uint8_t, 4>;
struct Pixel {
    float coverage{}, weight{}, lateral{}, slope{};
    const Fiber *fiber{};
};
void write_pixel(CardV2Storage &s, std::size_t off, int plane, Rgba value) {
    if (!s.pixels[plane].empty())
        std::copy(value.begin(), value.end(), s.pixels[plane].data() + off);
}

// Dilate across each strand row, then extend the nearest painted row beyond
// roots and tips. Tile gutters get pigment without changing either alpha plane.
void dilate(CardV2Storage &s, const TileSpec &t, int stride, const std::vector<std::uint8_t> &occupied) {
    const int w = t.x1 - t.x0, h = t.y1 - t.y0;
    const auto offset = [&](int x, int y) { return (std::size_t(t.y0 + y) * stride + t.x0 + x) * 4; };
    const auto copy = [&](int x, int y, int from_x, int from_y) {
        const auto src = offset(from_x, from_y), dst = offset(x, y);
        for (int p = 0; p < 3; ++p)
            if (!s.pixels[p].empty()) {
                auto *data = s.pixels[p].data();
                std::copy_n(data + src, p == 1 ? 4 : 3, data + dst);
            }
    };
    std::vector<int> painted_rows;
    for (int y = 0; y < h; ++y) {
        const auto *mask = occupied.data() + std::size_t(y) * w;
        int right = int(std::find(mask, mask + w, 1) - mask);
        if (right == w)
            continue;
        painted_rows.push_back(y);
        int left = -w;
        for (int x = 0; x < w; ++x) {
            if (x == right) {
                left = x;
                right = int(std::find(mask + x + 1, mask + w, 1) - mask);
            } else {
                const int nearest = right == w || (left >= 0 && x - left <= right - x) ? left : right;
                copy(x, y, nearest, y);
            }
        }
    }
    if (painted_rows.empty())
        return;
    std::size_t nearest = 0;
    for (int y = 0; y < h; ++y) {
        while (nearest + 1 < painted_rows.size() && y - painted_rows[nearest] > painted_rows[nearest + 1] - y)
            ++nearest;
        if (y != painted_rows[nearest])
            for (int x = 0; x < w; ++x)
                copy(x, y, x, painted_rows[nearest]);
    }
}

void paint_tile(const CardV2Options &o, CardV2Storage &s, U32 i) {
    const auto t = tile_spec(o, i);
    const bool dense = t.bundle == Bundle::dense, body = t.bundle == Bundle::body, stray = t.bundle == Bundle::stray;
    const U32 key = hash32(o.seed ^ (i * 0x9e3779b9u));
    const int high = dense ? 104 : body ? 48 : stray ? 5 : 19;
    const int low = dense ? 72 : body ? 28 : stray ? 2 : 10;
    const int count = int(std::lround(std::lerp(float(high), float(low), t.rank)));
    const int groups = std::min(count, (dense ? 3 : 2) + int(hash32(key) % 3u));
    std::array<Clump, 5> clumps{};
    for (int c = 0; c < groups; ++c) {
        const U32 k = hash32(key ^ U32(c + 200));
        const float stagger = (float(c) + noise(k + 1)) / float(groups);
        clumps[std::size_t(c)] = {std::lerp(.89f, .958f, (i & 1u) ? 1.f - stagger : stagger),
                                  std::lerp(-.10f, .10f, noise(k + 3))};
    }
    const auto fibers = fibers_for(t, key, std::span(clumps).first(std::size_t(groups)), count);
    const int w = t.x1 - t.x0, h = t.y1 - t.y0, uw = w - 2 * t.gx - 1, vh = h - 2 * t.gy - 1;
    const bool opaque = o.material == AH_CARD_MATERIAL_OPAQUE_GRADIENT;
    const float reference_texel = float(o.atlas_width) / 2048.f;
    const float slope_scale = (float(uw) / float(o.atlas_width)) / (float(vh) / float(o.atlas_height));
    std::vector<std::uint8_t> occupied(std::size_t(w) * h);
    std::vector<Pixel> row(w);
    for (int y = 0; y < h; ++y) {
        const float v = sat(float(y - t.gy) / float(vh)); // Low V is the root in append_card_v2_grid.
        std::fill(row.begin(), row.end(), Pixel{});
        const float root = smooth(v / atlas_root_fade);
        const float core_center = .5f + .011f * std::sin(tau * v + float(i));
        const float body_tone = .80f + .18f * smooth(v / .35f) - .12f * smooth((v - .62f) / .38f);
        const float fork_start = dense ? .66f : .58f;
        const float fork_t = sat((v - fork_start) / (1.f - fork_start));
        for (const auto &f : fibers) {
            const float fade = smooth((v - f.start) / .026f) * smooth((f.end - v) / (dense ? .039f : .043f));
            if (!fade)
                continue;
            const float a = tau * f.frequency * v + f.phase, b = tau * (.92f * v - .08f) + f.group_phase;
            const float center = float(t.gx) + float(uw) * (f.x + f.group_wave * std::sin(b) +
                                                            f.amplitude * std::sin(a) + f.fork * fork_t * fork_t);
            const float du = tau * (f.frequency * f.amplitude * std::cos(a) + .92f * f.group_wave * std::cos(b)) +
                             2.f * f.fork * fork_t / (1.f - fork_start);
            const float feather = stray ? reference_texel : 0.f;
            const float tip = dense ? smooth((v - dense_feather_start) / (f.end - dense_feather_start))
                              : stray ? smooth((v - (f.end - .15f)) / .15f) : v;
            const float radius = stray ? std::max(.44f, f.radius * reference_texel) * std::lerp(1.f, .30f, tip)
                                       : f.radius * float(uw) * std::lerp(1.f, dense ? .21f : .47f, tip) *
                                         std::lerp(.35f, 1.f, fade);
            const int lo = std::max(t.gx, int(std::ceil(center - radius - feather - .5f)));
            const int hi = std::min(w - 1 - t.gx, int(std::floor(center + radius + feather + .5f)));
            for (int x = lo; x <= hi; ++x) {
                const float d = float(x) - center;
                const float area = stray ? feather_integral(d + .5f, radius, feather) -
                                           feather_integral(d - .5f, radius, feather)
                                         : std::min(d + .5f, radius) - std::max(d - .5f, -radius);
                const float alpha = (stray ? .97f : 1.f) * fade * sat(area);
                auto &p = row[x];
                p.coverage += (1.f - p.coverage) * alpha;
                const float weight = alpha * (.48f + .52f * f.depth);
                if (weight > p.weight) {
                    p.weight = weight;
                    p.fiber = &f;
                    p.lateral = std::clamp(d / (radius + .65f * feather), -1.f, 1.f);
                    p.slope = du * slope_scale;
                }
            }
        }
        for (int x = 0; x < w; ++x) {
            const auto &p = row[x];
            float coverage = p.coverage;
            float groove = 0.f;
            if (dense && x >= t.gx && x < w - t.gx) {
                const float u = float(x - t.gx) / float(uw);
                const float edge = std::abs(u - core_center);
                const float slot = sat(.5f + (u - core_center) / .914f) * float(groups);
                const int group = std::min(groups - 1, int(slot));
                const auto &clump = clumps[std::size_t(group)];
                const float local = slot - float(group) - .5f;
                const float hem = clump.end - .115f * (1.f - clump_profile(local, clump));
                const float tip_fade = smooth((hem - v) / (hem - dense_feather_start));
                // Overlap the thin fibers on a sealed core through mid-length.
                // Each clump opens a gap at its shoulders before its crest ends.
                const float core = (.982f + .018f * p.coverage) * smooth((.485f - edge) / .060f) * tip_fade;
                coverage = std::max(coverage, core);
                groove = .044f * smooth((std::abs(local) - .34f) / .16f);
            }
            const auto alpha = unorm(root * coverage);
            const float round = 1.f - p.lateral * p.lateral;
            const float light = p.fiber ? p.fiber->shade - .066f * (1.f - round) : 0.f;
            const auto tone = unorm(std::clamp(body_tone + light - groove, .68f, 1.f));
            const auto off = std::size_t((y + t.y0) * int(o.atlas_width) + t.x0 + x) * 4;
            write_pixel(s, off, 0, {tone, tone, tone, opaque ? std::uint8_t(255) : alpha});
            const float bevel = p.fiber ? p.lateral * (.79f + .14f * p.fiber->depth) : 0.f;
            const auto across = unit(Vec3f{1.f, -p.slope, 0.f});
            const auto n = across * bevel + Vec3f{0.f, 0.f, std::sqrt(1.f - bevel * bevel)};
            write_pixel(s, off, 1,
                        {unorm(.5f + .5f * n.x), unorm(.5f + .5f * n.y), unorm(.5f + .5f * n.z),
                         unorm(std::atan2(1.f, p.slope) / tau)});
            write_pixel(s, off, 2,
                        {unorm(p.fiber ? p.fiber->id : 0.f), unorm(v),
                         unorm(p.fiber ? .035f + .79f * p.fiber->depth + .17f * std::sqrt(round) : .5f), alpha});
            // Only rasterized fibers provide pigment for dilation, including
            // where the synthetic dense core supplies the opacity.
            occupied[y * w + x] = unorm(p.coverage) != 0;
        }
    }
    dilate(s, t, int(o.atlas_width), occupied);
}
} // namespace

std::vector<AhCardsV2TileRect> make_realistic_tiles_v2(const CardV2Options &o) {
    std::vector<AhCardsV2TileRect> result;
    for (U32 i = 0; i < o.tile_count; ++i) {
        const auto t = tile_spec(o, i);
        result.push_back({(float(t.x0 + t.gx) + .5f) / float(o.atlas_width),
                          (float(t.y0 + t.gy) + .5f) / float(o.atlas_height),
                          (float(t.x1 - t.gx) - .5f) / float(o.atlas_width),
                          (float(t.y1 - t.gy) - .5f) / float(o.atlas_height), t.density, t.roles});
    }
    return result;
}

void bake_realistic_atlas_v2(const CardV2Options &o, CardV2Storage &s) {
    constexpr U32 semantic[]{AH_CARD_V2_ALBEDO_ALPHA_SRGB, AH_CARD_V2_NORMAL_FLOW_LINEAR,
                             AH_CARD_V2_ATTR_ID_DEPTH_LINEAR};
    const std::size_t bytes = std::size_t(o.atlas_width) * o.atlas_height * 4;
    for (U32 p = 0; p < 3; ++p)
        if (o.atlas_plane_mask & (1u << p)) {
            s.pixels[p].resize(bytes);
            s.planes.push_back({semantic[p], AH_CARD_FORMAT_RGBA8, o.atlas_width, o.atlas_height, o.atlas_width * 4,
                                MTG_ROW_V0_FIRST, bytes, s.pixels[p].data()});
        }
    if (o.atlas_plane_mask)
        for (U32 i = 0; i < o.tile_count; ++i)
            paint_tile(o, s, i);
}

namespace {
enum class Tier { foundation, body, hero, stray };

// Spread the first picks across components, parting banks and observed updo regions.
// Within each group visit representatives first, then independent sibling routes.
struct Candidate {
    std::size_t lane;
    float priority;
    U32 tie;
};
std::vector<Candidate> accent_order(const CardV2Context &ctx, Tier tier) {
    using Group = std::tuple<ComponentId, int, int, int, int>;
    std::map<Group, std::vector<Candidate>> groups;
    for (auto lane : ctx.locks.eligible) {
        const auto g = structural_guide(ctx.analysis, ctx.locks, lane);
        const auto &p = g.points[g.points.size() / 2];
        const float mm = ctx.analysis.source.frame.canonical_mm(1);
        const auto &part = ctx.analysis.source.parting;
        const float bank = part.distance(g.points.front().position);
        const auto &braids = ctx.analysis.flow.braids;
        const bool lobe = std::ranges::any_of(g.points, [&](const PathSample &s) {
            if (braids.section_by_face.empty() || s.support.face < 0)
                return false;
            const auto id = braids.section_by_face.at(s.support.face);
            return id >= 0 && braids.sections.at(id).lobe_evidence != 0;
        });
        const bool accent = g.feature != FeatureKind::sheet && g.feature != FeatureKind::posterior;
        const auto radial = unit(p.position - ctx.analysis.source.cranial.head_center);
        const bool contour = std::abs(radial.y) > .72f || (part.split() && std::abs(bank) < 8.f * mm);
        const bool outer = tier == Tier::hero || tier == Tier::stray;
        const float weight = outer && (accent || contour || lobe || g.updo_region >= 0) ? 3.f : 1.f;
        const auto key = hash32(U32(lane) ^ ctx.options.seed ^ (U32(tier) * 0x9e3779b9u));
        const bool rep = ctx.locks.representative.at(std::size_t(g.structural_lock_id)) == lane;
        const int sector = int(std::floor(4.f * (std::atan2(radial.y, radial.x) / tau + .5f))) % 4;
        groups[{g.component, g.updo_region, int(g.feature), part.split() && bank < 0 ? -1 : 1, sector}].push_back(
            {lane, ((rep ? 0.f : 1.f) + noise(key)) / weight, key});
    }
    std::vector<Candidate> order;
    for (auto &[group, list] : groups) {
        std::ranges::sort(list, {}, &Candidate::priority);
        for (std::size_t j = 0; j < list.size(); ++j) {
            auto c = list[j];
            // One representative per group precedes proportional interleaving.
            c.priority = j == 0 ? -1.f + .25f * c.priority : (float(j) + .25f * c.priority) / float(list.size());
            order.push_back(c);
        }
    }
    std::ranges::sort(order, [](const Candidate &a, const Candidate &b) {
        return std::tie(a.priority, a.tie, a.lane) < std::tie(b.priority, b.tie, b.lane);
    });
    return order;
}

struct LayerShape {
    float min_width, max_width, lift_min, lift_max;
};
constexpr std::array<LayerShape, 4> layer_shapes{{
    {20.f, 40.f, -.44f, .15f}, {12.f, 26.f, 1.f, 1.78f},
    {10.f, 18.f, 1.35f, 2.35f}, {12.f, 22.f, 2.55f, 3.95f}}};
constexpr float site_pitch_mm = 3.5f;

struct SiteHash {
    std::size_t operator()(const std::array<int, 5> &cell) const noexcept {
        U32 h = 0;
        for (const auto value : cell)
            h = hash32(h ^ U32(value));
        return h;
    }
};

SurfaceCloud coverage_sites(const SourceAnalysis &src, float mm) {
    // One actual exterior witness per spatial cell, component and facing. This
    // avoids making scan triangulation density the objective of the set cover.
    const float pitch = site_pitch_mm * mm;
    std::unordered_set<std::array<int, 5>, SiteHash> cells;
    std::vector<SurfaceSample> samples;
    for (const auto &sample : src.exterior_cloud.samples) {
        const auto &face = src.faces[sample.ref.face];
        const auto p = sample.position;
        const auto n = sample.normal;
        const auto a = Vec3f{std::abs(n.x), std::abs(n.y), std::abs(n.z)};
        const int axis = a.x >= a.y && a.x >= a.z ? (n.x < 0.f ? 0 : 1)
                         : a.y >= a.z           ? (n.y < 0.f ? 2 : 3)
                                                : (n.z < 0.f ? 4 : 5);
        const std::array<int, 5> cell{int(std::floor(p.x / pitch)), int(std::floor(p.y / pitch)),
                                      int(std::floor(p.z / pitch)), face.component, axis};
        if (face.classification == FaceClass::exterior && cells.insert(cell).second)
            samples.push_back(sample);
    }
    return build_surface_cloud(std::move(samples));
}

template <typename Visitor>
void visit_sites(const SurfaceCloud &cloud, Vec3f p, float radius2, std::int32_t index, const Visitor &visit) {
    if (index < 0)
        return;
    const auto &node = cloud.nodes[index];
    const auto &site = cloud.samples[node.sample];
    const auto d = site.position - p;
    const float split = node.axis == 0 ? d.x : node.axis == 1 ? d.y : d.z;
    const float distance2 = dot(d, d);
    if (distance2 <= radius2)
        visit(node.sample, site, d, distance2);
    visit_sites(cloud, p, radius2, split > 0.f ? node.left : node.right, visit);
    if (split * split <= radius2)
        visit_sites(cloud, p, radius2, split > 0.f ? node.right : node.left, visit);
}

template <typename Visitor>
void visit_sites(const SurfaceCloud &cloud, Vec3f p, float radius, const Visitor &visit) {
    if (!cloud.nodes.empty())
        visit_sites(cloud, p, radius * radius, 0, visit);
}

struct FootprintRow {
    Vec3f center, lateral, outward;
    float half_width;
};

struct Coverage {
    const SourceAnalysis &source;
    float mm;
    SurfaceCloud cloud;
    // Separate remaining weights for lining and body so body still seeks
    // shingle overlap on the lining while prioritizing any holes it left.
    std::vector<float> base, body;
    std::vector<U32> visited;
    U32 stamp{};

    Coverage(const SourceAnalysis &src, float scale)
        : source(src), mm(scale), cloud(coverage_sites(src, scale)), base(cloud.samples.size(), 1.f),
          body(base), visited(base.size()) {}

    template <typename Visitor>
    void sweep(std::span<const FootprintRow> rows, ComponentId component, const Visitor &visit) {
        ++stamp;
        for (std::size_t i = 1; i < rows.size(); ++i) {
            const auto &a = rows[i - 1], &b = rows[i];
            const auto segment = b.center - a.center;
            const float length2 = dot(segment, segment);
            if (length2 <= 0.f)
                continue;
            const float width = std::max(a.half_width, b.half_width);
            const auto tangent = segment * (1.f / std::sqrt(length2));
            const float depth = 3.8f * mm + .18f * width;
            const float radius = std::sqrt(.25f * length2 + width * width + depth * depth);
            visit_sites(cloud, (a.center + b.center) * .5f, radius,
                        [&](U32 index, const SurfaceSample &site, Vec3f, float) {
                if (visited[index] == stamp || source.faces[site.ref.face].component != component)
                    return;
                const auto q = site.position - a.center;
                const float t = dot(q, segment) / length2;
                if (t < 0.f || t > 1.f)
                    return;
                const auto n = unit(a.outward * (1.f - t) + b.outward * t);
                if (dot(n, site.normal) < .50f)
                    return;
                const auto cross_rail = a.lateral * (1.f - t) + b.lateral * t;
                const auto lateral = unit(cross_rail - tangent * dot(cross_rail, tangent));
                const auto d = q - segment * t;
                const float across = std::abs(dot(d, lateral));
                if (dot(lateral, lateral) < .95f || across > std::lerp(a.half_width, b.half_width, t) ||
                    std::abs(dot(d, cross(lateral, tangent))) > 3.8f * mm + .18f * across)
                    return;
                visited[index] = stamp;
                visit(index);
            });
        }
    }

    float gain(std::span<const U32> footprint, Tier tier) const {
        float sum = 0.f;
        for (const auto i : footprint)
            sum += tier == Tier::foundation ? base[i] : body[i] * (.58f + .42f * base[i]);
        return sum;
    }

    // Estimate the local cross-rail Voronoi pitch from the closest compatible
    // sites on opposite banks of the station. Use their separation to overlap
    // the edge cells even on sparsely sampled exterior patches.
    float pitch(Vec3f p, Vec3f n, Vec3f lateral, ComponentId component) const {
        const float reach = 8.f * mm;
        std::array<float, 2> best{reach * reach, reach * reach};
        std::array<float, 2> offsets{0.f, 0.f};
        visit_sites(cloud, p, reach, [&](U32, const SurfaceSample &site, Vec3f d, float d2) {
            if (source.faces[site.ref.face].component != component || dot(site.normal, n) < .56f ||
                std::abs(dot(d, n)) > 2.8f * mm)
                return;
            const float x = dot(d, lateral);
            const std::size_t side = x < 0.f ? 0 : 1;
            if (std::abs(x) >= .75f * mm && d2 < best[side]) {
                best[side] = d2;
                offsets[side] = std::abs(x);
            }
        });
        return offsets[0] > 0.f && offsets[1] > 0.f
                   ? std::clamp(offsets[0] + offsets[1], 2.f * mm, reach)
                   : site_pitch_mm * mm;
    }
};

struct CoverageCandidate {
    std::size_t lane;
    float preference;
    U32 key;
    std::array<std::vector<U32>, 2> footprint;
};

constexpr float strip_taper_start = .61f;

float strip_taper(float v) { return smooth((v - strip_taper_start) / (1.f - strip_taper_start)); }

float optical_half_width(Tier tier, float v, float width) {
    // The blended roots and feathered tips contribute less to optical coverage.
    const bool base = tier == Tier::foundation;
    const float fraction = base ? .425f : .35f;
    const float root = smooth(v / atlas_root_fade);
    const float feather_start = base ? dense_feather_start : .79f;
    const float tip = 1.f - smooth((v - feather_start) / (1.f - feather_start));
    return width * fraction * root * tip;
}

std::vector<CoverageCandidate> coverage_candidates(const CardV2Context &ctx, Coverage &coverage) {
    std::vector<CoverageCandidate> result;
    result.reserve(ctx.locks.eligible.size());
    std::vector<float> arc;
    std::vector<FootprintRow> rows;
    std::vector<float> widths;
    const float mm = coverage.mm;
    for (const auto lane : ctx.locks.eligible) {
        const auto g = structural_guide(ctx.analysis, ctx.locks, lane);
        arc.resize(g.points.size());
        arc[0] = 0.f;
        for (std::size_t i = 1; i < arc.size(); ++i)
            arc[i] = arc[i - 1] + length(g.points[i].position - g.points[i - 1].position);
        if (!(arc.back() > 0.f))
            continue;
        const U32 key = hash32(U32(lane) ^ ctx.options.seed);
        auto &entry = result.emplace_back(CoverageCandidate{lane, 1.f + .22f * smooth(arc.back() / (155.f * mm)),
                                                            key, {}});
        const auto count = std::min(g.points.size(), std::size_t(std::clamp(1.f + arc.back() / (8.f * mm), 4.f, 52.f)));
        rows.resize(count);
        widths.resize(count);
        std::size_t j = 1;
        for (std::size_t i = 0; i < count; ++i) {
            const float target = arc.back() * float(i) / float(count - 1);
            while (j + 1 < arc.size() && arc[j] < target)
                ++j;
            const float blend = arc[j] > arc[j - 1] ? sat((target - arc[j - 1]) / (arc[j] - arc[j - 1])) : 1.f;
            const auto a = structural_station(ctx.analysis, g, j - 1);
            const auto b = structural_station(ctx.analysis, g, j);
            auto &row = rows[i];
            row.center = a.pos * (1.f - blend) + b.pos * blend;
            row.lateral = unit(a.lateral_axis * (1.f - blend) + b.lateral_axis * blend);
            row.outward = unit(a.sheet_normal * (1.f - blend) + b.sheet_normal * blend);
            widths[i] = coverage.pitch(row.center, row.outward, row.lateral, g.component);
        }
        for (std::size_t pass = 0; pass < entry.footprint.size(); ++pass) {
            const auto &shape = layer_shapes[pass];
            for (std::size_t i = 0; i < count; ++i) {
                const float v = float(i) / float(count - 1);
                const float hem = std::lerp(1.f, pass == 0 ? .65f : .52f, strip_taper(v));
                const float width = std::clamp(shape.min_width * mm + 2.f * widths[i],
                                               shape.min_width * mm, shape.max_width * mm);
                rows[i].half_width = optical_half_width(Tier(pass), v, width * hem);
            }
            coverage.sweep(rows, g.component, [&](U32 index) { entry.footprint[pass].push_back(index); });
        }
    }
    return result;
}

struct CoverageRank {
    float score;
    U32 tie;
    std::size_t candidate;

    bool operator<(const CoverageRank &r) const {
        return std::tie(score, tie, candidate) < std::tie(r.score, r.tie, r.candidate);
    }
};
using CoverageQueue = std::priority_queue<CoverageRank>;

float coverage_score(const Coverage &coverage, const CoverageCandidate &candidate, Tier tier) {
    // Length breaks close coverage races and keeps full rails competitive.
    return (coverage.gain(candidate.footprint[std::size_t(tier)], tier) + .015f) * candidate.preference;
}

const CoverageCandidate *take_coverage_candidate(const Coverage &coverage, Tier tier,
                                                  const std::vector<CoverageCandidate> &candidates,
                                                  CoverageQueue &queue) {
    while (!queue.empty()) {
        auto rank = queue.top();
        queue.pop();
        const auto &candidate = candidates[rank.candidate];
        rank.score = coverage_score(coverage, candidate, tier);
        // All site weights only decrease. A stale score is an upper bound,
        // so only recompute candidates that can still win the next pick.
        if (queue.empty() || !(rank < queue.top()))
            return &candidate;
        queue.push(rank);
    }
    return nullptr;
}

float luminance(LinearRgb c) { return .2126f * c[0] + .7152f * c[1] + .0722f * c[2]; }

LinearRgb exterior_pigment(const CardV2Context &ctx, const Coverage &coverage, const PathSample &source,
                           ComponentId component) {
    struct Swatch {
        float distance2;
        SurfaceRef ref;
    };
    std::array<Swatch, 9> nearest{};
    std::size_t count = 0;
    const float radius = 6.f * coverage.mm;
    const auto &src = coverage.source;
    const SurfaceFilter filter{source.outward, .57f, component};
    const auto hit = nearest_exterior_seeded(src, source.position, 2.5f * coverage.mm, filter, source.support.face);
    if (hit)
        nearest[count++] = {0.f, hit->ref};
    visit_sites(coverage.cloud, source.position, radius, [&](U32, const SurfaceSample &site, Vec3f d, float d2) {
        if (src.faces[site.ref.face].component != component || dot(site.normal, source.outward) < .57f ||
            std::abs(dot(d, source.outward)) > 2.3f * coverage.mm || (hit && site.ref.face == hit->ref.face))
            return;
        std::size_t i = count;
        while (i > 0 && d2 < nearest[i - 1].distance2)
            --i;
        if (i == nearest.size())
            return;
        count = std::min(count + 1, nearest.size());
        std::move_backward(nearest.begin() + i, nearest.begin() + count - 1, nearest.begin() + count);
        nearest[i] = {d2, site.ref};
    });
    if (!count)
        return ctx.solve.fallback_color;
    std::array<LinearRgb, 9> colors{};
    for (std::size_t i = 0; i < count; ++i)
        colors[i] = sample_base_color(ctx.mesh, nearest[i].ref, ctx.solve.fallback_color);
    std::ranges::sort(std::span(colors).first(count), {}, luminance);
    // Estimate in luminance order, then blend actual RGB swatches to keep hue.
    // This rejects low outliers without applying a global lift to dark hair.
    const auto &a = colors[(count - 1) * 2 / 3], &b = colors[(count - 1) * 5 / 6];
    return {std::lerp(a[0], b[0], .55f), std::lerp(a[1], b[1], .55f), std::lerp(a[2], b[2], .55f)};
}

struct Rail {
    std::vector<CardV2Sample> samples;
    std::vector<PathSample> witnesses;
    std::vector<float> arc, pitch;
    StructuralHem local_hem;
    U32 flags{};
    float turn{};
};
Rail prepare_rail(const CardV2Context &ctx, const StructuralGuideView &g, const Coverage &coverage) {
    Rail rail;
    const float mm = coverage.mm;
    rail.samples = sample_card_v2_rail(ctx, g, 32, 24.f * mm, rail.flags);
    if (!g.hem)
        rail.local_hem = probe_structural_hem(ctx.analysis, g);
    auto &samples = rail.samples;
    rail.arc.resize(samples.size());
    rail.pitch.reserve(samples.size());
    rail.witnesses.reserve(samples.size());
    std::vector<LinearRgb> pigment;
    pigment.reserve(samples.size());
    Vec3f previous{};
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto &s = samples[i];
        const auto &source = g.points[i * (g.points.size() - 1) / (samples.size() - 1)];
        rail.witnesses.push_back(source);
        rail.pitch.push_back(coverage.pitch(s.section.pos, source.outward, s.section.lateral, g.component));
        pigment.push_back(exterior_pigment(ctx, coverage, source, g.component));
        if (i) {
            const auto delta = s.section.pos - samples[i - 1].section.pos;
            const float distance = length(delta);
            rail.arc[i] = rail.arc[i - 1] + distance;
            if (distance > 0.f) {
                const auto dir = delta * (1.f / distance);
                if (length(previous) > .5f)
                    rail.turn += std::acos(std::clamp(dot(dir, previous), -1.f, 1.f));
                previous = dir;
            }
        }
    }
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto first = i > 2 ? i - 2 : 0;
        const auto last = std::min(i + 3, samples.size());
        std::array<LinearRgb, 5> window{};
        std::copy(pigment.begin() + first, pigment.begin() + last, window.begin());
        auto local = std::span(window).first(last - first);
        std::ranges::sort(local, {}, luminance);
        const auto &bright = local[local.size() * 3 / 4];
        const float blend = luminance(pigment[i]) < .68f * luminance(bright) ? 1.f : .48f;
        for (std::size_t c = 0; c < bright.size(); ++c)
            samples[i].color[c] = std::lerp(pigment[i][c], bright[c], blend);
    }
    return rail;
}

struct Section {
    Vec3f pos, normal, lateral, outward;
    FaceId seed;
    LinearRgb color;
    float left, right, front, pitch;
    U32 rail_segment;
    float rail_fraction;
};
Section at_arc(const Rail &rail, float v) {
    const auto &arc = rail.arc;
    const float dist = v * arc.back();
    const auto it = std::upper_bound(arc.begin() + 1, arc.end() - 1, dist);
    const auto j = std::size_t(it - arc.begin());
    const float f = arc[j] > arc[j - 1] ? sat((dist - arc[j - 1]) / (arc[j] - arc[j - 1])) : 1.f;
    const auto &a = rail.samples[j - 1], &b = rail.samples[j];
    const auto &s = a.section, &t = b.section;
    const auto &wa = rail.witnesses[j - 1], &wb = rail.witnesses[j];
    const auto n = unit(s.normal * (1.f - f) + t.normal * f);
    const auto l = s.lateral * (1.f - f) + t.lateral * f;
    Section result{s.pos * (1.f - f) + t.pos * f,
                   n,
                   unit(l - n * dot(l, n)),
                   unit(wa.outward * (1.f - f) + wb.outward * f),
                   (f < .5f ? wa : wb).support.face,
                   {},
                   std::lerp(s.left, t.left, f),
                   std::lerp(s.right, t.right, f),
                   std::lerp(s.depth ? s.depth->y : 0.f, t.depth ? t.depth->y : 0.f, f),
                   std::lerp(rail.pitch[j - 1], rail.pitch[j], f), U32(j - 1), f};
    for (int c = 0; c < 3; ++c)
        result.color[c] = std::lerp(a.color[c], b.color[c], f);
    return result;
}

// A ball around a triangle certifies the entire face against the explicit head, even on an
// open head mesh. Bisect ambiguous faces; unresolved clearance rejects the candidate.
bool clear_face(const SourceAnalysis &src, Vec3f a, Vec3f b, Vec3f c, float margin, int depth) {
    const auto p = (a + b + c) * (1.f / 3.f);
    const float extent = std::max({length(a - p), length(b - p), length(c - p)});
    const auto test = test_explicit_head_band(src, p, margin + extent, margin);
    if (test == HeadBandStatus::clear)
        return true;
    if (!depth || test == HeadBandStatus::inside_or_touching)
        return false;
    const float ab = length(a - b), bc = length(b - c), ca = length(c - a);
    if (bc > ab && bc >= ca) {
        auto old = a;
        a = b;
        b = c;
        c = old;
    } else if (ca > ab) {
        auto old = b;
        b = a;
        a = c;
        c = old;
    }
    const auto mid = (a + b) * .5f;
    return clear_face(src, a, mid, c, margin, depth - 1) && clear_face(src, mid, b, c, margin, depth - 1);
}

U32 choose_tile(const CardV2Context &ctx, U32 role, Tier tier, U32 key) {
    const Bundle want = tier == Tier::foundation ? Bundle::dense
                        : tier == Tier::body     ? Bundle::body
                        : tier == Tier::stray    ? Bundle::stray
                                                 : Bundle::hero;
    std::array<U32, AH_CARDS_V2_MAX_TILES> choices{};
    U32 count = 0;
    int best = 100;
    for (U32 i = 0; i < ctx.tiles.size(); ++i)
        if (ctx.tiles[i].role_flags & (1u << role)) {
            const int diff = std::abs(int(tile_spec(ctx.options, i).bundle) - int(want));
            if (diff < best) {
                count = 0;
                best = diff;
            }
            if (diff == best)
                choices[count++] = i;
        }
    if (!count)
        throw SolveError(MTG_INTERNAL_ERROR, "No realistic tile for strip role");
    return choices[key % count];
}

// Preserve separation between measured runs. Pick the nearest knot on the lane's own
// hem, and limit axial displacement to a fraction of the last edge to prevent folding.
float hem_offset(const StructuralHem &hem, float lateral, float limit) {
    float best = std::numeric_limits<float>::max(), along = 0;
    for (const auto &run : hem.runs)
        for (const auto &k : std::span(hem.knots).subspan(run.first, run.count)) {
            const float d = std::abs(k.lateral - lateral);
            if (d < best) {
                best = d;
                along = k.along;
            }
        }
    return std::clamp(along, -limit, limit);
}

float designed_width(const Section &s, const LayerShape &shape, float mm) {
    const float supported_extra = std::max(0.f, s.right - s.left - shape.min_width * mm);
    return std::min(shape.max_width * mm, shape.min_width * mm + 2.f * s.pitch + .22f * supported_extra);
}

float edge_sag(const SourceAnalysis &src, ComponentId component, const Section &s, Vec3f center, float dx,
               float mm) {
    const auto tangent_point = center + s.lateral * dx;
    const auto hit = nearest_exterior_seeded(src, tangent_point, std::min(7.f * mm, .5f * std::abs(dx)),
                                             SurfaceFilter{s.outward, .52f, component}, s.seed);
    if (hit) {
        const auto delta = hit->position - tangent_point;
        const float depth = dot(delta, s.normal);
        if (length(delta - s.normal * depth) <= 2.8f * mm && !crosses_cavity(src, center, hit->position))
            return std::clamp(depth, -std::min(4.5f * mm, .26f * std::abs(dx)), .8f * mm);
    }
    return -std::min(.070f * std::abs(dx), .85f * mm);
}

void write_xyz(float (&dst)[3], Vec3f p) {
    dst[0] = p.x;
    dst[1] = p.y;
    dst[2] = p.z;
}

// Preserve the exact Stage-2 lane that generated the strip. A lock can own
// several lanes, so the representative ID alone is not a binding address.
struct MotionBuild {
    const CardV2Context &ctx;
    CardV2Geometry &out;
    std::map<std::size_t, U32> lanes;

    U32 guide_id(std::size_t lane, const StructuralGuideView &g, const AhCardsV2CardRange &range) {
        const auto [entry, fresh] = lanes.try_emplace(lane, U32(lanes.size()));
        if (!fresh)
            return entry->second;
        const auto &source = ctx.analysis.source;
        const auto &frame = source.frame;
        AhCardsMotionGuide record{};
        record.first_point = U32(out.motion_points.size());
        record.structural_lock_id = range.structural_lock_id;
        record.component_id = g.component;
        record.attachment_component_id = g.attachment_component;
        record.scalp_triangle = g.scalp_route.pin.triangle;
        record.feature_role = range.feature_role;
        write_xyz(record.scalp_barycentric, g.scalp_route.pin.barycentric);
        const float epsilon = frame.canonical_mm(.001);
        std::vector<Vec3f> prefix;
        for (const auto point : g.scalp_route.core)
            if ((prefix.empty() || length(point - prefix.back()) > epsilon) &&
                length(point - g.points.front().position) > epsilon)
                prefix.push_back(point);
        record.emergence_index = U32(prefix.size());
        record.throat_index = invalid_id;
        float arc = 0.f;
        Vec3f previous{};
        const auto append = [&](Vec3f point, Vec3f t, Vec3f n, int section) {
            if (out.motion_points.size() != record.first_point)
                arc += length(point - previous);
            previous = point;
            AhCardsMotionPoint station{};
            write_xyz(station.position, frame.world_position(point));
            write_xyz(station.tangent, frame.world_direction(t));
            write_xyz(station.normal, frame.world_direction(n));
            write_xyz(station.binormal, frame.world_direction(unit(cross(t, n))));
            station.scalp_arc_u = arc;
            station.braid_section = section;
            out.motion_points.push_back(station);
        };
        for (U32 i = 0; i < prefix.size(); ++i) {
            const auto next = i + 1 < prefix.size() ? prefix[i + 1] : g.points.front().position;
            const auto t = unit(next - prefix[i]);
            auto n = g.frames.front().frame.normal;
            n = n - t * dot(t, n);
            if (length(n) < .01f)
                n = cross(g.frames.front().frame.binormal, t);
            append(prefix[i], t, unit(n), invalid_id);
        }
        for (U32 i = 0; i < g.points.size(); ++i) {
            const auto station = structural_station(ctx.analysis, g, i);
            append(station.pos, station.tangent, station.outward_normal, station.braid_section);
        }
        for (auto &point : std::span(out.motion_points).subspan(record.first_point))
            point.scalp_arc_u /= arc;
        record.point_count = U32(out.motion_points.size()) - record.first_point;
        out.motion_guides.push_back(record);
        return entry->second;
    }

    void append_rows(std::size_t lane, const StructuralGuideView &g, std::span<const Section> sections,
                     std::span<const CardV2Row> rows, U32 columns, std::size_t rail_size, bool blade = false) {
        const auto &range = out.cards.back();
        const auto id = guide_id(lane, g, range);
        const auto &guide = out.motion_guides[id];
        const auto points = std::span(out.motion_points).subspan(guide.first_point, guide.point_count);
        const auto &frame = ctx.analysis.source.frame;
        for (U32 i = 0; i < rows.size(); ++i) {
            const auto &section = sections[i];
            const U32 a = U32(section.rail_segment * (g.points.size() - 1) / (rail_size - 1));
            const U32 b = U32((section.rail_segment + 1) * (g.points.size() - 1) / (rail_size - 1));
            const float u = std::lerp(points[guide.emergence_index + a].scalp_arc_u,
                                      points[guide.emergence_index + b].scalp_arc_u, section.rail_fraction);
            const auto upper = std::upper_bound(points.begin() + 1, points.end() - 1, u,
                [](float value, const AhCardsMotionPoint &point) { return value < point.scalp_arc_u; });
            const U32 segment = U32(upper - points.begin() - 1);
            const float fraction = sat((u - points[segment].scalp_arc_u) /
                                       (points[segment + 1].scalp_arc_u - points[segment].scalp_arc_u));
            const auto &pos = rows[i].position;
            const bool apex = blade && i + 1 == rows.size();
            const float width = apex ? 0.f : length(pos[blade ? 2 : columns - 1] - pos[0]);
            const float thickness = apex ? 0.f : blade ? length(pos[1] - pos[3]) : columns == 3 ? length(pos[1] - (pos[0] + pos[2]) * .5f) : 0.f;
            out.motion_rows.push_back({range.first_vertex + i * columns, apex ? 1u : columns, U32(out.cards.size() - 1), id,
                guide.motion_group_id, range.layer_role, segment, fraction, u,
                frame.world_length(width), frame.world_length(thickness)});
        }
    }

    void finish() {
        const auto &source = ctx.analysis.source;
        const auto &frame = source.frame;
        const auto &cranial = source.cranial;
        auto &rig = out.motion;
        // Classify the assembled motion domain using source-facing coordinates.
        // Braid evidence is local to individual lobes, so qualifying outgoing
        // tracks on the same side share one cage even across scan islands.
        std::array<bool, 2> braid_side{}, tail_side{};
        const auto position = [&](const AhCardsMotionPoint &point) {
            return (frame.canonical_position({point.position[0], point.position[1], point.position[2]}) -
                    cranial.head_center) * (1.f / cranial.skull_radius);
        };
        for (const auto &guide : out.motion_guides) {
            const auto stations = std::span(out.motion_points).subspan(guide.first_point, guide.point_count);
            for (const auto &station : stations) {
                if (station.braid_section < 0)
                    continue;
                const auto p = position(station);
                if (p.x < -.20f && std::abs(p.y) > .54f)
                    braid_side[p.y > 0.f] = true;
            }
        }
        // Establish which sides actually have a gathered tail before assigning
        // accent rails that begin just downstream of the measured tie.
        for (const auto &guide : out.motion_guides) {
            const auto stations = std::span(out.motion_points).subspan(guide.first_point, guide.point_count);
            const auto tip = position(stations.back());
            if (tip.z < -2.9f && std::abs(tip.y) > 1.1f)
                tail_side[tip.y > 0.f] = true;
        }
        std::map<std::tuple<U32, int, int>, U32> groups;
        for (auto &guide : out.motion_guides) {
            const auto stations = std::span(out.motion_points).subspan(guide.first_point, guide.point_count);
            const auto tip = position(stations.back());
            const int side = tip.y > 0.f ? 1 : -1;
            const auto departure = position(stations[guide.emergence_index]);
            if (braid_side[side > 0] && tip.z < -.73f && tip.x < -.28f && side * tip.y > .68f &&
                (guide.feature_role == AH_CARD_V2_FEATURE_BRAID || side * departure.y > .72f ||
                 std::ranges::any_of(stations, [](const auto &p) { return p.braid_section >= 0; }))) {
                guide.group_kind = AH_CARD_MOTION_BRAID;
                guide.throat_index = int(guide.emergence_index);
            } else if (tail_side[side > 0] && ((tip.z < -1.4f && side * tip.y > .86f && tip.x < .52f) ||
                                               (tip.z < -2.7f && side * tip.y > .40f))) {
                float best = std::numeric_limits<float>::infinity();
                for (U32 i = guide.emergence_index; i + 3 < stations.size(); ++i) {
                    const auto p = position(stations[i]);
                    if (side * p.y < .80f || p.z < -.32f || p.z > 1.05f || p.x < -1.28f || p.x > .21f)
                        continue;
                    const float score = std::abs(side * p.y - 1.21f) + .50f * std::abs(p.z - .53f);
                    if (score < best) {
                        guide.throat_index = int(i);
                        best = score;
                    }
                }
                if (guide.throat_index < 0)
                    guide.throat_index = int(guide.emergence_index);
                if (guide.throat_index >= 0)
                    guide.group_kind = AH_CARD_MOTION_TAIL;
            }
            const bool loose = guide.group_kind == AH_CARD_MOTION_LOOSE;
            const auto key = std::tuple{guide.group_kind, loose ? guide.component_id : 0, loose ? 0 : side};
            guide.motion_group_id = groups.try_emplace(key, U32(groups.size())).first->second;
        }
        for (auto &row : out.motion_rows)
            row.motion_group_id = out.motion_guides[row.guide_id].motion_group_id;
        rig.group_count = U32(groups.size());
        write_xyz(rig.head_center, frame.world_position(cranial.head_center));
        const auto radii = frame.world_direction(cranial.head_radii);
        write_xyz(rig.head_radii, {frame.world_length(std::abs(radii.x)), frame.world_length(std::abs(radii.y)),
                                   frame.world_length(radii.z)});
        rig.skull_radius = frame.world_length(cranial.skull_radius);
        if (cranial.neck) {
            const auto &neck = *cranial.neck;
            const auto center = frame.world_position({neck.center_xy.x, neck.center_xy.y, neck.z_bottom});
            const auto copy_radii = [&](float (&dst)[2], Vec2f xy) {
                const auto v = frame.world_direction({xy.x, xy.y, 0.f});
                dst[0] = frame.world_length(std::abs(v.x));
                dst[1] = frame.world_length(std::abs(v.y));
            };
            rig.neck_center_xy[0] = center.x;
            rig.neck_center_xy[1] = center.y;
            copy_radii(rig.neck_bottom_radii_xy, neck.bottom_radii_xy);
            copy_radii(rig.neck_top_radii_xy, neck.top_radii_xy);
            rig.neck_z_bottom = center.z;
            rig.neck_z_top = frame.world_position({0.f, 0.f, neck.z_top}).z;
        }
    }
};

// Fold scan-derived crown relief gently into the fitted dome. Preserve
// the ordering of the directional layers through the compression.
Vec3f tuck_crown_relief(const SourceAnalysis &src, Vec3f p, float mm, float strength) {
    const auto &head = src.cranial;
    const auto d = p - head.head_center;
    const float x = d.x / head.head_radii.x, y = d.y / head.head_radii.y;
    const float radial = x*x + y*y;
    if (strength <= 0.f || radial >= 1.f || d.z < .18f * head.head_radii.z || src.explicit_head)
        return p;
    const float dome = head.head_center.z + head.head_radii.z * std::sqrt(1.f - radial);
    const float excess = std::max(0.f, p.z - dome - 6.f*mm);
    const float influence = 1.f - smooth((radial - .67f) / .33f);
    const float compressed = 6.f*mm * std::log1p(excess / (6.f*mm));
    p.z -= influence * strength * (excess - compressed);
    return p;
}

// Lateral knife edges share a plane. Only the central ridge catches the
// outer highlight, and a shallow backing closes the blade.
void diamond_row(CardV2Row &row, Vec3f center, Vec3f lateral, Vec3f normal, float width) {
    const auto edge = lateral * (.5f * width);
    row.position = {center - edge, center + normal * (.145f * width),
                    center + edge, center - normal * (.035f * width)};
}

bool emit_strip(const CardV2Context &ctx, CardV2Geometry &out, const StructuralGuideView &g, const Rail &rail,
                Tier tier, U32 role, U32 key, U32 allowance, Coverage &coverage,
                MotionBuild &motion, std::size_t lane, bool blade, bool tail, bool plait, bool cheek = false) {
    const bool base = tier == Tier::foundation, body = tier == Tier::body, fly = tier == Tier::stray;
    const bool raised = g.raised_region >= 0 || g.feature == FeatureKind::ahoge || g.feature == FeatureKind::thin_wisp;
    const bool curved = g.feature == FeatureKind::decorative_curl || g.feature == FeatureKind::drill ||
                        g.feature == FeatureKind::braid_lobe || g.raised_region >= 0 || rail.turn > 2.4f;
    const U32 columns = blade ? 4u : base || (body && curved && allowance >= 44) ? 3u : 2u;
    const U32 cost = 2 * (columns - 1);
    const float mm = coverage.mm;
    const U32 desired = U32(std::clamp(std::lround(9.f + rail.arc.back() / (9.f * mm) + 3.f * rail.turn), 9L, 36L));
    const U32 count = blade ? std::min(desired, 1 + (allowance + 2) / 8) :
                              std::min(desired, 1 + allowance / cost);
    if (count < (blade ? 6u : 7u))
        return false;
    auto range = card_v2_range(ctx, g, role, false);
    range.flags |= rail.flags;
    if (cheek)
        range.feature_role = AH_CARD_V2_FEATURE_CURL;
    if (!blade)
        range.tile_index = choose_tile(ctx, role, tier, key);
    constexpr std::array<LayerShape, 4> blade_shapes{{
        {20.f, 34.f, -2.2f, -1.6f}, {17.f, 30.f, -.80f, .25f},
        {13.f, 24.f, .35f, 1.15f}, {11.f, 19.f, .9f, 1.7f}}};
    const auto &shape = (blade ? blade_shapes : layer_shapes)[std::size_t(tier)];
    const bool tapered = fly || range.tip_archetype == AH_CARD_V2_TIP_TAPERED ||
                         g.feature == FeatureKind::thin_wisp || g.feature == FeatureKind::ahoge;
    const float ratio = base ? std::lerp(.55f, .75f, noise(key))
                             : tapered ? std::lerp(.26f, .42f, noise(key)) : std::lerp(.42f, .62f, noise(key));
    const float phase = tau * noise(key + 2);
    const float lift = base ? (role == AH_CARD_LAYER_LINING ? std::lerp(shape.lift_min, -.16f, noise(key + 4))
                                                          : std::lerp(-.06f, shape.lift_max, noise(key + 4)))
                            : std::lerp(shape.lift_min, shape.lift_max, noise(key + 4));
    const float start = base ? 0.f : (body ? .035f : .065f) * noise(key + 3);
    const float mid_width = designed_width(at_arc(rail, (1.f + start) * .5f), shape, mm);
    constexpr float tuck_zone = .12f;
    constexpr std::array<float, 4> root_bias{1.20f, 1.52f, 1.79f, 2.f};
    const float root_inset = root_bias[std::size_t(tier)] + .20f * noise(key + 5);
    const float first_step = std::min(tuck_zone, 1.f / float(count - 1));
    // Keep a station at or before the end of the root tuck on low-row cards.
    const auto row_v = [&](U32 i) { return i == 0 ? 0.f : std::lerp(first_step, 1.f, float(i - 1) / float(count - 2)); };
    const float last_step = (1.f - row_v(count - 2)) * (1.f - start) * rail.arc.back();
    const auto &src = coverage.source;
    const float margin = mm * ctx.solve.head_clearance_mm;
    std::vector<CardV2Row> rows(count);
    std::vector<Section> sections;
    sections.reserve(count);
    std::vector<FootprintRow> footprint(base || body ? count : 0);
    for (U32 i = 0; i < count; ++i)
        sections.push_back(at_arc(rail, std::lerp(start, 1.f, row_v(i))));

    // Narrow only at rows with a fold or a head conflict, feathering the
    // narrowing into their immediate neighbors to preserve smooth edges.
    std::vector<float> fit(count, 1.f);
    std::vector<std::uint8_t> refit(count);
    std::vector<std::uint8_t> blocked(count);
    for (int shape_attempt = 0; shape_attempt < 6; ++shape_attempt) {
        for (U32 i = 0; i < count; ++i) {
            const float v = row_v(i);
            const auto &s = sections[i];
            const float wave = std::sin(phase + tau * .77f * v);
            const float end = strip_taper(v);
            const float local = .5f * designed_width(s, shape, mm) +
                                .25f * (designed_width(sections[i == 0 ? 0 : i - 1], shape, mm) +
                                        designed_width(sections[std::min(i + 1, count - 1)], shape, mm));
            float width = fit[i] * std::lerp(local, mid_width * ratio, end);
            if (blade) {
                const float taper = std::pow(sat((1.f - v) / .42f), plait || tail ? 1.0f : 1.24f);
                const float root = std::lerp(tail || plait ? .62f : .24f, 1.f, smooth(v / .14f));
                const float coverage_width = cheek ? .32f : tail ? 1.52f : plait ? 1.26f : 1.10f;
                const float relief = raised ? std::min(1.f, std::max(4.f * mm, s.right - s.left) / local) : 1.f;
                width = fit[i] * std::lerp(local, mid_width, .55f) * coverage_width * relief * root * taper;
            }
            const float evidence_center = std::clamp(.20f * (s.left + s.right), -2.5f * mm, 2.5f * mm);
            const float stagger = base ? 0.f : (body ? .10f : .14f) * width * wave * smooth(v / .30f);
            const float center = evidence_center + stagger;
            const float emergence = .5f - .5f * std::cos(.5f * tau * sat(v / tuck_zone));
            const float roll = (base ? .016f : body ? .04f : .065f) * wave * emergence;
            const float lift_wave = (base ? .058f : body ? .18f : fly ? .49f : .28f) * wave * smooth(v);
            const auto head_delta = s.pos - src.cranial.head_center;
            const float skull = src.cranial.skull_radius;
            const float crown = smooth((head_delta.z / skull - .35f) / .30f) *
                                (1.f - smooth((std::hypot(head_delta.x, head_delta.y) / skull - .83f) / .37f));
            const float crown_lift = std::lerp(lift + lift_wave, std::min(lift + lift_wave, .06f), crown);
            const float proud = mm * std::lerp(-root_inset, crown_lift, emergence);
            const auto tangent = unit(cross(s.normal, s.lateral));
            const auto centerline = s.pos + s.lateral * center + s.normal * s.front;
            auto &row = rows[i];
            row.color = s.color;
            if (blade) {
                const float tuck = raised ? 0.f : .45f * (1.f - emergence);
                const float inset = (tail || plait ? 2.7f : 6.f) * mm * (1.f - emergence);
                const float layer = base ? -(tail || plait ? 1.4f : 2.1f) * mm : (body ? -.5f : .25f) * mm;
                const auto exterior = s.pos + s.lateral * (cheek ? .25f * center : center) +
                                      s.normal * (raised ? s.front : 0.f);
                const auto position = cheek ? s.pos :
                    tuck_crown_relief(src, exterior + s.normal * (proud - inset + layer), mm, tuck);
                diamond_row(row, position, s.lateral, s.normal, width);
                if (!footprint.empty())
                    footprint[i] = {position, s.lateral, s.outward, .54f * width};
                continue;
            }
            for (U32 c = 0; c < columns; ++c) {
                const float u = float(c) / float(columns - 1), dx = (u - .5f) * width;
                const float axial = i + 1 == count ? hem_offset(*g.hem, center + dx, .25f * last_step) : 0.f;
                const float sag = columns == 3 && c != 1 ? edge_sag(src, g.component, s, centerline, dx, mm) : 0.f;
                const auto position = centerline + s.lateral * dx +
                    s.normal * (proud + (1.f - .85f * crown) * roll * dx + sag) + tangent * axial;
                const float tuck = raised || (!base && !body) ? .96f : .48f * (1.f - emergence);
                row.position[c] = tuck_crown_relief(src, position, mm, tuck);
            }
            if (!footprint.empty())
                footprint[i] = {centerline, s.lateral, s.outward, optical_half_width(tier, v, width)};
        }

        std::ranges::fill(refit, std::uint8_t{0});
        for (int attempt = 0; attempt < (src.explicit_head ? 3 : 1); ++attempt) {
            std::ranges::fill(blocked, std::uint8_t{0});
            bool clear = true, folded = false;
            for (U32 i = 0; i + 1 < count; ++i)
                for (U32 c = 0; c < (blade ? columns : columns - 1); ++c) {
                    const U32 next = (c + 1) % columns;
                    const auto a = rows[i].position[c], b = rows[i].position[next], d = rows[i + 1].position[c],
                               e = rows[i + 1].position[next];
                    const bool apex = blade && i + 2 == count;
                    auto n = sections[i].normal + sections[i + 1].normal;
                    if (blade && c >= 2)
                        n = n * -1.f;
                    if (!(dot(cross(b - a, e - a), n) > 0 && (apex || dot(cross(e - a, d - a), n) > 0))) {
                        refit[i] = refit[i + 1] = 1;
                        folded = true;
                        break;
                    }
                    if (src.explicit_head &&
                        (!clear_face(src, a, b, e, margin, 7) || (!apex && !clear_face(src, a, e, d, margin, 7)))) {
                        blocked[i] = blocked[i + 1] = true;
                        clear = false;
                    }
                }
            if (folded)
                break;
            if (clear) {
                if (blade ? !append_anime_blade_v2(ctx, rows, range, out) :
                            !append_card_v2_grid(ctx, rows, columns, range, out))
                    return false;
                motion.append_rows(lane, g, sections, rows, columns, rail.samples.size(), blade);
                if (!footprint.empty()) {
                    for (U32 i = 0; i < count; ++i) {
                        const auto &row = rows[i];
                        footprint[i].center = blade ? (row.position[0] + row.position[2]) * .5f :
                                              columns == 3 ? row.position[1] : (row.position[0] + row.position[1]) * .5f;
                    }
                    coverage.sweep(footprint, g.component, [&](U32 index) {
                        auto &remaining = base ? coverage.base[index] : coverage.body[index];
                        remaining *= base ? .10f : .22f;
                    });
                }
                return true;
            }
            for (U32 i = 0; i < count; ++i)
                if (blocked[i]) {
                    if (attempt == 2) {
                        refit[i] = 1;
                    } else {
                        for (U32 c = 0; c < columns; ++c)
                            rows[i].position[c] = rows[i].position[c] + sections[i].normal * (mm * float(attempt + 1));
                    }
                }
        }
        for (U32 i = 0; i < count; ++i) {
            if (refit[i])
                fit[i] = std::max(.32f, fit[i] * .76f);
            else if (fit[i] > .53f && ((i > 0 && refit[i - 1]) || (i + 1 < count && refit[i + 1])))
                fit[i] = std::max(.53f, fit[i] * .91f);
        }
    }
    out.flags |= AH_CARD_V2_OUTPUT_REJECTED_RAILS;
    return false;
}
// An overlapping set of opaque-root bands follows the scalp dome beneath
// the directional strips. Sampling the scalp chart leaves the actual fringe
// and undercut outside the seal, including on authored partial scalp meshes.
void emit_crown_seal(const CardV2Context &ctx, CardV2Geometry &out, MotionBuild &motion, float mm, U32 budget) {
    const auto &src = ctx.analysis.source;
    const auto &scalp = src.scalp;
    const auto &head = src.cranial;
    if (scalp.is_explicit || scalp.mesh.triangles.empty() || src.explicit_head)
        return;
    constexpr U32 bands = 24, stations = 19, columns = 3;
    constexpr U32 cost = 2 * (stations - 1) * (columns - 1);
    const U32 count = std::min(bands, budget / cost);
    if (count < 4)
        return;
    const auto c = head.head_center;
    const auto r = head.head_radii;
    const Vec3f down{0.f, 0.f, -1.f};
    const float roof = std::max(src.source_crown_roof_z, c.z + r.z) + 5.f * mm;
    const float clearance = std::max(ctx.solve.head_clearance_mm, 2.2f) * mm;
    const U32 tile = choose_tile(ctx, AH_CARD_LAYER_BASE, Tier::foundation, 0);
    const auto &rect = ctx.tiles[tile];
    for (U32 band = 0; band < count; ++band) {
        const float y_mid = std::lerp(-.94f, .94f, (float(band) + .5f) / float(count));
        const float dy = 1.10f / float(count);
        std::array<CardV2Row, stations> rows{};
        std::array<Section, stations> sections{};
        for (U32 i = 0; i < stations; ++i) {
            const float v = float(i) / float(stations - 1);
            for (U32 j = 0; j < columns; ++j) {
                const float u = float(j) / float(columns - 1);
                const float y = std::lerp(y_mid - dy, y_mid + dy, u);
                const float x = std::lerp(.985f, -.985f, v) * std::sqrt(std::max(.08f, 1.f - y*y));
                const Vec3f origin{c.x + x*r.x, c.y + y*r.y, roof};
                const auto pin = ray_cast(scalp.mesh, scalp.bvh, origin, down, roof - c.z);
                const auto bed = crown_bed_hit(src, origin.x, origin.y);
                const float fit = c.z + r.z * std::sqrt(std::max(0.f, 1.f - x*x - y*y));
                const float bed_z = bed ? std::min(bed->position.z - 4.0f*mm, fit + 8.f*mm) : fit;
                const float scalp_z = pin ? pin->position.z : fit;
                const float z = std::max({scalp_z + clearance, fit + clearance, bed_z});
                // Offset neighboring overlaps slightly to prevent coplanar seams.
                rows[i].position[j] = {origin.x, origin.y, z + mm * .12f * float(band % 3)};
                if (j == 1)
                    rows[i].color = bed ? sample_base_color(ctx.mesh, bed->ref, ctx.solve.fallback_color)
                                        : ctx.solve.fallback_color;
            }
            // The entire patch is on the scalp. Keep monotonically increasing
            // sidecar addresses inside the emergence station for the full band.
            sections[i].rail_fraction = v * .001f;
        }
        const auto anchor = rows[stations / 2].position[1];
        auto best = ctx.locks.eligible.front();
        float distance = std::numeric_limits<float>::infinity();
        for (const auto lane : ctx.locks.eligible) {
            const auto g = structural_guide(ctx.analysis, ctx.locks, lane);
            const float d = length(g.points.front().position - anchor);
            if (d < distance) {
                distance = d;
                best = lane;
            }
        }
        const auto g = structural_guide(ctx.analysis, ctx.locks, best);
        auto range = card_v2_range(ctx, g, AH_CARD_LAYER_BASE, false);
        range.tile_index = tile;
        const auto index_begin = out.index_uv.size(), quad_begin = out.quad_index_uv.size();
        if (!append_card_v2_grid(ctx, rows, columns, range, out))
            continue;
        // Use the opaque interior of a dense tile. Band edges overlap to hide
        // seams, and retain the fine longitudinal texture of the source look.
        const auto crop = [&](auto &uv, std::size_t begin) {
            for (auto i = begin; i < uv.size(); i += 2) {
                uv[i] = std::lerp(rect.u0, rect.u1, .12f + .76f * ((uv[i] - rect.u0) / (rect.u1 - rect.u0)));
                uv[i + 1] = std::lerp(rect.v0, rect.v1, .10f + .60f * ((uv[i + 1] - rect.v0) / (rect.v1 - rect.v0)));
            }
        };
        crop(out.index_uv, index_begin);
        crop(out.quad_index_uv, quad_begin);
        motion.append_rows(best, g, sections, rows, columns, g.points.size());
    }
}
// Lay the seal down both banks of the measured part, with tips buried under
// the primary shingles. The crest references the same fitted bed as MH.
void emit_blade_crown(const CardV2Context &ctx, CardV2Geometry &out, MotionBuild &motion,
                      float mm, U32 budget) {
    const auto &src = ctx.analysis.source;
    const auto &head = src.cranial;
    if (src.scalp.is_explicit || src.explicit_head || src.scalp.mesh.triangles.empty())
        return;
    constexpr U32 stations = 12, cost = (stations - 1) * 8 - 2;
    const U32 bands = std::min(10u, budget / (2 * cost));
    if (bands < 3)
        return;
    const auto c = head.head_center, r = head.head_radii;
    const auto &part = src.parting;
    const float pitch = 1.90f * r.x / float(bands);
    const float roof = std::max(src.source_crown_roof_z, c.z + r.z) + 5.f * mm;
    const float clearance = std::max(ctx.solve.head_clearance_mm * mm, .069f * head.skull_radius);
    for (const float side : {-1.f, 1.f}) {
        for (U32 band = 0; band < bands; ++band) {
            const float x = c.x - .94f * r.x + (float(band) + .5f) * pitch;
            const auto seam = part.at(x);
            const float nx = (x - c.x) / r.x;
            const float split_y = std::clamp(seam.y, c.y - .35f * r.y, c.y + .35f * r.y);
            const float reach = 1.02f * r.y * std::sqrt(std::max(.09f, 1.f - nx * nx));
            std::array<CardV2Row, stations> rows{};
            std::array<Vec3f, stations> centers{};
            std::array<Section, stations> sections{};
            for (U32 i = 0; i < stations; ++i) {
                const float v = float(i) / float(stations - 1);
                // A swept root underlaps its opposite bank by a few millimeters.
                const float y = std::lerp(split_y - side * 2.1f * mm, c.y + side * reach, v);
                const float along = x - .10f * r.x * v * v;
                const float dx = (along - c.x) / r.x, dy = (y - c.y) / r.y;
                const float dome_z = c.z + r.z * std::sqrt(std::max(.035f, 1.f - dx*dx - dy*dy));
                const auto pin = ray_cast(src.scalp.mesh, src.scalp.bvh, {along, y, roof},
                                          {0.f, 0.f, -1.f}, roof - c.z);
                const auto bed = crown_bed_hit(src, along, y);
                const float fit = std::max(dome_z, pin ? pin->position.z : dome_z);
                const float relief = bed ? std::clamp(bed->position.z - fit - 4.5f * mm, 0.f, .028f * r.z) : 0.f;
                const float groove = -.06f * pitch * (1.f - smooth(v / .25f));
                centers[i] = {along, y, fit + clearance + relief + groove + .08f * mm * float(band % 3)};
                rows[i].color = bed ? sample_base_color(ctx.mesh, bed->ref, ctx.solve.fallback_color)
                                    : ctx.solve.fallback_color;
                sections[i].rail_fraction = v * .001f;
            }
            for (U32 i = 0; i < stations; ++i) {
                const auto tangent = unit(centers[std::min(i + 1, stations - 1)] - centers[i == 0 ? 0 : i - 1]);
                const auto offset = centers[i] - c;
                const auto dome_normal = unit(Vec3f{offset.x / (r.x*r.x), offset.y / (r.y*r.y), offset.z / (r.z*r.z)});
                const auto lateral = unit(cross(tangent, dome_normal));
                const float v = float(i) / float(stations - 1);
                const float width = 1.80f * pitch * std::pow(sat((1.f - v) / .32f), 1.15f);
                diamond_row(rows[i], centers[i], lateral, unit(cross(lateral, tangent)), width);
            }
            auto lane = ctx.locks.eligible.front();
            float best = std::numeric_limits<float>::infinity();
            for (const auto candidate : ctx.locks.eligible) {
                const auto g = structural_guide(ctx.analysis, ctx.locks, candidate);
                const float distance = length(g.points.front().position - centers[0]);
                if (distance < best) {
                    best = distance;
                    lane = candidate;
                }
            }
            const auto g = structural_guide(ctx.analysis, ctx.locks, lane);
            auto range = card_v2_range(ctx, g, AH_CARD_LAYER_LINING, true);
            if (append_anime_blade_v2(ctx, rows, range, out))
                motion.append_rows(lane, g, sections, rows, 4, g.points.size(), true);
        }
    }
}

void emit_plait_underlaps(const CardV2Context &ctx, CardV2Geometry &out, MotionBuild &motion, U32 budget) {
    const auto &src = ctx.analysis.source;
    const auto &head = src.cranial;
    const auto &graph = ctx.analysis.flow.braids;
    constexpr U32 stations = 9, sectors = 5, cost = (stations - 1) * 8 - 2;
    if (graph.sections.empty() || src.explicit_head || budget < 2 * sectors * cost)
        return;
    for (const float side : {-1.f, 1.f}) {
        struct Band { Vec3f center{}; float radius{}; U32 count{}; };
        std::map<int, Band, std::greater<>> bands;
        for (const auto &section : graph.sections) {
            const auto p = (section.center - head.head_center) * (1.f / head.skull_radius);
            if (side * p.y < .63f || p.x > -.27f || p.z > -.26f)
                continue;
            auto &band = bands[section.band];
            band.center = band.center + section.center;
            const auto extent = section.bounds.max - section.bounds.min;
            band.radius = std::max(band.radius, .49f * std::min(extent.x, extent.y));
            ++band.count;
        }
        if (bands.size() < 4)
            continue;
        std::vector<Band> axis;
        for (auto &[_, band] : bands) {
            band.center = band.center * (1.f / float(band.count));
            band.radius = std::clamp(band.radius, .083f * head.skull_radius, .21f * head.skull_radius);
            if (axis.empty() || band.center.z < axis.back().center.z)
                axis.push_back(band);
        }
        if (axis.size() < 4)
            continue;
        const auto rail_at = [&](float u) {
            const float at = sat(u) * float(axis.size() - 1);
            const auto i = std::min(std::size_t(at), axis.size() - 2);
            const float f = at - float(i);
            return Band{axis[i].center * (1.f - f) + axis[i + 1].center * f,
                        std::lerp(axis[i].radius, axis[i + 1].radius, f), 0};
        };
        const U32 windows = std::min(4u, budget / (2 * sectors * cost));
        for (U32 window = 0; window < windows; ++window) {
            const float begin = std::max(0.f, (float(window) - .34f) / float(windows));
            const float end = std::min(1.f, (float(window) + 1.64f) / float(windows));
            const auto anchor = rail_at(.5f * (begin + end)).center;
            std::size_t lane = ctx.locks.eligible.front();
            float best = std::numeric_limits<float>::infinity();
            U32 station = 0;
            for (const auto candidate : ctx.locks.eligible) {
                const auto g = structural_guide(ctx.analysis, ctx.locks, candidate);
                const auto tip = (g.points.back().position - head.head_center) * (1.f / head.skull_radius);
                if (side * tip.y < .68f || tip.x > -.28f || tip.z > -.73f)
                    continue;
                for (U32 i = 0; i + 1 < g.points.size(); ++i) {
                    const auto &point = g.points[i];
                    if (point.support.face < 0 || graph.section_by_face[point.support.face] < 0)
                        continue;
                    const float distance = length(point.position - anchor);
                    if (distance < best) {
                        best = distance;
                        lane = candidate;
                        station = i;
                    }
                }
            }
            if (best > .28f * head.skull_radius)
                continue;
            const auto g = structural_guide(ctx.analysis, ctx.locks, lane);
            auto range = card_v2_range(ctx, g, AH_CARD_LAYER_LINING, true);
            const auto tint = sample_base_color(ctx.mesh, g.points[station].support, ctx.solve.fallback_color);
            for (U32 sector = 0; sector < sectors; ++sector) {
                std::array<CardV2Row, stations> rows{};
                std::array<Section, stations> addresses{};
                std::array<Vec3f, stations> centers{}, outward{};
                std::array<float, stations> widths{};
                for (U32 i = 0; i < stations; ++i) {
                    const float v = float(i) / float(stations - 1);
                    const float u = std::lerp(begin, end, v);
                    const auto band = rail_at(u);
                    const auto tangent = unit(rail_at(u + .025f).center - rail_at(u - .025f).center);
                    const auto right = unit(cross(tangent, Vec3f{1.f, 0.f, 0.f}));
                    const auto front = cross(right, tangent);
                    const float angle = tau * (float(sector) / float(sectors) + side * (.42f * u + .08f * v));
                    outward[i] = front * std::cos(angle) + right * std::sin(angle);
                    centers[i] = band.center + outward[i] * (band.radius * .81f);
                    widths[i] = 1.55f * band.radius * std::pow(sat((1.f - v) / .36f), 1.14f);
                    rows[i].color = tint;
                    // A compact underlap moves at its local plait station.
                    addresses[i].rail_segment = station;
                    addresses[i].rail_fraction = .10f + .77f * v;
                }
                for (U32 i = 0; i < stations; ++i) {
                    const auto t = unit(centers[std::min(i + 1, stations - 1)] - centers[i == 0 ? 0 : i - 1]);
                    const auto l = unit(cross(t, outward[i]));
                    diamond_row(rows[i], centers[i], l, unit(cross(l, t)), widths[i]);
                }
                if (append_anime_blade_v2(ctx, rows, range, out))
                    motion.append_rows(lane, g, addresses, rows, 4, g.points.size(), true);
            }
        }
    }
}

} // namespace

void build_shingled_cards_v2(const CardV2Context &ctx, CardV2Geometry &out, bool blades) {
    if (ctx.locks.eligible.empty())
        return;
    const float mm = ctx.analysis.source.frame.canonical_mm(1);
    const U32 goal = blades ? std::min(ctx.options.triangle_budget, 16000u) :
                             ctx.options.triangle_budget * 95 / 100;
    Coverage coverage(ctx.analysis.source, mm);
    MotionBuild motion{ctx, out, {}};
    if (blades) {
        emit_blade_crown(ctx, out, motion, mm, goal / 7);
        emit_plait_underlaps(ctx, out, motion, goal / 9);
    } else {
        emit_crown_seal(ctx, out, motion, mm, goal / 12);
    }
    const auto candidates = coverage_candidates(ctx, coverage);
    std::array<CoverageQueue, 2> queues;
    for (std::size_t i = 0; i < candidates.size(); ++i)
        for (std::size_t pass = 0; pass < queues.size(); ++pass)
            queues[pass].push({coverage_score(coverage, candidates[i], Tier(pass)), candidates[i].key, i});
    const std::array accents{accent_order(ctx, Tier::hero), accent_order(ctx, Tier::stray)};
    std::array<std::size_t, 2> accent_cursor{};
    std::map<std::size_t, Rail> cache;
    constexpr std::array<U32, 4> card_share{32, 40, 15, 13};
    constexpr std::array<U32, 4> triangle_share{42, 37, 11, 10};
    const std::array<U32, 4> min_cost = blades ? std::array<U32, 4>{38, 38, 38, 38} :
                                                        std::array<U32, 4>{24, 12, 12, 12};
    std::array<U32, 4> emitted{};
    // Allocate whole overlapping bouquets on the gathered tail banks. This
    // uses the same canonical outgoing-track evidence as the motion cages.
    std::array<bool, 2> tail_bank{};
    std::array<U32, 2> tail_blades{};
    if (blades) {
        const auto center = ctx.analysis.source.cranial.head_center;
        const float radius = ctx.analysis.source.cranial.skull_radius;
        for (const auto lane : ctx.locks.eligible) {
            const auto g = structural_guide(ctx.analysis, ctx.locks, lane);
            const auto tip = (g.points.back().position - center) * (1.f / radius);
            if (tip.z < -2.9f && std::abs(tip.y) > 1.1f)
                tail_bank[tip.y > 0.f] = true;
        }
    }
    if (blades && !ctx.analysis.flow.braids.sections.empty()) {
        // Keep both independent facial curls even when their small footprint
        // loses the greedy surface-coverage ranking to the adjoining plaits.
        const auto &head = ctx.analysis.source.cranial;
        for (const float side : {-1.f, 1.f}) {
            std::vector<std::pair<float, std::size_t>> curls;
            for (auto lane : ctx.locks.eligible) {
                const auto g = structural_guide(ctx.analysis, ctx.locks, lane);
                const auto tip = (g.points.back().position - head.head_center) * (1.f / head.skull_radius);
                const auto root = (g.points.front().position - head.head_center) * (1.f / head.skull_radius);
                if (tip.x > .14f && tip.z < -.88f && side * tip.y > .13f && root.z - tip.z > .40f)
                    curls.emplace_back(std::abs(std::abs(tip.y) - .67f) + .4f * std::abs(tip.x - .5f), lane);
            }
            std::ranges::sort(curls);
            bool emitted_curl = false;
            for (auto [_, lane] : curls) {
                auto g = structural_guide(ctx.analysis, ctx.locks, lane);
                auto rail = prepare_rail(ctx, g, coverage);
                if (!(rail.arc.back() > 0.f))
                    continue;
                if (!g.hem)
                    g.hem = &rail.local_hem;
                if (emit_strip(ctx, out, g, rail, Tier::hero, AH_CARD_LAYER_BREAKUP, hash32(U32(lane)),
                               142, coverage, motion, lane, true, false, false, true)) {
                    emitted_curl = true;
                    break;
                }
            }
            if (emitted_curl)
                continue;
            auto rows = recover_anime_cheek_v2(ctx, side);
            if (rows.empty())
                continue;
            const auto root = (rows.front().position[0] + rows.front().position[2]) * .5f;
            const auto tip = rows.back().position[0];
            auto lane = ctx.locks.eligible.front();
            float distance = std::numeric_limits<float>::infinity();
            for (const auto candidate : ctx.locks.eligible) {
                const auto g = structural_guide(ctx.analysis, ctx.locks, candidate);
                const float score = length(root - g.points.front().position) + .55f * length(tip - g.points.back().position);
                if (score < distance) {
                    distance = score;
                    lane = candidate;
                }
            }
            const auto g = structural_guide(ctx.analysis, ctx.locks, lane);
            auto range = card_v2_range(ctx, g, AH_CARD_LAYER_BREAKUP, true);
            range.feature_role = AH_CARD_V2_FEATURE_CURL;
            std::vector<Section> addresses(rows.size());
            for (U32 i = 0; i < rows.size(); ++i) {
                const float station = float(i) * float(g.points.size() - 1) / float(rows.size() - 1);
                addresses[i].rail_segment = std::min(U32(station), U32(g.points.size() - 2));
                addresses[i].rail_fraction = station - float(addresses[i].rail_segment);
            }
            if (append_anime_blade_v2(ctx, rows, range, out))
                motion.append_rows(lane, g, addresses, rows, 4, g.points.size(), true);
        }
    }
    const auto used = [&] { return U32(out.indices.size() / 3); };
    const auto try_next = [&](std::size_t pass, U32 allowance) {
        const auto tier = Tier(pass);
        while (true) {
            std::size_t lane;
            U32 key;
            if (pass < queues.size()) {
                const auto *candidate = take_coverage_candidate(coverage, tier, candidates, queues[pass]);
                if (!candidate)
                    return false;
                lane = candidate->lane;
                key = hash32(candidate->key ^ U32(pass));
            } else {
                const auto &order = accents[pass - queues.size()];
                auto &cursor = accent_cursor[pass - queues.size()];
                if (cursor == order.size())
                    return false;
                lane = order[cursor].lane;
                key = order[cursor++].tie;
            }
            auto guide = structural_guide(ctx.analysis, ctx.locks, lane);
            bool tail = false, plait = false;
            std::size_t bank = 0;
            if (blades) {
                const auto &head = ctx.analysis.source.cranial;
                const auto tip = (guide.points.back().position - head.head_center) * (1.f / head.skull_radius);
                bank = tip.y > 0.f;
                tail = tail_bank[bank] && ((tip.z < -1.4f && std::abs(tip.y) > .86f && tip.x < .52f) ||
                                           (tip.z < -2.7f && std::abs(tip.y) > .40f));
                if (tail && tail_blades[bank] >= std::max(6u, 22u * goal / 16000u))
                    continue;
                const auto &braids = ctx.analysis.flow.braids;
                plait = guide.feature == FeatureKind::braid_lobe || std::ranges::any_of(guide.points, [&](const auto &point) {
                    return point.support.face >= 0 && !braids.section_by_face.empty() &&
                           braids.section_by_face[point.support.face] >= 0;
                });
            }
            auto [it, fresh] = cache.try_emplace(lane);
            if (fresh)
                it->second = prepare_rail(ctx, guide, coverage);
            const auto &rail = it->second;
            if (!(rail.arc.back() > 0.f)) {
                out.flags |= AH_CARD_V2_OUTPUT_REJECTED_RAILS;
                continue;
            }
            if (!guide.hem)
                guide.hem = &rail.local_hem;
            const U32 role = pass == 0 ? (emitted[pass] % 3 == 0 ? AH_CARD_LAYER_LINING : AH_CARD_LAYER_BASE)
                            : pass == 1 ? AH_CARD_LAYER_BODY : AH_CARD_LAYER_BREAKUP;
            if (emit_strip(ctx, out, guide, rail, tier, role, key, allowance, coverage, motion, lane, blades, tail, plait)) {
                if (tail)
                    ++tail_blades[bank];
                ++emitted[pass];
                return true;
            }
        }
    };

    const U32 target_cards = blades ? (goal - used()) / 80 : goal / 44;
    U32 triangle_percent = 0;
    for (std::size_t pass = 0; pass < emitted.size(); ++pass) {
        triangle_percent += triangle_share[pass];
        const U32 quota = std::max(1u, target_cards * card_share[pass] / 100);
        const U32 ceiling = goal * triangle_percent / 100;
        while (emitted[pass] < quota && used() + min_cost[pass] <= ceiling) {
            const U32 left = quota - emitted[pass];
            const U32 remaining = ceiling - used();
            // Give long and curved rails room while preserving a minimum even
            // for the last strip in this pass.
            const U32 reserve = std::min(left - 1, remaining / min_cost[pass] - 1) * min_cost[pass];
            const U32 allowance = std::min(remaining - reserve, std::max(min_cost[pass], remaining / left + (blades ? 16 : 10)));
            if (!try_next(pass, allowance))
                break;
        }
    }

    // Reclaim unused triangle allotments when local lengths/curvature or a
    // shortage of admissible rails made a pass cheaper than estimated.
    std::array<bool, 4> exhausted{};
    while (used() < goal) {
        const U32 remaining = goal - used();
        std::size_t best = emitted.size();
        for (std::size_t pass = 0; pass < emitted.size(); ++pass)
            if (!exhausted[pass] && remaining >= min_cost[pass] &&
                (best == emitted.size() || emitted[pass] * card_share[best] < emitted[best] * card_share[pass]))
                best = pass;
        if (best == emitted.size())
            break;
        const std::array<U32, 4> fill_allowance = blades ? std::array<U32, 4>{86, 86, 78, 70} :
                                                               std::array<U32, 4>{66, 46, 38, 36};
        if (!try_next(best, std::min(remaining, fill_allowance[best])))
            exhausted[best] = true;
    }
    motion.finish();
}

void build_realistic_cards_v2(const CardV2Context &ctx, CardV2Geometry &out) {
    build_shingled_cards_v2(ctx, out, false);
}
} // namespace mtg
#endif
