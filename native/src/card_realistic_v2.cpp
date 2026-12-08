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

constexpr float atlas_root_fade = .035f;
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
            const float lead = dense ? std::lerp(.48f, 1.f, smooth((v - f.start) / .020f)) :
                                      smooth((v - f.start) / .026f);
            const float fade = lead * smooth((f.end - v) / (dense ? .039f : .043f));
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

struct LayerShape {
    float min_width, max_width, lift_min, lift_max;
};
constexpr std::array<LayerShape, 4> layer_shapes{{
    {27.f, 48.f, -.54f, .13f}, {12.f, 26.f, 1.f, 1.78f},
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

SurfaceCloud coverage_sites(const StructuralAnalysis &analysis, float mm, bool blades) {
    // One actual exterior witness per spatial cell, component and facing. This
    // avoids making scan triangulation density the objective of the set cover.
    const auto &src = analysis.source;
    const float pitch = site_pitch_mm * mm;
    std::unordered_set<std::array<int, 5>, SiteHash> cells;
    std::vector<SurfaceSample> samples;
    const auto insert = [&](const SurfaceSample &sample) {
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
    };
    // Retain the measured extrema before spatial decimation picks another
    // face in the same cell. The ordinary bidirectional tracer uses each seed.
    for (const auto &seed : analysis.flow.seeds) {
        const auto ref = seed.surface;
        if (ref.face < 0)
            continue;
        const auto &triangle = src.mesh.triangles[ref.face];
        const auto &vertices = src.mesh.vertices;
        const auto bary = ref.barycentric;
        const auto point = vertices[triangle[0]] * bary.x + vertices[triangle[1]] * bary.y +
                           vertices[triangle[2]] * bary.z;
        insert({point, src.faces[ref.face].normal, ref});
    }
    for (const auto &sample : src.exterior_cloud.samples)
        insert(sample);
    // Add direct launch witnesses along the measured groove. The two banks
    // are sampled longitudinally, independently of tessellation and the cells above.
    const auto &part = src.parting;
    if (part.split()) {
        const auto start = part.knots.front().x, end = part.knots.back().x;
        const auto count = std::max(2, int(std::ceil((end - start) / (1.75f * mm))));
        for (int i = 0; i <= count; ++i) {
            const float x = std::lerp(start, end, float(i) / float(count));
            const auto knot = part.at(x);
            for (const float side : {-1.f, 1.f}) {
                const auto hit = crown_bed_hit(src, x, knot.y + side * .60f * mm);
                if (hit && hit->normal.z > .12f)
                    samples.push_back({hit->position, hit->normal, hit->ref});
            }
        }
    }
    if (blades && !src.explicit_head) {
        // Sample the cap independently of source tessellation, so a wide
        // scan face cannot hide a small opening between adjacent blade roots.
        const auto &head = src.cranial;
        const float radius = head.skull_radius;
        const float pitch = std::max(2.2f * mm, radius / 40.f);
        const int count = int(.86f * radius / pitch);
        for (int a = -count; a <= count; ++a)
            for (int b = -count; b <= count; ++b) {
                if (a*a + b*b > count*count)
                    continue;
                const Vec3f origin = head.head_center + Vec3f{float(a)*pitch, float(b)*pitch, 2.5f*radius};
                const auto hit = ray_cast(src.mesh, src.exterior_bvh, origin, {0.f, 0.f, -1.f}, 1.92f * radius);
                if (hit && hit->normal.z > .17f)
                    insert({hit->position, hit->normal, hit->ref});
            }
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

// Coverage of the curved crown can look complete in 3D while leaving a slit
// when viewed along the roof. Track projected source samples as well as the
// local shell footprint. Measurements never emit geometry.
class CrownCoverage {
    struct View {
        Vec3f along;
        std::unordered_multimap<std::array<int, 5>, U32, SiteHash> cells;
    };
    std::array<View, 5> views{{{{1, 0, 0}, {}}, {{.86f, 0, -.51f}, {}}, {{.86f, 0, .51f}, {}},
                               {{.72f, 0, -.69f}, {}}, {{.72f, 0, .69f}, {}}}};
    std::span<const SurfaceSample> samples;
    std::vector<std::uint8_t> gaps;
    float inverse_pitch;
    std::size_t view_count;
    Vec3f head_center, head_radii;

    static auto cell(Vec2f p, float scale) {
        return std::array{int(std::floor(p.x * scale)), int(std::floor(p.y * scale)), 0, 0, 0};
    }
    static Vec2f project(Vec3f p, const View &v) { return {dot(p, v.along), p.y}; }
    static float side(Vec2f a, Vec2f b, Vec2f p) {
        return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
    }

public:
    CrownCoverage(const SourceAnalysis &source, std::span<const SurfaceSample> sites, float mm, bool blades)
        : samples(sites), gaps(sites.size()), inverse_pitch(1.f / (3.5f * mm)), view_count(blades ? 5 : 3),
          head_center(source.cranial.head_center), head_radii(source.cranial.head_radii) {
        const auto &head = source.cranial;
        if (!blades) {
            views[1].along = {.8f, 0.f, -.6f};
            views[2].along = {.8f, 0.f, .6f};
        }
        for (U32 i = 0; i < sites.size(); ++i) {
            const auto &site = sites[i];
            const auto relative = (site.position - head.head_center) * (1.f / head.skull_radius);
            if (relative.z < .50f || std::hypot(relative.x, relative.y) > 1.13f)
                continue;
            for (std::size_t j = 0; j < view_count; ++j) {
                const auto normal = cross(views[j].along, {0, 1, 0});
                if (dot(site.normal, normal) > .25f) {
                    views[j].cells.emplace(cell(project(site.position, views[j]), inverse_pitch), i);
                    gaps[i] |= std::uint8_t(1u << j);
                }
            }
        }
    }
    float deficit(U32 i) const { return float(std::popcount(unsigned(gaps[i]))) / float(view_count); }

    void cover(Vec3f a, Vec3f b, Vec3f c, float floor) {
        // Distal triangles cannot cover the crown in any of the views.
        if (std::max({a.z, b.z, c.z}) < floor)
            return;
        for (std::size_t j = 0; j < view_count; ++j) {
            const auto &view = views[j];
            const auto x = project(a, view), y = project(b, view), z = project(c, view);
            const float area = side(x, y, z);
            if (std::abs(area) < 1e-12f)
                continue;
            const auto lo = cell({std::min({x.x,y.x,z.x}), std::min({x.y,y.y,z.y})}, inverse_pitch);
            const auto hi = cell({std::max({x.x,y.x,z.x}), std::max({x.y,y.y,z.y})}, inverse_pitch);
            const auto bit = std::uint8_t(1u << j);
            for (int column = lo[0]; column <= hi[0]; ++column)
                for (int row = lo[1]; row <= hi[1]; ++row) {
                    const auto [begin, end] = view.cells.equal_range({column, row, 0, 0, 0});
                    for (auto it = begin; it != end; ++it) {
                        const auto index = it->second;
                        if (!(gaps[index] & bit))
                            continue;
                        const auto point = project(samples[index].position, view);
                        if (side(x, y, point) * area >= 0.f && side(y, z, point) * area >= 0.f &&
                            side(z, x, point) * area >= 0.f)
                            gaps[index] &= std::uint8_t(~bit);
                    }
                }
        }
    }
};

struct Coverage {
    const SourceAnalysis &source;
    float mm;
    SurfaceCloud cloud;
    // Maintain uncovered surface weight independently for each layer.
    std::array<std::vector<float>, 4> remaining;
    std::vector<U32> visited;
    U32 stamp{};

    Coverage(const StructuralAnalysis &analysis, float scale, bool blades)
        : source(analysis.source), mm(scale), cloud(coverage_sites(analysis, scale, blades)), visited(cloud.samples.size()) {
        for (auto &layer : remaining)
            layer.assign(cloud.samples.size(), 1.f);
    }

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

float strip_taper(float v) { return smooth((v - .61f) / .39f); }

float optical_half_width(Tier tier, float v, float width) {
    // The blended roots and feathered tips contribute less to optical coverage.
    const bool base = tier == Tier::foundation;
    const float fraction = base ? .48f : .39f;
    const float root = smooth(v / atlas_root_fade);
    const float feather_start = base ? dense_feather_start : .79f;
    const float tip = 1.f - smooth((v - feather_start) / (1.f - feather_start));
    return width * fraction * std::lerp(.25f, 1.f, root) * tip;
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
        const auto component = ctx.analysis.source.faces[source.support.face].component;
        rail.pitch.push_back(coverage.pitch(s.section.pos, source.outward, s.section.lateral, component));
        pigment.push_back(exterior_pigment(ctx, coverage, source, component));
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
            const auto binormal = unit(cross(t, n));
            write_xyz(station.tangent, frame.world_direction(t));
            write_xyz(station.normal, frame.world_direction(unit(cross(binormal, t))));
            write_xyz(station.binormal, frame.world_direction(binormal));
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
            for (const auto &station : stations.subspan(guide.emergence_index)) {
                const auto p = position(station);
                if (p.z < -2.9f && std::abs(p.y) > 1.1f)
                    tail_side[p.y > 0.f] = true;
            }
        }
        std::map<std::tuple<U32, int, int>, U32> groups;
        for (auto &guide : out.motion_guides) {
            const auto stations = std::span(out.motion_points).subspan(guide.first_point, guide.point_count);
            const auto tip = position(stations.back());
            const int side = tip.y > 0.f ? 1 : -1;
            const auto departure = position(stations[guide.emergence_index]);
            const bool follows_plait = std::ranges::any_of(stations, [&](const auto &station) {
                const auto p = position(station);
                return station.braid_section >= 0 && side * p.y > .54f && p.z < -.65f;
            });
            if (braid_side[side > 0] && tip.z < -.73f &&
                (follows_plait || guide.feature_role == AH_CARD_V2_FEATURE_BRAID || (tip.x < -.28f && side * tip.y > .68f && side * departure.y > .72f))) {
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

// Limit only the crown-facing portions of a flow strip. A smoothly fitted
// upper envelope keeps wide tangent-plane edges from breaking the silhouette.
Vec3f fit_crown_row(const SourceAnalysis &src, Vec3f p, float influence, float offset) {
    const auto &head = src.cranial;
    const auto relative = p - head.head_center;
    const float x = relative.x / head.head_radii.x;
    const float y = relative.y / head.head_radii.y;
    const float r2 = x*x + y*y;
    const float dome = head.head_radii.z * std::sqrt(std::max(.04f, 1.f - r2));
    const float roof = head.head_center.z + dome + .046f * head.skull_radius;
    const float excess = std::max(0.f, p.z - roof + offset);
    const float shoulder = .024f * head.skull_radius;
    p.z -= influence * (excess - shoulder * std::log1p(excess / shoulder));
    return p;
}

bool emit_strip(const CardV2Context &ctx, CardV2Geometry &out, const StructuralGuideView &g, const Rail &rail,
                Tier tier, U32 role, U32 key, U32 allowance, Coverage &coverage,
                MotionBuild &motion, std::size_t lane, bool blade, bool plait, bool cheek, bool anchored = false) {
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
    if (anchored) {
        range.flags |= AH_CARD_V2_RANGE_SCULPTED_APEX;
        range.tip_archetype = AH_CARD_V2_TIP_TAPERED;
    }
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
    const float mid_width = designed_width(at_arc(rail, .5f), shape, mm);
    constexpr float tuck_zone = .12f;
    constexpr std::array<float, 4> root_bias{1.20f, 1.52f, 1.79f, 2.f};
    const float root_inset = root_bias[std::size_t(tier)] + .20f * noise(key + 5);
    // Spend rows on curvature as well as length. A long lock with a short
    // tight curl needs more stations in the curl than on its straight shaft.
    std::vector<float> density(rail.arc.size());
    for (std::size_t i = 1; i < density.size(); ++i) {
        const auto &a = rail.samples[i - 1].section;
        const auto &b = rail.samples[i].section;
        const auto t0 = cross(a.normal, a.lateral), t1 = cross(b.normal, b.lateral);
        const float angle = std::acos(std::clamp(dot(t0, t1), -1.f, 1.f));
        density[i] = density[i - 1] + rail.arc[i] - rail.arc[i - 1] + 6.f * mm * angle;
    }
    const auto row_v = [&](U32 i) {
        if (i == 0 || i == count - 1)
            return i ? 1.f : 0.f;
        const float target = density.back() * float(i) / float(count - 1);
        const auto j = std::size_t(std::upper_bound(density.begin(), density.end() - 1, target) - density.begin());
        const float t = (target - density[j - 1]) / (density[j] - density[j - 1]);
        const float u = std::lerp(rail.arc[j - 1], rail.arc[j], t) / rail.arc.back();
        // Keep a measured ring inside the taper even if a sharp fold
        // consumes most of the curvature-weighted stations before the tip.
        return blade ? std::lerp(u, float(i) / float(count - 1), .64f) : u;
    };
    const float last_step = (1.f - row_v(count - 2)) * rail.arc.back();
    const auto &src = coverage.source;
    const auto underlap = card_root_underlap(src, g, mm);
    const float margin = mm * ctx.solve.head_clearance_mm;
    std::vector<CardV2Row> rows(count);
    std::vector<Section> sections;
    sections.reserve(count);
    std::vector<FootprintRow> footprint(count);
    std::vector<CardV2Row> unfitted(count);
    for (U32 i = 0; i < count; ++i) {
        const float v = row_v(i);
        auto section = at_arc(rail, v);
        const float root_weight = 1.f - smooth(v * rail.arc.back() / (19.f * mm));
        section.pos = section.pos + underlap * root_weight;
        sections.push_back(section);
    }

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
                const float taper = std::pow(sat((1.f - v) / (plait ? .18f : .42f)), plait ? .74f : 1.24f);
                const auto cranial = (s.pos - src.cranial.head_center) * (1.f / src.cranial.skull_radius);
                const float near_part = !raised && !plait && !base ?
                    smooth((cranial.z - .60f) / .29f) * (1.f - smooth((std::hypot(cranial.x, cranial.y) - .64f) / .36f)) : 0.f;
                const float root = anchored ? std::lerp(.48f, 1.f, smooth(v / .19f)) :
                    std::lerp(.92f - .25f * near_part, 1.f, smooth(v / .17f));
                const float elongated = smooth((rail.arc.back() / src.cranial.skull_radius - 1.2f) / 1.3f);
                const float roof = smooth(((s.pos.z - src.cranial.head_center.z) / src.cranial.skull_radius - .38f) / .35f);
                const float coverage_width = cheek ? .36f : std::lerp(1.28f, 1.72f, elongated) +
                    .48f * roof + (plait ? .20f : 0.f);
                const float relief = raised ? std::min(1.f, std::max(4.f * mm, s.right - s.left) / local) : 1.f;
                const float observed = std::clamp(s.right - s.left, 3.5f * mm, local);
                const float lock_width = std::lerp(std::min(.58f * local, observed), observed, .66f);
                width = fit[i] * root * taper * (anchored ? lock_width :
                    std::lerp(local, mid_width, .55f) * coverage_width * relief);
                if (i + 2 == count)
                    width = std::min(width, .44f * mid_width * coverage_width * fit[i]);
            }
            const float evidence_center = std::clamp(.20f * (s.left + s.right), -2.5f * mm, 2.5f * mm);
            const float stagger = base ? 0.f : (body ? .10f : .14f) * width * wave * smooth(v / .30f);
            const float center = anchored ? evidence_center * .22f * (1.f - smooth((v - .78f) / .22f)) :
                evidence_center + stagger;
            const float emergence = .5f - .5f * std::cos(.5f * tau * sat(v / tuck_zone));
            const float roll = (base ? .016f : body ? .04f : .065f) * wave * emergence;
            const float lift_wave = (base ? .058f : body ? .18f : fly ? .49f : .28f) * wave * smooth(v);
            const auto head_delta = s.pos - src.cranial.head_center;
            const float skull = src.cranial.skull_radius;
            const float crown = smooth((head_delta.z / skull - .35f) / .30f) *
                                (1.f - smooth((std::hypot(head_delta.x, head_delta.y) / skull - .83f) / .37f));
            if (!blade && !raised) {
                const float fringe = smooth((head_delta.x / skull - .11f) / .45f) *
                    (1.f - smooth((-head_delta.z / skull - .45f) / .48f));
                const float side = std::abs(head_delta.y) / skull;
                const float temple = fringe * smooth((side - .35f) / .22f) * (1.f - smooth((side - .82f) / .28f));
                width *= base ? 1.f + .13f * crown + .22f * fringe + .22f * temple : 1.f + .07f * crown;
            }
            if (!blade && anchored)
                width *= std::lerp(1.f, .09f, smooth((v - .67f) / .33f));
            const float crown_lift = std::lerp(lift + lift_wave, std::clamp(lift + lift_wave, -.25f, .75f), crown);
            const float proud = mm * std::lerp(-root_inset * std::lerp(1.f, .18f, crown), crown_lift, emergence);
            const auto tangent = unit(cross(s.normal, s.lateral));
            const auto centerline = s.pos + s.lateral * center + s.normal * s.front;
            auto &row = rows[i];
            row.color = s.color;
            if (blade) {
                const float tuck = raised ? 0.f : .45f * (1.f - emergence);
                const auto exterior = s.pos + s.lateral * center + s.normal * (raised && !anchored ? s.front : 0.f);
                const float crest = .145f * width;
                const float embed = anchored ? std::lerp(3.1f * mm, -.35f * mm, emergence) :
                    std::lerp(3.5f * mm, (plait ? -1.3f : base ? 1.65f : .55f) * mm, emergence);
                const float outer_lift = anchored ? 0.f : (1.f - crown) * std::clamp(proud, -2.f * mm, 1.f * mm);
                const float end_blend = anchored ? smooth((v - .83f) / .17f) : 0.f;
                const float recess = std::lerp(embed + crest, 0.f, end_blend);
                const float inset = (plait ? 2.7f : 3.f) * mm * (1.f - emergence) * (1.f - .82f * crown);
                const float layer = (base ? -1.4f : body ? -.5f : .25f) * mm;
                const float original = proud - inset + layer;
                const float offset = anchored ? -recess :
                    std::lerp(original, outer_lift - recess, crown * (.34f + .39f * (1.f - emergence)));
                const auto position = cheek && !anchored ? s.pos :
                    tuck_crown_relief(src, exterior + s.normal * offset, mm, tuck);
                anime_diamond_row(row, position, s.lateral, s.normal, width);
                if (!raised && !plait && !src.explicit_head) {
                    const float edge_inset = mm * (anchored ? .7f : base ? 1.7f : 1.25f);
                    for (U32 c = 0; c < columns; ++c)
                        row.position[c] = fit_crown_row(src, row.position[c], crown * (.34f + .51f * (1.f - emergence)),
                            edge_inset * (c == 1 ? .53f : 1.f) + 2.f * mm * (1.f - emergence));
                }
                if (anchored && i + 1 == count)
                    row.position.fill(g.points.back().position);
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
                if (anchored) {
                    const auto fitted = s.pos + s.lateral * dx;
                    const float blend = smooth((v - .79f) / .21f);
                    row.position[c] = row.position[c] * (1.f - blend) + fitted * blend;
                }
            }
            if (!footprint.empty())
                footprint[i] = {centerline, s.lateral, s.outward, optical_half_width(tier, v, width)};
        }

        if (blade && !raised && !plait && !cheek && !src.explicit_head) {
            // Filter angular changes in the fitted rows along the crown rail.
            // Weight by arc spacing so dense stations do not pull the profile
            // toward themselves. Keep the exact terminal weld and lateral order.
            std::ranges::copy(rows, unfitted.begin());
            for (U32 i = 1; i + 2 < count; ++i) {
                const auto p = (sections[i].pos - src.cranial.head_center) * (1.f / src.cranial.skull_radius);
                const float crown = smooth((p.z - .37f) / .42f) *
                    (1.f - smooth((std::hypot(p.x, p.y) - .68f) / .39f));
                const float v = row_v(i), begin = row_v(i - 1), end = row_v(i + 1);
                const float t = (v - begin) / (end - begin);
                for (U32 c = 0; c < columns; ++c) {
                    const auto chord = unfitted[i - 1].position[c] * (1.f - t) + unfitted[i + 1].position[c] * t;
                    rows[i].position[c] = unfitted[i].position[c] + (chord - unfitted[i].position[c]) * (.56f * crown);
                }
            }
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
                        const auto layer = std::size_t(tier);
                        coverage.remaining[layer][index] *= .12f;
                        for (auto i = layer + 1; i < coverage.remaining.size(); ++i)
                            coverage.remaining[i][index] *= .62f;
                    });
                }
                return true;
            }
            for (U32 i = 0; i < count; ++i)
                if (blocked[i]) {
                    if (attempt == 2) {
                        refit[i] = 1;
                    } else if (!anchored || i + 1 != count) {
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
// Assemble surface tracks through consecutive measured plait bands. The
// proximal half remains a Stage 2 rail, including its own scalp route.
std::vector<CardFlowRail> routed_plait_tracks(const CardV2Context &ctx, const Coverage &coverage) {
    const auto &analysis = ctx.analysis;
    const auto &source = analysis.source;
    const auto &graph = analysis.flow.braids;
    const auto &head = source.cranial;
    const float radius = head.skull_radius;
    std::vector<CardFlowRail> result;
    if (graph.sections.empty() || source.explicit_head)
        return result;
    for (const float bank : {-1.f, 1.f}) {
        struct Band {
            Vec3f center{};
            U32 sections{};
            std::vector<const SurfaceSample *> sites;
        };
        std::map<int, Band, std::greater<>> bands;
        const auto on_bank = [&](Vec3f p) {
            const auto q = (p - head.head_center) * (1.f / radius);
            return bank * q.y > .56f && (q.x < -.22f || q.z < -.67f) && q.z < -.24f;
        };
        for (const auto &section : graph.sections)
            if (on_bank(section.center)) {
                auto &band = bands[section.band];
                band.center = band.center + section.center;
                ++band.sections;
            }
        for (const auto &site : coverage.cloud.samples) {
            const auto section = graph.section_by_face[site.ref.face];
            if (section >= 0 && on_bank(graph.sections[section].center))
                bands.at(graph.sections[section].band).sites.push_back(&site);
        }
        std::vector<Band *> stations;
        for (auto &[number, band] : bands) {
            band.center = band.center * (1.f / float(band.sections));
            if (!band.sites.empty())
                stations.push_back(&band);
        }
        std::ranges::sort(stations, [](const auto *a, const auto *b) { return a->center.z > b->center.z; });
        if (stations.size() < 4)
            continue;
        // Continue beyond the classified plait into its scalloped hem.
        // Follow coherent exterior samples in overlapping axial sections.
        std::vector<Band> distal;
        distal.reserve(24);
        auto center = stations.back()->center;
        Vec3f heading = center - stations[stations.size() - 2]->center;
        for (int step = 0; step < 24; ++step) {
            const float descent = .060f * radius;
            const auto lateral_step = Vec3f{heading.x, heading.y, 0.f} * (.48f * descent / std::max(-heading.z, descent));
            const auto predicted = center + lateral_step + Vec3f{0.f, 0.f, -descent};
            Band next;
            Vec3f weighted{};
            float total = 0.f;
            visit_sites(coverage.cloud, predicted, .39f * radius, [&](U32, const SurfaceSample &site, Vec3f d, float d2) {
                if (std::abs(d.z) > .042f * radius || bank * (site.position.y - head.head_center.y) < .54f * radius)
                    return;
                const float weight = 1.f / (.025f + d2 / (radius * radius));
                weighted = weighted + site.position * weight;
                total += weight;
                next.sites.push_back(&site);
            });
            if (next.sites.size() < 6)
                break;
            next.center = weighted * (1.f / total);
            next.center.z = predicted.z;
            const auto advance = next.center - center;
            if (length(advance) > .185f * radius)
                break;
            heading = heading * .40f + advance * .60f;
            center = next.center;
            distal.push_back(std::move(next));
        }
        for (auto &band : distal)
            stations.push_back(&band);
        const auto top = stations.front()->center;
        for (U32 sector = 0; sector < 14; ++sector) {
            const float angle = tau * float(sector) / 14.f;
            const Vec3f radial{std::cos(angle), std::sin(angle), 0.f};
            std::vector<PathSample> suffix;
            for (const auto *band : stations) {
                const SurfaceSample *best = nullptr;
                float score = -std::numeric_limits<float>::infinity();
                for (const auto *site : band->sites) {
                    const auto delta = (site->position - band->center) * (1.f / radius);
                    const float value = dot(delta, radial) - .72f * std::abs(delta.z) -
                        .70f * std::abs(dot(delta, cross(radial, {0.f, 0.f, 1.f}))) +
                        .10f * dot(site->normal, radial);
                    if (value > score) {
                        score = value;
                        best = site;
                    }
                }
                if (best && (suffix.empty() || best->position.z < suffix.back().position.z - .015f * radius))
                    suffix.push_back({best->position, radial, best->ref});
            }
            if (suffix.size() < 4)
                continue;
            auto lane = std::size_t(-1);
            std::size_t prefix = 0;
            float best = .49f * radius;
            for (const auto candidate : ctx.locks.eligible) {
                const auto &points = ctx.locks.lanes[candidate].points;
                if (points.front().position.z < top.z + .42f * radius)
                    continue;
                for (std::size_t i = 2; i < points.size(); ++i) {
                    if (points[i].position.z < suffix.front().position.z + .02f * radius)
                        continue;
                    const float score = length(points[i].position - suffix.front().position) +
                                        .035f * radius * (1.f - dot(points[i].outward, radial));
                    if (score < best) {
                        best = score;
                        prefix = i + 1;
                        lane = candidate;
                    }
                }
            }
            if (lane == std::size_t(-1))
                continue;
            const auto guide = structural_guide(analysis, ctx.locks, lane);
            CardFlowRail rail{};
            rail.lane.feature = analysis.flow.feature_by_face[suffix.front().support.face];
            if (rail.lane.feature < 0)
                continue;
            rail.lane.component = guide.component;
            rail.lane.points.assign(guide.points.begin(), guide.points.begin() + prefix);
            // Smooth the section-to-section sampling jitter, preserving the
            // actual route endpoints and surface provenance at each station.
            const auto measured = suffix;
            for (std::size_t i = 1; i + 1 < suffix.size(); ++i)
                suffix[i].position = measured[i].position * .60f +
                    (measured[i - 1].position + measured[i + 1].position) * .20f;
            rail.lane.points.insert(rail.lane.points.end(), suffix.begin(), suffix.end());
            rail.route = guide.scalp_route;
            if (route_card_rail(analysis, rail)) {
                for (std::size_t i = prefix; i < rail.frames.size(); ++i) {
                    auto &frame = rail.frames[i].frame;
                    const auto normal = unit(radial - frame.tangent * dot(radial, frame.tangent));
                    if (length(normal) > .5f)
                        frame = {normal, unit(cross(frame.tangent, normal)), frame.tangent};
                }
                result.push_back(std::move(rail));
            }
        }
    }
    return result;
}

struct SeedRank {
    float score;
    U32 site;
    bool operator<(const SeedRank &other) const {
        return std::tie(score, site) < std::tie(other.score, other.site);
    }
};
} // namespace

void build_shingled_cards_v2(const CardV2Context &ctx, CardV2Geometry &out, bool blades) {
    const auto &analysis = ctx.analysis;
    const auto &src = analysis.source;
    const float radius = src.cranial.skull_radius;
    const float mm = src.frame.canonical_mm(1);
    Coverage coverage(analysis, mm, blades);
    CrownCoverage crown_coverage(src, coverage.cloud.samples, mm, blades);
    MotionBuild motion{ctx, out, {}};
    const auto field = card_directed_field(analysis, ctx.solve);
    const U32 budget = std::min(ctx.options.triangle_budget, blades ? 16000u : 32000u);
    const U32 target_cards = blades ? budget / 81 : budget / 49;
    const std::array<U32, 4> shares = blades ? std::array<U32, 4>{32, 38, 20, 10} :
        std::array<U32, 4>{45, 31, 16, 8};
    const auto &flow = analysis.flow;
    const auto &potential = analysis.field.distance;
    std::vector<std::vector<FaceId>> raised_faces(flow.raised_stems.size());
    for (FaceId face = 0; face < FaceId(flow.raised_region_by_face.size()); ++face) {
        const auto region = flow.raised_region_by_face[face];
        if (region >= 0 && flow.feature_by_face[face] >= 0 && std::isfinite(potential[face]))
            raised_faces[region].push_back(face);
    }
    struct Seed {
        float priority{}, crown{}, hanging{};
        bool origin{};
        bool rejected{};
        std::optional<CardFlowRail> path;
        std::optional<Rail> rail;
        StructuralLockId lock{invalid_id};
        std::size_t routed_lane{std::size_t(-1)};
        U32 site{};
        std::vector<U32> footprint;
        float continuity{};
        bool measured_cheek{}, measured_plait{}, plait_bank{};
    };
    std::vector<Seed> seeds(coverage.cloud.samples.size());
    for (U32 i = 0; i < seeds.size(); ++i) {
        const auto &site = coverage.cloud.samples[i];
        const auto face = site.ref.face;
        const auto feature = flow.feature_by_face[face];
        if (feature < 0 || !std::isfinite(potential[face]))
            continue;
        auto &seed = seeds[i];
        seed.site = i;
        const auto rel = site.position - src.cranial.head_center;
        const auto &part = src.parting;
        const float bank = part.split() ? std::abs(part.distance(site.position)) :
            std::hypot(site.position.x - part.whorl_center.x, site.position.y - part.whorl_center.y);
        const auto type = flow.features[feature].kind;
        const bool crown = rel.z > .50f * radius && bank < .19f * radius;
        const bool measured_bank = part.split() && crown && bank <= .65f * mm &&
                                   site.position.x >= part.knots.front().x && site.position.x <= part.knots.back().x;
        seed.origin = measured_bank || (potential[face] <= .07f * radius &&
            (crown || type == FeatureKind::braid_lobe || type == FeatureKind::ahoge || rel.z < .60f * radius));
        const bool accent = type != FeatureKind::sheet && type != FeatureKind::posterior;
        const bool braid = !flow.braids.section_by_face.empty() && flow.braids.section_by_face[face] >= 0;
        const float hanging = smooth((-rel.z / radius - .55f) / .90f);
        const float face_framing = smooth((rel.x / radius - .17f) / .32f) * hanging *
                                   smooth((std::abs(rel.y) / radius - .23f) / .28f);
        const float roof = smooth((rel.z / radius - .22f) / .50f) *
            (1.f - smooth((std::hypot(rel.x, rel.y) / radius - .85f) / .50f));
        seed.priority = 1.f + .16f * accent +
                        .67f * (type == FeatureKind::ahoge || type == FeatureKind::cheek_petal) +
                        1.85f * face_framing +
                        .22f * noise(hash32(i ^ ctx.options.seed));
        seed.crown = roof + (measured_bank ? .18f : 0.f);
        // A plait has observed axial stations even at its proximal crossings.
        // Give those stations the same coverage opportunity as the distal curl.
        seed.hanging = braid ? std::max(.92f, 1.08f * hanging) : hanging;
    }

    // Give routed and surface launches the same coverage ledger. Routed lanes
    // retain their complete attachment route and never terminate at a flow cut.
    const U32 first_routed = U32(seeds.size());
    for (const float side : {-1.f, 1.f}) {
        if (flow.braids.sections.empty())
            break;
        auto path = trace_card_cheek(ctx, side);
        if (!path)
            continue;
        U32 witness = first_routed;
        const auto &point = path->lane.points[path->lane.points.size() / 2];
        float best = std::numeric_limits<float>::infinity();
        visit_sites(coverage.cloud, point.position, 14.f * mm, [&](U32 i, const auto &, Vec3f, float d) {
            if (d < best) {
                best = d;
                witness = i;
            }
        });
        if (witness == first_routed)
            continue;
        Seed cheek;
        cheek.site = witness;
        cheek.priority = 20.f;
        cheek.measured_cheek = true;
        cheek.path = std::move(path);
        seeds.push_back(std::move(cheek));
    }
    for (auto &path : routed_plait_tracks(ctx, coverage)) {
        const auto &point = path.lane.points.back();
        U32 witness = first_routed;
        float best = std::numeric_limits<float>::infinity();
        visit_sites(coverage.cloud, point.position, 10.f * mm, [&](U32 i, const auto &, Vec3f, float d) {
            if (d < best) {
                best = d;
                witness = i;
            }
        });
        if (witness == first_routed)
            continue;
        Seed plait;
        plait.site = witness;
        plait.priority = 6.6f;
        plait.hanging = 1.32f;
        plait.continuity = 1.f;
        plait.measured_plait = true;
        plait.plait_bank = point.position.y > src.cranial.head_center.y;
        plait.path = std::move(path);
        seeds.push_back(std::move(plait));
    }
    for (const auto lane : ctx.locks.eligible) {
        const auto guide = structural_guide(analysis, ctx.locks, lane);
        U32 witness = first_routed;
        float distance = 0.f;
        for (const float station : {.64f, .43f, .82f, .22f}) {
            const auto &point = guide.points[std::size_t(station * float(guide.points.size() - 1))];
            visit_sites(coverage.cloud, point.position, 8.f * mm, [&](U32 i, const auto &site, Vec3f, float d) {
                if (seeds[i].priority > 0.f && src.faces[site.ref.face].component == src.faces[point.support.face].component &&
                    dot(site.normal, point.outward) > .45f && (witness == first_routed || d < distance)) {
                    witness = i;
                    distance = d;
                }
            });
            if (witness != first_routed)
                break;
        }
        if (witness == first_routed)
            continue;
        Seed candidate;
        candidate.site = witness;
        candidate.routed_lane = lane;
        candidate.priority = seeds[witness].priority + .44f;
        candidate.crown = seeds[witness].crown;
        candidate.hanging = seeds[witness].hanging;
        std::vector<FootprintRow> profile;
        profile.reserve(guide.points.size());
        float arc = 0.f;
        for (std::size_t i = 0; i < guide.points.size(); ++i) {
            const auto &p = guide.points[i];
            const auto &frame = guide.frames[i].frame;
            profile.push_back({p.position, frame.binormal, p.outward, (blades ? 11.f : 7.f) * mm});
            if (i)
                arc += length(p.position - guide.points[i - 1].position);
        }
        coverage.sweep(profile, guide.component, [&](U32 i) { candidate.footprint.push_back(i); });
        const auto begin = (guide.points.front().position - src.cranial.head_center) * (1.f / radius);
        const auto end = (guide.points.back().position - src.cranial.head_center) * (1.f / radius);
        candidate.continuity = smooth((begin.z - end.z - .60f) / 1.10f) * smooth((arc / radius - .65f) / 1.2f);
        if (!blades && candidate.continuity < .32f)
            candidate.footprint.clear();
        if (guide.feature == FeatureKind::cheek_petal || guide.feature == FeatureKind::decorative_curl ||
            guide.feature == FeatureKind::ahoge)
            candidate.priority += 1.6f;
        const auto tip = (guide.points.back().position - src.cranial.head_center) * (1.f / radius);
        const auto root = (guide.points.front().position - src.cranial.head_center) * (1.f / radius);
        if (!flow.braids.sections.empty() && tip.x > .14f && tip.z < -.88f &&
            std::abs(tip.y) > .13f && root.z - tip.z > .40f)
            candidate.priority += 1.4f;
        if (guide.feature == FeatureKind::braid_lobe || (tip.z < -1.45f && std::abs(tip.y) > .67f))
            candidate.hanging = std::max(candidate.hanging, 1.32f);
        seeds.push_back(std::move(candidate));
    }

    const auto is_cheek = [&](const StructuralGuideView &guide) {
        const auto tip = (guide.points.back().position - src.cranial.head_center) * (1.f / radius);
        const auto root = (guide.points.front().position - src.cranial.head_center) * (1.f / radius);
        return !flow.braids.sections.empty() && tip.x > .14f && tip.z < -.88f &&
               std::abs(tip.y) > .13f && root.z - tip.z > .40f;
    };
    std::array<bool, 2> cheek_covered{};
    const auto used = [&] { return U32(out.indices.size() / 3); };
    const auto tips = sculpted_card_tips(analysis, field);
    const U32 tip_budget = budget * (blades ? 17u : 13u) / 100u;
    const U32 lobe_budget = blades ? tip_budget / 3u : 0u;
    const auto emit_tip = [&](std::size_t index, U32 ceiling) {
        const auto &tip = tips[index];
        const auto region = flow.raised_region_by_face.empty() ? invalid_id : flow.raised_region_by_face[tip.apex.face];
        const auto faces = region < 0 ? std::span<const FaceId>{} : std::span<const FaceId>(raised_faces[region]);
        auto path = trace_sculpted_card_tip(analysis, field, tip, faces);
        if (!path)
            return;
        const auto lock = StructuralLockId(out.motion_guides.size());
        auto guide = path->view(analysis, lock);
        auto rail = prepare_rail(ctx, guide, coverage);
        if (!(rail.arc.back() > 0.f))
            return;
        guide.hem = &rail.local_hem;
        const bool plait = tip.braid_lobe || guide.feature == FeatureKind::braid_lobe;
        if (plait) {
            guide.feature = FeatureKind::braid_lobe;
            guide.updo_region = MTG_UPDO_PLAIT;
        }
        const auto key = hash32(U32(index) ^ ctx.options.seed);
        const auto allowance = std::min(ceiling - used(), blades ? (plait ? 94u : 118u) : 64u);
        emit_strip(ctx, out, guide, rail, Tier::body, AH_CARD_LAYER_BODY, key, allowance, coverage, motion,
                   seeds.size() + index, blades, plait, is_cheek(guide), true);
    };
    const auto emit_tips = [&] {
        const U32 start = used();
        if (lobe_budget)
            for (std::size_t i = 0; i < tips.size() && used() + 38u <= start + lobe_budget; ++i)
                if (tips[i].braid_lobe)
                    emit_tip(i, start + lobe_budget);
        for (std::size_t i = 0; i < tips.size() && used() + (blades ? 38u : 24u) <= start + tip_budget; ++i)
            if (!lobe_budget || !tips[i].braid_lobe)
                emit_tip(i, start + tip_budget);
    };
    if (!blades)
        emit_tips();
    U32 coverage_budget = budget - used();
    U32 anchored_cards = U32(out.cards.size());
    for (std::size_t layer = 0; layer < shares.size(); ++layer) {
        if (blades && layer == 2) {
            const auto before = out.cards.size();
            emit_tips();
            anchored_cards = U32(out.cards.size() - before);
            coverage_budget = budget - used();
        }
        const U32 nominal = target_cards * shares[layer] / 100;
        const U32 quota = !blades ? (target_cards - std::min(anchored_cards, target_cards / 2)) * shares[layer] / 100 :
            layer < 2 ? nominal : nominal - std::min(nominal / 2, anchored_cards * shares[layer] / 30);
        const U32 ceiling = layer + 1 == shares.size() ? budget :
            used() + coverage_budget * shares[layer] / (blades && layer == 2 ? 30u : 100u);
        U32 emitted = 0;
        std::array<U32, 2> emitted_plaits{};
        auto score = [&](U32 i, bool origins) {
            const auto &seed = seeds[i];
            constexpr std::array<float, 4> roof_weight{4.0f, 2.1f, 1.5f, 2.5f};
            constexpr std::array<float, 4> limb_weight{.6f, 3.8f, 3.0f, 1.0f};
            float remaining = coverage.remaining[layer][seed.site];
            if (!seed.footprint.empty()) {
                float gain = 0.f;
                for (const auto j : seed.footprint)
                    gain += coverage.remaining[layer][j];
                remaining = .12f * remaining + .88f * gain / float(seed.footprint.size());
                remaining *= 1.f + 2.3f * seed.continuity * seed.hanging;
            }
            const float plait_deficit = blades && seed.measured_plait && layer <= 1
                ? 9.f / (1.f + .14f * float(emitted_plaits[seed.plait_bank])) : 0.f;
            const float crown_gap = crown_coverage.deficit(seed.site) *
                (blades && layer == 1 && !flow.braids.sections.empty() ? .42f : 1.f);
            return remaining *
                   (seed.priority + plait_deficit + roof_weight[layer] * seed.crown + limb_weight[layer] * seed.hanging +
                    2.25f * crown_gap) *
                   (origins && seed.origin ? 2.f : 1.f) +
                   (i < first_routed ? (layer == 1 ? 2.f : layer == 3 && blades ? 9.f : 5.f) *
                       crown_gap : 0.f);
        };
        // Origin launches are given a portion of the foundation allocation.
        // Each remaining slot starts at the highest uncovered surface witness.
        for (const auto pass : {0, 1, 2}) {
            const bool origins = pass == 0;
            const bool routed = pass == 1;
            if (origins && layer != 0)
                continue;
            const U32 stop = origins ? quota / 3 : routed ? (layer == 3 && blades ? quota / 4 : quota * 3 / 4) : quota;
            std::priority_queue<SeedRank> queue;
            for (U32 i = 0; i < seeds.size(); ++i)
                if (seeds[i].priority > 0.f && (routed ? i >= first_routed : i < first_routed) &&
                    (!origins || seeds[i].origin))
                    queue.push({score(i, origins), i});
            while (emitted < stop && !queue.empty() && ceiling - used() >= (blades ? 38u : 24u)) {
                auto rank = queue.top();
                queue.pop();
                auto &seed = seeds[rank.site];
                if (seed.rejected)
                    continue;
                const U32 site_index = seed.site;
                rank.score = score(rank.site, origins);
                if (rank.score <= 0.f)
                    continue;
                if (!queue.empty() && rank < queue.top()) {
                    queue.push(rank);
                    continue;
                }
                if (!routed && !seed.path) {
                    const auto ref = coverage.cloud.samples[site_index].ref;
                    const auto region = flow.raised_region_by_face.empty() ? invalid_id : flow.raised_region_by_face[ref.face];
                    const auto faces = region < 0 ? std::span<const FaceId>{} : std::span<const FaceId>(raised_faces[region]);
                    seed.path = trace_card_flow(analysis, field, ref, origins, faces);
                    if (!seed.path) {
                        seed.rejected = !origins;
                        continue;
                    }
                }
                const auto lock = seed.lock < 0 ? StructuralLockId(out.motion_guides.size()) : seed.lock;
                auto guide = seed.path ? seed.path->view(analysis, lock) : structural_guide(analysis, ctx.locks, seed.routed_lane);
                guide.structural_lock_id = lock;
                if (!seed.rail)
                    seed.rail = prepare_rail(ctx, guide, coverage);
                if (!(seed.rail->arc.back() > 0.f)) {
                    seed.rejected = true;
                    continue;
                }
                guide.hem = &seed.rail->local_hem;
                const auto &braids = flow.braids.section_by_face;
                const bool plait = seed.measured_plait || guide.feature == FeatureKind::braid_lobe || (!braids.empty() &&
                    std::ranges::any_of(guide.points, [&](const auto &p) { return braids[p.support.face] >= 0; }));
                const bool cheek = seed.measured_cheek || (!plait && is_cheek(guide) &&
                    (guide.feature == FeatureKind::cheek_petal || guide.feature == FeatureKind::decorative_curl));
                const auto bank = guide.points.back().position.y > src.cranial.head_center.y;
                if (seed.measured_cheek && cheek_covered[bank])
                    continue;
                const auto role = layer == 0 ? (emitted % 3 == 0 ? AH_CARD_LAYER_LINING : AH_CARD_LAYER_BASE) :
                                  layer == 1 ? AH_CARD_LAYER_BODY : AH_CARD_LAYER_BREAKUP;
                const U32 remaining = ceiling - used();
                const U32 left = quota - emitted;
                const U32 minimum = blades ? 38u : 24u;
                const U32 reserve = minimum * std::min(left - 1, remaining / minimum - 1);
                const U32 allowance = std::min(remaining - reserve, remaining / left +
                    ((routed && seed.continuity > .55f) || cheek ? (blades ? 46u : 18u) : 0u));
                const auto first = out.indices.size();
                if (seed.measured_plait) {
                    guide.feature = FeatureKind::braid_lobe;
                    guide.updo_region = MTG_UPDO_PLAIT;
                }
                if (emit_strip(ctx, out, guide, *seed.rail, Tier(layer), role, hash32(rank.site ^ ctx.options.seed ^ U32(layer)),
                               allowance, coverage, motion, rank.site, blades, plait, cheek)) {
                    if (seed.measured_cheek)
                        cheek_covered[bank] = true;
                    if (seed.measured_plait)
                        ++emitted_plaits[seed.plait_bank];
                    seed.lock = lock;
                    for (auto j = first; j < out.indices.size(); j += 3) {
                        const auto point = [&](std::size_t k) {
                            const auto &p = out.vertices[out.indices[k]].position;
                            return src.frame.canonical_position({p[0], p[1], p[2]});
                        };
                        crown_coverage.cover(point(j), point(j + 1), point(j + 2),
                                             src.cranial.head_center.z + .26f * radius);
                    }
                    // A successful launch consumes the local seed cell even
                    // if the emitted shingle is narrower than its witness.
                    const auto &site = coverage.cloud.samples[site_index];
                    visit_sites(coverage.cloud, site.position, 8.f * mm,
                        [&](U32 index, const auto &adjacent, Vec3f, float) {
                            if (src.faces[adjacent.ref.face].component == src.faces[site.ref.face].component &&
                                dot(site.normal, adjacent.normal) > .55f)
                                coverage.remaining[layer][index] *= .24f;
                        });
                    coverage.remaining[layer][site_index] = 0.f;
                    ++emitted;
                }
            }
        }
    }
    motion.finish();
}

void build_realistic_cards_v2(const CardV2Context &ctx, CardV2Geometry &out) {
    build_shingled_cards_v2(ctx, out, false);
}
} // namespace mtg
#endif
