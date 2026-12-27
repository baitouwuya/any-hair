#if !defined(__EMSCRIPTEN__) || defined(MTG_BUILD_CARDS_V2)
#include "card_v2_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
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
Vec3f ribbon_perpendicular(Vec3f tangent, Vec3f normal) {
    auto p = normal - tangent * dot(tangent, normal);
    if (length(p) < 1e-5f)
        p = cross(tangent, std::abs(tangent.z) < .8f ? Vec3f{0, 0, 1} : Vec3f{1, 0, 0});
    return unit(p);
}

// Lock frames are a transported section, not independent face normals. A
// low-gain outward correction keeps the ribbon on the measured shell while
// Bishop transport prevents the alternating 180-degree roll seen on braid
// helices and closed bun loops.
void stabilize_ribbon_frames(ParsedRibbonLock &lock) {
    auto &spine = lock.spine_pts;
    if (spine.size() < 2)
        return;
    const auto tangent_at = [&](std::size_t i) {
        if (!i) return unit(spine[1].position - spine[0].position);
        if (i + 1 == spine.size()) return unit(spine[i].position - spine[i - 1].position);
        return unit(spine[i + 1].position - spine[i - 1].position);
    };
    auto t = tangent_at(0);
    auto n = ribbon_perpendicular(t, spine.front().normal);
    auto b = unit(cross(t, n));
    n = unit(cross(b, t));
    spine.front().tangent = t;
    spine.front().normal = n;
    spine.front().binormal = b;
    for (std::size_t i = 1; i < spine.size(); ++i) {
        t = tangent_at(i);
        const auto carried = transport_section(spine[i - 1].normal, spine[i - 1].tangent, t);
        auto surface = ribbon_perpendicular(t, spine[i].normal);
        if (dot(surface, carried) < 0.f)
            surface = surface * -1.f;
        n = unit(carried * .84f + surface * .16f);
        b = unit(cross(t, n));
        n = unit(cross(b, t));
        if (dot(n, spine[i - 1].normal) < 0.f) {
            n = n * -1.f;
            b = b * -1.f;
        }
        spine[i].tangent = t;
        spine[i].normal = n;
        spine[i].binormal = b;
    }
}
std::uint8_t unorm(float x) { return std::uint8_t(sat(x) * 255.f + .5f); }

enum class Bundle { dense, body, hero, stray };
struct TileSpec {
    int x0, x1, y0, y1; // Exclusive ends; 2-row 4:1 hair-lock sheet for n >= 8.
    int gx, gy;
    Bundle bundle;
    U32 roles, density;
    float rank; // Within the density band, dense to sparse.
};
TileSpec tile_spec(const CardV2Options &o, U32 i) {
    const U32 n = o.tile_count;
    if (!n || n > AH_CARDS_V2_MAX_TILES || i >= n)
        throw SolveError(MTG_INTERNAL_ERROR, "Invalid realistic tile domain");
    // Use 2 rows for >= 8 tiles so a 16-tile 2K atlas gets 256x1024 (1:4) locks
    // instead of 128x2048 (1:16) razor-thin barcode strips.
    const U32 rows = n >= 8u ? 2u : 1u;
    const U32 cols = (n + rows - 1u) / rows;
    const U32 row = i / cols;
    const U32 col = i % cols;
    const U32 row_cols = (row + 1u == rows) ? std::max(1u, n - row * cols) : cols;
    const int x0 = int(col * o.atlas_width / row_cols);
    const int x1 = int((col + 1u) * o.atlas_width / row_cols);
    const int y0 = int(row * o.atlas_height / rows);
    const int y1 = int((row + 1u) * o.atlas_height / rows);
    const int tw = x1 - x0, th = y1 - y0;
    const int gx = std::clamp(tw / 32, 2, 8);
    const int gy = std::clamp(th / 64, 3, 10);
    TileSpec t{x0,
               x1,
               y0,
               y1,
               std::min(gx, tw / 8),
               std::min(gy, th / 8),
               Bundle::dense,
               AH_CARD_V2_TILE_BASE | AH_CARD_V2_TILE_LINING,
               AH_CARD_V2_DENSITY_DENSE,
               0.f};
    const U32 dense = std::max(1u, n * 3u / 10u);
    const U32 stray = n == 1u ? 0u : std::max(1u, (n + 2u) / 4u);
    const U32 hero = n < 4u ? 0u : std::max(1u, n / 5u);
    const U32 hero_start = n - stray - hero;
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
    if (n <= 2u && i == 0u)
        t.roles |= AH_CARD_V2_TILE_BODY;
    if (n == 1u)
        t.roles |= AH_CARD_V2_TILE_BREAKUP;
    if (n == 3u && t.bundle == Bundle::body)
        t.roles |= AH_CARD_V2_TILE_BREAKUP;
    t.rank = end - first > 1u ? float(i - first) / float(end - first - 1u) : .5f;
    return t;
}

constexpr float atlas_root_fade = .060f;
constexpr float dense_feather_start = .72f;

struct Clump {
    float root_x;     // Sub-clump anchor in [0.12..0.88]
    float tip_x;      // Converged pointed tip position in [0.12..0.88]
    float width;      // Sub-clump half-width in normalized tile U
    float sway_amp;   // Organic S-wave sway amplitude
    float sway_freq;  // Organic S-wave frequency (cycles along lock)
    float sway_phase; // Phase offset
    float start;      // Root emergence V
    float end;        // Pointed tip termination V
    float pinch_v;    // V where fibers begin converging into the pointed tip
    float depth_bias; // Subtle back-to-front clump ordering
};

struct Fiber {
    int clump;
    float local_u;      // Position inside clump [-1..1]
    float cross_drift;  // Gentle cross-clump weaving drift for organic breakup
    float wave_amp;     // Micro strand wave amplitude
    float wave_freq;    // Micro strand wave frequency
    float wave_phase;   // Micro strand phase
    float frizz_amp;    // Fine high-frequency organic texture
    float frizz_freq;
    float start;        // Fiber root V
    float end;          // Fiber tip V
    float radius;       // Core half-width in normalized U (or ref pixels for stray)
    float id;           // Stable unique strand ID in (0..1)
    float shade;        // Per-strand melanin / value variation
    float depth;        // Depth layer [0..1], sorted back-to-front
    bool undercoat;     // Soft deeper base-fill ribbon inside dense/body clumps
    bool crossing;      // Delicate crossover strand bridging sub-clumps
};

std::vector<Clump> clumps_for(const TileSpec &t, U32 key, int count) {
    const bool dense = t.bundle == Bundle::dense;
    const bool body = t.bundle == Bundle::body;
    const bool hero = t.bundle == Bundle::hero;
    const bool stray = t.bundle == Bundle::stray;
    std::vector<Clump> out;
    out.reserve(std::size_t(count));
    const float global_sway_sign = (hash32(key ^ 0x51u) & 1u) ? 1.f : -1.f;
    const float global_phase = tau * noise(key ^ 0x93u);
    for (int c = 0; c < count; ++c) {
        const U32 k = hash32(key ^ U32(c * 97 + 211));
        const float slot = (float(c) + .5f) / float(count);
        const float jitter = (noise(k + 1u) - .5f) * (dense ? .08f : body ? .11f : .14f);
        const float span_lo = dense ? .15f : body ? .18f : hero ? .20f : .18f;
        const float span_hi = 1.f - span_lo;
        const float root_x = std::clamp(std::lerp(span_lo, span_hi, slot) + jitter, .14f, .86f);
        // Each sub-lock converges to its own point. The geometric sweep
        // supplies the larger taper of the parent blade.
        const float center_pull = dense ? .18f : body ? .32f : hero ? .24f : .08f;
        const float tip_jitter = (noise(k + 2u) - .5f) * (stray ? .24f : .15f);
        const float tip_x = std::clamp(std::lerp(root_x, .5f, center_pull) + tip_jitter, .14f, .86f);
        const float base_w = dense ? (.52f / float(count) + .050f)
                             : body ? (.40f / float(count) + .030f)
                             : hero ? (.26f / float(count) + .020f)
                                    : .11f;
        const float width = base_w * std::lerp(.86f, 1.20f, noise(k + 3u));
        const float sway_amp = global_sway_sign *
                               (dense ? std::lerp(.012f, .028f, noise(k + 4u))
                                      : body ? std::lerp(.020f, .044f, noise(k + 4u))
                                      : hero ? std::lerp(.028f, .058f, noise(k + 4u))
                                             : std::lerp(.042f, .085f, noise(k + 4u)));
        const float sway_freq = std::lerp(.65f, 1.30f, noise(k + 5u));
        const float sway_phase = global_phase + (noise(k + 6u) - .5f) * 1.15f;
        // Staggered organic tip lengths: outer clumps slightly shorter for graceful feathered silhouette
        // without erasing curled hair ends.
        const float edge_dist = std::abs(2.f * slot - 1.f);
        const float end_max = dense ? .992f : body ? .988f : hero ? .982f : .976f;
        const float end_drop = (dense ? .055f : body ? .095f : hero ? .13f : .10f) * edge_dist * edge_dist +
                               (dense ? .045f : .075f) * noise(k + 7u);
        const float end = std::clamp(end_max - end_drop, .78f, .994f);
        const float pinch_v = dense ? std::lerp(.70f, .84f, noise(k + 8u))
                              : body ? std::lerp(.64f, .78f, noise(k + 8u))
                              : hero ? std::lerp(.56f, .72f, noise(k + 8u))
                                     : .76f;
        const float start = (dense ? .001f : .004f) + (dense ? .014f : .026f) * edge_dist * edge_dist +
                            (dense ? .008f : .016f) * noise(k + 9u);
        out.push_back({root_x, tip_x, width, sway_amp, sway_freq, sway_phase, start, end, pinch_v,
                       noise(k + 10u)});
    }
    return out;
}

std::vector<Fiber> fibers_for(const TileSpec &t, U32 key, std::span<const Clump> clumps, int count) {
    const bool dense = t.bundle == Bundle::dense;
    const bool body = t.bundle == Bundle::body;
    const bool hero = t.bundle == Bundle::hero;
    const bool stray = t.bundle == Bundle::stray;
    const int groups = int(clumps.size());
    std::vector<Fiber> result;
    result.reserve(std::size_t(count) + 64u);

    // Soft deeper undercoat strands on dense foundation and inner core of body clumps
    // so roots/crowns never look moth-eaten while outer edges and hero/stray tiers stay airy.
    if (dense || body) {
        for (int c = 0; c < groups; ++c) {
            const auto &cl = clumps[std::size_t(c)];
            const int fill_per_clump = dense ? (10 + int(hash32(key ^ U32(c * 173 + 907)) % 5u))
                                             : (5 + int(hash32(key ^ U32(c * 173 + 907)) % 3u));
            for (int j = 0; j < fill_per_clump; ++j) {
                const U32 k = hash32(key ^ U32(c * 131 + j * 17 + 901));
                const float u_lin = ((float(j) + .20f + .60f * noise(k)) / float(fill_per_clump)) * 2.f - 1.f;
                const float local_u = u_lin * (dense ? .86f : .68f);
                const float edge2 = local_u * local_u;
                const float start = std::clamp(cl.start + (dense ? .018f : .028f) * edge2 + .015f * noise(k + 1u), 0.f, .10f);
                const float end = std::clamp(cl.end - (dense ? .14f : .18f) * edge2 - .08f * noise(k + 2u), .58f, cl.end - .04f);
                const float rad = (dense ? .068f : .050f) * cl.width * std::lerp(.82f, 1.18f, noise(k + 3u));
                result.push_back({c,
                                  local_u,
                                  0.f,
                                  .005f * noise(k + 4u),
                                  std::lerp(.8f, 1.5f, noise(k + 5u)),
                                  tau * noise(k + 6u),
                                  .002f * noise(k + 7u),
                                  std::lerp(2.5f, 4.5f, noise(k + 8u)),
                                  start,
                                  end,
                                  rad,
                                  noise(k + 9u),
                                  std::lerp(-.20f, -.05f, noise(k + 10u)),
                                  std::lerp(.04f, .20f, noise(k + 11u)),
                                  true,
                                  false});
            }
        }
    }

    for (int i = 0; i < count; ++i) {
        const U32 k = hash32(key + U32(i * 37 + 19));
        const int c = i % groups;
        const auto &cl = clumps[std::size_t(c)];
        const int rank_in_c = i / groups;
        const int per_c = std::max(1, (count + groups - 1) / groups);
        const float lane = (float(rank_in_c) + .16f + .68f * noise(k + 1u)) / float(per_c);
        const float u_raw = lane * 2.f - 1.f;
        const float local_u = std::copysign(std::pow(std::abs(u_raw), .90f), u_raw) * (stray ? .78f : 1.06f);
        const float edge2 = std::min(1.f, local_u * local_u);
        const bool crossing = !stray && (noise(k + 14u) < (dense ? .07f : body ? .12f : .16f));
        const float cross_drift = crossing ? ((noise(k + 15u) - .5f) * (dense ? .20f : .28f)) : 0.f;
        const float wave_amp = (dense ? .007f : body ? .013f : hero ? .020f : .042f) *
                               std::lerp(.42f, 1.15f, noise(k + 2u));
        const float wave_freq = std::lerp(.85f, 2.15f, noise(k + 3u));
        const float wave_phase = tau * noise(k + 4u);
        const float frizz_amp = (dense ? .0022f : body ? .0038f : hero ? .0055f : .009f) * noise(k + 5u);
        const float frizz_freq = std::lerp(3.2f, 6.8f, noise(k + 6u));
        // Staggered feathered roots (no horizontal ruler cutoff) and rich tapered tips!
        const float start = std::clamp(cl.start + (dense ? .020f : .032f) * edge2 + (dense ? .018f : .032f) * noise(k + 7u),
                                       0.f, .12f);
        const float long_wisp = noise(k + 13u) > .78f ? .06f : 0.f;
        const float end = std::clamp(cl.end - (dense ? .085f : body ? .115f : hero ? .135f : .075f) * edge2 -
                                         (stray ? .09f : .10f) * noise(k + 8u) + long_wisp,
                                     start + .46f, .995f);
        const float r_jit = noise(k + 9u);
        // Silky individual hair fibers with lush body coverage and airy feathered breakup on hero/stray.
        const float radius = stray ? std::lerp(.95f, 1.55f, r_jit)
                                   : (dense ? .0064f : body ? .0048f : .0042f) * std::lerp(.70f, 1.32f, r_jit);
        const int id_idx = i / 2 + (i % 2) * ((count + 1) / 2);
        const float depth = crossing ? std::lerp(.76f, .99f, noise(k + 11u))
                                     : std::clamp(.20f + .66f * noise(k + 11u) + .14f * cl.depth_bias, .16f, .98f);
        const float shade = std::lerp(-.15f, .11f, noise(k + 12u)) + (crossing ? .04f : 0.f);
        result.push_back({c,
                          local_u,
                          cross_drift,
                          wave_amp,
                          wave_freq,
                          wave_phase,
                          frizz_amp,
                          frizz_freq,
                          start,
                          end,
                          radius,
                          (float(id_idx) + .5f) / float(count),
                          shade,
                          depth,
                          false,
                          crossing});
    }
    // Sort back-to-front so foreground strands cleanly layer over background strands.
    std::stable_sort(result.begin(), result.end(), [](const Fiber &a, const Fiber &b) {
        return a.depth < b.depth;
    });
    return result;
}

using Rgba = std::array<std::uint8_t, 4>;
struct Pixel {
    float alpha{};
    float premul_tone{};
    float premul_nx{};
    float premul_ny{};
    float premul_nz{};
    float premul_flow{};
    float premul_depth{};
    float id{};
    float id_weight{};
};

void write_pixel(CardV2Storage &s, std::size_t off, int plane, Rgba value) {
    if (!s.pixels[plane].empty())
        std::copy(value.begin(), value.end(), s.pixels[plane].data() + off);
}

// Distance-limited edge dilation:
// - Plane 0 (Albedo RGB): dilate outward to prevent dark halos during mipmapping/filtering.
// - Plane 1 (Normal+Flow): dilate 3px near strand edges, then smoothly relax to neutral flat
//   tangent normal (128, 128, 255) & vertical flow so empty atlas regions stay clean & mipmap-safe!
// - Plane 2 (Data ID/V/Depth): dilate RGB 4px around strands.
void dilate(CardV2Storage &s, const TileSpec &t, int stride, const std::vector<std::uint8_t> &occupied) {
    const int w = t.x1 - t.x0, h = t.y1 - t.y0;
    const auto offset = [&](int x, int y) { return (std::size_t(t.y0 + y) * stride + t.x0 + x) * 4u; };
    const int kInf = 1000000;
    std::vector<int> dist(std::size_t(w) * h, kInf);
    std::vector<int> src_x(std::size_t(w) * h, -1);
    std::vector<int> src_y(std::size_t(w) * h, -1);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t idx = std::size_t(y) * w + x;
            if (occupied[idx]) {
                dist[idx] = 0;
                src_x[idx] = x;
                src_y[idx] = y;
            }
        }
    }
    // 2-pass Chamfer L1 distance transform (fast O(w*h), exact isotropic edge bleed)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t idx = std::size_t(y) * w + x;
            if (dist[idx] == 0)
                continue;
            if (x > 0 && dist[idx - 1] + 1 < dist[idx]) {
                dist[idx] = dist[idx - 1] + 1;
                src_x[idx] = src_x[idx - 1];
                src_y[idx] = src_y[idx - 1];
            }
            if (y > 0 && dist[idx - w] + 1 < dist[idx]) {
                dist[idx] = dist[idx - w] + 1;
                src_x[idx] = src_x[idx - w];
                src_y[idx] = src_y[idx - w];
            }
        }
    }
    for (int y = h - 1; y >= 0; --y) {
        for (int x = w - 1; x >= 0; --x) {
            const std::size_t idx = std::size_t(y) * w + x;
            if (dist[idx] == 0)
                continue;
            if (x + 1 < w && dist[idx + 1] + 1 < dist[idx]) {
                dist[idx] = dist[idx + 1] + 1;
                src_x[idx] = src_x[idx + 1];
                src_y[idx] = src_y[idx + 1];
            }
            if (y + 1 < h && dist[idx + w] + 1 < dist[idx]) {
                dist[idx] = dist[idx + w] + 1;
                src_x[idx] = src_x[idx + w];
                src_y[idx] = src_y[idx + w];
            }
        }
    }

    const int max_albedo_pad = std::max(8, w / 8);
    const int normal_hold = 3;
    const int normal_fade = 6;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t idx = std::size_t(y) * w + x;
            const int d = dist[idx];
            if (d == 0 || src_x[idx] < 0)
                continue;
            const auto src = offset(src_x[idx], src_y[idx]);
            const auto dst = offset(x, y);
            // Plane 0: Albedo RGB dilation (keep transparent pixels warm/mid-gray beyond pad, never black)
            if (!s.pixels[0].empty()) {
                auto *p0 = s.pixels[0].data();
                const float fade = d <= 4 ? 0.f : sat(float(d - 4) / float(max_albedo_pad));
                for (int c = 0; c < 3; ++c) {
                    const float v = std::lerp(float(p0[src + c]), 184.f, fade * .35f);
                    p0[dst + c] = std::uint8_t(std::clamp(v + .5f, 0.f, 255.f));
                }
            }
            // Keep normal and flow bleed for three pixels, then return to the flat default.
            if (!s.pixels[1].empty()) {
                auto *p1 = s.pixels[1].data();
                if (d <= normal_hold) {
                    std::copy_n(p1 + src, 4, p1 + dst);
                } else if (d < normal_hold + normal_fade) {
                    const float t_relax = smooth(float(d - normal_hold) / float(normal_fade));
                    const float nx = std::lerp(float(p1[src + 0]) / 255.f * 2.f - 1.f, 0.f, t_relax);
                    const float ny = std::lerp(float(p1[src + 1]) / 255.f * 2.f - 1.f, 0.f, t_relax);
                    const float nz = std::lerp(float(p1[src + 2]) / 255.f * 2.f - 1.f, 1.f, t_relax);
                    const auto n = unit(Vec3f{nx, ny, std::max(.1f, nz)});
                    p1[dst + 0] = unorm(.5f + .5f * n.x);
                    p1[dst + 1] = unorm(.5f + .5f * n.y);
                    p1[dst + 2] = unorm(.5f + .5f * n.z);
                    p1[dst + 3] = unorm(std::lerp(float(p1[src + 3]) / 255.f, .25f, t_relax));
                } else {
                    p1[dst + 0] = 128;
                    p1[dst + 1] = 128;
                    p1[dst + 2] = 255;
                    p1[dst + 3] = 64; // atan2(1, 0) / (2*pi) = 0.25
                }
            }
            // Plane 2: Data RGB edge bleed (preserve alpha = 0)
            if (!s.pixels[2].empty() && d <= 6) {
                auto *p2 = s.pixels[2].data();
                std::copy_n(p2 + src, 3, p2 + dst);
            }
        }
    }
}

// The coverage planner samples the same fiber rasterizer at sparse V stations.
// It needs neither full-resolution planes nor any of the RGB dilation work.
void paint_tile(const CardV2Options &o, CardV2Storage &s, U32 i, std::span<float> profile = {}, int bins = 0) {
    const auto t = tile_spec(o, i);
    const bool dense = t.bundle == Bundle::dense;
    const bool body = t.bundle == Bundle::body;
    const bool hero = t.bundle == Bundle::hero;
    const bool stray = t.bundle == Bundle::stray;
    const U32 key = hash32(o.seed ^ (i * 0x9e3779b9u));

    // Keep the atlas tiers clearly ordered (dense > body > hero > stray) while
    // giving roots, body locks, and curled tips enough solid hair body so silhouettes
    // never look moth-eaten or patchy.
    const int high = dense ? 235 : body ? 155 : hero ? 68 : 9;
    const int low = dense ? 195 : body ? 115 : hero ? 44 : 5;
    const int count = int(std::lround(std::lerp(float(high), float(low), t.rank)));
    // Deliberate archetype variety across tiles (2-4 layered silky locks with wispy gaps)
    const int groups = dense ? (2 + int(i % 3u))
                       : body ? (2 + int(i % 3u))
                       : hero ? (2 + int(i % 2u))
                              : std::min(count, 4);
    const auto clumps = clumps_for(t, key, groups);
    const auto fibers = fibers_for(t, key, clumps, count);

    const int w = t.x1 - t.x0, h = t.y1 - t.y0;
    const int uw = std::max(1, w - 2 * t.gx - 1), vh = std::max(1, h - 2 * t.gy - 1);
    const bool opaque = o.material == AH_CARD_MATERIAL_OPAQUE_GRADIENT;
    // Reference scale normalized to a 256px-wide tile at 2048x2048 atlas.
    const float ref_px = float(uw) / 240.f;
    const float slope_scale = (float(uw) / float(o.atlas_width)) / (float(vh) / float(o.atlas_height));

    const bool sampling = !profile.empty();
    const int scanlines = sampling ? int(profile.size()) / bins : h;
    std::vector<std::uint8_t> occupied(sampling ? 0 : static_cast<std::size_t>(w) * h, 0);
    // Normalize each tile separately so changing the mix of lock densities
    // cannot change the groom's pigment. Keep straight, linear values until
    // the covered mean is known. Opacity-only and data-only passes skip this.
    const bool albedo = !sampling && !s.pixels[0].empty();
    std::vector<float> modulation(albedo ? occupied.size() : 0, -INFINITY);
    double energy = 0., square = 0., coverage = 0.;
    std::vector<Pixel> row(static_cast<std::size_t>(w));
    std::vector<float> weights(bins);

    for (int scan = 0; scan < scanlines; ++scan) {
        const int y = sampling ? t.gy + int(std::lround(float(scan * vh) / (scanlines - 1))) : scan;
        const float v = sat(float(y - t.gy) / float(vh)); // Low V is root in append_card_v2_grid.
        std::fill(row.begin(), row.end(), Pixel{});

        // Smooth feathered root fade-in without erasing crown/temple coverage!
        const float root_alpha = smooth(v / (dense ? .045f : body ? .068f : .090f));
        const float root_ao = std::lerp(.70f, 1.f, smooth(v / .24f));
        const float tip_soften = 1.f - .08f * smooth((v - .76f) / .24f);
        const float macro_root_pinch = std::lerp(dense ? .90f : body ? .84f : .76f, 1.f, smooth(v / .14f));
        const float pinch_strength = dense ? .68f : body ? .84f : hero ? .58f : .35f;

        for (const auto &f : fibers) {
            if (v < f.start || v > f.end)
                continue;
            const auto &cl = clumps[std::size_t(f.clump)];
            const float lead = smooth((v - f.start) / (dense ? .055f : .075f));
            const float tail_span = f.undercoat ? .095f : (dense || body ? .042f : .115f);
            const float trail = smooth((f.end - v) / tail_span);
            const float fade = lead * trail;
            if (fade <= 1e-4f)
                continue;

            // Clump centerline + organic S-sway
            const float sway_env = smooth(v / .22f);
            const float cl_arg = tau * cl.sway_freq * v + cl.sway_phase;
            const float cl_cx = std::lerp(cl.root_x, cl.tip_x, smooth(v)) + cl.sway_amp * sway_env * std::sin(cl_arg);
            const float dcl_cx = (cl.tip_x - cl.root_x) * (6.f * v * (1.f - v)) +
                                 cl.sway_amp * sway_env * tau * cl.sway_freq * std::cos(cl_arg);

            // Keep the derivative in the tangent map consistent with the taper.
            const float tip_u = sat((v - cl.pinch_v) / std::max(.05f, cl.end - cl.pinch_v));
            const float clump_taper = (1.f - pinch_strength * smooth(tip_u)) * macro_root_pinch;
            const float dtaper_dv = tip_u > 0.f && tip_u < 1.f
                                        ? -pinch_strength * (6.f * tip_u * (1.f - tip_u)) / std::max(.05f, cl.end - cl.pinch_v)
                                        : 0.f;

            // Fiber offset inside clump + gentle cross-weave + organic waves
            const float drift_t = smooth((v - .12f) / .76f);
            const float wave_arg = tau * f.wave_freq * v + f.wave_phase;
            const float frizz_arg = tau * f.frizz_freq * v + f.wave_phase * 1.7f;
            const float strand_u = cl_cx + f.local_u * cl.width * clump_taper + f.cross_drift * drift_t +
                                   f.wave_amp * sway_env * std::sin(wave_arg) +
                                   f.frizz_amp * sway_env * std::sin(frizz_arg);
            const float du = dcl_cx + f.local_u * cl.width * dtaper_dv +
                             f.wave_amp * sway_env * tau * f.wave_freq * std::cos(wave_arg) +
                             f.frizz_amp * sway_env * tau * f.frizz_freq * std::cos(frizz_arg);

            const float center = float(t.gx) + float(uw) * std::clamp(strand_u, .025f, .975f);

            // Smooth tip thickness taper (stays crisp & solid enough for MASK 0.5 without erasing curled ends!)
            const float tip_thin = smooth((v - (f.end - .20f)) / .20f);
            const float raw_r = stray ? std::max(.70f, f.radius * ref_px) * std::lerp(1.f, .48f, tip_thin)
                                      : std::max(.68f, f.radius * float(uw)) *
                                            std::lerp(1.f, f.undercoat ? .42f : .48f, tip_thin) *
                                            std::lerp(.65f, 1.f, lead);
            const float feather = f.undercoat ? std::max(.95f, raw_r * .40f) : std::max(.76f, .65f * ref_px);
            const int lo = std::max(t.gx, int(std::floor(center - raw_r - feather)));
            const int hi = std::min(w - 1 - t.gx, int(std::ceil(center + raw_r + feather)));

            // Precompute fiber lighting & macro clump curvature normal
            const float depth_ao = std::lerp(.54f, 1.f, f.depth);
            const float clump_groove = 1.f - .09f * std::clamp(f.local_u * f.local_u, 0.f, 1.f);
            const float base_tone = std::clamp(root_ao * tip_soften * depth_ao * clump_groove + f.shade, .32f, 1.f);
            const float macro_bevel = std::clamp(f.local_u * (dense ? .30f : .24f), -.35f, .35f);
            const float slope = du * slope_scale;
            const auto across = unit(Vec3f{1.f, -slope, 0.f});
            const float flow = std::atan2(1.f, slope) / tau;

            for (int x = lo; x <= hi; ++x) {
                const float d = float(x) - center;
                const float ad = std::abs(d);
                if (ad >= raw_r + feather)
                    continue;
                // Smooth anti-aliased core + soft feather edge (zero subpixel flickering)
                const float edge_cov = ad <= raw_r ? 1.f : smooth(1.f - (ad - raw_r) / feather);
                const float opacity = (f.undercoat ? (dense ? .86f : .62f) : .96f) * fade * edge_cov;
                if (opacity <= 1e-4f)
                    continue;

                const float u_lat = std::clamp(d / std::max(1e-4f, raw_r + .35f * feather), -1.f, 1.f);
                const float cyl = std::sqrt(std::max(0.f, 1.f - u_lat * u_lat));
                // Cylindrical strand shading: silky bright center ridge, soft normal bevel (no wood-grain ridges!)
                const float tone = std::clamp(base_tone * (.88f + .14f * cyl), .34f, 1.f);
                const float micro_bevel = u_lat * (f.undercoat ? .22f : (.38f + .10f * f.depth));
                const float bevel = std::clamp(macro_bevel * .65f + micro_bevel, -.72f, .72f);
                const auto n = across * bevel + Vec3f{0.f, 0.f, std::sqrt(std::max(.05f, 1.f - bevel * bevel))};
                const float z_depth = std::clamp(.08f + .76f * f.depth + .16f * cyl, 0.f, 1.f);

                // Back-to-front Porter-Duff over.
                auto &p = row[std::size_t(x)];
                const float inv_op = 1.f - opacity;
                p.premul_tone = opacity * tone + inv_op * p.premul_tone;
                p.premul_nx = opacity * n.x + inv_op * p.premul_nx;
                p.premul_ny = opacity * n.y + inv_op * p.premul_ny;
                p.premul_nz = opacity * n.z + inv_op * p.premul_nz;
                p.premul_flow = opacity * flow + inv_op * p.premul_flow;
                p.premul_depth = opacity * z_depth + inv_op * p.premul_depth;
                p.alpha = opacity + inv_op * p.alpha;
                if (!f.undercoat && opacity * (.45f + .55f * f.depth) >= p.id_weight * .65f) {
                    p.id = f.id;
                    p.id_weight = opacity * (.45f + .55f * f.depth);
                } else if (p.id_weight == 0.f) {
                    p.id = f.id;
                    p.id_weight = opacity * .25f;
                }
            }
        }

        for (int x = 0; x < w; ++x) {
            const auto &p = row[std::size_t(x)];
            // Soft wispy lateral falloff near card U edges so cards NEVER show straight polygon borders!
            const float u_tile = sat(float(x - t.gx) / float(uw));
            const float edge_dist = std::min(u_tile, 1.f - u_tile);
            // Organic, asymmetric side envelopes hide card borders without turning the
            // atlas into a rectangular mask.  The width changes gently along V so the
            // feather never reads as a straight vertical cut.
            const float side_base = dense ? .075f : body ? .105f : hero ? .125f : .15f;
            const float side_wave = .92f + .08f * std::sin(tau * (.43f * v + .17f * float(i)) +
                                                              .9f * std::sin(tau * v));
            const float side_width = side_base * side_wave;
            const float coverage_alpha = dense || body ? std::lerp(p.alpha, smooth(p.alpha), .65f) : p.alpha;
            const float cov = sat(coverage_alpha * (stray ? 1.f : smooth(edge_dist / side_width)));
            const auto alpha = unorm(root_alpha * cov);
            if (sampling) {
                if (x >= t.gx && x <= t.gx + uw) {
                    // Box-filter the physical fiber coverage across each optical bin.
                    const int u = int(std::lround(u_tile * (bins - 1)));
                    profile[scan * bins + u] += opaque ? 1.f : cov > .02f ? alpha / 255.f : 0.f;
                    if (!scan)
                        weights[u] += 1.f;
                }
                continue;
            }
            const auto off = std::size_t((y + t.y0) * int(o.atlas_width) + t.x0 + x) * 4u;

            if (cov > .02f) {
                // p.alpha is the accumulated fiber coverage.  Do not unpremultiply by
                // the laterally feathered cov: doing so brightens edge RGB and bends
                // normal/flow/depth data at every card border.
                const float inv_a = 1.f / std::max(p.alpha, 1e-5f);
                // The fine highlights of individual filaments disappear at
                // mip levels used for portrait shots. Carry their bundles at
                // two larger scales too. A common advected coordinate keeps
                // the groove, its two normal flanks and its depth registered.
                float groove = 0.f, flank = 0.f;
                if (dense || body || hero) {
                    const float phase = tau * noise(key + 83u);
                    const float u =
                        u_tile + .026f * std::sin(5.f * v + phase) + .012f * std::sin(14.f * u_tile + 4.f * v + phase);
                    for (int band = 0; band < 2; ++band) {
                        const float f = (band ? 13.f : 4.f) + 2.f * noise(key + 54u + band);
                        const float a = tau * f * u + phase + .52f * std::sin(17.f * u - 4.f * v);
                        const float valley = .5f + .5f * std::cos(a);
                        const float w = band ? .40f : .60f;
                        groove += w * valley * valley * valley;
                        flank -= w * std::sin(a) * valley;
                    }
                }
                // Use a broad occlusion lobe so it survives the mip used at
                // portrait distance. It follows the same moving fibre edge
                // as coverage, but leaves the silhouette and opacity intact.
                const float border = (body || hero || dense) ? 1.f - smooth(edge_dist / (.32f * side_wave)) : 0.f;
                if (albedo) {
                    const float tone = p.premul_tone * inv_a - .59f * groove - (dense ? .12f : .24f) * border;
                    modulation[std::size_t(y) * w + x] = tone;
                    energy += double(alpha) * tone;
                    square += double(alpha) * tone * tone;
                    coverage += alpha;
                }
                const auto n = unit(Vec3f{p.premul_nx * inv_a + .93f * flank + .23f * border * (2.f * u_tile - 1.f),
                                          p.premul_ny * inv_a, std::max(.08f, p.premul_nz * inv_a)});
                const float flow = p.premul_flow * inv_a;
                const float depth_val = sat(p.premul_depth * inv_a - .51f * groove - .14f * border);
                write_pixel(s, off, 0, {255, 255, 255, opaque ? std::uint8_t(255) : alpha});
                write_pixel(s, off, 1,
                            {unorm(.5f + .5f * n.x), unorm(.5f + .5f * n.y), unorm(.5f + .5f * n.z), unorm(flow)});
                write_pixel(s, off, 2, {unorm(p.id), unorm(v), unorm(depth_val), alpha});
                occupied[std::size_t(y) * w + x] = alpha >= 16 ? 1 : 0;
            } else {
                write_pixel(s, off, 0, {255, 255, 255, opaque ? std::uint8_t(255) : std::uint8_t(0)});
                write_pixel(s, off, 1, {128, 128, 255, 64});
                write_pixel(s, off, 2, {0, unorm(v), 0, 0});
                occupied[std::size_t(y) * w + x] = 0;
            }
        }
    }
    if (sampling) {
        for (int j = 0; j < scanlines; ++j)
            for (int x = 0; x < bins; ++x)
                profile[j * bins + x] /= std::max(1.f, weights[x]);
    } else {
        if (coverage > 0.) {
            const float mean = float(energy / coverage);
            const float sigma = std::sqrt(std::max(1.e-6f, float(square / coverage) - mean * mean));
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    const float tone = modulation[std::size_t(y) * w + x];
                    if (!std::isfinite(tone)) continue;
                    // Keep the original fibre ordering. A soft shoulder leaves
                    // room for specular ridges without clipping the grooves.
                    const float z = (tone - mean) / sigma;
                    const float linear = .916f + (z > 0.f ? .074f : .693f) *
                        std::tanh(z * (z > 0.f ? 1.4f : .76f));
                    const auto encoded = unorm(1.055f * std::pow(linear, 1.f / 2.4f) - .055f);
                    const auto off = (std::size_t(y + t.y0) * o.atlas_width + t.x0 + x) * 4;
                    std::fill_n(s.pixels[0].data() + off, 3, encoded);
                }
        }
        dilate(s, t, int(o.atlas_width), occupied);
    }
}
} // namespace

std::vector<float> realistic_opacity_profiles(const CardV2Options &o, int columns, int rows) {
    std::vector<float> profiles(o.tile_count * columns * rows);
    CardV2Storage scratch;
    for (U32 i = 0; i < o.tile_count; ++i)
        paint_tile(o, scratch, i, std::span(profiles).subspan(i * columns * rows, columns * rows), columns);
    return profiles;
}

std::vector<AhCardsV2TileRect> make_realistic_tiles_v2(const CardV2Options &o) {
    std::vector<AhCardsV2TileRect> result;
    result.reserve(o.tile_count);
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

#ifdef MTG_BUILD_CARDS_V2
    void append_ribbon_guide(const ParsedRibbonLock &lock, U32 id, ComponentId component) {
        const auto &src = ctx.analysis.source;
        const auto &frame = src.frame;
        const auto &scalp = src.scalp;
        const auto &root = lock.spine_pts.front();
        const auto &pin = lock.root_pin;
        const bool has_pin = pin.triangle != invalid_id;
        const auto pin_position = has_pin ? scalp_pin_position(scalp, pin) : root.position;
        const auto pin_delta = root.position - pin_position;
        const double metres_per_unit = frame.world_units_per_canonical_unit * frame.meters_per_world_unit;
        // A coincident pin already occupies the emergence knot.
        const bool prefix = has_pin && length(pin_delta) > frame.canonical_mm(.001f);
        const double prefix_m = prefix ? length(pin_delta) * metres_per_unit : 0.;
        const double total_m = prefix_m + lock.spine_pts.back().arc_s;
        AhCardsMotionGuide guide{};
        guide.first_point = U32(out.motion_points.size());
        guide.structural_lock_id = guide.motion_group_id = id;
        guide.component_id = component;
        guide.attachment_component_id = has_pin ? component : invalid_id;
        guide.scalp_triangle = pin.triangle;
        guide.throat_index = lock.motion_bundle ? int(prefix ? 1u : 0u) : invalid_id;
        guide.feature_role = lock.role == LockRole::BluntFringe ? AH_CARD_V2_FEATURE_BANG :
                             lock.role == LockRole::Ahoge ? AH_CARD_V2_FEATURE_WISP :
                             lock.role == LockRole::BraidBead ? AH_CARD_V2_FEATURE_BRAID :
                             lock.role == LockRole::BackBaseCurtain ? AH_CARD_V2_FEATURE_POSTERIOR : AH_CARD_V2_FEATURE_SHEET;
        guide.group_kind = std::abs(lock.motion_bundle) == 2 ? AH_CARD_MOTION_BRAID :
                           std::abs(lock.motion_bundle) == 1 ? AH_CARD_MOTION_TAIL : AH_CARD_MOTION_LOOSE;
        guide.emergence_index = prefix ? 1u : 0u;
        write_xyz(guide.scalp_barycentric, pin.barycentric);
        const auto append = [&](Vec3f p, Vec3f t, Vec3f n, Vec3f b, float u) {
            AhCardsMotionPoint point{};
            write_xyz(point.position, frame.world_position(p));
            write_xyz(point.tangent, frame.world_direction(t));
            write_xyz(point.normal, frame.world_direction(n));
            write_xyz(point.binormal, frame.world_direction(b));
            point.scalp_arc_u = u;
            point.braid_section = invalid_id;
            out.motion_points.push_back(point);
        };
        if (prefix) {
            const auto t = unit(pin_delta);
            const auto n = root.normal - t * dot(t, root.normal);
            const auto b = length(n) > .01f ? unit(cross(t, n)) : unit(root.binormal - t * dot(t, root.binormal));
            append(pin_position, t, cross(b, t), b, 0.f);
        }
        for (const auto &s : lock.spine_pts)
            append(s.position, s.tangent, s.normal, s.binormal, float((prefix_m + s.arc_s) / total_m));
        guide.point_count = U32(out.motion_points.size()) - guide.first_point;
        out.motion_guides.push_back(guide);
    }

    void append_ribbon_rows(U32 id, std::span<const U32> stations, std::span<const CardV2Row> rows, bool blade) {
        const auto &range = out.cards.back();
        const auto &guide = out.motion_guides[id];
        const auto &frame = ctx.analysis.source.frame;
        const U32 columns = blade ? 4u : 3u;
        for (U32 i = 0; i < rows.size(); ++i) {
            const bool last = i + 1 == rows.size();
            const U32 knot = guide.emergence_index + stations[i];
            const auto &p = rows[i].position;
            const bool apex = blade && last && range.tip_archetype != AH_CARD_V2_TIP_BLUNT;
            const float width = apex ? 0.f : length(p[2] - p[0]);
            const float depth = apex ? 0.f : length(p[1] - (blade ? p[3] : (p[0] + p[2]) * .5f));
            out.motion_rows.push_back({range.first_vertex + i * columns, apex ? 1u : columns,
                U32(out.cards.size() - 1), id, guide.motion_group_id, range.layer_role, knot - U32(last),
                float(last), out.motion_points[guide.first_point + knot].scalp_arc_u,
                frame.world_length(width), frame.world_length(depth)});
        }
    }
#endif

    U32 group_legacy_guides() {
        const auto &source = ctx.analysis.source;
        const auto &frame = source.frame;
        const auto &cranial = source.cranial;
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
                if ((p.z < -2.9f && std::abs(p.y) > 1.1f) ||
                    (guide.group_kind == AH_CARD_MOTION_TAIL && guide.throat_index >= 0))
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
            // An ordered collar already owns an explicit incoming route.
            // Its first optical station is the neck, including on short tails
            // that never cross the long-hair detection threshold.
            const bool explicit_tail = guide.group_kind == AH_CARD_MOTION_TAIL && guide.throat_index >= 0;
            if (!explicit_tail && braid_side[side > 0] && tip.z < -.73f &&
                (follows_plait || guide.feature_role == AH_CARD_V2_FEATURE_BRAID || (tip.x < -.28f && side * tip.y > .68f && side * departure.y > .72f))) {
                guide.group_kind = AH_CARD_MOTION_BRAID;
                guide.throat_index = int(guide.emergence_index);
            } else if (!explicit_tail && tail_side[side > 0] && ((tip.z < -1.4f && side * tip.y > .86f && tip.x < .52f) ||
                                               (tip.z < -2.7f && side * tip.y > .40f))) {
                float best = std::numeric_limits<float>::infinity();
                for (U32 i = guide.emergence_index; i + 3 < stations.size(); ++i) {
                    const auto p = position(stations[i]);
                    if (side * p.y < .80f || p.z < -.32f || p.z > 1.05f || p.x < -1.28f || p.x > .21f)
                        continue;
                    const float score = std::abs(side * p.y - 1.21f) + .50f * std::abs(p.z - .53f);
                    if (score < best) {
                        // Bind the entrance of the inferred throat segment.
                        // The closest station can already be on the free
                        // descending side. Never step behind emergence.
                        guide.throat_index = int(i > guide.emergence_index ? i-1 : i);
                        best = score;
                    }
                }
                if (guide.throat_index < 0 && departure.z >= -.32f)
                    guide.throat_index = int(guide.emergence_index);
                guide.group_kind = AH_CARD_MOTION_TAIL;
            }
            const bool loose = guide.group_kind == AH_CARD_MOTION_LOOSE;
            const auto key = std::tuple{guide.group_kind, loose ? guide.component_id : 0, loose ? 0 : side};
            guide.motion_group_id = groups.try_emplace(key, U32(groups.size())).first->second;
        }
        for (auto &row : out.motion_rows)
            row.motion_group_id = out.motion_guides[row.guide_id].motion_group_id;
        return U32(groups.size());
    }

    U32 group_ribbon_guides(std::span<const ParsedRibbonLock> locks) {
        std::map<int, U32> bundle_groups;
        U32 next_group = 0;
        for (std::size_t id = 0; id < locks.size(); ++id) {
            const int bundle = locks[id].motion_bundle;
            U32 gid{};
            if (bundle != 0) {
                auto [it, inserted] = bundle_groups.try_emplace(bundle, next_group);
                if (inserted)
                    ++next_group;
                gid = it->second;
            } else {
                gid = next_group++;
            }
            out.motion_guides[id].motion_group_id = gid;
        }
        for (auto &row : out.motion_rows)
            row.motion_group_id = out.motion_guides[row.guide_id].motion_group_id;
        return next_group;
    }

    void finish(bool independent = false, std::span<const ParsedRibbonLock> ribbon_locks = {}) {
        const auto &source = ctx.analysis.source;
        const auto &frame = source.frame;
        const auto &cranial = source.cranial;
        auto &rig = out.motion;
        rig.group_count = !ribbon_locks.empty() ? group_ribbon_guides(ribbon_locks) :
                          independent ? U32(out.motion_guides.size()) : group_legacy_guides();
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
// A measured plait may extend well past the end of any one rooted lane.
// Share the actual band/hem witnesses; callers supply their own root routes.
struct PlaitTrack {
    Vec3f top, radial;
    std::vector<PathSample> suffix;
};
std::vector<PlaitTrack> plait_tracks(const StructuralAnalysis &analysis, const SurfaceCloud &cloud, int steps) {
    const auto &source = analysis.source;
    const auto &graph = analysis.flow.braids;
    const auto &head = source.cranial;
    const float radius = head.skull_radius;
    std::vector<PlaitTrack> result;
    if (graph.sections.empty())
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
        for (const auto &site : cloud.samples) {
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
        distal.reserve(steps);
        auto center = stations.back()->center;
        Vec3f heading = center - stations[stations.size() - 2]->center;
        for (int step = 0; step < steps; ++step) {
            const float descent = .060f * radius;
            const auto lateral_step = Vec3f{heading.x, heading.y, 0.f} * (.48f * descent / std::max(-heading.z, descent));
            const auto predicted = center + lateral_step + Vec3f{0.f, 0.f, -descent};
            Band next;
            Vec3f weighted{};
            float total = 0.f;
            visit_sites(cloud, predicted, .39f * radius, [&](U32, const SurfaceSample &site, Vec3f d, float d2) {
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
            result.push_back({top, radial, std::move(suffix)});
        }
    }
    return result;
}

std::vector<CardFlowRail> routed_plait_tracks(const CardV2Context &ctx, const Coverage &coverage) {
    const auto &analysis = ctx.analysis;
    const float radius = analysis.source.cranial.skull_radius;
    std::vector<CardFlowRail> result;
    if (analysis.source.explicit_head)
        return result;
    for (auto &[top, radial, suffix] : plait_tracks(analysis, coverage.cloud, 24)) {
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

#ifdef MTG_BUILD_CARDS_V2
namespace {
// Bisect the longest remaining physical interval, snapping to an actual
// station. Exact stations keep geometry and motion addresses on the same track.
std::vector<U32> ribbon_row_stations(U32 knot_count, U32 row_count) {
    std::vector<U32> selected(row_count);
    for (U32 i = 0; i < row_count; ++i)
        selected[i] = U32(std::lround(double(i) * (knot_count - 1) / (row_count - 1)));
    return selected;
}

// Budget-limited cards still place their rings at exact arc fractions. Slide
// the existing guide knots, keeping the same motion resolution and putting a
// knot on each ring so the bind addresses remain exact.
ParsedRibbonLock align_ribbon_guide(const ParsedRibbonLock &lock, std::span<const U32> rings) {
    ParsedRibbonLock aligned;
    aligned.root_pin = lock.root_pin;
    aligned.motion_bundle = lock.motion_bundle;
    aligned.terminal = lock.terminal;
    const auto &spine = lock.spine_pts;
    auto &knots = aligned.spine_pts;
    knots.resize(spine.size());
    knots.front() = spine.front();
    knots.back() = spine.back();
    for (U32 i = 1; i < rings.size(); ++i) {
        const auto first = rings[i - 1], last = rings[i];
        for (U32 k = first + 1; k <= last && k + 1 < knots.size(); ++k) {
            const double u = (double(i - 1) + double(k - first) / (last - first)) / (rings.size() - 1);
            const auto b = std::lower_bound(spine.begin() + 1, spine.end(), u,
                [](const RibbonLockStation &p, double arc) { return p.arc_u < arc; });
            const auto a = b - 1;
            const float f = float((u - a->arc_u) / (b->arc_u - a->arc_u));
            auto &p = knots[k];
            p.position = a->position + (b->position - a->position) * f;
            p.arc_u = u;
            p.arc_s = u * spine.back().arc_s;
            p.tangent = unit(a->tangent + (b->tangent - a->tangent) * f);
            const auto left = transport_section(a->normal, a->tangent, p.tangent);
            const auto right = transport_section(b->normal, b->tangent, p.tangent);
            const auto n = dot(left, right) > 0.f ? left * (1.f - f) + right * f : left;
            p.binormal = unit(cross(p.tangent, n));
            p.normal = cross(p.binormal, p.tangent);
            p.half_width_left = std::lerp(a->half_width_left, b->half_width_left, f);
            p.half_width_right = std::lerp(a->half_width_right, b->half_width_right, f);
            p.thickness_out = std::lerp(a->thickness_out, b->thickness_out, f);
            p.thickness_in = std::lerp(a->thickness_in, b->thickness_in, f);
            p.surface = f < .5f ? a->surface : b->surface;
        }
    }
    stabilize_ribbon_frames(aligned);
    return aligned;
}

// Select a subset that minimizes the worst emitted chord turn. The state
// is the last directed chord (two indices), so this is a true minimax path,
// not a greedy bend sampler that can create a new hairpin at low budgets.
struct VroidRingPlan {
    std::vector<double> knots;
    float turn = std::numeric_limits<float>::infinity();
};

std::vector<VroidRingPlan> plan_vroid_rings(const ParsedRibbonLock& lock, float chord_error, U32 min_count, bool coarse) {
    const auto& measured = lock.spine_pts;
    std::vector<RibbonLockStation> spine;
    spine.reserve(2 * measured.size());
    for (std::size_t i = 0; i < measured.size(); ++i) {
        const auto& a = measured[i];
        spine.push_back(a);
        if (i + 1 == measured.size()) continue;
        const auto& b = measured[i + 1];
        const double span = b.arc_u - a.arc_u;
        const int cells = coarse ? std::clamp(int(std::ceil(span / .010)), 1, 7) : span > .033 ? 2 : 1;
        // The master samples turn-dense parts of the spline. The output
        // also needs candidate knots between those concentrated samples.
        for (int j = 1; j < cells; ++j) {
            const float t = float(j) / cells;
            auto p = a;
            p.position = a.position + (b.position - a.position) * t;
            p.arc_u = std::lerp(a.arc_u, b.arc_u, t);
            p.half_width_left = std::lerp(a.half_width_left, b.half_width_left, t);
            p.half_width_right = std::lerp(a.half_width_right, b.half_width_right, t);
            spine.push_back(p);
        }
    }
    const U32 n = U32(spine.size()), max_count = U32(measured.size());
    std::vector<VroidRingPlan> plans(max_count + 1);
    const auto width = [](const RibbonLockStation& p) { return p.half_width_left + p.half_width_right; };
    const U32 peak = U32(std::ranges::max_element(spine, {}, width) - spine.begin());
    constexpr auto inf = std::numeric_limits<float>::infinity();
    const auto index = [n](U32 a, U32 b) { return a * n + b; };
    std::vector<Vec3f> chord(n * n);
    std::vector<bool> valid(n * n);
    for (U32 a = 0; a + 1 < n; ++a) for (U32 b = a + 1; b < n; ++b) {
        if (a < peak && b > peak) continue;
        if (!lock.recessed_base && coarse && spine[a].arc_u < .85 && spine[b].arc_u > .85) {
            const auto exact = std::ranges::lower_bound(spine, .85, {}, &RibbonLockStation::arc_u);
            const auto interpolate_width = [&](const auto& p, const auto& q) {
                return std::lerp(width(p), width(q), float((.85 - p.arc_u) / (q.arc_u - p.arc_u)));
            };
            // Respect a measured quick taper when a coarse span crosses it.
            // This is a chord approximation test, not a minimum tip width.
            const float local = interpolate_width(*(exact - 1), *exact);
            if (std::abs(local - interpolate_width(spine[a], spine[b])) > .07f * width(spine[peak])) continue;
        }
        const auto d = spine[b].position - spine[a].position;
        const auto tangent = unit(d);
        const auto deviation = [&](const auto& p) {
            const auto delta = p.position - spine[a].position;
            return length(delta - tangent * std::clamp(dot(delta, tangent), 0.f, length(d)));
        };
        if (std::ranges::any_of(std::span(spine).subspan(a + 1, b - a - 1),
                               [&](const auto& p) { return deviation(p) > chord_error; })) continue;
        chord[index(a, b)] = tangent;
        valid[index(a, b)] = true;
    }
    std::vector<float> prev(n * n), cur(n * n);
    std::vector<U32> ancestors(max_count * n * n);
    std::vector<std::vector<U32>> next(n);
    const auto solve = [&](U32 first_count, U32 last_count, double max_span) {
        for (U32 a = 0; a < n; ++a) {
            next[a].clear();
            for (U32 b = a + 1; b < n && spine[b].arc_u - spine[a].arc_u <= max_span; ++b)
                if (valid[index(a, b)]) next[a].push_back(b);
        }
        std::ranges::fill(prev, inf);
        for (const auto b : next[0]) prev[b] = 0.f;
        for (U32 k = 2; k < last_count; ++k) {
            std::ranges::fill(cur, inf);
            for (U32 a = 0; a + 2 < n; ++a) for (const U32 b : next[a]) {
                const float initial = prev[index(a, b)];
                if (!std::isfinite(initial)) continue;
                for (const U32 c : next[b]) {
                    if ((last_count - 1 - k) * max_span < 1. - spine[c].arc_u) continue;
                    const auto edge = index(b, c);
                    const float angle_cost = std::max(0.f, 1.f - dot(chord[index(a, b)], chord[edge]));
                    const float value = std::max(initial, angle_cost);
                    if (value < cur[edge]) {
                        cur[edge] = value;
                        ancestors[k * n * n + edge] = a;
                    }
                }
            }
            prev.swap(cur);
            if (k + 1 < first_count) continue;
            U32 a = 0, b = n - 1;
            for (U32 j = 1; j < b; ++j) if (prev[index(j, b)] < prev[index(a, b)]) a = j;
            if (!std::isfinite(prev[index(a, b)])) continue;
            const auto turn = std::acos(std::clamp(1.f - prev[index(a, b)], -1.f, 1.f));
            std::vector<U32> ids(k + 1);
            for (U32 j = k; j > 1; --j) {
                ids[j] = b;
                const auto p = ancestors[j * n * n + index(a, b)];
                b = a; a = p;
            }
            ids[1] = b;
            if (lock.recessed_base) {
                // Chords, not guide arc parameters, are the emitted ring
                // spacing. Certify the actual ratio after backtracking.
                float sum = 0.f, longest = 0.f;
                for (U32 j = 1; j <= k; ++j) {
                    const auto step = length(spine[ids[j]].position - spine[ids[j - 1]].position);
                    sum += step;
                    longest = std::max(longest, step);
                }
                if (longest * k > 2.2f * sum) continue;
            }
            auto& plan = plans[k + 1];
            plan.turn = turn;
            for (const auto j : ids) plan.knots.push_back(spine[j].arc_u);
        }
    };
    if (lock.recessed_base) {
        for (U32 k = std::max(min_count, 3u); k <= max_count; ++k)
            solve(k, k, 2.13 / (k - 1));
    } else {
        solve(min_count, max_count, 1.);
        // Using the master ring sequence needs no resampling.
        auto& full = plans[max_count];
        const float master_turn = lock.max_turn_degrees * .01745329252f;
        if (master_turn < full.turn) {
            full.knots.clear();
            for (const auto& p : measured) full.knots.push_back(p.arc_u);
            full.turn = master_turn;
        }
    }
    return plans;
}

// Sample the measured profile; do not reintroduce normalized width laws
// during budget allocation. Additional points split sparse/high-bend spans.
ParsedRibbonLock sample_vroid_lock(const ParsedRibbonLock& lock, U32 count, const VroidRingPlan& plan) {
    const auto& src = lock.spine_pts;
    const auto width = [](const RibbonLockStation& p) { return p.half_width_left + p.half_width_right; };
    const double peak = std::ranges::max_element(src, {}, width)->arc_u;
    auto knots = plan.knots;
    if (knots.empty()) {
        knots = {0., peak, 1.};
        if (!(peak > 0. && peak < 1.)) knots = {0., .5, 1.};
    }
    const auto interpolate = [&](double u) {
        const auto b = std::clamp(std::ranges::lower_bound(src, u, {}, &RibbonLockStation::arc_u), src.begin() + 1, src.end() - 1);
        const auto a = b - 1;
        const auto f = float((u - a->arc_u) / (b->arc_u - a->arc_u));
        auto p = f < .5f ? *a : *b;
        p.position = a->position + (b->position - a->position) * f;
        p.tangent = unit(a->tangent * (1.f - f) + b->tangent * f);
        const auto n1 = transport_section(a->normal, a->tangent, p.tangent);
        const auto n2 = transport_section(b->normal, b->tangent, p.tangent);
        p.normal = unit(n1 * (1.f - f) + n2 * f);
        p.half_width_left = std::lerp(a->half_width_left, b->half_width_left, f);
        p.half_width_right = std::lerp(a->half_width_right, b->half_width_right, f);
        p.thickness_out = std::lerp(a->thickness_out, b->thickness_out, f);
        p.thickness_in = std::lerp(a->thickness_in, b->thickness_in, f);
        p.has_outer_rails = a->has_outer_rails && b->has_outer_rails;
        if (p.has_outer_rails)
            for (std::size_t k = 0; k < p.outer_rails.size(); ++k)
                p.outer_rails[k] = a->outer_rails[k] + (b->outer_rails[k] - a->outer_rails[k]) * f;
        p.arc_u = u;
        return p;
    };
    while (knots.size() < count) {
        double best = -1., u = 0.;
        std::size_t at = 1;
        for (std::size_t j = 1; j < knots.size(); ++j) {
            const auto a = interpolate(knots[j - 1]), b = interpolate(knots[j]);
            const double span = b.arc_u - a.arc_u;
            double candidate = (a.arc_u + b.arc_u) * .5;
            double score = .22 * span;
            for (const auto& p : src) {
                const double f = (p.arc_u - a.arc_u) / span;
                if (f < .18 || f > .82) continue;
                const float d = length(p.position - (a.position + (b.position - a.position) * float(f)));
                const double value = .22 * span + d / std::max(1e-10f, length(b.position - a.position)) * span;
                if (value > score) { score = value; candidate = p.arc_u; }
            }
            if (score > best) { best = score; u = candidate; at = j; }
        }
        knots.insert(knots.begin() + at, u);
    }
    auto emitted = lock;
    auto& spine = emitted.spine_pts;
    spine.clear();
    const float upper_roll = .1745329252f;
    float old_length = 0.f;
    for (std::size_t i = 1; i < src.size(); ++i) old_length += length(src[i].position - src[i - 1].position);
    const auto metres = src.back().arc_s / old_length;
    for (auto u : knots) {
        auto p = interpolate(u);
        p.arc_s = 0.;
        if (!spine.empty()) {
            const auto& a = spine.back();
            const auto carried = transport_section(a.normal, a.tangent, p.tangent);
            const float roll = std::clamp(std::atan2(dot(cross(carried, p.normal), p.tangent), dot(carried, p.normal)),
                                          -upper_roll, upper_roll);
            p.normal = carried * std::cos(roll) + cross(p.tangent, carried) * std::sin(roll);
            p.arc_s = a.arc_s + metres * length(p.position - a.position);
            p.roll = a.roll + roll;
        }
        p.binormal = unit(cross(p.tangent, p.normal));
        p.normal = cross(p.binormal, p.tangent);
        spine.push_back(p);
    }
    for (auto& p : spine) p.arc_u = p.arc_s / spine.back().arc_s;
    stabilize_ribbon_frames(emitted);
    return emitted;
}

std::vector<LinearRgb> ribbon_colors(const CardV2Context &ctx, const ParsedRibbonLock &lock,
                                     std::span<const FaceId> faces) {
    const auto &source = ctx.analysis.source;
    const auto &spine = lock.spine_pts;
    const float radius = source.cranial.skull_radius;
    const float arc = float(spine.back().arc_s);
    const float radius_m = radius * float(source.frame.world_units_per_canonical_unit * source.frame.meters_per_world_unit);
    // Filter in physical arc space so subdivision and ring budgets do not
    // change the source gradient. Long hanging locks retain broad transitions.
    const float sigma = std::clamp(.18f * radius_m / arc, .045f, .15f);
    std::vector<LinearRgb> colors(spine.size());
    std::vector<float> weight_sum(spine.size());
    const float max_dist2 = (.28f * radius) * (.28f * radius);
    const float inv_dist_sigma2 = 1.f / ((.14f * radius) * (.14f * radius));
    for (const auto face : faces) {
        const auto &tri = source.mesh.triangles[face];
        const auto center = (source.mesh.vertices[tri[0]] + source.mesh.vertices[tri[1]] +
                             source.mesh.vertices[tri[2]]) * (1.f / 3.f);
        float best = std::numeric_limits<float>::infinity(), u = 0.f;
        for (std::size_t i = 1; i < spine.size(); ++i) {
            const auto &a = spine[i - 1], &b = spine[i];
            const auto chord = b.position - a.position;
            const auto delta = center - a.position;
            const float t = std::clamp(dot(delta, chord) / std::max(dot(chord, chord), 1e-20f), 0.f, 1.f);
            const auto residual = delta - chord * t;
            const float error = dot(residual, residual);
            if (error < best) {
                best = error;
                u = float(std::lerp(a.arc_u, b.arc_u, t));
            }
        }
        if (best > max_dist2)
            continue;
        const float spatial_w = std::exp(-.5f * best * inv_dist_sigma2);
        const auto &data = source.faces[face];
        if (data.classification != FaceClass::exterior) continue;
        const auto color = sample_base_color(ctx.mesh, {face, {1.f / 3.f, 1.f / 3.f, 1.f / 3.f}}, ctx.solve.fallback_color);
        const auto first = std::ranges::lower_bound(spine, double(u - 3.f * sigma), {}, &RibbonLockStation::arc_u);
        for (auto station = first; station != spine.end() && station->arc_u <= u + 3.f * sigma; ++station) {
            const float facing = dot(data.normal, station->normal);
            if (facing <= .2f)
                continue;
            const float x = (float(station->arc_u) - u) / sigma;
            const float weight = data.twice_area * facing * spatial_w * std::exp(-.5f * x * x);
            const auto i = std::size_t(station - spine.begin());
            weight_sum[i] += weight;
            for (int c = 0; c < 3; ++c)
                colors[i][c] += weight * color[c];
        }
    }
    const auto head = source.cranial.head_center;
    for (std::size_t i = 0; i < colors.size(); ++i) {
        if (weight_sum[i] > 0.f)
            for (auto &channel : colors[i])
                channel /= weight_sum[i];
        // Keep the exterior gradient at occluded roots and reject cavity-black
        // colors relative to a nearby exterior witness.
        const bool upper_proximal = spine[i].position.z > head.z + .66f * radius && spine[i].arc_u < .48;
        const bool check_exterior = weight_sum[i] == 0.f || upper_proximal || luminance(colors[i]) < .22f;
        if (check_exterior && weight_sum[i] == 0.f && lock.recessed_base && spine[i].surface.face >= 0) {
            colors[i] = sample_base_color(ctx.mesh, spine[i].surface, ctx.solve.fallback_color);
            weight_sum[i] = 1.f;
        }
        if (check_exterior) {
            const auto out = unit(spine[i].position - head);
            const auto ext = ray_cast(source.mesh, source.exterior_bvh,
                                      head + out * (4.f * radius), out * -1.f, 4.2f * radius);
            if (ext && length(ext->position - spine[i].position) <= .28f * radius) {
                const auto ext_col = sample_base_color(ctx.mesh, ext->ref, ctx.solve.fallback_color);
                if (weight_sum[i] == 0.f || luminance(colors[i]) < .42f * luminance(ext_col)) {
                    colors[i] = ext_col;
                    weight_sum[i] = 1.f;
                } else if (upper_proximal && luminance(ext_col) > luminance(colors[i]) * 1.15f) {
                    const float blend = std::clamp((1.f - float(spine[i].arc_u / .48)) * .94f, 0.f, .94f);
                    for (int c = 0; c < 3; ++c)
                        colors[i][c] = std::lerp(colors[i][c], ext_col[c], blend);
                }
            }
        }
    }
    // Continue the adjacent gradient across stations with no exterior witness
    // (for example, the underlap), without reintroducing interior samples.
    for (std::size_t i = 0, previous = colors.size(); i < colors.size();) {
        if (weight_sum[i] > 0.f) {
            previous = i++;
            continue;
        }
        std::size_t next = i + 1;
        while (next < colors.size() && weight_sum[next] == 0.f)
            ++next;
        for (; i < next; ++i) {
            if (previous == colors.size())
                colors[i] = next == colors.size() ? ctx.solve.fallback_color : colors[next];
            else if (next == colors.size())
                colors[i] = colors[previous];
            else {
                const float t = float((spine[i].arc_u - spine[previous].arc_u) /
                                      (spine[next].arc_u - spine[previous].arc_u));
                for (int c = 0; c < 3; ++c)
                    colors[i][c] = std::lerp(colors[previous][c], colors[next][c], t);
            }
        }
    }
    return colors;
}

// A scan can be open, so enforce the locally observed volume: an outward
// roof, no intervening cavity sheet, and support in the front projection.
std::optional<Vec3f> seat_undercoat(const SourceAnalysis& src, Vec3f point) {
    const auto head = src.cranial.head_center;
    const float r = src.cranial.skull_radius;
    const auto in_gap = [&](Vec3f p) {
        const auto d = p - head;
        return aperture_zone(src, p) || (d.x > .12f * r && std::abs(d.y) < .84f * r && d.z < -.10f * r);
    };
    if (in_gap(point)) return std::nullopt;
    const auto d = point - head;
    const auto dir = unit(Vec3f{d.x, d.y, std::max(0.f, d.z - .06f * r)});
    const auto bounds = src.exterior_bvh.root_bounds;
    const float reach = length(bounds.max - bounds.min) + r;
    const auto pivot = Vec3f{head.x, head.y, std::min(point.z, head.z + .06f * r)};
    const auto roof = ray_cast(src.mesh, src.exterior_bvh, pivot + dir * reach, dir * -1.f, reach - .17f * r);
    if (!roof) return std::nullopt;
    // Require a small interior footprint, not a tangential contact at a
    // mesh rim. Otherwise neighboring directions (or another BVH kernel's
    // roundoff) can miss the roof for an apparently valid edge vertex.
    auto lateral = unit(cross(dir, Vec3f{0,0,1}));
    if (length(lateral) < .5f) lateral = {0,1,0};
    const auto along = unit(cross(dir, lateral));
    for (const auto axis : {lateral, along}) for (const float sign : {-1.f, 1.f}) {
        const auto origin = pivot + dir * reach + axis * (sign * .0012f * r);
        if (!ray_cast(src.mesh, src.exterior_bvh, origin, dir * -1.f, reach - .17f * r)) return std::nullopt;
    }
    // Large unsupported lateral shelves are not permitted to borrow distant
    // cover. Stay in the shell band even when the fitted base starts deeper.
    const float room = dot(roof->position - point, dir);
    const float recess = .028f * r;
    const float cap = .15f * r;
    float depth = std::clamp(room, recess, cap);
    if (!src.cavity_barrier_bvh.nodes.empty()) {
        if (const auto inner = ray_cast(src.mesh, src.cavity_barrier_bvh, roof->position - dir * (.001f * r),
                                        dir * -1.f, depth)) {
            depth = std::min(depth, inner->distance - .001f * r);
            // A thin shell can be shallower than the nominal recess. Stay
            // between its two sheets instead of crossing the inner sheet.
            if (depth < .002f * r) return std::nullopt;
        }
    }
    const auto seated = roof->position - dir * depth;
    constexpr Vec3f front{1,0,0};
    if (in_gap(seated) || !ray_cast(src.mesh, src.exterior_bvh, seated + front * reach, front * -1.f, 2.f * reach))
        return std::nullopt;
    return seated;
}

struct UndercoatRow {
    Vec3f center;
    float span{};
    std::array<Vec3f, 4> vertices;
};

std::optional<UndercoatRow> fit_undercoat_row(const SourceAnalysis& src, Vec3f center,
                                            const std::array<Vec3f, 4>& offsets, float width_scale) {
    const float r = src.cranial.skull_radius;
    const auto solve = [&](Vec3f p, float span) -> std::optional<UndercoatRow> {
        UndercoatRow row{p, span, {}};
        for (std::size_t k = 0; k < row.vertices.size(); ++k) {
            const auto v = seat_undercoat(src, p + offsets[k] * span);
            if (!v) return std::nullopt;
            row.vertices[k] = *v;
        }
        return row;
    };
    if (const auto full = solve(center, width_scale)) return full;
    // Find the widest supported section near the chart. Search a small
    // upward/tangential neighborhood, never another meridian or lower hem.
    std::optional<UndercoatRow> best;
    float score = 0.f;
    for (const float shift : {0.f, .012f, .025f, .045f, .07f, .10f, .15f}) {
        const auto try_center = [&](Vec3f p) {
            if (!seat_undercoat(src, p)) return;
            float lo = 0.f, hi = width_scale;
            for (int i = 0; i < 8; ++i) {
                const float mid = .5f * (lo + hi);
                if (const auto row = solve(p, mid)) {
                    lo = mid;
                    if (const float quality = mid / width_scale - 3.f * shift; quality > score) {
                        score = quality;
                        best = row;
                    }
                } else hi = mid;
            }
        };
        try_center(center + Vec3f{0,0,shift * r});
        if (shift > 0.f) {
            const float side = center.y >= src.cranial.head_center.y ? -1.f : 1.f;
            try_center(center + Vec3f{-.35f * shift * r, side * shift * r, .45f * shift * r});
        }
        if (score >= .97f - 3.f * shift) break;
    }
    if (!best) {
        // The sampled plane can run just below an oblique hem or into a
        // thin cavity fold. Refit around a nearby measured exterior seat;
        // this is still subjected to all four containment queries.
        for (const float height : {0.f, .08f, .17f, .26f, .34f}) {
            const auto target = center + Vec3f{0,0,height * r};
            const auto hit = nearest_exterior(src, target, .29f * r);
            if (!hit || (center.z < src.cranial.head_center.z && hit->position.z < center.z)) continue;
            const auto d = hit->position - src.cranial.head_center;
            const auto radial = unit(Vec3f{d.x, d.y, std::max(0.f, d.z - .06f * r)});
            const auto measured = hit->position - radial * (.035f * r);
            for (const float f : {.98f, .79f, .60f, .38f, .22f, .10f, .035f})
                if (const auto fitted = solve(measured, width_scale * f)) return fitted;
        }
    }
    return best;
}

// Clip a generated undercoat at the first unsupported row. Keep the last
// supported crest as its apex instead of continuing a quad over an opening.
// This is geometric admission, before guide or card ranges are committed.
std::vector<std::array<Vec3f, 4>> fit_undercoat(ParsedRibbonLock& emission, const SourceAnalysis& src) {
    std::vector<std::array<Vec3f, 4>> fitted;
    auto& spine = emission.spine_pts;
    for (std::size_t i = 0; i < spine.size(); ++i) {
        const auto& p = spine[i];
        const bool tip = i + 1 == spine.size();
        const float cap = std::max(src.frame.canonical_mm(.005f), .0005f * emission.measured_width);
        const float l = i ? p.half_width_left : cap, r = i ? p.half_width_right : cap;
        const float out = i ? p.thickness_out : .15f * cap, in = i ? p.thickness_in : .39f * cap;
        const auto offsets = tip ? std::array<Vec3f, 4>{} :
            std::array{p.binormal * -l, p.normal * out, p.binormal * r, p.normal * -in};
        const auto row = fit_undercoat_row(src, p.position, offsets, 1.f);
        if (!row) break;
        fitted.push_back(row->vertices);
    }
    if (fitted.size() < 3)
        throw SolveError(MTG_INTERNAL_ERROR, "Recessed undercoat has fewer than three supported sections");
    if (fitted.size() < spine.size()) {
        fitted.back()[0] = fitted.back()[1];
        spine.resize(fitted.size());
        const double arc = spine.back().arc_s;
        for (auto& p : spine) p.arc_u = p.arc_s / arc;
    }
    // Project small recess-induced changes in chord width back onto a
    // unimodal profile. Every adjusted edge is rechecked against the same
    // roof/cavity constraints; no point is moved out to recover width.
    const auto width = [](const auto& row) { return length(row[2] - row[0]); };
    const auto peak = std::ranges::max_element(fitted.begin(), fitted.end() - 1, {}, width);
    const auto limit_width = [&](auto& row, float limit) {
        if (width(row) <= limit) return;
        const auto initial = row;
        float lo = 0.f, hi = 1.f;
        for (int i = 0; i < 17; ++i) {
            const float f = .5f * (lo + hi);
            const auto left = seat_undercoat(src, initial[1] + (initial[0] - initial[1]) * f);
            const auto right = seat_undercoat(src, initial[1] + (initial[2] - initial[1]) * f);
            if (left && right && length(*right - *left) <= limit) {
                row[0] = *left;
                row[2] = *right;
                lo = f;
            } else hi = f;
        }
    };
    // Root collar and apex are boundary conditions and are not widened.
    const auto m = std::size_t(peak - fitted.begin());
    for (std::size_t i = m + 1; i + 1 < fitted.size(); ++i) limit_width(fitted[i], width(fitted[i - 1]));
    for (std::size_t i = m; i > 1; --i) limit_width(fitted[i - 1], width(fitted[i]));
    return fitted;
}

std::array<std::vector<CardV2Row>, 3> ribbon_rows(const CardV2Context &ctx, const ParsedRibbonLock &lock,
                                                std::span<const FaceId> faces, std::span<const U32> stations,
                                                bool anime, U32 layer_count,
                                                std::span<const std::array<Vec3f, 4>> undercoat) {
    const auto &spine = lock.spine_pts;
    const auto colors = ribbon_colors(ctx, lock, faces);
    const bool fan_tip = anime && lock.terminal != RibbonTerminal::blunt;
    const auto &frame = ctx.analysis.source.frame;
    const float minimum = frame.canonical_mm(.005f);
    std::array<std::vector<CardV2Row>, 3> layers;
    for (auto &rows : std::span(layers).first(layer_count))
        rows.resize(stations.size());
    for (std::size_t j = 0; j < stations.size(); ++j) {
        const auto i = stations[j];
        const auto &s = spine[i];
        auto &row = layers[0][j];
        row.color = colors[i];
        if (!undercoat.empty()) {
            row.position = undercoat[j];
            continue;
        }
        if (anime) {
            const Vec3f p = s.position;
            const float l = std::max(minimum, s.half_width_left);
            const float r = std::max(minimum, s.half_width_right);
            const float w = l + r;
            if (fan_tip && i + 1 == spine.size()) {
                row.position[0] = p;
            } else if (!j) {
                const float cap = std::max(minimum, .0005f * lock.measured_width);
                row.position = {p - s.binormal * cap - s.normal * (.15f * cap), p,
                                p + s.binormal * cap - s.normal * (.15f * cap),
                                p - s.normal * (.42f * cap)};
            } else {
                const float arch = std::clamp(s.thickness_out, .06f * w, .14f * w);
                const float edge_drop = .04f * w;
                const float back_drop = .12f * w;
                row.position = {p - s.binormal * l - s.normal * edge_drop,
                                p + s.normal * arch,
                                p + s.binormal * r - s.normal * edge_drop,
                                p - s.normal * back_drop};
            }
            continue;
        }
        const float left = std::max(minimum, s.half_width_left);
        const float right = std::max(minimum, s.half_width_right);
        const float width = left + right;
        const float step = std::min(.06f * width, std::max(.018f * width, .18f * (s.thickness_out + s.thickness_in)));
        const std::array<float, 3> offsets{0.f, step, -step};
        for (U32 layer = 0; layer < layer_count; ++layer) {
            const auto p = s.position + s.normal * offsets[layer];
            layers[layer][j] = {{p - s.binormal * left, p + s.normal * s.thickness_out,
                                 p + s.binormal * right, {}}, row.color};
        }
    }
    if (anime) return layers;
    // Bound the swept section on the inside of a turn. For each face,
    // project the chord off its transverse edge. The two profile offsets
    // together may consume at most 90% of that forward separation. Uniform
    // scaling about a row's center preserves its signed section and frame.
    const U32 columns = anime ? 4u : 3u;
    std::vector<float> scales(stations.size(), 1.f);
    for (const auto &rows : std::span(layers).first(layer_count)) {
        for (std::size_t j = 0; j + 1 < rows.size(); ++j) {
            const auto a = spine[stations[j]].position, b = spine[stations[j + 1]].position;
            const auto chord = b - a;
            const bool fan = fan_tip && j + 2 == rows.size();
            const auto fit_triangle = [&](Vec3f edge, Vec3f from_offset, Vec3f to_offset) {
                const auto axis = unit(edge);
                const auto forward = chord - axis * dot(chord, axis);
                const float allowance = .45f * dot(forward, forward);
                const float from = dot(from_offset, forward), to = -dot(to_offset, forward);
                if (from > allowance)
                    scales[j] = std::min(scales[j], allowance / from);
                if (to > allowance)
                    scales[j + 1] = std::min(scales[j + 1], allowance / to);
            };
            for (U32 k = 0; k < (anime ? columns : columns - 1); ++k) {
                const auto next = (k + 1) % columns;
                const auto p = rows[j].position[k], q = rows[j].position[next];
                const auto r = rows[j + 1].position[fan ? 0u : next];
                fit_triangle(q - p, p - a, r - b);
                if (!fan)
                    fit_triangle(r - rows[j + 1].position[k], p - a, r - b);
            }
        }
    }
    for (auto &rows : std::span(layers).first(layer_count)) {
        for (std::size_t j = 0; j < rows.size(); ++j) {
            if (fan_tip && j + 1 == rows.size())
                break;
            const auto center = spine[stations[j]].position;
            for (U32 k = 0; k < columns; ++k)
                rows[j].position[k] = center + (rows[j].position[k] - center) * scales[j];
        }
    }
    return layers;
}
} // namespace

void build_parsed_ribbon_cards_v2(const CardV2Context &ctx, std::span<const ParsedRibbonLock> locks, CardV2Geometry &out) {
    const bool anime = ctx.options.style == AH_CARD_STYLE_ANIME_VROID_TUBE;
    const auto balanced_rows = U32(ctx.options.triangle_budget / std::max<std::size_t>(1, 8 * locks.size()));
    const U32 balanced_floor = balanced_rows > 7 && balanced_rows < 20 ? balanced_rows - 1 : balanced_rows;
    const bool coarse = anime && balanced_rows < 15;
    U32 min_rows = anime ? std::clamp(balanced_floor, coarse ? 4u : 6u, coarse ? 4u : 18u) : 2u;
    const U32 step_cost = anime ? 8u : 4u;
    const auto cost = [&](const ParsedRibbonLock& lock, U32 rows) {
        const auto strip = step_cost * (rows - 1);
        if (!anime) return strip;
        return lock.terminal == RibbonTerminal::blunt ? strip + 4u : strip - 2u;
    };
    std::uint64_t minimum_cost = 0;
    for (;;) {
        minimum_cost = 0;
        for (const auto& lock : locks) minimum_cost += cost(lock, min_rows);
        if (minimum_cost <= ctx.options.triangle_budget || min_rows <= (anime ? 3u : 2u)) break;
        --min_rows;
    }
    if (minimum_cost > ctx.options.triangle_budget)
        throw SolveError(MTG_LIMIT_EXCEEDED, "Cards v2 triangle budget cannot fit one card per parsed ribbon lock");
    U32 remaining = ctx.options.triangle_budget - U32(minimum_cost);
    std::vector<U32> row_counts(locks.size(), min_rows);
    std::vector<std::vector<VroidRingPlan>> plans;
    if (anime) {
        plans.reserve(locks.size());
        const float r = ctx.analysis.source.cranial.skull_radius;
        for (const auto& lock : locks) plans.push_back(plan_vroid_rings(lock, (coarse ? .18f : .052f) * r, min_rows, coarse));
        // Solve the common turn ceiling across all locks. Using the
        // cheapest feasible plan per lock is necessary and sufficient at a
        // given ceiling; greedy upgrades can waste the entire 5K budget on
        // a few high-turn cards and leave the other bends unresolved.
        const float limit = (coarse ? 24.f : 20.f) * .01745329252f;
        const auto reserve = [&](float ceiling, bool commit) {
            std::uint64_t extra = 0;
            for (U32 id = 0; id < locks.size(); ++id) {
                U32 n = min_rows;
                while (n < plans[id].size() && plans[id][n].turn > ceiling) ++n;
                if (n == plans[id].size()) return false;
                extra += step_cost * (n - min_rows);
                if (commit) row_counts[id] = n;
            }
            if (extra > remaining) return false;
            if (commit) remaining -= U32(extra);
            return true;
        };
        float high = limit;
        if (!reserve(high, false)) {
            float low = high;
            high = 3.1415926536f;
            if (reserve(high, false)) {
                for (int j = 0; j < 18; ++j) {
                    const float mid = (low + high) * .5f;
                    if (reserve(mid, false)) high = mid;
                    else low = mid;
                }
            }
        }
        if (reserve(high, false)) reserve(high, true);
    }
    // Allocate base resolution across all locks before spending on any layer.
    std::priority_queue<std::pair<double, std::int32_t>> resolution;
    const double mean_length = std::accumulate(locks.begin(), locks.end(), 0.,
        [](double sum, const auto& lock) { return sum + lock.spine_pts.back().arc_s; }) /
        std::max<std::size_t>(1, locks.size());
    std::vector<double> sampling_weight(locks.size());
    for (U32 id = 0; id < locks.size(); ++id) {
        const auto& l = locks[id];
        double turn = 0.;
        if (anime) for (std::size_t i = 1; i < l.spine_pts.size(); ++i)
            turn += std::acos(std::clamp(dot(l.spine_pts[i - 1].tangent, l.spine_pts[i].tangent), -1.f, 1.f));
        const double len = l.spine_pts.back().arc_s;
        sampling_weight[id] = (l.recessed_base ? .88 : 1.) * (len + (anime ? .52 * mean_length * turn : 0.));
    }
    const auto enqueue = [&](U32 id) {
        if (row_counts[id] < locks[id].spine_pts.size() && (!anime || row_counts[id] < 32u) &&
            (!anime || plans[id][row_counts[id] + 1].turn <=
             std::max(plans[id][row_counts[id]].turn, (coarse ? 24.f : 20.f) * .01745329252f)))
            resolution.emplace(sampling_weight[id] / (row_counts[id] - 1), -std::int32_t(id));
    };
    for (U32 id = 0; id < locks.size(); ++id)
        enqueue(id);
    while (remaining >= step_cost && !resolution.empty()) {
        const auto id = U32(-resolution.top().second);
        resolution.pop();
        ++row_counts[id];
        remaining -= step_cost;
        enqueue(id);
    }

    // A depth layer is complete across the asset. The base never loses
    // resolution or coverage to pay for an optional layer.
    U32 layer_count = 1;
    if (!anime && !locks.empty()) {
        U32 layer_cost = 0;
        for (const auto rows : row_counts)
            layer_cost += step_cost * (rows - 1);
        layer_count += std::min(2u, remaining / layer_cost);
    }
    MotionBuild motion{ctx, out, {}};
    const auto &src = ctx.analysis.source;
    for (U32 id = 0; id < locks.size(); ++id) {
        const auto &lock = locks[id];
        const auto witness = lock.spine_pts.front().surface.face;
        if (witness < 0 || witness >= std::ssize(src.faces))
            throw SolveError(MTG_INTERNAL_ERROR, "Ribbon root has no source face witness");
        const auto component = src.faces[witness].component;
        auto stations = ribbon_row_stations(anime ? row_counts[id] : U32(lock.spine_pts.size()), row_counts[id]);
        auto emission = anime ? sample_vroid_lock(lock, row_counts[id], plans[id][row_counts[id]]) : align_ribbon_guide(lock, stations);
        std::vector<std::array<Vec3f, 4>> undercoat;
        if (anime && lock.recessed_base) {
            undercoat = fit_undercoat(emission, src);
            stations.resize(undercoat.size());
        }
        motion.append_ribbon_guide(emission, id, component);
        std::vector<float> arc;
        arc.reserve(stations.size());
        for (const auto i : stations)
            arc.push_back(float(emission.spine_pts[i].arc_u));
        const auto repair_degenerate_anime_rows = [](std::vector<CardV2Row> &rows, const ParsedRibbonLock &emission,
                                                     std::span<const U32> stations, const CanonicalFrame &frame) {
            if (rows.size() < 3)
                return;
            const std::size_t rings = rows.size() - 1;
            const float eps = frame.canonical_mm(.004f);
            const auto row_center = [](const CardV2Row &r) { return (r.position[0] + r.position[2]) * .5f; };
            for (std::size_t j = 0; j < rings; ++j) {
                auto &pos = rows[j].position;
                const auto &sp = emission.spine_pts[stations[std::min(j, stations.size() - 1)]];
                Vec3f across = pos[2] - pos[0];
                float w = length(across);
                Vec3f b = w > eps ? across * (1.f / w) : sp.binormal;
                if (length(b) < .5f) b = Vec3f{1.f, 0.f, 0.f};
                b = unit(b);
                Vec3f t = sp.tangent;
                if (j + 1 < rings) {
                    const Vec3f dt = row_center(rows[j + 1]) - row_center(rows[j]);
                    if (length(dt) > eps) t = unit(dt);
                } else if (j > 0) {
                    const Vec3f dt = row_center(rows[j]) - row_center(rows[j - 1]);
                    if (length(dt) > eps) t = unit(dt);
                }
                Vec3f n = sp.normal - b * dot(sp.normal, b);
                if (length(n) < .25f) n = cross(b, t);
                if (length(n) < .25f) n = cross(b, std::abs(b.z) < .9f ? Vec3f{0.f, 0.f, 1.f} : Vec3f{0.f, 1.f, 0.f});
                n = unit(n);
                const Vec3f mid = (pos[0] + pos[2]) * .5f;
                const float min_w = std::max(w, 4.f * eps);
                if (w < 4.f * eps) {
                    pos[0] = mid - b * (.5f * min_w);
                    pos[2] = mid + b * (.5f * min_w);
                }
                const float min_h = std::max(.03f * min_w, 3.f * eps);
                const auto too_close_to_chord = [&](Vec3f p) {
                    const float d0 = length(p - pos[0]);
                    const float d2 = length(p - pos[2]);
                    const float perp = length(cross(p - pos[0], b));
                    return d0 < 2.f * eps || d2 < 2.f * eps || perp < 2.f * eps;
                };
                if (too_close_to_chord(pos[1]))
                    pos[1] = mid + n * min_h;
                if (too_close_to_chord(pos[3]) || length(pos[3] - pos[1]) < 2.f * eps)
                    pos[3] = mid - n * min_h;
            }
            for (std::size_t j = 1; j < rings; ++j) {
                const Vec3f prev = row_center(rows[j - 1]);
                const Vec3f cur = row_center(rows[j]);
                const Vec3f dir = unit(emission.spine_pts[stations[std::min(j, stations.size() - 1)]].tangent);
                if (length(cur - prev) <= 2.f * eps) {
                    const Vec3f shift = dir * (4.f * eps);
                    for (auto &v : rows[j].position) v = v + shift;
                }
                for (unsigned k = 0; k < 4; ++k) {
                    if (length(rows[j].position[k] - rows[j - 1].position[k]) <= 2.f * eps)
                        rows[j].position[k] = rows[j].position[k] + dir * (4.f * eps);
                }
            }
            const Vec3f pen = row_center(rows[rings - 1]);
            Vec3f &apex = rows[rings].position[0];
            const auto apex_bad = [&]() {
                if (length(apex - pen) <= 3.f * eps) return true;
                for (unsigned k = 0; k < 4; ++k) {
                    const Vec3f a = rows[rings - 1].position[k];
                    const Vec3f b = rows[rings - 1].position[(k + 1) % 4];
                    if (length(cross(b - a, apex - a)) <= eps * eps) return true;
                }
                return false;
            };
            if (apex_bad()) {
                Vec3f dir = emission.spine_pts[stations.back()].tangent;
                if (rings >= 2 && length(pen - row_center(rows[rings - 2])) > eps)
                    dir = unit(pen - row_center(rows[rings - 2]));
                apex = pen + dir * std::max(length(apex - pen), 6.f * eps);
            }
        };

        auto layers = ribbon_rows(ctx, emission, lock.owner_faces, stations, anime, layer_count, undercoat);
        constexpr std::array<U32, 3> roles{AH_CARD_LAYER_BASE, AH_CARD_LAYER_BODY, AH_CARD_LAYER_LINING};
        for (U32 layer = 0; layer < layer_count; ++layer) {
            const auto role = anime && !lock.recessed_base ? U32(AH_CARD_LAYER_BODY) : roles[layer];
            auto &rows = layers[layer];
            AhCardsV2CardRange range{};
            range.structural_lock_id = id;
            range.component_id = component;
            range.feature_role = out.motion_guides[id].feature_role;
            range.layer_role = role;
            const bool capped = anime && lock.terminal == RibbonTerminal::blunt;
            range.tip_archetype = lock.terminal == RibbonTerminal::blunt ? AH_CARD_V2_TIP_BLUNT :
                                  (anime || lock.has_terminal_apex) ? AH_CARD_V2_TIP_TAPERED : AH_CARD_V2_TIP_UNOBSERVED;
            range.tile_index = anime ? card_v2_tile_for_lock(ctx, role, id) :
                choose_tile(ctx, role, role == AH_CARD_LAYER_BODY ? Tier::body : Tier::foundation, hash32(id ^ ctx.options.seed));
            if (capped) {
                range.flags |= AH_CARD_V2_RANGE_LOFT_CAPS;
                range.is_closed_tube = 1;
            }
            bool emitted_ok = anime && !capped ? append_anime_blade_v2(ctx, rows, range, out) :
                append_card_v2_grid(ctx, rows, anime ? 4u : 3u, range, out);
            if (!emitted_ok && anime && !capped) {
                repair_degenerate_anime_rows(rows, emission, stations, src.frame);
                emitted_ok = append_anime_blade_v2(ctx, rows, range, out);
            }
            if (!emitted_ok)
                throw SolveError(MTG_INTERNAL_ERROR, ("Parsed ribbon lock " + std::to_string(id) + " cannot form a nondegenerate Cards v2 strip").c_str());
            auto &emitted = out.cards.back();
            if (capped) {
                // Keep caps in the triangle-only suffix used by existing Cards v2 readers.
                out.quad_indices.resize(out.quad_indices.size() - 8);
                out.quad_index_uv.resize(out.quad_index_uv.size() - 16);
                emitted.quad_index_count -= 8;
            }
            auto tile = ctx.tiles[emitted.tile_index];
            // Parsed strips already model the root taper and underlap. Start
            // after the atlas fade so a closed crown does not become transparent.
            if (!anime)
                tile.v0 = std::lerp(tile.v0, tile.v1, atlas_root_fade);
            map_ribbon_strip_arc(tile, arc, anime ? 4u : 3u, emitted, out);
            motion.append_ribbon_rows(id, stations, rows, anime);
        }
    }
    motion.finish(true, locks);
}
#endif

std::vector<PlaitAxis> measured_plait_axes(const StructuralAnalysis &analysis, const GroomDraft &draft) {
    const auto &src = analysis.source;
    const auto &flow = analysis.flow;
    const auto &graph = flow.braids;
    const float R = src.cranial.skull_radius;
    std::vector<PlaitAxis> axes;
    if (graph.sections.empty() || graph.section_by_face.empty())
        return axes;

    // A split lumen can have several nodes in a band. Union only axial links
    // and measured logical ownership: a counter-winding pair is not a join.
    std::vector<U32> parent(graph.sections.size());
    std::iota(parent.begin(), parent.end(), 0u);
    auto root = [&](U32 i) {
        while (parent[i] != i)
            i = parent[i] = parent[parent[i]];
        return i;
    };
    std::map<FaceId, U32> by_owner;
    auto owner = [&](FaceId f) { return f < 0 || flow.plait_by_face.empty() ? invalid_id : flow.plait_by_face[f]; };
    for (U32 i = 0; i < parent.size(); ++i) {
        auto id = owner(graph.sections[i].anchor);
        if (id >= 0)
            parent[i] = by_owner.try_emplace(id, i).first->second;
    }
    for (auto edge : graph.links) {
        if (edge.kind == BraidSectionLinkKind::counter_winding_pair)
            continue;
        auto a = root(edge.from), b = root(edge.to);
        auto x = owner(graph.sections[a].anchor), y = owner(graph.sections[b].anchor);
        if (x >= 0 && y >= 0 && x != y)
            continue;
        if (x < 0)
            std::swap(a, b);
        parent[b] = a;
    }
    struct Band {
        std::vector<int> nodes;
        std::vector<const SurfaceSample *> skin;
        std::vector<Vec3f> fibers;
    };
    std::map<U32, std::map<int, Band, std::greater<>>> groups;
    for (U32 i = 0; i < parent.size(); ++i)
        groups[root(i)][graph.sections[i].band].nodes.push_back(int(i));
    auto bin = [&](FaceId f) -> Band * {
        if (f < 0)
            return nullptr;
        int id = graph.section_by_face[f];
        return id < 0 ? nullptr : &groups[root(id)][graph.sections[id].band];
    };
    for (auto &q : src.exterior_cloud.samples)
        if (auto *b = bin(q.ref.face))
            b->skin.push_back(&q);
    for (auto &c : std::span(draft.curves).subspan(draft.guide_curve_count))
        for (auto &q : std::span(draft.points).subspan(c.points.first, c.points.count))
            if (auto *b = bin(q.sample.support.face))
                b->fibers.push_back(q.sample.position);
    auto percentile = [](std::vector<float> &v, float p, float fallback) {
        if (v.empty())
            return fallback;
        auto it = v.begin() + std::size_t(p * (v.size() - 1));
        std::nth_element(v.begin(), it, v.end());
        return *it;
    };
    for (auto &[id, bands] : groups) {
        if (bands.size() < 3)
            continue;
        auto key = owner(graph.sections[id].anchor);
        PlaitAxis axis{key >= 0 ? key : graph.sections[id].anchor, {}, {}};
        auto &rail = axis.stations;
        for (auto &[number, b] : bands) {
            int index = b.nodes.front();
            float largest = 0;
            bool peak = false;
            for (int j : b.nodes) {
                auto &s = graph.sections[j];
                auto e = s.bounds.max - s.bounds.min;
                if (e.x * e.y > largest) {
                    largest = e.x * e.y;
                    index = j;
                }
                peak |= (s.lobe_evidence & braid_radial_peak) != 0;
            }
            const auto &s = graph.sections[index];
            auto p = s.center;
            std::vector<float> skin, fibers;
            auto dist = [&](Vec3f v) { return std::hypot(v.x - p.x, v.y - p.y); };
            for (auto q : b.skin)
                skin.push_back(dist(q->position));
            for (auto q : b.fibers)
                if (dist(q) < .5f * R)
                    fibers.push_back(dist(q));
            float w = percentile(skin, .87f, .49f * std::sqrt(largest));
            w = std::lerp(w, std::clamp(percentile(fibers, .85f, w), .8f * w, 1.2f * w), .24f);
            rail.push_back(
                {p, std::clamp(w, .05f * R, .47f * R), {s.anchor, {1.f / 3, 1.f / 3, 1.f / 3}}, index, peak});
        }
        axis.hem = rail.size() - 1;
        // Follow the local cloud beyond the last graph band. Ownership is
        // strong evidence, not a requirement at an unclassified tassel.
        for (int i = 0; i < 48; ++i) {
            const auto &last = rail.back();
            auto predicted = last.center;
            predicted.z -= .09f * R;
            std::vector<const SurfaceSample *> sites;
            Vec3f sum{};
            float mass = 0;
            visit_sites(src.exterior_cloud, predicted, std::clamp(last.radius * 1.75f, .20f * R, .43f * R),
                        [&](U32, const SurfaceSample &q, Vec3f d, float d2) {
                            auto other = owner(q.ref.face);
                            if (std::abs(d.z) > .054f * R || (other >= 0 && other != axis.anchor))
                                return;
                            float w = (other == axis.anchor ? 2.f : 1.f) / (.035f + d2 / (R * R));
                            sum = sum + q.position * w;
                            mass += w;
                            sites.push_back(&q);
                        });
            if (sites.size() < 4)
                break;
            auto next = sum * (1.f / mass);
            next.z = predicted.z;
            if (length(next - predicted) > .17f * R)
                break;
            std::vector<float> widths;
            for (auto q : sites)
                widths.push_back(length(q->position - next));
            float w = std::clamp(percentile(widths, .85f, last.radius), .045f * R, last.radius * 1.3f);
            rail.push_back({next, w, sites.front()->ref, invalid_id, false});
        }
        // Fair the axis separately from its scalloped radial envelope.
        for (int pass = 0; pass < 3; ++pass) {
            auto old = rail;
            for (std::size_t i = 1; i + 1 < rail.size(); ++i)
                rail[i].center = old[i].center * .5f + (old[i - 1].center + old[i + 1].center) * .25f;
        }
        axes.push_back(std::move(axis));
    }
    return axes;
}

// Hero and halo share one public layer. Resolve the private atlas bands
// here so the groom backend never has to duplicate tile layout arithmetic.
U32 realistic_breakup_tile(const CardV2Context &ctx, U32 lock, bool stray) {
    return choose_tile(ctx, AH_CARD_LAYER_BREAKUP, stray ? Tier::stray : Tier::hero, hash32(lock ^ ctx.options.seed));
}

void finish_realistic_motion(const CardV2Context &ctx, CardV2Geometry &out, std::span<const FaceId> plaits) {
    MotionBuild{ctx, out, {}}.finish();
    // Preserve loose and gathered-tail grouping. A hanging plait is one cage
    // even if its stations cross Y=0 or never enter a lateral tail domain.
    // Merge any legacy-classified braid guide (whose plait id is unset) into
    // the nearest active plait cage so one physical braid never splits into two cages.
    const auto &source = ctx.analysis.source;
    const auto &frame = source.frame;
    const auto &cranial = source.cranial;
    const auto position = [&](const AhCardsMotionGuide &g, U32 k) {
        const auto &pt = out.motion_points[g.first_point + k];
        return (frame.canonical_position({pt.position[0], pt.position[1], pt.position[2]}) -
                cranial.head_center) * (1.f / cranial.skull_radius);
    };
    // Use only measured, visible lobe segments as donors. A single close
    // tip or a shared hidden route cannot transfer ownership to another rope.
    struct Segment { Vec3f a, delta; float inverse_length_sq; };
    std::map<FaceId, std::vector<Segment>> tracks;
    for (U32 id = 0; id < out.motion_guides.size(); ++id) {
        if (plaits[id] < 0)
            continue;
        const auto &g = out.motion_guides[id];
        for (U32 k = g.emergence_index + 1; k < g.point_count; ++k) {
            const auto a = position(g, k - 1), delta = position(g, k) - a;
            const float length_sq = dot(delta, delta);
            if (length_sq > 1e-12f)
                tracks[plaits[id]].push_back({a, delta, 1.f / length_sq});
        }
    }

    std::map<std::pair<bool, U32>, U32> groups;
    for (U32 id = 0; id < out.motion_guides.size(); ++id) {
        auto &g = out.motion_guides[id];
        FaceId plait_id = plaits[id];
        const bool classified = g.group_kind == AH_CARD_MOTION_BRAID;
        if (plait_id < 0 && !tracks.empty() && (classified || position(g, g.point_count - 1).z < -.73f)) {
            float best = std::numeric_limits<float>::infinity();
            const U32 count = g.point_count - g.emergence_index;
            const U32 first = g.emergence_index + count / 3;
            for (const auto &[pid, segments] : tracks) {
                U32 near_count = 0;
                float error = 0.f;
                for (U32 k = first; k < g.point_count; ++k) {
                    const auto p = position(g, k);
                    float gap = std::numeric_limits<float>::infinity();
                    for (const auto &s : segments) {
                        const auto v = p - s.a;
                        const auto d = v - s.delta * std::clamp(dot(v, s.delta) * s.inverse_length_sq, 0.f, 1.f);
                        gap = std::min(gap, dot(d, d));
                    }
                    error += gap;
                    near_count += gap < .32f * .32f;
                }
                if (error < best && (classified || (near_count >= 2 && 2 * near_count >= g.point_count - first))) {
                    best = error;
                    plait_id = pid;
                }
            }
        }
        const bool braid = plait_id >= 0;
        if (braid) {
            g.group_kind = AH_CARD_MOTION_BRAID;
            g.throat_index = int(g.emergence_index);
        }
        const auto key = std::pair{braid, braid ? U32(plait_id) : g.motion_group_id};
        g.motion_group_id = groups.try_emplace(key, U32(groups.size())).first->second;
    }
    for (auto &r : out.motion_rows)
        r.motion_group_id = out.motion_guides[r.guide_id].motion_group_id;
    out.motion.group_count = U32(groups.size());
}
} // namespace mtg
#endif
