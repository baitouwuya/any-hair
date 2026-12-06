#ifndef __EMSCRIPTEN__
#include "card_v2_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <tuple>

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

struct Fiber {
    float x, phase, amplitude, frequency, group_phase, group_wave, fork;
    float start, end, radius, id, shade, depth;
};
std::vector<Fiber> fibers_for(const TileSpec &t, U32 key) {
    const bool dense = t.bundle == Bundle::dense, body = t.bundle == Bundle::body,
               stray = t.bundle == Bundle::stray;
    const int high = dense ? 110 : body ? 48 : stray ? 5 : 16;
    const int low = dense ? 65 : body ? 20 : stray ? 2 : 8;
    const int count = int(std::lround(std::lerp(float(high), float(low), t.rank)));
    const int groups = 2 + int(hash32(key) % 3u);
    std::vector<Fiber> result;
    for (int i = 0; i < count; ++i) {
        const U32 k = hash32(key + U32(i));
        const float lane = (float(i) + .22f + .56f * noise(k)) / float(count);
        const int group = std::min(groups - 1, int(lane * float(groups)));
        const float bank = (float(group) + .5f) / float(groups);
        const U32 g = hash32(key ^ U32(group + 200));
        const float x = .10f + .8f * (body ? std::lerp(bank, lane, .48f) : lane);
        const float edge = std::abs(2.f * lane - 1.f);
        result.push_back({x, tau * noise(k + 1),
                          (stray   ? .065f
                           : dense ? .009f
                                   : .026f) *
                              (.4f + noise(k + 2)),
                          .58f + noise(k + 3), tau * noise(g), dense ? .012f : .029f,
                          (bank - .5f) * (body ? .14f : .045f), .002f + .021f * noise(k + 4),
                          .99f - .09f * edge * edge - .15f * noise(k + 5) - .035f * noise(g + 1),
                          (dense   ? 1.65f / float(count)
                           : body  ? .012f
                           : stray ? .006f
                                   : .009f) *
                              (.79f + .42f * noise(k + 6)),
                          (float(i) + .5f) / float(count), .78f + .19f * noise(k + 7), noise(k + 8)});
    }
    return result;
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

// Propagate the nearest wavefront payload inside this tile. Flow includes its angle in A;
// albedo alpha and attribute occupancy stay exactly as rasterized. No cross-tile reads.
void dilate(CardV2Storage &s, const TileSpec &t, int stride, std::vector<std::uint8_t> &occupied) {
    const int w = t.x1 - t.x0, h = t.y1 - t.y0;
    const auto offset = [&](int i) { return std::size_t((t.y0 + i / w) * stride + t.x0 + i % w) * 4; };
    std::vector<int> current, next;
    const auto neighbors = [&](int i, auto visit) {
        if (i % w)
            visit(i - 1);
        if (i % w + 1 < w)
            visit(i + 1);
        if (i >= w)
            visit(i - w);
        if (i + w < w * h)
            visit(i + w);
    };
    for (int i = 0; i < w * h; ++i)
        if (occupied[i]) {
            bool edge = false;
            neighbors(i, [&](int j) { edge |= !occupied[j]; });
            if (edge)
                current.push_back(i);
        }
    for (int step = 0; step < 10 && !current.empty(); ++step) {
        next.clear();
        for (int i : current)
            neighbors(i, [&](int j) {
                if (occupied[j])
                    return;
                occupied[j] = 1;
                const auto src = offset(i), dst = offset(j);
                for (int p = 0; p < 3; ++p)
                    if (!s.pixels[p].empty()) {
                        auto *data = s.pixels[p].data();
                        std::copy_n(data + src, p == 1 ? 4 : 3, data + dst);
                    }
                next.push_back(j);
            });
        current.swap(next);
    }
}

void paint_tile(const CardV2Options &o, CardV2Storage &s, U32 i) {
    const auto t = tile_spec(o, i);
    const auto fibers = fibers_for(t, hash32(o.seed ^ (i * 0x9e3779b9u)));
    const int w = t.x1 - t.x0, h = t.y1 - t.y0, uw = w - 2 * t.gx - 1, vh = h - 2 * t.gy - 1;
    const bool opaque = o.material == AH_CARD_MATERIAL_OPAQUE_GRADIENT;
    std::vector<std::uint8_t> occupied(std::size_t(w) * h);
    std::vector<Pixel> row(w);
    for (int y = 0; y < h; ++y) {
        const float v = sat(float(y - t.gy) / float(vh)); // Low V is the root in append_card_v2_grid.
        std::fill(row.begin(), row.end(), Pixel{});
        for (const auto &f : fibers) {
            const float fade = smooth((v - f.start) * 55.f) * smooth((f.end - v) * 45.f);
            if (!fade)
                continue;
            const float a = tau * f.frequency * v + f.phase, b = tau * v + f.group_phase;
            const float center = float(t.gx) + float(uw) * (f.x + f.group_wave * std::sin(b) +
                                                            f.amplitude * std::sin(a) + f.fork * v * v);
            const float du =
                tau * (f.frequency * f.amplitude * std::cos(a) + f.group_wave * std::cos(b)) + 2.f * f.fork * v;
            const float radius = f.radius * float(uw) * std::lerp(1.f, .47f, v) * std::lerp(.35f, 1.f, fade);
            const int lo = std::max(t.gx, int(std::ceil(center - radius - .5f)));
            const int hi = std::min(w - 1 - t.gx, int(std::floor(center + radius + .5f)));
            for (int x = lo; x <= hi; ++x) {
                const float d = float(x) - center;
                // Integrate the intersection with the texel, including subpixel-width fibers.
                const float alpha = fade * sat(std::min(d + .5f, radius) - std::max(d - .5f, -radius));
                auto &p = row[x];
                p.coverage += (1.f - p.coverage) * alpha;
                const float weight = alpha * (.6f + .4f * f.depth);
                if (weight > p.weight) {
                    p.weight = weight;
                    p.fiber = &f;
                    p.lateral = std::clamp(d / radius, -1.f, 1.f);
                    p.slope = du * (float(uw) / float(o.atlas_width)) / (float(vh) / float(o.atlas_height));
                }
            }
        }
        for (int x = 0; x < w; ++x) {
            const auto &p = row[x];
            float coverage = p.coverage;
            if (t.bundle == Bundle::dense && x >= t.gx && x < w - t.gx) {
                // A continuous underlayer gives lining a reproducible optical core even
                // when many fine fibers project onto a single low-resolution texel.
                const float u = float(x - t.gx) / float(uw);
                const float edge = std::min(u, 1.f - u);
                const float core =
                    .97f * smooth((edge - .12f) / .10f) * smooth(v / .034f) * smooth((.83f - v) / .15f);
                coverage = std::max(coverage, core);
            }
            const auto alpha = unorm(coverage);
            const float light = p.fiber ? p.fiber->shade * (1.f - .09f * std::abs(p.lateral)) : .86f;
            const float linear = light * (.58f + .22f * v + .09f * std::sin(3.14159f * v));
            const auto tone = unorm(1.055f * std::pow(linear, 1.f / 2.4f) - .055f);
            const auto off = std::size_t((y + t.y0) * int(o.atlas_width) + t.x0 + x) * 4;
            write_pixel(s, off, 0, {tone, tone, tone, opaque ? std::uint8_t(255) : alpha});
            const auto n = unit(Vec3f{.45f * p.lateral, -.45f * p.lateral * p.slope, 1.f});
            write_pixel(s, off, 1,
                        {unorm(.5f + .5f * n.x), unorm(.5f + .5f * n.y), unorm(.5f + .5f * n.z),
                         unorm(std::atan2(1.f, p.slope) / tau)});
            write_pixel(s, off, 2,
                        {unorm(p.fiber ? p.fiber->id : 0.f), unorm(v),
                         unorm(p.fiber ? .15f + .72f * p.fiber->depth + .12f * (1.f - std::abs(p.lateral)) : .5f),
                         alpha});
            occupied[y * w + x] = alpha != 0;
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
std::vector<Candidate> coverage_order(const CardV2Context &ctx, Tier tier) {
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

struct Rail {
    std::vector<CardV2Sample> samples;
    std::vector<float> arc;
    StructuralHem local_hem;
    U32 flags{};
    float turn{}, width{};
};
Rail prepare_rail(const CardV2Context &ctx, const StructuralGuideView &g, float mm) {
    Rail rail;
    rail.samples = sample_card_v2_rail(ctx, g, 32, 8.f * mm, rail.flags);
    if (!g.hem)
        rail.local_hem = probe_structural_hem(ctx.analysis, g);
    auto &samples = rail.samples;
    rail.arc.resize(samples.size());
    std::vector<float> widths;
    std::vector<LinearRgb> pigment;
    Vec3f previous{};
    for (std::size_t i = 0; i < samples.size(); ++i) {
        auto &s = samples[i];
        const auto &source = g.points[i * (g.points.size() - 1) / (samples.size() - 1)];
        const SurfaceFilter filter{source.outward, .40f, g.component};
        if (const auto hit =
                nearest_exterior_seeded(ctx.analysis.source, s.section.pos, 2.f * mm, filter, source.support.face))
            s.color = sample_base_color(ctx.mesh, hit->ref, ctx.solve.fallback_color);
        else if (source.support.face < 0 ||
                 ctx.analysis.source.faces.at(source.support.face).classification != FaceClass::exterior)
            s.color = ctx.solve.fallback_color;
        pigment.push_back(s.color);
        widths.push_back(s.section.right - s.section.left);
        if (i) {
            const auto delta = s.section.pos - samples[i - 1].section.pos;
            const float distance = length(delta);
            rail.arc[i] = rail.arc[i - 1] + distance;
            if (distance > 0) {
                const auto dir = delta * (1.f / distance);
                if (length(previous) > .5f)
                    rail.turn += std::acos(std::clamp(dot(dir, previous), -1.f, 1.f));
                previous = dir;
            }
        }
    }
    // Local robust estimator removes a single dark/bright sample without bleaching black hair.
    for (std::size_t i = 0; i < samples.size(); ++i)
        for (std::size_t c = 0; c < 3; ++c) {
            const float a = pigment[i ? i - 1 : i][c], b = pigment[i][c],
                        d = pigment[std::min(i + 1, samples.size() - 1)][c];
            samples[i].color[c] =
                std::max(0.f, .7f * std::clamp(b, std::min(a, d), std::max(a, d)) + .15f * (a + d));
        }
    std::ranges::sort(widths);
    rail.width = widths[widths.size() / 2];
    return rail;
}

struct Section {
    Vec3f pos, normal, lateral;
    LinearRgb color;
    float left, right, front;
};
Section at_arc(const Rail &rail, float v) {
    const auto &arc = rail.arc;
    const float dist = v * arc.back();
    const auto it = std::upper_bound(arc.begin() + 1, arc.end() - 1, dist);
    const auto j = std::size_t(it - arc.begin());
    const float f = arc[j] > arc[j - 1] ? sat((dist - arc[j - 1]) / (arc[j] - arc[j - 1])) : 1.f;
    const auto &a = rail.samples[j - 1], &b = rail.samples[j];
    const auto &s = a.section, &t = b.section;
    const auto n = unit(s.normal * (1.f - f) + t.normal * f);
    const auto l = s.lateral * (1.f - f) + t.lateral * f;
    Section result{s.pos * (1.f - f) + t.pos * f,
                   n,
                   unit(l - n * dot(l, n)),
                   {},
                   std::lerp(s.left, t.left, f),
                   std::lerp(s.right, t.right, f),
                   std::lerp(s.depth ? s.depth->y : 0.f, t.depth ? t.depth->y : 0.f, f)};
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

bool emit_strip(const CardV2Context &ctx, CardV2Geometry &out, const StructuralGuideView &g, const Rail &rail,
                Tier tier, U32 role, int bank, int banks, U32 key, U32 allowance, float mm) {
    const bool base = tier == Tier::foundation, body = tier == Tier::body, fly = tier == Tier::stray;
    const bool curled = g.feature == FeatureKind::decorative_curl || g.feature == FeatureKind::drill;
    const U32 columns =
        allowance >= 24 && (base || (body && curled)) && rail.width / float(banks) > 4.5f * mm ? 3u : 2u;
    const U32 cost = 2 * (columns - 1);
    const U32 desired =
        U32(std::clamp(std::lround(7.f + rail.arc.back() / (10.f * mm) + 3.f * rail.turn), 7L, 18L));
    const U32 count = std::min(desired, 1 + allowance / cost);
    if (count < 7)
        return false;
    auto range = card_v2_range(ctx, g, role, false);
    range.flags |= rail.flags;
    range.tile_index = choose_tile(ctx, role, tier, key);
    const bool tapered = range.tip_archetype == AH_CARD_V2_TIP_TAPERED;
    const bool blunt = range.tip_archetype == AH_CARD_V2_TIP_BLUNT || range.tip_archetype == AH_CARD_V2_TIP_MULTI;
    const float ratio = blunt                                  ? .70f + .15f * noise(key)
                        : (fly || (tapered && !base && !body)) ? .28f + .20f * noise(key)
                                                               : .48f + .24f * noise(key);
    const float fraction = base ? .99f : body ? std::min(1.f, 1.20f / float(banks)) : fly ? .14f : .42f;
    const float bank_u = base   ? .5f
                         : body ? (float(bank) + .5f) / float(banks)
                         : fly  ? (noise(key + 1) < .5f ? .13f : .87f)
                                : .25f + .5f * noise(key + 1);
    const float phase = tau * noise(key + 2);
    const float lift = role == AH_CARD_LAYER_LINING ? -.28f
                       : base                       ? -.10f
                       : body                       ? .32f + .15f * float(bank)
                       : fly                        ? 1.65f
                                                    : .98f;
    const float margin = mm * ctx.solve.head_clearance_mm;
    const float start = base ? 0.f : (body ? .032f : .068f) * noise(key + 3);
    const auto mid = at_arc(rail, (1.f + start) * .5f);
    const float mid_width = (mid.right - mid.left) * fraction;
    const float last_step = (1.f - start) * rail.arc.back() / float(count - 1);
    std::vector<CardV2Row> rows(count);
    std::vector<Vec3f> normals(count);
    for (U32 i = 0; i < count; ++i) {
        const float v = float(i) / float(count - 1);
        const auto s = at_arc(rail, std::lerp(start, 1.f, v));
        const float span = s.right - s.left;
        const float end = smooth((v - .53f) / .47f);
        const float width = std::min(span, std::lerp(span * fraction, mid_width * ratio, end));
        const float wave = std::sin(phase + tau * .72f * v);
        const float drift = base ? 0.f : (fly ? .078f : .025f) * wave * smooth(v);
        const float center = std::clamp(s.left + span * (bank_u + drift), s.left + width * .5f,
                                        std::max(s.left + width * .5f, s.right - width * .5f));
        const float roll = (base ? .035f : .10f) * wave;
        const float camber = std::min(.09f * width, .70f * mm);
        const auto tang = unit(cross(s.normal, s.lateral));
        normals[i] = s.normal;
        const float proud = mm * (lift + (fly ? .72f : base ? .02f : .15f) * wave * smooth(v));
        auto &row = rows[i];
        row.color = s.color;
        for (U32 c = 0; c < columns; ++c) {
            const float u = float(c) / float(columns - 1), dx = (u - .5f) * width;
            const float axial = i + 1 == count ? hem_offset(*g.hem, center + dx, .32f * last_step) : 0.f;
            row.position[c] = s.pos + s.lateral * (center + dx) +
                              s.normal * (s.front + proud + roll * dx + 4.f * u * (1.f - u) * camber) +
                              tang * axial;
        }
    }
    // Move entire rows together to avoid collapsing an arch against the head. Check both
    // emitted triangles against the barrier and the transported outward orientation.
    const auto &src = ctx.analysis.source;
    for (int attempt = 0; attempt < 5; ++attempt) {
        std::vector<bool> blocked(count);
        bool clear = true;
        for (U32 i = 0; i + 1 < count; ++i)
            for (U32 c = 0; c + 1 < columns; ++c) {
                const auto a = rows[i].position[c], b = rows[i].position[c + 1], d = rows[i + 1].position[c],
                           e = rows[i + 1].position[c + 1];
                const auto normal = normals[i] + normals[i + 1];
                if (!(dot(cross(b - a, e - a), normal) > 0 && dot(cross(e - a, d - a), normal) > 0)) {
                    out.flags |= AH_CARD_V2_OUTPUT_REJECTED_RAILS;
                    return false;
                }
                if (src.explicit_head &&
                    (!clear_face(src, a, b, e, margin, 7) || !clear_face(src, a, e, d, margin, 7))) {
                    blocked[i] = blocked[i + 1] = true;
                    clear = false;
                }
            }
        if (clear)
            return append_card_v2_grid(ctx, rows, columns, range, out);
        for (U32 i = 0; i < count; ++i)
            if (blocked[i])
                for (U32 c = 0; c < columns; ++c)
                    rows[i].position[c] = rows[i].position[c] + normals[i] * (mm * float(1 + attempt));
    }
    out.flags |= AH_CARD_V2_OUTPUT_REJECTED_RAILS;
    return false;
}
} // namespace

void build_realistic_cards_v2(const CardV2Context &ctx, CardV2Geometry &out) {
    const float mm = ctx.analysis.source.frame.canonical_mm(1);
    const U32 budget = ctx.options.triangle_budget;
    const U32 target = budget <= 15000   ? budget / 42
                       : budget <= 40000 ? 357 + (budget - 15000) * 393 / 25000
                                         : budget * 750 / 40000;
    const U32 foundation = target * 32 / 100, body = target * 40 / 100, stray = target * 14 / 100;
    const std::array<U32, 4> quotas{foundation, body, target - foundation - body - stray, stray};
    std::map<std::size_t, Rail> cache;
    for (U32 pass = 0; pass < quotas.size(); ++pass) {
        const auto tier = Tier(pass);
        const auto order = coverage_order(ctx, tier);
        const U32 later = target - std::accumulate(quotas.begin(), quotas.begin() + pass + 1, 0u);
        // On unusually small support sets, keep the sparse layer proportional to actual cards.
        const U32 quota =
            tier == Tier::stray ? std::min(quotas[pass], U32((out.cards.size() * 14 + 43) / 86)) : quotas[pass];
        U32 emitted = 0;
        for (const auto &candidate : order) {
            if (emitted == quota)
                break;
            auto g = structural_guide(ctx.analysis, ctx.locks, candidate.lane);
            auto [it, fresh] = cache.try_emplace(candidate.lane);
            if (fresh)
                it->second = prepare_rail(ctx, g, mm);
            const auto &rail = it->second;
            if (!(rail.arc.back() > 0 && rail.width > 0)) {
                out.flags |= AH_CARD_V2_OUTPUT_REJECTED_RAILS;
                continue;
            }
            if (!g.hem)
                g.hem = &rail.local_hem;
            int banks = tier == Tier::body ? std::clamp(int(std::ceil(rail.width / (3.5f * mm))), 1, 4) : 1;
            banks = std::min(banks, int(quota - emitted));
            for (int bank = 0; bank < banks; ++bank) {
                const auto used = U32(out.indices.size() / 3);
                const U32 reserve =
                    12 * (later + quota - emitted - 1); // Minimum 7 rows x 2 columns per future strip.
                if (used > budget || budget - used < reserve + 12)
                    break;
                const U32 role = tier == Tier::foundation
                                     ? (emitted % 3 == 0 ? AH_CARD_LAYER_LINING : AH_CARD_LAYER_BASE)
                                 : tier == Tier::body ? AH_CARD_LAYER_BODY
                                                      : AH_CARD_LAYER_BREAKUP;
                if (emit_strip(ctx, out, g, rail, tier, role, bank, banks, hash32(candidate.tie + U32(bank)),
                               budget - used - reserve, mm))
                    ++emitted;
            }
        }
    }
}
} // namespace mtg
#endif
