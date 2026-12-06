#ifndef __EMSCRIPTEN__
#include "card_v2_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <map>
#include <queue>
#include <tuple>
#include <unordered_map>

namespace mtg {
namespace {
using namespace structural_math;
using U32 = std::uint32_t;

constexpr float tau = 2.f * std::numbers::pi_v<float>;
constexpr U32 all_tile_roles = AH_CARD_V2_TILE_BASE | AH_CARD_V2_TILE_BODY |
                                AH_CARD_V2_TILE_BREAKUP | AH_CARD_V2_TILE_LINING;

U32 hash32(U32 x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

float noise(U32 x) { return float(hash32(x) >> 8) * 0x1p-24f; }
float saturate(float x) { return std::clamp(x, 0.f, 1.f); }
float smooth_step(float x) {
    x = saturate(x);
    return x * x * (3.f - 2.f * x);
}
std::uint8_t byte(float x) { return std::uint8_t(saturate(x) * 255.f + .5f); }
std::uint8_t srgb_byte(float x) {
    x = saturate(x);
    return byte(x < .0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.f / 2.4f) - .055f);
}

struct TilePixels {
    U32 x0, y0, x1, y1;
    U32 gutter_x, gutter_y;
};

TilePixels anime_tile_pixels(const CardV2Options &o, U32 tile) {
    if (!o.tile_count || tile >= o.tile_count || !o.atlas_width || !o.atlas_height)
        throw SolveError(MTG_INTERNAL_ERROR, "Invalid anime atlas tile domain");
    const U32 x0 = tile * o.atlas_width / o.tile_count;
    const U32 x1 = (tile + 1u) * o.atlas_width / o.tile_count;
    const U32 gutter_x = std::clamp(o.atlas_width / 256u, 2u, 8u);
    const U32 gutter_y = std::clamp(o.atlas_height / 256u, 2u, 8u);
    if (x1 <= x0 + 2u * gutter_x + 1u || o.atlas_height <= 2u * gutter_y + 1u)
        throw SolveError(MTG_INTERNAL_ERROR, "Anime atlas tile has no writable interior");
    return {x0, 0, x1, o.atlas_height, gutter_x, gutter_y};
}

void write_pixel(CardV2Storage &storage, std::size_t offset, U32 plane,
                 std::array<std::uint8_t, 4> value) {
    auto &pixels = storage.pixels[plane];
    if (!pixels.empty())
        std::copy(value.begin(), value.end(), pixels.data() + offset);
}

void dilate_alpha_tile(const CardV2Options &o, CardV2Storage &storage, const TilePixels &tile,
                       std::vector<std::uint8_t> &occupied) {
    const int width = int(tile.x1 - tile.x0);
    const int height = int(tile.y1 - tile.y0);
    const auto offset = [&](int x, int y) {
        return std::size_t((int(tile.y0) + y) * int(o.atlas_width) + int(tile.x0) + x) * 4u;
    };
    const auto copy_rgb = [&](std::size_t source, std::size_t destination) {
        if (!storage.pixels[0].empty())
            std::copy_n(storage.pixels[0].data() + source, 3, storage.pixels[0].data() + destination);
        if (!storage.pixels[1].empty())
            std::copy_n(storage.pixels[1].data() + source, 4, storage.pixels[1].data() + destination);
        if (!storage.pixels[2].empty())
            std::copy_n(storage.pixels[2].data() + source, 3, storage.pixels[2].data() + destination);
    };
    const auto try_copy = [&](int destination, int source) {
        if (destination < 0 || destination >= width * height || occupied[std::size_t(destination)] ||
            source < 0 || source >= width * height || occupied[std::size_t(source)] != 1)
            return false;
        occupied[std::size_t(destination)] = 2;
        copy_rgb(offset(source % width, source / width), offset(destination % width, destination / width));
        return true;
    };
    const int steps = std::max(int(tile.gutter_x), int(tile.gutter_y)) + 2;
    for (int pass = 0; pass < steps; ++pass) {
        bool changed = false;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const int destination = y * width + x;
                if (occupied[std::size_t(destination)] != 0)
                    continue;
                const int neighbors[4] = {x > 0 ? destination - 1 : -1,
                                          x + 1 < width ? destination + 1 : -1,
                                          y > 0 ? destination - width : -1,
                                          y + 1 < height ? destination + width : -1};
                for (int source : neighbors) {
                    if (source >= 0 && occupied[std::size_t(source)] == 1) {
                        if (try_copy(destination, source)) {
                            changed = true;
                            break;
                        }
                    }
                }
            }
        }
        for (auto &value : occupied)
            if (value == 2)
                value = 1;
        if (!changed)
            break;
    }
}

void paint_anime_tile(const CardV2Options &o, CardV2Storage &storage, U32 tile_index) {
    const auto tile = anime_tile_pixels(o, tile_index);
    const U32 ix = tile.x0 + tile.gutter_x;
    const U32 ax = tile.x1 - tile.gutter_x - 1u;
    const U32 iy = tile.y0 + tile.gutter_y;
    const U32 ay = tile.y1 - tile.gutter_y - 1u;
    const U32 interior_width = std::max(1u, ax - ix);
    const U32 interior_height = std::max(1u, ay - iy);
    const U32 seed = hash32(o.seed ^ (tile_index * 0x9e3779b9u));
    const bool opaque = o.material == AH_CARD_MATERIAL_OPAQUE_GRADIENT;
    const U32 density = storage.tiles[tile_index].density_class;
    const U32 fibers = 14u + 5u * (density == AH_CARD_V2_DENSITY_DENSE ? 2u : density == AH_CARD_V2_DENSITY_MEDIUM ? 1u : 0u);
    std::vector<std::uint8_t> occupied(std::size_t(tile.x1 - tile.x0) * (tile.y1 - tile.y0));

    const float phase = tau * noise(seed ^ 0x2d7a91u);
    for (U32 y = tile.y0; y < tile.y1; ++y) {
        const float v = saturate(float(std::clamp(y, iy, ay) - iy) / float(interior_height));
        const float root = smooth_step(v / .16f);
        const float tip = smooth_step((v - .78f) / .22f);
        const float shaded = std::lerp(.76f, .90f, root) - .08f * tip;
        for (U32 x = tile.x0; x < tile.x1; ++x) {
            const bool interior = x >= ix && x <= ax && y >= iy && y <= ay;
            if (!opaque && !interior)
                continue;
            const float u = saturate(float(std::clamp(x, ix, ax) - ix) / float(interior_width));
            const float brush = .030f * std::sin(tau * (10.f * u + .09f * v) + phase) +
                                .016f * std::sin(tau * (23.f * u - .16f * v) - phase * .37f);
            const float strand_position = u * float(fibers) + .11f * std::sin(tau * (.72f * v) + phase);
            const auto strand_id = std::int32_t(std::floor(strand_position));
            const float across = 2.f * (strand_position - float(strand_id)) - 1.f;
            const float strand_jitter = noise(seed ^ U32(strand_id + 17));
            const float strand_width = .63f - .08f * v + .06f * strand_jitter;
            const float strand_alpha = saturate((strand_width - std::abs(across)) * 6.f) *
                                       smooth_step((.92f - v) * 8.f);
            const float derivative = .11f * tau * .72f * std::cos(tau * (.72f * v) + phase);
            const float ridge = std::sin(tau * strand_position);
            const auto normal = unit(Vec3f{.13f * ridge + .035f * std::sin(tau * (7.f * u) + phase),
                                           -.13f * ridge * derivative / float(fibers), 1.f});
            const float band_center = .344f + .014f * std::sin(tau * (2.f * u) + phase);
            const float band_v = (v - band_center) / .063f;
            const float highlight = std::exp(-.5f * band_v * band_v);
            const float sheen = .096f * highlight * (.95f + .05f * std::cos(tau * strand_position));
            const float tone_linear = opaque ? shaded + sheen + (1.f - .77f * highlight) * brush
                                             : shaded + sheen + brush - .032f * std::abs(across);
            const auto tone = srgb_byte(tone_linear);
            const float warmth = opaque ? (.008f * (1.f - root) + .010f * tip) : 0.f;
            const auto coverage = opaque ? std::uint8_t(255) : byte(strand_alpha);
            const auto offset = std::size_t(y) * o.atlas_width * 4u + std::size_t(x) * 4u;
            write_pixel(storage, offset, 0, {srgb_byte(tone_linear + warmth), tone,
                                            srgb_byte(tone_linear - warmth), coverage});
            write_pixel(storage, offset, 1,
                        {byte(.5f + .5f * normal.x), byte(.5f + .5f * normal.y),
                         byte(.5f + .5f * normal.z), byte(std::atan2(1.f, derivative / float(fibers)) / tau)});
            write_pixel(storage, offset, 2,
                        {byte(float(std::max(0, strand_id)) / float(fibers)), byte(v),
                         byte(.22f + .58f * highlight + .06f * (1.f + std::cos(tau * strand_position))), coverage});
            if (interior && (opaque || coverage != 0))
                occupied[std::size_t(y - tile.y0) * (tile.x1 - tile.x0) + (x - tile.x0)] = 1;
        }
    }
    if (!opaque)
        dilate_alpha_tile(o, storage, tile, occupied);
}

enum class LockTier : std::size_t { base, hero };

struct WidthRange { float low, high; };
WidthRange width_range(FeatureKind feature, LockTier tier) {
    if (feature == FeatureKind::thin_wisp || feature == FeatureKind::ahoge)
        return {6.f, 14.f};
    if (feature == FeatureKind::bang || feature == FeatureKind::cheek_petal)
        return {8.f, 24.f};
    if (feature == FeatureKind::braid_lobe)
        return tier == LockTier::base ? WidthRange{20.f, 38.f} : WidthRange{14.f, 26.f};
    return tier == LockTier::base ? WidthRange{28.f, 56.f} : WidthRange{12.f, 30.f};
}

struct Cell {
    int x, y, z;
    bool operator==(const Cell&) const = default;
};
struct CellHash {
    std::size_t operator()(const Cell &c) const noexcept {
        return hash32(U32(c.x) ^ hash32(U32(c.y) ^ hash32(U32(c.z))));
    }
};
Cell coverage_cell(Vec3f p, float scale) {
    return {int(std::floor(p.x * scale)), int(std::floor(p.y * scale)), int(std::floor(p.z * scale))};
}

struct CoverageSample {
    Vec3f position, normal;
    ComponentId component;
    float area;
};
struct CoverageSurface {
    float inverse_cell;
    std::vector<CoverageSample> samples;
    std::unordered_map<Cell, std::vector<U32>, CellHash> cells;
};

// Preserve oppositely facing surfaces and welded pieces that share a voxel.
CoverageSurface coverage_surface(const SourceAnalysis &source, float mm) {
    CoverageSurface result{1.f / (9.f * mm), {}, {}};
    const auto &cloud = source.exterior_cloud.samples;
    result.samples.reserve(cloud.size() / 8u);
    for (const auto &p : cloud) {
        const auto &face = source.faces[std::size_t(p.ref.face)];
        if (face.component < 0 || !(face.twice_area > 0.f))
            continue;
        const auto cell = coverage_cell(p.position, result.inverse_cell);
        auto &ids = result.cells[cell];
        const float area = std::min(81.f, .5f * face.twice_area / mm / mm);
        const auto match = std::find_if(ids.begin(), ids.end(), [&](U32 id) {
            const auto &sample = result.samples[id];
            return sample.component == face.component && dot(unit(sample.normal), p.normal) > .65f;
        });
        if (match == ids.end()) {
            ids.push_back(U32(result.samples.size()));
            result.samples.push_back({p.position * area, p.normal * area, face.component, area});
        } else {
            auto &sample = result.samples[*match];
            sample.position = sample.position + p.position * area;
            sample.normal = sample.normal + p.normal * area;
            sample.area += area;
        }
    }
    for (auto &sample : result.samples) {
        sample.position = sample.position * (1.f / sample.area);
        sample.normal = unit(sample.normal);
        sample.area = std::min(sample.area, 121.f);
    }
    return result;
}

struct Footprint {
    U32 sample;
    std::array<float, 2> strength;
};
enum class CoverageZone { crown, fringe, cheek, back, side, crest, left_tail, right_tail, distal };

struct CoverageRegion {
    bool cranial;
    ComponentId component;
    CoverageZone zone;
    bool operator<(const CoverageRegion &other) const {
        return std::tie(cranial, component, zone) < std::tie(other.cranial, other.component, other.zone);
    }
};

bool within_dome(const CranialFit &head, Vec3f p) {
    const auto d = p - head.head_center;
    const float r = head.skull_radius;
    const Vec3f normalized{d.x / std::max(head.head_radii.x, .80f * r),
                           d.y / std::max(head.head_radii.y, .80f * r),
                           d.z / std::max(head.head_radii.z, .90f * r)};
    return normalized.z > -.79f && dot(normalized, normalized) < 1.38f * 1.38f;
}

CoverageRegion coverage_region(const CranialFit &head, const StructuralGuideView &guide,
                               float dome_fraction, Vec3f dome_center, Vec3f distal_center, bool on_braid) {
    const float r = head.skull_radius;
    const auto feature = guide.feature;
    const auto root = guide.points.front().position - head.head_center;
    const auto tip = guide.points.back().position - head.head_center;
    const bool fringe = feature == FeatureKind::bang || feature == FeatureKind::cheek_petal;
    const bool raised = feature == FeatureKind::ahoge && std::hypot(root.x, root.y) < r && root.z > .45f * r;
    const bool long_drop = tip.z < -1.20f * r;
    const bool cranial = !on_braid && (raised || (fringe && dome_fraction > .30f) ||
        (dome_fraction > (long_drop ? .70f : .47f)));
    if (!cranial) {
        const float side = distal_center.y - head.head_center.y;
        const auto zone = side < -.34f * r ? CoverageZone::left_tail
                        : side > .34f * r ? CoverageZone::right_tail : CoverageZone::distal;
        return {false, guide.component, zone};
    }
    const auto d = dome_center - head.head_center;
    const auto zone = raised ? CoverageZone::crest : feature == FeatureKind::bang ? CoverageZone::fringe
                    : feature == FeatureKind::cheek_petal ? CoverageZone::cheek
                    : d.z > .62f * r ? CoverageZone::crown : d.x < -.30f * r || guide.posterior ? CoverageZone::back
                    : d.x > .40f * r ? CoverageZone::fringe : CoverageZone::side;
    return {true, guide.component, zone};
}

struct AnimeLaneCandidate {
    std::size_t lane;
    FeatureId feature_id;
    CoverageRegion region;
    std::vector<Footprint> footprint;
    std::array<float, 2> priority;
    float arc;
    U32 tie;
};

std::vector<AnimeLaneCandidate> collect_anime_candidates(const CardV2Context &ctx,
                                                        const CoverageSurface &surface, float mm) {
    const auto &source = ctx.analysis.source;
    const auto &flow = ctx.analysis.flow;
    const auto &braids = flow.braids;
    std::vector<std::vector<U32>> axial_links(braids.sections.size());
    for (const auto &link : braids.links)
        if (link.kind != BraidSectionLinkKind::counter_winding_pair && link.from < axial_links.size() &&
            link.to < axial_links.size())
            axial_links[link.from].push_back(link.to);
    std::vector<bool> connected_updo(flow.features.size());
    for (const auto &link : ctx.locks.updo_connections)
        for (const auto id : {link.feature_a, link.feature_b})
            if (id >= 0 && std::size_t(id) < connected_updo.size())
                connected_updo[std::size_t(id)] = true;
    std::unordered_map<ComponentId, float> longest;
    std::vector<float> feature_lengths(flow.features.size());
    std::vector<AnimeLaneCandidate> candidates;
    candidates.reserve(ctx.locks.eligible.size());
    std::vector<std::array<float, 2>> strengths(surface.samples.size());
    std::vector<U32> touched;
    for (const auto lane : ctx.locks.eligible) {
        const auto guide = structural_guide(ctx.analysis, ctx.locks, lane);
        if (guide.structural_lock_id < 0 || std::size_t(guide.structural_lock_id) >= ctx.locks.representative.size())
            continue;
        const auto points = guide.points;
        const float radius = mm * (.51f * width_range(guide.feature, LockTier::base).high + 1.5f);
        const float hero_radius = mm * (.48f * width_range(guide.feature, LockTier::hero).high + 1.5f);
        const float hero_radius_scale = (radius * radius) / (hero_radius * hero_radius);
        const SurfaceRef entry = guide.scalp_route.shell_entry;
        float arc = 0.f, stable_arc = 0.f, dome_arc = 0.f, distal_arc = 0.f, braid_arc = 0.f;
        Vec3f dome_center{}, distal_center{};
        unsigned braid_progress = 0;
        std::int32_t previous_braid = invalid_id;
        for (std::size_t i = 1; i < points.size(); ++i) {
            const auto &a = points[i - 1], &b = points[i];
            const auto span = b.position - a.position;
            const float distance = length(span);
            if (!(distance > 0.f && std::isfinite(distance)))
                continue;
            arc += distance;
            const auto midpoint = a.position + span * .5f;
            if (within_dome(source.cranial, midpoint)) {
                dome_arc += distance;
                dome_center = dome_center + midpoint * distance;
            } else {
                distal_arc += distance;
                distal_center = distal_center + midpoint * distance;
            }
            // Nonlocal join chords do not claim the empty space between their endpoints.
            const auto ca = a.support.face < 0 ? guide.component : source.faces[std::size_t(a.support.face)].component;
            const auto cb = b.support.face < 0 ? guide.component : source.faces[std::size_t(b.support.face)].component;
            if (distance > 25.f * mm && ca != cb)
                continue;
            const float normal_agreement = dot(a.outward, b.outward);
            stable_arc += distance * std::lerp(.5f, 1.f, saturate(normal_agreement));
            if (b.support.face >= 0 && !braids.section_by_face.empty()) {
                const auto section = braids.section_by_face[std::size_t(b.support.face)];
                if (section >= 0)
                    braid_arc += distance;
                if (section >= 0 && std::size_t(section) < axial_links.size() && section != previous_braid) {
                    if (previous_braid >= 0) {
                        const auto &next = axial_links[std::size_t(previous_braid)];
                        if (std::find(next.begin(), next.end(), U32(section)) != next.end())
                            ++braid_progress;
                    }
                    previous_braid = section;
                }
            }
            const int pieces = int(std::clamp(std::ceil(distance / (9.f * mm)), 1.f, 32.f));
            for (int piece = 0; piece < pieces; ++piece) {
                const auto start = a.position + span * (float(piece) / float(pieces));
                const auto step = span * (1.f / float(pieces));
                const auto mid = start + step * .5f;
                const float reach = radius + .5f * length(step);
                const auto low = coverage_cell(mid - Vec3f{reach, reach, reach}, surface.inverse_cell);
                const auto high = coverage_cell(mid + Vec3f{reach, reach, reach}, surface.inverse_cell);
                for (int z = low.z; z <= high.z; ++z)
                    for (int y = low.y; y <= high.y; ++y)
                        for (int x = low.x; x <= high.x; ++x) {
                            const auto cell = surface.cells.find({x, y, z});
                            if (cell == surface.cells.end())
                                continue;
                            for (const U32 id : cell->second) {
                                const auto &sample = surface.samples[id];
                                if (sample.component != ca && sample.component != cb)
                                    continue;
                                const float t = saturate(dot(sample.position - start, step) / dot(step, step));
                                const auto offset = sample.position - (start + step * t);
                                const float r2 = dot(offset, offset) / (radius * radius);
                                if (r2 >= 1.f)
                                    continue;
                                const auto normal = unit(a.outward + (b.outward - a.outward) *
                                                         ((float(piece) + t) / float(pieces)));
                                const float facing = dot(sample.normal, normal);
                                const float depth = dot(offset, normal) / radius;
                                const float reach2 = r2 + 2.2f * depth * depth;
                                if (facing <= .23f || reach2 >= 1.f)
                                    continue;
                                const float alignment = std::lerp(.55f, 1.f, saturate(facing));
                                auto &strength = strengths[id];
                                if (strength[0] == 0.f)
                                    touched.push_back(id);
                                strength[0] = std::max(strength[0], alignment * smooth_step((1.f - reach2) / .64f));
                                strength[1] = std::max(strength[1], alignment * smooth_step((1.f - reach2 * hero_radius_scale) / .64f));
                            }
                        }
            }
        }
        std::vector<Footprint> footprint;
        footprint.reserve(touched.size());
        for (U32 id : touched) {
            footprint.push_back({id, strengths[id]});
            strengths[id] = {};
        }
        touched.clear();
        const bool fringe = guide.feature == FeatureKind::bang || guide.feature == FeatureKind::cheek_petal;
        if (!(arc > (fringe ? 1.f : 2.f) * mm) || footprint.empty())
            continue;
        auto &longest_arc = longest[guide.component];
        longest_arc = std::max(longest_arc, arc);
        auto &feature_arc = feature_lengths[std::size_t(guide.feature_id)];
        feature_arc = std::max(feature_arc, arc);
        const bool accent = guide.feature != FeatureKind::sheet && guide.feature != FeatureKind::posterior;
        const bool fine = guide.feature == FeatureKind::thin_wisp || guide.feature == FeatureKind::ahoge;
        const bool representative = ctx.locks.representative[std::size_t(guide.structural_lock_id)] == lane;
        const float continuity = .66f + .34f * (stable_arc / arc);
        const auto root = points.front().position;
        const bool crown = root.z > source.cranial.head_center.z + 38.f * mm;
        const bool parting = crown && source.parting.split() && std::abs(source.parting.distance(root)) < 14.f * mm;
        const bool exterior_root = entry.face >= 0 &&
            (guide.component == guide.attachment_component || guide.stem_routed);
        const float feature_bonus = (.12f * float(accent) + .10f * float(parting) +
                                     .14f * float(connected_updo[std::size_t(guide.feature_id)]) +
                                     .035f * float(std::min(braid_progress, 5u)));
        const float rank = continuity * (1.f + .036f * float(representative) + .05f * float(exterior_root));
        const U32 tie = hash32(U32(lane) ^ ctx.options.seed);
        const auto region = coverage_region(source.cranial, guide, dome_arc / arc,
            dome_arc > 0.f ? dome_center * (1.f / dome_arc) : root,
            distal_arc > 0.f ? distal_center * (1.f / distal_arc) : points.back().position,
            guide.feature == FeatureKind::braid_lobe || braid_arc > .50f * arc);
        candidates.push_back({lane, guide.feature_id, region,
                              std::move(footprint), {rank * (fine ? .6f : (crown || guide.posterior ? 1.11f : 1.f)),
                                                    rank * (1.f + feature_bonus)}, arc, tie});
    }
    for (auto &candidate : candidates) {
        // Footprint area already rewards longer paths. Add a bounded preference
        // for complete rails, with a separate length scale for small accents.
        const float component_length = std::min(longest.at(candidate.region.component), 260.f * mm);
        const float feature_length = std::min(feature_lengths[std::size_t(candidate.feature_id)], 260.f * mm);
        const float reference = candidate.region.cranial ? std::min(feature_length, 105.f * mm) : component_length;
        candidate.priority[0] *= std::lerp(.58f, 1.f, smooth_step(candidate.arc / reference));
        candidate.priority[1] *= std::lerp(.40f, 1.f, smooth_step(candidate.arc / feature_length));
    }
    return candidates;
}

constexpr std::size_t minimum_rings = 14;
constexpr std::size_t maximum_rings = 16;
constexpr std::size_t tube_triangles(std::size_t rings) { return 8u * (rings - 1u) + 4u; }

struct AnimeStation {
    Vec3f pos, tangent, normal, lateral;
    LinearRgb pigment;
    float left, right; // Signed limits in the unrolled section frame.
    std::optional<Vec2f> depth;
    float spacing, front;
};
struct AnimeRail {
    std::vector<AnimeStation> stations;
    StructuralHem hem;
    U32 flags{};
    float length{};
    bool continuous_braid_tip{};
};

// Continue around the transverse curvature when the planar probe runs off the
// shell. Each step must land on the same facing sheet, near the section plane.
float follow_section(const SourceAnalysis &source, const StructuralStation &station, const SurfaceHit &front,
                     const SurfaceFilter &filter, float sign, float limit, float mm, bool broad) {
    auto previous = front;
    float reached = 0.f, rise = 0.f;
    for (float distance = 2.7f * mm; distance <= limit; distance += 2.7f * mm) {
        const auto query = station.pos + station.lateral_axis * (sign * distance) +
                           station.outward_normal * (dot(previous.position - station.pos, station.outward_normal) + rise);
        const auto hit = nearest_exterior_seeded(source, query, (broad ? 4.6f : 3.2f) * mm, filter, previous.ref.face);
        if (!hit)
            break;
        const auto offset = hit->position - station.pos;
        const float lateral = sign * dot(offset, station.lateral_axis);
        const auto step = hit->position - previous.position;
        if (std::abs(dot(offset, station.tangent)) > (broad ? 5.3f : 4.3f) * mm ||
            length(step) > (broad ? 7.3f : 5.9f) * mm || crosses_cavity(source, previous.position, hit->position))
            break;
        if (!(lateral > reached + .65f * mm)) {
            if (broad && distance - reached < 5.6f * mm)
                continue;
            break;
        }
        rise = std::clamp(dot(step, station.outward_normal), -2.5f * mm, 2.5f * mm);
        reached = std::min(distance, lateral);
        previous = *hit;
    }
    return reached;
}

struct NeighborRail {
    std::size_t lane;
    LockTier tier;
};

float lateral_spacing(const CardV2Context &ctx, const StructuralGuideView &guide, const StructuralStation &station,
                      std::span<const NeighborRail> neighbors, std::size_t lane, LockTier tier, float mm) {
    float left = std::numeric_limits<float>::infinity(), right = left;
    for (const auto &neighbor : neighbors) {
        if (neighbor.lane == lane || neighbor.tier != tier)
            continue;
        const auto &other = ctx.locks.lanes[neighbor.lane];
        if (other.component != guide.component)
            continue;
        float best = 46.f * 46.f * mm * mm, side = 0.f;
        for (std::size_t i = 1; i < other.points.size(); ++i) {
            const auto &a = other.points[i - 1], &b = other.points[i];
            const auto span = b.position - a.position;
            const float length2 = dot(span, span);
            if (!(length2 > 0.f))
                continue;
            const float t = saturate(dot(station.pos - a.position, span) / length2);
            const auto offset = a.position + span * t - station.pos;
            const float d2 = dot(offset, offset);
            if (d2 >= best || std::abs(dot(offset, station.tangent)) > 9.f * mm ||
                std::abs(dot(offset, station.outward_normal)) > 13.f * mm ||
                dot(station.sheet_normal, a.outward + (b.outward - a.outward) * t) < .44f ||
                dot(station.tangent, span) < .45f * std::sqrt(length2))
                continue;
            best = d2;
            side = dot(offset, station.lateral_axis);
        }
        if (side < -2.5f * mm)
            left = std::min(left, -side);
        else if (side > 2.5f * mm)
            right = std::min(right, side);
    }
    if (std::isfinite(left) && std::isfinite(right))
        return .5f * (left + right); // Width of the two half-Voronoi intervals.
    return std::min(left, right);
}

float luminance(LinearRgb color) { return .2126f * color[0] + .7152f * color[1] + .0722f * color[2]; }

AnimeRail prepare_anime_rail(const CardV2Context &ctx, const StructuralGuideView &guide, std::size_t lane,
                            LockTier tier, std::span<const NeighborRail> neighbors, std::size_t max_rows,
                            float mm, bool cranial) {
    AnimeRail rail;
    const auto &source = ctx.analysis.source;
    const auto points = guide.points;
    std::vector<float> arc(points.size());
    Vec3f previous_direction{};
    float turn = 0.f;
    for (std::size_t i = 1; i < points.size(); ++i) {
        const auto step = points[i].position - points[i - 1u].position;
        const float distance = length(step);
        arc[i] = arc[i - 1u] + distance;
        if (!(distance > 1e-6f * mm))
            continue;
        const auto direction = step * (1.f / distance);
        if (dot(previous_direction, previous_direction) > .5f)
            turn += std::acos(std::clamp(dot(previous_direction, direction), -1.f, 1.f));
        previous_direction = direction;
    }
    rail.length = arc.back();
    const bool fringe = guide.feature == FeatureKind::bang || guide.feature == FeatureKind::cheek_petal;
    const float min_length = fringe ? 1.f : 2.f;
    if (!(rail.length > min_length * mm && std::isfinite(rail.length)))
        return rail;
    const auto desired = std::size_t(std::clamp(std::lround(14.f + rail.length / (105.f * mm) +
                                                       .33f * std::min(turn, 6.f)), 14L, 16L));
    const auto count = std::min(max_rows, desired);
    if (count < minimum_rings)
        return rail;
    const bool braid = guide.feature == FeatureKind::braid_lobe;
    const auto widths = width_range(guide.feature, tier);
    const float limit = mm * std::clamp(.76f * widths.high + 6.f, 18.f, 39.f);
    struct StationSeed {
        Vec3f position, tangent, lateral;
        std::size_t witness;
    };
    std::vector<StationSeed> seeds;
    seeds.reserve(count);
    for (std::size_t ring = 0; ring < count; ++ring) {
        const float target = rail.length * (float(ring) / float(count - 1u));
        const auto it = std::upper_bound(arc.begin() + 1, arc.end() - 1, target);
        const auto j = std::size_t(it - arc.begin());
        const float span = arc[j] - arc[j - 1u];
        const float f = span > 0.f ? saturate((target - arc[j - 1u]) / span) : 1.f;
        const auto witness = ring + 1u == count ? points.size() - 1u : f < .5f ? j - 1u : j;
        const auto blend = [&](Vec3f a, Vec3f b) { return a + (b - a) * f; };
        const auto &frame_a = guide.frames[j - 1u].frame;
        const auto &frame_b = guide.frames[j].frame;
        seeds.push_back({blend(points[j - 1u].position, points[j].position),
                         unit(blend(frame_a.tangent, frame_b.tangent)),
                         blend(frame_a.binormal, frame_b.binormal), witness});
    }
    std::vector<Vec3f> centers, next;
    centers.reserve(count);
    for (const auto &seed : seeds)
        centers.push_back(seed.position);
    next = centers;
    const float fair_limit = std::min((braid ? 3.8f : cranial ? 2.6f : 4.5f) * mm,
                                     .25f * rail.length / float(count - 1u));
    for (unsigned pass = 0; pass < 5u; ++pass) {
        for (std::size_t i = 1; i + 1u < count; ++i) {
            const auto laplacian = (centers[i - 1u] + centers[i + 1u]) * .5f - centers[i];
            const auto delta = centers[i] + laplacian * .56f - seeds[i].position;
            next[i] = seeds[i].position + delta * std::min(1.f, fair_limit / std::max(1e-15f, length(delta)));
        }
        centers.swap(next);
    }
    rail.stations.reserve(count);
    for (std::size_t ring = 0; ring < count; ++ring) {
        const auto &seed = seeds[ring];
        const auto origin = centers[ring];
        auto st = structural_station(ctx.analysis, guide, seed.witness);
        const auto chord = centers[std::min(ring + 1u, count - 1u)] - centers[ring == 0u ? ring : ring - 1u];
        const auto source_tangent = length(seed.tangent) > .5f ? seed.tangent : st.tangent;
        const auto tangent = length(chord) > 1e-5f * mm ? unit(chord) : source_tangent;
        const auto projected = transport_section(seed.lateral, source_tangent, tangent);
        const auto lateral = unit(projected - tangent * dot(projected, tangent));
        const auto normal = cross(lateral, tangent);
        if (!(length(normal) > .5f))
            return AnimeRail{};
        auto local_guide = guide;
        if (st.support.face >= 0)
            local_guide.component = source.faces[std::size_t(st.support.face)].component;
        const SurfaceFilter filter{st.sheet_normal, .34f, local_guide.component};
        const auto front = nearest_exterior_seeded(source, origin, 3.5f * mm, filter, st.support.face);
        const auto native_station = st;
        st.pos = origin;
        st.outward_normal = normal;
        st.lateral_axis = lateral;
        st.tangent = tangent;
        if (front) {
            st.support = front->ref;
            st.sheet_normal = front->normal;
        }
        auto probe = st;
        if (front)
            probe.pos = st.pos + normal * dot(front->position - st.pos, normal);
        const auto proof = probe_structural_section(ctx.analysis, local_guide, probe, limit, 30.f * mm);
        auto depth = proof.depth;
        if (depth) {
            const float shift = dot(probe.pos - st.pos, normal);
            depth = Vec2f{depth->x + shift, depth->y + shift};
        }
        float left = proof.lateral ? proof.lateral->x : 0.f;
        float right = proof.lateral ? proof.lateral->y : 0.f;
        if (front) {
            const SurfaceFilter side_filter{front->normal, braid ? .17f : .32f, local_guide.component};
            const bool broad = tier == LockTier::base || braid;
            left = std::min(left, -follow_section(source, st, *front, side_filter, -1.f, limit, mm, broad));
            right = std::max(right, follow_section(source, st, *front, side_filter, 1.f, limit, mm, broad));
        }
        if (const auto *raised = native_station.raised_cut; raised && raised->lateral_observed &&
            length(origin - native_station.pos) < 3.f * mm && std::abs(dot(raised->cut.axis, lateral)) > .78f) {
            const auto &cut = raised->cut;
            const float sign = dot(cut.axis, lateral);
            const float shift = dot(native_station.pos - st.pos, lateral);
            const float a = shift + sign * cut.left, b = shift + sign * cut.right;
            // Raised cuts capture two-sided silhouettes even when neither side faces the source ray.
            left = std::min(a, b);
            right = std::max(a, b);
            constexpr auto middle = PlumeSection::slices / 2;
            if (raised->paired_depth_mask & (1u << middle)) {
                const auto measured_axis = unit(cross(cut.tangent, cut.axis));
                const float projection = dot(measured_axis, normal);
                if (std::abs(projection) > .75f) {
                    const float height = dot(native_station.pos - st.pos, normal);
                    const float near = height + projection * cut.depth[middle].x;
                    const float far = height + projection * cut.depth[middle].y;
                    depth = Vec2f{std::min(near, far), std::max(near, far)};
                }
            }
            rail.flags |= AH_CARD_V2_RANGE_RAISED_SECTION;
        }
        if (!depth || !(depth->y > depth->x && std::isfinite(depth->y - depth->x))) {
            depth.reset();
            rail.flags |= AH_CARD_V2_RANGE_DEPTH_UNOBSERVED;
        }
        const auto ref = front ? front->ref : st.support;
        const auto color = ref.face >= 0 && source.faces[std::size_t(ref.face)].classification == FaceClass::exterior
            ? sample_base_color(ctx.mesh, ref, ctx.solve.fallback_color) : ctx.solve.fallback_color;
        float spacing = lateral_spacing(ctx, guide, st, neighbors, lane, tier, mm);
        if (!std::isfinite(spacing))
            spacing = std::lerp(widths.low, widths.high, .76f) * mm / 1.55f;
        const float front_height = depth ? depth->y : front ? dot(front->position - st.pos, normal) : 0.f;
        rail.stations.push_back({st.pos, tangent, normal, lateral, color, left, right, depth, spacing, front_height});
    }
    const auto &braids = ctx.analysis.flow.braids;
    const auto terminal = structural_station(ctx.analysis, guide, points.size() - 1u).braid_section;
    if (guide.feature == FeatureKind::braid_lobe && terminal >= 0) {
        rail.continuous_braid_tip = std::ranges::any_of(braids.links, [&](const BraidSectionLink &link) {
            return link.from == U32(terminal) && link.kind != BraidSectionLinkKind::counter_winding_pair;
        });
    }
    if (!guide.hem)
        rail.hem = probe_structural_hem(ctx.analysis, guide);

    // Fill isolated misses from measured neighboring sections. Keep real narrow
    // cuts, especially the final silhouette at a bang or curled tip.
    const auto measured = rail.stations;
    for (std::size_t i = 0; i < count; ++i) {
        const auto lo = i > 2u ? i - 2u : 0u, hi = std::min(i + 2u, count - 1u);
        auto &station = rail.stations[i];
        if (station.right - station.left < .15f * mm) {
            rail.flags |= AH_CARD_V2_RANGE_WIDTH_UNOBSERVED;
            // A probe miss never grants a full body width with no local witness.
            float left = 0.f, right = 0.f;
            for (auto j = lo; j <= hi; ++j) {
                left = std::min(left, measured[j].left);
                right = std::max(right, measured[j].right);
            }
            const float limit_on_miss = (i + 1u == count ? 1.f : .45f * widths.low) * mm;
            station.left = -std::max(.12f * mm, std::min(-.72f * left, limit_on_miss));
            station.right = std::max(.12f * mm, std::min(.72f * right, limit_on_miss));
        }
        std::array<LinearRgb, 5> colors{};
        for (auto j = lo; j <= hi; ++j)
            colors[j - lo] = measured[j].pigment;
        const auto end = colors.begin() + std::ptrdiff_t(hi - lo + 1u);
        std::sort(colors.begin(), end, [](LinearRgb a, LinearRgb b) { return luminance(a) < luminance(b); });
        const auto q = colors[(hi - lo) * 3u / 4u];
        const float trust = saturate(luminance(station.pigment) / std::max(.001f, .8f * luminance(q)));
        for (std::size_t c = 0; c < 3u; ++c)
            station.pigment[c] = std::lerp(q[c], station.pigment[c], .72f * trust);
    }
    return rail;
}

Vec3f rotate_about_axis(Vec3f vector, Vec3f axis, float angle) {
    const float cosine = std::cos(angle);
    const float sine = std::sin(angle);
    return vector * cosine + cross(axis, vector) * sine + axis * (dot(axis, vector) * (1.f - cosine));
}

float anime_hem_offset(const StructuralHem &hem, float lateral, float limit) {
    float best = std::numeric_limits<float>::max();
    float along = 0.f;
    for (const auto &run : hem.runs) {
        for (const auto &knot : std::span(hem.knots).subspan(run.first, run.count)) {
            const float distance = std::abs(knot.lateral - lateral);
            if (distance < best) {
                best = distance;
                along = knot.along;
            }
        }
    }
    return std::clamp(along, -limit, limit);
}

bool clear_anime_face(const SourceAnalysis &source, Vec3f a, Vec3f b, Vec3f c,
                      float margin, int depth) {
    const auto center = (a + b + c) * (1.f / 3.f);
    const float extent = std::max({length(a - center), length(b - center), length(c - center)});
    if (!source.explicit_head)
        return solid_gap(source, center) >= margin;
    const auto status = test_explicit_head_band(source, center, margin + extent, margin);
    if (status == HeadBandStatus::clear)
        return true;
    if (status == HeadBandStatus::inside_or_touching || depth <= 0)
        return false;
    const float ab = length(a - b);
    const float bc = length(b - c);
    const float ca = length(c - a);
    if (bc > ab && bc >= ca) {
        const auto old = a;
        a = b;
        b = c;
        c = old;
    } else if (ca > ab) {
        const auto old = b;
        b = a;
        a = c;
        c = old;
    }
    const auto middle = (a + b) * .5f;
    return clear_anime_face(source, a, middle, c, margin, depth - 1) &&
           clear_anime_face(source, middle, b, c, margin, depth - 1);
}

bool front_face(Vec3f a, Vec3f b, Vec3f c, Vec3f expected) {
    const auto normal = cross(b - a, c - a);
    return dot(normal, expected) > 1e-6f * length(normal) * length(expected);
}

bool inspect_anime_rows(const CardV2Context &ctx, const std::vector<CardV2Row> &rows,
                        const std::vector<Vec3f> &tangents, std::span<const float> margins,
                        float root_margin, std::vector<bool> &blocked) {
    const auto &source = ctx.analysis.source;
    bool clear = true;
    const auto ring_center = [&](std::size_t idx) {
        return (rows[idx].position[0] + rows[idx].position[1] +
                rows[idx].position[2] + rows[idx].position[3]) * .25f;
    };
    for (std::size_t i = 0; i + 1u < rows.size(); ++i) {
        const auto axis_mid = (ring_center(i) + ring_center(i + 1u)) * .5f;
        for (U32 column = 0; column < 4u; ++column) {
            const U32 next = (column + 1u) % 4u;
            const auto a = rows[i].position[column];
            const auto b = rows[i].position[next];
            const auto c = rows[i + 1u].position[next];
            const auto d = rows[i + 1u].position[column];
            const auto outward = (a + b + c + d) * .25f - axis_mid;
            if (!front_face(a, b, c, outward) || !front_face(a, c, d, outward))
                return false;
            if (i == 0 && !source.explicit_head)
                continue;
            const float face_margin = i == 0 ? root_margin : std::min(margins[i], margins[i + 1u]);
            if (!clear_anime_face(source, a, b, c, face_margin, 7) ||
                !clear_anime_face(source, a, c, d, face_margin, 7)) {
                blocked[i] = true;
                blocked[i + 1u] = true;
                clear = false;
            }
        }
    }
    const auto &root = rows.front().position;
    const auto &tip = rows.back().position;
    if (!front_face(root[3], root[2], root[1], tangents.front() * -1.f) ||
        !front_face(root[3], root[1], root[0], tangents.front() * -1.f) ||
        !front_face(tip[0], tip[1], tip[2], tangents.back()) ||
        !front_face(tip[0], tip[2], tip[3], tangents.back()))
        return false;
    if (source.explicit_head &&
        (!clear_anime_face(source, root[3], root[2], root[1], root_margin, 7) ||
         !clear_anime_face(source, root[3], root[1], root[0], root_margin, 7))) {
        blocked.front() = true;
        clear = false;
    }
    if (!clear_anime_face(source, tip[0], tip[1], tip[2], margins.back(), 7) ||
        !clear_anime_face(source, tip[0], tip[2], tip[3], margins.back(), 7)) {
        blocked.back() = true;
        clear = false;
    }
    return clear;
}

U32 anime_layer_role(FeatureKind feature, LockTier tier) {
    if (tier == LockTier::base)
        return AH_CARD_LAYER_BASE;
    return feature == FeatureKind::sheet || feature == FeatureKind::posterior || feature == FeatureKind::updo_coil
        ? AH_CARD_LAYER_BODY : AH_CARD_LAYER_BREAKUP;
}

bool emit_anime_lock(const CardV2Context &ctx, CardV2Geometry &out, StructuralGuideView guide,
                     const AnimeRail &rail, LockTier tier, U32 key, float mm, float &coverage_scale) {
    const auto count = rail.stations.size();
    if (count < minimum_rings || out.indices.size() / 3u + tube_triangles(count) > ctx.options.triangle_budget)
        return false;
    if (!guide.hem)
        guide.hem = &rail.hem;
    auto range = card_v2_range(ctx, guide, anime_layer_role(guide.feature, tier), true);
    range.flags |= rail.flags;
    const bool base = tier == LockTier::base;
    const bool chisel = (guide.feature == FeatureKind::bang || guide.feature == FeatureKind::cheek_petal ||
                        guide.feature == FeatureKind::sheet) &&
        (guide.hem->tip == StructuralTip::blunt || guide.hem->tip == StructuralTip::multi_tip);
    const auto limits = width_range(guide.feature, tier);
    const bool braid = guide.feature == FeatureKind::braid_lobe;
    const auto &source = ctx.analysis.source;
    const float micro = .20f * mm;
    const float step = rail.length / float(count - 1u);
    const float spacing_scale = base ? 1.83f : 1.43f;
    const float phase = tau * noise(key);
    const float margin = mm * std::max(0.f, ctx.solve.head_clearance_mm);
    const float root_margin = std::min(margin, .25f * mm);
    std::vector<float> width(count), width_cap(count), across(count), front(count), margins(count, margin);
    std::vector<float> lift(count), clearance_scale(count, 1.f), thickness_scale(count, 1.f);
    std::vector<Vec3f> tangents(count);
    std::vector<CardV2Row> rows(count);
    std::vector<float> body_measured, body_spacing;
    for (std::size_t i = count / 5u; i < 3u * count / 4u; ++i) {
        const auto &s = rail.stations[i];
        body_measured.push_back(s.right - s.left);
        body_spacing.push_back(s.spacing);
    }
    std::sort(body_measured.begin(), body_measured.end());
    std::sort(body_spacing.begin(), body_spacing.end());
    const float measured70 = body_measured[(body_measured.size() - 1u) * 7u / 10u];
    const float spacing50 = body_spacing[body_spacing.size() / 2u];
    const float body_width = std::min(measured70, std::clamp(spacing_scale * spacing50, limits.low * mm, limits.high * mm));
    const float taper_start = braid ? .79f : base ? .74f : .68f;
    for (std::size_t i = 0; i < count; ++i) {
        const auto &s = rail.stations[i];
        const float v = float(i) / float(count - 1u);
        const float root_fair = std::lerp(base ? .92f : .70f, 1.f, smooth_step(v / .18f));
        const float mid_fair = 1.f + (braid ? .12f : .058f) * std::sin(std::numbers::pi_v<float> * v);
        const float tip = smooth_step((v - taper_start) / (1.f - taper_start));
        const float local_body = std::lerp(body_width, std::clamp(spacing_scale * s.spacing, .80f * body_width,
              std::min(1.14f * body_width, limits.high * mm)), .26f);
        const float shape = local_body * root_fair * mid_fair;
        const float tip_width = rail.continuous_braid_tip ? .87f * body_width : chisel ? .46f * body_width : .40f * mm;
        const auto &a = rail.stations[i == 0 ? i : i - 1u];
        const auto &b = rail.stations[std::min(i + 1u, count - 1u)];
        width_cap[i] = std::min(limits.high * mm, s.right - s.left);
        const float turning = length(b.tangent - a.tangent);
        if (turning > .08f)
            width_cap[i] = std::min(width_cap[i], 1.65f * length(b.pos - a.pos) / turning);
        width_cap[i] = std::max(micro, width_cap[i]);
        width[i] = std::clamp(std::lerp(shape, tip_width, tip), micro, width_cap[i]);
        across[i] = .23f * (s.left + s.right);
        front[i] = s.front;
        if (!source.explicit_head) {
            // The inferred ellipsoid can overestimate brow and temple size.
            // Limit this approximation by the measured source shell locally.
            const float shell_gap = solid_gap(source, s.pos + s.normal * s.front);
            margins[i] = std::max(-.85f * mm, std::min(margin, shell_gap - (base ? 1.35f : .65f) * mm));
        }
    }
    auto width_next = width;
    auto across_next = across;
    auto front_next = front;
    for (unsigned pass = 0; pass < 5u; ++pass) {
        for (std::size_t i = 1; i + 1u < count; ++i) {
            const auto &s = rail.stations[i];
            width_next[i] = std::clamp(std::lerp(width[i], .5f * (width[i - 1u] + width[i + 1u]), .63f), micro, width_cap[i]);
            across_next[i] = std::clamp(std::lerp(across[i], .5f * (across[i - 1u] + across[i + 1u]), .60f), s.left, s.right);
            front_next[i] = std::clamp(std::lerp(front[i], .5f * (front[i - 1u] + front[i + 1u]), .62f),
                                      s.front - 1.6f * mm, s.front + 1.6f * mm);
        }
        width.swap(width_next);
        across.swap(across_next);
        front.swap(front_next);
    }
    // Fair every local width cap into the approach to it. Leave the terminal
    // micro-cap to the dedicated taper so it cannot thin the lock's midbody.
    const auto slope_limit = [&](std::size_t from, std::size_t to) {
        width[to] = std::min(width[to], width[from] + .065f * body_width + .95f * step);
    };
    for (std::size_t i = 1; i + 1u < count; ++i)
        slope_limit(i - 1u, i);
    for (std::size_t i = count - 2u; i > 0u; --i)
        slope_limit(i, i - 1u);
    for (std::size_t i = 1; i < count; ++i)
        if (float(i) >= taper_start * float(count - 1u) && !rail.continuous_braid_tip)
            width[i] = std::min(width[i], width[i - 1u]);
    const auto &root = rail.stations.front();
    const float root_seat = std::clamp(dot(root.pos - guide.scalp_route.core.front(), root.normal), 0.f, .72f * mm);
    // A failed wide bend gets a narrower cross-section. Clearance repairs are
    // bounded and spread across adjacent rings so they cannot create spikes.
    float winding_scale = 1.f;
    for (unsigned attempt = 0; attempt < 8; ++attempt) {
        bool valid = true;
        float middle_width = 0.f;
        std::size_t middle_count = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto &s = rail.stations[i];
            const float shrink = winding_scale * clearance_scale[i];
            const float v = float(i) / float(count - 1u);
            const float end = smooth_step((v - taper_start) / (1.f - taper_start));
            const float twist = (.063f * (v - .5f) + .019f * std::sin(tau * .66f * v + phase)) * shrink;
            const float missing_width = std::max(0.f, micro - (s.right - s.left));
            const float left_edge = s.left - .5f * missing_width;
            const float right_edge = s.right + .5f * missing_width;
            const float ring_width = std::min(right_edge - left_edge, std::max(micro, width[i] * shrink));
            if (!(ring_width >= micro * .999f && std::isfinite(ring_width))) {
                valid = false;
                break;
            }
            if (v >= .22f && v <= .67f) {
                middle_width += ring_width;
                ++middle_count;
            }
            const float half = .5f * ring_width;
            const float center_lateral = std::clamp(across[i] * shrink, left_edge + half,
                                                     std::max(left_edge + half, right_edge - half));
            const float back = s.depth ? s.depth->x : -std::numeric_limits<float>::infinity();
            const float seating = root_seat * (1.f - smooth_step(v / .16f));
            const float arch = std::sin(std::numbers::pi_v<float> * v);
            const float ridge_lift = mm * (base ? -.72f + .18f * arch : 1.02f + .76f * arch);
            const float crest = std::max(front[i] + ridge_lift + lift[i] - seating, back + micro);
            const float roll_limit = std::asin(saturate(.30f * (crest - back) / half));
            const auto lateral = rotate_about_axis(s.lateral, s.tangent, std::clamp(twist, -roll_limit, roll_limit));
            const auto normal = cross(lateral, s.tangent);
            const float normal_projection = dot(normal, s.normal);
            const float wall_room = (crest - back) / normal_projection;
            const float thickness = (braid ? .38f : .365f) * ring_width * thickness_scale[i];
            const float full_depth = std::min(std::max(micro, thickness), wall_room);
            const float axial = i + 1u == count ? anime_hem_offset(*guide.hem, center_lateral, .29f * step) : 0.f;
            const auto ridge = s.pos + s.lateral * center_lateral + s.normal * crest + s.tangent * axial;
            const auto bevel = ridge - normal * (full_depth * std::lerp(.58f, .66f, end));
            auto &row = rows[i];
            row.position = {ridge, bevel + lateral * half, ridge - normal * full_depth, bevel - lateral * half};
            row.color = s.pigment;
            tangents[i] = s.tangent;
        }
        if (!valid)
            continue;
        std::vector<bool> blocked(count);
        if (inspect_anime_rows(ctx, rows, tangents, margins, root_margin, blocked)) {
            if (append_card_v2_grid(ctx, rows, 4, range, out)) {
                const float average = middle_count ? middle_width / float(middle_count) : limits.low * mm;
                coverage_scale = std::clamp(average / (.80f * limits.high * mm), .18f, 1.f);
                return true;
            }
        }
        if (std::ranges::none_of(blocked, [](bool hit) { return hit; })) {
            winding_scale *= .78f;
            for (auto &offset : lift)
                offset *= .8f;
            continue;
        }
        for (std::size_t i = 0; i < count; ++i) {
            float influence = 0.f;
            const auto lo = i > 2u ? i - 2u : 0u, hi = std::min(i + 2u, count - 1u);
            for (auto j = lo; j <= hi; ++j)
                if (blocked[j])
                    influence = std::max(influence, 1.f - std::abs(float(i) - float(j)) / 3.f);
            lift[i] = std::min((base ? 2.25f : 2.8f) * mm, lift[i] + .62f * mm * influence);
            // Preserve the overlap first by taking depth out of the inner
            // wall. Reduce width only if the wide bevel still hits the barrier.
            thickness_scale[i] = std::max(.42f, thickness_scale[i] - (base ? .19f : .12f) * influence);
            if (attempt > 2u)
                clearance_scale[i] = std::max(.38f, clearance_scale[i] - .14f * influence);
        }
    }
    return false;
}

// Coverage only decreases. A stale score remains an upper bound, so only
// refresh heap entries that reach the front of the queue.
class CoveragePicker {
public:
    CoveragePicker(std::span<const AnimeLaneCandidate> candidates, const CoverageSurface &surface, LockTier tier)
        : candidates_(candidates), remaining_(surface.samples.size()), tier_(std::size_t(tier)) {
        for (std::size_t i = 0; i < remaining_.size(); ++i)
            remaining_[i] = surface.samples[i].area;
    }

    void cover(std::size_t index, float opacity, LockTier tier) {
        for (const auto &point : candidates_[index].footprint)
            remaining_[point.sample] *= 1.f - opacity * point.strength[std::size_t(tier)];
        ++epoch_;
    }

    float score(std::size_t index) const {
        const auto &candidate = candidates_[index];
        float area = 0.f;
        for (const auto &point : candidate.footprint)
            area += remaining_[point.sample] * point.strength[tier_];
        return area * candidate.priority[tier_];
    }

    void initialize(const std::vector<bool> &unavailable, std::span<const std::size_t> pool) {
        std::vector<Entry> queue;
        queue.reserve(pool.size());
        for (const auto i : pool)
            if (!unavailable[i])
                queue.push_back({score(i), candidates_[i].tie, i, epoch_});
        queue_ = decltype(queue_)(std::less<Entry>{}, std::move(queue));
    }

    std::optional<std::size_t> take(const std::vector<bool> &unavailable) {
        while (!queue_.empty()) {
            const auto entry = queue_.top();
            queue_.pop();
            if (unavailable[entry.index])
                continue;
            if (entry.epoch == epoch_)
                return entry.index;
            queue_.push({score(entry.index), entry.tie, entry.index, epoch_});
        }
        return {};
    }

private:
    struct Entry {
        float score;
        U32 tie;
        std::size_t index, epoch;
        bool operator<(const Entry &other) const {
            return std::tie(score, tie, index) < std::tie(other.score, other.tie, other.index);
        }
    };
    std::span<const AnimeLaneCandidate> candidates_;
    std::vector<float> remaining_;
    std::size_t tier_, epoch_{};
    std::priority_queue<Entry> queue_;
};

struct RegionGroup {
    CoverageRegion region;
    std::vector<std::size_t> lanes;
    float area;
};

std::vector<RegionGroup> coverage_groups(std::span<const AnimeLaneCandidate> candidates,
                                         const CoverageSurface &surface, const CranialFit &head) {
    std::map<CoverageRegion, std::vector<std::size_t>> regions;
    for (std::size_t i = 0; i < candidates.size(); ++i)
        regions[candidates[i].region].push_back(i);
    std::vector<float> maximum(surface.samples.size());
    std::vector<U32> touched;
    std::vector<RegionGroup> groups;
    for (auto &[region, lanes] : regions) {
        for (const auto index : lanes)
            for (const auto &point : candidates[index].footprint) {
                if (maximum[point.sample] == 0.f)
                    touched.push_back(point.sample);
                maximum[point.sample] = std::max(maximum[point.sample], point.strength[0]);
            }
        float area = 0.f;
        for (const auto id : touched) {
            const auto &sample = surface.samples[id];
            const bool in_region = sample.component == region.component && within_dome(head, sample.position) == region.cranial;
            area += sample.area * maximum[id] * (in_region ? 1.f : .20f);
            maximum[id] = 0.f;
        }
        touched.clear();
        groups.push_back({region, std::move(lanes), area});
    }
    return groups;
}

std::vector<std::size_t> region_quotas(std::span<const RegionGroup> groups, const std::vector<bool> &unavailable,
                                       std::size_t desired, LockTier tier) {
    constexpr std::size_t head = 0, extensions = 1;
    std::array<float, 2> area{};
    std::array<std::size_t, 2> available{}, significant{};
    std::vector<std::size_t> capacity(groups.size()), quotas(groups.size());
    std::array<std::map<ComponentId, std::size_t>, 2> components;
    const auto pool_of = [&](std::size_t i) { return groups[i].region.cranial ? head : extensions; };
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto &group = groups[i];
        const auto pool = pool_of(i);
        capacity[i] = std::size_t(std::count_if(group.lanes.begin(), group.lanes.end(),
                                               [&](std::size_t index) { return !unavailable[index]; }));
        if (!capacity[i])
            continue;
        available[pool] += capacity[i];
        area[pool] += group.area;
        auto [best, fresh] = components[pool].try_emplace(group.region.component, i);
        const auto &current = groups[best->second];
        if (!fresh && group.area > current.area)
            best->second = i;
    }
    desired = std::min(desired, available[head] + available[extensions]);
    for (std::size_t pool = 0; pool < 2u; ++pool)
        for (const auto &[component, index] : components[pool]) {
            (void)component;
            if (groups[index].area >= 85.f || groups[index].region.zone == CoverageZone::crest)
                ++significant[pool];
        }
    std::size_t cranial_slots = std::min(desired, available[head]);
    if (available[head] && available[extensions]) {
        // Reserve the crown and face independently of tail area. Also keep at
        // least one available slot for each significant distal component when possible.
        const std::size_t protected_slots = std::min(available[head], (53u * desired + 99u) / 100u);
        const std::size_t distal_floor = std::min(significant[extensions], desired - protected_slots);
        const float cranial_area = std::sqrt(area[head]), distal_area = std::sqrt(area[extensions]);
        const auto proportional = std::size_t(std::lround(float(desired) * cranial_area /
                                                         std::max(1e-6f, cranial_area + distal_area)));
        cranial_slots = std::min({available[head], desired - distal_floor, std::max(proportional, protected_slots)});
        cranial_slots = std::max(cranial_slots, desired - std::min(desired, available[extensions]));
    }
    const std::array<std::size_t, 2> slots{cranial_slots, desired - cranial_slots};
    for (std::size_t pool = 0; pool < slots.size(); ++pool) {
        std::vector<std::pair<float, std::size_t>> seeds;
        for (const auto &[component, index] : components[pool]) {
            (void)component;
            if (groups[index].area >= 85.f || groups[index].region.zone == CoverageZone::crest)
                seeds.emplace_back(groups[index].area, index);
        }
        std::sort(seeds.rbegin(), seeds.rend());
        std::size_t assigned = std::min(slots[pool], seeds.size());
        for (std::size_t i = 0; i < assigned; ++i)
            ++quotas[seeds[i].second];
        if (pool == head) {
            for (const auto zone : {CoverageZone::crown, CoverageZone::fringe, CoverageZone::back,
                                    CoverageZone::cheek, CoverageZone::crest}) {
                if (assigned >= slots[pool])
                    break;
                std::size_t strongest = groups.size();
                bool covered = false;
                for (std::size_t i = 0; i < groups.size(); ++i) {
                    if (pool_of(i) != head || groups[i].region.zone != zone || !capacity[i])
                        continue;
                    covered |= quotas[i] > 0u;
                    if (strongest == groups.size() || groups[i].area > groups[strongest].area)
                        strongest = i;
                }
                if (!covered && strongest != groups.size()) {
                    ++quotas[strongest];
                    ++assigned;
                }
            }
        }
        for (; assigned < slots[pool]; ++assigned) {
            float best = -1.f;
            std::size_t next = groups.size();
            for (std::size_t i = 0; i < groups.size(); ++i) {
                if (pool_of(i) != pool || quotas[i] >= capacity[i])
                    continue;
                const auto zone = groups[i].region.zone;
                const bool face = zone == CoverageZone::fringe || zone == CoverageZone::cheek;
                const bool dome = zone == CoverageZone::crown || zone == CoverageZone::back;
                const float emphasis = face && tier == LockTier::hero ? 1.35f : dome && tier == LockTier::base ? 1.30f : 1.f;
                const float weight = emphasis * std::sqrt(groups[i].area) / (float(quotas[i]) + .70f);
                if (weight > best) {
                    best = weight;
                    next = i;
                }
            }
            if (next == groups.size())
                break;
            ++quotas[next];
        }
    }
    return quotas;
}

} // namespace

std::vector<AhCardsV2TileRect> make_anime_tiles_v2(const CardV2Options &o) {
    std::vector<AhCardsV2TileRect> tiles;
    tiles.reserve(o.tile_count);
    for (U32 i = 0; i < o.tile_count; ++i) {
        const auto tile = anime_tile_pixels(o, i);
        const U32 named_role = 1u << (i % 4u);
        const U32 roles = o.tile_count < 4u ? all_tile_roles : named_role;
        const U32 density = named_role == AH_CARD_V2_TILE_BASE || named_role == AH_CARD_V2_TILE_LINING
                                ? AH_CARD_V2_DENSITY_DENSE
                                : named_role == AH_CARD_V2_TILE_BODY ? AH_CARD_V2_DENSITY_MEDIUM
                                                                     : AH_CARD_V2_DENSITY_LIGHT;
        tiles.push_back({(float(tile.x0 + tile.gutter_x) + .5f) / float(o.atlas_width),
                         (float(tile.y0 + tile.gutter_y) + .5f) / float(o.atlas_height),
                         (float(tile.x1 - tile.gutter_x) - .5f) / float(o.atlas_width),
                         (float(tile.y1 - tile.gutter_y) - .5f) / float(o.atlas_height), density, roles});
    }
    return tiles;
}

void bake_anime_atlas_v2(const CardV2Options &o, CardV2Storage &storage) {
    constexpr std::array<U32, 3> semantics{AH_CARD_V2_ALBEDO_ALPHA_SRGB, AH_CARD_V2_NORMAL_FLOW_LINEAR,
                                           AH_CARD_V2_ATTR_ID_DEPTH_LINEAR};
    const std::size_t bytes = std::size_t(o.atlas_width) * o.atlas_height * 4u;
    const bool opaque = o.material == AH_CARD_MATERIAL_OPAQUE_GRADIENT;
    storage.planes.clear();
    for (U32 plane = 0; plane < semantics.size(); ++plane) {
        storage.pixels[plane].clear();
        if (!(o.atlas_plane_mask & (1u << plane)))
            continue;
        auto &pixels = storage.pixels[plane];
        pixels.resize(bytes);
        for (std::size_t i = 0; i < bytes; i += 4u) {
            if (plane == 0)
                pixels[i] = pixels[i + 1u] = pixels[i + 2u] = 128, pixels[i + 3u] = opaque ? 255 : 0;
            else if (plane == 1)
                pixels[i] = pixels[i + 1u] = 128, pixels[i + 2u] = 255, pixels[i + 3u] = 128;
            else
                pixels[i] = pixels[i + 1u] = pixels[i + 2u] = pixels[i + 3u] = 0;
        }
        storage.planes.push_back({semantics[plane], AH_CARD_FORMAT_RGBA8, o.atlas_width, o.atlas_height,
                                  o.atlas_width * 4u, MTG_ROW_V0_FIRST, bytes, pixels.data()});
    }
    if (storage.tiles.size() < o.tile_count)
        throw SolveError(MTG_INTERNAL_ERROR, "Anime atlas tile storage is incomplete");
    for (U32 tile = 0; tile < o.tile_count; ++tile)
        paint_anime_tile(o, storage, tile);
}

void build_anime_cards_v2(const CardV2Context &ctx, CardV2Geometry &out) {
    const float mm = ctx.analysis.source.frame.canonical_mm(1.f);
    if (!(mm > 0.f && std::isfinite(mm)))
        return;
    const auto &source = ctx.analysis.source;
    const auto surface = coverage_surface(source, mm);
    const auto candidates = collect_anime_candidates(ctx, surface, mm);
    const std::size_t budget = ctx.options.triangle_budget;
    const auto used = [&] { return out.indices.size() / 3u; };
    if (candidates.empty() || used() >= budget)
        return;
    // A target of 114 locks at the default budget leaves room for adaptive 14 to 16 ring fits.
    const auto target = std::min(candidates.size(), (budget - used()) / 140u);
    const auto base_target = (47u * target + 50u) / 100u;
    constexpr auto minimum_cost = tube_triangles(minimum_rings);
    const auto groups = coverage_groups(candidates, surface, source.cranial);
    std::array<std::vector<std::size_t>, 2> regional_lanes;
    for (const auto &group : groups) {
        auto &pool = regional_lanes[group.region.cranial ? 0u : 1u];
        pool.insert(pool.end(), group.lanes.begin(), group.lanes.end());
    }
    std::vector<bool> emitted(candidates.size());
    std::vector<std::pair<std::size_t, float>> base_rails;
    const auto run_tier = [&](LockTier tier, std::size_t desired, std::size_t later) {
        const bool base = tier == LockTier::base;
        auto unavailable = emitted;
        const auto quotas = region_quotas(groups, unavailable, desired, tier);
        CoveragePicker planner(candidates, surface, tier);
        CoveragePicker repair(candidates, surface, tier);
        if (!base)
            for (const auto &[index, coverage] : base_rails) {
                planner.cover(index, .32f * coverage, LockTier::base);
                repair.cover(index, .32f * coverage, LockTier::base);
            }
        std::vector<std::vector<std::size_t>> planned(groups.size());
        std::vector<NeighborRail> neighbors;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            if (!quotas[i])
                continue;
            planner.initialize(unavailable, groups[i].lanes);
            while (planned[i].size() < quotas[i]) {
                const auto index = planner.take(unavailable);
                if (!index)
                    break;
                unavailable[*index] = true;
                planned[i].push_back(*index);
                neighbors.push_back({candidates[*index].lane, tier});
                planner.cover(*index, base ? .82f : .87f, tier);
            }
        }
        std::size_t selected = 0, cranial_emitted = 0;
        const auto available_budget = [&] { return used() + minimum_cost * (later + 1u) <= budget; };
        const auto emit = [&](std::size_t index) {
            const std::size_t reserved = minimum_cost * (later + desired - selected - 1u);
            if (used() + reserved + minimum_cost > budget)
                return false;
            const auto &candidate = candidates[index];
            const auto rows = 1u + (budget - used() - reserved - 4u) / 8u;
            const auto guide = structural_guide(ctx.analysis, ctx.locks, candidate.lane);
            const auto rail = prepare_anime_rail(ctx, guide, candidate.lane, tier, neighbors, rows, mm, candidate.region.cranial);
            float coverage = 0.f;
            if (!emit_anime_lock(ctx, out, guide, rail, tier, candidate.tie, mm, coverage)) {
                out.flags |= AH_CARD_V2_OUTPUT_REJECTED_RAILS;
                return false;
            }
            ++selected;
            cranial_emitted += std::size_t(candidate.region.cranial);
            emitted[index] = true;
            repair.cover(index, coverage * (base ? .82f : .87f), tier);
            if (base)
                base_rails.emplace_back(index, coverage);
            return true;
        };
        const auto refill = [&](std::span<const std::size_t> pool, std::size_t wanted, std::size_t attempts) {
            if (!wanted || !available_budget())
                return;
            repair.initialize(unavailable, pool);
            const auto end = std::min(desired, selected + wanted);
            for (std::size_t attempt = 0; attempt < attempts && selected < end && available_budget(); ++attempt) {
                const auto index = repair.take(unavailable);
                if (!index)
                    break;
                unavailable[*index] = true;
                if (emit(*index))
                    neighbors.push_back({candidates[*index].lane, tier});
            }
        };
        // Spend and retry the protected cranial slots before distal leftovers can take them.
        for (std::size_t pool = 0; pool < 2u; ++pool) {
            const bool cranial = pool == 0u;
            std::size_t group_target = 0;
            for (std::size_t i = 0; i < groups.size(); ++i) {
                if (groups[i].region.cranial != cranial || !quotas[i])
                    continue;
                group_target += quotas[i];
                const auto before = selected;
                for (const auto index : planned[i])
                    if (!emit(index))
                        std::erase_if(neighbors, [&](const NeighborRail &neighbor) {
                            return neighbor.lane == candidates[index].lane;
                        });
                refill(groups[i].lanes, quotas[i] - (selected - before), 8u + 3u * quotas[i]);
            }
            const auto actual = cranial ? cranial_emitted : selected - cranial_emitted;
            const auto missing = group_target - std::min(group_target, actual);
            refill(regional_lanes[pool], missing, 8u * missing);
        }
        if (selected < desired) {
            const auto missing = desired - selected;
            refill(regional_lanes[0], missing, 3u * missing);
            refill(regional_lanes[1], desired - selected, 3u * missing);
        }
        return selected;
    };
    const auto base_emitted = run_tier(LockTier::base, base_target, target - base_target);
    run_tier(LockTier::hero, target - base_emitted, 0u);
}

} // namespace mtg
#endif
