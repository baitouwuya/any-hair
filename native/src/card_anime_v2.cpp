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

struct WidthRange { float floor, target, high; };
WidthRange width_range(FeatureKind feature, LockTier tier, bool braid = false) {
    if (braid || feature == FeatureKind::braid_lobe)
        return tier == LockTier::base ? WidthRange{24.f, 30.f, 40.f} : WidthRange{15.f, 19.f, 26.f};
    if (feature == FeatureKind::thin_wisp || feature == FeatureKind::ahoge)
        return {5.f, 6.f, 14.f};
    if (feature == FeatureKind::bang || feature == FeatureKind::cheek_petal)
        return tier == LockTier::base ? WidthRange{16.f, 18.f, 30.f} : WidthRange{10.f, 12.f, 24.f};
    return tier == LockTier::base ? WidthRange{24.f, 26.f, 44.f} : WidthRange{14.f, 16.f, 26.f};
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
    const float inverse_voxel = 1.f / (9.f * mm);
    CoverageSurface result{1.f / (18.f * mm), {}, {}};
    std::unordered_map<Cell, std::vector<U32>, CellHash> voxels;
    const auto &cloud = source.exterior_cloud.samples;
    result.samples.reserve(cloud.size() / 8u);
    for (const auto &p : cloud) {
        const auto &face = source.faces[std::size_t(p.ref.face)];
        if (face.component < 0 || !(face.twice_area > 0.f))
            continue;
        const auto cell = coverage_cell(p.position, inverse_voxel);
        auto &ids = voxels[cell];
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
    for (U32 i = 0; i < result.samples.size(); ++i) {
        auto &sample = result.samples[i];
        sample.position = sample.position * (1.f / sample.area);
        sample.normal = unit(sample.normal);
        sample.area = std::min(sample.area, 121.f);
        result.cells[coverage_cell(sample.position, result.inverse_cell)].push_back(i);
    }
    return result;
}

struct Footprint {
    U32 sample;
    std::array<float, 2> strength;
};
enum class CoverageZone { crown, fringe, cheek, back, side, crest,
                          left_tail, right_tail, distal, left_braid, right_braid, braid };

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
                               float dome_fraction, Vec3f dome_center, Vec3f distal_center, bool on_braid,
                               bool deep_tail) {
    const float r = head.skull_radius;
    const auto feature = guide.feature;
    const auto root = guide.points.front().position - head.head_center;
    const auto tip = guide.points.back().position - head.head_center;
    const bool fringe = feature == FeatureKind::bang || feature == FeatureKind::cheek_petal;
    const bool raised = feature == FeatureKind::ahoge && std::hypot(root.x, root.y) < r && root.z > .45f * r;
    const bool long_drop = tip.z < -1.20f * r;
    const bool cranial = !on_braid && (raised || (!deep_tail && ((fringe && dome_fraction > .30f) ||
        dome_fraction > (long_drop ? .70f : .47f))));
    if (!cranial) {
        const float side = distal_center.y - head.head_center.y;
        const auto left = on_braid ? CoverageZone::left_braid : CoverageZone::left_tail;
        const auto right = on_braid ? CoverageZone::right_braid : CoverageZone::right_tail;
        const auto center = on_braid ? CoverageZone::braid : CoverageZone::distal;
        const auto zone = side < -.34f * r ? left : side > .34f * r ? right : center;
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
    bool on_braid, deep_tail;
};

bool outer_fringe(CoverageZone zone) {
    return zone == CoverageZone::fringe || zone == CoverageZone::cheek || zone == CoverageZone::side;
}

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
        const SurfaceRef entry = guide.scalp_route.shell_entry;
        float arc = 0.f, stable_arc = 0.f, dome_arc = 0.f, distal_arc = 0.f, braid_arc = 0.f;
        const float skull = source.cranial.skull_radius;
        float deep_arc = 0.f, lowest = 0.f;
        Vec3f dome_center{}, distal_center{}, deep_center{};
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
            const auto relative = midpoint - source.cranial.head_center;
            lowest = std::min(lowest, relative.z);
            if (relative.z < -1.04f * skull) {
                deep_arc += distance;
                deep_center = deep_center + midpoint * distance;
            }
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
        }
        if (!(arc > 0.f && std::isfinite(arc)))
            continue;
        const bool on_braid = guide.feature == FeatureKind::braid_lobe || braid_arc > .42f * arc;
        const bool deep_tail = skull > 0.f && lowest < -1.62f * skull && deep_arc > .32f * skull;
        const auto below_dome = distal_arc > 0.f ? distal_center * (1.f / distal_arc) : points.back().position;
        const auto lower_center = deep_arc > .32f * skull && deep_arc > 0.f
            ? below_dome * .60f + deep_center * (.40f / deep_arc) : below_dome;
        const auto region = coverage_region(source.cranial, guide, dome_arc / arc,
            dome_arc > 0.f ? dome_center * (1.f / dome_arc) : points.front().position, lower_center, on_braid, deep_tail);
        const bool overlap = outer_fringe(region.zone);
        const float radius = mm * (.51f * width_range(guide.feature, LockTier::base, on_braid).high +
                                   (overlap ? 3.f : 1.5f));
        const float hero_radius = mm * (.48f * width_range(guide.feature, LockTier::hero, on_braid).high + 1.5f);
        const float hero_radius_scale = (radius * radius) / (hero_radius * hero_radius);
        // Sweep cached lane chords. Coalesce short collinear steps, keeping
        // component joins and sharp bends separate from the coverage footprint.
        const auto component_at = [&](std::size_t i) {
            const auto face = points[i].support.face;
            return face < 0 ? guide.component : source.faces[std::size_t(face)].component;
        };
        const float inverse_radius = 1.f / radius;
        const Vec3f pad{radius, radius, radius};
        for (std::size_t first = 0; first + 1u < points.size();) {
            const auto &a = points[first];
            const auto ca = component_at(first);
            std::size_t last = first + 1u;
            const auto direction = unit(points[last].position - a.position);
            while (last + 1u < points.size() && component_at(last) == ca && component_at(last + 1u) == ca) {
                const auto &next = points[last + 1u];
                const auto delta = next.position - a.position;
                const float along = dot(delta, direction);
                const auto cross_track = delta - direction * along;
                if (along <= dot(points[last].position - a.position, direction) || along > 15.f * mm ||
                    dot(cross_track, cross_track) > 2.25f * mm * mm || dot(a.outward, next.outward) < .90f)
                    break;
                ++last;
            }
            const auto &b = points[last];
            const auto cb = component_at(last);
            first = last;
            const auto step = b.position - a.position;
            const float length2 = dot(step, step);
            if (!(length2 > 0.f && std::isfinite(length2)) || (ca != cb && length2 > 625.f * mm * mm))
                continue;
            const float inverse_length2 = 1.f / length2;
            const auto low = coverage_cell(Vec3f{std::min(a.position.x, b.position.x),
                std::min(a.position.y, b.position.y), std::min(a.position.z, b.position.z)} - pad, surface.inverse_cell);
            const auto high = coverage_cell(Vec3f{std::max(a.position.x, b.position.x),
                std::max(a.position.y, b.position.y), std::max(a.position.z, b.position.z)} + pad, surface.inverse_cell);
            const auto normal_delta = b.outward - a.outward;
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
                            const auto relative = sample.position - a.position;
                            const float t = saturate(dot(relative, step) * inverse_length2);
                            const auto offset = (relative - step * t) * inverse_radius;
                            const float r2 = dot(offset, offset);
                            if (r2 >= 1.f)
                                continue;
                            const auto normal = unit(a.outward + normal_delta * t);
                            const float facing = dot(sample.normal, normal);
                            const float depth = dot(offset, normal);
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
        candidates.push_back({lane, guide.feature_id, region,
                              std::move(footprint), {rank * (fine ? .6f : (crown || guide.posterior ? 1.11f : 1.f)),
                                                    rank * (1.f + feature_bonus)}, arc, tie, on_braid, deep_tail});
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

constexpr std::size_t minimum_rings = 10;
constexpr std::size_t maximum_rings = 20;
constexpr std::size_t tube_triangles(std::size_t rings) { return 8u * (rings - 1u) + 4u; }

struct RingRange { std::size_t low, high; };
RingRange ring_range(float arc, float mm, bool braid) {
    if (arc < 180.f * mm)
        return {braid ? 11u : minimum_rings, 12u};
    if (arc <= 300.f * mm)
        return {braid ? 13u : 12u, 14u};
    return {16u, maximum_rings};
}

struct LoftFrame { Vec3f tangent, normal, lateral; };

// Transport a Bishop frame down the loft, then gently steer it towards the
// measured shell. Fair the unwrapped roll in that frame so rotating source
// normals do not put a different bevel on the outside at each station.
bool anime_loft_frames(std::span<const Vec3f> centers, std::span<const Vec3f> normals,
                       std::span<LoftFrame> frames, float mm) {
    const auto count = centers.size();
    std::array<Vec3f, maximum_rings> directions, axes;
    std::array<float, maximum_rings> roll{};
    for (std::size_t i = 0; i + 1u < count; ++i) {
        const auto chord = centers[i + 1u] - centers[i];
        const float ds = length(chord);
        if (!(ds > 1e-5f * mm && std::isfinite(ds)))
            return false;
        directions[i] = chord * (1.f / ds);
    }
    for (std::size_t i = 0; i < count; ++i) {
        auto &frame = frames[i];
        if (i == 0u || i + 1u == count) {
            frame.tangent = directions[i == 0u ? 0u : i - 1u];
        } else {
            const auto before = directions[i - 1u], after = directions[i];
            frame.tangent = unit(centers[i + 1u] - centers[i - 1u]);
            if (std::min(dot(frame.tangent, before), dot(frame.tangent, after)) < .20f)
                frame.tangent = unit(before + after);
            if (!(dot(frame.tangent, frame.tangent) > .5f))
                return false;
        }
        const auto target = cross(frame.tangent, normals[i]);
        if (i == 0u) {
            const auto t = frame.tangent;
            const auto fallback = std::abs(t.z) < .8f ? Vec3f{0.f, 0.f, 1.f} : Vec3f{0.f, 1.f, 0.f};
            axes[i] = unit(length(target) > .20f ? target : cross(t, fallback));
        } else {
            axes[i] = transport_section(axes[i - 1u], frames[i - 1u].tangent, frame.tangent);
            axes[i] = unit(axes[i] - frame.tangent * dot(axes[i], frame.tangent));
            roll[i] = roll[i - 1u];
            if (length(target) > .20f) {
                const float measured = std::atan2(dot(target, cross(frame.tangent, axes[i])), dot(target, axes[i]));
                roll[i] += std::clamp(std::remainder(measured - roll[i], tau), -.48f, .48f);
            }
        }
    }
    for (unsigned pass = 0; pass < 4u; ++pass) {
        auto next = roll;
        for (std::size_t i = 0; i < count; ++i) {
            const auto a = i ? i - 1u : i;
            const auto b = std::min(i + 1u, count - 1u);
            next[i] = std::lerp(roll[i], .5f * (roll[a] + roll[b]), .54f);
        }
        roll = next;
    }
    for (std::size_t i = 0; i < count; ++i) {
        auto &frame = frames[i];
        frame.lateral = axes[i] * std::cos(roll[i]) + cross(frame.tangent, axes[i]) * std::sin(roll[i]);
        frame.normal = cross(frame.lateral, frame.tangent);
    }
    return true;
}

struct AnimeStation {
    Vec3f pos, tangent, normal, lateral;
    LinearRgb pigment;
    float left, right; // Signed limits in the unrolled section frame.
    std::optional<Vec2f> depth;
    float spacing, breadth, front, v;
};
struct AnimeRail {
    std::vector<AnimeStation> stations;
    StructuralHem hem;
    U32 flags{};
    float length{};
    bool braid{}, continuous_braid_tip{}, seated_root{}, outer_fringe{}, long_tail{};
};

// On intermediate rings the snapped exterior hit already witnesses the front.
// Trace its first inward wall without repeating the full lateral surface walk.
std::optional<Vec2f> anime_wall_depth(const SourceAnalysis &source, const SurfaceHit &front,
                                    const StructuralStation &station, ComponentId component, float mm) {
    const auto normal = station.outward_normal;
    if (dot(front.normal, normal) < .45f)
        return {};
    const auto start = front.position - normal * (.15f * mm);
    const auto exterior = ray_cast(source.mesh, source.exterior_bvh, start, normal * -1.f, 30.f * mm, front.ref.face);
    const auto cavity = ray_cast(source.mesh, source.cavity_barrier_bvh, start, normal * -1.f, 30.f * mm);
    const float height = dot(front.position - station.pos, normal);
    if (cavity && (!exterior || cavity->distance < exterior->distance))
        return Vec2f{dot(cavity->position - station.pos, normal), height};
    if (exterior && source.faces[std::size_t(exterior->ref.face)].component == component && dot(exterior->normal, normal) < -.20f)
        return Vec2f{dot(exterior->position - station.pos, normal), height};
    return {};
}

// Nearby exterior voxels capture a curved component across the rail without
// requiring that the surface remain in the tangent plane.
float exterior_breadth(const CoverageSurface &surface, const AnimeLaneCandidate &candidate,
                       const StructuralStation &station, ComponentId component, float mm) {
    float left = 0.f, right = 0.f;
    for (const auto &point : candidate.footprint) {
        const auto &sample = surface.samples[point.sample];
        if (sample.component != component || dot(sample.normal, station.sheet_normal) < .30f)
            continue;
        const auto offset = sample.position - station.pos;
        if (std::abs(dot(offset, station.tangent)) > 7.f * mm ||
            std::abs(dot(offset, station.outward_normal)) > 14.f * mm)
            continue;
        const float across = dot(offset, station.lateral_axis);
        if (std::abs(across) > 29.f * mm)
            continue;
        left = std::min(left, across);
        right = std::max(right, across);
    }
    return right - left;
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

// Measure turning over a physical chord window. This suppresses tiny guide
// steps and keeps dense source sampling from stealing the curl's rings.
std::array<float, maximum_rings> anime_ring_distances(std::span<const PathSample> points, std::span<const float> arc,
                                                     std::size_t count, float mm) {
    constexpr std::size_t max_sites = 192u;
    const float length_mm = arc.back() / mm;
    const auto sites = std::size_t(std::clamp(std::ceil(length_mm / 4.f) + 1.f, 7.f, float(max_sites)));
    const float site_step = arc.back() / float(sites - 1u);
    std::array<Vec3f, max_sites> samples;
    std::array<float, max_sites> angles{}, turn{};
    std::size_t segment = 1u;
    for (std::size_t i = 0; i < sites; ++i) {
        const float distance = site_step * float(i);
        while (segment + 1u < arc.size() && arc[segment] < distance)
            ++segment;
        const float span = arc[segment] - arc[segment - 1u];
        const float t = span > 0.f ? saturate((distance - arc[segment - 1u]) / span) : 0.f;
        samples[i] = points[segment - 1u].position + (points[segment].position - points[segment - 1u].position) * t;
    }
    for (std::size_t i = 1u; i + 1u < sites; ++i) {
        const auto a = unit(samples[i] - samples[i - 1u]), b = unit(samples[i + 1u] - samples[i]);
        if (dot(a, a) > .5f && dot(b, b) > .5f)
            angles[i] = std::max(0.f, std::atan2(length(cross(a, b)), dot(a, b)) - .025f);
    }
    for (std::size_t i = 1u; i < sites; ++i)
        turn[i] = turn[i - 1u] + .5f * (angles[i - 1u] + angles[i]);
    const float total_turn = turn[sites - 1u];
    const float turn_share = .45f * smooth_step(total_turn / .55f);
    std::array<float, max_sites> weight{};
    for (std::size_t i = 1u; i < sites; ++i) {
        const float distance_share = float(i) / float(sites - 1u);
        weight[i] = std::lerp(distance_share, total_turn > 0.f ? turn[i] / total_turn : distance_share, turn_share);
    }
    std::array<float, maximum_rings> distance{};
    distance[count - 1u] = arc.back();
    const float mean_step = arc.back() / float(count - 1u);
    const float min_step = .31f * mean_step, max_step = 1.42f * mean_step;
    std::size_t site = 1u;
    for (std::size_t i = 1u; i + 1u < count; ++i) {
        const float u = float(i) / float(count - 1u);
        while (site + 1u < sites && weight[site] < u)
            ++site;
        const float t = saturate((u - weight[site - 1u]) / (weight[site] - weight[site - 1u]));
        const float target = site_step * (float(site - 1u) + t);
        const float remaining = float(count - 1u - i);
        const float lo = std::max(distance[i - 1u] + min_step, arc.back() - remaining * max_step);
        const float hi = std::min(distance[i - 1u] + max_step, arc.back() - remaining * min_step);
        distance[i] = std::clamp(target, lo, std::max(lo, hi));
    }
    return distance;
}

AnimeRail prepare_anime_rail(const CardV2Context &ctx, const StructuralGuideView &guide,
                            const AnimeLaneCandidate &candidate, const CoverageSurface &surface,
                            LockTier tier, std::span<const NeighborRail> neighbors, std::size_t max_rows, float mm) {
    AnimeRail rail;
    const auto &source = ctx.analysis.source;
    const auto points = guide.points;
    std::vector<float> arc(points.size());
    for (std::size_t i = 1; i < points.size(); ++i)
        arc[i] = arc[i - 1u] + length(points[i].position - points[i - 1u].position);
    rail.length = arc.back();
    const auto rings = ring_range(candidate.arc, mm, candidate.on_braid);
    const auto count = std::min(max_rows, rings.high);
    if (!(rail.length > 0.f && std::isfinite(rail.length)) || count < rings.low)
        return rail;
    const auto targets = anime_ring_distances(points, arc, count, mm);
    rail.braid = candidate.on_braid;
    rail.outer_fringe = outer_fringe(candidate.region.zone);
    rail.long_tail = !candidate.region.cranial && candidate.deep_tail;
    const bool cranial = candidate.region.cranial;
    rail.seated_root = tier == LockTier::base && cranial && candidate.region.zone != CoverageZone::crest &&
                       guide.points.front().position.z > source.cranial.head_center.z + .30f * source.cranial.skull_radius;
    const auto widths = width_range(guide.feature, tier, rail.braid);
    const float limit = mm * std::clamp(.76f * widths.high + 6.f, 18.f, 39.f);
    struct StationSeed {
        Vec3f position, outward;
        std::size_t witness;
    };
    std::vector<StationSeed> seeds;
    seeds.reserve(count);
    for (std::size_t ring = 0; ring < count; ++ring) {
        const float target = targets[ring];
        const auto it = std::upper_bound(arc.begin() + 1, arc.end() - 1, target);
        const auto j = std::size_t(it - arc.begin());
        const float span = arc[j] - arc[j - 1u];
        const float f = span > 0.f ? saturate((target - arc[j - 1u]) / span) : 1.f;
        const auto witness = ring + 1u == count ? points.size() - 1u : f < .5f ? j - 1u : j;
        const auto blend = [&](Vec3f a, Vec3f b) { return a + (b - a) * f; };
        seeds.push_back({blend(points[j - 1u].position, points[j].position),
                         unit(blend(points[j - 1u].outward, points[j].outward)), witness});
    }
    std::vector<Vec3f> centers, next;
    centers.reserve(count);
    for (const auto &seed : seeds)
        centers.push_back(seed.position);
    next = centers;
    const float fair_limit = std::min((rail.braid ? 4.2f : cranial ? 2.8f : 5.0f) * mm,
                                     .42f * rail.length / float(count - 1u));
    for (unsigned pass = 0; pass < 5u; ++pass) {
        for (std::size_t i = 1; i + 1u < count; ++i) {
            const float before = targets[i] - targets[i - 1u], after = targets[i + 1u] - targets[i];
            const auto chord = centers[i + 1u] - centers[i - 1u];
            const auto laplacian = centers[i - 1u] + chord * (before / (before + after)) - centers[i];
            const auto delta = centers[i] + laplacian * .56f - seeds[i].position;
            const float local_limit = std::min(fair_limit, .42f * std::min(before, after));
            next[i] = seeds[i].position + delta * std::min(1.f, local_limit / std::max(1e-15f, length(delta)));
        }
        centers.swap(next);
    }
    std::array<Vec3f, maximum_rings> normals;
    std::array<LoftFrame, maximum_rings> frames;
    std::array<std::optional<SurfaceHit>, maximum_rings> fronts;
    for (std::size_t i = 0; i < count; ++i) {
        const auto st = structural_station(ctx.analysis, guide, seeds[i].witness);
        const auto component = st.support.face >= 0 ? source.faces[std::size_t(st.support.face)].component : guide.component;
        const SurfaceFilter filter{st.sheet_normal, .34f, component};
        fronts[i] = nearest_exterior_seeded(source, centers[i], 4.f * mm, filter, st.support.face);
        normals[i] = fronts[i] ? unit(fronts[i]->normal * .55f + seeds[i].outward * .45f) : seeds[i].outward;
    }
    if (!anime_loft_frames(centers, std::span(normals).first(count), std::span(frames).first(count), mm))
        return rail;
    rail.stations.reserve(count);
    for (std::size_t ring = 0; ring < count; ++ring) {
        const auto origin = centers[ring];
        auto st = structural_station(ctx.analysis, guide, seeds[ring].witness);
        auto local_guide = guide;
        if (st.support.face >= 0)
            local_guide.component = source.faces[std::size_t(st.support.face)].component;
        const auto &front = fronts[ring];
        const auto [tangent, normal, lateral] = frames[ring];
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
        // Only shortlisted locks reach this loop. Sparse full sections provide
        // width and centering evidence. The other rings need only a wall ray.
        const bool section_key = ring == 0u || ring == count / 3u || ring == (2u * count) / 3u || ring + 1u == count;
        const auto proof = section_key ? probe_structural_section(ctx.analysis, local_guide, probe, limit, 30.f * mm)
                                       : StructuralSectionProbe{};
        auto depth = proof.depth;
        if (depth) {
            const float shift = dot(probe.pos - st.pos, normal);
            depth = Vec2f{depth->x + shift, depth->y + shift};
        } else if (front) {
            depth = anime_wall_depth(source, *front, st, local_guide.component, mm);
        }
        float left = proof.lateral ? proof.lateral->x : 0.f;
        float right = proof.lateral ? proof.lateral->y : 0.f;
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
        const float front_height = front ? dot(front->position - st.pos, normal) : depth ? depth->y : 0.f;
        if (!depth || !(depth->y > depth->x && front_height > depth->x && std::isfinite(depth->y - depth->x))) {
            depth.reset();
            rail.flags |= AH_CARD_V2_RANGE_DEPTH_UNOBSERVED;
        }
        const auto ref = front ? front->ref : st.support;
        const auto color = ref.face >= 0 && source.faces[std::size_t(ref.face)].classification == FaceClass::exterior
            ? sample_base_color(ctx.mesh, ref, ctx.solve.fallback_color) : ctx.solve.fallback_color;
        const float spacing = lateral_spacing(ctx, guide, st, neighbors, candidate.lane, tier, mm);
        const float breadth = exterior_breadth(surface, candidate, st, local_guide.component, mm);
        rail.stations.push_back({st.pos, tangent, normal, lateral, color, left, right, depth, spacing, breadth, front_height, targets[ring] / rail.length});
    }
    const auto &braids = ctx.analysis.flow.braids;
    const auto terminal = structural_station(ctx.analysis, guide, points.size() - 1u).braid_section;
    if (rail.braid && terminal >= 0) {
        rail.continuous_braid_tip = std::ranges::any_of(braids.links, [&](const BraidSectionLink &link) {
            return link.from == U32(terminal) && link.kind != BraidSectionLinkKind::counter_winding_pair;
        });
    }
    if (!guide.hem)
        rail.hem = probe_structural_hem(ctx.analysis, guide);

    // Smooth exterior pigment independently of section evidence.
    const auto measured = rail.stations;
    for (std::size_t i = 0; i < count; ++i) {
        const auto lo = i > 2u ? i - 2u : 0u, hi = std::min(i + 2u, count - 1u);
        auto &station = rail.stations[i];
        if (station.right - station.left < .15f * mm && station.breadth < widths.target * mm)
            rail.flags |= AH_CARD_V2_RANGE_WIDTH_UNOBSERVED;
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

bool inspect_anime_rows(const CardV2Context &ctx, std::span<const CardV2Row> rows,
                        std::span<const LoftFrame> frames, float margin,
                        float root_margin, std::vector<bool> &folded, std::vector<bool> &blocked) {
    const auto &source = ctx.analysis.source;
    bool valid = true;
    const auto ring_center = [&](std::size_t idx) {
        const auto &p = rows[idx].position;
        return (p[0] + p[1] + p[2] + p[3]) * .25f;
    };
    const auto &root = rows.front().position;
    const auto &tip = rows.back().position;
    if (!front_face(root[3], root[2], root[1], frames.front().tangent * -1.f) ||
        !front_face(root[3], root[1], root[0], frames.front().tangent * -1.f)) {
        folded.front() = true;
        valid = false;
    }
    if (!front_face(tip[0], tip[1], tip[2], frames.back().tangent) ||
        !front_face(tip[0], tip[2], tip[3], frames.back().tangent)) {
        folded.back() = true;
        valid = false;
    }
    for (std::size_t i = 0; i + 1u < rows.size(); ++i) {
        const auto start = ring_center(i), end = ring_center(i + 1u);
        for (U32 column = 0; column < 4u; ++column) {
            const U32 next = (column + 1u) % 4u;
            const auto a = rows[i].position[column], b = rows[i].position[next];
            const auto c = rows[i + 1u].position[next], d = rows[i + 1u].position[column];
            const auto near_outward = (a - start) + (b - start) + (c - end);
            const auto far_outward = (a - start) + (c - end) + (d - end);
            if (!front_face(a, b, c, near_outward) || !front_face(a, c, d, far_outward)) {
                folded[i] = folded[i + 1u] = true;
                valid = false;
            }
        }
    }
    if (!valid)
        return false;
    if (!source.explicit_head)
        return true;

    bool clear = true;
    for (std::size_t i = 0; i + 1u < rows.size(); ++i) {
        const float face_margin = i == 0u ? root_margin : margin;
        for (U32 column = 0; column < 4u; ++column) {
            const U32 next = (column + 1u) % 4u;
            const auto a = rows[i].position[column], b = rows[i].position[next];
            const auto c = rows[i + 1u].position[next], d = rows[i + 1u].position[column];
            if (!clear_anime_face(source, a, b, c, face_margin, 7) ||
                !clear_anime_face(source, a, c, d, face_margin, 7)) {
                blocked[i] = blocked[i + 1u] = true;
                clear = false;
                break;
            }
        }
    }
    if (!clear_anime_face(source, root[3], root[2], root[1], root_margin, 7) ||
        !clear_anime_face(source, root[3], root[1], root[0], root_margin, 7)) {
        blocked.front() = true;
        clear = false;
    }
    if (!clear_anime_face(source, tip[0], tip[1], tip[2], margin, 7) ||
        !clear_anime_face(source, tip[0], tip[2], tip[3], margin, 7)) {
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

// Spread a tight limit into adjacent rings, keeping every original upper
// bound. Ordinary Laplacian smoothing would widen the pinched ring again.
void feather_loft_scales(std::span<float> scales) {
    std::array<float, maximum_rings> next;
    for (unsigned pass = 0; pass < 2u; ++pass) {
        for (std::size_t i = 0; i < scales.size(); ++i) {
            const auto a = i ? i - 1u : i;
            const auto b = std::min(i + 1u, scales.size() - 1u);
            next[i] = std::min({scales[i], scales[a] + .31f, scales[b] + .31f,
                               .28f * scales[a] + .44f * scales[i] + .28f * scales[b]});
        }
        std::copy_n(next.begin(), scales.size(), scales.begin());
    }
}

bool emit_anime_lock(const CardV2Context &ctx, CardV2Geometry &out, StructuralGuideView guide,
                     const AnimeRail &rail, LockTier tier, float mm, float &coverage_scale) {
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
    const auto limits = width_range(guide.feature, tier, rail.braid);
    const bool braid = rail.braid;
    const float micro = .20f * mm;
    const float step = rail.length / float(count - 1u);
    const float spacing_scale = base ? (rail.outer_fringe ? 2.02f : 1.88f) : 1.48f;
    const float margin = mm * std::max(0.f, ctx.solve.head_clearance_mm);
    const float root_margin = std::min(margin, .25f * mm);
    std::vector<float> width(count), across(count), front(count);
    std::vector<CardV2Row> rows(count);
    struct RingFit {
        float fold{1.f}, contact_width{1.f}, inner{1.f}, bevel{1.f}, lift{};
    };
    std::vector<RingFit> fits(count);
    std::vector<float> breadth, spacing;
    for (std::size_t i = 1u; i + 1u < count; ++i) {
        const auto &s = rail.stations[i];
        if (s.v < .18f || s.v > .77f)
            continue;
        // A supported span can add a little volume. A probe miss or early hit
        // on a rounded lobe cannot reduce the design width.
        breadth.push_back(std::max(s.breadth, .82f * (s.right - s.left)));
        if (std::isfinite(s.spacing))
            spacing.push_back(s.spacing);
    }
    std::sort(breadth.begin(), breadth.end());
    std::sort(spacing.begin(), spacing.end());
    const float spacing_width = spacing.empty() ? limits.target * mm : spacing_scale * spacing[spacing.size() / 2u];
    const float breadth_width = breadth.empty() ? 0.f : breadth[(breadth.size() - 1u) * 7u / 10u] * (base ? 1.12f : .86f);
    const float overlap = base && rail.outer_fringe ? 1.07f : 1.f;
    const float body_width = std::clamp(overlap * std::max({spacing_width, breadth_width, limits.target * mm}),
                                        limits.target * mm, limits.high * mm);
    const float taper_start = braid ? .85f : rail.long_tail ? (base ? .85f : .77f) : base ? .77f : .68f;
    for (std::size_t i = 0; i < count; ++i) {
        const auto &s = rail.stations[i];
        const float v = s.v;
        const float root_fair = std::lerp(base ? .94f : .88f, 1.f, smooth_step(v / .20f));
        const float mid_fair = 1.f + (braid ? .08f : .045f) * std::sin(std::numbers::pi_v<float> * v);
        const float tip = smooth_step((v - taper_start) / (1.f - taper_start));
        const float local = std::isfinite(s.spacing) ? spacing_scale * s.spacing : body_width;
        const float shape = std::lerp(body_width, std::clamp(local, .91f * body_width, 1.09f * body_width), .36f);
        const float envelope = std::clamp(shape * root_fair * mid_fair, limits.floor * mm, limits.high * mm);
        const float tip_width = rail.continuous_braid_tip ? .88f * body_width : chisel ? .46f * body_width : .40f * mm;
        width[i] = std::lerp(envelope, tip_width, tip);
        across[i] = std::clamp(.20f * (s.left + s.right), -1.45f * mm, 1.45f * mm);
        front[i] = s.front;
    }
    auto width_next = width;
    auto across_next = across;
    auto front_next = front;
    for (unsigned pass = 0; pass < 5u; ++pass) {
        for (std::size_t i = 1; i + 1u < count; ++i) {
            const auto &s = rail.stations[i];
            const float v = s.v;
            // Do not diffuse the tip back into the covered part of the lock.
            const float lower = v <= taper_start ? limits.floor * mm : micro;
            const float strength = .56f * (1.f - smooth_step((v - taper_start) / (1.f - taper_start)));
            const float t = (v - rail.stations[i - 1u].v) / (rail.stations[i + 1u].v - rail.stations[i - 1u].v);
            width_next[i] = std::max(lower, std::lerp(width[i], std::lerp(width[i - 1u], width[i + 1u], t), strength));
            across_next[i] = std::lerp(across[i], std::lerp(across[i - 1u], across[i + 1u], t), .63f);
            front_next[i] = std::clamp(std::lerp(front[i], std::lerp(front[i - 1u], front[i + 1u], t), .62f),
                                       s.front - 1.4f * mm, s.front + .35f * mm);
        }
        width.swap(width_next);
        across.swap(across_next);
        front.swap(front_next);
    }
    for (std::size_t i = 1; i < count; ++i)
        if (rail.stations[i].v >= taper_start && !rail.continuous_braid_tip)
            width[i] = std::min(width[i], width[i - 1u]);

    const float root_tuck = (rail.seated_root ? 1.8f : base ? 1.55f : 1.2f) * mm;
    std::vector<bool> folded(count), blocked(count);
    std::array<Vec3f, maximum_rings> crests, normals;
    std::array<LoftFrame, maximum_rings> frames;
    std::array<float, maximum_rings> crest_height, half_width, depth, bevel, width_scale, depth_scale, fold_scale;
    unsigned winding_failures = 0;
    float rail_scale = 1.f, hem_scale = 1.f;
    for (unsigned attempt = 0; attempt < 10u; ++attempt) {
        for (std::size_t i = 0; i < count; ++i) {
            const auto &s = rail.stations[i];
            const float v = s.v;
            const float arch = std::sin(std::numbers::pi_v<float> * v);
            const float seating = 1.f - smooth_step(v / .18f);
            const float body_lift = (base ? -1.2f : .60f + .80f * arch) * mm;
            const float back = s.depth ? s.depth->x : -std::numeric_limits<float>::infinity();
            const float crest = std::clamp(front[i] + std::lerp(body_lift, -root_tuck, seating) + fits[i].lift,
                                           back + micro, s.front + 2.f * mm);
            const float axial = i + 1u == count
                ? hem_scale * anime_hem_offset(*guide.hem, across[i], .16f * std::min(step, length(s.pos - rail.stations[i - 1u].pos)))
                : 0.f;
            crest_height[i] = crest;
            crests[i] = s.pos + s.lateral * across[i] + s.normal * crest + s.tangent * axial;
            normals[i] = s.normal;
            width_scale[i] = depth_scale[i] = 1.f;
            fold_scale[i] = std::min(rail_scale, fits[i].fold);
        }
        if (!anime_loft_frames(std::span(crests).first(count), std::span(normals).first(count),
                               std::span(frames).first(count), mm))
            return false;

        feather_loft_scales(std::span(fold_scale).first(count));
        for (std::size_t i = 0; i < count; ++i) {
            const float arch = std::sin(std::numbers::pi_v<float> * rail.stations[i].v);
            const float ratio = base ? .28f + .06f * arch : braid ? .38f : .35f + .03f * arch;
            const float ring_width = width[i] * fold_scale[i] * fits[i].contact_width;
            half_width[i] = .5f * std::max(micro, ring_width);
            const float nominal = base ? std::min(ratio * ring_width, 13.f * mm) : ratio * ring_width;
            depth[i] = std::max(micro, nominal * fits[i].inner);
        }
        // Keep transverse offset below the projected radius of curvature on
        // both rings of each chord. Cap width and depth independently so a
        // bend in the thickness plane can retain its silhouette width.
        for (std::size_t i = 0; i + 1u < count; ++i) {
            const auto chord = crests[i + 1u] - crests[i];
            const float ds = length(chord);
            const auto delta = frames[i + 1u].tangent - frames[i].tangent;
            for (std::size_t j = i; j <= i + 1u; ++j) {
                const float theta_lat = std::abs(dot(delta, frames[j].lateral));
                const float theta_nrm = std::abs(dot(delta, frames[j].normal));
                width_scale[j] = std::min(width_scale[j], .40f * ds / (std::max(theta_lat, 1e-4f) * half_width[j]));
                depth_scale[j] = std::min(depth_scale[j], .40f * ds / (std::max(theta_nrm, 1e-4f) * depth[j]));
            }
        }
        // Fold the measured wall into the depth envelope before fairing.
        // An abrupt observed limit must not create a step at the next ring.
        for (std::size_t i = 0; i < count; ++i) {
            const auto &s = rail.stations[i];
            const float projection = dot(frames[i].normal, s.normal);
            const float room = projection < 0.f ? s.front + 2.f * mm - crest_height[i]
                              : s.depth ? crest_height[i] - s.depth->x : std::numeric_limits<float>::infinity();
            if (std::abs(projection) > 1e-4f)
                depth_scale[i] = std::min(depth_scale[i], room / (std::abs(projection) * depth[i]));
        }
        feather_loft_scales(std::span(depth_scale).first(count));
        for (std::size_t i = 0; i < count; ++i) {
            const auto &s = rail.stations[i];
            const auto &frame = frames[i];
            const float inner_depth = std::max(micro, depth[i] * depth_scale[i]);
            bevel[i] = std::min(.74f * inner_depth, .22f * depth[i] * fits[i].bevel);
            depth[i] = inner_depth;
            const float transverse_rise = std::abs(dot(frame.lateral, s.normal));
            if (transverse_rise > 1e-4f) {
                const float bevel_height = crest_height[i] - bevel[i] * dot(frame.normal, s.normal);
                const float outer_room = s.front + 2.f * mm - bevel_height;
                const float inner_room = s.depth ? bevel_height - s.depth->x : std::numeric_limits<float>::infinity();
                const float bevel_room = std::max(0.f, std::min(outer_room, inner_room));
                width_scale[i] = std::min(width_scale[i], bevel_room / (transverse_rise * half_width[i]));
            }
        }
        feather_loft_scales(std::span(width_scale).first(count));

        float middle_width = 0.f;
        std::size_t middle_count = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto &s = rail.stations[i];
            const auto &frame = frames[i];
            const float half = std::max(.5f * micro, half_width[i] * width_scale[i]);
            if (i >= count / 4u && i < 3u * count / 4u) {
                middle_width += 2.f * half;
                ++middle_count;
            }
            const auto ridge = crests[i];
            const auto bevel_center = ridge - frame.normal * bevel[i];
            rows[i].position = {ridge, bevel_center + frame.lateral * half, ridge - frame.normal * depth[i],
                                bevel_center - frame.lateral * half};
            rows[i].color = s.pigment;
        }
        std::fill(folded.begin(), folded.end(), false);
        std::fill(blocked.begin(), blocked.end(), false);
        if (inspect_anime_rows(ctx, rows, std::span(frames).first(count), margin, root_margin, folded, blocked)) {
            if (!append_card_v2_grid(ctx, rows, 4, range, out))
                return false;
            const float average = middle_width / float(middle_count);
            coverage_scale = std::clamp(average / (.80f * limits.high * mm), .18f, 1.f);
            return true;
        }
        if (std::ranges::any_of(folded, [](bool hit) { return hit; })) {
            ++winding_failures;
            if (folded.back())
                hem_scale *= .5f;
            for (std::size_t i = 0; i < count; ++i)
                if (folded[i])
                    fits[i].fold = std::max(.18f, .69f * fits[i].fold);
            // Repeated folds get a coherent scale across the whole rail, so
            // cascading local repairs cannot leave alternating wide rings.
            if (winding_failures >= 3u)
                rail_scale = std::max(.18f, .64f * rail_scale);
            continue;
        }
        for (std::size_t i = 0; i < count; ++i) {
            auto &fit = fits[i];
            const bool near_contact = (i && blocked[i - 1u]) || (i + 1u < count && blocked[i + 1u]);
            const float influence = blocked[i] ? 1.f : near_contact ? .30f : 0.f;
            const float previous = fit.inner;
            fit.inner = std::max(.25f, fit.inner - .38f * influence);
            // Head contact first moves only the back ridge. Keep the original
            // 2 mm limit even when neighboring rings need different relief.
            if (previous <= .65f)
                fit.bevel = std::max(.22f, fit.bevel - .28f * influence);
            if (previous <= .44f) {
                fit.lift = std::min(2.f * mm, fit.lift + .68f * mm * influence);
                fit.contact_width = std::max(.36f, fit.contact_width - .14f * influence);
            }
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

constexpr std::size_t tail_side(CoverageZone zone) {
    if (zone == CoverageZone::left_tail || zone == CoverageZone::left_braid)
        return 0u;
    if (zone == CoverageZone::right_tail || zone == CoverageZone::right_braid)
        return 1u;
    return 2u;
}

std::vector<std::size_t> region_quotas(std::span<const RegionGroup> groups, const std::vector<bool> &unavailable,
                                       std::size_t desired, LockTier tier, std::size_t cranial_percent,
                                       bool bilateral_distal) {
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
        const auto preferred = (cranial_percent * desired + 50u) / 100u;
        const std::size_t protected_slots = std::min(available[head], cranial_percent ? preferred : (53u * desired + 99u) / 100u);
        const std::size_t distal_floor = std::min(significant[extensions], desired - protected_slots);
        const float cranial_area = std::sqrt(area[head]), distal_area = std::sqrt(area[extensions]);
        const auto proportional = std::size_t(std::lround(float(desired) * cranial_area /
                                                         std::max(1e-6f, cranial_area + distal_area)));
        const auto head_target = cranial_percent ? protected_slots : std::max(proportional, protected_slots);
        cranial_slots = std::min({available[head], desired - distal_floor, head_target});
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
        constexpr std::array head_zones{CoverageZone::crown, CoverageZone::fringe, CoverageZone::back,
                                        CoverageZone::cheek, CoverageZone::crest};
        constexpr std::array distal_zones{CoverageZone::left_braid, CoverageZone::right_braid, CoverageZone::braid,
                                          CoverageZone::left_tail, CoverageZone::right_tail};
        const auto &zones = pool == head ? head_zones : distal_zones;
        for (const auto zone : zones) {
            if (assigned >= slots[pool])
                break;
            std::size_t strongest = groups.size();
            bool covered = false;
            for (std::size_t i = 0; i < groups.size(); ++i) {
                if (groups[i].region.zone != zone || !capacity[i])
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
        std::array<std::size_t, 2> side_goal{}, side_assigned{};
        if (pool == extensions && bilateral_distal) {
            std::array<std::size_t, 2> side_capacity{};
            for (std::size_t i = 0; i < groups.size(); ++i) {
                const auto side = tail_side(groups[i].region.zone);
                if (side < 2u) {
                    side_capacity[side] += capacity[i];
                    side_assigned[side] += quotas[i];
                }
            }
            const auto side_slots = std::min(slots[pool], side_capacity[0] + side_capacity[1]);
            side_goal[0] = std::clamp((side_slots + 1u) / 2u, side_slots - std::min(side_slots, side_capacity[1]),
                                      std::min(side_slots, side_capacity[0]));
            side_goal[1] = side_slots - side_goal[0];
        }
        for (; assigned < slots[pool]; ++assigned) {
            const bool balance_sides = side_assigned[0] < side_goal[0] || side_assigned[1] < side_goal[1];
            float best = -1.f;
            std::size_t next = groups.size();
            for (std::size_t i = 0; i < groups.size(); ++i) {
                if (pool_of(i) != pool || quotas[i] >= capacity[i])
                    continue;
                const auto zone = groups[i].region.zone;
                const auto side = tail_side(zone);
                if (balance_sides && (side >= 2u || side_assigned[side] >= side_goal[side]))
                    continue;
                const bool sculpted_braid = zone == CoverageZone::braid || zone == CoverageZone::left_braid ||
                                            zone == CoverageZone::right_braid;
                float emphasis = 1.f;
                if (tier == LockTier::base) {
                    if (zone == CoverageZone::crown || zone == CoverageZone::back)
                        emphasis = 1.30f;
                    else if (outer_fringe(zone) || sculpted_braid)
                        emphasis = 1.20f;
                } else if (zone == CoverageZone::fringe || zone == CoverageZone::cheek || sculpted_braid) {
                    emphasis = 1.35f;
                }
                const float weight = emphasis * std::sqrt(groups[i].area) / (float(quotas[i]) + .70f);
                if (weight > best) {
                    best = weight;
                    next = i;
                }
            }
            if (next == groups.size())
                break;
            ++quotas[next];
            const auto side = tail_side(groups[next].region.zone);
            if (side < 2u)
                ++side_assigned[side];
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
    constexpr auto minimum_cost = tube_triangles(minimum_rings);
    const auto goal = std::max(budget * 93u / 100u, std::min(budget, used() + minimum_cost));
    if (candidates.empty() || used() + minimum_cost > goal)
        return;
    const auto groups = coverage_groups(candidates, surface, source.cranial);
    std::array<std::vector<std::size_t>, 2> regional_lanes, side_lanes;
    std::array<std::size_t, 2> long_tails{};
    std::size_t braid_rails = 0;
    for (const auto &group : groups) {
        const bool cranial = group.region.cranial;
        auto &pool = regional_lanes[cranial ? 0u : 1u];
        pool.insert(pool.end(), group.lanes.begin(), group.lanes.end());
        if (cranial)
            continue;
        const auto side = tail_side(group.region.zone);
        if (side < 2u)
            side_lanes[side].insert(side_lanes[side].end(), group.lanes.begin(), group.lanes.end());
        if (group.area < 85.f)
            continue;
        for (const auto index : group.lanes) {
            const auto &candidate = candidates[index];
            if (candidate.on_braid)
                ++braid_rails;
            else if (side < 2u && candidate.deep_tail)
                ++long_tails[side];
        }
    }
    const bool braided = braid_rails >= 4u;
    const bool twin_tails = !braided && std::min(long_tails[0], long_tails[1]) >= 4u;
    const std::size_t cranial_percent = braided ? 50u : twin_tails ? 43u : 0u;
    std::vector<RingRange> ring_ranges;
    ring_ranges.reserve(candidates.size());
    for (const auto &candidate : candidates)
        ring_ranges.push_back(ring_range(candidate.arc, mm, candidate.on_braid));
    std::vector<bool> emitted(candidates.size());
    std::vector<std::pair<std::size_t, float>> base_rails;
    const auto run_tier = [&](LockTier tier, std::size_t limit) {
        if (used() + minimum_cost > limit)
            return;
        const bool base = tier == LockTier::base;
        const auto count_left = std::size_t(std::count(emitted.begin(), emitted.end(), false));
        const auto allowance = limit - used();
        // Leave room for denser sampling on the deepest rails. The selected
        // lengths determine the exact charge before geometry fitting.
        const std::size_t estimated_cost = twin_tails ? tube_triangles(14u) : tube_triangles(12u);
        const auto desired = std::min(count_left, std::max<std::size_t>(1u, allowance / estimated_cost));
        auto unavailable = emitted;
        const auto quotas = region_quotas(groups, unavailable, desired, tier, cranial_percent, braided || twin_tails);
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
                planner.cover(*index, base ? .82f : .87f, tier);
            }
        }
        std::vector<std::size_t> ring_caps(candidates.size());
        std::size_t reserved = 0;
        for (const auto &group : planned)
            for (const auto index : group)
                reserved += tube_triangles(ring_ranges[index].low);
        while (reserved > allowance) {
            std::size_t group = planned.size();
            float highest_share = -1.f;
            for (std::size_t i = 0; i < planned.size(); ++i) {
                if (planned[i].empty())
                    continue;
                const float share = float(planned[i].size()) / float(quotas[i]) - (planned[i].size() == 1u ? 2.f : 0.f);
                if (share > highest_share || group == planned.size()) {
                    highest_share = share;
                    group = i;
                }
            }
            const auto index = planned[group].back();
            unavailable[index] = false;
            reserved -= tube_triangles(ring_ranges[index].low);
            planned[group].pop_back();
        }
        std::vector<std::size_t> finalists;
        std::array<std::size_t, 2> side_target{};
        std::size_t planned_head = 0;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            if (groups[i].region.cranial)
                planned_head += planned[i].size();
            const auto side = tail_side(groups[i].region.zone);
            if (side < 2u)
                side_target[side] += planned[i].size();
            for (const auto index : planned[i]) {
                finalists.push_back(index);
                ring_caps[index] = ring_ranges[index].low;
                neighbors.push_back({candidates[index].lane, tier});
            }
        }
        // A spare station does more for a long curl than for a short cap lock.
        std::stable_sort(finalists.begin(), finalists.end(), [&](std::size_t a, std::size_t b) {
            const auto priority = [&](std::size_t index) {
                const auto &candidate = candidates[index];
                // Short braid turns benefit from a spare ring even when the
                // longer crown rails only arc gently over the dome.
                return candidate.arc + (candidate.on_braid ? 130.f * mm : 0.f);
            };
            return priority(a) > priority(b);
        });
        for (std::size_t pass = 0; pass < 4u && allowance - reserved >= 8u; ++pass)
            for (const auto index : finalists) {
                if (allowance - reserved < 8u)
                    break;
                if (ring_caps[index] < ring_ranges[index].high) {
                    ++ring_caps[index];
                    reserved += 8u;
                }
            }

        std::size_t selected = 0, cranial_emitted = 0;
        std::array<std::size_t, 2> side_emitted{};
        // Persistent invalid lanes cannot grow detailed fitting with pool size.
        std::size_t replacements = std::max<std::size_t>(4u, (finalists.size() + 2u) / 3u);
        const auto spare = [&] { return limit - used() - reserved; };
        const auto emit = [&](std::size_t index, std::size_t rows) {
            const auto &candidate = candidates[index];
            const auto guide = structural_guide(ctx.analysis, ctx.locks, candidate.lane);
            const auto rail = prepare_anime_rail(ctx, guide, candidate, surface, tier, neighbors, rows, mm);
            float coverage = 0.f;
            if (!emit_anime_lock(ctx, out, guide, rail, tier, mm, coverage)) {
                out.flags |= AH_CARD_V2_OUTPUT_REJECTED_RAILS;
                return false;
            }
            ++selected;
            cranial_emitted += std::size_t(candidate.region.cranial);
            const auto side = tail_side(candidate.region.zone);
            if (side < 2u)
                ++side_emitted[side];
            emitted[index] = true;
            repair.cover(index, coverage * (base ? .82f : .87f), tier);
            if (base)
                base_rails.emplace_back(index, coverage);
            return true;
        };
        const auto refill = [&](std::span<const std::size_t> pool, std::size_t wanted, std::size_t attempts) {
            if (!wanted || !attempts || spare() < minimum_cost)
                return;
            repair.initialize(unavailable, pool);
            const auto end = selected + wanted;
            for (std::size_t attempt = 0; attempt < attempts && replacements && selected < end && spare() >= minimum_cost;) {
                const auto index = repair.take(unavailable);
                if (!index)
                    break;
                const auto minimum = tube_triangles(ring_ranges[*index].low);
                if (spare() < minimum)
                    continue;
                const auto additional = (spare() - minimum) / (8u * std::max<std::size_t>(1u, end - selected));
                const auto cap = std::min(ring_ranges[*index].high, ring_ranges[*index].low + additional);
                unavailable[*index] = true;
                --replacements;
                ++attempt;
                if (emit(*index, cap))
                    neighbors.push_back({candidates[*index].lane, tier});
            }
        };
        // A failed fit releases exactly its charge. The other side and tier
        // retain their intended long-rail resolution during refills.
        for (std::size_t pool = 0; pool < 2u; ++pool) {
            const bool cranial = pool == 0u;
            std::size_t pool_target = 0;
            const auto retry_floor = cranial && !regional_lanes[1].empty() ? replacements / 2u : 0u;
            for (std::size_t i = 0; i < groups.size(); ++i) {
                if (groups[i].region.cranial != cranial || planned[i].empty())
                    continue;
                pool_target += planned[i].size();
                const auto before = selected;
                for (const auto index : planned[i]) {
                    reserved -= tube_triangles(ring_caps[index]);
                    if (!emit(index, ring_caps[index]))
                        std::erase_if(neighbors, [&](const NeighborRail &neighbor) {
                            return neighbor.lane == candidates[index].lane;
                        });
                }
                const auto missing = planned[i].size() - (selected - before);
                refill(groups[i].lanes, missing, std::min(replacements - retry_floor, missing + 2u));
            }
            if (!cranial && (braided || twin_tails))
                for (std::size_t side = 0; side < 2u; ++side) {
                    const auto missing = side_target[side] - std::min(side_target[side], side_emitted[side]);
                    refill(side_lanes[side], missing, std::min(replacements, 2u * missing));
                }
            const auto actual = cranial ? cranial_emitted : selected - cranial_emitted;
            const auto missing = pool_target - std::min(pool_target, actual);
            refill(regional_lanes[pool], missing, std::min(replacements - retry_floor, 3u * missing));
        }
        // Use any leftover budget after the planned set, preserving the split
        // when another candidate fits. Unused base budget rolls into hero.
        const auto extra = spare() / minimum_cost;
        if (extra && replacements) {
            const std::size_t head_target = finalists.empty() ? 0u
                : (planned_head * (selected + extra) + finalists.size() / 2u) / finalists.size();
            const auto head_extra = head_target > cranial_emitted ? std::min(extra, head_target - cranial_emitted) : 0u;
            refill(regional_lanes[0], head_extra, replacements);
            refill(regional_lanes[1], spare() / minimum_cost, replacements);
            refill(regional_lanes[0], spare() / minimum_cost, replacements);
        }
    };
    const auto start = used();
    const auto base_limit = start + (goal - start) * 49u / 100u;
    run_tier(LockTier::base, base_limit);
    run_tier(LockTier::hero, goal);
}

} // namespace mtg
#endif
