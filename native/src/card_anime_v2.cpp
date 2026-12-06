#ifndef __EMSCRIPTEN__
#include "card_v2_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>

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

    for (U32 y = tile.y0; y < tile.y1; ++y) {
        const float v = saturate(float(std::clamp(y, iy, ay) - iy) / float(interior_height));
        const float root = smooth_step(v / .15f);
        const float highlight = smooth_step((v - .24f) / .025f) * (1.f - smooth_step((v - .40f) / .035f));
        const float tip = smooth_step((v - .78f) / .22f);
        const float phase = tau * noise(seed ^ 0x2d7a91u);
        const float base = std::lerp(.15f, .47f, root);
        const float midtone = std::lerp(base, .56f, smooth_step((v - .40f) / .38f));
        const float shaded = std::lerp(midtone, .34f, tip * .68f);
        for (U32 x = tile.x0; x < tile.x1; ++x) {
            const bool interior = x >= ix && x <= ax && y >= iy && y <= ay;
            if (!opaque && !interior)
                continue;
            const float u = saturate(float(std::clamp(x, ix, ax) - ix) / float(interior_width));
            const float brush = .018f * std::sin(tau * (11.f * u + .07f * v) + phase) +
                                .009f * std::sin(tau * (29.f * u - .13f * v) - phase * .37f);
            const float strand_position = u * float(fibers) + .11f * std::sin(tau * (.72f * v) + phase);
            const auto strand_id = std::int32_t(std::floor(strand_position));
            const float across = 2.f * (strand_position - float(strand_id)) - 1.f;
            const float strand_jitter = noise(seed ^ U32(strand_id + 17));
            const float strand_width = .63f - .08f * v + .06f * strand_jitter;
            const float strand_alpha = saturate((strand_width - std::abs(across)) * 6.f) *
                                       smooth_step((.92f - v) * 8.f);
            const float derivative = .11f * tau * .72f * std::cos(tau * (.72f * v) + phase);
            const float normal_x = .23f * across + .045f * std::sin(tau * (7.f * u + phase));
            const auto normal = unit(Vec3f{normal_x, -.075f * derivative * across, 1.f});
            const float tone_linear = saturate(shaded + .18f * highlight * (1.f - .25f * std::abs(across)) + brush);
            const auto tone = srgb_byte(tone_linear * (.96f + .04f * strand_jitter));
            const auto coverage = opaque ? std::uint8_t(255) : byte(interior ? strand_alpha : 0.f);
            const auto offset = std::size_t(y) * o.atlas_width * 4u + std::size_t(x) * 4u;
            write_pixel(storage, offset, 0, {tone, tone, tone, coverage});
            write_pixel(storage, offset, 1,
                        {byte(.5f + .5f * normal.x), byte(.5f + .5f * normal.y),
                         byte(.5f + .5f * normal.z), byte(std::atan2(1.f, derivative) / tau)});
            write_pixel(storage, offset, 2,
                        {byte(float(std::max(0, strand_id)) / float(fibers)), byte(v),
                         byte(.22f + .58f * highlight + .12f * (1.f - across * across)),
                         opaque ? std::uint8_t(255) : coverage});
            if (interior && (opaque || coverage != 0))
                occupied[std::size_t(y - tile.y0) * (tile.x1 - tile.x0) + (x - tile.x0)] = 1;
        }
    }
    if (!opaque)
        dilate_alpha_tile(o, storage, tile, occupied);
}

struct AnimeLaneCandidate {
    std::size_t lane{};
    StructuralLockId lock{invalid_id};
    ComponentId component{invalid_id};
    ComponentId attachment_component{invalid_id};
    FeatureId feature_id{invalid_id};
    FeatureKind feature{FeatureKind::sheet};
    std::int32_t updo_region{invalid_id};
    bool representative{};
    bool posterior{};
    bool stem_routed{};
    bool braid_linked{};
    bool updo_linked{};
    std::vector<std::int32_t> braid_sections;
    float priority{};
    U32 tie{};
};

bool contains(const std::vector<std::int32_t> &values, std::int32_t value) {
    return std::find(values.begin(), values.end(), value) != values.end();
}

bool candidate_has_braid_section(const AnimeLaneCandidate &candidate, std::int32_t section) {
    return contains(candidate.braid_sections, section);
}

std::vector<AnimeLaneCandidate> collect_anime_candidates(const CardV2Context &ctx) {
    std::vector<AnimeLaneCandidate> candidates;
    std::vector<std::int32_t> used_locks;
    const auto &braids = ctx.analysis.flow.braids;
    const auto add = [&](std::size_t lane) {
        if (lane >= ctx.locks.lanes.size() || lane >= ctx.locks.scalp_routes.size() ||
            lane >= ctx.locks.sections.size() || lane >= ctx.locks.plumes.size() ||
            lane >= ctx.locks.stem_lanes.size())
            return;
        const auto &structural_lane = ctx.locks.lanes[lane];
        if (structural_lane.structural_lock_id < 0 ||
            std::size_t(structural_lane.structural_lock_id) >= ctx.locks.representative.size() ||
            contains(used_locks, structural_lane.structural_lock_id))
            return;
        const auto guide = structural_guide(ctx.analysis, ctx.locks, lane);
        if (guide.points.size() < 2)
            return;
        AnimeLaneCandidate candidate;
        candidate.lane = lane;
        candidate.lock = guide.structural_lock_id;
        candidate.component = guide.component;
        candidate.attachment_component = guide.attachment_component;
        candidate.feature_id = guide.feature_id;
        candidate.feature = guide.feature;
        candidate.updo_region = guide.updo_region;
        candidate.representative = ctx.locks.representative[std::size_t(candidate.lock)] == lane;
        candidate.posterior = guide.posterior;
        candidate.stem_routed = guide.stem_routed;
        for (const auto &point : guide.points) {
            const auto face = point.support.face;
            if (braids.section_by_face.empty() || face < 0 || std::size_t(face) >= braids.section_by_face.size())
                continue;
            const auto section = braids.section_by_face[std::size_t(face)];
            if (section < 0 || std::size_t(section) >= braids.sections.size() || contains(candidate.braid_sections, section))
                continue;
            candidate.braid_sections.push_back(section);
        }
        for (const auto &link : braids.links)
            if (candidate_has_braid_section(candidate, std::int32_t(link.from)) ||
                candidate_has_braid_section(candidate, std::int32_t(link.to))) {
                candidate.braid_linked = true;
                break;
            }
        for (const auto &connection : ctx.locks.updo_connections)
            if (connection.feature_a == candidate.feature_id || connection.feature_b == candidate.feature_id) {
                candidate.updo_linked = true;
                break;
            }
        candidate.priority = candidate.representative ? 3.f : 1.f;
        if (candidate.feature != FeatureKind::sheet && candidate.feature != FeatureKind::posterior)
            candidate.priority += 4.f;
        if (candidate.feature == FeatureKind::bang || candidate.feature == FeatureKind::cheek_petal)
            candidate.priority += 2.f;
        if (candidate.braid_linked || !candidate.braid_sections.empty())
            candidate.priority += 4.f;
        if (candidate.updo_region >= 0)
            candidate.priority += 3.f;
        if (candidate.updo_linked)
            candidate.priority += 2.f;
        if (candidate.posterior)
            candidate.priority += 1.f;
        if (candidate.stem_routed)
            candidate.priority += 1.f;
        candidate.tie = hash32(U32(candidate.lock) ^ ctx.options.seed ^ U32(candidate.feature_id + 17));
        used_locks.push_back(candidate.lock);
        candidates.push_back(std::move(candidate));
    };
    for (const auto lane : ctx.locks.representative)
        if (lane < ctx.locks.lanes.size())
            add(lane);
    for (const auto lane : ctx.locks.eligible)
        add(lane);
    std::stable_sort(candidates.begin(), candidates.end(), [](const AnimeLaneCandidate &a,
                                                               const AnimeLaneCandidate &b) {
        if (a.priority != b.priority)
            return a.priority > b.priority;
        if (a.braid_sections.size() != b.braid_sections.size())
            return a.braid_sections.size() > b.braid_sections.size();
        return a.tie < b.tie;
    });
    return candidates;
}

struct AnimeRail {
    std::vector<CardV2Sample> samples;
    std::vector<float> arc;
    StructuralHem local_hem;
    U32 flags{};
    float width{};
    float turn{};
};

AnimeRail prepare_anime_rail(const CardV2Context &ctx, const StructuralGuideView &guide, float mm) {
    AnimeRail rail;
    if (guide.points.size() < 2 || !(mm > 0.f && std::isfinite(mm)))
        return rail;
    float guide_length = 0.f;
    float guide_turn = 0.f;
    Vec3f previous_direction{};
    for (std::size_t i = 1; i < guide.points.size(); ++i) {
        const auto delta = guide.points[i].position - guide.points[i - 1].position;
        const float distance = length(delta);
        if (!(distance > 0.f) || !std::isfinite(distance))
            continue;
        guide_length += distance;
        const auto direction = delta * (1.f / distance);
        if (length(previous_direction) > .5f)
            guide_turn += std::acos(std::clamp(dot(previous_direction, direction), -1.f, 1.f));
        previous_direction = direction;
    }
    if (!(guide_length > 3.f * mm))
        return rail;
    const auto desired_rows = std::size_t(std::clamp(
        std::lround(14.f + guide_length / (24.f * mm) + 1.4f * guide_turn), 14L, 22L));
    rail.samples = sample_card_v2_rail(ctx, guide, desired_rows, 8.f * mm, rail.flags);
    if (rail.samples.size() < 2)
        return rail;
    rail.arc.resize(rail.samples.size());
    std::vector<float> widths;
    widths.reserve(rail.samples.size());
    std::vector<LinearRgb> pigment;
    pigment.reserve(rail.samples.size());
    Vec3f previous{};
    Vec3f previous_sample_direction{};
    for (std::size_t i = 0; i < rail.samples.size(); ++i) {
        auto &sample = rail.samples[i];
        const auto source_index = i * (guide.points.size() - 1u) / (rail.samples.size() - 1u);
        const auto &source_point = guide.points[source_index];
        const SurfaceFilter filter{source_point.outward, .40f, guide.component};
        if (const auto hit = nearest_exterior_seeded(ctx.analysis.source, sample.section.pos, 2.f * mm,
                                                     filter, source_point.support.face))
            sample.color = sample_base_color(ctx.mesh, hit->ref, ctx.solve.fallback_color);
        else if (source_point.support.face < 0 ||
                 std::size_t(source_point.support.face) >= ctx.analysis.source.faces.size() ||
                 ctx.analysis.source.faces[std::size_t(source_point.support.face)].classification != FaceClass::exterior)
            sample.color = ctx.solve.fallback_color;
        pigment.push_back(sample.color);
        widths.push_back(std::max(0.f, sample.section.right - sample.section.left));
        if (i) {
            const auto delta = sample.section.pos - previous;
            const float distance = length(delta);
            if (distance > 0.f && std::isfinite(distance)) {
                rail.arc[i] = rail.arc[i - 1u] + distance;
                const auto direction = delta * (1.f / distance);
                if (length(previous_sample_direction) > .5f)
                    rail.turn += std::acos(std::clamp(dot(previous_sample_direction, direction), -1.f, 1.f));
                previous_sample_direction = direction;
            } else {
                rail.arc[i] = rail.arc[i - 1u];
            }
        }
        previous = sample.section.pos;
    }
    if (!(rail.arc.back() > 2.f * mm && std::isfinite(rail.arc.back())))
        return AnimeRail{};
    for (std::size_t channel = 0; channel < 3u; ++channel) {
        std::vector<float> values;
        values.reserve(pigment.size());
        for (const auto &color : pigment)
            values.push_back(color[channel]);
        std::sort(values.begin(), values.end());
        const float upper_quantile = values[(values.size() - 1u) * 3u / 4u];
        for (std::size_t i = 0; i < rail.samples.size(); ++i) {
            const float left = pigment[i ? i - 1u : i][channel];
            const float current = pigment[i][channel];
            const float right = pigment[std::min(i + 1u, pigment.size() - 1u)][channel];
            const float fair = std::clamp(current, std::min(left, right), std::max(left, right));
            rail.samples[i].color[channel] = std::clamp(std::max(fair, .55f * upper_quantile), 0.f, 1.f);
        }
    }
    std::sort(widths.begin(), widths.end());
    rail.width = widths[widths.size() / 2u];
    if (!(rail.width > .05f * mm && std::isfinite(rail.width)))
        return AnimeRail{};
    if (!guide.hem)
        rail.local_hem = probe_structural_hem(ctx.analysis, guide);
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
    if (solid_gap(source, center) < margin)
        return false;
    if (!source.explicit_head)
        return true;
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
    return length(normal) > 1e-12f && dot(normal, expected) > 1e-12f;
}

bool inspect_anime_rows(const CardV2Context &ctx, const std::vector<CardV2Row> &rows,
                        const std::vector<Vec3f> &normals, const std::vector<Vec3f> &tangents,
                        float margin, std::vector<bool> &blocked) {
    const auto &source = ctx.analysis.source;
    bool clear = true;
    for (std::size_t i = 0; i + 1u < rows.size(); ++i) {
        const auto expected = normals[i] + normals[i + 1u];
        if (!(length(expected) > 1e-8f))
            return false;
        for (U32 column = 0; column < 4u; ++column) {
            const U32 next = (column + 1u) % 4u;
            const auto a = rows[i].position[column];
            const auto b = rows[i].position[next];
            const auto c = rows[i + 1u].position[next];
            const auto d = rows[i + 1u].position[column];
            if (!front_face(a, b, c, expected) || !front_face(a, c, d, expected))
                return false;
            if (i == 0)
                continue;
            if (!clear_anime_face(source, a, b, c, margin, 6) ||
                !clear_anime_face(source, a, c, d, margin, 6)) {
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
    if (!clear_anime_face(source, tip[0], tip[1], tip[2], margin, 6) ||
        !clear_anime_face(source, tip[0], tip[2], tip[3], margin, 6)) {
        blocked.back() = true;
        clear = false;
    }
    return clear;
}

U32 anime_layer_role(FeatureKind feature, std::int32_t updo_region, bool posterior) {
    if (feature == FeatureKind::bang || feature == FeatureKind::cheek_petal ||
        feature == FeatureKind::thin_wisp || feature == FeatureKind::decorative_curl ||
        feature == FeatureKind::ahoge)
        return AH_CARD_LAYER_BREAKUP;
    if (posterior || updo_region >= 0)
        return AH_CARD_LAYER_BASE;
    return AH_CARD_LAYER_BODY;
}

bool emit_anime_lock(const CardV2Context &ctx, CardV2Geometry &out, const StructuralGuideView &guide,
                     const AnimeRail &rail, int bank, int banks, U32 key, float mm) {
    if (rail.samples.size() < 2 || !(rail.arc.back() > 2.f * mm) || bank < 0 || bank >= banks)
        return false;
    const auto &tip_hem = guide.hem ? *guide.hem : rail.local_hem;
    auto range = card_v2_range(ctx, guide, anime_layer_role(guide.feature, guide.updo_region, guide.posterior), true);
    range.flags |= rail.flags;
    const bool blunt = range.tip_archetype == AH_CARD_V2_TIP_BLUNT || range.tip_archetype == AH_CARD_V2_TIP_MULTI;
    const bool tapered = range.tip_archetype == AH_CARD_V2_TIP_TAPERED;
    const float minimum_dimension = .15f * mm;
    const float last_step = std::max(rail.arc.back() / float(rail.samples.size() - 1u), .25f * mm);
    std::vector<CardV2Row> rows(rail.samples.size());
    std::vector<Vec3f> normals(rail.samples.size());
    std::vector<Vec3f> tangents(rail.samples.size());
    for (std::size_t i = 0; i < rail.samples.size(); ++i) {
        const float v = float(i) / float(rail.samples.size() - 1u);
        const auto &sample = rail.samples[i];
        const auto &section = sample.section;
        const float span = section.right - section.left;
        if (!(span > minimum_dimension * 1.5f) || !std::isfinite(span))
            return false;
        const auto tangent = unit(cross(section.normal, section.lateral));
        auto lateral = unit(section.lateral);
        auto normal = unit(cross(lateral, tangent));
        if (!(length(tangent) > .5f && length(lateral) > .5f && length(normal) > .5f))
            return false;
        const float twist = .11f * (v - .5f) + .025f * std::sin(tau * (.65f * v) + noise(key) * tau);
        lateral = unit(rotate_about_axis(lateral, tangent, twist));
        normal = unit(cross(lateral, tangent));
        if (!(length(normal) > .5f))
            return false;
        const float bank_u = (float(bank) + .5f) / float(banks);
        const float bank_width = banks > 1 ? .82f / float(banks) : .76f;
        const float root_fair = std::lerp(.76f, 1.f, smooth_step(v / .16f));
        const float tip_fair = tapered ? std::lerp(1.f, .12f, smooth_step((v - .67f) / .33f))
                                       : blunt ? std::lerp(1.f, .58f, smooth_step((v - .74f) / .26f))
                                               : std::lerp(1.f, .20f, smooth_step((v - .70f) / .30f));
        float width = std::max(minimum_dimension, span * bank_width * root_fair * tip_fair);
        if (span > 2.f * minimum_dimension)
            width = std::min(width, .90f * span);
        const float center_lateral = std::clamp(std::lerp(section.left + .5f * width,
                                                           section.right - .5f * width, bank_u),
                                                section.left + .5f * width, section.right - .5f * width);
        const float measured_depth = section.depth ? std::max(0.f, section.depth->y - section.depth->x) : 0.f;
        float depth = .36f * width;
        if (measured_depth > 0.f)
            depth = std::min(depth, measured_depth);
        depth = std::max(minimum_dimension, std::min(.38f * width, depth));
        const float front = section.depth ? section.depth->y : 0.f;
        const float root_embed = v < .16f ? std::lerp(-.12f * mm, 0.f, smooth_step(v / .16f)) : 0.f;
        const float proud = root_embed + mm * (.035f + .035f * std::sin(tau * v));
        const float center_normal = front - .5f * depth + proud;
        const float axial = i + 1u == rail.samples.size()
                                ? anime_hem_offset(tip_hem, center_lateral, .32f * last_step)
                                : 0.f;
        const auto center = section.pos + lateral * center_lateral + normal * center_normal + tangent * axial;
        const float crest = depth * (.055f + .035f * std::sin(std::numbers::pi_v<float> * v));
        const float side = depth * (.045f + .025f * smooth_step(v));
        const float inner_scale = std::lerp(.80f, .68f, smooth_step((v - .55f) / .45f));
        auto &row = rows[i];
        row.color = sample.color;
        row.position = {center + normal * (.5f * depth + crest),
                        center + lateral * (.5f * width) + normal * side,
                        center - normal * (.5f * depth * inner_scale),
                        center - lateral * (.5f * width) + normal * side};
        normals[i] = normal;
        tangents[i] = tangent;
    }
    const std::size_t quad_count = (rows.size() - 1u) * 4u + 2u;
    const std::size_t triangles = 2u * quad_count;
    if (out.indices.size() / 3u + triangles > ctx.options.triangle_budget)
        return false;
    const float margin = mm * ctx.solve.head_clearance_mm;
    for (int attempt = 0; attempt < 5; ++attempt) {
        std::vector<bool> blocked(rows.size());
        if (inspect_anime_rows(ctx, rows, normals, tangents, margin, blocked))
            return append_card_v2_grid(ctx, rows, 4, range, out);
        bool moved = false;
        for (std::size_t i = 1; i < rows.size(); ++i) {
            if (!blocked[i])
                continue;
            const float offset = mm * float(attempt + 1);
            for (auto &position : rows[i].position)
                position = position + normals[i] * offset;
            moved = true;
        }
        if (!moved)
            break;
    }
    out.flags |= AH_CARD_V2_OUTPUT_REJECTED_RAILS;
    return false;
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
    storage.planes.clear();
    for (U32 plane = 0; plane < semantics.size(); ++plane) {
        storage.pixels[plane].clear();
        if (!(o.atlas_plane_mask & (1u << plane)))
            continue;
        auto &pixels = storage.pixels[plane];
        pixels.resize(bytes);
        for (std::size_t i = 0; i < bytes; i += 4u) {
            if (plane == 0)
                pixels[i] = pixels[i + 1u] = pixels[i + 2u] = 128, pixels[i + 3u] = 255;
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
    auto candidates = collect_anime_candidates(ctx);
    if (candidates.empty())
        return;

    std::vector<bool> selected(candidates.size());
    std::vector<std::size_t> ordered;
    const auto add_first = [&](auto predicate) {
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            if (!selected[i] && predicate(candidates[i])) {
                selected[i] = true;
                ordered.push_back(i);
                return;
            }
        }
    };
    std::vector<ComponentId> components;
    std::vector<ComponentId> attachments;
    std::vector<int> features;
    std::vector<std::int32_t> updo_regions;
    std::vector<std::int32_t> braid_sections;
    for (const auto &candidate : candidates) {
        if (!contains(components, candidate.component))
            components.push_back(candidate.component);
        if (candidate.attachment_component >= 0 && !contains(attachments, candidate.attachment_component))
            attachments.push_back(candidate.attachment_component);
        const int feature = int(candidate.feature);
        if (std::find(features.begin(), features.end(), feature) == features.end())
            features.push_back(feature);
        if (candidate.updo_region >= 0 && !contains(updo_regions, candidate.updo_region))
            updo_regions.push_back(candidate.updo_region);
        for (const auto section : candidate.braid_sections)
            if (!contains(braid_sections, section))
                braid_sections.push_back(section);
    }
    for (const auto component : components)
        add_first([&](const AnimeLaneCandidate &candidate) { return candidate.component == component; });
    for (const auto attachment : attachments)
        add_first([&](const AnimeLaneCandidate &candidate) { return candidate.attachment_component == attachment; });
    for (const int feature : features)
        add_first([&](const AnimeLaneCandidate &candidate) { return int(candidate.feature) == feature; });
    for (const auto updo : updo_regions)
        add_first([&](const AnimeLaneCandidate &candidate) { return candidate.updo_region == updo; });
    for (const auto section : braid_sections)
        add_first([&](const AnimeLaneCandidate &candidate) { return candidate_has_braid_section(candidate, section); });
    for (std::size_t i = 0; i < candidates.size(); ++i)
        if (!selected[i])
            ordered.push_back(i);

    struct Prepared {
        AnimeLaneCandidate candidate;
        AnimeRail rail;
        int banks{};
    };
    std::vector<Prepared> prepared;
    prepared.reserve(ordered.size());
    for (const auto index : ordered) {
        const auto &candidate = candidates[index];
        const auto guide = structural_guide(ctx.analysis, ctx.locks, candidate.lane);
        auto rail = prepare_anime_rail(ctx, guide, mm);
        if (rail.samples.size() < 2)
            continue;
        int banks = 1;
        if ((candidate.feature == FeatureKind::sheet || candidate.feature == FeatureKind::posterior) &&
            rail.width > 5.f * mm)
            banks = std::clamp(int(std::ceil(rail.width / (5.f * mm))), 1, 4);
        else if (candidate.feature == FeatureKind::braid_lobe && rail.width > 3.5f * mm)
            banks = 2;
        prepared.push_back({candidate, std::move(rail), banks});
    }
    if (prepared.empty())
        return;

    const std::size_t target_cards = std::max<std::size_t>(1u, ctx.options.triangle_budget / 165u);
    std::size_t emitted = 0;
    for (std::size_t pass = 0; pass < 4u && emitted < target_cards; ++pass) {
        for (auto &item : prepared) {
            if (emitted >= target_cards)
                break;
            if (pass >= std::size_t(item.banks))
                continue;
            auto guide = structural_guide(ctx.analysis, ctx.locks, item.candidate.lane);
            if (!guide.hem)
                guide.hem = &item.rail.local_hem;
            const auto before = out.cards.size();
            const U32 key = hash32(ctx.options.seed ^ item.candidate.tie ^ U32(pass * 0x9e3779b9u));
            if (emit_anime_lock(ctx, out, guide, item.rail, int(pass), item.banks, key, mm) &&
                out.cards.size() != before)
                ++emitted;
        }
    }
}

} // namespace mtg
#endif
