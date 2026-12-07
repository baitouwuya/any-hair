#ifndef __EMSCRIPTEN__
#include "card_v2_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <queue>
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

// Anime fits ordered scan sections. Each lock owns its surface and tip.
struct SculptSection {
    Vec3f center, across;
    float width{}, depth{};
    SurfaceRef support;
    std::vector<Vec3f> contour;
};
struct SculptLock {
    std::vector<SculptSection> sections;
    ComponentId component{invalid_id};
    FeatureKind feature{FeatureKind::sheet};
    U32 layer{AH_CARD_LAYER_BODY};
    U32 sides{8};
    float importance{};
    bool essential{};
};
struct Island {
    std::vector<FaceId> faces;
    Aabb bounds{{INFINITY, INFINITY, INFINITY}, {-INFINITY, -INFINITY, -INFINITY}};
};
U32 find_root(std::vector<U32> &parents, U32 vertex) {
    while (vertex != parents[vertex]) {
        parents[vertex] = parents[parents[vertex]];
        vertex = parents[vertex];
    }
    return vertex;
}
std::vector<Island> sculpt_islands(const SourceAnalysis &a, bool include_peeled = false) {
    const auto eligible = [include_peeled](FaceClass kind) {
        return kind == FaceClass::exterior || (include_peeled && kind == FaceClass::cavity);
    };
    std::vector<U32> parents(a.mesh.vertices.size());
    std::iota(parents.begin(), parents.end(), 0u);
    const auto &weld = a.topology.welded_vertex;
    for (FaceId face = 0; face < FaceId(a.faces.size()); ++face) {
        if (!eligible(a.faces[face].classification))
            continue;
        const auto &t = a.mesh.triangles[face];
        const U32 root = find_root(parents, weld[t[0]]);
        for (unsigned k = 1; k < 3; ++k)
            parents[find_root(parents, weld[t[k]])] = root;
    }
    std::vector<Island> islands;
    std::vector<std::int32_t> index(parents.size(), -1);
    for (FaceId face = 0; face < FaceId(a.faces.size()); ++face) {
        if (!eligible(a.faces[face].classification))
            continue;
        const auto &t = a.mesh.triangles[face];
        auto &i = index[find_root(parents, weld[t[0]])];
        if (i < 0) {
            i = std::int32_t(islands.size());
            islands.emplace_back();
        }
        islands[i].faces.push_back(face);
        for (const auto v : t) {
            const auto p = a.mesh.vertices[v];
            auto &[lo, hi] = islands[i].bounds;
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
        }
    }
    std::stable_sort(islands.begin(), islands.end(), [](const Island &l, const Island &r) {
        return l.faces.size() > r.faces.size();
    });
    return islands;
}
Vec3f spherical(float angle, float azimuth) {
    const float s = std::sin(angle);
    return {s * std::cos(azimuth), s * std::sin(azimuth), std::cos(angle)};
}
void fit_crown(const CardV2Context &ctx, const Island &island, std::vector<SculptLock> &locks) {
    const auto &a = ctx.analysis.source;
    const float r = a.cranial.skull_radius;
    const auto head_origin = a.cranial.head_center + Vec3f{0.f, 0.f, .07f * r};
    const auto bvh = build_sah_bvh(a.mesh, island.faces);
    const float reach = length(island.bounds.max - island.bounds.min) * 1.2f;
    const auto hit = [&](Vec3f origin, float angle, float azimuth) {
        const Vec3f d = spherical(angle, azimuth);
        return ray_cast(a.mesh, bvh, origin + d * reach, d * -1.f, reach - .24f * r);
    };
    const auto &flow = ctx.analysis.flow;
    constexpr unsigned sample_count = 50;
    constexpr float last_angle = 2.66f;
    for (const bool base : {false, true}) {
        const unsigned count = base ? 15u : 30u;
        const float spacing = tau / float(count);
        for (unsigned i = 0; i < count; ++i) {
            const U32 seed = hash32(i ^ 0x1d7a053bu);
            const float start = .014f + .012f * noise(seed);
            const float original_azimuth = spacing * (float(i) + (base ? .52f : .10f * noise(seed + 4)));
            auto origin = head_origin;
            if (!base && a.parting.split()) {
                const auto knot = a.parting.at(origin.x + .52f * r * std::cos(original_azimuth));
                origin.x = knot.x;
                origin.y = knot.y;
            } else if (!base) {
                origin.x = std::lerp(origin.x, a.parting.whorl_center.x, .65f);
                origin.y = std::lerp(origin.y, a.parting.whorl_center.y, .65f);
            }
            const float start_limit = std::cos(original_azimuth) > .30f ? 1.24f : 1.53f;
            float azimuth = original_azimuth;
            float previous_radius = 0.f;
            SculptLock lock;
            lock.sides = 6;
            lock.layer = base ? AH_CARD_LAYER_LINING : AH_CARD_LAYER_BODY;
            lock.importance = base ? 2.f : 4.f;
            lock.essential = true;
            for (unsigned j = 0; j < sample_count; ++j) {
                const float angle = std::lerp(start, last_angle, float(j) / float(sample_count - 1));
                if (base && angle > start_limit)
                    break;
                auto surface = hit(origin, angle, azimuth);
                if (!surface)
                    break;
                if (!base && j > 5) {
                    // Follow a nearby crest only when it is a clear radial
                    // maximum. The offset is smaller than half a lane.
                    float best_radius = length(surface->position - origin) + .013f * r;
                    float best_shift = 0.f;
                    for (const float side : {-1.f, 1.f}) {
                        const float shift = side * spacing * .20f;
                        const auto sample = hit(origin, angle, azimuth + shift);
                        if (!sample)
                            continue;
                        const float radius = length(sample->position - origin);
                        if (radius > best_radius && radius < best_radius + .10f * r) {
                            best_radius = radius;
                            surface = sample;
                            best_shift = shift;
                        }
                    }
                    azimuth += best_shift * .28f;
                }
                const float radius = length(surface->position - origin);
                if (j > 9 && (radius < previous_radius - .16f * r ||
                              length(surface->position - lock.sections.back().center) > .33f * r))
                    break;
                previous_radius = radius;
                const auto radial = unit(surface->position - origin);
                const Vec3f lateral{-std::sin(azimuth), std::cos(azimuth), 0.f};
                const float arc_width = spacing * std::max(.042f * r, std::sin(angle) * length(surface->position - origin));
                const float width = std::max(.010f * r, arc_width * (base ? .83f : .76f));
                const auto inner = ray_cast(a.mesh, bvh, surface->position - radial * (.005f * r),
                                            radial * -1.f, .18f * r, surface->ref.face);
                const float measured = inner && dot(inner->normal, radial) < -.18f ? inner->distance * .54f : width * .34f;
                const float depth = std::clamp(measured, std::min(width * .20f, .043f * r),
                                               std::min(width * .49f, .068f * r));
                const auto center = surface->position - radial * ((base ? 1.35f : .68f) * depth);
                lock.sections.push_back({center, lateral, width, depth, surface->ref, {}});
                if (j == 0) {
                    lock.component = a.faces[surface->ref.face].component;
                    const float direction = std::cos(original_azimuth);
                    lock.feature = direction > .37f ? FeatureKind::bang : direction < -.46f ? FeatureKind::posterior : FeatureKind::sheet;
                }
                // Bounded angular drift follows measured sweep while keeping
                // adjacent lanes in order as they descend from the crown.
                if (!base && j > 2 && angle < 1.95f) {
                    const auto &f = flow.flow[surface->ref.face];
                    const auto downhill = unit(spherical(angle + .01f, azimuth) - radial);
                    const float along = dot(f.tangent_axis, downhill);
                    const float across = dot(f.tangent_axis, lateral);
                    const float turn = std::clamp(across * along * f.coherence * .055f, -.021f, .021f);
                    azimuth += turn + .038f * (original_azimuth - azimuth);
                }
            }
            if (lock.sections.size() < 5)
                continue;
            const auto n = lock.sections.size();
            const auto taper = std::clamp(n / (base ? 9u : 5u), std::size_t(3), std::size_t(10));
            for (std::size_t j = 1; j <= taper; ++j) {
                const float scale = std::pow(float(j) / float(taper), .68f);
                lock.sections[n - j].width *= scale;
                lock.sections[n - j].depth *= std::sqrt(scale);
            }
            locks.push_back(std::move(lock));
        }
    }
}
using EdgeKey = std::uint64_t;
EdgeKey edge_key(U32 a, U32 b) { return (EdgeKey(std::min(a, b)) << 32) | std::max(a, b); }
struct CutSegment {
    std::array<EdgeKey, 2> keys;
    std::array<Vec3f, 2> positions;
    FaceId face;
    float length;
};
struct SectionCut {
    SculptSection section;
    float perimeter{};
};
std::vector<SectionCut> join_sections(std::span<const CutSegment> segments) {
    std::vector<U32> parents(segments.size());
    std::iota(parents.begin(), parents.end(), 0u);
    std::unordered_map<EdgeKey, U32> by_edge;
    for (U32 i = 0; i < segments.size(); ++i) {
        for (const auto key : segments[i].keys) {
            const auto [it, inserted] = by_edge.emplace(key, i);
            if (!inserted)
                parents[find_root(parents, i)] = find_root(parents, it->second);
        }
    }
    std::vector<std::int32_t> index(segments.size(), -1);
    std::vector<SectionCut> cuts;
    for (U32 i = 0; i < segments.size(); ++i) {
        auto &idx = index[find_root(parents, i)];
        if (idx < 0) {
            idx = std::int32_t(cuts.size());
            cuts.emplace_back();
        }
        auto &cut = cuts[idx];
        const auto &s = segments[i];
        cut.section.center = cut.section.center + (s.positions[0] + s.positions[1]) * (.5f * s.length);
        cut.perimeter += s.length;
        cut.section.contour.push_back(s.positions[0]);
        cut.section.contour.push_back(s.positions[1]);
        cut.section.support = {s.face, {1.f / 3.f, 1.f / 3.f, 1.f / 3.f}};
    }
    for (auto &cut : cuts)
        cut.section.center = cut.section.center * (1.f / std::max(cut.perimeter, 1e-12f));
    return cuts;
}
struct IslandField {
    std::vector<U32> vertices;
    std::vector<std::array<U32, 3>> triangles;
    std::vector<float> potential;
};
enum class ContourDomain { intrinsic, cheek, lateral_join };

IslandField appendage_field(const CardV2Context &ctx, const Island &island, bool hanging, ContourDomain domain) {
    const auto &a = ctx.analysis.source;
    const auto &g = ctx.analysis.field;
    IslandField field;
    std::unordered_map<U32, U32> local;
    std::vector<float> proximal, stage_one, weight;
    const float r = a.cranial.skull_radius;
    auto root = a.cranial.head_center;
    if (hanging) {
        root.y = std::clamp(root.y, island.bounds.min.y, island.bounds.max.y);
        root.z = island.bounds.max.z + .23f * r;
    }
    for (const auto face : island.faces) {
        std::array<U32, 3> corners{};
        for (unsigned k = 0; k < 3; ++k) {
            const auto v = U32(a.topology.welded_vertex[a.mesh.triangles[face][k]]);
            const auto [it, inserted] = local.emplace(v, U32(field.vertices.size()));
            const auto i = it->second;
            if (inserted) {
                field.vertices.push_back(v);
                const auto p = a.mesh.vertices[v];
                proximal.push_back(hanging ? island.bounds.max.z - p.z + .20f * length(p - root) :
                    length(p - root) - .57f * (p.z - root.z));
                stage_one.push_back(0.f);
                weight.push_back(0.f);
            }
            if (std::isfinite(g.distance[face])) {
                stage_one[i] += g.distance[face];
                weight[i] += 1.f;
            }
            corners[k] = i;
        }
        field.triangles.push_back(corners);
    }
    if (domain != ContourDomain::intrinsic) {
        // A branch fused into the cap can lose its geodesic
        // root when the interior is peeled. Transverse cuts follow the
        // full corkscrew as the centers move around the axis with height.
        const float offset = domain == ContourDomain::cheek ? -.25f : .25f;
        field.potential.reserve(field.vertices.size());
        for (const auto v : field.vertices)
            field.potential.push_back(std::max(0.f, a.cranial.head_center.z + offset * r - a.mesh.vertices[v].z));
        return field;
    }
    float min_stage = std::numeric_limits<float>::infinity();
    for (U32 i = 0; i < weight.size(); ++i) {
        if (weight[i] > 0.f) {
            stage_one[i] /= weight[i];
            min_stage = std::min(min_stage, stage_one[i]);
        }
    }
    std::vector<std::vector<U32>> neighbors(field.vertices.size());
    for (const auto &t : field.triangles) {
        for (unsigned k = 0; k < 3; ++k) {
            neighbors[t[k]].push_back(t[(k + 1) % 3]);
            neighbors[t[k]].push_back(t[(k + 2) % 3]);
        }
    }
    for (auto &adj : neighbors) {
        std::ranges::sort(adj);
        adj.erase(std::unique(adj.begin(), adj.end()), adj.end());
    }
    // Stage 1 supplies proximal evidence. Propagation from a root band
    // gives a contour coordinate that continues through a return tip.
    for (U32 i = 0; i < proximal.size(); ++i)
        if (weight[i] > 0.f)
            proximal[i] += (hanging ? .075f : .23f) * std::clamp(stage_one[i] - min_stage, 0.f, r);
    const float seed_limit = *std::ranges::min_element(proximal) + (hanging ? .09f : .055f) * r;
    using QueueEntry = std::pair<float, U32>;
    std::priority_queue<QueueEntry, std::vector<QueueEntry>, std::greater<>> queue;
    field.potential.assign(field.vertices.size(), std::numeric_limits<float>::infinity());
    for (U32 i = 0; i < field.vertices.size(); ++i) {
        if (proximal[i] <= seed_limit) {
            field.potential[i] = 0.f;
            queue.emplace(0.f, i);
        }
    }
    while (!queue.empty()) {
        const auto [distance, i] = queue.top();
        queue.pop();
        if (distance != field.potential[i])
            continue;
        for (const auto j : neighbors[i]) {
            const float candidate = distance + length(a.mesh.vertices[field.vertices[i]] - a.mesh.vertices[field.vertices[j]]);
            if (candidate < field.potential[j]) {
                field.potential[j] = candidate;
                queue.emplace(candidate, j);
            }
        }
    }
    auto smooth = field.potential;
    for (unsigned pass = 0; pass < 9; ++pass) {
        for (U32 i = 0; i < field.vertices.size(); ++i) {
            if (neighbors[i].empty() || proximal[i] <= seed_limit)
                continue;
            float sum = 0.f, total = 0.f;
            for (const auto j : neighbors[i]) {
                const float w = 1.f / std::max(.012f * r,
                    length(a.mesh.vertices[field.vertices[i]] - a.mesh.vertices[field.vertices[j]]));
                sum += w * field.potential[j];
                total += w;
            }
            smooth[i] = std::lerp(field.potential[i], sum / total, .61f);
        }
        smooth.swap(field.potential);
    }
    return field;
}
void fit_appendage(const CardV2Context &ctx, const Island &island, bool hanging,
                   std::vector<SculptLock> &locks, ContourDomain domain = ContourDomain::intrinsic) {
    const auto &a = ctx.analysis.source;
    const auto &flow = ctx.analysis.flow;
    const float r = a.cranial.skull_radius;
    const bool cheek = domain == ContourDomain::cheek;
    const bool lateral_join = domain == ContourDomain::lateral_join;
    const bool sliced = cheek || lateral_join;
    const auto field = appendage_field(ctx, island, hanging, domain);
    const auto maximum = std::ranges::max_element(field.potential);
    const float extent = *maximum;
    if (!(extent > .055f * r) || !std::isfinite(extent))
        return;
    const unsigned bins = std::clamp(unsigned(extent / ((sliced ? .024f : .041f) * r)) + 1, 7u, 125u);
    const float step = extent / float(bins);
    // Visit only scalar levels crossed by a face. Scan edges join segments
    // across the original UV seams through the topology's weld map.
    std::vector<std::vector<CutSegment>> levels(bins);
    for (U32 i = 0; i < field.triangles.size(); ++i) {
        const auto &t = field.triangles[i];
        const std::array<float, 3> f{field.potential[t[0]], field.potential[t[1]], field.potential[t[2]]};
        const auto [lo, hi] = std::minmax_element(f.begin(), f.end());
        if (*hi <= *lo)
            continue;
        const int start = std::max(0, int(std::ceil(*lo / step - .43f)));
        for (int j = start; j < int(bins); ++j) {
            const float cut = (float(j) + .43f) * step;
            if (cut >= *hi)
                break;
            CutSegment s{};
            unsigned crossings = 0;
            for (unsigned k = 0; k < 3; ++k) {
                const unsigned m = (k + 1) % 3;
                if ((f[k] <= cut) == (f[m] <= cut))
                    continue;
                s.keys[crossings] = edge_key(t[k], t[m]);
                const float w = (cut - f[k]) / (f[m] - f[k]);
                const auto p = a.mesh.vertices[field.vertices[t[k]]];
                const auto q = a.mesh.vertices[field.vertices[t[m]]];
                s.positions[crossings++] = p + (q - p) * w;
            }
            if (crossings == 2) {
                s.length = length(s.positions[0] - s.positions[1]);
                s.face = island.faces[i];
                if (s.length > 1e-7f * r)
                    levels[j].push_back(s);
            }
        }
    }
    struct Track {
        SculptLock lock;
        unsigned level;
        float perimeter;
    };
    std::vector<Track> tracks;
    for (unsigned j = 0; j < bins; ++j) {
        auto cuts = join_sections(levels[j]);
        std::stable_sort(cuts.begin(), cuts.end(), [](const SectionCut &a, const SectionCut &b) {
            return a.perimeter > b.perimeter;
        });
        const auto active_count = tracks.size();
        for (auto &cut : cuts) {
            if (cut.perimeter < .026f * r || cut.section.contour.size() < 6)
                continue;
            if (cheek) {
                const auto d = cut.section.center - a.cranial.head_center;
                if (d.x < .14f * r || d.x > 1.24f * r || std::abs(d.y) < .34f * r ||
                    std::abs(d.y) > 1.25f * r || cut.perimeter > 1.35f * r ||
                    std::ranges::any_of(cut.section.contour, [&](Vec3f v) {
                        return length(v - cut.section.center) > .27f * r;
                    }))
                    continue;
            }
            if (lateral_join) {
                const auto d = cut.section.center - a.cranial.head_center;
                if (d.x > -.13f * r || std::abs(d.y) < .79f * r || std::abs(d.y) > 1.57f * r ||
                    d.z < -1.30f * r || cut.perimeter < .45f * r || cut.perimeter > 2.65f * r ||
                    std::ranges::any_of(cut.section.contour, [&](Vec3f v) {
                        return length(v - cut.section.center) > .47f * r;
                    }))
                    continue;
            }
            std::size_t best = active_count, parent = active_count;
            float best_score = std::numeric_limits<float>::infinity(), parent_score = best_score;
            for (std::size_t k = 0; k < active_count; ++k) {
                auto &t = tracks[k];
                if (j - t.level > 2)
                    continue;
                const auto &sections = t.lock.sections;
                if (t.level == j && sections.size() < 2)
                    continue;
                const auto &previous = sections[sections.size() - 1 - (t.level == j)];
                const float distance = length(cut.section.center - previous.center);
                const float gate = std::min(.38f * r, 2.9f * step + .12f * (t.perimeter + cut.perimeter));
                if (distance > gate)
                    continue;
                const float score = distance + .07f * std::abs(t.perimeter - cut.perimeter);
                if (t.level != j && score < best_score) {
                    best = k;
                    best_score = score;
                }
                if (t.level == j && score < parent_score) {
                    parent = k;
                    parent_score = score;
                }
            }
            if (best != active_count) {
                auto &t = tracks[best];
                t.level = j;
                t.perimeter = cut.perimeter;
                t.lock.sections.push_back(std::move(cut.section));
                continue;
            }
            const auto face = cut.section.support.face;
            SculptLock lock;
            lock.component = a.faces[face].component;
            const auto f = flow.feature_by_face[face];
            if (f >= 0)
                lock.feature = flow.features[f].kind;
            lock.layer = island.faces.size() < 140 ? AH_CARD_LAYER_BREAKUP : AH_CARD_LAYER_BODY;
            if (parent != active_count) {
                auto seed = tracks[parent].lock.sections[tracks[parent].lock.sections.size() - 2];
                seed.center = seed.center * .36f + cut.section.center * .64f;
                seed.contour = cut.section.contour;
                lock.sections.push_back(std::move(seed));
            }
            lock.sections.push_back(std::move(cut.section));
            tracks.push_back({std::move(lock), j, cut.perimeter});
        }
    }
    for (auto &track : tracks) {
        auto &l = track.lock;
        if (l.sections.size() < 3)
            continue;
        float arc = 0.f, radius = 0.f;
        for (std::size_t i = 0; i < l.sections.size(); ++i) {
            auto &s = l.sections[i];
            if (i)
                arc += length(s.center - l.sections[i - 1].center);
            for (auto v : s.contour)
                radius = std::max(radius, length(v - s.center));
        }
        if (arc < .055f * r || radius < .008f * r)
            continue;
        if (sliced) {
            const auto first = l.sections.front().center;
            const auto last = l.sections.back().center;
            if (first.z - last.z < (cheek ? .40f : .33f) * r ||
                last.z > a.cranial.head_center.z - (cheek ? .88f : .86f) * r)
                continue;
            if (lateral_join && !std::ranges::any_of(locks, [&](const SculptLock &other) {
                return other.sections.front().center.z > last.z - .33f * r &&
                    other.sections.back().center.z < last.z - .13f * r &&
                    std::ranges::any_of(other.sections, [&](const SculptSection &s) {
                        return length(s.center - last) < .46f * r;
                    });
            }))
                continue;
            // Reject a second fit where the intrinsic contours already
            // recovered most of the lock.
            unsigned covered = 0;
            for (const auto &section : l.sections) {
                if (std::ranges::any_of(locks, [&](const SculptLock &other) {
                    return std::ranges::any_of(other.sections, [&](const SculptSection &sample) {
                        return length(sample.center - section.center) < .085f * r;
                    });
                }))
                    ++covered;
            }
            if (covered * 2 > l.sections.size())
                continue;
            if (cheek)
                l.feature = FeatureKind::decorative_curl;
            else if (l.feature != FeatureKind::braid_lobe)
                l.feature = FeatureKind::posterior;
        }
        l.essential = sliced || (island.faces.size() > 850 && arc > .25f * r) || arc > .65f * r;
        l.importance = (arc / r) * (1.f + 8.f * std::min(radius / r, .60f));
        l.sides = radius > .046f * r ? 8u : 6u;
        if (hanging && l.feature == FeatureKind::sheet && arc > 1.3f * r)
            l.feature = FeatureKind::posterior;
        if (track.level + 1 == bins) {
            auto &last = l.sections.back();
            const auto tip = a.mesh.vertices[field.vertices[std::size_t(maximum - field.potential.begin())]];
            if (length(tip - last.center) < std::max(.11f * r, 1.8f * step))
                l.sections.push_back({tip, {}, 0.f, 0.f, last.support, {}});
        }
        locks.push_back(std::move(l));
    }
}
Vec3f least_axis(Vec3f t) {
    return std::abs(t.z) < .82f ? Vec3f{0.f, 0.f, 1.f} : Vec3f{0.f, 1.f, 0.f};
}
struct LoftStation {
    Vec3f center, t, u, v;
    std::array<Vec3f, 8> points;
    SurfaceRef support;
    float width{}, thickness{};
};
std::vector<LoftStation> fit_loft(const SculptLock &lock, unsigned rings, float r) {
    const auto &src = lock.sections;
    std::vector<float> arc(src.size());
    for (std::size_t i = 1; i < src.size(); ++i)
        arc[i] = arc[i - 1] + length(src[i].center - src[i - 1].center);
    if (arc.back() <= .025f * r)
        return {};
    std::vector<LoftStation> stations(rings + 1);
    std::vector<std::size_t> lower(rings + 1);
    std::vector<float> weights(rings + 1);
    std::size_t a = 0;
    for (unsigned i = 0; i <= rings; ++i) {
        const float target = arc.back() * float(i) / float(rings);
        while (a + 2 < src.size() && arc[a + 1] <= target)
            ++a;
        const auto &p = src[a];
        const auto &q = src[a + 1];
        const float w = std::clamp((target - arc[a]) / std::max(arc[a + 1] - arc[a], 1e-9f * r), 0.f, 1.f);
        auto &s = stations[i];
        s.center = p.center * (1.f - w) + q.center * w;
        s.support = w < .5f ? p.support : q.support;
        lower[i] = a;
        weights[i] = w;
    }
    auto smoothed = stations;
    for (unsigned i = 1; i < rings; ++i)
        smoothed[i].center = stations[i].center * .64f + (stations[i - 1].center + stations[i + 1].center) * .18f;
    stations.swap(smoothed);
    Vec3f previous_u{};
    for (unsigned i = 0; i <= rings; ++i) {
        auto &s = stations[i];
        const Vec3f before = i ? unit(s.center - stations[i - 1].center) : Vec3f{};
        const Vec3f after = i < rings ? unit(stations[i + 1].center - s.center) : Vec3f{};
        s.t = unit(before + after);
        if (length(s.t) < .5f)
            return {};
        const auto &p = src[lower[i]];
        const auto &q = src[lower[i] + 1];
        const float w = weights[i];
        const bool blade = length(p.across) > .5f;
        const Vec3f axis = blade ? unit(p.across * (1.f - w) + q.across * w) :
            i ? transport_section(previous_u, stations[i - 1].t, s.t) : least_axis(s.t);
        s.u = unit(axis - s.t * dot(axis, s.t));
        if (length(s.u) < .5f)
            s.u = unit(cross(least_axis(s.t), s.t));
        s.v = unit(cross(s.t, s.u));
        previous_u = s.u;
        if (i == rings)
            break;
        if (blade) {
            const float width = std::lerp(p.width, q.width, w);
            const float depth = std::lerp(p.depth, q.depth, w);
            constexpr std::array<Vec2f, 6> section{{{1.f, 0.f}, {.48f, .94f}, {-.48f, .94f},
                {-1.f, 0.f}, {-.48f, -.71f}, {.48f, -.71f}}};
            for (unsigned k = 0; k < lock.sides; ++k)
                s.points[k] = s.center + s.u * (section[k].x * width) + s.v * (section[k].y * depth);
            s.width = 2.f * width;
            s.thickness = 1.65f * depth;
        } else {
            // Interpolate supporting half-planes, then sample the radial
            // section in a parallel-transported frame, preserving loop order.
            const auto measure = [](const SculptSection &cut, Vec3f d) {
                float support = 0.f;
                for (const auto v : cut.contour)
                    support = std::max(support, dot(v - cut.center, d));
                return support;
            };
            const float angle = tau / float(lock.sides);
            std::array<float, 8> support{};
            for (unsigned k = 0; k < lock.sides; ++k) {
                const float phi = (float(k) - .5f) * angle;
                const auto d = s.u * std::cos(phi) + s.v * std::sin(phi);
                support[k] = std::max(.0028f * r, std::lerp(measure(p, d), measure(q, d), w));
            }
            for (unsigned k = 0; k < lock.sides; ++k) {
                const auto d = s.u * std::cos(float(k) * angle) + s.v * std::sin(float(k) * angle);
                float radius = std::numeric_limits<float>::infinity();
                for (unsigned m = 0; m < lock.sides; ++m) {
                    const float d_dot = std::cos((float(m) - .5f - float(k)) * angle);
                    if (d_dot > .01f)
                        radius = std::min(radius, support[m] / d_dot);
                }
                s.points[k] = s.center + d * radius * 1.015f;
            }
            s.width = length(s.points[0] - s.points[lock.sides / 2]);
            s.thickness = support[lock.sides / 4] + support[3 * lock.sides / 4];
        }
    }
    return stations;
}
void write_vec(float (&out)[3], Vec3f v) { out[0] = v.x; out[1] = v.y; out[2] = v.z; }
U32 sculpt_feature(FeatureKind f) {
    switch (f) {
    case FeatureKind::sheet: return AH_CARD_V2_FEATURE_SHEET;
    case FeatureKind::bang: return AH_CARD_V2_FEATURE_BANG;
    case FeatureKind::cheek_petal: return AH_CARD_V2_FEATURE_CHEEK;
    case FeatureKind::decorative_curl: return AH_CARD_V2_FEATURE_CURL;
    case FeatureKind::drill: return AH_CARD_V2_FEATURE_DRILL;
    case FeatureKind::braid_lobe: return AH_CARD_V2_FEATURE_BRAID;
    case FeatureKind::thin_wisp: return AH_CARD_V2_FEATURE_WISP;
    case FeatureKind::ahoge: return AH_CARD_V2_FEATURE_RAISED;
    case FeatureKind::posterior: return AH_CARD_V2_FEATURE_POSTERIOR;
    case FeatureKind::updo_coil: return AH_CARD_V2_FEATURE_UPDO;
    }
    return AH_CARD_V2_FEATURE_SHEET;
}
U32 loft_cost(U32 sides, U32 rings) { return 2u * sides * rings - 2u; }
void bind_loft(const CardV2Context &ctx, const AhCardsV2CardRange &range, std::span<const LoftStation> stations,
               U32 sides, std::span<const float> arc, CardV2Geometry &out) {
    const auto &a = ctx.analysis.source;
    const auto &frame = a.frame;
    const U32 id = range.structural_lock_id;
    AhCardsMotionGuide guide{};
    guide.first_point = U32(out.motion_points.size());
    guide.structural_lock_id = guide.motion_group_id = id;
    guide.component_id = guide.attachment_component_id = range.component_id;
    guide.throat_index = guide.scalp_triangle = invalid_id;
    guide.feature_role = range.feature_role;
    guide.group_kind = AH_CARD_MOTION_LOOSE;
    const auto away = unit(stations.front().center - a.cranial.head_center);
    const auto add_point = [&](Vec3f center, const LoftStation &station, float distance) {
        AhCardsMotionPoint p{};
        write_vec(p.position, frame.world_position(center));
        write_vec(p.tangent, frame.world_direction(station.t));
        write_vec(p.normal, frame.world_direction(station.u));
        write_vec(p.binormal, frame.world_direction(station.v));
        p.scalp_arc_u = distance;
        p.braid_section = invalid_id;
        out.motion_points.push_back(p);
    };
    float prefix = 0.f;
    const float reach = .69f * a.cranial.skull_radius;
    if (const auto pin = ray_cast(a.scalp.mesh, a.scalp.bvh, stations.front().center, away * -1.f, reach)) {
        if (pin->distance > .005f * a.cranial.skull_radius) {
            prefix = pin->distance;
            guide.emergence_index = 1;
            guide.scalp_triangle = pin->ref.face;
            write_vec(guide.scalp_barycentric, pin->ref.barycentric);
            add_point(pin->position, stations.front(), 0.f);
        }
    }
    const U32 rings = U32(stations.size() - 1);
    const float full = prefix + arc.back();
    for (U32 j = 0; j <= rings; ++j) {
        const auto &s = stations[j];
        const float u = (prefix + arc[j]) / full;
        add_point(s.center, s, u);
        out.motion_rows.push_back({range.first_vertex + j * sides, j < rings ? sides : 1u, id, id, id,
            range.layer_role, guide.emergence_index + std::min(j, rings - 1), j == rings ? 1.f : 0.f, u,
            frame.world_length(s.width), frame.world_length(s.thickness)});
    }
    guide.point_count = U32(out.motion_points.size()) - guide.first_point;
    out.motion_guides.push_back(guide);
}
void emit_loft(const CardV2Context &ctx, const SculptLock &lock, std::span<const LoftStation> stations,
               CardV2Geometry &out) {
    const auto &frame = ctx.analysis.source.frame;
    const U32 sides = lock.sides, rings = U32(stations.size() - 1);
    AhCardsV2CardRange range{};
    range.first_vertex = U32(out.vertices.size());
    range.first_index = U32(out.indices.size());
    range.first_quad_index = U32(out.quad_indices.size());
    range.structural_lock_id = U32(out.cards.size());
    range.component_id = lock.component;
    range.feature_role = sculpt_feature(lock.feature);
    range.layer_role = lock.layer;
    range.tip_archetype = AH_CARD_V2_TIP_TAPERED;
    range.is_closed_tube = 1;
    range.flags = AH_CARD_V2_RANGE_LOFT_CAPS;
    std::array<U32, AH_CARDS_V2_MAX_TILES> tile_ids{};
    U32 n = 0;
    for (U32 i = 0; i < ctx.tiles.size(); ++i)
        if ((ctx.tiles[i].role_flags & (1u << range.layer_role)) != 0)
            tile_ids[n++] = i;
    range.tile_index = n ? tile_ids[hash32(range.structural_lock_id ^ ctx.options.seed) % n] : 0;
    const auto &tile = ctx.tiles[range.tile_index];
    const auto root = range.first_vertex;
    const U32 apex = root + rings * sides;
    std::vector<float> arc(stations.size());
    for (U32 i = 1; i <= rings; ++i)
        arc[i] = arc[i - 1] + length(stations[i].center - stations[i - 1].center);
    const auto push = [&](U32 vertex, float u, float v, auto &indices, auto &uv) {
        indices.push_back(vertex);
        uv.push_back(std::lerp(tile.u0, tile.u1, u));
        uv.push_back(std::lerp(tile.v0, tile.v1, v));
    };
    const auto tri = [&](std::array<U32, 3> ids, std::array<Vec2f, 3> uv) {
        for (unsigned k = 0; k < 3; ++k)
            push(ids[k], uv[k].x, uv[k].y, out.indices, out.index_uv);
    };
    for (U32 i = 0; i + 1 < rings; ++i) {
        const U32 row = root + i * sides;
        const float v0 = arc[i] / arc.back(), v1 = arc[i + 1] / arc.back();
        for (U32 k = 0; k < sides; ++k) {
            const U32 next = (k + 1) % sides;
            const float u0 = float(k) / float(sides), u1 = float(k + 1) / float(sides);
            const std::array<U32, 4> ids{row + k, row + next, row + sides + next, row + sides + k};
            const std::array<Vec2f, 4> uv{{{u0, v0}, {u1, v0}, {u1, v1}, {u0, v1}}};
            for (unsigned c = 0; c < 4; ++c)
                push(ids[c], uv[c].x, uv[c].y, out.quad_indices, out.quad_index_uv);
            tri({ids[0], ids[1], ids[2]}, {uv[0], uv[1], uv[2]});
            tri({ids[0], ids[2], ids[3]}, {uv[0], uv[2], uv[3]});
        }
    }
    for (U32 k = 1; k + 1 < sides; ++k) {
        // Root cap uses a separate nondegenerate planar UV island within the tile.
        const auto cap_uv = [sides](U32 side) {
            const float angle = float(side) * tau / float(sides);
            return Vec2f{.50f + .44f * std::cos(angle), .08f + .056f * std::sin(angle)};
        };
        tri({root, root + k + 1, root + k}, {cap_uv(0), cap_uv(k + 1), cap_uv(k)});
    }
    for (U32 k = 0; k < sides; ++k) {
        const U32 row = apex - sides;
        const float u0 = float(k) / float(sides), u1 = float(k + 1) / float(sides);
        const float v = arc[rings - 1] / arc.back();
        tri({row + k, row + (k + 1) % sides, apex}, {{{u0, v}, {u1, v}, {.5f * (u0 + u1), 1.f}}});
    }
    std::vector<Vec3f> normals(apex + 1u - root);
    const auto pos = [&](U32 i) { return i == apex ? stations.back().center : stations[(i - root) / sides].points[(i - root) % sides]; };
    for (std::size_t i = range.first_index; i < out.indices.size(); i += 3) {
        const U32 a = out.indices[i], b = out.indices[i + 1], c = out.indices[i + 2];
        const auto normal = cross(pos(b) - pos(a), pos(c) - pos(a));
        for (const U32 j : {a, b, c})
            normals[j - root] = normals[j - root] + normal;
    }
    for (U32 i = root; i <= apex; ++i) {
        const auto &s = stations[(i - root) / sides];
        auto normal = unit(normals[i - root]);
        if (length(normal) < .5f)
            normal = i == apex ? s.t : unit(pos(i) - s.center);
        AhCardsV2Vertex v{};
        write_vec(v.position, frame.world_position(pos(i)));
        write_vec(v.normal, frame.world_direction(normal));
        const auto color = sample_base_color(ctx.mesh, s.support, ctx.solve.fallback_color);
        std::copy(color.begin(), color.end(), v.linear_rgba);
        v.linear_rgba[3] = 1.f;
        out.vertices.push_back(v);
    }
    range.vertex_count = U32(out.vertices.size()) - range.first_vertex;
    range.index_count = U32(out.indices.size()) - range.first_index;
    range.quad_index_count = U32(out.quad_indices.size()) - range.first_quad_index;
    out.cards.push_back(range);
    bind_loft(ctx, range, stations, sides, arc, out);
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
    const auto &a = ctx.analysis.source;
    const float r = a.cranial.skull_radius;
    const auto islands = sculpt_islands(a);
    if (islands.empty() || !(r > 0.f))
        return;
    std::vector<SculptLock> locks;
    const auto &largest = islands.front();
    const auto span = largest.bounds.max - largest.bounds.min;
    const bool cranial = span.x > 1.24f * r && span.y > 1.24f * r &&
        largest.bounds.max.z > a.cranial.head_center.z + .54f * r;
    if (cranial)
        fit_crown(ctx, largest, locks);
    for (const auto &island : islands) {
        if (cranial && &island == &largest)
            continue;
        const auto size = island.bounds.max - island.bounds.min;
        if (island.faces.size() < 10 || length(size) < .068f * r)
            continue;
        const bool hanging = size.z > .78f * r && island.bounds.min.z < a.cranial.head_center.z - .72f * r;
        fit_appendage(ctx, island, hanging, locks);
    }
    if (cranial) {
        const auto with_peeled = sculpt_islands(a, true);
        if (!with_peeled.empty()) {
            const auto &raw_crown = with_peeled.front();
            fit_appendage(ctx, raw_crown, true, locks, ContourDomain::cheek);
            // Lower lateral sections can be obscured by the cranial fit.
            // Retain them only if there is a downstream measured lock.
            fit_appendage(ctx, raw_crown, true, locks, ContourDomain::lateral_join);
        }
    }
    std::stable_sort(locks.begin(), locks.end(), [](const SculptLock &l, const SculptLock &r) {
        return std::pair{l.essential, l.importance} > std::pair{r.essential, r.importance};
    });
    std::vector<U32> ring_counts;
    U32 reserved = 0;
    for (const auto &lock : locks) {
        constexpr U32 minimum = 4;
        const U32 cost = loft_cost(lock.sides, minimum);
        if (cost + reserved > ctx.options.triangle_budget)
            break;
        ring_counts.push_back(minimum);
        reserved += cost;
    }
    // Allocate the remaining rings by the largest current station spacing.
    std::vector<float> lengths(ring_counts.size());
    for (std::size_t i = 0; i < lengths.size(); ++i) {
        const auto &sections = locks[i].sections;
        for (std::size_t j = 1; j < sections.size(); ++j)
            lengths[i] += length(sections[j].center - sections[j - 1].center);
    }
    while (reserved + 12u <= ctx.options.triangle_budget) {
        std::size_t best = lengths.size();
        float score = .031f * r;
        for (std::size_t i = 0; i < lengths.size(); ++i) {
            const float spacing = lengths[i] / float(ring_counts[i]);
            if (spacing > score && reserved + 2u * locks[i].sides <= ctx.options.triangle_budget && ring_counts[i] < 96u) {
                best = i;
                score = spacing;
            }
        }
        if (best == lengths.size())
            break;
        reserved += 2u * locks[best].sides;
        ++ring_counts[best];
    }
    for (std::size_t i = 0; i < ring_counts.size(); ++i) {
        const auto stations = fit_loft(locks[i], ring_counts[i], r);
        if (!stations.empty())
            emit_loft(ctx, locks[i], stations, out);
    }
    auto &motion = out.motion;
    motion.group_count = U32(out.motion_guides.size());
    write_vec(motion.head_center, a.frame.world_position(a.cranial.head_center));
    const auto radii = a.frame.world_direction(a.cranial.head_radii);
    write_vec(motion.head_radii, {a.frame.world_length(std::abs(radii.x)), a.frame.world_length(std::abs(radii.y)),
                                  a.frame.world_length(radii.z)});
    motion.skull_radius = a.frame.world_length(r);
}

} // namespace mtg
#endif
