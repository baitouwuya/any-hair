#ifndef __EMSCRIPTEN__
#include "card_v2_internal.hpp"

#include <algorithm>
#include <numbers>

namespace mtg {
using namespace structural_math;
namespace {

constexpr auto all_tile_roles = AH_CARD_V2_TILE_BASE | AH_CARD_V2_TILE_BODY |
                                AH_CARD_V2_TILE_BREAKUP | AH_CARD_V2_TILE_LINING;

struct TilePixels {
    std::uint32_t x0, y0, x1, y1;
    std::uint32_t gutter_x, gutter_y;
};

TilePixels tile_pixels(const CardV2Options &o, std::uint32_t tile) {
    const auto aspect = double(o.atlas_width) / o.atlas_height;
    const auto columns = std::clamp(std::uint32_t(std::ceil(std::sqrt(o.tile_count * aspect))), 1u, o.tile_count);
    const auto rows = (o.tile_count + columns - 1) / columns;
    const auto x = tile % columns, y = tile / columns;
    return {x * o.atlas_width / columns, y * o.atlas_height / rows,
            (x + 1) * o.atlas_width / columns, (y + 1) * o.atlas_height / rows,
            std::clamp(o.atlas_width / 256, 2u, 8u), std::clamp(o.atlas_height / 256, 2u, 8u)};
}

std::uint32_t mix_seed(std::uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

float random_unit(std::uint32_t x) {
    return float(mix_seed(x) >> 8) * 0x1p-24f;
}

std::uint8_t byte(float x) {
    return std::uint8_t(std::clamp(x, 0.f, 1.f) * 255.f + .5f);
}

std::uint8_t byte_srgb(float x) {
    return byte(x < .0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.f / 2.4f) - .055f);
}

std::uint32_t feature_role(FeatureKind kind) {
    switch (kind) {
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
    throw SolveError(MTG_INTERNAL_ERROR, "Unknown structural feature role");
}

std::uint32_t tip_role(const StructuralHem *hem) {
    if (!hem)
        return AH_CARD_V2_TIP_UNOBSERVED;
    switch (hem->tip) {
    case StructuralTip::unobserved: return AH_CARD_V2_TIP_UNOBSERVED;
    case StructuralTip::tapered: return AH_CARD_V2_TIP_TAPERED;
    case StructuralTip::blunt: return AH_CARD_V2_TIP_BLUNT;
    case StructuralTip::multi_tip: return AH_CARD_V2_TIP_MULTI;
    }
    throw SolveError(MTG_INTERNAL_ERROR, "Unknown structural tip role");
}

struct GridQuad {
    std::array<std::uint32_t, 4> vertices;
    std::array<Vec2f, 4> uv; // Tile-local. The two emitted triangles share this diagonal.
};
constexpr std::array<unsigned, 6> quad_triangles{0, 1, 2, 0, 2, 3};

} // namespace

[[nodiscard]] std::vector<AhCardsV2TileRect> make_default_card_v2_tiles(const CardV2Options &o) {
    std::vector<AhCardsV2TileRect> tiles;
    tiles.reserve(o.tile_count);
    for (std::uint32_t i = 0; i < o.tile_count; ++i) {
        const auto p = tile_pixels(o, i);
        const auto named_role = 1u << (i % 4);
        const auto roles = i == 0 && o.tile_count < 4 ? all_tile_roles : named_role;
        const std::uint32_t density = named_role == AH_CARD_V2_TILE_BASE || named_role == AH_CARD_V2_TILE_LINING ?
                             AH_CARD_V2_DENSITY_DENSE : named_role == AH_CARD_V2_TILE_BODY ?
                             AH_CARD_V2_DENSITY_MEDIUM : AH_CARD_V2_DENSITY_LIGHT;
        tiles.push_back({(float(p.x0 + p.gutter_x) + .5f) / float(o.atlas_width),
                         (float(p.y0 + p.gutter_y) + .5f) / float(o.atlas_height),
                         (float(p.x1 - p.gutter_x) - .5f) / float(o.atlas_width),
                         (float(p.y1 - p.gutter_y) - .5f) / float(o.atlas_height), density, roles});
    }
    return tiles;
}

std::vector<AhCardsV2TileRect> make_card_v2_tiles(const CardV2Options &o) {
    if (o.style == AH_CARD_STYLE_ANIME_VROID_TUBE)
        return make_anime_tiles_v2(o);
    return make_realistic_tiles_v2(o);
}

AhCardsV2CardRange card_v2_range(const CardV2Context &ctx, const StructuralGuideView &guide,
                               std::uint32_t layer_role, bool closed) {
    if (layer_role > AH_CARD_LAYER_LINING)
        throw SolveError(MTG_INTERNAL_ERROR, "Unknown Cards v2 layer role");
    AhCardsV2CardRange range{};
    range.structural_lock_id = std::uint32_t(guide.structural_lock_id);
    range.component_id = guide.component;
    range.feature_role = feature_role(guide.feature);
    range.tip_archetype = tip_role(guide.hem);
    range.layer_role = layer_role;
    range.is_closed_tube = closed ? 1u : 0u;
    std::array<std::uint32_t, AH_CARDS_V2_MAX_TILES> choices{};
    std::size_t count = 0;
    for (std::uint32_t i = 0; i < ctx.tiles.size(); ++i)
        if (ctx.tiles[i].role_flags & (1u << layer_role))
            choices[count++] = i;
    if (!count)
        throw SolveError(MTG_INTERNAL_ERROR, "No atlas tile for Cards v2 layer");
    range.tile_index = choices[mix_seed(range.structural_lock_id ^ ctx.options.seed) % count];
    return range;
}

std::vector<CardV2Sample> sample_card_v2_rail(const CardV2Context &ctx, const StructuralGuideView &guide,
                                             std::size_t row_count, float lateral_limit, std::uint32_t &range_flags) {
    row_count = std::min(row_count, guide.points.size());
    if (row_count < 2)
        throw SolveError(MTG_INTERNAL_ERROR, "Cards v2 rail needs two or more rows");
    const auto &a = ctx.analysis.source;
    const float mm = a.frame.canonical_mm(1);
    std::vector<CardV2Sample> samples;
    samples.reserve(row_count);
    for (std::size_t i = 0; i < row_count; ++i) {
        const auto index = i * (guide.points.size() - 1) / (row_count - 1);
        const auto st = structural_station(ctx.analysis, guide, index);
        CardV2Section section{st.pos, st.outward_normal, st.lateral_axis, 0, 0, {}};
        if (st.raised_cut && st.raised_cut->lateral_observed) {
            const auto &measured = *st.raised_cut;
            const auto &cut = measured.cut;
            const float sign = dot(cut.axis, st.lateral_axis) < 0.f ? -1.f : 1.f;
            section.lateral = cut.axis * sign;
            section.normal = cross(section.lateral, cut.tangent);
            const float center = (cut.left + cut.right) * .5f * sign;
            const float half = std::min((cut.right - cut.left) * .5f, 2.f * lateral_limit);
            section.left = center - half;
            section.right = center + half;
            const auto middle = PlumeSection::slices / 2;
            if (measured.paired_depth_mask & (1u << middle)) {
                const auto depth = cut.depth[middle];
                section.depth = sign > 0.f ? Vec2f{-depth.y, -depth.x} : depth;
            }
            range_flags |= AH_CARD_V2_RANGE_RAISED_SECTION;
        } else {
            const auto proof = probe_structural_section(ctx.analysis, guide, st, lateral_limit, 12.f * mm);
            if (proof.lateral) {
                section.left = proof.lateral->x;
                section.right = proof.lateral->y;
            } else {
                // Milestone 1 uses a deliberately narrow design width when
                // the scan supplies no transverse witness.
                section.left = -.24f * lateral_limit;
                section.right = .24f * lateral_limit;
                range_flags |= AH_CARD_V2_RANGE_WIDTH_UNOBSERVED;
            }
            section.depth = proof.depth;
        }
        if (!section.depth)
            range_flags |= AH_CARD_V2_RANGE_DEPTH_UNOBSERVED;
        samples.push_back({section, sample_base_color(ctx.mesh, st.support, ctx.solve.fallback_color)});
    }
    return samples;
}

bool append_card_v2_grid(const CardV2Context &ctx, std::span<const CardV2Row> rows, std::uint32_t columns,
                         AhCardsV2CardRange range, CardV2Geometry &out) {
    const bool closed = range.is_closed_tube != 0;
    if (rows.size() < 2 || (closed ? columns != 4 : columns < 2 || columns > 3) || range.tile_index >= ctx.tiles.size())
        throw SolveError(MTG_INTERNAL_ERROR, "Invalid Cards v2 grid dimensions or tile");
    const auto face_columns = closed ? columns : columns - 1;
    const auto quad_count = (rows.size() - 1) * face_columns + (closed ? 2 : 0);
    if (out.indices.size() / 3 + 2 * quad_count > ctx.options.triangle_budget)
        throw SolveError(MTG_INTERNAL_ERROR, "Cards v2 backend exceeded its triangle budget");

    const auto reject = [&] {
        out.flags |= AH_CARD_V2_OUTPUT_REJECTED_RAILS;
        return false;
    };
    const auto vertex_count = std::uint32_t(rows.size() * columns);
    const auto &frame = ctx.analysis.source.frame;
    std::vector<AhCardsV2Vertex> vertices(vertex_count);
    std::vector<float> arc(rows.size());
    std::vector<GridQuad> quads;
    quads.reserve(quad_count);
    Vec3f previous{};
    for (std::size_t i = 0; i < rows.size(); ++i) {
        Vec3f center{};
        for (std::uint32_t j = 0; j < columns; ++j) {
            const auto p = rows[i].position[j];
            center = center + p * (1.f / float(columns));
            const auto pos = frame.world_position(p);
            auto &v = vertices[i * columns + j];
            v = {{float(pos.x), float(pos.y), float(pos.z)}, {},
                 {rows[i].color[0], rows[i].color[1], rows[i].color[2], 1.f}};
            for (auto x : v.position)
                if (!std::isfinite(x))
                    throw SolveError(MTG_LIMIT_EXCEEDED, "Cards v2 position exceeds float world units");
        }
        if (i)
            arc[i] = arc[i - 1] + length(center - previous);
        previous = center;
    }
    if (!(arc.back() > 0.f && std::isfinite(arc.back())))
        return reject();

    for (std::uint32_t i = 0; i + 1 < rows.size(); ++i) {
        const float v0 = arc[i] / arc.back(), v1 = arc[i + 1] / arc.back();
        if (!(v1 > v0))
            return reject();
        for (std::uint32_t j = 0; j < face_columns; ++j) {
            const float u0 = float(j) / float(face_columns), u1 = float(j + 1) / float(face_columns);
            const auto k = (j + 1) % columns;
            const auto a = i * columns, b = a + columns;
            quads.push_back({{a + j, a + k, b + k, b + j}, {{{u0, v0}, {u1, v0}, {u1, v1}, {u0, v1}}}});
        }
    }
    if (closed) {
        const auto last = vertex_count - columns;
        quads.push_back({{3, 2, 1, 0}, {{{0, .04f}, {.5f, .08f}, {1, .04f}, {.5f, 0}}}});
        quads.push_back({{last, last + 1, last + 2, last + 3}, {{{.5f, 1}, {1, .96f}, {.5f, .92f}, {0, .96f}}}});
    }

    std::vector<Vec3f> normals(vertex_count);
    const auto point = [&](std::uint32_t i) { return rows[i / columns].position[i % columns]; };
    const auto world_point = [&](std::uint32_t i) {
        const auto &p = vertices[i].position;
        return Vec3d{p[0], p[1], p[2]};
    };
    for (const auto &quad : quads) {
        for (std::size_t t = 0; t < quad_triangles.size(); t += 3) {
            const auto v0 = quad.vertices[quad_triangles[t]];
            const auto v1 = quad.vertices[quad_triangles[t + 1]];
            const auto v2 = quad.vertices[quad_triangles[t + 2]];
            const auto normal = cross(point(v1) - point(v0), point(v2) - point(v0));
            const auto a = world_point(v0), b = world_point(v1), c = world_point(v2);
            const double nx = (b.y - a.y) * (c.z - a.z) - (b.z - a.z) * (c.y - a.y);
            const double ny = (b.z - a.z) * (c.x - a.x) - (b.x - a.x) * (c.z - a.z);
            const double nz = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
            const auto expected = frame.world_direction(normal);
            if (!(nx * expected.x + ny * expected.y + nz * expected.z > 0))
                return reject();
            for (auto vertex : {v0, v1, v2})
                normals[vertex] = normals[vertex] + normal;
        }
    }
    for (std::uint32_t i = 0; i < vertex_count; ++i) {
        if (!(length(normals[i]) > 1e-18f))
            return reject();
        const auto n = frame.world_direction(unit(normals[i]));
        auto &v = vertices[i];
        v.normal[0] = n.x;
        v.normal[1] = n.y;
        v.normal[2] = n.z;
    }

    range.first_vertex = std::uint32_t(out.vertices.size());
    range.vertex_count = vertex_count;
    range.first_index = std::uint32_t(out.indices.size());
    range.index_count = std::uint32_t(quads.size() * 6);
    range.first_quad_index = std::uint32_t(out.quad_indices.size());
    range.quad_index_count = std::uint32_t(quads.size() * 4);
    out.vertices.insert(out.vertices.end(), vertices.begin(), vertices.end());
    const auto &tile = ctx.tiles[range.tile_index];
    const auto emit = [&](const GridQuad &q, unsigned corner, auto &indices, auto &uv) {
        indices.push_back(range.first_vertex + q.vertices[corner]);
        uv.push_back(std::lerp(tile.u0, tile.u1, q.uv[corner].x));
        uv.push_back(std::lerp(tile.v0, tile.v1, q.uv[corner].y));
    };
    for (const auto &quad : quads) {
        for (unsigned j = 0; j < 4; ++j)
            emit(quad, j, out.quad_indices, out.quad_index_uv);
        for (auto j : quad_triangles)
            emit(quad, j, out.indices, out.index_uv);
    }
    out.cards.push_back(range);
    return true;
}

void validate_card_v2_geometry(const CardV2Context &ctx, const CardV2Geometry &out) {
    const auto broken = [] { throw SolveError(MTG_INTERNAL_ERROR, "Cards v2 backend returned invalid buffer ranges"); };
    if (out.cards.empty())
        throw SolveError(MTG_NO_GROOM, "No suitable structural rails for the selected Cards v2 backend");
    if (out.indices.size() % 3 || out.indices.size() / 3 > ctx.options.triangle_budget ||
        out.index_uv.size() != 2 * out.indices.size() || out.quad_index_uv.size() != 2 * out.quad_indices.size())
        broken();
    const bool anime = ctx.options.style == AH_CARD_STYLE_ANIME_VROID_TUBE;
    const auto lock_count = out.motion_guides.size();
    std::size_t vertex = 0, index = 0, quad = 0, card_id = 0, motion_row = 0;
    for (const auto &card : out.cards) {
        if (card.first_vertex != vertex || card.first_index != index || card.first_quad_index != quad ||
            !card.vertex_count || !card.index_count || card.index_count % 3 || card.quad_index_count % 4 ||
            (!anime && card.quad_index_count && card.quad_index_count / 4 * 6 != card.index_count) ||
            card.tile_index >= ctx.tiles.size() || card.structural_lock_id >= lock_count || card.is_closed_tube > 1)
            broken();
        const auto first_motion_row = motion_row;
        auto next_vertex = card.first_vertex;
        for (; motion_row < out.motion_rows.size() && out.motion_rows[motion_row].card_id == card_id; ++motion_row) {
            const auto &binding = out.motion_rows[motion_row];
            if (binding.first_vertex != next_vertex || !binding.vertex_count ||
                binding.guide_id >= out.motion_guides.size())
                broken();
            next_vertex += binding.vertex_count;
        }
        if (motion_row <= first_motion_row + 1 || next_vertex != card.first_vertex + card.vertex_count)
            broken();
        const auto &root_row = out.motion_rows[first_motion_row];
        const auto &tip_row = out.motion_rows[motion_row - 1];
        const auto &guide = out.motion_guides[root_row.guide_id];
        if (root_row.guide_id != tip_row.guide_id || root_row.segment != guide.emergence_index ||
            root_row.fraction != 0.f || tip_row.segment + 2 != guide.point_count || tip_row.scalp_arc_u != 1.f)
            broken();
        vertex += card.vertex_count;
        index += card.index_count;
        quad += card.quad_index_count;
        if (vertex > out.vertices.size() || index > out.indices.size() || quad > out.quad_indices.size())
            broken();
        const auto contains = [&](std::uint32_t i) { return i >= card.first_vertex && i < vertex; };
        if (!std::ranges::all_of(std::span(out.indices).subspan(card.first_index, card.index_count), contains) ||
            !std::ranges::all_of(std::span(out.quad_indices).subspan(card.first_quad_index, card.quad_index_count), contains))
            broken();
        if (anime) {
            if (!(card.flags & AH_CARD_V2_RANGE_LOFT_CAPS) || !card.is_closed_tube ||
                first_motion_row >= out.motion_rows.size())
                broken();
            const auto sides = root_row.vertex_count;
            if (sides != 4 || (card.vertex_count - 1) % sides)
                broken();
            const auto rings = (card.vertex_count - 1) / sides;
            if (rings < 2 || card.quad_index_count != (rings - 1) * sides * 4 ||
                card.index_count != (2 * sides * rings - 2) * 3 || motion_row - first_motion_row != rings + 1)
                broken();
            const auto apex = card.first_vertex + rings * sides;
            std::size_t qi = card.first_quad_index, ti = card.first_index;
            const auto expect_tri = [&](std::array<std::uint32_t, 3> expected) {
                for (const auto k : expected)
                    if (out.indices[ti++] != k)
                        broken();
            };
            for (std::uint32_t ring = 0; ring + 1 < rings; ++ring) {
                const auto first = card.first_vertex + ring * sides;
                for (std::uint32_t j = 0; j < sides; ++j) {
                    const auto k = (j + 1) % sides;
                    const std::array expected{first + j, first + k, first + sides + k, first + sides + j};
                    for (const auto v : expected)
                        if (out.quad_indices[qi++] != v)
                            broken();
                    expect_tri({expected[0], expected[1], expected[2]});
                    expect_tri({expected[0], expected[2], expected[3]});
                    const auto u = 2 * (qi - 4) + 1;
                    if (!(out.quad_index_uv[u] == out.quad_index_uv[u + 2] &&
                          out.quad_index_uv[u + 4] == out.quad_index_uv[u + 6] &&
                          out.quad_index_uv[u] < out.quad_index_uv[u + 4]))
                        broken();
                }
            }
            const auto root = card.first_vertex;
            for (std::uint32_t j = 1; j + 1 < sides; ++j)
                expect_tri({root, root + j + 1, root + j});
            for (std::uint32_t j = 0; j < sides; ++j)
                expect_tri({apex - sides + j, apex - sides + (j + 1) % sides, apex});
            for (std::uint32_t i = 0; i <= rings; ++i) {
                const auto &row = out.motion_rows[first_motion_row + i];
                if (row.guide_id >= out.motion_guides.size() ||
                    out.motion_guides[row.guide_id].structural_lock_id != card.structural_lock_id ||
                    row.card_id != card_id || row.first_vertex != root + i * sides ||
                    row.vertex_count != (i == rings ? 1u : sides))
                    broken();
            }
        }
        ++card_id;
    }
    if (motion_row != out.motion_rows.size() ||
        vertex != out.vertices.size() || index != out.indices.size() || quad != out.quad_indices.size())
        broken();
}

void bake_default_card_v2_atlas(const CardV2Options &o, CardV2Storage &storage) {
    const auto count = std::uint64_t(o.atlas_width) * o.atlas_height * 4;
    constexpr std::array<std::uint32_t, 3> semantics{AH_CARD_V2_ALBEDO_ALPHA_SRGB,
        AH_CARD_V2_NORMAL_FLOW_LINEAR, AH_CARD_V2_ATTR_ID_DEPTH_LINEAR};
    const bool opaque = o.material == AH_CARD_MATERIAL_OPAQUE_GRADIENT;
    for (std::uint32_t plane = 0; plane < semantics.size(); ++plane) {
        if (!(o.atlas_plane_mask & (1u << plane)))
            continue;
        auto &pixels = storage.pixels[plane];
        pixels.resize(std::size_t(count));
        for (std::size_t i = 0; i < pixels.size(); i += 4) {
            if (plane == 0) {
                pixels[i] = pixels[i + 1] = pixels[i + 2] = 156;
                pixels[i + 3] = opaque ? 255 : 0;
            } else if (plane == 1) {
                pixels[i] = pixels[i + 1] = 128;
                pixels[i + 2] = 255;
                pixels[i + 3] = 64;
            }
        }
        storage.planes.push_back({semantics[plane], AH_CARD_FORMAT_RGBA8, o.atlas_width, o.atlas_height,
                                  o.atlas_width * 4, MTG_ROW_V0_FIRST, count, pixels.data()});
    }
    const auto put = [&](std::size_t plane, std::size_t offset, std::array<std::uint8_t, 4> rgba) {
        auto &pixels = storage.pixels[plane];
        if (!pixels.empty())
            std::copy(rgba.begin(), rgba.end(), pixels.data() + offset);
    };
    for (std::uint32_t tile = 0; tile < o.tile_count; ++tile) {
        const auto p = tile_pixels(o, tile);
        const auto density = storage.tiles[tile].density_class;
        const auto fibers = 11u + 5u * density;
        const auto seed = mix_seed(o.seed ^ tile);
        const auto ix = p.x0 + p.gutter_x, iy = p.y0 + p.gutter_y;
        const auto ax = p.x1 - p.gutter_x - 1, ay = p.y1 - p.gutter_y - 1;
        for (auto y = p.y0; y < p.y1; ++y) {
            const float v = float(std::clamp(y, iy, ay) - iy) / float(ay - iy);
            const float phase = 6.2831853f * v + 4.f * random_unit(seed);
            const float bend = .22f * std::sin(phase);
            const float derivative = .22f * 6.2831853f * std::cos(phase) / float(fibers);
            const float flow = std::atan2(1.f, derivative) / (2.f * std::numbers::pi_v<float>);
            const float root_fade = std::clamp(v * 12.f, 0.f, 1.f);
            for (auto x = p.x0; x < p.x1; ++x) {
                const float u = float(std::clamp(x, ix, ax) - ix) / float(ax - ix);
                const float strand = u * float(fibers) + bend;
                const auto id = std::int32_t(std::floor(strand));
                const float across = 2.f * (strand - float(id)) - 1.f;
                const auto key = seed ^ std::uint32_t(id);
                const float jitter = random_unit(key);
                const float length = .73f + .27f * random_unit(key ^ 0xa1e48f13u);
                const float w = (.57f + .12f * float(density)) * (1.f - .44f * v);
                const float alpha = std::clamp((w - std::abs(across)) * 7.f, 0.f, 1.f) *
                                    std::clamp((length - v) * 16.f, 0.f, 1.f) * root_fade;
                const bool interior = x >= ix && x <= ax && y >= iy && y <= ay;
                const float highlight = 1.f - across * across;
                const auto tone = byte_srgb((opaque ? .58f + .29f * v : .61f + .13f * v) *
                    (.78f + .14f * jitter + .08f * highlight));
                const auto coverage = opaque ? std::uint8_t(255) : byte(interior ? alpha : 0.f);
                const auto normal = unit(Vec3f{.38f * across, -.13f * derivative * across, 1.f});
                const auto off = std::size_t(4) * (std::size_t(y) * o.atlas_width + x);
                put(0, off, {tone, tone, tone, coverage});
                put(1, off, {byte(.5f + .5f * normal.x), byte(.5f + .5f * normal.y),
                              byte(.5f + .5f * normal.z), byte(flow)});
                put(2, off, {byte(jitter), byte(v), byte(.23f + .5f * highlight + .24f * jitter),
                              interior ? coverage : std::uint8_t(0)});
            }
        }
    }
}

void bake_card_v2_atlas(const CardV2Options &o, CardV2Storage &storage) {
    if (o.style == AH_CARD_STYLE_ANIME_VROID_TUBE)
        bake_anime_atlas_v2(o, storage);
    else
        bake_realistic_atlas_v2(o, storage);
}

} // namespace mtg
#endif
