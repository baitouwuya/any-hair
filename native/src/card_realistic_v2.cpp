#ifndef __EMSCRIPTEN__
#include "card_v2_internal.hpp"

#include <algorithm>

namespace mtg {
using namespace structural_math;

std::vector<AhCardsV2TileRect> make_realistic_tiles_v2(const CardV2Options &o) {
    return make_default_card_v2_tiles(o);
}

void bake_realistic_atlas_v2(const CardV2Options &o, CardV2Storage &storage) {
    bake_default_card_v2_atlas(o, storage);
}

void build_realistic_cards_v2(const CardV2Context &ctx, CardV2Geometry &out) {
    constexpr std::size_t rows_per_lock = 9;
    // Two quads across the base, one across the outer layer.
    constexpr std::uint32_t triangles_per_lock = 6 * (rows_per_lock - 1);
    const auto &lanes = ctx.locks.representative;
    const auto count = std::min(lanes.size(), std::size_t(ctx.options.triangle_budget / triangles_per_lock));
    const float mm = ctx.analysis.source.frame.canonical_mm(1);
    for (std::size_t i = 0; i < count; ++i) {
        const auto lane = lanes[(2 * i + 1) * lanes.size() / (2 * count)];
        const auto guide = structural_guide(ctx.analysis, ctx.locks, lane);
        auto base = card_v2_range(ctx, guide, AH_CARD_LAYER_BASE, false);
        auto outer = card_v2_range(ctx, guide, AH_CARD_LAYER_BODY, false);
        const auto samples = sample_card_v2_rail(ctx, guide, rows_per_lock, 3.9f * mm, base.flags);
        outer.flags |= base.flags;
        std::vector<CardV2Row> base_rows, outer_rows;
        base_rows.reserve(samples.size());
        outer_rows.reserve(samples.size());
        for (const auto &sample : samples) {
            const auto &s = sample.section;
            const float center = (s.left + s.right) * .5f;
            const float half = (s.right - s.left) * .5f;
            const float front = s.depth ? s.depth->y : 0.f;
            const auto p = s.pos + s.lateral * center + s.normal * (front + .10f * mm);
            auto &a = base_rows.emplace_back();
            a.color = sample.color;
            a.position = {p - s.lateral * half, p + s.normal * (.18f * mm), p + s.lateral * half, {}};
            auto &b = outer_rows.emplace_back();
            b.color = sample.color;
            const auto lift = p + s.normal * (.64f * mm);
            b.position = {lift - s.lateral * (.52f * half), lift + s.lateral * (.71f * half), {}, {}};
        }
        append_card_v2_grid(ctx, base_rows, 3, base, out);
        append_card_v2_grid(ctx, outer_rows, 2, outer, out);
    }
}

} // namespace mtg
#endif
