#ifndef __EMSCRIPTEN__
#include "card_v2_internal.hpp"

#include <algorithm>

namespace mtg {
using namespace structural_math;

std::vector<AhCardsV2TileRect> make_anime_tiles_v2(const CardV2Options &o) {
    return make_default_card_v2_tiles(o);
}

void bake_anime_atlas_v2(const CardV2Options &o, CardV2Storage &storage) {
    bake_default_card_v2_atlas(o, storage);
}

void build_anime_cards_v2(const CardV2Context &ctx, CardV2Geometry &out) {
    constexpr std::size_t rows_per_lock = 9;
    constexpr std::uint32_t triangles_per_lock = 8 * (rows_per_lock - 1) + 4;
    const auto &lanes = ctx.locks.representative;
    const auto count = std::min(lanes.size(), std::size_t(ctx.options.triangle_budget / triangles_per_lock));
    const float mm = ctx.analysis.source.frame.canonical_mm(1);
    for (std::size_t i = 0; i < count; ++i) {
        const auto lane = lanes[(2 * i + 1) * lanes.size() / (2 * count)];
        const auto guide = structural_guide(ctx.analysis, ctx.locks, lane);
        auto range = card_v2_range(ctx, guide, AH_CARD_LAYER_BODY, true);
        const auto samples = sample_card_v2_rail(ctx, guide, rows_per_lock, (guide.stem_routed ? 5.f : 3.6f) * mm,
                                                range.flags);
        std::vector<CardV2Row> rows;
        rows.reserve(samples.size());
        for (const auto &sample : samples) {
            const auto &s = sample.section;
            const float width = s.right - s.left;
            // Unknown thickness has a deliberate stylized value and an
            // exported unobserved-depth flag. A measured back wall sets the limit.
            const float front = s.depth ? s.depth->y : 0.f;
            const float depth = s.depth ? std::min(s.depth->y - s.depth->x, .70f * width) : .27f * width;
            const auto center = s.pos + s.lateral * ((s.left + s.right) * .5f) + s.normal * (front - depth * .5f);
            auto &row = rows.emplace_back();
            row.color = sample.color;
            row.position = {center + s.normal * (depth * .5f), center + s.lateral * (width * .5f),
                            center - s.normal * (depth * .5f), center - s.lateral * (width * .5f)};
        }
        append_card_v2_grid(ctx, rows, 4, range, out);
    }
}

} // namespace mtg
#endif
