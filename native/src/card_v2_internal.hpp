#pragma once

#if !defined(__EMSCRIPTEN__) || defined(MTG_BUILD_CARDS_V2)
#include "structural_evidence.hpp"
#ifdef MTG_BUILD_CARDS_V2
#include "card_ribbon_locks.hpp"
#include "card_wlr.hpp"
#endif

namespace mtg {

// Shared geometry ceilings are implementation contracts, not ABI fields.
// Keep them in one internal header so both card backends reserve the same
// triangle envelope while their sampling policies remain independent.
inline constexpr std::uint32_t card_v2_triangle_ceiling = 30000u;

struct CardV2Options {
    std::uint32_t style, material, seed, triangle_budget;
    std::uint32_t atlas_width, atlas_height, tile_count, atlas_plane_mask;
};

struct CardV2Context {
    // Borrowed through the backend call. MeshView owns no input memory. All
    // geometry in analysis is canonical and shared by both styles.
    // Use the analysis frame for ABI output.
    const MeshView &mesh;
    const StructuralAnalysis &analysis;
    const StructuralLockSet &locks;
    const SolveOptions &solve;
    const CardV2Options &options;
    std::span<const AhCardsV2TileRect> tiles;
};

struct CardV2Geometry {
    std::vector<AhCardsV2Vertex> vertices;
    std::vector<std::uint32_t> indices, quad_indices;
    std::vector<float> index_uv, quad_index_uv;
    std::vector<AhCardsV2CardRange> cards;
    std::vector<AhCardsMotionGuide> motion_guides;
    std::vector<AhCardsMotionPoint> motion_points;
    std::vector<AhCardsMotionRow> motion_rows;
    // Card ids emitted by the exterior completer are kept fixed during the
    // cleanup pass so its newly covered source surface cannot be pushed back
    // into an already-covered optical layer.
    std::vector<std::uint32_t> coverage_rescue_cards;
    AhCardsMotionRig motion{};
    std::uint32_t flags{};
};

struct CardV2Storage {
    CardV2Geometry geometry;
    std::vector<AhCardsV2TileRect> tiles;
    std::array<std::vector<std::uint8_t>, 3> pixels;
    std::vector<AhCardsV2AtlasPlane> planes;
};

// Each backend owns its shape, tile-layout, and atlas-baking policy in its own
// translation unit. Append world-space geometry within options.triangle_budget.
// Card ranges partition the buffers in emission order. Every index is global
// and belongs to its card. LOFT_CAPS ranges use quads for the body and
// triangles for the caps. Other quad ranges replace the entire triangle span.
[[nodiscard]] std::vector<AhCardsV2TileRect> make_anime_tiles_v2(const CardV2Options&);
[[nodiscard]] std::optional<CardFlowRail> trace_card_cheek(const CardV2Context&, float side);
void build_anime_cards_v2(const CardV2Context&, CardV2Geometry&);
void bake_anime_atlas_v2(const CardV2Options&, CardV2Storage&);

[[nodiscard]] std::vector<AhCardsV2TileRect> make_realistic_tiles_v2(const CardV2Options&);
void build_realistic_cards_v2(const CardV2Context&, const GroomDraft&, const PointStorage&, CardV2Geometry&);
// Canonical measured lumen, proximal first. Sections are graph IDs, never feature IDs.
struct PlaitStation {
    Vec3f center;
    float radius;
    SurfaceRef support;
    int section;
    bool peak;
};
struct PlaitAxis {
    FaceId anchor;
    std::vector<PlaitStation> stations;
    std::size_t hem;
};
[[nodiscard]] std::vector<PlaitAxis> measured_plait_axes(const StructuralAnalysis&, const GroomDraft&);
[[nodiscard]] std::uint32_t realistic_breakup_tile(const CardV2Context&, std::uint32_t lock, bool stray);
void finish_realistic_motion(const CardV2Context&, CardV2Geometry&, std::span<const FaceId> plaits);
[[nodiscard]] std::uint32_t card_v2_feature_role(FeatureKind);
void bake_realistic_atlas_v2(const CardV2Options&, CardV2Storage&);

[[nodiscard]] std::vector<AhCardsV2TileRect> make_card_v2_tiles(const CardV2Options&);
[[nodiscard]] std::vector<AhCardsV2TileRect> make_default_card_v2_tiles(const CardV2Options&);
void bake_card_v2_atlas(const CardV2Options&, CardV2Storage&);
void bake_default_card_v2_atlas(const CardV2Options&, CardV2Storage&);
void validate_card_v2_geometry(const CardV2Context&, const CardV2Geometry&);
#ifdef MTG_BUILD_CARDS_V2
bool protect_loft_turns(std::span<std::array<Vec3f, 4>>, std::optional<Vec3f> apex);
void validate_wlr_geometry(const CardV2Context &, const CardV2Geometry &, const wlr::WlrSolution &);
void emit_wlr_cards(const CardV2Context &, const wlr::WlrSolution &, CardV2Geometry &);
void build_parsed_ribbon_cards_v2(const CardV2Context&, std::span<const ParsedRibbonLock>, CardV2Geometry&);
void validate_parsed_ribbon_geometry(const CardV2Context&, std::span<const ParsedRibbonLock>, const CardV2Geometry&);
// Preserve independent cap UVs and replace only longitudinal strip V.
void map_ribbon_strip_arc(const AhCardsV2TileRect&, std::span<const float> arc, std::uint32_t columns,
                          const AhCardsV2CardRange&, CardV2Geometry&);
#endif

// Shared helpers for the initial backends. Replacing either backend does not
// require updating them. Offsets and row positions below are canonical.
struct CardV2Section {
    Vec3f pos, normal, lateral;
    float left, right;
    std::optional<Vec2f> depth;
};

struct CardV2Sample {
    CardV2Section section;
    LinearRgb color;
};

struct CardV2Row {
    std::array<Vec3f, 4> position{};
    LinearRgb color{};
};

[[nodiscard]] std::vector<CardV2Sample> sample_card_v2_rail(const CardV2Context&, const StructuralGuideView&,
    std::size_t row_count, float lateral_limit, std::uint32_t &range_flags);
[[nodiscard]] std::uint32_t card_v2_tile_for_lock(const CardV2Context&, std::uint32_t layer_role, std::uint32_t lock_id);
[[nodiscard]] AhCardsV2CardRange card_v2_range(const CardV2Context&, const StructuralGuideView&,
    std::uint32_t layer_role, bool closed);
// Shared surface-flow planner and layered emission.
void build_shingled_cards_v2(const CardV2Context&, CardV2Geometry&, bool blades);

void anime_diamond_row(CardV2Row&, Vec3f center, Vec3f lateral, Vec3f normal, float width);

// The final row supplies a single apex at position[0]; other rows are ordered
// lateral edge, outward ridge, opposite edge, and inward backing.
bool append_anime_blade_v2(const CardV2Context&, std::span<const CardV2Row>,
                          AhCardsV2CardRange, CardV2Geometry&);

// Append quads, their two-triangle equivalents and both corner UV streams.
// A geometrically collapsed row/face returns false and marks the output.
bool append_card_v2_grid(const CardV2Context&, std::span<const CardV2Row>, std::uint32_t columns,
    AhCardsV2CardRange, CardV2Geometry&);

} // namespace mtg
#endif
