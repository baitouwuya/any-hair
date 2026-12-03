#ifndef ANY_HAIR_CARDS_C_API_H
#define ANY_HAIR_CARDS_C_API_H

#include "mesh_to_groom_c_api.h"

#define AH_CARDS_ABI_VERSION 1u
#define AH_CARD_TILE_COUNT_V1 6u
#define AH_CARD_DEFAULT_TRIANGLE_BUDGET 15000u
#define AH_CARD_DEFAULT_ATLAS_SIZE 1024u

#ifdef __cplusplus
#  define AH_CARD_NOEXCEPT noexcept
extern "C" {
#else
#  define AH_CARD_NOEXCEPT
#endif

enum {
    AH_CARD_ARCH = 1u << 0,
    AH_CARD_VFOLD = 1u << 1,
    AH_CARD_FLAT = 1u << 2,
    AH_CARD_SKIP_BUILTIN_ATLAS = 1u << 3,
    AH_CARD_INCLUDE_UNDERCOAT_CAP = 1u << 4, /* permits footprint-trimmed scalp lining and V048 undercoat strips */
};
enum {
    AH_CARD_LAYER_BASE = 0, AH_CARD_LAYER_BODY = 1, AH_CARD_LAYER_BREAKUP = 2,
    AH_CARD_LAYER_LINING = 3, /* recessed scalp strips, dense base tiles 0-1 */
};
enum {
    AH_CARD_RANGE_UNDERCOAT = 1u << 0,
    AH_CARD_RANGE_FRINGE = 1u << 1,
    AH_CARD_RANGE_CHEEK = 1u << 2,
    AH_CARD_RANGE_STRUCTURAL = 1u << 3,
    AH_CARD_RANGE_PLUME_SECTION = 1u << 4,
    AH_CARD_RANGE_DEPTH_UNOBSERVED = 1u << 5, /* at least one station lacks a measured back wall */
    AH_CARD_RANGE_SUPPORT_TRIMMED = 1u << 6,
};
enum {
    AH_CARDS_OUTPUT_PARTIAL_LAYERS = 1u << 0,
    AH_CARDS_OUTPUT_REDUCED_DENSITY = 1u << 1, /* safe triangles < 80% of requested budget */
};
enum {
    AH_CARD_RGBA8_BASE_ALPHA_SRGB = 1, /* straight alpha, neutral strand modulation in RGB */
    AH_CARD_RGBA8_TANGENT_NORMAL_LINEAR = 2, /* +U/+V/+N, encode 0.5 * normal + 0.5, A=255 */
    AH_CARD_RGBA8_DATA_ID_ROOT_DEPTH_AO_LINEAR = 3, /* front strand ID, local V, depth, AO */
    AH_CARD_FORMAT_RGBA8 = 1,
};

#pragma pack(push, 8)
typedef struct AhCardConfigV1 {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t seed;               /* zero is a valid seed */
    uint32_t triangle_budget;    /* 0 = 15000, otherwise 5000..35000, hard upper bound */
    uint32_t atlas_width;        /* 0 = 1024. Power of two in [256, 4096]. */
    uint32_t atlas_height;       /* same as width, independent of aspect ratio */
    uint32_t flags;              /* at most one profile bit. No profile bit selects ARCH. */
    uint32_t reserved;           /* zero */
} AhCardConfigV1;

typedef struct AhCardVertexV1 {
    float position[3];           /* world BU, same frame as the input */
    float normal[3];             /* unit world normal */
    float tangent[4];            /* unit +U, orthogonal to normal. B = w * cross(N, T). */
    float uv[2];                 /* +V up, root to tip by visible arc length */
    float linear_rgba[4];        /* source tint in scene-linear RGB, A=1 */
} AhCardVertexV1;

typedef struct AhCardRangeV1 {
    uint32_t first_vertex;
    uint32_t vertex_count;
    uint32_t first_index;        /* index element offset, not triangle offset */
    uint32_t index_count;
    uint32_t guide_curve_index;  /* rooted draft guide prefix, same solve inputs as ABI 101 */
    uint32_t tile_id;
    uint32_t layer;
    uint32_t flags;
} AhCardRangeV1;

typedef struct AhCardAtlasPlaneV1 {
    uint32_t semantic;
    uint32_t format;
    uint32_t width;
    uint32_t height;
    uint32_t byte_stride;
    uint32_t row_order;          /* MTG_ROW_V0_FIRST */
    uint64_t byte_count;
    const uint8_t* pixels;
} AhCardAtlasPlaneV1;

typedef struct AhOutputCardsV1 {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t vertex_count;
    uint32_t index_count;
    uint32_t card_count;
    uint32_t atlas_plane_count;
    uint32_t tile_count;
    uint32_t flags;
    void* owner;
    const AhCardVertexV1* vertices;
    const uint32_t* indices;     /* global vertex indices, world front-face winding */
    const AhCardRangeV1* cards;
    const AhCardAtlasPlaneV1* atlas_planes;
    MtgCanonicalFrame frame;
    double meters_per_world_unit;
    double groom_mm_world;
} AhOutputCardsV1;
#pragma pack(pop)

/* Six strip rectangles partition U. Tile i spans texel columns
 * [i*width/6,(i+1)*width/6), with integer division. Keep a gutter of
 * max(4, width/128) columns and max(4, height/128) rows on either side.
 * UV endpoints reference the centers of the first and last interior texels.
 * SKIP_BUILTIN_ATLAS uses the same UV layout and publishes zero planes.
 * Stations are stored root first, from minimum to maximum U within each row.
 * ARCH/VFOLD/FLAT have respectively 4/3/2 vertices per station. */

/* Initialize *out_cards to zero and set size/version. NULL configs select
 * defaults. On failure an empty output stays empty and a live output stays
 * valid. The originating DLL owns the immutable views until free. Do not
 * copy owning structs, free individual views, or race operations on an output.
 * Returns an MTG_* status. The caller retains input allocations until return. */
MTG_API uint32_t MTG_CALL ah_cards_abi_version(void) AH_CARD_NOEXCEPT;
/* Borrowed thread-local ASCII diagnostic, reset on the next cards solve. */
MTG_API const char* MTG_CALL ah_cards_last_error(void) AH_CARD_NOEXCEPT;
MTG_API int32_t MTG_CALL ah_solve_cards_v1(const MtgInputMesh* source, const MtgSolveConfig* solve_config,
                                         const AhCardConfigV1* card_config, AhOutputCardsV1* out_cards) AH_CARD_NOEXCEPT;
MTG_API void MTG_CALL ah_free_cards_v1(AhOutputCardsV1* out_cards) AH_CARD_NOEXCEPT;

#ifdef __cplusplus
}
#  define AH_CARD_ASSERT(cond, text) static_assert(cond, text)
#  define AH_CARD_ALIGNOF(type) alignof(type)
#else
#  define AH_CARD_ASSERT(cond, text) _Static_assert(cond, text)
#  define AH_CARD_ALIGNOF(type) _Alignof(type)
#endif

#define AH_CARD_LAYOUT(type, size, align) \
    AH_CARD_ASSERT(sizeof(type) == size && AH_CARD_ALIGNOF(type) == align, "ABI v1 layout: " #type)
#define AH_CARD_OFFSET(type, field, bytes) \
    AH_CARD_ASSERT(offsetof(type, field) == bytes, "ABI v1 offset: " #type "." #field)

AH_CARD_LAYOUT(AhCardConfigV1, 32, 4);
AH_CARD_OFFSET(AhCardConfigV1, struct_size, 0);
AH_CARD_OFFSET(AhCardConfigV1, abi_version, 4);
AH_CARD_OFFSET(AhCardConfigV1, seed, 8);
AH_CARD_OFFSET(AhCardConfigV1, triangle_budget, 12);
AH_CARD_OFFSET(AhCardConfigV1, atlas_width, 16);
AH_CARD_OFFSET(AhCardConfigV1, atlas_height, 20);
AH_CARD_OFFSET(AhCardConfigV1, flags, 24);
AH_CARD_OFFSET(AhCardConfigV1, reserved, 28);
AH_CARD_LAYOUT(AhCardVertexV1, 64, 4);
AH_CARD_OFFSET(AhCardVertexV1, position, 0);
AH_CARD_OFFSET(AhCardVertexV1, normal, 12);
AH_CARD_OFFSET(AhCardVertexV1, tangent, 24);
AH_CARD_OFFSET(AhCardVertexV1, uv, 40);
AH_CARD_OFFSET(AhCardVertexV1, linear_rgba, 48);
AH_CARD_LAYOUT(AhCardRangeV1, 32, 4);
AH_CARD_OFFSET(AhCardRangeV1, first_vertex, 0);
AH_CARD_OFFSET(AhCardRangeV1, vertex_count, 4);
AH_CARD_OFFSET(AhCardRangeV1, first_index, 8);
AH_CARD_OFFSET(AhCardRangeV1, index_count, 12);
AH_CARD_OFFSET(AhCardRangeV1, guide_curve_index, 16);
AH_CARD_OFFSET(AhCardRangeV1, tile_id, 20);
AH_CARD_OFFSET(AhCardRangeV1, layer, 24);
AH_CARD_OFFSET(AhCardRangeV1, flags, 28);
AH_CARD_LAYOUT(AhCardAtlasPlaneV1, 40, 8);
AH_CARD_OFFSET(AhCardAtlasPlaneV1, semantic, 0);
AH_CARD_OFFSET(AhCardAtlasPlaneV1, format, 4);
AH_CARD_OFFSET(AhCardAtlasPlaneV1, width, 8);
AH_CARD_OFFSET(AhCardAtlasPlaneV1, height, 12);
AH_CARD_OFFSET(AhCardAtlasPlaneV1, byte_stride, 16);
AH_CARD_OFFSET(AhCardAtlasPlaneV1, row_order, 20);
AH_CARD_OFFSET(AhCardAtlasPlaneV1, byte_count, 24);
AH_CARD_OFFSET(AhCardAtlasPlaneV1, pixels, 32);
AH_CARD_LAYOUT(AhOutputCardsV1, 128, 8);
AH_CARD_OFFSET(AhOutputCardsV1, struct_size, 0);
AH_CARD_OFFSET(AhOutputCardsV1, abi_version, 4);
AH_CARD_OFFSET(AhOutputCardsV1, vertex_count, 8);
AH_CARD_OFFSET(AhOutputCardsV1, index_count, 12);
AH_CARD_OFFSET(AhOutputCardsV1, card_count, 16);
AH_CARD_OFFSET(AhOutputCardsV1, atlas_plane_count, 20);
AH_CARD_OFFSET(AhOutputCardsV1, tile_count, 24);
AH_CARD_OFFSET(AhOutputCardsV1, flags, 28);
AH_CARD_OFFSET(AhOutputCardsV1, owner, 32);
AH_CARD_OFFSET(AhOutputCardsV1, vertices, 40);
AH_CARD_OFFSET(AhOutputCardsV1, indices, 48);
AH_CARD_OFFSET(AhOutputCardsV1, cards, 56);
AH_CARD_OFFSET(AhOutputCardsV1, atlas_planes, 64);
AH_CARD_OFFSET(AhOutputCardsV1, frame, 72);
AH_CARD_OFFSET(AhOutputCardsV1, meters_per_world_unit, 112);
AH_CARD_OFFSET(AhOutputCardsV1, groom_mm_world, 120);
#undef AH_CARD_NOEXCEPT
#undef AH_CARD_LAYOUT
#undef AH_CARD_OFFSET
#undef AH_CARD_ASSERT
#undef AH_CARD_ALIGNOF

#endif

