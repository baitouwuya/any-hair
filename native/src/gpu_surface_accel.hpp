#pragma once

#include "groom_internal.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace mtg {

struct GpuNearestQuery {
    float x{}, y{}, z{}, reach{};
};

struct GpuNearestHit {
    float hx{}, hy{}, hz{}, distance{};
    float nx{}, ny{}, nz{};
    std::int32_t face{-1};
};

struct GpuCurveDesc {
    std::uint32_t offset{};
    std::uint32_t count{};
    std::uint32_t join{};
    std::uint32_t flags{}; // bit0 = raised
};

struct GpuCurveResult {
    float initial_error{};
    float after_error{};
    float peak_turn{};
    // bits 0..15: passes executed
    // bit 16: modified (initial_error > 0 and ran relaxation)
    // bit 17: needs_cpu (fallback to exact CPU fit_envelope)
    // bit 18: valid_geom (passed length + cavity checks)
    std::uint32_t packed{};
};

static_assert(sizeof(GpuNearestQuery) == 16);
static_assert(sizeof(GpuNearestHit) == 32);
static_assert(sizeof(GpuCurveDesc) == 16);
static_assert(sizeof(GpuCurveResult) == 16);

struct GpuAccelStats {
    bool active{};
    double upload_ms{};
    double dispatch_ms{};
    std::uint64_t queries{};
    std::uint32_t dispatches{};
};

// Optional GPU BVH4 nearest-surface & GPU-resident curve relaxation accelerator.
// Uses Windows D3D11 Compute Shaders (dynamically loaded, zero external runtime
// dependencies) when available and enabled; transparently unavailable on other
// platforms, WASM, headless systems without a D3D11 device, or MTG_DISABLE_GPU=1.
class GpuSurfaceAccel {
public:
    virtual ~GpuSurfaceAccel() = default;

    // Upload immutable exterior + cavity BVH4 once for batched/resident GPU compute.
    // Returns nullptr if GPU acceleration is disabled, unavailable, or upload fails.
    [[nodiscard]] static std::unique_ptr<GpuSurfaceAccel> create(const SourceAnalysis &a);

    // Evaluate unfiltered nearest_exterior(a, pos, reach, {}) for every query in batch.
    [[nodiscard]] virtual bool nearest_exterior_batch(std::span<const GpuNearestQuery> queries,
                                                      std::vector<GpuNearestHit> &out) = 0;

    // Run full GPU-resident silhouette precheck + iterative relaxation (1 warp per curve)
    // across all passes with zero intermediate CPU/GPU PCIe round-trips.
    [[nodiscard]] virtual bool fit_envelope_resident(std::span<const GpuCurveDesc> curves,
                                                     std::span<const float> in_pos_xyz4,
                                                     std::vector<float> &out_pos_xyz4,
                                                     std::vector<GpuCurveResult> &out_results) = 0;

    [[nodiscard]] virtual GpuAccelStats stats() const noexcept = 0;
};

} // namespace mtg
