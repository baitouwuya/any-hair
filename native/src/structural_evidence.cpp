#ifndef __EMSCRIPTEN__
#include "structural_evidence.hpp"

#include <algorithm>

namespace mtg {
using namespace structural_math;

#ifdef MTG_BUILD_CARDS_V2
StructuralGuideView CardFlowRail::view(const StructuralAnalysis &analysis, StructuralLockId id) const {
    const auto feature = analysis.flow.features[lane.feature].kind;
    const auto tier = feature == FeatureKind::bang ? MTG_TIER_FRINGE :
                      feature == FeatureKind::cheek_petal ? MTG_TIER_CHEEK : MTG_TIER_BODY;
    const auto updo = feature == FeatureKind::braid_lobe ? MTG_UPDO_PLAIT :
                      feature == FeatureKind::updo_coil ? MTG_UPDO_COIL : invalid_id;
    return {id, lane.component, analysis.source.faces[route.shell_entry.face].component,
            lane.feature, feature, tier, updo, lane.raised_region, feature == FeatureKind::posterior,
            stem, route, lane.points, frames, cuts, nullptr};
}
#endif

StructuralGuideView structural_guide(const StructuralAnalysis &analysis, const StructuralLockSet &locks,
                                     std::size_t lane_index) {
    const auto &lane = locks.lanes.at(lane_index);
    const auto &route = locks.scalp_routes.at(lane_index);
    if (lane.structural_lock_id < 0 || route.core.empty() || route.pin.triangle < 0 ||
        route.shell_entry.face < 0 || lane.points.size() < 2 || lane.feature < 0)
        throw SolveError(MTG_INTERNAL_ERROR, "Invalid eligible structural lane");
    const auto &sections = locks.sections.at(lane_index);
    const auto &cuts = locks.plumes.at(lane_index).measured;
    if (sections.size() != lane.points.size() || (!cuts.empty() && cuts.size() != lane.points.size()))
        throw SolveError(MTG_INTERNAL_ERROR, "Mismatched structural station domains");
    const auto feature = analysis.flow.features.at(lane.feature).kind;
    const auto tier = feature == FeatureKind::bang ? MTG_TIER_FRINGE :
                      feature == FeatureKind::cheek_petal ? MTG_TIER_CHEEK : MTG_TIER_BODY;
    std::int32_t updo = invalid_id;
    if (feature == FeatureKind::braid_lobe)
        updo = MTG_UPDO_PLAIT;
    else if (feature == FeatureKind::updo_coil)
        updo = MTG_UPDO_COIL;
    else if (analysis.flow.has_updo_bun && (feature == FeatureKind::sheet || feature == FeatureKind::posterior) &&
             allows_ascending_tip(analysis.source, analysis.flow, lane.feature,
                                  lane.points[lane.points.size() / 2].position))
        updo = MTG_UPDO_CAP;
    return {lane.structural_lock_id, lane.component, analysis.source.faces.at(route.shell_entry.face).component,
            lane.feature, feature, tier, updo, lane.raised_region, lane.posterior,
            locks.stem_lanes.at(lane_index) != 0, route, lane.points, sections, cuts, nullptr};
}

Vec3f card_root_underlap(const SourceAnalysis &source, const StructuralGuideView &guide, float mm) {
    const auto root = guide.points.front().position;
    const auto relative = root - source.cranial.head_center;
    const auto &part = source.parting;
    if (guide.stem_routed || relative.z < .52f * source.cranial.skull_radius)
        return {};
    const auto backward = guide.frames.front().frame.tangent * -1.f;
    Vec3f across{};
    float gap{};
    if (part.split()) {
        if (root.x < part.knots.front().x || root.x > part.knots.back().x)
            return {};
        const float signed_gap = part.distance(root);
        gap = std::abs(signed_gap);
        const float side = gap > .12f * mm ? std::copysign(1.f, signed_gap) : -std::copysign(1.f, backward.y);
        across = {0.f, -side, 0.f};
    } else {
        const Vec3f radial{root.x - part.whorl_center.x, root.y - part.whorl_center.y, 0.f};
        gap = length(radial);
        across = gap > .12f * mm ? radial * (-1.f / gap) : unit(Vec3f{backward.x, backward.y, 0.f});
    }
    if (gap > 5.5f * mm || dot(backward, across) < -.22f)
        return {};
    const auto outward = guide.points.front().outward;
    const auto advance = unit(backward + across * .86f);
    const auto tangent = unit(advance - outward * dot(advance, outward));
    return tangent * (std::clamp((gap + 4.6f * mm) / std::max(.60f, dot(tangent, across)), 4.f * mm, 10.5f * mm)) -
           outward * (1.35f * mm);
}

StructuralStation structural_station(const StructuralAnalysis &analysis, const StructuralGuideView &guide,
                                     std::size_t station_index) {
    if (station_index >= guide.points.size())
        throw SolveError(MTG_INTERNAL_ERROR, "Structural station index out of range");
    const auto &p = guide.points[station_index];
    const auto &frame = guide.frames[station_index].frame;
    const auto &braid_map = analysis.flow.braids.section_by_face;
    const auto braid = braid_map.empty() || p.support.face < 0 ? invalid_id : braid_map.at(p.support.face);
    return {p.position, frame.tangent, frame.normal, frame.binormal, p.outward, p.support, braid,
            guide.raised_cuts.empty() ? nullptr : &guide.raised_cuts[station_index]};
}

StructuralSectionProbe probe_structural_section(const StructuralAnalysis &analysis, const StructuralGuideView &guide,
                                                const StructuralStation &st, float lateral_limit, float depth_limit) {
    if (!(lateral_limit > 0.f && std::isfinite(lateral_limit) && depth_limit > 0.f && std::isfinite(depth_limit)))
        throw SolveError(MTG_INTERNAL_ERROR, "Invalid structural section search limit");
    const auto &a = analysis.source;
    const float mm = a.frame.canonical_mm(1);
    const float tolerance = .76f * mm;
    const SurfaceFilter filter{st.sheet_normal, .4f, guide.component};
    const auto front = nearest_exterior_seeded(a, st.pos, tolerance, filter, st.support.face);
    if (!front)
        return {};

    StructuralSectionProbe result;
    auto edge = [&](float sign) {
        float last = 0.f;
        Vec3f previous = front->position;
        FaceId seed = front->ref.face;
        const auto steps = int(std::clamp(std::ceil(lateral_limit / (.72f * mm)), 2.f, 32.f));
        for (int i = 1; i <= steps; ++i) {
            const float offset = sign * lateral_limit * (float(i) / float(steps));
            const auto p = st.pos + st.lateral_axis * offset;
            const auto hit = nearest_exterior_seeded(a, p, tolerance, filter, seed);
            if (!hit || length(hit->position - previous) > 2.3f * tolerance + lateral_limit / float(steps) ||
                crosses_cavity(a, previous, hit->position))
                break;
            const float reached = dot(hit->position - st.pos, st.lateral_axis) * sign;
            if (reached <= last)
                break;
            previous = hit->position;
            seed = hit->ref.face;
            last = std::min(reached, std::abs(offset));
        }
        return last * sign;
    };
    const float low = edge(-1.f), high = edge(1.f);
    if (high - low > .14f * mm)
        result.lateral = Vec2f{low, high};

    // Take the first inward wall. An intervening incompatible exterior face
    // blocks the measurement. A peeled cavity is two-sided and can be the back wall.
    const auto normal = st.outward_normal;
    const float front_offset = dot(front->position - st.pos, normal);
    if (dot(front->normal, normal) < .45f || depth_limit <= .15f * mm)
        return result;
    const auto start = front->position - normal * (.15f * mm);
    const auto ext = ray_cast(a.mesh, a.exterior_bvh, start, normal * -1.f, depth_limit, front->ref.face);
    const auto cavity = ray_cast(a.mesh, a.cavity_barrier_bvh, start, normal * -1.f, depth_limit);
    if (cavity && (!ext || cavity->distance < ext->distance))
        result.depth = Vec2f{dot(cavity->position - st.pos, normal), front_offset};
    else if (ext && a.faces[ext->ref.face].component == guide.component && dot(ext->normal, normal) < -.20f)
        result.depth = Vec2f{dot(ext->position - st.pos, normal), front_offset};
    return result;
}

namespace {
void add_hem_knot(StructuralHem &hem, const SurfaceHit &hit, const StructuralStation &tip, bool join) {
    if (!join)
        hem.runs.push_back({std::uint32_t(hem.knots.size()), 0});
    const auto offset = hit.position - tip.pos;
    hem.knots.push_back({hit.ref, hit.position, dot(offset, tip.lateral_axis), dot(offset, tip.tangent)});
    ++hem.runs.back().count;
}

void classify_hem(StructuralHem &hem, float step) {
    std::size_t substantial_runs = 0;
    float width = 0.f, low = INFINITY, high = -INFINITY;
    for (const auto &run : hem.runs) {
        if (run.count < 2)
            continue;
        ++substantial_runs;
        const auto knots = std::span(hem.knots).subspan(run.first, run.count);
        const auto [left, right] = std::ranges::minmax_element(knots, {}, &StructuralBoundaryKnot::lateral);
        width = std::max(width, right->lateral - left->lateral);
        for (const auto &knot : knots) {
            low = std::min(low, knot.along);
            high = std::max(high, knot.along);
        }
        // The raw knots are kept even when a peak is too small to classify.
        unsigned peaks = 0;
        for (std::size_t i = 1; i + 1 < knots.size(); ++i)
            if (knots[i].along > knots[i - 1].along + .32f * step &&
                knots[i].along > knots[i + 1].along + .32f * step)
                ++peaks;
        if (peaks >= 2) {
            hem.tip = StructuralTip::multi_tip;
            return;
        }
    }
    if (substantial_runs >= 2)
        hem.tip = StructuralTip::multi_tip;
    else if (substantial_runs == 1 && width >= 1.5f * step)
        hem.tip = high - low > .60f * width + step ? StructuralTip::tapered : StructuralTip::blunt;
}
} // namespace

StructuralHem probe_structural_hem(const StructuralAnalysis &analysis, const StructuralGuideView &guide) {
    const auto &a = analysis.source;
    const auto tip = structural_station(analysis, guide, guide.points.size() - 1);
    StructuralHem hem;
    const float step = std::min(a.frame.canonical_mm(1.8f), .028f * a.cranial.skull_radius);
    const SurfaceFilter filter{tip.sheet_normal, .42f, guide.component};
    const float lateral_reach = 5.f * step;
    if (guide.feature == FeatureKind::bang) {
        // Keep the observed aperture runs separate even when their endpoints
        // project close together on the lateral axis.
        for (const auto &run : a.bang_rim.runs) {
            bool join = false;
            for (const auto &knot : std::span(a.bang_rim.knots).subspan(run.first, run.count)) {
                const Vec3f p{knot.x, knot.y, knot.z};
                const auto d = p - tip.pos;
                if (std::abs(dot(d, tip.lateral_axis)) > lateral_reach || std::abs(dot(d, tip.tangent)) > 4.f * step ||
                    std::abs(dot(d, tip.outward_normal)) > 2.f * step) {
                    join = false;
                    continue;
                }
                const auto hit = nearest_exterior_seeded(a, p, .75f * step, filter, tip.support.face);
                if (hit) {
                    add_hem_knot(hem, *hit, tip, join);
                    join = true;
                } else {
                    join = false;
                }
            }
        }
        classify_hem(hem, step);
        if (!hem.knots.empty())
            return hem;
    }

    // Follow contiguous sheet support at transverse offsets until a local
    // axial probe loses it. A trace that simply runs out of integration length
    // inside the scan does not supply terminal evidence.
    bool join = false;
    for (int column = -5; column <= 5; ++column) {
        const auto base = tip.pos + tip.lateral_axis * (float(column) * step);
        std::optional<SurfaceHit> last;
        bool observed_end = false;
        for (int row = -3; row <= 4; ++row) {
            const auto p = base + tip.tangent * (float(row) * step);
            const auto hit = nearest_exterior_seeded(a, p, .80f * step, filter, last ? last->ref.face : tip.support.face);
            if (!hit || (last && (length(hit->position - last->position) > 2.2f * step ||
                                  crosses_cavity(a, last->position, hit->position)))) {
                if (last) {
                    observed_end = row >= -1;
                    break;
                }
                continue;
            }
            last = hit;
        }
        if (observed_end && last) {
            join = join && length(last->position - hem.knots.back().position) <= 2.7f * step &&
                   !crosses_cavity(a, last->position, hem.knots.back().position);
            add_hem_knot(hem, *last, tip, join);
            join = true;
        } else {
            join = false;
        }
    }
    classify_hem(hem, step);
    return hem;
}

} // namespace mtg
#endif
