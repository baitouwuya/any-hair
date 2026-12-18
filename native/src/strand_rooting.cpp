#include <cmath> // INFINITY in groom_internal.hpp

#include "geodesic_internal.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <numeric>
#include <ostream>
#include <unordered_map>

namespace mtg {
using namespace geodesic_detail;

namespace {

// The cranial shell must actually cover the follicle. Use the radial column
// from the fitted head, so slanted scalp normals near a fade cannot borrow
// overhanging hair from an adjacent tier.
struct FollicleSeat {
    SurfaceHit wall;
    Vec3f axis;
    float thickness;
};

std::optional<FollicleSeat> follicle_seat(const SourceAnalysis &a, Vec3f root) {
    const auto axis = unit(root - a.cranial.head_center);
    const float r = a.cranial.skull_radius;
    const float mm = a.frame.canonical_mm(1);
    const float inset = .12f * mm;
    const auto wall = ray_cast(a.mesh, a.exterior_bvh, root - axis * inset, axis, .43f * r);
    if (!wall || dot(wall->normal, axis) < .18f || crosses_cavity(a, root, wall->position))
        return {};
    return FollicleSeat{*wall, axis, std::max(0.f, wall->distance - inset)};
}

// A roof witnesses coverage. A lining can lie between the follicle and the
// roof, so the actual strand path must check the lining independently.
std::optional<FollicleSeat> authored_roof(const SourceAnalysis &a, Vec3f root, Vec3f normal) {
    const float reach = authored_roof_reach * a.cranial.skull_radius;
    const float inset = a.frame.scene_mm(.08f);
    const auto column = [&](Vec3f axis) -> std::optional<FollicleSeat> {
        const auto accept = [&](const std::optional<SurfaceHit> &wall) -> std::optional<FollicleSeat> {
            if (!wall || dot(wall->normal, axis) <= .18f)
                return {};
            const float depth = dot(wall->position - root, axis);
            if (depth < -inset)
                return {};
            auto roof = *wall;
            roof.distance = std::max(0.f, depth);
            return FollicleSeat{roof, axis, roof.distance};
        };
        if (const auto wall = accept(ray_cast(a.mesh, a.exterior_bvh, root - axis * inset, axis, reach + inset)))
            return wall;
        // A back-facing inner wall can be the first hit looking out. Verify
        // the same column from outside before trying a second direction.
        return accept(ray_cast(a.mesh, a.exterior_bvh, root + axis * reach, axis * -1.f, reach + inset));
    };
    if (const auto wall = column(normal))
        return wall;
    const auto radial = unit(root - a.cranial.head_center);
    const float alignment = dot(normal, radial);
    return alignment >= .70f && alignment < .995f ? column(unit(normal + radial)) : std::nullopt;
}

std::optional<SurfaceHit> follicle_footprint(const SourceAnalysis &a, Vec3f root, const ScalpPin *pin = nullptr) {
    const auto axis = unit(root - a.cranial.head_center);
    const float mm = a.frame.canonical_mm(1);
    const float reach = .63f * a.cranial.skull_radius;
    if (a.scalp.is_explicit) {
        if (pin && pin->triangle >= 0) {
            const auto roof = authored_roof(a, root, scalp_normal(a, *pin));
            return roof ? std::optional(roof->wall) : std::nullopt;
        }
        const auto bed = project_explicit_scalp(a.scalp, root, .15f * mm,
            {invalid_id, {}, -1.f, .05f * mm});
        if (!bed)
            return {};
        const auto roof = authored_roof(a, bed->position, scalp_normal(a, bed->pin));
        return roof ? std::optional(roof->wall) : std::nullopt;
    }
    if (auto hit = ray_cast(a.mesh, a.exterior_bvh, root - axis * (.33f * mm), axis, reach))
        return hit;
    // The inset chart can start just past a faceted edge. Check the same
    // column in reverse so an uncovered neighboring column stays empty.
    return ray_cast(a.mesh, a.exterior_bvh, root + axis * (.45f * mm), axis * -1.f, 2.05f * mm);
}

// A fitted skin can sit well inside a thick side lock. Find that roof
// along the follicle column while keeping the face aperture bare.
std::optional<FollicleSeat> head_bed_seat(const SourceAnalysis &a, Vec3f root) {
    if (!a.explicit_head || !a.explicit_head->closed_oriented || aperture_zone(a, root))
        return {};
    const auto axis = unit(root - a.cranial.head_center);
    const float r = a.cranial.skull_radius;
    const float mm = a.frame.canonical_mm(1.f);
    const auto outside = root + axis * (.86f * r);
    const auto roof = ray_cast(a.mesh, a.exterior_bvh, outside, axis * -1.f, .86f * r);
    if (!roof || dot(roof->normal, axis) < .20f)
        return {};
    const auto height = dot(roof->position - root, axis);
    // The roof is a coverage witness. The fiber itself follows the scalp
    // and tests every step against the cavity barrier.
    if (height < 9.f * mm)
        return {};
    return FollicleSeat{*roof, axis, height};
}

bool covered_follicle(const SourceAnalysis &a, Vec3f root) {
    return follicle_footprint(a, root).has_value();
}

std::optional<FollicleSeat> isolated_thin_tier(const SourceAnalysis &a, Vec3f root, SurfaceHit local) {
    // A thin exterior lock well above authored skin is part of the loft,
    // not a short-hair tier sitting against the scalp.
    if (a.scalp.is_explicit && length(local.position - root) > a.frame.scene_mm(authored_loft_min_scene_mm))
        return {};
    const auto head = a.cranial.head_center;
    const float r = a.cranial.skull_radius;
    const float mm = a.frame.canonical_mm(1);
    const auto axis = unit(root - head);
    if (root.z > head.z + .73f * r)
        return {};

    const auto shell_depth = [&](const SurfaceHit &outer, float reach) -> float {
        const auto start = outer.position - outer.normal * (.12f * mm);
        auto inner = ray_cast(a.mesh, a.exterior_bvh, start, outer.normal * -1.f, reach, outer.ref.face);
        const auto lining = ray_cast(a.mesh, a.cavity_barrier_bvh, start, outer.normal * -1.f, reach);
        if (lining && (!inner || lining->distance < inner->distance))
            inner = lining;
        return inner && dot(inner->normal, outer.normal) < -.43f ? inner->distance + .12f * mm : 0.f;
    };

    // A grazing column can strike the closing lip instead of the sidewall.
    // Confirm a break above it and paired walls in a nearby lower column.
    if (axis.z < .55f && local.normal.z > .52f && dot(local.normal, axis) < .24f) {
        const float radius = length(local.position - head);
        const auto at = [&](float rise) {
            const auto ray = unit(axis + Vec3f{0, 0, rise});
            return ray_cast(a.mesh, a.exterior_bvh, head + ray * (radius + .16f * r), ray * -1.f, .31f * r);
        };
        const auto above = at(.085f);
        const auto above_far = at(.155f);
        if (!above || !above_far) {
            for (float dip : {.075f, .135f, .22f}) {
                const auto below = unit(axis - Vec3f{0, 0, dip});
                const auto outer = at(-dip);
                if (!outer || dot(outer->normal, below) < .30f || length(local.position - outer->position) > .28f * r)
                    continue;
                const float thickness = shell_depth(*outer, 6.25f * mm);
                if (thickness > 0.f)
                    return FollicleSeat{*outer, below, std::min(thickness, 4.1f * mm)};
            }
        }
    }

    // Measure near the shell. The fitted scalp may be much farther inboard
    // on one side of the head, and an oblique ray overstates thickness there.
    if (const auto outer = ray_cast(a.mesh, a.exterior_bvh,
                                    local.position + axis * (6.7f * mm), axis * -1.f, 7.4f * mm);
        outer && dot(outer->normal, axis) > .27f)
        local = *outer;
    if (dot(local.normal, axis) < .24f)
        return {};
    const float thickness = shell_depth(local, 4.35f * mm);
    if (thickness == 0.f)
        return {};
    const auto component = a.faces[local.ref.face].component;
    const float radius = length(local.position - head);
    for (float rise : {.13f, .25f, .39f, .53f}) {
        const auto ray = unit(axis + Vec3f{0, 0, rise});
        const auto wall = ray_cast(a.mesh, a.exterior_bvh, head + ray * (radius + .33f * r), ray * -1.f, .62f * r);
        if (!wall || a.faces[wall->ref.face].component != component)
            return FollicleSeat{local, axis, std::min(thickness, 4.1f * mm)};
    }
    return {};
}

// For a thick cover, fill against its outer layer when the whole radial
// column belongs to the same shell. A thin inner hit always caps the height.
FollicleSeat visible_seat(const SourceAnalysis &a, Vec3f root, FollicleSeat inner) {
    const float mm = a.frame.canonical_mm(1);
    const float r = a.cranial.skull_radius;
    if (inner.thickness < 4.2f * mm)
        return inner;
    const auto relative = root - a.cranial.head_center;
    const float reach = .80f * r;
    const auto from_outside = [&](Vec3f axis) -> std::optional<FollicleSeat> {
        const auto outer = ray_cast(a.mesh, a.exterior_bvh, root + axis * reach, axis * -1.f, reach);
        if (!outer || dot(outer->normal, axis) < .22f ||
            a.faces[outer->ref.face].component != a.faces[inner.wall.ref.face].component ||
            crosses_cavity(a, root, outer->position))
            return {};
        return FollicleSeat{*outer, axis, reach - outer->distance};
    };
    // The scalp is inset along an ellipsoid, while the authored cap may be
    // steep. Use the direction of its exposed wall for seam fill.
    if (relative.x < -.51f * r && std::abs(relative.y) < .64f * r && relative.z < .65f * r) {
        if (const auto rear = from_outside({-1, 0, 0}))
            return *rear;
    } else if (relative.z > .53f * r) {
        if (const auto top = from_outside({0, 0, 1}); top && top->thickness < .37f * r)
            return *top;
    }
    const auto outer = from_outside(inner.axis);
    return outer && outer->thickness > inner.thickness ? *outer : inner;
}

struct FollicleGrid {
    float inverse;
    std::unordered_map<Cell, std::vector<Vec3f>, CellHash> points;

    explicit FollicleGrid(float spacing) : inverse(1.f / spacing) {}

    bool clear(Vec3f p, float spacing) const {
        const auto c = cell_at(p, inverse);
        for (int z = -1; z <= 1; ++z)
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x) {
                    const auto it = points.find({c.x + x, c.y + y, c.z + z});
                    if (it != points.end())
                        for (const auto q : it->second)
                            if (dot(p - q, p - q) < spacing * spacing)
                                return false;
                }
        return true;
    }

    void add(Vec3f p) { points[cell_at(p, inverse)].push_back(p); }
};

struct UndercoatMatch {
    ScalpPin pin;
    FollicleSeat seat;
    std::uint32_t id;
    float priority;
    bool sparse;
    bool surface_seed{};
    bool head_bed{};
    bool authored_loft{};
};

// A recessed source witness sometimes sits alongside the scalp chart. A
// short oblique fiber can meet that witness without following a distant roof.
bool grow_recessed_bed(const SourceAnalysis &a, const SolveOptions &o, const UndercoatMatch &match,
                      float variation, RootedFiber &fiber) {
    const auto root = scalp_pin_position(a.scalp, match.pin);
    const auto &wall = match.seat.wall;
    const float mm = a.frame.canonical_mm(1);
    const auto end = wall.position - wall.normal * (std::lerp(.06f, .27f, variation) * mm);
    const auto distance = length(end - root) / mm;
    if (distance < 3.4f || distance > 12.f || !scalp_approach_supported(a, root, end))
        return false;
    const auto n = scalp_normal(a, match.pin);
    const auto &ref = wall.ref;
    fiber.gather = 2;
    const float radius = o.root_radius_mm * mm;
    fiber.points.clear();
    for (float u : {0.f, .18f, .36f, 1.f}) {
        const auto point = mix(root, end, u);
        if (u > 0.f && ((a.explicit_head && !explicit_head_clear(a, point, 0.f)) ||
            open_barrier_crossed(a, fiber.points.back().sample.position, point)))
            return false;
        fiber.points.push_back({{point, unit(mix(n, wall.normal, u)), ref},
                                u < 1.f ? radius : o.tip_radius_mm * mm, .55f, 0.f});
    }
    // Lay the remaining shaft along the measured wall. The oblique scalp
    // approach alone reaches the patch as a dot and leaves a visible seam.
    if (match.seat.thickness >= 4.2f * mm) {
        const auto component = a.faces[wall.ref.face].component;
        const auto visible_tip = o.tip_radius_mm * mm;
        const auto target = std::lerp(12.f, 22.f, variation) * mm;
        float exterior_length = length(fiber.points.back().sample.position - fiber.points[2].sample.position);
        for (unsigned j = 0; j < 8 && exterior_length < target; ++j) {
            const auto last = fiber.points.back().sample;
            const auto prior = fiber.points[fiber.points.size() - 2].sample.position;
            const auto before = last.position - prior;
            const auto advance = unit(before);
            const auto tangent = unit(advance - last.outward * dot(advance, last.outward));
            const SurfaceFilter filter{last.outward, .45f, component};
            bool extended = false;
            for (float stride : {4.3f, 3.2f, 2.35f}) {
                for (float bend : {.56f, .25f, .88f}) {
                    const auto aim = last.position + unit(mix(advance, tangent, bend)) * (stride * mm);
                    const auto seat = nearest_exterior(a, aim, 1.65f * mm, filter);
                    if (!seat)
                        continue;
                    const auto point = seat->position + seat->normal * (.12f * mm);
                    const auto step = point - last.position;
                    const float chord = length(step);
                    if (chord < 2.02f * mm || chord > 6.25f * mm || dot(advance, unit(step)) < .868f ||
                        crosses_part(a, last.position, point) || crosses_cavity(a, last.position, point) ||
                        !source_span_supported(a, last.position, point, 1.85f * mm, component) ||
                        (a.explicit_head && (!explicit_head_clear(a, point, 0.f) || !explicit_head_clear(a, mix(last.position, point, .5f), 0.f))))
                        continue;
                    fiber.points.back().radius = radius;
                    fiber.points.push_back({{point, seat->normal, seat->ref}, visible_tip, .55f, 0.f});
                    exterior_length += chord;
                    extended = true;
                    break;
                }
                if (extended)
                    break;
            }
            if (!extended)
                break;
        }
    }
    return true;
}

// A sparse patch on the shell needs a stroke through its actual surface
// witness. Start the follicle upstream so its rise and exterior tangent agree.
std::optional<ScalpPin> grow_wall_fill(const SourceAnalysis &a, const FlowAndFeatures &f,
                                      const SolveOptions &o, const UndercoatMatch &match,
                                      float variation, RootedFiber &fiber) {
    const float mm = a.frame.canonical_mm(1), r = a.cranial.skull_radius;
    const auto wall = match.seat.wall;
    const auto from_head = wall.position - a.cranial.head_center;
    const bool rear = from_head.x < -.61f * r && std::abs(from_head.y) < .52f * r;
    const bool thin = match.seat.thickness < 4.2f * mm;
    if ((thin && !match.surface_seed) || (!rear && from_head.z < .66f * r))
        return {};
    const auto project = [](Vec3f dir, Vec3f normal) { return unit(dir - normal * dot(dir, normal)); };
    auto tangent = project(f.flow[wall.ref.face].tangent_axis, wall.normal);
    const auto drift = rear ? project({-.24f, -.45f * from_head.y / r, -1.f}, wall.normal) :
        scalp_flow(a, wall.position, wall.normal);
    if (dot(tangent, drift) < 0.f)
        tangent = tangent * -1.f;
    tangent = unit(mix(drift, tangent, rear ? .28f : .58f));
    if (length(tangent) < .5f)
        return {};
    const auto comp = a.faces[wall.ref.face].component;
    const SurfaceFilter filter{{}, -1.f, comp};
    const auto seat = wall.position - wall.normal * (.38f * mm);
    const auto &source_pin = match.pin;
    const auto source_root = scalp_pin_position(a.scalp, source_pin);
    const auto depth = match.seat.thickness;
    const auto radius = o.root_radius_mm * mm;
    const auto allowed = [&](Vec3f from, Vec3f to) {
        return !crosses_cavity(a, from, to) && !crosses_part(a, from, to) && !open_barrier_crossed(a, from, to) &&
            (!a.explicit_head || (explicit_head_clear(a, to, 0.f) && explicit_head_clear(a, mix(from, to, .5f), 0.f)));
    };
    auto &path = fiber.points;
    const auto fair = [&](Vec3f next) {
        if (path.size() < 2)
            return true;
        const auto back = path.back().sample.position;
        const auto v = back - path[path.size() - 2].sample.position, w = next - back;
        const float chord = length(w);
        const float mean = .5f * (length(v) + chord) / mm;
        return chord >= 2.012f * mm && chord <= 25.98f * mm &&
            dot(unit(v), unit(w)) > std::cos(std::min(.69f, .088f * mean));
    };
    for (float pullback : {1.20f, 1.65f, .78f, .42f, 0.f}) {
        const auto upstream = region_pin(a, source_root - tangent * std::min(.23f * r, depth * pullback), .12f * r, {}, &source_pin);
        if (!upstream)
            continue;
        const auto root = scalp_pin_position(a.scalp, *upstream);
        const auto root_seat = follicle_seat(a, root);
        if (!allowed(root, seat))
            continue;
        if (match.surface_seed) {
            if (!covered_follicle(a, root) || !scalp_approach_supported(a, root, seat) ||
                (!thin && root_seat && root_seat->thickness < 4.2f * mm))
                continue;
        } else if (!root_seat || root_seat->thickness < 4.2f * mm ||
                   a.faces[root_seat->wall.ref.face].component != comp) {
            continue;
        }
        const auto delta = seat - root;
        const float gap = length(delta);
        if (gap < 5.f * mm || gap > .57f * r)
            continue;
        const auto normal = scalp_normal(a, *upstream);
        const auto initial = match.surface_seed ? unit(unit(delta) * .82f + normal * .18f) :
            unit(unit(delta) * .48f + normal * .52f);
        const auto first = initial * (.43f * gap), second = tangent * (.37f * gap);
        const unsigned controls = std::clamp(unsigned(std::ceil(gap / (6.2f * mm))), 2u, 7u);
        path.clear();
        path.push_back({{root, normal, wall.ref}, radius, .55f, 0.f});
        for (unsigned j = 1; j <= controls; ++j) {
            const float t = float(j) / controls, v = 1.f - t;
            const auto pos = root + delta * (t * t * (3.f - 2.f * t)) + (first * v - second * t) * (3.f * v * t);
            if (!allowed(path.back().sample.position, pos) || !fair(pos))
                break;
            path.push_back({{pos, unit(mix(normal, wall.normal, t)), wall.ref}, radius, .55f, 0.f});
        }
        if (path.size() != controls + 1)
            continue;
        fiber.gather = controls;
        auto heading = tangent;
        const float step = thin ? 2.85f * mm : (5.f + .8f * variation) * mm;
        const unsigned limit = thin ? 2u : rear ? unsigned(std::ceil(1.40f * r / step)) : 7u;
        for (unsigned j = 0; j < limit; ++j) {
            const auto &last = path.back().sample;
            const auto predicted = last.position + heading * step;
            auto hit = nearest_exterior(a, predicted, 2.9f * mm, filter);
            if (rear && heading.z < -.32f && predicted.z > a.cranial.head_center.z - 1.50f * r) {
                const auto front = Vec3f{a.cranial.head_center.x - 1.92f * r, predicted.y, predicted.z};
                const auto rear_wall = ray_cast(a.mesh, a.exterior_bvh, front, {1, 0, 0}, .77f * r);
                if (rear_wall && a.faces[rear_wall->ref.face].component == comp &&
                    length(rear_wall->position - predicted) < 3.1f * mm && rear_wall->normal.x < -.42f)
                    hit = rear_wall;
            }
            if (!hit || dot(hit->normal, last.outward) < .68f)
                break;
            const auto pos = hit->position - hit->normal * (.38f * mm);
            if (!fair(pos) || !allowed(last.position, pos) || !source_span_supported(a, last.position, pos, 2.6f * mm, comp))
                break;
            path.push_back({{pos, hit->normal, hit->ref}, radius, .55f, 0.f});
            heading = project(heading, hit->normal);
        }
        if (path.size() <= controls + 1)
            continue;
        for (unsigned j = controls; j < path.size(); ++j) {
            const auto t = float(j - controls) / float(path.size() - controls - 1);
            path[j].radius = std::lerp(radius, o.tip_radius_mm * mm, t * t);
        }
        return upstream;
    }
    return {};
}

// Continue down the outside of a continuous rear wall. A direct line from
// the scalp to a distal curtain would cut through the cavity. Keep the
// existing covered takeoff and certify each new segment along the shell.
void extend_rear_undercoat(const SourceAnalysis &a, Vec3f root, RootedFiber &fiber) {
    const float mm = a.frame.canonical_mm(1), r = a.cranial.skull_radius;
    const auto hc = a.cranial.head_center;
    const auto from_head = root - hc;
    if (from_head.x > -.51f * r || std::abs(from_head.y) > .58f * r)
        return;
    const auto root_seat = follicle_seat(a, root);
    if (!root_seat || root_seat->thickness < 4.2f * mm)
        return;
    auto &path = fiber.points;
    const float tip_radius = path.back().radius;
    const float base = path[fiber.gather].radius;
    const auto initial = path[fiber.gather].sample.position.z;
    const auto component = a.faces[path.back().sample.support.face].component;
    const SurfaceFilter filter{{}, -1.f, component};
    const std::array<float, 3> strides{5.6f, 4.3f, 3.1f};
    while (path.size() < 46) {
        const auto last = path.back().sample;
        const auto previous = path[path.size() - 2].sample.position;
        const auto delta = last.position - previous;
        const auto direction = unit(delta);
        if (last.position.x > hc.x - .78f * r || last.position.z < hc.z - 1.32f * r ||
            initial - last.position.z > 1.88f * r || direction.z > -.37f)
            break;
        bool extended = false;
        for (float stride : strides) {
            const float z = last.position.z - stride * mm;
            const float advance = (last.position.z - z) / -direction.z;
            const float along = direction.y * advance;
            const std::array y_steps{0.f, .30f * along, .65f * along, along,
                                     along + .8f * mm, along - .8f * mm, along + 1.65f * mm, along - 1.65f * mm};
            for (float lateral : y_steps) {
                const float y = last.position.y + lateral;
                const auto origin = Vec3f{hc.x - 2.03f * r, y, z};
                const auto wall = ray_cast(a.mesh, a.exterior_bvh, origin, {1, 0, 0}, 1.18f * r);
                if (!wall || wall->normal.x > -.32f || a.faces[wall->ref.face].component != component)
                    continue;
                // Allow a small outward seat when the shell and liner touch.
                for (float offset : {-.26f, .22f, .48f}) {
                    const auto point = wall->position + wall->normal * (offset * mm);
                    const auto step = point - last.position;
                    const float span = length(step) / mm;
                    if (span < 2.015f || span > 13.f ||
                        dot(direction, unit(step)) < std::cos(std::min(.68f, .088f * .5f * (span + length(delta) / mm))) ||
                        crosses_cavity(a, last.position, point) || !source_span_supported(a, last.position, point, 2.45f * mm, component))
                        continue;
                    if (a.explicit_head && !explicit_head_clear(a, point, 0.f))
                        continue;
                    path.back().radius = base;
                    path.push_back({{point, wall->normal, wall->ref}, tip_radius, .55f, 0.f});
                    extended = true;
                    break;
                }
                if (extended)
                    break;
            }
            if (extended)
                break;
        }
        if (!extended)
            break;
    }
}

bool grow_conformal_undercoat(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &o,
                             ScalpPin pin, const FollicleSeat &start, float variation, RootedFiber &fiber) {
    const float mm = a.frame.canonical_mm(1);
    const auto root = scalp_pin_position(a.scalp, pin);
    const auto n = scalp_normal(a, pin);
    const auto component = a.faces[start.wall.ref.face].component;
    const bool thin = start.thickness < 4.2f * mm;
    const auto p = root - a.cranial.head_center;
    const float r = a.cranial.skull_radius;
    const bool rear = p.x < -.58f * r && std::abs(p.y) < .64f * r;
    auto drift = scalp_flow(a, root, n);
    if (rear) {
        // Under the rear canopy follow the cap toward the nape.
        const Vec3f down{-.27f, -.34f * p.y / r, -1.f};
        drift = unit(down - n * dot(down, n));
    }
    auto heading = f.flow[start.wall.ref.face].tangent_axis;
    heading = unit(heading - n * dot(n, heading));
    if (dot(heading, drift) < 0.f)
        heading = heading * -1.f;
    const float follow = rear ? .28f : .60f;
    heading = unit(mix(drift, heading, follow) + cross(n, drift) * ((variation - .5f) * .40f));
    if (length(heading) < .5f)
        return false;

    const float spacing = (thin ? 2.65f : 3.9f) * mm;
    const float reach = thin ? 7.95f * mm : (rear ? std::lerp(.46f, .80f, variation) * r :
        std::min(42.f * mm, std::max(19.f * mm, start.thickness * std::lerp(1.5f, 2.2f, variation))));
    const unsigned steps = std::max(3u, unsigned(std::floor(reach / spacing)));
    auto &out = fiber.points;
    out.clear();
    out.push_back({{root, n, start.wall.ref}, o.root_radius_mm * mm, .55f, 0.f});
    fiber.gather = 2;
    Vec3f scalp_point = root;
    FollicleSeat prior = start;
    const auto valid_step = [&](Vec3f from, Vec3f to) {
        return !crosses_cavity(a, from, to) && !open_barrier_crossed(a, from, to) &&
            (!a.explicit_head || (explicit_head_clear(a, to, 0.f) && explicit_head_clear(a, mix(from, to, .5f), 0.f)));
    };
    const auto fair_step = [&](Vec3f next) {
        if (out.size() < 2)
            return true;
        const auto p = out.back().sample.position;
        const auto in = p - out[out.size() - 2].sample.position, step = next - p;
        const float mean = .5f * (length(in) + length(step)) / mm;
        const float max_turn = std::min(.68f, .089f * mean);
        return dot(unit(in), unit(step)) >= std::cos(max_turn);
    };
    for (unsigned j = 1; j <= steps; ++j) {
        const auto next_pin = region_pin(a, scalp_point + heading * spacing, spacing, {}, &pin);
        if (!next_pin)
            break;
        const auto next = scalp_pin_position(a.scalp, *next_pin);
        auto seat = follicle_seat(a, next);
        if (seat)
            *seat = visible_seat(a, next, *seat);
        const auto middle = region_pin(a, mix(scalp_point, next, .5f), spacing, {}, &pin);
        const auto mid_seat = middle ? follicle_seat(a, scalp_pin_position(a.scalp, *middle)) : std::nullopt;
        if (!seat || !mid_seat || a.faces[seat->wall.ref.face].component != component ||
            a.faces[mid_seat->wall.ref.face].component != component ||
            std::abs(seat->thickness - prior.thickness) > (thin ? 1.75f : 7.0f) * mm ||
            (thin && seat->thickness > 5.0f * mm))
            break;
        const float depth = (1.f - std::exp(-float(j) * (thin ? .92f : .78f))) * std::lerp(.94f, 1.f, variation);
        const float cap = thin ? std::min(seat->thickness, start.thickness) : seat->thickness;
        const auto point = next + seat->axis * (std::max(0.f, cap - .18f * mm) * depth);
        const auto back = out.back().sample.position;
        const float chord = length(point - back);
        if (chord < (j > fiber.gather ? 2.015f : .65f) * mm || chord > 25.95f * mm ||
            !valid_step(back, point) || crosses_part(a, scalp_point, next))
            break;
        if (!fair_step(point))
            break;
        out.push_back({{point, seat->wall.normal, seat->wall.ref}, o.root_radius_mm * mm, .55f, 0.f});
        scalp_point = next;
        prior = *seat;
        const auto normal = scalp_normal(a, *next_pin);
        heading = unit(heading - normal * dot(heading, normal));
    }
    // The fitted scalp ends at the nape. Continue short, already seated
    // rear fill on its own measured wall to cover the foot of the seam.
    if (rear && !thin && out.size() >= 4) {
        const SurfaceFilter filter{{}, -1.f, component};
        while (out.size() <= steps + 2) {
            const auto &last = out.back().sample;
            const auto incoming = unit(last.position - out[out.size() - 2].sample.position);
            const auto predicted = last.position + incoming * spacing;
            const auto wall = nearest_exterior(a, predicted, 3.6f * mm, filter);
            if (!wall || dot(wall->normal, last.outward) < .60f)
                break;
            const auto point = wall->position - wall->normal * std::lerp(.22f, .70f, variation) * mm;
            const auto delta = point - last.position;
            const float chord = length(delta);
            if (chord < 2.014f * mm || chord > 7.f * mm || !fair_step(point) ||
                !valid_step(last.position, point) || !source_span_supported(a, last.position, point, 3.6f * mm, component))
                break;
            out.push_back({{point, wall->normal, wall->ref}, o.root_radius_mm * mm, .55f, 0.f});
        }
    }
    if (out.size() < 4)
        return false;
    for (std::size_t j = fiber.gather; j < out.size(); ++j) {
        const float u = float(j - fiber.gather) / float(out.size() - 1 - fiber.gather);
        out[j].radius = mm * std::lerp(o.root_radius_mm * (thin ? .66f : .94f), o.tip_radius_mm, u * u);
    }
    return true;
}

bool grow_head_bed(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &o,
                   const UndercoatMatch &match, float phase, RootedFiber &fiber) {
    const float mm = a.frame.canonical_mm(1.f);
    const auto &head = *a.explicit_head;
    auto root = scalp_pin_position(a.scalp, match.pin);
    const auto component = a.faces[match.seat.wall.ref.face].component;
    auto normal = scalp_normal(a, match.pin);
    const auto drift = scalp_flow(a, root, normal);
    auto flow = unit(tangent(f.flow[match.seat.wall.ref.face].tangent_axis, normal));
    if (dot(flow, drift) < 0.f)
        flow = flow * -1.f;
    auto direction = unit(mix(drift, flow, .55f) + cross(normal, drift) * ((phase - .5f) * .30f));
    if (length(direction) < .5f)
        return false;
    auto &points = fiber.points;
    points.clear();
    points.push_back({{root, normal, match.seat.wall.ref}, o.root_radius_mm * mm, .50f, 0.f});
    fiber.gather = 2;
    const float step = std::lerp(3.2f, 4.2f, phase) * mm;
    const auto stages = unsigned(std::lerp(13.f, 19.f, phase));
    for (unsigned j = 1; j <= stages; ++j) {
        const auto predicted = root + direction * step;
        const auto next = region_pin(a, predicted, step, {}, &match.pin);
        auto target = next ? scalp_pin_position(a.scalp, *next) : root;
        auto next_normal = next ? scalp_normal(a, *next) : normal;
        if (dot(target - root, direction) < .6f * step) {
            // The chart's rim limits attachment, not the shaft. Follow the
            // neighboring head surface while source roof support continues.
            const auto hit = ray_cast(head.mesh, head.bvh, predicted + normal * (4.f * mm),
                                      normal * -1.f, 10.f * mm);
            if (!hit || dot(hit->normal, normal) < .65f)
                break;
            next_normal = hit->normal;
            target = hit->position + next_normal * ((o.root_radius_mm + 1.f) * mm);
        }
        const auto seat = head_bed_seat(a, target);
        if (!seat || crosses_part(a, root, target))
            break;
        if (a.faces[seat->wall.ref.face].component != component &&
            dot(seat->wall.normal, match.seat.wall.normal) < .55f)
            break;
        normal = next_normal;
        const auto rise = std::min(.28f * seat->thickness, std::lerp(6.f, 14.f, phase) * mm) * smooth(float(j) / 7.f);
        const auto point = target + seat->axis * rise;
        const auto previous = points.back().sample.position;
        const auto chord = length(point - previous);
        if (chord < 2.015f * mm || chord > 7.5f * mm || crosses_cavity(a, previous, point) ||
            open_barrier_crossed(a, previous, point) ||
            !explicit_head_clear(a, point, o.root_radius_mm * mm) ||
            !explicit_head_clear(a, mix(previous, point, .5f), o.root_radius_mm * mm))
            break;
        if (points.size() > 1 &&
            dot(unit(previous - points[points.size() - 2].sample.position), unit(point - previous)) < .79f)
            break;
        points.push_back({{point, normal, seat->wall.ref}, o.root_radius_mm * mm, .50f, 0.f});
        direction = unit(tangent(direction, normal));
        root = target;
    }
    if (points.size() < 6)
        return false;
    for (std::size_t j = 1; j < points.size(); ++j) {
        const float u = float(j) / float(points.size() - 1);
        points[j].radius = std::lerp(o.root_radius_mm, o.tip_radius_mm, u * u) * mm;
    }
    return true;
}

// Grow an inner layer from the scalp in the measured direction of the canopy.
// Roof and lining rays bound the available depth independently at each step.
// The chart is used here as a guide for this short layer; other shafts still
// follow the source hair exterior and can leave the selected root region.
float authored_loft_room(const SourceAnalysis &a, Vec3f scalp, const FollicleSeat &roof, float radius) {
    const float mm = a.frame.canonical_mm(1.f);
    const float eps = .08f * mm;
    float ceiling = roof.thickness;
    if (ceiling > eps) {
        const auto liner = ray_cast(a.mesh, a.cavity_barrier_bvh, scalp + roof.axis * eps, roof.axis, ceiling - eps);
        if (liner)
            ceiling = std::min(ceiling, liner->distance + eps);
    }
    return ceiling - std::max(2.f * radius, .55f * mm);
}

bool grow_authored_loft(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &o,
                        const UndercoatMatch &match, float phase, RootedFiber &fiber) {
    const float mm = a.frame.canonical_mm(1.f);
    const float spacing = std::lerp(3.1f, 4.4f, phase) * mm;
    const float radius = o.root_radius_mm * mm;
    const float launch_lift = std::max(a.frame.scene_mm(2.6f), 1.85f * radius);
    auto pin = match.pin;
    auto root = scalp_pin_position(a.scalp, pin);
    if (authored_loft_room(a, root, match.seat, radius) < launch_lift)
        return false;
    auto normal = scalp_normal(a, pin);
    const auto drift = scalp_flow(a, root, normal);
    auto flow = unit(tangent(f.flow[match.seat.wall.ref.face].tangent_axis, normal));
    if (dot(flow, drift) < 0.f)
        flow = flow * -1.f;
    auto direction = unit(mix(drift, flow, .55f) + cross(normal, drift) * ((phase - .5f) * .34f));
    if (length(direction) < .5f)
        return false;

    auto &points = fiber.points;
    points.clear();
    points.push_back({{root, normal, match.seat.wall.ref}, radius, .50f, 0.f});
    fiber.gather = 2;
    const auto component = a.faces[match.seat.wall.ref.face].component;
    const unsigned steps = unsigned(std::lerp(10.f, 17.f, phase));
    float height = 0.f;
    for (unsigned j = 1; j <= steps; ++j) {
        const auto next = region_pin(a, root + direction * spacing, spacing, {}, &pin);
        if (!next)
            break;
        const auto target = scalp_pin_position(a.scalp, *next);
        const auto next_normal = scalp_normal(a, *next);
        if (dot(target - root, direction) < .65f * spacing || aperture_zone(a, target) ||
            crosses_part(a, root, target))
            break;
        const auto roof = authored_roof(a, target, next_normal);
        if (!roof || (a.faces[roof->wall.ref.face].component != component &&
                      dot(roof->wall.normal, match.seat.wall.normal) < .55f))
            break;
        // Measure the roof and lining on the same axis used to lift the
        // strand. Roof depth alone would place it through a cavity liner.
        const auto axis = roof->axis;
        const float room = authored_loft_room(a, target, *roof, radius);
        if (room < launch_lift)
            break;
        const float loft = std::min(room * std::lerp(.28f, .64f, phase), 6.f * spacing);
        const float desired = std::lerp(launch_lift, std::max(launch_lift, loft), smooth(float(j - 1) / 8.f));
        const float next_height = std::min(room, std::clamp(desired, height - .38f * spacing, height + launch_lift));
        const auto point = target + axis * next_height;
        const auto previous = points.back().sample.position;
        const float chord = length(point - previous);
        if (chord < 2.015f * mm || chord > 2.1f * spacing || crosses_cavity(a, previous, point) ||
            open_barrier_crossed(a, previous, point) ||
            (a.explicit_head && (!explicit_head_clear(a, point, radius) ||
                (j > 1 && !explicit_head_clear(a, mix(previous, point, .5f), radius)))))
            break;
        if (j > 1 && dot(unit(previous - points[points.size() - 2].sample.position), unit(point - previous)) < .78f)
            break;
        points.push_back({{point, next_normal, roof->wall.ref}, radius, .50f, 0.f});
        auto local_flow = unit(tangent(f.flow[roof->wall.ref.face].tangent_axis, next_normal));
        if (dot(local_flow, direction) < 0.f)
            local_flow = local_flow * -1.f;
        direction = unit(mix(tangent(direction, next_normal), local_flow, .20f));
        if (length(direction) < .5f)
            break;
        height = next_height;
        root = target;
        pin = *next;
    }
    if (points.size() < 6)
        return false;
    for (std::size_t j = 1; j < points.size(); ++j) {
        const float u = float(j) / float(points.size() - 1);
        points[j].radius = std::lerp(o.root_radius_mm, o.tip_radius_mm, u * u) * mm;
    }
    return true;
}

// Sample scalp area, order candidates by measured canopy coverage, then match
// the best spaced follicles to that footprint. The sample stream and the tie
// order are independent of the worker count.
using CoverageCounts = std::unordered_map<CoverageCell, unsigned, CoverageCellHash>;

ComponentId coverage_island(const SourceAnalysis &a, const ScalpPin &pin) {
    return a.scalp.is_explicit ? a.scalp.face_binding[pin.triangle].island : invalid_id;
}

unsigned local_density(const CoverageCounts &counts, CoverageCell key, unsigned center_weight = 1) {
    unsigned density = 0;
    const auto cell = key.cell;
    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) {
                key.cell = {cell.x + x, cell.y + y, cell.z + z};
                if (const auto found = counts.find(key); found != counts.end())
                    density += found->second * (x || y || z ? 1u : center_weight);
            }
    return density;
}

std::vector<UndercoatMatch> undercoat_matches(const SourceAnalysis &a, const SolveOptions &o,
                                             const CoverageCounts &canopy,
                                             const CoverageCounts &head_coverage,
                                             const CoverageCounts &root_coverage,
                                             float coverage_pitch) {
    const auto &scalp = a.scalp;
    std::vector<double> area;
    double total = 0.;
    for (const auto &tri : scalp.mesh.triangles) {
        const auto x = scalp.mesh.vertices[tri[0]], y = scalp.mesh.vertices[tri[1]], z = scalp.mesh.vertices[tri[2]];
        total += length(cross(y - x, z - x));
        area.push_back(total);
    }
    const auto count = std::min(80000u, o.render_budget() * 2u);
    std::vector<std::optional<UndercoatMatch>> slots(count);
    const float r = a.cranial.skull_radius;
    const float mm = a.frame.canonical_mm(1);
    const float authored_loft_min_depth = a.frame.scene_mm(authored_loft_min_scene_mm);
    parallel_ranges(count, o.thread_count, 256, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            const auto seed = hash32(o.seed ^ (std::uint32_t(i) + 0xb8e6a951u));
            const auto face = std::min<std::size_t>(scalp.mesh.triangles.size() - 1,
                std::size_t(std::lower_bound(area.begin(), area.end(), total * (i + random01(seed)) / count) - area.begin()));
            const float t = std::sqrt(random01(seed + 1)), u = random01(seed + 2);
            const auto tri = scalp.mesh.triangles[face];
            const Vec3f w{1.f - t, t * u, t * (1.f - u)};
            const auto v0 = scalp.vertex_uv[tri[0]], v1 = scalp.vertex_uv[tri[1]], v2 = scalp.vertex_uv[tri[2]];
            ScalpPin pin{ScalpFaceId(face), w, {v0.x*w.x + v1.x*w.y + v2.x*w.z, v0.y*w.x + v1.y*w.y + v2.y*w.z}};
            if (scalp.is_explicit) {
                const auto sampled = scalp_pin_position(scalp, pin);
                const auto checked = region_pin(a, sampled, a.frame.scene_mm(.10f), {}, &pin);
                if (!checked)
                    continue;
                pin = *checked;
            }
            const auto root = scalp_pin_position(scalp, pin);
            const auto q = root - a.cranial.head_center;
            if (q.z < -.24f * r || aperture_zone(a, root))
                continue;
            if (scalp.is_explicit) {
                const auto roof = authored_roof(a, root, scalp_normal(a, pin));
                if (!roof)
                    continue;
                if (roof->thickness > authored_loft_min_depth) {
                    const auto component = a.faces[roof->wall.ref.face].component;
                    const auto roots = local_density(root_coverage,
                        {cell_at(root, 1.f / coverage_pitch), component, coverage_island(a, pin)});
                    const float priority = 1.f / std::sqrt(1.f + float(roots));
                    slots[i] = UndercoatMatch{pin, *roof, seed, priority, roots == 0, false, false, true};
                    continue;
                }
            }
            auto seat = follicle_seat(a, root);
            const auto deep = head_bed_seat(a, root);
            const bool head_bed = deep && (deep->thickness > .28f * r ||
                (q.z > .50f * r && !on_part(a, root)));
            if (head_bed)
                seat = deep;
            else if (seat)
                *seat = visible_seat(a, root, *seat);
            if (!seat || seat->thickness < .25f * mm)
                continue;
            const auto component = a.faces[seat->wall.ref.face].component;
            const auto density = local_density(canopy, {cell_at(seat->wall.position, 1.f / coverage_pitch), component}, 3);
            const float rear = smooth((-q.x / r - .43f) / .40f) * smooth(1.f - std::abs(q.y) / (.65f * r));
            const float crown = smooth((q.z / r - .40f) / .42f);
            const float thin = seat->thickness < 4.2f * mm ? .24f : 0.f;
            if (!head_bed && rear + crown + thin <= .03f)
                continue;
            const float part_relief = (a.parting.split() && q.z > .55f * r) ?
                smooth(1.f - std::abs(a.parting.distance(seat->wall.position)) / (.23f * r)) : 0.f;
            const bool sparse = density < 4;
            float priority = (rear * 1.28f + crown * .48f + part_relief * .32f + thin) / std::sqrt(1.f + density);
            if (head_bed) {
                const auto shafts = local_density(head_coverage, {cell_at(seat->axis * r, 1.f / coverage_pitch), component});
                priority = (1.f + .6f * smooth((seat->thickness / r - .38f) / .25f)) /
                    std::sqrt(1.f + .12f * shafts);
            }
            slots[i] = UndercoatMatch{pin, *seat, seed, priority, sparse, false, head_bed};
        }
    });
    std::vector<UndercoatMatch> matches;
    for (auto &slot : slots)
        if (slot)
            matches.push_back(*slot);
    const auto &samples = a.exterior_cloud.samples;
    std::vector<std::optional<UndercoatMatch>> measured(samples.size());
    parallel_ranges(samples.size(), o.thread_count, 256, [&](auto first, auto last) {
        for (auto i = first; i < last; ++i) {
            const auto &sample = samples[i];
            const auto q = sample.position - a.cranial.head_center;
            const float part_dist = a.parting.split() ? std::abs(a.parting.distance(sample.position)) : std::abs(q.y);
            if (q.z < .66f * r || q.z > 1.38f * r || part_dist > .38f * r ||
                std::hypot(q.x, q.y) > .96f * r || dot(sample.normal, unit(q)) < .43f || aperture_zone(a, sample.position))
                continue;
            const auto component = a.faces[sample.ref.face].component;
            const auto density = local_density(canopy, {cell_at(sample.position, 1.f / coverage_pitch), component}, 3);
            const auto pin = region_pin(a, sample.position, .30f * r, sample.normal);
            if (!pin)
                continue;
            const auto root = scalp_pin_position(scalp, *pin);
            const auto thickness = length(sample.position - root);
            if (thickness < 2.7f * mm || thickness > 16.f * mm ||
                !covered_follicle(a, root) || crosses_cavity(a, root, sample.position))
                continue;
            const auto radial = unit(root - a.cranial.head_center);
            const auto direct = follicle_seat(a, root);
            if (direct && length(direct->wall.position - sample.position) < 5.5f * mm)
                continue; // The ordinary footprint sampler already sees this wall.
            const auto seed = hash32(o.seed ^ (std::uint32_t(i) + 0xc815de37u));
            const SurfaceHit wall{sample.ref, sample.position, sample.normal, thickness};
            const float priority = (.95f - .53f * std::clamp(part_dist / (.40f * r), 0.f, 1.f)) /
                std::sqrt(2.f + density);
            measured[i] = UndercoatMatch{*pin, {wall, radial, thickness}, seed, priority, true, true};
        }
    });
    // A narrow recess can fall between the globally spaced source samples.
    // Refine each underrepresented wall tile in its own tangent plane, then
    // project back to the same sheet and verify the new follicle column.
    std::unordered_map<ComponentId, FollicleGrid> wall_tiles;
    for (const auto &candidate : measured) {
        if (!candidate)
            continue;
        const auto match = *candidate;
        matches.push_back(match);
        const auto &wall = match.seat.wall;
        if (match.priority < .21f)
            continue;
        const auto component = a.faces[wall.ref.face].component;
        auto &tiles = wall_tiles.try_emplace(component, 2.2f * mm).first->second;
        if (!tiles.clear(wall.position, 1.9f * mm))
            continue;
        tiles.add(wall.position);
        const SurfaceFilter filter{wall.normal, .65f, component};
        const auto u = unit(cross(wall.normal, Vec3f{0.f, 1.f, 0.f}));
        const auto v = unit(cross(wall.normal, u));
        for (unsigned j = 0; j < 18; ++j) {
            const auto seed = hash32(match.id ^ (0x36fb9a61u + j));
            const float turn = (float(j) + random01(seed) * .65f) * 2.3999632f;
            const float spread = std::sqrt((float(j) + .5f) / 18.f) * (3.8f * mm);
            const auto probe = wall.position + (u * std::cos(turn) + v * std::sin(turn)) * spread;
            auto hit = nearest_exterior(a, probe, 1.6f * mm, filter);
            if (!hit || crosses_cavity(a, wall.position, hit->position) || crosses_part(a, wall.position, hit->position))
                continue;
            const auto pin = region_pin(a, hit->position, .22f * r, hit->normal);
            if (!pin)
                continue;
            const auto root = scalp_pin_position(scalp, *pin);
            const auto thickness = length(hit->position - root);
            if (thickness < 2.7f * mm || thickness > 16.f * mm || !covered_follicle(a, root) ||
                !scalp_approach_supported(a, root, hit->position) || crosses_cavity(a, root, hit->position))
                continue;
            const auto axis = unit(root - a.cranial.head_center);
            matches.push_back({*pin, {*hit, axis, thickness}, seed, match.priority * .98f, true, true});
        }
    }
    std::stable_sort(matches.begin(), matches.end(), [](const auto &x, const auto &y) { return x.priority > y.priority; });
    return matches;
}
} // namespace

namespace {
using RootClock = std::chrono::steady_clock;
struct RootDiagnostics {
    std::uint32_t footprint_ray_misses{}, thin_tier_regrowth_failures{}, head_bed_curves{};
    std::uint32_t authored_loft_curves{}, authored_loft_guides{}, guides_before_clearance{};
    std::uint32_t authored_shell_curves{}, authored_shell_guides{};
    double streams_ms{}, footprint_ms{}, refill_ms{};
};
thread_local RootDiagnostics root_diagnostics;

double root_elapsed(RootClock::time_point start) {
    return std::chrono::duration<double, std::milli>(RootClock::now() - start).count();
}
} // namespace

void append_root_stats(std::ostream &json, const SourceAnalysis &a) {
    json << ",\"footprint_ray_miss_rejections\":" << root_diagnostics.footprint_ray_misses
         << ",\"thin_tier_regrowth_rejections\":" << root_diagnostics.thin_tier_regrowth_failures
         << ",\"root_streams_ms\":" << root_diagnostics.streams_ms
         << ",\"root_footprint_ms\":" << root_diagnostics.footprint_ms
         << ",\"root_refill_ms\":" << root_diagnostics.refill_ms;
    if (a.explicit_head)
        json << ",\"head_bed_curves\":" << root_diagnostics.head_bed_curves;
    if (a.scalp.is_explicit)
        json << ",\"explicit_scalp_loft_curves_before_clearance\":" << root_diagnostics.authored_loft_curves
             << ",\"explicit_scalp_loft_guides_before_clearance\":" << root_diagnostics.authored_loft_guides
             << ",\"explicit_scalp_guides_before_clearance\":" << root_diagnostics.guides_before_clearance
             << ",\"explicit_scalp_shell_curves_before_clearance\":" << root_diagnostics.authored_shell_curves
             << ",\"explicit_scalp_shell_guides_before_clearance\":" << root_diagnostics.authored_shell_guides;
}

std::optional<SurfaceHit> card_follicle_footprint(const SourceAnalysis &a, Vec3f scalp_point) {
    return follicle_footprint(a, scalp_point);
}

namespace {
struct Batch {
    std::vector<DraftCurve> curves;
    std::vector<DraftPoint> points;
};

// A transplant can change the number and spacing of controls, and a donor
// may already have a follicle, shoulder and feathered tip. Transfer only the
// recipient's unbound profile, matching gather..tip to the whole input arc.
void restore_exterior_profile(std::span<const DraftPoint> input, RootedFiber &fiber) {
    auto path = std::span(fiber.points);
    const auto arc_length = [](std::span<const DraftPoint> points) {
        float total = 0.f;
        for (std::size_t j = 1; j < points.size(); ++j)
            total += length(points[j].sample.position - points[j - 1].sample.position);
        return total;
    };
    const auto exterior = path.subspan(fiber.gather);
    const float source_length = arc_length(input), target_length = arc_length(exterior);
    for (auto &p : path.first(fiber.gather + 1)) {
        p.radius = input.front().radius;
        p.volume_depth = input.front().volume_depth;
    }
    float distance = 0.f, lo = 0.f, hi = 0.f;
    std::size_t right = 0;
    for (std::size_t j = 1; j + 1 < exterior.size(); ++j) {
        distance += length(exterior[j].sample.position - exterior[j - 1].sample.position);
        const float u = target_length > 0.f ? distance / target_length : float(j) / float(exterior.size() - 1);
        const float at = u * source_length;
        while (right + 1 < input.size() && hi <= at) {
            lo = hi;
            ++right;
            hi += length(input[right].sample.position - input[right - 1].sample.position);
        }
        const auto &a = input[right ? right - 1 : 0], &b = input[right];
        const float t = hi > lo ? std::clamp((at - lo) / (hi - lo), 0.f, 1.f) : 1.f;
        exterior[j].radius = std::lerp(a.radius, b.radius, t);
        exterior[j].volume_depth = std::lerp(a.volume_depth, b.volume_depth, t);
    }
    exterior.back().radius = input.back().radius;
    exterior.back().volume_depth = input.back().volume_depth;
}

void fit_root_masters(const SourceAnalysis &a, const FlowAndFeatures &f, const GeodesicField &g,
                      const SolveOptions &o, const GroomDraft &d, const ExteriorLaneLimits &limits,
                      std::size_t bridge_offset, const std::vector<std::vector<std::size_t>> &lanes,
                      std::vector<MasterStream> &streams) {
    const std::size_t n_streams = streams.size();

    // Pass 1: try the primary candidate c0 on its existing d.scalp_routes[i] in parallel.
    // Streams that succeed never need a shallow fallback scalp_route().
    std::vector<std::uint8_t> done(n_streams, 0u);
    std::vector<std::uint8_t> c0_state(n_streams, 0u); // 0=not_tried, 1=rep_failed, 2=r1_failed_have_ext
    std::vector<std::vector<DraftPoint>> c0_ext(n_streams);
    parallel_ranges(n_streams, o.thread_count, 16, [&](std::size_t first, std::size_t last) {
        std::vector<DraftPoint> exterior;
        for (auto i = first; i < last; ++i) {
            if (lanes[i].empty()) {
                done[i] = 1u;
                continue;
            }
            if (i >= bridge_offset)
                continue;
            auto &stream = streams[i];
            const auto index = lanes[i][0];
            const auto &candidate = d.curves[index];
            const auto input = std::span(d.points).subspan(candidate.points.first, candidate.points.count);
            const auto profile = fiber_profile(a, f, candidate, input);
            stream.routed_channel.reset();
            if (!repair_stream(a, input, candidate, limits, profile, exterior)) {
                c0_state[i] = 1u;
                continue;
            }
            auto pin = root_on_route(a, d.scalp_routes[i], exterior, candidate, profile, stream.fiber);
            if (pin) {
                compact_fiber(a, o, profile, stream.fiber);
                stream.curve = candidate;
                stream.curve.kind = CurveKind::macro_guide;
                stream.curve.pin = *pin;
                stream.curve.scalp_gather_end = stream.fiber.gather;
                stream.curve.authored_shell_entry = stream.fiber.authored_shell_entry;
                stream.exterior = std::move(exterior);
                bind_fiber(a, o, stream.curve, stream.fiber, gather_fraction(stream.fiber));
                done[i] = 1u;
            } else {
                c0_state[i] = 2u;
                c0_ext[i] = std::move(exterior);
            }
        }
    });

    // Collect unresolved stream indices & deterministic Tree-DP scalp_route cache requests.
    std::vector<std::size_t> pending_streams;
    pending_streams.reserve(n_streams);
    std::vector<std::pair<FaceId, std::uint8_t>> sr_requests;
    sr_requests.reserve(n_streams * 2);
    for (std::size_t i = 0; i < n_streams; ++i) {
        if (done[i])
            continue;
        pending_streams.push_back(i);
        const bool is_bridge = i >= bridge_offset;
        for (std::size_t pos = 0; pos < lanes[i].size(); ++pos) {
            if (pos == 0 && c0_state[i] == 1u)
                continue;
            const auto index = lanes[i][pos];
            const auto &candidate = d.curves[index];
            if (is_bridge && candidate.pin.triangle >= 0)
                continue;
            const auto input = std::span(d.points).subspan(candidate.points.first, candidate.points.count);
            const auto profile = fiber_profile(a, f, candidate, input);
            const FaceId face = (pos == 0 && c0_state[i] == 2u && !c0_ext[i].empty())
                ? c0_ext[i].front().sample.support.face
                : (!input.empty() ? input.front().sample.support.face : -1);
            if (face >= 0) {
                const std::uint8_t mode = static_cast<std::uint8_t>((profile.stem ? 2u : 0u) | (is_bridge ? 0u : 1u));
                sr_requests.emplace_back(face, mode);
            }
        }
    }

    ScalpRouteTreeCache sr_cache;
    sr_cache.build(a, g, o, sr_requests);

    // Pass 2: finish all unresolved streams in exact original candidate priority order using sr_cache.
    parallel_ranges(pending_streams.size(), o.thread_count, 8, [&](std::size_t first, std::size_t last) {
        std::vector<DraftPoint> exterior;
        for (auto pi = first; pi < last; ++pi) {
            const auto i = pending_streams[pi];
            auto &stream = streams[i];
            for (std::size_t pos = 0; pos < lanes[i].size(); ++pos) {
                if (pos == 0 && c0_state[i] == 1u)
                    continue;
                const auto index = lanes[i][pos];
                const auto &candidate = d.curves[index];
                const auto input = std::span(d.points).subspan(candidate.points.first, candidate.points.count);
                const auto profile = fiber_profile(a, f, candidate, input);
                stream.routed_channel.reset();

                std::optional<ScalpPin> pin;
                if (pos == 0 && c0_state[i] == 2u) {
                    exterior = std::move(c0_ext[i]);
                } else {
                    if (!repair_stream(a, input, candidate, limits, profile, exterior))
                        continue;
                    ScalpRoute fallback;
                    if (i >= bridge_offset && candidate.pin.triangle < 0)
                        fallback = sr_cache.query(a, g, exterior.front().sample, profile.stem, false);
                    const auto &route = i < bridge_offset ? d.scalp_routes[i] : fallback;
                    pin = root_on_route(a, route, exterior, candidate, profile, stream.fiber);
                    if (pin)
                        compact_fiber(a, o, profile, stream.fiber);
                }
                if (!pin && i < bridge_offset) {
                    auto fallback = sr_cache.query(a, g, exterior.front().sample, profile.stem, true);
                    pin = root_on_route(a, fallback, exterior, candidate, profile, stream.fiber);
                    if (pin)
                        compact_fiber(a, o, profile, stream.fiber);
                    if (pin)
                        stream.routed_channel = std::move(fallback);
                }
                if (!pin)
                    continue;
                stream.curve = candidate;
                stream.curve.kind = CurveKind::macro_guide;
                stream.curve.pin = *pin;
                stream.curve.scalp_gather_end = stream.fiber.gather;
                stream.curve.authored_shell_entry = stream.fiber.authored_shell_entry;
                stream.exterior = exterior;
                bind_fiber(a, o, stream.curve, stream.fiber, gather_fraction(stream.fiber));
                break;
            }
        }
    });
    graft_distal_streams(a, f, o, d, limits, lanes, streams);
    // The original candidate spans still refer to d until arena compaction.
    for (auto &stream : streams) {
        if (!stream.grafted)
            continue;
        const auto span = stream.curve.points;
        restore_exterior_profile(std::span(d.points).subspan(span.first, span.count), stream.fiber);
        bind_fiber(a, o, stream.curve, stream.fiber, gather_fraction(stream.fiber));
    }
}

template <class StreamIndex>
void compact_exterior_candidates(GroomDraft &draft, const std::vector<MasterStream> &streams,
                                 const StreamIndex &stream_of) {
    // Masters already own their spans. Render fitting only reads candidates
    // on live routes, and crown repair may have replaced other spans in place.
    const auto render = std::span(draft.curves).subspan(draft.guide_curve_count);
    const auto live = [&](const DraftCurve &curve) { return !streams[stream_of(curve)].exterior.empty(); };
    std::size_t live_points = 0;
    for (const auto &curve : render)
        if (live(curve))
            live_points += curve.points.count;
    if (live_points == 0) {
        std::vector<DraftPoint>().swap(draft.points);
        return;
    }
    // Only pay for moving the arena when the dead space is substantial.
    if (live_points > draft.points.size() - draft.points.size() / 4)
        return;
    std::vector<DraftCurve *> ordered;
    ordered.reserve(render.size());
    for (auto &curve : render)
        if (live(curve))
            ordered.push_back(&curve);
    // Crown replacements were appended, so curve order is not span order.
    std::sort(ordered.begin(), ordered.end(), [](const auto *a, const auto *b) {
        return a->points.first < b->points.first;
    });
    std::size_t write = 0;
    for (auto *curve : ordered) {
        const auto span = curve->points;
        if (write != span.first)
            std::move(draft.points.begin() + span.first, draft.points.begin() + span.first + span.count,
                      draft.points.begin() + write);
        curve->points.first = std::uint32_t(write);
        write += span.count;
    }
    draft.points.resize(write);
    draft.points.shrink_to_fit();
}

constexpr std::size_t batch_size = 256;

struct BatchFitStats {
    unsigned ray_misses{}, thin_tier_failures{};
    double total_ms{}, footprint_ms{};
};

bool validate_follicle(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &o,
                       DraftCurve &curve, RootedFiber &fiber, RootedFiber &short_fiber, BatchFitStats &stats) {
    const auto root = fiber.points.front().sample.position;
    const auto cover = follicle_footprint(a, root, &curve.pin);
    if (!cover) {
        ++stats.ray_misses;
        return false;
    }
    const auto thin = isolated_thin_tier(a, root, *cover);
    if (!thin)
        return true;
    if (!grow_conformal_undercoat(a, f, o, curve.pin, *thin, curve.density_key, short_fiber)) {
        ++stats.thin_tier_failures;
        return false;
    }
    curve.kind = CurveKind::conformal_undercoat;
    curve.layer = MTG_LAYER_UNDERCOAT;
    curve.thin_tier = true;
    curve.stem_routed = false;
    curve.plume_width_axis = {};
    curve.braid_bundle = curve.updo_region = invalid_id;
    curve.source_component = curve.attachment_component = a.faces[thin->wall.ref.face].component;
    curve.feature = f.feature_by_face[thin->wall.ref.face];
    curve.scalp_gather_end = short_fiber.gather;
    curve.authored_shell_entry = 0;
    std::swap(fiber, short_fiber);
    return true;
}

template <class StreamIndex>
void fit_render_batches(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &o,
                        const GroomDraft &d, const ExteriorLaneLimits &limits, std::size_t n,
                        std::size_t bridge_offset, const std::vector<MasterStream> &streams,
                        const StreamIndex &stream_of, std::vector<Batch> &batches) {
    std::vector<BatchFitStats> stats(batches.size());
    const auto fit_start = RootClock::now();
    parallel_ranges(batches.size(), o.thread_count, 1, [&](std::size_t begin, std::size_t end) {
        std::vector<DraftPoint> exterior;
        // Time groups of independent validations, not individual follicles. Keep
        // the scratch bounded and emit in the original candidate order.
        struct Pending {
            DraftCurve curve;
            RootedFiber fiber;
            bool accepted;
        };
        std::array<Pending, 16> pending;
        RootedFiber short_fiber;
        for (auto batch = begin; batch < end; ++batch) {
            auto &b = batches[batch];
            auto &batch_stats = stats[batch];
            const auto batch_start = RootClock::now();
            const auto first = d.guide_curve_count + batch * batch_size;
            const auto last = std::min(first + batch_size, n);
            std::size_t ready = 0;
            const auto flush = [&] {
                auto group = std::span(pending).first(ready);
                const auto footprint_start = RootClock::now();
                for (auto &item : group)
                    item.accepted = validate_follicle(a, f, o, item.curve, item.fiber, short_fiber, batch_stats);
                batch_stats.footprint_ms += root_elapsed(footprint_start);
                for (auto &[curve, fiber, accepted] : group) {
                    if (!accepted)
                        continue;
                    const auto &binding = streams[curve.guide_curve_index].fiber;
                    bind_fiber(a, o, curve, fiber, curve.thin_tier ? gather_fraction(fiber) : binding.points[binding.gather].stream_u);
                    if (b.curves.empty()) {
                        const auto initial = std::min(std::size_t(32), last - first);
                        b.curves.reserve(initial);
                        b.points.reserve(initial * fiber.points.size());
                    }
                    curve.points = {std::uint32_t(b.points.size()), std::uint32_t(fiber.points.size())};
                    b.points.insert(b.points.end(), fiber.points.begin(), fiber.points.end());
                    b.curves.push_back(curve);
                }
                ready = 0;
            };
            // Failed launches and discarded thin-tier spans stay in scratch.
            // Reserve persistent storage only when a route produces a fiber.
            for (auto i = first; i < last; ++i) {
                auto &curve = pending[ready].curve;
                auto &fiber = pending[ready].fiber;
                curve = d.curves[i];
                const auto stream_id = stream_of(curve);
                const auto &stream = streams[stream_id];
                if (stream.exterior.empty())
                    continue;
                const auto input = std::span(d.points).subspan(curve.points.first, curve.points.count);
                const auto profile = fiber_profile(a, f, curve, input);
                const ScalpRoute empty;
                const auto &route = stream.routed_channel ? *stream.routed_channel :
                    stream_id < bridge_offset ? d.scalp_routes[stream_id] : empty;
                std::optional<ScalpPin> pin;
                if (repair_stream(a, input, curve, limits, profile, exterior))
                    pin = root_on_route(a, route, exterior, curve, profile, fiber);
                if (pin)
                    compact_fiber(a, o, profile, fiber);
                const bool transplant = !pin;
                if (transplant) {
                    exterior = stream.exterior;
                    // root_on_route uses the leading gauge for scalp lift.
                    exterior.front().radius = input.front().radius;
                    const float offset = (curve.flyaway_key - .5f) * a.frame.canonical_mm(profile.stem ? .65f : 1.2f);
                    for (std::size_t j = 0; j < exterior.size(); ++j) {
                        auto &p = exterior[j];
                        const auto along = stream.exterior[std::min(j + 1, exterior.size() - 1)].sample.position -
                            stream.exterior[j ? j - 1 : 0].sample.position;
                        p.sample.position = p.sample.position + unit(cross(p.sample.outward, along)) * offset;
                        p.volume_depth = input.front().volume_depth;
                    }
                    pin = root_on_route(a, route, exterior, curve, profile, fiber);
                    if (pin)
                        compact_fiber(a, o, profile, fiber);
                }
                if (!pin && offset_rooted_master(a, stream.fiber, curve, profile, input.front().radius,
                                                 input.front().volume_depth, fiber))
                    pin = stream.curve.pin;
                if (!pin && stream.grafted) {
                    fiber = stream.fiber;
                    pin = stream.curve.pin;
                }
                if (!pin)
                    continue;
                if (profile.stem && !fiber.authored_shell_entry && has_sharp_joint(fiber.points))
                    rebuild_stem_offsets(a, stream.fiber, profile, fiber, curve.plume_width_axis);
                if (transplant)
                    restore_exterior_profile(input, fiber);
                if (a.scalp.is_explicit && a.scalp.face_binding[pin->triangle].island !=
                    a.scalp.face_binding[stream.curve.pin.triangle].island)
                    continue;
                curve.pin = *pin;
                curve.scalp_gather_end = fiber.gather;
                curve.authored_shell_entry = fiber.authored_shell_entry;
                curve.guide_curve_index = LockId(stream_id);
                if (++ready == pending.size())
                    flush();
            }
            if (ready)
                flush();
            batch_stats.total_ms = root_elapsed(batch_start);
        }
    });
    double work_ms = 0., footprint_work_ms = 0.;
    for (const auto &batch : stats) {
        root_diagnostics.footprint_ray_misses += batch.ray_misses;
        root_diagnostics.thin_tier_regrowth_failures += batch.thin_tier_failures;
        work_ms += batch.total_ms;
        footprint_work_ms += batch.footprint_ms;
    }
    // Attribute the shared parallel stage by measured worker time.
    if (work_ms > 0.)
        root_diagnostics.footprint_ms = root_elapsed(fit_start) * (footprint_work_ms / work_ms);
}

struct RootDomain {
    ComponentId component, island;
    LockId lock;
    bool operator==(const RootDomain &) const = default;
};
struct RootDomainHash {
    std::size_t operator()(const RootDomain &d) const noexcept {
        return hash32(std::uint32_t(d.component) ^ hash32(std::uint32_t(d.island)) ^
                      hash32(std::uint32_t(d.lock) ^ 0x9e3779b9u));
    }
};

void compact_batch_points(Batch &batch) {
    // Thinning is stable and the accepted spans were appended in curve order.
    // Move forward into the holes, then return substantially unused capacity.
    std::size_t write = 0;
    for (auto &curve : batch.curves) {
        const auto span = curve.points;
        if (write != span.first)
            std::move(batch.points.begin() + span.first, batch.points.begin() + span.first + span.count,
                      batch.points.begin() + write);
        curve.points.first = std::uint32_t(write);
        write += span.count;
    }
    batch.points.resize(write);
    if (!write)
        std::vector<DraftPoint>().swap(batch.points);
    else if (write < batch.points.capacity() - batch.points.capacity() / 4)
        batch.points.shrink_to_fit();
}

void select_and_refill_roots(const SourceAnalysis &a, const FlowAndFeatures &f, const SolveOptions &o, float mm,
                             std::size_t viable, std::size_t budget, const Batch &undercoat,
                             std::vector<Batch> &batches) {
    using LayerCounts = std::array<std::size_t, MTG_LAYER_HALO + 1>;
    LayerCounts available{}, layer_kept{};
    for (const auto &batch : batches)
        for (const auto &curve : batch.curves)
            ++available[curve.layer];
    layer_kept[MTG_LAYER_UNDERCOAT] = undercoat.curves.size();
    const auto selected = std::min(viable, budget - undercoat.curves.size());
    // These are soft floors. They use the live mix and keep some budget open
    // for a depleted inner or outer layer when its roots can still be placed.
    const auto inner_goal = std::min(budget / 4, std::max(budget / 8,
        undercoat.curves.size() + (viable ? std::size_t(std::uint64_t(selected) * available[MTG_LAYER_UNDERCOAT] / viable) : 0)));
    const auto canopy_goal = std::min(budget * 2 / 5, std::max(budget * 3 / 10,
        viable ? std::size_t(std::uint64_t(selected) * available[MTG_LAYER_CANOPY] / viable) : 0));
    const auto needs_layer = [&](std::int32_t layer) {
        switch (layer) {
        case MTG_LAYER_UNDERCOAT: return layer_kept[layer] < inner_goal;
        case MTG_LAYER_CANOPY: return layer_kept[layer] < canopy_goal;
        default: return false;
        }
    };
    if (selected < viable) {
        struct Candidate {
            std::size_t batch, curve;
            std::uint32_t key;
        };
        std::vector<Candidate> candidates;
        candidates.reserve(viable);
        for (std::size_t i = 0; i < batches.size(); ++i)
            for (std::size_t j = 0; j < batches[i].curves.size(); ++j)
                candidates.push_back({i, j, hash32(std::uint32_t(candidates.size()) ^ o.seed)});
        const auto curve_of = [&](std::size_t i) -> const DraftCurve & {
            const auto [b, c, key] = candidates[i];
            return batches[b].curves[c];
        };
        const float separation = .52f * mm;
        FollicleGrid roots(separation);
        for (const auto &c : undercoat.curves)
            roots.add(undercoat.points[c.points.first].sample.position);
        std::vector<std::size_t> order(viable);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](auto x, auto y) { return candidates[x].key < candidates[y].key; });
        std::vector<bool> kept(viable);
        std::size_t kept_count = 0;
        const auto keep = [&](std::size_t i, float min_spacing) {
            const auto &curve = curve_of(i);
            const auto root = batches[candidates[i].batch].points[curve.points.first].sample.position;
            if (min_spacing > 0.f && !roots.clear(root, min_spacing))
                return false;
            if (min_spacing > 0.f)
                roots.add(root);
            kept[i] = true;
            ++kept_count;
            ++layer_kept[curve.layer];
            return true;
        };
        // Give each surviving lock/island a chance before a high-density
        // neighbor takes its slots. Narrow accents get the first choices.
        const auto domain_of = [&](const DraftCurve &curve) {
            return RootDomain{curve.source_component, coverage_island(a, curve.pin), curve.lock_id};
        };
        const auto narrow = [&](const DraftCurve &curve) {
            if (curve.feature < 0)
                return false;
            const auto type = kind(f, curve.feature);
            return type == FeatureKind::thin_wisp || type == FeatureKind::bang || type == FeatureKind::cheek_petal;
        };
        std::unordered_map<RootDomain, bool, RootDomainHash> domains;
        std::vector<std::size_t> unspaced;
        for (const bool accent : {true, false})
            for (const auto i : order) {
                if (kept_count == selected)
                    break;
                const auto &curve = curve_of(i);
                if (narrow(curve) != accent)
                    continue;
                auto [it, inserted] = domains.try_emplace(domain_of(curve), false);
                if (inserted)
                    unspaced.push_back(i);
                if (!it->second)
                    it->second = keep(i, separation);
            }
        // Let an overlapping rare lock use the tighter refill spacing once
        // before spending the remaining slots on already represented locks.
        for (const auto i : unspaced) {
            if (kept_count == selected)
                break;
            auto &represented = domains.find(domain_of(curve_of(i)))->second;
            if (!represented)
                represented = keep(i, .30f * mm);
        }
        for (const auto i : order) {
            if (kept_count == selected)
                break;
            if (!kept[i] && needs_layer(curve_of(i).layer))
                keep(i, separation);
        }
        for (const auto i : order) {
            if (kept_count == selected)
                break;
            if (!kept[i])
                keep(i, separation);
        }
        // As before, when spacing cannot fill the budget, retain additional
        // authored streams. Give unrepresented domains and layers priority.
        for (const auto i : unspaced) {
            if (kept_count == selected)
                break;
            if (!domains.find(domain_of(curve_of(i)))->second)
                keep(i, 0.f);
        }
        for (const auto i : order) {
            if (kept_count == selected)
                break;
            if (!kept[i] && needs_layer(curve_of(i).layer))
                keep(i, 0.f);
        }
        const auto remaining = selected - kept_count;
        const auto unkept = viable - kept_count;
        std::size_t row = 0, seen = 0;
        for (auto &batch : batches) {
            std::erase_if(batch.curves, [&](const DraftCurve &) {
                if (kept[row++])
                    return false;
                const auto previous = seen++;
                return std::uint64_t(seen) * remaining / unkept == std::uint64_t(previous) * remaining / unkept;
            });
        }
        parallel_ranges(batches.size(), o.thread_count, 4, [&](auto first, auto last) {
            for (auto i = first; i < last; ++i)
                compact_batch_points(batches[i]);
        });
    } else {
        for (std::size_t layer = 0; layer < available.size(); ++layer)
            layer_kept[layer] += available[layer];
    }
    if (selected + undercoat.curves.size() < budget && selected) {
        // When the footprint rejects more than the oversampling reserve,
        // distribute the remaining slots around viable covered follicles.
        Batch reserve;
        std::vector<std::pair<std::size_t, std::size_t>> donors;
        for (std::size_t i = 0; i < batches.size(); ++i)
            for (std::size_t j = 0; j < batches[i].curves.size(); ++j)
                donors.emplace_back(i, j);
        const auto needed = budget - selected - undercoat.curves.size();
        FollicleGrid occupied(.30f * mm);
        for (const auto &[bi, ci] : donors)
            occupied.add(batches[bi].points[batches[bi].curves[ci].points.first].sample.position);
        for (const auto &curve : undercoat.curves)
            occupied.add(undercoat.points[curve.points.first].sample.position);
        std::vector<DraftPoint> offset;
        const auto try_donor = [&](std::size_t i, unsigned pass) {
            const auto [bi, ci] = donors[i];
            const auto &batch = batches[bi];
            auto curve = batch.curves[ci];
            const auto span = std::span(batch.points).subspan(curve.points.first, curve.points.count);
            const auto original = span.front().sample.position;
            const auto n = scalp_normal(a, curve.pin);
            const auto side = unit(cross(n, std::abs(n.z) < .8f ? Vec3f{0, 0, 1} : Vec3f{0, 1, 0}));
            const auto angle = 2.f * std::numbers::pi_v<float> * random01(o.seed ^ std::uint32_t(i + pass * donors.size()));
            const auto shift = (side * std::cos(angle) + cross(n, side) * std::sin(angle)) * ((.56f + .16f * pass) * mm);
            const auto pin = region_pin(a, original + shift, 1.5f * mm, {}, &curve.pin);
            if (!pin)
                return;
            const auto root = scalp_pin_position(a.scalp, *pin);
            if (!occupied.clear(root, .30f * mm))
                return;
            const auto cover = follicle_footprint(a, root, &*pin);
            if (!cover || (!curve.thin_tier && isolated_thin_tier(a, root, *cover)))
                return;
            offset.assign(span.begin(), span.end());
            bool clear = true;
            for (unsigned j = 0; j <= curve.scalp_gather_end; ++j) {
                const auto fade = 1.f - smooth(float(j) / curve.scalp_gather_end);
                offset[j].sample.position = offset[j].sample.position + (root - original) * fade;
                if (j == 0) {
                    if (a.scalp.is_explicit)
                        offset[j].sample.position = root;
                    continue;
                }
                const auto from = offset[j - 1].sample.position, to = offset[j].sample.position;
                if (j <= curve.authored_shell_entry)
                    continue; // The complete shifted approach is tested below.
                if (length(to - from) < .25f * mm || crosses_cavity(a, from, to) ||
                    open_barrier_crossed(a, from, to) ||
                    (a.explicit_head && !explicit_head_clear(a, to, 0.f))) {
                    clear = false;
                    break;
                }
            }
            if (!clear || (curve.authored_shell_entry && !authored_root_prefix_supported(a, *pin,
                std::span(offset).first(curve.authored_shell_entry + 1))))
                return;
            curve.pin = *pin;
            curve.points = {std::uint32_t(reserve.points.size()), std::uint32_t(offset.size())};
            reserve.points.insert(reserve.points.end(), offset.begin(), offset.end());
            reserve.curves.push_back(curve);
            occupied.add(root);
            ++layer_kept[curve.layer];
        };
        // Give depleted layers first use of the available offsets. Every donor
        // still gets at most one attempt per pass, using its original index.
        std::vector<bool> attempted(donors.size());
        for (unsigned pass = 0; pass < 4 && reserve.curves.size() < needed; ++pass) {
            std::fill(attempted.begin(), attempted.end(), false);
            for (std::size_t i = 0; i < donors.size() && reserve.curves.size() < needed; ++i) {
                const auto [bi, ci] = donors[i];
                if (needs_layer(batches[bi].curves[ci].layer)) {
                    try_donor(i, pass);
                    attempted[i] = true;
                }
            }
            for (std::size_t i = 0; i < donors.size() && reserve.curves.size() < needed; ++i)
                if (!attempted[i])
                    try_donor(i, pass);
        }
        batches.push_back(std::move(reserve));
    }
}

void emit_rooted_groom(const SourceAnalysis &a, GroomDraft &d, std::size_t n,
                       std::span<const std::optional<SurfaceHit>> master_footprints,
                       std::vector<Batch> &batches, std::vector<MasterStream> &streams) {
    d.curves.clear();
    std::vector<bool> used_stream(streams.size());
    std::vector<bool> covered_stream(streams.size());
    for (std::size_t i = 0; i < streams.size(); ++i) {
        if (i >= master_footprints.size()) {
            covered_stream[i] = true;
            continue;
        }
        if (streams[i].exterior.empty() || streams[i].fiber.points.empty() || streams[i].curve.pin.triangle < 0)
            continue;
        const auto root = streams[i].fiber.points.front().sample.position;
        const auto &cover = master_footprints[i];
        covered_stream[i] = cover && !isolated_thin_tier(a, root, *cover);
    }
    std::size_t point_count = 0;
    for (const auto &batch : batches) {
        for (const auto &curve : batch.curves) {
            point_count += curve.points.count;
            const auto id = curve.guide_curve_index;
            if (!covered_stream[id]) {
                auto &stream = streams[id];
                stream.curve = curve;
                stream.curve.kind = CurveKind::macro_guide;
                const auto span = std::span(batch.points).subspan(curve.points.first, curve.points.count);
                stream.fiber.points.assign(span.begin(), span.end());
                stream.fiber.gather = curve.scalp_gather_end;
                stream.fiber.authored_shell_entry = curve.authored_shell_entry;
                covered_stream[id] = true;
            }
            used_stream[id] = true;
        }
    }
    for (std::size_t i = 0; i < streams.size(); ++i)
        if (used_stream[i])
            point_count += streams[i].fiber.points.size();
    if (point_count > INT32_MAX)
        throw SolveError(MTG_LIMIT_EXCEEDED, "Rooted groom exceeds Blender's point domain");
    d.points.reserve(point_count);
    d.curves.reserve(n);
    auto emit = [&](DraftCurve curve, LockId guide, std::span<const DraftPoint> points) {
        if (curve.authored_shell_entry) {
            root_diagnostics.authored_shell_guides += curve.kind == CurveKind::macro_guide;
            root_diagnostics.authored_shell_curves += curve.kind != CurveKind::macro_guide;
        }
        curve.lock_id = curve.guide_curve_index = guide;
        curve.points = {std::uint32_t(d.points.size()), std::uint32_t(points.size())};
        d.points.insert(d.points.end(), points.begin(), points.end());
        d.curves.push_back(curve);
    };
    std::vector<LockId> remap(streams.size(), invalid_id);
    d.guide_curve_count = 0;
    for (std::size_t i = 0; i < streams.size(); ++i) {
        if (!used_stream[i])
            continue;
        const auto id = LockId(d.guide_curve_count++);
        remap[i] = id;
        emit(streams[i].curve, id, streams[i].fiber.points);
    }
    for (auto &batch : batches) {
        for (const auto &curve : batch.curves)
            emit(curve, remap[curve.guide_curve_index], std::span(batch.points).subspan(curve.points.first, curve.points.count));
        batch = Batch{};
    }
    if (!d.guide_curve_count || d.curves.size() == d.guide_curve_count)
        throw SolveError(MTG_NO_GROOM, a.scalp.is_explicit ? "Explicit scalp has insufficient supported roots"
                                                            : "No complete scalp-to-tip streams with cavity clearance");
    group_motion_locks(a, d);
    root_diagnostics.guides_before_clearance = d.guide_curve_count;
}
} // namespace

void root_groom(const SourceAnalysis &a, const FlowAndFeatures &f, const GeodesicField &g,
                const SolveOptions &o, GroomDraft &d) {
    const auto limits = exterior_lane_limits(a);
    const auto n = d.curves.size();
    const auto render_candidates = n - d.guide_curve_count;
    root_diagnostics = {};
    const auto stage = RootClock::now();
    const auto bridge_offset = d.scalp_routes.size();
    auto stream_of = [bridge_offset](const DraftCurve &curve) {
        return curve.kind == CurveKind::crown_bridge ? bridge_offset + std::size_t(curve.guide_curve_index) :
            std::size_t(curve.scalp_route);
    };
    std::vector<MasterStream> streams(bridge_offset + d.guide_curve_count);
    {
        std::vector<std::vector<std::size_t>> lanes(streams.size());
        for (std::size_t i = 0; i < n; ++i)
            lanes[stream_of(d.curves[i])].push_back(i);
        fit_root_masters(a, f, g, o, d, limits, bridge_offset, lanes, streams);
    }
    compact_exterior_candidates(d, streams, stream_of);
    std::vector<Batch> batches((render_candidates + batch_size - 1) / batch_size);
    fit_render_batches(a, f, o, d, limits, n, bridge_offset, streams, stream_of, batches);
    const auto budget = std::size_t(o.render_budget());
    const float mm = a.frame.canonical_mm(1);
    const auto refill_start = RootClock::now();
    root_diagnostics.streams_ms = std::chrono::duration<double, std::milli>(refill_start - stage).count()
                                  - root_diagnostics.footprint_ms;
    d.footprint_rejections = root_diagnostics.footprint_ray_misses + root_diagnostics.thin_tier_regrowth_failures;
    // Masters and accepted batches own their points now. Release replaced
    // crown spans and unused candidate points before coverage and refill.
    std::vector<DraftPoint>().swap(d.points);
    std::vector<ScalpRoute>().swap(d.scalp_routes);
    std::vector<std::uint8_t> live_streams(streams.size());
    std::size_t viable = 0;
    for (const auto &batch : batches) {
        viable += batch.curves.size();
        for (const auto &curve : batch.curves)
            live_streams[curve.guide_curve_index] = 1;
    }

    // Use the same measured lanes for orientation and guide binding. The
    // canopy density is read before allocating any new roots.
    const float coverage_pitch = 2.3f * mm;
    const float guide_pitch = .14f * a.cranial.skull_radius;
    const float inverse_guide = 1.f / guide_pitch;
    CoverageCounts canopy;
    std::unordered_map<Cell, std::vector<std::size_t>, CellHash> near_guides;
    // These indices identify the original masters. Their root positions and
    // pins stay fixed through guide lookup and the emission coverage check.
    // Undercoat appends new masters, and emission replaces pins only afterward.
    std::vector<std::optional<SurfaceHit>> master_footprints(streams.size());
    for (std::size_t i = 0; i < streams.size(); ++i) {
        const auto &stream = streams[i];
        if (stream.exterior.empty())
            continue;
        auto &pts = stream.fiber.points;
        const auto root = pts.front().sample.position;
        auto &cover = master_footprints[i];
        cover = follicle_footprint(a, root, &stream.curve.pin);
        if (!cover)
            continue;
        near_guides[cell_at(root, inverse_guide)].push_back(i);
        if (!live_streams[i])
            continue;
        for (std::size_t j = stream.fiber.gather; j + 1 < pts.size(); ++j) {
            const auto p = pts[j].sample.position, q = pts[j + 1].sample.position;
            if (p.z < a.cranial.head_center.z - .30f * a.cranial.skull_radius)
                continue;
            const auto ns = std::max(1u, unsigned(std::ceil(length(q - p) / coverage_pitch)));
            const auto face = pts[j].sample.support.face;
            const auto component = face >= 0 ? a.faces[face].component : stream.curve.source_component;
            for (unsigned k = 0; k < ns; ++k)
                ++canopy[{cell_at(mix(p, q, float(k) / ns), 1.f / coverage_pitch), component}];
        }
    }
    // Count the shafts along viewing columns over the scalp. At the sides,
    // spatial density at the outer wall alone misses a gap between lock banks.
    CoverageCounts head_coverage;
    if (a.explicit_head && a.explicit_head->closed_oriented) {
        const auto center = a.cranial.head_center;
        const auto r = a.cranial.skull_radius;
        for (const auto &batch : batches)
            for (const auto &curve : batch.curves) {
                const auto path = std::span(batch.points).subspan(curve.points.first, curve.points.count);
                for (unsigned i = curve.scalp_gather_end; i + 1 < path.size(); ++i) {
                    const auto p = path[i].sample.position - center, q = path[i + 1].sample.position - center;
                    if (p.z < -.25f * r || dot(p, p) > 3.7f * r * r)
                        continue;
                    const auto u = unit(p), v = unit(q);
                    const auto steps = std::max(1u, unsigned(std::ceil(length(u - v) * r / coverage_pitch)));
                    const auto face = path[i].sample.support.face;
                    const auto component = face >= 0 ? a.faces[face].component : curve.source_component;
                    for (unsigned k = 0; k < steps; ++k)
                        ++head_coverage[{cell_at(unit(mix(u, v, float(k) / steps)) * r, 1.f / coverage_pitch), component}];
                }
            }
    }
    CoverageCounts root_coverage;
    std::size_t bridged_candidates = 0;
    if (a.scalp.is_explicit)
        for (const auto &batch : batches)
            for (const auto &curve : batch.curves) {
                const auto root = batch.points[curve.points.first].sample.position;
                ++root_coverage[{cell_at(root, 1.f / coverage_pitch), curve.source_component, coverage_island(a, curve.pin)}];
                bridged_candidates += curve.authored_shell_entry != 0;
            }
    auto matches = undercoat_matches(a, o, canopy, head_coverage, root_coverage, coverage_pitch);
    Batch undercoat;
    const float spacing = 1.48f * mm;
    FollicleGrid fill_roots(spacing);
    RootedFiber fiber;
    const bool closed_head = a.explicit_head && a.explicit_head->closed_oriented;
    auto live_guides = a.scalp.is_explicit ? std::count_if(streams.begin(), streams.end(), [](const auto &stream) {
        return !stream.exterior.empty() && !stream.fiber.points.empty();
    }) : 0;
    const auto undercoat_goal = std::max((closed_head || a.scalp.is_explicit) ? std::min(budget / 5u, std::size_t(12800)) :
        std::min(budget / 13u, std::size_t(4600)), budget - std::min(viable, budget));
    // As the measured outer lanes return, reserve less of their budget for
    // the separate inner layer. An unfillable outer slot still permits fill.
    const auto loft_budget = std::size_t(std::lerp(float(undercoat_goal),
        float(std::max(budget / 12u, budget - std::min(viable, budget))),
        float(bridged_candidates) / float(std::max(std::size_t(1), viable))));
    const auto emit_undercoat = [&](const UndercoatMatch &match) {
        if (match.authored_loft && root_diagnostics.authored_loft_curves >= loft_budget)
            return;
        const auto root = scalp_pin_position(a.scalp, match.pin);
        const float separation = match.head_bed ? spacing * .56f :
            match.surface_seed ? spacing * .62f : match.sparse ? spacing * .72f : spacing;
        if (!fill_roots.clear(root, separation))
            return;
        const auto component = a.faces[match.seat.wall.ref.face].component;
        const auto cell = cell_at(root, inverse_guide);
        std::size_t id = streams.size();
        float best = 4.f * guide_pitch;
        const int reach = match.head_bed ? 2 : 1;
        const auto same_island = [&](const DraftCurve &curve) {
            return a.scalp.face_binding[curve.pin.triangle].island == a.scalp.face_binding[match.pin.triangle].island;
        };
        for (int z = -reach; z <= reach; ++z)
            for (int y = -reach; y <= reach; ++y)
                for (int x = -reach; x <= reach; ++x) {
                    const auto found = near_guides.find({cell.x + x, cell.y + y, cell.z + z});
                    if (found == near_guides.end())
                        continue;
                    for (const auto k : found->second) {
                        const auto &guide = streams[k];
                        if (a.scalp.is_explicit && !same_island(guide.curve))
                            continue;
                        const float cost = length(root - guide.fiber.points.front().sample.position) +
                            (guide.curve.source_component == component ? 0.f : .42f * guide_pitch);
                        if (cost < best) {
                            id = k;
                            best = cost;
                        }
                    }
                }
        // A sparse patch needs a local guide of its own. Do not tie its
        // undercoat to a distant guide that steers a different scalp patch.
        const bool make_guide = match.authored_loft && live_guides < o.max_macro_locks &&
                                (id == streams.size() || best > .45f * guide_pitch);
        if (id == streams.size() && !make_guide)
            return;
        const auto variation = random01(match.id);
        std::optional<ScalpPin> pin;
        if (match.authored_loft) {
            if (grow_authored_loft(a, f, o, match, variation, fiber))
                pin = match.pin;
        } else if (match.head_bed) {
            if (grow_head_bed(a, f, o, match, variation, fiber))
                pin = match.pin;
        } else if (match.surface_seed && grow_recessed_bed(a, o, match, variation, fiber)) {
            pin = match.pin;
        } else {
            pin = grow_wall_fill(a, f, o, match, variation, fiber);
        }
        if (pin && !fill_roots.clear(scalp_pin_position(a.scalp, *pin), separation))
            pin.reset();
        if (!pin) {
            if (match.authored_loft || match.head_bed || match.surface_seed ||
                !grow_conformal_undercoat(a, f, o, match.pin, match.seat, variation, fiber))
                return;
            pin = match.pin;
        }
        DraftCurve curve;
        curve.kind = CurveKind::conformal_undercoat;
        curve.layer = MTG_LAYER_UNDERCOAT;
        curve.pin = *pin;
        curve.feature = f.feature_by_face[match.seat.wall.ref.face];
        curve.source_component = curve.attachment_component = component;
        if (make_guide)
            id = streams.size();
        curve.guide_curve_index = LockId(id);
        curve.scalp_gather_end = fiber.gather;
        curve.density_key = random01(match.id + 2);
        curve.flyaway_key = random01(match.id + 3);
        curve.feather_tip = true;
        if (match.seat.thickness >= 4.2f * mm && !match.surface_seed && !match.head_bed && !match.authored_loft)
            extend_rear_undercoat(a, scalp_pin_position(a.scalp, *pin), fiber);
        const float gather_u = make_guide ? gather_fraction(fiber) : streams[id].fiber.points[streams[id].fiber.gather].stream_u;
        bind_fiber(a, o, curve, fiber, gather_u);
        if (make_guide) {
            auto &stream = streams.emplace_back();
            stream.curve = curve;
            stream.curve.kind = CurveKind::macro_guide;
            stream.fiber = fiber;
            near_guides[cell].push_back(id);
            ++live_guides;
        }
        curve.points = {std::uint32_t(undercoat.points.size()), std::uint32_t(fiber.points.size())};
        undercoat.points.insert(undercoat.points.end(), fiber.points.begin(), fiber.points.end());
        undercoat.curves.push_back(curve);
        root_diagnostics.head_bed_curves += match.head_bed;
        root_diagnostics.authored_loft_curves += match.authored_loft;
        root_diagnostics.authored_loft_guides += make_guide;
        fill_roots.add(scalp_pin_position(a.scalp, *pin));
        d.thin_shell_curves += match.seat.thickness < 4.2f * mm;
    };
    // A radial column can overlook a recessed wall. Keep a share of the
    // undercoat for those measured patches before filling the general cap.
    const auto head_bed_budget = undercoat_goal * 3 / 4;
    std::size_t bed_cursor = 0;
    if (closed_head || a.scalp.is_explicit)
        for (; bed_cursor < matches.size() && undercoat.curves.size() < head_bed_budget; ++bed_cursor) {
            const auto &match = matches[bed_cursor];
            if (match.head_bed || match.authored_loft)
                emit_undercoat(match);
        }
    const auto recessed_budget = std::min(undercoat_goal, undercoat.curves.size() + undercoat_goal / 3);
    for (const auto &match : matches) {
        if (undercoat.curves.size() >= recessed_budget)
            break;
        if (match.surface_seed)
            emit_undercoat(match);
    }
    for (std::size_t i = 0; i < matches.size() && undercoat.curves.size() < undercoat_goal; ++i) {
        const auto &match = matches[i];
        if (!match.authored_loft || i >= bed_cursor)
            emit_undercoat(match);
    }
    d.undercoat_curves = std::uint32_t(undercoat.curves.size());

    select_and_refill_roots(a, f, o, mm, viable, budget, undercoat, batches);
    batches.push_back(std::move(undercoat));
    emit_rooted_groom(a, d, n, master_footprints, batches, streams);
    d.rejected_candidate_curves = std::uint32_t(render_candidates - viable);
    // Render candidates include crown additions, but not guides or later refills.
    d.postpass.candidates_synthesized = render_candidates;
    d.postpass.candidates_surviving_rooting = viable;
    root_diagnostics.refill_ms = root_elapsed(refill_start);
}

} // namespace mtg
