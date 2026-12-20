// The source of a unified cell (docs/implementation.md 5.1): its emitters' light, in
// both forms. Emission is only here and in the answers' EMIT; no operator creates
// light.
#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "bolt/unified/ray_part.hpp"

namespace bolt {

    // The measure of a density: per area of the source's surface, or per solid angle at
    // the point it is seen from.
    enum class DensityMeasure { AREA, SOLID_ANGLE };

    // Field part: a right-hand-side vector on one set of the cell, of one arrival
    // class.
    struct SourceVector {
        SetId set;
        // The class by which the light arrives (the solve groups the vectors by it).
        int arrival_class = 0;
        // One colour a unknown of the set.
        std::vector<Colour> values;
    };

    // The source toward a point x: where it is drawn, its radiance, the density of the
    // draw and its measure.
    struct SourceToward {
        // True when a line can reach the source's point (a source with extent: a lamp,
        // even where it radiates nothing, a point behind its face, which gets radiance
        // 0); false only for a source with no extent that no line can meet (a point
        // light, later a directional one); the rest is then the connection's.
        bool reachable = false;
        Vec3 point{}, normal{};
        Colour radiance{};
        Real density = 0.0;
        DensityMeasure measure = DensityMeasure::AREA;
    };

    // What bounds the source, for choosing among sources.
    struct SourceBounds {
        // A box of the cell's frame holding every emitter.
        Vec3 box_lo{}, box_hi{};
        // The emitters' normals lie within the angle of this cosine about cone_axis
        // (-1: any).
        Vec3 cone_axis{};
        Real cone_cosine = -1.0;
        // The power emitted, a channel each.
        Colour power{};
    };

    // A part of a source whose lines are a PENCIL (docs/implementation.md 7.2): one origin (a
    // point or a spot) or one direction (a directional light), its lines laid on a regular
    // lattice that the back end may take the first segments of as one map. In the cell's
    // frame: SPHERE lines from `origin` in every direction; CONE lines from `origin` within
    // `cone_angle` (radians, below pi / 2) of `axis`, power by the angular law `law` of the
    // cosine to the axis (empty: 1); PARALLEL lines along `axis` across the disc of the sphere
    // (`centre`, `radius`) that holds the scene. `strength` is the radiant intensity (power
    // per steradian; SPHERE, CONE) or the irradiance on a surface across the lines (PARALLEL),
    // a channel each; `power` the power the pencil stands for (its share of `bounds.power`).
    struct SourcePencil {
        // HEMISPHERE: lines from `origin` over the whole hemisphere about `axis` (the normal of a
        // Lambert point) to the horizon, the angular law of the cosine to the axis (empty: the cosine
        // law), the radiant intensity `strength` x law; its power is pi x strength for the cosine law.
        enum class Shape { SPHERE, CONE, PARALLEL, HEMISPHERE } shape = Shape::SPHERE;
        Vec3 origin{}, axis{};
        Real cone_angle = 0.0;
        std::function<Real(Real)> law;
        // Export only: what `law` is when it is the spot's angular law (spot_attenuation of these two angles, radians).
        bool law_is_spot = false;
        Real law_inner = 0.0, law_outer = 0.0;
        Colour strength{};
        Vec3 centre{};
        Real radius = 0.0;
        Colour power{};
        // The angular width (radians) the pencil's direction stands for, PARALLEL: the node of a
        // lattice of directions it is the centre of (the square root of its solid angle). 0: a
        // true direction (a sun, a delta light): its shadow edge is hard in truth. The read turns
        // the pencil's hard edge into the ramp of that width (docs/implementation.md 7.2).
        Real width = 0.0;
        // The spacing (a length) of the lattice of points on an emitter that this point is one of
        // (SPHERE, CONE, HEMISPHERE): the width of the emitter it stands for. 0: a true point.
        Real spacing = 0.0;
        // The pencil's light is in the cell's FIELD form (an area lamp's bin, a node of the sky):
        // the pencil is the READ's (its map, for the direct term at a pixel's event) and the lamp end
        // draws no line for it. A pencil of a narrow source (a point, a spot, a sun) is the lamp
        // end's and the read's both.
        bool in_field = false;
    };

    // The pencils of one emitting piece (HEMISPHERE points on a subdivision of its edges): the
    // range of `Source::pencils` they fill and a generator of the same points at any count p of
    // the edge subdivision. The count is the back end's to set from what the piece's own pilot
    // sees (docs/implementation.md 7.2); the declaration gives the least. Local to the cell.
    struct EmitterGroup {
        std::size_t first = 0, count = 0;
        Real longest = 0.0;
        Vec3 centre{}, axis{};
        std::function<std::vector<SourcePencil>(int p)> points;
    };

    // One environment of a source's `sky` (the data the callback hides, for a stage that evaluates the sky elsewhere than on the host): a
    // constant radiance, or a table of `width` x `height` radiances by direction as EnvironmentMap holds it (rows from the top, row j the polar
    // angles pi j / height to pi (j + 1) / height from +y, column i the azimuths 2 pi i / width to 2 pi (i + 1) / width of atan2(z, x)).
    struct SkyEnvironment {
        enum class Kind { CONSTANT, MAPPED } kind = Kind::CONSTANT;
        Colour radiance{};
        int width = 0, height = 0;
        std::shared_ptr<const std::vector<Colour>> pixels;
    };

    struct Source {
        // Field part: the vectors.
        std::vector<SourceVector> field;
        // Ray part: the k-th of `of` lines of a lattice, u the number pair that places
        // it on the emitters and v the pair that gives its direction; the line starts
        // inside, its weight is the power it stands for (the `of` lines carry the
        // cell's emitted power).
        std::function<Line(int k, int of, Vec2 u, Vec2 v)> emit;
        // Ray part: the source toward the point x, u the number pair that places the
        // draw.
        std::function<SourceToward(Vec3 x, Vec2 u)> toward;
        // The connection toward the RAY part alone of a cell of two parts (Declaration::source
        // PARTS: the sky is the field part, the lamps the ray part); empty otherwise (`toward` is
        // then the whole source's).
        std::function<SourceToward(Vec3 x, Vec2 u)> toward_rays;
        // The connection toward the BROAD part alone, the part that no pencil of the cell represents (the sky when
        // it is not laid as pencils): the point and the density, in the measure of the source, with which the
        // part is sampled, the choice among its items included. With no narrow source it is the whole source; with
        // one it is the complement of the narrow part, to be taken only beside a complete map of that part. Empty
        // where the cell has no such part.
        std::function<SourceToward(Vec3 x, Vec2 u)> toward_broad;
        // The lines of the RAY part alone of a cell of two parts, and its power: what the lamp end draws
        // for such a cell when it does not draw the narrow sources as pencils (`emit` and `bounds.power`
        // are the whole source, the field part included; the lamp end never draws that). Empty
        // otherwise.
        std::function<Line(int k, int of, Vec2 u, Vec2 v)> emit_rays;
        Colour rays_power{};
        // The sources that are the boundary value of the empty space (an environment: the
        // object beyond the face at infinity), as ONE function: the radiance a line that leaves
        // the scene along the unit direction d finds. Declared by the empty space when all its
        // sources are such. Its field form is the empty space's table's (docs/implementation.md
        // 4, 4.1): the flux a sky of radiance L(q) sends into the in-entry i of an exposed side
        // is L(q) nu(i) sink(rev(i)); the lamp side lays it there when the cell's source is
        // carried by the field, and draws no line for it.
        std::function<Colour(Vec3 d)> sky;
        // The environments `sky` is the sum of, in its order (access to data only: `sky` is what decides); empty when the sky is not
        // made of environments this describes.
        std::vector<SkyEnvironment> sky_environments;
        // The bounds.
        SourceBounds bounds;
        // The parts of the source that are pencils, and, for the part of it that is not a
        // pencil's, its own lines: `emit_rest` is `emit` for the rest alone (its lines carry
        // the rest's power over `of`) and `rest_power` its power (the bounds' power less the
        // pencils'). A source with pencils and no `emit_rest` has no part that is not a
        // pencil. Declared by a source whose lines may be taken as a pencil; the back end
        // that does not take them draws `emit`, the whole.
        std::vector<SourcePencil> pencils;
        // The emitting pieces whose points are the pencils (in the order of the ranges).
        std::vector<EmitterGroup> emitter_groups;
        std::function<Line(int k, int of, Vec2 u, Vec2 v)> emit_rest;
        Colour rest_power{};
        // The number of emitters that have an analytic description (the ability's
        // data).
        int analytic_count = 0;
        // Cell-local certificate for replacing direct surface hits. The
        // reachable part of `toward` represents exactly once all and only
        // the surface emission a straight ray can meet in this cell (EMIT
        // radiance and the emission in EVENT.value), with matching support,
        // sides, coverage and radiance. This does not certify visibility,
        // other cells, or `toward_rays`. False if absent or unverified.
        bool toward_complete = false;
        // Optional: a conservative LOWER bound, per unit solid angle at x (the cell's frame, as toward's x), of
        // the density with which `toward(x, u)` proposes a point, over every surface emission a straight ray
        // from x can meet in this cell: the choice of the piece included, not conditioned on visibility nor
        // on the piece drawn. 0 or an empty function: unknown. Rounded to the safe side (never above the true
        // infimum) in either real type. It says nothing of `toward_rays` and does not replace
        // `toward_complete`.
        std::function<Real(Vec3 x)> toward_density_lower;

        // A cell with no source is legal.
        bool present() const { return !field.empty() || emit || toward || sky; }
    };

}  // namespace bolt
