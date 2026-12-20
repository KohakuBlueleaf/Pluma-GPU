// An event of the triangle kind: a line met a surface of the region (private to
// frontend/triangles). The handle names the surface met and the line's arrival; the
// surface's law (material/) gives the event's lines and its kernel.
//
// The split of a surface's response (docs/implementation.md 5.1; one event, n ray lines
// and the field-law line i = n):
//   Lambert   n = 0. The field-law line is the whole response: the cosine draw about the
//             side met, weight rho; the kernel is rho cos / pi.
//   mirror    n = 1. The ray line is the reflected direction, weight rho; the field-law
//             line has weight 0; the kernel is 0 (a sharp surface is no connection's).
//   smooth dielectric (13.2): n = 2, no field-law line (weight 0) and no kernel. A line meets
//             the interface from outside (the front, indices 1 and n) or from inside (the back,
//             n and 1): the ray lines are the reflection (weight F) and the refraction (weight
//             (1 - F) sqrt(c) with the radiance form's factor of the index, 0 beyond the critical
//             angle), both times the body's volume over the length travelled inside. The
//             refracted line goes on inside the closed mesh to its next interface, which is an
//             event of the same cell.
//   frosted dielectric (13.3): n = 1: the ray line is the law's own draw (a visible normal,
//             then the reflection by Fresnel's probability or the transmission), its weight the
//             law's, times the volume inside; the field-law line has weight 0, no kernel.
//   metallic-roughness (material/gltf.hpp). The law's diffuse base, the dielectric
//             layer's coupling, (1 - metallic) c g, is its smooth part, the field-law
//             line: the cosine draw with weight pi f_d, f_d the diffuse base, and the
//             kernel f_d cos. Every other term of the law (the single-scattering
//             specular, the multiple scattering) is the ray line: the law's own mixture
//             draw with weight (f - f_d) cos / p. The sum of the two forms is the law.
//             f_d is made of the law itself: the law is linear in `metallic` and its
//             diffuse base is linear in the base colour c with nothing else depending on
//             c at metallic 0, so f_d = (1 - metallic) (f(metallic 0, c) - f(metallic 0,
//             c = 0)).
// A point with a shading normal (vertex normals or a normal map, 13.4, 13.7) takes its law (the
// base law, the clear coat) in the frame of the lobes' normal, and a direction the lobe puts on
// the other side of the geometric surface than its own is dropped (weight 0, no kernel).
// The event writes no row: the distribution of what leaves a surface inside a region over
// the region's faces is the cell's whole walk, which only its lines realise (5.1: an
// event may write no row; the field-law line is then the realisation of the row).
// An event's kernel is the field-law line's part only: the ray lines count the emission
// they meet (the classical rule), so the connection must not.
#pragma once

#include <span>

#include <optional>

#include "region_content.hpp"
#include "bolt/material/clearcoat.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/material/shading.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    namespace detail {

        enum class SurfaceKind { LAMBERT, MIRROR, ROUGH, GLASS, FROSTED };

        // The kind of a material; throws std::invalid_argument for a transmitting surface that
        // is neither the smooth nor the frosted dielectric (13.2, 13.3).
        SurfaceKind surface_kind(const Material& m);
        // True for the dielectrics: a line is met from both sides (the back of a closed mesh
        // is its inside).
        bool transmits(SurfaceKind kind);
        // The number n of ray lines of an event of this kind.
        int ray_line_count(SurfaceKind kind);

        // The lines of an event of a material (the order: the base's ray lines, the clear
        // coat's lobe, the straight line of a partly covered surface, the field-law line):
        // `base` ray lines (ray_line_count), the coat's lobe and the straight line where the
        // material has them, `n` in all (the field-law line is the n-th).
        struct LineLayout {
            int base = 0;
            bool coat = false, straight = false;
            int coat_index = -1, straight_index = -1, n = 0;
        };
        LineLayout line_layout(const Material& material);
        // The number of ray lines an event of that material has.
        int event_lines(const Material& material);

        // The coverage a of the surface at a point of a piece (13.5): 1 for a material that is
        // opaque; the alpha is the factor times the base colour texture's alpha at the point.
        Real coverage_at(const Scene& scene, const Piece& pc, Vec3 origin, Vec3 point);
        // The share of the surface's own response at a point met from the front or the back:
        // the coverage, 0 where the back of a one-sided surface is met.
        Real surface_cover(const Scene& scene, const Piece& pc, Vec3 origin, Vec3 point, bool back);

        // The surface an event met, decoded from its handle.
        struct MetSurface {
            int piece = -1;
            bool back = false;
            // The point in the cell's frame and the unit direction the line arrived
            // along.
            Vec3 point{}, along{};
            // The triangle's front frame and the frame of the side met (m faces the
            // line).
            Frame front, side;
            // The scene's material with rho the base colour at the point.
            Material material;
            SurfaceKind kind = SurfaceKind::LAMBERT;
            // A dielectric's event: the line carries radiance (else flux: the refraction's
            // factor of the index is in the radiance form only) and the length it has
            // travelled since its last event (inside the body when the back was met).
            bool radiance = false;
            Real inside_length = 0.0;
            // The coverage the surface's own lines are scaled by (13.5: a, or 0 where the back
            // of a one-sided surface is met: it absorbs, only the pass goes on), the straight
            // line's weight 1 - a, and the layout of the event's lines.
            Real cover = 1.0, pass = 0.0;
            LineLayout layout;
            // The clear coat at the point (13.6).
            Coat coat;
            // The frame of the surface's law at a point with a shading normal (13.4, 13.7;
            // `shaded`): the diffuse normal's for a Lambert surface with no coat, the glossy one's
            // for every other law; `side` where the point has none.
            bool shaded = false;
            Frame law;
        };

        // The handle of an event at `point` of piece `piece` (the cell's frame), the
        // line having arrived along the unit direction `along`: the piece and the side,
        // the point's two barycentric coordinates in the piece, and the arrival's two
        // components in the triangle's tangent plane as 32-bit fixed point (the third
        // follows from the side met).
        // A dielectric's handle (`transmits`: the piece's two_sided is set) also keeps whether
        // the line carries radiance and the length travelled, and holds the point's two
        // barycentric coordinates as 32-bit fixed point beside the arrival's two (the words
        // are four).
        // `chain`: the consecutive events of a transmitting body's surfaces the line has had
        // up to and including this one (0 for any other surface), kept in the handle's word 0
        // above bit 40, for the work budget of a line trapped in glass.
        // `exact_arrival`: the surface lets a line pass straight (a partly covered surface), so the
        // handle keeps the arriving direction exactly and the pass line leaves in it.
        Handle pack_surface(const Piece& pc, int piece, bool back, Vec3 point, Vec3 along, bool radiance = false,
                            Real inside_length = 0.0, int chain = 0, bool exact_arrival = false);
        // The chain of consecutive body events a surface handle holds.
        int chain_of(const Handle& handle);
        // The piece a handle names.
        int piece_of(const Handle& handle);
        MetSurface met_surface(const Scene& scene, const RegionContent& content, const Handle& handle);

        // Parent triangles, material inputs and texture bytes for the answer batch, if enabled.
        void export_answer_surfaces(const Scene& scene, const RegionContent& content, AnswerTables* tables);

        // The i-th line of the event (i < n a ray line, i = n the field-law line).
        LineDraw surface_line(const MetSurface& surface, const Handle& handle, int i, Vec2 u,
                              const RoughPrepared* law = nullptr);
        bool surface_lattice(const MetSurface& surface, const Handle& handle, int i, std::span<const Vec2> us,
                             std::span<LineDraw> draws, Colour* budget, std::span<Colour> raw,
                             const RoughPrepared* law);
        // The BUDGET of the event's line i (made once) and the law's weight of each draw of `us` before a draw the
        // shading normal drops is zeroed (frontend/common/lobe_budget.hpp): true for a density lobe, with the
        // law's own integral of that part of f cos as its flux (a Lambert surface, the metallic-roughness law's
        // reflected part and diffuse base, the clear coat's lobe and the base under the coat with the coat's
        // attenuation inside the integral, the frosted dielectric's draw); false for a branch (a mirror, a smooth
        // interface) and a covered surface's straight line, whose own weights stand.
        // `reference` (null for none) and `fine` > 0: also the law's integral of the lobe by a fine quadrature
        // (`surface_lobe_reference`), for the first arrivals of each material and lobe a thread meets; else it is
        // set to a negative value.
        bool surface_lobe(const MetSurface& surface, const Handle& handle, int i, const std::vector<Vec2>& us,
                          Colour* budget, std::vector<Colour>* raw, Colour* reference = nullptr, int fine = 0,
                          const RoughPrepared* law = nullptr);
        // The law's integral of the event's line i (a lobe: a coat's, a base's reflected part or diffuse base, a
        // frosted dielectric's draw) by a graded midpoint quadrature of n points along the polar angle about the
        // mirror direction and n / 2 along the azimuth: the coverage and the volume of the body included.
        // Negative where the line is not a lobe. Slow (n = 512: a second): a diagnostic, not a step of the tables.
        Colour surface_lobe_reference(const MetSurface& surface, int i, int n);
        // The field-law part of the response toward a direction or a point, and the
        // segment that leaves the cell.
        KernelValue surface_kernel(const MetSurface& surface, const RegionContent& content, const Toward& to,
                                   const RoughPrepared* law = nullptr);
        // The continuous response that the event's ray slot i (0 <= i < n) stands for toward a GIVEN direction or
        // point (RayPart::line_kernel): the line's weight times its density, in value (the cosine against the
        // law's normal, the coverage, the coat's attenuation and the body's volume included, a channel each;
        // not the arriving line's weight, not the field-law line's diffuse base), and in density the density over
        // solid angle with which `surface_line(.., i, u)` draws that direction (the same number as
        // LineDraw::density, a lobe's choice probability included), `leaving` as surface_kernel's.
        // Supported slots: the metallic-roughness law's line 0, a coat's lobe wider than the model's narrowest, a
        // frosted dielectric's line 0. std::nullopt (the whole slot, whatever the direction): a mirror's reflection,
        // a smooth dielectric's branches, the straight line of a partly covering surface, a coat's smooth lobe, the
        // field-law line (i = n) and an i out of range. A supported slot gives a value for every direction: 0 where
        // the law's response is 0 (below its side, a direction the shading rule of 13.4 drops: the density stays
        // the draw's).
        std::optional<KernelValue> surface_line_kernel(const MetSurface& surface, const RegionContent& content,
                                                       const Handle& handle, int i, const Toward& to,
                                                       const RoughPrepared* law = nullptr);
        // Whether the slot is supported (surface_line_kernel is not nullopt).
        bool surface_line_connectable(const MetSurface& surface, int i);
        // A bound of the density `surface_line_kernel(.., i, ..)` returns, over every direction (RayPart::
        // line_density_bound), for the one slot whose density is a single complete law: the metallic-roughness law's
        // line 0, its whole mixture counted (the reflections, the multiple-scattering technique, the cosine
        // technique, each by its share at the event's cosine). std::nullopt for every other slot (a coat's lobe, a
        // frosted dielectric's draw, an unsupported slot) and where the viewer is not above the law's normal.
        // The derivation and the rounding are in surface_event.cpp.
        std::optional<LineDensityBound> surface_line_density_bound(const MetSurface& surface, int i,
                                                                   const RoughPrepared* law = nullptr);

    }  // namespace detail

}  // namespace bolt
