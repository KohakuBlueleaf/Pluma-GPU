// The kind of cell made of triangles (docs/implementation.md 5.1): one region of a
// scene, the triangles it owns and their materials, with ONE method that produces a
// UnifiedCell. The tree over its pieces and its tracing are private to it.
//
// What the unified cell answers, by the surfaces' laws (material/) and nothing of the
// kind's own:
//   geometry     the region's faces, its own bins (position count n, direction count K),
//                and what its content blocks on each face (the closed meshes' cross
//                section);
//   ray part     a line entering by a face passes or meets a surface; an event has
//                the emission seen (the event's value), n ray lines and the field-law
//                line (surface_event.hpp in src/: the split of Lambert, mirror and the
//                metallic-roughness law), the kernel and its leaving segment, no row;
//                transmit is blocked by any surface the segment strictly crosses;
//   field part   not given: the framework's builder makes it from the ray part
//                (declaration: rays only; cells of equal content build once);
//   source       the emissive pieces (region_emitters.hpp in src/);
//   abilities    the content is triangles (lent), the source is analytic.
// The cell's frame is the world translated to the region's centre.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "bolt/frontend/common/event_place.hpp"
#include "bolt/frontend/common/lobe_kernel.hpp"
#include "bolt/frontend/common/lobe_bound.hpp"
#include "bolt/frontend/common/lobe_budget.hpp"
#include "bolt/frontend/triangles/blocked.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/region_arrays.hpp"
#include "bolt/geometry/polygon.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    // Whether the pieces of this material are met from both sides (a dielectric's, a partly covered surface's).
    bool met_from_both_sides(const Material& m);
    // Whether a surface of this material is partly covered (13.5): 0 no, 1 partly, 2 alpha-tested (MASK), whose
    // coverage is 0 or 1 and whose two outcomes lie finer than any entry.
    int partly_covered(const Material& m);
    // A cell's content id is made of a hash a piece (every number of it, of its material and of its parent that decides
    // the ray part), each mixed with the piece's place and summed: the sum's parts may be made anywhere, in any order.
    // Of material number `index`:
    std::uint64_t material_content_hash(const Material& m, int index);
    // Of what a piece takes from its parent wherever the two lie: uv, normals, tangents, the edges from the first
    // corner.
    std::uint64_t triangle_content_hash(const Triangle& t);
    // Of a piece in its cell's frame: `parent` its parent's first corner there, and the two hashes above.
    constexpr std::uint64_t PIECE_HASH_SEED = 0x7472692d70696563ULL;
    std::uint64_t piece_content_hash(const Piece& local, Vec3 parent, std::uint64_t material, std::uint64_t triangle);

    class TriangleRegion {
    public:
        // Region `region` of `scene` (which outlives every cell made); `pieces` the
        // pieces it owns (own_scene, in the world); `n` and `K` the cell's bins;
        // `blocked` by face the cross-section of the closed meshes (blocked_sets);
        // `plane_tolerance` the length within which a point lies on a surface's plane
        // (numerics' plane_group_distance of the scene's size); `medium`, when given, fills the
        // region (the scene's medium of that region: a line in the cell is cut by it between
        // its surfaces, a scattering is an event); `bodies` by face the sections of the
        // transmitting closed meshes (body_sections): a line that enters by a face inside one is
        // inside that body, and the body's volume takes its weight along the whole of its path
        // in the cell (empty: none, a scene with no glass). Throws std::invalid_argument for a
        // count below 1. `kept`, when given, keeps the pieces (`pieces` is then empty): the cell reads those the host
        // has, and asks for the others only where a line is followed here; its unified cell lends no triangles.
        TriangleRegion(std::shared_ptr<const Scene> scene, int region, const std::vector<Piece>& pieces, int n, int K,
                       std::vector<ConvexSet> blocked, Real plane_tolerance, const Medium* medium = nullptr,
                       std::vector<std::vector<BodySection>> bodies = {},
                       std::shared_ptr<const KeptPieces> kept = nullptr);

        // The unified cell. Its closures share the region's content with this object
        // and with every other cell made from it.
        UnifiedCell unified_cell() const;

        // Why the cell's source does not carry the certificate `toward_complete` (the sentence of the piece or the
        // content that breaks it), or "" when it does (frontend/triangles/region_emitters.hpp lists the conditions).
        const std::string& toward_incomplete() const;

        // The budgets of the law's lobes at an event of this region (lobe_budget.hpp): what the
        // formula kind reads to build a passive response; an empty answer (false) for a medium's
        // collision and for the laws that give none.
        LobeBudgetFn lobe_of() const;
        LobeLatticeFn lattice_of() const;
        // Where a surface event of this region is, by its handle (event_place.hpp): what the formula kind reads to
        // say which piece, side and point an opaque handle names; false for a medium's collision.
        EventPlaceFn event_place() const;
        // The continuous response of an event's ray line toward a direction (lobe_kernel.hpp): what the formula kind
        // reads to answer `line_kernel`; false for a medium's collision and for the lines that are no lobe.
        LobeKernelFn lobe_kernel_of() const;
        // A bound of that density over every direction (lobe_bound.hpp): what the formula kind reads to answer
        // `line_density_bound`; false for a medium's collision and for every line that is not the metallic-roughness
        // law's whole lobe.
        LobeBoundFn lobe_bound_of() const;
        // The handle of a line that starts on a piece's surface (event_place.hpp), for the formula kind's tables.
        EventStartFn event_start() const;

        // The region's content as plain arrays (region_arrays.hpp).
        RegionArrays arrays() const;
        int piece_count() const;
        int emitter_count() const;

    private:
        struct Parts;
        std::shared_ptr<const Parts> parts_;
    };

}  // namespace bolt
