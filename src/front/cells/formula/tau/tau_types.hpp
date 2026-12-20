// The data of tau (S8b) on the device: what the host makes of every cell of the
// batch and what the stages pass to each other (private to
// frontend/formula/device/tau). Plain structs, single precision, compiled by
// the host and the device. ALL CELLS OF A SCENE ARE ONE BATCH: every index
// below that says "global" counts over the whole batch (the cell's `*_base` of
// TauCellDesc plus the cell's own index); the cell's own numbers (the host's)
// are "local".
//
// The stages and who writes them:
//   walk   (tau_walk.cu)     lines of all cells, crossings, patches, gaps  ->
//   TauTriple / TauSink records, TauArrival tasks arrival(tau_arrival.cu)  the
//   law and the albedo at the arrivals        -> TauArrivalRec / TauLawRec
//   records, ledger back   (tau_back.cu)     sort and reduce the records by
//   key, balance, hand-out, B, the kind's tests -> detail::Tau
#pragma once

#include <cstdint>
#include <vector_functions.h>
#include <vector_types.h>

#ifdef __CUDACC__
#define TAU_HD __host__ __device__
#else
#define TAU_HD
#endif

namespace bolt::tau {

    constexpr int MOMENTS = 5;        // formula_tau.hpp MOMENT_COMPONENTS
    constexpr int MAX_CROSSINGS = 16; // the walk's room for the crossings of one
                                      // line (the host's longest has 15)

    // What the host makes of one cell for the device. All `*_base` are offsets into
    // the global arrays; node, state and entry numbers of the host are local, the
    // device's are base + local.
    struct TauCellDesc {
        int K, l_p, l_d, l_u;
        int nin, nA, nL,
            nout;        // in-entries, arriving states, leaving states, out-entries
        int in_base;     // global in-entry = in_base + i
        int node_base;   // global node (a source: in-entries, then leaving states) =
                         // node_base + s, s < nin + nL
        int arrive_base; // global arriving state
        int leave_base;  // global leaving state (local l; its node is nin + l)
        int out_base;    // global out-entry
        int dest_base;   // global destination slot: dest_base + d, d < nA (arriving
                         // state) or nA + o (out-entry o)
        int piece_base, piece_count;
        int patch_base, patch_count;
        int face_base, face_count;
        int epiece_base, epiece_count; // the entry pieces of the faces
        float3 world_origin;
        int sigma_positive;    // the cell has a medium: the device refuses it by name
                               // (never set here)
        int balance_sweeps;    // FormulaCounts::balance_sweeps
        int fine_reference;    // counts.report ? counts.fine_reference : 0
        int report;            // FormulaCounts::report
        int has_lobe;          // the law's lobes have budgets (a LobeBudgetFn was given)
        long long lines_first; // the cell's first line in the walk's numbering (set
                               // by the walk)
        long long lines_count;
    };

    // A piece of the cell's content, in the cell's frame (Piece, with the flags the
    // tau reads).
    struct TauPiece {
        float3 p[3];
        float3 t1, t2, m; // frame
        float2 st[3];     // corners in the face's coordinates (face >= 0)
        int plane, face, mesh, material, triangle;
        int cell;
        int flags;           // PIECE_*
        float3 albedo;       // base_colour at any point of the piece (a material without a
                             // base texture: its rho)
        float3 tp[3], tn[3]; // the parent triangle's corners (world) and corner normals
        int smooth;          // the parent triangle has corner normals
        int tri_two_sided;   // the parent triangle's own two_sided flag
        int law_kind;        // LAW_LAMBERT, LAW_MIRROR, LAW_GLASS
        float ior;
        float metallic, roughness; // the metallic-roughness law
        int base_texture;          // the scene's texture of the base colour, or -1
        float2 tuv[3];             // the parent triangle's texture coordinates
        int normal_texture;        // the normal map's texture, or -1
        float normal_scale;
        float3 ttan[3]; // the parent triangle's corner tangents (0: none) and their handedness
        float ttan_w[3];
        float coat_factor, coat_roughness; // the clear coat (factor 0 and no texture: none)
        int coat_factor_texture, coat_roughness_texture, has_coat;
        int opacity_mode; // 0 opaque, 1 mask, 2 blend
        float opacity_cutoff, opacity_factor;
        int opacity_texture;
        float3 attenuation; // the glass body's volume attenuation
        int back_across;    // a two-sided piece lying in a face whose near side the cell across owns
    };
    constexpr int LAW_LAMBERT = 0, LAW_MIRROR = 1, LAW_GLASS = 2, LAW_ROUGH = 3;
    constexpr int PIECE_TWO_SIDED = 1, PIECE_PARTIAL = 2,
                  PIECE_OPAQUE_MESH = 4; // opaque: its mesh is opaque matter

    // A patch (Patch with what the walk and the arrival need).
    struct TauPatch {
        int side, material, face;
        int flags; // PATCH_*
        float area;
        float3 t1, t2, m; // frame
        float3 centroid;
        float3 rho;                        // albedo
        int leaving_first, arriving_first; // LOCAL first state of the patch (the
                                           // cell's leaving / arriving numbering)
        int cell;
    };
    constexpr int PATCH_UNIFORM = 1, PATCH_BOX = 2;

    // One arrival, to be answered by the law (or by the albedo when the patch is
    // uniform). Made by the walk.
    struct TauArrival {
        int cell;
        int a;                       // GLOBAL arriving state
        int patch;                   // GLOBAL patch (the patch of the side met)
        int piece;                   // GLOBAL piece
        int side;                    // +1 front, -1 back
        float3 point, travel, other; // the point, the line's direction, the other end
                                     // of the gap (the gap's true start)
        float w;                     // the weight booked
        int start_kind;              // 0 the entering line (face, st, key), 1 LEAVE from
                                     // `start_piece`, 2 INSIDE (from the middle of the gap)
        int face;                    // LOCAL face of the entering line
        float2 st;
        int entry_key;   // the entering line's key (the in-entry's local number, or -1)
        int start_piece; // GLOBAL piece the line leaves (start_kind 1), else -1
        int flags;       // ARRIVAL_*
        int phase;       // 0 an in-entry's line, 1 a state's own line
        long long order; // the arrival's rank in the cell's own order (for the
                         // every-8th invariance test)
    };
    constexpr int ARRIVAL_FROM_ENTRY = 1; // the host's `from_entry`
    constexpr int ARRIVAL_KNOWN = 2;      // the walk already asked event_at and it held (the host's `known`)

    // A segment's end at one source: a (source, destination) entry of G with its
    // moments. source is the GLOBAL node; destination is LOCAL to the cell
    // (arriving state d < nA, out-entry o as nA + o). Sort key: (source << 32) |
    // destination.
    struct TauTriple {
        int source, destination;
        float weight;
        float mom[MOMENTS];
    };
    // The weight and moments a source sent to the sink.
    struct TauSink {
        int source;
        float weight;
        float mom[MOMENTS];
    };

    // What one arrival adds to its arriving state a (reduced by a, summed in the
    // order of the records):
    //   arrived += w, arrived_x += w (from an in-entry) / arrived_z += w (else),
    //   x/z_den_ops += 1, x/z_den_mass += w, albedo += w * albedo (uniform
    //   patches), rays_x += (the branch lines' weights times w, from an in-entry),
    //   x/z_num_terms (the terms added to the law sums), response_allowance = max.
    struct TauArrivalRec {
        int a;           // GLOBAL arriving state
        int phase;       // 0 an in-entry's line, 1 a state's own line
        int flags;       // ARRIVAL_FROM_ENTRY
        float w;         // the booked weight (0: nothing booked)
        float albedo[3]; // w * albedo
        float rays[3];   // rays_x term
        int x_num_terms, z_num_terms;
        float allowance;
    };
    // The law's leaving lines of an arrival summed by (from_entry, a, l): a term of
    // law_x / law of the host. l is the GLOBAL leaving state, a the GLOBAL arriving
    // state. Sort key: (from_entry, a, l).
    struct TauLawRec {
        int l, a;
        int from_entry;
        float v[3]; // w * line weight, summed
    };

    // The scalar accounts of one cell (the Tau's ledger): the sums the walk and the
    // arrival stage add. Updated with atomics (the order of the float sums is not
    // fixed; counts are exact).
    struct TauLedger {
        long long lines, probes, crossings, segments, unplaced, arrivals, law_lost, law_draws, own_plane_hits,
            matter_ends, open_ends, narrow_lobes, narrow_arrivals;
        float mass_branches, mass_wide, mass_narrow;
        float z_to_states, z_lost, x_to_states, x_lost;
        float first_rays_no_patch, first_rays_no_square, unrepresented_no_patch, unrepresented_no_square;
        float material_weight, material_excess, material_shortfall, material_loss,
            response_top; // response_top: max (atomicMax on the bits of a
                          // non-negative float)
        float matter_weight, open_weight, below_weight;
        int response_fault; // 0 none, else the code of the first fault (1 above 1, 2
                            // gap, 3 shift test), with the arrival state in
                            // `fault_state`
        int fault_state;
        float fault_a, fault_b; // the two numbers the message prints
    };

    // By (cell, material * 16 + lobe line): the lobe accounts (LobeAccounts),
    // weights and sums.
    struct TauLobeAcc {
        float weight, budget, raw, stored, dropped, loss, reference_weight, reference_budget, reference_value;
    };

} // namespace bolt::tau

namespace bolt::tau {
    // What the host's event_at refused, for the check: where, and what the base cell answered (kind: 0 a surface, 1 the
    // line passed out of the cell, 2 absorbed, 3 a surface that is another piece, 4 a distance that disagrees, 5 no
    // tree / other).
    struct TauRejected {
        int cell, piece, side, face, met_piece, kind;
        float3 point, travel;
        float distance, expected;
    };
} // namespace bolt::tau

namespace bolt::tau {
    // The device's record of an arrival's response, for the check (Tau::ArrivalTrace)
    struct TauTraceRec {
        int cell, piece, side, nbranch, nwide, nnarrow, state, from_entry;
        float w;
        unsigned narrow_bits;
        float3 point, travel;
        float sum_branch, sum_wide, sum_narrow;
        int placed[6];
        unsigned placed_hash;
        int nplaced;
    };
} // namespace bolt::tau

namespace bolt::tau {
    // One arrival's term of the ledger's ordered sums (formula_tau.hpp ArrivalTerm): cell -1 for an arrival the law did
    // not answer.
    constexpr int TAU_TERM_FIELDS_DEV = 15, TAU_TERM_LEAF_DEV = 64;
    struct TauTerm {
        int cell;
        float v[TAU_TERM_FIELDS_DEV];
    };
} // namespace bolt::tau
