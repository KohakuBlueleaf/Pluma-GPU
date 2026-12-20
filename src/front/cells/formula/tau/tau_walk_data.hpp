// What the walk reads beyond TauStatic: the cells' faces, entry pieces, locator
// grids, lattices, tree and the per-line tables (private to
// frontend/formula/device/tau). Made by the host in tau_host.cpp.
#pragma once

#include "tau_static.hpp"

namespace bolt::tau {

    // A piece of a face's position grid (EntryPiece).
    struct TauEPiece {
        int face, iu, iv;           // LOCAL face
        int poly_first, poly_count; // polygons (into TauWalkStatic::poly)
        int in_first, out_first;    // LOCAL first in-entry / out-entry of the groups
        int frag_first,
            frag_count;           // the fragments of surfaces lying in a face that this entry
                                  // piece holds (into TauWalkStatic::epiece_frag)
        int pos_first, pos_count; // its lattice positions
        float2 ref;               // the mean of its vertices (face coordinates)
        float2 centroid;          // the exact mean place of its lines, scaled
    };
    struct TauTreeNode {
        float3 lo, hi;
        int first, count, second;
    };

    struct TauWalkStatic {
        const int* grid_start; // by face grid cell: first index into grid_piece
        const int* grid_count;
        const int* grid_piece;   // LOCAL entry piece numbers
        const TauEPiece* epiece; // GLOBAL entry piece = epiece_base + local
        const int* epiece_frag;  // GLOBAL fragment numbers
        const int* in_piece;     // by GLOBAL in-entry: LOCAL entry piece
        const int* in_square;
        const int* out_piece;
        const int* out_square;
        const int* patch_of_arrive; // by GLOBAL arriving state: GLOBAL patch
        const int* patch_of_leave;  // by GLOBAL leaving state: GLOBAL patch
        const int* in_cell;
        const int* arrive_cell;
        const int* leaving_of_arrive; // by GLOBAL arriving state: LOCAL leaving state
                                      // of the same patch slot
        const int* arriving_of_leave; // by GLOBAL leaving state: LOCAL arriving state
        const float* family;          // by GLOBAL node
        const float* state_measure;   // by GLOBAL leaving state
        // lattices
        const float2* pos_st;
        const float* pos_w;
        const int* pos_start_patch; // GLOBAL patch or -1
        const int* pos_start_piece; // GLOBAL piece or -1
        const int* in_line_first;   // by GLOBAL in-entry (size + 1): the first line of
                                    // its positions, in the entry lines' numbering
        const int* own_line_first;  // by GLOBAL arriving state (size + 1): the first
                                    // own line, after all the entry lines
        const int* own_point_first; // by GLOBAL arriving state: first of its points
                                    // in own_q / own_piece
        const int* own_points;      // by GLOBAL arriving state: the number of points (0:
                                    // no own lines)
        const float3* own_q;
        const int* own_piece; // GLOBAL piece of the chosen fragment
        // the tree
        const TauTreeNode* node;  // global
        const int* member;        // GLOBAL pieces, in the tree's order
        const int* root;          // by cell: GLOBAL node of the root, -1 when empty
        const TauTreeNode* bnode; // the base cell's own piece tree (PieceTree)
        const int* bmember;
        const int* broot;
        // the lines
        int cells;
        int n_in, n_arrive, n_leave;
        int entry_lines; // all the entry lines of the batch
        int total_lines;
        float entry_settle;    // numerics().entry_settle
        int* overflow;         // set when a line has more crossings than the room
        TauRejected* rejected; // null: off; else the arrivals the host's event_at refuses (first `rejected_room`)
        int* rejected_count;
        int rejected_room;
        int* diag; // null: off; else [0] lines compared, [1] lines whose crossing sets differ between the host's test
                   // and a watertight one, [2] lines with an edge function exactly 0
    };

    struct WalkIn {
        TauStatic S;
        TauWalkStatic W;
    };

} // namespace bolt::tau
