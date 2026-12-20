// The host's flattened tables of a batch of cells (plain arrays, no host
// headers of the kind): what tau_host.cpp makes and the walk and the back end
// read.
#pragma once

#include <vector>

#include "tau_buffer.hpp"

#include "tau_walk_data.hpp"

namespace bolt::tau {

    struct TauHostData {
        std::vector<TauCellDesc> desc;
        // TauStatic
        UninitVector<TauPiece> piece;
        std::vector<TauPatch> patch;
        std::vector<TauPieceFind> pfind;
        std::vector<TauFrag> frag;
        std::vector<float2> st_poly;
        std::vector<signed char> sign;
        std::vector<int> cross_plane;
        std::vector<TauPlane> plane;
        // TauWalkStatic
        std::vector<TauFace> face;
        std::vector<float2> pts;
        std::vector<TauPoly> poly;
        std::vector<int> grid_start, grid_count, grid_piece, face_piece;
        std::vector<TauEPiece> epiece;
        std::vector<int> epiece_frag;
        std::vector<int> in_piece, in_square, out_piece, out_square, leaving_of_arrive, arriving_of_leave;
        std::vector<int> in_cell, arrive_cell, patch_of_arrive, patch_of_leave;
        std::vector<float> family, state_measure, exact;
        std::vector<int> node_cell, dest_node;
        std::vector<float2> pos_st;
        std::vector<float> pos_w;
        std::vector<int> pos_start_patch, pos_start_piece;
        std::vector<int> in_line_first, own_line_first, own_point_first, own_points;
        std::vector<float3> own_q;
        std::vector<int> own_piece;
        std::vector<TauTreeNode> node;
        std::vector<TauTreeNode> bnode;
        std::vector<int> bmember, broot;
        std::vector<int> member, root;
        int entry_lines = 0, total_lines = 0, n_in = 0, n_arrive = 0, n_leave = 0, n_nodes = 0, n_out = 0, n_dest = 0;
        long long peak_host_bytes = 0;
        float solve_stop = 0.0f;
        TauLawConst law{};
    };

} // namespace bolt::tau
