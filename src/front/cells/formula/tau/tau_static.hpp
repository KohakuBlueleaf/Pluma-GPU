// The cells' static tables on the device, passed to the kernels by value
// (private to frontend/formula/device/tau). Made by the host in tau_host.cpp
// from the host's PatchSet, pieces, geometry and entries; read by every stage.
#pragma once

#include "tau_types.hpp"

namespace bolt::tau {

    struct TauPlane {
        float3 n;
        float d;
    };
    // A fragment of the patch shape (Fragment): its centroid, the patch of its
    // front (0) and back (1) side (GLOBAL, -1 none), its polygon in the face's
    // coordinates (a surface lying in a face), and its signs against the crossing
    // planes of its piece.
    struct TauFrag {
        float3 centroid;
        int patch[2];
        int st_first, st_count; // into TauStatic::st_poly
        int sign_first;         // into TauStatic::sign, one per crossing plane of the
                                // fragment's piece
        int entry_piece;        // LOCAL entry piece of the cell (a surface lying in a face),
                                // else -1
        int piece;              // GLOBAL piece
    };
    // By piece: its fragments (frag_first .. +frag_count, host order) and its
    // crossing planes (cross_first .. +cross_count into cross_plane).
    struct TauPieceFind {
        int frag_first, frag_count;
        int cross_first, cross_count;
    };

    struct TauFace {
        float3 origin, eu, ev, normal;
        float3 t1, t2; // the frame (t1, t2, normal)
        float2 lo, hi; // bounds of the face polygon
        int nu, nv;
        int grid_first;         // first of nu * nv grid cells in grid_start / grid_count
        int fp_first, fp_count; // footprint polygons (into TauWalkStatic::poly)
        float eu_len, ev_len;
        int has_partial;                    // the face holds a partly covered surface lying in it
        int fp_first_piece, fp_count_piece; // the pieces lying in this face, ascending (into TauStatic::face_piece)
    };
    struct TauPoly {
        int pt_first, pt_count;
    };
    // numerics() constants of the shading normals and the squares, for the law
    struct TauLawConst {
        float bend, raise_fraction, raise_height, eps, pencil_round;
    };

    struct TauStatic {
        int cells;
        const TauCellDesc* cell;
        const TauPiece* piece; // GLOBAL piece
        const TauPatch* patch; // GLOBAL patch
        // patches.find(piece, side, point, -1):
        const TauPieceFind* pfind; // by GLOBAL piece
        const TauFrag* frag;
        const float2* st_poly;
        const signed char* sign;
        const int* cross_plane; // GLOBAL plane numbers of each piece's crossing planes
        const TauPlane* plane;
        const TauFace* face; // GLOBAL face
        const float2* pts;
        const TauPoly* poly;
        TauLawConst law;
        // the scene's textures: records of 7 int64 (width, height, channels, wrap_u, wrap_v, nearest, byte offset), the
        // bytes, sRGB decode table
        const long long* tex_rec;
        const unsigned char* tex_bytes;
        const float* srgb;
        // the metallic-roughness law's tables (material/gltf.cpp rough_table_data) and numerics' rough_alpha_min
        const float *rough_a1, *rough_a5, *rough_mean1, *rough_mean5, *rough_cumulative, *rough_total;
        float rough_alpha_min;
        // the coat tables (material/gltf.cpp coat_table_data)
        const float *coat_m1, *coat_m5, *coat_scatter, *coat_diffuse, *coat_lambert;
        TauTraceRec* trace;    // null: off
        TauTerm* terms;        // the terms of the ledger's ordered sums, a task each
        const int* face_piece; // GLOBAL pieces lying in the faces, by face the range of TauFace::fp_first_piece
    };

} // namespace bolt::tau
