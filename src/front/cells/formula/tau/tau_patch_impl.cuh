// patches.find, leaving_state and arriving_state of PatchSet on the device
// (formula_patches.cpp find, state_of), for the uniform and surface patches the
// device reads (a medium's box is refused by the host before). Included by the
// .cu files of tau.
#pragma once

#include "tau_math.cuh"
#include "tau_patch.cuh"

namespace bolt::tau {

    __device__ inline bool frag_holds(const TauStatic& S, const TauFrag& f, float2 st) {
        return holds_half_open(S.st_poly + f.st_first, f.st_count, st);
    }

    __device__ inline int tau_find(const TauStatic& S, int piece, int side, float3 point) {
        const TauPiece& pc = S.piece[piece];
        const TauPieceFind& pf = S.pfind[piece];
        int fragment = -1;
        if (pc.face >= 0) {
            const TauFace& fc = S.face[S.cell[pc.cell].face_base + pc.face];
            const float3 r = point - fc.origin;
            const float2 st = make2(dot(r, fc.eu) / dot(fc.eu, fc.eu), dot(r, fc.ev) / dot(fc.ev, fc.ev));
            // by_entry[(piece, -1)]: the fragments of this piece cut by no entry piece
            int first_list = -1;
            for (int k = 0; k < pf.frag_count; ++k) {
                if (S.frag[pf.frag_first + k].entry_piece == -1) {
                    first_list = pf.frag_first + k;
                    break;
                }
            }
            if (first_list < 0) {
                for (int k = 0; k < pf.frag_count; ++k) {
                    if (frag_holds(S, S.frag[pf.frag_first + k], st)) {
                        fragment = pf.frag_first + k;
                        break;
                    }
                }
                if (fragment < 0) {
                    float best = INFINITY;
                    for (int k = 0; k < pf.frag_count; ++k) {
                        const float dd = length(S.frag[pf.frag_first + k].centroid - point);
                        if (dd < best) {
                            best = dd;
                            fragment = pf.frag_first + k;
                        }
                    }
                }
                if (fragment < 0) {
                    return -1;
                }
            } else {
                fragment = first_list;
                for (int k = 0; k < pf.frag_count; ++k) {
                    const TauFrag& f = S.frag[pf.frag_first + k];
                    if (f.entry_piece == -1 && frag_holds(S, f, st)) {
                        fragment = pf.frag_first + k;
                        break;
                    }
                }
            }
        } else {
            // signs against the crossing planes; the fragment with the same signs (the
            // last, as the host's map keeps), else the fewest planes differing, the
            // nearest by centroid among those.
            int exact = -1;
            int best_planes = 0x7fffffff;
            float best_distance = INFINITY;
            int nearest = -1;
            for (int k = 0; k < pf.frag_count; ++k) {
                const TauFrag& f = S.frag[pf.frag_first + k];
                int differ = 0;
                for (int c = 0; c < pf.cross_count; ++c) {
                    const TauPlane& pl = S.plane[S.cross_plane[pf.cross_first + c]];
                    const signed char sg = (dot(pl.n, point) - pl.d) >= 0.0f ? 1 : -1;
                    differ += S.sign[f.sign_first + c] != sg ? 1 : 0;
                }
                if (differ == 0) {
                    exact = pf.frag_first + k;
                }
                const float dist = length(f.centroid - point);
                if (differ < best_planes || (differ == best_planes && dist < best_distance)) {
                    nearest = pf.frag_first + k;
                    best_planes = differ;
                    best_distance = dist;
                }
            }
            fragment = exact >= 0 ? exact : nearest;
            if (fragment < 0) {
                return -1;
            }
        }
        return S.frag[fragment].patch[side > 0 ? 0 : 1];
    }

    __device__ inline int state_of(const TauStatic& S, int patch, float3 away, bool leaving) {
        const TauPatch& P = S.patch[patch];
        const TauCellDesc& cd = S.cell[P.cell];
        const int first = leaving ? P.leaving_first : P.arriving_first;
        const int base = leaving ? cd.leave_base : cd.arrive_base;
        if (P.flags & PATCH_UNIFORM) {
            return base + first;
        }
        const F3Frame fr{P.t1, P.t2, P.m};
        if (!(dot(away, P.m) > 0.0f)) {
            const float3 tangential = away - dot(away, P.m) * P.m;
            if (!(dot(tangential, tangential) > 0.0f)) {
                return -1;
            }
            return base + first + face_square_of(fr, normalize(tangential), cd.K);
        }
        return base + first + face_square_of(fr, away, cd.K);
    }

    __device__ inline int tau_leaving_state(const TauStatic& S, int patch, float3 away) {
        return state_of(S, patch, away, true);
    }
    __device__ inline int tau_arriving_state(const TauStatic& S, int patch, float3 away) {
        return state_of(S, patch, away, false);
    }

} // namespace bolt::tau
