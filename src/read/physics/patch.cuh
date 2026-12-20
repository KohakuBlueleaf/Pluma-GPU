// The patches of a formula cell as the row reads them (frontend/formula/formula_patches.cpp): which patch holds a point
// of a piece, and the patch's frame.
#pragma once
#include "src/read/physics/locate.cuh"
#include "src/read/physics/team.cuh"

namespace bcu {

    // The columns of patch.i and patch.f.
    namespace patch_col {
        constexpr int SIDE = 0, FACE = 1, SURFACE = 2, CHART = 3, UNIFORM = 4, DIFFUSE_AVERAGE = 5, BOX = 6, DARK = 7,
                      LEAVING_FIRST = 8, ARRIVING_FIRST = 9, I = 10;
        // patch.f: area frame t1(3) t2(3) m(3) normal(3) rho(3) emitted(3) measure centroid(3) radius half(2) volume extent(3)
        constexpr int AREA = 0, T1 = 1, T2 = 4, M = 7, NORMAL = 10, RHO = 13, EMITTED = 16, MEASURE = 19, CENTROID = 20, F = 30;
    }  // namespace patch_col

    // The pieces or fragments a thread goes through one after another before a line is left to a warp (the warp takes 32 a step). A thread's candidate is one test of a
    // polygon or of a few planes (some dozens of cycles with their loads); the hand-over is a record in a list, the line's context loaded again and the lookups started
    // again (about eight candidates' worth), after which the warp needs a step a 32 candidates: so a line of more than 8 candidates is cheaper in the warp.
    constexpr int LOOKUP_FEW = 8;
    // What a search that left the line to a warp answers (a fragment number is never negative; -1: no fragment).
    constexpr int FRAGMENT_LATER = -2;

    // Whether the fragment f (the cell's local number) holds the face coordinates st (the half-open rule of its polygon).
    BCU_FN bool fragment_holds(const SceneView& s, int cell, int f, float2 st) {
        const int l = s.frag_st_cell_first[cell] + f;
        const int b = s.frag_st_first[l];
        return holds_half_open(s.frag_st + 2 * b, s.frag_st_first[l + 1] - b, st);
    }

    // The distance from the point to the fragment's centroid.
    BCU_FN float fragment_distance(const SceneView& s, int cell, int f, float3 point) {
        const float* ff = s.frag_f + 7 * (s.frag_piece_first[cell] + f);
        return length(make3(ff[1], ff[2], ff[3]) - point);
    }

    // For a piece off the faces: in how many of the planes that cross it the fragment's signs differ from the point's.
    BCU_FN int fragment_differ(const SceneView& s, int cell, int f, int cb, int ce, float3 point) {
        const int planes = s.plane_first[cell];
        const int sb = s.signs_first[s.signs_cell_first[cell] + f];
        int differ = 0;
        for (int j = cb; j < ce; ++j) {
            const float* pl = s.plane + 4 * (planes + s.crossing[j]);
            const int sign = (dot(make3(pl[0], pl[1], pl[2]), point) - pl[3]) >= 0.0f ? 1 : -1;
            differ += s.signs[sb + (j - cb)] != sign ? 1 : 0;
        }
        return differ;
    }

    // The run [*b, *e) of the by-entry table the key (piece, entry piece) names (its row's run in the cell's ascending table); empty where there is no such key.
    BCU_FN void entry_fragments(const SceneView& s, int cell, int row, int piece, int entry_piece, int* b, int* e) {
        int lo = s.piece_key_first[row], hi = s.piece_key_first[row + 1], key = -1;
        while (lo < hi) {
            walk_add(WC_CLS_KEY_STEPS, 1);
            cls_count(2, 1);
            const int mid = (lo + hi) / 2;
            const int kp = s.by_entry_key[2 * mid], ke = s.by_entry_key[2 * mid + 1];
            if (kp < piece || (kp == piece && ke < entry_piece)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < s.piece_key_first[row + 1] && s.by_entry_key[2 * lo] == piece && s.by_entry_key[2 * lo + 1] == entry_piece) {
            key = lo;
        }
        if (key < 0) {
            *b = *e = 0;
            return;
        }
        const int l = s.by_entry_frag_cell_first[cell] + (key - s.by_entry_key_first[cell]);
        *b = s.by_entry_frag_first[l];
        *e = s.by_entry_frag_first[l + 1];
    }

    // The fragment of the piece (the cell's local numbers) that holds the point, or -1 (PatchSet::find's first half). The candidates are gone through by the team
    // SIZE at a time: the first that holds the point (the lowest place in the list), else the least by (differ, distance) with the lower place at a tie. A thread alone
    // (SoloTeam) with `few` >= 0: where the piece has more candidates than that, none is looked at and FRAGMENT_LATER is the answer (a warp then takes the line).
    template <class Team>
    BCU_FN int find_fragment(const Team& team, const SceneView& s, int cell, int piece, float3 point, int entry_piece, int few = -1) {
        const int lane = team.lane();
        const int row = s.piece_first[cell] + piece;
        const int list = s.piece_frag_cell_first[cell] + piece;
        const int begin = s.piece_frag_first[list], end = s.piece_frag_first[list + 1];
        const int face = s.piece_face[row];
        int differ = 0, at = 0x7fffffff;  // (the least so far: differ, distance and place in the list)
        float distance = INF;
        if (face >= 0) {
            const float2 st = face_coords(load_face(s, cell, face), point);
            // The fragments of (piece, entry piece): the key among the piece's own keys.
            int b, e;
            entry_fragments(s, cell, row, piece, entry_piece, &b, &e);
            if (e - b == 1) {
                return s.by_entry_frag[b];  // (one fragment under the pair: the loop below returns it whether or not it holds the point)
            }
            if (e > b) {
                if (few >= 0 && e - b > few) {
                    return FRAGMENT_LATER;
                }
                for (int base = b; base < e; base += Team::SIZE) {
                    const int k = base + lane;
                    walk_add(WC_CLS_ENTRY_FRAGS, k < e ? 1 : 0);
                    cls_count(3, k < e ? 1 : 0);
                    const int f = k < e ? s.by_entry_frag[k] : -1;
                    const unsigned hit = team.ballot(k < e && fragment_holds(s, cell, f, st));
                    if (hit != 0u) {
                        return team.pick(f, first_lane(hit));
                    }
                }
                return s.by_entry_frag[b];
            }
            // No fragment under that entry piece: the fragment of the piece that holds the face coordinates, else the nearest by centroid.
            if (few >= 0 && end - begin > few) {
                return FRAGMENT_LATER;
            }
            for (int base = begin; base < end; base += Team::SIZE) {
                const int k = base + lane;
                walk_add(WC_CLS_PIECE_FRAGS, k < end ? 1 : 0);
                cls_count(3, k < end ? 1 : 0);
                const int f = k < end ? s.piece_frag[k] : -1;
                const unsigned hit = team.ballot(k < end && fragment_holds(s, cell, f, st));
                if (hit != 0u) {
                    return team.pick(f, first_lane(hit));
                }
            }
            for (int k = begin + lane; k < end; k += Team::SIZE) {
                const float d = fragment_distance(s, cell, s.piece_frag[k], point);
                if (d < distance) {
                    distance = d;
                    at = k;
                }
            }
            team.least(&differ, &distance, &at);
            return at == 0x7fffffff ? -1 : s.piece_frag[at];
        }
        // A piece off the faces: its fragment is the one whose signs against the planes that cross it are the point's;
        // where none has them, the one that differs in the fewest planes, the nearest by centroid among those.
        if (few >= 0 && end - begin > few) {
            return FRAGMENT_LATER;
        }
        const int cl = s.crossing_cell_first[cell] + piece;
        const int cb = s.crossing_first[cl], ce = s.crossing_first[cl + 1];
        differ = 0x7fffffff;
        for (int base = begin; base < end; base += Team::SIZE) {
            const int k = base + lane;
            const int f = k < end ? s.piece_frag[k] : -1;
            int mine = 0x7fffffff;
            if (k < end) {
                walk_add(WC_CLS_OFF_FRAGS, 1);
                cls_count(3, 1);
                walk_add(WC_CLS_OFF_PLANES, ce - cb);
                mine = fragment_differ(s, cell, f, cb, ce, point);
            }
            const unsigned hit = team.ballot(mine == 0);
            if (hit != 0u) {
                return team.pick(f, first_lane(hit));
            }
            if (k < end) {
                const float d = fragment_distance(s, cell, f, point);
                if (mine < differ || (mine == differ && d < distance)) {
                    differ = mine;
                    distance = d;
                    at = k;
                }
            }
        }
        team.least(&differ, &distance, &at);
        return at == 0x7fffffff ? -1 : s.piece_frag[at];
    }

    // The patch (the cell's local number) of a fragment on `side` (+1 front, -1 back); -1 none.
    BCU_FN int fragment_patch(const SceneView& s, int cell, int fragment, int side) {
        if (fragment < 0) {
            return -1;
        }
        return s.frag_i[3 * (s.frag_piece_first[cell] + fragment) + (side > 0 ? 1 : 2)];
    }

    // The patch (the cell's local number) a point of `piece`, met on `side` (+1 front, -1 back), lies on; -1 none.
    template <class Team>
    BCU_FN int find_patch(const Team& team, const SceneView& s, int cell, int piece, int side, float3 point, int entry_piece) {
        return fragment_patch(s, cell, find_fragment(team, s, cell, piece, point, entry_piece), side);
    }

}  // namespace bcu
