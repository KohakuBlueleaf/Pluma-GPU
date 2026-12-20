// The flat arrays of the position pieces on the device (private to frontend/triangles/optix): plain structures read by
// the host side (pieces_host.cpp) and the kernels (piece_items.cu, piece_fragments.cu, piece_joins.cu, piece_order.cu).
#pragma once
#include <cuda_runtime.h>

#include "../walk/walk_arrays.hpp"

namespace bolt::device_pieces {

    using device_walk::V2;
    using device_walk::V3;

    // The kernels' room: the corners of a polygon being clipped and of an item's square, and the fragments a thread
    // holds.
    constexpr int ROOM = 32, ITEM_ROOM = 12, STACK = 24;
    // The most corners two fragments are joined to: the table of the empty space holds 24 of a polygon it cuts further.
    constexpr int JOIN_ROOM = 16;
    // The low bits of a fragment's key: its place in its item, and the sides of the lines that cut it.
    constexpr int SEQ_BITS = 16, CUT_BITS = 22, LABEL_BITS = 2;

    // A face: its plane, its grid and its cut lines.
    struct PlaneFace {
        V3 origin, eu, ev;
        int nu, nv, cut, cuts;
    };
    struct CutLine {
        V2 n, q, a, b;
    };
    // A part: its faces (b: -1, exposed), its grid cells of face a (wide x high from (u0, v0)) as slots, the number of
    // the first grid cell of each side among all the faces' parts, and the area of one unit of each face.
    struct PartIn {
        int a, b, slot, u0, v0, wide, high;
        unsigned base_a, base_b;
        Real scale_a, scale_b;
    };
    // A polygon of a part's sets, in the part's order of kinds.
    enum Kind { REGION, BLOCKED, OWN, OTHER };
    struct Source {
        int vertex, count, part, kind;
    };
    // A grid cell of face a and (a shared part) one of face b: their common polygon in a's (s, t), and the least
    // area (the world's) of a piece there.
    struct Item {
        int part, slot, iu, iv, ou, ov, n;
        Real floor;
        V2 v[ITEM_ROOM];
    };
    // Tile (u, v) of the wide x wide an item's box is divided in, a thread's work: the fewer the covers of the item
    // (first to end among the sorted), the fewer its tiles.
    struct Tile {
        // With one polygon of the part's region.
        int item, first, end, wide, u, v, source;
    };
    // Fewer covers than this a tile in the mean, up to so many tiles a side.
    constexpr int TILE_COVERS = 2, TILES_WIDE = 8;
    // The fragments a warp of split_items holds, and the warps of a kernel whose warps take their work as they go: no
    // more than the device runs at once, and no more than one for so many tiles.
    constexpr int POOL = 128, TILES_A_WARP = 1;
    int warps_for(int count, int each);
    // A fragment of an item: convex, of one contact class and one side of each line that cuts it.
    struct Fragment {
        int item, label, seq, n, at, root;
        // The sides of the lines that cut it; a cover's: which of its edges run along another cover.
        unsigned bits;
        Real area;
        V2 lo, hi;
    };
    // A polygon of a piece as one side sees it, and the sums of its centroid's key.
    struct SidePolygon {
        int n, at;
        Real area, total, moment;
    };
    // A piece of one side before the numbering.
    struct FoundPiece {
        int first, polygons, corners, root, side, item;
        Real area;
    };
    struct Dropped {
        int part, side, iu, iv;
        unsigned base;
        Real area;
    };

    // A fragment held while it is divided, of tile `tile`: what is left of it (corners v), the cover that divides it
    // and those of its edges yet to cut it (`found`; without it the cover is yet to be found, from `next` on).
    struct Held {
        int n, next, label, tile;
        unsigned edges;
        bool found;
        V2 v[ROOM];
    };

    // A buffer too small (made again, larger), and a room too small (the host makes the pieces).
    constexpr int FULL_FRAGMENTS = 1, FULL_CORNERS = 2, REFUSED_ROOM = 4, REFUSED_STACK = 8, REFUSED_KEY = 16,
                  FULL_TILES = 32, FULL_PAIRS = 64;
    struct Counters {
        int items, tiles, covers, fragments, cut, corners, pairs, round, taken, pieces, dropped, polygons,
            piece_corners, full;
    };

    // Two places of one group.
    struct Pair {
        int a, b;
    };
    // The sorted fragments while they are joined, by place: the fragment, its group's first place, its pairs and the
    // first of them, what it was joined into (itself: nothing), whether the last round joined it or left it waiting
    // (then its component), what it can be joined with (a round's and the next one's); by group its box.
    struct Joins {
        int count, pair_room;
        int* order;
        int* group;
        int* rows;
        int* first;
        int* into;
        int* waits;
        unsigned long long* pick[2];
        unsigned* boxes;
        Pair* pairs;
    };

    struct PieceArrays {
        const PlaneFace* faces;
        const CutLine* cuts;
        const PartIn* parts;
        const Source* sources;
        const V2* given;
        int part_count, source_count, slot_count;
        // The sources' polygons in a's (s, t), counter-clockwise, and their boxes.
        V2* placed;
        V2* lo;
        V2* hi;
        // The sources each slot meets: from slot_first[slot], in the sources' order (the low half of each).
        const unsigned long long* met;
        const int* slot_first;
        // The items, and those that exist in order.
        Item* items;
        int* work;
        int item_count;
        // By item: the sources of its grid cell but the region's (the first pair of each, pairs in all), the area each
        // kind of them has within its share, and whether they divide it.
        const int* meeting_first;
        int meeting_count;
        Real* covered;
        int* divided;
        // The polygons that divide the items, joined where they may be: in the order of their keys (item, kind).
        Fragment* covers;
        const unsigned long long* cover_keys;
        const int* cover_order;
        int cover_count;
        // The divided items' tiles.
        Tile* tiles;
        int tile_count, tile_room;
        // What each warp of split_items holds, POOL each, and each thread of cut_fragments, STACK each; the fragments
        // some line cuts.
        Held* held;
        int* cut_list;
        Fragment* fragments;
        V2* corners;
        // Counts the fragments (one of `count`'s).
        int* made;
        int fragment_room, corner_room;
        // By part and contact class: its area in a's (s, t) and its box (ordered bits, lo then hi).
        Real* class_area;
        unsigned* class_box;
        Counters* count;
        // The members of numerics() of these names.
        Real polygon_vertex_merge, convex_touch_overlap, canonical_vertex_merge, canonical_collinear, component_edge,
            cut_meets_leaf, piece_sliver, piece_polygon_sliver;
    };
    // The numbered pieces on the device.
    struct PieceOut {
        int* face;
        int* part;
        int* iu;
        int* iv;
        Real* area;
        int* twin;
        // Each piece's first polygon, each polygon's first corner (one more at the end of both), the corners.
        int* polygon_first;
        int* corner_first;
        V2* corners;
    };

    // Each source placed in a's (s, t), and the slots it meets counted.
    void place_sources(const PieceArrays& a, int* counts, cudaStream_t s);
    // The slot and source of each pair, and the pairs of each slot counted.
    void list_pairs(const PieceArrays& a, const int* first, int pairs, unsigned long long* keys, int* slot_counts,
                    cudaStream_t s);
    void sort_keys(unsigned long long* keys, unsigned long long* sorted, int count, int bits, cudaStream_t s);
    void sort_pairs(unsigned long long* keys, unsigned long long* sorted, int* values, int* sorted_values, int count,
                    int bits, cudaStream_t s);
    // The grid cells of the other face each slot may meet counted, then the items made.
    void count_items(const PieceArrays& a, int* counts, cudaStream_t s);
    void make_items(const PieceArrays& a, const int* first, int* exists, int* meetings, cudaStream_t s);
    void list_items(const PieceArrays& a, const int* exists, const int* place, cudaStream_t s);

    // A thread a source and item: the area they share summed by item and kind; what they share, for the items divided,
    // as fragments (its kind but the region's as the label), with their keys.
    void cover_areas(const PieceArrays& a, cudaStream_t s);
    void list_covers(const PieceArrays& a, cudaStream_t s);
    void cover_keys(const PieceArrays& a, int count, unsigned long long* keys, int* ids, cudaStream_t s);
    // The items of one contact class as they are, the rest listed; those divided; all cut by the faces' lines.
    void cover_items(const PieceArrays& a, cudaStream_t s);
    // Each cover's edges that run along another's of its item marked; those items' tiles listed, then divided.
    void mark_shared(const PieceArrays& a, cudaStream_t s);
    void list_tiles(const PieceArrays& a, cudaStream_t s);
    void split_items(const PieceArrays& a, cudaStream_t s);
    // Of the first `count` fragments those some line meets listed; the `count` listed cut.
    void list_cuts(const PieceArrays& a, int count, cudaStream_t s);
    void cut_fragments(const PieceArrays& a, int count, cudaStream_t s);
    // The fragments' keys (item, class, sides, place); all bits set: of a class that does not exist.
    void fragment_keys(const PieceArrays& a, int count, unsigned long long* keys, int* ids, cudaStream_t s);

    // The fragments of one key but for the place in it (a group) joined. By place among the sorted fragments: the
    // group's first place and those of it before this one (the pairs of each place, the first of each); then the pairs
    // of a group near each other listed; a round joins those it can (a.count->round: one more than the last that had
    // any).
    void place_groups(const PieceArrays& a, const Joins& g, const unsigned long long* keys, const int* order,
                      cudaStream_t s);
    void near_pairs(const PieceArrays& a, const Joins& g, int pairs, cudaStream_t s);
    void join_round(const PieceArrays& a, const Joins& g, int pairs, int round, cudaStream_t s);
    // The connected components of what is left of each group: every fragment's root, each root's area.
    void find_components(const PieceArrays& a, const Joins& g, int pairs, cudaStream_t s);

    // Each component's polygons in their canonical form, for each side; the pieces of each side; their numbering.
    void side_polygons(const PieceArrays& a, int count, SidePolygon* polygons, unsigned long long* keys, int* ids,
                       cudaStream_t s);
    void find_pieces(const PieceArrays& a, const unsigned long long* keys, const int* order, int count,
                     const SidePolygon* polygons, FoundPiece* found, unsigned long long* piece_keys, int* piece_ids,
                     int* where, Dropped* dropped, cudaStream_t s);
    void count_pieces(const FoundPiece* found, const int* order, int count, int* rank, int* polygons, int* corners,
                      cudaStream_t s);
    void write_pieces(const PieceArrays& a, const FoundPiece* found, const int* order, int count, const int* rank,
                      const int* where, const int* sorted_polygons, const SidePolygon* polygons,
                      const int* corner_place, const PieceOut& out, cudaStream_t s);

}  // namespace bolt::device_pieces
