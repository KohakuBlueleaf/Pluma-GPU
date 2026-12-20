// The flat arrays of the empty space's table on the device (private to frontend/triangles/optix): plain structures read
// by the host side (table_host.cpp, table_rays.cpp) and the kernels (table_reach.cu, table_nodes.cu, table_surfaces.cu,
// table_rays.cu, table_divide.cuh, table_sums.cu).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "../walk/walk_arrays.hpp"

namespace bolt::device_table {

    using device_walk::V2;
    using device_walk::V3;

    // The vertices a face has at most.
    constexpr int FACE_ROOM = 8;
    // The most parts a node's size may stand for along a coordinate (table.cpp's NODE_CAP).
    constexpr int NODE_CAP = 16;
    // A direction square is tested as PARTS x PARTS parts (reach.cpp's).
    constexpr int PARTS = 4;

    struct Box3 {
        V3 lo, hi;
    };
    // A box of directions, with one over its corners' coordinates.
    struct DirectionBox {
        V3 lo, hi, over_lo, over_hi;
    };
    // A face of a region: its rectangle, its frame, the counts of its grid of pieces and its polygon's vertices.
    struct Face {
        V3 origin, eu, ev, normal;
        V3 t1, t2, m;
        V3 vertex[FACE_ROOM];
        // The side its vertices turn to about its normal (1, -1; 0 when it has no area), and its extent from the first.
        Real turn, extent;
        int vertices, region, nu, nv;
    };
    struct Cell {
        // The longest side of its box.
        Real size;
        int K;
    };
    struct Piece {
        V2 centroid, median;
        Real area, polygon_area;
        // Its polygons; its first entry; whether its part is shared (no light of the empty space).
        int polygon, polygons, entry, face, shared;
    };
    struct Loop {
        Real area;
        int vertex, vertices;
    };
    // A piece that sends into the empty space: its box of vertices in its face's frame, its extent and the
    // first of its columns (those of its squares, one after another).
    struct Sender {
        Box3 box;
        Real extent;
        int piece, column;
    };
    // An out-entry: the sender and the square.
    struct Column {
        int sender, square;
    };

    struct TableScene {
        const Face* faces;
        const Cell* regions;
        const Piece* pieces;
        const Loop* polygons;
        const V2* vertices;
        const Sender* senders;
        const Column* columns;
        // By K: the box of directions of each square (coarse) and of each of its parts (fine), from box_first[K].
        const DirectionBox* boxes;
        const int *coarse_first, *fine_first;
        int face_count, piece_count, polygon_count, vertex_count, column_count, words;
        // By column, from table_reach.cu: the faces it can meet, ascending.
        int *meet_first, *meet_face;
        Real c, channel_pad, count_tie, entry_settle;
    };

    // A node (table.cpp's Node) of a column.
    struct Node {
        Real x0, x1, y0, y1, lo, hi;
        int column;
        std::uint8_t px, py, pd, divided;
    };
    struct Leaf {
        Node node;
        Real weight;
        // Where its direction and its sub-directions' mean stand in the square.
        V2 point, mean;
    };
    // What a column's landings add up to besides its entries.
    struct ColumnSums {
        Real sink, lost, depth, landed;
        Real sink_moment[4], lost_moment[4];
    };
    // A place of the hash table of (column, entry).
    struct Slot {
        unsigned long long key;
        Real v[5];
        int pad;
    };

    // Values of the table: the in-entry, the out-entry, the share, its four first moments.
    struct Entries {
        int *rows, *cols;
        Real *vals, *moments;
    };
    constexpr std::size_t ENTRY_BYTES = 2 * sizeof(int) + 5 * sizeof(Real);
    // What the table holds by entry (0 but for the out-entries of the columns).
    struct ByEntry {
        Real *sink, *lost, *spread, *distance, *sink_moment, *lost_moment;
    };
    constexpr std::size_t BY_ENTRY_REALS = 12;

    // The launches of a batch whose nodes are counted.
    constexpr int LEVELS = 32;
    // What the kernels count, and what stops a batch (a buffer full).
    struct Counters {
        // The nodes put in their queue, and those of the launch that divides: [from, to).
        int nodes, from, to;
        int leaves, used, full;
        // By launch, the nodes that waited.
        int launches, waiting[LEVELS];
    };
    constexpr int FULL_NODES = 1, FULL_LEAVES = 2, FULL_SLOTS = 4;

    // A batch's buffers.
    struct Batch {
        // A ring of node_room (a power of two): those divided are written over.
        Node* nodes;
        Leaf* leaves;
        Slot* slots;
        ColumnSums* sums;
        // By column of the batch and class (the faces it can meet, then the sink): the landed shares of its quarters.
        Real* classes;
        Counters* count;
        int node_room, leaf_room, slot_mask;
        int column, columns, class_count;
    };

    // The columns' faces: meet_first holds the counts' running sums (columns + 1), the list is made once it has room.
    // `masks`: 2 words arrays of column_count x words; `behind`: face_count x words, by face those behind its plane;
    // face_counts: 0s.
    void mark_faces(const TableScene& scene, int senders, unsigned int* behind, unsigned int* masks, int* face_counts,
                    cudaStream_t s);
    void list_faces(const TableScene& scene, const unsigned int* masks, cudaStream_t s);
    void running_sums(int* counts, int* first, int n, cudaStream_t s);
    // The first nodes of the batch's columns into the queue, and the next launch's: `width` of those that wait at most.
    void first_nodes(const TableScene& scene, const Batch& batch, cudaStream_t s);
    void next_nodes(const Batch& batch, int width, cudaStream_t s);
    // The table emptied, and its entries in the order (column, entry): the out-entry of each by `column_entry`.
    void clear_sums(const Batch& batch, cudaStream_t s);
    std::size_t sort_bytes(int room);
    void sort_entries(const Batch& batch, int n, unsigned long long* keys, unsigned long long* keys_alt, int* at,
                      int* at_alt, char* scratch, std::size_t scratch_bytes, const int* column_entry, const Entries& to,
                      cudaStream_t s);
    // By column of the batch: its sums, and the spread of its classes (table_effect, exact).
    void finish_columns(const TableScene& scene, const Batch& batch, const int* column_entry, const ByEntry& to,
                        cudaStream_t s);

}  // namespace bolt::device_table
