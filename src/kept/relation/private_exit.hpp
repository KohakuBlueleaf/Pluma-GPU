#pragma once
#include "kept_survey.hpp"
#include <cstddef>
struct CUstream_st;

namespace bolt::resident {
    struct Meta;
    using SourceGrid = SurveyGrid;

    struct ShareCell {
        const SourceGrid* grid;
        const Real* receiver;
        int piece_base, out_base, piece_count, out_count;
    };

    // Successful private probes, before share filtering. OUT, face, private
    // unknown and direction are local to the cell. Each successful probe has unit weight.
    struct PrivateExit {
        int cell, out, face, local;
        Vec2 st;
        Vec3 direction;
        Real weight;
    };

    struct PrivateBatch {
        const Meta* meta;
        const ShareCell* cells;
        const PrivateExit* exits;
        const int* count;
        int capacity, cell_count, piece_count, out_count;
        Real* r_o;  // continuation share at cells[cell].out_base + out
        void* workspace;
    };

    std::size_t private_workspace_bytes(int capacity, int piece_count, int out_count);
    // Enqueue on stream without a host readback. r_o is initially zero.
    void reduce_private(PrivateBatch batch, CUstream_st* stream);
}  // namespace bolt::resident
