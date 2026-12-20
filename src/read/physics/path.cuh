// A path waiting to be walked on (reader.cpp Packet): a line that starts at an event, with the state it carries. The paths wait in a pool of the
// frame's budget; a wave of them is loaded into the lines' arrays (device/lines.cuh) and walked. Compiles for the host and the device.
#pragma once
#include "src/read/physics/lines.cuh"

namespace bcu {

    constexpr std::uint64_t KEY_LINE = 0x2545f4914f6cdd1dULL;      // the key of the line i of an event: mix64(key ^ (KEY_LINE * (i + 1)))
    constexpr std::uint64_t KEY_LATTICE = 0x9e6c63d0876a9a99ULL;   // the key of a lattice line j of an event: mix64(key ^ (KEY_LATTICE * (j + 1)))

    // The most paths one line lets go on besides a camera event's lattice of g x g lines: the branches of a glass (reflection, refraction), the straight
    // pass, a rough law's branch and one line of its narrow lobes.
    constexpr int PATH_FAN = 4;

    struct Packet {
        float4 origin;     // world start (w unused)
        float4 direction;  // world direction (w unused)
        float4 weight;     // the line's weight (w unused)
        std::uint64_t key, stream;
        int pixel, start_cell, start_piece, steps, events, chain, flags, pushes;
        float share, hit_share, branch_gain;
        int rep;  // the repetition the path belongs to
    };

    // The ints of the pool's `count`: the size, the events whose field-law line draws a mixture of wide lobes (not read), the paths the pool had no room for, the
    // slots filled since the last reading whose lattice of lines is still owed (the pool keeps its places), and the events the walk of the last lines went on past.
    // PP_PASS_USED / PP_PASS_LIMIT: the passes past smooth events the step's walk has taken and may take (written by take_kernel). PP_OWED_ALL, PP_GIVEN_EARLY, PP_GIVEN_LATE: the
    // lattices the events owed, and those given before the reading of the last batch and at a reading (the sum of the two is the first). PP_EARLY_ROOM: the lines the lattices
    // given before a reading may still take.
    enum PoolField : int {
        PP_TOP = 0, PP_MIXTURE, PP_DROPPED, PP_OWED, PP_PASSED, PP_PASS_USED, PP_PASS_LIMIT, PP_OWED_ALL, PP_GIVEN_EARLY, PP_GIVEN_LATE, PP_EARLY_ROOM,
        // The walk of the last lines in one launch (programs/walk.cu __raygen__tail): the paths the launch began with (the pool's places before PP_TAIL_BASE), the next of them to take, the slots
        // it may still fill, and its account: the launches made, the paths it walked, the paths that went back to the pool from a thread (at its bound, or when the slots were used up), the
        // children that did not fit a thread's stack, and the deepest stack; of the last launch the longest thread's time (thousands of clock cycles) and the most lines a thread walked.
        PP_TAIL_BASE, PP_TAIL_TAKE, PP_TAIL_ROOM, PP_TAIL_LAUNCHES, PP_TAIL_PATHS, PP_TAIL_SPILLED, PP_TAIL_OVER, PP_TAIL_DEPTH, PP_TAIL_LONGEST, PP_TAIL_MOST,
        // The steps' walk with threads that take lines (`--walk`): the next line of the step's list to take.
        PP_WALK_TAKE,
        // The pool's two stacks (docs/design.md, why the pool cannot overflow): PP_TOP is the size of the stack of the paths that cannot owe a lattice (a reader's line, PF_READER: from the array's
        // start up), PP_MIXED how many of its lowest places hold paths whose class is not known (what the walk of the last lines left: they are taken as if they could owe one), PP_TOP1 the size
        // of the stack of the paths that can (from the array's end down); PP_SINGLE is 1 while the walk of the last lines runs (every path is put on the first stack).
        PP_TOP1, PP_MIXED, PP_SINGLE, PP_COUNT
    };

    // The pool: a stack of waiting paths; `count` is the size (PoolField), the capacity is the allocation's.
    struct PathPool {
        Packet* packet;
        int* count;
        int capacity;
        int fan;        // the most paths one line gives
    };

    // The place k of the pool's list when the first stack holds n0 paths (the first stack from the start of the array, then the second from its end).
    __host__ __device__ inline int pool_place(const PathPool& pool, int n0, int k) { return k < n0 ? k : pool.capacity - 1 - (k - n0); }

}  // namespace bcu
