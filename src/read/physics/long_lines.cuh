// The record of the long lines (the counting build, BCU_WALK_COUNTERS; research of round 21): for every line that has gone past many smooth events, what it met and how
// it ended, and, for three chosen pixels, every step of their deep lines. The normal build holds the types only. Compiles for the host and the device.
#pragma once
#include "src/read/physics/math.cuh"

namespace bcu {

    // The buckets of the events a line has had at the end of a launch: 0, 1, 2, 3-4, 5-8, 9-16, 17-32, 33-64, 65-128, 129-256, more than 256.
    constexpr int LONG_BUCKETS = 11;
    constexpr int LONG_MIN_EVENTS = 32;

    // Why the walk of a line stopped (LongRecord::reason).
    enum LongReason : int { LL_NOT_SMOOTH = 0, LL_ENDED, LL_OUT, LL_NO_CHILD, LL_BOUND, LL_BUDGET, LL_STEPS };

    struct LongRecord {
        int pixel, events, passes, steps;     // the line's pixel, its events and answers after the launch, the passes of the launch
        int cell, material, end_kind, reason;
        int self_close, same_piece, total_reflect, traces;  // answers nearer than 8 clearances, answers on the start's own piece, glass events with one child, traces of the launch
        float min_t, max_t, sum_t, min_ratio;  // the answers' distances and the least distance over the start's clearance
        // The first answer nearer than 8 clearances: its distance, the cell, plane and face of the piece met and of the piece the line starts from, and the cosine of their normals (world).
        float close_t, close_cos;
        int close_hit_cell, close_hit_plane, close_hit_face, close_start_cell, close_start_plane, close_start_face, close_hit_row, close_start_row;
        float weight[4];                       // the line's weight at the end, then its share
        float contribution;                    // what it adds to its pixel (the mean of the three channels), made at the scatter
        unsigned long long cycles;
    };

    // One step of a followed pixel's deep line: where it was, the normals, the way it went.
    struct FollowStep {
        int pixel, events, steps, info;  // info: the children of the pass (LongReason when it did not pass: -1 not smooth, -2 budget, -3 no child)
        float point[4];                  // world point, the distance of the answer
        float incoming[4], outgoing[4];  // the directions (w: the cosine with the side's normal)
        float side[4], law[4];           // the normals (world), w: the cosine of the incoming direction with the law's
        float weight[4];
        unsigned long long key;
    };

    struct LongLines {
        LongRecord* record;
        int* count;
        int capacity;
        int* slot_record;   // a slot a line: the record of its last launch (-1 none)
        int* slot_bucket;   // the bucket of its events (-1: a camera line, not walked)
        unsigned long long* hist;  // LONG_BUCKETS pairs: lines, thread cycles
        int follow[3];      // the pixels whose deep lines are followed (-1: none)
        FollowStep* steps;
        int* step_count;
        int step_capacity;
    };

    BCU_FN int long_bucket(int events) {
        if (events < 3) {
            return events;
        }
        int b = 3;
        for (int top = 4; events > top && b < LONG_BUCKETS - 1; top *= 2) {
            ++b;
        }
        return b;
    }

}  // namespace bcu
