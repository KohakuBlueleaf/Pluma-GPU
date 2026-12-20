// The state of a thread of the walk of the last lines (programs/walk.cu __raygen__tail): the path it goes on with, the stack of the paths it keeps for later, and where
// what does not fit goes (the pool). Device only.
#pragma once
#include "src/read/physics/spawn.cuh"

namespace bcu {

    struct TailThread {
        Packet next;                  // the first child an event gave: the path the thread walks next
        Packet stack[TAIL_STACK];     // the other children, the last put taken first
        int depth;
        bool have_next;
#ifdef BCU_TAIL_COUNTERS
        TailRecord rec;
        int next_depth, stack_depth[TAIL_STACK], cur_depth, line_passes;
#endif
    };

    // The children of a line's event or smooth pass: the first goes on in the thread, the next on its stack, any more to the pool.
    struct TailSink {
        static constexpr bool DEFERS_SHELL = false;  // the walk of the last lines decides the rule in the thread, at the line's first trace
        TailThread* thread;
#ifdef BCU_TAIL_COUNTERS
        __device__ inline void note(int section, long long cycles) const { thread->rec.cycles[section] += static_cast<unsigned long long>(cycles); }
        __device__ inline void trace() const { ++thread->rec.traces; }
        __device__ inline void at_pass(int passes) const { thread->line_passes = passes; }
#endif
        __device__ inline void put(const Spawning& sp, const Child& c) const {
            const Packet p = child_packet(sp, c);
#ifdef BCU_TAIL_COUNTERS
            const int born = thread->cur_depth + thread->line_passes + 1;
#endif
            if (!thread->have_next) {
                thread->next = p;
                thread->have_next = true;
#ifdef BCU_TAIL_COUNTERS
                thread->next_depth = born;
#endif
            } else if (thread->depth < TAIL_STACK) {
#ifdef BCU_TAIL_COUNTERS
                thread->stack_depth[thread->depth] = born;
#endif
                thread->stack[thread->depth++] = p;
            } else {
                put_packet(sp.pool, p);
                atomicAdd(sp.pool.count + PP_TAIL_OVER, 1);
            }
        }
    };

}  // namespace bcu
