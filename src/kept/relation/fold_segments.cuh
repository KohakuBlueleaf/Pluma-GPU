#pragma once
#include "wavefront.cuh"

namespace bolt::resident::wave {
    // One warp owns a source. Each 32-entry segment sees exactly the state
    // left by its predecessor. Only equal keys serialize within a segment.
    // Straight entries always append in input order, including duplicates.
    constexpr unsigned full_fold = ~0u;
    __device__ inline unsigned peers_for(unsigned tag) {
#if __CUDA_ARCH__ >= 700
        return __match_any_sync(full_fold, tag);
#else
        unsigned left = full_fold, peers = 0;
        while (left) {
            unsigned key = __shfl_sync(full_fold, tag, __ffs(left) - 1);
            unsigned group = __ballot_sync(full_fold, key == tag);
            if (tag == key)
                peers = group;
            left &= ~group;
        }
        return peers;
#endif
    }

    template <bool residues>
    __device__ inline bool fold_segment(Lane& scratch, int* head, int& count, const Entry* src, int length, int lane) {
        const unsigned bit = 1u << lane;
        Entry e = lane < length ? src[lane] : Entry{};
        const bool merge = lane < length && e.group() != Straight;
        const unsigned valid = __ballot_sync(full_fold, merge);
        const unsigned peers = peers_for(e.tag) & valid;
        const bool owner = lane < length && (!merge || lane == __ffs(peers) - 1);
        // Coprime moduli 16 and 31 identify 496 classes. Equal tags still
        // share one owner. Distinct tags in one class form a linked list.
        const unsigned bin = residues ? (e.tag % 16u) + 16u * (e.tag % 31u) : (e.tag * 0x9e3779b9u) >> 23;
        int pos = -1;
        if (owner && merge)
            for (pos = head[bin]; pos >= 0 && scratch.rows[pos].tag != e.tag; pos = scratch.link[pos]) {}
        const bool fresh = owner && pos < 0;
        const unsigned added = __ballot_sync(full_fold, fresh);
        if (count + __popc(added) > max_rows)
            return false;
        if (fresh)
            pos = count + __popc(added & (bit - 1));
        if constexpr (residues) {
            const unsigned writers = peers_for(bin) & added & valid;
            const unsigned prior = writers & (bit - 1);
            if (fresh && merge) {
                // Link to the previous new slot of this class, or the old
                // head. Rank includes straight entries in the slot prefix.
                const unsigned prev = prior ? 1u << (31 - __clz(prior)) : 0;
                scratch.link[pos] = prior ? count + __popc(added & (prev - 1)) : head[bin];
            }
            __syncwarp();
            if (fresh && merge && !(writers & ~(bit | (bit - 1))))
                head[bin] = pos;
        } else if (fresh && merge) {
            scratch.link[pos] = atomicExch(head + bin, pos);
        }
        count += __popc(added);
        Colour sum = e.weight;
        if (owner && !fresh)
            sum = scratch.rows[pos].weight + e.weight;
        if (merge && (peers & (peers - 1))) {
            // All matching lanes execute the same shuffles. Seed the sum
            // with the previous segment before adding any later weight.
            for (unsigned rest = peers & (peers - 1); rest; rest &= rest - 1) {
                const int i = __ffs(rest) - 1;
                Colour w{__shfl_sync(peers, e.weight.x, i), __shfl_sync(peers, e.weight.y, i),
                         __shfl_sync(peers, e.weight.z, i)};
                if (owner)
                    sum = sum + w;
            }
        }
        if (owner)
            scratch.rows[pos] = {e.tag, sum};
        __syncwarp();
        return true;
    }

    template <bool residues, class Counters>
    __global__ void fold_segments(Lane* lanes, int n, Queue q, Counters* counts, Result* results, Entry* rows,
                                  int nr, Event* events, int ne, Stop* stops, int cap) {
        KEPT4_WATCH(Fold);
        constexpr int warps = 4;
        __shared__ int heads[warps][512];
        const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
        int* head = heads[warp];
        Lane& scratch = lanes[blockIdx.x * warps + warp];
        for (;;) {
            int index = lane ? 0 : atomicAdd(&counts->next, 1);
            index = __shfl_sync(full_fold, index, 0);
            if (index >= n)
                return;
            Result r = results[index];
            for (int i = lane; i < 512; i += 32)
                head[i] = -1;
            __syncwarp();
            for (int node = q.roots[index]; node >= 0 && !r.reason;) {
                KEPT4_SAMPLE();
                const auto& a = q.nodes[node];
                const auto& x = a.r;
                if (x.reason) {
                    r.reason = x.reason;
                    r.first = x.first;
                    break;
                }
                if (!lane) {
                    r.dispatched += x.dispatched;
                    r.steps += x.steps;
                    r.cut = r.cut + x.cut;
                    r.absorbed = r.absorbed + x.absorbed;
                    r.sink = r.sink + x.sink;
                    r.unresolved = r.unresolved + x.unresolved;
                }
                if (x.events) {
                    if (r.events == max_events) {
                        r.reason = EventLimit;
                        break;
                    }
                    if (!lane)
                        scratch.events[r.events] = q.events[x.start];
                    ++r.events;
                }
                if (x.stopped) {
                    if (r.stopped == 16) {
                        r.reason = Space;
                        break;
                    }
                    if (!lane)
                        scratch.stops[r.stopped] = q.stops[x.stop];
                    ++r.stopped;
                }
                for (int j = 0; j < x.count; j += 32)
                    if (!fold_segment<residues>(scratch, head, r.count, q.rows + x.first + j, min(32, x.count - j), lane)) {
                        r.reason = Space;
                        break;
                    }
                node = a.child >= 0 ? a.child : a.escape;
            }
            if (!r.reason) {
                if (!lane) {
                    r.first = atomicAdd(&counts->rows, r.count);
                    r.start = atomicAdd(&counts->events, r.events);
                    r.stop = atomicAdd(&counts->stops, r.stopped);
                }
                r.first = __shfl_sync(full_fold, r.first, 0);
                r.start = __shfl_sync(full_fold, r.start, 0);
                r.stop = __shfl_sync(full_fold, r.stop, 0);
                __syncwarp();
                if (r.first + r.count > nr || r.start + r.events > ne || r.stop + r.stopped > cap)
                    r.reason = Space;
                else {
                    for (int j = lane; j < r.count; j += 32)
                        rows[r.first + j] = scratch.rows[j];
                    for (int j = lane; j < r.events; j += 32)
                        events[r.start + j] = scratch.events[j];
                    if (lane < r.stopped)
                        stops[r.stop + lane] = scratch.stops[lane];
                }
            }
            if (!lane)
                results[index] = r;
            __syncwarp();
        }
    }
}
