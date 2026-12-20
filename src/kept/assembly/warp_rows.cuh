// Projected terms within a leaf have distinct row keys. Distribute them
// across lanes, with a warp barrier between consecutive leaves. The only
// races are on empty hash slots and on output offsets, never on FP32 sums.
constexpr int warpHash = 4096, warpFaces = 512, warps = 4;
#include "ordered.cuh"
template <bool ordered, bool runs = false>
__global__ void finish_rows(View v, int begin, int first, int count, const LeafResult* results, const Summary* packed,
                            const Group* groups, const Block* blocks, Line* hash, Answer* answers, Line* lines,
                            int* total, int space) {
#ifdef BOLT_ASSEMBLY_TELEMETRY
    telemetry::Trace trace(2, first);
#endif
    constexpr unsigned full = 0xffffffffu;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int i = blockIdx.x * warps + warp;
    if (i >= count)
        return;
    int square = first + i;
    auto* table = hash + i * warpHash;
    __shared__ Workspace scratch[warps];
    Group* faces = scratch[warp].faces;
    for (int k = lane; k < warpFaces; k += 32)
        faces[k] = {-2, {}};
    __syncwarp();
    Answer out{};
    Real mass = 0, depth = 0;
    int entries = 0;
    bool failed = false;
    for (int l = v.offsets[square]; l < v.offsets[square + 1]; ++l) {
        LeafResult local;
        if (packed)
            packed[l - begin].restore(local);
        const auto& leaf = packed ? local : results[l - begin];
        const auto& r = leaf.r;
        if (r.count < 0) {
            failed = true;
            break;
        }
        const auto& a = v.patterns[(~v.items[l].patch) / 2];
        Real w = a.weight;
        if (!lane)
            accumulate_leaf(out, a, leaf, mass, depth);
        bool bad = false;
        for (int j = lane; j < r.groups; j += 32) {
            auto g = groups[r.groupStart + j];
            if (g.face + 1 >= warpFaces) {
                bad = true;
                break;
            }
            auto& f = faces[g.face + 1];
            f.face = g.face;
            for (int k = 0; k < 4; ++k)
                f.quarter[k] += w * g.quarter[k];
        }
        int block = leaf.first;
        int contiguous = runs ? int(packed[l - begin].valid) - 1 : 0;
        for (int j = 0; j < leaf.terms;) {
            // Row keys within one leaf are distinct. Consecutive blocks
            // therefore commute, but the next leaf must wait at the barrier.
            int span = runs ? min(4, max(1, contiguous)) : 1;
            bool added = false;
            if (lane < 8 * span && j + lane < leaf.terms) {
#ifdef BOLT_ASSEMBLY_TELEMETRY
                telemetry::sample(2);
#endif
                auto term = blocks[block + lane / 8].terms[lane % 8];
                auto line = term.line;
                int slot = (unsigned(line.key) * 2654435761u) >> 20;
                int old = -1;
                int tries = 0;
                for (; tries < warpHash; ++tries) {
                    old = atomicCAS(&table[slot].key, -1, line.key);
                    if (old < 0 || old == line.key)
                        break;
                    slot = (slot + 1) % warpHash;
                }
                if (tries == warpHash)
                    bad = true;
                else {
                    added = old < 0;
                    for (int t = 0; t < 5; ++t) {
                        Real val = added ? line.v[t] : table[slot].v[t] + line.v[t];
                        for (int k = 1; k < term.repeat; ++k)
                            val += line.v[t];
                        table[slot].v[t] = val;
                    }
                }
            }
            entries += __popc(__ballot_sync(full, added));
            j += 8 * span;
            contiguous -= span;
            if (j < leaf.terms)
                block = blocks[block + span - 1].next;
        }
        __syncwarp();
        if (__any_sync(full, bad) || entries >= warpHash) {
            failed = true;
            break;
        }
    }
    int start = 0;
    if (!failed && !lane)
        start = atomicAdd(total, entries);
    start = __shfl_sync(full, start, 0);
    if (failed || start + entries > space) {
        if (!lane)
            answers[square].count = -1;
        return;
    }
    unsigned lower = (1u << lane) - 1;
    if constexpr (!ordered) {
        int dest = start;
        for (int k = lane; k < warpHash; k += 32) {
            bool keep = table[k].key >= 0;
            unsigned mask = __ballot_sync(full, keep);
            if (keep)
                lines[dest + __popc(mask & lower)] = table[k];
            dest += __popc(mask);
        }
    }
    // Compact the face table in ascending order before the ordered
    // chi-square calculation. Each write goes to its own or an earlier slot.
    int n = 0;
    for (int k = lane; k < warpFaces; k += 32) {
        Group g = faces[k];
        unsigned mask = __ballot_sync(full, g.face != -2);
        __syncwarp();
        if (g.face != -2)
            faces[n + __popc(mask & lower)] = g;
        n += __popc(mask);
        __syncwarp();
    }
    if (!lane) {
        out.start = start;
        out.count = entries;
        out.distance = mass > 0 ? depth / mass : 0;
        Real row[4]{}, sum = 0;
        for (int s = 0; s < 4; ++s)
            for (int j = 0; j < n; ++j) {
                Real x = faces[j].quarter[s];
                row[s] += x;
                sum += x;
            }
        if (sum > 0)
            for (int s = 0; s < 4; ++s)
                for (int j = 0; j < n; ++j) {
                    Real col = 0;
                    for (int k = 0; k < 4; ++k)
                        col += faces[j].quarter[k];
                    Real rc = row[s] * col;
                    if (rc > 0) {
                        Real d = faces[j].quarter[s] - rc / sum;
                        out.spread += d * d / rc;
                    }
                }
        answers[square] = out;
    }
    if constexpr (ordered) {
        __syncwarp();
        emit_ordered(lane, entries, table, scratch[warp].order, lines + start);
    }
}
