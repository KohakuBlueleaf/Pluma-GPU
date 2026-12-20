// Only the fields consumed by finish_rows cross the kernel boundary.
// Out-of-range counters use the existing whole-column replay mechanism.
struct Summary {
    int first, groupStart;
    unsigned short tested, receivers, idle, splits, empty, tests, groups, terms, lookups, valid;
    Real sink, lost, mass, depth;
    Vec2 sinkPos, lostPos;
    __device__ void save(const LeafResult& x) {
        const auto& r = x.r;
        if (r.count < 0 || unsigned(r.tested | r.receivers | r.idle | r.splits | r.empty | r.tests | r.groups |
                                    x.terms | x.lookups) > 65535u) {
            valid = 0;
            return;
        }
        valid = 1;
        first = x.first;
        groupStart = r.groupStart;
        tested = r.tested;
        receivers = r.receivers;
        idle = r.idle;
        splits = r.splits;
        empty = r.empty;
        tests = r.tests;
        groups = r.groups;
        terms = x.terms;
        lookups = x.lookups;
        sink = r.sink;
        lost = r.lost;
        mass = r.mass;
        depth = r.depth;
        sinkPos = r.sink_pos;
        lostPos = r.lost_pos;
    }
    __device__ void restore(LeafResult& x) const {
        auto& r = x.r;
        r.count = valid ? 0 : -1;
        if (!valid)
            return;
        x.first = first;
        r.groupStart = groupStart;
        r.tested = tested;
        r.receivers = receivers;
        r.idle = idle;
        r.splits = splits;
        r.empty = empty;
        r.tests = tests;
        r.groups = groups;
        x.terms = terms;
        x.lookups = lookups;
        r.sink = sink;
        r.lost = lost;
        r.mass = mass;
        r.depth = depth;
        r.sink_pos = sinkPos;
        r.lost_pos = lostPos;
    }
};
// Each warp has the same shared bytes for group sums and, after the
// spread calculation, a permutation of its hash slots. Only indices move.
union Workspace {
    Group faces[warpFaces];
    unsigned short order[warpHash];
};
static_assert(warpHash < 65535 && (warpHash & (warpHash - 1)) == 0);
__device__ void emit_ordered(int lane, int count, const Line* table, unsigned short* order, Line* dest) {
    constexpr unsigned full = 0xffffffffu;
    constexpr unsigned short pad = 65535;
    int n = 0;
    for (int j = lane; j < warpHash; j += 32) {
        bool keep = table[j].key >= 0;
        unsigned mask = __ballot_sync(full, keep);
        if (keep)
            order[n + __popc(mask & ((1u << lane) - 1))] = j;
        n += __popc(mask);
    }
    int width = 1;
    while (width < count)
        width *= 2;
    for (int i = count + lane; i < width; i += 32)
        order[i] = pad;
    __syncwarp();
    // Each compare-exchange pair belongs to one lane. Padding sorts last.
    for (int span = 2; span <= width; span *= 2) {
        for (int gap = span / 2; gap; gap /= 2) {
            for (int i = lane; i < width / 2; i += 32) {
                int l = i + (i & -gap), r = l + gap;
                auto x = order[l], y = order[r];
                bool greater = x == pad || (y != pad && table[x].key > table[y].key);
                if (greater == ((l & span) == 0)) {
                    order[l] = y;
                    order[r] = x;
                }
            }
            __syncwarp();
        }
    }
    for (int j = lane; j < count; j += 32)
        dest[j] = table[order[j]];
}
