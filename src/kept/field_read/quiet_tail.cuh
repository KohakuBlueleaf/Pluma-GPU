// The ordinary ray-only stratum never consumes a field row. Trace geometry
// and return zero only after proving an absorption or a diffuse terminal.
// Any ambiguous state gets its original query back, including its key.
__device__ bool quiet(kept_gpu::Geometry g, const Cell* cells, Tail q, TailResult& r) {
    if (q.cell < 0) return true;
    if (q.read_row || q.observe || (q.word >> 63)) return false;
    int face = -1;
    Vec2 st{};
    int piece = (q.word & (1ull << 34)) ? int(q.word & 0xffffffu) : int(unsigned(q.word));
    while (r.steps < q.remaining) {
        const auto& meta = cells[q.cell];
        const auto& c = g.cells[q.cell];
        const auto& t = meta.answer;
        if (!t.covered || !c.lends || (meta.emitter && !q.connected)) return false;
        if (piece >= 0 && (t.pieces[piece].flags & AnswerTables::HOST_MEETING)) return false;
        LineMeeting m;
        if (!kept_gpu::content(g, c, face, st, piece, kept_gpu::local(c, q.point - c.origin),
                               kept_gpu::local(c, q.direction), m))
            return false;
        ++r.steps;
        if (m.kind == LineMeeting::Kind::SURFACE) {
            const auto& p = t.pieces[m.piece];
            if ((p.flags & AnswerTables::HOST_MEETING) || p.lines != 0) return false;
            r.cell = q.cell;
            r.status = TailResult::Done;
            return true;
        }
        if (m.kind == LineMeeting::Kind::ABSORBED) {
            r.status = TailResult::Done;
            return true;
        }
        q.key = mix64(q.key ^ 0x51ed2701f3a5c2b7ULL);
        q.point = c.origin + resident::world(c, m.point);
        kept_gpu::Query next{q.point, q.direction, m.st, q.key, q.cell, m.face, -1, c.face + m.face};
        kept_gpu::Hit hit;
        if (!kept_gpu::next(g, next, hit)) return false;
        r.empty += hit.empty;
        if (hit.cell < 0) {
            r.status = q.black_escape ? TailResult::Done : TailResult::Escape;
            return true;
        }
        q.cell = hit.cell;
        q.point = hit.point;
        face = hit.face;
        st = hit.st;
        piece = -1;
    }
    r.status = TailResult::Limit;
    return true;
}

// One global reservation per block. Each warp appends its unresolved
// ordinals to the shared queue with one ballot and one shared atomic.
__global__ void quiet_wave(kept_gpu::Geometry g, const Cell* cells, const Tail* in, int n,
                           TailResult* result, int* order, unsigned* total) {
    __shared__ unsigned count, base;
    __shared__ int pending[128];
    if (!threadIdx.x) count = 0;
    __syncthreads();
    const unsigned lane = threadIdx.x % 32;
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    TailResult r;
    bool again = false;
    if (i < n) {
        again = !quiet(g, cells, in[i], r);
        if (!again) result[i] = r;
    }
    const unsigned mask = __ballot_sync(0xffffffffu, again);
    unsigned slot = 0;
    if (!lane && mask) slot = atomicAdd(&count, __popc(mask));
    slot = __shfl_sync(0xffffffffu, slot, 0);
    if (again) pending[slot + __popc(mask & ((1u << lane)-1))] = i;
    __syncthreads();
    if (!threadIdx.x && count) base = atomicAdd(total, count);
    __syncthreads();
    if (threadIdx.x < count) order[base + threadIdx.x] = pending[threadIdx.x];
}
