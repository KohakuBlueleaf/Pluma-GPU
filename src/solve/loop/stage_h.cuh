// Scalar H is the handover followed by the empty-space table. A stable
// radix sort preserves their concatenated order within every destination.
struct StagedH {
    DevScalar h;
    Buf<int> rows, cols, sorted, counts;
    Buf<float> values;
    Buf<PackedScalar::Term> packed;
    Buf<unsigned char> scratch;
    int device = 0;
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;
    std::future<void> submitted;
    ~StagedH() {
        if (submitted.valid()) submitted.wait();
        if (ready) cudaEventDestroy(ready);
        if (stream) cudaStreamDestroy(stream);
    }
    void consume(DevScalar& out, int current, cudaStream_t consumer) {
        if (device != current) throw std::logic_error("staged H device changed");
        submitted.get();
        check(cudaStreamWaitEvent(consumer, ready, 0), "wait for H sort");
        out.rows = h.rows;
        out.nnz = h.nnz;
        std::swap(out.terms.p, h.terms.p);
        std::swap(out.terms.n, h.terms.n);
        std::swap(out.start.p, h.start.p);
        std::swap(out.start.n, h.start.n);
    }
};

__global__ void pack_h_triplets(int n, const int* rows, const int* cols, const float* values,
                                PackedScalar::Term* terms, int* counts) {
    for (size_t i = blockIdx.x*blockDim.x + threadIdx.x; i < size_t(n); i += blockDim.x*gridDim.x) {
        terms[i] = {values[i], cols[i]};
        atomicAdd(counts + rows[i] + 1, 1);
    }
}

__global__ void expand_h(int n, const unsigned* packed, PackedScalar::Term* terms) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        const unsigned word = packed[i];
        terms[i] = {__half2float(__ushort_as_half(static_cast<unsigned short>(word << 3))), int(word >> 13)};
    }
}
std::shared_ptr<StagedH> stage_h(int n, TripletView a, TripletView b, WireCsr wire) {
    auto result = std::make_shared<StagedH>();
    auto* p = result.get();
    check(cudaGetDevice(&p->device), "H device");
    p->submitted = std::async(std::launch::async, [p, n, a, b, wire] {
        const auto begin = std::chrono::steady_clock::now();
        check(cudaSetDevice(p->device), "select H device");
        check(cudaStreamCreateWithFlags(&p->stream, cudaStreamNonBlocking), "H stream");
        check(cudaEventCreateWithFlags(&p->ready, cudaEventDisableTiming), "H event");
        auto st = p->stream;
        const double init_ms = ms_since(begin);
        StageStorage on_stream(st);
        const size_t total = a.cols.size() + b.cols.size();
        if (n <= 0 || n == INT32_MAX || total > INT32_MAX)
            throw std::length_error("H triplet size");
        int m = int(total);
        p->h.rows = n;
        p->h.nnz = m;
        p->h.start.reset(n+1);
        p->h.terms.reset(m);
        if (wire.data) {
            const size_t index_bytes = (n + 1) * sizeof(int);
            if (wire.bytes != index_bytes + m * sizeof(unsigned))
                throw std::invalid_argument("H wire sizes");
            p->scratch.reset(wire.bytes);
            const double alloc_ms = ms_since(begin);
            check(cudaMemcpyAsync(p->scratch.p, wire.data, wire.bytes, cudaMemcpyHostToDevice, st), "H wire");
            check(cudaMemcpyAsync(p->h.start.p, p->scratch.p, index_bytes, cudaMemcpyDeviceToDevice, st), "H offsets");
            expand_h<<<vec_blocks(m), THREADS, 0, st>>>(
                m, reinterpret_cast<const unsigned*>(p->scratch.p + index_bytes), p->h.terms.p);
            check_launch("expand H");
            check(cudaEventRecord(p->ready, st), "H ready");
            std::printf("STAGED_WIRE H bytes=%zu submit_ms=%.3f init_ms=%.3f alloc_ms=%.3f\n", wire.bytes,
                        ms_since(begin), init_ms, alloc_ms - init_ms);
            return;
        }
        p->rows.reset(m);
        p->cols.reset(m);
        p->values.reset(m);
        p->packed.reset(m);
        p->sorted.reset(m);
        p->counts.reset(n+1);
        int bits = 1;
        while (bits < 31 && (1U << bits) < unsigned(n))
            ++bits;
        size_t scan = 0, sort = 0;
        check(cub::DeviceScan::InclusiveSum(nullptr, scan, p->counts.p, p->h.start.p, n+1, st), "H scan size");
        if (m)
            check(cub::DeviceRadixSort::SortPairs(nullptr, sort, p->rows.p, p->sorted.p, p->packed.p, p->h.terms.p, m,
                                                  0, bits, st),
                  "H sort size");
        p->scratch.reset(std::max(scan, sort));
        check(cudaMemsetAsync(p->counts.p, 0, (n+1)*sizeof(int), st), "H clear");
        int offset = 0;
        for (auto src : {a,b}) {
            int count = int(src.cols.size());
            if (src.rows.size() != src.cols.size() || src.vals.size() != src.cols.size())
                throw std::invalid_argument("H triplet shape");
            if (!count)
                continue;
            auto copy = [&](auto dst, const auto& host) {
                check(cudaMemcpyAsync(dst+offset, host.data(), count*sizeof(*dst), cudaMemcpyHostToDevice, st), "H input");
            };
            copy(p->rows.p, src.rows);
            copy(p->cols.p, src.cols);
            copy(p->values.p, src.vals);
            pack_h_triplets<<<vec_blocks(count), THREADS, 0, st>>>(count, p->rows.p+offset, p->cols.p+offset,
                p->values.p+offset, p->packed.p+offset, p->counts.p);
            check_launch("H histogram");
            offset += count;
        }
        check(cub::DeviceScan::InclusiveSum(p->scratch.p, scan, p->counts.p, p->h.start.p, n+1, st), "H scan");
        if (m)
            check(cub::DeviceRadixSort::SortPairs(p->scratch.p, sort, p->rows.p, p->sorted.p, p->packed.p, p->h.terms.p,
                                                  m, 0, bits, st),
                  "H sort");
        check(cudaEventRecord(p->ready, st), "H ready");
        std::fprintf(stderr, "STAGED_H rows=%d terms=%d submit_ms=%.3f\n", n, m, ms_since(begin));
    });
    return result;
}
