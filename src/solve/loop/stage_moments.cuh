// Immutable formula tables arrive as host-owned per-cell vectors. While
// kept is running, upload their records and build stable row order on GPU.
struct StagedMoments {
    int device = 0, n = 0;
    cudaStream_t stream = nullptr;
    Buf<MomentPlan::Element> elements;
    Buf<MomentPlan::Fit> fit;
    Buf<MomentPlan::Term> moments;
    Buf<MomentPlan::Response> responses;
    Buf<int> start, response_start;
    Buf<Gradient> gradients;
    Buf<float4> products, corrected;
    ~StagedMoments() { if (stream) cudaStreamDestroy(stream); }
};

namespace {
    __global__ void moment_counts(int n, const int* destinations, int* counts) {
        for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < n; i += blockDim.x*gridDim.x)
            atomicAdd(counts+destinations[i]+1, 1);
    }

    template<class T>
    void stage_rows(int rows, const std::vector<int>& keys, const std::vector<T>& values,
                    Buf<int>& start, Buf<T>& sorted, cudaStream_t stream) {
        if (keys.size() != values.size() || keys.size() > INT_MAX || rows < 0 || rows == INT_MAX)
            throw std::invalid_argument("moment table shape");
        int n = keys.size();
        start.reset(rows+1);
        sorted.reset(n);
        check(cudaMemsetAsync(start.p, 0, (rows+1)*sizeof(int), stream), "clear moment counts");
        if (!n) return;
        Buf<int> row, ordered;
        Buf<T> terms;
        row.reset(n);
        ordered.reset(n);
        terms.reset(n);
        check(cudaMemcpyAsync(row.p, keys.data(), n*sizeof(int), cudaMemcpyHostToDevice, stream), "moment keys");
        check(cudaMemcpyAsync(terms.p, values.data(), n*sizeof(T), cudaMemcpyHostToDevice, stream), "moment terms");
        int bits = 1;
        while (bits < 31 && (1U<<bits) < unsigned(rows)) ++bits;
        size_t scan = 0, sort = 0;
        auto build = [&](void* scratch) {
            check(cub::DeviceScan::InclusiveSum(scratch, scan, start.p, start.p, rows+1, stream), "moment offsets");
            check(cub::DeviceRadixSort::SortPairs(scratch, sort, row.p, ordered.p, terms.p, sorted.p,
                                                  n, 0, bits, stream), "moment sort");
        };
        build(nullptr);
        Buf<unsigned char> scratch;
        scratch.reset(std::max(scan,sort));
        moment_counts<<<vec_blocks(n),THREADS,0,stream>>>(n, row.p, start.p);
        build(scratch.p);
    }
}

int moment_device() {
    int device;
    check(cudaGetDevice(&device), "moment device");
    return device;
}

std::shared_ptr<StagedMoments> stage_moments(const MomentPlan& p, int device) {
    const auto begin = std::chrono::steady_clock::now();
    check(cudaSetDevice(device), "moment device");
    auto m = std::make_shared<StagedMoments>();
    m->n = p.unknowns;
    m->device = device;
    check(cudaStreamCreateWithFlags(&m->stream, cudaStreamNonBlocking), "moment stream");
    StageStorage on_stream(m->stream);
    auto upload = [&](auto& buffer, const auto& host) {
        buffer.reset(host.size());
        if (buffer.n) check(cudaMemcpyAsync(buffer.p, host.data(), buffer.n*sizeof(*buffer.p),
                                           cudaMemcpyHostToDevice, m->stream), "moment upload");
    };
    upload(m->elements, p.elements);
    upload(m->fit, p.fit);
    const bool grouped = !p.start.empty();
    if (grouped) {
        upload(m->start, p.start);
        upload(m->moments, p.terms);
        upload(m->response_start, p.response_start);
        upload(m->responses, p.responses);
    } else {
        stage_rows(p.rows, p.destinations, p.terms, m->start, m->moments, m->stream);
        stage_rows(m->n, p.response_destinations, p.responses, m->response_start, m->responses, m->stream);
    }
    m->gradients.reset(p.elements.size());
    m->products.reset(p.rows);
    m->corrected.reset(m->n);
    check(cudaStreamSynchronize(m->stream), "stage moments");
    auto bytes = [](const auto& v) { return v.size() * sizeof(v[0]); };
    const auto total =
        bytes(p.elements) + bytes(p.fit) + bytes(p.terms) + bytes(p.responses) +
        (grouped ? bytes(p.start) + bytes(p.response_start) : bytes(p.destinations) + bytes(p.response_destinations));
    std::printf("FIELD_MOMENT_STAGE upload_sort_ms=%.3f grouped=%d h2d_bytes=%zu\n", ms_since(begin), int(grouped),
                total);
    return m;
}

void Solver::bind_moments(StagedMoments& m) {
    auto& s = *impl_;
    if (s.device != m.device || s.n != m.n || !m.start.p)
        throw std::logic_error("incompatible staged moments");
    auto take = [](auto& out, auto& in) {
        std::swap(out.p, in.p);
        std::swap(out.n, in.n);
    };
    take(s.elements, m.elements);
    take(s.fit, m.fit);
    take(s.moments, m.moments);
    take(s.responses, m.responses);
    take(s.moment_start, m.start);
    take(s.response_start, m.response_start);
    take(s.gradients, m.gradients);
    take(s.products, m.products);
    take(s.corrected, m.corrected);
}
