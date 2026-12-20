// Optional bandwidth experiments on the resident, reordered CSR only.
// Keep the original arrays for the ordered post products and controls.
namespace compact {
    __device__ __forceinline__ unsigned bits(float x) {
        return __half_as_ushort(__float2half_rn(x));
    }
    __device__ __forceinline__ float unpack(unsigned x) {
        return __half2float(__ushort_as_half(static_cast<unsigned short>(x)));
    }
    __device__ __forceinline__ void pack_term(float4 v, int i, int* cols, unsigned short* rgb, uint2* small) {
        unsigned col = __float_as_uint(v.w);
        unsigned r = bits(v.x), g = bits(v.y), b = bits(v.z);
        if (rgb) {
            cols[i] = int(col);
            rgb[3*i] = r;
            rgb[3*i+1] = g;
            rgb[3*i+2] = b;
        }
        // 15 + 15 + 14 bits, including signs. Column takes the remaining 20.
        if (small) {
            unsigned x = ((r+1)>>1) | (((g+1)>>1)<<15) | (col<<30);
            unsigned y = ((b+2)>>2) | ((col>>2)<<14);
            small[i] = make_uint2(x,y);
        }
    }
    __global__ void pack_f(int n, const float4* in, int* cols, unsigned short* rgb, uint2* small,
                           const int* exact_count) {
        n = exact_count ? *exact_count : n;
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size_t(n); i += gridDim.x * blockDim.x)
            pack_term(in[i], i, cols, rgb, small);
    }

    struct FPayload {
        float4* terms;
        int* cols;
        unsigned short* rgb;
        uint2* compact;
    };

    __global__ void stitch_f(int n, const int* old_start, const int* old_b_end, FPayload base,
                             const int* start, const int* b_end, DeviceRelation::Csr g, FPayload result) {
        const int lane = threadIdx.x % 32;
        for (int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32; row < n;
             row += blockDim.x * gridDim.x / 32) {
            const int old_begin = old_start[row], new_begin = start[row];
            const int g_begin = g.start[row], g_count = g.start[row + 1] - g_begin;
            const bool affected = g_count != old_start[row + 1] - old_b_end[row];
            const int copy_count = affected ? old_b_end[row] - old_begin : old_start[row + 1] - old_begin;
            for (int i = lane; i < copy_count; i += 32) {
                const int from = old_begin + i, to = new_begin + i;
                result.terms[to] = base.terms[from];
                if (result.compact)
                    result.compact[to] = base.compact[from];
                if (result.rgb) {
                    result.cols[to] = base.cols[from];
                    for (int c = 0; c < 3; ++c)
                        result.rgb[3 * to + c] = base.rgb[3 * from + c];
                }
            }
            if (affected) {
                for (int i = lane; i < g_count; i += 32) {
                    const int from = g_begin + i, to = b_end[row] + i;
                    const float4 v = make_float4(g.rgb[3 * from], g.rgb[3 * from + 1], g.rgb[3 * from + 2],
                                                 __int_as_float(g.index[from]));
                    result.terms[to] = v;
                    pack_term(v, to, result.cols, result.rgb, result.compact);
                }
            }
        }
    }
    struct Terms {
        const uint2* t;
        __device__ __forceinline__ float4 operator()(int k) const {
            uint2 p = __ldcs(t+k);
            unsigned col = (p.x>>30) | ((p.y>>14)<<2);
            return make_float4(unpack((p.x<<1)&0xfffeu), unpack((p.x>>14)&0xfffeu),
                               unpack(p.y<<2), __uint_as_float(col));
        }
        __device__ __forceinline__ float scale() const { return 1.f; }
        float scale_host() const { return 1.f; }
    };
    __global__ void pack_h(int n, const PackedScalar::Term* in, unsigned* packed) {
        for (size_t i = blockIdx.x*blockDim.x + threadIdx.x; i < size_t(n); i += gridDim.x*blockDim.x) {
            auto v = in[i];
            packed[i] = (unsigned(v.col)<<13) | ((bits(v.w)+4)>>3);
        }
    }
    __device__ __forceinline__ float2 load(const unsigned* terms, unsigned k) {
        unsigned p = __ldcs(terms+k);
        return make_float2(unpack(p<<3), __uint_as_float(p>>13));
    }
    __device__ __forceinline__ float2 load(const float2* terms, unsigned k) { return __ldcs(terms+k); }

    // Stable device partition preserves locality within each row-length class.
    __global__ void classify(int n, const int* starts, int* key, int* order) {
        for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += blockDim.x*gridDim.x) {
            int len = starts[i+1] - starts[i];
            key[i] = len > 32 ? 0 : len > 4 ? 1 : len ? 2 : 3;
            order[i] = i;
        }
    }
    __global__ void boundaries(int n, const int* keys, int* ends) {
        int category = threadIdx.x;
        if (category >= 3) return;
        int a = 0, b = n;
        while (a < b) {
            int mid = a+(b-a)/2;
            if (keys[mid] <= category) a = mid+1;
            else b = mid;
        }
        ends[category] = a;
    }
    // terms: the packed words (13 bits of weight, 19 of column) or the plain pairs (weight, column) of a table too large for them.
    template<int W, class T>
    __device__ __forceinline__ void active(int first, int end, const int* order, const int* starts,
                                            const T* terms, const float4* in, float4* out) {
        int lane = threadIdx.x % W;
        int id = (blockIdx.x*blockDim.x + threadIdx.x)/W;
        int step = blockDim.x*gridDim.x/W;
        for (int base = first + id - (threadIdx.x%32)/W; base < end; base += step) {
            int q = base + (threadIdx.x%32)/W;
            int row = q < end ? order[q] : -1;
            float a = 0, b = 0, c = 0;
            if (row >= 0) {
                int stop = starts[row+1];
                for (int j = starts[row]+lane; j < stop; j += W) {
                    auto t = load(terms,j);
                    auto v = __ldg(in + __float_as_int(t.y));
                    a = fmaf(t.x,v.x,a);
                    b = fmaf(t.x,v.y,b);
                    c = fmaf(t.x,v.z,c);
                }
            }
            if constexpr (W > 1) group_sum<W>(a,b,c);
            if (lane == 0 && row >= 0) {
                auto u = in[row];
                out[row] = make_float4(u.x+a,u.y+b,u.z+c,0.f);
            }
        }
    }
    __global__ void k_xu_bucket(Gate gate, int n, int rows, const int* starts, const unsigned* terms,
                               const int* order, const int* ends, const float4* in, float4* out) {
        if (gate.skip()) return;
        int a = ends[0], b = ends[1], c = ends[2];
        active<32>(0,a,order,starts,terms,in,out);
        active<8>(a,b,order,starts,terms,in,out);
        active<1>(b,c,order,starts,terms,in,out);
        for (int q = c + blockIdx.x*blockDim.x + threadIdx.x; q < n; q += gridDim.x*blockDim.x) {
            int row = q < rows ? order[q] : q;
            auto u = in[row];
            out[row] = make_float4(u.x,u.y,u.z,0.f);
        }
    }
    struct Plan {
        Buf<int> cols, order, ends;
        Buf<unsigned short> rgb;
        Buf<uint2> f;
        Buf<unsigned> h;
        int available = 0, mode = 0;
        // A mode asked for, as far as the packings built allow: the widened forms stand for the narrow ones.
        int fit(int request) const {
            if ((request & 2) && !(available & 2) && (available & 1))
                request = (request & ~2) | 1;
            if ((request & 4) && !(available & 4))
                request &= ~(4 | 8);
            return request;
        }
        void build(cudaStream_t stream, int n, int nnz, const float4* terms, const DevScalar& H,
                   const int* exact_count = nullptr) {
            available = env_int("BOLT_GPU_PACK_BIND", env_int("BOLT_GPU_ROUND_PACK", 0));
            mode = 0;
            if (!available) return;
            if (available < 0 || available > 15)
                throw std::invalid_argument("compressed CSR index range or mode");
            // The packings keep a column in 20 bits (F, mode 2) and 19 bits (H, mode 4). Where a table has more columns
            // the packing is widened and not refused: F keeps its column whole beside three half floats (mode 1), H keeps
            // its plain pairs (no mode 4). Nothing else of the mode changes.
            if ((available&2) && n > (1<<20))
                available = (available & ~2) | 1;
            if ((available&4) && H.rows > (1<<19))
                available &= ~(4|8);
            cols.reset(available&1 ? nnz : 0);
            rgb.reset(cols.n*3);
            f.reset(available&2 ? nnz : 0);
            h.reset(available&4 ? H.nnz : 0);
            if ((available&3) && nnz)
                pack_f<<<vec_blocks(nnz), THREADS, 0, stream>>>(nnz, terms, cols.p, rgb.p, f.p, exact_count);
            if (h.n) pack_h<<<vec_blocks(h.n), THREADS, 0, stream>>>(int(h.n), H.terms.p, h.p);
            if (available & 8) {
                if (!(available & 4) || !H.rows) throw std::invalid_argument("bucketed H requires compressed rows");
                Buf<int> keys, sorted, rows;
                keys.reset(H.rows);
                sorted.reset(H.rows);
                rows.reset(H.rows);
                order.reset(H.rows);
                ends.reset(3);
                size_t bytes = 0;
                check(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys.p, sorted.p, rows.p, order.p,
                                                      H.rows, 0, 2, stream), "H partition size");
                Buf<unsigned char> scratch;
                scratch.reset(bytes);
                classify<<<vec_blocks(H.rows),THREADS,0,stream>>>(H.rows, H.start.p, keys.p, rows.p);
                check(cub::DeviceRadixSort::SortPairs(scratch.p, bytes, keys.p, sorted.p, rows.p, order.p,
                                                      H.rows, 0, 2, stream), "H partition");
                boundaries<<<1,32,0,stream>>>(H.rows, sorted.p, ends.p);
            }
            check_launch("pack resident CSR");
        }
    };
}
