// Included inside bolt::cuda. One thread per element computes the three
// slopes together because the monotonicity limiter shares one RGB scale.
namespace {
    struct Gradient { float value[5][3]; };

    __device__ float density_at(int i, int c, int entries, const MomentPlan::Element* elements,
                                const float4* raw, const float4* transport, const float4* laid) {
        const auto& e = elements[i];
        if (e.measure <= 0) return 0;
        const int j = e.field;
        float v = (&raw[j].x)[c];
        if (j < entries) v += (&transport[j].x)[c] + (&laid[j].x)[c];
        return v/e.measure;
    }

    __device__ void include_value(float v, float here, bool mirror, float& lo, float& hi) {
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
        if (mirror) {
            lo = fminf(lo, here+(here-v));
            hi = fmaxf(hi, here+(here-v));
        }
    }

    __global__ void limited_gradients(int count, int entries, const MomentPlan::Element* elements,
                                      const MomentPlan::Fit* fit, const float4* raw, const float4* transport,
                                      const float4* laid, Gradient* result) {
        for (int i = blockDim.x*blockIdx.x+threadIdx.x; i < count; i += blockDim.x*gridDim.x) {
            const auto& e = elements[i];
            Gradient g{};
            float scale = 1.f;
            for (int c = 0; c < 3; ++c) {
                auto density = [&](int j) { return density_at(j, c, entries, elements, raw, transport, laid); };
                float own = density(i), lo = own, hi = own;
                for (int a = 0; a < 5; ++a) {
                    const auto s = e.axis[a];
                    if (s.inverse == 0) continue;
                    float left = s.lo < 0 ? own : density(s.lo);
                    float right = s.hi < 0 ? own : density(s.hi);
                    include_value(left, own, s.hi < 0, lo, hi);
                    include_value(right, own, s.lo < 0, lo, hi);
                    g.value[a][c] = s.inverse*(right-left);
                }
                for (int j = e.begin; j < e.end; ++j) {
                    const auto f = fit[j];
                    float v = density(f.neighbour);
                    include_value(v, own, f.mirror, lo, hi);
                    g.value[0][c] = __fadd_rn(g.value[0][c], __fmul_rn(f.x, v-own));
                    g.value[1][c] = __fadd_rn(g.value[1][c], __fmul_rn(f.y, v-own));
                }
                float spread = 0;
                for (int a = 0; a < 5; ++a)
                    spread = __fadd_rn(spread, __fmul_rn(fabsf(g.value[a][c]), e.axis[a].reach));
                if (own >= 0) lo = fmaxf(lo, 0.f);
                if (spread > 0) scale = fminf(scale, fminf(hi-own, own-lo)/spread);
            }
            for (int a = 0; a < 5; ++a) for (int c = 0; c < 3; ++c) g.value[a][c] *= scale;
            result[i] = g;
        }
    }

    __global__ void moment_products(int rows, const int* start, const MomentPlan::Term* terms,
                                    const MomentPlan::Element* elements, const Gradient* gradient, float4* out) {
        for (int i = blockDim.x*blockIdx.x+threadIdx.x; i < rows; i += blockDim.x*gridDim.x) {
            float4 sum{};
            for (int j = start[i]; j < start[i+1]; ++j) {
                const auto& t = terms[j];
                const auto& g = gradient[t.col];
                for (int c = 0; c < 3; ++c) {
                    float v = 0;
                    for (int a = 0; a < 5; ++a) v = __fadd_rn(v, __fmul_rn(t.m[a], g.value[a][c]));
                    (&sum.x)[c] = __fadd_rn((&sum.x)[c], __fmul_rn(elements[t.col].factor, v));
                }
            }
            out[i] = sum;
        }
    }

    __global__ void corrected_source(int n, const int* start, const MomentPlan::Response* responses,
                                     const float* scale, int scales, const float4* products, const float4* source, float4* out) {
        for (int i = blockDim.x*blockIdx.x+threadIdx.x; i < n; i += blockDim.x*gridDim.x) {
            auto v = products[i];
            if (i < scales) { v.x *= scale[i]; v.y *= scale[i]; v.z *= scale[i]; }
            for (int j = start[i]; j < start[i+1]; ++j) {
                const auto t = responses[j];
                const auto x = products[t.col];
                v.x = __fadd_rn(v.x, __fmul_rn(t.r, x.x));
                v.y = __fadd_rn(v.y, __fmul_rn(t.g, x.y));
                v.z = __fadd_rn(v.z, __fmul_rn(t.b, x.z));
            }
            const auto s = source[i];
            out[i] = make_float4(s.x+v.x, s.y+v.y, s.z+v.z, s.w);
        }
    }
}
