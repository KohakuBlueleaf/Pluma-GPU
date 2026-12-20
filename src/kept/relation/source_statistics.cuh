#pragma once
#include "bolt/unified/ray_share.hpp"
namespace bolt::resident {
    struct UnitSpread {
        float spread, neff;
        bool carries;
    };

    __device__ inline UnitSpread unit_spread_neff(const float* bins, const float* measure, int size, float sum,
                                                  float sum_sq) {
        if (!(sum > 0.f && sum_sq > 0.f))
            return {0.f, 0.f, false};
        float chi = 0;
        int m = 0;
        for (int i = 0; i < size; ++i) {
            if (!(measure[i] > 0))
                continue;
            float d = bins[i] / sum - measure[i];
            chi += d * d / measure[i];
            ++m;
        }
        float neff = (sum * sum) / sum_sq;
        float spread = chi - float(m - 1) / neff;
        float sd = sqrtf(2.f * float(m - 1)) / neff;
        return {spread, neff, spread > SIGNIFICANT_SDS * sd};
    }

    __device__ inline UnitSpread unit_spread(const float* bins, const float* measure, int size, float sum) {
        return unit_spread_neff(bins, measure, size, sum, sum);
    }

}  // namespace bolt::resident
