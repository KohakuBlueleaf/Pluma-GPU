// The lattice coordinates of a calibration sample (backend/read/spatial/transport.cpp compose_broad `visit`, BroadLayout): the point of the cell's frame over
// the cell's pitch, or, on a chart a dark strip stretches (barrier.*), through the chart's metric (unified/abilities.hpp SurfaceMetric::lattice).
#pragma once
#include "src/read/physics/fit.cuh"

namespace bcu {

    // The row of barrier.i of (cell, chart), -1 where the chart has none (the rows are ascending by cell, then chart).
    BCU_FN int barrier_of(const SceneView& s, int cell, int chart) {
        int lo = 0, hi = s.barriers;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            const int c = s.barrier_i[2 * mid], k = s.barrier_i[2 * mid + 1];
            if (c < cell || (c == cell && k < chart)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo < s.barriers && s.barrier_i[2 * lo] == cell && s.barrier_i[2 * lo + 1] == chart ? lo : -1;
    }

    // The sample's lattice coordinates x[3] in a cell of the given pitch.
    BCU_FN void sample_lattice(const SceneView& s, int cell, int chart, float4 local, float pitch, float x[3]) {
        const int row = s.barriers > 0 ? barrier_of(s, cell, chart) : -1;
        if (row < 0) {
            const float inv = 1.0f / pitch;
            x[0] = inv * local.x;
            x[1] = inv * local.y;
            x[2] = inv * local.z;
            return;
        }
        const float* knots[3] = {s.barrier_knots0, s.barrier_knots1, s.barrier_knots2};
        const int* first[3] = {s.barrier_knots0_first, s.barrier_knots1_first, s.barrier_knots2_first};
        const float point[3] = {local.x, local.y, local.z};
        for (int d = 0; d < 3; ++d) {
            x[d] = lattice_of(knots[d] + 2 * first[d][row], first[d][row + 1] - first[d][row], point[d], pitch);
        }
    }

}  // namespace bcu
