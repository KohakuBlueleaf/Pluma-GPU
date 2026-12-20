// The first nodes of the out-entries (backend/empty/table.cpp, NodeRule) on the device: one thread an out-entry; and
// which of the queue the next launch divides. Their division is table_divide.cuh's.
#include "table_geometry.cuh"

namespace bolt::device_table {

    namespace {

        __global__ void first_kernel(TableScene sc, Batch b) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= b.columns) {
                return;
            }
            const int col = b.column + i;
            const int K = sc.regions[sc.faces[sc.pieces[sc.senders[sc.columns[col].sender].piece].face].region].K;
            const int ku = sc.columns[col].square % K, kv = sc.columns[col].square / K;
            const Real half = Real(0.5f);
            Real x[3] = {static_cast<Real>(ku) / K, static_cast<Real>(ku + 1) / K, 0};
            Real y[3] = {static_cast<Real>(kv) / K, static_cast<Real>(kv + 1) / K, 0};
            int nx = 1, ny = 1;
            if (x[0] < half && half < x[1]) {
                x[2] = x[1];
                x[1] = half;
                nx = 2;
            }
            if (y[0] < half && half < y[1]) {
                y[2] = y[1];
                y[1] = half;
                ny = 2;
            }
            const int at = take_nodes(b, nx * ny);
            if (at < 0) {
                return;
            }
            for (int u = 0; u < nx; ++u) {
                for (int v = 0; v < ny; ++v) {
                    node_at(b, at + u * ny + v) = {x[u],
                                                   x[u + 1],
                                                   y[v],
                                                   y[v + 1],
                                                   0,
                                                   1,
                                                   col,
                                                   static_cast<std::uint8_t>(nx),
                                                   static_cast<std::uint8_t>(ny),
                                                   1,
                                                   0};
                }
            }
        }

        // One thread: the launch before it is done.
        __global__ void next_kernel(Batch b, int width) {
            Counters& c = *b.count;
            c.from = c.to;
            const int waiting = c.full != 0 ? 0 : c.nodes - c.from;
            c.to = c.from + (waiting < width ? waiting : width);
            if (waiting > 0 && c.launches < LEVELS) {
                c.waiting[c.launches++] = waiting;
            }
        }

    }  // namespace

    void next_nodes(const Batch& batch, int width, cudaStream_t s) {
        next_kernel<<<1, 1, 0, s>>>(batch, width);
    }
    void first_nodes(const TableScene& scene, const Batch& batch, cudaStream_t s) {
        first_kernel<<<(batch.columns + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch);
    }
}  // namespace bolt::device_table
