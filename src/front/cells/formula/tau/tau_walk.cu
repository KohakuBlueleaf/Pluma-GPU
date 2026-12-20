// The walk's kernels (tau_walk.cuh): a thread a line, run to count the records
// of each line and then to write them.
#include <cub/cub.cuh>

#include "tau_buffer.hpp"
#include "tau_walk.cuh"
#include "tau_walk_run.hpp"

namespace bolt::tau {

    // One thread a line: the records of the line are counted (write = false) or
    // written at the line's offsets (write = true).
    __global__ void k_walk(WalkIn X, WalkOut O, int lines) {
        const int line = blockIdx.x * blockDim.x + threadIdx.x;
        if (line >= lines) {
            return;
        }
        Emit E;
        E.O = &O;
        E.line = line;
        E.cell = 0;
        E.phase = 0;
        E.ntri = E.nsink = E.narr = E.ntask = 0;
        process_line(X, E, line);
        if (!O.write) {
            O.n_tri[line] = E.ntri;
            O.n_sink[line] = E.nsink;
            O.n_arr[line] = E.narr;
            O.n_task[line] = E.ntask;
        }
    }

    namespace {
        template <class T> void exclusive_sum(const DeviceBuf<T>& in, DeviceBuf<T>* out, long long n) {
            out->allocate(static_cast<std::size_t>(n) + 1);
            std::size_t bytes = 0;
            cub::DeviceScan::ExclusiveSum(nullptr, bytes, in.get(), out->get(), static_cast<int>(n));
            DeviceBuf<char> temp(bytes);
            cub::DeviceScan::ExclusiveSum(temp.get(), bytes, in.get(), out->get(), static_cast<int>(n));
            // the total in the last place
            T last_in = T(0), last_out = T(0);
            check(cudaMemcpy(&last_in, in.get() + (n - 1), sizeof(T), cudaMemcpyDeviceToHost), "total");
            check(cudaMemcpy(&last_out, out->get() + (n - 1), sizeof(T), cudaMemcpyDeviceToHost), "total");
            const T total = last_in + last_out;
            check(cudaMemcpy(out->get() + n, &total, sizeof(T), cudaMemcpyHostToDevice), "total");
        }
    } // namespace

    void run_walk(const WalkIn& X, int lines, TauLedger* d_ledger, WalkRecords* out) {
        if (lines <= 0) {
            out->tri.allocate(0);
            out->sink.allocate(0);
            out->arr.allocate(0);
            out->task.allocate(0);
            return;
        }
        const int block = 128;
        const int grid = (lines + block - 1) / block;
        DeviceBuf<int> n_tri(static_cast<std::size_t>(lines)), n_sink(static_cast<std::size_t>(lines)),
            n_arr(static_cast<std::size_t>(lines)), n_task(static_cast<std::size_t>(lines));
        DeviceBuf<int> off_tri, off_sink, off_arr, off_task;
        WalkOut O{};
        O.n_tri = n_tri.get();
        O.n_sink = n_sink.get();
        O.n_arr = n_arr.get();
        O.n_task = n_task.get();
        O.ledger = d_ledger;
        O.write = false;
        {
            TauClock clock("walk: count the records of each line");
            k_walk<<<grid, block>>>(X, O, lines);
            clock.stop();
        }
        {
            TauClock clock("walk: prefix sums of the counts");
            exclusive_sum(n_tri, &off_tri, lines);
            exclusive_sum(n_sink, &off_sink, lines);
            exclusive_sum(n_arr, &off_arr, lines);
            exclusive_sum(n_task, &off_task, lines);
            clock.stop(4);
        }
        int totals[4] = {0, 0, 0, 0};
        check(cudaMemcpy(&totals[3], off_task.get() + lines, sizeof(int), cudaMemcpyDeviceToHost), "total");
        check(cudaMemcpy(&totals[0], off_tri.get() + lines, sizeof(int), cudaMemcpyDeviceToHost), "total");
        check(cudaMemcpy(&totals[1], off_sink.get() + lines, sizeof(int), cudaMemcpyDeviceToHost), "total");
        check(cudaMemcpy(&totals[2], off_arr.get() + lines, sizeof(int), cudaMemcpyDeviceToHost), "total");
        out->n_tri = totals[0];
        out->n_sink = totals[1];
        out->n_arr = totals[2];
        out->n_task = totals[3];
        out->task.allocate(static_cast<std::size_t>(totals[3]));
        out->tri.allocate(static_cast<std::size_t>(totals[0]));
        out->sink.allocate(static_cast<std::size_t>(totals[1]));
        out->arr.allocate(static_cast<std::size_t>(totals[2]));
        n_tri.release();
        n_sink.release();
        n_arr.release();
        n_task.release();
        O.off_tri = off_tri.get();
        O.off_sink = off_sink.get();
        O.off_arr = off_arr.get();
        O.off_task = off_task.get();
        O.task = out->task.get();
        O.tri = out->tri.get();
        O.sink = out->sink.get();
        O.arr = out->arr.get();
        O.write = true;
        {
            TauClock clock("walk: write the records and the ledger");
            k_walk<<<grid, block>>>(X, O, lines);
            clock.stop();
        }
    }

} // namespace bolt::tau
