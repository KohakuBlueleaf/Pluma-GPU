// The chosen of a list and a list's sum on the device (device_steps.hpp).
#include "device_steps.hpp"

#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>

namespace bolt::device_steps {

    namespace {

        template <class In, class Out>
        void select(In in, const char* flags, Out* out, int* count, int n, cudaStream_t s) {
            std::size_t bytes = 0;
            device_walk::check(cub::DeviceSelect::Flagged(nullptr, bytes, in, flags, out, count, n, s),
                               "the chosen's room");
            device_walk::PoolBlock scratch(s);
            scratch.allocate(bytes);
            device_walk::check(cub::DeviceSelect::Flagged(scratch.data, bytes, in, flags, out, count, n, s),
                               "the chosen");
        }

    }  // namespace

    void chosen(const Two* in, const char* flags, Two* out, int* count, int n, cudaStream_t s) {
        select(in, flags, out, count, n, s);
    }
    void chosen_numbers(const char* flags, int* out, int* count, int n, cudaStream_t s) {
        select(thrust::counting_iterator<int>(0), flags, out, count, n, s);
    }
    long long sum_of(const int* counts, int n, cudaStream_t s) {
        std::size_t bytes = 0;
        long long* none = nullptr;
        device_walk::check(cub::DeviceReduce::Reduce(nullptr, bytes, counts, none, n, ::cuda::std::plus<>{}, 0LL, s),
                           "the sum's room");
        device_walk::PoolBlock scratch(s), sum(s);
        scratch.allocate(bytes);
        long long* to = room<long long>(sum, 1);
        device_walk::check(cub::DeviceReduce::Reduce(scratch.data, bytes, counts, to, n, ::cuda::std::plus<>{}, 0LL, s),
                           "the sum");
        return down(to, s, "the sum down");
    }

}  // namespace bolt::device_steps
