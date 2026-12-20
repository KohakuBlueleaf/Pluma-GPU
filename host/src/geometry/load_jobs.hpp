#pragma once
#include <exception>
#include <vector>

namespace bolt::load {
    // Report the first exception in scene order, without unwinding across OpenMP.
    template <class F> void jobs(std::size_t n, F work) {
        std::vector<std::exception_ptr> errors(n);
#pragma omp parallel for schedule(dynamic, 1)
        for (std::size_t i = 0; i < n; ++i) {
            try {
                work(i);
            } catch (...) {
                errors[i] = std::current_exception();
            }
        }
        for (auto e : errors)
            if (e)
                std::rethrow_exception(e);
    }
}  // namespace bolt::load
