#pragma once

#include <future>
#include <thread>
#include <utility>

#include <omp.h>

namespace bolt::detail {

    // std::async starts a new OpenMP initial task, which can otherwise ignore
    // omp_set_num_threads on the caller or start another team inside a parallel solve.
    template <class Work> auto async_setup(Work work) {
        const auto caller = std::this_thread::get_id();
        const int limit = omp_get_active_level() < omp_get_max_active_levels() ? omp_get_max_threads() : 1;
        return std::async(std::launch::async | std::launch::deferred, [caller, limit, work = std::move(work)] {
            // A deferred task runs at get() and keeps the caller's own OpenMP settings.
            if (std::this_thread::get_id() != caller && omp_get_max_threads() > limit) {
                omp_set_num_threads(limit);
            }
            return work();
        });
    }

}  // namespace bolt::detail
