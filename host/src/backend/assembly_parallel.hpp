#pragma once

#include "bolt/core/fast.hpp"
#include "assembly/settings.hpp"
#include <cstdlib>
#include <exception>
#include <cstddef>

namespace bolt::assembly_parallel {
    inline bool enabled() {
        if (assembly2::enabled())
            return true;
        const char* value = fast_setting("BOLT_CPU_ASSEMBLY");
        return value && value[0] == '1' && value[1] == '\0';
    }

    // Each job owns its output. Preserve serial exception propagation (e.g.
    // an unmatched twin), including which failed index is reported first.
    template <class F> void run(std::size_t count, F job, bool parallel = enabled()) {
        if (!parallel || count < 2) {
            for (std::size_t i = 0; i < count; ++i)
                job(i);
            return;
        }
        std::exception_ptr error;
        std::size_t first = count;
#pragma omp parallel for schedule(dynamic)
        for (std::size_t i = 0; i < count; ++i) {
            try {
                job(i);
            } catch (...) {
#pragma omp critical(bolt_assembly_error)
                if (i < first) {
                    first = i;
                    error = std::current_exception();
                }
            }
        }
        if (error)
            std::rethrow_exception(error);
    }
}  // namespace bolt::assembly_parallel
