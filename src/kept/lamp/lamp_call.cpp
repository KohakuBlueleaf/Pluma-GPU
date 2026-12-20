// The lamp end's vectors by unknown, made by the threads.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <sys/mman.h>

#include "lamp_device.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bolt::lamp_device {

    namespace {
        // The pages of the vector's storage first touched by the threads (zero-filled), then the vector made as the host makes it: the writes of
        // the zeros are by one thread but over memory that is already there.
        void zeroed(std::vector<Colour>* v, std::size_t n) {
            v->clear();
            v->reserve(n);
            auto* bytes = reinterpret_cast<unsigned char*>(v->data());
            // Huge pages for the storage's 2 MB aligned middle (where the machine hands them out on request): a page fault a 2 MB and not a 4 kB.
            {
                const auto begin = reinterpret_cast<std::uintptr_t>(bytes), end = begin + n * sizeof(Colour);
                constexpr std::uintptr_t huge = std::uintptr_t(2) << 20;
                const std::uintptr_t from = (begin + huge - 1) & ~(huge - 1), to = end & ~(huge - 1);
                if (to > from) {
                    madvise(reinterpret_cast<void*>(from), to - from, MADV_HUGEPAGE);
                }
            }
            const long total = static_cast<long>(n * sizeof(Colour));
            constexpr long chunk = 1L << 20;
#pragma omp parallel for schedule(static)
            for (long at = 0; at < total; at += chunk) {
                std::memset(bytes + at, 0, static_cast<std::size_t>(std::min(chunk, total - at)));
            }
            v->resize(n, Colour{});
        }
    }  // namespace

    void zero_vectors(LampSide* out, std::size_t unknowns, bool flight) {
        const auto t0 = std::chrono::steady_clock::now();
        zeroed(&out->S, unknowns);
        zeroed(&out->laid_in, unknowns);
        zeroed(&out->crossings, unknowns);
        zeroed(&out->incident, unknowns);
        if (flight) {
            zeroed(&out->after_first, unknowns);
            zeroed(&out->first_exit, unknowns);
            zeroed(&out->first_boundary, unknowns);
        }
        if (std::getenv("BOLT_LAMP_DEVICE_DETAIL")) {
            std::printf("LAMP_DEVICE_VECTORS unknowns=%zu flight=%d ms=%.3f\n", unknowns, int(flight),
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
    }

}  // namespace bolt::lamp_device
