#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

namespace bolt::host_trace {
    class Span {
        using Clock = std::chrono::steady_clock;

        struct Sample {
            long long wall, cpu;
            long minor, voluntary, involuntary;
            int core;
        };

        const char* step = nullptr;
        Sample start{};
        long tid = 0;

        static Sample sample() {
            timespec time{};
            rusage use{};
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time);
            getrusage(RUSAGE_THREAD, &use);
            return {std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(),
                    1000000000LL * time.tv_sec + time.tv_nsec,
                    use.ru_minflt,
                    use.ru_nvcsw,
                    use.ru_nivcsw,
                    sched_getcpu()};
        }

    public:
        explicit Span(const char* name) {
            if (std::getenv("BOLT_SCOPE_HOST_SPANS")) {
                tid = syscall(SYS_gettid);
                step = name;
                start = sample();
            }
        }

        void next(const char* name) {
            if (!step)
                return;
            const auto end = sample();
            std::printf("HOST_SPAN %s tid=%ld start_ns=%lld end_ns=%lld cpu_ns=%lld "
                        "minor=%ld voluntary=%ld involuntary=%ld cpu0=%d cpu1=%d\n",
                        step, tid, start.wall, end.wall, end.cpu - start.cpu, end.minor - start.minor,
                        end.voluntary - start.voluntary, end.involuntary - start.involuntary, start.core, end.core);
            step = name;
            if (step)
                start = sample();
        }

        void finish() { next(nullptr); }
        ~Span() { finish(); }
    };

    template <class Future> decltype(auto) join(Future& future, const char* name) {
        Span span(name);
        return future.get();
    }
}  // namespace bolt::host_trace
