#include "bolt/unified/scope_budget.hpp"
#include "bolt/unified/kept_arena.cuh"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <omp.h>
#include <stdexcept>
#include <thread>
#include <exception>
#include <vector>

namespace bolt {
    namespace {
        void check_transfer(cudaError_t status) {
            if (status != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(status));
        }
        constexpr size_t TILE = 128u << 10;
        size_t slot_bytes(size_t fallback) {
            static const size_t bytes = [fallback] {
                const auto* mb = std::getenv("BOLT_KEPT_ARENA_MB");
                return mb ? size_t(std::clamp(std::atoi(mb), 1, 64)) << 20 : fallback;
            }();
            return bytes;
        }
        int pack_threads() {
            const auto* threads = std::getenv("BOLT_KEPT_ARENA_THREADS");
            return threads ? std::clamp(std::atoi(threads), 1, omp_get_max_threads()) : omp_get_max_threads();
        }
        void copy_tiles(char* dst, const char* src, size_t bytes) {
#pragma omp parallel for if (bytes >= 2 * TILE) schedule(static) num_threads(pack_threads())
            for (size_t i = 0; i < bytes; i += TILE) {
                std::memcpy(dst + i, src + i, std::min(TILE, bytes - i));
            }
        }
        // Page-locked memory at the speed the system gives it: cudaHostAlloc makes and pins the pages one thread at a time (0.85 s a GB
        // here), where the pages first touched by the whole team and then registered cost a third of that (BOLT_PIN_MODE=alloc: the old way).
        char* pin_host(size_t bytes, bool& registered) {
            registered = false;
            const auto* mode = std::getenv("BOLT_PIN_MODE");
            if (!mode || std::strcmp(mode, "alloc") != 0) {
                const size_t size = (bytes + 4095) & ~size_t(4095);
                auto* p = static_cast<char*>(std::aligned_alloc(4096, size ? size : 4096));
                if (p) {
#pragma omp parallel for schedule(static) num_threads(pack_threads())
                    for (long i = 0; i < long(size >> 12); ++i)
                        p[size_t(i) << 12] = 0;
                    if (cudaHostRegister(p, size, cudaHostRegisterPortable) == cudaSuccess) {
                        registered = true;
                        return p;
                    }
                    cudaGetLastError();
                    std::free(p);
                }
            }
            char* p = nullptr;
            check_transfer(cudaHostAlloc(&p, bytes ? bytes : 1, cudaHostAllocDefault));
            return p;
        }
        void unpin_host(char* p, bool registered) {
            if (!p)
                return;
            if (registered) {
                cudaHostUnregister(p);
                std::free(p);
            } else
                cudaFreeHost(p);
        }
    }  // namespace
    std::shared_ptr<KeptArena> make_kept_arena(int device, int unknowns) {
        check_transfer(cudaSetDevice(device));
        return std::make_shared<KeptArena>(unknowns);
    }

    size_t KeptArena::reusable_bytes() const {
        std::uint64_t reserved = 0, used = 0;
        check_transfer(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
        check_transfer(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used));
        return reserved > used ? reserved - used : 0;
    }

    size_t KeptArena::used_bytes() const {
        std::uint64_t used = 0;
        check_transfer(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used));
        return used;
    }

    size_t KeptArena::room_bytes() const {
        const size_t used = used_bytes(), budget = arena_budget_bytes();
        return budget > used ? budget - used : 0;
    }

    void KeptArena::stats(size_t& reserved, size_t& used_high) const {
        std::uint64_t r = 0, u = 0;
        check_transfer(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &r));
        check_transfer(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &u));
        reserved = r;
        used_high = u;
    }

    KeptArena::KeptArena(int unknowns) : image(packing_scene) {
        cudaMemPoolProps props{};
        props.allocType = cudaMemAllocationTypePinned;
        props.location.type = cudaMemLocationTypeDevice;
        check_transfer(cudaGetDevice(&props.location.id));
        check_transfer(cudaMemPoolCreate(&pool, &props));
        try {
            // The pool keeps what it has freed, up to the arena's budget and no further.
            std::uint64_t retain = arena_budget_bytes();
            check_transfer(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &retain));
            for (auto& event : done)
                check_transfer(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            // Prime the retained pool once so that the scope does not wait for the driver: a size that follows the
            // unknowns (the queues, origins and fold workspace of the sweep), never above the budget.
            const size_t reserve = std::min(arena_budget_bytes(), size_t(unknowns) * 1536);
            const auto* prime = std::getenv("BOLT_KEPT_ARENA_PRIME");
            if (reserve && (image || (prime && *prime == '1'))) {
                void* scratch = nullptr;
                check_transfer(cudaMallocFromPoolAsync(&scratch, reserve, pool, nullptr));
                check_transfer(cudaFreeAsync(scratch, nullptr));
            }
            if (!image)
                check_transfer(cudaHostAlloc(&host, 2 * slot_bytes(SLOT), cudaHostAllocDefault));
        } catch (...) {
            for (auto event : done)
                if (event)
                    cudaEventDestroy(event);
            cudaMemPoolDestroy(pool);
            throw;
        }
    }
    KeptArena::~KeptArena() {
        for (auto event : done) {
            cudaEventSynchronize(event);
            cudaEventDestroy(event);
        }
        if (!image)
            cudaFreeHost(host);
        cudaMemPoolDestroy(pool);
    }

    namespace {
        // Grid offsets, piece indices and global numbering often consist of
        // runs of consecutive or repeated ids. Keep irregular tables literal.
        struct IndexRun {
            unsigned first, count, value, stride;
        };
        bool describe(const KeptSpan& span, std::vector<IndexRun>& runs) {
            const size_t n = span.bytes / sizeof(int);
            if (!span.indices || n < 16384 || n > UINT32_MAX)
                return false;
            const auto* data = static_cast<const int*>(span.data);
            runs.clear();
            for (size_t i = 0; i < n;) {
                const unsigned value = data[i];
                const unsigned stride = i + 1 < n ? unsigned(data[i + 1]) - value : 0;
                size_t j = i + 1;
                while (j < n && unsigned(data[j]) - unsigned(data[j - 1]) == stride)
                    ++j;
                runs.push_back({unsigned(i), unsigned(j - i), value, stride});
                if (runs.size() > n / 16)
                    return false;
                i = j;
            }
            return true;
        }
        __global__ void expand_indices(int* dst, const IndexRun* runs) {
            const auto run = runs[blockIdx.x];
            for (size_t j = threadIdx.x; j < run.count; j += blockDim.x)
                dst[run.first + j] = int(run.value + unsigned(j) * run.stride);
        }
    }  // namespace

    void SceneImage::start_clock() {
        if (scope_start)
            check_transfer(cudaEventRecord(scope_start, transfer));
    }
    void SceneImage::report_clock() const {
        if (!scope_start)
            return;
        float elapsed = 0;
        check_transfer(cudaEventElapsedTime(&elapsed, scope_start, first_enter));
        std::printf("ROOT_CLOCK first_enter_ms=%.3f\n", elapsed);
        if (target_rows_recorded) {
            float target = 0, application = 0;
            check_transfer(cudaEventElapsedTime(&target, scope_start, target_rows));
            check_transfer(cudaEventElapsedTime(&application, scope_start, first_application));
            float rhs = 0;
            check_transfer(cudaEventElapsedTime(&rhs, scope_start, first_rhs));
            std::printf("I6_CLOCK target_ready_ms=%.3f first_rhs_ms=%.3f first_application_ms=%.3f\n",
                        target, rhs, application);
            if (base_target_rows_recorded) {
                float base = 0, delta = 0;
                check_transfer(cudaEventElapsedTime(&base, scope_start, base_target_rows));
                check_transfer(cudaEventElapsedTime(&delta, scope_start, delta_commit));
                std::printf("I6_LATE_CLOCK base_target_ready_ms=%.3f delta_commit_ms=%.3f\n", base, delta);
            }
        }
    }
    SceneImage::~SceneImage() {
        if (scope_start)
            cudaEventDestroy(scope_start);
        if (first_enter)
            cudaEventDestroy(first_enter);
        if (target_rows)
            cudaEventDestroy(target_rows);
        if (first_application)
            cudaEventDestroy(first_application);
        if (first_rhs)
            cudaEventDestroy(first_rhs);
        if (base_target_rows)
            cudaEventDestroy(base_target_rows);
        if (delta_commit)
            cudaEventDestroy(delta_commit);
        if (ready) {
            cudaEventSynchronize(ready);
            cudaEventDestroy(ready);
        }
        if (transfer)
            cudaStreamDestroy(transfer);
        if (direct)
            unpin_host(tail_host, tail_registered);
        else if (host)
            cudaFreeHost(host);
        if (device)
            cudaFree(device);
    }
    void* SceneImage::begin(size_t answer_bytes) {
        if (device)
            throw std::logic_error("duplicate scene image");
        // Each derived table consumes its literal range in the device tail,
        // plus a compact descriptor at the front (at most a quarter of it).
        capacity = tail = ((planned + answer_bytes) * 5 / 4 + 31) & ~size_t(15);
        bolt::prepare_part("    image: before begin");
        check_transfer(cudaMalloc(&device, capacity));
        bolt::prepare_part("    image: cudaMalloc", capacity);
        const auto slots = kept_arena ? 2 * slot_bytes(KeptArena::SLOT) : 0;
        // The image's own bytes go to the card straight from where they are (pageable copies, the driver stages them); only the slots of the
        // arena and the host-only payloads need page-locked memory. BOLT_IMAGE_DIRECT=0: all of it in one page-locked block, as before.
        const auto* direct_env = std::getenv("BOLT_IMAGE_DIRECT");
        direct = !direct_env || *direct_env != '0';
        tail_bytes = slots + extra;
        if (direct) {
            tail_host = pin_host(tail_bytes, tail_registered);
        } else {
            check_transfer(cudaHostAlloc(&host, capacity + tail_bytes, cudaHostAllocDefault));
            tail_host = host + capacity;
        }
        bolt::prepare_part("    image: page-locked memory", direct ? tail_bytes : capacity + tail_bytes);
        {
            // The host-only payloads of the operators: a lane at a time in the order reserved, the lanes together.
            std::vector<std::vector<size_t>> lanes;
            for (size_t i = 0; i < fills.size(); ++i) {
                const size_t lane = size_t(std::max(0, fill_lane[i]));
                if (lanes.size() <= lane)
                    lanes.resize(lane + 1);
                lanes[lane].push_back(i);
            }
            std::vector<std::exception_ptr> failure(lanes.size());
            auto run_lane = [&](size_t l) {
                try {
                    for (size_t i : lanes[l])
                        fills[i](tail_host + slots);
                } catch (...) {
                    failure[l] = std::current_exception();
                }
            };
            std::vector<std::thread> team;
            for (size_t l = 1; l < lanes.size(); ++l)
                if (!lanes[l].empty())
                    team.emplace_back(run_lane, l);
            if (!lanes.empty())
                run_lane(0);
            for (auto& t : team)
                t.join();
            for (auto& f : failure)
                if (f)
                    std::rethrow_exception(f);
        }
        fills.clear();
        fill_lane.clear();
        if (kept_arena)
            kept_arena->host = tail_host;
        check_transfer(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
        check_transfer(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        const auto* timing = std::getenv("BOLT_ROOT_CLOCK");
        if (timing && *timing == '1') {
            check_transfer(cudaEventCreate(&scope_start));
            check_transfer(cudaEventCreate(&first_enter));
            check_transfer(cudaEventCreate(&target_rows));
            check_transfer(cudaEventCreate(&first_application));
            check_transfer(cudaEventCreate(&first_rhs));
            check_transfer(cudaEventCreate(&base_target_rows));
            check_transfer(cudaEventCreate(&delta_commit));
        }
        return device;
    }
    void* SceneImage::derive(size_t bytes, Lookup build) {
        if (bytes > tail || ((tail - bytes) & ~size_t(15)) < used)
            throw std::overflow_error("scene lookup layout");
        tail = (tail - bytes) & ~size_t(15);
        auto* dst = device + tail;
        builders.emplace_back([dst, build = std::move(build)](cudaStream_t stream) { build(dst, stream); });
        return dst;
    }
    void* SceneImage::store(const void* src, size_t bytes, bool indices) {
        if (!bytes)
            return nullptr;
        std::vector<IndexRun> runs;
        if (indices && describe({0, bytes, src, true}, runs)) {
            const auto* data = put(runs);
            return derive(bytes, [data, n = runs.size()](void* dst, cudaStream_t stream) {
                expand_indices<<<n, 256, 0, stream>>>(static_cast<int*>(dst), data);
                check_transfer(cudaGetLastError());
            });
        }
        used = (used + 15) & ~size_t(15);
        if (used > tail || bytes > tail - used)
            throw std::overflow_error("scene image layout");
        auto* dst = device + used;
        if (direct)
            check_transfer(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, transfer));
        else
            std::memcpy(host + used, src, bytes);
        used += bytes;
        return dst;
    }
    cudaEvent_t SceneImage::submit(cudaStream_t stream) {
        if (!stream)
            stream = transfer;
        if (direct) {
            // The parts went to the card as they were put (on the transfer stream): the caller's stream waits for them.
            if (stream != transfer) {
                check_transfer(cudaEventRecord(ready, transfer));
                check_transfer(cudaStreamWaitEvent(stream, ready));
            }
        } else
            check_transfer(cudaMemcpyAsync(device, host, used, cudaMemcpyHostToDevice, stream));
        for (const auto& build : builders)
            build(stream);
        check_transfer(cudaEventRecord(ready, stream));
        std::printf("KEPT_IMAGE bytes=%zu derived=%zu lookups=%zu copies=1\n", used, capacity - tail, builders.size());
        return ready;
    }

    void KeptArena::pack(void* dst, const std::vector<KeptSpan>& spans, cudaStream_t stream) {
        std::vector<KeptSpan> raw;
        std::vector<IndexRun> runs;
        size_t derived = 0, encoded = 0;
        for (auto span : spans) {
            if (!describe(span, runs)) {
                raw.push_back(span);
                continue;
            }
            transfer(dst, raw, stream);
            raw.clear();
            auto* output = reinterpret_cast<int*>(static_cast<char*>(dst) + span.offset);
            const size_t bytes = runs.size() * sizeof(IndexRun);
            IndexRun* input = nullptr;
            note_pool_alloc("staging", bytes);
            check_transfer(cudaMallocFromPoolAsync(&input, bytes, pool, stream));
            try {
                transfer(input, {{0, bytes, runs.data()}}, stream);
                expand_indices<<<runs.size(), 256, 0, stream>>>(output, input);
                check_transfer(cudaGetLastError());
            } catch (...) {
                cudaFreeAsync(input, stream);
                throw;
            }
            check_transfer(cudaFreeAsync(input, stream));
            derived += span.bytes;
            encoded += bytes;
        }
        transfer(dst, raw, stream);
        if (spans.size() > 1)
            std::printf("KEPT_ARENA2 spans=%zu bytes=%zu generated=%zu descriptors=%zu\n", spans.size(),
                        spans.back().offset + spans.back().bytes, derived, encoded);
    }

    // Alternate slots so the next parallel gather runs during the previous DMA.
    // Spans are ordered and only alignment padding may separate adjacent spans.
    void KeptArena::transfer(void* dst, const std::vector<KeptSpan>& spans, cudaStream_t stream) {
        if (spans.empty())
            return;
        const size_t slot_size = slot_bytes(SLOT);
        std::lock_guard guard(lock);
        const size_t end = spans.back().offset + spans.back().bytes;
        size_t first = 0;
        std::vector<KeptSpan> tiles;
        for (size_t begin = spans.front().offset; begin < end; begin += slot_size) {
            const size_t limit = std::min(end, begin + slot_size);
            tiles.clear();
            while (first < spans.size() && spans[first].offset + spans[first].bytes <= begin)
                ++first;
            for (size_t j = first; j < spans.size() && spans[j].offset < limit; ++j) {
                const auto& span = spans[j];
                const size_t stop = std::min(limit, span.offset + span.bytes);
                for (size_t k = std::max(begin, span.offset); k < stop; k += TILE) {
                    tiles.push_back(
                        {k - begin, std::min(TILE, stop - k), static_cast<const char*>(span.data) + (k - span.offset)});
                }
            }
            const unsigned slot = turn++ % 2;
            check_transfer(cudaEventSynchronize(done[slot]));
            char* buffer = host + slot * slot_size;
#pragma omp parallel for if (limit - begin >= 2 * TILE) schedule(dynamic, 1) num_threads(pack_threads())
            for (size_t j = 0; j < tiles.size(); ++j) {
                const auto& tile = tiles[j];
                std::memcpy(buffer + tile.offset, tile.data, tile.bytes);
            }
            check_transfer(cudaMemcpyAsync(static_cast<char*>(dst) + begin, buffer, limit - begin,
                                           cudaMemcpyHostToDevice, stream));
            check_transfer(cudaEventRecord(done[slot], stream));
        }
    }

    void KeptArena::download(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
        const size_t slot_size = slot_bytes(SLOT);
        std::lock_guard guard(lock);
        for (size_t offset = 0; offset < bytes; offset += slot_size) {
            const unsigned slot = turn++ % 2;
            check_transfer(cudaEventSynchronize(done[slot]));
            char* buffer = host + slot * slot_size;
            const size_t n = std::min(slot_size, bytes - offset);
            check_transfer(
                cudaMemcpyAsync(buffer, static_cast<const char*>(src) + offset, n, cudaMemcpyDeviceToHost, stream));
            check_transfer(cudaStreamSynchronize(stream));
            copy_tiles(static_cast<char*>(dst) + offset, buffer, n);
        }
    }
}  // namespace bolt
