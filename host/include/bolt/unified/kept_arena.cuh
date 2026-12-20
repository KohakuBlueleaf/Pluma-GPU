#pragma once
#include "bolt/unified/kept_arena.hpp"
#include <cuda_runtime.h>
#include <mutex>
#include <vector>

namespace bolt {
    // Offsets are relative to the destination allocation. The caller owns the
    // input through pack(), after which only the pinned slots are in flight.
    struct KeptSpan {
        size_t offset, bytes;
        const void* data;
        bool indices = false;
    };
    class KeptArena {
        static constexpr size_t SLOT = 16u << 20;
        friend class SceneImage;
        std::shared_ptr<SceneImage> image;
        char* host = nullptr;
        cudaEvent_t done[2]{};
        unsigned turn = 0;
        std::mutex lock;
        void transfer(void* dst, const std::vector<KeptSpan>& spans, cudaStream_t stream);

    public:
        SceneImage* scene() const { return image.get(); }
        cudaMemPool_t pool{};
        explicit KeptArena(int unknowns);
        size_t reusable_bytes() const;
        // Bytes of the pool in use now, and what the budget (scope_budget.hpp) leaves of it.
        size_t used_bytes() const;
        size_t room_bytes() const;
        // Reserved and the high-water mark of use, for the report of a scope.
        void stats(size_t& reserved, size_t& used_high) const;
        ~KeptArena();
        void pack(void* dst, const std::vector<KeptSpan>& spans, cudaStream_t stream = nullptr);
        void download(void* dst, const void* src, size_t bytes, cudaStream_t stream);
    };

    inline cudaError_t kept_copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
        if (!kept_arena)
            return cudaMemcpy(dst, src, bytes, kind);
        if (kind == cudaMemcpyHostToDevice)
            kept_arena->pack(dst, {{0, bytes, src}});
        else
            kept_arena->download(dst, src, bytes, nullptr);
        return cudaSuccess;
    }
    inline cudaError_t kept_copy_async(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind,
                                       cudaStream_t stream = nullptr) {
        if (!kept_arena || kind == cudaMemcpyDeviceToDevice)
            return cudaMemcpyAsync(dst, src, bytes, kind, stream);
        if (kind == cudaMemcpyHostToDevice)
            kept_arena->pack(dst, {{0, bytes, src}}, stream);
        else
            kept_arena->download(dst, src, bytes, stream);
        return cudaSuccess;
    }
}  // namespace bolt
