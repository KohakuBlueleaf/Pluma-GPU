#pragma once
#include <memory>
#include <type_traits>
#include <functional>
#include <vector>
#include <cstddef>
struct CUstream_st;
struct CUevent_st;
#include <utility>

namespace bolt {
    // The producer packs immutable descriptions against one device base.
    // Registered lookup builders populate the device-only tail after DMA.
    class SceneImage {
        size_t planned = 0, capacity = 0, used = 0, tail = 0;
        size_t extra = 0;
        std::vector<std::function<void(char*)>> fills;
        std::vector<int> fill_lane;
        char* host = nullptr;  // the image's own page-locked copy (BOLT_IMAGE_DIRECT=0 only)
        char* tail_host = nullptr;  // the page-locked slots of the arena and the host-only payloads
        size_t tail_bytes = 0;
        bool direct = false, tail_registered = false;
        char* device = nullptr;
        CUstream_st* transfer = nullptr;
        CUevent_st* ready = nullptr;
        std::vector<std::function<void(CUstream_st*)>> builders;

    public:
        std::function<void(CUstream_st*)> after_roots;
        CUevent_st *scope_start = nullptr, *first_enter = nullptr;
        CUevent_st *target_rows = nullptr, *first_application = nullptr;
        CUevent_st *base_target_rows = nullptr, *delta_commit = nullptr, *first_rhs = nullptr;
        bool target_rows_recorded = false, base_target_rows_recorded = false;
        void start_clock();
        void report_clock() const;
        SceneImage() = default;
        ~SceneImage();
        SceneImage(const SceneImage&) = delete;
        SceneImage& operator=(const SceneImage&) = delete;
        size_t planned_bytes() const { return planned; }
        void plan(size_t bytes) { planned += bytes + 16; }
        template <class... T> void plan_vectors(const std::vector<T>&... v) { (plan(v.size() * sizeof(T)), ...); }
        // Host-only payloads follow the table image and transfer slots.
        // Each producer owns its copy schedule; these bytes are never
        // included in the sweep DMA.
        // Fills of different lanes run at the same time (a lane's own run in the order they were reserved).
        void reserve_host(size_t bytes, std::function<void(char*)> fill, int lane = 0) {
            fills.emplace_back([offset = extra, fn = std::move(fill)](char* base) { fn(base + offset); });
            fill_lane.push_back(lane);
            extra += (bytes + 15) & ~size_t(15);
        }
        void* begin(size_t answer_bytes);
        void* store(const void* src, size_t bytes, bool indices = false);
        template <class T> T* put(const std::vector<T>& v) {
            static_assert(alignof(T) <= 16);
            return static_cast<T*>(store(v.data(), v.size() * sizeof(T), std::is_same_v<T, int>));
        }
        using Lookup = std::function<void(void*, CUstream_st*)>;
        void* derive(size_t bytes, Lookup build);
        CUevent_st* submit(CUstream_st* stream = nullptr);
    };
    inline thread_local std::shared_ptr<SceneImage> packing_scene;
    class KeptArena;
    std::shared_ptr<KeptArena> make_kept_arena(int device, int unknowns);

    // A binding owns the pool. Submission on another host thread borrows it for the pass.
    inline thread_local std::shared_ptr<KeptArena> kept_arena;
    struct KeptArenaScope {
        std::shared_ptr<KeptArena> previous;
        explicit KeptArenaScope(std::shared_ptr<KeptArena> binding)
            : previous(std::exchange(kept_arena, std::move(binding))) {}
        ~KeptArenaScope() { kept_arena = std::move(previous); }
        KeptArenaScope(const KeptArenaScope&) = delete;
    };
}  // namespace bolt
