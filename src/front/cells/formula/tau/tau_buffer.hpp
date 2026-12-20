// Device buffers of tau, counted (private to frontend/formula/device/tau): a
// typed block of the device's memory freed with its owner, with the live and
// the peak bytes of the whole batch kept in one place (the report's peak device
// memory) and the clock of the kernels kept by name (the report's time table).
// Host code only; the kernels take raw pointers.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace bolt::tau {

    inline void check(cudaError_t status, const char* what) {
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("formula tau on the device: ") + what + ": " +
                                     cudaGetErrorString(status));
        }
    }

    // Live and peak bytes of every DeviceBuf, and the clock by kernel name.
    struct TauAccount {
        std::size_t live = 0, peak = 0;
        struct Row {
            long launches = 0;
            float ms = 0.0f;
        };
        std::map<std::string, Row> kernels;   // by name: launches and device milliseconds
        std::map<std::string, float> host_ms; // by name: host wall milliseconds of
                                              // the parts between the kernels
        long allocations = 0, releases = 0;   // the calls of the device's pool (DeviceBuf) and the host's time in them
        float allocation_ms = 0.0f;
        // The laps that have stopped and whose events have not been read: a lap's end is an event recorded in the
        // stream; the host does not wait for it (a wait between two launches empties the card's queue), the laps are
        // read together at the end of the call (`resolve_clocks`).
        struct Pending {
            std::string name;
            long launches;
            cudaEvent_t a, b;
        };
        std::vector<Pending> pending;
    };
    inline TauAccount& account() {
        static TauAccount a;
        return a;
    }

    // THE POOL. Every block of tau is taken from the device's default memory pool, stream-ordered on the default stream
    // (cudaMallocAsync, cudaFreeAsync: no synchronisation, and a block given back stays in the pool for the next one),
    // the pool being told to keep what it has (the operator stage's kept pool is this one). `tau_reserve` takes a room
    // of the size the call is going to need and gives it back at once, so that the call's own blocks are cut from one
    // slab; `tau_pool_release` gives the slab back to the system.
    inline cudaMemPool_t tau_pool() {
        static cudaMemPool_t pool = [] {
            int device = 0;
            check(cudaGetDevice(&device), "cudaGetDevice");
            cudaMemPool_t p = nullptr;
            check(cudaDeviceGetDefaultMemPool(&p, device), "the default memory pool");
            unsigned long long keep = ~0ULL;
            check(cudaMemPoolSetAttribute(p, cudaMemPoolAttrReleaseThreshold, &keep), "the pool's release threshold");
            return p;
        }();
        return pool;
    }
    inline void tau_reserve(std::size_t bytes) {
        tau_pool();
        void* p = nullptr;
        check(cudaMallocAsync(&p, std::max<std::size_t>(bytes, 1), nullptr), "the pool's room");
        check(cudaFreeAsync(p, nullptr), "the pool's room, given back");
        check(cudaStreamSynchronize(nullptr), "the pool's room");
    }
    inline void tau_pool_release() {
        check(cudaDeviceSynchronize(), "release");
        check(cudaMemPoolTrimTo(tau_pool(), 0), "release the pool");
    }

    // `Launch` runs a kernel's launches between two events and books the
    // milliseconds under `name` (one launch or several). Use: TauClock clock("count
    // crossings"); kernel<<<...>>>(...); clock.stop();
    class TauClock {
    public:
        explicit TauClock(const char* name) : name_(name) {
            check(cudaEventCreate(&a_), "cudaEventCreate");
            check(cudaEventCreate(&b_), "cudaEventCreate");
            check(cudaEventRecord(a_), "cudaEventRecord");
        }
        TauClock(const TauClock&) = delete;
        TauClock& operator=(const TauClock&) = delete;
        void stop(long launches = 1) {
            check(cudaGetLastError(), name_.c_str());
            check(cudaEventRecord(b_), "cudaEventRecord");
            account().pending.push_back({name_, launches, a_, b_});
            a_ = b_ = nullptr; // (the lap's events are kept until the laps are read)
            stopped_ = true;
        }
        ~TauClock() {
            if (a_ != nullptr) {
                cudaEventDestroy(a_);
                cudaEventDestroy(b_);
            }
        }

    private:
        std::string name_;
        cudaEvent_t a_ = nullptr, b_ = nullptr;
        bool stopped_ = false;
    };

    // Reads the laps that have stopped (one wait for the last of them) and books them by name.
    inline void resolve_clocks() {
        TauAccount& acc = account();
        for (TauAccount::Pending& p : acc.pending) {
            check(cudaEventSynchronize(p.b), p.name.c_str());
            float ms = 0.0f;
            check(cudaEventElapsedTime(&ms, p.a, p.b), "cudaEventElapsedTime");
            TauAccount::Row& row = acc.kernels[p.name];
            row.launches += p.launches;
            row.ms += ms;
            cudaEventDestroy(p.a);
            cudaEventDestroy(p.b);
        }
        acc.pending.clear();
    }

    // The host's wall clock of a part between the kernels, booked under `name`.
    class HostClock {
    public:
        explicit HostClock(const char* name) : name_(name), t_(std::chrono::steady_clock::now()) {}
        ~HostClock() {
            account().host_ms[name_] +=
                std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_).count();
        }

    private:
        std::string name_;
        std::chrono::steady_clock::time_point t_;
    };

    // A vector that does not set its elements when it grows (for the big tables that are written whole, item by item,
    // in parallel afterwards: the serial zero-fill of a gigabyte is no part of the work).
    template <class T> struct UninitAllocator : std::allocator<T> {
        template <class U> struct rebind {
            using other = UninitAllocator<U>;
        };
        using std::allocator<T>::allocator;
        template <class U> void construct(U* p) noexcept(std::is_nothrow_default_constructible<U>::value) {
            ::new (static_cast<void*>(p)) U;
        }
        template <class U, class... Args> void construct(U* p, Args&&... args) {
            ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
        }
    };
    template <class T> using UninitVector = std::vector<T, UninitAllocator<T>>;

    template <class T> class DeviceBuf {
    public:
        DeviceBuf() = default;
        explicit DeviceBuf(std::size_t n) {
            allocate(n);
        }
        DeviceBuf(const DeviceBuf&) = delete;
        DeviceBuf& operator=(const DeviceBuf&) = delete;
        DeviceBuf(DeviceBuf&& o) noexcept : p_(o.p_), n_(o.n_) {
            o.p_ = nullptr;
            o.n_ = 0;
        }
        DeviceBuf& operator=(DeviceBuf&& o) noexcept {
            if (this != &o) {
                release();
                p_ = o.p_;
                n_ = o.n_;
                o.p_ = nullptr;
                o.n_ = 0;
            }
            return *this;
        }
        ~DeviceBuf() {
            release();
        }

        // At least one element is allocated (a zero-sized buffer still has a valid
        // pointer).
        void allocate(std::size_t n) {
            release();
            n_ = n;
            tau_pool();
            const auto t0 = std::chrono::steady_clock::now();
            check(cudaMallocAsync(reinterpret_cast<void**>(&p_), std::max<std::size_t>(n, 1) * sizeof(T), nullptr),
                  "cudaMallocAsync");
            TauAccount& a = account();
            a.allocations += 1;
            a.allocation_ms += std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
            a.live += std::max<std::size_t>(n, 1) * sizeof(T);
            a.peak = std::max(a.peak, a.live);
        }
        void release() {
            if (p_ != nullptr) {
                const auto t0 = std::chrono::steady_clock::now();
                cudaFreeAsync(p_, nullptr);
                TauAccount& a = account();
                a.releases += 1;
                a.allocation_ms +=
                    std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
                a.live -= std::max<std::size_t>(n_, 1) * sizeof(T);
                p_ = nullptr;
                n_ = 0;
            }
        }
        void zero() {
            check(cudaMemset(p_, 0, std::max<std::size_t>(n_, 1) * sizeof(T)), "cudaMemset");
        }
        template <class Alloc> void upload(const std::vector<T, Alloc>& v) {
            allocate(v.size());
            if (!v.empty()) {
                check(cudaMemcpy(p_, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy up");
            }
        }
        std::vector<T> download() const {
            std::vector<T> v(n_);
            if (n_ > 0) {
                check(cudaMemcpy(v.data(), p_, n_ * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy down");
            }
            return v;
        }
        std::vector<T> download(std::size_t first, std::size_t count) const {
            std::vector<T> v(count);
            if (count > 0) {
                check(cudaMemcpy(v.data(), p_ + first, count * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy down");
            }
            return v;
        }
        T* get() const {
            return p_;
        }
        std::size_t size() const {
            return n_;
        }

    private:
        T* p_ = nullptr;
        std::size_t n_ = 0;
    };

} // namespace bolt::tau
