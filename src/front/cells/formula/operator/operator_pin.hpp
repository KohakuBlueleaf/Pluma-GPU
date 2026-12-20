// Page-locked host arrays for the operator stage (private to frontend/formula/device/operator): a typed block of the
// host's page-locked memory that only grows. The stage's host side fills them directly (the batch going up) and the
// device's copies go into them (the product coming down); because they only grow, a maker that is called again finds
// them allocated.
#pragma once

#include <cuda_runtime.h>

#include <sys/resource.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace bolt::detail::op_device {

    // What the page-locked arrays of the process hold and cost: bytes held now, and the microseconds spent allocating.
    struct PinStats {
        std::atomic<long> held{0}, micros{0}, plain{0};
    };
    inline PinStats& pin_stats() {
        static PinStats s;
        return s;
    }

    // Which arrays are page-locked. A page-locked array costs about a second a gigabyte to take and half as much to
    // give back, and a copy from or to it runs several times faster than from plain memory: that pays for a caller that
    // calls many times, not for one that calls once. NONE: every array plain host memory (the copies are the driver's
    // staged ones); BULK: page-locked only the arrays of at least `bulk` bytes; ALL: every array.
    enum class PinMode { ALL, NONE, BULK };
    struct PinPolicy {
        PinMode mode = PinMode::NONE;
        std::size_t bulk = std::size_t{32} << 20;
    };
    // The policy of the maker whose method this thread is in (null: every array page-locked).
    inline const PinPolicy*& pin_policy_slot() {
        static thread_local const PinPolicy* slot = nullptr;
        return slot;
    }
    struct PinPolicyScope {
        const PinPolicy* before;
        explicit PinPolicyScope(const PinPolicy* policy) : before(pin_policy_slot()) { pin_policy_slot() = policy; }
        ~PinPolicyScope() { pin_policy_slot() = before; }
        PinPolicyScope(const PinPolicyScope&) = delete;
        PinPolicyScope& operator=(const PinPolicyScope&) = delete;
    };

    // The pages of a plain block touched by several threads: its first touch (a fault a page) is then not made later,
    // one page at a time, by the one thread that the driver copies with or that writes it.
    inline void prefault(void* block, std::size_t bytes) {
        constexpr std::size_t PAGE = 4096;
        const unsigned threads = std::min(24u, std::max(1u, std::thread::hardware_concurrency()));
        const std::size_t pages = (bytes + PAGE - 1) / PAGE, per = (pages + threads - 1) / threads;
        std::vector<std::thread> team;
        for (unsigned t = 0; t < threads; ++t) {
            team.emplace_back([=]() {
                volatile char* at = static_cast<volatile char*>(block);
                for (std::size_t k = t * per; k < std::min(pages, (t + 1) * per); ++k) {
                    at[k * PAGE] = 0;
                }
            });
        }
        for (std::thread& t : team) {
            t.join();
        }
    }

    // The sentence that refuses a page-locked block the driver cannot give: the megabytes asked, what the stage holds
    // page-locked, what the host and the card say they have, and the limit of locked memory (-1: none).
    inline std::string pin_refusal(std::size_t bytes, std::size_t count, std::size_t element, cudaError_t error) {
        const auto mb = [](double bytes_) { return static_cast<float>(bytes_ / 1048576.0); };
        long available_kb = -1;
        {
            std::ifstream info("/proc/meminfo");
            std::string key;
            long value = 0;
            std::string unit;
            while (info >> key >> value >> unit) {
                if (key == "MemAvailable:") {
                    available_kb = value;
                    break;
                }
            }
        }
        rlimit lock{};
        getrlimit(RLIMIT_MEMLOCK, &lock);
        std::size_t free_device = 0, total_device = 0;
        cudaMemGetInfo(&free_device, &total_device);
        char text[512];
        std::snprintf(text, sizeof text,
                      "operator device: page-locked memory: the driver cannot give %.1f MB (%zu elements of %zu "
                      "bytes): %s; the stage holds %.1f MB "
                      "page-locked; the host has %.1f MB available, the limit of locked memory is %s; the card has "
                      "%.1f of %.1f MB free",
                      mb(static_cast<double>(bytes)), count, element, cudaGetErrorString(error),
                      mb(static_cast<double>(pin_stats().held.load())),
                      available_kb < 0 ? -1.0f : mb(static_cast<double>(available_kb) * 1024.0),
                      lock.rlim_cur == RLIM_INFINITY ? "none" : std::to_string(lock.rlim_cur / 1048576).c_str(),
                      mb(static_cast<double>(free_device)), mb(static_cast<double>(total_device)));
        return text;
    }

    template <class T> class Pin {
    public:
        Pin() = default;
        Pin(const Pin&) = delete;
        Pin& operator=(const Pin&) = delete;
        ~Pin() { release(); }
        // Gives the memory back (the size becomes 0).
        void release() {
            if (p_ != nullptr) {
                if (pinned_) {
                    cudaFreeHost(p_);
                    pin_stats().held -= static_cast<long>(cap_ * sizeof(T));
                } else {
                    std::free(p_);
                    pin_stats().plain -= static_cast<long>(cap_ * sizeof(T));
                }
                p_ = nullptr;
            }
            n_ = cap_ = 0;
        }
        // Room for n elements (the contents are not kept when it has to grow); the size becomes n. Page-locked or plain
        // by the policy of the thread's maker.
        void resize(std::size_t n) {
            if (n > cap_) {
                const auto t0 = std::chrono::steady_clock::now();
                release();
                const std::size_t bytes = (n > 0 ? n : 1) * sizeof(T);
                const PinPolicy* policy = pin_policy_slot();
                pinned_ = policy == nullptr || policy->mode == PinMode::ALL ||
                          (policy->mode == PinMode::BULK && bytes >= policy->bulk);
                if (pinned_) {
                    const cudaError_t e = cudaMallocHost(reinterpret_cast<void**>(&p_), bytes);
                    if (e != cudaSuccess) {
                        cudaGetLastError();
                        throw std::runtime_error(pin_refusal(bytes, n, sizeof(T), e));
                    }
                    pin_stats().held += static_cast<long>(n * sizeof(T));
                } else {
                    p_ = static_cast<T*>(std::malloc(bytes));
                    if (p_ == nullptr) {
                        throw std::runtime_error("operator device: host memory: cannot give " +
                                                 std::to_string(bytes >> 20) + " MB");
                    }
                    pin_stats().plain += static_cast<long>(n * sizeof(T));
                    if (bytes >= (std::size_t{4} << 20) && std::getenv("BOLT_OPERATOR_NO_PREFAULT") == nullptr) {
                        prefault(p_, bytes);
                    }
                }
                cap_ = n;
                pin_stats().micros +=
                    std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0)
                        .count();
            }
            n_ = n;
        }
        std::size_t size() const { return n_; }
        bool empty() const { return n_ == 0; }
        T* data() { return p_; }
        const T* data() const { return p_; }
        T& operator[](std::size_t i) { return p_[i]; }
        const T& operator[](std::size_t i) const { return p_[i]; }
        T* begin() { return p_; }
        T* end() { return p_ + n_; }
        const T* begin() const { return p_; }
        const T* end() const { return p_ + n_; }

    private:
        T* p_ = nullptr;
        std::size_t n_ = 0, cap_ = 0;
        bool pinned_ = true;
    };

}  // namespace bolt::detail::op_device
