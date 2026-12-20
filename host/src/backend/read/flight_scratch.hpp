#pragma once
#include <vector>
#include <utility>

namespace bolt::read2 {
    // Borrow capacity only. A recursive call sees an empty slot. Clear any
    // handles before returning storage and bound retention per thread/type.
    template <typename T> class Scratch {
        std::vector<T>& data;
        bool enabled;
        static std::vector<T>& slot() {
            static thread_local std::vector<T> cache;
            return cache;
        }

    public:
        Scratch(std::vector<T>& v, bool use) : data(v), enabled(use) {
            if (enabled)
                data.swap(slot());
        }
        Scratch(const Scratch&) = delete;
        ~Scratch() {
            if (enabled && data.capacity() > slot().capacity() && data.capacity() <= (1u << 20) / sizeof(T)) {
                data.clear();
                data.swap(slot());
            }
        }
    };
}  // namespace bolt::read2
