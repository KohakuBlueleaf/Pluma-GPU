#pragma once
#include <algorithm>
#include <memory>
#include <type_traits>
#include <vector>

namespace bolt::assembly2 {
    // The initial root set uses ordinary vector growth. Once the number of
    // roots is known we can first-touch new template pages in parallel.
    // If the estimate is exceeded, resume ordinary vector growth.
    template <class T> class TemplateArray {
        static_assert(std::is_trivially_destructible_v<T>);
        static_assert(std::is_nothrow_default_constructible_v<T>);
        static_assert(std::is_nothrow_copy_constructible_v<T>);
        std::vector<T> base;
        T* arena = nullptr;
        size_t count = 0, capacity = 0;

        void release() {
            if (arena)
                std::allocator<T>{}.deallocate(arena, capacity);
            arena = nullptr;
        }

    public:
        TemplateArray() = default;
        TemplateArray(const TemplateArray&) = delete;
        TemplateArray& operator=(const TemplateArray&) = delete;
        ~TemplateArray() { release(); }
        size_t size() const { return arena ? count : base.size(); }
        T* data() { return arena ? arena : base.data(); }
        const T* data() const { return arena ? arena : base.data(); }
        T& operator[](size_t i) { return data()[i]; }
        const T& operator[](size_t i) const { return data()[i]; }
        void push_back(const T& value) { base.push_back(value); }
        void reserve(size_t estimate, bool parallel) {
            if (!parallel || estimate <= base.size()) {
                base.reserve(estimate);
                return;
            }
            capacity = estimate;
            count = base.size();
            arena = std::allocator<T>{}.allocate(capacity);
            std::uninitialized_copy(base.begin(), base.end(), arena);
        }
        void resize(size_t n) {
            if (arena && n > capacity) {
                base.assign(arena, arena + count);
                release();
            }
            if (!arena) {
                base.resize(n);
                return;
            }
            // The value initialization matters for unused positions in
            // sparse child runs. Never let a hole contribute a split.
            const int first = int(count), last = int(n);
#pragma omp parallel for schedule(static) if (last - first >= 4096)
            for (int i = first; i < last; ++i)
                ::new (static_cast<void*>(arena + i)) T();
            count = n;
        }
    };
}  // namespace bolt::assembly2
