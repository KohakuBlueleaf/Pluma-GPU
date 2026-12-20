#pragma once
#include <array>
#include <memory>
#include <vector>

namespace bolt::read2 {
    // Lamp blocks touch a small fraction of four full scene fields. An
    // untouched page represents zeros. Each array belongs to one follower.
    template <class T> class LampArray {
        static constexpr std::size_t size = 256;
        using Page = std::array<T, size>;
        std::vector<std::unique_ptr<Page>> pages;
        std::vector<T> dense;

    public:
        void init(std::size_t n, bool sparse) {
            if (sparse)
                pages.resize((n + size - 1) / size);
            else
                dense.assign(n, T{});
        }
        T& operator[](std::size_t i) {
            if (pages.empty())
                return dense[i];
            auto& page = pages[i / size];
            if (!page)
                page = std::make_unique<Page>();
            return (*page)[i % size];
        }
    };
}  // namespace bolt::read2
