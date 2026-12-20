#pragma once
#include "bolt/backend/empty/table.hpp"
#include <algorithm>

namespace bolt::assembly2 {
    // The upstream stable sort adds equal rows in insertion order. Do
    // exactly those additions while streaming, then sort unique rows only.
    template <class Original> struct Column {
        using Item = std::pair<int, std::array<Real, 5>>;
        Original original;
        std::vector<int>* slots;
        std::vector<Item> items;
        Column(bool fast, int n) : slots(nullptr) {
            if (fast) {
                static thread_local std::vector<int> index;
                if (index.size() < std::size_t(n))
                    index.resize(n, -1);
                slots = &index;
            }
        }
        void add(int row, const std::array<Real, 5>& x) {
            if (!slots) {
                original.add(row, x);
                return;
            }
            auto& i = (*slots)[row];
            if (i < 0) {
                items.emplace_back(row, x);
                i = int(items.size()) - 1;
            } else {
                auto& sum = items[i].second;
                for (int j = 0; j < 5; j++)
                    sum[j] += x[j];
            }
        }
        std::vector<Item> done() {
            if (!slots)
                return original.done();
            for (auto& item : items)
                (*slots)[item.first] = -1;
            std::sort(items.begin(), items.end(), [](auto& a, auto& b) { return a.first < b.first; });
            return std::move(items);
        }
    };

    // A landing normally hits only a handful of entries. Reuse the
    // output arrays and insert in sorted order, retaining equal-key order.
    inline void add(Landing& l, int entry, Real w, Vec2 moment) {
        auto i = l.entries.size();
        while (i && l.entries[i - 1] > entry)
            --i;
        if (i && l.entries[i - 1] == entry) {
            l.shares[i - 1] += w;
            l.pos[i - 1][0] += moment.x;
            l.pos[i - 1][1] += moment.y;
            return;
        }
        l.entries.insert(l.entries.begin() + i, entry);
        l.shares.insert(l.shares.begin() + i, w);
        l.pos.insert(l.pos.begin() + i, std::array<Real, 2>{moment.x, moment.y});
    }
}  // namespace bolt::assembly2
