#pragma once
#include <exception>
#include "follow.hpp"

namespace bolt::lamp_detail {
    // A survey column can become the final column without another trace
    // when neither of the two global share calculations can affect it.
    struct Columns {
        using Rows = std::vector<std::vector<std::pair<int, Colour>>>;
        Rows rows, crossings, incidents, straight, straight_out;
        std::vector<Colour> kept, absorbed, cut, unresolved, sink, lost, laid, dropped;
        std::vector<char> complete;

        // The thirteen vectors are made at once, each by a thread of its own (the first touch of their pages is most of the
        // time): the final pass's output initialisation was one thread after the other.
        void resize(size_t n) {
            Rows* nested[] = {&rows, &crossings, &incidents, &straight, &straight_out};
            std::vector<Colour>* plain[] = {&kept, &absorbed, &cut, &unresolved, &sink, &lost, &laid, &dropped};
            std::exception_ptr failure;
#pragma omp parallel for schedule(static, 1) if (n > 65536)
            for (int i = 0; i < 13; ++i) {
                try {
                    if (i < 5)
                        nested[i]->resize(n);
                    else
                        plain[i - 5]->resize(n);
                } catch (...) {
#pragma omp critical(kept_columns_resize)
                    if (!failure)
                        failure = std::current_exception();
                }
            }
            if (failure)
                std::rethrow_exception(failure);
        }
        // An origin emitting any stopped records participates in beam
        // pooling. Other origins are independent once event shares are known.
        long select(const std::vector<std::vector<EventRecord>>& events, const EventShares& shares) {
            long count = 0;
#pragma omp parallel for reduction(+ : count) schedule(static)
            for (long w = 0; w < static_cast<long>(complete.size()); ++w) {
                if (complete[w]) {
                    for (const auto& e : events[w]) {
                        if (shares.at(e.cell, e.piece) > 0) {
                            complete[w] = 0;
                            break;
                        }
                    }
                }
                if (complete[w]) {
                    ++count;
                } else {
                    for (auto* group : {&rows, &crossings, &incidents, &straight, &straight_out})
                        (*group)[w].clear();
                    for (auto* group : {&kept, &absorbed, &cut, &unresolved, &sink, &lost, &laid, &dropped})
                        (*group)[w] = {};
                }
            }
            return count;
        }
    };
}  // namespace bolt::lamp_detail
