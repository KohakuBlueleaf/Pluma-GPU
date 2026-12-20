#pragma once
#include "bolt/backend/empty/table.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace bolt::assembly2 {
    // Check before conditioning. Byte compare each scalar, including signed zero.
    struct Differences {
        long mismatches = 0;
        double worst = 0;
        template <class T> void compare(const T& x, const T& y) {
            if constexpr (std::is_arithmetic_v<T>) {
                if (std::memcmp(&x, &y, sizeof(T))) {
                    ++mismatches;
                    double delta = std::abs(double(x) - double(y));
                    if (!std::isfinite(delta))
                        worst = INFINITY;
                    else if (delta > worst)
                        worst = delta;
                }
            } else {
                compare(x.size(), y.size());
                for (std::size_t i = 0; i < x.size() && i < y.size(); i++)
                    compare(x[i], y[i]);
            }
        }
    };
    inline void verify(const EmptyTable& x, const EmptyTable& y) {
        Differences diff;
#define FIELD(member) diff.compare(x.member, y.member)
        FIELD(s);
        FIELD(c);
        FIELD(G.rows);
        FIELD(G.cols);
        FIELD(G.vals);
        FIELD(M);
        FIELD(lost);
        FIELD(sink);
        FIELD(lost_moment);
        FIELD(sink_moment);
        FIELD(spread);
        FIELD(distance);
        FIELD(counts.directions);
        FIELD(counts.faces_tested);
        FIELD(counts.receivers);
        FIELD(counts.receivers_idle);
        FIELD(counts.splits);
        FIELD(counts.splits_idle);
        FIELD(counts.piece_tests);
        FIELD(counts.values);
        FIELD(counts.strata_samples);
        FIELD(counts.strata);
        FIELD(counts.at_cap);
        FIELD(counts.cap_weight);
        FIELD(counts.sub_directions);
        FIELD(counts.visits);
        FIELD(counts.decision_lines);
        FIELD(counts.decision_finds);
        FIELD(cover_support_tests);
        FIELD(cover.size());
        for (std::size_t i = 0; i < x.cover.size() && i < y.cover.size(); i++) {
            FIELD(cover[i].end);
            FIELD(cover[i].node);
            FIELD(cover[i].fraction);
            FIELD(cover[i].invalid);
        }
#undef FIELD
        std::fprintf(stderr, "ASSEMBLY2_CHECK %s mismatches=%ld worst_abs=%.9g edges=%zu\n",
                     diff.mismatches ? "FAIL" : "PASS", diff.mismatches, diff.worst, x.G.vals.size());
        if (diff.mismatches)
            throw std::runtime_error("Assembly2 failed host comparison");
    }
}  // namespace bolt::assembly2
