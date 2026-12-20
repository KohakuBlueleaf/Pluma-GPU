// The rows of the read by look-up kept for a later sum (BOLT_GPU_READ=1): a row whose every item is linear in the
// solution (an out-entry, a private unknown, a named product, an in-entry with no reconstruction around it) is
// written here instead of being read; by thread, event and item, by index into one flat array of the solution's
// values. row_sum_pixel is the sum of Reader::read_row over a pixel's events, item for item. The field is summed
// in double precision: its order is not the CPU walk's, so it is made exact to well below a float's rounding.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "bolt/core/colour.hpp"

#if defined(__CUDACC__)
#define BOLT_HD __host__ __device__
#else
#define BOLT_HD
#endif

namespace bolt {

    namespace read_connect {
        struct Ledger;
    }

    // The high bit of an item's index: the item is one of the cell's own unknowns (a private unknown or a named
    // product), whose range is the row's span.
    constexpr std::uint32_t ROW_OWN = 0x80000000u;

    // One thread's rows of a block: by event (event_first, events + 1 places from 0: where each event's items
    // start; event_scale: the line's share the read multiplies the row by) and item (item_index into the flat
    // values, item_weight). A pixel's events are contiguous in the ledger of the thread that read it.
    struct RowLedger {
        std::vector<std::int64_t> event_first{0};
        std::vector<Real> event_scale;
        std::vector<std::uint32_t> item_index;
        std::vector<Colour> item_weight;
        // The most bytes of items and events this ledger holds in a block: a row that would pass it is read
        // on the CPU instead (Reader::defer_row returns false), so the ledgers' host memory and the device's
        // buffers are bounded whatever the scene. `overflow` counts the row items so read on the CPU.
        std::size_t byte_limit = static_cast<std::size_t>(-1);
        std::int64_t overflow = 0;
        static constexpr std::size_t ITEM_BYTES = sizeof(std::uint32_t) + sizeof(Colour);
        static constexpr std::size_t EVENT_BYTES = sizeof(std::int64_t) + sizeof(Real);
        // Whether a row of n items fits the budget.
        bool fits(std::size_t n) const {
            const std::size_t used = item_index.size() * ITEM_BYTES + (event_scale.size() + 2) * EVENT_BYTES;
            return used <= byte_limit && n <= (byte_limit - used) / ITEM_BYTES;
        }
        // Optional sink for the walk, used only while recording this block.
        read_connect::Ledger* connections = nullptr;

        void clear() {
            overflow = 0;
            event_first.assign(1, 0);
            event_scale.clear();
            item_index.clear();
            item_weight.clear();
        }
        std::int64_t events() const { return static_cast<std::int64_t>(event_scale.size()); }
        std::int64_t items() const { return static_cast<std::int64_t>(item_index.size()); }
    };

    // Where a pixel's rows are: the thread's ledger and its events [e0, e1).
    struct PixelRows {
        std::int32_t thread = 0;
        std::int64_t e0 = 0, e1 = 0;
    };

    // The solution's values as one array: u, then xu, then every cell's named products (product_first[c][set] is
    // where product `set` of cell c starts; -1 where the solution does not hold it).
    struct RowValues {
        std::vector<Real> values;  // three a value
        std::int64_t xu_first = 0;
        std::vector<std::vector<std::int64_t>> product_first;
    };

    // The sums of a pixel's events [e0, e1) of one thread's ledger. field: the scale times the row's sum of weight
    // times value, accumulated in double precision (the device's and the host fallback's sum of the rows);
    // magnitude: the same sum of the terms' absolute values (the size the float sum's rounding is relative to);
    // span: the scale times the weights times half the range of the own values, in Real, rounded as
    // Reader::read_row and Reader::run round it.
    BOLT_HD inline void row_sum_pixel(std::int64_t e0, std::int64_t e1, const std::int64_t* event_first,
                                      const Real* event_scale, const std::uint32_t* item_index, const Real* item_weight,
                                      const Real* values, double* field, double* magnitude, Real* span) {
        double F[3] = {0, 0, 0}, M[3] = {0, 0, 0};
        Real S[3] = {0, 0, 0};
        for (std::int64_t e = e0; e < e1; ++e) {
            double f[3] = {0, 0, 0}, m[3] = {0, 0, 0};
            Real w[3] = {0, 0, 0};
            Real lo[3], hi[3];
            bool own = false;
            for (int ch = 0; ch < 3; ++ch) {
                lo[ch] = static_cast<Real>(INFINITY);
                hi[ch] = -lo[ch];
            }
            for (std::int64_t k = event_first[e]; k < event_first[e + 1]; ++k) {
                const std::uint32_t at = item_index[k];
                const std::int64_t v = 3 * static_cast<std::int64_t>(at & ~ROW_OWN);
                const bool mine = (at & ROW_OWN) != 0;
                own = own || mine;
                for (int ch = 0; ch < 3; ++ch) {
                    const Real wt = item_weight[3 * k + ch], x = values[v + ch];
                    const double term = static_cast<double>(wt) * static_cast<double>(x);
                    f[ch] += term;
                    m[ch] += term < 0 ? -term : term;
                    if (mine) {
                        w[ch] = w[ch] + (wt < 0 ? -wt : wt);
                        lo[ch] = x < lo[ch] ? x : lo[ch];
                        hi[ch] = hi[ch] < x ? x : hi[ch];
                    }
                }
            }
            const Real s = event_scale[e];
            const double sd = static_cast<double>(s);
            for (int ch = 0; ch < 3; ++ch) {
                F[ch] += sd * f[ch];
                M[ch] += (sd < 0 ? -sd : sd) * m[ch];
                const Real sp = own ? Real(0) + w[ch] * (static_cast<Real>(0.5) * (hi[ch] - lo[ch])) : Real(0);
                S[ch] = S[ch] + s * sp;
            }
        }
        for (int ch = 0; ch < 3; ++ch) {
            field[ch] = F[ch];
            magnitude[ch] = M[ch];
            span[ch] = S[ch];
        }
    }

}  // namespace bolt
