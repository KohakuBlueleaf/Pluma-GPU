#pragma once
#include "kept_columns.hpp"

namespace bolt::lamp_detail {
    // Stage zero and later beam stages have different dependencies. Only a
    // stopped origin needs a second copy. Every pooled stage still runs in
    // the final pass, including records restored from an unchanged prefix.
    struct StageReplay {
        struct Saved {
            size_t events;
            std::vector<ExitRecord> stops;
            std::vector<std::pair<int, Colour>> row, cross, incident, straight, out;
            Colour kept, absorbed, cut, unresolved, sink, lost, laid, dropped;
        };
        std::vector<std::unique_ptr<Saved>> saved;
        void save(size_t w, const Columns& c, const std::vector<ExitRecord>& stops, size_t n) {
            if (stops.empty())
                return;
            saved[w] = std::make_unique<Saved>(Saved{n, stops, c.rows[w], c.crossings[w], c.incidents[w], c.straight[w],
                                                     c.straight_out[w], c.kept[w], c.absorbed[w], c.cut[w],
                                                     c.unresolved[w], c.sink[w], c.lost[w], c.laid[w], c.dropped[w]});
        }
        long select(Columns& c, const std::vector<std::vector<EventRecord>>& events, const EventShares& shares) {
            long n = 0;
#pragma omp parallel for reduction(+ : n)
            for (long w = 0; w < long(saved.size()); ++w) {
                if (!saved[w])
                    continue;
                for (size_t i = 0; i < saved[w]->events; ++i) {
                    auto& e = events[w][i];
                    if (shares.at(e.cell, e.piece) > 0) {
                        saved[w].reset();
                        break;
                    }
                }
                if (saved[w]) {
                    c.complete[w] = true;
                    ++n;
                }
            }
            return n;
        }
        void restore(Columns& c, std::vector<std::vector<ExitRecord>>& records) {
#pragma omp parallel for
            for (long w = 0; w < long(saved.size()); ++w) {
                if (!saved[w])
                    continue;
                auto z = std::move(saved[w]);
                records[w] = std::move(z->stops);
                c.rows[w] = std::move(z->row);
                c.crossings[w] = std::move(z->cross);
                c.incidents[w] = std::move(z->incident);
                c.straight[w] = std::move(z->straight);
                c.straight_out[w] = std::move(z->out);
                c.kept[w] = z->kept;
                c.absorbed[w] = z->absorbed;
                c.cut[w] = z->cut;
                c.unresolved[w] = z->unresolved;
                c.sink[w] = z->sink;
                c.lost[w] = z->lost;
                c.laid[w] = z->laid;
                c.dropped[w] = z->dropped;
            }
        }
    };
}  // namespace bolt::lamp_detail
