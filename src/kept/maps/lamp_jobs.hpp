#pragma once
#include "backend/lamp/follow.hpp"
#include "backend/read/read2.hpp"
#include <exception>
#include <climits>
#include <unordered_map>

namespace bolt::read2 {
    // Short lamps do not fill a host team at the logical 256-line block
    // size. Run subsets independently, then replay the writes in block order.
    constexpr long batch_lines = 4;
    static_assert(lamp_detail::BLOCK_LINES % batch_lines == 0);

    inline void add_host(const std::vector<int>& keys, const std::vector<Contribution>& values, Colour** fields,
                         size_t n) {
        size_t i = 0;
        while (i < keys.size()) {
            const int block = values[i].block;
            std::unordered_map<int, Colour> sums;
            do {
                auto& s = sums[keys[i]];
                s = s + values[i++].weight;
            } while (i < keys.size() && values[i].block == block);
            for (auto [key, amount] : sums) {
                auto& slot = fields[key / n][key % n];
                slot = slot + amount;
            }
        }
    }

    template <class Follow>
    void lamp_jobs(long lines, const Carrier& carrier, const AssembledScene& scene,
                   const std::vector<std::unique_ptr<EntryLocator>>& locators, const Channels& channels,
                   const LampCounts& counts, const lamp_detail::EventShares& table, Follow follow, LampSide& out,
                   lamp_detail::SequenceMap& sequences, Colour& landed, std::vector<lamp_detail::ExitRecord>& records) {
        Timer timer;
        double trace = 0, pack = 0, apply = 0;
        // A split footprint may cost much more than the adjacent line.
        // Give it its own work item and retain canonical summation blocks.
        const bool footprints = gpu_default_on("BOLT_READ2_FOOTPRINT");
        const long stride = footprints ? 1 : batch_lines;
        const long batch_count = lamp_detail::BLOCK_LINES / stride;
        const long jobs = (lines + stride - 1) / stride;
        std::vector<LampLog> logs(jobs);
        std::vector<std::vector<lamp_detail::ExitRecord>> exits(jobs);
        std::exception_ptr failure;
#pragma omp parallel
        {
            lamp_detail::Follower follower(carrier, scene, locators, channels, counts, nullptr, true);
            follower.set_event_shares(&table);
#pragma omp for schedule(dynamic, 1)
            for (long j = 0; j < jobs; ++j) {
                try {
                    auto& log = logs[j];
                    follower.record_flux(&log);
                    follower.record_exits(&exits[j]);
                    follow(follower, j, nullptr, stride);
                    log.after.swap(follower.after);
                    log.counts = follower.take_ledger();
                } catch (...) {
#pragma omp critical(read2_lamp_error)
                    if (!failure)
                        failure = std::current_exception();
                }
            }
        }
        if (failure)
            std::rethrow_exception(failure);
        timer.lap(trace);
        size_t size = 0;
        for (const auto& log : logs)
            size += log.flux.size();
        std::vector<int> keys;
        std::vector<Contribution> values;
        keys.reserve(size);
        values.reserve(size);
        for (long first = 0; first < jobs; first += batch_count) {
            LampLedger ledger;
            Colour received{};
            lamp_detail::SequenceMap partial;
            for (long j = first; j < std::min(jobs, first + batch_count); ++j) {
                auto& log = logs[j];
                ledger.add(log.counts);
                for (auto [field, value] : log.book)
                    ledger.*field = ledger.*field + value;
                for (const auto& l : log.landings) {
                    received = received + l.power;
                    if (!l.key.empty()) {
                        auto& slot = partial[l.key][l.entry];
                        slot = slot + l.power;
                    }
                }
                for (auto [i, value] : log.after)
                    out.after_first.at(i) = out.after_first.at(i) + value;
                for (auto [i, value] : log.flux) {
                    keys.push_back(i);
                    values.push_back({value, int(first / batch_count)});
                }
                for (auto& exit : exits[j])
                    records.push_back(std::move(exit));
                log = {};
            }
            out.ledger.add(ledger);
            landed = landed + received;
            for (const auto& [key, entries] : partial)
                for (const auto& [entry, value] : entries) {
                    auto& slot = sequences[key][entry];
                    slot = slot + value;
                }
        }
        timer.lap(pack);
        Colour* fields[] = {out.S.data(), out.laid_in.data(), out.crossings.data(), out.incident.data()};
        bool gpu = false;
#ifdef BOLT_READ2_CUDA
        // Avoid a four-field round trip for a sparse write log.
        const bool sparse = size * (sizeof(int) + sizeof(Contribution)) < 4 * out.S.size() * sizeof(Colour);
        if (!flag("BOLT_READ2_HOST") && size && size <= 8000000 && !(footprints && sparse)) {
            add_device(keys, values, fields, out.S.size());
            gpu = true;
        }
#endif
        if (!gpu)
            add_host(keys, values, fields, out.S.size());
        timer.lap(apply);
        std::printf("READ2_DEPOSIT lines=%ld updates=%zu device=%d follow_ms=%.3f pack_ms=%.3f apply_ms=%.3f\n", lines,
                    size, int(gpu), trace, pack, apply);
    }
}  // namespace bolt::read2
