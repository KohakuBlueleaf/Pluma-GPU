// Bounded scheduling for exit_relation_pass. Each OpenMP thread keeps its own follower.
#pragma once

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <mutex>
#include <vector>

namespace bolt::lamp_detail {

    // A slot owns all the stopped lines of one cell. Only its last worker can advance
    // it to another stage. The other workers can already be walking the next cells.
    template <class Stage> class CellQueue {
        struct Slot {
            Stage stage;
            std::size_t cursor = 0, end = 0, remaining = 0;
            bool active = false;
        };
        std::array<Slot, 4> slots_;
        std::mutex lock_;
        std::condition_variable ready_;
        std::size_t next_ = 0, active_ = 0;
        std::exception_ptr failure_;

    public:
        // start and advance prepare a stage outside the lock and return its origin
        // count (zero retires the cell). visit handles a contiguous chunk of its order.
        template <class Start, class Visit, class Advance>
        void run(const std::vector<int>& cells, int threads, Start start, Visit visit, Advance advance) {
            try {
                std::unique_lock guard(lock_);
                for (;;) {
                    if (failure_) {
                        return;
                    }
                    Slot* slot = nullptr;
                    for (Slot& s : slots_) {
                        if (s.cursor < s.end || (!s.active && next_ < cells.size())) {
                            slot = &s;
                            break;
                        }
                    }
                    if (!slot) {
                        if (active_ == 0) {
                            return;
                        }
                        ready_.wait(guard);
                        continue;
                    }

                    std::size_t count;
                    if (!slot->active) {
                        const int cell = cells[next_++];
                        slot->active = true;
                        ++active_;
                        guard.unlock();
                        count = start(slot->stage, cell);
                    } else {
                        const std::size_t begin = slot->cursor;
                        // Amortise the queue lock, then steal single origins near the tail.
                        const auto left = slot->end - begin;
                        const auto chunk = std::clamp<std::size_t>(left / (8 * threads), 1, 8);
                        slot->cursor += chunk;
                        guard.unlock();
                        visit(slot->stage, begin, begin + chunk);
                        guard.lock();
                        slot->remaining -= chunk;
                        if (slot->remaining) {
                            continue;
                        }
                        // Every visit has published its records via this mutex. No worker
                        // can claim more from this slot until the next stage is published.
                        guard.unlock();
                        count = advance(slot->stage);
                    }

                    guard.lock();
                    slot->cursor = 0;
                    slot->end = slot->remaining = count;
                    if (!count) {
                        slot->active = false;
                        --active_;
                    }
                    ready_.notify_all();
                }
            } catch (...) {
                std::lock_guard guard(lock_);
                if (!failure_) {
                    failure_ = std::current_exception();
                }
                ready_.notify_all();
            }
        }

        void check() const {
            if (failure_) {
                std::rethrow_exception(failure_);
            }
        }
    };

}  // namespace bolt::lamp_detail
