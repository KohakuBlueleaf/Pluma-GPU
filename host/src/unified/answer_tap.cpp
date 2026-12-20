#include "bolt/unified/answer_tap.hpp"

#include <atomic>

namespace bolt {

    namespace {
        std::atomic<AnswerTap*> installed{nullptr};
    }

    AnswerTap* answer_tap() {
        return installed.load(std::memory_order_acquire);
    }

    void set_answer_tap(AnswerTap* tap) {
        installed.store(tap, std::memory_order_release);
    }

}  // namespace bolt
