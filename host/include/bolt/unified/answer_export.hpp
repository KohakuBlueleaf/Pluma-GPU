#pragma once
#include <memory>
#include <utility>

namespace bolt {
    struct AnswerTables;
    class KeptArena;
    namespace answer_detail {
        // The upload worker borrows the scene binding only while exporting cells.
        struct AnswerBinding {
            inline static thread_local std::shared_ptr<KeptArena> staging;
            std::shared_ptr<KeptArena> previous;
            explicit AnswerBinding(std::shared_ptr<KeptArena> arena)
                : previous(std::exchange(staging, std::move(arena))) {}
            ~AnswerBinding() { staging = std::move(previous); }
            AnswerBinding(const AnswerBinding&) = delete;
        };
        // The triangle callback can lend its newly allocated table to the
        // enclosing formula callback. A shared or unrelated table is copied.
        struct AnswerExport {
            inline static thread_local AnswerExport* current = nullptr;
            AnswerExport* previous;
            std::shared_ptr<AnswerTables> meeting;
            AnswerExport() : previous(std::exchange(current, this)) {}
            ~AnswerExport() { current = previous; }
            AnswerExport(const AnswerExport&) = delete;
        };
    }  // namespace answer_detail
}  // namespace bolt
