#pragma once

#include <cstdio>
#include <cstdlib>

namespace bolt {
    // Instantiate at the stage entry point so standalone programs and replays
    // receive the same one-time diagnostic as read_scene.
    struct DisabledStage {
        DisabledStage(const char* key, const char* reason) {
            if (const char* v = std::getenv(key); v && *v == '1')
                std::fprintf(stderr, "BOLT_DISABLED %s %s\n", key, reason);
        }
    };
}  // namespace bolt
