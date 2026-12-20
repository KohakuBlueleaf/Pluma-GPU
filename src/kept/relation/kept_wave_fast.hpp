#pragma once
#include "resident.hpp"
#include <memory>
#include <vector>

namespace bolt::kept_wave_fast {
    bool requested();
    void preload();
    struct State;
    std::shared_ptr<State> upload(const resident::Input& in);
    resident::Output run(State& s, const std::vector<int>& active, const std::vector<Real>& shares,
                         const resident::Ready& ready);
}  // namespace bolt::kept_wave_fast
