// Independent scalar reference for the batched correction. This deliberately
// uses a nonempty receiver set even when the room scene certifies no turns.
#include "../../../src/backend/read/spatial/transport.hpp"
#include "../../../src/backend/read/spatial/flight_batch.hpp"
#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

namespace bolt::read2 {
    Counts correct_host(const Observation*, int, Colour*);
}
int main(int argc, char** argv) {
    using namespace bolt;
    using namespace bolt::read2;
    constexpr int n = 32771;
    std::vector<Observation> input(n);
    std::vector<Colour> host(n), reference(n);
    std::map<std::array<int, 5>, BroadNode> nodes;
    int deposits = 0;
    auto visit = [&](int i, auto callback) {
        auto& a = input[i];
        if (a.cell < 0)
            return;
        for (int k = 0; k < 8; ++k) {
            std::array<int, 5> id{a.cell, a.chart, a.base[0], a.base[1], a.base[2]};
            Real w = 1;
            for (int d = 0; d < 3; ++d) {
                if (k & (1 << d)) {
                    ++id[d + 2];
                    w *= a.fraction[d];
                } else
                    w *= 1 - a.fraction[d];
            }
            if (w > 0)
                callback(nodes[id], w);
        }
    };
    for (int i = 0; i < n; ++i) {
        if (i % 13 == 0)
            continue;
        auto& a = input[i];
        a.cell = i % 3;
        a.chart = i % 5 - 1;
        a.base[0] = i % 7 - 3;
        a.base[1] = (i / 7) % 5;
        a.base[2] = -9;
        a.fraction = {Real(i % 8) / 8, Real(i % 17) / 17, Real(i % 41) / 41};
        a.area = i % 19 == 1 ? Real(1e-4) : Real(1) + i % 29;
        a.field = {Real(i % 7), 0, Real(1) / 3};
        a.continuation = {a.field.x * Real(1.17), 1, Real(i % 11) / 31};
        visit(i, [&](BroadNode& node, Real w) {
            node.add(a.area * w, a.continuation, a.field);
            ++deposits;
        });
    }
    int changed = 0;
    for (int i = 0; i < n; ++i) {
        visit(i, [&](BroadNode& node, Real w) {
            auto& v = reference[i];
            v = v + w * Colour{node.response(0), node.response(1), node.response(2)};
        });
        changed += reference[i].x != 0;
    }
    bool device = argc > 1 && std::strcmp(argv[1], "device") == 0;
    Counts cost;
    if (device) {
#ifdef BOLT_READ2_CUDA
        cost = correct_device(input.data(), n, host.data());
#else
        return 2;
#endif
    } else
        cost = correct_host(input.data(), n, host.data());
    int errors = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 3; ++j)
            errors += reference[i][j] != host[i][j];
    std::printf("FLIGHT_BATCH device=%d nodes=%d links=%d changed=%d errors=%d\n", int(device), cost.nodes, cost.links,
                changed, errors);
    return errors || !changed || cost.links != deposits || size_t(cost.nodes) != nodes.size();
}
