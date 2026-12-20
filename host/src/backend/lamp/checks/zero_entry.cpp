// One fully enclosed cell. It has a private source but no public entry
// numbering or geometry tables. The survey must still retain its ledger.
#include "bolt/backend/lamp/kept_relation.hpp"
#include <cstdio>
#include <memory>

int main() {
    using namespace bolt;
    UnifiedCell cell;
    const Vec3 x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1};
    auto face = [&](Vec3 o, Vec3 u, Vec3 v, int hand) {
        auto& f = cell.geometry.faces.emplace_back();
        f.origin = o;
        f.eu = u;
        f.ev = v;
        f.hand = hand;
        f.polygon = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    };
    face({}, x, y, -1);
    face(z, x, y, 1);
    face({}, y, z, -1);
    face(x, y, z, 1);
    face({}, z, x, -1);
    face(y, z, x, 1);
    cell.rays.leaving = [](const Unknown&, int, int, Vec2) {
        LeavingDraw draw{};
        draw.origin = {0.5f, 0.5f, 0.5f};
        draw.direction = {1, 0, 0};
        draw.weight = {1, 1, 1};
        return draw;
    };
    cell.rays.answer = [](const Line&, Receiver&) {
        Answer a{};
        a.kind = Answer::Kind::ENDED;
        return a;
    };
    Carrier carrier({&cell});
    AssembledScene scene;
    scene.cell_entries.resize(1);
    scene.numbering.in_global.resize(1);
    scene.numbering.out_global.resize(1);
    scene.numbering.private_first = {{0}};
    scene.numbering.unknown_count = 1;
    Operators ops;
    ops.built.resize(1);
    auto part = std::make_shared<FieldPart>();
    part->sets.push_back({"closed", 1, 1});
    ops.parts.push_back(part);
    KeptCounts counts;
    counts.want_flight = true;
    counts.l_p = counts.l_d = 1;
    counts.max_steps = counts.max_events = 4;
    KeptLedger ledger;
    auto g = exit_relation(carrier, scene, ops, {1}, counts, &ledger, nullptr);
    const bool ok = g.entries == 0 && g.unknowns == 1 && g.row_start == std::vector<int>{0, 0} &&
                    g.col_start == std::vector<int>{0, 0} && g.row_weight.empty() && g.col_weight.empty() &&
                    ledger.absorbed.size() == 1 && ledger.absorbed[0].x == 1 && ledger.absorbed[0].y == 1 &&
                    ledger.absorbed[0].z == 1 && ledger.dropped[0].x == 0 && ledger.kept[0].x == 0;
    std::printf("ZERO_ENTRY %s entries=%d unknowns=%d\n", ok ? "PASS" : "FAIL", g.entries, g.unknowns);
    return ok ? 0 : 1;
}
