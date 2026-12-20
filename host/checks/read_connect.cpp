// Exercise the Reader call sites without building a frame. The shared
// face leads to an alpha triangle, then a gap, then an opaque blocker.
#include <cstdio>
#include <stdexcept>

#include "backend/read/connect_batch.hpp"
#include "bolt/backend/read/camera_read.hpp"
#include "bolt/frontend/triangles/primitive.hpp"
#include "frontend/triangles/region_content.hpp"

using namespace bolt;

namespace {
    constexpr Vec3 up{0, 0, 1};
    constexpr Vec3 one{1, 1, 1};

    UnifiedCell box(Real z, Real left, bool partial) {
        UnifiedCell c;
        c.placement.origin = {0, 0, z};
        auto face = [&](Vec3 o, Vec3 u, Vec3 v, int hand) {
            FaceGeometry f;
            f.origin = o;
            f.eu = u;
            f.ev = v;
            f.hand = hand;
            f.polygon = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
            c.geometry.faces.push_back(f);
        };
        const Vec3 x{1, 0, 0}, y{0, 1, 0};
        face({}, x, y, -1);
        face(up, x, y, 1);
        face({}, y, up, -1);
        face(x, y, up, 1);
        face({}, up, x, -1);
        face(y, up, x, 1);

        Piece p;
        p.p = {Vec3{left, 0, .5}, Vec3{left + .5f, 0, .5}, Vec3{left, .5, .5}};
        p.plane = 0;
        p.frame = triangle_frame(p.p);
        auto content = std::make_shared<detail::RegionContent>(std::vector<Piece>{p}, Vec3{}, c.geometry, 0,
                                                               std::vector<char>{static_cast<char>(partial)},
                                                               [](const Piece&, Vec3) { return Real(.5); });
        c.abilities.set(Ability::PASSES_UNCHANGED);
        c.rays.answer = [](const Line&, Receiver&) { return Answer{}; };
        c.rays.transmit = [content](const LineSegment& l) { return content->passes(l) * one; };
        c.rays.trace_geometry = [content](TraceReceiver& r) { content->export_geometry(r); };
        c.rays.trace_start = [](const Handle&) { return -1; };
        return c;
    }

    KernelValue kernel(const Handle& h, const Toward& to) {
        KernelValue k;
        k.value = {0.25, 0.5, 0.125};
        k.density = 1;
        const bool far = to.is_point && to.where.z > 1;
        k.leaving = {{h.shift.x, .125, .75}, far ? up : -up, far ? 4.25f : .25f, far ? 1 : -1, h.shift};
        return k;
    }

    void check(bool ok, const char* message) {
        if (!ok)
            throw std::runtime_error(message);
    }
}  // namespace

int main() {
    auto event = box(0, 0, false), alpha = box(1, 0, true), blocker = box(3, .375f, false);
    event.rays.answer = [](const Line& l, Receiver&) {
        Answer a;
        a.kind = Answer::Kind::EVENT;
        a.point = l.origin;
        a.lines = a.handle.lattice = 3;
        a.handle.shift = {l.origin.x, l.origin.y};
        return a;
    };
    event.rays.kernel = kernel;
    event.rays.line_kernel = [](const Handle& h, int, const Toward& to) { return kernel(h, to); };
    event.rays.line = [](const Handle&, int, Vec2) { return LineDraw{{}, up, {}, 1}; };
    // A reachable emitter on the endpoint plane and a delta beyond both boxes.
    event.abilities.set(Ability::ANALYTIC_SOURCE);
    event.source.toward_complete = true;
    event.source.toward_density_lower = [](Vec3) { return Real(1); };
    event.source.toward = [](Vec3 x, Vec2) {
        return SourceToward{true, {x.x, x.y, .5}, {}, one, 1, DensityMeasure::SOLID_ANGLE};
    };
    SourcePencil p;
    p.shape = SourcePencil::Shape::HEMISPHERE;
    p.spacing = .25;
    event.source.pencils.push_back(p);
    UnifiedCell delta;
    delta.abilities.set(Ability::EMPTY);
    delta.rays.answer = blocker.rays.answer;
    delta.rays.transmit = [](const LineSegment&) { return one; };
    delta.source.toward = [](Vec3 x, Vec2) {
        return SourceToward{false, {x.x, x.y, 5}, {}, one, 1, DensityMeasure::AREA};
    };

    Carrier carrier({&event, &alpha, &blocker, &delta});
    AssembledScene scene;
    scene.cell_entries.resize(carrier.count());
    FieldSolution field;
    ReadInputs inputs;
    inputs.scene = &scene;
    inputs.solution = &field;
    ReadOptions options;
    options.g = options.g_direct = 1;
    options.gather = GatherMode::RANK;
    options.max_events = options.max_steps = 8;
    Reader reader(carrier, inputs, options);
    RowValues values = reader.row_values();
    read_connect::Batch batch(carrier, 1, true);
    RowLedger ledger;
    auto* worker = batch.ledger(0);
    constexpr int count = 4097;
    LookupPicture picture;
    picture.mean.resize(3 * count);
    picture.carried.resize(3 * count);
    ReadStats ref;
    std::vector<Colour> expected;
    for (int i = 0; i < count; ++i) {
        const Real x = i % 3 == 0 ? .125f : (i % 3 == 1 ? .5f : .875f);
        FirstMeeting m;
        m.origin = {x, .125, .75};
        m.direction = up;
        m.cell = m.inside = 0;
        LookupTally tally;
        expected.push_back(reader.sample_meeting(m, i, 0, &ref, &tally));
        auto sample = worker->sample(i);
        ledger.connections = &sample;
        tally = {};
        const auto now = reader.sample_meeting(m, i, 0, &picture.stats, &tally, &values, &ledger);
        check(now.x == 0 && tally.carried.x == 0, "a deferred term was counted twice");
        worker->append(sample);
        if (i == count - 2 || i == count - 1) {
            check(worker->jobs.size() == (i == count - 2 ? 4096u : 1u) * 5, "missing group");
            batch.apply(picture, 1);
        }
    }
    batch.report(picture);
    check(ref.connections == 6 * count && ref.blocked == 2 * ((count + 1) / 3), "unexpected reference");
    check(picture.stats.connections == ref.connections && picture.stats.blocked == ref.blocked, "counts");
    for (int i = 0; i < count; ++i) {
        for (int ch = 0; ch < 3; ++ch) {
            const auto k = 3 * i + ch;
            check(picture.mean[k] == expected[i][ch] && picture.carried[k] == expected[i][ch], "pixel");
        }
    }
    std::printf("check_read_connect pixels=%d made=%ld blocked=%ld errors=0\n", count, ref.connections, ref.blocked);
}
