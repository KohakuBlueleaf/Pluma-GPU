// One-thread replay of the kept walk's actual floor events. The timer excludes the scene,
// frame, recording and hashes. Replay the same arrivals as radiance to exercise the read rows.
#include <omp.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "../../common/entry.hpp"
#include "../../common/read_keys.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    struct Digest {
        std::uint64_t value = 1469598103934665603ULL;

        void bytes(const void* data, std::size_t size) {
            const auto* p = static_cast<const unsigned char*>(data);
            for (std::size_t i = 0; i < size; ++i) {
                value = (value ^ p[i]) * 1099511628211ULL;
            }
        }
        template <typename... T> void add(const T&... fields) { (bytes(&fields, sizeof(fields)), ...); }
        void kernel(const KernelValue& k) {
            const auto& l = k.leaving;
            add(k.value, k.density, l.origin, l.direction, l.length, l.face, l.st);
        }
        template <typename T> void sequence(const std::vector<T>& v) {
            bytes(v.data(), sizeof(T) * v.size());
            value = (value ^ v.size()) * 1099511628211ULL;
        }
    };

    // Same order and length markers as BOLT_KEPT_HASH.
    std::uint64_t relation_hash(const EntryRelation& g) {
        Digest hash;
        hash.sequence(g.row_start);
        hash.sequence(g.row_out);
        hash.sequence(g.row_weight);
        hash.sequence(g.col_start);
        hash.sequence(g.col_in);
        hash.sequence(g.col_weight);
        hash.sequence(g.kept);
        hash.sequence(g.lost);
        hash.sequence(g.exit_scale);
        hash.sequence(g.cross_start);
        hash.sequence(g.cross_entry);
        hash.sequence(g.cross_weight);
        hash.sequence(g.inc_start);
        hash.sequence(g.inc_in);
        hash.sequence(g.inc_weight);
        return hash.value;
    }

    struct HashRow final : Receiver {
        Digest hash;
        long calls = 0;
        void add(const Unknown& u, Colour c) override {
            hash.add(false, u.set.kind, u.set.index, u.index, c);
            ++calls;
        }
        void add_incident(const Unknown& u, Colour c) override {
            hash.add(true, u.set.kind, u.set.index, u.index, c);
            ++calls;
        }
        void finish(const Answer& a) {
            const Handle& h = a.handle;
            const Visibility& v = a.visibility;
            hash.add(calls, a.kind, a.distance, a.face, a.st, a.point, a.direction, a.weight, h.word, h.lines,
                     h.collision, h.carried, h.narrow, h.shift, h.lattice, a.lines, a.value.has_value());
            if (a.value) {
                hash.add(*a.value);
            }
            hash.add(v.point, v.geometric_normal, v.shading_normal, v.side, v.key, a.segment_row_items, a.radiance,
                     a.cosine, a.density, a.unresolved, a.fine.passes, a.fine.blocked);
        }
    };

    struct NullRow final : Receiver {
        void add(const Unknown&, Colour) override {}
    };

    Scene rough_floor(bool metal) {
        Scene scene = scene_three_rooms(32, 18);
        Material& floor = scene.materials.front();
        floor.gltf = true;
        floor.metallic = metal ? 1 : 0;
        floor.roughness = metal ? 0.25 : 0.5;
        floor.rho = metal ? Colour{0.95, 0.64, 0.54} : Colour{0.9, 0.9, 0.9};
        floor.base_texture = 0;
        scene.textures.push_back({{2, 2, 3, {224, 186, 135, 170, 131, 101, 188, 144, 102, 216, 180, 132}}});
        for (Triangle& t : scene.triangles) {
            if (t.material == 0) {
                for (int i = 0; i < 3; ++i) {
                    t.uv[i] = {t.p[i].x, t.p[i].z};
                    if (metal) {
                        t.normal[i] = normalize(Vec3{Real(0.15) * t.p[i].x, 1, Real(0.08) * t.p[i].z});
                    }
                }
            }
        }
        return scene;
    }

    struct Event {
        Handle handle;
        int lines;
        std::uint64_t key;
    };

    template <typename F> double time_us(int repeats, F run) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) {
            run();
        }
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / repeats;
    }

    void replay(const RayPart& rays, const std::vector<Line>& lines, int repeats, const char* mode) {
        HashRow row;
        Digest draws, connections;
        std::vector<Event> events;
        long count = 0, narrow = 0;
        const auto draw = [&](const Event& e, int i) {
            return rays.line(
                e.handle, i,
                {keyed_uniform(e.key, i, 0, PURPOSE_DIRECTION_U), keyed_uniform(e.key, i, 0, PURPOSE_DIRECTION_V)});
        };
        for (const Line& line : lines) {
            const Answer a = rays.answer(line, row);
            row.finish(a);
            events.push_back({a.handle, a.lines, line.key});
            narrow += a.handle.lattice != 0;
            const Toward to{false, -line.direction};
            connections.kernel(rays.kernel(a.handle, to));
            const LawDensity density = rays.density(a.handle, to.where);
            connections.add(density.known, density.value);
            for (int i = 0; i <= a.lines; ++i) {
                const LineDraw d = draw(events.back(), i);
                draws.add(d.origin, d.direction, d.weight, d.density);
                const auto k = rays.line_kernel(a.handle, i, to);
                connections.add(k.has_value());
                if (k) {
                    connections.kernel(*k);
                }
                ++count;
            }
        }
        NullRow sink;
        const double answers_us = time_us(repeats, [&] {
            for (const Line& line : lines) {
                rays.answer(line, sink);
            }
        });
        const double draws_us = time_us(repeats, [&] {
            for (const Event& e : events) {
                for (int i = 0; i <= e.lines; ++i) {
                    draw(e, i);
                }
            }
        });
        std::printf("LAW_HASH %s answers=%016llx draws=%016llx events=%zu narrow=%ld rows=%ld draw_count=%ld\n", mode,
                    static_cast<unsigned long long>(row.hash.value), static_cast<unsigned long long>(draws.value),
                    events.size(), narrow, row.calls, count);
        std::printf("LAW_HASH %s connections=%016llx\n", mode, static_cast<unsigned long long>(connections.value));
        std::printf("LAW_TIME %s repeats=%d us_per_answer=%.4f us_per_draw=%.4f\n", mode, repeats,
                    answers_us / events.size(), draws_us / count);
    }

    int program_main(int argc, char** argv) {
        numerics_from_args(argc, argv);
        long repeats = 10;
        if (argc > 3 || (argc >= 2 && (!setup::parse_integer(argv[1], &repeats) || repeats < 1 || repeats > 10000)) ||
            (argc == 3 && std::string(argv[2]) != "metal")) {
            std::fprintf(stderr, "usage: law_bench [replays [metal]]\n");
            return 2;
        }
        omp_set_num_threads(1);
        auto scene = std::make_shared<const Scene>(rough_floor(argc == 3));
        UnifiedScene u = unified_scene(scene, 2, 4);
        if (u.kinds.front() != "formula") {
            throw std::runtime_error("expected a formula floor");
        }
        std::vector<Line> lines;
        bool record = false;
        const auto answer = u.cells.front().rays.answer;
        u.cells.front().rays.answer = [&](const Line& line, Receiver& row) {
            Answer a = answer(line, row);
            if (record && a.kind == Answer::Kind::EVENT && a.handle.lines >= 0) {
                lines.push_back(line);
            }
            return a;
        };
        LampCounts lamp;
        lamp.lines = 256;
        lamp.direction_side = 4;
        lamp.max_events = 32;
        lamp.max_steps = 128;
        FrameCounts fc;
        fc.handover_m = fc.table_s = 4;
        fc.builder.max_events = lamp.max_events;
        fc.solve.max_rounds = 256;
        fc.on_begin = [&](const std::string& stage) { record = stage == "kept relation"; };
        FrameResult frame = run_frame(std::move(u.cells), fc, standard_stages(lamp));
        const auto& g = frame.products.get<EntryRelation>(product::KEPT_RELATION);
        if (lines.empty() || g.row_out.empty()) {
            throw std::runtime_error("expected kept floor events and a nonempty G");
        }
        std::printf("LAW_HASH G=%016llx values=%zu\n", static_cast<unsigned long long>(relation_hash(g)),
                    g.row_out.size());
        RayPart& rays = frame.cells().front().rays;
        rays.answer = answer;
        replay(rays, lines, repeats, "light");
        for (Line& line : lines) {
            line.carries = Line::Carries::RADIANCE;
        }
        replay(rays, lines, repeats, "radiance");
        return 0;
    }

}  // namespace

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
