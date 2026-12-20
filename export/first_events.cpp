#include "first_events.hpp"

#include <cstdio>
#include <stdexcept>

#include "bolt/core/keyed.hpp"
#include "bolt/unified/ray_part.hpp"

namespace exporter {

    namespace {

        constexpr std::uint64_t KEY_STEP = 0x51ed2701f3a5c2b7ULL;

        class Discard : public bolt::Receiver {
          public:
            void add(const bolt::Unknown&, bolt::Colour) override {}
        };

    }  // namespace

    std::vector<FirstEvent> first_events(const bolt::Carrier& carrier, const bolt::CarryCamera& camera, int empty_cell,
                                         std::uint64_t stream) {
        using namespace bolt;
        std::vector<FirstEvent> out(static_cast<std::size_t>(camera.width) * camera.height);
        const int inside = carrier.inside(camera.position);
#pragma omp parallel for schedule(dynamic, 256)
        for (int q = 0; q < camera.width * camera.height; ++q) {
            FirstEvent& result = out[static_cast<std::size_t>(q)];
            result = {};
            result.cell = -1;
            result.piece = -1;
            result.face = -1;
            const std::uint64_t line = mix64(static_cast<std::uint64_t>(q) ^ mix64(stream));
            std::uint64_t key = mix64(line ^ mix64(1));
            Vec3 point = camera.position, direction = camera.direction(q % camera.width, q / camera.width);
            enum class At { EMPTY, ENTER, INSIDE } at = inside >= 0 ? At::INSIDE : At::EMPTY;
            int cell = inside, face = -1;
            Vec2 st;
            Real since = 0;
            for (int steps = 0; steps < 100000; ++steps) {
                if (at == At::EMPTY) {
                    CarrierHit h;
                    if (!carrier.first_region(point, direction, cell, key, &h)) {
                        result.kind = 5;
                        result.cell = empty_cell;
                        result.distance = since;
                        break;
                    }
                    since += h.distance;
                    at = At::ENTER;
                    cell = h.cell;
                    face = h.face;
                    st = h.st;
                    point = h.point;
                }
                key = mix64(key ^ KEY_STEP);
                const UnifiedCell& c = carrier.cell(cell);
                if (!c.rays.present()) {
                    result.kind = 4;
                    result.cell = cell;
                    result.face = face;
                    result.distance = since;
                    result.point[0] = point.x, result.point[1] = point.y, result.point[2] = point.z;
                    break;
                }
                Line l;
                l.carries = Line::Carries::RADIANCE;
                l.weight = {1, 1, 1};
                l.key = key;
                l.direction = c.placement.to_local_direction(direction);
                if (at == At::ENTER) {
                    l.start = Line::Start::ENTER;
                    l.face = face;
                    l.st = st;
                } else {
                    l.start = Line::Start::INSIDE;
                    l.origin = c.placement.to_local(point);
                }
                Discard discard;
                const Answer a = c.rays.answer(l, discard);
                if (a.kind == Answer::Kind::PASS) {
                    const Vec3 pw = c.placement.to_world(a.point);
                    since += length(pw - point);
                    point = pw;
                    ++result.passes;
                    const Across x = carrier.across(cell, a.face, point, key);
                    if (x.cell >= 0) {
                        at = At::ENTER;
                        cell = x.cell;
                        face = x.face;
                        st = x.st;
                    } else {
                        at = At::EMPTY;
                    }
                    continue;
                }
                result.kind = a.kind == Answer::Kind::EVENT ? 1 : a.kind == Answer::Kind::EMIT ? 2 : 3;
                result.cell = cell;
                result.piece = a.kind == Answer::Kind::EVENT || a.kind == Answer::Kind::EMIT ? static_cast<int>(a.visibility.key) : -1;
                result.side = a.visibility.side;
                result.distance = since + a.distance;
                const Vec3 pw = c.placement.to_world(a.point);
                result.point[0] = pw.x, result.point[1] = pw.y, result.point[2] = pw.z;
                break;
            }
        }
        return out;
    }

    void write_first_events(const std::string& path, const std::vector<FirstEvent>& events, int width, int height) {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) {
            throw std::runtime_error("cannot write " + path);
        }
        const std::int32_t head[2] = {width, height};
        std::fwrite(head, sizeof head, 1, f);
        std::fwrite(events.data(), sizeof(FirstEvent), events.size(), f);
        std::fclose(f);
    }

}  // namespace exporter
