#pragma once
#include "light_wave.hpp"
#include "backend/lamp/follow.hpp"
#include "backend/read/read2.hpp"
#include "bolt/unified/answer_tap.hpp"

namespace bolt::read2 {
    struct LightInputs {
        std::vector<LightInput> input;
        AnswerBatchOut output;
        bool collecting = false;

        void enter(long index, const Carrier& carrier, int hit, Vec3 o, Vec3 d, Colour w, std::uint64_t key,
                   const lamp_detail::Follower::Entry& entry) {
            if (hit < 0 || entry.face < 0 || entry.hint)
                return;
            const auto& c = carrier.cell(hit);
            if (!c.rays.tables || c.declaration.gives == Gives::FIELD_ONLY)
                return;
            const auto& face = c.geometry.faces[entry.face];
            const Vec2 st = face.coords(c.placement.to_local(o + entry.t * d));
            input[index] = {
                hit, entry.face, st, c.placement.to_local_direction(d), w, lamp_detail::Follower::step_key(key, hit)};
        }

        void run(const Carrier& carrier, LightTables& tables) {
            Timer timer;
            double setup = 0, batch = 0;
            collecting = false;
            tables.resize(carrier.count());
            std::vector<char> active(carrier.count());
            for (const auto& q : input)
                if (q.cell >= 0 && !tables[q.cell])
                    active[q.cell] = true;
            std::vector<std::shared_ptr<const AnswerTables>> host(carrier.count());
            std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic, 1)
            for (int c = 0; c < carrier.count(); ++c) {
                if (!active[c])
                    continue;
                try {
                    host[c] = carrier.cell(c).rays.tables();
                } catch (...) {
#pragma omp critical(read2_light_export)
                    if (!failure)
                        failure = std::current_exception();
                }
            }
            if (failure)
                std::rethrow_exception(failure);
            for (int c = 0; c < carrier.count(); ++c) {
                if (!host[c] || !host[c]->covered)
                    continue;
                std::string error;
                tables[c] = answer_tables_upload(*host[c], &error);
                if (!tables[c])
                    throw std::runtime_error("READ2 lamp upload: " + error);
            }
            timer.lap(setup);
            light_wave(tables, input, output);
            timer.lap(batch);
            int done = 0, beam = 0;
            for (int i = 0; i < output.n; ++i) {
                done += !output.status[i];
                beam += output.status[i] && output.kind[i] == int(AnswerHost::BEAM);
            }
            std::printf("READ2_LIGHT n=%d rows=%d footprint=%d fallback=%d setup_ms=%.3f wave_ms=%.3f\n", output.n,
                        done, beam, output.n - done - beam, setup, batch);
        }

        // A beam refusal also certifies a uniform patch. Its unweighted
        // centre probe lands immediately, while the real line needs the
        // callback's full footprint and neighbour albedos.
        bool terminal(long i, lamp_detail::Follower& follower, bool probe) const {
            if (!output.n || (output.status[i] && output.kind[i] != int(AnswerHost::BEAM)))
                return false;
            if (probe)
                follower.count_centre_probe();
            if (!output.status[i]) {
                follower.prepared = &output;
                follower.prepared_index = int(i);
                follower.prepared_key = input[i].key;
                follower.prepared_cell = input[i].cell;
            }
            return true;
        }
    };
}  // namespace bolt::read2
