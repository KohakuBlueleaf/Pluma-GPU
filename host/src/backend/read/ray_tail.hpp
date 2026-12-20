#pragma once
#include "src/kept/field_read/ray_tail.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/unified/answer_tap.hpp"
#include "read2.hpp"
#include "piece_class.hpp"
#include <exception>
#include <future>
#include "src/kept/field_read/read2_buffer.cuh"
#ifdef _OPENMP
#include <omp.h>
#endif

namespace bolt::read2 {
    template <class Products> std::vector<TailCell> export_radiance(const Carrier& carrier, const Products& products) {
        Timer watch;
        double prepare = 0;
        // Export RADIANCE tables independently. A LIGHT-only table can omit
        // emission, and even a shared immutable mesh cannot certify that omission.
        std::vector<TailCell> tables(carrier.count());
        std::vector<std::shared_ptr<const AnswerTables>> host(carrier.count());
        std::vector<std::shared_ptr<const AnswerTables>> connected(carrier.count());
        const bool emitters = flag("BOLT_READ2_EMITTER");
        std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic, 1)
        for (int c = 0; c < carrier.count(); ++c) {
            const auto& cell = carrier.cell(c);
            if (!cell.rays.tables || cell.declaration.gives == Gives::FIELD_ONLY)
                continue;
            try {
                host[c] = cell.rays.tables();
                if (host[c] && host[c]->covered && (flag("BOLT_READ2_DETAIL") || (emitters && cell.source.toward)))
                    connected[c] = classify_pieces(cell, *host[c], tables[c]);
            } catch (...) {
#pragma omp critical(read2_tail_error)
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
            tables[c].answer = answer_tables_upload(*host[c], &error);
            if (!tables[c].answer)
                throw std::runtime_error("READ2 tail upload: " + error);
            if (emitters && connected[c]) {
                tables[c].connected_answer = answer_tables_upload(*connected[c], &error);
                if (!tables[c].connected_answer)
                    throw std::runtime_error("READ2 emitter upload: " + error);
            }
            tables[c].products = products[c];
        }
        watch.lap(prepare);
        std::printf("READ2_TABLES prepare_ms=%.3f\n", prepare);
        return tables;
    }

    // The immutable RADIANCE export does not depend on the camera hits.
    // One background thread owns its CUDA context and joins before dispatch.
    template <class Products> auto stage_radiance(const Carrier& carrier, const Products& products) {
        int device;
        check(cudaGetDevice(&device));
        return std::async(std::launch::async, [device, &carrier, &products] {
#ifdef _OPENMP
            omp_set_num_threads(1);
#endif
            check(cudaSetDevice(device));
            return export_radiance(carrier, products);
        });
    }

    inline std::vector<TailResult> dispatch_tails(const std::vector<TailCell>& tables, kept_gpu::Geometry scene,
                                                  const std::vector<Tail>& queries) {
        if (queries.empty())
            return {};
        Timer watch;
        double device = 0;
        std::vector<TailResult> result(queries.size());
        ray_tails(scene, tables, queries.data(), int(queries.size()), result.data());
        watch.lap(device);
        int count[TailResult::Limit + 1]{}, steps = 0, observed = 0, rows = 0, finished = 0;
        for (size_t i = 0; i < result.size(); ++i) {
            const auto& r = result[i];
            if (queries[i].read_row) {
                ++rows;
                finished += r.status == TailResult::Done;
            }
            ++count[r.status];
            if (r.status == TailResult::Done) {
                steps += r.steps;
                observed += r.items != 0;
            }
        }
        if (flag("BOLT_READ2_ROWS"))
            std::printf("READ2_ROWS n=%d done=%d\n", rows, finished);
        std::printf("READ2_TAIL n=%zu done=%d steps=%d observed=%d skipped=%d cell=%d piece=%d law=%d branch=%d "
                    "escape=%d product=%d limit=%d device_ms=%.3f\n",
                    result.size(), count[0], steps, observed, count[1], count[2], count[3], count[4], count[5],
                    count[6], count[7], count[8], device);
        return result;
    }
}  // namespace bolt::read2
