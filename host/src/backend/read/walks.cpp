#include "walks.hpp"

#ifdef BOLT_CUDA_READ
#include <chrono>
#include <cstdio>
#include <stdexcept>

#include "src/kept/relation/walk.cuh"
#include "bolt/backend/read/gpu_read.hpp"
#include "bolt/core/numerics.hpp"

namespace bolt {
    namespace {
        // Cell export from lamp/cuda/batch.cpp (56a4619). Only the carrier
        // lists differ between the two uses of the same flat geometry.
        template <typename T> int count(const std::vector<T>& v) {
            if (v.size() > INT32_MAX) {
                throw std::overflow_error("GPU_READ index overflow");
            }
            return static_cast<int>(v.size());
        }

        struct Mesh : TraceReceiver {
            kept_gpu::Storage& s;
            std::vector<std::vector<int>> by_face;
            explicit Mesh(kept_gpu::Storage& storage, int faces) : s(storage), by_face(faces) {}
            void piece(const TracePiece& p) override {
                if (p.face >= 0) {
                    by_face.at(p.face).push_back(count(s.pieces) - s.cells.back().piece);
                }
                s.pieces.push_back(p);
            }
            void node(const TraceNode& n) override { s.nodes.push_back(n); }
            void member(int i) override { s.members.push_back(i); }
        };

    }  // namespace

    struct ReadCarrierView {
        static void pack(const Carrier& carrier, kept_gpu::Storage& s) {
            // One bundle per departing face, then one for a camera in empty space.
            for (const auto& cell : carrier.world_) {
                for (const auto& f : cell.faces) {
                    const int first = count(s.listed);
                    for (const auto& [c, face] : f.across) {
                        s.listed.push_back(s.cells.at(c).face + face);
                    }
                    s.bundles.push_back({-1, first, count(s.listed), carrier.count()});
                }
            }
            s.bundles.push_back({-1, 0, 0, carrier.count()});
        }
    };
}  // namespace bolt

namespace bolt::gpu_read {
    namespace {
        bool same(Vec3 a, Vec3 b) {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        }
        bool same(Vec2 a, Vec2 b) {
            return a.x == b.x && a.y == b.y;
        }

        // Check the CUDA arithmetic separately from the picture's row summation.
        bool same(const kept_gpu::Hit& a, const kept_gpu::Hit& b) {
            const auto& x = a.meeting;
            const auto& y = b.meeting;
            return a.channel == b.channel && a.content == b.content && a.empty == b.empty && a.distance == b.distance &&
                   a.cell == b.cell && a.face == b.face && same(a.st, b.st) && same(a.point, b.point) &&
                   a.mirror == b.mirror && same(a.reflected, b.reflected) && same(a.origin, b.origin) &&
                   x.kind == y.kind && x.piece == y.piece && x.face == y.face && x.back == y.back &&
                   x.distance == y.distance && same(x.point, y.point) && same(x.st, y.st) && x.holes == y.holes &&
                   x.board == y.board;
        }

        bool matches_carrier(const Carrier& carrier, const kept_gpu::Query& q, const kept_gpu::Hit& h) {
            if (q.cell >= 0) {
                const auto a = carrier.across(q.cell, q.face, q.point, q.key);
                if (a.cell >= 0) {
                    return !h.empty && h.cell == a.cell && h.face == a.face && same(h.point, q.point) &&
                           same(h.st, a.st);
                }
            }
            CarrierHit a;
            if (!carrier.first_region(q.point, q.direction, q.cell, q.key, &a)) {
                return h.empty && h.cell < 0;
            }
            return h.empty && h.cell == a.cell && h.face == a.face && same(h.point, a.point) && same(h.st, a.st) &&
                   h.distance == a.distance;
        }

        double percent(long long part, long long total) {
            return total > 0 ? 100.0 * static_cast<double>(part) / static_cast<double>(total) : 0.0;
        }
    }  // namespace

    kept_gpu::Storage walk_geometry(const Carrier& carrier) {
        kept_gpu::Storage s;
        s.channel_pad = numerics().channel_pad;
        for (int i = 0; i < carrier.count(); ++i) {
            const auto& cell = carrier.cell(i);
            const auto& p = cell.placement;
            const auto& faces = cell.geometry.faces;
            const bool lends = cell.rays.trace_geometry && cell.rays.trace_start;
            s.cells.push_back({p.origin, p.axis[0], p.axis[1], p.axis[2], count(s.faces), 0, count(s.pieces),
                               count(s.nodes), count(s.members), lends, false});
            Mesh mesh(s, count(faces));
            if (lends) {
                cell.rays.trace_geometry(mesh);
            }
            if (lends && cell.abilities.has(Ability::FLAT_MIRRORS) && cell.abilities.has(Ability::PASSES_UNCHANGED)) {
                for (int j = 0; j < count(cell.abilities.mirrors); ++j) {
                    const auto key = cell.abilities.mirrors[j].key;
                    if (key < s.pieces.size() - s.cells.back().piece) {
                        s.pieces[s.cells.back().piece + key].mirror = j;
                    }
                }
            }
            for (int j = 0; j < count(faces); ++j) {
                const auto& f = faces[j];
                int polygon = count(s.polygons), first = count(s.in_face);
                s.polygons.insert(s.polygons.end(), f.polygon.begin(), f.polygon.end());
                s.in_face.insert(s.in_face.end(), mesh.by_face[j].begin(), mesh.by_face[j].end());
                s.faces.push_back({p.to_world(f.origin), p.to_world_direction(f.normal()), f.origin, f.normal(), f.eu,
                                   f.ev, i, j, polygon, count(s.polygons), first, count(s.in_face)});
            }
            s.cells.back().end = count(s.faces);
            s.cells.back().tree = s.cells.back().node != count(s.nodes);
        }
        ReadCarrierView::pack(carrier, s);
        return s;
    }

    Walks::Walks(const Carrier& carrier)
        : carrier_(carrier), storage_(walk_geometry(carrier)), check_(check_against_cpu()) {
        try {
            device_.reset(kept_gpu::upload(storage_));
        } catch (const std::runtime_error& e) {
            std::fprintf(stderr, "gpu read: walk upload failed (%s), using host geometry\n", e.what());
        }
    }

    void Walks::trace(const kept_gpu::Query* queries, kept_gpu::Hit* hits, int n) {
        const auto start = std::chrono::steady_clock::now();
        ++batches_;
        queries_ += n;
        if (device_) {
            try {
                kept_gpu::trace(device_.get(), queries, hits, n);
                device_queries_ += n;
            } catch (const std::runtime_error& e) {
                std::fprintf(stderr, "gpu read: walk failed (%s), using host geometry\n", e.what());
                device_.reset();
            }
        }
        const auto g = storage_.view();
        if (!device_) {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i) {
                hits[i] = kept_gpu::walk(g, queries[i]);
            }
        }
        seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (check_) {
            long long errors = 0, crossings = 0;
#pragma omp parallel for schedule(static) reduction(+ : errors, crossings)
            for (int i = 0; i < n; ++i) {
                const auto& q = queries[i];
                if (device_ && !same(hits[i], kept_gpu::walk(g, q))) {
                    ++errors;
                }
                if (q.bundle >= 0 && !matches_carrier(carrier_, q, hits[i])) {
                    ++crossings;
                }
            }
            geometry_errors_ += errors;
            crossing_errors_ += crossings;
        }
    }

    void WalkSample::append_rows(RowLedger& ledger) const {
        ledger.overflow += rows.overflow;
        // A resumed sample can change host threads. Append its rows only once,
        // in the original order, to the ledger of the pixel that consumes it.
        const auto base = ledger.items();
        for (std::size_t i = 1; i < rows.event_first.size(); ++i) {
            ledger.event_first.push_back(base + rows.event_first[i]);
        }
        ledger.event_scale.insert(ledger.event_scale.end(), rows.event_scale.begin(), rows.event_scale.end());
        ledger.item_index.insert(ledger.item_index.end(), rows.item_index.begin(), rows.item_index.end());
        ledger.item_weight.insert(ledger.item_weight.end(), rows.item_weight.begin(), rows.item_weight.end());
    }

    void Walks::report(const ReadStats& total) const {
        const auto& w = counts_;
        std::printf("GPU_READ walks: on %s samples %lld/%lld (%.3f%%) content %lld/%ld (%.3f%%) "
                    "outgoing %lld/%lld (%.3f%%) passes %lld empty %lld/%ld (%.3f%%) mirrors %lld "
                    "batches %lld queries %lld device_queries %lld device_content %lld/%ld (%.3f%%) "
                    "trace %.3f s transfer %.3f GB\n",
                    device_ ? "GPU" : "host", covered_, samples_, percent(covered_, samples_), w.content, total.steps,
                    percent(w.content, total.steps), w.outgoing, total.outgoing_walks,
                    percent(w.outgoing, total.outgoing_walks), w.passes, w.empty, total.empty_stretches,
                    percent(w.empty, total.empty_stretches), w.mirrors, batches_, queries_, device_queries_,
                    w.device_content, total.steps, percent(w.device_content, total.steps), seconds_,
                    device_queries_ * (sizeof(kept_gpu::Query) + sizeof(kept_gpu::Hit)) * 1e-9);
        if (check_) {
            std::printf("GPU_READ_CHECK walks: device_compared %lld geometry_errors %lld carrier_errors %lld\n",
                        device_queries_, geometry_errors_, crossing_errors_);
        }
    }
}  // namespace bolt::gpu_read
#endif
