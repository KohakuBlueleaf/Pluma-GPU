#include "bolt/backend/solve/differences.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "bolt/backend/solve/relation.hpp"
#include "bolt/backend/solve/transport.hpp"
#include "bolt/core/numerics.hpp"
#ifdef BOLT_CUDA_SOLVE
#include "src/solve/post/hand_post.hpp"
#endif

namespace bolt {

    namespace {

        Colour absolute(Colour c) {
            return {std::fabs(c.x), std::fabs(c.y), std::fabs(c.z)};
        }

        Colour larger(Colour a, Colour b) {
            return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
        }

        Colour quotient(Colour c, Real m) {
            return {c.x / m, c.y / m, c.z / m};
        }

        void put(Colour& c, int channel, Real v) {
            (channel == 0 ? c.x : channel == 1 ? c.y : c.z) = v;
        }

    }  // namespace

    void make_differences(const AssembledScene& scene, const Operators& ops, FieldSolution& f, DifferenceReport* report,
                          const EntryRelation* relation) {
        [[maybe_unused]] const auto t_begin = std::chrono::steady_clock::now();
        const EntryNumbering& num = scene.numbering;
        const std::size_t nE = static_cast<std::size_t>(num.entry_count);
        if (f.u.size() < nE || f.xu.size() < nE || f.in_field.size() < nE ||
            ops.parts.size() != scene.cell_entries.size()) {
            throw std::invalid_argument("make_differences: the solution is not a solution");
        }
        DifferenceReport local;
        DifferenceReport& rep = report ? *report : local;
        rep = DifferenceReport{};
        f.d_pos.assign(nE, Colour{});
        f.d_dir.assign(nE, Colour{});
        // The mean radiance of an out-entry (by a division, as the rest light's); an entry of no
        // measure holds no light and has radiance 0 (every division below is by a measure > 0).
        std::vector<Colour> radiance(nE);
#pragma omp parallel for schedule(static) if (nE > 100000)
        for (long ee = 0; ee < static_cast<long>(nE); ++ee) {
            const std::size_t e = static_cast<std::size_t>(ee);
            if (scene.faces.entry_side(static_cast<int>(e)) == SIDE_OUT) {
                const Real m = scene.measure(static_cast<int>(e));
                if (m > 0.0) {
                    radiance[e] = quotient(f.u[e], m);
                }
            }
        }
        // D_pos of the out-entries.
        // (the cells write only their own out-entries: in parallel)
        long first_differences = 0;
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : first_differences) if (nE > 100000)
        for (long cc = 0; cc < static_cast<long>(scene.cell_entries.size()); ++cc) {
            const std::size_t c = static_cast<std::size_t>(cc);
            const CellEntries& e = scene.cell_entries[c];
            const int K2 = e.pieces.empty() ? 0 : e.out_group[0].count;
            for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                const EntryPiece& pe = e.pieces[p];
                for (const EntryNeighbour& nb : e.neighbours[p]) {
                    const EntryPiece& pn = e.pieces[static_cast<std::size_t>(nb.piece)];
                    // A direction square is numbered in its own face's frame: square k of a piece
                    // of another face is not the same direction as square k of e's, so the squares
                    // are compared within one face only (an edge between two faces is not compared).
                    // Two pieces in one grid cell are not an edge of the light either.
                    if (pn.face != pe.face || (pn.iu == pe.iu && pn.iv == pe.iv)) {
                        continue;
                    }
                    first_differences += K2;
                    for (int k = 0; k < K2; ++k) {
                        const std::size_t ge = static_cast<std::size_t>(
                            num.out_global[c][static_cast<std::size_t>(e.out_group[p].first + k)]);
                        const std::size_t gn = static_cast<std::size_t>(num.out_global[c][static_cast<std::size_t>(
                            e.out_group[static_cast<std::size_t>(nb.piece)].first + k)]);
                        f.d_pos[ge] = larger(f.d_pos[ge], absolute(radiance[gn] - radiance[ge]));
                    }
                }
            }
        }
        rep.first_differences += first_differences;
        // D_dir of the out-entries: the lights of the KEPT columns and the rest (the cells write only their own
        // out-entries: in parallel, the counts and the largest excess reduced).
        std::vector<Colour> kept_share(nE), kept_square(nE), kept_flux(nE), kept_dir(nE);
        long unreadable = 0, kept_values = 0, overfilled = 0, beyond_noise = 0;
        Real worst_overfill = rep.worst_overfill;
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : unreadable, kept_values, overfilled, beyond_noise) \
    reduction(max : worst_overfill) if (nE > 100000)
        for (long cc = 0; cc < static_cast<long>(ops.parts.size()); ++cc) {
            const std::size_t c = static_cast<std::size_t>(cc);
            if (!ops.parts[c]) {
                continue;
            }
            const std::vector<int>& in_global = num.in_global[c];
            const std::vector<int>& out_global = num.out_global[c];
            const bool replaced = relation && relation->chosen(c);
            bool kept_apply = false;
            for (const Block& blk : ops.parts[c]->blocks) {
                if (replaced || blk.arrival != Arrival::KEPT || blk.from.kind != SetKind::IN ||
                    blk.to.kind != SetKind::OUT) {
                    continue;
                }
                if (blk.format() == BlockFormat::APPLY) {
                    kept_apply = true;
                }
            }
            if (kept_apply) {
                const std::vector<Colour>* given = nullptr;
                if (f.products.size() > c) {
                    const auto it = f.products[c].find(DIFFERENCES_PRODUCT);
                    if (it != f.products[c].end() && it->second.size() == out_global.size()) {
                        given = &it->second;
                    }
                }
                const bool has = given != nullptr;
                for (std::size_t o = 0; o < out_global.size(); ++o) {
                    const std::size_t g = static_cast<std::size_t>(out_global[o]);
                    f.d_dir[g] = has ? (*given)[o] : radiance[g];
                }
                unreadable += has ? 0 : static_cast<long>(out_global.size());
                continue;
            }
            for (const Block& blk : ops.parts[c]->blocks) {
                if (replaced || blk.arrival != Arrival::KEPT || blk.from.kind != SetKind::IN ||
                    blk.to.kind != SetKind::OUT) {
                    continue;
                }
                const SparseBlock s = triplets_of(blk);
                kept_values += static_cast<long>(s.vals.size());
                for (std::size_t k = 0; k < s.vals.size(); ++k) {
                    const std::size_t j = static_cast<std::size_t>(s.cols[k]);
                    const std::size_t gj = static_cast<std::size_t>(in_global[j]);
                    const std::size_t ge = static_cast<std::size_t>(out_global[static_cast<std::size_t>(s.rows[k])]);
                    const Real mj = scene.measure(static_cast<int>(gj));
                    if (!(mj > 0.0)) {
                        continue;  // a column of no measure sends no light
                    }
                    const Colour L = quotient(f.in_field[gj], mj);
                    for (int ch = 0; ch < 3; ++ch) {
                        const Real sigma = s.vals[k][ch] * mj;
                        put(kept_share[ge], ch, kept_share[ge][ch] + sigma);
                        put(kept_square[ge], ch, kept_square[ge][ch] + sigma * sigma);
                        put(kept_flux[ge], ch, kept_flux[ge][ch] + s.vals[k][ch] * f.in_field[gj][ch]);
                        put(kept_dir[ge], ch, kept_dir[ge][ch] + sigma * std::fabs(L[ch] - radiance[ge][ch]));
                    }
                }
            }
            for (const int g : out_global) {
                const std::size_t e = static_cast<std::size_t>(g);
                const Real m = scene.measure(g);
                if (!(m > 0.0)) {
                    continue;  // no measure, no light, no difference
                }
                Colour d{};
                bool over = false, beyond = false;
                for (int ch = 0; ch < 3; ++ch) {
                    const Real excess = kept_share[e][ch] - m;
                    over = over || excess > numerics().kept_overfill * m;
                    beyond = beyond || excess > OVERFILL_STANDARD_ERRORS * std::sqrt(kept_square[e][ch]);
                    worst_overfill = std::max(worst_overfill, excess / m);
                    const Real rest = std::max(Real(0), m - kept_share[e][ch]);
                    const Real flux = f.u[e][ch] - kept_flux[e][ch];
                    const Real light = rest > 0.0 ? flux / rest : Real(0);
                    put(d, ch, (kept_dir[e][ch] + rest * std::fabs(light - radiance[e][ch])) / m);
                }
                overfilled += over ? 1 : 0;
                beyond_noise += over && beyond ? 1 : 0;
                f.d_dir[e] = d;
            }
        }
        rep.unreadable += unreadable;
        rep.kept_values += kept_values;
        rep.overfilled += overfilled;
        rep.beyond_noise += beyond_noise;
        rep.worst_overfill = worst_overfill;
        // The in-entries by the hand-over and the table.
#ifdef BOLT_CUDA_SOLVE
        // The transport the post made beside itself (hand/hand_post.hpp), when it did.
        const std::shared_ptr<const Transport> held = hand::take_transport(scene);
        const Transport made = held ? Transport{} : make_transport(scene);
        const Transport& t = held ? *held : made;
#else
        const Transport t = make_transport(scene);
#endif
        // Each in-entry reads the out-entries' values made above and writes its own: in parallel
        // (the counts are summed after).
        long transport_values = 0, laid_unplaced = 0;
#pragma omp parallel for schedule(static) reduction(+ : transport_values, laid_unplaced) if (nE > 100000)
        for (long ii = 0; ii < static_cast<long>(nE); ++ii) {
            const std::size_t i = static_cast<std::size_t>(ii);
            if (scene.faces.entry_side(static_cast<int>(i)) != SIDE_IN) {
                continue;
            }
            const Real m = scene.measure(static_cast<int>(i));
            if (!(m > 0.0)) {
                continue;
            }
            const Colour mean = quotient(f.in_field[i], m);
            Real placed = 0.0;
            for (int k = t.H.start[i]; k < t.H.start[i + 1]; ++k) {
                const std::size_t o = static_cast<std::size_t>(t.H.cols[static_cast<std::size_t>(k)]);
                placed += t.H.vals[static_cast<std::size_t>(k)] * scene.measure(static_cast<int>(o)) / m;
            }
            transport_values += 2L * (t.H.start[i + 1] - t.H.start[i]);
            const Real rest = std::max(Real(0), Real(1) - placed);
            // The shares phi of the out-entries an in-entry is handed are limited to a convex
            // combination: where they sum above 1 (an out-entry of larger measure than the in-entry
            // it hands to, the landing rule's rescaled column) they are divided by their sum, so
            // that D_pos(i) and D_dir(i) never exceed what the out-entries' own differences allow.
            const Real norm = placed > 1.0 ? Real(1) / placed : Real(1);
            const Colour laid = f.in_field[i] - f.xu[i];
            Colour rest_light{};
            if (rest > 0.0) {
                rest_light = (Real(1) / (rest * m)) * laid;
            } else if (laid.x != 0.0 || laid.y != 0.0 || laid.z != 0.0) {
                ++laid_unplaced;
            }
            Colour pos{}, dir = rest * absolute(rest_light - mean);
            for (int k = t.H.start[i]; k < t.H.start[i + 1]; ++k) {
                const std::size_t o = static_cast<std::size_t>(t.H.cols[static_cast<std::size_t>(k)]);
                const Real phi = norm * t.H.vals[static_cast<std::size_t>(k)] * scene.measure(static_cast<int>(o)) / m;
                pos = pos + phi * f.d_pos[o];
                dir = dir + phi * (f.d_dir[o] + absolute(radiance[o] - mean));
            }
            f.d_pos[i] = pos;
            f.d_dir[i] = dir;
        }
        rep.transport_values += transport_values;
        rep.laid_unplaced += laid_unplaced;
#ifdef BOLT_CUDA_SOLVE
        if (hand::requested()) {
            std::printf("HAND_DIFFERENCES ms=%.1f transport=%s\n",
                        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_begin).count(),
                        held ? "from the post" : "made here");
        }
#endif
    }

}  // namespace bolt
