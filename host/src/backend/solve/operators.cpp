#include "bolt/backend/solve/operators.hpp"

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/channels/channels.hpp"
#include "bolt/backend/channels/landing.hpp"
#include "bolt/backend/solve/operator_maker.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "bolt/unified/locate.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <omp.h>
#include <limits>
#include <map>
#include <tuple>
#include <stdexcept>
#include <string>

namespace bolt {

    namespace {

        std::string where(std::size_t cell) {
            return "cell " + std::to_string(cell);
        }

        bool is_row_of_a_read(const Block& b) {
            return b.from.kind == SetKind::PRODUCT || b.to.kind == SetKind::PRODUCT;
        }

        bool finite_rgb(Colour v) {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        void check_coefficients(const Block& b, std::size_t cell, std::size_t block) {
            const auto fail = [&](int row, int col, const char* what) {
                throw std::invalid_argument("prepare_operators: " + where(cell) + " block " + std::to_string(block) +
                                            " nonfinite " + what + " row " + std::to_string(row) + " column " +
                                            std::to_string(col));
            };
            const auto dense = [&](const std::vector<DenseGroup>& groups) {
                for (const DenseGroup& g : groups) {
                    for (std::size_t k = 0; k < g.values.size(); ++k) {
                        if (!finite_rgb(g.values[k])) {
                            fail(g.rows.at(k / g.cols.size()), g.cols.at(k % g.cols.size()), "dense");
                        }
                    }
                }
            };
            if (const auto* s = std::get_if<SparseBlock>(&b.payload)) {
                for (std::size_t k = 0; k < s->vals.size(); ++k) {
                    if (!finite_rgb(s->vals[k])) {
                        fail(s->rows.at(k), s->cols.at(k), "sparse");
                    }
                }
            } else if (const auto* d = std::get_if<DenseBlock>(&b.payload)) {
                dense(d->groups);
            } else if (const auto* low = std::get_if<LowRankBlock>(&b.payload)) {
                dense(low->dense);
                for (const LowRankGroup& g : low->groups) {
                    for (int r = 0; r < g.rank; ++r) {
                        for (std::size_t i = 0; i < g.rows.size(); ++i) {
                            if (!finite_rgb(g.left.at(i * g.rank + r))) {
                                fail(g.rows[i], r, "left factor");
                            }
                        }
                        for (std::size_t j = 0; j < g.cols.size(); ++j) {
                            if (!finite_rgb(g.right.at(j * g.rank + r))) {
                                fail(r, g.cols[j], "right factor");
                            }
                        }
                    }
                }
            }
        }

        // The structure of a part: which sets its blocks go between.
        void validate(const FieldPart& part, std::size_t cell) {
            const auto private_ok = [&](const SetId& s) {
                return s.index >= 0 && static_cast<std::size_t>(s.index) < part.sets.size();
            };
            for (std::size_t k = 0; k < part.blocks.size(); ++k) {
                const Block& b = part.blocks[k];
                check_coefficients(b, cell, k);
                if (is_row_of_a_read(b)) {
                    continue;
                }
                if (b.from.kind == SetKind::OUT || b.to.kind == SetKind::IN) {
                    throw std::invalid_argument("prepare_operators: " + where(cell) +
                                                ": a block goes from IN or PRIVATE to OUT or PRIVATE");
                }
                if ((b.from.kind == SetKind::PRIVATE && !private_ok(b.from)) ||
                    (b.to.kind == SetKind::PRIVATE && !private_ok(b.to))) {
                    throw std::invalid_argument("prepare_operators: " + where(cell) +
                                                ": a block names a private set the cell "
                                                "does not declare");
                }
            }
        }

        // The vectors of a source's field form: each on one set of the cell, with one
        // colour an unknown of the set.
        void validate_source(const std::vector<SourceVector>& vectors, const FieldPart& part,
                             const CellEntries& entries, std::size_t cell) {
            for (const SourceVector& v : vectors) {
                std::size_t want = 0;
                switch (v.set.kind) {
                    case SetKind::IN:
                        want = static_cast<std::size_t>(entries.in_count());
                        break;
                    case SetKind::OUT:
                        want = static_cast<std::size_t>(entries.out_count());
                        break;
                    case SetKind::PRIVATE:
                        if (v.set.index < 0 || static_cast<std::size_t>(v.set.index) >= part.sets.size()) {
                            throw std::invalid_argument("prepare_operators: " + where(cell) +
                                                        ": a source vector names a "
                                                        "private set the cell does not declare");
                        }
                        want = static_cast<std::size_t>(part.sets[static_cast<std::size_t>(v.set.index)].count);
                        break;
                    default:
                        throw std::invalid_argument("prepare_operators: " + where(cell) +
                                                    ": a source vector is on IN, OUT or PRIVATE");
                }
                for (std::size_t i = 0; i < v.values.size(); ++i) {
                    if (!finite_rgb(v.values[i])) {
                        throw std::invalid_argument("prepare_operators: " + where(cell) + " nonfinite source entry " +
                                                    std::to_string(i));
                    }
                }
                if (v.values.size() != want) {
                    throw std::invalid_argument("prepare_operators: " + where(cell) + ": a source vector has " +
                                                std::to_string(v.values.size()) + " values, its set " +
                                                std::to_string(want));
                }
            }
        }

        // A KEPT block of a cell whose unmixed light goes by lines: the relation G is
        // applied in its place.
        bool is_replaced(const Block& b, bool chosen) {
            return chosen && b.arrival == Arrival::KEPT && b.from.kind == SetKind::IN && b.to.kind == SetKind::OUT;
        }

        bool taken(const Block& b, unsigned formats, bool chosen) {
            return !is_row_of_a_read(b) && !is_replaced(b, chosen) &&
                   ((formats >> static_cast<unsigned>(b.format())) & 1u) != 0;
        }

        // y += the cell's blocks on x, all by the global unknowns.
        void apply_cell(const FieldPart& part, const EntryNumbering& num, std::size_t u, const std::vector<Colour>& x,
                        std::vector<Colour>& y, unsigned formats, bool chosen, const EntryRelation* scaled = nullptr) {
            bool any = false;
            for (const Block& b : part.blocks) {
                any = any || taken(b, formats, chosen);
            }
            if (!any) {
                return;
            }
            const std::vector<int>& in_global = num.in_global[u];
            const std::vector<int>& out_global = num.out_global[u];
            const std::size_t sets = part.sets.size();
            std::vector<Colour> x_in(in_global.size());
            for (std::size_t i = 0; i < in_global.size(); ++i) {
                x_in[i] = x[static_cast<std::size_t>(in_global[i])];
            }
            std::vector<Colour> y_out(out_global.size());
            std::vector<std::vector<Colour>> x_set(sets), y_set(sets);
            for (std::size_t k = 0; k < sets; ++k) {
                const std::size_t first = static_cast<std::size_t>(num.private_first[u][k]);
                const std::size_t count = static_cast<std::size_t>(part.sets[k].count);
                x_set[k].assign(x.begin() + static_cast<long>(first), x.begin() + static_cast<long>(first + count));
                y_set[k].assign(count, Colour{});
            }
            for (const Block& b : part.blocks) {
                if (!taken(b, formats, chosen)) {
                    continue;
                }
                const std::vector<Colour>& from =
                    b.from.kind == SetKind::IN ? x_in : x_set[static_cast<std::size_t>(b.from.index)];
                std::vector<Colour>& to =
                    b.to.kind == SetKind::OUT ? y_out : y_set[static_cast<std::size_t>(b.to.index)];
                if (scaled != nullptr && !scaled->exit_scale.empty() && b.from.kind == SetKind::PRIVATE &&
                    b.to.kind == SetKind::OUT) {
                    // A chosen cell's exit of its private light: the share (1 - r) of it stays the field's
                    // (the out-entry's value), r goes on as lines (the relation's H rows).
                    std::vector<Colour> exit(out_global.size());
                    apply_block(b, from, exit);
                    for (std::size_t i = 0; i < out_global.size(); ++i) {
                        y_out[i] = y_out[i] + scaled->scale_of(out_global[i]) * exit[i];
                    }
                    continue;
                }
                apply_block(b, from, to);
            }
            for (std::size_t i = 0; i < out_global.size(); ++i) {
                y[static_cast<std::size_t>(out_global[i])] = y_out[i];
            }
            for (std::size_t k = 0; k < sets; ++k) {
                const std::size_t first = static_cast<std::size_t>(num.private_first[u][k]);
                for (std::size_t i = 0; i < y_set[k].size(); ++i) {
                    y[first + i] = y_set[k][i];
                }
            }
        }

        // The cost an expressed part says into the sum: the counts added, a name once.
        void add_made(MadeCost& sum, const MadeCost& one) {
            sum.lines += one.lines;
            sum.segments += one.segments;
            const auto merge = [](std::vector<std::pair<std::string, long>>& to,
                                  const std::vector<std::pair<std::string, long>>& from) {
                for (const auto& [name, count] : from) {
                    const auto at = std::find_if(to.begin(), to.end(), [&](const auto& e) { return e.first == name; });
                    if (at == to.end()) {
                        to.emplace_back(name, count);
                    } else {
                        at->second += count;
                    }
                }
            };
            merge(sum.operations, one.operations);
            merge(sum.stored, one.stored);
        }

        // The landing rule's lines with the maker tracing those that leave through an exposed part; a line through a
        // shared part meets the twin there. Returns the lines asked.
        long land_by_maker(const std::vector<UnifiedCell>& cells, const AssembledScene& scene, const Operators& ops,
                           const std::vector<Real>& reach, OperatorMaker& maker, std::vector<std::vector<Real>>& fine,
                           std::vector<char>& some) {
            const EntryNumbering& num = scene.numbering;
            const Interface& faces = scene.faces;
            struct Line {
                std::size_t cell, exit;
            };
            std::vector<Line> lines;
            std::vector<LandingRay> rays;
            std::vector<std::unique_ptr<EntryLocator>> locators(cells.size());
            long probes = 0;
            const auto landed = [&](const Line& l, int land) {
                if (land >= 0 && ops.fine[static_cast<std::size_t>(land)] > 0.0) {
                    fine[l.cell][l.exit] = ops.fine[static_cast<std::size_t>(land)];
                    some[l.cell] = 1;
                }
            };
            for (std::size_t u = 0; u < cells.size(); ++u) {
                if (!ops.built[u]) {
                    continue;
                }
                const UnifiedCell& cell = cells[u];
                for (std::size_t k = 0; k < ops.built[u]->exits.size(); ++k) {
                    const BuiltExit& x = ops.built[u]->exits[k];
                    if (!x.field_law) {
                        continue;
                    }
                    const int g = num.out_global[u][static_cast<std::size_t>(x.out)];
                    if (!(reach[static_cast<std::size_t>(g)] > 0.0)) {
                        continue;
                    }
                    ++probes;
                    const Vec3 point =
                        cell.placement.to_world(cell.geometry.faces[static_cast<std::size_t>(x.face)].point(x.st));
                    const Vec3 direction = cell.placement.to_world_direction(x.direction);
                    const PositionPiece& piece = faces.pieces[static_cast<std::size_t>(faces.entry_piece(g))];
                    const Part& part = faces.parts[static_cast<std::size_t>(piece.part)];
                    if (!part.shared) {
                        lines.push_back({u, k});
                        rays.push_back({point, direction});
                        continue;
                    }
                    const bool on_a = piece.cell == part.cell_a && piece.face == part.face_a;
                    const auto c = static_cast<std::size_t>(
                        scene.cell_of_face_cell[static_cast<std::size_t>(on_a ? part.cell_b : part.cell_a)]);
                    const int f = on_a ? part.face_b : part.face_a;
                    const UnifiedCell& next = cells[c];
                    if (!locators[c]) {
                        locators[c] = std::make_unique<EntryLocator>(next.geometry, scene.cell_entries[c]);
                    }
                    const int in = locators[c]->find(
                        f, next.geometry.faces[static_cast<std::size_t>(f)].coords(next.placement.to_local(point)),
                        next.placement.to_local_direction(direction));
                    landed({u, k}, in < 0 ? -1 : num.in_global[c][static_cast<std::size_t>(in)]);
                }
            }
            const std::vector<int> lands = maker.land_rays(rays);
            for (std::size_t r = 0; r < lines.size(); ++r) {
                landed(lines[r], lands[r]);
            }
            return probes;
        }

        // The landing rule's exits and columns (see prepare_operators).
        // The carrier and the channels are the frame's (made once, before this); absent, made here.
        void landing_rule(std::vector<UnifiedCell>& cells, AssembledScene& scene, Operators& ops,
                          const Carrier* given_carrier, const Channels* given_channels, OperatorMaker* maker) {
            const EntryNumbering& num = scene.numbering;
            const std::size_t n = static_cast<std::size_t>(num.entry_count);
            bool any = false;
            for (const Real f : ops.fine) {
                any = any || f > 0.0;
            }
            if (!any) {
                return;
            }
            // reach(E) = sum over the in-entries E's light lands on of T f: the share of the column
            // that lands on fine content.
            // Beside it, for the columns below: the column's sum and the part of it not on fine content.
            std::vector<Real> reach(n, 0.0), column(n, 0.0), kept(n, 0.0);
            for (std::size_t k = 0; k < scene.handover.vals.size(); ++k) {
                reach[static_cast<std::size_t>(scene.handover.cols[k])] +=
                    scene.handover.vals[k] * ops.fine[static_cast<std::size_t>(scene.handover.rows[k])];
            }
            for (std::size_t k = 0; k < scene.handover.vals.size(); ++k) {
                column[static_cast<std::size_t>(scene.handover.cols[k])] += scene.handover.vals[k];
                kept[static_cast<std::size_t>(scene.handover.cols[k])] +=
                    scene.handover.vals[k] * (1.0 - ops.fine[static_cast<std::size_t>(scene.handover.rows[k])]);
            }
            // The table's part: the maker's where it holds the table, else the host's.
            const bool summed = maker && maker->column_sums(scene.table.G.vals.size(), ops.fine, reach, column, kept);
            if (!summed) {
                for (std::size_t k = 0; k < scene.table.G.vals.size(); ++k) {
                    const std::size_t col = static_cast<std::size_t>(scene.table.G.cols[k]);
                    const Real f = ops.fine[static_cast<std::size_t>(scene.table.G.rows[k])];
                    reach[col] += scene.table.G.vals[k] * f;
                    column[col] += scene.table.G.vals[k];
                    kept[col] += scene.table.G.vals[k] * (1.0 - f);
                }
            }
            // Only condition outlets whose writers all perform the matching split.
            scene.table.geometric_sink = scene.table.sink;
            scene.table.landing_enabled.assign(n, 0);
            scene.table.retained.assign(n, Real(1));
            for (std::size_t u = 0; u < cells.size(); ++u) {
                const bool paired = ops.built[u] && cells[u].declaration.gives != Gives::FIELD_ONLY &&
                                    !cells[u].callbacks.express_source && cells[u].source.field.empty();
                for (const int out : num.out_global[u]) {
                    const auto col = static_cast<std::size_t>(out);
                    if (!paired) {
                        reach[col] = 0;
                    }
                    scene.table.landing_enabled[col] = reach[col] > 0;
                }
            }
            // The exits: where each line of a column that can reach fine content lands.
            // Made here only when none was given; then kept in the operators (ops.carrier,
            // ops.channels) for a frame that binds these cells itself.
            ops.exit_fine.assign(cells.size(), {});
            // Every cell's exits in one loop (a loop a cell would have the threads wait on one another).
            std::vector<std::vector<Real>> fine(cells.size());
            std::vector<std::size_t> first(cells.size() + 1, 0);
            for (std::size_t u = 0; u < cells.size(); ++u) {
                const BuiltFieldPart* built = ops.built[u].get();
                if (built) {
                    fine[u].assign(built->exits.size(), 0.0);
                }
                first[u + 1] = first[u] + fine[u].size();
            }
            std::vector<char> some(cells.size(), 0);
            long probes = 0;
            // A maker that traces finds the landings by itself: no carrier, no channels.
            if (maker && !given_channels && maker->traces()) {
                probes = land_by_maker(cells, scene, ops, reach, *maker, fine, some);
            } else {
                const Carrier* carrier = given_carrier;
                if (!carrier) {
                    std::vector<const UnifiedCell*> pointers;
                    for (const UnifiedCell& c : cells) {
                        pointers.push_back(&c);
                    }
                    ops.carrier = std::make_shared<Carrier>(pointers);
                    carrier = ops.carrier.get();
                }
                const Channels* channels = given_channels;
                if (!channels) {
                    ops.channels =
                        std::make_shared<Channels>(*carrier, scene, maker ? maker->bundle_reach() : BundleLister{});
                    channels = ops.channels.get();
                }
                const Lander landing(*carrier, scene, *channels);
                const long all_exits = static_cast<long>(first.back());
#pragma omp parallel reduction(+ : probes)
                {
                    std::size_t u = 0;
#pragma omp for schedule(dynamic, 256)
                    for (long i = 0; i < all_exits; ++i) {
                        const std::size_t at = static_cast<std::size_t>(i);
                        if (at < first[u] || at >= first[u + 1]) {
                            u = static_cast<std::size_t>(std::upper_bound(first.begin(), first.end(), at) -
                                                         first.begin()) -
                                1;
                        }
                        const std::size_t k = at - first[u];
                        const BuiltExit& x = ops.built[u]->exits[k];
                        if (!x.field_law ||
                            !(reach[static_cast<std::size_t>(num.out_global[u][static_cast<std::size_t>(x.out)])] >
                              0.0)) {
                            continue;
                        }
                        ++probes;
                        const UnifiedCell& cell = cells[u];
                        const int land = landing.in_entry(
                            static_cast<int>(u), x.face, x.st,
                            cell.placement.to_world(cell.geometry.faces[static_cast<std::size_t>(x.face)].point(x.st)),
                            cell.placement.to_world_direction(x.direction), x.key);
                        if (land >= 0 && ops.fine[static_cast<std::size_t>(land)] > 0.0) {
                            fine[u][k] = ops.fine[static_cast<std::size_t>(land)];
#pragma omp atomic write
                            some[u] = 1;
                        }
                    }
                }
            }
            ops.landing_probes += probes;
            for (std::size_t u = 0; u < cells.size(); ++u) {
                if (some[u]) {
                    ops.exit_fine[u] = std::move(fine[u]);
                }
            }
            // The columns. The share of an out-entry's column that stays field is the denominator
            //   d = sum T (1 - f) + (1 - sum T)+   (what lands on content that is not fine, and what
            // lands nowhere: the sink and `lost`), summed directly and not made as 1 - reach, which
            // loses all its digits where the reach is near 1. Every kept value is a part of d, so
            // every rescaled value T (1 - f) / d, sink / d and lost / d lies in [0, 1] and the
            // column's identity (sum T' + sink' + lost' = 1) holds by construction. A column with
            // d <= epsilon has no field part to rescale: all its light lands on fine content and
            // goes on as lines. It carries no field and no sink; it is booked as `lines` (table.lines).
            const Real epsilon = std::numeric_limits<Real>::epsilon();
            std::vector<Real> rest(n, 0.0), denominator(n, 1.0);
            std::vector<char> all_lines(n, 0);
            for (std::size_t g = 0; g < n; ++g) {
                rest[g] = std::max(0.0, 1.0 - column[g]);
                denominator[g] = kept[g] + rest[g];
                all_lines[g] = reach[g] > 0.0 && !(denominator[g] > epsilon);
                if (reach[g] > 0) {
                    scene.table.retained[g] = all_lines[g] ? Real(0) : denominator[g];
                }
            }
            const auto factor = [&](std::size_t col, int row) -> Real {
                if (!(reach[col] > 0.0)) {
                    return Real(1.0);
                }
                return all_lines[col] ? Real(0.0)
                                      : Real((1.0 - ops.fine[static_cast<std::size_t>(row)]) / denominator[col]);
            };
            const auto scale = [&](Triplets& t, std::vector<std::array<Real, 4>>* moments) {
                for (std::size_t k = 0; k < t.vals.size(); ++k) {
                    const std::size_t col = static_cast<std::size_t>(t.cols[k]);
                    const Real s = factor(col, t.rows[k]);
                    t.vals[k] *= s;
                    // The table's first moments move with their values (second order, 4).
                    if (moments && k < moments->size()) {
                        for (Real& m : (*moments)[k]) {
                            m *= s;
                        }
                    }
                }
            };
            // The first moment the continued lines carry (Table::lines_moment), from M before it is
            // rescaled: sum M f / d per column, so that the column's moments still add to zero.
            scene.table.lines_moment.assign(scene.table.M.size() == scene.table.G.vals.size() ? n : 0,
                                            std::array<Real, 4>{});
            if (summed && !scene.table.lines_moment.empty()) {
                maker->line_moments(ops.fine, reach, all_lines, denominator, scene.table.lines_moment);
            } else if (!scene.table.lines_moment.empty()) {
                for (std::size_t k = 0; k < scene.table.G.vals.size(); ++k) {
                    const std::size_t col = static_cast<std::size_t>(scene.table.G.cols[k]);
                    if (!(reach[col] > 0.0) || all_lines[col]) {
                        continue;
                    }
                    const Real f = ops.fine[static_cast<std::size_t>(scene.table.G.rows[k])];
                    for (std::size_t i = 0; i < 4; ++i) {
                        scene.table.lines_moment[col][i] += scene.table.M[k][i] * f / denominator[col];
                    }
                }
            }
            scale(scene.handover, nullptr);
            scale(scene.table.G, &scene.table.M);
            if (scene.table.lines.size() != n) {
                scene.table.lines.assign(n, 0.0);
            }
            for (std::size_t g = 0; g < n; ++g) {
                if (!(reach[g] > 0.0)) {
                    continue;
                }
                const Real s = all_lines[g] ? Real(0.0) : Real(1.0) / denominator[g];
                if (all_lines[g]) {
                    scene.table.lines[g] = 1.0;
                }
                if (g < scene.table.sink.size()) {
                    scene.table.sink[g] = std::min(Real(1.0), scene.table.sink[g] * s);
                }
                if (g < scene.table.lost.size()) {
                    scene.table.lost[g] = std::min(Real(1.0), scene.table.lost[g] * s);
                }
                if (g < scene.table.sink_moment.size()) {
                    for (Real& m : scene.table.sink_moment[g]) {
                        m *= s;
                    }
                }
                if (g < scene.table.lost_moment.size()) {
                    for (Real& m : scene.table.lost_moment[g]) {
                        m *= s;
                    }
                }
            }
        }

        // What is done to a cell once its part is made: validated, kept as the cell's `field`,
        // converted to the storage mode (a part the builder's cache shares is converted once; a
        // part `express` made for its cell alone), and its source's field form expressed.
        void finish_cell(UnifiedCell& cell, std::size_t u, const CellEntries& entries, Operators& ops,
                         std::map<const FieldPart*, std::shared_ptr<const FieldPart>>& converted,
                         const StorageMode& mode) {
            validate(*ops.parts[u], u);
            check_first_rays(*ops.parts[u], entries.in_count());
            cell.field = *ops.parts[u];
            if (mode.format != BlockFormat::SPARSE) {
                const FieldPart* given = ops.parts[u].get();
                const bool shared = ops.losses[u] != nullptr;
                const auto done = shared ? converted.find(given) : converted.end();
                if (done != converted.end()) {
                    ops.parts[u] = done->second;
                } else {
                    auto made = std::make_shared<const FieldPart>(convert_field_part(*given, entries, mode));
                    if (shared) {
                        converted.emplace(given, made);
                    }
                    ops.parts[u] = made;
                }
            }
            if (cell.callbacks.express_source) {
                cell.source.field = cell.callbacks.express_source(entries);
                validate_source(cell.source.field, *ops.parts[u], entries, u);
            }
        }

        // FINE CONTENT (build_field.hpp, in_fine) by global in-entry (Operators::fine).
        void fine_content(Operators& ops, const AssembledScene& scene) {
            const EntryNumbering& num = scene.numbering;
            ops.fine.assign(static_cast<std::size_t>(num.entry_count), 0.0);
            for (std::size_t u = 0; u < ops.built.size(); ++u) {
                if (!ops.built[u]) {
                    continue;
                }
                for (std::size_t e = 0; e < num.in_global[u].size(); ++e) {
                    ops.fine[static_cast<std::size_t>(num.in_global[u][e])] = ops.built[u]->in_fine[e];
                }
            }
        }

        // The spread of what receives each out-entry's light and the ray share r there
        // (Operators::spread, ::share). It is made from the transport the solve uses: after the
        // landing rule has rescaled the hand-over's and the table's columns (the receivers of an
        // out-entry are averaged with the weights of the rescaled columns, and a column the landing
        // rule leaves with no field has no receivers).
        void shares_and_spreads(Operators& ops, const AssembledScene& scene, ShareSetting setting, HandOn hand_on,
                                OperatorMaker* maker) {
            const EntryNumbering& num = scene.numbering;
            const std::size_t n = static_cast<std::size_t>(num.entry_count);
            ops.spread.assign(n, 0.0);
            ops.spread_direct.assign(n, 0.0);
            Real tolerance = 0.0;
            for (std::size_t u = 0; u < ops.built.size(); ++u) {
                if (!ops.built[u]) {
                    continue;
                }
                for (std::size_t e = 0; e < num.in_global[u].size(); ++e) {
                    ops.spread_direct[static_cast<std::size_t>(num.in_global[u][e])] = ops.built[u]->in_spread[e];
                    const Real noise = ops.built[u]->in_spread_noise[e];
                    if (noise > 0.0 && (tolerance == 0.0 || noise < tolerance)) {
                        tolerance = noise;
                    }
                }
            }
            // With nothing handed on the fixed point is the direct spreads (one sweep), and the table is not read.
            if (maker) {
                ops.spread_sweeps = 1;
                ops.spread = ops.spread_direct;
                maker->shares(ops, scene, setting);
                return;
            }
            // What the empty space's table hands on of the pattern: for an exposed out-entry E its
            // landing on in-entry e, G[e <- E] x hand_on_factor(t^2), t the column's mean landing
            // distance over the square root of the area of e's piece (0 by default; 1 is the bound: a
            // free flight never raises a pattern; ray_share.hpp).
            std::vector<Real> gfac(scene.table.G.vals.size(), 0.0);
            if (hand_on != HandOn::NONE) {
                std::vector<Real> area_in(n, 0.0);
                for (std::size_t u = 0; u < num.in_global.size(); ++u) {
                    for (std::size_t e = 0; e < num.in_global[u].size(); ++e) {
                        area_in[static_cast<std::size_t>(num.in_global[u][e])] =
                            scene.cell_entries[u]
                                .pieces[static_cast<std::size_t>(scene.cell_entries[u].in_ref[e].piece)]
                                .area;
                    }
                }
                for (std::size_t k = 0; k < gfac.size(); ++k) {
                    const Real area = area_in[static_cast<std::size_t>(scene.table.G.rows[k])];
                    if (!(area > 0.0)) {
                        continue;
                    }
                    // The landing distance only the point reader's formula reads (0 where none is stored).
                    const Real d = scene.table.distance.empty()
                                       ? Real(0.0)
                                       : scene.table.distance[static_cast<std::size_t>(scene.table.G.cols[k])];
                    const Real t2 = d * d / area;
                    gfac[k] = scene.table.G.vals[k] * hand_on_factor(hand_on, t2);
                }
            }
            // The receivers of the out-entries: the hand-over's in-entries weighted by their
            // values, in the column's order.
            const Triplets& h = scene.handover;
            std::vector<Real> weight(n, 0.0);
            for (std::size_t k = 0; k < h.vals.size(); ++k) {
                weight[static_cast<std::size_t>(h.cols[k])] += h.vals[k];
            }
            // s2_eff: the fixed point of eff = direct + hand-on x receivers of eff.
            std::vector<Real> eff = ops.spread_direct, recv(n, 0.0), next(n, 0.0);
            const auto receivers = [&](const std::vector<Real>& in) {
                std::fill(recv.begin(), recv.end(), 0.0);
                for (std::size_t k = 0; k < h.vals.size(); ++k) {
                    recv[static_cast<std::size_t>(h.cols[k])] += h.vals[k] * in[static_cast<std::size_t>(h.rows[k])];
                }
                for (std::size_t g = 0; g < n; ++g) {
                    if (weight[g] > 0.0) {
                        recv[g] /= weight[g];
                    } else if (g < scene.table.spread.size()) {
                        recv[g] = scene.table.spread[g];
                    }
                }
                for (std::size_t k = 0; k < gfac.size(); ++k) {
                    const std::size_t col = static_cast<std::size_t>(scene.table.G.cols[k]);
                    if (!(weight[col] > 0.0)) {
                        recv[col] += gfac[k] * in[static_cast<std::size_t>(scene.table.G.rows[k])];
                    }
                }
            };
            for (int sweep = 0;; ++sweep) {
                receivers(eff);
                next = ops.spread_direct;
                for (std::size_t u = 0; u < ops.built.size(); ++u) {
                    const BuiltFieldPart* b = ops.built[u].get();
                    if (!b) {
                        continue;
                    }
                    for (std::size_t e = 0; e + 1 < b->hand_start.size(); ++e) {
                        Real add = 0.0;
                        for (int k = b->hand_start[e]; k < b->hand_start[e + 1]; ++k) {
                            add += b->hand_value[static_cast<std::size_t>(k)] *
                                   recv[static_cast<std::size_t>(num.out_global[u][static_cast<std::size_t>(
                                       b->hand_out[static_cast<std::size_t>(k)])])];
                        }
                        next[static_cast<std::size_t>(num.in_global[u][e])] += add;
                    }
                }
                Real change = 0.0;
                for (std::size_t g = 0; g < n; ++g) {
                    change = std::max(change, std::abs(next[g] - eff[g]));
                }
                eff = next;
                ops.spread_sweeps = sweep + 1;
                // Where no estimate has a noise (every table has one class), the fixed point is
                // settled when the sweep changes nothing beyond rounding.
                Real largest = 0.0;
                for (const Real v : eff) {
                    largest = std::max(largest, std::abs(v));
                }
                const Real settled = tolerance > 0.0 ? tolerance : std::numeric_limits<Real>::epsilon() * largest;
                if (!(change > settled)) {
                    break;
                }
                if (sweep > 100000) {
                    throw std::runtime_error("prepare_operators: the receivers' spread did not settle");
                }
            }
            receivers(eff);
            for (std::size_t g = 0; g < n; ++g) {
                ops.spread[g] = eff[g];
            }
            ops.shares.none = ray_share(setting, true, nullptr, 0.0);
            ops.shares.slots.assign(num.out_global.size(), 1);
            ops.shares.r.assign(num.out_global.size(), {});
            for (std::size_t u = 0; u < num.out_global.size(); ++u) {
                std::vector<Real> local(num.out_global[u].size(), 0.0);
                for (std::size_t o = 0; o < num.out_global[u].size(); ++o) {
                    const std::size_t g = static_cast<std::size_t>(num.out_global[u][o]);
                    ops.spread[g] = recv[g];
                    local[o] = recv[g];
                }
                if (ops.built[u]) {
                    ops.shares.slots[u] = ops.built[u]->slots;
                    ops.shares.r[u] = built_shares(*ops.built[u], setting, local);
                }
            }
        }

    }  // namespace

    Operators prepare_operators(std::vector<UnifiedCell>& cells, AssembledScene& scene, const FieldBuildCounts& counts,
                                const StorageMode& mode, const Carrier* carrier, const Channels* channels,
                                const std::vector<std::shared_ptr<const BuiltFieldPart>>* made, OperatorMaker* maker) {
        if (cells.size() != scene.cell_entries.size() || (made && made->size() != cells.size())) {
            throw std::invalid_argument("prepare_operators: the cells of the assembly");
        }
        Operators ops;
        ops.mode = mode;
        // The converted parts, once for each part the builder's cache shared.
        std::map<const FieldPart*, std::shared_ptr<const FieldPart>> converted;
        ops.parts.assign(cells.size(), nullptr);
        ops.losses.assign(cells.size(), nullptr);
        ops.built.assign(cells.size(), nullptr);
        FieldCache cache;
        std::vector<std::size_t> expressing;
        // The first pass: the cells `express` makes, and the builder's product of the others
        // (its blocks follow in the second pass, once the neighbours' spreads are known).
        for (std::size_t u = 0; u < cells.size(); ++u) {
            UnifiedCell& cell = cells[u];
            if (!cell.geometry.has_region()) {
                continue;
            }
            const CellEntries& entries = scene.cell_entries[u];
            if (cell.callbacks.express) {
                // Made below, all together (the cells' calls are independent).
                expressing.push_back(u);
            } else if (cell.rays.present()) {
                const long misses = cache.misses;
                ops.built[u] = made && (*made)[u] ? (*made)[u] : cache.get(cell, entries, counts);
                const BuiltFieldPart& built = *ops.built[u];
                ops.losses[u] = std::shared_ptr<const FieldLosses>(ops.built[u], &built.losses);
                if (cache.misses > misses) {
                    ops.lines += built.total_rays;
                    ops.answers += built.total_answers;
                    ops.events += built.total_events;
                    ops.line_draws += built.total_line_draws;
                }
            } else {
                throw std::invalid_argument("prepare_operators: " + where(u) +
                                            " has a region and neither `express` nor a ray part to build its "
                                            "field part from");
            }
        }
        // The cells that express their part: the cells with the most in-entries one after another
        // (what is parallel inside their calls has the threads), the others in parallel; each is
        // finished (validated, stored, its source's field form expressed) by the thread that made
        // its part when no map is shared between cells (the sparse mode: nothing is converted).
        {
            long total_in = 0;
            for (const std::size_t u : expressing) {
                total_in += scene.cell_entries[u].in_count();
            }
            const long threads = std::max(1, omp_get_max_threads());
            std::vector<std::size_t> large, small;
            for (const std::size_t u : expressing) {
                (static_cast<long>(scene.cell_entries[u].in_count()) * threads > total_in ? large : small).push_back(u);
            }
            const bool independent = mode.format == BlockFormat::SPARSE;
            const auto make_one = [&](std::size_t u) {
                ops.parts[u] = std::make_shared<const FieldPart>(cells[u].callbacks.express(scene.cell_entries[u]));
                if (independent) {
                    finish_cell(cells[u], u, scene.cell_entries[u], ops, converted, mode);
                }
            };
            for (const std::size_t u : large) {
                make_one(u);
            }
            std::exception_ptr failure;
            const long count = static_cast<long>(small.size());
#pragma omp parallel for schedule(dynamic, 1)
            for (long i = 0; i < count; ++i) {
                try {
                    make_one(small[static_cast<std::size_t>(i)]);
                } catch (...) {
#pragma omp critical(bolt_prepare_failure)
                    if (!failure) {
                        failure = std::current_exception();
                    }
                }
            }
            if (failure) {
                std::rethrow_exception(failure);
            }
            for (const std::size_t u : expressing) {
                ++ops.expressed;
                add_made(ops.made, ops.parts[u]->made);
                if (!independent) {
                    finish_cell(cells[u], u, scene.cell_entries[u], ops, converted, mode);
                }
            }
        }
        // The landing rule comes BEFORE the spreads and the shares: they are made from the transport
        // as the rule leaves it, the one the solve applies.
        fine_content(ops, scene);
        // A maker makes the whole chain or none of it (its blocks read its shares).
        if (maker && (counts.hand_on != HandOn::NONE || !maker->holds(ops.built))) {
            maker->built_complete();
            maker = nullptr;
        }
        // THE LANDING RULE (5.2). Light that will meet content finer than the entries must arrive as
        // a line: an exit line is continued one cell-to-cell step, and the in-entry it lands on says
        // (in_fine) how much of it goes on whole as a ray (r_line = f + (1 - f) r); and the field of
        // the out-entry then stands for the lines that were not continued, so its column of the
        // transport is the landing of THOSE: T'[in <- E] = T (1 - f(in)) / d, d = sum T (1 - f) +
        // (1 - sum T)+, the sink and the lost scaled by the same d (and the table's moments with
        // their values); an in-entry with in_fine 1 receives no field; a column with d at rounding
        // has all its light on lines and is booked as `lines`, not as sink.
        if (counts.share == ShareSetting::NEEDED) {
            if (maker && std::any_of(ops.fine.begin(), ops.fine.end(), [](Real f) { return f > 0.0; })) {
                maker->built_complete();
            }
            landing_rule(cells, scene, ops, carrier, channels, maker);
        }
        shares_and_spreads(ops, scene, counts.share, counts.hand_on, maker);
        // The second pass: the builder's cells, with the ray shares of their out-entries. Each different part is made
        // once: those of the most exits one after another (what is parallel inside has the threads), the others in
        // parallel; then the cells are finished in their order.
        std::map<std::tuple<const BuiltFieldPart*, std::vector<Real>, std::vector<Real>>,
                 std::shared_ptr<const FieldPart>>
            shared_parts;
        struct Making {
            std::size_t cell;
            std::shared_ptr<const FieldPart>* part;
        };
        const std::vector<Real> no_fine;
        const auto exit_fine_of = [&](std::size_t u) -> const std::vector<Real>& {
            return ops.exit_fine.size() > u ? ops.exit_fine[u] : no_fine;
        };
        std::vector<std::shared_ptr<const FieldPart>*> part_of(cells.size(), nullptr);
        std::vector<Making> makings;
        std::size_t exits = 0;
        for (std::size_t u = 0; u < cells.size(); ++u) {
            if (!ops.built[u]) {
                continue;
            }
            const auto [at, first] =
                shared_parts.try_emplace(std::make_tuple(ops.built[u].get(), ops.shares.r[u], exit_fine_of(u)));
            part_of[u] = &at->second;
            if (first) {
                makings.push_back({u, &at->second});
                // (A maker's builds may still be receiving their exits.)
                exits += maker ? 0 : ops.built[u]->exits.size();
            }
        }
        const auto make_part = [&](const Making& m) {
            const std::size_t u = m.cell;
            *m.part = std::make_shared<const FieldPart>(
                make_field_part(*ops.built[u], scene.cell_entries[u], ops.shares.r[u], exit_fine_of(u)));
        };
        if (maker) {
            std::vector<std::size_t> of_cells;
            for (const Making& m : makings) {
                of_cells.push_back(m.cell);
            }
            std::vector<std::shared_ptr<const FieldPart>> parts = maker->parts(ops, scene, of_cells);
            for (std::size_t i = 0; i < makings.size(); ++i) {
                *makings[i].part = std::move(parts[i]);
            }
        } else {
            const std::size_t all_threads = static_cast<std::size_t>(std::max(1, omp_get_max_threads()));
            const auto small = std::partition(makings.begin(), makings.end(), [&](const Making& m) {
                return ops.built[m.cell]->exits.size() * all_threads > exits;
            });
            std::for_each(makings.begin(), small, make_part);
            const long first_small = small - makings.begin(), making_count = static_cast<long>(makings.size());
            std::exception_ptr making_failure;
#pragma omp parallel for schedule(dynamic, 1) if (making_count - first_small > 1)
            for (long i = first_small; i < making_count; ++i) {
                try {
                    make_part(makings[static_cast<std::size_t>(i)]);
                } catch (...) {
#pragma omp critical(bolt_prepare_failure)
                    if (!making_failure) {
                        making_failure = std::current_exception();
                    }
                }
            }
            if (making_failure) {
                std::rethrow_exception(making_failure);
            }
        }
        for (std::size_t u = 0; u < cells.size(); ++u) {
            if (part_of[u]) {
                ops.parts[u] = *part_of[u];
                finish_cell(cells[u], u, scene.cell_entries[u], ops, converted, mode);
            }
        }
        if (maker) {
            maker->built_complete();
        }
        ops.builds = cache.misses;
        ops.cache_hits = cache.hits;
        number_private_unknowns(scene, cells);
        return ops;
    }

    std::vector<Colour> apply_blocks(const Operators& ops, const AssembledScene& scene, const std::vector<Colour>& x,
                                     unsigned formats, const EntryRelation* relation) {
        const EntryNumbering& num = scene.numbering;
        if (x.size() != static_cast<std::size_t>(num.unknown_count)) {
            throw std::invalid_argument("apply: x has " + std::to_string(x.size()) + " places, the scene has " +
                                        std::to_string(num.unknown_count) + " unknowns");
        }
        std::vector<Colour> y(x.size());
        std::exception_ptr failure;
        const int cells = static_cast<int>(ops.parts.size());
        // The cells with the most entries first, so that the threads that take the small ones
        // last finish together (a cell's blocks cost about its entries).
        std::vector<int> cell_order(static_cast<std::size_t>(cells));
        for (int u = 0; u < cells; ++u) {
            cell_order[static_cast<std::size_t>(u)] = u;
        }
        std::stable_sort(cell_order.begin(), cell_order.end(), [&](int a, int b) {
            return num.in_global[static_cast<std::size_t>(a)].size() >
                   num.in_global[static_cast<std::size_t>(b)].size();
        });
        // A cell writes only its own out-entries and private unknowns.
#pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < cells; ++k) {
            const int u = cell_order[static_cast<std::size_t>(k)];
            if (!ops.parts[static_cast<std::size_t>(u)]) {
                continue;
            }
            try {
                apply_cell(*ops.parts[static_cast<std::size_t>(u)], num, static_cast<std::size_t>(u), x, y, formats,
                           relation && relation->chosen(static_cast<std::size_t>(u)),
                           relation && relation->chosen(static_cast<std::size_t>(u)) ? relation : nullptr);
            } catch (...) {
#pragma omp critical(bolt_fieldsolve_failure)
                {
                    if (!failure) {
                        failure = std::current_exception();
                    }
                }
            }
        }
        if (failure) {
            std::rethrow_exception(failure);
        }
        return y;
    }

    std::vector<Colour> apply(const Operators& ops, const AssembledScene& scene, const std::vector<Colour>& x,
                              unsigned formats, const EntryRelation* relation) {
        std::vector<Colour> y = apply_blocks(ops, scene, x, formats, relation);
        if (relation && (formats & FORMAT_SPARSE)) {
            apply_relation(*relation, x, y);
        }
        return y;
    }

    void apply_from_cell(const Operators& ops, const AssembledScene& scene, std::size_t cell,
                         const std::vector<Colour>& x, std::vector<Colour>& y, std::vector<int>& touched,
                         unsigned formats, const EntryRelation* relation) {
        const EntryNumbering& num = scene.numbering;
        if (x.size() != static_cast<std::size_t>(num.unknown_count) || y.size() != x.size() ||
            cell >= ops.parts.size()) {
            throw std::invalid_argument("apply_from_cell: x and y have unknown_count places "
                                        "and the cell is one of the operators'");
        }
        touched.clear();
        if (!ops.parts[cell]) {
            return;
        }
        apply_cell(*ops.parts[cell], num, cell, x, y, formats, relation && relation->chosen(cell),
                   relation && relation->chosen(cell) ? relation : nullptr);
        for (const int e : num.out_global[cell]) {
            touched.push_back(e);
        }
        for (std::size_t k = 0; k < ops.parts[cell]->sets.size(); ++k) {
            const int first = num.private_first[cell][k];
            for (int i = 0; i < ops.parts[cell]->sets[k].count; ++i) {
                touched.push_back(first + i);
            }
        }
        if (relation && (formats & FORMAT_SPARSE)) {
            // The rows of the cell's sources: its in-entries (G) and its private unknowns (H).
            std::vector<int> sources(num.in_global[cell].begin(), num.in_global[cell].end());
            for (std::size_t k = 0; k < ops.parts[cell]->sets.size(); ++k) {
                for (int i = 0; i < ops.parts[cell]->sets[k].count; ++i) {
                    sources.push_back(num.private_first[cell][k] + i);
                }
            }
            for (const int g : sources) {
                for (int k = relation->row_start[static_cast<std::size_t>(g)];
                     k < relation->row_start[static_cast<std::size_t>(g) + 1]; ++k) {
                    const std::size_t o = static_cast<std::size_t>(relation->row_out[static_cast<std::size_t>(k)]);
                    y[o] = y[o] + relation->row_weight[static_cast<std::size_t>(k)] * x[static_cast<std::size_t>(g)];
                    touched.push_back(static_cast<int>(o));
                }
            }
        }
    }

    namespace {

        // The cost of the blocks that are applied (those a relation replaces left out).
        BlockCost applied_cost(const Operators& ops, const EntryRelation* relation) {
            BlockCost total;
            for (std::size_t c = 0; c < ops.parts.size(); ++c) {
                if (!ops.parts[c]) {
                    continue;
                }
                const bool chosen = relation && relation->chosen(c);
                for (const Block& b : ops.parts[c]->blocks) {
                    if (is_row_of_a_read(b) || is_replaced(b, chosen)) {
                        continue;
                    }
                    const BlockCost k = cost_of(b);
                    total.stored += k.stored;
                    total.multiply_adds += k.multiply_adds;
                }
            }
            return total;
        }

    }  // namespace

    long apply_count(const Operators& ops, const EntryRelation* relation) {
        return applied_cost(ops, relation).multiply_adds + (relation ? relation->multiply_adds() : 0);
    }

    long stored_count(const Operators& ops, const EntryRelation* relation) {
        return applied_cost(ops, relation).stored + (relation ? relation->stored() : 0);
    }

}  // namespace bolt
