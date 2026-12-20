#include "deposit.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "solve_cost.hpp"
#include "early_maps.hpp"
#include "bolt/core/query_counts.hpp"

#include <algorithm>
#include <cstdio>
#include <chrono>
#include <set>
#include <stdexcept>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/frame/correction.hpp"
#include "bolt/backend/frame/cost.hpp"
#include "bolt/backend/solve/relation.hpp"

namespace bolt {

    namespace {

        // The four blocks of the definition at a solution: the flux through each and its share of
        // the four's sum.
        std::string blocks_text(const char* title, const FieldSolution& s) {
            const Real v[4] = {s.block_ff, s.block_fr, s.block_rf, s.block_rr};
            const Real sum = v[0] + v[1] + v[2] + v[3];
            const auto share = [&](Real x) { return static_cast<double>(sum != 0 ? 100 * x / sum : Real(0)); };
            char text[420];
            std::snprintf(text, sizeof text,
                          "%s: field in -> field out %.5g (%.2f%%), field in -> rays out %.5g (%.2f%%), "
                          "rays in -> field %.5g (%.2f%%), rays in -> rays out %.5g (%.2f%%) of the four's sum %.5g",
                          title, static_cast<double>(v[0]), share(v[0]), static_cast<double>(v[1]), share(v[1]),
                          static_cast<double>(v[2]), share(v[2]), static_cast<double>(v[3]), share(v[3]),
                          static_cast<double>(sum));
            return text;
        }


        // The solve's ledger (channel means): what was put in against every term the residual takes
        // out, so that the balance a reader sees closes: put in = correction + absorbed + cut + lost in
        // cells + unresolved + taken + sink + lost in transport + to lines + lost by lines + residual.
        std::string ledger_text(const FieldLedger& l) {
            const auto mean = [](const Colour& c) { return static_cast<double>((c.x + c.y + c.z) / 3); };
            char text[640];
            std::snprintf(text, sizeof text,
                          "ledger (channel mean): put in %.6g = correction %.4g + absorbed %.4g + cut %.4g + "
                          "lost in cells %.4g + unresolved %.4g + taken %.4g + sink %.4g + lost in transport %.4g + to "
                          "lines %.4g + "
                          "lost by lines %.4g + residual %.3e; vacuum deposit %.8g sink moment %.8g lost moment %.8g "
                          "vacuum gap %.4g residual with boundary %.8g",
                          mean(l.S + l.laid_in), mean(l.correction), mean(l.absorbed), mean(l.cut),
                          mean(l.lost_in_cell), mean(l.unresolved), mean(l.taken), mean(l.sink),
                          mean(l.lost_in_transport), mean(l.to_lines), mean(l.lost_by_lines), mean(l.residual),
                          mean(l.vacuum_deposit), mean(l.sink_moment), mean(l.lost_moment),
                          mean(l.vacuum_deposit + l.sink_moment + l.lost_moment), mean(l.residual_with_boundary()));
            return text;
        }

        using Clock = std::chrono::steady_clock;

        Real seconds_since(Clock::time_point t0) {
            return std::chrono::duration<Real>(Clock::now() - t0).count();
        }

        [[noreturn]] void refuse(const std::string& what) {
            throw std::invalid_argument("frame: " + what);
        }

        // The products the frame itself makes, before the stages and the loop.
        const char* const FRAME_MADE[] = {product::CELLS,    product::SCENE,    product::OPERATORS, product::CARRIER,
                                          product::CHANNELS, product::SOLUTION, product::KEPT_CELLS};

        bool made_by_frame(const std::string& name) {
            for (const char* made : FRAME_MADE) {
                if (name == made) {
                    return true;
                }
            }
            return false;
        }

        // Orders the stages of one `when` by their needs, from `available` (extended by
        // what each stage makes); the list's order where the needs allow it.
        std::vector<std::size_t> order_of(const std::vector<Stage>& stages, When when, std::set<std::string>& available,
                                          const std::map<std::string, std::size_t>& maker) {
            std::vector<std::size_t> pending, ordered;
            for (std::size_t i = 0; i < stages.size(); ++i) {
                if (stages[i].when == when) {
                    pending.push_back(i);
                }
            }
            while (!pending.empty()) {
                std::size_t pick = pending.size();
                for (std::size_t k = 0; k < pending.size() && pick == pending.size(); ++k) {
                    bool ready = true;
                    for (const std::string& need : stages[pending[k]].needs) {
                        ready = ready && available.count(need) != 0;
                    }
                    if (ready) {
                        pick = k;
                    }
                }
                if (pick == pending.size()) {
                    // No stage can run: say why for the first.
                    const Stage& s = stages[pending[0]];
                    for (const std::string& need : s.needs) {
                        if (available.count(need)) {
                            continue;
                        }
                        const auto made = maker.find(need);
                        if (need == product::SOLUTION && when == When::BEFORE_LOOP) {
                            refuse("stage '" + s.name +
                                   "' needs 'solution', which the loop makes "
                                   "after this stage");
                        }
                        if (made == maker.end()) {
                            refuse("stage '" + s.name + "' needs '" + need + "', which nobody makes");
                        }
                        const Stage& m = stages[made->second];
                        if (m.when == When::AFTER_LOOP && when == When::BEFORE_LOOP) {
                            refuse("stage '" + s.name + "' (before the loop) needs '" + need + "', which stage '" +
                                   m.name + "' makes after the loop");
                        }
                        refuse("stages '" + s.name + "' and '" + m.name + "' need each other's products ('" + need +
                               "')");
                    }
                }
                const Stage& s = stages[pending[pick]];
                for (const std::string& made : s.makes) {
                    available.insert(made);
                }
                ordered.push_back(pending[pick]);
                pending.erase(pending.begin() + static_cast<long>(pick));
            }
            return ordered;
        }

        void check_counts(const FrameCounts& counts) {
            if (counts.handover_m < 1 || counts.table_s < 1) {
                refuse("handover_m and table_s are counts of 1 or more");
            }
        }

        // The rows of the assembly and of the operators, from what was given or made.
        StageCost assembly_row(const AssembledScene& scene, Real seconds) {
            StageCost row;
            row.name = "assembly";
            row.entries = scene.numbering.entry_count;
            const Interface& itf = scene.faces;
            // The hand-over's direction part: an m x m lattice in every square of both sides
            // of a shared part, each direction looked up in the other side's squares.
            const OpCount mm = static_cast<OpCount>(scene.handover_m) * scene.handover_m;
            OpCount handover_directions = 0;
            for (const Part& p : itf.parts) {
                if (p.shared) {
                    handover_directions +=
                        mm * static_cast<OpCount>(itf.squares_of(p.cell_a) + itf.squares_of(p.cell_b));
                }
            }
            const auto& f = itf.counts;
            const auto& t = scene.table.counts;
            if (QueryLedger::active) {
                std::printf("CONSTRUCTION geometry=%s\n", BOLT_RASTER_CONSTRUCTION ? "raster" : "lines");
                std::printf("TABLE_DECISIONS stage=assembly requests=%ld centroids=%lld tiles=%lld projections=%lld "
                            "candidates=%lld reused=%lld bins=%lld plane_bounds=%lld faces=%lld misses=%lld "
                            "winner_tests=%lld\n",
                            t.decision_lines, t.decision_centroids, t.decision_tiles, t.decision_projections,
                            t.decision_candidates, t.decision_reused, t.bins, t.plane_bounds, t.resolved_faces,
                            t.resolved_empty, t.winner_tests);
            }
            const auto count = [](long v) { return static_cast<OpCount>(v); };
            row.geometric = {{"interface face pairs tested", count(f.face_pairs)},
                             {"shared parts scanned", count(f.shared_scanned)},
                             {"polygon subtractions", count(f.subtractions)},
                             {"grid cells intersected", count(f.grid_cells)},
                             {"cut lines", count(f.cut_lines)},
                             {"hand-over directions looked up", handover_directions},
                             {"table nodes landed", count(t.directions)},
                             {"table nodes visited (landed or divided)", count(t.visits)},
                             {"table decision directions requested", count(t.decision_lines)},
                             {"table region/tile tests", t.decision_projections},
                             {"table direction bin plane bounds", t.plane_bounds},
                             {"table winner box tests", t.winner_tests},
                             {"table decision receiving pieces looked up", count(t.decision_finds)},
                             {"nodes left at the cap, m above c", count(t.at_cap)},
                             {"receiving faces examined", count(t.faces_tested)},
                             {"receivers clipped", count(t.receivers)},
                             {"fragment splits", count(t.splits)},
                             {"receiving pieces intersected", count(t.piece_tests)},
                             {"sub-directions looked up", count(t.sub_directions)}};
            row.stored = {{"hand-over", static_cast<OpCount>(scene.handover.vals.size())},
                          {"table", static_cast<OpCount>(scene.table.G.vals.size())},
                          {"table's sink by entry", static_cast<OpCount>(scene.table.sink.size())}};
            if (!scene.table.cover.empty()) {
                OpCount polygon = scene.table.cover_support_tests, fan = 0, clips = 0, products = 0;
                OpCount weights = 0, indices = 0;
                for (const auto& cv : scene.table.cover) {
                    polygon += cv.polygon_tests;
                    fan += cv.fan_triangles;
                    clips += cv.clips;
                    products += cv.moment_terms;
                    weights += cv.fraction.size();
                    indices += cv.node.size() + cv.end.size();
                }
                row.geometric.push_back({"receiver support polygon tests", polygon});
                row.geometric.push_back({"receiver triangle clips", clips});
                row.geometric.push_back({"receiver fan triangles", fan});
                row.matrices.push_back({"receiver basis weights", 0, 0, products});
                row.stored.push_back({"receiver mass fractions", weights});
                row.stored.push_back({"receiver node indices and edge offsets", indices});
            }
            row.seconds = seconds;
            row.note = "pieces " + std::to_string(itf.pieces.size()) + ", shared parts " + std::to_string(f.shared) +
                       "; of the table's nodes made by division " + std::to_string(t.strata) + ", weight at the cap " +
                       std::to_string(t.cap_weight) + " squares, receivers idle " + std::to_string(t.receivers_idle) +
                       ", splits idle " + std::to_string(t.splits_idle);
            settle_cost(row);
            return row;
        }

        StageCost builder_row(const Operators& ops, Real seconds) {
            StageCost row;
            row.name = "builder";
            row.lines = ops.lines;
            row.segments = ops.answers;
            row.events = ops.events;
            row.draws = ops.line_draws;
            row.stored = {{"cells' blocks", static_cast<OpCount>(stored_count(ops))}};
            // The cells that expressed their part say what it cost them: their lines and
            // segments, their other operations and the values they stored, each by its name.
            row.lines += static_cast<OpCount>(ops.made.lines);
            row.dispatched = row.lines + ops.landing_probes;
            row.segments += static_cast<OpCount>(ops.made.segments);
            for (const auto& [name, count] : ops.made.operations) {
                row.geometric.push_back({name, static_cast<OpCount>(count)});
            }
            for (const auto& [name, count] : ops.made.stored) {
                row.stored.push_back({name, static_cast<OpCount>(count)});
            }
            row.seconds = seconds;
            row.note = std::string(ops.mode.format == BlockFormat::SPARSE  ? "sparse"
                                   : ops.mode.format == BlockFormat::DENSE ? "dense"
                                                                           : "low rank") +
                       ", built " + std::to_string(ops.builds) + " cells, cache hits " +
                       std::to_string(ops.cache_hits) + ", expressed " + std::to_string(ops.expressed);
            settle_cost(row);
            return row;
        }

        void run_stage(const Stage& stage, StageContext& ctx, std::vector<StageCost>& costs,
                       const FrameCounts& counts) {
            if (counts.on_begin) {
                counts.on_begin(stage.name);
            }
            StageCost cost;
            const auto t0 = Clock::now();
            stage.run(ctx, cost);
            cost.seconds = seconds_since(t0);
            if (auto* maps = stage.run.target<frame_detail::ReadMaps>(); maps && maps->seconds > 0)
                cost.seconds += maps->seconds;
            report_queries(stage.name.c_str());
            cost.name = stage.name;
            cost.when = stage.when;
            settle_cost(cost);
            for (const std::string& made : stage.makes) {
                if (!ctx.products.has(made)) {
                    throw std::runtime_error("frame: stage '" + stage.name + "' did not make its product '" + made +
                                             "'");
                }
            }
            costs.push_back(cost);
        }

        // Use a separate registry for kept. It sees only the bound inputs,
        // never concurrent insertion of lamp products. Publish after joining.
        bool concurrent_lamp(const Stage& lamp, const Stage& maps, const Stage& kept, StageContext& ctx,
                             std::vector<StageCost>& costs, const FrameCounts& counts) {
#if defined(BOLT_READ2_CUDA) && defined(BOLT_CUDA_KEPT)
            if (!gpu_default_on("BOLT_FRAME_OVERLAP") || !gpu_default_on("BOLT_FRAME_LAMP") ||
                !gpu_default_on("BOLT_READ2_OVERLAP") || !gpu_default_on("BOLT_GPU_KEPT3") || !read2::enabled() ||
                read2::flag("BOLT_READ2_HOST") || QueryLedger::active ||
                lamp.run.target_type() != lamp_end_stage({}).run.target_type() ||
                kept.run.target_type() != kept_relation_stage({}).run.target_type())
                return false;
            auto* task = maps.run.target<frame_detail::ReadMaps>();
            if (!task || !task->maps)
                return false;
            const auto start = Clock::now();
            Products inputs = ctx.products;
            StageContext local{ctx.cells, ctx.scene, ctx.ops, ctx.carrier, inputs};
            FrameCounts quiet;
            std::vector<StageCost> side, relation;
            if (counts.on_begin) {
                counts.on_begin(lamp.name);
                counts.on_begin(maps.name);
                counts.on_begin(kept.name);
            }
            int device;
            read2::check(cudaGetDevice(&device));
            int team = 1;
#ifdef _OPENMP
            team = std::max(1, omp_get_max_threads() / 3);
#endif
            auto branch = std::async(std::launch::async, [&, team, device] {
                read2::check(cudaSetDevice(device));
#ifdef _OPENMP
                omp_set_num_threads(team);
#endif
                run_stage(lamp, ctx, side, quiet);
#ifdef _OPENMP
                omp_set_num_threads(1);
#endif
                run_stage(maps, ctx, side, quiet);
            });
            run_stage(kept, local, relation, quiet);
            const auto done = Clock::now();
            branch.get();
            ctx.products.share_from(inputs, product::KEPT_RELATION);
            const auto end = Clock::now();
            using Ms = std::chrono::duration<double, std::milli>;
            std::printf("FRAME_BRANCH lamp_ms=%.3f maps_remaining_ms=%.3f kept_ms=%.3f wall_ms=%.3f join_ms=%.3f "
                        "lamp_team=%d\n",
                        1000 * side[0].seconds, 1000 * (side[1].seconds - task->seconds),
                        1000 * relation.front().seconds, Ms(end - start).count(), Ms(end - done).count(), team);
            costs.push_back(std::move(side[0]));
            costs.push_back(std::move(side[1]));
            costs.push_back(std::move(relation.front()));
            return true;
#else
            (void)lamp;
            (void)maps;
            (void)kept;
            (void)ctx;
            (void)costs;
            (void)counts;
            return false;
#endif
        }

        // The channels' row of the cost table (settled), made in `seconds`.
        StageCost channels_row_of(const Channels& channels, Real seconds) {
            StageCost made;
            made.name = "channels";
            made.entries = static_cast<long>(channels.bundles());
            made.seconds = seconds;
            const Channels::BuildCounts& b = channels.built();
            made.geometric = {{"piece-face pairs", static_cast<OpCount>(b.pairs)},
                              {"cone tests", static_cast<OpCount>(b.cone_tests)},
                              {"blocker tests", static_cast<OpCount>(b.blocker_tests)}};
            made.stored = {{"listed faces", static_cast<OpCount>(channels.listed_faces())}};
            made.note = "bundles " + std::to_string(channels.bundles()) + ", of them with a list " +
                        std::to_string(b.listed) + "; pieces " + std::to_string(b.pieces) + ", candidates " +
                        std::to_string(b.candidates);
            settle_cost(made);
            return made;
        }

        // The carrier and the channels of the cells and the scene in the registry, made ONCE
        // (the landing rule of prepare_operators and the stages read these), their products; the
        // channels' row of the cost table is returned (settled).
        StageCost make_carrier_and_channels(FrameResult& r, const FrameCounts& counts) {
            const std::vector<UnifiedCell>& cells = r.cells();
            std::vector<const UnifiedCell*> pointers;
            for (const UnifiedCell& c : cells) {
                pointers.push_back(&c);
            }
            const Carrier& carrier = r.products.make<Carrier>(product::CARRIER, Carrier(pointers), "frame");
            if (counts.on_begin) {
                counts.on_begin("channels");
            }
            const auto t_channels = Clock::now();
            const Channels& channels =
                r.products.make<Channels>(product::CHANNELS, Channels(carrier, r.scene()), "frame");
            report_queries("channels");
            return channels_row_of(channels, seconds_since(t_channels));
        }

        // From the bound cells, scene and operators in the registry to the result.
        void run_from_bound(FrameResult& r, const FrameCounts& counts, const std::vector<Stage>& stages,
                            const StageOrder& order) {
            const std::vector<UnifiedCell>& cells = r.cells();
            // The carrier and the channels are made before the builder by run_frame (the landing
            // rule uses them); a caller that binds the cells itself has none yet.
            if (!r.products.has(product::CARRIER)) {
                r.costs.push_back(make_carrier_and_channels(r, counts));
            }
            const Carrier& carrier = r.products.get<Carrier>(product::CARRIER);
            // The cells whose unmixed light goes by lines (the empty space never).
            std::vector<char> chosen(cells.size(), 0);
            for (std::size_t c = 0; c < cells.size(); ++c) {
                // A cell with no ray part has no lines to carry: its blocks stay in bins.
                chosen[c] = cells[c].geometry.has_region() && cells[c].declaration.gives != Gives::FIELD_ONLY &&
                                    cells[c].rays.present()
                                ? 1
                                : 0;
            }
            r.products.make<std::vector<char>>(product::KEPT_CELLS, chosen, "frame");
            StageContext ctx{cells, r.scene(), r.operators(), carrier, r.products};
#ifdef BOLT_CUDA_DEPOSIT
            auto pending = stage_deposit(r.scene(), counts.order);
#endif
            for (std::size_t k = 0; k < order.before.size(); ++k) {
                const auto& stage = stages[order.before[k]];
                if (k == 0 && order.before.size() == 3 &&
                    concurrent_lamp(stage, stages[order.before[1]], stages[order.before[2]], ctx, r.costs, counts))
                    k += 2;
                else if (k + 1 < order.before.size() &&
                         read2::overlap(stage, stages[order.before[k + 1]], ctx, r.costs, counts, run_stage))
                    ++k;
                else
                    run_stage(stage, ctx, r.costs, counts);
            }
            // The loop.
            if (counts.on_begin) {
                counts.on_begin("loop");
            }
            const auto t0 = Clock::now();
            SolveStageTimes timing;
            const EntryRelation* relation = r.products.has(product::KEPT_RELATION)
                                                ? &r.products.get<EntryRelation>(product::KEPT_RELATION)
                                                : nullptr;
            // The lamp's incident light of the rows reaches the callbacks beside the right-hand side
            // (the solve copies it; it never holds the correction's source: the corrected solve is
            // given the same).
            SolveOptions solve_options = counts.solve;
            // What the frame's solves (the loop's and the correction's) share: made once from the
            // operators' structure (the copies of the options carry it).
            if (!solve_options.cache) {
                solve_options.cache = make_solve_cache();
            }
            std::vector<Colour> emission;
            std::vector<char> local;
            bind_solve_sources(r, counts, solve_options, emission, local);
            auto mark = timing.start;
            timing.charge(timing.bind, mark);
            FieldSolution solution =
                solve(cells, r.operators(), r.scene(), r.products.get<std::vector<Colour>>(product::S),
                      r.products.get<std::vector<Colour>>(product::LAID_IN), solve_options, relation);
            timing.charge(timing.solve, mark);
            ++timing.calls;
            // The fourth block: the lamp end's lines that went on unmixed (their crossings) join the
            // relation's (added to every solution the frame keeps: the corrected one too).
            Real lamp_crossings = 0.0;
            if (r.products.has(product::LAMP_CROSSINGS)) {
                for (const Colour& c : r.products.get<std::vector<Colour>>(product::LAMP_CROSSINGS)) {
                    lamp_crossings += (c.x + c.y + c.z) / 3.0;
                }
            }
            const Real relation_crossings = solution.block_rr;
            solution.block_rr += lamp_crossings;
            StageCost loop;
            loop.name = "loop";
            loop.seconds = seconds_since(t0);
            loop.rounds = solution.rounds;
            loop.multiply_adds_per_round = solution.t_count;
            {
                // One application of T by matrix: the cells' blocks (the chosen cells' KEPT
                // blocks left out), G, the transport (the hand-over and the table), and the
                // unknowns (u + H u, + b). Once beside the rounds: b = S + F laid_in (one
                // application of F), the in-field H u after the loop, the ledger's
                // application of the blocks; the coarse level's set-up (R T and the
                // factorisation of A_c, n_c^3 / 3 a channel) and its corrections.
                const OpCount unknowns = static_cast<OpCount>(r.scene().numbering.unknown_count);
                const OpCount nc = solution.coarse_unknowns;
                append_solve_work(loop, solution, unknowns);
                loop.stored = {{"coarse rows R T", solution.coarse_row_values},
                               {"factors of A_c", nc * nc},
                               {"u, xu and the in-field", 3 * unknowns}};
                if (relation && relation->paths) {
                    OpCount visits = 0;
                    for (const auto& path : *relation->paths)
                        visits += path.visits.size();
                    loop.stored.push_back({"path origins", static_cast<OpCount>(relation->paths->size())});
                    loop.stored.push_back({"path visit weights", visits});
                    loop.stored.push_back({"path entries, predecessors, histories and terminal flags", 4 * visits});
                }
                if (solution.projections) {
                    loop.multiply_adds_per_round =
                        solution.blocks_multiply_adds + unknowns + solution.projection_inputs + solution.ph_terms;
                    loop.stored.push_back(
                        {"response group and representative indices", unknowns + solution.representatives});
                    loop.stored.push_back({"projected transport weights", solution.ph_terms});
                }
                // The transport converted to a mode (DENSE, LOW_RANK) is held beside the
                // table the assembly row lists; the cells' blocks in the mode are the
                // builder row's.
                if (r.operators().mode.format != BlockFormat::SPARSE) {
                    loop.stored.insert(loop.stored.begin(),
                                       {"the transport in the mode (beside the table)", solution.transport_stored});
                }
            }
            loop.note = std::string("storage ") +
                        (r.operators().mode.format == BlockFormat::SPARSE  ? "sparse"
                         : r.operators().mode.format == BlockFormat::DENSE ? "dense"
                                                                           : "low rank") +
                        " for the cells' blocks and the transport, corrections " +
                        std::to_string(solution.corrections) + ", coarse unknowns " +
                        std::to_string(solution.coarse_unknowns);
            {
                // The four blocks of the definition, the flux through each at the solution and its share of
                // the four's sum: a block that is zero is seen at once.
                loop.note += ", " + blocks_text("blocks (flux)", solution);
                loop.note += ", " + ledger_text(solution.ledger);
            }
            loop.note += std::string(", structurally dark ") + std::to_string(solution.dark_entries) + " entries and " +
                         std::to_string(solution.dark_private) + " private unknowns";
            if (relation) {
                loop.note += ", " +
                             std::to_string(relation->by_lines.size() -
                                            static_cast<std::size_t>(std::count(relation->by_lines.begin(),
                                                                                relation->by_lines.end(), char(0)))) +
                             " cells by lines";
            }
            report_queries("loop");
            settle_cost(loop);
            const bool skip_correction = std::getenv("BOLT_SOLVE_NO_CORRECTION") &&
                                         std::strcmp(std::getenv("BOLT_SOLVE_NO_CORRECTION"), "1") == 0;
            const bool do_correction = counts.order > 0 && !skip_correction;
            StageCost correction;
            if (do_correction) {
                timing.print("loop");
                if (counts.on_begin) {
                    counts.on_begin("correction");
                }
                timing = SolveStageTimes{};
                // A rejected trial can return the original solve. Add the lamp's
                // crossings once, regardless of which solution is retained.
                solution.block_rr = relation_crossings;
                DepositPlan* plan = nullptr;
#ifdef BOLT_CUDA_DEPOSIT
                auto prepared = pending.valid() ? pending.get() : std::shared_ptr<DepositPlan>{};
                plan = prepared.get();
#endif
                solution = corrected_solution(
                    cells, r.operators(), r.scene(), r.products.get<std::vector<Colour>>(product::S),
                    r.products.get<std::vector<Colour>>(product::LAID_IN), solve_options, relation, std::move(solution),
                    counts.order, &correction, counts.retain_paths ? &r.accepted_slopes : nullptr, &timing, plan);
                solution.block_rr += lamp_crossings;
                {
                    // The four blocks at the solution the frame keeps (the corrected one).
                    correction.note += (correction.note.empty() ? "" : "; ") +
                                       blocks_text("blocks (flux) at the retained solution", solution);
                    correction.note += "; " + ledger_text(solution.ledger);
                }
                report_queries("correction");
                settle_cost(correction);
            }
            r.products.make<FieldSolution>(product::SOLUTION, std::move(solution), "loop");
            r.costs.push_back(loop);
            if (do_correction) {
                r.costs.push_back(correction);
            }
            timing.print(do_correction ? "correction" : "loop");
            for (const std::size_t i : order.after) {
                run_stage(stages[i], ctx, r.costs, counts);
            }
        }

    }  // namespace

    void bind_solve_sources(const FrameResult& r, const FrameCounts& counts, SolveOptions& solve_options,
                            std::vector<Colour>& emission, std::vector<char>& local) {
        const auto& cells = r.cells();
        const auto* relation =
            r.products.has(product::KEPT_RELATION) ? &r.products.get<EntryRelation>(product::KEPT_RELATION) : nullptr;
        if (counts.want_flight) {
            emission.resize(r.scene().numbering.unknown_count);
            local.resize(cells.size());
        }
        if (r.products.has(product::LAMP_INCIDENT)) {
            if (counts.want_flight && relation && relation->tagged && r.products.has(product::FIRST_EXIT) &&
                r.products.has(product::AFTER_FIRST) && r.products.has(product::SOURCE_CARRIERS) &&
                r.products.has(product::FIRST_BOUNDARY)) {
                const auto& tags = r.products.get<std::vector<SourceCarrier>>(product::SOURCE_CARRIERS);
                const auto& returned = r.products.get<std::vector<Colour>>(product::FIRST_EXIT);
                const auto& after = r.products.get<std::vector<Colour>>(product::AFTER_FIRST);
                const auto& boundary = r.products.get<std::vector<Colour>>(product::FIRST_BOUNDARY);
                if (returned.size() != emission.size() || after.size() != emission.size() ||
                    boundary.size() != emission.size() || tags.size() != cells.size())
                    throw std::logic_error("Flight: inconsistent lamp products");
                int receivers = 0;
                for (size_t c = 0; c < cells.size(); ++c) {
                    const auto& cell = cells[c];
                    const auto& light = cell.source;
                    const bool region = cell.geometry.has_region();
                    local[c] = !region || (cell.abilities.has(Ability::FLIGHT_PARTITION) && relation->chosen(c) &&
                                           !r.operators().built[c]);
                    if (light.present() &&
                        !(light.toward && (light.toward_complete || cell.abilities.has(Ability::EMPTY))))
                        local[c] = false;
                    if (carries_field(tags[c])) {
                        for (const auto& t : light.field) {
                            // IN and OUT source terms are already in the lamp's boundary and exit lanes.
                            if (t.set.kind == SetKind::IN || t.set.kind == SetKind::OUT)
                                continue;
                            if (t.set.kind != SetKind::PRIVATE)
                                throw std::logic_error("invalid Flight source set");
                            const int k = r.scene().numbering.private_first.at(c).at(t.set.index);
                            for (size_t i = 0; i < t.values.size(); ++i)
                                emission.at(k + i) = emission.at(k + i) + t.values[i];
                        }
                    }
                    receivers += region && local[c];
                }
                solve_options.flight_local = &local;
                solve_options.first_boundary = &boundary;
                solve_options.after_first = &after;
                solve_options.emit = &emission;
                solve_options.lamp_exit = &returned;
            }
            solve_options.incident = &r.products.get<std::vector<Colour>>(product::LAMP_INCIDENT);
        }
    }


    StageOrder order_stages(const std::vector<Stage>& stages) {
        std::map<std::string, std::size_t> maker;
        std::set<std::string> names;
        for (std::size_t i = 0; i < stages.size(); ++i) {
            const Stage& s = stages[i];
            if (s.name.empty() || !s.run) {
                refuse("stage " + std::to_string(i) + " has no name or no run");
            }
            if (!names.insert(s.name).second) {
                refuse("two stages are named '" + s.name + "'");
            }
            for (const std::string& made : s.makes) {
                if (made_by_frame(made)) {
                    refuse("stage '" + s.name + "' makes '" + made + "', which the frame makes");
                }
                const auto [it, fresh] = maker.emplace(made, i);
                if (!fresh) {
                    refuse("product '" + made + "' is made by stages '" + stages[it->second].name + "' and '" + s.name +
                           "'");
                }
            }
        }
        std::set<std::string> available = {product::CELLS,   product::SCENE,    product::OPERATORS,
                                           product::CARRIER, product::CHANNELS, product::KEPT_CELLS};
        StageOrder order;
        order.before = order_of(stages, When::BEFORE_LOOP, available, maker);
        for (const char* need : {product::S, product::LAID_IN}) {
            if (!available.count(need)) {
                refuse(std::string("the loop needs '") + need + "', which no stage before it makes");
            }
        }
        available.insert(product::SOLUTION);
        order.after = order_of(stages, When::AFTER_LOOP, available, maker);
        return order;
    }

    namespace {

        // The stages as given, with the relation's stage added when no stage makes it.
        std::vector<Stage> with_relation_stage(const std::vector<Stage>& stages, const FrameCounts& counts) {
            std::vector<Stage> all = stages;
            for (const Stage& s : stages) {
                for (const std::string& made : s.makes) {
                    if (made == product::KEPT_RELATION) {
                        return all;
                    }
                }
            }
            all.push_back(kept_relation_stage(frame_kept_counts(counts)));
            return all;
        }

    }  // namespace

    KeptCounts frame_kept_counts(const FrameCounts& counts) {
        KeptCounts lines;
        lines.l_p = counts.builder.l_p;
        lines.l_d = counts.builder.l_d;
        lines.max_events = counts.builder.max_events;
        lines.max_steps = 64 * counts.builder.max_events;
        lines.stream = counts.builder.stream + 2000;
        lines.share = counts.builder.share;
        lines.retain_paths = counts.retain_paths;
        lines.want_flight = counts.want_flight;
        return lines;
    }

    static FrameResult bind_stages(std::vector<UnifiedCell> cells, const FrameCounts& counts,
                                   frame_detail::ReadMaps* maps) {
        check_counts(counts);
        FrameResult r;
        std::vector<UnifiedCell>& bound =
            r.products.make<std::vector<UnifiedCell>>(product::CELLS, std::move(cells), "frame");
        if (counts.on_begin) {
            counts.on_begin("assembly");
        }
        auto t0 = Clock::now();
        // The scene is the registry's from here on (the channels refer to it, and it must not move).
        AssembledScene& scene = r.products.make<AssembledScene>(
            product::SCENE, assemble(bound, counts.handover_m, counts.table_s, counts.table_c, counts.retain_paths),
            "frame");
        r.costs.push_back(assembly_row(scene, seconds_since(t0)));
        report_queries("assembly");
        // The carrier and the channels need the cells' geometry and placement and the assembly's
        // entries only: made ONCE here, before the builder, which hands them to the landing rule,
        // and kept as the frame's products. Their row follows the builder's (the order of the table).
        const StageCost channels_row = make_carrier_and_channels(r, counts);
        if (counts.on_begin) {
            counts.on_begin("builder");
        }
        t0 = Clock::now();
        auto early = frame_detail::start_maps(maps, r.carrier(), scene, counts, r);
        const bool refined = early.valid();
        const auto build_start = Clock::now();
        Operators ops =
            prepare_operators(bound, scene, counts.builder, counts.storage, &r.products.get<Carrier>(product::CARRIER),
                              &r.products.get<Channels>(product::CHANNELS));
        const auto built = Clock::now();
        if (early.valid()) {
            early.get();
            using Ms = std::chrono::duration<double, std::milli>;
            std::printf("FRAME_MAPS count=%zu active_ms=%.3f builder_ms=%.3f launch_ms=%.3f join_ms=%.3f\n",
                        maps->ready.size(), 1000 * maps->seconds, Ms(built - build_start).count(),
                        Ms(build_start - t0).count(), Ms(Clock::now() - built).count());
            t0 += Clock::now() - built + (build_start - t0);
        }
        for (std::size_t c = 0; c < bound.size(); ++c) {
            UnifiedCell& cell = bound[c];
            // A cell with a field part and no ray part, or that gives the field part
            // only, has the framework's table ray part on the assembly's entries.
            if (cell.geometry.has_region() && (!cell.rays.present() || cell.declaration.gives == Gives::FIELD_ONLY)) {
                cell.rays = rays_from_field(cell, scene.cell_entries[c]);
            }
        }
        r.costs.push_back(builder_row(ops, seconds_since(t0)));
        report_queries("builder");
        r.costs.push_back(channels_row);
        if (!refined)
            r.emitter_report = refine_emitter_points(bound, counts.emitter);
        report_queries("emitter_points");
        r.products.make<Operators>(product::OPERATORS, std::move(ops), "frame");
        return r;
    }

    FrameResult bind_frame(std::vector<UnifiedCell> cells, const FrameCounts& counts) {
        return bind_stages(std::move(cells), counts, nullptr);
    }

    FrameResult run_frame(std::vector<UnifiedCell> cells, const FrameCounts& counts, const std::vector<Stage>& given) {
        check_counts(counts);
        std::vector<Stage> stages = with_relation_stage(given, counts);
        const StageOrder order = order_stages(stages);
        const auto t_all = Clock::now();
        frame_detail::ReadMaps* maps = nullptr;
        if (gpu_default_on("BOLT_FRAME_OVERLAP") && order.before.size() == 3 &&
            stages[order.before[0]].run.target_type() == lamp_end_stage({}).run.target_type() &&
            stages[order.before[2]].run.target_type() == kept_relation_stage({}).run.target_type())
            maps = stages[order.before[1]].run.target<frame_detail::ReadMaps>();
        FrameResult r = bind_stages(std::move(cells), counts, maps);
        run_from_bound(r, counts, stages, order);
        r.seconds = seconds_since(t_all);
        return r;
    }

    // The frame from cells, scene and operators already made, as far as the carrier and the channels: before any stage or solve.
    static FrameResult bind_given(std::vector<UnifiedCell> cells, AssembledScene scene, Operators operators,
                                  const FrameCounts& counts) {
        FrameResult r;
        const auto lap_begin = Clock::now();
        std::vector<UnifiedCell>& bound =
            r.products.make<std::vector<UnifiedCell>>(product::CELLS, std::move(cells), "frame");
        r.emitter_report = refine_emitter_points(bound, counts.emitter);
        report_queries("emitter_points");
        const double emitter_s = seconds_since(lap_begin);
        r.costs.push_back(assembly_row(scene, 0.0));
        r.costs.push_back(builder_row(operators, 0.0));
        // The carrier and the channels the caller's prepare_operators made for its landing rule
        // (Operators::carrier, ::channels) are the frame's own: they were made on the cells' and the
        // entries' buffers, which the moves keep, and only the objects changed place. Taken when
        // they stand on these cells and this scene, else the frame makes its own (run_from_bound).
        std::shared_ptr<Carrier> given_carrier = std::move(operators.carrier);
        std::shared_ptr<Channels> given_channels = std::move(operators.channels);
        r.products.make<AssembledScene>(product::SCENE, std::move(scene), "frame");
        r.products.make<Operators>(product::OPERATORS, std::move(operators), "frame");
        if (given_carrier && given_channels && given_carrier->stands_on(bound) &&
            given_channels->stands_on_entries(r.scene())) {
            Carrier& carrier = r.products.make<Carrier>(product::CARRIER, std::move(*given_carrier), "frame");
            Channels& channels = r.products.make<Channels>(product::CHANNELS, std::move(*given_channels), "frame");
            channels.rebind(carrier, r.scene());
            r.costs.push_back(channels_row_of(channels, 0.0));
        }
        const double given_s = seconds_since(lap_begin) - emitter_s;
        const bool made_here = !r.products.has(product::CARRIER);
        if (made_here) {
            r.costs.push_back(make_carrier_and_channels(r, counts));
        }
        // the laps of the binding (seconds): the emitter points, the carrier and channels the front end gave (taken over), those made here
        std::printf("BIND_LAPS emitter_points=%.3f given_taken_over=%.3f made_here=%.3f (%s)\n", emitter_s, given_s,
                    seconds_since(lap_begin) - emitter_s - given_s, made_here ? "made here" : "given");
        std::fflush(stdout);
        return r;
    }

    FrameResult bind_frame_bound(std::vector<UnifiedCell> cells, AssembledScene scene, Operators operators,
                                 const FrameCounts& counts) {
        return bind_given(std::move(cells), std::move(scene), std::move(operators), counts);
    }

    FrameResult run_frame_bound(std::vector<UnifiedCell> cells, AssembledScene scene, Operators operators,
                                const FrameCounts& counts, const std::vector<Stage>& given) {
        const std::vector<Stage> stages = with_relation_stage(given, counts);
        const StageOrder order = order_stages(stages);
        const auto t_all = Clock::now();
        FrameResult r = bind_given(std::move(cells), std::move(scene), std::move(operators), counts);
        run_from_bound(r, counts, stages, order);
        r.seconds = seconds_since(t_all);
        return r;
    }

    std::vector<Stage> standard_stages(const LampCounts& lamp) {
        return {lamp_end_stage(lamp), read_maps_stage(lamp), differences_stage()};
    }

}  // namespace bolt
