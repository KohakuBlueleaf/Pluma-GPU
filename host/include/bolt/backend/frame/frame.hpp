// The back end's frame and its one entry (docs/implementation.md 6, the frame): unified
// cells and the counts to the solved field, with every other operation of the back end a
// stage that runs once before the loop or once after it.
//
//   assemble -> the carrier and the channels (once: they need the cells' geometry and
//   placement and the assembly's entries only) -> bind (prepare_operators, which hands them to
//   the landing rule; a cell that gives the field part only gets the framework's table ray part)
//   -> the stages once BEFORE the loop, in the order their needs give
//   -> THE LOOP (the solve, with the cells' own BEFORE_SOLVE and AFTER_SOLVE callbacks in
//      the same two places)
//   -> the stages once AFTER the loop -> the result.
//
// The read stays its own call on the result (several cameras and several e read one
// solve). This area may include every stage; no stage includes it.
#pragma once

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/frame/stage.hpp"
#include "bolt/backend/lamp/emitter_points.hpp"
#include "bolt/backend/solve/solve.hpp"

namespace bolt {

    // The counts of the run, none with a default: the assembly's lattices (the hand-over's m,
    // the empty space's table q and s), the framework's builder's counts, the solve's options
    // and the refinements of the faces' grids (as for assemble). The solve is the definition's:
    // a shared part has one set of pieces, and the light of every cell with a region and a
    // ray part that leaves the cell unmixed goes by lines to the first field-law line (the
    // entry relation G, relation.hpp), made with the builder's l_p and l_d, its max_events (the
    // walks' events), 64 times that for the segments and its stream plus 2000.
    struct FrameCounts {
        bool want_flight = false;
        int handover_m = 0, table_s = 0;
        // The empty space's table's tolerance c (relative to the receiving piece; assemble.hpp).
        Real table_c = EMPTY_TABLE_C_DEFAULT;
        FieldBuildCounts builder;
        // The storage of the cells' IN -> OUT blocks in the operators (prepare_operators).
        StorageMode storage;
        SolveOptions solve;
        // The number of first-moment corrections after the first solve (correction.hpp): 0 none
        // (the first-order field), else that many solves added, each with the cells' correction
        // as its source.
        int order = 0;
        bool retain_paths = false;
        // The count of the points of the emitting pieces (emitter_points.hpp), set before the stages
        // from what each piece's own pilot raster sees.
        EmitterPointCounts emitter;
        // Called with the name of each step of the frame as it begins (assembly, builder, each
        // stage, loop): a run that does not finish can be placed. Empty: none.
        std::function<void(const std::string&)> on_begin;
    };

    // What the frame returns: the registry (cells, scene, operators, carrier, solution and
    // what the stages made) and the cost of each stage, in the order they ran.
    struct FrameResult {
        Products products;
        OutSlopes accepted_slopes;  // Empty if no vacuum correction retained or not requested.
        std::vector<StageCost> costs;
        Real seconds = 0.0;
        // What the count of the emitting pieces' points came to (emitter_points.hpp).
        EmitterPointReport emitter_report;

        std::vector<UnifiedCell>& cells() { return products.get<std::vector<UnifiedCell>>(product::CELLS); }
        const std::vector<UnifiedCell>& cells() const { return products.get<std::vector<UnifiedCell>>(product::CELLS); }
        const AssembledScene& scene() const { return products.get<AssembledScene>(product::SCENE); }
        const Operators& operators() const { return products.get<Operators>(product::OPERATORS); }
        const Carrier& carrier() const { return products.get<Carrier>(product::CARRIER); }
        FieldSolution& solution() { return products.get<FieldSolution>(product::SOLUTION); }
        const FieldSolution& solution() const { return products.get<FieldSolution>(product::SOLUTION); }
    };

    // Keep both scratch vectors alive through the initial solve and every correction.
    void bind_solve_sources(const FrameResult& r, const FrameCounts& counts, SolveOptions& solve_options,
                            std::vector<Colour>& emission, std::vector<char>& local);

    // The order the stages run in: indices into the list, the stages before the loop and
    // the stages after it, each in an order their needs allow (the list's order where
    // they allow it).
    struct StageOrder {
        std::vector<std::size_t> before, after;
    };

    // Orders the stages and refuses, by name and before anything runs: a stage with no
    // name or no run, two stages of one name, a product made by two stages or by a stage
    // and the frame, a need that nobody makes, a need that is made only after the
    // stage's turn (a stage before the loop that needs the solution or a product of a
    // stage after it), stages that need each other, and a loop with no stage that makes
    // product::S and product::LAID_IN. std::invalid_argument.
    StageOrder order_stages(const std::vector<Stage>& stages);

    // The frame from unified cells: assemble, bind, the carrier, the stages, the loop,
    // the stages. `cells` are bound (to one assembly's entries) and moved into the result.
    // Counts below 1 for the lattices throw std::invalid_argument.
    FrameResult run_frame(std::vector<UnifiedCell> cells, const FrameCounts& counts, const std::vector<Stage>& stages);

    // The same live bindings as run_frame, stopping before any stage or solve. For
    // stage replay: opaque cell callbacks have to be rebound in this process.
    FrameResult bind_frame(std::vector<UnifiedCell> cells, const FrameCounts& counts);
    KeptCounts frame_kept_counts(const FrameCounts& counts);

    // The same from cells already bound (the arrangements' bind(), a host that assembles
    // itself): the scene and the operators are taken as they are (the cells must be the
    // ones they were made from, bound to their entries, with the ray parts they are to
    // have), and only the carrier, the stages and the loop run. The assembly's and the
    // builder's rows of the cost table carry the counts of what was given, with no time.
    FrameResult run_frame_bound(std::vector<UnifiedCell> cells, AssembledScene scene, Operators operators,
                                const FrameCounts& counts, const std::vector<Stage>& stages);
    // The same, stopping before any stage or solve, as bind_frame does (stage replay: a program that runs the stages itself).
    FrameResult bind_frame_bound(std::vector<UnifiedCell> cells, AssembledScene scene, Operators operators,
                                 const FrameCounts& counts);

    // The standard stages: the lamp end and the differences, in the order they run.
    std::vector<Stage> standard_stages(const LampCounts& lamp);

}  // namespace bolt
