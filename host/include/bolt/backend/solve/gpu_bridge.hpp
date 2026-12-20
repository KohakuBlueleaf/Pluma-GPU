// The solve's loop on the GPU (cuda_solver.hpp): the cells' blocks and G flattened into one
// CSR by destination unknown, H as given, the coarse level's rows and the compressed basis,
// held on the device for the frame by a Context (owned by the frame's SolveCache). Chosen by the environment:
// BOLT_GPU_SOLVE=1 runs the loop on the GPU; BOLT_GPU_SOLVE_CHECK=1 also runs the CPU loop and prints the difference.
#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "bolt/backend/solve/coarse.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "bolt/backend/solve/solution.hpp"
#include "bolt/backend/solve/solve.hpp"
#include "bolt/backend/solve/transport.hpp"

namespace bolt {
    class SceneImage;
}
namespace bolt::cuda {
    class Solver;
}

namespace bolt::response {
    struct Feedback;
}

namespace bolt::gpu {

    // What the device holds for the solves of one frame (gpu_bridge.cpp): F, G and H of one set of
    // operators, the coarse level last uploaded and the compressed basis. Made empty; filled by the
    // first call that needs it, and only once an upload has succeeded. Belongs to one frame's
    // operators, scene, relation and transport: a new frame makes a new one.
    struct Context;
    std::shared_ptr<Context> make_context();
    // The scene triplets must remain immutable until stream_operators consumes H.
    void prepare_operators(Context&, SceneImage&, const Operators&, const AssembledScene&, const std::vector<char>&);
    void stage_b(Context&, const Operators&, const AssembledScene&, const std::vector<char>& chosen);
    bool stage_h(Context& context, const AssembledScene& scene);
    void stage_target(Context&, std::shared_ptr<const DeviceRelation>, const std::vector<char>& by_lines);
    cuda::Solver& bound_solver(Context& context);

    // Whether the build has the GPU loop and the environment asks for it; and the check.
    bool enabled();
    bool inside_enabled();
    bool resident_post();
    bool flight_chain();
    void prepare_flight(Context& context, const EntryNumbering& num, const EntryRelation& relation);
    bool reuse_flight_inputs(const Context& context, const SolveOptions& options);
    bool flight(Context& context, const SolveOptions& options, const std::vector<Colour>& frontier,
                const std::vector<Colour>& send, int& rounds, std::vector<Colour>& incoming, std::vector<Colour>& input,
                std::vector<Colour>& exits, std::vector<Colour>& incident);
    void begin_landing(Context& context);
    void read_landing(Context& context, std::vector<Colour>& y);
    enum class Product { Transport, Exits, PrivateG };
    void ordered(Context& context, Product product, const std::vector<Colour>& x, std::vector<Colour>& y);
    // Keep the token until run_frame returns. An unused warmup joins at scope exit.
    std::shared_ptr<void> warm_frame();
    void dark_mask(Context& context, const std::vector<Colour>& rhs, const std::vector<Colour>& laid, int entries,
                   FieldSolution& result);
    bool check_against_cpu();

    // Optional first upload. The caller can build H in parallel and joins
    // it through get_transport. CUDA stays on the device-selecting thread.
    bool stream_upload_enabled();
    void stream_operators(Context& context, const Operators& ops, const AssembledScene& scene,
                          const EntryRelation* relation, const std::function<const Transport&()>& get_transport,
                          bool mixed_field = false);

    // y = F x (apply, with G) or the blocks alone (apply_blocks, without G) on the GPU, F as the
    // loop holds it. False (y untouched) where the GPU does not hold these operators.
    bool apply(Context& context, const Operators& ops, const AssembledScene& scene, const EntryRelation* relation,
               const Transport& transport, const std::vector<Colour>& x, bool with_relation, std::vector<Colour>& y);

    // The plain rounds (with the coarse correction when `coarse`) on the GPU, from `initial` or b.
    // Returns false (and leaves u) where the operators hold a block the GPU does not apply; throws
    // as the CPU loop does on a nonfinite iterate or no convergence.
    bool standard(Context& context, const Operators& ops, const AssembledScene& scene, const EntryRelation* relation,
                  const Transport& transport, const CoarseLevel* coarse, const SolveOptions& options,
                  const std::vector<Colour>& b, Real stop, FieldSolution& fs, std::vector<Colour>& u,
                  int fine_rounds = 0);

    struct CompressedStats {
        double pack_ms = 0, upload_ms = 0;
        int ordered_rechecks = 0;
    };

    // The compressed iteration (response.hpp) on the GPU with the basis of `feedback` (made from these
    // operators and H, and alive while the context is); the same contract.
    bool compressed(Context& context, const Operators& ops, const AssembledScene& scene, const EntryRelation* relation,
                    const Transport& transport, const response::Feedback& feedback, const SolveOptions& options,
                    const std::vector<Colour>& b, Real stop, FieldSolution& fs, std::vector<Colour>& u,
                    CompressedStats& stats);

    // Prints the per-channel relative L1 and the largest absolute difference of a against ref.
    void report_difference(const char* what, const std::vector<Colour>& a, const std::vector<Colour>& ref);

}  // namespace bolt::gpu
