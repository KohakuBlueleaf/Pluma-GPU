// The field iteration of the solve on an NVIDIA GPU (CUDA), in single precision: the plain
// round u' = F (u + H u) + b of solve=standard with its coarse correction, and the projected
// round x' = P D (b + F R x) of solve=compressed with its fine certificate. The matrices are
// handed over flat (CSR by destination row; a colour is three floats) and stay resident on
// the device across solves of one frame. Built only with -DBOLT_WITH_CUDA_SOLVE=ON.
#pragma once

#include "bolt/backend/solve/device_relation.hpp"
#include "bolt/backend/solve/loop_layout.hpp"
#include "bolt/backend/solve/field_moments.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace bolt::cuda {
    struct MixedGroupInput;

    // For read_scene measurements only. Destroys the current device context.
    // Requires exclusive use of CUDA in this process and all Solvers destroyed.
    void reset_for_solve_repeat();

    // A CSR matrix on the host: `start` rows + 1 places; `vals` width values a non-zero
    // (3: a colour, 1: a scalar).
    struct HostCsr {
        int rows = 0;
        std::vector<std::int64_t> start;
        std::vector<int> cols;
        std::vector<float> vals;
    };

    // Borrow the large RGB arrays of B or G until the merged upload completes.
    struct RelationView {
        int rows = 0;
        std::vector<std::int64_t> start;
        const int* cols = nullptr;
        const float* vals = nullptr;
    };

    // Pack the scalar terms on the CPU. The original int32 row starts must outlive the upload.
    struct PackedScalar {
        struct alignas(8) Term {
            float w;
            int col;
        };
        const std::vector<int>& start;
        std::unique_ptr<Term[]> terms;
        int max_row = 0;
        int rows() const { return start.empty() ? 0 : static_cast<int>(start.size() - 1); }
        PackedScalar(const std::vector<int>& starts, const std::vector<int>& cols, const std::vector<float>& vals);
    };

    // Frame-only streaming input. B is in triplet order, with the unique final
    // F offset computed on the host. G and H borrow their original int32 CSR.
    struct IndexedTerm {
        float r, g, b;
        int col, dest;
    };
    struct ScalarView {
        const std::vector<int>& start;
        const std::vector<int>& cols;
        const std::vector<float>& vals;
    };
    struct TripletView {
        const std::vector<int>& rows;
        const std::vector<int>& cols;
        const std::vector<float>& vals;
    };
    struct StagedMoments;
    std::shared_ptr<StagedMoments> stage_moments(const MomentPlan& plan, int device);
    int moment_device();
    // Stable CSR by logical destination. The high column bit tags
    // coefficients which still need the kept exit scale.
    struct WireRgb {
        unsigned short r, g, b, lo, hi;
    };
    struct WireCsr {
        const char* data = nullptr;
        size_t bytes = 0;
    };
    struct StagedH;
    std::shared_ptr<StagedH> stage_h(int entries, TripletView a, TripletView b, WireCsr wire = {});
    struct ExitTerm {
        int ordinal, last;
        float r, g, b, scale;
    };
    // Borrowed cell-local triplets. Null maps denote contiguous private sets.
    struct RawBlock {
        int size;
        const int *rows, *cols;
        const float* rgb;
        const std::vector<int>*out, *in;
        int row_base, col_base;
        bool scale;
    };
    struct StreamInput {
        const std::vector<int>& b_start;
        // Empty G has null pointers. Otherwise g_start has n+1 entries.
        const int* g_start;
        const int* g_cols;
        const float* g_vals;
        // Fill [begin,end) into dst[0,end-begin), using F's final row starts.
        std::function<void(int begin, int end, const int* starts, IndexedTerm* dst)> pack_b;
        std::size_t h_terms;  // budget staging before H is ready
        // Join transport construction when H is first needed.
        std::function<ScalarView()> get_h;
    };
    struct StreamStats {
        double alloc = 0, pin = 0, pack_b = 0, pack_g = 0, pack_h = 0, wait_h = 0;
        double wait_slot = 0, submit = 0, drain = 0, bins = 0;
        int slots = 0;
        std::size_t chunks = 0;
        std::size_t pin_bytes = 0;
    };

    // The coarse level of the standard solve: R T (rows coarse unknowns, colour values), the
    // members of each coarse unknown (CSR) and each unknown's share.
    struct HostCoarse {
        HostCsr rt;
        std::vector<int> group_start, group_members;
        std::vector<float> share;
        // rt.start empty: the rows (R T, the groups) held are kept, the shares and factors replaced.
        // A_c's factors a channel (row-major LU, nc x nc) and, a channel, the gather that applies
        // its row interchanges (b'[k] = b[perm[k]]). Empty: solved on the host by CoarseSolve.
        std::vector<float> lu[3];
        std::vector<int> perm[3];
    };

    // The compressed basis: the representative of each reduced unknown, the members P sums
    // (CSR by reduced unknown, in increasing fine index) and P H (scalar CSR by reduced unknown).
    struct HostBasis {
        std::vector<int> representative;
        std::vector<int> member_start, members;
        HostCsr ph;
    };

    // Solves A_c e = r in place, a channel (r holds nc values of the channel ch).
    using CoarseSolve = void (*)(void* context, int ch, float* r, int nc);

    struct LoopStats {
        int rounds = 0, corrections = 0, certificates = 0, applications = 0;
        double last_change = 0.0;
        double ms_upload = 0.0, ms_loop = 0.0;
        // 0: converged; 1: not converged in max_rounds; 2: a nonfinite iterate.
        int status = 0;
        int failed_round = 0;
        int ordered_rechecks = 0;
    };

    class Solver {
    public:
        // Keep the same CUDA device current for construction, all calls and destruction.
        Solver();
        ~Solver();
        Solver(const Solver&) = delete;
        Solver& operator=(const Solver&) = delete;

        // The fine operators: F = B + G (each n x n or fewer rows, colour) and H (rows <= n,
        // scalar). Replaces what was held.
        void upload(int n, const HostCsr& b, const HostCsr& g, const HostCsr& h, double* ms);
        void upload_merged(int n, const HostCsr& b, const RelationView& g, const HostCsr& h, double* ms);
        void upload_merged(int n, const HostCsr& b, const RelationView& g, const PackedScalar& h, double* ms);
        // When available, use the caller's thread team for each pinned chunk. Run the
        // function once for each index [0, parts) and join before returning.
        using PackTeam = void (*)(int parts, const std::function<void(int)>&);
        void upload_merged(int n, const RelationView& b, const RelationView& g, const PackedScalar& h, double* ms,
                           PackTeam team = nullptr);
        // On a fresh solver. Reuses its iteration vectors as device scratch.
        void stage_b(int n, int bn, const std::vector<RawBlock>& blocks, WireCsr wire = {},
                     const MixedGroupInput* mixed = nullptr);
        int staged_b_terms() const;
        bool has_mixed_groups() const;
        void upload_target(const DeviceRelation&, StagedH&);
        void commit_target(const DeviceRelation&);
        void upload_raw(int n, int bn, const std::vector<RawBlock>& blocks, const std::vector<float>* scale,
                        const int* gs, const int* gc, const float* gv, const DeviceRelation* resident_g,
                        const std::function<ScalarView()>& get_h, StagedH* staged = nullptr,
                        bool pending_count = false);
        StreamStats upload_streamed(const StreamInput& input, PackTeam team);
        // In dump mode only, verify actual device contents against the legacy CSR.
        void check_streamed(const RelationView& b, const RelationView& g, const ScalarView& h) const;
        // y = B x (+ G x with `with_g`), 3n floats each.
        void preallocate_staging();
        // Host-order observation products. G writes only private rows.
        void ordered(const float* x, float* y, bool transport, bool private_g);
        // After ordered H, x still holds u and u1 holds H u. Keep private
        // landing in u0 until read_landing, across the ledger's B-only apply.
        void begin_landing();
        // The two borrowed arrays contain {int in, out; float r, g, b}.
        void prepare_flight(const std::vector<char>& in, const void* exits, std::size_t ne, const void* incidents,
                            std::size_t ni);
        bool flight(const float* initial, const float* send, const float* emit, const float* delta,
                    const float* out_delta, bool boundary, int limit, int& rounds, float* flight, float* input,
                    float* exits, float* incident, bool chain);
        void read_landing(float* y);
        bool current_device() const;
        void set_exits(const std::vector<int>& offsets, const std::vector<ExitTerm>& terms);
        void trace_xu(const float* x, float* y);
        // Input to the deposit is float4[n], output is float3[entries], all on the solver stream.
        using Deposit = std::function<const void*(const void*, void*, int)>;
        void bind_moments(const MomentPlan& plan);
        void bind_moments(StagedMoments& staged);
        float field(const float* source, const float* laid, int rounds, int correction_rounds, bool warm,
                    const Deposit& deposit, const std::vector<char>& sides,
                    const resident::LoopLayout* layout = nullptr, CUevent_st* first_application = nullptr,
                    CUevent_st* first_rhs = nullptr);
        // Valid after field_drift has observed the device decision.
        bool rejected_correction() const;
        // Faithful field solve (BOLT_FIELD_STOP in the scope program): plain rounds to the CPU's stopping rule (the
        // relative change of the worst channel at most `stop`, at most `max_rounds`) in place of a fixed count, and up
        // to `order` corrections, each decided as the CPU decides it. stop = 0: the fixed counts, one correction.
        void set_faithful(float stop, int max_rounds, int order);
        // The most the solvers' own buffers have held at once, in bytes (all solvers of the process).
        static std::size_t peak_buffer_bytes();
        // Diagnostic only. Read the first candidate captured before rollback.
        void read_trial(float* initial, float* source, float* raw, float* xu, float* adjusted);
        // Replay diagnostic on the internal RGB field including IN lanes.
        double field_drift(bool save_reference);
        void read_field(float* result, float* corrected_laid);
        void dark_mask(const float* rhs, const float* laid, int entries, char* mask, long long counts[3]);
        void apply(const float* x, float* y, bool with_g, double* ms);
        void upload_coarse(const HostCoarse& c, double* ms);
        void upload_basis(const HostBasis& p, double* ms);
        int unknowns() const;

        // solve=standard: from `initial` (3n floats, or null: b) until the worst channel's
        // sum |u' - u| / sum |u'| <= stop. With a coarse level held, `coarse_solve` solves A_c.
        void standard(const float* b, const float* initial, float stop, int max_rounds, bool coarse,
                      CoarseSolve coarse_solve, void* context, float* u_out, LoopStats* stats, int fine_rounds = 0);
        // solve=compressed: from x = P D initial (or P b); the fine residual relative(F (u + H u) + b, u)
        // is certified once the reduced change is <= stop (or at max_rounds), and the loop ends when
        // that residual is <= stop (response.hpp's iterate()).
        void compressed(const float* b, const float* initial, float stop, int max_rounds, float* u_out,
                        LoopStats* stats);

    private:
        struct Impl;
        Impl* impl_;
    };

}  // namespace bolt::cuda
