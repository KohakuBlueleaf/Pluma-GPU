// The OptiX side of the walk on the host: the context, one acceleration structure of all the scene's pieces in world space, the pipeline of
// programs/walk.cu and its launches.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <optix.h>

#include "src/read/bcu/loader.hpp"
#include "src/read/programs/params.cuh"
#include "src/read/host/line_stats.hpp"

namespace bcu {

    class WalkPipeline {
    public:
        // Creates the context on the current device and builds the pipeline from the PTX file.
        explicit WalkPipeline(const std::string& ptx_path);
        ~WalkPipeline();
        WalkPipeline(const WalkPipeline&) = delete;
        WalkPipeline& operator=(const WalkPipeline&) = delete;

        // One acceleration structure of all the pieces with a plane in world space; the scene's gas_* say which piece each primitive is. Returns its handle
        // (WalkParams::world).
        OptixTraversableHandle build_world(const DeviceContainer& c, SceneView* scene, std::uint64_t* bytes);
        // The laps of the last build_world in seconds (the host's clock between the calls that already wait for the card): what it read, the flags, the corners, the sizes, the build.
        const std::vector<std::pair<std::string, float>>& build_laps() const { return build_laps_; }
        int build_pieces() const { return build_pieces_; }  // (the pieces of the container, and of them the triangles of the structure)
        int build_triangles() const { return build_triangles_; }

        // The pipeline's stack sizes (bytes a thread: direct-callable stateless and stateful, continuation), set from the programs' own.
        struct StackSizes {
            unsigned int direct_stateless, direct_stateful, continuation;
        };
        StackSizes stack_sizes() const { return stack_; }

        // Launches `count` lines with the parameters (copied to the device first).
        void launch(const WalkParams& params, int count, cudaStream_t stream);

        // Launches `count` threads of the walk of the last lines (programs/walk.cu __raygen__tail): each walks a path of the pool and what it gives on, until its bound.
        void launch_tail(const WalkParams& params, int count, cudaStream_t stream);

        // Launches one line a pixel of params.first_hits: the closest piece each meets and its distance (programs/walk.cu __raygen__first_hits).
        void launch_first_hits(const WalkParams& params, cudaStream_t stream);

        // Launches `count` segments of params.segments: the share of the light that gets through each (programs/transmittance.cuh).
        void launch_transmittance(const WalkParams& params, int count, cudaStream_t stream);

        // Launches the draws of the sky's broad part (params.sky, programs/sky.cuh): `count` threads from params.sky.first, the bits of their visibility written.
        void launch_sky(const WalkParams& params, int count, cudaStream_t stream);

        // Counting build: what the lines did (src/host/line_stats.hpp), printed with `report_lines`.
        LineStats& line_stats() { return line_stats_; }

    private:
        enum Raygen : int { RAYGEN_WALK = 0, RAYGEN_TRANSMITTANCE, RAYGEN_FIRST_HITS, RAYGEN_SKY, RAYGEN_TAIL, RAYGENS };
        LineStats line_stats_;
        void run(int raygen, const WalkParams& given, int count, cudaStream_t stream);
        OptixDeviceContext context_ = nullptr;
        OptixModule module_ = nullptr;
        static constexpr int GROUPS = RAYGENS + 4;  // the raygens, two misses, two hit groups (the shader binding table's order)
        OptixProgramGroup groups_[GROUPS] = {};
        OptixPipeline pipeline_ = nullptr;
        StackSizes stack_ = {};
        OptixShaderBindingTable sbt_ = {};
        void* records_ = nullptr;
        // The launch parameters: a few copies on the device, each kept with the bytes it holds, so a launch whose parameters are the same as before (the
        // frame's waves) copies nothing.
        static constexpr int PARAM_SLOTS = 4;
        void* params_[PARAM_SLOTS] = {};
        std::vector<unsigned char> cached_[PARAM_SLOTS];
        int next_slot_ = 0;
        CUdeviceptr upload(const WalkParams& params, cudaStream_t stream);
        std::vector<void*> structures_;
        std::vector<std::pair<std::string, float>> build_laps_;
        int build_pieces_ = 0, build_triangles_ = 0;
        int* rows_ = nullptr;    // the piece row of each primitive
        int* planes_ = nullptr;  // and its plane
        int partial_first_ = 0;
    };

}  // namespace bcu
