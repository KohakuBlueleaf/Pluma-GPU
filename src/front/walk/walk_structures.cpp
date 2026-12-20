// The structures the device walks trace against (walk_structures.hpp): the cells' triangles taken from their regions'
// pieces, one acceleration structure a cell built and compacted, the walks' pipeline (walk_programs.cu), and
// the launch.
#include "bolt/frontend/triangles/optix/walk/walk_structures.hpp"

#include <cuda_runtime.h>
#include <optix.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>

#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../device_memory.hpp"
#include "../optix_context.hpp"
#include "../own/kept_pieces.hpp"
#include "walk_arrays.hpp"

namespace bolt {

    namespace {

        void check_optix(OptixResult r, const std::string& what) {
            if (r != OPTIX_SUCCESS) {
                throw std::runtime_error("walk_structures: " + what + ": " + optixGetErrorName(r));
            }
        }

        std::string read_file(const std::string& path) {
            std::ifstream in(path, std::ios::binary);
            if (!in) {
                throw std::runtime_error("walk_structures: cannot read the module " + path);
            }
            std::ostringstream s;
            s << in.rdbuf();
            return s.str();
        }

        // The registers a thread of the walks' programs holds at most (fixed, so the threads an SM holds at once are
        // known: resident_threads).
        constexpr int WALK_REGISTERS = 128;

        struct Record {
            alignas(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
        };

        std::size_t aligned(std::size_t bytes) {
            return (bytes + OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT - 1) / OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT *
                   OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT;
        }

    }  // namespace

    namespace {

        namespace dw = device_walk;
        using dw::check;
        using dw::DeviceBlock;

        // A launch's parameters' block, a multiple of 256 bytes (the device's alignment of an allocation).
        constexpr std::size_t PARAMS_STRIDE = (sizeof(dw::WalkParams) + 255) / 256 * 256;

        // The walks' pipeline: its raygen, the miss, the hit group of the closest hit and the skipped planes'
        // any-hit (optix_trace.cuh), the shader binding table's records and the device's block of a launch's
        // parameters.
        struct Program {
            OptixModule module = nullptr;
            OptixProgramGroup raygen = nullptr, miss = nullptr, hit = nullptr;
            OptixPipeline pipeline = nullptr;
            OptixShaderBindingTable sbt{};
            DeviceBlock records, params;
            unsigned raygen_stack = 0, continuation_stack = 0;

            Program() = default;
            Program(const Program&) = delete;
            Program& operator=(const Program&) = delete;
            ~Program() {
                if (pipeline) {
                    optixPipelineDestroy(pipeline);
                }
                for (OptixProgramGroup g : {raygen, miss, hit}) {
                    if (g) {
                        optixProgramGroupDestroy(g);
                    }
                }
                if (module) {
                    optixModuleDestroy(module);
                }
            }
        };

    }  // namespace

    struct WalkPipeline::Impl {
        std::shared_ptr<OptixDeviceContext_t> held;
        OptixDeviceContext context = nullptr;
        Real ms = 0;
        std::unique_ptr<Program> walk;
    };

    struct WalkStructures::Impl {
        const WalkPipeline::Impl* pipeline = nullptr;
        DeviceBlock gas, handles;
        std::vector<std::size_t> pieces;
        Real ms = 0;
    };

    namespace {

        // The pipeline of the module at `ptx` (its raygen `raygen`, WALK_SLOTS blocks of launch parameters), its stack
        // sizes those of one level of trace.
        std::unique_ptr<Program> make_program(OptixDeviceContext context, const char* ptx_path, const char* raygen) {
            auto pr = std::make_unique<Program>();
            Program& p = *pr;
            OptixModuleCompileOptions module_options{};
            module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
            module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
            module_options.maxRegisterCount = WALK_REGISTERS;
            OptixPipelineCompileOptions pipeline_options{};
            pipeline_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
            pipeline_options.numPayloadValues = 5;
            pipeline_options.numAttributeValues = 2;
            pipeline_options.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
            pipeline_options.pipelineLaunchParamsVariableName = "params";
            pipeline_options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
            const std::string ptx = read_file(ptx_path);
            char log[4096];
            std::size_t log_size = sizeof log;
            check_optix(optixModuleCreate(context, &module_options, &pipeline_options, ptx.c_str(), ptx.size(), log,
                                          &log_size, &p.module),
                        std::string("optixModuleCreate: ") + log);
            OptixProgramGroupOptions group_options{};
            const auto make_group = [&](const OptixProgramGroupDesc& desc, OptixProgramGroup* out) {
                log_size = sizeof log;
                check_optix(optixProgramGroupCreate(context, &desc, 1, &group_options, log, &log_size, out),
                            std::string("optixProgramGroupCreate: ") + log);
            };
            OptixProgramGroupDesc desc{};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
            desc.raygen.module = p.module;
            desc.raygen.entryFunctionName = raygen;
            make_group(desc, &p.raygen);
            desc = {};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
            desc.miss.module = p.module;
            desc.miss.entryFunctionName = "__miss__none";
            make_group(desc, &p.miss);
            desc = {};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
            desc.hitgroup.moduleCH = p.module;
            desc.hitgroup.entryFunctionNameCH = "__closesthit__nearest";
            desc.hitgroup.moduleAH = p.module;
            desc.hitgroup.entryFunctionNameAH = "__anyhit__skip_planes";
            make_group(desc, &p.hit);
            OptixProgramGroup groups[3] = {p.raygen, p.miss, p.hit};
            OptixPipelineLinkOptions link{};
            link.maxTraceDepth = 1;
            log_size = sizeof log;
            check_optix(optixPipelineCreate(context, &pipeline_options, &link, groups, 3, log, &log_size, &p.pipeline),
                        std::string("optixPipelineCreate: ") + log);
            // The stacks: the raygen's continuation stack (its values live across a trace, its local arrays) and
            // the hit programs' of one trace; no direct or continuation callables.
            OptixStackSizes stack{};
            for (OptixProgramGroup g : groups) {
                check_optix(optixUtilAccumulateStackSizes(g, &stack, p.pipeline), "optixUtilAccumulateStackSizes");
            }
            unsigned dc_traversal = 0, dc_state = 0, continuation = 0;
            check_optix(optixUtilComputeStackSizes(&stack, 1, 0, 0, &dc_traversal, &dc_state, &continuation),
                        "optixUtilComputeStackSizes");
            check_optix(optixPipelineSetStackSize(p.pipeline, dc_traversal, dc_state, continuation, 1),
                        "optixPipelineSetStackSize");
            p.raygen_stack = stack.cssRG;
            p.continuation_stack = continuation;
            Record rg, ms, hg;
            check_optix(optixSbtRecordPackHeader(p.raygen, &rg), "pack raygen");
            check_optix(optixSbtRecordPackHeader(p.miss, &ms), "pack miss");
            check_optix(optixSbtRecordPackHeader(p.hit, &hg), "pack hit");
            const std::size_t record = sizeof(Record);
            p.records.allocate(3 * record);
            check(cudaMemcpy(p.records.data, &rg, record, cudaMemcpyHostToDevice), "copy to the device");
            check(cudaMemcpy(p.records.data + record, &ms, record, cudaMemcpyHostToDevice), "copy to the device");
            check(cudaMemcpy(p.records.data + 2 * record, &hg, record, cudaMemcpyHostToDevice), "copy to the device");
            p.sbt.raygenRecord = reinterpret_cast<CUdeviceptr>(p.records.data);
            p.sbt.missRecordBase = reinterpret_cast<CUdeviceptr>(p.records.data + record);
            p.sbt.missRecordStrideInBytes = static_cast<unsigned>(record);
            p.sbt.missRecordCount = 1;
            p.sbt.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(p.records.data + 2 * record);
            p.sbt.hitgroupRecordStrideInBytes = static_cast<unsigned>(record);
            p.sbt.hitgroupRecordCount = 1;
            p.params.allocate(WalkStructures::WALK_SLOTS * PARAMS_STRIDE);
            return pr;
        }

        // The parameters of a launch of `walk` (the structures' handles at `handles`, `run`) put in the block `slot`
        // on `stream`, copied from the host's memory (the call returns once they are taken).
        void put_walks(const Program& walk, const void* handles, const dw::Run& run, int slot, cudaStream_t stream) {
            const dw::WalkParams params{static_cast<const unsigned long long*>(handles), run};
            check(cudaMemcpyAsync(walk.params.data + slot * PARAMS_STRIDE, &params, sizeof params,
                                  cudaMemcpyHostToDevice, stream),
                  "copy to the device");
        }

        // A launch of `walk` by `threads` threads, of the parameters in the block `slot`, on `stream`.
        void launch(const Program& walk, int slot, int threads, cudaStream_t stream) {
            check_optix(optixLaunch(walk.pipeline, stream,
                                    reinterpret_cast<CUdeviceptr>(walk.params.data + slot * PARAMS_STRIDE),
                                    sizeof(dw::WalkParams), &walk.sbt, static_cast<unsigned>(threads), 1, 1),
                        "optixLaunch");
        }

    }  // namespace

    WalkPipeline::WalkPipeline() : impl_(std::make_unique<Impl>()) {
        Impl& im = *impl_;
        const auto t0 = dw::Clock::now();
        check(cudaFree(nullptr), "cudaFree");
        im.held = shared_optix_context();
        im.context = im.held.get();
        im.walk = make_program(im.context, BOLT_OPTIX_WALK_PTX, "__raygen__walk");
        // The pipeline's first launch, which makes it ready on the device (a first launch's cost, taken here and not
        // by a run): one thread, of a launch of no works.
        cudaStream_t stream = nullptr;
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        put_walks(*im.walk, nullptr, dw::Run{}, 0, stream);
        launch(*im.walk, 0, 1, stream);
        check(cudaStreamSynchronize(stream), "the pipeline's first launch");
        check(cudaStreamDestroy(stream), "cudaStreamDestroy");
        im.ms = dw::ms_since(t0);
    }

    WalkPipeline::~WalkPipeline() = default;

    std::size_t WalkPipeline::bytes() const {
        return impl_->walk->records.size + impl_->walk->params.size;
    }

    Real WalkPipeline::setup_ms() const {
        return impl_->ms;
    }

    unsigned WalkPipeline::raygen_stack() const {
        return impl_->walk->raygen_stack;
    }

    unsigned WalkPipeline::continuation_stack() const {
        return impl_->walk->continuation_stack;
    }

    WalkStructures::WalkStructures(const WalkPipeline& pipeline, const std::vector<DeviceWalkCell>& jobs)
        : impl_(std::make_unique<Impl>()) {
        Impl& im = *impl_;
        im.pipeline = pipeline.impl_.get();
        const OptixDeviceContext context = im.pipeline->context;
        const auto t0 = dw::Clock::now();
        cudaStream_t stream = nullptr;
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        struct StreamOwner {
            cudaStream_t s;
            ~StreamOwner() { cudaStreamDestroy(s); }
        } stream_owner{stream};

        // The corners of every piece of every cell, in order (cell c's from first[c]: piece i at 3 (first[c] + i)),
        // as the walks' arrays hold them (walk_host.cpp). A piece lying in a face is met only at the exit (t = t_hi,
        // outside the open range) or at the entry (t = 0): it is left out, its corners not numbers (an inactive
        // triangle).
        const int n_cells = static_cast<int>(jobs.size());
        std::vector<int> piece_counts(jobs.size());
        std::vector<int> first(static_cast<std::size_t>(n_cells) + 1, 0);
        for (int c = 0; c < n_cells; ++c) {
            const std::size_t i = static_cast<std::size_t>(c);
            piece_counts[i] = jobs[i].region->piece_count;
            im.pieces.push_back(static_cast<std::size_t>(piece_counts[i]));
            first[i + 1] = first[i] + piece_counts[i];
        }
        const int n_pieces = first.back();
        // Where the device keeps the pieces their corners lie there already.
        const device_own::DeviceKept* kept =
            jobs.empty() ? nullptr : dynamic_cast<const device_own::DeviceKept*>(jobs.front().region->kept.get());
        std::vector<dw::V3> corner(kept ? 0 : static_cast<std::size_t>(n_pieces) * 3);
        const Real none = std::numeric_limits<Real>::quiet_NaN();
        for (int c = 0; c < n_cells; ++c) {
            const std::vector<Piece>& pieces = jobs[static_cast<std::size_t>(c)].region->pieces;
            for (std::size_t i = 0; i < pieces.size(); ++i) {
                const Piece& pc = pieces[i];
                for (int k = 0; k < 3; ++k) {
                    const std::size_t at = 3 * (static_cast<std::size_t>(first[static_cast<std::size_t>(c)]) + i) +
                                           static_cast<std::size_t>(k);
                    corner[at] = pc.face >= 0
                                     ? dw::V3{none, none, none}
                                     : dw::V3{pc.p[static_cast<std::size_t>(k)].x, pc.p[static_cast<std::size_t>(k)].y,
                                              pc.p[static_cast<std::size_t>(k)].z};
                }
            }
        }
        DeviceBlock corners;
        corners.allocate(corner.size() * sizeof(dw::V3));
        check(cudaMemcpyAsync(corners.data, corner.data(), corner.size() * sizeof(dw::V3), cudaMemcpyHostToDevice,
                              stream),
              "copy to the device");

        // One structure a cell with pieces, built into one block, then compacted into another.
        const unsigned geometry_flags = OPTIX_GEOMETRY_FLAG_NONE;
        std::vector<CUdeviceptr> vertex_of(static_cast<std::size_t>(n_cells));
        std::vector<OptixBuildInput> inputs(static_cast<std::size_t>(n_cells));
        OptixAccelBuildOptions build{};
        build.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
        build.operation = OPTIX_BUILD_OPERATION_BUILD;
        std::vector<std::size_t> out_at(static_cast<std::size_t>(n_cells), 0), out_bytes(out_at);
        std::size_t out_size = 0, temp_size = 0;
        for (int c = 0; c < n_cells; ++c) {
            const std::size_t i = static_cast<std::size_t>(c);
            if (piece_counts[i] == 0) {
                continue;
            }
            const dw::V3* at =
                kept ? kept->vertices() +
                           3 * static_cast<std::size_t>(kept->first[static_cast<std::size_t>(jobs[i].region->region)])
                     : reinterpret_cast<const dw::V3*>(corners.data) + 3 * static_cast<std::size_t>(first[i]);
            vertex_of[i] = reinterpret_cast<CUdeviceptr>(at);
            OptixBuildInput& in = inputs[i];
            in.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
            in.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
            in.triangleArray.vertexStrideInBytes = sizeof(dw::V3);
            in.triangleArray.numVertices = static_cast<unsigned>(3 * piece_counts[i]);
            in.triangleArray.vertexBuffers = &vertex_of[i];
            in.triangleArray.flags = &geometry_flags;
            in.triangleArray.numSbtRecords = 1;
            OptixAccelBufferSizes sizes{};
            check_optix(optixAccelComputeMemoryUsage(context, &build, &in, 1, &sizes), "optixAccelComputeMemoryUsage");
            out_at[i] = out_size;
            out_bytes[i] = sizes.outputSizeInBytes;
            out_size += aligned(sizes.outputSizeInBytes);
            temp_size = std::max(temp_size, sizes.tempSizeInBytes);
        }
        DeviceBlock temp, built, compacted_sizes;
        temp.allocate(temp_size);
        built.allocate(out_size);
        compacted_sizes.allocate(static_cast<std::size_t>(n_cells) * sizeof(std::size_t));
        std::vector<OptixTraversableHandle> handle(static_cast<std::size_t>(n_cells), 0);
        for (int c = 0; c < n_cells; ++c) {
            const std::size_t i = static_cast<std::size_t>(c);
            if (piece_counts[i] == 0) {
                continue;
            }
            OptixAccelEmitDesc emit{};
            emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
            emit.result = reinterpret_cast<CUdeviceptr>(compacted_sizes.data) + i * sizeof(std::size_t);
            check_optix(optixAccelBuild(
                            context, stream, &build, &inputs[i], 1, reinterpret_cast<CUdeviceptr>(temp.data), temp_size,
                            reinterpret_cast<CUdeviceptr>(built.data) + out_at[i], out_bytes[i], &handle[i], &emit, 1),
                        "optixAccelBuild");
        }
        std::vector<std::size_t> compact(static_cast<std::size_t>(n_cells), 0);
        check(cudaMemcpyAsync(compact.data(), compacted_sizes.data, compact.size() * sizeof(std::size_t),
                              cudaMemcpyDeviceToHost, stream),
              "copy from the device");
        check(cudaStreamSynchronize(stream), "the structures' builds");
        std::vector<std::size_t> compact_at(static_cast<std::size_t>(n_cells), 0);
        std::size_t compact_size = 0;
        for (int c = 0; c < n_cells; ++c) {
            const std::size_t i = static_cast<std::size_t>(c);
            if (piece_counts[i] == 0) {
                continue;
            }
            compact_at[i] = compact_size;
            compact_size += aligned(compact[i]);
        }
        im.gas.allocate(compact_size);
        for (int c = 0; c < n_cells; ++c) {
            const std::size_t i = static_cast<std::size_t>(c);
            if (piece_counts[i] == 0) {
                continue;
            }
            check_optix(optixAccelCompact(context, stream, handle[i],
                                          reinterpret_cast<CUdeviceptr>(im.gas.data) + compact_at[i], compact[i],
                                          &handle[i]),
                        "optixAccelCompact");
        }
        im.handles.allocate(handle.size() * sizeof(OptixTraversableHandle));
        check(cudaMemcpyAsync(im.handles.data, handle.data(), handle.size() * sizeof(OptixTraversableHandle),
                              cudaMemcpyHostToDevice, stream),
              "copy to the device");
        check(cudaStreamSynchronize(stream), "the structures' compaction");
        im.ms = dw::ms_since(t0);
    }

    WalkStructures::~WalkStructures() = default;

    std::size_t WalkStructures::cells() const {
        return impl_->pieces.size();
    }

    std::size_t WalkStructures::pieces(std::size_t c) const {
        return impl_->pieces[c];
    }

    std::size_t WalkStructures::bytes() const {
        const Impl& im = *impl_;
        return im.gas.size + im.handles.size;
    }

    Real WalkStructures::setup_ms() const {
        return impl_->ms;
    }

    int WalkStructures::resident_threads() const {
        int device = 0, sms = 0, threads = 0, registers = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "cudaDeviceGetAttribute");
        check(cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, device),
              "cudaDeviceGetAttribute");
        check(cudaDeviceGetAttribute(&registers, cudaDevAttrMaxRegistersPerMultiprocessor, device),
              "cudaDeviceGetAttribute");
        return sms * std::min(threads, registers / WALK_REGISTERS);
    }

    void WalkStructures::set_walks(const dw::Run& run, int slot, void* stream) const {
        put_walks(*impl_->pipeline->walk, impl_->handles.data, run, slot, static_cast<cudaStream_t>(stream));
    }

    void WalkStructures::launch_walks(int slot, int threads, void* stream) const {
        launch(*impl_->pipeline->walk, slot, threads, static_cast<cudaStream_t>(stream));
    }

}  // namespace bolt
