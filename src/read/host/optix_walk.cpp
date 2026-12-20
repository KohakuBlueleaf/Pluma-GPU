#include "src/read/host/optix_walk.hpp"
#include "src/read/physics/face_offset.cuh"
#include "src/read/host/scene_view.hpp"
#include "src/read/stages/stages.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#ifdef BCU_NVTX
#include <nvtx3/nvToolsExt.h>
#endif
#ifndef BCU_OPTIX_TABLE_FROM_PROGRAM  // (a program that has OptiX in it already, the front end of the merged tree, defines the function table once)
#include <optix_function_table_definition.h>
#endif
#include <optix_stubs.h>
#include <optix_stack_size.h>

namespace bcu {

    namespace {

        void cuda_check(cudaError_t e, const char* what) {
            if (e != cudaSuccess) {
                throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
            }
        }

        void optix_check(OptixResult r, const char* what, const char* log = "") {
            if (r != OPTIX_SUCCESS) {
                throw std::runtime_error(std::string(what) + ": " + optixGetErrorName(r) + " " + log);
            }
        }

        struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record {
            char header[OPTIX_SBT_RECORD_HEADER_SIZE];
        };

        void print_log(const char* what, const char* log, std::size_t size) {
            // OptiX reports statistics as Info lines; only a warning or an error is printed.
            if (size > 1 && std::strstr(log, "Info:") == nullptr) {
                std::fprintf(stderr, "optix %s: %s\n", what, log);
            }
        }

    }  // namespace

    WalkPipeline::WalkPipeline(const std::string& ptx_path) {
        std::ifstream in(ptx_path);
        if (!in) {
            throw std::runtime_error("cannot read " + ptx_path);
        }
        std::stringstream text;
        text << in.rdbuf();
        const std::string ptx = text.str();

        cuda_check(cudaFree(nullptr), "CUDA initialisation");
        optix_check(optixInit(), "optixInit");
        OptixDeviceContextOptions options = {};
        optix_check(optixDeviceContextCreate(nullptr, &options, &context_), "optixDeviceContextCreate");

        OptixModuleCompileOptions module_options = {};
        module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
        module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
        OptixPipelineCompileOptions pipeline_options = {};
        pipeline_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipeline_options.numPayloadValues = 5;
        pipeline_options.numAttributeValues = 2;
        pipeline_options.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
        pipeline_options.pipelineLaunchParamsVariableName = "params";
        pipeline_options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
        char log[4096];
        std::size_t log_size = sizeof(log);
        optix_check(optixModuleCreate(context_, &module_options, &pipeline_options, ptx.c_str(), ptx.size(), log, &log_size, &module_),
                    "optixModuleCreate", log);
        print_log("module", log, log_size);

        // The groups, in the order of the shader binding table's records: the launches' raygens (the walk, the visibility segments, the first hits), the misses (nothing found, the segment is visible), the hit groups
        // (the closest piece with its any-hit, the visibility segment's any-hit alone).
        OptixProgramGroupOptions group_options = {};
        OptixProgramGroupDesc desc[GROUPS] = {};
        const char* raygens[RAYGENS] = {"__raygen__walk", "__raygen__transmittance", "__raygen__first_hits", "__raygen__sky", "__raygen__tail"};
        for (int k = 0; k < RAYGENS; ++k) {
            desc[k].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
            desc[k].raygen.module = module_;
            desc[k].raygen.entryFunctionName = raygens[k];
        }
        desc[RAYGENS].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        desc[RAYGENS].miss.module = module_;
        desc[RAYGENS].miss.entryFunctionName = "__miss__none";
        desc[RAYGENS + 1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        desc[RAYGENS + 1].miss.module = module_;
        desc[RAYGENS + 1].miss.entryFunctionName = "__miss__visible";
        desc[RAYGENS + 2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        desc[RAYGENS + 2].hitgroup.moduleCH = module_;
        desc[RAYGENS + 2].hitgroup.entryFunctionNameCH = "__closesthit__piece";
        desc[RAYGENS + 2].hitgroup.moduleAH = module_;
        desc[RAYGENS + 2].hitgroup.entryFunctionNameAH = "__anyhit__piece";
        desc[RAYGENS + 3].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        desc[RAYGENS + 3].hitgroup.moduleAH = module_;
        desc[RAYGENS + 3].hitgroup.entryFunctionNameAH = "__anyhit__share";
        log_size = sizeof(log);
        optix_check(optixProgramGroupCreate(context_, desc, GROUPS, &group_options, log, &log_size, groups_), "optixProgramGroupCreate", log);
        print_log("groups", log, log_size);

        OptixPipelineLinkOptions link_options = {};
        link_options.maxTraceDepth = 1;
        log_size = sizeof(log);
        optix_check(optixPipelineCreate(context_, &pipeline_options, &link_options, groups_, GROUPS, log, &log_size, &pipeline_),
                    "optixPipelineCreate", log);
        print_log("pipeline", log, log_size);

        // The pipeline's stack from the programs' own sizes (trace depth 1: a program traces one ray and no program traces from a hit), not OptiX's default
        // that sizes for the deepest recursion the limits allow.
        OptixStackSizes sizes = {};
        for (OptixProgramGroup g : groups_) {
            optix_check(optixUtilAccumulateStackSizes(g, &sizes, pipeline_), "optixUtilAccumulateStackSizes");
        }
        unsigned int direct_stateless = 0, direct_stateful = 0, continuation = 0;
        optix_check(optixUtilComputeStackSizes(&sizes, link_options.maxTraceDepth, 0, 0, &direct_stateless, &direct_stateful, &continuation),
                    "optixUtilComputeStackSizes");
        optix_check(optixPipelineSetStackSize(pipeline_, direct_stateless, direct_stateful, continuation, 1), "optixPipelineSetStackSize");
        stack_ = {direct_stateless, direct_stateful, continuation};

        Record records[GROUPS];
        for (int k = 0; k < GROUPS; ++k) {
            optix_check(optixSbtRecordPackHeader(groups_[k], &records[k]), "optixSbtRecordPackHeader");
        }
        cuda_check(cudaMalloc(&records_, sizeof(records)), "cudaMalloc records");
        cuda_check(cudaMemcpy(records_, records, sizeof(records), cudaMemcpyHostToDevice), "cudaMemcpy records");
        Record* d = static_cast<Record*>(records_);
        sbt_.raygenRecord = reinterpret_cast<CUdeviceptr>(d);
        sbt_.missRecordBase = reinterpret_cast<CUdeviceptr>(d + RAYGENS);
        sbt_.missRecordStrideInBytes = sizeof(Record);
        sbt_.missRecordCount = 2;
        sbt_.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(d + RAYGENS + 2);
        sbt_.hitgroupRecordStrideInBytes = sizeof(Record);
        sbt_.hitgroupRecordCount = 2;
        for (void*& p : params_) {
            cuda_check(cudaMalloc(&p, sizeof(WalkParams)), "cudaMalloc params");
        }
    }

    WalkPipeline::~WalkPipeline() {
        for (void* p : structures_) {
            cudaFree(p);
        }
        cudaFree(rows_);  // (the planes are the second half of its allocation)
        for (void* p : params_) {
            cudaFree(p);
        }
        cudaFree(records_);
        if (pipeline_) {
            optixPipelineDestroy(pipeline_);
        }
        for (OptixProgramGroup g : groups_) {
            if (g) {
                optixProgramGroupDestroy(g);
            }
        }
        if (module_) {
            optixModuleDestroy(module_);
        }
        if (context_) {
            optixDeviceContextDestroy(context_);
        }
    }

    OptixTraversableHandle WalkPipeline::build_world(const DeviceContainer& c, SceneView* scene, std::uint64_t* bytes) {
        build_laps_.clear();
        auto lap_at = std::chrono::steady_clock::now();
        const auto lap = [&](const char* what) {
            const auto now = std::chrono::steady_clock::now();
            build_laps_.emplace_back(what, std::chrono::duration<float>(now - lap_at).count());
            lap_at = now;
        };
        const auto first = download_ints(c, "piece.first");
        const int cells = static_cast<int>(first.size()) - 1;
        const int pieces = first.back();
        // What the world trace does not read is refused by name: a cell without rays ends the lines that enter it, and the other side of a surface lying in a face may
        // be the cell across's; both need the cells a line crosses, which one trace does not give. (Neither is in the six scenes.)
        const auto cell_i = download_ints(c, "cell.i");
        for (int cell = 0; cell < cells; ++cell) {
            if (cell_i[8 * static_cast<std::size_t>(cell) + 7] == 0) {
                throw std::runtime_error("refused: cell " + std::to_string(cell) + " has no rays (the world trace does not walk the cells a line crosses)");
            }
        }
        lap("reads of the cells");
        // The primitives, on the device in one pass: the opaque pieces in the order of their rows, then the partly covering ones (their own build input, the only geometry with an
        // any-hit), their planes and corners, and the extent of the cells' boxes (the pieces lying in a face are put inside their cells by it, device/face_offset.cuh). The
        // buffers are sized by the pieces, once: the rows and planes stay with the structure, the work and the corners go with the build.
        const std::size_t piece_count = static_cast<std::size_t>(std::max(pieces, 1));
        char* d_work = nullptr;
        float* d_corners = nullptr;
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_work), gas_work_bytes(pieces) + 9 * piece_count * sizeof(float)), "cudaMalloc the structure's work");
        d_corners = reinterpret_cast<float*>(d_work + gas_work_bytes(pieces));
        int* d_rows = nullptr;
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_rows), 2 * piece_count * sizeof(int)), "cudaMalloc rows and planes");
        planes_ = d_rows + piece_count;
        const auto section = [&](const char* name) { return c.section(c.by_name.at(name)); };
        GasInput input_of_pieces{};
        input_of_pieces.piece_i = reinterpret_cast<const int*>(section("piece.i"));
        input_of_pieces.partial = reinterpret_cast<const std::uint8_t*>(section("piece.partial"));
        input_of_pieces.piece_p = reinterpret_cast<const float*>(section("piece.p"));
        input_of_pieces.placement = reinterpret_cast<const float*>(section("cell.placement"));
        input_of_pieces.piece_first = reinterpret_cast<const int*>(section("piece.first"));
        input_of_pieces.piece_face = reinterpret_cast<const int*>(section("piece.face"));
        input_of_pieces.piece_frame = reinterpret_cast<const float*>(section("piece.frame"));
        input_of_pieces.cell_box = reinterpret_cast<const float*>(section("world.cell.f"));
        input_of_pieces.box_floats = static_cast<std::size_t>(c.entries[static_cast<std::size_t>(c.by_name.at("world.cell.f"))].bytes / sizeof(float));
        input_of_pieces.cells = cells;
        input_of_pieces.pieces = pieces;
        const GasRows made = gas_make_rows(input_of_pieces, d_work, d_corners, d_rows, planes_);
        if (made.refused >= 0) {
            throw std::runtime_error("refused: the piece " + std::to_string(made.refused) + " is a surface in a face whose other side is the cell across's (the world trace does not walk the cells)");
        }
        partial_first_ = made.opaque;
        const int count = made.opaque + made.partial;
        build_pieces_ = pieces;
        build_triangles_ = count;
        scene->gas_offset = made.offset;
        lap("corners of the triangles");
        rows_ = d_rows;
        scene->gas_row = rows_;
        scene->gas_plane = planes_;
        scene->gas_partial_first = partial_first_;

        // One structure: the opaque pieces without an any-hit (the walk and the visibility segments ask for it where they must skip a plane), the partly covering ones with
        // a single any-hit call each.
        const int partial = count - partial_first_;
        CUdeviceptr vertices[2] = {reinterpret_cast<CUdeviceptr>(d_corners), reinterpret_cast<CUdeviceptr>(d_corners + 9 * static_cast<std::size_t>(partial_first_))};
        const unsigned input_flags[2] = {OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT, OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL};
        const int sizes[2] = {partial_first_, partial};
        OptixBuildInput inputs[2] = {};
        int inputs_made = 0;
        for (int k = 0; k < 2; ++k) {
            if (sizes[k] == 0) {
                continue;
            }
            OptixBuildInput& input = inputs[inputs_made++];
            input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
            input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
            input.triangleArray.vertexStrideInBytes = 3 * sizeof(float);
            input.triangleArray.numVertices = static_cast<unsigned>(3 * sizes[k]);
            input.triangleArray.vertexBuffers = &vertices[k];
            input.triangleArray.flags = &input_flags[k];
            input.triangleArray.numSbtRecords = 1;
            input.triangleArray.primitiveIndexOffset = k == 0 ? 0u : static_cast<unsigned>(partial_first_);
        }
        OptixTraversableHandle handle = 0;
        if (inputs_made > 0) {
            OptixAccelBuildOptions build = {};
            build.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
            build.operation = OPTIX_BUILD_OPERATION_BUILD;
            OptixAccelBufferSizes buffer_sizes;
            optix_check(optixAccelComputeMemoryUsage(context_, &build, inputs, inputs_made, &buffer_sizes), "optixAccelComputeMemoryUsage");
            lap("sizes of the structure");
            void* temp = nullptr;
            void* output = nullptr;
            cuda_check(cudaMalloc(&temp, buffer_sizes.tempSizeInBytes), "cudaMalloc build temp");
            cuda_check(cudaMalloc(&output, buffer_sizes.outputSizeInBytes), "cudaMalloc structure");
            lap("memory of the build");
            optix_check(optixAccelBuild(context_, nullptr, &build, inputs, inputs_made, reinterpret_cast<CUdeviceptr>(temp), buffer_sizes.tempSizeInBytes,
                                        reinterpret_cast<CUdeviceptr>(output), buffer_sizes.outputSizeInBytes, &handle, nullptr, 0),
                        "optixAccelBuild");
            cuda_check(cudaDeviceSynchronize(), "acceleration structure build");
            lap("optixAccelBuild");
            cudaFree(temp);
            structures_.push_back(output);
            *bytes = buffer_sizes.outputSizeInBytes;
        }
        cudaFree(d_work);
        return handle;
    }

    CUdeviceptr WalkPipeline::upload(const WalkParams& params, cudaStream_t stream) {
        for (int i = 0; i < PARAM_SLOTS; ++i) {
            if (cached_[i].size() == sizeof(params) && std::memcmp(cached_[i].data(), &params, sizeof(params)) == 0) {
                return reinterpret_cast<CUdeviceptr>(params_[i]);
            }
        }
        const int at = next_slot_;
        next_slot_ = (next_slot_ + 1) % PARAM_SLOTS;
        cuda_check(cudaMemcpyAsync(params_[at], &params, sizeof(params), cudaMemcpyHostToDevice, stream), "launch parameters");
        cached_[at].assign(reinterpret_cast<const unsigned char*>(&params), reinterpret_cast<const unsigned char*>(&params) + sizeof(params));
        return reinterpret_cast<CUdeviceptr>(params_[at]);
    }

    void WalkPipeline::launch_transmittance(const WalkParams& given, int count, cudaStream_t stream) {
        run(RAYGEN_TRANSMITTANCE, given, count, stream);
    }

    void WalkPipeline::launch(const WalkParams& given, int count, cudaStream_t stream) {
        run(RAYGEN_WALK, given, count, stream);
    }

    void WalkPipeline::launch_tail(const WalkParams& given, int count, cudaStream_t stream) {
        run(RAYGEN_TAIL, given, count, stream);
    }

    void WalkPipeline::launch_sky(const WalkParams& given, int count, cudaStream_t stream) {
        run(RAYGEN_SKY, given, count, stream);
    }

    void WalkPipeline::launch_first_hits(const WalkParams& given, cudaStream_t stream) {
        run(RAYGEN_FIRST_HITS, given, given.first_hits.width * given.first_hits.height, stream);
    }

    // One launch of one of the raygens: the counting build's record taken.
    void WalkPipeline::run(int raygen, const WalkParams& given, int count, cudaStream_t stream) {
        const bool visibility = raygen == RAYGEN_TRANSMITTANCE;
        WalkParams params = given;
        OptixShaderBindingTable sbt = sbt_;
        sbt.raygenRecord = reinterpret_cast<CUdeviceptr>(static_cast<char*>(records_) + raygen * sizeof(Record));
#ifdef BCU_WALK_COUNTERS
        params.record = line_stats_.device(static_cast<std::size_t>(count));
        line_stats_.before(static_cast<std::size_t>(count), stream);
#endif
#ifdef BCU_NVTX
        // The profiling build (-DBCU_NVTX): each launch of a raygen is a named range on the host's timeline, so that a trace says which raygen a launch is.
        static const char* const names[] = {"raygen walk", "raygen transmittance", "raygen first hits", "raygen sky", "raygen tail"};
        nvtxEventAttributes_t range = {};
        range.version = NVTX_VERSION;
        range.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
        range.messageType = NVTX_MESSAGE_TYPE_ASCII;
        range.message.ascii = names[raygen >= 0 && raygen < 5 ? raygen : 0];
        range.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;  // the launch's width
        range.payload.ullValue = static_cast<unsigned long long>(count);
        nvtxRangePushEx(&range);
#endif
        optix_check(optixLaunch(pipeline_, stream, upload(params, stream), sizeof(params), &sbt, static_cast<unsigned>(count), 1, 1), "optixLaunch");
#ifdef BCU_NVTX
        nvtxRangePop();
#endif
#ifdef BCU_WALK_COUNTERS
        cuda_check(cudaStreamSynchronize(stream), "line record");
        int active = count;
        if (visibility) {
            cudaMemcpy(&active, given.segments.count, sizeof(int), cudaMemcpyDeviceToHost);
            active = std::min(std::min(active, given.segments.capacity), count);
        } else if (raygen == RAYGEN_WALK) {
            int wave[W_COUNT] = {};
            cudaMemcpy(wave, given.lines.wave, sizeof wave, cudaMemcpyDeviceToHost);
            active = std::min(wave[W_STEP] - wave[W_CAMERA], count);
        }
        line_stats_.after(visibility, static_cast<std::size_t>(active), static_cast<std::size_t>(count), stream);
#endif
    }

}  // namespace bcu
