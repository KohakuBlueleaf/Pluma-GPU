// The pipeline of the table's rays (device_table.hpp, TablePipeline) and the structure they are traced against
// (table_rays.hpp).
#include "table_rays.hpp"

#include <optix_stack_size.h>
#include <optix_stubs.h>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../device_memory.hpp"
#include "../optix_context.hpp"

namespace bolt {

    namespace {

        using namespace device_table;
        using device_walk::check;
        using device_walk::DeviceBlock;
        using device_walk::PoolBlock;

        void check_optix(OptixResult r, const char* what) {
            if (r != OPTIX_SUCCESS) {
                throw std::runtime_error(std::string("table_rays: ") + what + ": " + optixGetErrorName(r));
            }
        }
        struct Record {
            alignas(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
        };

    }  // namespace

    struct TablePipeline::Impl {
        std::shared_ptr<OptixDeviceContext_t> held;
        OptixDeviceContext context = nullptr;
        OptixModule module = nullptr;
        OptixProgramGroup groups[4] = {nullptr, nullptr, nullptr, nullptr};
        OptixPipeline pipeline = nullptr;
        // By raygen program.
        OptixShaderBindingTable divide{}, land{};
        DeviceBlock records;
        Real ms = 0;
        ~Impl() {
            if (pipeline) {
                optixPipelineDestroy(pipeline);
            }
            for (OptixProgramGroup g : groups) {
                if (g) {
                    optixProgramGroupDestroy(g);
                }
            }
            if (module) {
                optixModuleDestroy(module);
            }
        }
    };

    TablePipeline::TablePipeline() : impl_(std::make_unique<Impl>()) {
        Impl& im = *impl_;
        const auto t0 = device_walk::Clock::now();
        im.held = shared_optix_context();
        im.context = im.held.get();
        OptixModuleCompileOptions module_options{};
        module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
        module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
        OptixPipelineCompileOptions pipeline_options{};
        pipeline_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipeline_options.numPayloadValues = 0;
        pipeline_options.numAttributeValues = 2;
        pipeline_options.pipelineLaunchParamsVariableName = "params";
        pipeline_options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
        std::ifstream in(BOLT_OPTIX_TABLE_PTX, std::ios::binary);
        std::ostringstream text;
        text << in.rdbuf();
        const std::string ptx = text.str();
        char log[4096];
        std::size_t log_size = sizeof log;
        if (optixModuleCreate(im.context, &module_options, &pipeline_options, ptx.c_str(), ptx.size(), log, &log_size,
                              &im.module) != OPTIX_SUCCESS) {
            throw std::runtime_error(std::string("table_rays: optixModuleCreate: ") + log);
        }
        OptixProgramGroupOptions group_options{};
        OptixProgramGroupDesc desc[4] = {};
        for (int k = 0; k < 2; ++k) {
            desc[k].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
            desc[k].raygen.module = im.module;
            desc[k].raygen.entryFunctionName = k == 0 ? "__raygen__divide" : "__raygen__land";
        }
        desc[2].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        desc[3].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        Record record[4];
        for (int k = 0; k < 4; ++k) {
            check_optix(
                optixProgramGroupCreate(im.context, &desc[k], 1, &group_options, nullptr, nullptr, &im.groups[k]),
                "optixProgramGroupCreate");
            check_optix(optixSbtRecordPackHeader(im.groups[k], &record[k]), "optixSbtRecordPackHeader");
        }
        OptixPipelineLinkOptions link{};
        link.maxTraceDepth = 1;
        check_optix(
            optixPipelineCreate(im.context, &pipeline_options, &link, im.groups, 4, nullptr, nullptr, &im.pipeline),
            "optixPipelineCreate");
        im.records.allocate(sizeof record);
        check(cudaMemcpy(im.records.data, record, sizeof record, cudaMemcpyHostToDevice), "the records up");
        const CUdeviceptr at = reinterpret_cast<CUdeviceptr>(im.records.data);
        im.divide.missRecordBase = at + 2 * sizeof(Record);
        im.divide.missRecordStrideInBytes = sizeof(Record);
        im.divide.missRecordCount = 1;
        im.divide.hitgroupRecordBase = at + 3 * sizeof(Record);
        im.divide.hitgroupRecordStrideInBytes = sizeof(Record);
        im.divide.hitgroupRecordCount = 1;
        im.land = im.divide;
        im.divide.raygenRecord = at;
        im.land.raygenRecord = at + sizeof(Record);
        im.ms = device_walk::ms_since(t0);
    }
    TablePipeline::~TablePipeline() = default;
    Real TablePipeline::setup_ms() const {
        return impl_->ms;
    }

}  // namespace bolt

namespace bolt::device_table {

    struct SurfaceStructure::Impl {
        const TablePipeline::Impl* pipeline = nullptr;
        PoolBlock params, gas, surface;
        OptixTraversableHandle handle = 0;
        int node_rays = 0;
        explicit Impl(cudaStream_t s) : params(s), gas(s), surface(s) {}
        // `n` threads of the raygen program of `programs`.
        void launch(const OptixShaderBindingTable& programs, int n, cudaStream_t s) const;
    };

    SurfaceStructure::SurfaceStructure(const TablePipeline& pipeline, const TableScene& scene, int node_rays,
                                       cudaStream_t s)
        : impl_(std::make_unique<Impl>(s)) {
        Impl& im = *impl_;
        im.node_rays = node_rays;
        im.pipeline = &pipeline.impl();
        const OptixDeviceContext context = im.pipeline->context;
        im.params.allocate(sizeof(RayParams));
        const std::size_t corner_count = static_cast<std::size_t>(scene.vertex_count + scene.face_count * FACE_ROOM),
                          triangle_count = static_cast<std::size_t>(scene.vertex_count - 2 * scene.polygon_count +
                                                                    scene.face_count * (FACE_ROOM - 2));
        PoolBlock corners(s), triangles(s), temp(s);
        corners.allocate(corner_count * sizeof(V3));
        triangles.allocate(triangle_count * sizeof(Triangle));
        im.surface.allocate(triangle_count * sizeof(int));
        make_surfaces(scene,
                      {reinterpret_cast<V3*>(corners.data), reinterpret_cast<Triangle*>(triangles.data),
                       reinterpret_cast<int*>(im.surface.data)},
                      s);
        check(cudaGetLastError(), "the surfaces' kernels");
        const CUdeviceptr vertices = reinterpret_cast<CUdeviceptr>(corners.data);
        const unsigned flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
        OptixBuildInput input{};
        input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        input.triangleArray.vertexStrideInBytes = sizeof(V3);
        input.triangleArray.numVertices = static_cast<unsigned>(corner_count);
        input.triangleArray.vertexBuffers = &vertices;
        input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        input.triangleArray.indexStrideInBytes = sizeof(Triangle);
        input.triangleArray.numIndexTriplets = static_cast<unsigned>(triangle_count);
        input.triangleArray.indexBuffer = reinterpret_cast<CUdeviceptr>(triangles.data);
        input.triangleArray.flags = &flags;
        input.triangleArray.numSbtRecords = 1;
        OptixAccelBuildOptions build{};
        build.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        build.operation = OPTIX_BUILD_OPERATION_BUILD;
        OptixAccelBufferSizes sizes{};
        check_optix(optixAccelComputeMemoryUsage(context, &build, &input, 1, &sizes), "optixAccelComputeMemoryUsage");
        temp.allocate(sizes.tempSizeInBytes);
        im.gas.allocate(sizes.outputSizeInBytes);
        check_optix(optixAccelBuild(context, s, &build, &input, 1, reinterpret_cast<CUdeviceptr>(temp.data),
                                    sizes.tempSizeInBytes, reinterpret_cast<CUdeviceptr>(im.gas.data),
                                    sizes.outputSizeInBytes, &im.handle, nullptr, 0),
                    "optixAccelBuild");
        check(cudaStreamSynchronize(s), "the surfaces' structure");
    }

    SurfaceStructure::~SurfaceStructure() = default;

    void SurfaceStructure::Impl::launch(const OptixShaderBindingTable& programs, int n, cudaStream_t s) const {
        check_optix(optixLaunch(pipeline->pipeline, s, reinterpret_cast<CUdeviceptr>(params.data), sizeof(RayParams),
                                &programs, static_cast<unsigned>(n), 1, 1),
                    "optixLaunch");
    }
    void SurfaceStructure::take(const TableScene& scene, const Batch& batch, cudaStream_t s) const {
        const RayParams p{scene, batch, impl_->handle, reinterpret_cast<const int*>(impl_->surface.data),
                          impl_->node_rays};
        check(cudaMemcpyAsync(impl_->params.data, &p, sizeof p, cudaMemcpyHostToDevice, s), "a batch's parameters up");
    }
    void SurfaceStructure::divide(int n, cudaStream_t s) const {
        impl_->launch(impl_->pipeline->divide, n, s);
    }
    void SurfaceStructure::land(int nodes, cudaStream_t s) const {
        impl_->launch(impl_->pipeline->land, nodes, s);
    }
    OptixTraversableHandle SurfaceStructure::handle() const {
        return impl_->handle;
    }
    const int* SurfaceStructure::surface() const {
        return reinterpret_cast<const int*>(impl_->surface.data);
    }

}  // namespace bolt::device_table
