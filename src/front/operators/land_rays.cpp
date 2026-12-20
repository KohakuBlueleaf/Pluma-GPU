// The pipeline of land_rays.hpp.
#include "land_rays.hpp"

#include <optix_stack_size.h>
#include <optix_stubs.h>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../device_memory.hpp"
#include "../optix_context.hpp"

namespace bolt::device_operators {

    namespace {

        using device_walk::check;
        using device_walk::DeviceBlock;

        void check_optix(OptixResult r, const char* what) {
            if (r != OPTIX_SUCCESS) {
                throw std::runtime_error(std::string("land_rays: ") + what + ": " + optixGetErrorName(r));
            }
        }
        struct Record {
            alignas(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
        };

    }  // namespace

    struct LandPipeline::Impl {
        std::shared_ptr<OptixDeviceContext_t> held;
        OptixModule module = nullptr;
        // The raygen, the miss and the hit group (both empty).
        OptixProgramGroup groups[3] = {nullptr, nullptr, nullptr};
        OptixPipeline pipeline = nullptr;
        OptixShaderBindingTable table{};
        DeviceBlock records;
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

    LandPipeline::LandPipeline() : impl_(std::make_unique<Impl>()) {
        Impl& im = *impl_;
        im.held = shared_optix_context();
        const OptixDeviceContext context = im.held.get();
        OptixModuleCompileOptions module_options{};
        module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
        module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
        OptixPipelineCompileOptions options{};
        options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        options.numAttributeValues = 2;
        options.pipelineLaunchParamsVariableName = "params";
        options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
        std::ifstream in(BOLT_OPTIX_LAND_PTX, std::ios::binary);
        std::ostringstream text;
        text << in.rdbuf();
        const std::string ptx = text.str();
        char log[4096];
        std::size_t log_size = sizeof log;
        if (optixModuleCreate(context, &module_options, &options, ptx.c_str(), ptx.size(), log, &log_size,
                              &im.module) != OPTIX_SUCCESS) {
            throw std::runtime_error(std::string("land_rays: optixModuleCreate: ") + log);
        }
        OptixProgramGroupOptions group_options{};
        OptixProgramGroupDesc desc[3] = {};
        desc[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        desc[0].raygen.module = im.module;
        desc[0].raygen.entryFunctionName = "__raygen__lines";
        desc[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        desc[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        Record record[3];
        for (int k = 0; k < 3; ++k) {
            check_optix(optixProgramGroupCreate(context, &desc[k], 1, &group_options, nullptr, nullptr, &im.groups[k]),
                        "optixProgramGroupCreate");
            check_optix(optixSbtRecordPackHeader(im.groups[k], &record[k]), "optixSbtRecordPackHeader");
        }
        OptixPipelineLinkOptions link{};
        link.maxTraceDepth = 1;
        check_optix(optixPipelineCreate(context, &options, &link, im.groups, 3, nullptr, nullptr, &im.pipeline),
                    "optixPipelineCreate");
        im.records.allocate(sizeof record);
        check(cudaMemcpy(im.records.data, record, sizeof record, cudaMemcpyHostToDevice), "the records up");
        const CUdeviceptr at = reinterpret_cast<CUdeviceptr>(im.records.data);
        im.table.raygenRecord = at;
        im.table.missRecordBase = at + sizeof(Record);
        im.table.missRecordStrideInBytes = sizeof(Record);
        im.table.missRecordCount = 1;
        im.table.hitgroupRecordBase = at + 2 * sizeof(Record);
        im.table.hitgroupRecordStrideInBytes = sizeof(Record);
        im.table.hitgroupRecordCount = 1;
    }

    LandPipeline::~LandPipeline() = default;

    void LandPipeline::launch(const LandRayParams* params, int n, cudaStream_t s) const {
        check_optix(optixLaunch(impl_->pipeline, s, reinterpret_cast<CUdeviceptr>(params), sizeof(LandRayParams),
                                &impl_->table, static_cast<unsigned>(n), 1, 1),
                    "optixLaunch");
    }

}  // namespace bolt::device_operators
