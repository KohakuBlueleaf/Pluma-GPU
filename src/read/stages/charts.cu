// The charts of the directional read, made once at load: the view of every chart of the container (a record the read's lanes load together) and, for each patch, the number of its
// chart in the container's list (what the chart's id in the patch's row stands for in the patch's cell).
#include "src/read/physics/chart.cuh"
#include "src/read/physics/patch.cuh"
#include "src/read/host/device_memory.hpp"
#include "src/read/stages/stages.hpp"

namespace bcu {

    namespace {

        __global__ void chart_view_kernel(const __grid_constant__ SceneView scene, ChartView* views, int count) {
            const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (c < count) {
                chart_record(scene, c, views + c);
            }
        }

        __global__ void patch_chart_kernel(const __grid_constant__ SceneView scene, int* number) {
            const int cell = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (cell >= scene.cells) {
                return;
            }
            for (int row = scene.patch_first[cell]; row < scene.patch_first[cell + 1]; ++row) {
                const int id = scene.patch_i[patch_col::I * row + patch_col::CHART];
                number[row] = id >= 0 ? chart_number(scene, cell, id) : -1;
            }
        }

    }  // namespace

    void build_chart_views(SceneView* scene) {
        int charts = 0, rows = 0;
        cudaMemcpy(&charts, scene->dir_chart_i_first + scene->cells, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&rows, scene->patch_first + scene->cells, sizeof(int), cudaMemcpyDeviceToHost);
        ChartView* views = device_array<ChartView>(static_cast<std::size_t>(std::max(charts, 1)));
        int* number = device_array<int>(static_cast<std::size_t>(std::max(rows, 1)));
        if (charts > 0) {
            chart_view_kernel<<<(charts + 127) / 128, 128>>>(*scene, views, charts);
        }
        if (scene->cells > 0) {
            patch_chart_kernel<<<(scene->cells + 127) / 128, 128>>>(*scene, number);
        }
        cudaDeviceSynchronize();
        scene->chart_views = views;
        scene->patch_chart = number;
    }

}  // namespace bcu
