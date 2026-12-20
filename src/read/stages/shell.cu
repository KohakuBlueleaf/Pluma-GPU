// The shell control's own kernel (device/shell.cuh): after a step's walk, a thread a line the walk listed (a lattice line that leaves its cell by a face), before anything else of the step reads
// the answers: the lines the rule stops are marked (KIND_SHELL) and their pixels have the control's light.
#include "src/read/physics/shell.cuh"
#include "src/read/physics/spawn.cuh"
#include "src/read/stages/stages.hpp"

namespace bcu {

    namespace {

        __global__ void shell_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Lines lines, const __grid_constant__ Events ev) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int count = lines.shell_stats[SS_LISTED];
            if (i >= count) {
                return;
            }
            const int line = lines.shell_list[i];
            atomicAdd(lines.shell_stats + SS_CANDIDATES, 1);
            if (ev.kind[line] == KIND_EVENT && smooth_event(scene, lines, ev, line)) {
                atomicAdd(lines.shell_stats + SS_SMOOTH, 1);
            }
            shell_decide(scene, lines, ev, line);
        }

    }  // namespace

    void launch_shell(const SceneView& scene, const Lines& lines, const Events& events, int bound, cudaStream_t stream) {
        shell_kernel<<<step_blocks(bound, 128), 128, 0, stream>>>(scene, lines, events);
    }

}  // namespace bcu
