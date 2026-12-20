// The sweep kernel of the whole walker step of one visit: wrapped<true>.
#include "sweep_wrapped.cuh"

namespace bolt::resident::sweep {
    inline namespace kernels {
        template __global__ void wrapped<true>(Sweep s, Visit* scratch);
        void set_state_wrapped_extended(const State& state) {
            set_state_here(state);
        }
    }  // namespace kernels
}  // namespace bolt::resident::sweep
