// The sweep kernel of the whole walker step of one visit: wrapped<false>.
#include "sweep_wrapped.cuh"

namespace bolt::resident::sweep {
    inline namespace kernels {
        template __global__ void wrapped<false>(Sweep s, Visit* scratch);
        void set_state_wrapped_plain(const State& state) {
            set_state_here(state);
        }
    }  // namespace kernels
}  // namespace bolt::resident::sweep
