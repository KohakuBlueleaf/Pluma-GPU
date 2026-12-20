// The sweep kernel of the roots: home samples traced and normalised per origin: roots<false>.
#include "sweep_roots.cuh"

namespace bolt::resident::sweep {
    inline namespace kernels {
        template __global__ void roots<false>(Sweep s, Lane* lanes, const int* active, int n, int begin);
        void set_state_roots_plain(const State& state) {
            set_state_here(state);
        }
    }  // namespace kernels
}  // namespace bolt::resident::sweep
