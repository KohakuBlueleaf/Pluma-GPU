#include "bolt/backend/interface/interface.hpp"

#include "build_stages.hpp"
#include "../assembly_phases.hpp"

namespace bolt {

    Interface build_interface(const std::vector<AssemblyCell>& cells, const ClassMerger& merger,
                              const PieceMaker& maker) {
        assembly_phases::InterfaceTimes times;
        return assembly_phases::build(cells, times, merger, maker);
    }

    Interface assembly_phases::build(const std::vector<AssemblyCell>& cells, InterfaceTimes& times,
                                     const ClassMerger& merger, const PieceMaker& maker) {
        auto last = Clock::now();
        auto lap = [&] {
            const auto now = Clock::now();
            const double elapsed = ms(last, now);
            last = now;
            return elapsed;
        };
        Interface itf;
        interface_build::place_cells(itf, cells);
        interface_build::grids(itf, cells);
        times.grids = lap();
        interface_build::shared_parts(itf, cells);
        times.shared = lap();
        interface_build::exposed_parts(itf, cells);
        times.exposed = lap();
        std::vector<std::vector<FaceCut>> cuts = interface_build::cut_lines(itf);
        times.cuts = lap();
        if (!(maker && maker(itf, cells, cuts))) {
            interface_build::open_supports(itf, cells, merger);
            times.supports = lap();
            interface_build::pieces(itf, cuts);
            times.pieces = lap();
            interface_build::twins(itf);
            times.twins = lap();
        } else {
            // The cut's maker made the supports, the pieces and the twins in one.
            times.supports = times.pieces = times.twins = 0.0;
            times.pieces = lap();
        }
        for (const auto& c : cuts) {
            itf.counts.cut_lines += static_cast<long>(c.size());
        }
        for (const Part& p : itf.parts) {
            itf.counts.shared += p.shared ? 1 : 0;
        }
        itf.face_cuts = std::move(cuts);
        itf.number_entries();
        times.number = lap();
        return itf;
    }

}  // namespace bolt
