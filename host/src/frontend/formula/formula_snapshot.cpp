// The formula kind's tables and patches through the snapshot store: every member of each, once.
#include "bolt/core/snapshot.hpp"
#include "formula_patches.hpp"
#include "formula_tau.hpp"

#include <type_traits>

namespace bolt::detail {

    template <class A, class C>
        requires std::is_same_v<std::remove_const_t<C>, Column>
    void describe(A& a, C& c) {
        a(c.arrive, c.out, c.arrive_tau, c.out_tau, c.arrive_mom, c.out_mom, c.sink_mom, c.mean, c.exact_mean, c.nu,
          c.sink, c.loss, c.loss_mom);
    }

    template <class A, class T>
        requires std::is_same_v<std::remove_const_t<T>, Tau>
    void describe(A& a, T& t) {
        a(t.in_columns, t.leave_columns, t.matrix_x, t.matrix_z, t.arrived, t.z_to_states, t.z_lost, t.x_to_states,
          t.x_lost, t.first_rays, t.rays_mean, t.rays_worst, t.sent_worst, t.lines, t.probes, t.crossings, t.segments,
          t.unplaced, t.arrivals, t.law_lost, t.law_draws, t.mass_branches, t.mass_wide, t.mass_narrow,
          t.balance_sweeps, t.balance_stop, t.balance_note, t.report, t.table_fault, t.unrepresented_no_patch,
          t.unrepresented_no_square, t.first_rays_no_patch, t.first_rays_no_square, t.own_plane_hits, t.by_lobe,
          t.material_weight, t.material_excess, t.material_shortfall, t.material_loss, t.response_top, t.in_mixed,
          t.b_x_worst, t.b_z_worst, t.balance_components, t.balance_components_raw, t.balance_components_unequal,
          t.quad_loss, t.quad_loss_worst, t.quad_measure, t.balance_residual_weighted, t.balance_residual_before,
          t.balance_residual, t.balance_factor_min, t.balance_factor_max, t.balance_unscaled_entries,
          t.balance_unscaled_states, t.balance_unmatched_mass, t.unreached_states, t.matter_ends, t.open_ends,
          t.matter_weight, t.open_weight, t.below_weight);
    }

    // A member added to Tau or Column changes its size: name it in describe() above, then update the size here. The front
    // end's checks' own members (balance_choice, rejected, trace, narrow_lobes, narrow_arrivals: 88 bytes) are not tables
    // and are not recalled.
    static_assert(sizeof(Real) == 4 ? sizeof(Tau) == 608 + 88 && sizeof(Column) == 240
                                    : sizeof(Tau) == 720 + 88 && sizeof(Column) == 328,
                  "a member of Tau or Column changed: name it in describe()");
    static_assert(std::is_trivially_copyable_v<LobeAccounts>);

    template <class A, class F>
        requires std::is_same_v<std::remove_const_t<F>, Fragment>
    void describe(A& a, F& f) {
        a(f.piece, f.entry_piece, f.st, f.poly, f.area, f.centroid, f.normal, f.patch);
    }

    template <class A, class P>
        requires std::is_same_v<std::remove_const_t<P>, Patch>
    void describe(A& a, P& p) {
        a(p.side, p.material, p.face, p.area, p.frame, p.normal, p.uniform, p.diffuse_average, p.rho, p.emitted,
          p.measure, p.fragments, p.surface, p.chart, p.centroid, p.radius, p.hull, p.half, p.neighbours,
          p.row_neighbours, p.box, p.volume, p.samples, p.extent);
    }

    template <class A, class S>
        requires std::is_same_v<std::remove_const_t<S>, PatchShape>
    void describe(A& a, S& s) {
        a(s.K, s.planes, s.fragments, s.dropped_slivers, s.patches, s.first_box, s.adjacent, s.crossing, s.by_signs,
          s.signs, s.piece_fragments, s.by_entry, s.by_piece, s.box_by_signs, s.box_signs);
    }

    // A member added to one of these changes its size: name it in describe() above (or below), then update the size.
    static_assert(sizeof(Real) == 4 ? sizeof(Patch) == 272 && sizeof(Fragment) == 96 && sizeof(PatchSet) == 168
                                    : sizeof(Patch) == 400 && sizeof(Fragment) == 120 && sizeof(PatchSet) == 192,
                  "a member of Patch, Fragment or PatchSet changed: name it in describe()");
    static_assert(sizeof(PatchShape) == 440, "a member of PatchShape changed: name it in describe()");
    static_assert(std::is_trivially_copyable_v<Frame> && std::is_trivially_copyable_v<Plane3>);

    // The set's members (PatchSet's friend); its pieces and geometry are the cell's, bound by recall_patch_set.
    struct PatchSetSnapshot {
        std::shared_ptr<PatchSet> set;

        template <class A> static void members(A& a, PatchSet& s, PatchShape& shape) {
            a(s.K_, s.sigma_, s.medium_g_, s.medium_albedo_, s.leaving_count_, s.arriving_count_, s.leaving_first_,
              s.arriving_first_, s.shape_probes_, shape, s.patches_, s.dark_);
        }
        static std::shared_ptr<PatchSet> empty() { return std::shared_ptr<PatchSet>(new PatchSet()); }
        static void write(snapshot::Out& a, const PatchSetSnapshot& v) {
            members(a, *v.set, const_cast<PatchShape&>(*v.set->shape_));
        }
        static void read(snapshot::In& a, PatchSetSnapshot& v) {
            v.set = empty();
            auto shape = std::make_shared<PatchShape>();
            members(a, *v.set, *shape);
            v.set->shape_ = std::move(shape);
        }
        static void bind(PatchSet& s, const std::vector<Piece>& pieces, const CellGeometry& geometry) {
            s.pieces_ = &pieces;
            s.geometry_ = &geometry;
        }
    };

    void describe(snapshot::Out& a, const PatchSetSnapshot& v) {
        PatchSetSnapshot::write(a, v);
    }

    void describe(snapshot::In& a, PatchSetSnapshot& v) {
        PatchSetSnapshot::read(a, v);
    }

    std::shared_ptr<PatchSet> recall_patch_set(const std::string& name, const CellEntries& entries,
                                               const std::vector<Piece>& pieces, const CellGeometry& geometry,
                                               const std::function<std::shared_ptr<PatchSet>()>& make) {
        if (snapshot::mode() == snapshot::Mode::OFF) {
            return make();
        }
        const std::string item = "patches-" + snapshot::item_name(name) + "-" + std::to_string(entries.in_count()) +
                                 "-" + std::to_string(entries.out_count());
        auto recalled = snapshot::recall<PatchSetSnapshot>(item, [&] { return PatchSetSnapshot{make()}; });
        PatchSetSnapshot::bind(*recalled.set, pieces, geometry);
        return recalled.set;
    }

    Tau recall_tau(const std::string& name, const CellEntries& entries, int leaving,
                   const std::function<Tau()>& compute) {
        if (snapshot::mode() == snapshot::Mode::OFF) {
            return compute();
        }
        const std::string item = "tau-" + snapshot::item_name(name) + "-" + std::to_string(entries.in_count()) + "-" +
                                 std::to_string(entries.out_count()) + "-" + std::to_string(leaving);
        return snapshot::recall<Tau>(item, compute);
    }

}  // namespace bolt::detail
