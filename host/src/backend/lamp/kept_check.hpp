#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>

#include "bolt/backend/lamp/kept_relation.hpp"

namespace bolt::lamp_detail {
    // Check both sparse orientations, the unmerged visits, flight partition and published ledger.
    struct KeptCheck {
        bool same = true;
        double worst = 0, total = 0, mass = 0;
        bool tree = false;

        void value(Real a, Real b) {
            if (tree)
                mass += std::abs(double(b));
            if (std::memcmp(&a, &b, sizeof(Real)) == 0 && (!tree || std::isfinite(a)))
                return;
            const double error = std::abs(double(a) - double(b));
            worst = std::isfinite(error) ? std::max(worst, error) : std::numeric_limits<double>::infinity();
            if (tree && std::isfinite(error)) {
                total += error;
                if (error <= 64 * std::numeric_limits<Real>::epsilon() * std::max(double(1), std::abs(double(b))))
                    return;
            }
            same = false;
        }
        void value(Colour a, Colour b) {
            value(a.x, b.x);
            value(a.y, b.y);
            value(a.z, b.z);
        }
        void value(const RelationValue& a, const RelationValue& b) {
            same &= a.in == b.in && a.out == b.out;
            value(a.weight, b.weight);
        }
        void value(const RelationVisit& a, const RelationVisit& b) {
            same &=
                a.entry == b.entry && a.preceding == b.preceding && a.history == b.history && a.terminal == b.terminal;
            value(a.weight, b.weight);
        }
        template <class T> void values(const std::vector<T>& a, const std::vector<T>& b, const char* name = nullptr) {
            same &= a.size() == b.size();
            if (name && a.size() != b.size())
                std::printf("GPU_KEPT3 mismatch %s sizes=%zu/%zu\n", name, a.size(), b.size());
            size_t bad = 0;
            for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
                const bool saved = same;
                same = true;
                value(a[i], b[i]);
                if (!same && name && !bad++)
                    std::printf("GPU_KEPT3 mismatch %s first=%zu\n", name, i);
                same &= saved;
            }
        }
        void compare(const EntryRelation& a, const EntryRelation& b, const KeptLedger& l, const KeptLedger& r,
                     bool resident = false) {
            const char* mode = std::getenv("BOLT_KEPT3_TREE");
            tree = resident && mode && *mode == '1';
            same &= a.entries == b.entries && a.unknowns == b.unknowns && a.tagged == b.tagged &&
                    a.by_lines == b.by_lines && a.row_start == b.row_start && a.row_out == b.row_out &&
                    a.col_start == b.col_start && a.col_in == b.col_in && a.cross_start == b.cross_start &&
                    a.cross_entry == b.cross_entry && a.inc_start == b.inc_start && a.inc_in == b.inc_in;
            values(a.row_weight, b.row_weight, resident ? "a.row_weight" : nullptr);
            const double g_max = worst;
            const double g_l1 = mass > 0 ? total / mass : total;
            if (tree)
                same &= std::isfinite(g_l1) && g_l1 < 1e-6;
            values(a.col_weight, b.col_weight, resident ? "a.col_weight" : nullptr);
            values(a.cross_weight, b.cross_weight, resident ? "a.cross_weight" : nullptr);
            values(a.inc_weight, b.inc_weight, resident ? "a.inc_weight" : nullptr);
            values(a.kept, b.kept, resident ? "a.kept" : nullptr);
            values(a.lost, b.lost, resident ? "a.lost" : nullptr);
            values(a.exit_scale, b.exit_scale, resident ? "a.exit_scale" : nullptr);
            values(a.straight_inc, b.straight_inc, resident ? "a.straight_inc" : nullptr);
            values(a.straight_out, b.straight_out, resident ? "a.straight_out" : nullptr);
            same &= bool(a.paths) == bool(b.paths);
            if (a.paths && b.paths) {
                same &= a.paths->size() == b.paths->size();
                for (size_t i = 0; i < std::min(a.paths->size(), b.paths->size()); ++i) {
                    same &= (*a.paths)[i].origin == (*b.paths)[i].origin;
                    values((*a.paths)[i].visits, (*b.paths)[i].visits);
                }
            }
            values(l.emitted, r.emitted, resident ? "l.emitted" : nullptr);
            values(l.dropped, r.dropped, resident ? "l.dropped" : nullptr);
            values(l.absorbed, r.absorbed, resident ? "l.absorbed" : nullptr);
            values(l.cut, r.cut, resident ? "l.cut" : nullptr);
            values(l.unresolved, r.unresolved, resident ? "l.unresolved" : nullptr);
            values(l.sink, r.sink, resident ? "l.sink" : nullptr);
            values(l.lost, r.lost, resident ? "l.lost" : nullptr);
            values(l.landed, r.landed, resident ? "l.landed" : nullptr);
            values(l.laid_in, r.laid_in, resident ? "l.laid_in" : nullptr);
            values(l.kept, r.kept, resident ? "l.kept" : nullptr);
            if (tree) {
                std::printf("GPU_KEPT3_CHECK %s mode=tree max_abs=%.17g G_max_abs=%.17g G_relL1=%.17g "
                            "all_relL1=%.17g rows=%zu straight_inc=%zu straight_out=%zu\n",
                            same ? "PASS" : "FAIL", worst, g_max, g_l1, mass > 0 ? total / mass : total,
                            a.row_out.size(), a.straight_inc.size(), a.straight_out.size());
                return;
            }
            std::printf("GPU_KEPT%d_CHECK %s max_abs=%.17g rows=%zu straight_inc=%zu straight_out=%zu\n",
                        resident ? 3 : 2, same ? "PASS" : "FAIL", worst, a.row_out.size(), a.straight_inc.size(),
                        a.straight_out.size());
        }
    };
}  // namespace bolt::lamp_detail
