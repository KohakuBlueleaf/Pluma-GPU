#include "formula_operator.hpp"

#include <algorithm>
#include <cmath>
#include <map>

#include "bolt/core/squares.hpp"

namespace bolt {

    namespace detail {

        std::vector<Colour> ArrivalTables::field_flux(const std::vector<Colour>& in_flux,
                                                      const std::vector<Colour>& leaving_flux) const {
            std::vector<Colour> out(static_cast<std::size_t>(arriving));
            for (std::size_t k = 0; k < sx_val.size(); ++k) {
                out[static_cast<std::size_t>(sx_row[k])] =
                    out[static_cast<std::size_t>(sx_row[k])] + sx_val[k] * in_flux[static_cast<std::size_t>(sx_col[k])];
            }
            for (std::size_t k = 0; k < sz_val.size(); ++k) {
                out[static_cast<std::size_t>(sz_row[k])] =
                    out[static_cast<std::size_t>(sz_row[k])] +
                    sz_val[k] * leaving_flux[static_cast<std::size_t>(sz_col[k])];
            }
            return out;
        }

        Operator form_operator(const Tau& tau, const PatchSet& patches, const CellEntries& entries) {
            Operator op;
            const int nA = patches.arriving_count(), nL = patches.leaving_count(), nin = entries.in_count();
            auto arrival = std::make_shared<ArrivalTables>();
            arrival->arriving = nA;
            arrival->leaving = nL;
            arrival->in_count = nin;
            arrival->albedo.assign(static_cast<std::size_t>(nA), Colour{});
            for (int a = 0; a < nA; ++a) {
                const int p = patches.patch_of_arriving(a);
                arrival->area.push_back(patches.patch(p).measure);
                arrival->uniform.push_back(patches.patch(p).uniform ? 1 : 0);
                arrival->leaving_of.push_back(patches.leaving_of(a));
                // The albedo of a uniform side is B's: the first entry of its column (the mean of the
                // law's response at the tables' lines), which the declared measure rho nu_hat uses.
                if (patches.patch(p).uniform && !tau.matrix_z[static_cast<std::size_t>(a)].empty()) {
                    arrival->albedo[static_cast<std::size_t>(a)] =
                        tau.matrix_z[static_cast<std::size_t>(a)].front().second;
                }
            }

            // B applied to a column of the tables: the sum over the arriving states of B[. <- a]
            // tau[a].
            const auto apply_matrix = [&](const std::vector<std::vector<std::pair<int, Colour>>>& matrix,
                                          const Column& col, std::vector<int>* rows, std::vector<Colour>* vals,
                                          int column, std::vector<int>* cols) {
                std::map<int, Colour> sum;
                for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                    for (const auto& [l, b] : matrix[static_cast<std::size_t>(col.arrive[k])]) {
                        Colour& v = sum[l];
                        v = v + col.arrive_tau[k] * b;
                    }
                }
                for (const auto& [l, v] : sum) {
                    rows->push_back(l);
                    cols->push_back(column);
                    vals->push_back(v);
                }
            };

            auto& first_rays = op.part.first_rays.emplace(static_cast<std::size_t>(nin));
            std::vector<int> group_in(static_cast<std::size_t>(nin));
            std::vector<int> r1, c1, r4, c4;
            std::vector<Colour> v1, v4;
            for (int i = 0; i < nin; ++i) {
                group_in[static_cast<std::size_t>(i)] = entries.in_ref[static_cast<std::size_t>(i)].piece;
                const Column& col = tau.in_columns[static_cast<std::size_t>(i)];
                apply_matrix(tau.matrix_x, col, &r1, &v1, i, &c1);
                for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                    Colour& r = first_rays[static_cast<std::size_t>(i)];
                    r = r + col.arrive_tau[k] * tau.first_rays.at(static_cast<std::size_t>(col.arrive[k]));
                    arrival->sx_row.push_back(col.arrive[k]);
                    arrival->sx_col.push_back(i);
                    arrival->sx_val.push_back(col.arrive_tau[k]);
                }
                for (std::size_t k = 0; k < col.out.size(); ++k) {
                    r4.push_back(col.out[k]);
                    c4.push_back(i);
                    v4.push_back({col.out_tau[k], col.out_tau[k], col.out_tau[k]});
                }
            }
            std::vector<int> group_private(static_cast<std::size_t>(nL));
            std::vector<int> r2, c2, r3, c3;
            std::vector<Colour> v2, v3;
            for (int l = 0; l < nL; ++l) {
                group_private[static_cast<std::size_t>(l)] = l;
                const Column& col = tau.leave_columns[static_cast<std::size_t>(l)];
                apply_matrix(tau.matrix_z, col, &r2, &v2, l, &c2);
                for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                    arrival->sz_row.push_back(col.arrive[k]);
                    arrival->sz_col.push_back(l);
                    arrival->sz_val.push_back(col.arrive_tau[k]);
                }
                for (std::size_t k = 0; k < col.out.size(); ++k) {
                    r3.push_back(col.out[k]);
                    c3.push_back(l);
                    v3.push_back({col.out_tau[k], col.out_tau[k], col.out_tau[k]});
                }
            }
            op.part.sets.push_back({"patches", nL, 1});
            const int pieces = static_cast<int>(entries.pieces.size());
            const auto push = [&](SetId from, SetId to, Arrival arrives, const std::vector<int>& rows,
                                  const std::vector<int>& cols, const std::vector<Colour>& vals,
                                  const std::vector<int>& group, int groups) {
                Block b;
                b.from = from;
                b.to = to;
                b.arrival = arrives;
                b.payload = make_sparse_block(rows, cols, vals, group, groups);
                op.stored += static_cast<long>(vals.size());
                op.part.blocks.push_back(std::move(b));
            };
            const SetId in{SetKind::IN, 0}, out{SetKind::OUT, 0}, priv{SetKind::PRIVATE, 0};
            push(in, out, Arrival::KEPT, r4, c4, v4, group_in, pieces);
            push(in, priv, Arrival::MIXED, r1, c1, v1, group_in, pieces);
            push(priv, priv, Arrival::MIXED, r2, c2, v2, group_private, nL);
            push(priv, out, Arrival::MIXED, r3, c3, v3, group_private, nL);
            op.sx = static_cast<long>(arrival->sx_val.size());
            op.sz = static_cast<long>(arrival->sz_val.size());
            op.ex = static_cast<long>(v4.size());
            op.ez = static_cast<long>(v3.size());
            for (const auto& col : tau.matrix_x) {
                op.matrix += static_cast<long>(col.size());
            }
            for (const auto& col : tau.matrix_z) {
                op.matrix += static_cast<long>(col.size());
            }

            // The declared quadrature: nu_hat of every in-entry; of a private unknown the
            // measure the diagonal blocks are reciprocal in (B nu_hat for a uniform side).
            QuadratureMeasure measure;
            for (int i = 0; i < nin; ++i) {
                const Real nu = tau.in_columns[static_cast<std::size_t>(i)].nu;
                measure.in.push_back(nu);
                const Real own = entries.in_measure[static_cast<std::size_t>(i)];
                const Real gap = std::abs(nu - own) / own;
                op.measure_gap = std::max(op.measure_gap, gap);
                op.measure_gap_mean += gap / std::max(1, nin);
            }
            std::vector<Colour> priv_measure(static_cast<std::size_t>(nL));
            for (int l = 0; l < nL; ++l) {
                const Real nu = tau.leave_columns[static_cast<std::size_t>(l)].nu;
                const int p = patches.patch_of_leaving(l);
                const Colour b = patches.patch(p).uniform
                                     ? arrival->albedo[static_cast<std::size_t>(patches.arriving_of(l))]
                                     : Colour{1.0, 1.0, 1.0};
                priv_measure[static_cast<std::size_t>(l)] = {b.x * nu, b.y * nu, b.z * nu};
                measure.private_blocks_by_law = measure.private_blocks_by_law || !patches.patch(p).uniform;
            }
            measure.sets.push_back(std::move(priv_measure));
            op.part.quadrature = std::move(measure);

            // The emitters' light: the flux a uniform emitting side sends, L_e pi m (m the measure of
            // its unknown: a uniform emission gives a uniform field), on its unknown.
            SourceVector e;
            e.set = priv;
            e.arrival_class = 0;
            e.values.assign(static_cast<std::size_t>(nL), Colour{});
            bool emits = false;
            for (int p = 0; p < patches.count(); ++p) {
                const Patch& P = patches.patch(p);
                if (P.uniform && (P.emitted.x > 0.0 || P.emitted.y > 0.0 || P.emitted.z > 0.0)) {
                    const Real flux = PI * P.measure;
                    e.values[static_cast<std::size_t>(patches.leaving_first(p))] = {
                        P.emitted.x * flux, P.emitted.y * flux, P.emitted.z * flux};
                    emits = true;
                }
            }
            if (emits) {
                op.source.push_back(std::move(e));
            }
            op.arrival = arrival;
            return op;
        }

        namespace {

            bool finite(Real v) {
                return std::isfinite(v);
            }

            bool finite(const Colour& c) {
                return finite(c.x) && finite(c.y) && finite(c.z);
            }

            // The first non-finite number of a column of the tables, named; empty when none.
            std::string non_finite_column(const Column& col, const char* kind, std::size_t index) {
                const std::string at = std::string(kind) + " " + std::to_string(index);
                if (!finite(col.nu) || !finite(col.sink) || !finite(col.loss)) {
                    return "the measure or the sink of " + at;
                }
                for (std::size_t k = 0; k < col.arrive_tau.size(); ++k) {
                    if (!finite(col.arrive_tau[k])) {
                        return "S (arrival table) of " + at + ", arriving state " + std::to_string(col.arrive[k]);
                    }
                    for (const Real q : col.arrive_mom[k]) {
                        if (!finite(q)) {
                            return "the moments of S of " + at + ", arriving state " + std::to_string(col.arrive[k]);
                        }
                    }
                }
                for (std::size_t k = 0; k < col.out_tau.size(); ++k) {
                    if (!finite(col.out_tau[k])) {
                        return "E (exit table) of " + at + ", out-entry " + std::to_string(col.out[k]);
                    }
                    for (const Real q : col.out_mom[k]) {
                        if (!finite(q)) {
                            return "the moments of E of " + at + ", out-entry " + std::to_string(col.out[k]);
                        }
                    }
                }
                for (const Real q : col.sink_mom) {
                    if (!finite(q)) {
                        return "the moments of the sink of " + at;
                    }
                }
                return "";
            }

        }  // namespace

        std::string first_non_finite(const Tau& tau, const Operator& op) {
            for (std::size_t i = 0; i < tau.in_columns.size(); ++i) {
                const std::string s = non_finite_column(tau.in_columns[i], "in-entry", i);
                if (!s.empty()) {
                    return s;
                }
            }
            for (std::size_t l = 0; l < tau.leave_columns.size(); ++l) {
                const std::string s = non_finite_column(tau.leave_columns[l], "leaving state", l);
                if (!s.empty()) {
                    return s;
                }
            }
            for (const char* which : {"matrix_x", "matrix_z"}) {
                const auto& matrix = which[7] == 'x' ? tau.matrix_x : tau.matrix_z;
                for (std::size_t a = 0; a < matrix.size(); ++a) {
                    for (const auto& [l, b] : matrix[a]) {
                        if (!finite(b)) {
                            return std::string("B (") + which + ") of arriving state " + std::to_string(a) +
                                   " toward leaving state " + std::to_string(l);
                        }
                    }
                }
            }
            return first_non_finite_product(op);
        }

        std::string first_non_finite_product(const Operator& op) {
            static const char* const names[4] = {"in -> out (E_x)", "in -> private (B S_x)",
                                                 "private -> private (B S_z)", "private -> out (E_z)"};
            for (std::size_t b = 0; b < op.part.blocks.size() && b < 4; ++b) {
                const SparseBlock& sp = std::get<SparseBlock>(op.part.blocks[b].payload);
                for (std::size_t k = 0; k < sp.vals.size(); ++k) {
                    if (!finite(sp.vals[k])) {
                        return std::string("block ") + names[b] + ": column (entry) " + std::to_string(sp.cols[k]) +
                               ", row " + std::to_string(sp.rows[k]);
                    }
                }
            }
            if (op.part.quadrature) {
                for (const std::vector<Colour>& set : op.part.quadrature->sets) {
                    for (const Colour& m : set) {
                        if (!finite(m)) {
                            return "the declared measure of the private unknowns";
                        }
                    }
                }
                for (const Real m : op.part.quadrature->in) {
                    if (!finite(m)) {
                        return "the declared measure of the in-entries";
                    }
                }
            }
            return "";
        }

    }  // namespace detail

}  // namespace bolt
