// The host's side of the operator stage on the device: the cells' tables put into the page-locked arrays that go up (in
// parallel, straight into them), the cells of a launch side by side, and what the device left put back into the host's
// own structures (`Operator` with its `FieldPart`, `Correction`, the neighbour table, `EntryLocator`), the containers
// sized once from the counts and filled by cells in parallel while the next piece of the product is still coming down.
#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <atomic>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <type_traits>

#include "operator_device.hpp"
#include "bolt/core/numerics.hpp"

namespace bolt {

    namespace detail::op_device {
        // views into the page-locked arrays of one cell, for the friends below
        struct LocatorViews {
            const int* loc_first;  // by grid cell of the cell, one more
            const int* loc_piece;  // by piece
            const long* grid0;     // by face: the first grid cell, in the cell's own numbering
            int piece0;            // the cell's first piece in the batch (the pieces come as the batch's)
        };
    }  // namespace detail::op_device

    // The access the device's product needs to the private parts of the locator.
    struct EntryLocatorAccess {
        static std::shared_ptr<const EntryLocator> make(const CellGeometry& geometry, const CellEntries& entries,
                                                        const detail::op_device::LocatorViews& v) {
            std::shared_ptr<EntryLocator> locator(new EntryLocator());
            locator->geometry_ = &geometry;
            locator->entries_ = &entries;
            locator->faces_.resize(geometry.faces.size());
            for (std::size_t f = 0; f < geometry.faces.size(); ++f) {
                const FaceGeometry& g = geometry.faces[f];
                EntryLocator::Face& face = locator->faces_[f];
                bounds(g.polygon, face.lo, face.hi);
                face.frame = g.frame();
                const std::size_t cells = static_cast<std::size_t>(g.grid.nu) * static_cast<std::size_t>(g.grid.nv);
                face.pieces.resize(cells);
                for (std::size_t k = 0; k < cells; ++k) {
                    const long at = v.grid0[f] + static_cast<long>(k);
                    const int n = v.loc_first[at + 1] - v.loc_first[at];
                    std::vector<int>& list = face.pieces[k];
                    list.resize(static_cast<std::size_t>(n));
                    for (int t = 0; t < n; ++t) {
                        list[static_cast<std::size_t>(t)] = v.loc_piece[v.loc_first[at] + t] - v.piece0;
                    }
                }
            }
            return locator;
        }
    };

    namespace detail {

        // What the device gave for one cell, as views into the page-locked arrays (nothing copied before `make` fills
        // the containers).
        struct CorrectionViews {
            int nin = 0, nl = 0, na = 0, nout = 0;
            const float* in_measure = nullptr;  // nin
            const float* col_nu = nullptr;      // nin + nl
            const float* nu_l = nullptr;        // nl
            const float* first_rays = nullptr;  // 3 na
            const op_device::StencilD* in_stencil = nullptr;
            const float *in_width = nullptr, *in_reach = nullptr;
            const op_device::StencilD* l_stencil = nullptr;
            const float *l_width = nullptr, *l_reach = nullptr;
            const char* patch_box = nullptr;  // by patch of the cell
            const int* patch_lfirst = nullptr;
            int npatch = 0;
            const int* fit_count = nullptr;  // nl
            const int* fit_off = nullptr;    // nl: where each state's list starts in fit_q / fit_c
            const int* fit_q = nullptr;
            const float* fit_c = nullptr;
            // the four tables' entries
            long n[4] = {0, 0, 0, 0};
            const int* row[4] = {nullptr, nullptr, nullptr, nullptr};
            const int* col[4] = {nullptr, nullptr, nullptr, nullptr};
            const float* mom[4] = {nullptr, nullptr, nullptr, nullptr};
            // B
            const int *mx_start = nullptr, *mx_len = nullptr, *mx_l = nullptr, *mz_start = nullptr, *mz_len = nullptr,
                      *mz_l = nullptr;
            const float *mx_b = nullptr, *mz_b = nullptr;
            Real residual = 0.0;
            long stored = 0;
        };

        struct CorrectionAccess {
            static std::shared_ptr<const Correction> make(const CorrectionViews& v) {
                std::shared_ptr<Correction> c(new Correction());
                c->nin_ = v.nin;
                c->nl_ = v.nl;
                c->na_ = v.na;
                c->nout_ = v.nout;
                const std::size_t nin = static_cast<std::size_t>(v.nin), nl = static_cast<std::size_t>(v.nl),
                                  na = static_cast<std::size_t>(v.na);
                c->nu_in_.assign(v.in_measure, v.in_measure + nin);
                c->nu_in_hat_.assign(v.col_nu, v.col_nu + nin);
                c->nu_l_hat_.assign(v.col_nu + nin, v.col_nu + nin + nl);
                c->nu_l_.assign(v.nu_l, v.nu_l + nl);
                c->first_rays_.resize(na);
                static_assert(sizeof(Colour) == 3 * sizeof(float) && std::is_trivially_copyable_v<Colour>);
                if (na > 0) {
                    std::memcpy(static_cast<void*>(c->first_rays_.data()), v.first_rays, na * sizeof(Colour));
                }
                c->in_stencil_.assign(nin, {});
                c->in_width_.assign(nin, {});
                c->in_reach_.assign(nin, {});
                for (std::size_t i = 0; i < nin; ++i) {
                    for (std::size_t a = 0; a < 4; ++a) {
                        const op_device::StencilD& s = v.in_stencil[4 * i + a];
                        c->in_stencil_[i][a] = {s.lo, s.hi, s.d_lo, s.d_hi};
                        c->in_width_[i][a] = v.in_width[4 * i + a];
                        c->in_reach_[i][a] = v.in_reach[4 * i + a];
                    }
                }
                c->l_stencil_.assign(nl, {});
                c->l_width_.assign(nl, {});
                c->l_reach_.assign(nl, {});
                c->l_fitted_.assign(nl, 0);
                constexpr std::size_t AX = static_cast<std::size_t>(PatchSet::AXES);
                for (std::size_t l = 0; l < nl; ++l) {
                    for (std::size_t a = 0; a < AX; ++a) {
                        const op_device::StencilD& s = v.l_stencil[AX * l + a];
                        c->l_stencil_[l][a] = {s.lo, s.hi, s.d_lo, s.d_hi};
                        c->l_width_[l][a] = v.l_width[AX * l + a];
                        c->l_reach_[l][a] = v.l_reach[AX * l + a];
                    }
                }
                // the states of a patch that is not a box carry its fit: the lists flat, a state's after the state
                // before's
                c->fit_start_.assign(nl + 1, 0);
                for (int p = 0; p < v.npatch; ++p) {
                    if (v.patch_box[p] != 0) {
                        continue;
                    }
                    const int first = v.patch_lfirst[p];
                    const int last = p + 1 < v.npatch ? v.patch_lfirst[p + 1] : v.nl;
                    for (int l = first; l < last; ++l) {
                        c->l_fitted_[static_cast<std::size_t>(l)] = 1;
                    }
                }
                for (std::size_t l = 0; l < nl; ++l) {
                    c->fit_start_[l + 1] = c->fit_start_[l] + (c->l_fitted_[l] != 0 ? v.fit_count[l] : 0);
                }
                c->fit_.resize(static_cast<std::size_t>(c->fit_start_[nl]));
                for (std::size_t l = 0; l < nl; ++l) {
                    if (c->l_fitted_[l] == 0) {
                        continue;
                    }
                    const std::size_t at = static_cast<std::size_t>(v.fit_off[l]);
                    for (int m = 0; m < v.fit_count[l]; ++m) {
                        Correction::FitEntry& e = c->fit_[static_cast<std::size_t>(c->fit_start_[l] + m)];
                        const std::size_t s = at + static_cast<std::size_t>(m);
                        e.state = v.fit_q[s];
                        e.c = {v.fit_c[4 * s], v.fit_c[4 * s + 1], v.fit_c[4 * s + 2], v.fit_c[4 * s + 3]};
                    }
                }
                std::vector<Correction::Entry>* tables[4] = {&c->sx_, &c->ex_, &c->sz_, &c->ez_};
                for (int t = 0; t < 4; ++t) {
                    std::vector<Correction::Entry>& to = *tables[t];
                    to.resize(static_cast<std::size_t>(v.n[t]));
                    for (std::size_t k = 0; k < to.size(); ++k) {
                        to[k].row = v.row[t][k];
                        to[k].col = v.col[t][k];
                        for (std::size_t q = 0; q < MOMENT_COMPONENTS; ++q) {
                            to[k].m[q] = v.mom[t][MOMENT_COMPONENTS * k + q];
                        }
                    }
                }
                // B_x and B_z: the states' lists are consecutive in the batch's arrays, so the cell's are one slice
                const auto flat_b = [&](const int* start, const int* len, const int* rows, const float* vals,
                                        std::vector<int>* out_start, std::vector<Correction::BEntry>* out) {
                    out_start->assign(na + 1, 0);
                    for (std::size_t a = 0; a < na; ++a) {
                        (*out_start)[a + 1] = (*out_start)[a] + len[a];
                    }
                    out->resize(static_cast<std::size_t>((*out_start)[na]));
                    const long base = na > 0 ? start[0] : 0;
                    for (std::size_t k = 0; k < out->size(); ++k) {
                        const std::size_t at = static_cast<std::size_t>(base) + k;
                        (*out)[k].row = rows[at];
                        (*out)[k].b = Colour{vals[3 * at], vals[3 * at + 1], vals[3 * at + 2]};
                    }
                };
                flat_b(v.mx_start, v.mx_len, v.mx_l, v.mx_b, &c->bx_start_, &c->bx_);
                flat_b(v.mz_start, v.mz_len, v.mz_l, v.mz_b, &c->bz_start_, &c->bz_);
                c->stored_ = v.stored;
                c->residual_ = v.residual;
                return c;
            }

            static op_device::CorrectionFlat flat(const Correction& c) {
                op_device::CorrectionFlat f;
                f.nin = c.nin_;
                f.nl = c.nl_;
                f.na = c.na_;
                f.nout = c.nout_;
                f.stored = c.stored_;
                f.residual = c.residual_;
                f.nu_in.assign(c.nu_in_.begin(), c.nu_in_.end());
                f.nu_in_hat.assign(c.nu_in_hat_.begin(), c.nu_in_hat_.end());
                f.nu_l.assign(c.nu_l_.begin(), c.nu_l_.end());
                f.nu_l_hat.assign(c.nu_l_hat_.begin(), c.nu_l_hat_.end());
                for (const Colour& v : c.first_rays_) {
                    f.first_rays.insert(f.first_rays.end(), {v.x, v.y, v.z});
                }
                for (const auto& st : c.in_stencil_) {
                    for (const Stencil& s : st) {
                        f.in_stencil.push_back({s.lo, s.hi, s.d_lo, s.d_hi});
                    }
                }
                for (const auto& st : c.l_stencil_) {
                    for (const Stencil& s : st) {
                        f.l_stencil.push_back({s.lo, s.hi, s.d_lo, s.d_hi});
                    }
                }
                for (const auto& w : c.in_width_) {
                    f.in_width.insert(f.in_width.end(), w.begin(), w.end());
                }
                for (const auto& w : c.in_reach_) {
                    f.in_reach.insert(f.in_reach.end(), w.begin(), w.end());
                }
                for (const auto& w : c.l_width_) {
                    f.l_width.insert(f.l_width.end(), w.begin(), w.end());
                }
                for (const auto& w : c.l_reach_) {
                    f.l_reach.insert(f.l_reach.end(), w.begin(), w.end());
                }
                f.l_fitted = c.l_fitted_;
                for (std::size_t l = 0; l + 1 < c.fit_start_.size(); ++l) {
                    f.fit_count.push_back(c.fit_start_[l + 1] - c.fit_start_[l]);
                    for (int k = c.fit_start_[l]; k < c.fit_start_[l + 1]; ++k) {
                        f.fit_q.push_back(c.fit_[static_cast<std::size_t>(k)].state);
                        f.fit_c.insert(f.fit_c.end(), c.fit_[static_cast<std::size_t>(k)].c.begin(),
                                       c.fit_[static_cast<std::size_t>(k)].c.end());
                    }
                }
                const std::vector<Correction::Entry>* tables[4] = {&c.sx_, &c.ex_, &c.sz_, &c.ez_};
                for (int t = 0; t < 4; ++t) {
                    for (const Correction::Entry& e : *tables[t]) {
                        f.row[t].push_back(e.row);
                        f.col[t].push_back(e.col);
                        f.mom[t].insert(f.mom[t].end(), e.m.begin(), e.m.end());
                    }
                }
                return f;
            }
        };

    }  // namespace detail

    namespace detail::op_device {

        CorrectionFlat flatten(const Correction& correction) {
            return CorrectionAccess::flat(correction);
        }

        namespace {

            using Clock = std::chrono::steady_clock;

            // microseconds of the unpack by part, summed over the threads
            std::atomic<long> g_unpack_us[3];

            float seconds_since(Clock::time_point t) {
                return std::chrono::duration<float>(Clock::now() - t).count();
            }

            const Column& column_of(const Tau& tau, int nin, int g) {
                return g < nin ? tau.in_columns[static_cast<std::size_t>(g)]
                               : tau.leave_columns[static_cast<std::size_t>(g - nin)];
            }

            // The first of each list of a cell in the batch.
            struct CellOff {
                long col0 = 0, st0 = 0, in0 = 0, pt0 = 0, pc0 = 0, fc0 = 0, nb0 = 0, pv0 = 0, poly0 = 0, vtx0 = 0,
                     pn0 = 0, grid0 = 0, q0 = 0, arr0 = 0, out0 = 0, mx0 = 0, mz0 = 0, fit0 = 0;
            };

            // What the stage counts of a cell before anything is made (and, host-fed, of tau's tables).
            CellCount count_cell(const HostCell& h, bool with_tau) {
                CellCount n;
                const PatchSet& P = *h.patches;
                const CellEntries& E = *h.entries;
                const CellGeometry& G = *h.geometry;
                n.nin = E.in_count();
                n.nl = P.leaving_count();
                n.nout = E.out_count();
                n.npiece = static_cast<int>(E.pieces.size());
                n.nface = static_cast<int>(G.faces.size());
                n.npatch = P.count();
                if (P.arriving_count() != n.nl) {
                    throw std::runtime_error("operator device: the arriving and the leaving states differ in number");
                }
                const long KK = static_cast<long>(G.K) * G.K;
                for (int p = 0; p < n.npatch; ++p) {
                    const Patch& Pt = P.patch(p);
                    n.nnb += static_cast<long>(Pt.neighbours.size());
                    for (const int fi : Pt.fragments) {
                        n.npv += static_cast<long>(P.fragments()[static_cast<std::size_t>(fi)].poly.size());
                    }
                    const long states = Pt.uniform ? 1 : (Pt.box ? 2 * KK : KK);
                    if (!Pt.box) {
                        n.nfit += states * static_cast<long>(Pt.neighbours.size());
                    }
                }
                for (std::size_t p = 0; p < E.pieces.size(); ++p) {
                    n.npoly += static_cast<long>(E.pieces[p].polygons.size());
                    for (const Polygon& poly : E.pieces[p].polygons) {
                        n.nvtx += static_cast<long>(poly.size());
                    }
                    n.npn += static_cast<long>(E.neighbours[p].size());
                }
                for (const FaceGeometry& g : G.faces) {
                    n.ngrid += static_cast<long>(g.grid.nu) * g.grid.nv;
                }
                n.nq = h.queries != nullptr ? static_cast<long>(h.queries->size()) : 0;
                if (with_tau) {
                    const Tau& T = *h.tau;
                    const int ncol = n.nin + n.nl;
                    for (int g = 0; g < ncol; ++g) {
                        const Column& col = column_of(T, n.nin, g);
                        n.arr += static_cast<long>(col.arrive.size());
                        n.out += static_cast<long>(col.out.size());
                        const auto& matrix = g < n.nin ? T.matrix_x : T.matrix_z;
                        for (const int a : col.arrive) {
                            n.records += static_cast<std::size_t>(a) < matrix.size()
                                             ? static_cast<long>(matrix[static_cast<std::size_t>(a)].size())
                                             : 0;
                        }
                    }
                    for (const auto& m : T.matrix_x) {
                        n.nmx += static_cast<long>(m.size());
                    }
                    for (const auto& m : T.matrix_z) {
                        n.nmz += static_cast<long>(m.size());
                    }
                }
                return n;
            }

            // The host's tables of a cell into its place in the batch.
            void fill_static(Batch& b, const HostCell& h, const CellOff& o) {
                const PatchSet& P = *h.patches;
                const CellEntries& E = *h.entries;
                const CellGeometry& G = *h.geometry;
                const int KK = G.K * G.K;
                long nb = o.nb0, pv = o.pv0, fit = o.fit0;
                for (int p = 0; p < P.count(); ++p) {
                    const Patch& Pt = P.patch(p);
                    const std::size_t gp = static_cast<std::size_t>(o.pt0 + p);
                    if (P.arriving_first(p) != P.leaving_first(p)) {
                        throw std::runtime_error(
                            "operator device: a patch's arriving and leaving states do not start together");
                    }
                    b.p_lfirst[gp] = P.leaving_first(p);
                    b.p_uniform[gp] = Pt.uniform ? 1 : 0;
                    b.p_box[gp] = Pt.box ? 1 : 0;
                    b.p_area[gp] = Pt.area;
                    b.p_measure[gp] = Pt.measure;
                    b.p_emitted[3 * gp] = Pt.emitted.x;
                    b.p_emitted[3 * gp + 1] = Pt.emitted.y;
                    b.p_emitted[3 * gp + 2] = Pt.emitted.z;
                    b.p_rho[3 * gp] = Pt.rho.x;
                    b.p_rho[3 * gp + 1] = Pt.rho.y;
                    b.p_rho[3 * gp + 2] = Pt.rho.z;
                    const float* fr[9] = {&Pt.frame.t1.x, &Pt.frame.t1.y, &Pt.frame.t1.z,
                                          &Pt.frame.t2.x, &Pt.frame.t2.y, &Pt.frame.t2.z,
                                          &Pt.frame.m.x,  &Pt.frame.m.y,  &Pt.frame.m.z};
                    for (int k = 0; k < 9; ++k) {
                        b.p_frame[9 * gp + static_cast<std::size_t>(k)] = *fr[k];
                    }
                    b.p_centroid[3 * gp] = Pt.centroid.x;
                    b.p_centroid[3 * gp + 1] = Pt.centroid.y;
                    b.p_centroid[3 * gp + 2] = Pt.centroid.z;
                    b.p_extent[3 * gp] = Pt.extent.x;
                    b.p_extent[3 * gp + 1] = Pt.extent.y;
                    b.p_extent[3 * gp + 2] = Pt.extent.z;
                    b.p_nb_start[gp] = static_cast<int>(nb);
                    b.p_nb_len[gp] = static_cast<int>(Pt.neighbours.size());
                    for (const int r : Pt.neighbours) {
                        b.p_nb[static_cast<std::size_t>(nb++)] = r;
                    }
                    b.p_pv_start[gp] = static_cast<int>(pv);
                    int vertices = 0;
                    for (const int fi : Pt.fragments) {
                        for (const Vec3& v : P.fragments()[static_cast<std::size_t>(fi)].poly) {
                            const std::size_t at = static_cast<std::size_t>(3 * (pv + vertices));
                            b.p_pv[at] = v.x;
                            b.p_pv[at + 1] = v.y;
                            b.p_pv[at + 2] = v.z;
                            ++vertices;
                        }
                    }
                    b.p_pv_len[gp] = vertices;
                    pv += vertices;
                    const int states = Pt.uniform ? 1 : (Pt.box ? 2 * KK : KK);
                    for (int s = 0; s < states; ++s) {
                        b.st_fit_off[static_cast<std::size_t>(o.st0 + P.leaving_first(p) + s)] = static_cast<int>(fit);
                        fit += Pt.box ? 0 : static_cast<long>(Pt.neighbours.size());
                    }
                }
                for (int i = 0; i < E.in_count(); ++i) {
                    const std::size_t gi = static_cast<std::size_t>(o.in0 + i);
                    b.in_piece[gi] = E.in_ref[static_cast<std::size_t>(i)].piece;
                    b.in_square[gi] = E.in_ref[static_cast<std::size_t>(i)].square;
                    b.in_measure[gi] = E.in_measure[static_cast<std::size_t>(i)];
                }
                long poly = o.poly0, vtx = o.vtx0, pn = o.pn0;
                for (std::size_t p = 0; p < E.pieces.size(); ++p) {
                    const EntryPiece& pc = E.pieces[p];
                    const std::size_t gp = static_cast<std::size_t>(o.pc0) + p;
                    b.in_gfirst[gp] = E.in_group[p].first;
                    b.in_gcount[gp] = E.in_group[p].count;
                    b.out_gfirst[gp] = E.out_group[p].first;
                    b.out_gcount[gp] = E.out_group[p].count;
                    b.pc_face[gp] = pc.face;
                    b.pc_iu[gp] = pc.iu;
                    b.pc_iv[gp] = pc.iv;
                    b.pc_poly_start[gp] = static_cast<int>(poly);
                    b.pc_poly_len[gp] = static_cast<int>(pc.polygons.size());
                    for (const Polygon& pg : pc.polygons) {
                        b.poly_vtx_start[static_cast<std::size_t>(poly)] = static_cast<int>(vtx);
                        b.poly_vtx_len[static_cast<std::size_t>(poly)] = static_cast<int>(pg.size());
                        for (const Vec2& v : pg) {
                            b.vtx[static_cast<std::size_t>(2 * vtx)] = v.x;
                            b.vtx[static_cast<std::size_t>(2 * vtx + 1)] = v.y;
                            ++vtx;
                        }
                        ++poly;
                    }
                    b.pc_nb_start[gp] = static_cast<int>(pn);
                    b.pc_nb_len[gp] = static_cast<int>(E.neighbours[p].size());
                    for (const EntryNeighbour& nbr : E.neighbours[p]) {
                        b.pn_piece[static_cast<std::size_t>(pn)] = nbr.piece;
                        b.pn_length[static_cast<std::size_t>(pn)] = nbr.length;
                        ++pn;
                    }
                }
                long grid = o.grid0;
                for (std::size_t f = 0; f < G.faces.size(); ++f) {
                    const FaceGeometry& g = G.faces[f];
                    const std::size_t gf = static_cast<std::size_t>(o.fc0) + f;
                    b.f_eu[3 * gf] = g.eu.x;
                    b.f_eu[3 * gf + 1] = g.eu.y;
                    b.f_eu[3 * gf + 2] = g.eu.z;
                    b.f_ev[3 * gf] = g.ev.x;
                    b.f_ev[3 * gf + 1] = g.ev.y;
                    b.f_ev[3 * gf + 2] = g.ev.z;
                    Vec2 lo, hi;
                    bounds(g.polygon, lo, hi);
                    b.f_lo[2 * gf] = lo.x;
                    b.f_lo[2 * gf + 1] = lo.y;
                    b.f_hi[2 * gf] = hi.x;
                    b.f_hi[2 * gf + 1] = hi.y;
                    const Frame fr = g.frame();
                    const float fv[9] = {fr.t1.x, fr.t1.y, fr.t1.z, fr.t2.x, fr.t2.y, fr.t2.z, fr.m.x, fr.m.y, fr.m.z};
                    for (int k = 0; k < 9; ++k) {
                        b.f_frame[9 * gf + static_cast<std::size_t>(k)] = fv[k];
                    }
                    b.f_nu[gf] = g.grid.nu;
                    b.f_nv[gf] = g.grid.nv;
                    b.f_grid0[gf] = static_cast<int>(grid);
                    grid += static_cast<long>(g.grid.nu) * g.grid.nv;
                }
                if (h.queries != nullptr) {
                    long q = o.q0;
                    for (const LocateQuery& lq : *h.queries) {
                        b.q_face[static_cast<std::size_t>(q)] = static_cast<int>(o.fc0) + lq.face;
                        b.q_st[static_cast<std::size_t>(2 * q)] = lq.s;
                        b.q_st[static_cast<std::size_t>(2 * q + 1)] = lq.t;
                        b.q_w[static_cast<std::size_t>(3 * q)] = lq.w[0];
                        b.q_w[static_cast<std::size_t>(3 * q + 1)] = lq.w[1];
                        b.q_w[static_cast<std::size_t>(3 * q + 2)] = lq.w[2];
                        ++q;
                    }
                }
            }

            // tau's columns' lengths and starts, and B's, of a cell (a serial pass over the cell's columns and arriving
            // states).
            void prefix_tau(Batch& b, const HostCell& h, const CellOff& o, const CellCount& n) {
                const Tau& T = *h.tau;
                long ra = o.arr0, ro = o.out0;
                const int ncol = n.nin + n.nl;
                for (int g = 0; g < ncol; ++g) {
                    const Column& col = column_of(T, n.nin, g);
                    const std::size_t at = static_cast<std::size_t>(o.col0 + g);
                    b.arr_start[at] = static_cast<int>(ra);
                    b.arr_len[at] = static_cast<int>(col.arrive.size());
                    b.out_start[at] = static_cast<int>(ro);
                    b.out_len[at] = static_cast<int>(col.out.size());
                    ra += static_cast<long>(col.arrive.size());
                    ro += static_cast<long>(col.out.size());
                }
                long rx = o.mx0, rz = o.mz0;
                for (int a = 0; a < n.nl; ++a) {
                    const std::size_t at = static_cast<std::size_t>(o.st0 + a);
                    const std::size_t nx = static_cast<std::size_t>(a) < T.matrix_x.size()
                                               ? T.matrix_x[static_cast<std::size_t>(a)].size()
                                               : 0;
                    const std::size_t nz = static_cast<std::size_t>(a) < T.matrix_z.size()
                                               ? T.matrix_z[static_cast<std::size_t>(a)].size()
                                               : 0;
                    b.mx_start[at] = static_cast<int>(rx);
                    b.mx_len[at] = static_cast<int>(nx);
                    b.mz_start[at] = static_cast<int>(rz);
                    b.mz_len[at] = static_cast<int>(nz);
                    rx += static_cast<long>(nx);
                    rz += static_cast<long>(nz);
                }
            }

            void copy_columns(Batch& b, const HostCell& h, const CellOff& o, const CellCount& n, int g0, int g1) {
                const Tau& T = *h.tau;
                for (int g = g0; g < g1; ++g) {
                    const Column& col = column_of(T, n.nin, g);
                    const std::size_t at = static_cast<std::size_t>(o.col0 + g);
                    const std::size_t ia = static_cast<std::size_t>(b.arr_start[at]),
                                      io = static_cast<std::size_t>(b.out_start[at]);
                    for (std::size_t j = 0; j < col.arrive.size(); ++j) {
                        b.arr_idx[ia + j] = col.arrive[j];
                        b.arr_tau[ia + j] = col.arrive_tau[j];
                        for (std::size_t q = 0; q < 5; ++q) {
                            b.arr_mom[5 * (ia + j) + q] = col.arrive_mom[j][q];
                        }
                    }
                    for (std::size_t j = 0; j < col.out.size(); ++j) {
                        b.out_idx[io + j] = col.out[j];
                        b.out_tau[io + j] = col.out_tau[j];
                        for (std::size_t q = 0; q < 5; ++q) {
                            b.out_mom[5 * (io + j) + q] = col.out_mom[j][q];
                        }
                    }
                    b.col_nu[at] = col.nu;
                    for (std::size_t q = 0; q < 5; ++q) {
                        b.col_mean[5 * at + q] = col.mean[q];
                        b.col_exact[5 * at + q] = col.exact_mean[q];
                    }
                }
            }

            void copy_states(Batch& b, const HostCell& h, const CellOff& o, int a0, int a1) {
                const Tau& T = *h.tau;
                for (int a = a0; a < a1; ++a) {
                    const std::size_t at = static_cast<std::size_t>(o.st0 + a);
                    const std::size_t sa = static_cast<std::size_t>(a);
                    if (sa < T.matrix_x.size()) {
                        const auto& m = T.matrix_x[sa];
                        for (std::size_t j = 0; j < m.size(); ++j) {
                            const std::size_t k = static_cast<std::size_t>(b.mx_start[at]) + j;
                            b.mx_l[k] = m[j].first;
                            b.mx_b[3 * k] = m[j].second.x;
                            b.mx_b[3 * k + 1] = m[j].second.y;
                            b.mx_b[3 * k + 2] = m[j].second.z;
                        }
                    }
                    if (sa < T.matrix_z.size()) {
                        const auto& m = T.matrix_z[sa];
                        for (std::size_t j = 0; j < m.size(); ++j) {
                            const std::size_t k = static_cast<std::size_t>(b.mz_start[at]) + j;
                            b.mz_l[k] = m[j].first;
                            b.mz_b[3 * k] = m[j].second.x;
                            b.mz_b[3 * k + 1] = m[j].second.y;
                            b.mz_b[3 * k + 2] = m[j].second.z;
                        }
                    }
                    if (sa < T.first_rays.size()) {
                        b.first_rays[3 * at] = T.first_rays[sa].x;
                        b.first_rays[3 * at + 1] = T.first_rays[sa].y;
                        b.first_rays[3 * at + 2] = T.first_rays[sa].z;
                    } else {
                        b.first_rays[3 * at] = b.first_rays[3 * at + 1] = b.first_rays[3 * at + 2] = 0.0f;
                    }
                }
            }

            // A sparse block as `make_sparse_block` makes it: the triplets ordered by the group of their column
            // (stable). Where the columns already come in the order of their groups (the case of every block of this
            // kind) the order is the given one and only the starts are counted; else the host's own.
            SparseBlock build_block(const int* rows, const int* cols, const float* vals3, long n, const int* group_of,
                                    int ncols, int groups, long* regrouped) {
                SparseBlock out;
                out.group_begin.assign(static_cast<std::size_t>(groups) + 1, 0);
                bool ordered = true;
                int previous = 0;
                for (long k = 0; k < n; ++k) {
                    const int c = cols[k];
                    if (c < 0 || c >= ncols) {
                        ordered = false;
                        break;
                    }
                    const int g = group_of != nullptr ? group_of[c] : c;
                    if (g < 0 || g >= groups || g < previous) {
                        ordered = false;
                        break;
                    }
                    previous = g;
                    out.group_begin[static_cast<std::size_t>(g) + 1] += 1;
                }
                if (!ordered) {
#pragma omp atomic
                    *regrouped += 1;
                    std::vector<int> r(rows, rows + n), c(cols, cols + n), gc(static_cast<std::size_t>(ncols));
                    std::vector<Colour> v(static_cast<std::size_t>(n));
                    if (n > 0) {
                        std::memcpy(static_cast<void*>(v.data()), vals3, static_cast<std::size_t>(n) * sizeof(Colour));
                    }
                    for (int k = 0; k < ncols; ++k) {
                        gc[static_cast<std::size_t>(k)] = group_of != nullptr ? group_of[k] : k;
                    }
                    return make_sparse_block(r, c, v, gc, groups);
                }
                for (int g = 0; g < groups; ++g) {
                    out.group_begin[static_cast<std::size_t>(g) + 1] += out.group_begin[static_cast<std::size_t>(g)];
                }
                out.rows.assign(rows, rows + n);
                out.cols.assign(cols, cols + n);
                // one pass over the memory: the colours are copied in, not zeroed and then written
                static_assert(sizeof(Colour) == 3 * sizeof(float) && std::is_trivially_copyable_v<Colour>);
                out.vals.assign(reinterpret_cast<const Colour*>(vals3), reinterpret_cast<const Colour*>(vals3) + n);
                return out;
            }

            // The cell's product from the batch and the device's arrays into the host's containers, each sized once.
            void unpack_cell(const Batch& b, const BatchResult& r, int c, const HostCell& h, CellProduct* out,
                             long* regrouped) {
                const CellDev& cd = b.cell[static_cast<std::size_t>(c)];
                const int nin = cd.nin, nL = cd.nl, nA = cd.nl;
                const long col_in_end = cd.col0 + nin, col_end = cd.col0 + nin + nL;
                const auto arr_at = [&](long g) {
                    return static_cast<long>(g < b.ncol ? b.arr_start[static_cast<std::size_t>(g)] : b.narr);
                };
                const auto out_at = [&](long g) {
                    return static_cast<long>(g < b.ncol ? b.out_start[static_cast<std::size_t>(g)] : b.nout);
                };
                const long xa0 = arr_at(cd.col0), xa1 = arr_at(col_in_end), za1 = arr_at(col_end);
                const long xo0 = out_at(cd.col0), xo1 = out_at(col_in_end), zo1 = out_at(col_end);
                const long s0 = cd.st0, i0 = cd.in0;
                Operator& op = out->op;
                const auto u0 = Clock::now();
                // the arrival tables
                auto arrival = std::make_shared<ArrivalTables>();
                arrival->arriving = nA;
                arrival->leaving = nL;
                arrival->in_count = nin;
                arrival->area.assign(r.st_area.data() + s0, r.st_area.data() + s0 + nA);
                arrival->uniform.assign(r.st_uniform.data() + s0, r.st_uniform.data() + s0 + nA);
                arrival->leaving_of.assign(r.st_leaving_of.data() + s0, r.st_leaving_of.data() + s0 + nA);
                arrival->albedo.resize(static_cast<std::size_t>(nA));
                if (nA > 0) {
                    std::memcpy(static_cast<void*>(arrival->albedo.data()), r.st_albedo.data() + 3 * s0,
                                static_cast<std::size_t>(nA) * sizeof(Colour));
                }
                arrival->sx_row.assign(b.arr_idx.data() + xa0, b.arr_idx.data() + xa1);
                arrival->sx_col.assign(r.arr_col_local.data() + xa0, r.arr_col_local.data() + xa1);
                arrival->sx_val.assign(b.arr_tau.data() + xa0, b.arr_tau.data() + xa1);
                arrival->sz_row.assign(b.arr_idx.data() + xa1, b.arr_idx.data() + za1);
                arrival->sz_col.assign(r.arr_col_local.data() + xa1, r.arr_col_local.data() + za1);
                arrival->sz_val.assign(b.arr_tau.data() + xa1, b.arr_tau.data() + za1);
                auto& first_rays = op.part.first_rays.emplace(static_cast<std::size_t>(nin));
                if (nin > 0) {
                    std::memcpy(static_cast<void*>(first_rays.data()), r.first_rays_out.data() + 3 * i0,
                                static_cast<std::size_t>(nin) * sizeof(Colour));
                }
                op.part.sets.push_back({"patches", nL, 1});
                const SetId in{SetKind::IN, 0}, outset{SetKind::OUT, 0}, priv{SetKind::PRIVATE, 0};
                const int pieces = cd.npiece;
                const int* group_in = b.in_piece.data() + i0;
                const long sg0 = r.bs_range[static_cast<std::size_t>(2 * c)],
                           sg1 = r.bs_range[static_cast<std::size_t>(2 * c + 1)],
                           sg2 = r.bs_range[static_cast<std::size_t>(2 * c + 2)];
                const auto push = [&](SetId f, SetId t, Arrival arrives, SparseBlock&& sp) {
                    Block blk;
                    blk.from = f;
                    blk.to = t;
                    blk.arrival = arrives;
                    op.stored += static_cast<long>(sp.vals.size());
                    blk.payload = std::move(sp);
                    op.part.blocks.push_back(std::move(blk));
                };
                push(in, outset, Arrival::KEPT,
                     build_block(b.out_idx.data() + xo0, r.out_col_local.data() + xo0, r.out_val3.data() + 3 * xo0,
                                 xo1 - xo0, group_in, nin, pieces, regrouped));
                push(in, priv, Arrival::MIXED,
                     build_block(r.bs_row.data() + sg0, r.bs_col.data() + sg0, r.bs_val.data() + 3 * sg0, sg1 - sg0,
                                 group_in, nin, pieces, regrouped));
                push(priv, priv, Arrival::MIXED,
                     build_block(r.bs_row.data() + sg1, r.bs_col.data() + sg1, r.bs_val.data() + 3 * sg1, sg2 - sg1,
                                 nullptr, nL, nL, regrouped));
                push(priv, outset, Arrival::MIXED,
                     build_block(b.out_idx.data() + xo1, r.out_col_local.data() + xo1, r.out_val3.data() + 3 * xo1,
                                 zo1 - xo1, nullptr, nL, nL, regrouped));
                op.sx = static_cast<long>(xa1 - xa0);
                op.sz = static_cast<long>(za1 - xa1);
                op.ex = static_cast<long>(xo1 - xo0);
                op.ez = static_cast<long>(zo1 - xo1);
                {
                    long matrix = 0;
                    for (int a = 0; a < nA; ++a) {
                        matrix +=
                            b.mx_len[static_cast<std::size_t>(s0 + a)] + b.mz_len[static_cast<std::size_t>(s0 + a)];
                    }
                    op.matrix = matrix;
                }
                QuadratureMeasure measure;
                measure.in.assign(r.in_nu.data() + i0, r.in_nu.data() + i0 + nin);
                std::vector<Colour> priv_measure(static_cast<std::size_t>(nL));
                if (nL > 0) {
                    std::memcpy(static_cast<void*>(priv_measure.data()), r.priv_measure.data() + 3 * s0,
                                static_cast<std::size_t>(nL) * sizeof(Colour));
                }
                measure.sets.push_back(std::move(priv_measure));
                measure.private_blocks_by_law = r.by_law[static_cast<std::size_t>(c)] != 0;
                op.part.quadrature = std::move(measure);
                op.measure_gap = r.gap_max[static_cast<std::size_t>(c)];
                op.measure_gap_mean = r.gap_mean[static_cast<std::size_t>(c)];
                if (r.emits[static_cast<std::size_t>(c)] != 0) {
                    SourceVector e;
                    e.set = priv;
                    e.arrival_class = 0;
                    e.values.resize(static_cast<std::size_t>(nL));
                    if (nL > 0) {
                        std::memcpy(static_cast<void*>(e.values.data()), r.source.data() + 3 * s0,
                                    static_cast<std::size_t>(nL) * sizeof(Colour));
                    }
                    op.source.push_back(std::move(e));
                }
                op.arrival = arrival;

                const auto u1 = Clock::now();
                // the neighbour table
                out->neighbours.resize(static_cast<std::size_t>(2 * PatchSet::AXES * nL));
                if (nL > 0) {
                    std::memcpy(static_cast<void*>(out->neighbours.data()), r.nbt.data() + 6L * PatchSet::AXES * s0,
                                out->neighbours.size() * sizeof(Colour));
                }

                // the correction
                CorrectionViews v;
                v.nin = nin;
                v.nl = nL;
                v.na = nA;
                v.nout = h.entries->out_count();
                v.in_measure = b.in_measure.data() + i0;
                v.col_nu = b.col_nu.data() + cd.col0;
                v.nu_l = r.nu_l.data() + s0;
                v.first_rays = b.first_rays.data() + 3 * s0;
                v.in_stencil = r.in_stencil.data() + 4 * i0;
                v.in_width = r.in_width.data() + 4 * i0;
                v.in_reach = r.in_reach.data() + 4 * i0;
                v.l_stencil = r.l_stencil.data() + PatchSet::AXES * s0;
                v.l_width = r.l_width.data() + PatchSet::AXES * s0;
                v.l_reach = r.l_reach.data() + PatchSet::AXES * s0;
                v.patch_box = b.p_box.data() + cd.pt0;
                v.patch_lfirst = b.p_lfirst.data() + cd.pt0;
                v.npatch = cd.npatch;
                v.fit_count = r.fit_count.data() + s0;
                v.fit_off = b.st_fit_off.data() + s0;
                v.fit_q = r.fit_q.data();
                v.fit_c = r.fit_c.data();
                v.n[0] = xa1 - xa0;
                v.row[0] = b.arr_idx.data() + xa0;
                v.col[0] = r.arr_col_local.data() + xa0;
                v.mom[0] = r.arr_mom_out.data() + 5 * xa0;
                v.n[1] = xo1 - xo0;
                v.row[1] = b.out_idx.data() + xo0;
                v.col[1] = r.out_col_local.data() + xo0;
                v.mom[1] = r.out_mom_out.data() + 5 * xo0;
                v.n[2] = za1 - xa1;
                v.row[2] = b.arr_idx.data() + xa1;
                v.col[2] = r.arr_col_local.data() + xa1;
                v.mom[2] = r.arr_mom_out.data() + 5 * xa1;
                v.n[3] = zo1 - xo1;
                v.row[3] = b.out_idx.data() + xo1;
                v.col[3] = r.out_col_local.data() + xo1;
                v.mom[3] = r.out_mom_out.data() + 5 * xo1;
                v.mx_start = b.mx_start.data() + s0;
                v.mx_len = b.mx_len.data() + s0;
                v.mx_l = b.mx_l.data();
                v.mx_b = b.mx_b.data();
                v.mz_start = b.mz_start.data() + s0;
                v.mz_len = b.mz_len.data() + s0;
                v.mz_l = b.mz_l.data();
                v.mz_b = b.mz_b.data();
                v.residual = r.residual[static_cast<std::size_t>(c)];
                v.stored = static_cast<long>(nA) + 4 * (v.n[0] + v.n[1]) +
                           static_cast<long>(PatchSet::AXES) * (v.n[2] + v.n[3]);
                out->correction = CorrectionAccess::make(v);

                const auto u2 = Clock::now();
                // the locator and its answers
                std::vector<long> grid0(h.geometry->faces.size());
                {
                    long first = 0;
                    for (std::size_t f = 0; f < grid0.size(); ++f) {
                        grid0[f] = first;
                        first += static_cast<long>(h.geometry->faces[f].grid.nu) * h.geometry->faces[f].grid.nv;
                    }
                }
                const long grid_start =
                    cd.nface > 0 ? static_cast<long>(b.f_grid0[static_cast<std::size_t>(cd.fc0)]) : 0;
                LocatorViews lv{r.loc_first.data() + grid_start, r.loc_piece.data(), grid0.data(), cd.pc0};
                out->locator = EntryLocatorAccess::make(*h.geometry, *h.entries, lv);
                if (h.queries != nullptr) {
                    const std::size_t q0 = static_cast<std::size_t>(b.q0[static_cast<std::size_t>(c)]),
                                      q1 = static_cast<std::size_t>(b.q0[static_cast<std::size_t>(c) + 1]);
                    out->found.assign(r.q_result.data() + q0, r.q_result.data() + q1);
                    out->outs.assign(r.q_side.data() + q0, r.q_side.data() + q1);
                }
                const auto u3 = Clock::now();
                const auto us = [](Clock::time_point a, Clock::time_point b2) {
                    return std::chrono::duration_cast<std::chrono::microseconds>(b2 - a).count();
                };
                g_unpack_us[0] += us(u0, u1);
                g_unpack_us[1] += us(u1, u2);
                g_unpack_us[2] += us(u2, u3);
            }

        }  // namespace

        struct OperatorMaker::Impl {
            // One thing at a time: a room taken on a thread of its own and a call (or a release) never touch the arrays
            // together.
            std::mutex mutex;
            PinPolicy policy;
            long max_records;
            DeviceState state;
            Batch batch;
            BatchResult result;
        };

        OperatorMaker::OperatorMaker(long max_records, PinMode mode, std::size_t bulk) : impl_(new Impl()) {
            impl_->max_records = max_records;
            impl_->policy.mode = mode;
            impl_->policy.bulk = bulk;
        }
        OperatorMaker::~OperatorMaker() = default;

        namespace {

            // The batch's page-locked arrays sized for its counts (they only grow).
            void size_batch(Batch& b, bool host_fed) {
                const auto S = [](long n) { return static_cast<std::size_t>(n); };
                b.p_lfirst.resize(S(b.npatch));
                b.p_uniform.resize(S(b.npatch));
                b.p_box.resize(S(b.npatch));
                b.p_area.resize(S(b.npatch));
                b.p_measure.resize(S(b.npatch));
                b.p_emitted.resize(S(3 * b.npatch));
                b.p_frame.resize(S(9 * b.npatch));
                b.p_centroid.resize(S(3 * b.npatch));
                b.p_extent.resize(S(3 * b.npatch));
                b.p_rho.resize(S(3 * b.npatch));
                b.p_nb_start.resize(S(b.npatch));
                b.p_nb_len.resize(S(b.npatch));
                b.p_nb.resize(S(b.nnb));
                b.p_pv_start.resize(S(b.npatch));
                b.p_pv_len.resize(S(b.npatch));
                b.p_pv.resize(S(3 * b.npv));
                b.st_fit_off.resize(S(b.nst));
                b.in_piece.resize(S(b.nin));
                b.in_square.resize(S(b.nin));
                b.in_measure.resize(S(b.nin));
                b.in_gfirst.resize(S(b.npiece));
                b.in_gcount.resize(S(b.npiece));
                b.out_gfirst.resize(S(b.npiece));
                b.out_gcount.resize(S(b.npiece));
                b.pc_face.resize(S(b.npiece));
                b.pc_iu.resize(S(b.npiece));
                b.pc_iv.resize(S(b.npiece));
                b.pc_poly_start.resize(S(b.npiece));
                b.pc_poly_len.resize(S(b.npiece));
                b.pc_nb_start.resize(S(b.npiece));
                b.pc_nb_len.resize(S(b.npiece));
                b.poly_vtx_start.resize(S(b.npoly));
                b.poly_vtx_len.resize(S(b.npoly));
                b.vtx.resize(S(2 * b.nvtx));
                b.pn_piece.resize(S(b.npn));
                b.pn_length.resize(S(b.npn));
                b.f_eu.resize(S(3 * b.nface));
                b.f_ev.resize(S(3 * b.nface));
                b.f_lo.resize(S(2 * b.nface));
                b.f_hi.resize(S(2 * b.nface));
                b.f_frame.resize(S(9 * b.nface));
                b.f_nu.resize(S(b.nface));
                b.f_nv.resize(S(b.nface));
                b.f_grid0.resize(S(b.nface));
                b.q_face.resize(S(b.nq));
                b.q_st.resize(S(2 * b.nq));
                b.q_w.resize(S(3 * b.nq));
                if (host_fed) {
                    b.arr_start.resize(S(b.ncol));
                    b.arr_len.resize(S(b.ncol));
                    b.out_start.resize(S(b.ncol));
                    b.out_len.resize(S(b.ncol));
                    b.arr_idx.resize(S(b.narr));
                    b.arr_tau.resize(S(b.narr));
                    b.arr_mom.resize(S(5 * b.narr));
                    b.out_idx.resize(S(b.nout));
                    b.out_tau.resize(S(b.nout));
                    b.out_mom.resize(S(5 * b.nout));
                    b.col_nu.resize(S(b.ncol));
                    b.col_mean.resize(S(5 * b.ncol));
                    b.col_exact.resize(S(5 * b.ncol));
                    b.mx_start.resize(S(b.nst));
                    b.mx_len.resize(S(b.nst));
                    b.mz_start.resize(S(b.nst));
                    b.mz_len.resize(S(b.nst));
                    b.mx_l.resize(S(b.nmx));
                    b.mx_b.resize(S(3 * b.nmx));
                    b.mz_l.resize(S(b.nmz));
                    b.mz_b.resize(S(3 * b.nmz));
                    b.first_rays.resize(S(3 * b.nst));
                } else {
                    b.arr_start.resize(S(b.ncol));
                    b.arr_len.resize(S(b.ncol));
                    b.out_start.resize(S(b.ncol));
                    b.out_len.resize(S(b.ncol));
                    b.mx_start.resize(S(b.nst));
                    b.mx_len.resize(S(b.nst));
                    b.mz_start.resize(S(b.nst));
                    b.mz_len.resize(S(b.nst));
                    b.arr_idx.resize(S(b.narr));
                    b.arr_tau.resize(S(b.narr));
                    b.out_idx.resize(S(b.nout));
                    b.mx_l.resize(S(b.nmx));
                    b.mx_b.resize(S(3 * b.nmx));
                    b.mz_l.resize(S(b.nmz));
                    b.mz_b.resize(S(3 * b.nmz));
                    b.first_rays.resize(S(3 * b.nst));
                    b.col_nu.resize(S(b.ncol));
                    // what only the host-fed layout fills (tau's moments, exits' weights, the means) is given back: the
                    // device makes them
                    b.arr_mom.release();
                    b.out_tau.release();
                    b.out_mom.release();
                    b.col_mean.release();
                    b.col_exact.release();
                }
            }

            // Plans and fills the batch of the cells [from, to) and runs it; the products of the cells go to `products`
            // as their pieces come down.
            void run_chunk(OperatorMaker::Impl* im, const std::vector<HostCell>& cells, std::size_t from,
                           std::size_t to, const std::vector<CellCount>& counts, const TauDeviceProduct* tau,
                           std::vector<CellProduct>* products, DeviceReport* rep) {
                Batch& b = im->batch;
                const bool host_fed = tau == nullptr;
                auto t0 = Clock::now();
                const int C = static_cast<int>(to - from);
                b.cells = C;
                std::vector<CellOff> off(static_cast<std::size_t>(C));
                CellOff run;
                b.max_state = 1;
                b.settle = numerics().entry_settle;
                b.cell.resize(static_cast<std::size_t>(C));
                b.q0.resize(static_cast<std::size_t>(C) + 1);
                for (int c = 0; c < C; ++c) {
                    const CellCount& n = counts[from + static_cast<std::size_t>(c)];
                    off[static_cast<std::size_t>(c)] = run;
                    CellDev d{};
                    d.K = cells[from + static_cast<std::size_t>(c)].geometry->K;
                    d.nin = n.nin;
                    d.nl = n.nl;
                    d.npatch = n.npatch;
                    d.npiece = n.npiece;
                    d.nface = n.nface;
                    d.col0 = static_cast<int>(run.col0);
                    d.st0 = static_cast<int>(run.st0);
                    d.in0 = static_cast<int>(run.in0);
                    d.pt0 = static_cast<int>(run.pt0);
                    d.pc0 = static_cast<int>(run.pc0);
                    d.fc0 = static_cast<int>(run.fc0);
                    if (tau != nullptr) {
                        d.tn0 = tau->node_base[from + static_cast<std::size_t>(c)];
                        d.ta0 = tau->arrive_base[from + static_cast<std::size_t>(c)];
                        d.tl0 = tau->leave_base[from + static_cast<std::size_t>(c)];
                    }
                    b.cell[static_cast<std::size_t>(c)] = d;
                    b.q0[static_cast<std::size_t>(c)] = run.q0;
                    b.max_state = std::max(b.max_state, n.nl);
                    run.col0 += n.nin + n.nl;
                    run.st0 += n.nl;
                    run.in0 += n.nin;
                    run.pt0 += n.npatch;
                    run.pc0 += n.npiece;
                    run.fc0 += n.nface;
                    run.nb0 += n.nnb;
                    run.pv0 += n.npv;
                    run.poly0 += n.npoly;
                    run.vtx0 += n.nvtx;
                    run.pn0 += n.npn;
                    run.grid0 += n.ngrid;
                    run.q0 += n.nq;
                    run.fit0 += n.nfit;
                    run.arr0 += n.arr;
                    run.out0 += n.out;
                    run.mx0 += n.nmx;
                    run.mz0 += n.nmz;
                }
                b.q0[static_cast<std::size_t>(C)] = run.q0;
                b.ncol = run.col0;
                b.nst = run.st0;
                b.nin = run.in0;
                b.npatch = run.pt0;
                b.npiece = run.pc0;
                b.nface = run.fc0;
                b.nnb = run.nb0;
                b.npv = run.pv0;
                b.npoly = run.poly0;
                b.nvtx = run.vtx0;
                b.npn = run.pn0;
                b.ngrid = run.grid0;
                b.nq = run.q0;
                b.nfit = run.fit0;
                b.narr = run.arr0;
                b.nout = run.out0;
                b.nmx = run.mx0;
                b.nmz = run.mz0;
                size_batch(b, host_fed);
                // the host's tables, a cell a task (the largest first), and tau's columns and B in blocks of columns
                std::vector<int> order(static_cast<std::size_t>(C));
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](int x, int y) {
                    return counts[from + static_cast<std::size_t>(x)].nnb +
                               counts[from + static_cast<std::size_t>(x)].npv +
                               counts[from + static_cast<std::size_t>(x)].nvtx >
                           counts[from + static_cast<std::size_t>(y)].nnb +
                               counts[from + static_cast<std::size_t>(y)].npv +
                               counts[from + static_cast<std::size_t>(y)].nvtx;
                });
#pragma omp parallel for schedule(dynamic, 1)
                for (int k = 0; k < C; ++k) {
                    const int c = order[static_cast<std::size_t>(k)];
                    fill_static(b, cells[from + static_cast<std::size_t>(c)], off[static_cast<std::size_t>(c)]);
                }
                if (host_fed) {
#pragma omp parallel for schedule(dynamic, 1)
                    for (int c = 0; c < C; ++c) {
                        prefix_tau(b, cells[from + static_cast<std::size_t>(c)], off[static_cast<std::size_t>(c)],
                                   counts[from + static_cast<std::size_t>(c)]);
                    }
                    struct Task {
                        int c, kind, lo, hi;
                    };
                    std::vector<Task> tasks;
                    constexpr int BLOCK_OF = 2048;
                    for (int c = 0; c < C; ++c) {
                        const CellCount& n = counts[from + static_cast<std::size_t>(c)];
                        for (int g = 0; g < n.nin + n.nl; g += BLOCK_OF) {
                            tasks.push_back({c, 0, g, std::min(g + BLOCK_OF, n.nin + n.nl)});
                        }
                        for (int a = 0; a < n.nl; a += BLOCK_OF) {
                            tasks.push_back({c, 1, a, std::min(a + BLOCK_OF, n.nl)});
                        }
                    }
#pragma omp parallel for schedule(dynamic, 1)
                    for (long k = 0; k < static_cast<long>(tasks.size()); ++k) {
                        const Task& t = tasks[static_cast<std::size_t>(k)];
                        const HostCell& hc = cells[from + static_cast<std::size_t>(t.c)];
                        const CellOff& o = off[static_cast<std::size_t>(t.c)];
                        if (t.kind == 0) {
                            copy_columns(b, hc, o, counts[from + static_cast<std::size_t>(t.c)], t.lo, t.hi);
                        } else {
                            copy_states(b, hc, o, t.lo, t.hi);
                        }
                    }
                }
                rep->times.pack += seconds_since(t0);

                BatchResult& r = im->result;
                const auto unpack = [&](int c0, int c1) {
#pragma omp parallel for schedule(dynamic, 1)
                    for (int c = c0; c < c1; ++c) {
                        long regrouped = 0;
                        unpack_cell(b, r, c, cells[from + static_cast<std::size_t>(c)],
                                    &(*products)[from + static_cast<std::size_t>(c)], &regrouped);
                        if (regrouped != 0) {
#pragma omp atomic
                            rep->regrouped += regrouped;
                        }
                    }
                };
                run_batch(im->state, b, tau, &r, im->max_records, &rep->kernels, &rep->times, &rep->counts, unpack);
                rep->chunks += 1;
                rep->segments += r.nseg;
                rep->peak_bytes = std::max(rep->peak_bytes, r.peak_bytes);
            }

            std::vector<CellProduct> make_all(OperatorMaker::Impl* im, const std::vector<HostCell>& cells,
                                              const TauDeviceProduct* tau, DeviceReport* report) {
                DeviceReport local;
                DeviceReport& rep = report != nullptr ? *report : local;
                const std::lock_guard<std::mutex> lock(im->mutex);
                const PinPolicyScope policy(&im->policy);
                const auto t_all = Clock::now();
                for (auto& a : g_unpack_us) {
                    a = 0;
                }
                start_device(im->state, &rep.times);
                const long pin_before = pin_stats().micros.load();
                std::vector<CellProduct> products(cells.size());
                std::vector<CellCount> counts(cells.size());
                {
                    const auto t0 = Clock::now();
#pragma omp parallel for schedule(dynamic, 1)
                    for (long i = 0; i < static_cast<long>(cells.size()); ++i) {
                        counts[static_cast<std::size_t>(i)] =
                            count_cell(cells[static_cast<std::size_t>(i)], tau == nullptr);
                    }
                    rep.times.pack += seconds_since(t0);
                }
                std::size_t from = 0;
                while (from < cells.size()) {
                    std::size_t to = from;
                    long records = 0;
                    while (to < cells.size()) {
                        const CellCount& n = counts[to];
                        if (tau != nullptr) {
                            to = cells.size();  // the device-fed entry makes all the cells in one launch
                            break;
                        }
                        if (to > from && (records + n.records > im->max_records ||
                                          cells[to].geometry->K != cells[from].geometry->K)) {
                            break;
                        }
                        records += n.records;
                        ++to;
                    }
                    run_chunk(im, cells, from, to, counts, tau, &products, &rep);
                    from = to;
                }
                rep.times.pinned_alloc += static_cast<float>(pin_stats().micros.load() - pin_before) * 1.0e-6f;
                rep.times.unpack_blocks += static_cast<float>(g_unpack_us[0].load()) * 1.0e-6f;
                rep.times.unpack_correction += static_cast<float>(g_unpack_us[1].load()) * 1.0e-6f;
                rep.times.unpack_locator += static_cast<float>(g_unpack_us[2].load()) * 1.0e-6f;
                rep.records = rep.counts.records;
                rep.wall = seconds_since(t_all);
                return products;
            }

        }  // namespace

        Room OperatorMaker::room_for(const std::vector<HostCell>& cells, bool exact_tau,
                                     const TauBounds* bounds) const {
            Room r;
            r.cells = static_cast<long>(cells.size());
            for (const HostCell& h : cells) {
                const CellCount n = count_cell(h, exact_tau);
                r.ncol += n.nin + n.nl;
                r.nin += n.nin;
                r.nst += n.nl;
                r.npiece += n.npiece;
                r.npatch += n.npatch;
                r.nface += n.nface;
                r.ngrid += n.ngrid;
                r.nfit += n.nfit;
                r.nnb += n.nnb;
                r.npv += n.npv;
                r.npoly += n.npoly;
                r.nvtx += n.nvtx;
                r.npn += n.npn;
                r.nq += n.nq;
                r.narr += n.arr;
                r.nout += n.out;
                r.nmx += n.nmx;
                r.nmz += n.nmz;
                r.records += n.records;
            }
            if (!exact_tau && bounds != nullptr) {
                r.narr = r.nout = bounds->nslots;
                r.nmx = r.nmz = bounds->nstates + bounds->nlaw;
                r.records = std::min(impl_->max_records, 16 * r.narr);
            }
            return r;
        }

        void OperatorMaker::reserve(const Room& room, bool host_fed, DeviceReport* report) {
            DeviceReport local;
            DeviceReport& rep = report != nullptr ? *report : local;
            const std::lock_guard<std::mutex> lock(impl_->mutex);
            const PinPolicyScope policy(&impl_->policy);
            start_device(impl_->state, &rep.times);
            const long pin_before = pin_stats().micros.load();
            Batch& b = impl_->batch;
            b.cells = static_cast<int>(room.cells);
            b.ncol = room.ncol;
            b.nin = room.nin;
            b.nst = room.nst;
            b.npiece = room.npiece;
            b.npatch = room.npatch;
            b.nface = room.nface;
            b.ngrid = room.ngrid;
            b.nfit = room.nfit;
            b.nnb = room.nnb;
            b.npv = room.npv;
            b.npoly = room.npoly;
            b.nvtx = room.nvtx;
            b.npn = room.npn;
            b.nq = room.nq;
            b.narr = room.narr;
            b.nout = room.nout;
            b.nmx = room.nmx;
            b.nmz = room.nmz;
            b.cell.resize(static_cast<std::size_t>(room.cells));
            b.q0.resize(static_cast<std::size_t>(room.cells) + 1);
            size_batch(b, host_fed);
            size_result(&impl_->result, b, room.narr, room.nout, room.records, room.nq);
            impl_->result.bs_range.resize(static_cast<std::size_t>(2 * room.cells + 1));
            rep.times.pinned_alloc += static_cast<float>(pin_stats().micros.load() - pin_before) * 1.0e-6f;
            reserve_device(impl_->state, room, host_fed, impl_->max_records, &rep.times);
        }

        void OperatorMaker::release() {
            const std::lock_guard<std::mutex> lock(impl_->mutex);
            const PinPolicyScope policy(&impl_->policy);
            release_device(impl_->state);
            impl_->batch.~Batch();
            new (&impl_->batch) Batch();
            impl_->result.~BatchResult();
            new (&impl_->result) BatchResult();
        }

        DeviceHeld OperatorMaker::held() const {
            DeviceHeld h = held_device(impl_->state);
            h.plain = pin_stats().plain.load();
            return h;
        }

        std::vector<CellProduct> OperatorMaker::make_from_host(const std::vector<HostCell>& cells,
                                                               DeviceReport* report) {
            return make_all(impl_.get(), cells, nullptr, report);
        }

        std::vector<CellProduct> OperatorMaker::make_from_device(const std::vector<HostCell>& cells,
                                                                 const TauDeviceProduct& tau, DeviceReport* report) {
            return make_all(impl_.get(), cells, &tau, report);
        }

        // ---- tau's product made from the host's Tau, in tau's layout, on the device ----

        EmulatedTau::EmulatedTau(const std::vector<HostCell>& cells) {
            std::vector<int> slot_start{0}, slot_dest;
            std::vector<float> slot_tau, slot_mom, node_exact, node_mean, node_xy, arrived, arrived_x, arrived_z,
                albedo, rays;
            std::vector<unsigned char> active;
            std::vector<TauLawD> law[2];
            long nstates = 0;
            for (const HostCell& h : cells) {
                const Tau& T = *h.tau;
                const PatchSet& P = *h.patches;
                const int nin = h.entries->in_count(), nL = P.leaving_count(), nA = P.arriving_count();
                product_.node_base.push_back(static_cast<int>(node_exact.size()));
                product_.arrive_base.push_back(static_cast<int>(nstates));
                product_.leave_base.push_back(static_cast<int>(nstates));
                for (int s = 0; s < nin + nL; ++s) {
                    const Column& col = column_of(T, nin, s);
                    for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                        slot_dest.push_back(col.arrive[k]);
                        slot_tau.push_back(col.arrive_tau[k]);
                        slot_mom.insert(slot_mom.end(), col.arrive_mom[k].begin(), col.arrive_mom[k].end());
                    }
                    for (std::size_t k = 0; k < col.out.size(); ++k) {
                        slot_dest.push_back(nA + col.out[k]);
                        slot_tau.push_back(col.out_tau[k]);
                        slot_mom.insert(slot_mom.end(), col.out_mom[k].begin(), col.out_mom[k].end());
                    }
                    slot_start.push_back(static_cast<int>(slot_dest.size()));
                    node_exact.push_back(col.nu);
                    node_mean.insert(node_mean.end(), col.mean.begin(), col.mean.end());
                    active.push_back(col.nu > 0.0f ? 1 : 0);
                    node_xy.push_back(s < nin ? col.exact_mean[0] : 0.0f);
                    node_xy.push_back(s < nin ? col.exact_mean[1] : 0.0f);
                }
                for (int a = 0; a < nA; ++a) {
                    const std::size_t sa = static_cast<std::size_t>(a);
                    const Patch& Pt = P.patch(P.patch_of_arriving(a));
                    const auto& mx = T.matrix_x[sa];
                    const auto& mz = T.matrix_z[sa];
                    const std::size_t lead = Pt.uniform ? 1 : 0;
                    const bool has_x = mx.size() > lead, has_z = mz.size() > lead;
                    const Colour fr = sa < T.first_rays.size() ? T.first_rays[sa] : Colour{};
                    const bool rays_x = fr.x != 0.0f || fr.y != 0.0f || fr.z != 0.0f;
                    const bool total = sa < T.arrived.size() && T.arrived[sa] > 0.0f;
                    arrived.push_back(total ? 1.0f : 0.0f);
                    arrived_x.push_back(has_x || rays_x ? 1.0f : 0.0f);
                    arrived_z.push_back(has_z ? 1.0f : 0.0f);
                    const Colour rho = Pt.uniform && total && !mx.empty() ? mx[0].second : Colour{};
                    albedo.insert(albedo.end(), {rho.x, rho.y, rho.z});
                    rays.insert(rays.end(), {fr.x, fr.y, fr.z});
                    for (int fe = 0; fe < 2; ++fe) {
                        const auto& m = fe == 1 ? mx : mz;
                        for (std::size_t j = lead; j < m.size(); ++j) {
                            TauLawD rec{};
                            rec.l = product_.leave_base.back() + m[j].first;
                            rec.a = product_.arrive_base.back() + a;
                            rec.from_entry = fe;
                            rec.v[0] = m[j].second.x;
                            rec.v[1] = m[j].second.y;
                            rec.v[2] = m[j].second.z;
                            law[fe].push_back(rec);
                        }
                    }
                }
                nstates += nA;
            }
            std::vector<TauLawD> all = law[0];
            all.insert(all.end(), law[1].begin(), law[1].end());
            product_.nodes = static_cast<long>(node_exact.size());
            product_.nslots = static_cast<long>(slot_dest.size());
            product_.nstates = nstates;
            product_.nlaw = static_cast<long>(all.size());
            const auto put = [&](const auto& v) {
                using T = typename std::decay_t<decltype(v)>::value_type;
                T* at = nullptr;
                if (cudaMalloc(reinterpret_cast<void**>(&at), std::max<std::size_t>(v.size() * sizeof(T), 1)) !=
                    cudaSuccess) {
                    throw std::runtime_error("operator device: the emulated tau product does not fit");
                }
                blocks_.push_back(at);
                if (!v.empty()) {
                    cudaMemcpy(at, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
                }
                return at;
            };
            product_.slot_start = put(slot_start);
            product_.slot_dest = put(slot_dest);
            product_.slot_tau = put(slot_tau);
            product_.slot_mom = put(slot_mom);
            product_.node_exact = put(node_exact);
            product_.node_mean = put(node_mean);
            product_.node_active = put(active);
            product_.node_exact_xy = put(node_xy);
            product_.arrived = put(arrived);
            product_.arrived_x = put(arrived_x);
            product_.arrived_z = put(arrived_z);
            product_.albedo = put(albedo);
            product_.rays = put(rays);
            product_.law = put(all);
        }

        EmulatedTau::~EmulatedTau() {
            for (void* p : blocks_) {
                cudaFree(p);
            }
        }

    }  // namespace detail::op_device

}  // namespace bolt
