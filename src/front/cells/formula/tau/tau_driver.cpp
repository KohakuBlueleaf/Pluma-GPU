// compute_tau_device: tau of a batch of cells on the device (see
// tau_device.hpp). The host flattens the cells (tau_host.cpp), the walk
// (tau_walk.cu) makes the records of every line, the back end (tau_back.cu)
// reduces them, balances and hands out; what stays on the host is named in the
// report: the piece lattices and the states' own points (tau_host.cpp), the
// support graph's components, and, here, filling the host's own structures
// (Tau), the material's matrix B of the uniform sides, the sums of the
// quadrature's accounts, and the kind's hard tests (the host's text, over the
// product that came down).
#include <omp.h>

#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/formula/formula_constants.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/scene/texture.hpp"
#include "tau_back.hpp"
#include "tau_buffer.hpp"
#include "tau_device.hpp"
#include "tau_host.hpp"
#include "tau_law_run.hpp"
#include "tau_walk_run.hpp"

namespace bolt::tau {

    using namespace bolt;
    using namespace bolt::detail;

    namespace {

        using formula_constants::TEST_ULPS_PER_TERM;

        // THE SLOTS of the tables: by node (an in-entry, then a leaving state), the
        // destinations of its column, the arriving states first and then the
        // out-entries, as they are stored; `to` the node each belongs to and `rev` the
        // slot of the same pair seen from the other end
        // (-1 where the other end has no such pair).
        struct SlotGraph {
            std::vector<int> start, to, rev;
        };

        template <class NodeOf>
        SlotGraph slot_graph(const Tau& tau, int nin, int nodes, int nA, const NodeOf& node_of) {
            SlotGraph g;
            const auto column = [&](int s) -> const Column& {
                return s < nin ? tau.in_columns[static_cast<std::size_t>(s)]
                               : tau.leave_columns[static_cast<std::size_t>(s - nin)];
            };
            g.start.assign(static_cast<std::size_t>(nodes) + 1, 0);
            for (int s = 0; s < nodes; ++s) {
                const Column& col = column(s);
                g.start[static_cast<std::size_t>(s) + 1] =
                    g.start[static_cast<std::size_t>(s)] + static_cast<int>(col.arrive.size() + col.out.size());
            }
            g.to.assign(static_cast<std::size_t>(g.start.back()), 0);
            for (int s = 0; s < nodes; ++s) {
                const Column& col = column(s);
                int slot = g.start[static_cast<std::size_t>(s)];
                for (const int d : col.arrive) {
                    g.to[static_cast<std::size_t>(slot++)] = node_of(d);
                }
                for (const int o : col.out) {
                    g.to[static_cast<std::size_t>(slot++)] = node_of(o + nA);
                }
            }
            std::vector<int> by_to(g.to.size());
            for (int s = 0; s < nodes; ++s) {
                const auto first = by_to.begin() + g.start[static_cast<std::size_t>(s)];
                const auto last = by_to.begin() + g.start[static_cast<std::size_t>(s) + 1];
                std::iota(first, last, g.start[static_cast<std::size_t>(s)]);
                std::sort(first, last, [&](int a, int b) {
                    return g.to[static_cast<std::size_t>(a)] < g.to[static_cast<std::size_t>(b)];
                });
            }
            g.rev.assign(g.to.size(), -1);
            for (int s = 0; s < nodes; ++s) {
                for (int slot = g.start[static_cast<std::size_t>(s)]; slot < g.start[static_cast<std::size_t>(s) + 1];
                     ++slot) {
                    const int t = g.to[static_cast<std::size_t>(slot)];
                    const auto first = by_to.begin() + g.start[static_cast<std::size_t>(t)];
                    const auto last = by_to.begin() + g.start[static_cast<std::size_t>(t) + 1];
                    const auto at = std::lower_bound(
                        first, last, s, [&](int x, int value) { return g.to[static_cast<std::size_t>(x)] < value; });
                    if (at != last && g.to[static_cast<std::size_t>(*at)] == s) {
                        g.rev[static_cast<std::size_t>(slot)] = *at;
                    }
                }
            }
            return g;
        }

        // The kind's own hard tests of what is handed out (formula_tau.cpp 2212 to
        // 2398), over the product that came down.
        std::string hard_tests(Tau& tau, int nin, int nodes, int nA, const std::vector<Real>& exact,
                               const SlotGraph& graph, const std::vector<Real>& arrived_x,
                               const std::vector<Real>& arrived_z, const std::vector<long>& x_den_ops,
                               const std::vector<long>& z_den_ops, const std::vector<long>& x_num_terms,
                               const std::vector<long>& z_num_terms, const std::vector<Real>& x_den_mass,
                               const std::vector<Real>& z_den_mass, const std::vector<Real>& response_allowance,
                               long collector_count) {
            const auto column_of = [&](int source) -> const Column& {
                return source < nin ? tau.in_columns[static_cast<std::size_t>(source)]
                                    : tau.leave_columns[static_cast<std::size_t>(source - nin)];
            };
            (void)nA;
            const Real eps = std::numeric_limits<Real>::epsilon();
            std::string fault;
            const auto fail = [&](const std::string& what) {
                if (fault.empty()) {
                    fault = what;
                }
            };
            const auto where = [&](int s) {
                return s < nin ? "in-entry " + std::to_string(s) : "leaving state " + std::to_string(s - nin);
            };
            std::vector<Real> furnace(static_cast<std::size_t>(nodes), 0.0);
            for (int s = 0; s < nodes && fault.empty(); ++s) {
                const Column& col = column_of(s);
                const Real e = exact[static_cast<std::size_t>(s)];
                if (!(e > 0.0)) {
                    continue;
                }
                Real sum = col.sink + col.loss;
                if (!(col.sink >= 0.0) || !(col.loss >= 0.0)) {
                    fail("the sink or the quadrature loss of " + where(s) + " is negative or not a number");
                }
                const int first = graph.start[static_cast<std::size_t>(s)];
                const int arrive_count = static_cast<int>(col.arrive.size());
                for (std::size_t k = 0; k < col.arrive_tau.size() + col.out_tau.size(); ++k) {
                    const Real v =
                        k < col.arrive_tau.size() ? col.arrive_tau[k] : col.out_tau[k - col.arrive_tau.size()];
                    if (!(v >= 0.0)) {
                        fail("a transfer of " + where(s) + " is negative or not a number");
                    }
                    sum += v;
                    furnace[static_cast<std::size_t>(graph.to[static_cast<std::size_t>(first) + k])] += e * v;
                }
                const Real tol =
                    TEST_ULPS_PER_TERM * static_cast<Real>(col.arrive_tau.size() + col.out_tau.size() + 2) * eps;
                if (!(std::abs(sum - 1.0) <= tol)) {
                    fail("the transfers, the sink and the loss of " + where(s) + " sum to " + std::to_string(sum) +
                         ", not 1");
                }
                (void)arrive_count;
            }
            for (int s = 0; s < nodes && fault.empty(); ++s) {
                const Column& col = column_of(s);
                const Real e = exact[static_cast<std::size_t>(s)];
                if (!(e > 0.0)) {
                    continue;
                }
                const int first = graph.start[static_cast<std::size_t>(s)];
                for (std::size_t k = 0; k < col.arrive_tau.size() + col.out_tau.size(); ++k) {
                    const int slot = first + static_cast<int>(k);
                    const int back = graph.rev[static_cast<std::size_t>(slot)];
                    const int t = graph.to[static_cast<std::size_t>(slot)];
                    const Real v =
                        k < col.arrive_tau.size() ? col.arrive_tau[k] : col.out_tau[k - col.arrive_tau.size()];
                    if (back < 0) {
                        if (v > 0.0) {
                            fail("a transfer of " + where(s) + " to " + where(t) + " has no reverse pair");
                        }
                        continue;
                    }
                    const Column& other = column_of(t);
                    const std::size_t kb = static_cast<std::size_t>(back - graph.start[static_cast<std::size_t>(t)]);
                    const Real vb = kb < other.arrive_tau.size() ? other.arrive_tau[kb]
                                                                 : other.out_tau[kb - other.arrive_tau.size()];
                    const Real x = e * v, y = exact[static_cast<std::size_t>(t)] * vb;
                    if (!(std::abs(x - y) <= TEST_ULPS_PER_TERM * eps * (x + y))) {
                        fail("the pair " + where(s) + " and " + where(t) + " is not reciprocal in the measure: " +
                             std::to_string(x) + " against " + std::to_string(y));
                    }
                }
            }
            for (int s = 0; s < nodes && fault.empty(); ++s) {
                const Real e = exact[static_cast<std::size_t>(s)];
                if (!(e > 0.0)) {
                    continue;
                }
                const Column& col = column_of(s);
                const Real f = furnace[static_cast<std::size_t>(s)] / e;
                const Real tol = TEST_ULPS_PER_TERM *
                                 static_cast<Real>(graph.start[static_cast<std::size_t>(s) + 1] -
                                                   graph.start[static_cast<std::size_t>(s)] + 2) *
                                 eps;
                if (!(f >= 0.0 && f <= 1.0 + tol)) {
                    fail("the geometric furnace of " + where(s) + " is " + std::to_string(f) + ", outside [0, 1]");
                } else if (!(std::abs(f - (1.0 - col.sink - col.loss)) <= 4.0 * tol)) {
                    fail("the geometric furnace of " + where(s) + " is " + std::to_string(f) +
                         ", not 1 - sink - loss = " + std::to_string(1.0 - col.sink - col.loss));
                }
            }
            // The material's matrix: per channel non-negative, a column at most 1, and
            // what a source sends (the out-entries and the arrivals through B) at most 1.
            const auto channel = [](const Colour& c, int q) { return q == 0 ? c.x : q == 1 ? c.y : c.z; };
            // THE ROUNDING BOUND OF A COLUMN. The sum of the column of arriving state a
            // of B_x (with the first rays R) or of B_z is (the sum, over the arrivals at
            // a, of their weight times the weights of their lines) over the net arrival
            // weight D, accumulated in the type. A sum of m terms added one after the
            // other has the computed value (sum of t_k (1 + d_k)) with |d_k| <= m u / (1
            // - m u) = gamma_m, u = eps / 2 the unit roundoff of the type (Higham,
            // Accuracy and Stability of Numerical Algorithms, 2nd ed., 3.1 and 4.2); so
            // the relative error of the numerator, of non-negative terms, is at most
            // gamma_(2 n) (n terms, each the product of the weights and one addition) and
            // its entries' sum adds gamma_(entries); the denominator D is accumulated by
            // additions (of the arrivals the law answers; before they were added and
            // taken out again, which left M / D large), so its error is gamma_ops times
            // the sum M of the MAGNITUDES of the terms, relative to D that is gamma_ops M
            // / D (M = D where every term is a non-negative addition: the number of terms
            // bounds it). The partial sums of the collectors add one term each. The kind
            // keeps its allowance of TEST_ULPS_PER_TERM units of the last place for each
            // term (16 u: sixteen times the bound of the sum itself, for the tabulated
            // weights' own rounding), and counts the terms as they were accumulated. A
            // column is a mean of the arrivals' response sums, each at most 1 plus the
            // allowance of the passivity test of the arrival.
            const auto column_tolerance = [&](int a, bool x, std::size_t entries) {
                const std::size_t i = static_cast<std::size_t>(a);
                const Real net = x ? arrived_x[i] : arrived_z[i];
                const Real ops = static_cast<Real>((x ? x_den_ops[i] : z_den_ops[i]) + collector_count + 1);
                const Real mass = x ? x_den_mass[i] : z_den_mass[i];
                const Real terms = static_cast<Real>((x ? x_num_terms[i] : z_num_terms[i]) +
                                                     collector_count * (static_cast<long>(entries) + 1));
                Real count = 2.0 * terms + static_cast<Real>(entries) + 3.0;
                if (net > 0.0) {
                    count += ops * std::max<Real>(1.0, mass / net);
                }
                return TEST_ULPS_PER_TERM * count * eps + response_allowance[i];
            };
            for (int which = 0; which < 2 && fault.empty(); ++which) {
                const auto& matrix = which == 0 ? tau.matrix_x : tau.matrix_z;
                for (int a = 0; a < nA && fault.empty(); ++a) {
                    Colour column = which == 0 ? tau.first_rays[static_cast<std::size_t>(a)] : Colour{};
                    if (!(column.x >= 0 && column.y >= 0 && column.z >= 0)) {
                        fail("invalid first-ray response at arriving state " + std::to_string(a));
                    }

                    for (const auto& [l, b] : matrix[static_cast<std::size_t>(a)]) {
                        if (!(b.x >= 0.0 && b.y >= 0.0 && b.z >= 0.0)) {
                            fail(std::string("B_") + (which == 0 ? "x" : "z") + " of arriving state " +
                                 std::to_string(a) + " is negative or not a number");
                        }
                        column = column + b;
                    }
                    const Real tol = column_tolerance(a, which == 0, matrix[static_cast<std::size_t>(a)].size());
                    for (int q = 0; q < 3; ++q) {
                        if (!(channel(column, q) <= 1.0 + tol)) {
                            fail(std::string("the column of B_") + (which == 0 ? "x" : "z") + " of arriving state " +
                                 std::to_string(a) + " sums to " + std::to_string(channel(column, q)) + " in channel " +
                                 std::to_string(q) + ", above 1");
                        }
                    }
                }
            }
            for (int s = 0; s < nodes && fault.empty(); ++s) {
                const Column& col = column_of(s);
                const auto& matrix = s < nin ? tau.matrix_x : tau.matrix_z;
                Colour sent{};
                for (const Real v : col.out_tau) {
                    sent = sent + Colour{v, v, v};
                }
                for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                    if (s < nin) {
                        sent = sent + col.arrive_tau[k] * tau.first_rays[static_cast<std::size_t>(col.arrive[k])];
                    }
                    for (const auto& [l, b] : matrix[static_cast<std::size_t>(col.arrive[k])]) {
                        sent = sent + col.arrive_tau[k] * b;
                    }
                }
                // What the column's transfers, sink and loss add up to (the test above),
                // the columns of B and of the first rays that it takes weights of (their
                // own bounds), and the additions of this sum.
                Real tol = TEST_ULPS_PER_TERM * static_cast<Real>(col.arrive.size() + col.out.size() + 2) * eps;
                Real outer_terms = static_cast<Real>(col.out.size() + 2);
                Real worst_column = 0.0;
                for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                    const std::size_t entries = matrix[static_cast<std::size_t>(col.arrive[k])].size();
                    outer_terms += static_cast<Real>(entries + 2);
                    worst_column = std::max(worst_column, column_tolerance(col.arrive[k], s < nin, entries));
                }
                tol += TEST_ULPS_PER_TERM * 2.0 * outer_terms * eps + worst_column;
                for (int q = 0; q < 3; ++q) {
                    if (!(channel(sent, q) <= 1.0 + tol)) {
                        fail("what " + where(s) + " sends (exits and B S) is " + std::to_string(channel(sent, q)) +
                             " in channel " + std::to_string(q) + ", above 1");
                    }
                }
            }
            if (tau.table_fault.empty()) {
                tau.table_fault = fault;
            }
            return tau.table_fault;
        }

    } // namespace

    namespace {
        // What the hand-over keeps on the device.
        struct KeptHolder {
            BackKept back;
            DeviceBuf<TauLawRec> law;
            DeviceBuf<float> exact_xy;
        };
    } // namespace

    // The call's room in bytes, from the counts that size it.
    static std::size_t room_bytes(std::size_t pieces, long long lines) {
        return pieces * sizeof(TauPiece) + static_cast<std::size_t>(lines) * 800;
    }

    // The scene's textures and the rough and coat tables on the device: made once, on the thread that takes the room
    // where there is one, beside the flattening.
    struct StaticTables {
        DeviceBuf<long long> tex_rec;
        DeviceBuf<unsigned char> tex_bytes;
        DeviceBuf<float> srgb, ra1, ra5, rm1, rm5, rcum, rtotal, cm1, cm5, cscatter, cdiffuse, clambert;
        double seconds = 0.0;
        void build(const Scene& scene) {
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<long long> rec;
            std::vector<unsigned char> bytes;
            for (const Texture& t : scene.textures) {
                rec.push_back(t.image.width);
                rec.push_back(t.image.height);
                rec.push_back(t.image.channels);
                rec.push_back(static_cast<long long>(t.wrap_u));
                rec.push_back(static_cast<long long>(t.wrap_v));
                rec.push_back(t.nearest ? 1 : 0);
                rec.push_back(static_cast<long long>(bytes.size()));
                bytes.insert(bytes.end(), t.image.bytes.begin(), t.image.bytes.end());
            }
            std::vector<float> srgb_table(256);
            for (int k = 0; k < 256; ++k) {
                srgb_table[static_cast<std::size_t>(k)] = srgb_to_linear(k);
            }
            const RoughTableData rt = rough_table_data();
            const std::size_t n2 = static_cast<std::size_t>(rt.nodes) * static_cast<std::size_t>(rt.nodes),
                              n1 = static_cast<std::size_t>(rt.nodes);
            tex_rec.upload(rec);
            tex_bytes.upload(bytes);
            srgb.upload(srgb_table);
            ra1.upload(std::vector<float>(rt.a1, rt.a1 + n2));
            ra5.upload(std::vector<float>(rt.a5, rt.a5 + n2));
            rm1.upload(std::vector<float>(rt.mean1, rt.mean1 + n1));
            rm5.upload(std::vector<float>(rt.mean5, rt.mean5 + n1));
            rcum.upload(std::vector<float>(rt.cumulative, rt.cumulative + n2));
            rtotal.upload(std::vector<float>(rt.total, rt.total + n1));
            const CoatTableData ct = coat_table_data();
            const std::size_t n3 = n2 * n1;
            cm1.upload(std::vector<float>(ct.m1, ct.m1 + n3));
            cm5.upload(std::vector<float>(ct.m5, ct.m5 + n3));
            cscatter.upload(std::vector<float>(ct.scatter, ct.scatter + n3));
            cdiffuse.upload(std::vector<float>(ct.diffuse, ct.diffuse + n3));
            clambert.upload(std::vector<float>(ct.lambert, ct.lambert + n2));
            seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
    };

    // What tau_take_room hands back.
    struct EarlyRoom {
        std::shared_ptr<StaticTables> statics;
        std::shared_ptr<TauPre> pre;
        std::size_t bytes = 0;
        double seconds = 0.0;
    };

    // The product entry's controls and results (null for the entries that fill the host's Tau).
    struct ProductCtl {
        const TauProductOptions* options = nullptr;
        TauCounts counts;
        float counts_ms = 0.0f;
        bool finite = true;
    };

    static std::vector<Tau> compute_impl(const std::vector<TauCellInput>& cells, TauDeviceReport* report, TauKept* kept,
                                         ProductCtl* product = nullptr) {
        TauAccount& acc = account();
        resolve_clocks(); // (laps of an earlier call that was left by an exception)
        acc.kernels.clear();
        acc.host_ms.clear();
        acc.allocations = acc.releases = 0;
        acc.allocation_ms = 0.0f;
        acc.peak = acc.live;
        const auto t_begin = std::chrono::steady_clock::now();
        const int C = static_cast<int>(cells.size());
        TauHostData H;
        std::size_t early_bytes = 0;
        std::shared_ptr<StaticTables> statics;
        {
            // The room of the call is taken beside the flattening: from the counts the cells' inputs give (what the
            // lines make: the records, the tasks, the law's chunk buffers; a little under the peak of the calls so
            // far), on a thread of its own, or already taken by the caller (tau_take_room); the blocks of the call are
            // cut from it.
            const auto t_wall = std::chrono::steady_clock::now();
            std::shared_ptr<TauPre> pre;
            std::thread taker, tabler;
            std::exception_ptr tabler_error;
            const bool early_tables = std::getenv("TAU_STATIC_LATE") == nullptr;
            std::exception_ptr taker_error;
            if (product != nullptr && product->options != nullptr && product->options->early != nullptr) {
                const std::shared_ptr<EarlyRoom> early = std::static_pointer_cast<EarlyRoom>(product->options->early);
                pre = early->pre;
                early_bytes = early->bytes;
                statics = early->statics;
            } else {
                {
                    HostClock hc("early: refusal, lattices, line counts (host)");
                    pre = prepare_batch(cells);
                }
                early_bytes = room_bytes(prepared_pieces(*pre), prepared_lines(*pre));
                int device = 0;
                check(cudaGetDevice(&device), "device");
                if (early_tables) {
                    statics = std::make_shared<StaticTables>();
                }
                taker = std::thread([&taker_error, early_bytes, device] {
                    try {
                        check(cudaSetDevice(device), "device");
                        tau_reserve(early_bytes);
                    } catch (...) {
                        taker_error = std::current_exception();
                    }
                });
                if (statics != nullptr) {
                    // (a second thread: the tables and the room are two independent first uses of the device)
                    tabler = std::thread([&tabler_error, device, statics, &cells] {
                        try {
                            check(cudaSetDevice(device), "device");
                            statics->build(*cells.front().scene);
                        } catch (...) {
                            tabler_error = std::current_exception();
                        }
                    });
                }
            }
            try {
                HostClock hc("flatten: the cells' tables, piece lattices, own points, trees (host)");
                H = flatten_batch(cells, pre.get());
            } catch (...) {
                if (taker.joinable()) {
                    taker.join();
                }
                if (tabler.joinable()) {
                    tabler.join();
                }
                throw;
            }
            {
                HostClock hc("device: the pool's room for the call, waited for (host)");
                if (taker.joinable()) {
                    taker.join();
                }
                if (tabler.joinable()) {
                    tabler.join();
                }
                if (taker_error) {
                    std::rethrow_exception(taker_error);
                }
                if (tabler_error) {
                    std::rethrow_exception(tabler_error);
                }
            }
            // ONE lap for the whole: the laps named "flatten: ..." are nested (a lap holds laps), their sum is more
            // than the time
            acc.host_ms
                ["WALL of the flattening with the room and the tables beside it (host; one lap, the others nest)"] =
                std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_wall).count();
        }
        {
            HostClock hc("device: the pool's room for the call (host)");
            const std::size_t exact = room_bytes(H.piece.size(), H.total_lines);
            acc.host_ms["room taken early (MB, not ms)"] = static_cast<float>(early_bytes) / 1048576.0f;
            acc.host_ms["room the call asks (MB, not ms)"] = static_cast<float>(exact) / 1048576.0f;
            tau_reserve(exact);
        }
        // ---- upload
        DeviceBuf<TauCellDesc> d_desc;
        DeviceBuf<TauPiece> d_piece;
        DeviceBuf<TauPatch> d_patch;
        DeviceBuf<TauPieceFind> d_pfind;
        DeviceBuf<TauFrag> d_frag;
        DeviceBuf<float2> d_st_poly, d_pts, d_pos_st;
        DeviceBuf<signed char> d_sign;
        DeviceBuf<int> d_cross_plane;
        DeviceBuf<TauPlane> d_plane;
        DeviceBuf<TauFace> d_face;
        DeviceBuf<TauPoly> d_poly;
        DeviceBuf<int> d_grid_start, d_grid_count, d_grid_piece, d_epiece_frag, d_in_piece, d_in_square, d_out_piece,
            d_out_square, d_patch_of_arrive, d_patch_of_leave, d_in_cell, d_arrive_cell, d_leaving_of_arrive,
            d_arriving_of_leave, d_pos_start_patch, d_pos_start_piece, d_in_line_first, d_own_line_first,
            d_own_point_first, d_own_points, d_own_piece, d_member, d_root;
        DeviceBuf<TauEPiece> d_epiece;
        DeviceBuf<float> d_family, d_state_measure, d_pos_w;
        DeviceBuf<float3> d_own_q;
        DeviceBuf<TauTreeNode> d_node, d_bnode;
        DeviceBuf<int> d_bmember, d_broot;
        DeviceBuf<int> d_overflow, d_diag, d_face_piece, d_rejected_count;
        DeviceBuf<TauRejected> d_rejected;
        constexpr int REJECTED_ROOM = 200000;
        DeviceBuf<TauLedger> d_ledger;
        {
            TauClock clock("upload of the cells' tables");
            d_desc.upload(H.desc);
            d_piece.upload(H.piece);
            d_patch.upload(H.patch);
            d_pfind.upload(H.pfind);
            d_frag.upload(H.frag);
            d_st_poly.upload(H.st_poly);
            d_pts.upload(H.pts);
            d_pos_st.upload(H.pos_st);
            d_sign.upload(H.sign);
            d_cross_plane.upload(H.cross_plane);
            d_plane.upload(H.plane);
            d_face.upload(H.face);
            d_poly.upload(H.poly);
            d_grid_start.upload(H.grid_start);
            d_grid_count.upload(H.grid_count);
            d_grid_piece.upload(H.grid_piece);
            d_epiece_frag.upload(H.epiece_frag);
            d_in_piece.upload(H.in_piece);
            d_in_square.upload(H.in_square);
            d_out_piece.upload(H.out_piece);
            d_out_square.upload(H.out_square);
            d_patch_of_arrive.upload(H.patch_of_arrive);
            d_patch_of_leave.upload(H.patch_of_leave);
            d_in_cell.upload(H.in_cell);
            d_arrive_cell.upload(H.arrive_cell);
            d_leaving_of_arrive.upload(H.leaving_of_arrive);
            d_arriving_of_leave.upload(H.arriving_of_leave);
            d_pos_start_patch.upload(H.pos_start_patch);
            d_pos_start_piece.upload(H.pos_start_piece);
            d_in_line_first.upload(H.in_line_first);
            d_own_line_first.upload(H.own_line_first);
            d_own_point_first.upload(H.own_point_first);
            d_own_points.upload(H.own_points);
            d_own_piece.upload(H.own_piece);
            d_member.upload(H.member);
            d_root.upload(H.root);
            d_epiece.upload(H.epiece);
            d_family.upload(H.family);
            d_state_measure.upload(H.state_measure);
            d_pos_w.upload(H.pos_w);
            d_own_q.upload(H.own_q);
            d_node.upload(H.node);
            d_bnode.upload(H.bnode);
            d_bmember.upload(H.bmember);
            d_broot.upload(H.broot);
            d_overflow.allocate(1);
            d_overflow.zero();
            d_diag.allocate(3);
            d_diag.zero();
            d_face_piece.upload(H.face_piece);
            d_rejected_count.allocate(1);
            d_rejected_count.zero();
            d_rejected.allocate(REJECTED_ROOM);
            d_ledger.allocate(static_cast<std::size_t>(C));
            d_ledger.zero();
            check(cudaDeviceSynchronize(), "upload");
            clock.stop(0);
        }
        WalkIn X{};
        X.S.cells = C;
        X.S.cell = d_desc.get();
        X.S.piece = d_piece.get();
        X.S.patch = d_patch.get();
        X.S.pfind = d_pfind.get();
        X.S.frag = d_frag.get();
        X.S.st_poly = d_st_poly.get();
        X.S.sign = d_sign.get();
        X.S.cross_plane = d_cross_plane.get();
        X.S.plane = d_plane.get();
        X.S.face = d_face.get();
        X.S.pts = d_pts.get();
        X.S.poly = d_poly.get();
        X.W.grid_start = d_grid_start.get();
        X.W.grid_count = d_grid_count.get();
        X.W.grid_piece = d_grid_piece.get();
        X.W.epiece = d_epiece.get();
        X.W.epiece_frag = d_epiece_frag.get();
        X.W.in_piece = d_in_piece.get();
        X.W.in_square = d_in_square.get();
        X.W.out_piece = d_out_piece.get();
        X.W.out_square = d_out_square.get();
        X.W.patch_of_arrive = d_patch_of_arrive.get();
        X.W.patch_of_leave = d_patch_of_leave.get();
        X.W.in_cell = d_in_cell.get();
        X.W.arrive_cell = d_arrive_cell.get();
        X.W.leaving_of_arrive = d_leaving_of_arrive.get();
        X.W.arriving_of_leave = d_arriving_of_leave.get();
        X.W.family = d_family.get();
        X.W.state_measure = d_state_measure.get();
        X.W.pos_st = d_pos_st.get();
        X.W.pos_w = d_pos_w.get();
        X.W.pos_start_patch = d_pos_start_patch.get();
        X.W.pos_start_piece = d_pos_start_piece.get();
        X.W.in_line_first = d_in_line_first.get();
        X.W.own_line_first = d_own_line_first.get();
        X.W.own_point_first = d_own_point_first.get();
        X.W.own_points = d_own_points.get();
        X.W.own_q = d_own_q.get();
        X.W.own_piece = d_own_piece.get();
        X.W.node = d_node.get();
        X.W.member = d_member.get();
        X.W.root = d_root.get();
        X.W.bnode = d_bnode.get();
        X.W.bmember = d_bmember.get();
        X.W.broot = d_broot.get();
        X.W.cells = C;
        X.W.n_in = H.n_in;
        X.W.n_arrive = H.n_arrive;
        X.W.n_leave = H.n_leave;
        X.W.entry_lines = H.entry_lines;
        X.W.total_lines = H.total_lines;
        X.W.entry_settle = static_cast<float>(numerics().entry_settle);
        X.W.overflow = d_overflow.get();
        X.W.diag = std::getenv("TAU_EDGE_COUNT") != nullptr ? d_diag.get() : nullptr;
        X.S.law = H.law;
        // the scene's textures and the rough law's tables (the host library's own numbers): made on the early thread
        // where there is one (StaticTables), else here
        if (statics == nullptr) {
            statics = std::make_shared<StaticTables>();
            statics->build(*cells.front().scene);
        }
        acc.host_ms["upload of the textures and the rough law's tables (host, on the early thread when there is one)"] =
            static_cast<float>(statics->seconds * 1.0e3);
        X.S.tex_rec = statics->tex_rec.get();
        X.S.tex_bytes = statics->tex_bytes.get();
        X.S.srgb = statics->srgb.get();
        X.S.rough_a1 = statics->ra1.get();
        X.S.rough_a5 = statics->ra5.get();
        X.S.rough_mean1 = statics->rm1.get();
        X.S.rough_mean5 = statics->rm5.get();
        X.S.rough_cumulative = statics->rcum.get();
        X.S.rough_total = statics->rtotal.get();
        X.S.rough_alpha_min = static_cast<float>(numerics().rough_alpha_min);
        X.S.coat_m1 = statics->cm1.get();
        X.S.coat_m5 = statics->cm5.get();
        X.S.coat_scatter = statics->cscatter.get();
        X.S.coat_diffuse = statics->cdiffuse.get();
        X.S.coat_lambert = statics->clambert.get();
        X.S.face_piece = d_face_piece.get();
        X.W.rejected = d_rejected.get();
        X.W.rejected_count = d_rejected_count.get();
        X.W.rejected_room = REJECTED_ROOM;

        WalkRecords rec;
        run_walk(X, H.total_lines, d_ledger.get(), &rec);
        {
            int over = 0;
            check(cudaMemcpy(&over, d_overflow.get(), sizeof(int), cudaMemcpyDeviceToHost), "overflow flag");
            if (over != 0) {
                throw std::runtime_error("formula tau on the device: a line crosses more "
                                         "of the content than the walk has room for (" +
                                         std::to_string(MAX_CROSSINGS) + " and more); not approximated");
            }
        }
        // ---- the law at the arrivals (one flat batch of tasks)
        std::vector<TauLawRec> h_laws;
        auto holder = std::make_shared<KeptHolder>();
        long long kept_nlaw = 0;
        std::vector<TauLobeAcc> h_lobe;
        std::vector<TauRejected> h_rejected;
        std::vector<TauTraceRec> h_trace;
        std::vector<float> h_leaf_sums;
        std::vector<int> h_leaf_cell;
        long long lobe_stride = 0, law_lines = 0;
        if (rec.n_task > 0) {
            int max_lu = 1, nmat = 0;
            for (const TauCellDesc& d : H.desc) {
                max_lu = std::max(max_lu, d.l_u);
            }
            if (max_lu > 8) {
                throw std::invalid_argument(
                    "formula tau on the device: a lattice of the law's numbers above 8 x 8 (not on the device)");
            }
            for (const TauPiece& p : H.piece) {
                nmat = std::max(nmat, p.material + 1);
            }
            lobe_stride = static_cast<long long>(nmat) * 16;
            DeviceBuf<TauLobeAcc> d_lobe(static_cast<std::size_t>(C) * static_cast<std::size_t>(lobe_stride));
            d_lobe.zero();
            LawRecords law;
            DeviceBuf<TauTraceRec> d_trace;
            const bool tracing = std::getenv("TAU_TRACE") != nullptr;
            X.S.trace = nullptr;
            if (tracing) {
                d_trace.allocate(static_cast<std::size_t>(rec.n_task));
                d_trace.zero();
                X.S.trace = d_trace.get();
            }
            run_law(X, rec.task.get(), rec.n_task, max_lu, d_ledger.get(), d_lobe.get(), lobe_stride, &law);
            if (tracing && product == nullptr) {
                h_trace = d_trace.download();
            }
            h_leaf_sums = law.leaf_sums;
            h_leaf_cell = law.leaf_cell;
            {
                int nrej = 0;
                check(cudaMemcpy(&nrej, d_rejected_count.get(), sizeof(int), cudaMemcpyDeviceToHost), "rejected count");
                nrej = std::min(nrej, REJECTED_ROOM);
                if (nrej > 0) {
                    h_rejected = d_rejected.download(0, static_cast<std::size_t>(nrej));
                }
            }
            DeviceBuf<TauArrivalRec> combined(static_cast<std::size_t>(rec.n_arr + law.n_arr));
            if (rec.n_arr > 0) {
                check(cudaMemcpy(combined.get(), rec.arr.get(),
                                 static_cast<std::size_t>(rec.n_arr) * sizeof(TauArrivalRec), cudaMemcpyDeviceToDevice),
                      "arrivals");
            }
            check(cudaMemcpy(combined.get() + rec.n_arr, law.arr.get(),
                             static_cast<std::size_t>(law.n_arr) * sizeof(TauArrivalRec), cudaMemcpyDeviceToDevice),
                  "arrivals");
            rec.n_arr += law.n_arr;
            rec.arr = std::move(combined);
            if (product == nullptr) {
                h_laws = law.laws.download(0, static_cast<std::size_t>(law.n_law));
            }
            if (kept != nullptr) {
                holder->law = std::move(law.laws);
                kept_nlaw = law.n_law;
            }
            h_lobe = d_lobe.download();
            law_lines = law.law_lines;
            rec.task.release();
        }
        if (X.W.diag != nullptr) {
            const std::vector<int> dg = d_diag.download();
            std::printf("EDGE COUNT: lines compared %d, lines whose crossing sets differ between the host's "
                        "ray_triangle and a watertight test %d, lines with an edge function exactly 0 %d\n",
                        dg[0], dg[1], dg[2]);
        }
        const std::vector<TauLedger> ledger = d_ledger.download();
        const long long n_tri_records = rec.n_tri;
        // the tables of the walk are not read again
        d_piece.release();
        d_pfind.release();
        d_frag.release();
        d_node.release();
        d_member.release();
        d_pos_st.release();
        d_pos_w.release();
        const auto t_call_start = t_begin;
        std::function<void(long long)> on_slots;
        if (product != nullptr) {
            on_slots = [&](long long nslots) {
                product->counts = TauCounts{H.n_nodes, nslots, H.n_arrive, kept_nlaw};
                product->counts_ms =
                    std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_call_start).count();
                if (product->options != nullptr && product->options->on_counts) {
                    product->options->on_counts(product->counts);
                }
            };
        }
        BackOut B = run_back(H, &rec, kept != nullptr ? &holder->back : nullptr, product == nullptr, on_slots);

        // ---- the host's own structures
        struct LawItem {
            int from_entry, a, l;
            Colour v;
        };
        std::vector<std::vector<LawItem>> cell_laws(static_cast<std::size_t>(C));
        for (const TauLawRec& r : h_laws) {
            const int c = H.arrive_cell[static_cast<std::size_t>(r.a)];
            const TauCellDesc& d = H.desc[static_cast<std::size_t>(c)];
            cell_laws[static_cast<std::size_t>(c)].push_back(
                {r.from_entry, r.a - d.arrive_base, r.l - d.leave_base, Colour{r.v[0], r.v[1], r.v[2]}});
        }
        // The numbers of a cell that need no table: the ledger's and the law's, the rejected arrivals, the balance's.
        const auto fill_scalars = [&](int c, Tau& tau) {
            const TauLedger& L = ledger[static_cast<std::size_t>(c)];
            tau.lines = L.lines;
            tau.crossings = L.crossings;
            tau.segments = L.segments;
            tau.unplaced = L.unplaced;
            tau.arrivals = L.arrivals;
            tau.matter_ends = L.matter_ends;
            tau.open_ends = L.open_ends;
            tau.matter_weight = L.matter_weight;
            tau.open_weight = L.open_weight;
            tau.below_weight = L.below_weight;
            tau.own_plane_hits = L.own_plane_hits;
            tau.probes = L.probes;
            tau.law_lost = L.law_lost;
            {
                // the ledger's sums over the arrivals: the cell's leaves by the host's tree (formula_tau.hpp)
                std::vector<std::vector<float>> leaves(static_cast<std::size_t>(bolt::detail::TAU_TERM_FIELDS));
                for (std::size_t l = 0; l < h_leaf_cell.size(); ++l) {
                    if (h_leaf_cell[l] != c) {
                        continue;
                    }
                    for (int f = 0; f < bolt::detail::TAU_TERM_FIELDS; ++f) {
                        leaves[static_cast<std::size_t>(f)].push_back(
                            h_leaf_sums[l * static_cast<std::size_t>(bolt::detail::TAU_TERM_FIELDS) +
                                        static_cast<std::size_t>(f)]);
                    }
                }
                float total[bolt::detail::TAU_TERM_FIELDS];
                for (int f = 0; f < bolt::detail::TAU_TERM_FIELDS; ++f) {
                    const std::vector<float>& lv = leaves[static_cast<std::size_t>(f)];
                    total[f] = bolt::detail::tau_tree_sum(lv.data(), 0, static_cast<long>(lv.size()));
                }
                tau.mass_branches = total[0];
                tau.mass_wide = total[1];
                tau.mass_narrow = total[2];
                tau.z_to_states = total[3];
                tau.z_lost = total[4];
                tau.x_to_states = total[5];
                tau.x_lost = total[6];
                tau.first_rays_no_patch = total[7];
                tau.first_rays_no_square = total[8];
                tau.unrepresented_no_patch = total[9];
                tau.unrepresented_no_square = total[10];
                tau.material_weight = total[11];
                tau.material_excess = total[12];
                tau.material_shortfall = total[13];
                tau.material_loss = total[14];
            }
            tau.narrow_lobes = L.narrow_lobes;
            tau.narrow_arrivals = L.narrow_arrivals;
            for (const TauRejected& r : h_rejected) {
                if (r.cell != c) {
                    continue;
                }
                bolt::detail::Tau::Rejected o;
                o.piece = r.piece - H.desc[static_cast<std::size_t>(c)].piece_base;
                o.side = r.side;
                o.face = r.face;
                o.answer_kind = r.kind;
                o.answer_piece = r.met_piece >= 0 ? r.met_piece - H.desc[static_cast<std::size_t>(c)].piece_base : -1;
                o.point[0] = r.point.x;
                o.point[1] = r.point.y;
                o.point[2] = r.point.z;
                o.travel[0] = r.travel.x;
                o.travel[1] = r.travel.y;
                o.travel[2] = r.travel.z;
                o.distance = r.distance;
                o.expected = r.expected;
                tau.rejected.push_back(o);
            }
            tau.law_draws = L.law_draws;
            tau.response_top = L.response_top;
            if (!h_lobe.empty()) {
                for (long long k = 0; k < lobe_stride; ++k) {
                    const TauLobeAcc& g = h_lobe[static_cast<std::size_t>(c) * static_cast<std::size_t>(lobe_stride) +
                                                 static_cast<std::size_t>(k)];
                    if (g.weight > 0.0f) {
                        LobeAccounts& o = tau.by_lobe[static_cast<int>(k)];
                        o.weight = g.weight;
                        o.budget = g.budget;
                        o.raw = g.raw;
                        o.stored = g.stored;
                        o.dropped = g.dropped;
                        o.loss = g.loss;
                    }
                }
            }
            tau.balance_sweeps = B.sweeps[static_cast<std::size_t>(c)];
            tau.balance_stop = B.stop[static_cast<std::size_t>(c)];
            tau.balance_residual_before = B.residual_before[static_cast<std::size_t>(c)];
            tau.balance_residual = B.residual[static_cast<std::size_t>(c)];
            tau.balance_components = B.components[static_cast<std::size_t>(c)];
            tau.balance_components_raw = B.components_raw[static_cast<std::size_t>(c)];
            tau.balance_components_unequal = B.components_unequal[static_cast<std::size_t>(c)];
            tau.balance_factor_min = B.factor_min[static_cast<std::size_t>(c)];
            tau.balance_factor_max = B.factor_max[static_cast<std::size_t>(c)];
            tau.balance_note = B.note[static_cast<std::size_t>(c)];
            if (B.note_code[static_cast<std::size_t>(c)] == 1 && tau.balance_note.empty()) {
                tau.balance_note = "a row left the finite range after " +
                                   std::to_string(B.note_sweeps[static_cast<std::size_t>(c)] - 0) + " sweeps";
            }
        };
        std::vector<Tau> result(static_cast<std::size_t>(C));
        if (product != nullptr) {
            // the product entry: the numbers only, no table is read on the host
            HostClock hc("scalars of the cells (host)");
            for (int c = 0; c < C; ++c) {
                Tau& tau = result[static_cast<std::size_t>(c)];
                fill_scalars(c, tau);
                const TauLedger& L = ledger[static_cast<std::size_t>(c)];
                if (L.response_fault != 0) {
                    tau.table_fault = "the response of an arrival at state " + std::to_string(L.fault_state) +
                                      " fails the kind's own test (code " + std::to_string(L.response_fault) +
                                      ", top " + std::to_string(L.fault_a) + ", kind and flags " +
                                      std::to_string(L.fault_b) + ")";
                }
            }
        } else {
            HostClock hc("fill the host's tables, B of the uniform sides, the kind's "
                         "hard tests (host)");
#pragma omp parallel for schedule(dynamic, 1)
            for (int c = 0; c < C; ++c) {
                const TauCellInput& in = cells[static_cast<std::size_t>(c)];
                const TauCellDesc& cd = H.desc[static_cast<std::size_t>(c)];
                const PatchSet& set = *in.patches;
                const CellEntries& entries = *in.entries;
                Tau& tau = result[static_cast<std::size_t>(c)];
                const int nin = cd.nin, nL = cd.nL, nA = cd.nA, nodes = nin + nL;
                const TauLedger& L = ledger[static_cast<std::size_t>(c)];
                fill_scalars(c, tau);
                for (const TauTraceRec& r : h_trace) {
                    if (r.cell != c || r.piece < 0 || (r.nbranch + r.nwide + r.nnarrow == 0 && r.side == 0)) {
                        continue;
                    }
                    bolt::detail::Tau::ArrivalTrace o;
                    o.piece = r.piece;
                    o.side = r.side;
                    o.state = r.state;
                    o.from_entry = r.from_entry;
                    o.w = r.w;
                    o.point[0] = r.point.x;
                    o.point[1] = r.point.y;
                    o.point[2] = r.point.z;
                    o.travel[0] = r.travel.x;
                    o.travel[1] = r.travel.y;
                    o.travel[2] = r.travel.z;
                    o.nbranch = r.nbranch;
                    o.nwide = r.nwide;
                    o.nnarrow = r.nnarrow;
                    o.narrow_bits = r.narrow_bits;
                    o.sum_branch = r.sum_branch;
                    o.sum_wide = r.sum_wide;
                    o.sum_narrow = r.sum_narrow;
                    for (int q = 0; q < 6; ++q) {
                        o.placed[q] = r.placed[q];
                    }
                    o.placed_hash = r.placed_hash;
                    o.nplaced = r.nplaced;
                    tau.trace.push_back(o);
                }
                // columns
                tau.in_columns.resize(static_cast<std::size_t>(nin));
                tau.leave_columns.resize(static_cast<std::size_t>(nL));
                std::vector<Real> exact(static_cast<std::size_t>(nodes));
                for (int s = 0; s < nodes; ++s) {
                    exact[static_cast<std::size_t>(s)] = H.exact[static_cast<std::size_t>(cd.node_base + s)];
                }
                Real quad_loss = 0.0, quad_loss_worst = 0.0, total = 0.0, off = 0.0, residual_weighted_total = 0.0;
                for (int s = 0; s < nodes; ++s) {
                    const int g = cd.node_base + s;
                    Column& col = s < nin ? tau.in_columns[static_cast<std::size_t>(s)]
                                          : tau.leave_columns[static_cast<std::size_t>(s - nin)];
                    const Real e = exact[static_cast<std::size_t>(s)];
                    for (int slot = B.slot_start[static_cast<std::size_t>(g)];
                         slot < B.slot_start[static_cast<std::size_t>(g) + 1]; ++slot) {
                        const int dest = B.slot_dest[static_cast<std::size_t>(slot)];
                        Moment m{};
                        for (int q = 0; q < MOMENTS; ++q) {
                            m[static_cast<std::size_t>(q)] =
                                B.slot_mom[static_cast<std::size_t>(slot) * MOMENTS + static_cast<std::size_t>(q)];
                        }
                        if (dest < nA) {
                            col.arrive.push_back(dest);
                            col.arrive_tau.push_back(B.slot_tau[static_cast<std::size_t>(slot)]);
                            col.arrive_mom.push_back(m);
                        } else {
                            col.out.push_back(dest - nA);
                            col.out_tau.push_back(B.slot_tau[static_cast<std::size_t>(slot)]);
                            col.out_mom.push_back(m);
                        }
                    }
                    col.nu = e > 0.0 ? e : Real(0.0);
                    if (!(e > 0.0)) {
                        continue;
                    }
                    total += e;
                    for (int q = 0; q < MOMENTS; ++q) {
                        col.sink_mom[static_cast<std::size_t>(q)] =
                            B.node_sink_mom[static_cast<std::size_t>(g) * MOMENTS + static_cast<std::size_t>(q)];
                        col.loss_mom[static_cast<std::size_t>(q)] =
                            B.node_loss_mom[static_cast<std::size_t>(g) * MOMENTS + static_cast<std::size_t>(q)];
                        col.mean[static_cast<std::size_t>(q)] =
                            B.node_mean[static_cast<std::size_t>(g) * MOMENTS + static_cast<std::size_t>(q)];
                    }
                    col.sink = B.node_sink[static_cast<std::size_t>(g)];
                    col.loss = B.node_loss[static_cast<std::size_t>(g)];
                    if (!B.node_active[static_cast<std::size_t>(g)]) {
                        // a target and no line at all: the whole measure is quadrature loss
                        quad_loss += e;
                        quad_loss_worst = std::max<Real>(quad_loss_worst, 1.0);
                        continue;
                    }
                    if (s < nin) {
                        const TauEPiece& ep = H.epiece[static_cast<std::size_t>(
                            cd.epiece_base + H.in_piece[static_cast<std::size_t>(cd.in_base + s)])];
                        col.exact_mean = Moment{ep.centroid.x, ep.centroid.y, 0.0, 0.0, 0.0};
                    }
                    quad_loss += B.node_loss_weight[static_cast<std::size_t>(g)];
                    quad_loss_worst = std::max<Real>(quad_loss_worst, col.loss);
                    off += std::abs(std::exp(B.node_lr[static_cast<std::size_t>(g)]) - e);
                    residual_weighted_total += e;
                }
                tau.quad_loss = quad_loss;
                tau.quad_loss_worst = quad_loss_worst;
                tau.quad_measure = total;
                tau.balance_residual_weighted =
                    residual_weighted_total > 0.0 ? off / residual_weighted_total : Real(0.0);
                tau.balance_unmatched_mass = off;
                tau.balance_choice.assign(static_cast<std::size_t>(B.cell_comp_count[static_cast<std::size_t>(c)]), {});
                for (int k = 0; k < B.cell_comp_count[static_cast<std::size_t>(c)]; ++k) {
                    for (const auto& pr :
                         B.choice[static_cast<std::size_t>(B.cell_comp_first[static_cast<std::size_t>(c)] + k)]) {
                        tau.balance_choice[static_cast<std::size_t>(k)].push_back({pr.first, pr.second});
                    }
                }
                for (int s = 0; s < nodes; ++s) {
                    const int g = cd.node_base + s;
                    if (exact[static_cast<std::size_t>(s)] > 0.0f && !B.node_active[static_cast<std::size_t>(g)]) {
                        (s < nin ? tau.balance_unscaled_entries : tau.balance_unscaled_states) += 1;
                    }
                }
                // the arrivals: the sums, B of the uniform sides, the unreached states
                tau.arrived.assign(static_cast<std::size_t>(nA), 0.0);
                tau.first_rays.assign(static_cast<std::size_t>(nA), Colour{});
                tau.matrix_x.assign(static_cast<std::size_t>(nA), {});
                tau.matrix_z.assign(static_cast<std::size_t>(nA), {});
                std::vector<Real> arrived_x(static_cast<std::size_t>(nA)), arrived_z(static_cast<std::size_t>(nA)),
                    x_mass(static_cast<std::size_t>(nA)), z_mass(static_cast<std::size_t>(nA)),
                    allowance(static_cast<std::size_t>(nA), 0.0);
                std::vector<long> x_ops(static_cast<std::size_t>(nA)), z_ops(static_cast<std::size_t>(nA)),
                    x_nt(static_cast<std::size_t>(nA)), z_nt(static_cast<std::size_t>(nA));
                Colour rays_total{};
                for (int a = 0; a < nA; ++a) {
                    const std::size_t ga = static_cast<std::size_t>(cd.arrive_base + a);
                    const Real w = B.arrived[ga];
                    tau.arrived[static_cast<std::size_t>(a)] = w;
                    arrived_x[static_cast<std::size_t>(a)] = B.arrived_x[ga];
                    arrived_z[static_cast<std::size_t>(a)] = B.arrived_z[ga];
                    x_mass[static_cast<std::size_t>(a)] = B.arrived_x[ga];
                    z_mass[static_cast<std::size_t>(a)] = B.arrived_z[ga];
                    x_ops[static_cast<std::size_t>(a)] = B.x_ops[ga];
                    z_ops[static_cast<std::size_t>(a)] = B.z_ops[ga];
                    x_nt[static_cast<std::size_t>(a)] = B.x_nt[ga];
                    z_nt[static_cast<std::size_t>(a)] = B.z_nt[ga];
                    allowance[static_cast<std::size_t>(a)] = B.allowance[ga];
                    {
                        const Colour ry{B.rays[ga * 3], B.rays[ga * 3 + 1], B.rays[ga * 3 + 2]};
                        rays_total = rays_total + ry;
                        tau.rays_mean += (ry.x + ry.y + ry.z) / 3.0;
                        tau.first_rays[static_cast<std::size_t>(a)] = ry;
                    }
                    const int p = set.patch_of_arriving(a);
                    const Patch& P = set.patch(p);
                    if (P.uniform) {
                        const Colour albedo{B.albedo[ga * 3], B.albedo[ga * 3 + 1], B.albedo[ga * 3 + 2]};
                        const Colour rho = w > 0.0 ? (1.0 / w) * albedo : P.rho;
                        tau.matrix_x[static_cast<std::size_t>(a)].push_back({set.leaving_first(p), rho});
                        tau.matrix_z[static_cast<std::size_t>(a)].push_back({set.leaving_first(p), rho});
                    }
                    if (!(B.reached[ga] > 0.0f) && !P.box && P.face < 0) {
                        tau.unreached_states += 1;
                    }
                }
                {
                    Real entry_weight = 0.0;
                    for (int a = 0; a < nA; ++a) {
                        entry_weight += arrived_x[static_cast<std::size_t>(a)];
                    }
                    tau.rays_mean = entry_weight > 0.0 ? tau.rays_mean / entry_weight : Real(0.0);
                    for (int a = 0; a < nA; ++a) {
                        tau.first_rays[static_cast<std::size_t>(a)] =
                            arrived_x[static_cast<std::size_t>(a)] > 0
                                ? (1.0 / arrived_x[static_cast<std::size_t>(a)]) *
                                      tau.first_rays[static_cast<std::size_t>(a)]
                                : Colour{};
                    }
                    // the law's entries of B, after the uniform sides'
                    for (const LawItem& it : cell_laws[static_cast<std::size_t>(c)]) {
                        const Real w = it.from_entry ? arrived_x[static_cast<std::size_t>(it.a)]
                                                     : arrived_z[static_cast<std::size_t>(it.a)];
                        if (w > 0.0) {
                            (it.from_entry ? tau.matrix_x : tau.matrix_z)[static_cast<std::size_t>(it.a)].push_back(
                                {it.l, (1.0 / w) * it.v});
                        }
                    }
                }
                tau.in_mixed.assign(static_cast<std::size_t>(nin), 0.0);
                {
                    const auto column_top = [&](const std::vector<std::pair<int, Colour>>& column) {
                        Colour sum{};
                        for (const auto& [l, b] : column) {
                            sum = sum + b;
                        }
                        return sum;
                    };
                    for (int a = 0; a < nA; ++a) {
                        const Colour x = column_top(tau.matrix_x[static_cast<std::size_t>(a)]);
                        const Colour z = column_top(tau.matrix_z[static_cast<std::size_t>(a)]);
                        tau.b_x_worst = std::max({tau.b_x_worst, x.x, x.y, x.z});
                        tau.b_z_worst = std::max({tau.b_z_worst, z.x, z.y, z.z});
                    }
                    for (int i = 0; i < nin; ++i) {
                        const Column& col = tau.in_columns[static_cast<std::size_t>(i)];
                        Colour mixed{}, rays{}, passage{};
                        for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                            mixed = mixed + col.arrive_tau[k] *
                                                column_top(tau.matrix_x[static_cast<std::size_t>(col.arrive[k])]);
                            rays = rays + col.arrive_tau[k] * tau.first_rays[static_cast<std::size_t>(col.arrive[k])];
                        }
                        for (const Real v : col.out_tau) {
                            passage = passage + Colour{v, v, v};
                        }
                        tau.in_mixed[static_cast<std::size_t>(i)] = std::max({mixed.x, mixed.y, mixed.z});
                        tau.rays_worst = std::max({tau.rays_worst, rays.x, rays.y, rays.z});
                        const Colour sent = passage + mixed + rays;
                        tau.sent_worst = std::max({tau.sent_worst, sent.x, sent.y, sent.z});
                    }
                }
                // the kind's hard tests
                const auto node_of = [&](int d) {
                    if (d < nA) {
                        return nin + set.leaving_of(d);
                    }
                    const EntryRef r = entries.out_ref[static_cast<std::size_t>(d - nA)];
                    return entries.in_group[static_cast<std::size_t>(r.piece)].first + reversed_square(r.square, cd.K);
                };
                const SlotGraph graph = slot_graph(tau, nin, nodes, nA, node_of);
                tau.table_fault =
                    hard_tests(tau, nin, nodes, nA, exact, graph, arrived_x, arrived_z, x_ops, z_ops, x_nt, z_nt,
                               x_mass, z_mass, allowance, static_cast<long>(omp_get_max_threads()));
                if (L.response_fault != 0) {
                    tau.table_fault = "the response of an arrival at state " + std::to_string(L.fault_state) +
                                      " fails the kind's own test (code " + std::to_string(L.response_fault) +
                                      ", top " + std::to_string(L.fault_a) + ", kind and flags " +
                                      std::to_string(L.fault_b) + ")";
                }
            }
        }
        if (kept != nullptr) {
            // the hand-over: tau's buffers as they stand (device/tau_handover.hpp), and the two tables that were host
            // only
            std::vector<float> exact_xy(static_cast<std::size_t>(H.n_nodes) * 2, 0.0f);
            for (const TauCellDesc& cd : H.desc) {
                for (int i = 0; i < cd.nin; ++i) {
                    const TauEPiece& ep = H.epiece[static_cast<std::size_t>(
                        cd.epiece_base + H.in_piece[static_cast<std::size_t>(cd.in_base + i)])];
                    exact_xy[static_cast<std::size_t>(cd.node_base + i) * 2] = ep.centroid.x;
                    exact_xy[static_cast<std::size_t>(cd.node_base + i) * 2 + 1] = ep.centroid.y;
                }
            }
            holder->exact_xy.upload(exact_xy);
            tau_handover::TauDeviceProduct& P = kept->product;
            P = tau_handover::TauDeviceProduct{};
            P.nodes = H.n_nodes;
            P.nslots = B.slots;
            P.nstates = H.n_arrive;
            P.nlaw = kept_nlaw;
            P.slot_start = holder->back.slot_start.get();
            P.slot_dest = holder->back.slot_dest.get();
            P.slot_tau = holder->back.slot_tau.get();
            P.slot_mom = holder->back.slot_mom.get();
            P.node_exact = holder->back.node_exact.get();
            P.node_mean = holder->back.node_mean.get();
            P.node_active = reinterpret_cast<const unsigned char*>(holder->back.node_active.get());
            P.node_exact_xy = holder->exact_xy.get();
            P.arrived = holder->back.arrived.get();
            P.arrived_x = holder->back.arrived_x.get();
            P.arrived_z = holder->back.arrived_z.get();
            P.albedo = holder->back.albedo.get();
            P.rays = holder->back.rays.get();
            P.reached = holder->back.reached.get();
            P.law = reinterpret_cast<const tau_handover::TauLawD*>(holder->law.get());
            for (const TauCellDesc& cd : H.desc) {
                P.node_base.push_back(cd.node_base);
                P.arrive_base.push_back(cd.arrive_base);
                P.leave_base.push_back(cd.leave_base);
            }
            kept->owner = holder;
            if (product != nullptr) {
                // the finiteness flag, made on the device over what the operator reads
                HostClock hc("finiteness flag of the product (device, host waits)");
                DeviceBuf<int> flag;
                flag.upload(std::vector<int>{1});
                if (product->options != nullptr && product->options->inject_non_finite && B.slots > 0) {
                    const float not_a_number = std::numeric_limits<float>::quiet_NaN();
                    check(cudaMemcpy(holder->back.slot_tau.get(), &not_a_number, sizeof(float), cudaMemcpyHostToDevice),
                          "inject");
                }
                launch_finite_check(holder->back, holder->law.get(), kept_nlaw, H.n_nodes, B.slots, H.n_arrive,
                                    flag.get());
                int ok = 1;
                check(cudaMemcpy(&ok, flag.get(), sizeof(int), cudaMemcpyDeviceToHost), "finite flag");
                product->finite = ok != 0;
            }
        }
        resolve_clocks();
        if (report != nullptr) {
            report->wall_ms =
                std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_begin).count();
            report->kernels.clear();
            for (const auto& [name, row] : acc.kernels) {
                report->kernels.push_back({name, row.launches, row.ms});
            }
            report->host_ms.clear();
            for (const auto& [name, ms] : acc.host_ms) {
                report->host_ms.push_back({name, ms});
            }
            report->peak_device_bytes = acc.peak;
            report->allocations = acc.allocations;
            report->releases = acc.releases;
            report->allocation_ms = acc.allocation_ms;
            report->lines = H.total_lines;
            report->triples = n_tri_records;
            report->reduced = B.triples_reduced;
            for (const TauLedger& L : ledger) {
                report->crossings += L.crossings;
                report->segments += L.segments;
                report->arrivals += L.arrivals;
            }
            report->law_lines = law_lines;
        }
        return result;
    }

    void tau_release_pool() {
        bolt::tau::tau_pool_release();
    }

    std::vector<Tau> compute_tau_device(const std::vector<TauCellInput>& cells, TauDeviceReport* report) {
        return compute_impl(cells, report, nullptr);
    }

    std::vector<Tau> compute_tau_device_kept(const std::vector<TauCellInput>& cells, TauDeviceReport* report,
                                             TauKept* kept) {
        return compute_impl(cells, report, kept);
    }

    void tau_reserve_room(std::size_t bytes) {
        tau_reserve(bytes);
    }

    std::shared_ptr<void> tau_take_room(const std::vector<TauCellInput>& cells, double* seconds) {
        const auto t0 = std::chrono::steady_clock::now();
        auto early = std::make_shared<EarlyRoom>();
        early->pre = prepare_batch(cells);
        early->bytes = room_bytes(prepared_pieces(*early->pre), prepared_lines(*early->pre));
        std::thread tabler;
        std::exception_ptr tabler_error;
        if (std::getenv("TAU_STATIC_LATE") == nullptr) {
            // the tables on a thread beside the room: two independent first uses of the device
            early->statics = std::make_shared<StaticTables>();
            int device = 0;
            check(cudaGetDevice(&device), "device");
            tabler = std::thread([&tabler_error, device, statics = early->statics, &cells] {
                try {
                    check(cudaSetDevice(device), "device");
                    statics->build(*cells.front().scene);
                } catch (...) {
                    tabler_error = std::current_exception();
                }
            });
        }
        try {
            tau_reserve(early->bytes);
        } catch (...) {
            if (tabler.joinable()) {
                tabler.join();
            }
            throw;
        }
        if (tabler.joinable()) {
            tabler.join();
        }
        if (tabler_error) {
            std::rethrow_exception(tabler_error);
        }
        early->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (seconds != nullptr) {
            *seconds = early->seconds;
        }
        return early;
    }

    TauProduct compute_tau_device_product(const std::vector<TauCellInput>& cells, TauDeviceReport* report,
                                          const TauProductOptions& options) {
        ProductCtl ctl;
        ctl.options = &options;
        TauProduct out;
        out.scalars = compute_impl(cells, report, &out.kept, &ctl);
        out.finite = ctl.finite;
        out.counts = ctl.counts;
        out.counts_ms = ctl.counts_ms;
        return out;
    }

} // namespace bolt::tau
