#include "bolt/backend/solve/coarse.hpp"

#include "bolt/backend/solve/relation.hpp"
#include "bolt/backend/solve/gpu_bridge.hpp"
#include <omp.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <atomic>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <utility>
#include <variant>

namespace bolt {

    namespace {

        // LU with partial pivoting of the n x n row-major a, in place; the row of each
        // step's pivot in piv.
        void factor(std::vector<Real>& a, std::vector<int>& piv, int n) {
            piv.resize(static_cast<std::size_t>(n));
            for (int k = 0; k < n; ++k) {
                int best = k;
                Real big = std::abs(a[static_cast<std::size_t>(k) * n + k]);
                for (int i = k + 1; i < n; ++i) {
                    const Real v = std::abs(a[static_cast<std::size_t>(i) * n + k]);
                    if (v > big) {
                        big = v;
                        best = i;
                    }
                }
                if (big == 0.0) {
                    throw std::runtime_error("CoarseLevel: the coarse matrix is singular");
                }
                piv[static_cast<std::size_t>(k)] = best;
                if (best != k) {
                    std::swap_ranges(a.begin() + static_cast<long>(k) * n, a.begin() + static_cast<long>(k + 1) * n,
                                     a.begin() + static_cast<long>(best) * n);
                }
                const Real* row = &a[static_cast<std::size_t>(k) * n];
                const Real inv = 1.0 / row[k];
                // In parallel where a step's update is large enough to pay for a team of threads
                // (a quarter of a million multiply-adds: a team costs tens of microseconds to a
                // millisecond when the host is busy, and a factorisation makes one for each of its
                // n steps): the steps below it are a small part of the factorisation (n_c^3 / 3 in
                // all).
                const long work = static_cast<long>(n - k) * static_cast<long>(n - k);
#pragma omp parallel for schedule(static) if (work > 250000)
                for (int i = k + 1; i < n; ++i) {
                    Real* r = &a[static_cast<std::size_t>(i) * n];
                    const Real l = r[k] * inv;
                    r[k] = l;
                    if (l != 0.0) {
                        for (int j = k + 1; j < n; ++j) {
                            r[j] -= l * row[j];
                        }
                    }
                }
            }
        }

        void lu_solve(const std::vector<Real>& a, const std::vector<int>& piv, int n, std::vector<Real>& b) {
            for (int k = 0; k < n; ++k) {
                std::swap(b[static_cast<std::size_t>(k)],
                          b[static_cast<std::size_t>(piv[static_cast<std::size_t>(k)])]);
            }
            for (int i = 0; i < n; ++i) {
                Real s = b[static_cast<std::size_t>(i)];
                const Real* r = &a[static_cast<std::size_t>(i) * n];
                for (int j = 0; j < i; ++j) {
                    s -= r[j] * b[static_cast<std::size_t>(j)];
                }
                b[static_cast<std::size_t>(i)] = s;
            }
            for (int i = n - 1; i >= 0; --i) {
                Real s = b[static_cast<std::size_t>(i)];
                const Real* r = &a[static_cast<std::size_t>(i) * n];
                for (int j = i + 1; j < n; ++j) {
                    s -= r[j] * b[static_cast<std::size_t>(j)];
                }
                b[static_cast<std::size_t>(i)] = s / r[i];
            }
        }

        // One entry of a bucket: the source unknown of an entry of F's row sum, with
        // its value.
        // Trivial (no member initializers), so the bucket array is allocated without being
        // written: every slot is written once by the fill passes, by the thread that owns it.
        struct RowEntry {
            int unknown;
            Real x, y, z;
        };

        bool has_apply_block(const Operators& ops) {
            for (const std::shared_ptr<const FieldPart>& part : ops.parts) {
                if (!part) {
                    continue;
                }
                for (const Block& b : part->blocks) {
                    if (b.from.kind != SetKind::PRODUCT && b.to.kind != SetKind::PRODUCT &&
                        b.format() == BlockFormat::APPLY) {
                        return true;
                    }
                }
            }
            return false;
        }

        // The private sets of the scene, every cell's in the order of the numbering, as (first
        // unknown, count); a set with no unknown is left out. Each is ONE coarse unknown: the
        // private unknowns of a cell belong to that cell's coarse space.
        std::vector<std::array<int, 2>> private_sets(const EntryNumbering& num) {
            std::vector<int> firsts;
            for (const std::vector<int>& cell : num.private_first) {
                firsts.insert(firsts.end(), cell.begin(), cell.end());
            }
            std::vector<std::array<int, 2>> sets;
            for (std::size_t i = 0; i < firsts.size(); ++i) {
                const int end = i + 1 < firsts.size() ? firsts[i + 1] : num.unknown_count;
                if (end > firsts[i]) {
                    sets.push_back({firsts[i], end - firsts[i]});
                }
            }
            return sets;
        }

        // The global unknown of an element of a set of a cell.
        int unknown_of(const EntryNumbering& num, std::size_t cell, SetId set, int i) {
            switch (set.kind) {
                case SetKind::IN:
                    return num.in_global[cell][static_cast<std::size_t>(i)];
                case SetKind::OUT:
                    return num.out_global[cell][static_cast<std::size_t>(i)];
                default:
                    return num.private_first[cell][static_cast<std::size_t>(set.index)] + i;
            }
        }

    }  // namespace

    std::vector<int> coarse_blocks(const AssembledScene& scene, int b, int* blocks) {
        const Interface& itf = scene.faces;
        std::vector<int> out(itf.pieces.size());
        std::map<std::array<int, 5>, int> id;
        for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
            const PositionPiece& pc = itf.pieces[p];
            const int ip = static_cast<int>(p);
            const std::array<int, 5> key = b == 1 ? std::array<int, 5>{-1, ip, 0, 0, 0}
                                           : b == COARSE_FACE
                                               ? std::array<int, 5>{pc.cell, pc.face, pc.part, 0, 0}
                                               : std::array<int, 5>{pc.cell, pc.face, pc.part, pc.iu / b, pc.iv / b};
            const auto [it, fresh] = id.try_emplace(key, static_cast<int>(id.size()));
            out[p] = it->second;
        }
        *blocks = static_cast<int>(id.size());
        return out;
    }

    namespace {

        // The factorisation of the coarse matrix (n_c^3 / 3 a channel) may cost at most this
        // many applications of T: the coarse level is a cost, never a part of the answer (the
        // solution is the fixed point of the plain round, whatever coarse space is used), so the
        // block size is set by what the level may cost against the loop it serves. A count.
        // To become a Numerics member when the checks are opened again: src/backend/solve/coarse.cpp, 8.
        constexpr Real COARSE_FACTOR_APPLICATIONS = 8.0;

    }  // namespace

    int coarse_block_size(const AssembledScene& scene, Real apply_values, int* unknowns) {
        const Interface& itf = scene.faces;
        int largest = 1;
        for (std::size_t f = 0; f < itf.face_nu.size(); ++f) {
            largest = std::max({largest, itf.face_nu[f], itf.face_nv[f]});
        }
        // The private sets do not depend on the block size: counted once.
        const int private_count = static_cast<int>(private_sets(scene.numbering).size());
        for (int b = 1; b < largest; b *= 2) {
            int nc = 0;
            coarse_blocks(scene, b, &nc);
            nc += private_count;
            const Real factor = static_cast<Real>(nc) * nc * nc / 3.0;
            if (factor <= COARSE_FACTOR_APPLICATIONS * apply_values) {
                *unknowns = nc;
                return b;
            }
        }
        coarse_blocks(scene, COARSE_FACE, unknowns);
        *unknowns += private_count;
        return COARSE_FACE;
    }

    namespace {
        std::atomic<unsigned long> next_serial{1};
    }  // namespace

    CoarseLevel::CoarseLevel(const Operators& ops, const AssembledScene& scene, const Transport& transport, int b,
                             const EntryRelation* relation, const std::vector<char>* dark, bool factored,
                             std::shared_future<void> transport_ready)
        : ops_(ops), relation_(relation), scene_(scene), transport_(transport), serial_(next_serial++) {
        const auto t_start = std::chrono::steady_clock::now();
        auto made = std::make_shared<Rows>();
        made->serial = next_serial++;
        std::vector<int>& block_of_entry_ = made->block_of_entry;
        std::vector<Real>& base_share = made->share;
        std::vector<std::vector<int>>& entries_ = made->entries;
        SparseRows& RT_ = made->RT;
        std::vector<Colour>& rt_ = made->rt;
        const Interface& itf = scene.faces;
        const EntryNumbering& num = scene.numbering;
        const int N = num.unknown_count;
        const int nE = num.entry_count;
        has_apply_ = has_apply_block(ops);
        // The blocks of out-pieces, and for each block its out-entries and their shares.
        const std::vector<int> block_of_piece = coarse_blocks(scene, b, &nc_);
        // By unknown (the out-entries' blocks, then the private sets: see below).
        block_of_entry_.assign(static_cast<std::size_t>(N), -1);
        base_share.assign(static_cast<std::size_t>(N), 0.0);
        entries_.assign(static_cast<std::size_t>(nc_), {});
        std::vector<Real> measure(static_cast<std::size_t>(nc_), 0.0);
        for (int e = 0; e < nE; ++e) {
            if (itf.entry_side(e) != SIDE_OUT) {
                continue;
            }
            const int c = block_of_piece[static_cast<std::size_t>(itf.entry_piece(e))];
            block_of_entry_[static_cast<std::size_t>(e)] = c;
            entries_[static_cast<std::size_t>(c)].push_back(e);
            base_share[static_cast<std::size_t>(e)] = scene.measure(e);
            measure[static_cast<std::size_t>(c)] += scene.measure(e);
        }
        for (int e = 0; e < nE; ++e) {
            const int c = block_of_entry_[static_cast<std::size_t>(e)];
            if (c >= 0) {
                base_share[static_cast<std::size_t>(e)] /= measure[static_cast<std::size_t>(c)];
            }
        }
        // The private unknowns: a cell's private unknowns belong to that cell's coarse space, one
        // coarse unknown for each private set of a cell (R sums its unknowns, P gives each the same
        // share 1/count: R P = I). So the paths out-entry -> in-entry -> private unknown ->
        // out-entry are in A_c, and the correction moves the private values too. The coarse level
        // is a cost, never a part of the answer: the shares only decide how good the correction is.
        for (const std::array<int, 2>& set : private_sets(num)) {
            const int c = nc_++;
            entries_.emplace_back();
            for (int i = 0; i < set[1]; ++i) {
                const int g = set[0] + i;
                block_of_entry_[static_cast<std::size_t>(g)] = c;
                base_share[static_cast<std::size_t>(g)] = 1.0 / static_cast<Real>(set[1]);
                entries_[static_cast<std::size_t>(c)].push_back(g);
            }
        }
        const auto t_bucket = std::chrono::steady_clock::now();
        // (R F): the SPARSE rows of F that end on out-entries or private unknowns, summed into
        // their coarse unknown, by the source unknown (an in-entry, or a private unknown): a bucket
        // a coarse unknown, the cells' blocks' entries in cell, block and triplet order, then G's in
        // the order of its rows. Made by counting into one array (a coarse unknown's entries in the
        // order above): the cells in parallel when every coarse unknown is one cell's (its entries
        // come from that cell's blocks alone), G's rows in parallel by ranges kept in order.
        const int cells = static_cast<int>(ops.parts.size());
        const auto taken_block = [&](std::size_t u, const Block& blk) {
            if (blk.from.kind == SetKind::PRODUCT || blk.to.kind == SetKind::PRODUCT || blk.to.kind == SetKind::IN) {
                return false;
            }
            if (blk.format() == BlockFormat::APPLY) {
                return false;
            }
            // G stands in the place of a chosen cell's KEPT in -> out block.
            return !(relation && relation->chosen(u) && blk.arrival == Arrival::KEPT && blk.from.kind == SetKind::IN &&
                     blk.to.kind == SetKind::OUT);
        };
        // Calls put(row, source, value) for the entries of cell u's blocks, in order.
        const auto cell_entries = [&](std::size_t u, auto&& put) {
            for (const Block& blk : ops.parts[u]->blocks) {
                if (!taken_block(u, blk)) {
                    continue;
                }
                const auto read = [&](const SparseBlock& sb) {
                    const bool scaled = relation && relation->chosen(u) && blk.from.kind == SetKind::PRIVATE &&
                                        blk.to.kind == SetKind::OUT;
                    for (std::size_t k = 0; k < sb.vals.size(); ++k) {
                        const int out = unknown_of(num, u, blk.to, sb.rows[k]);
                        const int row = block_of_entry_[static_cast<std::size_t>(out)];
                        if (row < 0) {
                            continue;
                        }
                        // A chosen cell's exit of its private light: only the share (1 - r) stays the field's.
                        const Real keep = scaled ? relation->scale_of(out) : Real(1.0);
                        put(row, unknown_of(num, u, blk.from, sb.cols[k]), keep * sb.vals[k]);
                    }
                };
                // The rows of a block of any stored format: its values as triplets.
                if (blk.format() == BlockFormat::SPARSE) {
                    read(std::get<SparseBlock>(blk.payload));
                } else {
                    read(triplets_of(blk));
                }
            }
        };
        // Whether each coarse unknown is fed by one cell's blocks only (its out-entries and private
        // unknowns are that cell's).
        bool by_cell = true;
        {
            std::vector<int> owner(static_cast<std::size_t>(nc_), -1);
            for (int u = 0; u < cells && by_cell; ++u) {
                const auto own = [&](int g) {
                    const int c = block_of_entry_[static_cast<std::size_t>(g)];
                    if (c >= 0) {
                        int& o = owner[static_cast<std::size_t>(c)];
                        by_cell = by_cell && (o < 0 || o == u);
                        o = u;
                    }
                };
                for (const int e : num.out_global[static_cast<std::size_t>(u)]) {
                    own(e);
                }
                if (ops.parts[static_cast<std::size_t>(u)]) {
                    const auto& sets = ops.parts[static_cast<std::size_t>(u)]->sets;
                    for (std::size_t k = 0;
                         k < sets.size() && k < num.private_first[static_cast<std::size_t>(u)].size(); ++k) {
                        for (int i = 0; i < sets[k].count; ++i) {
                            own(num.private_first[static_cast<std::size_t>(u)][k] + i);
                        }
                    }
                }
            }
        }
        // G's rows in ranges (a range's entries of a coarse unknown after the earlier ranges').
        const int g_rows = relation ? relation->unknowns : 0;
        const int ranges = g_rows > 0 ? std::min(g_rows, 1024) : 0;
        const auto range_begin = [&](int r) {
            return static_cast<int>(static_cast<long long>(g_rows) * r / std::max(ranges, 1));
        };
        const auto g_entries = [&](int r, auto&& put) {
            for (int in = range_begin(r); in < range_begin(r + 1); ++in) {
                for (int k = relation->row_start[static_cast<std::size_t>(in)];
                     k < relation->row_start[static_cast<std::size_t>(in) + 1]; ++k) {
                    const int row =
                        block_of_entry_[static_cast<std::size_t>(relation->row_out[static_cast<std::size_t>(k)])];
                    if (row >= 0) {
                        put(row, in, relation->row_weight[static_cast<std::size_t>(k)]);
                    }
                }
            }
        };
        const std::size_t ncs = static_cast<std::size_t>(nc_);
        // Counts: of the blocks' entries a coarse unknown, and of G's a range and coarse unknown.
        std::vector<std::int64_t> block_count(ncs, 0);
        std::vector<std::int64_t> g_count(static_cast<std::size_t>(ranges) * ncs, 0);
        if (by_cell) {
#pragma omp parallel for schedule(dynamic, 1)
            for (int u = 0; u < cells; ++u) {
                if (ops.parts[static_cast<std::size_t>(u)]) {
                    cell_entries(static_cast<std::size_t>(u),
                                 [&](int row, int, const Colour&) { ++block_count[static_cast<std::size_t>(row)]; });
                }
            }
        } else {
            for (int u = 0; u < cells; ++u) {
                if (ops.parts[static_cast<std::size_t>(u)]) {
                    cell_entries(static_cast<std::size_t>(u),
                                 [&](int row, int, const Colour&) { ++block_count[static_cast<std::size_t>(row)]; });
                }
            }
        }
#pragma omp parallel for schedule(dynamic, 4)
        for (int r = 0; r < ranges; ++r) {
            std::int64_t* count = &g_count[static_cast<std::size_t>(r) * ncs];
            g_entries(r, [&](int row, int, const Colour&) { ++count[row]; });
        }
        // Where each coarse unknown's entries begin, and each part's cursor in it.
        std::vector<std::int64_t> bucket_start(ncs + 1, 0);
        std::vector<std::int64_t> block_cursor(ncs);
        for (std::size_t c = 0; c < ncs; ++c) {
            std::int64_t at = bucket_start[c];
            block_cursor[c] = at;
            at += block_count[c];
            for (int r = 0; r < ranges; ++r) {
                std::int64_t& n = g_count[static_cast<std::size_t>(r) * ncs + c];
                const std::int64_t here = n;
                n = at;  // now the range's cursor
                at += here;
            }
            bucket_start[c + 1] = at;
        }
        // Default-initialised (left unwritten): the counts above give every slot exactly one writer.
        const std::unique_ptr<RowEntry[]> bucket_entries(new RowEntry[static_cast<std::size_t>(bucket_start[ncs])]);
        const OpCount products_made = static_cast<OpCount>(bucket_start[ncs]);
        const auto block_put = [&](int row, int source, const Colour& v) {
            bucket_entries[static_cast<std::size_t>(block_cursor[static_cast<std::size_t>(row)]++)] = {source, v.x, v.y,
                                                                                                       v.z};
        };
        if (by_cell) {
#pragma omp parallel for schedule(dynamic, 1)
            for (int u = 0; u < cells; ++u) {
                if (ops.parts[static_cast<std::size_t>(u)]) {
                    cell_entries(static_cast<std::size_t>(u), block_put);
                }
            }
        } else {
            for (int u = 0; u < cells; ++u) {
                if (ops.parts[static_cast<std::size_t>(u)]) {
                    cell_entries(static_cast<std::size_t>(u), block_put);
                }
            }
        }
#pragma omp parallel for schedule(dynamic, 4)
        for (int r = 0; r < ranges; ++r) {
            std::int64_t* cursor = &g_count[static_cast<std::size_t>(r) * ncs];
            g_entries(r, [&](int row, int source, const Colour& v) {
                bucket_entries[static_cast<std::size_t>(cursor[row]++)] = {source, v.x, v.y, v.z};
            });
        }
        g_count = {};
        OpCount products = products_made;
        const auto t_rt = std::chrono::steady_clock::now();
        // R T = (R F) X: a block's row of R F, then each in-entry source times its row
        // of H, a private source straight through. Each thread holds two dense rows.
        std::vector<std::vector<int>> cols(static_cast<std::size_t>(nc_));
        std::vector<std::vector<Colour>> vals(static_cast<std::size_t>(nc_));
        // Grouping and R F only read the scene and source blocks. H is first
        // needed here, after the ordered coarse buckets have been written.
        if (transport_ready.valid())
            transport_ready.get();
        const SparseRows& H = transport.H;
        // The largest buckets first (each row is made alone: the order of the rows changes nothing).
        std::vector<int> by_size(ncs);
        for (int c = 0; c < nc_; ++c) {
            by_size[static_cast<std::size_t>(c)] = c;
        }
        std::stable_sort(by_size.begin(), by_size.end(), [&](int a, int b) {
            return bucket_start[static_cast<std::size_t>(a) + 1] - bucket_start[static_cast<std::size_t>(a)] >
                   bucket_start[static_cast<std::size_t>(b) + 1] - bucket_start[static_cast<std::size_t>(b)];
        });
#pragma omp parallel reduction(+ : products)
        {
            std::vector<Colour> rf(static_cast<std::size_t>(N)), acc(static_cast<std::size_t>(N));
            // The unknowns a row touched, as bits (read in increasing order) and as a list.
            const std::size_t words = (static_cast<std::size_t>(N) + 63) / 64;
            std::vector<std::uint64_t> rf_used(words, 0), used(words, 0);
            std::vector<int> rf_touched, touched;
            const auto mark = [](std::vector<std::uint64_t>& bits, std::vector<int>& list, std::size_t i) {
                std::uint64_t& w = bits[i >> 6];
                const std::uint64_t bit = std::uint64_t(1) << (i & 63);
                if (!(w & bit)) {
                    w |= bit;
                    list.push_back(static_cast<int>(i));
                }
            };
            // Puts the list in increasing order and clears the bits: a sort where the list is short,
            // else a pass over the words between its least and its largest.
            const auto in_order = [words](std::vector<std::uint64_t>& bits, std::vector<int>& list) {
                if (list.size() * 32 < words) {
                    std::sort(list.begin(), list.end());
                    for (const int i : list) {
                        bits[static_cast<std::size_t>(i) >> 6] = 0;
                    }
                    return;
                }
                const auto [lo, hi] = std::minmax_element(list.begin(), list.end());
                const std::size_t w0 = static_cast<std::size_t>(*lo) >> 6, w1 = static_cast<std::size_t>(*hi) >> 6;
                std::size_t k = 0;
                for (std::size_t w = w0; w <= w1; ++w) {
                    std::uint64_t word = bits[w];
                    while (word) {
                        list[k++] = static_cast<int>(w * 64 + static_cast<std::size_t>(__builtin_ctzll(word)));
                        word &= word - 1;
                    }
                    bits[w] = 0;
                }
            };
#pragma omp for schedule(dynamic, 1)
            for (int ci = 0; ci < nc_; ++ci) {
                const int c = by_size[static_cast<std::size_t>(ci)];
                for (std::int64_t q = bucket_start[static_cast<std::size_t>(c)];
                     q < bucket_start[static_cast<std::size_t>(c) + 1]; ++q) {
                    const RowEntry& s = bucket_entries[static_cast<std::size_t>(q)];
                    const std::size_t j = static_cast<std::size_t>(s.unknown);
                    mark(rf_used, rf_touched, j);
                    rf[j] = rf[j] + Colour{s.x, s.y, s.z};
                }
                // Increasing source, a fixed order of the sums.
                in_order(rf_used, rf_touched);
                for (const int ji : rf_touched) {
                    const std::size_t j = static_cast<std::size_t>(ji);
                    const Colour f = rf[j];
                    if (ji < nE) {
                        // X d on IN also carries the change of a relation deposit, if present.
                        if (relation && relation->col_start[j] != relation->col_start[j + 1]) {
                            mark(used, touched, j);
                            acc[j] = acc[j] + f;
                            products += 1;
                        }
                        products += H.start[j + 1] - H.start[j];
                        for (int bb = H.start[j]; bb < H.start[j + 1]; ++bb) {
                            const std::size_t o = static_cast<std::size_t>(H.cols[static_cast<std::size_t>(bb)]);
                            mark(used, touched, o);
                            acc[o] = acc[o] + H.vals[static_cast<std::size_t>(bb)] * f;
                        }
                    } else {
                        mark(used, touched, j);
                        acc[j] = acc[j] + f;
                        products += 1;
                    }
                    rf[j] = {};
                }
                rf_touched.clear();
                in_order(used, touched);
                std::vector<int>& row_cols = cols[static_cast<std::size_t>(c)];
                std::vector<Colour>& row_vals = vals[static_cast<std::size_t>(c)];
                row_cols.reserve(touched.size());
                row_vals.reserve(touched.size());
                for (const int o : touched) {
                    row_cols.push_back(o);
                    row_vals.push_back(acc[static_cast<std::size_t>(o)]);
                    acc[static_cast<std::size_t>(o)] = {};
                }
                touched.clear();
            }
        }
        const auto t_pack = std::chrono::steady_clock::now();
        // R T by rows, with its values as Colours kept beside the columns.
        RT_.start.assign(static_cast<std::size_t>(nc_) + 1, 0);
        for (int c = 0; c < nc_; ++c) {
            RT_.start[static_cast<std::size_t>(c) + 1] =
                RT_.start[static_cast<std::size_t>(c)] + static_cast<int>(cols[static_cast<std::size_t>(c)].size());
        }
        // One allocation each at the final size (no regrowth copies), and each row's buffers freed
        // once copied, so the peak holds the rows and the packed arrays only briefly per row.
        const std::size_t rt_size = static_cast<std::size_t>(RT_.start[static_cast<std::size_t>(nc_)]);
        RT_.cols.reserve(RT_.cols.size() + rt_size);
        std::vector<Colour> rt_vals;
        rt_vals.reserve(rt_size);
        for (int c = 0; c < nc_; ++c) {
            // Moved out: the locals free the row's storage at the end of the iteration.
            const std::vector<int> row_cols = std::move(cols[static_cast<std::size_t>(c)]);
            const std::vector<Colour> row_vals = std::move(vals[static_cast<std::size_t>(c)]);
            RT_.cols.insert(RT_.cols.end(), row_cols.begin(), row_cols.end());
            rt_vals.insert(rt_vals.end(), row_vals.begin(), row_vals.end());
        }
        rt_ = std::move(rt_vals);
        build_count_ = products + static_cast<OpCount>(rt_.size());
        correction_count_ =
            static_cast<OpCount>(rt_.size()) + static_cast<OpCount>(nc_) * nc_ + static_cast<OpCount>(N);
        {
            const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            const auto now = std::chrono::steady_clock::now();
            std::printf("COARSE_ROWS nc=%d groups_ms=%.1f bucket_ms=%.1f rt_ms=%.1f pack_ms=%.1f products=%lld "
                        "rt_values=%zu\n",
                        nc_, ms(t_start, t_bucket), ms(t_bucket, t_rt), ms(t_rt, t_pack), ms(t_pack, now),
                        static_cast<long long>(products), rt_.size());
        }
        rows_ = std::move(made);
        if (factored) {
            factor_for(dark);
        }
    }

    CoarseLevel::CoarseLevel(const CoarseLevel& rows, const std::vector<char>* dark)
        : ops_(rows.ops_), relation_(rows.relation_), scene_(rows.scene_), transport_(rows.transport_), nc_(rows.nc_),
          has_apply_(rows.has_apply_), build_count_(rows.build_count_), correction_count_(rows.correction_count_),
          serial_(next_serial++), rows_(rows.rows_) {
        factor_for(dark);
    }

    void CoarseLevel::factor_for(const std::vector<char>* dark) {
        const EntryNumbering& num = scene_.numbering;
        const int N = num.unknown_count;
        const int nE = num.entry_count;
        const Operators& ops = ops_;
        const AssembledScene& scene = scene_;
        const EntryRelation* relation = relation_;
        const SparseRows& H = transport_.H;
        const std::vector<int>& block_of_entry_ = rows_->block_of_entry;
        const std::vector<std::vector<int>>& entries_ = rows_->entries;
        const SparseRows& RT_ = rows_->RT;
        const std::vector<Colour>& rt_ = rows_->rt;
        share_of_entry_ = rows_->share;
        apply_passes_ = 0;
        // The fine operator cannot reach a structurally dark unknown. Prolong
        // only on the same reachable subspace, including when building R T P.
        // An entirely dark block has a zero P column, hence an identity column in A_c.
        if (dark) {
            for (const auto& group : entries_) {
                Real active = 0;
                bool restricted = false;
                for (const int e : group) {
                    const auto i = static_cast<std::size_t>(e);
                    if ((*dark)[i]) {
                        share_of_entry_[i] = 0;
                        restricted = true;
                    } else {
                        active += share_of_entry_[i];
                    }
                }
                if (restricted && active > 0) {
                    for (const int e : group) {
                        share_of_entry_[static_cast<std::size_t>(e)] /= active;
                    }
                }
            }
        }
        // A_c = I - (R T) P, a channel; (R T)'s columns (out-entries and private unknowns) times the
        // shares.
        const std::size_t n2 = static_cast<std::size_t>(nc_) * static_cast<std::size_t>(nc_);
        std::vector<Colour> a_colour(n2);
        for (int c = 0; c < nc_; ++c) {
            for (int a = RT_.start[static_cast<std::size_t>(c)]; a < RT_.start[static_cast<std::size_t>(c) + 1]; ++a) {
                const int o = RT_.cols[static_cast<std::size_t>(a)];
                const int q = block_of_entry_[static_cast<std::size_t>(o)];
                if (q < 0) {
                    continue;
                }
                a_colour[static_cast<std::size_t>(c) * nc_ + static_cast<std::size_t>(q)] =
                    a_colour[static_cast<std::size_t>(c) * nc_ + static_cast<std::size_t>(q)] +
                    share_of_entry_[static_cast<std::size_t>(o)] * rt_[static_cast<std::size_t>(a)];
            }
        }
        // The APPLY blocks: their part of R T P, by applying them to X P e_q once a
        // coarse unknown q (X P e_q: the in-entries H hands the block's out-entries'
        // shares to).
        if (has_apply_) {
            const SparseRows HT = transposed(H, N);
            for (int q = 0; q < nc_; ++q) {
                std::vector<Colour> z(static_cast<std::size_t>(N));
                for (const int e : entries_[static_cast<std::size_t>(q)]) {
                    const Real s = share_of_entry_[static_cast<std::size_t>(e)];
                    if (e >= nE) {
                        // A private unknown of P e_q: X passes it straight through.
                        z[static_cast<std::size_t>(e)] = z[static_cast<std::size_t>(e)] + s * Colour{1.0, 1.0, 1.0};
                        continue;
                    }
                    for (int k = HT.start[static_cast<std::size_t>(e)]; k < HT.start[static_cast<std::size_t>(e) + 1];
                         ++k) {
                        const std::size_t i = static_cast<std::size_t>(HT.cols[static_cast<std::size_t>(k)]);
                        z[i] = z[i] + (s * HT.vals[static_cast<std::size_t>(k)]) * Colour{1.0, 1.0, 1.0};
                    }
                }
                const std::vector<Colour> y = apply(ops, scene, z, FORMAT_APPLY, relation);
                ++apply_passes_;
                for (int c = 0; c < nc_; ++c) {
                    Colour sum{};
                    for (const int e : entries_[static_cast<std::size_t>(c)]) {
                        sum = sum + y[static_cast<std::size_t>(e)];
                    }
                    a_colour[static_cast<std::size_t>(c) * nc_ + static_cast<std::size_t>(q)] =
                        a_colour[static_cast<std::size_t>(c) * nc_ + static_cast<std::size_t>(q)] + sum;
                }
            }
        }
        // Three independent matrices, with the same pivot order within each.
        // Avoid hundreds of large team launches competing with support construction.
        const bool channels = gpu::inside_enabled() && nc_ >= 128 && omp_get_max_threads() >= 3;
        auto make_channel = [&](int ch) {
            lu_[ch].assign(n2, 0.0);
            for (int c = 0; c < nc_; ++c) {
                for (int q = 0; q < nc_; ++q) {
                    lu_[ch][static_cast<std::size_t>(c) * nc_ + static_cast<std::size_t>(q)] =
                        (c == q ? 1.0 : 0.0) -
                        a_colour[static_cast<std::size_t>(c) * nc_ + static_cast<std::size_t>(q)][ch];
                }
            }
            factor(lu_[ch], pivot_[ch], nc_);
        };
        if (!channels) {
            for (int ch = 0; ch < 3; ++ch)
                make_channel(ch);
            return;
        }
        std::exception_ptr failed[3];
#pragma omp parallel for num_threads(3)
        for (int ch = 0; ch < 3; ++ch) {
            try {
                make_channel(ch);
            } catch (...) {
                failed[ch] = std::current_exception();
            }
        }
        for (const auto& error : failed)
            if (error)
                std::rethrow_exception(error);
    }

    void CoarseLevel::solve_channel(int ch, std::vector<Real>& b) const {
        lu_solve(lu_[ch], pivot_[ch], nc_, b);
    }

    void CoarseLevel::correct(const std::vector<Colour>& d, std::vector<Colour>& u) const {
        const SparseRows& RT_ = rows_->RT;
        const std::vector<Colour>& rt_ = rows_->rt;
        const std::vector<std::vector<int>>& entries_ = rows_->entries;
        std::vector<Colour> r(static_cast<std::size_t>(nc_));
        for (int c = 0; c < nc_; ++c) {
            Colour s{};
            for (int a = RT_.start[static_cast<std::size_t>(c)]; a < RT_.start[static_cast<std::size_t>(c) + 1]; ++a) {
                s = s + rt_[static_cast<std::size_t>(a)] *
                            d[static_cast<std::size_t>(RT_.cols[static_cast<std::size_t>(a)])];
            }
            r[static_cast<std::size_t>(c)] = s;
        }
        if (has_apply_) {
            // The APPLY blocks' part of R T d: X d, then the blocks applied.
            std::vector<Colour> hd;
            apply_transport(transport_, d, hd);
            std::vector<Colour> xd(d.size());
            for (std::size_t k = 0; k < d.size(); ++k) {
                xd[k] = d[k] + hd[k];
            }
            const std::vector<Colour> y = apply(ops_, scene_, xd, FORMAT_APPLY, relation_);
            for (int c = 0; c < nc_; ++c) {
                for (const int e : entries_[static_cast<std::size_t>(c)]) {
                    r[static_cast<std::size_t>(c)] = r[static_cast<std::size_t>(c)] + y[static_cast<std::size_t>(e)];
                }
            }
        }
        for (int ch = 0; ch < 3; ++ch) {
            std::vector<Real> b(static_cast<std::size_t>(nc_));
            for (int c = 0; c < nc_; ++c) {
                b[static_cast<std::size_t>(c)] = r[static_cast<std::size_t>(c)][ch];
            }
            lu_solve(lu_[ch], pivot_[ch], nc_, b);
            for (int c = 0; c < nc_; ++c) {
                // A coarse update is an accelerator, not a physical source. Reject
                // the whole restriction group's decrement if its prolongation
                // would remove more than any member holds. The fine iteration
                // remains unchanged; never clip a solved coefficient.
                const auto& group = entries_[static_cast<std::size_t>(c)];
                const Real delta = b[static_cast<std::size_t>(c)];
                if (delta < 0 && std::any_of(
                                     group.begin(), group.end(),
                                     [&](int e) {
                                         const auto i = static_cast<std::size_t>(e);
                                         return u[i][ch] + delta * share_of_entry_[i] < 0;
                                     })) {
                    continue;
                }
                for (const int e : group) {
                    const Real add = b[static_cast<std::size_t>(c)] * share_of_entry_[static_cast<std::size_t>(e)];
                    Colour& v = u[static_cast<std::size_t>(e)];
                    (ch == 0 ? v.x : ch == 1 ? v.y : v.z) += add;
                }
            }
        }
    }

}  // namespace bolt
