// Compares two builder products written by write_built_fields (read_scene field=DIR), cell by cell: the
// blocks' patterns and values, the exits of each in-entry (matched by line key, out-entry, face and field law,
// in any order), the losses and the lines; and for each side, the largest departure of a column's fates from
// its flux (blocks + first rays + losses = 1, build_field.hpp). It prints the numbers and the first
// difference (a column's flux is not closed where the cell expressed its part: printed -1); status 0 when the
// structures agree (and, with tol=REL, the values within REL), 1 otherwise. blocks=0 leaves the blocks out (a
// product with none: build_field_gpu's); it prints how many in-entries' exits differ in number or in their lines
// and the largest difference of a matched exit's face point and direction.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "bolt/unified/field_files.hpp"

using namespace bolt;

namespace {

    Real largest_abs(Colour c) {
        return std::max({std::abs(c.x), std::abs(c.y), std::abs(c.z)});
    }

    Real sum_abs(Colour c) {
        return std::abs(c.x) + std::abs(c.y) + std::abs(c.z);
    }

    // The differences of one kind of value: the largest absolute one, where it is, and the L1 sums.
    struct Diff {
        double largest = 0.0, l1 = 0.0, size = 0.0;
        std::string where;
        void add(Colour a, Colour b, const std::string& at) {
            const Colour d = a - b;
            const double m = largest_abs(d);
            if (m > largest) {
                largest = m;
                where = at;
            }
            l1 += sum_abs(d);
            size += sum_abs(a);
        }
        double relative() const { return size > 0.0 ? l1 / size : (l1 > 0.0 ? 1.0 : 0.0); }
        void merge(const Diff& o) {
            if (o.largest > largest) {
                largest = o.largest;
                where = o.where;
            }
            l1 += o.l1;
            size += o.size;
        }
    };

    // What the comparison of a cell found.
    struct Result {
        long structure = 0;
        std::string first;
        Diff blocks, exits, losses, places, directions;
        // The in-entries compared, and of them those whose exits differ in number or in their lines.
        long entries = 0, entries_differ = 0;
        double flux_a = 0.0, flux_b = 0.0;
        void differ(const std::string& what) {
            if (structure++ == 0) {
                first = what;
            }
        }
    };

    std::map<std::pair<int, int>, Colour> entries_of(const SparseBlock& t) {
        std::map<std::pair<int, int>, Colour> m;
        for (std::size_t k = 0; k < t.rows.size(); ++k) {
            m[{t.rows[k], t.cols[k]}] = m[{t.rows[k], t.cols[k]}] + t.vals[k];
        }
        return m;
    }

    // The largest departure over the columns that have lines of: the column's out-entry sums of every
    // block from IN to OUT, its first rays and its losses, from 1, a channel each.
    double flux_departure(const BuiltFieldPart& b) {
        if (b.rays.empty()) {
            // No builder's product (a part the cell expressed): no losses to close a column with.
            return -1.0;
        }
        const std::size_t n_in = b.rays.size();
        std::vector<Colour> total(n_in, Colour{});
        for (const Block& block : b.part.blocks) {
            if (block.from.kind != SetKind::IN || block.to.kind != SetKind::OUT) {
                continue;
            }
            const SparseBlock& t = std::get<SparseBlock>(block.payload);
            for (std::size_t k = 0; k < t.cols.size(); ++k) {
                total[static_cast<std::size_t>(t.cols[k])] = total[static_cast<std::size_t>(t.cols[k])] + t.vals[k];
            }
        }
        double worst = 0.0;
        for (std::size_t e = 0; e < n_in; ++e) {
            if (b.rays[e] == 0) {
                continue;
            }
            Colour s = total[e] + b.losses.absorbed[e] + b.losses.cut[e] + b.losses.lost[e] + b.losses.unresolved[e];
            if (b.part.first_rays) {
                s = s + (*b.part.first_rays)[e];
            }
            worst = std::max<double>(worst, largest_abs(s - Colour{1.0, 1.0, 1.0}));
        }
        return worst;
    }

    using ExitKey = std::tuple<std::uint64_t, int, int, bool>;

    ExitKey exit_key(const BuiltExit& x) {
        return {x.key, x.out, x.face, x.field_law};
    }

    void compare_cell(const BuiltFieldPart& a, const BuiltFieldPart& b, bool with_blocks, Result& r) {
        r.flux_a = with_blocks ? flux_departure(a) : -1.0;
        r.flux_b = with_blocks ? flux_departure(b) : -1.0;
        if (!with_blocks) {
        } else if (a.part.blocks.size() != b.part.blocks.size()) {
            r.differ("blocks: " + std::to_string(a.part.blocks.size()) + " against " +
                     std::to_string(b.part.blocks.size()));
            return;
        }
        for (std::size_t k = 0; with_blocks && k < a.part.blocks.size(); ++k) {
            const Block& ba = a.part.blocks[k];
            const Block& bb = b.part.blocks[k];
            const std::string name = "block " + std::to_string(k);
            if (!(ba.from == bb.from) || !(ba.to == bb.to) || ba.arrival != bb.arrival) {
                r.differ(name + ": its sets or its arrival");
                continue;
            }
            const auto ma = entries_of(std::get<SparseBlock>(ba.payload));
            const auto mb = entries_of(std::get<SparseBlock>(bb.payload));
            for (const auto& [at, va] : ma) {
                const auto it = mb.find(at);
                const std::string where =
                    name + " (out " + std::to_string(at.first) + ", in " + std::to_string(at.second) + ")";
                if (it == mb.end()) {
                    r.differ(where + ": only in A");
                    r.blocks.add(va, Colour{}, where);
                } else {
                    r.blocks.add(va, it->second, where);
                }
            }
            for (const auto& [at, vb] : mb) {
                if (!ma.count(at)) {
                    const std::string where =
                        name + " (out " + std::to_string(at.first) + ", in " + std::to_string(at.second) + ")";
                    r.differ(where + ": only in B");
                    r.blocks.add(Colour{}, vb, where);
                }
            }
        }
        if (a.rays.empty() && b.rays.empty()) {
            return;
        }
        if (a.rays != b.rays) {
            r.differ("the lines by in-entry");
        }
        const std::size_t n_in = std::min(a.rays.size(), b.rays.size());
        if (a.exit_start.size() != n_in + 1 || b.exit_start.size() != n_in + 1) {
            r.differ("exit_start: its length");
            return;
        }
        for (std::size_t e = 0; e < n_in; ++e) {
            r.losses.add(a.losses.absorbed[e], b.losses.absorbed[e], "absorbed of in " + std::to_string(e));
            r.losses.add(a.losses.cut[e], b.losses.cut[e], "cut of in " + std::to_string(e));
            r.losses.add(a.losses.lost[e], b.losses.lost[e], "lost of in " + std::to_string(e));
            r.losses.add(a.losses.unresolved[e], b.losses.unresolved[e], "unresolved of in " + std::to_string(e));
            std::vector<BuiltExit> xa(a.exits.begin() + a.exit_start[e], a.exits.begin() + a.exit_start[e + 1]);
            std::vector<BuiltExit> xb(b.exits.begin() + b.exit_start[e], b.exits.begin() + b.exit_start[e + 1]);
            ++r.entries;
            if (xa.size() != xb.size()) {
                ++r.entries_differ;
                r.differ("in " + std::to_string(e) + ": " + std::to_string(xa.size()) + " exits against " +
                         std::to_string(xb.size()));
                continue;
            }
            const auto by_key = [](const BuiltExit& p, const BuiltExit& q) { return exit_key(p) < exit_key(q); };
            std::stable_sort(xa.begin(), xa.end(), by_key);
            std::stable_sort(xb.begin(), xb.end(), by_key);
            for (std::size_t i = 0; i < xa.size(); ++i) {
                const std::string where = "in " + std::to_string(e) + ", exit " + std::to_string(i) + " (key " +
                                          std::to_string(xa[i].key) + ", out " + std::to_string(xa[i].out) + ")";
                if (exit_key(xa[i]) != exit_key(xb[i])) {
                    ++r.entries_differ;
                    r.differ(where + ": its line, out-entry, face or field law");
                    break;
                }
                r.exits.add(xa[i].weight, xb[i].weight, where);
                r.places.add({xa[i].st.x, xa[i].st.y, 0.0}, {xb[i].st.x, xb[i].st.y, 0.0}, where);
                r.directions.add(xa[i].direction, xb[i].direction, where);
            }
        }
    }

    std::set<int> cells_in(const std::string& dir) {
        std::set<int> cells;
        for (const auto& f : std::filesystem::directory_iterator(dir)) {
            const std::string name = f.path().filename().string();
            if (f.is_directory() && name.rfind("cell_", 0) == 0) {
                cells.insert(std::atoi(name.c_str() + 5));
            }
        }
        return cells;
    }

}  // namespace

int main(int argc, char** argv) {
    // The keys: tol=REL, and blocks=0 to leave the blocks out (a product with no blocks: build_field_gpu's).
    bool has_tol = false, with_blocks = true, keys_valid = argc >= 3;
    double tol = 0.0;
    for (int k = 3; k < argc; ++k) {
        const std::string key = argv[k];
        if (key.rfind("tol=", 0) == 0) {
            has_tol = true;
            tol = std::atof(key.c_str() + 4);
        } else if (key == "blocks=0" || key == "blocks=1") {
            with_blocks = key == "blocks=1";
        } else {
            keys_valid = false;
        }
    }
    if (!keys_valid) {
        std::fprintf(stderr, "usage: %s A B [tol=REL] [blocks=0|1]  (A, B: the folders of read_scene field=DIR)\n",
                     argv[0]);
        return 2;
    }
    const std::string dir_a = argv[1], dir_b = argv[2];
    for (const std::string& d : {dir_a, dir_b}) {
        if (!std::filesystem::exists(d + "/field.json")) {
            std::fprintf(stderr, "%s has no field.json\n", d.c_str());
            return 2;
        }
    }
    const std::set<int> ca = cells_in(dir_a), cb = cells_in(dir_b);
    std::set<int> all = ca;
    all.insert(cb.begin(), cb.end());
    std::printf("%6s %9s %9s %11s %11s %11s %11s %11s %11s\n", "cell", "exits", "struct", "block_max", "block_rel",
                "exit_max", "loss_max", "flux_A", "flux_B");
    Result total;
    long cells_differ = 0;
    std::string first;
    for (const int c : all) {
        Result r;
        long exits = 0;
        if (!ca.count(c) || !cb.count(c)) {
            r.differ(std::string("the cell is only in ") + (ca.count(c) ? "A" : "B"));
        } else {
            const std::string name = "/cell_" + std::to_string(c);
            const BuiltFieldPart a = read_built_field(dir_a + name);
            const BuiltFieldPart b = read_built_field(dir_b + name);
            exits = static_cast<long>(a.exits.size());
            compare_cell(a, b, with_blocks, r);
        }
        std::printf("%6d %9ld %9ld %11.3e %11.3e %11.3e %11.3e %11.3e %11.3e\n", c, exits, r.structure,
                    r.blocks.largest, r.blocks.relative(), r.exits.largest, r.losses.largest, r.flux_a, r.flux_b);
        if (r.structure > 0) {
            ++cells_differ;
            if (first.empty()) {
                first = "cell " + std::to_string(c) + ": " + r.first;
            }
        }
        total.structure += r.structure;
        total.blocks.merge(r.blocks);
        total.exits.merge(r.exits);
        total.losses.merge(r.losses);
        total.places.merge(r.places);
        total.directions.merge(r.directions);
        total.entries += r.entries;
        total.entries_differ += r.entries_differ;
        total.flux_a = std::max(total.flux_a, r.flux_a);
        total.flux_b = std::max(total.flux_b, r.flux_b);
    }
    std::printf("\ncells %zu, cells whose structure differs %ld (differences %ld)\n", all.size(), cells_differ,
                total.structure);
    if (!first.empty()) {
        std::printf("first difference: %s\n", first.c_str());
    }
    std::printf("blocks: largest difference %.3e at %s, relative L1 %.3e\n", total.blocks.largest,
                total.blocks.where.empty() ? "-" : total.blocks.where.c_str(), total.blocks.relative());
    std::printf("exits:  largest difference %.3e at %s, relative L1 %.3e\n", total.exits.largest,
                total.exits.where.empty() ? "-" : total.exits.where.c_str(), total.exits.relative());
    std::printf("in-entries whose exits differ in number or lines: %ld of %ld\n", total.entries_differ, total.entries);
    std::printf("exits matched: largest difference of the face point %.3e, of the direction %.3e\n",
                total.places.largest, total.directions.largest);
    std::printf("losses: largest difference %.3e at %s\n", total.losses.largest,
                total.losses.where.empty() ? "-" : total.losses.where.c_str());
    std::printf("flux: largest departure of a column from 1, A %.3e, B %.3e\n", total.flux_a, total.flux_b);
    const bool same_structure = total.structure == 0;
    const bool within = !has_tol || (total.blocks.relative() <= tol && total.exits.relative() <= tol);
    const bool identical = same_structure && total.blocks.l1 == 0.0 && total.exits.l1 == 0.0 && total.losses.l1 == 0.0;
    std::printf("verdict: %s\n", identical         ? "identical"
                                 : !same_structure ? "the structures differ"
                                 : within          ? (has_tol ? "the values differ within tol" : "the values differ")
                                                   : "the values differ beyond tol");
    return same_structure && within ? 0 : 1;
}
