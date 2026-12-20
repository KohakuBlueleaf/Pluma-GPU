#include "bolt/unified/field_files.hpp"

#include <cstdio>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>

#include "bolt/io/npy.hpp"

namespace bolt {

    namespace {

        using I4 = std::vector<std::int32_t>;

        std::string json_text(const std::string& s) {
            std::string out = "\"";
            for (const char c : s) {
                if (c == '"' || c == '\\') {
                    out += '\\';
                    out += c;
                } else if (static_cast<unsigned char>(c) < 0x20) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof buffer, "\\u%04x", static_cast<unsigned>(c));
                    out += buffer;
                } else {
                    out += c;
                }
            }
            return out + "\"";
        }

        std::vector<Real> flat(const std::vector<Colour>& v) {
            std::vector<Real> out;
            out.reserve(3 * v.size());
            for (const Colour& c : v) {
                out.push_back(c.x);
                out.push_back(c.y);
                out.push_back(c.z);
            }
            return out;
        }

        void write_colours(const std::string& path, const std::vector<Colour>& v) {
            write_npy(path, flat(v), {v.size(), 3});
        }

        std::vector<Colour> read_colours(const std::string& path) {
            const std::vector<Real> v = read_npy_f8(path);
            if (v.size() % 3 != 0) {
                throw std::runtime_error("read_built_field: " + path + " is not of three channels");
            }
            std::vector<Colour> out(v.size() / 3);
            for (std::size_t i = 0; i < out.size(); ++i) {
                out[i] = {v[3 * i], v[3 * i + 1], v[3 * i + 2]};
            }
            return out;
        }

        I4 i4(const std::vector<int>& v) {
            return I4(v.begin(), v.end());
        }

        std::vector<int> ints(const I4& v) {
            return std::vector<int>(v.begin(), v.end());
        }

        void write_part(const std::string& d, const FieldPart& part) {
            I4 table;
            for (std::size_t k = 0; k < part.blocks.size(); ++k) {
                const Block& block = part.blocks[k];
                table.push_back(static_cast<std::int32_t>(block.from.kind));
                table.push_back(block.from.index);
                table.push_back(static_cast<std::int32_t>(block.to.kind));
                table.push_back(block.to.index);
                table.push_back(static_cast<std::int32_t>(block.arrival));
                const SparseBlock t = triplets_of(block);
                const std::string p = d + "/block" + std::to_string(k);
                write_npy(p + "_rows.npy", i4(t.rows));
                write_npy(p + "_cols.npy", i4(t.cols));
                write_colours(p + "_vals.npy", t.vals);
                write_npy(p + "_group_begin.npy", i4(t.group_begin));
            }
            write_npy(d + "/blocks.npy", table, {part.blocks.size(), 5});
            if (part.first_rays) {
                write_colours(d + "/first_rays.npy", *part.first_rays);
            }
        }

        void write_built(const std::string& d, const BuiltFieldPart& b) {
            const std::size_t n = b.exits.size();
            I4 out(n), face(n), key(2 * n), field_law(n);
            std::vector<Real> st(2 * n), direction(3 * n), start(n);
            std::vector<Colour> weight(n);
            for (std::size_t i = 0; i < n; ++i) {
                const BuiltExit& x = b.exits[i];
                out[i] = x.out;
                face[i] = x.face;
                st[2 * i] = x.st.x;
                st[2 * i + 1] = x.st.y;
                direction[3 * i] = x.direction.x;
                direction[3 * i + 1] = x.direction.y;
                direction[3 * i + 2] = x.direction.z;
                weight[i] = x.weight;
                start[i] = x.start;
                // The key's low and high words, as their bits.
                key[2 * i] = static_cast<std::int32_t>(static_cast<std::uint32_t>(x.key));
                key[2 * i + 1] = static_cast<std::int32_t>(static_cast<std::uint32_t>(x.key >> 32));
                field_law[i] = x.field_law ? 1 : 0;
            }
            write_npy(d + "/exit_start.npy", i4(b.exit_start));
            write_npy(d + "/exit_out.npy", out);
            write_npy(d + "/exit_face.npy", face);
            write_npy(d + "/exit_st.npy", st, {n, 2});
            write_npy(d + "/exit_direction.npy", direction, {n, 3});
            write_colours(d + "/exit_weight.npy", weight);
            write_npy(d + "/exit_start_weight.npy", start);
            write_npy(d + "/exit_key.npy", key, {n, 2});
            write_npy(d + "/exit_field_law.npy", field_law);
            write_colours(d + "/losses_absorbed.npy", b.losses.absorbed);
            write_colours(d + "/losses_cut.npy", b.losses.cut);
            write_colours(d + "/losses_lost.npy", b.losses.lost);
            write_colours(d + "/losses_unresolved.npy", b.losses.unresolved);
            write_npy(d + "/rays.npy", i4(b.rays));
            write_colours(d + "/column_se.npy", b.column_se);
        }

    }  // namespace

    void write_built_fields(const std::string& dir, const FieldFilesHeader& header,
                            const std::vector<std::shared_ptr<const FieldPart>>& parts,
                            const std::vector<std::shared_ptr<const BuiltFieldPart>>& built) {
        std::filesystem::create_directories(dir);
        std::map<std::pair<const FieldPart*, const BuiltFieldPart*>, std::size_t> first;
        std::string cells;
        for (std::size_t c = 0; c < std::max(parts.size(), built.size()); ++c) {
            const FieldPart* p = c < parts.size() ? parts[c].get() : nullptr;
            const BuiltFieldPart* b = c < built.size() ? built[c].get() : nullptr;
            std::string same = "null";
            if (p || b) {
                const auto [it, added] = first.emplace(std::make_pair(p, b), c);
                if (added) {
                    const std::string d = dir + "/cell_" + std::to_string(c);
                    std::filesystem::create_directories(d);
                    write_part(d, p ? *p : FieldPart{});
                    if (b) {
                        write_built(d, *b);
                    }
                } else {
                    same = std::to_string(it->second);
                }
            }
            cells += std::string(c ? ",\n" : "\n") + "    {\"cell\": " + std::to_string(c) +
                     ", \"name\": " + json_text(c < header.names.size() ? header.names[c] : "") +
                     ", \"blocks\": " + std::to_string(p ? p->blocks.size() : 0) +
                     ", \"built\": " + (b ? "true" : "false") + ", \"same_as\": " + same +
                     ", \"in\": " + std::to_string(c < header.in_counts.size() ? header.in_counts[c] : 0) +
                     ", \"out\": " + std::to_string(c < header.out_counts.size() ? header.out_counts[c] : 0) +
                     ", \"exits\": " + std::to_string(b ? b->exits.size() : 0) +
                     ", \"rays\": " + std::to_string(b ? b->total_rays : 0) + "}";
        }
        std::ofstream out(dir + "/field.json");
        if (!out) {
            throw std::runtime_error("write_built_fields: cannot open " + dir + "/field.json");
        }
        out << "{\n  \"scene\": " << json_text(header.scene) << ",\n  \"kind\": " << json_text(header.kind)
            << ",\n  \"real\": " << json_text(sizeof(Real) == 4 ? "fp32" : "fp64")
            << ",\n  \"lp\": " << header.counts.l_p << ",\n  \"ld\": " << header.counts.l_d
            << ",\n  \"events\": " << header.counts.max_events << ",\n  \"stream\": " << header.counts.stream
            << ",\n  \"share\": " << json_text(header.share) << ",\n  \"handon\": " << json_text(header.hand_on)
            << ",\n  \"cells\": [" << cells << "\n  ]\n}\n";
        if (!out) {
            throw std::runtime_error("write_built_fields: cannot write " + dir + "/field.json");
        }
    }

    BuiltFieldPart read_built_field(const std::string& d) {
        BuiltFieldPart b;
        const I4 table = read_npy_i4(d + "/blocks.npy");
        if (table.size() % 5 != 0) {
            throw std::runtime_error("read_built_field: " + d + "/blocks.npy is not of five columns");
        }
        for (std::size_t k = 0; k < table.size() / 5; ++k) {
            Block block;
            block.from = {static_cast<SetKind>(table[5 * k]), table[5 * k + 1]};
            block.to = {static_cast<SetKind>(table[5 * k + 2]), table[5 * k + 3]};
            block.arrival = static_cast<Arrival>(table[5 * k + 4]);
            const std::string p = d + "/block" + std::to_string(k);
            SparseBlock t;
            t.rows = ints(read_npy_i4(p + "_rows.npy"));
            t.cols = ints(read_npy_i4(p + "_cols.npy"));
            t.vals = read_colours(p + "_vals.npy");
            t.group_begin = ints(read_npy_i4(p + "_group_begin.npy"));
            if (t.rows.size() != t.cols.size() || t.rows.size() != t.vals.size()) {
                throw std::runtime_error("read_built_field: the triplets of " + p + " differ in length");
            }
            block.payload = std::move(t);
            b.part.blocks.push_back(std::move(block));
        }
        if (std::filesystem::exists(d + "/first_rays.npy")) {
            b.part.first_rays = read_colours(d + "/first_rays.npy");
        }
        if (!std::filesystem::exists(d + "/exit_start.npy")) {
            return b;
        }
        b.exit_start = ints(read_npy_i4(d + "/exit_start.npy"));
        const I4 out = read_npy_i4(d + "/exit_out.npy");
        const I4 face = read_npy_i4(d + "/exit_face.npy");
        const I4 key = read_npy_i4(d + "/exit_key.npy");
        const I4 field_law = read_npy_i4(d + "/exit_field_law.npy");
        const std::vector<Real> st = read_npy_f8(d + "/exit_st.npy");
        const std::vector<Real> direction = read_npy_f8(d + "/exit_direction.npy");
        const std::vector<Colour> weight = read_colours(d + "/exit_weight.npy");
        const std::vector<Real> start = read_npy_f8(d + "/exit_start_weight.npy");
        const std::size_t n = out.size();
        if (face.size() != n || key.size() != 2 * n || field_law.size() != n || st.size() != 2 * n ||
            direction.size() != 3 * n || weight.size() != n || start.size() != n) {
            throw std::runtime_error("read_built_field: the exits of " + d + " differ in length");
        }
        b.exits.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            BuiltExit& x = b.exits[i];
            x.out = out[i];
            x.face = face[i];
            x.st = {st[2 * i], st[2 * i + 1]};
            x.direction = {direction[3 * i], direction[3 * i + 1], direction[3 * i + 2]};
            x.weight = weight[i];
            x.start = start[i];
            x.key = static_cast<std::uint64_t>(static_cast<std::uint32_t>(key[2 * i])) |
                    (static_cast<std::uint64_t>(static_cast<std::uint32_t>(key[2 * i + 1])) << 32);
            x.field_law = field_law[i] != 0;
        }
        b.losses.absorbed = read_colours(d + "/losses_absorbed.npy");
        b.losses.cut = read_colours(d + "/losses_cut.npy");
        b.losses.lost = read_colours(d + "/losses_lost.npy");
        b.losses.unresolved = read_colours(d + "/losses_unresolved.npy");
        b.rays = ints(read_npy_i4(d + "/rays.npy"));
        b.column_se = read_colours(d + "/column_se.npy");
        for (const int r : b.rays) {
            b.total_rays += r;
        }
        return b;
    }

}  // namespace bolt
