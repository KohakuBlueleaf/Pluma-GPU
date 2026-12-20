#include "src/read/host/scene_view.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include <cuda_runtime.h>

namespace bcu {

    namespace {

        template <typename T>
        constexpr Type type_of();
        template <>
        constexpr Type type_of<float>() {
            return Type::F32;
        }
        template <>
        constexpr Type type_of<int>() {
            return Type::I32;
        }
        template <>
        constexpr Type type_of<std::uint8_t>() {
            return Type::U8;
        }
        template <>
        constexpr Type type_of<std::int8_t>() {
            return Type::I8;
        }
        template <>
        constexpr Type type_of<std::int64_t>() {
            return Type::I64;
        }
        template <>
        constexpr Type type_of<std::uint32_t>() {
            return Type::U32;
        }
        template <>
        constexpr Type type_of<std::int16_t>() {
            return Type::I16;
        }
        template <>
        constexpr Type type_of<std::uint64_t>() {
            return Type::U64;
        }

        template <typename T>
        const T* section_pointer(const DeviceContainer& c, const char* name) {
            const auto it = c.by_name.find(name);
            if (it == c.by_name.end()) {
                throw std::runtime_error(std::string("the container has no section ") + name);
            }
            if (c.entries[static_cast<std::size_t>(it->second)].type != type_of<T>()) {
                throw std::runtime_error(std::string("section ") + name + " is not of the type the device reads");
            }
            return reinterpret_cast<const T*>(c.section(it->second));
        }

        // The surface table of a prefix: `surf.field.` the Field reader's (the whole arrival), `surf.` the Flight reader's (the complement).
        FitTable fit_table(const DeviceContainer& c, const std::string& prefix) {
            FitTable t{};
            t.i = section_pointer<int>(c, (prefix + "fit.i").c_str());
            t.f = section_pointer<float>(c, (prefix + "fit.f").c_str());
            t.node = section_pointer<float>(c, (prefix + "node.f").c_str());
            t.node_first = section_pointer<int>(c, (prefix + "node.f.first").c_str());
            t.knots0 = section_pointer<float>(c, (prefix + "knots0").c_str());
            t.knots0_first = section_pointer<int>(c, (prefix + "knots0.first").c_str());
            t.knots1 = section_pointer<float>(c, (prefix + "knots1").c_str());
            t.knots1_first = section_pointer<int>(c, (prefix + "knots1.first").c_str());
            t.knots2 = section_pointer<float>(c, (prefix + "knots2").c_str());
            t.knots2_first = section_pointer<int>(c, (prefix + "knots2.first").c_str());
            t.term_i = section_pointer<int>(c, (prefix + "term.i").c_str());
            t.term_fit = section_pointer<int>(c, (prefix + "term.fit").c_str());
            t.terms = static_cast<int>(c.entries[static_cast<std::size_t>(c.by_name.at(prefix + "term.fit"))].rows);
            return t;
        }

    }  // namespace

    std::vector<float> cell_pitches(const DeviceContainer& c) {
        const auto face_first = download_ints(c, "face.first"), poly_first = download_ints(c, "face.poly_first"), face_i = download_ints(c, "face.i");
        const auto face_f = download_floats(c, "face.f"), poly = download_floats(c, "face.poly");
        std::vector<float> pitch(face_first.size() > 0 ? face_first.size() - 1 : 0, 0.0f);
        for (std::size_t cell = 0; cell < pitch.size(); ++cell) {
            float step = 0.0f;
            for (int face = face_first[cell]; face < face_first[cell + 1]; ++face) {
                const std::size_t f = static_cast<std::size_t>(face);
                const int begin = poly_first[f], end = poly_first[f + 1];
                if (end <= begin) {
                    continue;
                }
                float lox = poly[2 * static_cast<std::size_t>(begin)], loy = poly[2 * static_cast<std::size_t>(begin) + 1], hix = lox, hiy = loy;
                for (int k = begin; k < end; ++k) {
                    const float x = poly[2 * static_cast<std::size_t>(k)], y = poly[2 * static_cast<std::size_t>(k) + 1];
                    lox = std::min(lox, x);
                    loy = std::min(loy, y);
                    hix = std::max(hix, x);
                    hiy = std::max(hiy, y);
                }
                const float* g = &face_f[9 * f];
                const float eu = std::sqrt(g[3] * g[3] + g[4] * g[4] + g[5] * g[5]), ev = std::sqrt(g[6] * g[6] + g[7] * g[7] + g[8] * g[8]);
                step = std::max({step, (hix - lox) * eu / static_cast<float>(std::max(1, face_i[3 * f + 1])), (hiy - loy) * ev / static_cast<float>(std::max(1, face_i[3 * f + 2]))});
            }
            pitch[cell] = step;
        }
        return pitch;
    }

    namespace {
        // The token after `name=` in the keys text, or "" where there is none.
        std::string key_token(const std::string& text, const std::string& name) {
            std::istringstream in(text);
            std::string word;
            const std::string head = name + "=";
            while (in >> word) {
                if (word.compare(0, head.size(), head) == 0) {
                    return word.substr(head.size());
                }
            }
            return std::string();
        }
    }  // namespace

    void refuse_unassumed_keys(const DeviceContainer& c, bool sky_draws_given, int sky_draws) {
        const std::string options = section_text(c, "meta.options"), keys = section_text(c, "meta.keys");
        // (the CPU's key, the container's option of that name, the value the device assumes)
        struct Option {
            const char* key;
            const char* option;
            int assumed;
            const char* means;
        };
        const Option table[] = {{"gather", "gather", 5, "split"}, {"arrival", "arrival", 0, "map"}, {"spatial", "spatial", 1, ""}, {"chart_read", "chart_read", 1, ""}, {"gform", "gather_form", 0, "point"},
                                {"gdetect", "gather_detect", 0, "map"}, {"gm", "gather_m", 2, ""}, {"gk", "gather_k", 4, ""}, {"nodes", "nodes", 0, ""}, {"exchange", "exchange", 0, ""},
                                {"spacing", "spacing", 8, ""}};
        for (const Option& o : table) {
            int value = 0;
            try {
                value = option_value(options, o.option);
            } catch (const std::exception&) {
                throw std::runtime_error(std::string("refused: the container does not say its key ") + o.key + " (the device reads " + std::to_string(o.assumed) + " only)");
            }
            if (value != o.assumed) {
                throw std::runtime_error(std::string("refused: the container was made with ") + o.key + "=" + std::to_string(value) + "; the device reads " + o.key + "=" + std::to_string(o.assumed) +
                                         (o.means[0] != 0 ? std::string(" (") + o.means + ")" : std::string()) + " only");
            }
        }
        float e = 0.0f;
        try {
            e = option_float(options, "e");
        } catch (const std::exception&) {
            throw std::runtime_error("refused: the container does not say its key e (the device reads e=0.02 only)");
        }
        if (!(std::fabs(e - 0.02f) <= 1.0e-6f)) {
            throw std::runtime_error("refused: the container was made with e=" + std::to_string(e) + "; the device reads e=0.02 only");
        }
        const struct {
            const char* key;
            const char* assumed;
        } words[] = {{"hm", "8"}, {"tc", "0.5"}, {"skyd", "0"}, {"sources", "split"}};
        for (const auto& w : words) {
            const std::string token = key_token(keys, w.key);
            if (token != w.assumed) {
                throw std::runtime_error(std::string("refused: the container was made with ") + w.key + "=" + (token.empty() ? "(not said)" : token) + "; the device reads " + w.key + "=" + w.assumed + " only");
            }
        }
        const std::string skyn = key_token(keys, "skyn");
        if (!sky_draws_given && skyn != std::to_string(sky_draws)) {
            throw std::runtime_error("refused: the container was made with skyn=" + (skyn.empty() ? std::string("(not said)") : skyn) + "; the device takes " + std::to_string(sky_draws) +
                                     " draws of the sky unless --sky=N says otherwise");
        }
    }

    void refuse_cells_that_are_not_boxes(const DeviceContainer& c) {
        const auto cells = download_ints(c, "cell.i"), face_first = download_ints(c, "face.first"), poly_first = download_ints(c, "face.poly_first"), world_first = download_ints(c, "world.face.first");
        for (std::size_t cell = 0; 8 * cell + 7 < cells.size(); ++cell) {
            if (cells[8 * cell] != 1) {
                continue;
            }
            const int first = face_first[cell], faces = face_first[cell + 1] - first;
            bool box = faces == 6 && world_first[cell + 1] - world_first[cell] == 6;
            for (int f = 0; box && f < faces; ++f) {
                box = poly_first[static_cast<std::size_t>(first + f) + 1] - poly_first[static_cast<std::size_t>(first + f)] == 4;
            }
            if (!box) {
                throw std::runtime_error("refused: the shell control (shell > 1) crosses the first face of a cell by its geometry, for cells that are boxes (six quadrilateral faces): cell " +
                                         std::to_string(cell) + " is not one");
            }
        }
    }

    SceneView make_scene_view(const DeviceContainer& c) {
        SceneView v{};
#define BCU_FILL(member, name, type) v.member = section_pointer<type>(c, name);
        BCU_WALK_SECTIONS(BCU_FILL)
        BCU_ROW_SECTIONS(BCU_FILL)
        BCU_DIRECT_SECTIONS(BCU_FILL)
        BCU_FLIGHT_SECTIONS(BCU_FILL)
#undef BCU_FILL
        v.field_fit = fit_table(c, "surf.field.");
        v.flight_fit = fit_table(c, "surf.");
        v.flight_no_turns = download_int(c, "reader.flags", 1);
        v.barriers = static_cast<int>(c.entries[static_cast<std::size_t>(c.by_name.at("barrier.i"))].rows);
        v.cells = download_int(c, "meta.counts", 0);
        v.empty_cell = download_int(c, "meta.counts", 1);
        const std::string numerics = section_text(c, "meta.numerics");
        v.camera_inside = numeric_value(numerics, "camera_inside");
        v.entry_settle = numeric_value(numerics, "entry_settle");
        v.gather_in_face = numeric_value(numerics, "gather_in_face");
        v.pencil_distance_round = numeric_value(numerics, "pencil_distance_round");
        v.edge_normal_usable = numeric_value(numerics, "edge_normal_usable");
        v.edge_depth_tolerance = numeric_value(numerics, "edge_depth_tolerance");
        v.edge_first_order = numeric_value(numerics, "edge_first_order");
        v.connector_count = static_cast<int>(c.entries[static_cast<std::size_t>(c.by_name.at("reader.connector_sources"))].rows);
        v.surface_count = static_cast<int>(c.entries[static_cast<std::size_t>(c.by_name.at("reader.surface_sources"))].rows);
        const auto optional_table = [&](const char* name) { return c.by_name.count(name) != 0 ? section_pointer<float>(c, name) : nullptr; };
        v.coat_m1 = optional_table("table.coat_m1");
        v.coat_m5 = optional_table("table.coat_m5");
        v.coat_scatter = optional_table("table.coat_scatter");
        v.coat_diffuse = optional_table("table.coat_diffuse");
        v.coat_lambert = optional_table("table.coat_lambert");
        v.ledge_fields = static_cast<int>(c.entries[static_cast<std::size_t>(c.by_name.at("ledge.key"))].rows);
        v.support_triangles = static_cast<int>(c.entries[static_cast<std::size_t>(c.by_name.at("light.opaque_support"))].rows);
        v.support_boxes = static_cast<int>(c.entries[static_cast<std::size_t>(c.by_name.at("light.support_boxes"))].rows);
        v.excluded_bounds = static_cast<int>(c.entries[static_cast<std::size_t>(c.by_name.at("light.excluded"))].rows);
        const std::string options = section_text(c, "meta.options");
        v.g_direct = option_value(options, "g_direct");
        v.g_surface = option_value(options, "g_direct_surface");
        v.direct_queries = option_value(options, "direct_queries");
        v.max_steps_option = static_cast<int>(key_value(section_text(c, "meta.keys"), "steps"));
        v.walk_cut_weight = numeric_value(numerics, "walk_cut_weight");
        v.glass_chain_budget = numeric_value(numerics, "glass_chain_budget");
        v.branch_target = option_float(options, "branch_target");
        v.max_events = option_value(options, "max_events");
        v.reader_g = option_value(options, "g");
        v.reader_push = option_value(options, "push");
        v.lobes = option_value(options, "lobes");
        v.shell = option_value(options, "shell");
        v.shell_data = 0;
        {
            const auto rows = [&](const char* name) { return c.entries[static_cast<std::size_t>(c.by_name.at(name))].rows; };
            v.shell_data = rows("sol.xu") > 0 && rows("sol.d_pos") > 0 && rows("sol.d_dir") > 0 ? 1 : 0;
        }
        v.lattice_u = static_cast<int>(key_value(section_text(c, "meta.keys"), "lu"));
        v.direction_squares = static_cast<int>(key_value(section_text(c, "meta.keys"), "K"));
        v.light_mapped_count = static_cast<int>(c.entries[static_cast<std::size_t>(c.by_name.at("light.mapped_cells"))].rows);
        v.light_pairs = 0;
        for (int m = 0; m < v.light_mapped_count; ++m) {
            const int cell = download_int(c, "light.mapped_cells", static_cast<std::size_t>(m));
            v.light_pairs += download_int(c, "pencil.i.first", static_cast<std::size_t>(cell) + 1) - download_int(c, "pencil.i.first", static_cast<std::size_t>(cell));
        }
        // A ramp needs the receiver's own shadows only in a cell that lends its triangles (LENDS_TRIANGLES and PASSES_UNCHANGED) and has no more of them than a
        // footprint has cells (ramp_tail_needed): the cells there are of that kind.
        v.ramp_tail_cells = 0;
        {
            const auto flags = download_ints(c, "cell.flags"), piece_first = download_ints(c, "piece.first"), view = download_ints(c, "lview.i");
            int largest = 0;
            for (std::size_t g = 0; g + 2 < view.size(); g += 5) {
                largest = std::max(largest, view[g + 1] * view[g + 2]);
            }
            v.largest_lattice = largest;
            // The most draws a side any cell's lobe lattice has (the directional read keeps the draws of an event in shared memory, a lobe's lattice * lattice of them).
            const auto counts = download_ints(c, "cell.counts");
            v.largest_draw_side = 1;
            for (std::size_t cell = 0; 6 * cell + 2 < counts.size(); ++cell) {
                v.largest_draw_side = std::max(v.largest_draw_side, counts[6 * cell + 2]);
            }
            for (std::size_t cell = 0; cell < flags.size() && cell + 1 < piece_first.size(); ++cell) {
                const bool lends = (flags[cell] & 1) != 0 && (flags[cell] & (1 << 7)) != 0;
                v.ramp_tail_cells += lends && piece_first[cell + 1] - piece_first[cell] <= largest ? 1 : 0;
            }
        }
        v.direct_form = option_value(options, "direct_form");
        // The direct term reads the defaults only: the ramp form, the extrapolated edge and the reconstructed bins.
        if (v.direct_form != 1) {
            throw std::runtime_error("refused: the direct form (direct_form) is read for the ramp only");
        }
        if (download_int(c, "light.i", 0) != 1) {
            throw std::runtime_error("refused: the light maps are read with the edge ramp only (light.i edge_ramp)");
        }
        if (option_value(options, "edge") != 1 || option_value(options, "reconstruct") != 1) {
            throw std::runtime_error("refused: the direct term is read with edge 1 and reconstruct 1 only");
        }
        v.spatial_min_cosine = numeric_value(numerics, "spatial_min_cosine");
        v.rough_alpha_min = numeric_value(numerics, "rough_alpha_min");
        v.shading_bend_cosine = numeric_value(numerics, "shading_bend_cosine");
        v.shading_raise_height = numeric_value(numerics, "shading_raise_height");
        v.shading_raise_fraction = numeric_value(numerics, "shading_raise_fraction");
        v.product_arrival = line_number(section_text(c, "product.names"), "arrival_field");
        v.product_slopes = line_number(section_text(c, "product.names"), "slopes");
        v.product_landed = line_number(section_text(c, "product.names"), "leaving_landed");
        v.empty_items = static_cast<int>(c.entries[static_cast<std::size_t>(c.by_name.at("empty.item.i"))].rows);
        v.slope_order = static_cast<int>(key_value(section_text(c, "meta.keys"), "order"));
        return v;
    }

    int line_number(const std::string& text, const std::string& name) {
        std::istringstream in(text);
        std::string line;
        for (int k = 0; std::getline(in, line); ++k) {
            if (line == name) {
                return k;
            }
        }
        throw std::runtime_error("the product names have no " + name);
    }

    std::string section_text(const DeviceContainer& c, const std::string& name) {
        const auto it = c.by_name.find(name);
        if (it == c.by_name.end()) {
            throw std::runtime_error("the container has no section " + name);
        }
        const std::vector<std::uint8_t> bytes = download_section(c, it->second);
        return std::string(bytes.begin(), bytes.end());
    }

    float numeric_value(const std::string& text, const std::string& name) {
        std::istringstream in(text);
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') {
                continue;
            }
            const std::size_t eq = line.find('=');
            if (eq == std::string::npos) {
                continue;
            }
            std::string key = line.substr(0, eq);
            while (!key.empty() && key.back() == ' ') {
                key.pop_back();
            }
            if (key == name) {
                return std::strtof(line.c_str() + eq + 1, nullptr);
            }
        }
        throw std::runtime_error("meta.numerics has no " + name);
    }

    float option_float(const std::string& text, const std::string& name) {
        std::istringstream in(text);
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream words(line);
            std::string first;
            float value = 0.0f;
            if (words >> first && first == name && words >> value) {
                return value;
            }
        }
        throw std::runtime_error("meta.options has no " + name);
    }

    int option_value(const std::string& text, const std::string& name) {
        std::istringstream in(text);
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream words(line);
            std::string first;
            if (words >> first && first == name) {
                int value = 0;
                if (words >> value) {
                    return value;
                }
            }
        }
        throw std::runtime_error("meta.options has no " + name);
    }

    long long key_value(const std::string& text, const std::string& name) {
        std::istringstream in(text);
        std::string word;
        const std::string head = name + "=";
        while (in >> word) {
            if (word.compare(0, head.size(), head) == 0) {
                return std::strtoll(word.c_str() + head.size(), nullptr, 10);
            }
        }
        throw std::runtime_error("meta.keys has no " + name);
    }

    int download_int(const DeviceContainer& c, const std::string& name, std::size_t index) {
        const auto it = c.by_name.find(name);
        if (it == c.by_name.end()) {
            throw std::runtime_error("the container has no section " + name);
        }
        int value = 0;
        if (cudaMemcpy(&value, c.section(it->second) + 4 * index, 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("cannot read " + name);
        }
        return value;
    }

}  // namespace bcu

namespace bcu {

    std::vector<int> download_ints(const DeviceContainer& c, const std::string& name) {
        const auto bytes = download_section(c, c.by_name.at(name));
        std::vector<int> v(bytes.size() / sizeof(int));
        std::memcpy(v.data(), bytes.data(), v.size() * sizeof(int));
        return v;
    }

    std::vector<int> download_ints_of_bytes(const DeviceContainer& c, const std::string& name) {
        const auto bytes = download_section(c, c.by_name.at(name));
        return std::vector<int>(bytes.begin(), bytes.end());
    }

    std::vector<float> download_floats(const DeviceContainer& c, const std::string& name) {
        const auto bytes = download_section(c, c.by_name.at(name));
        std::vector<float> v(bytes.size() / sizeof(float));
        std::memcpy(v.data(), bytes.data(), v.size() * sizeof(float));
        return v;
    }

}  // namespace bcu
