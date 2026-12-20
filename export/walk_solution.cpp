// The solved field: the unknowns' values, the flight's exit offsets, the named products by cell.
#include "walk.hpp"

#include <map>

namespace exporter {

    void walk_solution(Sink& s, const Ctx& c) {
        const bolt::FieldSolution& sol = *c.solution;
        const std::string src = "backend/solve/solution.hpp FieldSolution";
        const auto colours = [&](const char* name, const char* meaning, const char* field, const std::vector<bolt::Colour>& v) {
            Buf& b = s.sec(name, Type::F32, 3, D("[global unknowns] (entries first, then the private sets', num.private_first)", meaning, "radiance W/(sr m^2) unless said", "per cell face / patch", src + "::" + field));
            b.append_v3(v.data(), v.size());
        };
        colours("sol.u", "the solved value of each unknown (private sets: leaving radiance of the state; entries: the entry's value)", "u", sol.u);
        colours("sol.xu", "the entries' flux X u (read by the in-entry items)", "xu", sol.xu);
        colours("sol.d_pos", "flight: where the light of the unknown left its first meeting, offset along the face (shell stop)", "d_pos", sol.d_pos);
        colours("sol.d_dir", "flight: the direction offset of the same (shell stop)", "d_dir", sol.d_dir);
        Buf& dk = s.sec("sol.dark", Type::U8, 1, D("[global unknowns]", "1: the unknown is dark (no light reaches it): the reconstruction joins around it", "", "", src + "::dark"));
        for (const char x : sol.dark) {
            dk.i(x ? 1 : 0);
        }
        Buf& fl = s.sec("sol.flight_local", Type::U8, 1, D("[cells]", "1: the cell's light is local to the flight partition", "", "", src + "::flight_local"));
        for (const char x : sol.flight_local) {
            fl.i(x ? 1 : 0);
        }
        // The product names in the order of the first cell that has them.
        std::vector<std::string> names;
        std::map<std::string, int> id;
        for (const auto& per_cell : c.product_names) {
            for (const std::string& n : per_cell) {
                if (id.emplace(n, static_cast<int>(names.size())).second) {
                    names.push_back(n);
                }
            }
        }
        std::string text;
        for (const std::string& n : names) {
            text += n + "\n";
        }
        s.text("product.names", text, D("text", "the product names, one per line; a product's number is its line", "", "", "backend/read/reader.hpp product_names_"));
        Flat set(s, "product.set", Type::I32, 1, "[product sets of all cells]", "name number (line of product.names) of the set, in the cell's own order (Unknown::set.index)", "", "", "backend/read/reader.hpp product_names_, solution.hpp products");
        Nested val(s, "product.value", Type::F32, 3, "product.set", "[items]", "the set's values, one colour per index", "radiance", "per cell", src + "::products");
        for (int k = 0; k < c.cells(); ++k) {
            const auto& list = c.product_names[static_cast<std::size_t>(k)];
            const auto* table = static_cast<std::size_t>(k) < sol.products.size() ? &sol.products[static_cast<std::size_t>(k)] : nullptr;
            for (const std::string& n : list) {
                set.items().i(id.at(n));
                if (table != nullptr) {
                    const auto it = table->find(n);
                    if (it != table->end()) {
                        val.items().append_v3(it->second.data(), it->second.size());
                    }
                }
                val.end_list();
            }
            set.end_cell();
            val.end_cell();
        }
    }

}  // namespace exporter
