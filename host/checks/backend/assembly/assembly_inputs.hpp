#pragma once
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <type_traits>
#include "bolt/backend/assembly/assemble.hpp"

// Same-build stage fixtures. Only placement and geometry are consumed by
// assemble. No callbacks, source objects or operator implementations.
namespace assembly_inputs {
    template<bool read> struct File {
        std::conditional_t<read, std::ifstream, std::ofstream> stream;
        explicit File(const char* path) {
            stream.exceptions(std::ios::badbit | std::ios::failbit);
            stream.open(path, std::ios::binary);
        }
        template<class T> void scalar(T& v) {
            static_assert(std::is_trivially_copyable_v<T>);
            if constexpr (read)
                stream.read(reinterpret_cast<char*>(&v), sizeof v);
            else
                stream.write(reinterpret_cast<const char*>(&v), sizeof v);
        }
        template<class T> void length(std::vector<T>& v) {
            size_t n = v.size();
            scalar(n);
            if (n > 10000000)
                throw std::runtime_error("Invalid assembly fixture length");
            if constexpr (read) v.resize(n);
        }
        void polygon(bolt::Polygon& p) {
            length(p);
            for (auto& point : p) scalar(point);
        }
        void transfer(std::vector<bolt::UnifiedCell>& cells) {
            unsigned version = 0x42410010 + sizeof(bolt::Real);
            scalar(version);
            if (version != 0x42410010 + sizeof(bolt::Real))
                throw std::runtime_error("Incompatible assembly fixture");
            length(cells);
            for (auto& c : cells) {
                scalar(c.placement);
                scalar(c.geometry.K);
                length(c.geometry.faces);
                for (auto& f : c.geometry.faces) {
                    scalar(f.origin);
                    scalar(f.eu);
                    scalar(f.ev);
                    scalar(f.hand);
                    scalar(f.grid);
                    polygon(f.polygon);
                    for (auto set : {&f.blocked, &f.footprint}) {
                        length(*set);
                        for (auto& p : *set) polygon(p);
                    }
                }
            }
            stream.close();
        }
    };
    template<class Save> int replay(const char* path, bool cover, Save save) {
        std::vector<bolt::UnifiedCell> cells;
        File<true>(path).transfer(cells);
        auto value = std::getenv("BOLT_ASSEMBLY_REPEATS");
        int repeats = value ? std::stoi(value) : 1;
        if (repeats < 1) throw std::runtime_error("Invalid assembly repeat count");
        for (int i = 0; i < repeats; ++i) {
            auto start = std::chrono::steady_clock::now();
            auto s = bolt::assemble(cells, 8, 8, bolt::EMPTY_TABLE_C_DEFAULT, cover);
            auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (i + 1 == repeats && std::getenv("BOLT_ASSEMBLY_REPLAY_SNAPSHOT")) save(s);
            std::fprintf(stderr, "ASSEMBLY_REPLAY_TIMES run=%d ms=%.3f edges=%zu\n", i, ms, s.table.G.vals.size());
        }
        return 0;
    }
}
