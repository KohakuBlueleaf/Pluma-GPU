// Immutable inputs to the shared surface law. All pointers in a View address the same memory space.
#pragma once

#include "bolt/material/gltf.hpp"

namespace bolt {
    namespace law {
        constexpr int lattice = 4;
        constexpr int draws = lattice * lattice;
        constexpr int nodes = 48;
        // A coat over rough has three density lobes. Each draw writes up to four
        // tent states and the read can add one landed state before them.
        constexpr int max_lobes = 3;
        static_assert(1 + max_lobes * draws * 4 <= 255);
        inline constexpr int uniform_slots = 4;
        constexpr int split_a = 2 * draws, split_b = split_a + 1, middle = split_b + 1;

        // Every event uses the same numbers for the split and the two quadratures.
        // Tabulating their trigonometry once also pins the host libm's rounding.
        struct Number {
            Vec2 u;
            Real cosine, sine;
            Vec3 lambert;
        };

        struct Smooth {
            Vec3 p[3], normal[3];
        };
        struct MaterialData {
            enum Kind { NONE, LAMBERT, MIRROR, ROUGH } kind = NONE;
            Real metallic = 0, roughness = 1;
            bool coated = false;
            int smooth = -1;
            Colour rho{};
            Real factor = 0, coat_roughness = 0;
            bool two_sided = false;
        };
        struct View {
            const Number* numbers = nullptr;
            const MaterialData* materials = nullptr;
            const Smooth* smooth = nullptr;
            RoughTableData rough{};
            CoatTableData coat{};
            Vec3 origin{};
            Real alpha_min = 0, bend = 0, raise_fraction = 0, raise_height = 0;
            bool float_atan = false;
            int product_landed = -1;
            bool tent = true;
        };

        struct Tables {
            std::vector<Number> numbers;
            std::vector<MaterialData> materials;
            std::vector<Smooth> smooth;
            View config;
            int row_items = uniform_slots;
            View view() const {
                View v = config;
                v.numbers = numbers.empty() ? nullptr : numbers.data();
                v.materials = materials.data();
                v.smooth = smooth.data();
                return v;
            }
        };
    }  // namespace law
}  // namespace bolt
