// Surface data for the answer batch. A clipped piece and its parent triangle have different barycentrics.
// The parent's corners stay in world coordinates, as read by the triangle and formula callbacks.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "bolt/core/colour.hpp"
#include "bolt/core/frame.hpp"
#include "bolt/scene/texture.hpp"

namespace bolt {

    struct AnswerSurfaceTables {
        struct Texture {
            std::size_t first;
            int width, height, channels;
            Wrap wrap_u, wrap_v;
            bool nearest;
        };
        struct Triangle {
            Vec3 p[3], normal[3], tangent[3];
            Vec2 uv[3];
            Real tangent_w[3];
            bool smooth;
        };
        struct Piece {
            int triangle = -1;  // no parent data needed for a flat, constant material
            int base_texture = -1, normal_texture = -1, factor_texture = -1, roughness_texture = -1;
            Real normal_scale = 1.0, coat_factor = 0.0, coat_roughness = 0.0;
            Colour rho{};  // material of the piece (the formula's rho is the parent's)
            Real metallic = 0.0, roughness = 1.0, ior = 1.5;
            bool textured = false, two_sided = false, gltf = false, mirror = false, coated = false;
        };
        struct Parameters {
            Vec3 origin{};
            Real bend = 0.0, raise_fraction = 0.0, raise_height = 0.0;
        };
        Parameters params;
        std::vector<Piece> pieces;
        std::vector<Triangle> triangles;
        std::vector<Texture> textures;
        std::vector<std::uint8_t> bytes;
        std::vector<Real> srgb;  // the scene decoder's 256 values (no device pow)

        struct View {
            Parameters params;
            const Piece* pieces = nullptr;
            const Triangle* triangles = nullptr;
            const Texture* textures = nullptr;
            const std::uint8_t* bytes = nullptr;
            const Real* srgb = nullptr;
        };
        View view() const {
            return {params, pieces.data(), triangles.data(), textures.data(), bytes.data(), srgb.data()};
        }
    };

    // What varies per event of the opaque surface law. Geometric side and material constants are indexed
    // by the answer's key (piece) and side. point and along are decoded from the packed handle.
    struct AnswerSurfaceInputs {
        Vec3 point, along;
        Frame law;
        Colour rho;
        Real cover = 1.0, coat_factor = 0.0, coat_roughness = 0.0;
        bool shaded = false;
    };

    // One contiguous column per component, with a single allocation for all the Real columns.
    // patch[i] >= 0 identifies a populated row. No allocation for cells with only uniform surfaces.
    struct AnswerSurfaceBatch {
        enum Column {
            POINT,
            ALONG = POINT + 3,
            T1 = ALONG + 3,
            T2 = T1 + 3,
            NORMAL = T2 + 3,
            RHO = NORMAL + 3,
            COVER = RHO + 3,
            COAT_FACTOR,
            COAT_ROUGHNESS,
            COLUMNS
        };
        struct View {
            std::size_t stride = 0;
            int* patch = nullptr;
            std::uint8_t* shaded = nullptr;
            Real* values = nullptr;
        };
        std::vector<int> patch;
        std::vector<std::uint8_t> shaded;
        std::vector<Real> values;
        void resize(std::size_t n) {
            patch.assign(n, -1);
            shaded.assign(n, 0);
            values.assign(n * COLUMNS, 0.0);
        }
        View view() { return {patch.size(), patch.data(), shaded.data(), values.data()}; }
    };
}  // namespace bolt
