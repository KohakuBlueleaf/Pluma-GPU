#pragma once
#include <vector>

namespace bolt::cuda {
    // Immutable first-moment tables for one bound scene. Slope neighbours
    // index elements, while field indices refer to the original solve vector.
    struct MomentPlan {
        struct Axis {
            int lo, hi;
            float inverse, reach;
        };
        struct Element {
            int field, begin, end;
            float measure, factor;
            Axis axis[5];
        };
        struct Fit {
            int neighbour;
            float x, y;
            int mirror;
        };
        struct Term {
            int col;
            float m[5];
        };
        struct Response {
            int col;
            float r, g, b;
        };
        std::vector<Element> elements;
        std::vector<Fit> fit;
        // First n rows are exits, the remaining rows are S_x and S_z.
        int rows = 0, unknowns = 0;
        std::vector<int> start, response_start, destinations, response_destinations;
        std::vector<Term> terms;
        std::vector<Response> responses;
        std::vector<float> scale;
    };
}  // namespace bolt::cuda
