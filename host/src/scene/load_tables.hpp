#pragma once
#include "../geometry/load_options.hpp"
#include <algorithm>
#include <iterator>
#include <stdexcept>
#include "bolt/core/numerics.hpp"

namespace bolt::load {
#ifdef BOLT_LOAD_TABLES
    namespace baked {
#include "load_tables.inc"
    }
#endif
    template <class T> T material_table(T (*build)()) {
#ifdef BOLT_LOAD_TABLES
        if (enabled() && numerics().rough_alpha_min == baked::alpha_min) {
            T t;
            T reference;
            if (checking())
                reference = build();
            auto fill = [&](auto& out, const auto& data, const auto& expected) {
                if constexpr (requires { out.resize(std::size(data)); })
                    out.resize(std::size(data));
                if (out.size() != std::size(data))
                    throw std::logic_error("load table size");
                std::copy_n(data, out.size(), out.begin());
                if (checking() &&
                    (expected.size() != out.size() || std::memcmp(out.data(), expected.data(), sizeof(data)))) {
                    throw std::runtime_error("precomputed material table differs from runtime quadrature");
                }
            };
            if constexpr (requires { t.a1; }) {
                fill(t.a1, baked::a1, reference.a1);
                fill(t.a5, baked::a5, reference.a5);
                fill(t.mean1, baked::mean1, reference.mean1);
                fill(t.mean5, baked::mean5, reference.mean5);
                fill(t.cumulative, baked::cumulative, reference.cumulative);
                fill(t.total, baked::total, reference.total);
            } else {
                fill(t.m1, baked::m1, reference.m1);
                fill(t.m5, baked::m5, reference.m5);
                fill(t.scatter, baked::scatter, reference.scatter);
                fill(t.diffuse, baked::diffuse, reference.diffuse);
                fill(t.lambert, baked::lambert, reference.lambert);
            }
            return t;
        }
#endif
        return build();
    }
}  // namespace bolt::load
