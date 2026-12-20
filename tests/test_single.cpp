// Checks of the single-precision rules of the pinned program, built with the flags of its libraries:
//  1. the compensated sum keeps its error term (the compiler does not reassociate it away, no product is fused);
//  2. one sample alone gives the broad correction no response, and two samples that agree on a bias do.
// The program prints one line a check and returns non-zero when one fails.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "backend/read/spatial/transport.hpp"
#include "bolt/core/sum.hpp"

namespace {

    int failures = 0;

    void report(const char* name, bool ok, const char* detail) {
        std::printf("%-58s %s  %s\n", name, ok ? "ok  " : "FAIL", detail);
        failures += ok ? 0 : 1;
    }

    // Kept out of line so that the sums below are formed by the code of this file as the libraries have it.
    [[gnu::noinline]] float plain_sum(const std::vector<float>& terms) {
        float s = 0;
        for (const float t : terms) {
            s += t;
        }
        return s;
    }

    [[gnu::noinline]] float compensated_sum(const std::vector<float>& terms) {
        bolt::CompensatedSum s;
        for (const float t : terms) {
            s += t;
        }
        return s.value();
    }

    [[gnu::noinline]] float product_minus_rounded(float x) {
        const float rounded = x * x;
        return x * x - rounded;
    }

    void check_sums() {
        char text[160];
        // 1e8, a million ones, -1e8: every one is lost by a plain sum (1e8 + 1 = 1e8) and kept by the error term.
        std::vector<float> cancel{1e8f};
        cancel.insert(cancel.end(), 1000000, 1.0f);
        cancel.push_back(-1e8f);
        const float c = compensated_sum(cancel), p = plain_sum(cancel);
        std::snprintf(text, sizeof text, "compensated %.9g, plain %.9g, exact 1e6", static_cast<double>(c), static_cast<double>(p));
        report("sum: ones between 1e8 and -1e8, error kept", c == 1000000.0f, text);
        report("sum: the plain form loses them (the test can fail)", p != 1000000.0f, text);

        // A hundred thousand of float(0.1), whose rounding is the same at every step (the worst case for the error term):
        // the exact sum of the stored terms against the two forms.
        std::vector<float> tenth(100000, 0.1f);
        const long double exact = 100000.0L * static_cast<long double>(0.1f);
        const float ct = compensated_sum(tenth), pt = plain_sum(tenth);
        const long double ec = std::abs(static_cast<long double>(ct) - exact) / exact;
        const long double ep = std::abs(static_cast<long double>(pt) - exact) / exact;
        std::snprintf(text, sizeof text, "relative error: compensated %.2Le, plain %.2Le", ec, ep);
        report("sum: 1e5 terms of 0.1f, within ten roundings", ec <= 6.0e-7L, text);
        report("sum: the plain form is far off (the test can fail)", ep > 1.0e-4L, text);

        // A mixed sequence in random order, the error term against long double.
        std::mt19937 gen(7);
        std::vector<float> mixed(200000);
        std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
        long double reference = 0, size = 0;
        for (auto& t : mixed) {
            t = std::exp(8.0f * uniform(gen)) * (uniform(gen) < 0 ? -1.0f : 1.0f);
            reference += static_cast<long double>(t);
            size += std::abs(static_cast<long double>(t));
        }
        const long double em = std::abs(static_cast<long double>(compensated_sum(mixed)) - reference) / size;
        const long double pm = std::abs(static_cast<long double>(plain_sum(mixed)) - reference) / size;
        std::snprintf(text, sizeof text, "error over sum of |terms|: compensated %.2Le, plain %.2Le", em, pm);
        report("sum: random terms of wide range, error 1e-7 of the size", em <= 6.0e-8L && pm > em, text);

        // x * x - round(x * x) is exactly 0 when the product is not fused with the subtraction.
        const float x = 1.0000001f;
        const float r = product_minus_rounded(x);
        std::snprintf(text, sizeof text, "x*x - round(x*x) = %.3g", static_cast<double>(r));
        report("no product fused into a sum", r == 0.0f, text);
    }

    void check_broad_node() {
        char text[160];
        std::mt19937 gen(11);
        std::uniform_real_distribution<float> uniform(0.0f, 3.0f);
        int nonzero = 0;
        for (int trial = 0; trial < 100000; ++trial) {
            bolt::BroadNode node;
            const float a = uniform(gen) * uniform(gen) + 1e-3f;
            const bolt::Colour v{uniform(gen), uniform(gen), uniform(gen)};
            const bolt::Colour f{uniform(gen) + 0.01f, uniform(gen) + 0.01f, uniform(gen) + 0.01f};
            node.add(a, v, f);
            for (int i = 0; i < 3; ++i) {
                nonzero += node.response(i) != 0.0f ? 1 : 0;
            }
        }
        std::snprintf(text, sizeof text, "%d responses of 300000 are not exactly 0", nonzero);
        report("broad node: one sample alone gives no correction", nonzero == 0, text);

        // Two samples in the same direction of bias: trust (power - noise) / power with the sums in long double.
        bolt::BroadNode two;
        const float a[2] = {1.0f, 2.0f};
        const bolt::Colour f[2] = {{1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}}, v[2] = {{2.0f, 2.5f, 3.0f}, {2.0f, 2.5f, 3.0f}};
        long double diff[3]{}, square[3]{}, field[3]{}, mass = 0, mass2 = 0;
        for (int s = 0; s < 2; ++s) {
            two.add(a[s], v[s], f[s]);
            mass += a[s];
            mass2 += a[s] * a[s];
            for (int i = 0; i < 3; ++i) {
                const long double d = static_cast<long double>(a[s]) * (v[s][i] - f[s][i]);
                diff[i] += d;
                square[i] += d * d;
                field[i] += static_cast<long double>(a[s]) * f[s][i];
            }
        }
        long double power = 0, noise = 0;
        for (int i = 0; i < 3; ++i) {
            power += diff[i] * diff[i];
            noise += square[i];
        }
        const long double trust = power > noise && mass * mass > mass2 ? (power - noise) / power : 0;
        float worst = 0;
        for (int i = 0; i < 3; ++i) {
            const long double expected = trust * diff[i] / field[i];
            worst = std::max(worst, static_cast<float>(std::abs(static_cast<long double>(two.response(i)) - expected) / expected));
        }
        std::snprintf(text, sizeof text, "trust %.4Lf, largest relative difference to long double %.2g", trust, static_cast<double>(worst));
        report("broad node: two agreeing samples give the response", trust > 0 && worst < 1.0e-6f, text);
    }

}  // namespace

int main() {
    check_sums();
    check_broad_node();
    std::printf("%d failed\n", failures);
    return failures == 0 ? 0 : 1;
}
