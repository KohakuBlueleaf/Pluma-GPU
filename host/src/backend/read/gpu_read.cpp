#include "bolt/backend/read/gpu_read.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

#ifdef BOLT_CUDA_READ
#include "bolt/backend/read/cuda_row_sums.hpp"
#else
namespace bolt::read_cuda {
    // No device in this build: the type the Summer's pointer names, never made.
    class Device {
    public:
        virtual ~Device() = default;
        double seconds = 0.0;
        double bytes = 0.0;
    };
}  // namespace bolt::read_cuda
#endif

namespace bolt::gpu_read {

    namespace {
        bool env_on(const char* name) {
            const char* v = std::getenv(name);
            return v != nullptr && std::strcmp(v, "0") != 0 && v[0] != '\0';
        }
    }  // namespace

    bool enabled() {
        static const bool on = env_on("BOLT_GPU_READ");
        return on;
    }

    bool check_against_cpu() {
        return enabled() && env_on("BOLT_GPU_READ_CHECK");
    }

    std::size_t ledger_budget_bytes() {
        static const std::size_t bytes = [] {
            const char* v = std::getenv("BOLT_GPU_READ_LEDGER_MB");
            char* end = nullptr;
            const long long mb = v != nullptr && v[0] != '\0' ? std::strtoll(v, &end, 10) : 2048;
            if (v != nullptr && v[0] != '\0' && (end == v || *end != '\0' || mb < 1 || mb > (1ll << 20))) {
                throw std::invalid_argument("BOLT_GPU_READ_LEDGER_MB: a count of MiB from 1 to 1048576");
            }
            return static_cast<std::size_t>(mb) << 20;
        }();
        return bytes;
    }

    Summer::Summer(const RowValues& values) : values_(values) {
#ifdef BOLT_CUDA_READ
        if constexpr (std::is_same_v<Real, float>) {
            device_ = read_cuda::make_device(values.values.data(), static_cast<std::int64_t>(values.values.size() / 3));
        }
#endif
        std::printf("gpu read: the rows are summed on the %s\n",
                    device_ ? "GPU" : "host (no CUDA device or no CUDA in this build: the same function)");
    }

    Summer::~Summer() {
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    double Summer::device_seconds() const {
        return device_ ? device_->seconds : 0.0;
    }
    double Summer::device_bytes() const {
        return device_ ? device_->bytes : 0.0;
    }

    void Summer::start(const std::vector<RowLedger>& ledgers, const std::vector<PixelRows>& table) {
        if (worker_.joinable()) {
            worker_.join();
        }
        for (const RowLedger& l : ledgers) {
            events += l.events();
            items += l.items();
            overflow += l.overflow;
        }
        worker_ = std::thread([this, &ledgers, &table] { run(ledgers, table); });
    }

    bool Summer::finish(std::vector<double>& field, std::vector<double>& magnitude, std::vector<Real>& span) {
        if (!worker_.joinable()) {
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        worker_.join();
        waited += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        field.swap(field_);
        magnitude.swap(magnitude_);
        span.swap(span_);
        return true;
    }

    void Summer::run(const std::vector<RowLedger>& ledgers, const std::vector<PixelRows>& table) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::size_t pixels = table.size();
        field_.assign(3 * pixels, 0.0);
        magnitude_.assign(3 * pixels, 0.0);
        span_.assign(3 * pixels, Real(0));
        static_assert(sizeof(Colour) == 3 * sizeof(Real), "a colour is three reals");
        bool done = false;
#ifdef BOLT_CUDA_READ
        if (device_) {
            std::vector<read_cuda::ThreadRows> rows(ledgers.size());
            for (std::size_t t = 0; t < ledgers.size(); ++t) {
                const RowLedger& l = ledgers[t];
                rows[t] = {l.event_first.data(),
                           l.event_scale.data(),
                           l.events(),
                           l.item_index.data(),
                           reinterpret_cast<const Real*>(l.item_weight.data()),
                           l.items()};
            }
            done = device_->sum(static_cast<int>(pixels), table.data(), static_cast<int>(rows.size()), rows.data(),
                                field_.data(), magnitude_.data(), span_.data());
            if (!done) {
                std::printf("gpu read: the device failed; the host sums the rest\n");
                device_.reset();
            }
        }
#endif
        if (!done) {
            // The host fallback: the same function, on this one thread (the caller's threads read the next block).
            for (std::size_t p = 0; p < pixels; ++p) {
                const PixelRows& r = table[p];
                const RowLedger& l = ledgers[static_cast<std::size_t>(r.thread)];
                row_sum_pixel(r.e0, r.e1, l.event_first.data(), l.event_scale.data(), l.item_index.data(),
                              reinterpret_cast<const Real*>(l.item_weight.data()), values_.values.data(),
                              &field_[3 * p], &magnitude_[3 * p], &span_[3 * p]);
            }
        }
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    void report_picture(std::FILE* out, const char* what, const std::vector<Real>& a, const std::vector<Real>& ref) {
        if (a.empty() || a.size() != ref.size() || a.size() % 3 != 0) {
            throw std::runtime_error(std::string("GPU_READ_CHECK invalid RGB sizes for ") + what);
        }
        const std::size_t n = a.size();
        double sum_abs = 0, sum_rel = 0, max_abs = 0, max_rel = 0, sum_ref = 0;
        std::size_t at = 0, differ = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(ref[i])) {
                throw std::runtime_error(std::string("GPU_READ_CHECK nonfinite ") + what + " at value " +
                                         std::to_string(i));
            }
            const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(ref[i]));
            const double r = std::fabs(static_cast<double>(ref[i]));
            const double rel = r > 0 ? d / r : (d > 0 ? 1.0 : 0.0);
            differ += d > 0 ? 1 : 0;
            sum_abs += d;
            sum_rel += rel;
            sum_ref += r;
            if (d > max_abs) {
                max_abs = d;
                at = i;
            }
            max_rel = std::max(max_rel, rel);
        }
        const double m = n > 0 ? static_cast<double>(n) : 1.0;
        std::fprintf(out,
                     "GPU_READ_CHECK %s: values %zu differ %zu mean_abs %.17e max_abs %.17e (pixel %zu channel %zu) "
                     "mean_rel %.17e max_rel %.17e rel_l1 %.17e\n",
                     what, n, differ, sum_abs / m, max_abs, at / 3, at % 3, sum_rel / m, max_rel,
                     sum_ref > 0 ? sum_abs / sum_ref : sum_abs);
    }

}  // namespace bolt::gpu_read
