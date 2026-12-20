// Replays the GPU solve (solve_dump.hpp) without the frame. Prints the median time and
// compares each result to the recorded GPU field and round count. Usage: solve_replay DIR [REPS] [CALL]
// REPS must be positive. CALL selects one zero-based call, otherwise calls must be contiguous
// from zero. Exit 2 for bad arguments, missing or malformed data or an exception. Exit 1 for
// MISMATCH on any repetition (status, rounds or field). Stop that call at the first mismatch
// so the round count and field error identify it. Timings cover the repetitions run.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "bolt/backend/solve/cuda_solver.hpp"

using namespace bolt;

namespace {
    int nonnegative_integer(std::string_view arg) {
        int value = 0;
        const auto end = arg.data() + arg.size();
        const auto result = std::from_chars(arg.data(), end, value);
        if (result.ec != std::errc{} || result.ptr != end || arg.starts_with('-')) {
            throw std::invalid_argument("expected a nonnegative integer, got '" + std::string(arg) + "'");
        }
        return value;
    }

    std::string call_path(const std::string& dir, int k) {
        return dir + "/call_" + std::to_string(k) + ".bin";
    }

    std::vector<int> calls(const std::string& dir, int only) {
        if (only >= 0) {
            const auto path = call_path(dir, only);
            if (!std::filesystem::is_regular_file(path)) {
                throw std::runtime_error("missing " + path);
            }
            return {only};
        }
        std::vector<int> ids;
        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            const std::string name = entry.path().filename().string();
            if (name.starts_with("call_") && name.ends_with(".bin")) {
                ids.push_back(nonnegative_integer(std::string_view(name).substr(5, name.size() - 9)));
            }
        }
        if (ids.empty()) {
            throw std::runtime_error("no calls in " + dir);
        }
        std::sort(ids.begin(), ids.end());
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (static_cast<std::size_t>(ids[i]) != i) {
                throw std::runtime_error("missing or duplicate call at index " + std::to_string(i));
            }
        }
        return ids;
    }

    // Index solve_dump.hpp's named records before allocating their payloads. dump::Reader
    // discards element widths and copies even a partial final element into a typed vector.
    class Snapshot {
        struct Record {
            std::streamoff offset;
            std::uint32_t width;
            std::uint64_t bytes;
        };
        std::string path_;
        std::ifstream file_;
        std::map<std::string, Record> records_;

        template <class T> T read() {
            T value;
            file_.read(reinterpret_cast<char*>(&value), sizeof(value));
            return value;
        }

    public:
        explicit Snapshot(const std::string& path) : path_(path), file_(path, std::ios::binary | std::ios::ate) {
            require(file_.is_open(), "cannot read file");
            file_.exceptions(std::ios::badbit | std::ios::failbit);
            const std::streamoff end = file_.tellg();
            std::streamoff pos = 0;
            while (pos < end) {
                file_.seekg(pos);
                // A record has a 4-byte length, a name, a 4-byte width and an 8-byte count.
                require(end - pos >= 16, "truncated record header");
                const auto length = read<std::uint32_t>();
                require(length > 0 && length <= 64 && length <= end - pos - 16, "invalid record name length");
                std::string name(length, '\0');
                file_.read(name.data(), length);
                const auto width = read<std::uint32_t>();
                const auto count = read<std::uint64_t>();
                pos = file_.tellg();
                require(width && count <= static_cast<std::uint64_t>(end - pos) / width, "invalid length of " + name);
                const Record record{pos, width, count * width};
                require(records_.emplace(name, record).second, "duplicate " + name);
                pos += static_cast<std::streamoff>(record.bytes);
            }
        }

        void require(bool valid, const std::string& what) const {
            if (!valid) {
                throw std::runtime_error(path_ + ": " + what);
            }
        }
        bool has(const std::string& name) const { return records_.contains(name); }

        template <class T> std::vector<T> get(const std::string& name, std::size_t channels = 1) {
            require(has(name), "missing " + name);
            const auto& r = records_.at(name);
            // gpu_bridge writes b, initial and u as Colour (three packed floats).
            require(r.width == sizeof(T) || r.width == channels * sizeof(T), "element width of " + name);
            require(r.bytes / sizeof(T) <= std::vector<T>().max_size(), "oversized " + name);
            std::vector<T> values(r.bytes / sizeof(T));
            file_.seekg(r.offset);
            if (r.bytes) {
                file_.read(reinterpret_cast<char*>(values.data()), r.bytes);
            }
            return values;
        }

        double scalar(const std::string& name) {
            const auto v = get<double>(name);
            require(v.size() == 1 && std::isfinite(v.front()), "invalid " + name);
            return v.front();
        }

        int integer(const std::string& name, int min, int max) {
            const double value = scalar(name);
            require(value >= min && value <= max && std::trunc(value) == value, "invalid " + name);
            return static_cast<int>(value);
        }
    };

    template <class T> bool valid_starts(const std::vector<T>& start, int rows, std::size_t count) {
        return start.size() == static_cast<std::size_t>(rows) + 1 && start.front() == 0 && count <= INT32_MAX &&
               start.back() == static_cast<std::int64_t>(count) && std::is_sorted(start.begin(), start.end());
    }

    // The lift and prolongation kernels scatter to these destinations without atomics.
    bool distinct_indices(const std::vector<int>& indices, int n) {
        std::vector<bool> seen(n);
        for (int i : indices) {
            if (i < 0 || i >= n || seen[i]) {
                return false;
            }
            seen[i] = true;
        }
        return true;
    }

    bool finite_values(const std::vector<float>& values) {
        return std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); });
    }

    cuda::HostCsr csr(Snapshot& r, const std::string& name, int n, int width) {
        cuda::HostCsr m;
        m.rows = r.integer(name + ".rows", 0, n);
        m.start = r.get<std::int64_t>(name + ".start");
        m.cols = r.get<int>(name + ".cols");
        m.vals = r.get<float>(name + ".vals");
        // With no relation, gpu_bridge writes G as a default-constructed HostCsr.
        if (m.rows == 0 && m.start.empty()) {
            m.start.push_back(0);
        }
        r.require(valid_starts(m.start, m.rows, m.cols.size()) && m.vals.size() == width * m.cols.size() &&
                      std::all_of(m.cols.begin(), m.cols.end(), [n](int i) { return i >= 0 && i < n; }) &&
                      finite_values(m.vals),
                  "invalid " + name + " CSR");
        return m;
    }

    void upload_operators(cuda::Solver& solver, const std::string& dir) {
        Snapshot r(dir + "/operators.bin");
        // The vector conversion kernels index RGB as 3 * i + channel in int.
        const int n = r.integer("n", 1, INT32_MAX / 3);
        const cuda::HostCsr B = csr(r, "B", n, 3), G = csr(r, "G", n, 3), H = csr(r, "H", n, 1);
        r.require(B.rows == n && B.cols.size() + G.cols.size() <= INT32_MAX, "invalid operator dimensions");
        double ms = 0;
        solver.upload(n, B, G, H, &ms);
        if (r.has("exit.start") || r.has("exit.terms")) {
            const auto offsets = r.get<int>("exit.start");
            const auto terms = r.get<cuda::ExitTerm>("exit.terms");
            r.require(valid_starts(offsets, n, terms.size()), "invalid exit boundaries");
            for (int i = 0; i < n; ++i) {
                int prev = -1;
                bool last = true;
                for (int j = offsets[i]; j < offsets[i + 1]; ++j) {
                    const auto& e = terms[j];
                    r.require(e.ordinal > prev && e.ordinal < B.start[i + 1] - B.start[i] &&
                                  (last || e.ordinal == prev + 1) && (e.last == 0 || e.last == 1) &&
                                  std::isfinite(e.r) && std::isfinite(e.g) && std::isfinite(e.b) &&
                                  std::isfinite(e.scale),
                              "invalid exit term");
                    prev = e.ordinal;
                    last = e.last;
                }
                r.require(last, "incomplete private exit");
            }
            solver.set_exits(offsets, terms);
        }
        std::printf("operators n=%d B_nnz=%zu G_nnz=%zu H_nnz=%zu upload_ms=%.1f\n", n, B.cols.size(), G.cols.size(),
                    H.cols.size(), ms);
    }

    void upload_basis(cuda::Solver& solver, const std::string& dir) {
        const int n = solver.unknowns();
        Snapshot r(dir + "/basis.bin");
        cuda::HostBasis p;
        p.representative = r.get<int>("representative");
        p.member_start = r.get<int>("member_start");
        p.members = r.get<int>("members");
        p.ph = csr(r, "PH", n, 1);
        r.require(p.representative.size() == static_cast<std::size_t>(p.ph.rows) &&
                      distinct_indices(p.representative, n) &&
                      valid_starts(p.member_start, p.ph.rows, p.members.size()) && distinct_indices(p.members, n),
                  "invalid basis");
        double ms = 0;
        solver.upload_basis(p, &ms);
        std::printf("basis reduced=%zu PH_nnz=%zu upload_ms=%.1f\n", p.representative.size(), p.ph.cols.size(), ms);
    }

    void upload_coarse(cuda::Solver& solver, const std::string& dir, int k) {
        const int n = solver.unknowns();
        Snapshot level(dir + "/coarse_" + std::to_string(k) + ".bin");
        cuda::HostCoarse c;
        c.rt = csr(level, "RT", n, 3);
        c.group_start = level.get<int>("group_start");
        c.group_members = level.get<int>("group_members");
        c.share = level.get<float>("share");
        const std::size_t nc = c.rt.rows;
        level.require(valid_starts(c.group_start, c.rt.rows, c.group_members.size()) &&
                          distinct_indices(c.group_members, n) && c.share.size() == static_cast<std::size_t>(n) &&
                          finite_values(c.share),
                      "invalid coarse groups or shares");
        // Replay has no host CoarseSolve callback. Empty factors would silently disable correction.
        for (int ch = 0; ch < 3; ++ch) {
            c.lu[ch] = level.get<float>("lu" + std::to_string(ch));
            c.perm[ch] = level.get<int>("perm" + std::to_string(ch));
            level.require(c.lu[ch].size() == nc * nc && finite_values(c.lu[ch]) && c.perm[ch].size() == nc &&
                              distinct_indices(c.perm[ch], c.rt.rows),
                          "invalid or missing device factors for channel " + std::to_string(ch));
        }
        double ms = 0;
        solver.upload_coarse(c, &ms);
        std::printf("coarse nc=%d RT_nnz=%zu upload_ms=%.1f\n", c.rt.rows, c.rt.cols.size(), ms);
    }

    double relative_error(const std::vector<float>& u, const std::vector<float>& ref) {
        double diff[3] = {}, total[3] = {};
        for (std::size_t i = 0; i < u.size(); ++i) {
            if (!std::isfinite(u[i]) || !std::isfinite(ref[i])) {
                return std::numeric_limits<double>::infinity();
            }
            diff[i % 3] += std::fabs(double(u[i]) - double(ref[i]));
            total[i % 3] += std::fabs(double(ref[i]));
        }
        double worst = 0;
        for (int ch = 0; ch < 3; ++ch) {
            worst = std::max(worst, total[ch] > 0 ? diff[ch] / total[ch] : diff[ch]);
        }
        return worst;
    }

    bool replay(cuda::Solver& solver, const std::string& dir, int k, int reps, bool basis) {
        const int n = solver.unknowns();
        Snapshot r(call_path(dir, k));
        const int mode = r.integer("mode", 0, 1);
        const bool coarse = r.integer("coarse", 0, 1) != 0;
        r.require(mode == 0 || (basis && !coarse), "compressed call requires a basis and no coarse level");
        const double threshold = r.scalar("stop");
        r.require(threshold >= 0 && threshold <= std::numeric_limits<float>::max(), "invalid stop");
        const float stop = static_cast<float>(threshold);
        const int max_rounds = r.integer("max_rounds", 1, INT32_MAX);
        const int rounds_ref = r.integer("rounds", 1, INT32_MAX);
        const std::size_t size = 3 * static_cast<std::size_t>(n);
        const auto b = r.get<float>("b", 3), uref = r.get<float>("u", 3);
        const bool has_init = r.has("initial");
        const auto init = has_init ? r.get<float>("initial", 3) : std::vector<float>{};
        r.require(b.size() == size && uref.size() == size && (!has_init || init.size() == size),
                  "expected 3*n floats in b, u and any initial field");
        r.require(finite_values(b) && finite_values(init), "nonfinite input field");
        if (coarse) {
            upload_coarse(solver, dir, k);
        }
        std::vector<float> u(size);
        std::vector<double> times;
        cuda::LoopStats st;
        bool ok = false;
        double worst = 0;
        for (int rep = 0; rep < reps; ++rep) {
            if (mode == 0) {
                solver.standard(b.data(), has_init ? init.data() : nullptr, stop, max_rounds, coarse, nullptr, nullptr,
                                u.data(), &st);
            } else {
                solver.compressed(b.data(), has_init ? init.data() : nullptr, stop, max_rounds, u.data(), &st);
            }
            const double elapsed = st.ms_loop + st.ms_upload;
            r.require(std::isfinite(elapsed), "nonfinite replay timing");
            times.push_back(elapsed);
            worst = relative_error(u, uref);
            ok = st.status == 0 && st.rounds == rounds_ref && std::isfinite(st.last_change) && worst < 1e-5;
            if (!ok) {
                std::fprintf(stderr, "solve_replay: call %d repetition %d failed, status=%d last_change=%.3e\n", k,
                             rep + 1, st.status, st.last_change);
                break;
            }
        }
        std::sort(times.begin(), times.end());
        std::printf("call %d %s%s rounds=%d (ref %d) corrections=%d certificates=%d median_ms=%.2f min_ms=%.2f "
                    "per_round_ms=%.3f relL1_vs_ref=%.2e %s\n",
                    k, mode == 0 ? "standard" : "compressed", coarse ? "+coarse" : "", st.rounds, rounds_ref,
                    st.corrections, st.certificates, times[times.size() / 2], times.front(),
                    st.rounds ? times[times.size() / 2] / st.rounds : 0.0, worst, ok ? "OK" : "MISMATCH");
        return ok;
    }
}  // namespace

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 4) {
        throw std::invalid_argument("usage: solve_replay DIR [REPS] [CALL]");
    }
    const std::string dir = argv[1];
    const int reps = argc > 2 ? nonnegative_integer(argv[2]) : 5;
    if (!reps) {
        throw std::invalid_argument("REPS must be positive");
    }
    const auto ids = calls(dir, argc > 3 ? nonnegative_integer(argv[3]) : -1);
    cuda::Solver solver;
    upload_operators(solver, dir);
    const bool basis = std::filesystem::exists(dir + "/basis.bin");
    if (basis) {
        upload_basis(solver, dir);
    }
    bool bad = false;
    for (int k : ids) {
        if (!replay(solver, dir, k, reps, basis)) {
            bad = true;
        }
    }
    return bad ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "solve_replay: error: %s\n", e.what());
    return 2;
}
