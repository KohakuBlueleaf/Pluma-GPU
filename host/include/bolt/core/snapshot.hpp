// Results recalled across processes, for the test pipeline only (tools/scope.py --snapshot): with
// BOLT_SNAPSHOT_RECORD=DIR a result made by `recall` is also written to DIR/<item>.bin; with
// BOLT_SNAPSHOT_REPLAY=DIR it is read from there instead of made. Neither set: made, as always.
// The directory's key (the producing sources, flags, settings, scene, size, threads) is the caller's.
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bolt::snapshot {

    // Bump when the layout of any recalled item changes.
    constexpr std::uint32_t FORMAT = 1;

    enum class Mode { OFF, RECORD, REPLAY };

    // The mode of this process (read once from the environment).
    Mode mode();

    // REPLAY: the bytes of `item`; std::runtime_error when the directory does not hold it.
    std::string read_item(const std::string& item);
    // RECORD: writes `bytes` as `item`; std::logic_error for an item written twice.
    void write_item(const std::string& item, const std::string& bytes);
    // One line: the mode, items read or written, their bytes and the time spent on them.
    std::string summary();
    // `text` reduced to letters, digits, '-' and '_' (a file name).
    std::string item_name(const std::string& text);

    // A struct is recalled through `describe(archive, value)`, found by ADL, which names every member once:
    // `a(v.x, v.y, ...)`. Vectors, arrays, strings, pairs, maps and trivially copyable values need none.
    class Out {
    public:
        std::string bytes;
        template <class... T> void operator()(const T&... v) { (put(v), ...); }

    private:
        template <class T> void raw(const T* p, std::size_t n) {
            bytes.append(reinterpret_cast<const char*>(p), n * sizeof(T));
        }
        void put(const std::string& s) {
            put(static_cast<std::uint64_t>(s.size()));
            raw(s.data(), s.size());
        }
        template <class T> void put(const std::vector<T>& v) {
            put(static_cast<std::uint64_t>(v.size()));
            if constexpr (std::is_trivially_copyable_v<T> && !std::is_same_v<T, bool>) {
                raw(v.data(), v.size());
            } else {
                for (const auto& x : v) {
                    put(x);
                }
            }
        }
        template <class A, class B> void put(const std::pair<A, B>& p) {
            put(p.first);
            put(p.second);
        }
        template <class K, class V> void put(const std::map<K, V>& m) {
            put(static_cast<std::uint64_t>(m.size()));
            for (const auto& [k, v] : m) {
                put(k);
                put(v);
            }
        }
        // An unordered map's iteration order is not kept: a consumer that iterates one orders it itself.
        template <class K, class V> void put(const std::unordered_map<K, V>& m) {
            put(static_cast<std::uint64_t>(m.size()));
            for (const auto& [k, v] : m) {
                put(k);
                put(v);
            }
        }
        template <class T> void put(const T& v) {
            if constexpr (requires { describe(*this, v); }) {
                describe(*this, v);
            } else {
                static_assert(std::is_trivially_copyable_v<T>, "snapshot: describe() the members of this type");
                raw(&v, 1);
            }
        }
    };

    class In {
    public:
        explicit In(const std::string& b) : p_(b.data()), end_(b.data() + b.size()) {}
        template <class... T> void operator()(T&... v) { (get(v), ...); }
        bool done() const { return p_ == end_; }

    private:
        const char* p_;
        const char* end_;
        template <class T> void raw(T* p, std::size_t n) {
            const std::size_t size = n * sizeof(T);
            if (static_cast<std::size_t>(end_ - p_) < size) {
                throw std::runtime_error("snapshot: an item is shorter than its layout");
            }
            std::memcpy(static_cast<void*>(p), p_, size);
            p_ += size;
        }
        std::size_t count() {
            std::uint64_t n = 0;
            raw(&n, 1);
            return static_cast<std::size_t>(n);
        }
        void get(std::string& s) {
            s.resize(count());
            raw(s.data(), s.size());
        }
        template <class T> void get(std::vector<T>& v) {
            v.resize(count());
            if constexpr (std::is_trivially_copyable_v<T> && !std::is_same_v<T, bool>) {
                raw(v.data(), v.size());
            } else {
                for (auto& x : v) {
                    get(x);
                }
            }
        }
        template <class A, class B> void get(std::pair<A, B>& p) {
            get(p.first);
            get(p.second);
        }
        template <class K, class V> void get(std::map<K, V>& m) {
            m.clear();
            for (std::size_t n = count(); n > 0; --n) {
                K k{};
                V v{};
                get(k);
                get(v);
                m.emplace(std::move(k), std::move(v));
            }
        }
        template <class K, class V> void get(std::unordered_map<K, V>& m) {
            m.clear();
            const std::size_t n = count();
            m.reserve(n);
            for (std::size_t i = 0; i < n; ++i) {
                K k{};
                V v{};
                get(k);
                get(v);
                m.emplace(std::move(k), std::move(v));
            }
        }
        template <class T> void get(T& v) {
            if constexpr (requires { describe(*this, v); }) {
                describe(*this, v);
            } else {
                static_assert(std::is_trivially_copyable_v<T>, "snapshot: describe() the members of this type");
                raw(&v, 1);
            }
        }
    };

    // The result of `make()` under the name `item`: made (OFF), made and written (RECORD) or read (REPLAY).
    template <class T, class Make> T recall(const std::string& item, Make&& make) {
        const Mode m = mode();
        if (m == Mode::OFF) {
            return make();
        }
        const std::string head = "bolt-snapshot " + std::to_string(FORMAT) + " " + item + " " +
                                 std::to_string(sizeof(void*)) + std::to_string(sizeof(long));
        if (m == Mode::REPLAY) {
            const std::string bytes = read_item(item);
            In in(bytes);
            std::string stored;
            T value{};
            in(stored, value);
            if (stored != head || !in.done()) {
                throw std::runtime_error("snapshot: item '" + item + "' does not match this build");
            }
            return value;
        }
        T value = make();
        Out out;
        out(head, value);
        write_item(item, out.bytes);
        return value;
    }

}  // namespace bolt::snapshot
