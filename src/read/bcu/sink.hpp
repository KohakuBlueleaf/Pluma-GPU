// The writer and the checker of the container, one code path: a walk over the CPU's data puts values into
// sections; in write mode a put appends, in check mode it compares with the same element of a loaded section.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <vector>

#include "src/read/bcu/format.hpp"

namespace bcu {

    // What a section means: written once, where the section is first put to; `docs/format.md` is made from it.
    struct Doc {
        Ref ref = Ref::NONE;
        std::string target;  // the section a reference points into
        std::string owner;   // for FIRST: the section whose rows it groups
        std::string unit;
        std::string frame;
        std::string shape;   // the rows, in words
        std::string meaning;
        std::string source;  // CPU source: file and member
    };

    class Buf {
    public:
        std::string name;
        Type type = Type::U8;
        int cols = 1;
        Doc doc;
        bool check = false;
        std::vector<std::uint8_t> bytes;    // write mode: the storage, its first size_bytes() bytes are the section's (it grows by doubling)
        std::size_t used = 0;               // write mode: the bytes written
        const std::uint8_t* ref = nullptr;  // check mode
        std::uint64_t ref_bytes = 0;
        std::uint64_t cursor = 0;  // in elements
        std::uint64_t bad = 0, first_bad = ~0ull, total = 0;

        // A section that already lives on the card (a map the lamp end made in the container's layout) is handed over as pieces of device memory, in order, instead of values:
        // size_bytes() counts them; the loader copies them on the card; whoever needs the bytes on the host calls realize_host (loader.cu). `owner` keeps the memory alive.
        struct DevicePiece {
            const void* ptr;
            std::size_t bytes;
            std::shared_ptr<void> owner;
        };
        std::vector<DevicePiece> device;
        std::size_t device_bytes = 0;
        // The room for `elements` values (a section whose size is known before it is walked): taken at once, not by doubling.
        void reserve_elements(std::size_t elements) {
            if (!check && device_bytes == 0 && bytes.size() < elements * type_size(type)) {
                bytes.resize(elements * type_size(type));
            }
        }
        void add_device(const void* ptr, std::size_t bytes, std::shared_ptr<void> owner) {
            if (used != 0) {
                throw std::logic_error("section " + name + ": device pieces after values");
            }
            if (bytes != 0) {
                device.push_back({ptr, bytes, std::move(owner)});
                device_bytes += bytes;
            }
        }
        std::uint64_t elements() const { return check ? cursor : (used + device_bytes) / type_size(type); }
        std::size_t size_bytes() const { return used + device_bytes; }
        const std::uint8_t* data() const { return bytes.data(); }

        void i(long long v) {
            switch (type) {
                case Type::I8: raw<std::int8_t>(static_cast<std::int8_t>(range(v, -128, 127))); break;
                case Type::U8: raw<std::uint8_t>(static_cast<std::uint8_t>(range(v, 0, 255))); break;
                case Type::I16: raw<std::int16_t>(static_cast<std::int16_t>(range(v, -32768, 32767))); break;
                case Type::U16: raw<std::uint16_t>(static_cast<std::uint16_t>(range(v, 0, 65535))); break;
                case Type::I32: raw<std::int32_t>(static_cast<std::int32_t>(range(v, INT32_MIN, INT32_MAX))); break;
                case Type::U32: raw<std::uint32_t>(static_cast<std::uint32_t>(range(v, 0, UINT32_MAX))); break;
                case Type::I64: raw<std::int64_t>(static_cast<std::int64_t>(v)); break;
                case Type::U64: raw<std::uint64_t>(static_cast<std::uint64_t>(v)); break;
                default: throw std::logic_error("section " + name + " is not an integer section");
            }
        }
        void u64(std::uint64_t v) {
            if (type != Type::U64) {
                throw std::logic_error("section " + name + " is not u64");
            }
            raw<std::uint64_t>(v);
        }
        void f(float v) {
            if (type == Type::F32) {
                raw<float>(v);
            } else {
                throw std::logic_error("section " + name + " is not a float section");
            }
        }
        template <class V> void v3(const V& a) {
            f(a.x);
            f(a.y);
            f(a.z);
        }
        template <class V> void v2(const V& a) {
            f(a.x);
            f(a.y);
        }

        // `n` values at once: a plain copy where the section holds exactly that type (the same bytes the values one by one would write), else one by one.
        template <class V> void append_v3(const V* a, std::size_t n) {
            static_assert(sizeof(V) == 3 * sizeof(float));
            if (check || type != Type::F32) {
                for (std::size_t k = 0; k < n; ++k) {
                    v3(a[k]);
                }
                return;
            }
            append_bytes(a, n * sizeof(V));
        }
        void append_f32(const float* a, std::size_t n) {
            if (check || type != Type::F32) {
                for (std::size_t k = 0; k < n; ++k) {
                    f(a[k]);
                }
                return;
            }
            append_bytes(a, n * sizeof(float));
        }
        template <class T> void append_int(const T* a, std::size_t n) {
            const bool same = (type == Type::I32 && sizeof(T) == 4 && std::is_signed_v<T>) || (type == Type::I16 && sizeof(T) == 2 && std::is_signed_v<T>);
            if (check || !same) {
                for (std::size_t k = 0; k < n; ++k) {
                    i(a[k]);
                }
                return;
            }
            append_bytes(a, n * sizeof(T));
        }

    private:
        void append_bytes(const void* a, std::size_t n) {
            if (device_bytes != 0) {
                throw std::logic_error("section " + name + ": values after device pieces");
            }
            if (used + n > bytes.size()) {
                bytes.resize(std::max<std::size_t>({used + n, bytes.size() * 2, 4096}));
            }
            std::memcpy(bytes.data() + used, a, n);
            used += n;
        }
        static long long range(long long v, long long lo, long long hi) {
            if (v < lo || v > hi) {
                throw std::range_error("value out of range for its section type");
            }
            return v;
        }
        template <class T> void raw(T v) {
            if (!check) {
                if (device_bytes != 0) {
                    throw std::logic_error("section " + name + ": values after device pieces");
                }
                const std::size_t at = used;
                if (at + sizeof(T) > bytes.size()) {
                    bytes.resize(std::max<std::size_t>({at + sizeof(T), bytes.size() * 2, 4096}));
                }
                std::memcpy(bytes.data() + at, &v, sizeof(T));
                used = at + sizeof(T);
                return;
            }
            if ((cursor + 1) * sizeof(T) > ref_bytes) {
                ++bad;
                first_bad = first_bad == ~0ull ? cursor : first_bad;
                ++cursor;
                return;
            }
            if (std::memcmp(ref + cursor * sizeof(T), &v, sizeof(T)) != 0) {
                ++bad;
                first_bad = first_bad == ~0ull ? cursor : first_bad;
            }
            ++cursor;
        }
    };

    // Brings a section's device pieces down into its host bytes (and drops the pieces); set by the loader (CUDA), null where no section is on the card.
    inline void (*realize_host_hook)(Buf&) = nullptr;
    inline void realize_host(Buf& b) {
        if (b.device_bytes != 0 && realize_host_hook != nullptr) {
            realize_host_hook(b);
        }
    }

    class Sink {
    public:
        // Write mode, or check mode with the loaded bytes of each section (null: not in the file).
        explicit Sink(std::function<const std::vector<std::uint8_t>*(const std::string&)> loaded = nullptr)
            : loaded_(std::move(loaded)) {}
        bool checking() const { return static_cast<bool>(loaded_); }

        // The section `name`: made at the first call, found at the later ones (the declaration must agree).
        Buf& sec(const std::string& name, Type type, int cols, const Doc& doc) {
            const auto it = index_.find(name);
            if (it != index_.end()) {
                Buf& b = *bufs_[it->second];
                if (b.type != type || b.cols != cols) {
                    throw std::logic_error("section " + name + " declared twice with another type or width");
                }
                return b;
            }
            auto b = std::make_unique<Buf>();
            b->name = name;
            b->type = type;
            b->cols = cols;
            b->doc = doc;
            if (loaded_) {
                const std::vector<std::uint8_t>* data = loaded_(name);
                b->check = true;
                if (data == nullptr) {
                    throw std::runtime_error("section " + name + " is not in the container");
                }
                b->ref = data->data();
                b->ref_bytes = data->size();
                b->total = data->size() / type_size(type);
            }
            index_[name] = bufs_.size();
            bufs_.push_back(std::move(b));
            return *bufs_.back();
        }
        // The sections of another sink (made apart, for example by another thread), after this one's, in their order; a name this sink has already is refused.
        void absorb(Sink&& other) {
            for (auto& b : other.bufs_) {
                if (index_.count(b->name) != 0) {
                    throw std::logic_error("section " + b->name + " is made by two parts of the walk");
                }
                index_[b->name] = bufs_.size();
                bufs_.push_back(std::move(b));
            }
            other.bufs_.clear();
            other.index_.clear();
        }
        bool has(const std::string& name) const { return index_.count(name) != 0; }
        // A text section (u8, one column).
        void text(const std::string& name, const std::string& s, const Doc& doc) {
            Buf& b = sec(name, Type::U8, 1, doc);
            for (const char c : s) {
                b.i(static_cast<unsigned char>(c));
            }
        }
        const std::vector<std::unique_ptr<Buf>>& all() const { return bufs_; }

    private:
        std::function<const std::vector<std::uint8_t>*(const std::string&)> loaded_;
        std::map<std::string, std::size_t> index_;
        std::vector<std::unique_ptr<Buf>> bufs_;
    };

}  // namespace bcu
