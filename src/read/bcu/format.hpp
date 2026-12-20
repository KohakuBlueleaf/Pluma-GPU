// The container file (.bcu): the header, the section table and the types (docs/format.md).
// Host and device code both include it; it holds layout only, no behaviour.
#pragma once
#include <cstddef>
#include <cstdint>

namespace bcu {

    constexpr char MAGIC[8] = {'B', 'C', 'U', 'F', 'I', 'L', 'E', '1'};
    constexpr std::uint32_t VERSION = 1;
    constexpr std::size_t ALIGN = 64;
    constexpr std::size_t NAME_BYTES = 64;

    enum class Type : std::uint32_t { I8, U8, I16, U16, I32, U32, I64, U64, F32 };  // single precision is the highest: no f64

    constexpr std::size_t type_size(Type t) {
        switch (t) {
            case Type::I8:
            case Type::U8:
                return 1;
            case Type::I16:
            case Type::U16:
                return 2;
            case Type::I32:
            case Type::U32:
            case Type::F32:
                return 4;
            default:
                return 8;
        }
    }

    constexpr const char* type_name(Type t) {
        switch (t) {
            case Type::I8: return "i8";
            case Type::U8: return "u8";
            case Type::I16: return "i16";
            case Type::U16: return "u16";
            case Type::I32: return "i32";
            case Type::U32: return "u32";
            case Type::I64: return "i64";
            case Type::U64: return "u64";
            case Type::F32: return "f32";
            default: return "?";
        }
    }

    // 64 bytes at offset 0.
    struct Header {
        char magic[8];
        std::uint32_t version;
        std::uint32_t sections;
        std::uint64_t table_offset;
        std::uint64_t file_bytes;
        std::uint64_t reserved[4];
    };

    // 128 bytes each, one after another from `table_offset`.
    struct Entry {
        char name[NAME_BYTES];
        Type type;
        std::uint32_t cols;
        std::uint64_t rows;
        std::uint64_t offset;
        std::uint64_t bytes;
        // Ref, and the table index + 1 of the section it refers to (`target`) and of the section whose
        // rows it groups (`owner`, for FIRST); 0: none.
        std::uint32_t ref;
        std::uint32_t target;
        std::uint32_t owner;
        std::uint32_t pad;
        std::uint64_t reserved[2];
    };

    static_assert(sizeof(Header) == 64, "header size");
    static_assert(sizeof(Entry) == 128, "entry size");

    // What an index array refers to (checked on the host and on the device by the same table).
    enum class Ref : std::uint32_t {
        NONE,        // values, no reference
        INDEX,       // every value is a row of `target`
        INDEX_OR_NEG,  // a row of `target`, or -1
        FIRST,       // rows + 1 values, from 0 up, never down, the last one the row count of `target`
        FLAG,        // 0 or 1
        FIRST_LISTS,  // as FIRST, the target being itself a FIRST array: the last value is its row count minus 1
    };

}  // namespace bcu
