#include "bolt/core/snapshot.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>

namespace bolt::snapshot {

    namespace {

        struct Store {
            Mode mode = Mode::OFF;
            std::string directory;
            std::mutex lock;
            std::set<std::string> items;
            std::size_t bytes = 0;
            double seconds = 0.0;

            Store() {
                const char* record = std::getenv("BOLT_SNAPSHOT_RECORD");
                const char* replay = std::getenv("BOLT_SNAPSHOT_REPLAY");
                if (record && *record && replay && *replay) {
                    throw std::invalid_argument("snapshot: BOLT_SNAPSHOT_RECORD and BOLT_SNAPSHOT_REPLAY together");
                }
                if (record && *record) {
                    mode = Mode::RECORD;
                    directory = record;
                } else if (replay && *replay) {
                    mode = Mode::REPLAY;
                    directory = replay;
                }
            }

            std::string path(const std::string& item) const { return directory + "/" + item + ".bin"; }

            void count(const std::string& item, std::size_t size, std::chrono::steady_clock::time_point start) {
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                std::lock_guard<std::mutex> guard(lock);
                if (!items.insert(item).second) {
                    throw std::logic_error("snapshot: item '" + item + "' is recalled twice");
                }
                bytes += size;
                seconds += s;
            }
        };

        Store& store() {
            static Store s;
            return s;
        }

    }  // namespace

    Mode mode() {
        return store().mode;
    }

    std::string read_item(const std::string& item) {
        Store& s = store();
        const auto start = std::chrono::steady_clock::now();
        std::ifstream f(s.path(item), std::ios::binary);
        if (!f) {
            throw std::runtime_error("snapshot: the directory holds no item '" + item + "'");
        }
        std::ostringstream buffer;
        buffer << f.rdbuf();
        std::string bytes = std::move(buffer).str();
        s.count(item, bytes.size(), start);
        return bytes;
    }

    void write_item(const std::string& item, const std::string& bytes) {
        Store& s = store();
        const auto start = std::chrono::steady_clock::now();
        {
            std::ofstream f(s.path(item), std::ios::binary | std::ios::trunc);
            f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            if (!f) {
                throw std::runtime_error("snapshot: cannot write item '" + item + "'");
            }
        }
        s.count(item, bytes.size(), start);
    }

    std::string summary() {
        Store& s = store();
        std::lock_guard<std::mutex> guard(s.lock);
        const char* name = s.mode == Mode::RECORD ? "record" : s.mode == Mode::REPLAY ? "replay" : "off";
        char line[160];
        std::snprintf(line, sizeof(line), "mode=%s items=%zu bytes=%zu io_ms=%.3f", name, s.items.size(), s.bytes,
                      1000.0 * s.seconds);
        return line;
    }

    std::string item_name(const std::string& text) {
        std::string out;
        for (const char c : text) {
            const bool keep =
                (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
            out += keep ? c : '_';
        }
        return out;
    }

}  // namespace bolt::snapshot
