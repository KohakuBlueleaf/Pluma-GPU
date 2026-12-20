#include "stage_replay.hpp"

#include <climits>
#include <fstream>
#include <iomanip>
#include <string_view>
#include <type_traits>

#include "bolt/backend/solve/solve_dump.hpp"
#include "bolt/io/npy.hpp"

namespace bolt::setup::replay {
    namespace {
        void require(bool ok, const std::string& what) {
            if (!ok)
                throw std::runtime_error("stage snapshot: " + what);
        }

        const char* name(StageId id) {
            return id == StageId::KEPT ? "kept" : "read";
        }

        void check_mode(StageId id, const ReadKeys& keys) {
            require(keys.word("read") == "lookup" &&
                        (keys.word("reader") == "rank" ||
                         (keys.word("reader") == "flight" && (id == StageId::KEPT || keys.real("eshare") == 0))) &&
                        keys.word("gather") != "angular" && !keys.key("arrangement"),
                    "requires lookup with rank or flight read replay, non-angular gather, a scene (no arrangement)");
        }

        // The record layout of solve_dump.hpp. Read in schema order and validate
        // name, width and available bytes before allocating any variable size array.
        class Input {
            std::ifstream file;
            std::uintmax_t left;

            void read(void* data, std::size_t bytes) {
                require(bytes <= left && file.read(static_cast<char*>(data), bytes), "short inputs.bin");
                left -= bytes;
            }

        public:
            explicit Input(const fs::path& path) : file(path, std::ios::binary), left(fs::file_size(path)) {}

            template <class T> std::vector<T> get(const std::string& key, std::size_t expected = SIZE_MAX) {
                static_assert(std::is_trivially_copyable_v<T>);
                std::uint32_t len, width;
                std::uint64_t count;
                read(&len, sizeof len);
                require(len == key.size(), "expected " + key);
                std::string actual(len, ' ');
                read(actual.data(), len);
                read(&width, sizeof width);
                read(&count, sizeof count);
                require(actual == key && width == sizeof(T) && count <= left / width &&
                            (expected == SIZE_MAX || expected == count),
                        "bad record " + key);
                std::vector<T> result(count);
                if (count)
                    read(result.data(), count * width);
                return result;
            }
            void end() const { require(left == 0, "trailing data in inputs.bin"); }
        };

        // The same number of unknowns is insufficient if the local-to-global
        // maps changed. Check the numbering before attaching recorded fields.
        template <class F> void numbering(const EntryNumbering& num, F record) {
            record("cell", num.cell_of);
            record("side", num.side_of);
            record("local", num.local_of);
            for (std::size_t c = 0; c < num.private_first.size(); ++c) {
                record("private." + std::to_string(c), num.private_first[c]);
            }
        }

        // The numeric operator inputs read by exit_relation_pass. Rebuilding
        // the bindings alone can perturb the mass used to resume home exits.
        // Keep the original sparse order as it also defines the summation order.
        template <class Part, class F> void home_exits(Part& part, std::size_t c, F record) {
            const auto prefix = "home." + std::to_string(c) + ".";
            if (part.first_rays)
                record(prefix + "first_rays", *part.first_rays);
            for (std::size_t i = 0; i < part.blocks.size(); ++i) {
                auto& block = part.blocks[i];
                if (block.arrival != Arrival::KEPT || block.from.kind != SetKind::IN || block.to.kind != SetKind::OUT)
                    continue;
                require(block.format() == BlockFormat::SPARSE, "expected sparse home exits");
                auto& m = std::get<SparseBlock>(block.payload);
                const auto key = prefix + std::to_string(i);
                record(key + ".rows", m.rows);
                record(key + ".cols", m.cols);
                record(key + ".vals", m.vals);
                record(key + ".groups", m.group_begin);
            }
        }

        template <class Ops, class F> void receiver_inputs(Ops& ops, F record) {
            record("spread", ops.spread);
            record("fine", ops.fine);
            for (std::size_t i = 0; i < ops.exit_fine.size(); ++i)
                record("exit_fine." + std::to_string(i), ops.exit_fine[i]);
            for (std::size_t i = 0; i < ops.shares.r.size(); ++i)
                record("shares." + std::to_string(i), ops.shares.r[i]);
        }

        // Triangle cells without an expressed field use the builder's exits
        // instead. These are plain values, indexed in lockstep with exit_fine.
        template <class Built, class F> void built_exits(Built& built, std::size_t c, F record) {
            const auto prefix = "built." + std::to_string(c);
            record(prefix + ".start", built.exit_start);
            record(prefix + ".exits", built.exits);
        }

#include "../backend/read/flight_snapshot.hpp"

        void save_inputs(const fs::path& path, StageId id, const FrameResult& frame, bool flight) {
            dump::Writer out(path.string());
            numbering(frame.scene().numbering, [&](const auto& key, const auto& v) { out.put(key, v); });
            if (id == StageId::KEPT) {
                out.put("chosen", frame.products.get<std::vector<char>>(product::KEPT_CELLS));
                const auto save = [&](const auto& key, const auto& v) { out.put(key, v); };
                const auto& ops = frame.operators();
                receiver_inputs(ops, save);
                for (std::size_t c = 0; c < ops.parts.size(); ++c) {
                    if (ops.built[c])
                        built_exits(*ops.built[c], c, save);
                    else if (ops.parts[c])
                        home_exits(*ops.parts[c], c, save);
                }
            } else {
                const FieldSolution& s = frame.solution();
                out.put("u", s.u);
                out.put("xu", s.xu);
                out.put("in_field", s.in_field);
                out.put("d_pos", s.d_pos);
                out.put("d_dir", s.d_dir);
                out.put("dark", s.dark);
                for (std::size_t c = 0; c < frame.cells().size(); ++c) {
                    for (const auto& key : frame.cells()[c].callbacks.product_names()) {
                        out.put(std::to_string(c) + "." + key, s.products.at(c).at(key));
                    }
                }
                if (flight)
                    save_flight(out, frame);
            }
            out.close();
        }

        void load_inputs(const fs::path& path, StageId id, Replay& replay) {
            FrameResult& frame = *replay.rf.frame;
            const auto& num = frame.scene().numbering;
            Input in(path);
            numbering(num, [&](const std::string& key, const auto& v) {
                using T = typename std::decay_t<decltype(v)>::value_type;
                require(in.get<T>(key, v.size()) == v, "numbering changed at " + key);
            });
            if (id == StageId::KEPT) {
                replay.chosen = in.get<char>("chosen", frame.cells().size());
                const auto load = [&](const auto& key, auto& v) {
                    using T = typename std::decay_t<decltype(v)>::value_type;
                    v = in.get<T>(key, v.size());
                };
                auto& ops = frame.products.get<Operators>(product::OPERATORS);
                receiver_inputs(ops, load);
                for (std::size_t c = 0; c < ops.parts.size(); ++c) {
                    if (ops.built[c]) {
                        auto built = std::make_shared<BuiltFieldPart>(*ops.built[c]);
                        built_exits(*built, c, load);
                        ops.built[c] = std::move(built);
                    } else if (ops.parts[c]) {
                        auto part = std::make_shared<FieldPart>(*ops.parts[c]);
                        home_exits(*part, c, load);
                        ops.parts[c] = std::move(part);
                    }
                }
                in.end();
                return;
            }
            FieldSolution& s = frame.products.make(product::SOLUTION, FieldSolution{}, "read replay");
            s.u = in.get<Colour>("u", num.unknown_count);
            s.xu = in.get<Colour>("xu", num.unknown_count);
            s.in_field = in.get<Colour>("in_field", num.unknown_count);
            s.d_pos = in.get<Colour>("d_pos", num.entry_count);
            s.d_dir = in.get<Colour>("d_dir", num.entry_count);
            s.dark = in.get<char>("dark", num.unknown_count);
            s.products.resize(frame.cells().size());
            for (std::size_t c = 0; c < frame.cells().size(); ++c) {
                for (const auto& key : frame.cells()[c].callbacks.product_names()) {
                    s.products[c][key] = in.get<Colour>(std::to_string(c) + "." + key);
                }
            }
            if (replay.keys.word("reader") == "flight")
                load_flight(in, frame, s);
            in.end();
            restore_read_support(frame.cells(), frame.operators(), num, s);
        }

        // Detect an incomplete copy or accidental corruption, especially of the
        // variable-length private products used by lookup rows.
        std::uint64_t checksum(const fs::path& path) {
            std::ifstream file(path, std::ios::binary);
            std::uint64_t hash = 14695981039346656037ULL;
            char buffer[65536];
            while (file) {
                file.read(buffer, sizeof buffer);
                for (std::streamsize i = 0; i < file.gcount(); ++i) {
                    hash = (hash ^ static_cast<unsigned char>(buffer[i])) * 1099511628211ULL;
                }
            }
            require(file.eof() && !file.bad(), "cannot read " + path.string());
            return hash;
        }
    }  // namespace

    fs::path begin_dump(StageId id, const ReadKeys& keys) {
        const char* root = std::getenv(id == StageId::KEPT ? "BOLT_KEPT_DUMP" : "BOLT_READ_DUMP");
        if (!root || !*root || std::string_view(root) == "0")
            return {};
        check_mode(id, keys);
        const char* gpu = std::getenv(id == StageId::KEPT ? "BOLT_GPU_KEPT" : "BOLT_GPU_READ");
        require(!gpu || !*gpu || std::string_view(gpu) == "0", "disable the target GPU stage for a CPU capture");
        const auto dir = fs::path(root) / name(id);
        require(fs::create_directories(dir), "refusing to overwrite " + dir.string());
        return dir;
    }

    void write_g(const fs::path& path, const EntryRelation& g) {
        // Match gpu_bridge's operators.bin: destination rows, source columns.
        // Borrow the packed weights instead of duplicating a workshop-sized G.
        static_assert(sizeof(Colour) == 3 * sizeof(Real));
        dump::Writer out(path.string());
        out.scalar("n", g.unknowns);
        out.scalar("G.rows", g.unknowns);
        out.put("G.start", std::vector<std::int64_t>(g.col_start.begin(), g.col_start.end()));
        out.put("G.cols", g.col_in);
        out.put("G.vals", reinterpret_cast<const Real*>(g.col_weight.data()), 3 * g.col_weight.size());
        out.close();
    }

    void write_mean(const fs::path& path, const CarryCamera& camera, const std::vector<Real>& mean) {
        write_npy(path.string(), mean, {std::size_t(camera.height), std::size_t(camera.width), 3});
    }

    void capture(const fs::path& dir, StageId id, const std::string& scene, const ReadKeys& keys, const ReadFrame& rf,
                 const std::vector<Real>& picture) {
        const FrameResult& frame = *rf.frame;
        const auto& num = frame.scene().numbering;
        if (id == StageId::KEPT) {
            write_g(dir / "G.bin", frame.products.get<EntryRelation>(product::KEPT_RELATION));
        } else {
            write_mean(dir / "picture.npy", rf.camera, picture);
        }
        save_inputs(dir / "inputs.bin", id, frame, keys.word("reader") == "flight");
        std::ofstream numeric(dir / "numerics.txt");
        numeric.exceptions(std::ios::failbit | std::ios::badbit);
        numeric << numerics_text();
        numeric.close();
        // Publish the recipe last. Keep the original key map (explicit vs
        // implicit keys affect defaults) and check the fully resolved settings.
        std::ofstream recipe(dir / "recipe.tmp");
        recipe.exceptions(std::ios::failbit | std::ios::badbit);
        recipe << "BOLT_STAGE_1 " << name(id) << ' ' << sizeof(Real) << '\n'
               << std::quoted(scene) << ' ' << rf.camera.width << ' ' << rf.camera.height << '\n'
               << frame.cells().size() << ' ' << num.entry_count << ' ' << num.unknown_count << '\n'
               << checksum(dir / "inputs.bin") << ' ' << checksum(dir / "numerics.txt") << '\n'
               << std::quoted(rf.effective) << '\n'
               << keys.keys.size() << '\n';
        for (const auto& [key, value] : keys.keys)
            recipe << std::quoted(key) << ' ' << std::quoted(value) << '\n';
        recipe.close();
        fs::rename(dir / "recipe.tmp", dir / "recipe.txt");
        std::printf("STAGE_DUMP %s %s\n", name(id), dir.string().c_str());
    }

    Replay::Replay(StageId id, int argc, char** argv) {
        long reps = 1;
        require((argc == 3 || (argc == 4 && parse_integer(argv[3], &reps) && reps > 0 && reps <= INT_MAX)),
                "usage: " + std::string(name(id)) + "_replay DIR OUTPUT [REPS]");
        const fs::path dir = fs::path(argv[1]) / name(id), output(argv[2]);
        for (long i = 0; i < reps; ++i) {
            const auto path = i == 0 ? output
                                     : output.parent_path() / (output.stem().string() + "." + std::to_string(i) +
                                                               output.extension().string());
            require(!fs::exists(path), "refusing to overwrite " + path.string());
            outputs.push_back(path);
        }
        if (output.has_parent_path())
            fs::create_directories(output.parent_path());
        std::ifstream recipe(dir / "recipe.txt");
        std::string version, kind, scene, effective;
        int width, height, entries, unknowns;
        std::size_t precision, cells, key_count;
        std::uint64_t data_hash, numeric_hash;
        require((recipe >> version >> kind >> precision >> std::quoted(scene) >> width >> height >> cells >> entries >>
                 unknowns >> data_hash >> numeric_hash >> std::quoted(effective) >> key_count) &&
                    version == "BOLT_STAGE_1" && kind == name(id) && precision == sizeof(Real) && width > 0 &&
                    height > 0,
                "missing or incompatible recipe in " + dir.string());
        std::map<std::string, std::string> given;
        for (std::size_t i = 0; i < key_count; ++i) {
            std::string key, value;
            require((recipe >> std::quoted(key) >> std::quoted(value)) && given.emplace(key, value).second,
                    "invalid or duplicate key");
        }
        require((recipe >> std::ws).eof(), "trailing data in recipe");
        require(checksum(dir / "inputs.bin") == data_hash && checksum(dir / "numerics.txt") == numeric_hash,
                "inputs or numerics checksum mismatch");
        set_numerics(read_numerics((dir / "numerics.txt").string()));
        keys = make_read_keys(given);
        require(check_read_keys(keys, stderr, argv[0], "DIR OUTPUT [REPS]"), "invalid read keys");
        check_mode(id, keys);
        BoundSetup bound;
        build_read_frame(rf, scene, width, height, keys, false, false, nullptr, &bound);
        FrameResult& frame = *rf.frame;
        const auto& num = frame.scene().numbering;
        require(rf.effective == effective && cells == frame.cells().size() && num.entry_count == entries &&
                    num.unknown_count == unknowns,
                "settings or scene changed");
        counts = frame_kept_counts(bound.counts);
        if (id == StageId::READ) {
            // The maps share carrier-owned geometry. Regenerate them exactly as
            // in read_scene, before restoring post-solve cell support.
            StageContext ctx{frame.cells(), frame.scene(), frame.operators(), frame.carrier(), frame.products};
            for (const Stage& stage : bound.stages) {
                if (stage.when != When::BEFORE_LOOP)
                    continue;
                bound.counts.on_begin(stage.name);
                StageCost cost;
                const auto start = std::chrono::steady_clock::now();
                stage.run(ctx, cost);
                std::printf(
                    "READ_REPLAY_STAGE stage=%s ms=%.3f\n", stage.name.c_str(),
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
            }
        }
        load_inputs(dir / "inputs.bin", id, *this);
    }
}  // namespace bolt::setup::replay
