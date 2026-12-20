// The keys of the read programs (docs/implementation.md 9): the table of keys with their defaults (the one list
// the parser, the refusal of an unknown key, the usage and the printed keys read), the parsing of `key=value`
// arguments and the refusals. Header only: every program is built twice (one real type each) from its own source.
#pragma once

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "arguments.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/unified/build_field.hpp"

namespace bolt::setup {

    // A key of the program: its name, its type (i integer, r real, w word), its default as parsed (the text
    // the parser takes when the key is not given) and what it does.
    struct KeyInfo {
        std::string name;
        char type;
        std::string value;
        std::string doc;
    };

    inline std::string text_of(long v) {
        return std::to_string(v);
    }

    // The word of a gather form (the key gform), in the order of the enumeration.
    inline const char* gather_form_name(GatherForm f) {
        return f == GatherForm::SHARE    ? "share"
               : f == GatherForm::LEVELS ? "levels"
               : f == GatherForm::LINES  ? "lines"
                                         : "point";
    }

    inline std::string text_of_real(Real v) {
        char buffer[32];
        std::snprintf(buffer, sizeof buffer, "%g", v);
        return buffer;
    }

    inline constexpr long rank_order = 2, direct_order = 0;

    // Resolve defaults on the complete setting, not on the shared frame. An explicit legacy recipe
    // without a reader still selects the original lookup, including its projected split default.
    inline std::vector<KeyInfo> key_table(const std::map<std::string, std::string>& given) {
        const FieldBuildCounts build{};
        const KindChoice kind{};
        const FrameCounts frame{};
        const EmitterPointCounts emitter{};
        const ReadOptions reader{};
        const bool lookup = !given.contains("read") || given.at("read") == "lookup";
        const bool raster = given.contains("gk") || given.contains("gr") || given.contains("gm") ||
                            given.contains("gform") || given.contains("gdetect") || given.contains("nodes");
        // Quality controls must not change the observation strategy.
        const bool legacy =
            !lookup || raster || given.contains("push") || given.contains("gather") || given.contains("leaves");
        const std::string default_reader = legacy ? "rank" : "flight";
        const std::string selection = given.contains("reader") ? given.at("reader") : default_reader;
        const bool field = selection == "field";
        const bool ray_rule = selection == "ray" || selection == "hybrid" || selection == "flight";
        const long default_push = lookup && !field ? reader.push : 0;
        const long push = given.contains("push") ? std::atol(given.at("push").c_str()) : default_push;
        std::string default_gather = "raster";
        if (ray_rule) {
            default_gather = "split";
        } else if (lookup && push > 0 && !raster) {
            default_gather = push == 1 && !given.contains("reader") ? "split" : "rank";
        }
        const std::string gather = given.contains("gather") ? given.at("gather") : default_gather;
        const bool split = lookup && push > 0 && gather == "split";
        const bool rank = lookup && push > 0 && (gather == "rank" || gather == "shared");
        const bool angular = lookup && push > 0 && gather == "angular";
        return {
            {"out", 'w', BOLT_OUT_DIR, "where the files go"},
            {"tag", 'w', "", "added to the file names"},
            {"read", 'w', "lookup", "lookup | lines: the read"},
            {"solve", 'w', "standard", "standard | compressed: field iteration"},
            {"reader", 'w', default_reader,
             "flight | hybrid | ray | field: observations of one solution (read=lookup); rank | direct: legacy "
             "readers"},
            {"chart", 'i', "1",
             "surface reconstruction: 1 enabled, 0 raw; 2 Flight ablation without separated line tails"},
            {"spatial", 'i', text_of(reader.spatial), "reader=field only: 1 spatial reconstruction, 0 raw event row"},
            {"arrival", 'w', reader.arrival == ArrivalMode::MAP ? "map" : "connect",
             "map | connect: how a pushed event takes the sources (read=lookup)"},
            {"push", 'i', text_of(default_push),
             "the read's expansion count: the pixel's weight goes through K integrating events before a solved value "
             "is read (read=lookup; 0 the row of the camera's own event)"},
            {"gather", 'w', default_gather,
             "split | shared | raster | lines | rank | angular: field part of a camera event (shared: indirect "
             "observations "
             "at sparse sites, push=1; raster: fixed frame directions; lines: shifted g x g grid in the cell's "
             "sample square; rank: g squared shifted rank-one points carried as lines)"},
            {"spacing", 'i', text_of(reader.spacing), "shared only: site spacing on the camera lattice"},
            {"lobes", 'i', split ? "1" : text_of(reader.lobes), "split or shared: lobe count (0: all)"},
            {"shell", 'i',
             selection == "flight" ? "1"
             : ray_rule            ? "2"
                                   : text_of(reader.shell),
             "split only: maximum inverse shell survival weight (1: trace all)"},
            {"exchange", 'i', "0", "shared only: conditional exchange of distant indirect contributions"},
            {"gform", 'w', gather_form_name(reader.gather_form),
             "point | share | levels | lines: the form of the gather's sum over the direction nodes (point: a node "
             "stands for the value along its centre; share: a node cut by one edge takes the share of its solid angle "
             "on each side; levels: a cut node is replaced by its four children of the lattice of twice the side; "
             "lines: a cut node sends gm x gm lines inside its solid angle); applies at the pixel's own point "
             "(nodes=0)"},
            {"gdetect", 'w', reader.gather_detect == GatherDetect::VALUE ? "value" : "map",
             "map | value: how levels and lines find a node cut (map: the node's raster, the first fragment beyond the "
             "point and its neighbours' are not one surface; value: the node differs from a neighbouring node by more "
             "than e times the gathered sum)"},
            {"gm", 'i', text_of(reader.gather_m), "the form lines: gm x gm regular lines inside a cut node"},
            {"dform", 'w', direct_form_name(reader.direct.form),
             "point | ramp | share | march | lines: the form of an area lamp's direct term at a pushed event (point: "
             "each bin by its centre's map; ramp: the edge ramp; share: the bin's exposed share by the edge's "
             "position; march: the edge between the bins' centres; lines: a cut bin sends dm x dm lines) "
             "(read=lookup)"},
            {"dm", 'i', text_of(DirectOptions{}.lines),
             "the lines a side of a cut bin of an area lamp (dform=lines, and the undecided bins of the other forms)"},
            {"dq", 'i', text_of(DirectOptions{}.queries),
             "the draws of a bin of an area lamp that a near blocker clips and no certificate holds, each one pair of "
             "points and one visibility query (their mean is the bin's term; 1: one)"},
            {"me", 'i', text_of(reader.max_read_events),
             "the most events a path of the read has, from the camera's event (0: none of its own, the scene's bound "
             "`events`); the solve is not touched"},
            {"gk", 'i', text_of(reader.gather_k),
             "the lattice of directions: N x N nodes on each face of the direction cube (96 nodes at 4)"},
            {"gr", 'i', "0", "the raster's cells a side (0: the footprint of the median pixel, 64 to 256)"},
            {"leaves", 'i', split && !ray_rule ? "1024" : "0",
             "split or angular: projected support budget, 0 disables projection"},
            {"nodes", 'i', "0",
             "the points the gather is evaluated at: 0 every pixel's own point; M >= 2 a lattice of M x M points on a "
             "visible patch interpolated to the pixels"},
            {"patch", 'i', "16", "the split of a visible patch's per-patch list (0: none)"},
            {"edge", 'i', "1", "0 | 1: the reader's edge handling of the patches"},
            {"recon", 'i', "1",
             "the reconstruction (read=lookup): 1 with the limited linear extrapolation at a part's edge, 0 one value "
             "an entry, 2 with the edge held (for comparison)"},
            {"lat", 'i', "1", "lines a pixel side: N x N regular lines a pixel (read=lookup)"},
            {"reps", 'i', field || split || rank || angular ? "1" : "4",
             "repetitions of the parts made by lines with a random number (read=lookup)"},
            {"cammap", 'w', "raster", "raster | lines: the realisation of the camera's map (read=lookup)"},
            {"arrangement", 'i', "0", "1: SCENE is a hand-written arrangement (room_product, room_field_only, ...)"},
            {"compare", 'i', "0", "1: also the camera's map by lines and the identity against it (read=lookup)"},
            {"e", 'r', text_of_real(reader.e),
             "the lines read's boundary rule (0: never reads the field: with read=lines, path tracing by the cells)"},
            {"g", 'i',
             split  ? "2"
             : rank ? "8"
                    : text_of(reader.g),
             "the lattice side at an event or a shared site"},
            {"gd", 'i', ray_rule ? "1" : text_of(reader.g_direct), "the lattice of points a source"},
            {"gs", 'i', text_of(reader.g_direct_surface),
             "the lattice of points a surface source takes at a line that goes on: gs x gs (1: one point)"},
            {"samples", 'i', "16", "samples a pixel (read=lines)"},
            {"kind", 'w', "formula",
             "formula | lines: the kind of the regions' cells (lines: the line-built kind for every region)"},
            {"front", 'w', "host",
             "host | device: the front end made by the host or by the GPU front end (frontend/triangles/optix; needs "
             "the "
             "GPU builder): for kind=lines the cells' field parts and the operators, for kind=formula the shared "
             "stages "
             "(the cells are expressed by the host)"},
            {"formula", 'w', "host",
             "host | device | patches, tau, operator separated by commas (front=device, kind=formula): which parts of "
             "the "
             "formula kind's own stage are made on the device, for all the cells at once (the others by the host)"},
            {"table", 'w', "device",
             "host | device (front=device): the empty space's table made by the host or on the device"},
            {"trays", 'i', "16", "front=device: the rays a node of the device's table, a power of two"},
            {"share", 'w', "needed",
             "needed | field | rays: the ray share of the lines at an exit (rays with read=lines and e=0 is path "
             "tracing by the cells)"},
            {"batch", 'i', "0",
             "the run's keyed shifts are batch B's (the picture is written with its sample count and per-pixel sums of "
             "squares for read_combine, read=lines)"},
            {"ref", 'w', "", "a reference picture BASE.npy and BASE_error.npy of the same size"},
            {"field", 'w', "",
             "DIR: write the builder's product of each cell (its blocks, exits and losses) under DIR (compare_field "
             "compares two)"},
            {"cam", 'w', "",
             "ex,ey,ez,tx,ty,tz,fov[,v]: a camera of our own for a file with none (the field of view in degrees, "
             "horizontal or with v vertical)"},
            {"skyn", 'i', text_of(reader.sky_draws),
             "the draws of the sky's broad part at an event (skyd=0): a power of two from 4 to 256, independent of g"},
            {"skyd", 'i', text_of(kind.sky_d),
             "the sky's lattice of parallel pencils: 2 D^2 directions (0: its lines)"},
            {"lp", 'i', text_of(build.l_p), "the builder's and the formula kind's regular lines a side"},
            {"ld", 'i', text_of(build.l_d), "the builder's and the formula kind's directions a side"},
            {"lu", 'i', text_of(kind.lattice.l_u), "the formula kind's law's lattice"},
            {"ep", 'i', text_of(kind.lattice.emitter_points),
             "the kind's emitters are P x P cone pencils a piece (0: lines)"},
            {"breport", 'i', "0",
             "1: each formula cell prints the measurement of its tables (row sums, furnace, pair gap, refused part)"},
            {"bsweeps", 'i', text_of(kind.lattice.balance_sweeps),
             "the most sweeps of the formula kind's balance of its tables"},
            {"certify", 'i', "1",
             "1: a formula cell certifies its plain diffuse surface points (Ability::DIFFUSE_SURFACE_POINT); 0: no "
             "certificate, the cell as it was"},
            {"bfine", 'i', "0",
             "with breport: the points along the polar angle of the fine quadrature of the law's integral printed "
             "beside each lobe's budget (0: none; 512: about a second an arrival)"},
            {"order", 'i', text_of(selection == "direct" ? direct_order : rank_order),
             "correction order (direct=" + text_of(direct_order) + ", otherwise " + text_of(rank_order) +
                 "); give a shared order in read_bench when defaults differ"},
            {"tent", 'i', "1", "1: the direction tent of the formula kind"},
            {"handon", 'w', "none",
             "none | bound | point: what the exits' hand-on weight is multiplied by, in the builder and the solve "
             "(none: no hand-on term; bound: the derived bound 1; point: a point reader's geometry, no propagation "
             "law)"},
            {"deposit", 'w', "footprint",
             "footprint | hit | weights: how the formula kind spreads a line's light over the patches (footprint: by "
             "the overlap area of the line's beam with the patches of the same surface; hit: all to the patch it hits; "
             "weights: the reconstruction's weights, a second basis kept for comparison)"},
            {"sources", 'w', "split",
             "split | rays: the lamp is the solve's initial value, each source carried as it declares (split); rays: "
             "the comparison setting, every source as rays (the sky's lattice as pencils, the emitter points refined "
             "by their pilot)"},
            {"n", 'i', "8", "position bins: the cut's lattice of the regions' faces, n along the longest side"},
            {"K", 'i', "4", "direction bins: K x K directions at every position bin"},
            {"nk", 'i', "0",
             "1: the position and direction counts of each box region from the geometry, with n and K as ceilings "
             "(read=lookup, a scene; n goes down to 8 at the least, K to 1; it changes the discrete solve and is not a "
             "bound on the picture's error)"},
            {"hm", 'i', text_of(8), "the hand-over's lattice m"},
            {"tc", 'r', text_of_real(EMPTY_TABLE_C_DEFAULT),
             "the empty space's table's tolerance c: a node is divided until its landing moves by at most c of a "
             "receiving piece (smaller: finer nodes)"},
            {"lamp", 'i', "0", "lines of the lamp end (0: its own rule)"},
            {"lampd", 'i', "16", "the lamp end's direction side"},
            {"rounds", 'i', "2000", "the solve's most rounds"},
            {"events", 'i', "0", "the walks' events (0: the cut of the scene's largest albedo)"},
            {"steps", 'i', "0", "the walks' segments (0: 4 x events)"},
            {"stream", 'i', "11", "the run's random stream"},
            {"eshare", 'r', "0", "the lamp end's ray share of an event with a row"},
            {"edepth", 'i', "1", "the events of one line the lamp end's ray share is taken at"},
            {"ejoin", 'i', text_of(static_cast<long>(emitter.join * 100.0 + 0.5)),
             "the emitter points' join, in hundredths (acts only with sources=rays)"},
            {"emax", 'i', text_of(frame.emitter.max_points),
             "the most points an emitting piece has a side (acts only with sources=rays)"},
            {"diag", 'i', "0", "1: print where the relation G lands on private unknowns"},
            {"cost", 'i', "0", "1: count searches and raster work by stage and print the detailed frame table"},
        };
    }

    // The names of the keys (what a program that takes the table's keys gives take_arguments).
    inline std::vector<std::string> key_names() {
        std::vector<std::string> names;
        for (const KeyInfo& k : key_table({})) {
            names.push_back(k.name);
        }
        return names;
    }

    // Keys that change only what is printed or where it goes, not the picture or the counts.
    inline bool result_free(const std::string& k) {
        return k == "out" || k == "tag" || k == "ref" || k == "cost" || k == "diag" || k == "compare" || k == "field";
    }

    inline bool parse_integer(const std::string& s, long* out) {
        if (s.empty()) {
            return false;
        }
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol(s.c_str(), &end, 10);
        if (errno != 0 || end != s.c_str() + s.size()) {
            return false;
        }
        *out = v;
        return true;
    }

    inline bool parse_real(const std::string& s, Real* out) {
        if (s.empty()) {
            return false;
        }
        char* end = nullptr;
        errno = 0;
        const Real v = static_cast<Real>(std::strtod(s.c_str(), &end));
        if (errno != 0 || end != s.c_str() + s.size()) {
            return false;
        }
        *out = v;
        return true;
    }

    inline void print_usage(std::FILE* out, const char* program, const char* arguments,
                            const std::vector<KeyInfo>& table) {
        std::fprintf(
            out, "usage: %s [--dtype=fp32|fp64] [--numerics=FILE] %s [key=value ...]\n%s\nkeys (default as parsed):\n",
            program, arguments, exit_codes_text());
        for (const KeyInfo& k : table) {
            std::fprintf(out, "  %s=%s  %s\n", k.name.c_str(), k.value.c_str(), k.doc.c_str());
        }
    }

    // The keys that have no effect with read=lines, and the one with read=lookup.
    inline const char* const DEAD_WITH_LINES[] = {"push",    "arrival", "recon", "lat",     "reps", "cammap",
                                                  "compare", "gather",  "gform", "gdetect", "gm",   "dform",
                                                  "dm",      "dq",      "gk",    "gr",      "nodes"};
    inline const char* const DEAD_WITH_LOOKUP[] = {"samples"};

    // (the scene by name is bolt::load_scene, scene/named_scenes.hpp: one function for every program)


    // The keys of a run: the given ones with the table that gives the rest their defaults.
    struct ReadKeys {
        std::map<std::string, std::string> keys;
        std::vector<KeyInfo> table;

        const KeyInfo& info(const std::string& k) const {
            for (const KeyInfo& i : table) {
                if (i.name == k) {
                    return i;
                }
            }
            throw std::logic_error("the key " + k + " is not in the key table");
        }
        std::string text(const char* k) const {
            const auto it = keys.find(k);
            return it == keys.end() ? info(k).value : it->second;
        }
        long key(const char* k) const { return std::atol(text(k).c_str()); }
        Real real(const char* k) const { return static_cast<Real>(std::atof(text(k).c_str())); }
        std::string word(const char* k) const { return text(k); }
        bool given(const char* k) const { return keys.count(k) != 0; }

        // Every key that changes the result with the value taken (the given or its default), the resolved walk
        // counts and stream in place of the 0 defaults of events and steps and of the stream's batch shift.
        std::string effective(int events, int steps, std::uint64_t stream) const {
            std::string out;
            for (const KeyInfo& k : table) {
                const bool shared_only =
                    k.name == "spacing" || (k.name == "lobes" && word("gather") != "split") || k.name == "exchange";
                if ((k.name == "nk" && !key("nk")) || (k.name == "spatial" && word("reader") != "field") ||
                    (k.name == "gather" && word("reader") == "field") ||
                    (k.name == "shell" && word("gather") != "split") || result_free(k.name) ||
                    (shared_only && word("gather") != "shared")) {
                    continue;
                }
                std::string v = keys.count(k.name) ? keys.at(k.name) : k.value;
                v = k.name == "events"   ? std::to_string(events)
                    : k.name == "steps"  ? std::to_string(steps)
                    : k.name == "stream" ? std::to_string(stream)
                                         : v;
                if (v.empty()) {
                    continue;
                }
                out += (out.empty() ? "" : " ") + k.name + "=" + v;
            }
            return out;
        }
    };

    inline ReadKeys make_read_keys(const std::map<std::string, std::string>& given) {
        return {given, key_table(given)};
    }

    inline void report_read_selection(const ReadKeys& k) {
        std::printf("SETTINGS solve=%s reader=%s order=%ld order_source=%s", k.word("solve").c_str(),
                    k.word("reader").c_str(), k.key("order"), k.given("order") ? "explicit" : "reader_default");
        if (k.word("reader") == "field") {
            std::printf(" push=%ld spatial=%ld reps=%ld", k.key("push"), k.key("spatial"), k.key("reps"));
        } else if (k.word("read") == "lookup") {
            std::printf(" push=%ld gather=%s g=%ld reps=%ld gd=%ld", k.key("push"), k.word("gather").c_str(),
                        k.key("g"), k.key("reps"), k.key("gd"));
            if (k.word("gather") == "split") {
                std::printf(" leaves=%ld lobes=%ld shell=%ld", k.key("leaves"), k.key("lobes"), k.key("shell"));
            } else if (k.word("gather") == "shared") {
                std::printf(" spacing=%ld lobes=%ld exchange=%ld", k.key("spacing"), k.key("lobes"), k.key("exchange"));
            }
        }
        std::printf("\n");
        std::fflush(stdout);
    }

    // The keys that made the frame, or that only print or place files: they are one value for every read of one
    // frame. Every other key of the table is a read's, and can differ between two reads of one frame (a key a
    // later writer adds to the table is a read key unless it is listed here).
    inline bool is_frame_key(const std::string& k) {
        static const char* const names[] = {
            "out",         "tag",    "ref",     "cam",    "kind",    "skyd",    "lp",      "ld",
            "lu",          "ep",     "sources", "handon", "deposit", "breport", "bsweeps", "bfine",
            "certify",     "order",  "tent",    "n",      "K",       "hm",      "lamp",    "lampd",
            "rounds",      "events", "steps",   "stream", "eshare",  "edepth",  "ejoin",   "emax",
            "arrangement", "share",  "batch",   "diag",   "cost",    "compare", "solve",   "tc",
            "nk",          "field",  "front",   "table",  "trays",   "formula"};
        return std::find(std::begin(names), std::end(names), k) != std::end(names);
    }

    // Refuses (false, the reason on `err`) an unknown key, an integer or a number that is not one, the choices
    // of the words and a key with no effect in the chosen read. `arguments` names the program's positional
    // arguments for the usage.
    inline bool check_read_keys(const ReadKeys& rk, std::FILE* err, const char* program, const char* arguments) {
        for (const auto& given : rk.keys) {
            const KeyInfo* found = nullptr;
            for (const KeyInfo& i : rk.table) {
                found = i.name == given.first ? &i : found;
            }
            long iv = 0;
            Real rv = 0.0;
            if (found == nullptr) {
                std::vector<std::string> names;
                for (const KeyInfo& i : rk.table) {
                    names.push_back(i.name);
                }
                std::fprintf(err, "%s\n", unknown_key_sentence(given.first, names).c_str());
                print_usage(err, program, arguments, rk.table);
                return false;
            }
            if ((found->type == 'i' && !parse_integer(given.second, &iv)) ||
                (found->type == 'r' && !parse_real(given.second, &rv))) {
                std::fprintf(err, "the key %s is %s: '%s' is not\n", given.first.c_str(),
                             found->type == 'i' ? "an integer" : "a number", given.second.c_str());
                return false;
            }
        }
        const std::string read = rk.word("read"), arrival = rk.word("arrival"), cammap = rk.word("cammap"),
                          share = rk.word("share"), gather = rk.word("gather");
        const std::string reader = rk.word("reader");
        const bool ray_rule = reader == "ray" || reader == "hybrid" || reader == "flight";
        if (!ray_rule && reader != "field" && reader != "rank" && reader != "direct") {
            std::fprintf(err, "reader is hybrid, flight, ray, field, rank or direct\n");
            return false;
        }
        if (ray_rule && (read != "lookup" || gather != "split" || rk.key("push") != 1 || rk.key("leaves") != 0)) {
            std::fprintf(err, "reader=%s needs read=lookup gather=split push=1 leaves=0\n", reader.c_str());
            return false;
        }
        if (reader == "field" && (read != "lookup" || rk.key("push") != 0 || rk.given("gather"))) {
            std::fprintf(err, "reader=field needs read=lookup push=0 and no gather\n");
            return false;
        }
        if (rk.key("chart") == 2 && reader != "flight") {
            std::fprintf(err, "chart=2 requires reader=flight\n");
            return false;
        }
        if (rk.given("spatial") && reader != "field") {
            std::fprintf(err, "spatial requires reader=field\n");
            return false;
        }
        if (reader == "direct" &&
            (read != "lookup" || gather != "rank" || rk.key("push") != 1 || rk.word("sources") == "rays")) {
            std::fprintf(err, "reader=direct needs read=lookup gather=rank push=1 and field sources\n");
            return false;
        }
        if (reader == "direct" && rk.key("order") > direct_order) {
            std::fprintf(err, "reader=direct supports at most order=%ld; corrected source separation is unavailable\n",
                         direct_order);
            return false;
        }
        if (rk.word("solve") != "standard" && rk.word("solve") != "compressed") {
            std::fprintf(err, "solve is standard or compressed\n");
            return false;
        }
        if (rk.word("solve") == "compressed" && read == "lines" && rk.real("e") == 0) {
            std::fprintf(err, "read=lines e=0 bypasses the solver\n");
            return false;
        }
        if (gather != "split" && gather != "shared" && gather != "raster" && gather != "lines" && gather != "rank" &&
            gather != "angular") {
            std::fprintf(err, "gather is split, shared, raster, lines, rank or angular\n");
            return false;
        }
        if (rk.given("shell") && gather != "split") {
            std::fprintf(err, "shell requires gather=split\n");
            return false;
        }
        if ((gather == "split" || gather == "shared") && (read != "lookup" || rk.key("push") != 1)) {
            std::fprintf(err, "split and shared require read=lookup push=1\n");
            return false;
        }
        if (gather != "shared" &&
            (rk.given("spacing") || (gather != "split" && rk.given("lobes")) || rk.given("exchange"))) {
            std::fprintf(err, "spacing and exchange require shared; lobes requires split or shared\n");
            return false;
        }
        if (gather == "angular" && (read != "lookup" || rk.key("push") < 1)) {
            std::fprintf(err, "angular needs expanded lookup\n");
            return false;
        }
        if (gather == "rank" && rk.key("push") == 0) {
            std::fprintf(err, "gather=rank requires push >= 1\n");
            return false;
        }
        if (rk.key("leaves") < 0 ||
            (rk.key("leaves") > 0 && gather != "split" && (gather != "angular" || rk.key("push") != 2))) {
            std::fprintf(err, "positive leaves requires split or angular push=2\n");
            return false;
        }
        if (rk.key("nodes") < 0 || rk.key("nodes") == 1) {
            std::fprintf(err, "nodes is 0 (every pixel's own point) or M >= 2 (an M x M lattice on each patch)\n");
            return false;
        }
        if ((read != "lookup" && read != "lines") || (arrival != "map" && arrival != "connect") ||
            (cammap != "raster" && cammap != "lines") || (share != "rays" && share != "field" && share != "needed")) {
            std::fprintf(err, "read is lookup or lines; arrival map or connect; cammap "
                              "raster or lines; share needed, field or rays\n");
            return false;
        }
        if ((rk.word("gform") != "point" && rk.word("gform") != "share" && rk.word("gform") != "levels" &&
             rk.word("gform") != "lines") ||
            (rk.word("gdetect") != "map" && rk.word("gdetect") != "value") || rk.key("gm") < 1) {
            std::fprintf(err, "gform is point, share, levels or lines; gdetect map or value; gm 1 or more\n");
            return false;
        }
        DirectForm dform_checked;
        if (!direct_form_from_name(rk.word("dform"), &dform_checked) || rk.key("dm") < 1) {
            std::fprintf(err, "dform is point, ramp, share, march or lines; dm 1 or more\n");
            return false;
        }
        if ((rk.word("handon") != "none" && rk.word("handon") != "bound" && rk.word("handon") != "point") ||
            (rk.word("deposit") != "footprint" && rk.word("deposit") != "hit" && rk.word("deposit") != "weights")) {
            std::fprintf(err, "handon is none, bound or point; deposit footprint, hit or weights\n");
            return false;
        }
        if (rk.key("nk") < 0 || rk.key("nk") > 1) {
            std::fprintf(err, "the key nk is 0 or 1: %ld is not\n", rk.key("nk"));
            return false;
        }
        if (rk.key("nk") == 1 && (rk.key("arrangement") || rk.word("read") != "lookup")) {
            std::fprintf(err, "nk=1 requires a scene and read=lookup\n");
            return false;
        }
        // The integer keys that divide or size something have their range: a key below its least is refused.
        struct Range {
            const char* name;
            long least, most;
        };
        static const Range ranges[] = {{"gk", 1, 1000000},      {"gr", 0, 1000000},     {"push", 0, 1000},
                                       {"nodes", 0, 1000000},   {"leaves", 0, 1000000}, {"patch", 0, 1000000},
                                       {"edge", 0, 1},          {"recon", 0, 2},        {"lat", 1, 1000},
                                       {"reps", 1, 1000000},    {"arrangement", 0, 1},  {"compare", 0, 1},
                                       {"g", 1, 1000},          {"gd", 1, 1000},        {"samples", 1, 1000000000},
                                       {"skyd", 0, 1000000},    {"lp", 1, 1000},        {"ld", 1, 1000},
                                       {"lu", 1, 1000},         {"ep", 0, 1000},        {"breport", 0, 1},
                                       {"bsweeps", 0, 1000000}, {"bfine", 0, 100000},   {"certify", 0, 1},
                                       {"order", 0, 100},       {"tent", 0, 1},         {"n", 1, 1000},
                                       {"K", 1, 1000},          {"hm", 1, 1000},        {"lamp", 0, 1000000000000},
                                       {"lampd", 1, 1000000},   {"rounds", 1, 1000000}, {"events", 0, 1000000},
                                       {"steps", 0, 100000000}, {"edepth", 0, 1000},    {"ejoin", 0, 10000},
                                       {"emax", 1, 1000},       {"diag", 0, 1},         {"cost", 0, 1},
                                       {"shell", 1, 16},        {"spacing", 1, 1000},   {"lobes", 0, 1000000},
                                       {"exchange", 0, 1},      {"spatial", 0, 1},      {"chart", 0, 2},
                                       {"gs", 1, 1000},         {"dq", 1, 1000},        {"me", 0, 1000000}};
        for (const Range& r : ranges) {
            const long v = rk.key(r.name);
            if (v < r.least || v > r.most) {
                std::fprintf(err, "the key %s is from %ld to %ld: %ld is not\n", r.name, r.least, r.most, v);
                return false;
            }
        }
        if (!(rk.real("tc") > 0)) {
            std::fprintf(err, "the key tc is a number above 0: %g is not\n", static_cast<double>(rk.real("tc")));
            return false;
        }
        if (rk.key("skyn") < 4 || rk.key("skyn") > 256 || (rk.key("skyn") & (rk.key("skyn") - 1)) != 0) {
            std::fprintf(err, "the key skyn is a power of two from 4 to 256: %ld is not\n", rk.key("skyn"));
            return false;
        }
        if (rk.word("sources") == "rays" && rk.key("arrangement") != 0) {
            std::fprintf(err, "sources=rays is the comparison setting of the cut scenes: it does not apply to a "
                              "hand-written arrangement (arrangement=1)\n");
            return false;
        }
        if (rk.word("sources") != "split" && rk.word("sources") != "rays") {
            std::fprintf(err, "sources is split or rays\n");
            return false;
        }
        if (rk.word("read") == "lines" && rk.real("e") > 0.0 && rk.word("sources") != "rays") {
            // The classical lines read connects every source at an event and lets its lines read the field
            // in flight; with the lamp as the solve's initial value the field holds the sources' own light,
            // which would be counted twice. It is defined with the sources as rays.
            std::fprintf(
                err,
                "read=lines with e > 0 (the classical rule) needs sources=rays; e=0 is path tracing by the cells\n");
            return false;
        }
        if (rk.word("kind") != "formula" && rk.word("kind") != "lines") {
            std::fprintf(err, "kind is formula or lines\n");
            return false;
        }
        if (rk.word("front") != "host" && rk.word("front") != "device") {
            std::fprintf(err, "front is host or device\n");
            return false;
        }
        if (rk.word("front") == "device") {
            const long rays = rk.key("trays");
            if ((rk.word("table") != "host" && rk.word("table") != "device") || rays < 1 || (rays & (rays - 1)) != 0 ||
                rk.key("nk") != 0 || rk.key("arrangement") != 0 ||
                (rk.word("read") != "lookup" && rk.real("e") == 0.0)) {
                std::fprintf(err, "front=device needs a solved frame (read=lookup or e > 0), no nk or "
                                  "arrangement; table is host or device and trays a power of two\n");
                return false;
            }
        } else if (rk.given("table") || rk.given("trays") || rk.given("formula")) {
            std::fprintf(err, "the keys table, trays and formula have no effect with front=host\n");
            return false;
        }
        if (rk.word("formula") != "host") {
            if (rk.word("kind") != "formula") {
                std::fprintf(err, "the key formula has no effect with kind=lines\n");
                return false;
            }
            const std::string text = rk.word("formula");
            std::size_t at = 0;
            while (text != "device" && at <= text.size()) {
                const std::size_t comma = text.find(',', at);
                const std::string part = text.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
                if (part != "patches" && part != "tau" && part != "operator") {
                    std::fprintf(err,
                                 "formula is host, device, or a list of patches, tau, operator separated by commas\n");
                    return false;
                }
                if (comma == std::string::npos) {
                    break;
                }
                at = comma + 1;
            }
        }
        // A key with no effect in the chosen read is refused, not accepted and ignored.
        const bool lookup = read == "lookup";
        for (const char* dead :
             lookup ? std::vector<const char*>(std::begin(DEAD_WITH_LOOKUP), std::end(DEAD_WITH_LOOKUP))
                    : std::vector<const char*>(std::begin(DEAD_WITH_LINES), std::end(DEAD_WITH_LINES))) {
            if (rk.given(dead)) {
                std::fprintf(err, "the key %s has no effect with read=%s\n", dead, read.c_str());
                return false;
            }
        }
        return true;
    }

}  // namespace bolt::setup
