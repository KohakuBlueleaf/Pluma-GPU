// The ray part of a unified cell (docs/implementation.md 5.1): what the operator does
// to one line, as four callables. Everything here is in the cell's own frame. Every
// weight, value and radiance an answer gives is proportional to the weight of the line
// it answers (the operator is linear); channels are independent.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <span>
#include <vector>

#include "bolt/unified/field_part.hpp"
#include "bolt/unified/line_meeting.hpp"

namespace bolt {

    struct AnswerTables;

    // The cell's own record of an event: opaque to the back end, which copies it and
    // gives it back to the same cell.
    struct Handle {
        std::array<std::uint64_t, 4> word{};
        // Three typed fields beside the words, for a cell whose record holds more than the
        // words say (the back end copies them with the words and reads none): `lines`, the
        // number of lines of the cell's own law at the event when the answer gives fewer
        // (an event whose density part the cell writes as a row keeps the law's number, so
        // that `line` tells its branches from the density part), -1 where the cell sets none;
        // `collision`, that the record is a collision in a medium, not a surface event (the
        // words then hold its point and the direction of the line that met it); `carried`, the
        // weight the line carried into the event per unit weight it had when it was answered
        // (what the cell's content did to it on the way, a medium's passage), which the lines
        // `line` gives from the event carry, 1 where the cell sets none.
        int lines = -1;
        bool collision = false;
        Real carried = 1.0;
        // The split of the response BY SCALE (5.5): `narrow` the bits (by the law's line index) of
        // the density lines whose lobe is narrower than what the field holds, which the answer
        // gives as the lines of their regular lattice, and `shift` the shift of that lattice
        // (two numbers of [0, 1), from the line's own key). 0 where the cell sets none.
        std::uint32_t narrow = 0;
        Vec2 shift{};
        // How many of the answer's lines are the lines of such lattices: the LAST `lattice` of
        // them, each an equal share of its lobe. A walk that already follows one line of a
        // lattice (or a walk by lines alone) need not follow them all again at every later event
        // (their count would grow with the chain's depth): it may follow ONE of them, drawn by its
        // own key, with `lattice` times its weight (the same expectation). 0: none.
        int lattice = 0;
    };

    // A line that the cell is asked about.
    struct Line {
        // How it starts: enters through a face, starts inside the region, or leaves an
        // event of this cell.
        enum class Start { ENTER, INSIDE, LEAVE };
        // What the line carries: LIGHT (from a source) or RADIANCE (from the camera:
        // importance). It decides what the row of an event is (Receiver).
        enum class Carries { LIGHT, RADIANCE };
        // The `channel` of a line that carries all three channels.
        static constexpr int ALL_CHANNELS = -1;

        Start start = Start::ENTER;
        Carries carries = Carries::LIGHT;
        // ENTER: the face (index into the geometry's faces) and the point's face
        // coordinates (s, t).
        int face = -1;
        Vec2 st;
        // INSIDE: the start point.
        Vec3 origin{};
        // LEAVE: the event it leaves.
        Handle handle;
        // Its unit direction (ENTER: into the cell).
        Vec3 direction{};
        // The weight it carries, a channel each.
        Colour weight{1.0, 1.0, 1.0};
        // The one channel it carries (0 to 2), or ALL_CHANNELS; the weights of the
        // others are 0 then.
        int channel = ALL_CHANNELS;
        // The key of the numbers the cell may draw for this line (determinism, 0.6).
        std::uint64_t key = 0;
        // The walk uses the row this answer writes (true), or it is a walk by lines alone that
        // discards the row and follows `line(handle, n, u)` for the part the row stands for
        // (false). A cell whose row stands for something a line does at random (a medium's
        // collisions) answers with no draw when the row is used (its expectation is the row) and
        // gives by lines what the row would have said when it is not.
        bool rows = true;
        // THE BEAM OF THE LINE: the cross-section the line stands for at its START in this cell, a
        // parallelogram perpendicular to the direction and centred on the line, by its two EDGE
        // vectors `beam_u`, `beam_v` (the corners are the start's place plus or minus half of each),
        // and the change of the two edges per unit length along the line (`beam_growth_*`: zero for a
        // parallel pencil; a cone pencil's cell grows with the distance from its apex), so that at the
        // distance t the edges are `beam_u + t beam_growth_u` and `beam_v + t beam_growth_v`. All zero:
        // the line has no footprint (a point line). Filled by the lamp side for the first events of
        // the lamp end's pencils and lattices; read by a cell that spreads the light a line carries
        // over the area its beam covers (the formula kind's deposit).
        Vec3 beam_u{}, beam_v{};
        Vec3 beam_growth_u{}, beam_growth_v{};
#if defined(BOLT_CUDA_KEPT) || defined(BOLT_READ_GEOMETRY)
        // Valid only for this exact answer call on a cell exporting trace_geometry.
        const LineMeeting* meeting = nullptr;
#endif
        // Optional visibility key proposed for this entry only. Never proof of a first hit.
        std::optional<std::uint64_t> visibility_hint = std::nullopt;
    };

    // Where a cell writes the row of an event: its weights on its own unknowns, any
    // number of times, also none. The row is defined by what the line carries. A line
    // carrying LIGHT: the cell writes where that light goes in the field, weights on
    // its OUT-entries or private unknowns (the lamp side's receiver adds flux x weight
    // to the right-hand side): the column of the event in the cell's operator. A line
    // carrying RADIANCE: the cell writes what the event reads, weights on its
    // IN-entries, private unknowns or the unknowns of named products (the camera's
    // receiver adds weight x solution to the pixel): the row of the event. The two are
    // the column and the row of the same block.
    // A wide response in cell coordinates, before quantising into local squares.
    struct WideTerm {
        Vec3 direction{};
        Colour weight{};
        int cosine_slot = -1;  // Optional formula tent cache index.
    };
    struct ProjectedRead {
        Colour arriving{}, leaving{};
        long products = 0, response_terms = 0;
    };
    struct DirectionalProjection {
        using Query = std::function<bool(int, Vec3, Vec3, std::span<const WideTerm>, ProjectedRead&)>;
        Query query;
        long long products = 0, bytes = 0, nodes = 0;
        // Export only: what `query` holds (the cell's charts), read by xport::Access.
        std::shared_ptr<const void> data;
    };

    class Receiver {
    public:
        virtual ~Receiver() = default;
        virtual void add(const Unknown& unknown, Colour weight) = 0;
        // A sequence of add calls in one set, in exactly this order. A receiver can process
        // a whole interpolation stencil with one virtual call, keeping each item separate.
        virtual void add_scaled(SetId set, const std::vector<std::pair<int, Real>>& states, Colour weight) {
            for (const auto& [index, scale] : states) {
                add({set, index}, scale * weight);
            }
        }
        // For a line carrying LIGHT, beside a row's weight (which is AFTER the response): the light
        // that ARRIVES at the unknown the row is written on, BEFORE the response (the row's weight
        // without the albedo or the kernel's reflectance), on the same unknown with the same share of
        // the line's light as the row has. A cell that has a read of the arrival at its unknowns calls
        // it beside `add`; a receiver that does not record the arrival ignores it (the default body
        // is empty). A row on a state whose arrival is by direction (a side of squares, written after
        // the law) has no incident light.
        virtual void add_incident(const Unknown&, Colour) {}
        // A prepared, read-only observation replaces the unsmoothed directional
        // row only if complete. Not available to deposition or ordinary lookups.
        virtual bool project(int, Vec3, Vec3, Colour, std::span<const WideTerm>) { return false; }
    };

    // What a line met that no stage computes light with (the point, the normals, the
    // side, a key): for visibility and for the cells that lend triangles.
    struct Visibility {
        Vec3 point{};
        // The geometric and the shading normal on the side the line met.
        Vec3 geometric_normal{}, shading_normal{};
        // +1 the front side met, -1 the back side.
        int side = 1;
        // The cell's key of what was met (a triangle, a piece).
        std::uint64_t key = 0;
    };

    // Straight PASS and straight-through event draws return the incoming
    // Line::direction itself in cell coordinates (including through handles).
    // Never infer continuity from proximity after a world-space round trip.
    inline bool continues_straight(const Line& in, Vec3 out) {
        return in.direction.x == out.x && in.direction.y == out.y && in.direction.z == out.z;
    }

    // The answer to a line: one of four kinds, each with the distance along the line at
    // which it happens.
    struct Answer {
        enum class Kind { PASS, EVENT, EMIT, ENDED };
        Kind kind = Kind::ENDED;
        // The distance from the line's start (a unit direction, so a length of the
        // cell's frame).
        Real distance = 0.0;

        // PASS (leaves through a face): the face, the point (cell frame) and its face
        // coordinates, the direction it leaves along, the weight it leaves with.
        int face = -1;
        Vec2 st;
        Vec3 point{};
        Vec3 direction{};
        Colour weight{};

        // EVENT: the cell's handle; the number n of lines the ray part gives from it
        // (also none); the value it may carry; the visibility record. Its row went to
        // the receiver.
        Handle handle;
        int lines = 0;
        std::optional<Colour> value;
        Visibility visibility;
        // The number of the FIRST items of the row the answer wrote that stand for the segment the line
        // crossed before the event (a medium's in-scatter along it: formulation 9.5, "the read"), the rest
        // being the event's own. The read takes them at every event, also at one the weight is pushed
        // through; the answers of the other kinds (PASS, EMIT, ENDED) have only such items. 0: none.
        int segment_row_items = 0;
        // A receiver certificate about this row only. The arrival weight already
        // includes the point albedo (possibly textured) and path throughput.
        bool flight_diffuse_row = false;
        int flight_chart = -1;  // opaque connected surface, side and material
        // A complete directional row: arriving field times the local kernel
        // plus projected landed radiance (already responded). No sharp slots.
        bool flight_directional_row = false;
        // This clean first event (its handle, its visibility and its row) does not depend on the line's key: asked
        // again from the same start with another key the cell gives the same event and the same row. Set only by a
        // cell that has shown it, for an event with no value, no line, no lattice of narrow lobes and no medium;
        // never implied by a PASS.
        bool repeatable_event = false;

        // EMIT (met an emitter): the radiance toward the line (already times the line's
        // weight), the point on the emitter (in `point`), the cosine of the emitter's
        // normal with the line, the density with which the source would have drawn the
        // point (in the source's measure, source.hpp).
        Colour radiance{};
        Real cosine = 0.0;
        Real density = 0.0;

        // ENDED by a WORK BUDGET (not by an absorbing surface): the weight the line still
        // carried when the cell stopped it, a channel each (the answer's own end: all of the
        // weight that arrived). Zero for every other end. A stage books it in its own ledger entry
        // `unresolved` (flux: neither absorbed nor lost) and counts the line (a line ended by the
        // budget); a stage that does not know the entry takes it as absorbed.
        Colour unresolved{};

        // FINE CONTENT (any kind of answer; 0 and false for every cell with none): the line's path
        // up to this answer was decided by content finer than any entry of the cell, a surface
        // that has both outcomes inside one entry's piece (an alpha-tested surface: the line went
        // through a hole, or met the board). `passes`: the surfaces of that kind the line crossed
        // by the outcome that does not stop it, since the last answer; `blocked`: this answer is
        // the other outcome, the event of such a surface. The framework counts them over a piece's
        // lines (build_field.hpp, in_fine): a bias the lines of a histogram cannot resolve.
        struct Fine {
            int passes = 0;
            bool blocked = false;
        } fine;
    };

    // The fields of a repeatable EVENT answer that a read uses, kept in the size they need (an answer is 248 bytes)
    // for a read that asks the same event again. An event answer has every other field at its default: no face,
    // direction or weight (PASS), no value, no line, no row items, no radiance, no unresolved weight.
    struct RepeatedEvent {
        Real distance = 0.0;
        Vec3 point{};
        Handle handle;
        Visibility visibility;
        int flight_chart = -1;
        bool diffuse_row = false, directional_row = false;
        Answer::Fine fine;

        static RepeatedEvent of(const Answer& a) {
            return {a.distance,
                    a.point,
                    a.handle,
                    a.visibility,
                    a.flight_chart,
                    a.flight_diffuse_row,
                    a.flight_directional_row,
                    a.fine};
        }
        Answer answer() const {
            Answer a;
            a.kind = Answer::Kind::EVENT;
            a.distance = distance;
            a.point = point;
            a.handle = handle;
            a.visibility = visibility;
            a.flight_chart = flight_chart;
            a.flight_diffuse_row = diffuse_row;
            a.flight_directional_row = directional_row;
            a.repeatable_event = true;
            a.fine = fine;
            return a;
        }
    };

    // The i-th line from an event: its direction, its weight and the density with which
    // the direction was drawn (solid angle). i = lines is the field part drawn as one
    // line by the cell's own law. The weight is per unit weight arriving at the event
    // (the caller multiplies by the arriving line's weight).
    struct LineDraw {
        // The point the line starts from (the event's point, or another point of the
        // cell: where a glass sphere's chain leaves it); a LEAVE line gets it as its
        // `origin`.
        Vec3 origin{};
        Vec3 direction{};
        Colour weight{};
        Real density = 0.0;
    };

    // A straight segment of the cell's frame: from `origin` along the unit `direction`
    // for `length` (infinite for a ray to infinity). When it leaves the cell, `face`
    // and `st` say through which face and where (face -1: it does not).
    struct LineSegment {
        Vec3 origin{};
        Vec3 direction{};
        Real length = std::numeric_limits<Real>::infinity();
        int face = -1;
        Vec2 st;
    };

    // What a connection from an event goes toward: a direction (unit) or a point.
    struct Toward {
        bool is_point = false;
        Vec3 where{};
    };

    // The cell's response at an event toward a direction or a point.
    struct KernelValue {
        // The value of the response (cosine included), a channel each.
        Colour value{};
        // The density with which the cell's own law would have drawn that direction
        // (solid angle).
        Real density = 0.0;
        // The whole connection's segment from the event, in the cell's frame (to the
        // target point, infinite for a direction), with the face and place where it
        // leaves the cell.
        LineSegment leaving;
    };

    // The field-law line of an event, as a density over directions (docs/implementation.md 7.1,
    // the read's gather): `value` is the density with which the line draws a direction (per unit
    // solid angle) times the weight the line carries there, a channel each, per unit weight of the
    // arriving line, so that `value` x dOmega summed over the directions is the mass the field-law
    // line stands for. `known` is false where the cell cannot say (the answer is then not a
    // density the read may use; the read takes the cell's lines instead: no refusal).
    struct LawDensity {
        bool known = false;
        Colour value{};
    };

    // One of the leaving lines of a private unknown (RayPart::leaving): where it starts (a
    // point of the unknown's support, cell frame), its unit direction, its weight per unit of
    // the unknown, and the record with which the cell answers it as a LEAVE line from that
    // point (Line::Start::LEAVE with this handle and origin).
    struct LeavingDraw {
        Vec3 origin{};
        Vec3 direction{};
        Colour weight{};
        Handle handle;
        // Additional traversals used to construct this draw, including failed attempts.
        int geometry_probes = 0;
    };

    // The boxes of a medium as gather nodes (formulation 9.5, 9.3.1): by box its centre (the cell's frame) and the
    // index of its arriving state in the cell's product `arrival_field` (the unknown the rows of the box's in-scatter
    // name); `isotropic` the phase function is isotropic, one state a box, holding the MEAN incident radiance (the
    // read stores it by a gather at the centre); `albedo` the medium's. Empty: the cell holds no medium.
    struct MediumBoxes {
        std::vector<Vec3> centre;
        std::vector<int> first;
        // By box the number of its arriving states (1 for an isotropic phase function, else the squares of the
        // sphere): the unknowns `first[b]` ... `first[b] + states[b] - 1` of the product are the box's.
        std::vector<int> states;
        bool isotropic = false;
        Colour albedo{};
    };

    // A bound of the density of one public ray slot's law (RayPart::line_density_bound).
    struct LineDensityBound {
        // An upper bound, over every direction, of the density `line_kernel(handle, i, .)` returns: per unit
        // solid angle, the whole continuous law's with the law's own mixing probabilities; not a value, not
        // the probability of a stored direction, not divided by the slots.
        Real upper = 0.0;
        // How many public slots of this event hold that one complete lobe: 1 for a slot of its own, L for
        // the L slots a lobe was expanded into (each holds 1/L of it). The slots of one lobe give the same
        // bound and the same count.
        int slots = 0;
    };

    // A non-owning call into the immutable RayPart of a bound scene. Resolve the
    // concrete closure once per pass, after all copies and callback overrides.
    // An unregistered or replaced callback keeps the ordinary std::function path.
    enum class RayUse { GENERAL, KEPT };
    template <class Signature> struct RayCall;
    template <class R, class... Args> struct RayCall<R(Args...)> {
        const void* object = nullptr;
        R (*invoke)(const void*, Args...) = nullptr;

        explicit operator bool() const { return object != nullptr; }
        R operator()(Args... args) const { return invoke(object, args...); }

        template <class F> static RayCall bind(const std::function<R(Args...)>& fn) {
            return {fn.template target<F>(), [](const void* target, Args... args) {
                        const auto& f = *static_cast<const F*>(target);
                        if constexpr (std::is_invocable_v<const F&, Args..., RayUse>) {
                            return f(args..., RayUse::KEPT);
                        }
                        return f(args...);
                    }};
        }
    };

    struct RayWalk {
        RayCall<Answer(const Line&, Receiver&)> answer;
        RayCall<LineDraw(const Handle&, int, Vec2)> line;
        RayCall<LeavingDraw(const Unknown&, int, int, Vec2)> leaving;
    };

    struct RayPart {
        // The line's first event (or its leaving the cell, or its end), the row of an
        // event written to the receiver.
        std::function<Answer(const Line&, Receiver&)> answer;
        // The i-th line from an event (u two numbers in [0, 1)).
        std::function<LineDraw(const Handle&, int i, Vec2 u)> line;
        // The response at an event toward a direction or a point.
        std::function<KernelValue(const Handle&, const Toward&)> kernel;
        // The transmittance of a straight segment, a channel each: the segment is the
        // WHOLE connection (from the event to its target, in this cell's frame, with
        // where it leaves the cell), however far outside the cell it starts or ends,
        // and the cell takes only what its own content does to the part of it that lies
        // in the cell.
        std::function<Colour(const LineSegment&)> transmit;
        // FIELD IN, RAYS OUT (the definition: every exit of a cell is field and rays at once):
        // the i-th of n leaving lines of a private unknown (u two numbers in [0, 1)): the light
        // that unknown holds (a patch side's leaving light, a medium box's scattered light),
        // started as lines of the cell's own measure, the measure its tables were made with:
        // the n weights sum to what one unit of the unknown sends out, a channel each (its
        // column of the cell's tables: arriving states, out-entries and sink together). The
        // back end follows such a line as any LEAVE line; the part that leaves the cell is the
        // ray form of the unknown's exit. A cell that has private unknowns and leaves this
        // empty exits by its tables alone (field out only): legal, and said in its declaration.
        std::function<LeavingDraw(const Unknown& unknown, int i, int n, Vec2 u)> leaving;

        // The density of the event's field-law line (the line `line(handle, n, u)` with n the
        // number of lines the answer gave) toward a unit direction (the cell's frame): the
        // question the gather of the read puts at an integrating event. Empty: the cell cannot say.
        std::function<LawDensity(const Handle&, Vec3)> density;

        // A medium's boxes (see MediumBoxes), and the handle of a collision at a point (the cell's frame) of a line
        // along a direction: what a gather at a box asks of the cell (the kernel toward a source). Empty: no medium.
        std::function<MediumBoxes()> medium_boxes;
        std::function<Handle(Vec3, Vec3)> collision_handle;
        // The medium's in-scatter along a straight segment (the cell's frame: origin, unit direction, length) as the
        // row an answer would write for a line of weight `weight` that crosses it (the weights of the arriving states
        // of the boxes crossed, the phase function toward the line included). Empty: no medium.
        std::function<void(Vec3, Vec3, Real, Colour, Receiver&)> medium_row;

        // The continuous response represented by public ray slot i (0 <= i < answer.lines)
        // toward a point or direction in the cell frame. Empty or nullopt: this entire
        // slot is not connectible, independent of Toward. A supported slot returns a
        // value even outside its support. Same segment convention as kernel.
        // value includes this slot's share, cosine and attenuation as in line;
        // density is the underlying law's solid-angle PDF, not a stored draw weight
        // or the probability mass of a quadrature node.
        std::function<std::optional<KernelValue>(const Handle&, int i, const Toward&)> line_kernel;
        // Optional, beside line_kernel: a conservative bound of slot i's density (LineDensityBound), fixed by
        // (handle, i) alone: never by a direction asked nor by what a line met. Empty or nullopt: the cell
        // proves none and nothing is assumed. Rounded to the safe side (never below the true supremum) in
        // either real type.
        std::function<std::optional<LineDensityBound>(const Handle&, int i)> line_density_bound;

        // Only a binder is copied with a cell. The returned views are valid for
        // the lifetime of its unchanged callbacks.
        RayWalk (*walk_calls)(const RayPart&) = nullptr;
        template <class A, class L, class D = std::nullptr_t> void set_walk(A a, L l, D d = nullptr) {
            answer = std::move(a);
            line = std::move(l);
            leaving = std::move(d);
            walk_calls = [](const RayPart& rays) {
                RayWalk walk;
                walk.answer = decltype(walk.answer)::template bind<A>(rays.answer);
                walk.line = decltype(walk.line)::template bind<L>(rays.line);
                if constexpr (!std::is_same_v<D, std::nullptr_t>) {
                    walk.leaving = decltype(walk.leaving)::template bind<D>(rays.leaving);
                }
                return walk;
            };
        }
        // Optional: the tables of `answer` in plain data, for a batch of answers on the host or a device
        // (answer_batch.hpp), made when called (after the cell's field form is expressed). Empty or null: none.
        std::function<std::shared_ptr<const AnswerTables>()> tables;

        // A cell with no ray part is legal (it has no edges): `answer` is empty then.
#if defined(BOLT_CUDA_KEPT) || defined(BOLT_READ_GEOMETRY)
        std::function<void(TraceReceiver&)> trace_geometry;
        // Decoded only by the cell. A negative value starts inside (no skipped plane).
        int (*trace_start)(const Handle&) = nullptr;
#endif
        bool present() const { return static_cast<bool>(answer); }
    };

}  // namespace bolt
