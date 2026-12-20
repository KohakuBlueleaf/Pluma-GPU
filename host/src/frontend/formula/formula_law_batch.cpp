#include "bolt/core/gpu_fast.hpp"
#include "formula_law_batch.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>

#include "bolt/core/numerics.hpp"
#include "bolt/unified/answer_kernel.hpp"

namespace bolt::detail {
    namespace {
        template <class Tables> bool has_surfaces(const Tables& t) {
            if constexpr (requires { t.surface; }) {
                return bool(t.surface);
            }
            return false;
        }

        law::Number number(Vec2 u) {
            const Real phi = 2.0 * PI * u.y;
            const Vec2 d = square_to_disc(u);
            const Real z = std::sqrt(std::max<Real>(0.0, 1.0 - d.x * d.x - d.y * d.y));
            return {u, std::cos(phi), std::sin(phi), {d.x, d.y, z}};
        }

        law::Tables make_laws(const AnswerTables& t, const Scene& scene, const std::vector<Piece>& pieces, Vec3 origin,
                              const FormulaCounts& counts, int landed) {
            law::Tables out;
            if (!t.covered || counts.l_u != law::lattice || pieces.size() != t.pieces.size()) {
                return out;
            }
            const bool surfaces = has_surfaces(t);
            if (!surfaces) {
                out.materials.resize(pieces.size());
            }
            bool rough = false, coat = false;
            for (std::size_t i = 0; i < pieces.size(); ++i) {
                const auto& pc = t.pieces[i];
                if ((pc.flags & AnswerTables::HOST_MEETING) || pc.lines < 0 || pc.lines >= law::max_lobes) {
                    continue;
                }
                const Material& m = scene.materials[pieces[i].material];
                const Triangle& tri = scene.triangles[pieces[i].triangle];
                if (!surfaces) {
                    if (m.base_texture >= 0 || m.normal.present() || m.coat.factor_texture >= 0 ||
                        m.coat.roughness_texture >= 0) {
                        continue;
                    }
                    auto& p = out.materials[i];
                    p.kind = m.gltf     ? law::MaterialData::ROUGH
                             : m.mirror ? law::MaterialData::MIRROR
                                        : law::MaterialData::LAMBERT;
                    p.rho = m.rho;
                    p.metallic = m.metallic;
                    p.roughness = m.roughness;
                    p.coated = m.coat.present();
                    p.factor = m.coat.factor;
                    p.coat_roughness = m.coat.roughness;
                    p.two_sided = tri.two_sided;
                    if (tri.smooth()) {
                        p.smooth = static_cast<int>(out.smooth.size());
                        auto& triangle = out.smooth.emplace_back();
                        for (int k = 0; k < 3; ++k) {
                            triangle.p[k] = tri.p[k];
                            triangle.normal[k] = tri.normal[k];
                        }
                    }
                }
                rough |= m.gltf;
                coat |= m.coat.present();
                const int width = 1 + (pc.lines + 1) * law::draws * (counts.direction_tent ? 4 : 1);
                out.row_items = std::max(out.row_items, width);
            }
            if (out.row_items == ANSWER_ITEMS) {
                return {};
            }
            for (Vec2 shift : {NUMBER_SHIFT, Vec2{Real(1) - NUMBER_SHIFT.x, Real(1) - NUMBER_SHIFT.y}}) {
                for (int k = 0; k < law::draws; ++k) {
                    out.numbers.push_back(number(lattice_numbers(k, law::lattice, shift)));
                }
            }
            out.numbers.push_back(number({0.3, 0.7}));
            out.numbers.push_back(number({0.8, 0.2}));
            out.numbers.push_back(number({0.5, 0.5}));
            law::View& v = out.config;
            if (rough || coat) {
                v.rough = rough_table_data();
                if (v.rough.nodes != law::nodes) {
                    return {};
                }
            }
            if (coat) {
                v.coat = coat_table_data();
            }
            const auto& n = numerics();
            v.origin = origin;
            v.alpha_min = n.rough_alpha_min;
            v.bend = n.shading_bend_cosine;
            v.raise_fraction = n.shading_raise_fraction;
            v.raise_height = n.shading_raise_height;
            v.float_atan = sizeof(Real) == 4 && law::uses_float_quadrants();
            v.tent = counts.direction_tent;
            v.product_landed = landed;
            return out;
        }

        struct Collect {
            static constexpr bool accounts = true;
            Response r;
            void branch(const law::Draw& d) {
                r.branches.push_back({d.direction, d.weight});
                r.branch_sum = r.branch_sum + d.weight;
            }
            void line(const law::Draw& d, bool narrow) {
                (narrow ? r.narrow : r.density).push_back({d.direction, d.weight});
            }
            void account(int line, const law::Account& a) {
                r.budget = r.budget + a.budget;
                r.loss = r.loss + a.loss;
                r.excess = r.excess + a.excess;
                r.shortfall = r.shortfall + a.shortfall;
                r.dropped = r.dropped + a.dropped;
                r.lobes.push_back({line, a.budget, a.raw_mean, a.stored, a.dropped, a.loss});
            }
        };

        bool same(Colour a, Colour b) {
            return law::bits(a.x) == law::bits(b.x) && law::bits(a.y) == law::bits(b.y) &&
                   law::bits(a.z) == law::bits(b.z);
        }
        bool same(const Response& a, const Response& b) {
            const auto lines = [](const auto& x, const auto& y) {
                if (x.size() != y.size()) {
                    return false;
                }
                for (std::size_t i = 0; i < x.size(); ++i) {
                    if (!same(x[i].direction, y[i].direction) || !same(x[i].weight, y[i].weight)) {
                        return false;
                    }
                }
                return true;
            };
            if (a.lobes.size() != b.lobes.size()) {
                return false;
            }
            for (std::size_t i = 0; i < a.lobes.size(); ++i) {
                const auto& x = a.lobes[i];
                const auto& y = b.lobes[i];
                if (x.line != y.line || x.has_reference != y.has_reference || !same(x.reference, y.reference) ||
                    !same(x.budget, y.budget) || !same(x.raw_mean, y.raw_mean) || !same(x.stored, y.stored) ||
                    !same(x.dropped, y.dropped) || !same(x.loss, y.loss)) {
                    return false;
                }
            }
            return lines(a.branches, b.branches) && lines(a.density, b.density) && lines(a.narrow, b.narrow) &&
                   a.all_known == b.all_known && same(a.budget, b.budget) && same(a.branch_sum, b.branch_sum) &&
                   same(a.loss, b.loss) && same(a.excess, b.excess) && same(a.shortfall, b.shortfall) &&
                   same(a.dropped, b.dropped);
        }
    }  // namespace

    void export_answer_laws(AnswerTables& t, const Scene& scene, const std::vector<Piece>& pieces, Vec3 origin,
                            const FormulaCounts& counts, int landed) {
        const char* enabled = gpu_setting("BOLT_ANSWER_LAW");
        if (!enabled || std::strcmp(enabled, "1") != 0 ||
            std::none_of(t.patches.begin(), t.patches.end(), [](const auto& p) { return !p.box && !p.uniform; })) {
            return;
        }
        t.laws = make_laws(t, scene, pieces, origin, counts, landed);
    }

    struct TauLaw::Impl {
        std::shared_ptr<const AnswerTables> base;
        law::Tables tables;
        answer_kernel::View view;
        bool check = false;
        std::atomic<long> checked{0}, mismatches{0};
    };

    TauLaw::TauLaw(const RayPart& rays, const Scene& scene, const std::vector<Piece>& pieces, Vec3 origin,
                   const FormulaCounts& counts, const LobeBudgetFn* lobe) {
        const char* mode = std::getenv("BOLT_LAW_TAU");
        if (!mode || (std::strcmp(mode, "1") != 0 && std::strcmp(mode, "check") != 0) || !rays.tables || !lobe ||
            !*lobe || counts.l_u != law::lattice || (counts.report && counts.fine_reference > 0)) {
            return;
        }
        auto data = std::make_shared<Impl>();
        {
            // A test tap can register a surface reference during export. Serialize
            // that registration if the caller makes several cells concurrently.
            static std::mutex lock;
            std::lock_guard<std::mutex> guard(lock);
            data->base = rays.tables();
        }
        if (!data->base) {
            return;
        }
        data->tables = make_laws(*data->base, scene, pieces, origin, counts, -1);
        if (data->tables.numbers.empty()) {
            return;
        }
        data->view = answer_kernel::host_view(*data->base);
        data->view.laws = data->tables.view();
        data->check = std::strcmp(mode, "check") == 0;
        impl_ = std::move(data);
    }

    Response TauLaw::response(const RayPart& rays, const Answer& ans, int lattice, int K, Vec3 axis, long* drawn,
                              std::uint32_t* narrow, const LobeBudgetFn* lobe, const Vec2* shift,
                              const LobeLatticeFn* joint) const {
        law::Event event{};
        const auto& h = ans.handle;
        if (!impl_ || h.collision || ans.lines < 0 || ans.lines >= law::max_lobes ||
            ans.visibility.key >= impl_->base->pieces.size() ||
            !answer_kernel::law_event(impl_->view, static_cast<int>(ans.visibility.key), h.word.data(), event)) {
            return respond_by_scale(rays, h, ans.lines, lattice, K, axis, drawn, narrow, nullptr, lobe, shift, joint);
        }
        Collect collect;
        const auto split =
            law::respond_by_scale(impl_->view.laws, event, ans.lines, K, axis, shift != nullptr, collect);
        if (drawn) {
            *drawn += split.drawn;
        }
        *narrow = split.narrow;
        if (impl_->check) {
            long n = 0;
            std::uint32_t bits = 0;
            const auto expected =
                respond_by_scale(rays, h, ans.lines, lattice, K, axis, &n, &bits, nullptr, lobe, shift, joint);
            ++impl_->checked;
            if (n != split.drawn || bits != split.narrow || !same(expected, collect.r)) {
                ++impl_->mismatches;
            }
        }
        return std::move(collect.r);
    }

    void TauLaw::verify() const {
        if (!impl_ || !impl_->check || !impl_->checked) {
            return;
        }
        std::fprintf(stderr, "LAW_TAU checked %ld mismatch %ld\n", impl_->checked.load(), impl_->mismatches.load());
        if (impl_->mismatches) {
            throw std::runtime_error("material law differs from the triangle callbacks");
        }
    }
}  // namespace bolt::detail
