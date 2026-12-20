#include "formula_law.hpp"

#include <algorithm>
#include <array>

#include "bolt/core/squares.hpp"

namespace bolt {

    namespace detail {

        namespace {


            bool positive(Colour c) {
                return c.x > 0.0 || c.y > 0.0 || c.z > 0.0;
            }

            // The projected solid angle of a lobe from the draws of its lattice (narrow_lines): the
            // reciprocal of the mean density times the density-weighted mean cosine to `axis` (the
            // magnitude: a lobe that leaves to the other side of the surface, a transmission, is
            // projected on the same axis); 0 where no draw has a density (a lobe the law does not put
            // anywhere: not narrow). The cosine's sign is no part of it: with the sign, the draws of a
            // transmission lobe had cosine 0 and the lobe was wide, unless the law's branch (keyed by
            // the event's piece) put a reflected draw in the lattice, which made it narrow: the same
            // law and direction were narrow on one triangle of a quad and wide on the other.
            Real lobe_projected_angle(const std::vector<LineDraw>& draws, Vec3 axis) {
                Real sum = 0.0, weighted_cosine = 0.0;
                int count = 0;
                const bool along = dot(axis, axis) > 0.0;
                for (const LineDraw& d : draws) {
                    if (!(d.density > 0.0)) {
                        continue;
                    }
                    sum += d.density;
                    weighted_cosine += d.density * (along ? std::abs(dot(d.direction, axis)) : Real(1.0));
                    ++count;
                }
                if (count == 0 || !(sum > 0.0)) {
                    return 0.0;
                }
                const Real solid_angle = static_cast<Real>(count) / sum;
                return solid_angle * (weighted_cosine / sum);
            }

            // What a lobe's lattice of draws is stored with (formula_law.hpp, THE BUDGETS).
            struct LobeAccount {
                bool known = false;
                Colour budget{}, loss{}, excess{}, shortfall{}, dropped{}, raw_mean{}, stored{};
                Colour reference{};
                bool has_reference = false;
            };

            thread_local int fine_points = 0;

            void scale_weights(const std::vector<LineDraw>& draws, Colour budget, Colour total, LobeAccount* account,
                               std::vector<Colour>& stored);

            std::vector<Colour> stored_weights(const std::vector<LineDraw>& draws, const LobeBudgetFn* lobe,
                                               const Handle& handle, int line, int lattice, Vec2 shift,
                                               LobeAccount* account, LatticeScratch* scratch = nullptr) {
                const std::size_t count = draws.size();
                std::vector<Colour> stored;
                if (scratch) {
                    stored.swap(scratch->stored);
                }
                stored.resize(count);
                Colour budget{}, total{};
                bool known = false;
                std::vector<Colour> local_raw;
                auto& raw = scratch ? scratch->raw : local_raw;
                raw.clear();
                if (lobe != nullptr && *lobe) {
                    std::vector<Vec2> local_numbers;
                    auto& numbers = scratch ? scratch->numbers : local_numbers;
                    numbers.resize(count);
                    for (std::size_t k = 0; k < count; ++k) {
                        numbers[k] = lattice_numbers(static_cast<int>(k), lattice, shift);
                    }
                    // The budget and the raw weights of the whole lattice in one call: the budget depends
                    // on the material and the arrival only.
                    Colour reference{};
                    known = (*lobe)(handle, line, numbers, &budget, &raw, fine_points > 0 ? &reference : nullptr,
                                    fine_points) &&
                            raw.size() == count;
                    if (known && fine_points > 0 && reference.x >= 0.0 && reference.y >= 0.0 && reference.z >= 0.0) {
                        account->reference = reference;
                        account->has_reference = true;
                    }
                    if (known) {
                        for (std::size_t k = 0; k < count; ++k) {
                            total = total + raw[k];
                        }
                    }
                }
                if (!known) {
                    const Real each = 1.0 / static_cast<Real>(count);
                    for (std::size_t k = 0; k < count; ++k) {
                        stored[k] = each * draws[k].weight;
                    }
                    return stored;
                }
                scale_weights(draws, budget, total, account, stored);
                return stored;
            }

            void scale_weights(const std::vector<LineDraw>& draws, Colour budget, Colour total, LobeAccount* account,
                               std::vector<Colour>& stored) {
                const std::size_t count = draws.size();
                account->known = true;
                account->budget = budget;
                const Real n = static_cast<Real>(count);
                const Real a[3] = {budget.x, budget.y, budget.z}, t[3] = {total.x, total.y, total.z};
                Real loss[3] = {0.0, 0.0, 0.0}, excess[3] = {0.0, 0.0, 0.0}, shortfall[3] = {0.0, 0.0, 0.0};
                Real scale[3] = {0.0, 0.0, 0.0}, dropped[3] = {0.0, 0.0, 0.0};
                Colour kept{};
                for (std::size_t k = 0; k < count; ++k) {
                    kept = kept + draws[k].weight;
                }
                const Real w_total[3] = {kept.x, kept.y, kept.z};
                for (int c = 0; c < 3; ++c) {
                    const Real mean_raw = t[c] / n;
                    excess[c] = std::max<Real>(0.0, mean_raw - a[c]);
                    shortfall[c] = std::max<Real>(0.0, a[c] - mean_raw);
                    if (a[c] > 0.0) {
                        if (t[c] > 0.0) {
                            scale[c] = a[c] / t[c];
                            // The draws the law drops (a direction the shading normal puts on the other
                            // side of the geometric surface) keep their share of the sum: it is flux the
                            // law absorbs.
                            dropped[c] = std::max<Real>(0.0, a[c] * (1.0 - w_total[c] / t[c]));
                        } else {
                            loss[c] = a[c];  // a budget no draw can carry: nothing on an arbitrary direction
                        }
                    }
                }
                for (std::size_t k = 0; k < count; ++k) {
                    stored[k] = Colour{draws[k].weight.x * scale[0], draws[k].weight.y * scale[1],
                                       draws[k].weight.z * scale[2]};
                }
                account->raw_mean = Colour{t[0] / n, t[1] / n, t[2] / n};
                Colour sum_stored{};
                for (std::size_t k = 0; k < count; ++k) {
                    sum_stored = sum_stored + stored[k];
                }
                account->stored = sum_stored;
                account->loss = Colour{loss[0], loss[1], loss[2]};
                account->dropped = Colour{dropped[0], dropped[1], dropped[2]};
                account->excess = Colour{excess[0], excess[1], excess[2]};
                account->shortfall = Colour{shortfall[0], shortfall[1], shortfall[2]};
            }

            // Evaluate the line and its pre-drop weight together, once per lattice slot.
            // Keep arbitrary sizes and fine reference quadrature on the general path.
            void draw_lattice(const RayPart& rays, const LobeBudgetFn* lobe, const LobeLatticeFn* joint,
                              const Handle& handle, int line, int lattice, Vec2 shift, LobeAccount* account,
                              std::vector<LineDraw>& draws, std::vector<Colour>& stored) {
                const std::size_t n = draws.size();
                if (joint && lobe && fine_points == 0 && n <= 16) {
                    std::array<Vec2, 16> numbers;
                    std::array<Colour, 16> raw;
                    for (std::size_t k = 0; k < n; ++k) {
                        numbers[k] = lattice_numbers(static_cast<int>(k), lattice, shift);
                    }
                    Colour budget{};
                    if ((*joint)(handle, line, std::span(numbers).first(n), draws, &budget, std::span(raw).first(n))) {
                        Colour total{};
                        for (std::size_t k = 0; k < n; ++k) {
                            total = total + raw[k];
                        }
                        stored.resize(n);
                        scale_weights(draws, budget, total, account, stored);
                        return;
                    }
                }
                for (std::size_t k = 0; k < n; ++k) {
                    draws[k] = rays.line(handle, line, lattice_numbers(static_cast<int>(k), lattice, shift));
                }
                stored = stored_weights(draws, lobe, handle, line, lattice, shift, account);
            }

        }  // namespace

        LawSplit split_law(const RayPart& rays, const Handle& handle, int lines, long* drawn) {
            LawSplit split;
            split_into(rays, handle, lines, split, drawn);
            return split;
        }

        void split_into(const RayPart& rays, const Handle& handle, int lines, LawSplit& split, long* drawn,
                        const RayWalk* direct) {
            split.branches.clear();
            split.density.clear();
            if (drawn != nullptr) {
                *drawn += 2 * static_cast<long>(lines);
            }
            for (int i = 0; i < lines; ++i) {
                const LineDraw a = law_draw(rays, direct, handle, i, {0.3, 0.7});
                const LineDraw b = law_draw(rays, direct, handle, i, {0.8, 0.2});
                if (a.direction.x == b.direction.x && a.direction.y == b.direction.y &&
                    a.direction.z == b.direction.z) {
                    split.branches.push_back(i);
                } else {
                    split.density.push_back(i);
                }
            }
            split.density.push_back(lines);
        }

        std::uint32_t narrow_lines(const RayPart& rays, const Handle& handle, const LawSplit& split, int lattice, int K,
                                   Vec3 axis, long* drawn) {
            std::uint32_t mask = 0;
            const Real square = PI / static_cast<Real>(K * K);
            std::vector<LineDraw> draws(static_cast<std::size_t>(lattice) * lattice);
            for (const int i : split.density) {
                for (int k = 0; k < lattice * lattice; ++k) {
                    draws[static_cast<std::size_t>(k)] =
                        rays.line(handle, i, lattice_numbers(k, lattice, NUMBER_SHIFT));
                }
                if (drawn != nullptr) {
                    *drawn += static_cast<long>(lattice) * lattice;
                }
                const Real projected = lobe_projected_angle(draws, axis);
                // (a bit mask holds 32 lines: a line of a higher index is wide, however narrow; the
                // law's events have a handful of lines)
                if (projected > 0.0 && projected < square && i < 32) {
                    mask |= std::uint32_t(1) << i;
                }
            }
            return mask;
        }

        Vec2 lattice_numbers(int k, int lattice, Vec2 shift) {
            const int a = k % lattice, b = k / lattice;
            return {(a + shift.x) / lattice, (b + shift.y) / lattice};
        }

        void set_fine_reference(int points) {
            fine_points = points;
        }

        Response respond(const RayPart& rays, const Handle& handle, int lines, int lattice, long* drawn,
                         std::uint32_t narrow, const LobeBudgetFn* lobe) {
            const LawSplit split = split_law(rays, handle, lines, drawn);
            Response r;
            if (drawn != nullptr) {
                *drawn += static_cast<long>(split.branches.size()) +
                          static_cast<long>(split.density.size()) * lattice * lattice;
            }
            for (const int i : split.branches) {
                const LineDraw d = rays.line(handle, i, {0.5, 0.5});
                if (positive(d.weight)) {
                    r.branches.push_back({d.direction, d.weight});
                    r.branch_sum = r.branch_sum + d.weight;
                }
            }
            std::vector<LineDraw> draws(static_cast<std::size_t>(lattice) * lattice);
            for (const int i : split.density) {
                const bool is_narrow = i < 32 && ((narrow >> i) & 1u) != 0;
                for (int k = 0; k < lattice * lattice; ++k) {
                    draws[static_cast<std::size_t>(k)] =
                        rays.line(handle, i, lattice_numbers(k, lattice, NUMBER_SHIFT));
                }
                LobeAccount account;
                const std::vector<Colour> stored =
                    stored_weights(draws, lobe, handle, i, lattice, NUMBER_SHIFT, &account);
                if (account.known) {
                    r.budget = r.budget + account.budget;
                    r.loss = r.loss + account.loss;
                    r.excess = r.excess + account.excess;
                    r.shortfall = r.shortfall + account.shortfall;
                    r.dropped = r.dropped + account.dropped;
                } else {
                    r.all_known = false;
                }
                for (int k = 0; k < lattice * lattice; ++k) {
                    if (positive(stored[static_cast<std::size_t>(k)])) {
                        (is_narrow ? r.narrow : r.density)
                            .push_back(
                                {draws[static_cast<std::size_t>(k)].direction, stored[static_cast<std::size_t>(k)]});
                    }
                }
            }
            return r;
        }

        Response respond_by_scale(const RayPart& rays, const Handle& handle, int lines, int lattice, int K, Vec3 axis,
                                  long* drawn, std::uint32_t* narrow, int* narrow_count, const LobeBudgetFn* lobe,
                                  const Vec2* shift_given, const LobeLatticeFn* joint, WalkResponse* walk,
                                  const RayWalk* direct, bool narrow_weights) {
            LawSplit local_split;
            auto& split = walk ? walk->split : local_split;
            split_into(rays, handle, lines, split, drawn, direct);
            const Vec2 shift = shift_given != nullptr ? *shift_given : NUMBER_SHIFT;
            Response r;
            r.branch_slots = static_cast<int>(split.branches.size());
            if (joint) {
                r.lobes.reserve(split.density.size());
                r.density.reserve(split.density.size() * lattice * lattice);
            }
            if (drawn != nullptr) {
                *drawn += static_cast<long>(split.branches.size()) +
                          static_cast<long>(split.density.size()) * lattice * lattice;
            }
            // The kept LIGHT answer consumes only the wide density rows and
            // the split. The shifted narrow lattice is drawn later by line().
            if (walk) {
                r.density.swap(walk->density);
                r.density.clear();
            } else {
                for (const int i : split.branches) {
                    const LineDraw d = rays.line(handle, i, {0.5, 0.5});
                    if (positive(d.weight)) {
                        r.branches.push_back({d.direction, d.weight});
                        r.branch_sum = r.branch_sum + d.weight;
                    }
                }
            }
            const Real square = PI / static_cast<Real>(K * K);
            std::uint32_t mask = 0;
            int count = 0;
            std::vector<LineDraw> local_draws;
            auto& draws = walk ? walk->draws : local_draws;
            draws.resize(static_cast<std::size_t>(lattice) * lattice);
            for (const int i : split.density) {
                LobeAccount account;
                std::vector<Colour> stored;
                if (joint) {
                    draw_lattice(rays, lobe, joint, handle, i, lattice, shift, &account, draws, stored);
                } else {
                    for (int k = 0; k < lattice * lattice; ++k) {
                        draws[k] = law_draw(rays, direct, handle, i, lattice_numbers(k, lattice, shift));
                    }
                }
                const Real projected = lobe_projected_angle(draws, axis);
                const bool is_narrow = projected > 0.0 && projected < square && i < 32;
                if (is_narrow) {
                    mask |= std::uint32_t(1) << i;
                    ++count;
                    if (walk) {
                        continue;
                    }
                }
                if (is_narrow && !narrow_weights)
                    continue;
                if (!joint) {
                    stored = stored_weights(draws, lobe, handle, i, lattice, shift, &account,
                                            walk ? &walk->lattice : nullptr);
                }
                if (!walk && account.known) {
                    r.budget = r.budget + account.budget;
                    r.loss = r.loss + account.loss;
                    r.excess = r.excess + account.excess;
                    r.shortfall = r.shortfall + account.shortfall;
                    r.dropped = r.dropped + account.dropped;
                    r.lobes.push_back({i, account.budget, account.raw_mean, account.stored, account.dropped,
                                       account.loss, account.reference, account.has_reference});
                } else {
                    r.all_known = false;
                }
                for (std::size_t k = 0; k < draws.size(); ++k) {
                    if (positive(stored[k])) {
                        const int slot = joint && i == lines && k < 16 ? static_cast<int>(k) : -1;
                        (is_narrow ? r.narrow : r.density).push_back({draws[k].direction, stored[k], slot});
                    }
                }
                if (walk) {
                    stored.swap(walk->lattice.stored);
                }
            }
            if (narrow != nullptr) {
                *narrow = mask;
            }
            if (narrow_count != nullptr) {
                *narrow_count = count;
            }
            return r;
        }

        LineDraw lattice_line(const RayPart& rays, const LobeBudgetFn* lobe, const Handle& handle, int line,
                              int lattice, Vec2 shift, int k, const LobeLatticeFn* joint, LatticeScratch* scratch,
                              const RayWalk* direct) {
            // The whole lattice of one (event, line) is made once: the draws and the stored weights are
            // kept for the thread's last event and looked up for each of its draws.
            struct Cache {
                bool valid = false;
                const RayPart* owner = nullptr;
                std::array<std::uint64_t, 4> words{};
                int line = -1, lattice = 0;
                Vec2 shift{};
                std::vector<LineDraw> draws;
                std::vector<Colour> stored;
            };
            static thread_local Cache cache;
            if (!(cache.valid && cache.owner == &rays && cache.words == handle.word && cache.line == line &&
                  cache.lattice == lattice && cache.shift.x == shift.x && cache.shift.y == shift.y)) {
                cache.draws.assign(static_cast<std::size_t>(lattice) * lattice, LineDraw{});
                if (joint) {
                    LobeAccount account;
                    draw_lattice(rays, lobe, joint, handle, line, lattice, shift, &account, cache.draws, cache.stored);
                } else {
                    for (int j = 0; j < lattice * lattice; ++j) {
                        cache.draws[static_cast<std::size_t>(j)] =
                            law_draw(rays, direct, handle, line, lattice_numbers(j, lattice, shift));
                    }
                    LobeAccount account;
                    if (scratch) {
                        scratch->stored.swap(cache.stored);
                    }
                    cache.stored = stored_weights(cache.draws, lobe, handle, line, lattice, shift, &account, scratch);
                }
                cache.owner = &rays;
                cache.words = handle.word;
                cache.line = line;
                cache.lattice = lattice;
                cache.shift = shift;
                cache.valid = true;
            }
            LineDraw out = cache.draws[static_cast<std::size_t>(k)];
            out.weight = cache.stored[static_cast<std::size_t>(k)];
            return out;
        }

        Colour stored_total(const Response& response) {
            Colour sum{};
            for (const std::vector<LawLine>* set : {&response.branches, &response.density, &response.narrow}) {
                for (const LawLine& line : *set) {
                    sum = sum + line.weight;
                }
            }
            return sum;
        }

    }  // namespace detail

}  // namespace bolt
