// Host adapters for the same plain-data law used by answer_kernel.
#pragma once
#include "bolt/frontend/formula/formula_cell.hpp"
#include "bolt/unified/answer_batch.hpp"
#include "formula_law.hpp"

namespace bolt::detail {
    void export_answer_laws(AnswerTables& t, const Scene& scene, const std::vector<Piece>& pieces, Vec3 origin,
                            const FormulaCounts& counts, int landed);
    class TauLaw {
        struct Impl;
        std::shared_ptr<Impl> impl_;

    public:
        TauLaw(const RayPart& rays, const Scene& scene, const std::vector<Piece>& pieces, Vec3 origin,
               const FormulaCounts& counts, const LobeBudgetFn* lobe);
        Response response(const RayPart& rays, const Answer& ans, int lattice, int K, Vec3 axis, long* drawn,
                          std::uint32_t* narrow, const LobeBudgetFn* lobe, const Vec2* shift,
                          const LobeLatticeFn* joint) const;
        void verify() const;
    };
}  // namespace bolt::detail
