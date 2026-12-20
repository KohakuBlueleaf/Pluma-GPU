// Surface-specific storage for answer_batch.cu. Immutable views use the table lifetime. Per-line
// columns use the batch lifetime and exist only in cells with non-uniform patches.
#pragma once

namespace bolt {
    namespace {
        template <class Upload>
        bool upload_surfaces(const AnswerSurfaceTables& t, AnswerSurfaceTables::View* v, std::vector<void*>* owned,
                             std::string* error, Upload upload) {
            AnswerSurfaceTables::Piece* pieces;
            AnswerSurfaceTables::Triangle* triangles;
            AnswerSurfaceTables::Texture* textures;
            std::uint8_t* bytes;
            Real* srgb;
            if (!upload(t.pieces, &pieces, owned, error) || !upload(t.triangles, &triangles, owned, error) ||
                !upload(t.textures, &textures, owned, error) || !upload(t.bytes, &bytes, owned, error) ||
                !upload(t.srgb, &srgb, owned, error)) {
                return false;
            }
            *v = {t.params, pieces, triangles, textures, bytes, srgb};
            return true;
        }

        bool alloc_surfaces(std::size_t n, AnswerSurfaceBatch::View* s, std::vector<void*>* owned, std::string* error) {
            s->stride = n;
            const std::size_t values = n * AnswerSurfaceBatch::COLUMNS;
            return alloc(n, &s->patch, owned, error) && alloc(n, &s->shaded, owned, error) &&
                   alloc(values, &s->values, owned, error) &&
                   ok(cudaMemset(s->patch, 0xff, n * sizeof(int)), "cudaMemset surface patch", error) &&
                   ok(cudaMemset(s->shaded, 0, n), "cudaMemset surface shaded", error) &&
                   ok(cudaMemset(s->values, 0, values * sizeof(Real)), "cudaMemset surface values", error);
        }

        bool down_surfaces(AnswerSurfaceBatch* h, const AnswerSurfaceBatch::View& s, std::string* error) {
            return down(&h->patch, s.patch, error) && down(&h->shaded, s.shaded, error) &&
                   down(&h->values, s.values, error);
        }
    }  // namespace
}  // namespace bolt
