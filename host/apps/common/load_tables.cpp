// Build-time, native-only generator. Compile the same private quadrature as
// the runtime path, with the same Real and floating-point flags.
#include "../../src/material/gltf.cpp"
#include <cstdio>

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    auto f = std::fopen(argv[1], "w");
    if (!f)
        return 1;
    const auto& a = bolt::tables();
    const auto& b = bolt::coat_tables();
    auto emit = [&](const char* id, const auto& data) {
        std::fprintf(f, "inline constexpr Real %s[] = {\n", id);
        int i = 0;
        for (auto x : data)
            std::fprintf(f, "%a,%s", double(x), ++i % 8 ? "" : "\n");
        std::fprintf(f, "};\n");
    };
    std::fprintf(f, "inline constexpr Real alpha_min = %a;\n", double(bolt::numerics().rough_alpha_min));
    emit("a1", a.a1);
    emit("a5", a.a5);
    emit("mean1", a.mean1);
    emit("mean5", a.mean5);
    emit("cumulative", a.cumulative);
    emit("total", a.total);
    emit("m1", b.m1);
    emit("m5", b.m5);
    emit("scatter", b.scatter);
    emit("diffuse", b.diffuse);
    emit("lambert", b.lambert);
    const bool ok = !std::ferror(f);
    return std::fclose(f) == 0 && ok ? 0 : 1;
}
