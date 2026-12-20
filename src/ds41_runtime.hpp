// The checked loader and the native copy cache shared by the Engine and prefix checker.
#pragma once
#include "ds41_model.hpp"
#include "model.hpp"
#include <memory>
#include <functional>
namespace fnx::ds41 {
struct Runtime {
    std::unique_ptr<Gguf> donor;
    LoadPlan plan;
    std::unique_ptr<EngramView> engram;
    std::unique_ptr<CardLoader> loader;
    bool bounded = false;
    // Native MXFP4 backing. Prefix diagnostics reuse one window's slab; captured
    // windows keep the complete cold set at stable mapped addresses.
    std::vector<void*> backing;
    std::vector<std::vector<const char*>> host_gu, host_dn;
    ~Runtime();
};
std::shared_ptr<Runtime> make_runtime(const Gguf&, int prefix = 0);
void engram_rows(const Runtime&, const Gguf&, int p0, int T,
                 const std::function<int(int)>& tok, float* out);
void expert_slice(const Gguf&, const CardPlan&, int layer, int expert, char* gu, char* dn);
int prefix_run(const std::string& model, const std::vector<int>& tokens, const std::string& dump, int hi);
}
