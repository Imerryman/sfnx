// FNX_BATCH_DRAFTS: what a batched window carries besides each lane's next token: nothing (0: one row a lane, Engine::step), the lanes' n-gram lookup drafts
// (lookup), those and the draft layer's chain, the draft layer then reading every batched row (mtp: 1 or unset), or those and a block source's (block).
// Only DeepSeek's build has a block source: there 1 is block, and unset is lookup. A value this build cannot do throws, as its server starts.
#pragma once
#include <cstring>
#include <stdexcept>
#include <string>

namespace fnx {
enum class BatchDrafts { off, lookup, mtp, block };
inline BatchDrafts batch_drafts_option(const char* asked) {
#if FNX_DS41
    if (!asked) return BatchDrafts::lookup;
    if (!std::strcmp(asked, "1") || !std::strcmp(asked, "block")) return BatchDrafts::block;
    constexpr const char* values = "0, lookup, block or 1";
#else
    if (!asked || !std::strcmp(asked, "1")) return BatchDrafts::mtp;
    constexpr const char* values = "0, lookup or 1";
#endif
    if (!std::strcmp(asked, "0")) return BatchDrafts::off;
    if (!std::strcmp(asked, "lookup")) return BatchDrafts::lookup;
    throw std::runtime_error(std::string("FNX_BATCH_DRAFTS: ") + values + ", not '" + asked + "'");
}
}  // namespace fnx
