// The routed experts in i-quants for decode windows (ds41_iq.hpp). Not built yet: the kernels come from their own branch and take this file's place.
#include "ds41_iq.hpp"

#include <stdexcept>
#include <string>

namespace fnx::ds41 {
void experts_iq(ExpertKinds kinds, const MxExperts&, const MxExperts&, int, int, const Job*, const int*, int, int, const int8_t*, const float*, const float*, float, float*, void*, float*, int, int,
                cudaStream_t) {
    throw std::logic_error(std::string("ds41: no window kernels yet for experts in ") + iq::name(kinds.gu) + " and " + iq::name(kinds.dn));
}
}  // namespace fnx::ds41
