// E2M1 codes to fp16, for what goes through the tensor cores (included inside an anonymous namespace, after cuda_fp16.h).
__device__ __forceinline__ unsigned mx_pick(unsigned lo, unsigned hi, unsigned sel) {
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(sel));
    return r;
}
// Four E2M1 codes (the nibbles of c's low half) as fp16 times d, or twice them. Their magnitudes, 0 .5 1 1.5 2 3 4 6, have nothing in the
// low byte of their fp16 form: one permute picks four high bytes, another spreads the signs (a set top bit of a selector gives its
// byte's sign over the whole byte).
template <bool TWICE = true>
__device__ __forceinline__ void mx_put4(unsigned c, __half2 d, __half2* out) {
    const unsigned h = mx_pick(TWICE ? 0x42403c00u : 0x3e3c3800u, TWICE ? 0x4a484644u : 0x46444240u, c & 0x7777u) | (mx_pick(0x80808080u, 0x80808080u, c) << 1 & 0x80808080u);
    const unsigned a = __byte_perm(h, 0, 0x1404), b = __byte_perm(h, 0, 0x3424);
    out[0] = __hmul2(*reinterpret_cast<const __half2*>(&a), d);
    out[1] = __hmul2(*reinterpret_cast<const __half2*>(&b), d);
}
