/* Fused mask generation. Build without -march=native for runtime dispatch. */
#include <stdint.h>
#include <stddef.h>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define VECTOR 1
#endif

static void portable(const int32_t *l, const int32_t *h, uint64_t *out, int n) {
    for (int j=0; j<n; ++j) {
        uint64_t r=0;
        for (int k=0; k<n; ++k)
            r |= (uint64_t)((l[k]<=l[j]) & (l[j]<=h[k])) << k;
        out[j]=r;
    }
}

#if VECTOR
__attribute__((target("avx512f")))
static void wide(const int32_t *l, const int32_t *h, uint64_t *out, int n) {
    for (int j=0; j<n; ++j) out[j]=0;
    for (int k=0; k<n; k+=16) {
        const int remaining=n-k;
        const __mmask16 active=remaining<16 ? (__mmask16)((1u<<remaining)-1u) : 0xffffu;
        const __m512i lo=_mm512_maskz_loadu_epi32(active, l+k);
        const __m512i hi=_mm512_maskz_loadu_epi32(active, h+k);
        for (int j=0; j<n; ++j) {
            const __m512i x=_mm512_set1_epi32(l[j]);
            const __mmask16 left=_mm512_mask_cmp_epi32_mask(active,lo,x,_MM_CMPINT_LE);
            const __mmask16 hit=_mm512_mask_cmp_epi32_mask(left,x,hi,_MM_CMPINT_LE);
            out[j] |= ((uint64_t)hit) << k;
        }
    }
}

__attribute__((target("avx2")))
static void medium(const int32_t *l, const int32_t *h, uint64_t *out, int n) {
    for (int j=0; j<n; ++j) {
        __m256i x=_mm256_set1_epi32(l[j]);
        int k=0;
        uint64_t result=0;
        for (; k+8<=n; k+=8) {
            __m256i lo=_mm256_loadu_si256((const __m256i*)(l+k));
            __m256i hi=_mm256_loadu_si256((const __m256i*)(h+k));
            __m256i invalid=_mm256_or_si256(_mm256_cmpgt_epi32(lo,x),_mm256_cmpgt_epi32(x,hi));
            unsigned mask=(unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(invalid));
            result |= (uint64_t)(mask^255u) << k;
        }
        for (; k<n; ++k)
            result |= (uint64_t)((l[k]<=l[j]) & (l[j]<=h[k])) << k;
        out[j]=result;
    }
}
#endif

int level(void) {
#if VECTOR
    if (__builtin_cpu_supports("avx512f")) return 2;
    if (__builtin_cpu_supports("avx2")) return 1;
#endif
    return 0;
}

int compute(int path, const int32_t *l, const int32_t *h, uint64_t *out, int m, int n) {
    if (m<1 || m>4096 || n<1 || n>64 || path<0 || path>level() || !l || !h || !out) return -1;
    for (int a=0; a<m; ++a) {
#if VECTOR
        if (path==2) wide(l,h,out,n);
        else if (path==1) medium(l,h,out,n);
        else
#endif
        portable(l,h,out,n);
        l+=n; h+=n; out+=n;
    }
    return 0;
}
