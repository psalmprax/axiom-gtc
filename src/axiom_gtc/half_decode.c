/* One activation vector, contiguous IEEE binary16 weights, float accumulation.
   Supports both AVX-512F+FMA+F16C and AVX2+FMA+F16C with runtime dispatch.
   No fast-math, no padding assumptions and no full dequantized temporary. */
#include <stdint.h>
#include <stddef.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>

static int has_avx512(void) {
    return !!(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")
              && __builtin_cpu_supports("f16c"));
}

static int has_avx2(void) {
    return !!(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")
              && __builtin_cpu_supports("f16c"));
}

__attribute__((target("avx512f,fma,f16c")))
static void kernel_avx512(const uint16_t *restrict w, const float *restrict x,
                          float *restrict y, size_t m, size_t n) {
    for (size_t r=0; r<m; ++r, w+=n) {
        __m512 s0=_mm512_setzero_ps(), s1=s0, s2=s0, s3=s0;
        size_t j=0;
        for (; j+64<=n; j+=64) {
#define GROUP(offset, sum) do { \
    __m256i h = _mm256_loadu_si256((const __m256i *)(w+j+(offset))); \
    sum = _mm512_fmadd_ps(_mm512_cvtph_ps(h), _mm512_loadu_ps(x+j+(offset)), sum); \
} while(0)
            GROUP(0,s0);
            GROUP(16,s1);
            GROUP(32,s2);
            GROUP(48,s3);
#undef GROUP
        }
        for (; j+16<=n; j+=16) {
            __m256i h = _mm256_loadu_si256((const __m256i *)(w+j));
            s0 = _mm512_fmadd_ps(_mm512_cvtph_ps(h), _mm512_loadu_ps(x+j), s0);
        }
        float result=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0,s1),_mm512_add_ps(s2,s3)));
        for (;j<n;j++) result += _cvtsh_ss(w[j])*x[j];
        y[r]=result;
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma,f16c")))
static void kernel_avx2(const uint16_t *restrict w, const float *restrict x,
                        float *restrict y, size_t m, size_t n) {
    for (size_t r=0; r<m; ++r, w+=n) {
        __m256 s0=_mm256_setzero_ps(), s1=s0, s2=s0, s3=s0;
        size_t j=0;
        for (; j+32<=n; j+=32) {
            s0=_mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w+j))), _mm256_loadu_ps(x+j), s0);
            s1=_mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w+j+8))), _mm256_loadu_ps(x+j+8), s1);
            s2=_mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w+j+16))), _mm256_loadu_ps(x+j+16), s2);
            s3=_mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w+j+24))), _mm256_loadu_ps(x+j+24), s3);
        }
        for (; j+8<=n; j+=8) {
            s0=_mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w+j))), _mm256_loadu_ps(x+j), s0);
        }
        float result=hsum256(_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3)));
        for (;j<n;j++) result += _cvtsh_ss(w[j])*x[j];
        y[r]=result;
    }
}

static void kernel(const uint16_t *w, const float *x, float *y, size_t m, size_t n) {
    if (has_avx512()) kernel_avx512(w, x, y, m, n);
    else kernel_avx2(w, x, y, m, n);
}

int supported(void) {
    return has_avx512() || has_avx2();
}
#else
int supported(void) {return 0;}
#endif

int project(const uint16_t *w, const float *x, float *y, size_t m, size_t n) {
    if(!supported() || !w || !x || !y || !m || !n || m>1048576 || n>65536) return -1;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    kernel(w,x,y,m,n);
#endif
    return 0;
}
