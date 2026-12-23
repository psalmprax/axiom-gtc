/* One activation vector, contiguous IEEE binary16 weights, float accumulation.
   No fast-math, no padding assumptions and no full dequantized temporary. */
#include <stdint.h>
#include <stddef.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
__attribute__((target("avx512f,fma,f16c")))
static void kernel(const uint16_t *w, const float *x, float *y, size_t m, size_t n) {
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
        float result=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0,s1),_mm512_add_ps(s2,s3)));
        for (;j<n;j++) result += _cvtsh_ss(w[j])*x[j];
        y[r]=result;
    }
}
int supported(void) {
    return !!(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")
              && __builtin_cpu_supports("f16c"));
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
