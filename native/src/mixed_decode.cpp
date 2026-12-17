#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstring>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define GTC_X86_SIMD 1
#endif
namespace {
int decode4(uint8_t b, size_t i) { int q=(b>>(4*(i&1)))&15; return q>=8?q-16:q; }
float scalar(const float* x,const uint8_t* w,float s,size_t n,int bits){
 float sum=0;
 for(size_t i=0;i<n;++i){int q=bits==4?decode4(w[i/2],i):int(w[i])-((w[i]&128)?256:0);sum+=x[i]*(float(q)*s);}
 return sum;
}
#ifdef GTC_X86_SIMD
__attribute__((target("avx2,fma")))
float simd(const float* x,const uint8_t* w,float s,size_t n,int bits){
 size_t i=0; __m256 a=_mm256_setzero_ps(), b=a, scale=_mm256_set1_ps(s);
 for(;i+8<=n;i+=8){
  __m128i q;
  if(bits==4){uint32_t raw;std::memcpy(&raw,w+i/2,4);q=_mm_cvtsi32_si128(static_cast<int32_t>(raw));
   const auto mask=_mm_set1_epi8(15), sign=_mm_set1_epi8(8);
   q=_mm_unpacklo_epi8(_mm_and_si128(q,mask),_mm_and_si128(_mm_srli_epi16(q,4),mask));
   q=_mm_sub_epi8(_mm_xor_si128(q,sign),sign);
  }else{uint64_t raw;std::memcpy(&raw,w+i,8);q=_mm_cvtsi64_si128(static_cast<int64_t>(raw));}
  const auto weights=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)),scale);
  if(i&8)b=_mm256_fmadd_ps(_mm256_loadu_ps(x+i),weights,b);else a=_mm256_fmadd_ps(_mm256_loadu_ps(x+i),weights,a);
 }
 alignas(32) float lanes[8];_mm256_store_ps(lanes,_mm256_add_ps(a,b));float sum=0;for(float v:lanes)sum+=v;
 for(;i<n;++i){int q=bits==4?decode4(w[i/2],i):int(w[i])-((w[i]&128)?256:0);sum+=x[i]*(float(q)*s);}
 return sum;
}
#endif
}
extern "C" int gtc_mixed_decode_f32(const float* x,const uint8_t* w,const float* scales,float* y,size_t n,size_t o,size_t xn,size_t wn,size_t sn,size_t yn,int bits){
 if(!x||!w||!scales||!y||!n||!o||n>4000000/o||(bits!=4&&bits!=8))return 1;
 size_t stride=bits==4?(n+1)/2:n;if(xn!=n||wn!=o*stride||sn!=o||yn!=o)return 1;
 for(size_t j=0;j<o;++j)if(!std::isfinite(scales[j])||scales[j]<=0)return 1;
 auto dot=scalar;
#ifdef GTC_X86_SIMD
 if(__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma"))dot=simd;
#endif
 for(size_t j=0;j<o;++j)y[j]=dot(x,w+j*stride,scales[j],n,bits);
 return 0;
}

extern "C" int gtc_mixed_batch_f32(const float* x,const uint8_t* w,const float* scales,float* y,size_t rows,size_t n,size_t o,size_t xn,size_t wn,size_t sn,size_t yn,int bits){
 if(!x||!w||!scales||!y||!rows||!n||!o||n>4000000/o||(bits!=4&&bits!=8)||rows>200000000/(n*o))return 1;
 size_t stride=bits==4?(n+1)/2:n;
 if(xn!=rows*n||wn!=o*stride||sn!=o||yn!=rows*o)return 1;
 for(size_t j=0;j<o;++j)if(!std::isfinite(scales[j])||scales[j]<=0)return 1;
 auto dot=scalar;
#ifdef GTC_X86_SIMD
 if(__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma"))dot=simd;
#endif
 // Output-major loop keeps each packed row hot across activation rows.
 for(size_t j=0;j<o;++j)for(size_t r=0;r<rows;++r)y[r*o+j]=dot(x+r*n,w+j*stride,scales[j],n,bits);
 return 0;
}
