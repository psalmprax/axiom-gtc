// Bounded persistent GPT-NeoX decoder; direct INT8 or FP32 row storage.
// Fixed default RoPE, standard GELU, LayerNorm, no padding mask or batching.
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cassert>
#include <vector>
#include <algorithm>
#include <limits>
#include <cstring>
#include <utility>
#ifdef GTC_NEOX_OPENMP
#include <omp.h>
#endif
#ifdef GTC_NEOX_BLAS
#include <cblas.h>
#endif
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <immintrin.h>
#define GTC_NEOX_AVX 1
#endif
namespace {
using S=std::size_t;
#ifdef GTC_NEOX_AVX
__attribute__((target("avx2")))
bool finite_batch_avx(const float*p,S n){
 // An all-ones exponent denotes either sign of infinity or a NaN.
 const auto exponent=_mm256_set1_epi32(0x7f800000);
 auto bad=_mm256_setzero_si256();
 S i=0;
 for(;i+8<=n;i+=8){
  const auto x=_mm256_castps_si256(_mm256_loadu_ps(p+i));
  bad=_mm256_or_si256(bad,_mm256_cmpeq_epi32(_mm256_and_si256(x,exponent),exponent));
 }
 return !_mm256_movemask_epi8(bad)&&std::all_of(p+i,p+n,[](float a){return std::isfinite(a);});
}
#endif
bool finite_batch(const float*p,S n){
#ifdef GTC_NEOX_AVX
 if(__builtin_cpu_supports("avx2"))return finite_batch_avx(p,n);
#endif
 return std::all_of(p,p+n,[](float a){return std::isfinite(a);});
}
// Register tiles accumulate at most this many rows. Tile functions split any
// larger request into chunks of tile_max, so a caller cannot overrun the
// fixed per-row register arrays; callers size their scratch from it too.
constexpr S tile_max=4;
// Reduction order is part of the numerical result. Each scalar kernel below
// mirrors its AVX2 counterpart exactly: the same accumulator lanes, fused
// multiply-adds, lane-sum order and fused tail. A CPU without AVX2+FMA, or a
// non-x86 build, therefore returns bit-identical results, and model-quality
// figures do not depend on the host. Every multiply-add, scalar and vector,
// is an explicit fma, so compiler floating-point contraction and tail
// vectorization cannot change any of them (GCC 13 had compiled the old
// implicit tails inconsistently: partly fused, partly as separately rounded
// vector products). Trade-off: on x86 CPUs without FMA (pre-2013) std::fma
// is a library call, so the scalar fallback is slower there.
float dot_f(const float*a,const float*b,S n){
 // dot_f_avx: two 8-lane accumulators over 16-element blocks.
 float x[8]={},y[8]={};S i=0;
 for(;i+16<=n;i+=16)for(S l=0;l<8;++l){x[l]=std::fma(a[i+l],b[i+l],x[l]);y[l]=std::fma(a[i+8+l],b[i+8+l],y[l]);}
 float s=0;for(S l=0;l<8;++l)s+=x[l]+y[l];
 for(;i<n;++i)s=std::fma(a[i],b[i],s);
 return s;
}
template<class T> float dot_q(const T*a,const float*b,S n){
 // dot_q_avx: one 8-lane accumulator over 8-element blocks.
 float x[8]={};S i=0;
 for(;i+8<=n;i+=8)for(S l=0;l<8;++l)x[l]=std::fma(float(a[i+l]),b[i+l],x[l]);
 float s=0;for(S l=0;l<8;++l)s+=x[l];
 for(;i<n;++i)s=std::fma(float(a[i]),b[i],s);
 return s;
}
#ifdef GTC_NEOX_AVX
__attribute__((target("avx2,fma")))
float dot_f_avx(const float*a,const float*b,S n){
 __m256 x=_mm256_setzero_ps(),y=x;S i=0;
 for(;i+16<=n;i+=16){x=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),x);y=_mm256_fmadd_ps(_mm256_loadu_ps(a+i+8),_mm256_loadu_ps(b+i+8),y);}
 alignas(32) float z[8];_mm256_store_ps(z,_mm256_add_ps(x,y));float s=0;for(float v:z)s+=v;for(;i<n;++i)s=std::fma(a[i],b[i],s);return s;
}
// Match dot_f_avx's two accumulators and reduction order, sharing weights.
__attribute__((target("avx2,fma")))
void tile_float_block(const float*w,const float*x,S n,S rows,float*out){
 assert(rows<=tile_max);
 __m256 a[tile_max],b[tile_max];for(S r=0;r<rows;++r){a[r]=_mm256_setzero_ps();b[r]=a[r];}
 S i=0;
 for(;i+16<=n;i+=16){
  const auto w0=_mm256_loadu_ps(w+i),w1=_mm256_loadu_ps(w+i+8);
  for(S r=0;r<rows;++r){
   a[r]=_mm256_fmadd_ps(w0,_mm256_loadu_ps(x+r*n+i),a[r]);
   b[r]=_mm256_fmadd_ps(w1,_mm256_loadu_ps(x+r*n+i+8),b[r]);
  }
 }
 for(S r=0;r<rows;++r){
  alignas(32) float z[8];_mm256_store_ps(z,_mm256_add_ps(a[r],b[r]));float s=0;for(float v:z)s+=v;
  for(S j=i;j<n;++j){s=std::fma(w[j],x[r*n+j],s);}
  out[r]=s;
 }
}
// Any row count: register blocks of at most tile_max rows each.
void tile_float(const float*w,const float*x,S n,S rows,float*out){
 for(S r0=0;r0<rows;r0+=tile_max)tile_float_block(w,x+r0*n,n,std::min(tile_max,rows-r0),out+r0);
}
template<class T> __attribute__((target("avx2,fma")))
__m256 load_quant(const T*a){
 if constexpr(sizeof(T)==1){uint64_t raw;std::memcpy(&raw,a,8);return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<int64_t>(raw))));}
 else return _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a))));
}
template<class T> __attribute__((target("avx2,fma")))
float dot_q_avx(const T*a,const float*b,S n){
 __m256 x=_mm256_setzero_ps();S i=0;
 for(;i+8<=n;i+=8)x=_mm256_fmadd_ps(load_quant(a+i),_mm256_loadu_ps(b+i),x);
 alignas(32) float z[8];_mm256_store_ps(z,x);float s=0;for(float v:z)s+=v;for(;i<n;++i)s=std::fma(float(a[i]),b[i],s);return s;
}
template<class T> __attribute__((target("avx2,fma")))
void tile_quant_block(const T*w,const float*x,S n,S rows,float*out){
 assert(rows<=tile_max);
 __m256 acc[tile_max];for(S r=0;r<rows;++r)acc[r]=_mm256_setzero_ps();
 S i=0;for(;i+8<=n;i+=8){const auto q=load_quant(w+i);
  for(S r=0;r<rows;++r)acc[r]=_mm256_fmadd_ps(q,_mm256_loadu_ps(x+r*n+i),acc[r]);
 }
 for(S r=0;r<rows;++r){
  alignas(32) float z[8];_mm256_store_ps(z,acc[r]);float s=0;for(float v:z)s+=v;
  for(S j=i;j<n;++j){s=std::fma(float(w[j]),x[r*n+j],s);}
  out[r]=s;
 }
}
// Any row count: register blocks of at most tile_max rows each.
template<class T>
void tile_quant(const T*w,const float*x,S n,S rows,float*out){
 for(S r0=0;r0<rows;r0+=tile_max)tile_quant_block(w,x+r0*n,n,std::min(tile_max,rows-r0),out+r0);
}
#endif
int nibble(uint8_t a,S i){const int v=(a>>((i&1)*4))&15;return v<8?v:v-16;}
float dot4(const uint8_t*w,const float*x,S n){
 // dot4_avx: one 8-lane accumulator over 8-element blocks.
 float a[8]={};S i=0;
 for(;i+8<=n;i+=8)for(S l=0;l<8;++l)a[l]=std::fma(float(nibble(w[(i+l)/2],i+l)),x[i+l],a[l]);
 float s=0;for(S l=0;l<8;++l)s+=a[l];
 for(;i<n;++i)s=std::fma(float(nibble(w[i/2],i)),x[i],s);
 return s;
}
#ifdef GTC_NEOX_AVX
__attribute__((target("avx2,fma")))
__m256 load4(const uint8_t*w) __attribute__((target("avx2,fma")));
__m256 load4(const uint8_t*w){
 uint32_t v;std::memcpy(&v,w,4);const auto p=_mm_cvtsi32_si128(static_cast<int>(v));
 const auto mask=_mm_set1_epi8(15),sign=_mm_set1_epi8(8);
 const auto lo=_mm_and_si128(p,mask),hi=_mm_and_si128(_mm_srli_epi16(p,4),mask);
 return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_sub_epi8(_mm_xor_si128(_mm_unpacklo_epi8(lo,hi),sign),sign)));
}
__attribute__((target("avx2,fma")))
void tile4_block(const uint8_t*w,const float*x,S n,S rows,float*out){
 assert(rows<=tile_max);
 __m256 acc[tile_max];for(S r=0;r<rows;++r)acc[r]=_mm256_setzero_ps();
 S i=0;for(;i+8<=n;i+=8){
  const auto q=load4(w+i/2);
  for(S r=0;r<rows;++r)acc[r]=_mm256_fmadd_ps(q,_mm256_loadu_ps(x+r*n+i),acc[r]);
 }
 for(S r=0;r<rows;++r){
  alignas(32) float z[8];_mm256_store_ps(z,acc[r]);float s=0;for(float v:z)s+=v;
  for(S j=i;j<n;++j){s=std::fma(float(nibble(w[j/2],j)),x[r*n+j],s);}
  out[r]=s;
 }
}
// Any row count: register blocks of at most tile_max rows each.
void tile4(const uint8_t*w,const float*x,S n,S rows,float*out){
 for(S r0=0;r0<rows;r0+=tile_max)tile4_block(w,x+r0*n,n,std::min(tile_max,rows-r0),out+r0);
}
__attribute__((target("avx2,fma")))
float dot4_avx(const uint8_t*w,const float*x,S n){
 __m256 a=_mm256_setzero_ps();S i=0;
 for(;i+8<=n;i+=8){
  uint32_t v;std::memcpy(&v,w+i/2,4);
  const auto p=_mm_cvtsi32_si128(static_cast<int>(v));
  const auto mask=_mm_set1_epi8(15),sign=_mm_set1_epi8(8);
  const auto lo=_mm_and_si128(p,mask),hi=_mm_and_si128(_mm_srli_epi16(p,4),mask);
  const auto s=_mm_sub_epi8(_mm_xor_si128(_mm_unpacklo_epi8(lo,hi),sign),sign);
  a=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s)),_mm256_loadu_ps(x+i),a);
 }
 alignas(32) float z[8];_mm256_store_ps(z,a);float sum=0;for(float v:z)sum+=v;
 for(;i<n;++i){sum=std::fma(float(nibble(w[i/2],i)),x[i],sum);}return sum;
}
#endif
#if defined(GTC_NEOX_AVX) && ((defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11) || (defined(__clang__) && __clang_major__ >= 14))
#define GTC_NEOX_VNNI 1
__attribute__((target("avx512vnni,avx512vl,avx512bw,avx2")))
void pair_dot(const int8_t*x0,const int8_t*x1,const uint8_t*w,S n,int bits,int32_t&z0,int32_t&z1,int32_t shift_sum){
 __m256i a=_mm256_setzero_si256(),b=a;
 const auto shift=_mm256_set1_epi8(static_cast<char>(128));S i=0;
 for(;i+32<=n;i+=32){
  __m256i ww;
  if(bits==4){
   const auto p=_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+i/2));
   const auto mask=_mm_set1_epi8(15),sign=_mm_set1_epi8(8);
   const auto lo=_mm_and_si128(p,mask),hi=_mm_and_si128(_mm_srli_epi16(p,4),mask);
   ww=_mm256_set_m128i(_mm_sub_epi8(_mm_xor_si128(_mm_unpackhi_epi8(lo,hi),sign),sign),_mm_sub_epi8(_mm_xor_si128(_mm_unpacklo_epi8(lo,hi),sign),sign));
  }else ww=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+i));
  a=_mm256_dpbusd_epi32(a,_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0+i)),shift),ww);
  b=_mm256_dpbusd_epi32(b,_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1+i)),shift),ww);
 }
 alignas(32) int32_t aa[8],bb[8];_mm256_store_si256(reinterpret_cast<__m256i*>(aa),a);_mm256_store_si256(reinterpret_cast<__m256i*>(bb),b);
 z0=z1=-shift_sum;for(S j=0;j<8;++j){z0+=aa[j];z1+=bb[j];}
 for(;i<n;++i){const int v=bits==4?nibble(w[i/2],i):int(w[i])-((w[i]&128)?256:0);z0+=int32_t(x0[i])*v;z1+=int32_t(x1[i])*v;}
}
#endif
#ifdef GTC_NEOX_AVX
__attribute__((target("avx2")))
void pair_dot_avx2(const int8_t*x0,const int8_t*x1,const uint8_t*w,S n,int bits,int32_t&z0,int32_t&z1){
 __m256i a=_mm256_setzero_si256(),b=a;S i=0;
 for(;i+16<=n;i+=16){
  __m128i ww;
  if(bits==4){
   uint64_t raw;std::memcpy(&raw,w+i/2,8);const auto p=_mm_cvtsi64_si128(static_cast<int64_t>(raw));
   const auto mask=_mm_set1_epi8(15),sign=_mm_set1_epi8(8);
   ww=_mm_sub_epi8(_mm_xor_si128(_mm_unpacklo_epi8(_mm_and_si128(p,mask),_mm_and_si128(_mm_srli_epi16(p,4),mask)),sign),sign);
  }else ww=_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+i));
  const auto q=_mm256_cvtepi8_epi16(ww);
  a=_mm256_add_epi32(a,_mm256_madd_epi16(q,_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x0+i)))));
  b=_mm256_add_epi32(b,_mm256_madd_epi16(q,_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x1+i)))));
 }
 alignas(32) int32_t aa[8],bb[8];_mm256_store_si256(reinterpret_cast<__m256i*>(aa),a);_mm256_store_si256(reinterpret_cast<__m256i*>(bb),b);
 z0=z1=0;for(S j=0;j<8;++j){z0+=aa[j];z1+=bb[j];}
 for(;i<n;++i){const int v=bits==4?nibble(w[i/2],i):int(w[i])-((w[i]&128)?256:0);z0+=int32_t(x0[i])*v;z1+=int32_t(x1[i])*v;}
}
#endif
#ifdef GTC_NEOX_AVX
__attribute__((target("avx2")))
void pair_tile_avx2_block(const int8_t*const*x0,const int8_t*const*x1,const uint8_t*w,S n,int bits,S count,int32_t*z0,int32_t*z1){
 assert(count<=tile_max);
 __m256i a[tile_max],b[tile_max];for(S r=0;r<count;++r){a[r]=_mm256_setzero_si256();b[r]=a[r];}
 S i=0;
 for(;i+16<=n;i+=16){
  __m128i ww;
  if(bits==4){
   uint64_t raw;std::memcpy(&raw,w+i/2,8);const auto p=_mm_cvtsi64_si128(static_cast<int64_t>(raw));
   const auto mask=_mm_set1_epi8(15),sign=_mm_set1_epi8(8);
   ww=_mm_sub_epi8(_mm_xor_si128(_mm_unpacklo_epi8(_mm_and_si128(p,mask),_mm_and_si128(_mm_srli_epi16(p,4),mask)),sign),sign);
  }else ww=_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+i));
  const auto q=_mm256_cvtepi8_epi16(ww);
  for(S r=0;r<count;++r){
   a[r]=_mm256_add_epi32(a[r],_mm256_madd_epi16(q,_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x0[r]+i)))));
   b[r]=_mm256_add_epi32(b[r],_mm256_madd_epi16(q,_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x1[r]+i)))));
  }
 }
 for(S r=0;r<count;++r){
  alignas(32) int32_t aa[8],bb[8];_mm256_store_si256(reinterpret_cast<__m256i*>(aa),a[r]);_mm256_store_si256(reinterpret_cast<__m256i*>(bb),b[r]);
  z0[r]=z1[r]=0;for(S j=0;j<8;++j){z0[r]+=aa[j];z1[r]+=bb[j];}
 }
 for(;i<n;++i){const int v=bits==4?nibble(w[i/2],i):int(w[i])-((w[i]&128)?256:0);for(S r=0;r<count;++r){z0[r]+=int32_t(x0[r][i])*v;z1[r]+=int32_t(x1[r][i])*v;}}
}
// Any row count: register blocks of at most tile_max rows each.
void pair_tile_avx2(const int8_t*const*x0,const int8_t*const*x1,const uint8_t*w,S n,int bits,S count,int32_t*z0,int32_t*z1){
 for(S r0=0;r0<count;r0+=tile_max)pair_tile_avx2_block(x0+r0,x1+r0,w,n,bits,std::min(tile_max,count-r0),z0+r0,z1+r0);
}
#endif
#ifdef GTC_NEOX_VNNI
__attribute__((target("avx512vnni,avx512vl,avx512bw,avx2")))
void pair_tile_vnni_block(const int8_t*const*x0,const int8_t*const*x1,const uint8_t*w,S n,int bits,S count,int32_t*z0,int32_t*z1,int32_t shift_sum){
 assert(count<=tile_max);
 __m256i a[tile_max],b[tile_max];for(S r=0;r<count;++r){a[r]=_mm256_setzero_si256();b[r]=a[r];}
 const auto shift=_mm256_set1_epi8(static_cast<char>(128));S i=0;
 for(;i+32<=n;i+=32){
  __m256i ww;
  if(bits==4){
   const auto p=_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+i/2));
   const auto mask=_mm_set1_epi8(15),sign=_mm_set1_epi8(8);
   const auto lo=_mm_and_si128(p,mask),hi=_mm_and_si128(_mm_srli_epi16(p,4),mask);
   ww=_mm256_set_m128i(_mm_sub_epi8(_mm_xor_si128(_mm_unpackhi_epi8(lo,hi),sign),sign),_mm_sub_epi8(_mm_xor_si128(_mm_unpacklo_epi8(lo,hi),sign),sign));
  }else ww=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+i));
  for(S r=0;r<count;++r){
   a[r]=_mm256_dpbusd_epi32(a[r],_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[r]+i)),shift),ww);
   b[r]=_mm256_dpbusd_epi32(b[r],_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1[r]+i)),shift),ww);
  }
 }
 for(S r=0;r<count;++r){
  alignas(32) int32_t aa[8],bb[8];_mm256_store_si256(reinterpret_cast<__m256i*>(aa),a[r]);_mm256_store_si256(reinterpret_cast<__m256i*>(bb),b[r]);
  z0[r]=z1[r]=-shift_sum;for(S j=0;j<8;++j){z0[r]+=aa[j];z1[r]+=bb[j];}
 }
 for(;i<n;++i){const int v=bits==4?nibble(w[i/2],i):int(w[i])-((w[i]&128)?256:0);for(S r=0;r<count;++r){z0[r]+=int32_t(x0[r][i])*v;z1[r]+=int32_t(x1[r][i])*v;}}
}
// Any row count: register blocks of at most tile_max rows each.
void pair_tile_vnni(const int8_t*const*x0,const int8_t*const*x1,const uint8_t*w,S n,int bits,S count,int32_t*z0,int32_t*z1,int32_t shift_sum){
 for(S r0=0;r0<count;r0+=tile_max)pair_tile_vnni_block(x0+r0,x1+r0,w,n,bits,std::min(tile_max,count-r0),z0+r0,z1+r0,shift_sum);
}
#endif
struct ResidualInput{
 std::vector<int8_t> q0,q1;
 double s0=0,s1=0,error=0;
 bool prepare(const float*x,S n){
  q0.resize(n);q1.resize(n);
  double m=0,rmax=0;error=0;
  for(S i=0;i<n;++i){if(!std::isfinite(x[i])||std::abs(x[i])>1e20f)return false;m=std::max(m,std::abs(double(x[i])));}
  s0=std::max(m/127.,1e-30);
  for(S i=0;i<n;++i){q0[i]=static_cast<int8_t>(std::clamp(std::round(double(x[i])/s0),-127.,127.));rmax=std::max(rmax,std::abs(double(x[i])-double(q0[i])*s0));}
  s1=std::max(rmax/127.,1e-30);
  for(S i=0;i<n;++i){
   const double a=double(q0[i])*s0,r=double(x[i])-a;
   q1[i]=static_cast<int8_t>(std::clamp(std::round(r/s1),-127.,127.));
   const double b=double(q1[i])*s1;
   // Conservative binary64 residual guard; does not certify the final FP32 sum.
   const double e=std::abs(r-b)+8*std::numeric_limits<double>::epsilon()*(std::abs(double(x[i]))+std::abs(a)+std::abs(b))+1e-300;
   error=std::max(error,e);
  }
  return std::isfinite(error);
 }
};
#ifdef GTC_NEOX_AVX
template<class T> __attribute__((target("avx2,fma")))
void unpack_scaled(const T*w,float*out,S n,float scale){
 const auto s=_mm256_set1_ps(scale);S i=0;
 for(;i+8<=n;i+=8)_mm256_storeu_ps(out+i,_mm256_mul_ps(load_quant(w+i),s));
 for(;i<n;++i)out[i]=float(w[i])*scale;
}
__attribute__((target("avx2,fma")))
void unpack4_scaled(const uint8_t*w,float*out,S n,float scale){
 const auto s=_mm256_set1_ps(scale);S i=0;
 for(;i+8<=n;i+=8)_mm256_storeu_ps(out+i,_mm256_mul_ps(load4(w+i/2),s));
 for(;i<n;++i)out[i]=float(nibble(w[i/2],i))*scale;
}
#endif
struct Matrix{
 bool grouped64=false;
 S o=0,n=0;int bits=0;std::vector<float> f,s,b;std::vector<int8_t> q;std::vector<int16_t> q16;
 std::vector<double> l1;std::vector<int32_t> shift_sums;
 std::vector<uint8_t> q4,kind;std::vector<S> offset;S filled=0;
 bool init(const float*w,const float*bias,S out,S in,int precision){
  o=out;n=in;bits=precision;if(bias)b.assign(bias,bias+o);
  if(bits==32)f.assign(w,w+o*n);
  else{
   if(bits==8){q.resize(o*n);}else{q16.resize(o*n);}
   s.resize(o);
   const float limit=bits==8?127.f:32767.f;
   for(S j=0;j<o;++j){
    float a=0;for(S i=0;i<n;++i)a=std::max(a,std::abs(w[j*n+i]));
    s[j]=std::max(a/limit,1e-30f);
    for(S i=0;i<n;++i){const float z=std::max(-limit,std::min(limit,std::round(w[j*n+i]/s[j])));
     if(bits==8)q[j*n+i]=static_cast<int8_t>(z);else q16[j*n+i]=static_cast<int16_t>(z);}
   }
  }
  return true;
 }
 bool ready()const{return bits!=0&&(bits!=1||filled==o);}
 void lookup(S row,float*out)const{
  if(grouped64){
   for(S i=0;i<n;++i)out[i]=float(q[row*n+i])*s[(row*n+i)/64];
   return;
  }
  if(bits==1){const S j=offset[row];for(S i=0;i<n;++i){out[i]=kind[row]==32?f[j*n+i]:(kind[row]==4?float(nibble(q4[j*((n+1)/2)+i/2],i)):kind[row]==16?float(q16[j*n+i]):float(q[j*n+i]))*s[row];}return;}
  for(S i=0;i<n;++i)out[i]=bits==32?f[row*n+i]:(bits==8?float(q[row*n+i]):float(q16[row*n+i]))*s[row];
 }
 void lookup_fast(S row,float*out,bool avx)const{
#ifdef GTC_NEOX_AVX
  if(avx){
   if(grouped64){
    for(S i=0;i<n;i+=64)unpack_scaled(q.data()+row*n+i,out+i,64,s[(row*n+i)/64]);
    return;
   }
   const S j=bits==1?offset[row]:row;const int k=bits==1?kind[row]:bits;
   if(k==32){std::copy_n(f.data()+j*n,n,out);return;}
   if(k==4){unpack4_scaled(q4.data()+j*((n+1)/2),out,n,s[row]);return;}
   if(k==8){unpack_scaled(q.data()+j*n,out,n,s[row]);return;}
   if(k==16){unpack_scaled(q16.data()+j*n,out,n,s[row]);return;}
  }
#else
  (void)avx;
#endif
  lookup(row,out);
 }
 size_t bytes()const{return sizeof(float)*(f.size()+s.size()+b.size())+q.size()+sizeof(int16_t)*q16.size()+q4.size()+kind.size()+sizeof(S)*offset.size()+sizeof(double)*l1.size()+sizeof(int32_t)*shift_sums.size();}
 size_t capacity_bytes()const{return sizeof(float)*(f.capacity()+s.capacity()+b.capacity())+q.capacity()+sizeof(int16_t)*q16.capacity()+q4.capacity()+kind.capacity()+sizeof(S)*offset.capacity()+sizeof(double)*l1.capacity()+sizeof(int32_t)*shift_sums.capacity();}
};
#ifdef GTC_NEOX_AVX
// Each cache line holds 32 output channels for a single input feature.
// Convert once per row group, keep all accumulators in registers.
template<int R> __attribute__((target("avx512f,avx512bw,fma")))
void panel32(const int16_t*w,const float*x,float*y,S n,S stride,const float*scale,const float*bias){
 __m512 lo[R],hi[R];
 for(int r=0;r<R;++r)lo[r]=hi[r]=_mm512_setzero_ps();
 for(S i=0;i<n;++i){
  const auto a=_mm512_maskz_cvtepi32_ps(0xffff,_mm512_maskz_cvtepi16_epi32(0xffff,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+32*i))));
  const auto b=_mm512_maskz_cvtepi32_ps(0xffff,_mm512_maskz_cvtepi16_epi32(0xffff,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+32*i+16))));
  for(int r=0;r<R;++r){
   const auto v=_mm512_set1_ps(x[r*n+i]);
   lo[r]=_mm512_fmadd_ps(a,v,lo[r]);
   hi[r]=_mm512_fmadd_ps(b,v,hi[r]);
  }
 }
 for(int r=0;r<R;++r){
  auto a=_mm512_mul_ps(lo[r],_mm512_loadu_ps(scale));
  auto b=_mm512_mul_ps(hi[r],_mm512_loadu_ps(scale+16));
  if(bias){a=_mm512_add_ps(a,_mm512_loadu_ps(bias));b=_mm512_add_ps(b,_mm512_loadu_ps(bias+16));}
  _mm512_storeu_ps(y+r*stride,a);_mm512_storeu_ps(y+r*stride+16,b);
 }
}
// Bounded AVX2 transient panel: 16 output channels for a feature.
// A packed integer coefficient is converted once and reused over token
// rows. No persistent duplicate model copy. As with panel32, sequential
// FMA over features differs from the row-dot reduction order; opt-in
// model quality validation remains required.
template<int R> __attribute__((target("avx2,fma")))
void panel16_stream(const int16_t*w,const float*x,float*y,S n,S stride,const float*scale,const float*bias){
 __m256 lo[R],hi[R];
 for(int r=0;r<R;++r)lo[r]=hi[r]=_mm256_setzero_ps();
 for(S i=0;i<n;++i){
  const auto a=_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+16*i))));
  const auto b=_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+16*i+8))));
  for(int r=0;r<R;++r){const auto v=_mm256_set1_ps(x[r*n+i]);lo[r]=_mm256_fmadd_ps(a,v,lo[r]);hi[r]=_mm256_fmadd_ps(b,v,hi[r]);}
 }
 const auto sa=_mm256_loadu_ps(scale),sb=_mm256_loadu_ps(scale+8);
 const auto ba=bias?_mm256_loadu_ps(bias):_mm256_setzero_ps(),bb=bias?_mm256_loadu_ps(bias+8):_mm256_setzero_ps();
 for(int r=0;r<R;++r){
  _mm256_storeu_ps(y+r*stride,_mm256_add_ps(_mm256_mul_ps(lo[r],sa),ba));
  _mm256_storeu_ps(y+r*stride+8,_mm256_add_ps(_mm256_mul_ps(hi[r],sb),bb));
 }
}
#endif
struct Engine{
 S v,d,h,l,m,rot,cap,hd,pos=0,block_rows;int threads=1;float eps;bool parallel,tied;
 std::vector<float> long_scores;
 std::vector<std::vector<int16_t>> panels;
 std::vector<int16_t> stream_panels;S stream_min_rows=32;
 std::vector<Matrix> matrices;std::vector<std::vector<float>> norms;
 std::vector<float> keys,values,cosine,sine,x,u,qkv,query,att,attout,hidden,mlp,score,output;
 std::vector<float> bx,bu,bqkv,batt,battout,bhidden,bmlp,batch_scores;
 using FD=float(*)(const float*,const float*,S);using QD=float(*)(const int8_t*,const float*,S);
 FD fd=dot_f;QD qd=dot_q<int8_t>;
 using Q16D=float(*)(const int16_t*,const float*,S);Q16D q16d=dot_q<int16_t>;bool avx=false;bool vnni=false;double residual_atol=0;uint64_t residual_rows=0,fallback_rows=0;ResidualInput prepared;std::vector<ResidualInput> batch_prepared;bool residual_prefill=false;bool blas_prefill=false;bool prune_final=false;uint64_t pruned_final_rows=0;S blas_rows=128;std::vector<float> blas_workspace;
 using Q4D=float(*)(const uint8_t*,const float*,S);Q4D q4d=dot4;
 Engine(S V,S D,S H,S L,S M,S R,S C,float E,float theta,bool P,bool T):
 v(V),d(D),h(H),l(L),m(M),rot(R),cap(C),hd(D/H),block_rows(std::min(S(256),C)),eps(E),parallel(P),tied(T),
 matrices(2+4*L),norms(L+1),keys(L*C*D),values(L*C*D),cosine(C*(R/2)),sine(C*(R/2)),
 x(D),u(D),qkv(3*D),query(D),att(D),attout(D),hidden(M),mlp(D),score(C),output(V),bx(block_rows*D),bu(block_rows*D),bqkv(block_rows*3*D),batt(block_rows*D),battout(block_rows*D),bhidden(block_rows*M),bmlp(block_rows*D),batch_scores(8*C){
#ifdef GTC_NEOX_AVX
 if(__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma")){fd=dot_f_avx;qd=dot_q_avx<int8_t>;q16d=dot_q_avx<int16_t>;q4d=dot4_avx;avx=true;}
#endif
#ifdef GTC_NEOX_VNNI
 vnni=__builtin_cpu_supports("avx512vnni")&&__builtin_cpu_supports("avx512vl")&&__builtin_cpu_supports("avx512bw")&&avx;
#endif
 for(S j=0;j<rot/2;++j){const float freq=static_cast<float>(std::pow(double(theta),-2.*double(j)/double(rot)));
  for(S p=0;p<cap;++p){const float t=float(p)*freq;cosine[p*(rot/2)+j]=std::cos(t);sine[p*(rot/2)+j]=std::sin(t);}
 }
 }
 bool ready()const{
  for(S j=0;j<matrices.size();++j){if(j==1&&tied)continue;if(!matrices[j].ready())return false;}
  return std::all_of(norms.begin(),norms.end(),[](const auto& a){return !a.empty();});
 }
 float rowdot(const Matrix&a,S j,const float*in)const{
  if(a.grouped64){
   float z=0;
   for(S i=0;i<a.n;i+=64)z+=qd(a.q.data()+j*a.n+i,in+i,64)*a.s[(j*a.n+i)/64];
   return z;
  }
  if(a.bits==1){const S k=a.offset[j];switch(a.kind[j]){
   case 32:return fd(a.f.data()+k*a.n,in,a.n);
   case 4:return q4d(a.q4.data()+k*((a.n+1)/2),in,a.n)*a.s[j];
   case 16:return q16d(a.q16.data()+k*a.n,in,a.n)*a.s[j];
   default:return qd(a.q.data()+k*a.n,in,a.n)*a.s[j];
  }}
  return a.bits==32?fd(a.f.data()+j*a.n,in,a.n):(a.bits==8?qd(a.q.data()+j*a.n,in,a.n):q16d(a.q16.data()+j*a.n,in,a.n))*a.s[j];
 }
 bool set_residual(double tol,bool prefill){
  if(!std::isfinite(tol)||tol<0||tol>0.1||pos||!ready()||(prefill&&tol>0&&(blas_prefill||!panels.empty()||!stream_panels.empty())))return false;
  if(tol&&std::any_of(matrices.begin(),matrices.end(),[](const Matrix&a){return a.grouped64;}))return false;
  // Stage all allocations and metadata before publishing the new policy.
  // A failed allocation leaves the previously usable engine unchanged.
  const bool eligible=std::any_of(matrices.begin(),matrices.end(),[](const Matrix&a){return !a.q.empty()||!a.q4.empty();});
  ResidualInput next;std::vector<ResidualInput> next_batch;
  std::vector<std::vector<double>> bounds(matrices.size());
  std::vector<std::vector<int32_t>> shifts(matrices.size());
  if(tol&&avx&&eligible){
   const S maxn=std::max(d,m);next.q0.reserve(maxn);next.q1.reserve(maxn);
   if(prefill){next_batch.resize(block_rows);for(auto&p:next_batch){p.q0.reserve(maxn);p.q1.reserve(maxn);}}
   for(S index=0;index<matrices.size();++index){
    const auto&a=matrices[index];if(a.q.empty()&&a.q4.empty())continue;
    auto&b=bounds[index];auto&ss=shifts[index];b.resize(a.o);if(vnni)ss.resize(a.o);
    for(S j=0;j<a.o;++j){
     const int bits=a.bits==1?a.kind[j]:a.bits;const S k=a.bits==1?a.offset[j]:j;
     if(bits!=4&&bits!=8)continue;
     int64_t s0=0;int32_t shift_sum=0;
     for(S i=0;i<a.n;++i){const int v0=bits==4?nibble(a.q4[k*((a.n+1)/2)+i/2],i):int(a.q[k*a.n+i]);s0+=std::abs(v0);if(i<a.n/32*32)shift_sum+=128*v0;}
     if(vnni)ss[j]=shift_sum;
     b[j]=std::nextafter(double(s0)*double(a.s[j]),std::numeric_limits<double>::infinity());
    }
   }
  }
  for(S index=0;index<matrices.size();++index){matrices[index].l1.swap(bounds[index]);matrices[index].shift_sums.swap(shifts[index]);}
  prepared=std::move(next);batch_prepared.swap(next_batch);
  residual_atol=tol;residual_prefill=prefill&&tol>0&&avx&&eligible;residual_rows=fallback_rows=0;
  return true;
 }
 void mat(const Matrix&a,const float*in,float*out){
  const bool attempt=avx&&residual_atol>0&&!a.l1.empty()&&prepared.prepare(in,a.n);
  uint64_t used=0,skipped=0;
#ifdef GTC_NEOX_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads>1 && a.o*a.n>=262144) reduction(+:used,skipped)
#endif
  for(S j=0;j<a.o;++j){
   float z=0;bool admitted=false;
#ifdef GTC_NEOX_AVX
   const int bits=a.bits==1?a.kind[j]:a.bits;
   if(attempt&&(bits==4||bits==8)){
    if(std::nextafter(prepared.error*a.l1[j],std::numeric_limits<double>::infinity())<=residual_atol){
     const S k=a.bits==1?a.offset[j]:j;const uint8_t*w=bits==4?a.q4.data()+k*((a.n+1)/2):reinterpret_cast<const uint8_t*>(a.q.data()+k*a.n);
     int32_t q0,q1;
#ifdef GTC_NEOX_VNNI
     if(vnni)pair_dot(prepared.q0.data(),prepared.q1.data(),w,a.n,bits,q0,q1,a.shift_sums[j]);else
#endif
     pair_dot_avx2(prepared.q0.data(),prepared.q1.data(),w,a.n,bits,q0,q1);
     z=float((double(q0)*prepared.s0+double(q1)*prepared.s1)*double(a.s[j]));
     admitted=std::isfinite(z);
    }
    if(admitted)++used;else ++skipped;
   }
#else
   (void)attempt;
#endif
   if(!admitted)z=rowdot(a,j,in);
   out[j]=z+(a.b.empty()?0.f:a.b[j]);
  }
  residual_rows+=used;fallback_rows+=skipped;
 }
 void norm(const float*g,const float*b,const float*in,float*out)const{
  double mean=0,var=0;for(S i=0;i<d;++i)mean+=in[i];mean/=double(d);
  for(S i=0;i<d;++i){const double z=double(in[i])-mean;var+=z*z;}
  const double inv=1/std::sqrt(var/double(d)+double(eps));
  for(S i=0;i<d;++i)out[i]=float((double(in[i])-mean)*inv)*g[i]+b[i];
 }
 void rope(float*a,S at)const{
  for(S j=0;j<rot/2;++j){const float c=cosine[at*(rot/2)+j],s=sine[at*(rot/2)+j],x0=a[j],x1=a[j+rot/2];a[j]=x0*c-x1*s;a[j+rot/2]=x1*c+x0*s;}
 }
 bool token(S id,bool emit){
  matrices[0].lookup(id,x.data());const float scale=1/std::sqrt(float(hd));
  for(S layer=0;layer<l;++layer){
   const auto&n=norms[layer];const S slot=2+layer*4;
   norm(n.data(),n.data()+d,x.data(),u.data());mat(matrices[slot],u.data(),qkv.data());
   float*kc=keys.data()+layer*cap*d;float*vc=values.data()+layer*cap*d;
   for(S j=0;j<h;++j){
    float*q0=qkv.data()+j*3*hd;float*k0=q0+hd;float*v0=k0+hd;
    rope(q0,pos);rope(k0,pos);
    std::copy(q0,q0+hd,query.data()+j*hd);
    std::copy(k0,k0+hd,kc+pos*d+j*hd);std::copy(v0,v0+hd,vc+pos*d+j*hd);
   }
   if(prune_final&&!emit&&layer+1==l){
    if(!std::all_of(qkv.begin(),qkv.end(),[](float z){return std::isfinite(z);}))return false;
    ++pruned_final_rows;continue;
   }
   for(S j=0;j<h;++j){
    float mx=-std::numeric_limits<float>::infinity();
    for(S t=0;t<=pos;++t){score[t]=fd(query.data()+j*hd,kc+t*d+j*hd,hd)*scale;mx=std::max(mx,score[t]);}
    double den=0;for(S t=0;t<=pos;++t){score[t]=std::exp(score[t]-mx);den+=score[t];}
    float*out=att.data()+j*hd;std::fill(out,out+hd,0.f);
    for(S t=0;t<=pos;++t){const float p=float(score[t]/den);for(S i=0;i<hd;++i)out[i]+=p*vc[t*d+j*hd+i];}
   }
   mat(matrices[slot+1],att.data(),attout.data());
   if(!parallel){for(S i=0;i<d;++i)x[i]+=attout[i];}
   norm(n.data()+2*d,n.data()+3*d,x.data(),u.data());mat(matrices[slot+2],u.data(),hidden.data());
   for(float&a:hidden)a=0.5f*a*(1+std::erf(a*0.7071067811865475f));
   mat(matrices[slot+3],hidden.data(),mlp.data());
   for(S i=0;i<d;++i)x[i]+=parallel?attout[i]+mlp[i]:mlp[i];
  }
  if(!std::all_of(x.begin(),x.end(),[](float z){return std::isfinite(z);}))return false;
  if(emit){const auto&n=norms[l];norm(n.data(),n.data()+d,x.data(),u.data());mat(matrices[tied?0:1],u.data(),output.data());
   if(!std::all_of(output.begin(),output.end(),[](float z){return std::isfinite(z);}))return false;}
  ++pos;return true;
 }
 
 bool prepare_panels(){
#ifdef GTC_NEOX_AVX
  if(!avx||!__builtin_cpu_supports("avx512f")||!__builtin_cpu_supports("avx512bw")
     ||pos||!ready()||blas_prefill||residual_prefill||!panels.empty()||!stream_panels.empty())return false;
  // Opt-in persistent copy, capped at 128 MiB. Keep decode layout intact.
  S total=0;
  std::vector<std::vector<int16_t>> next(matrices.size());
  for(S index=0;index<matrices.size();++index){
   if(index==(tied?1:0))continue;
   const Matrix&a=matrices[index];
   if(a.grouped64||a.bits==32||a.o%32||a.o*a.n>67108864-total)continue;
   auto&p=next[index];p.resize(a.o*a.n);total+=p.size();
   for(S j=0;j<a.o;++j){
    const S k=a.bits==1?a.offset[j]:j;
    const int bits=a.bits==1?a.kind[j]:a.bits;
    if(bits==32)continue; // overwritten with the FP32 dot after projection
    for(S i=0;i<a.n;++i)
     p[(j/32*a.n+i)*32+j%32]=bits==16?a.q16[k*a.n+i]:bits==8?a.q[k*a.n+i]:
        nibble(a.q4[k*((a.n+1)/2)+i/2],i);
   }
  }
  if(!total)return false;
  panels.swap(next);return true;
#else
  return false;
#endif
 }
 bool set_stream_panels(bool enabled,S min_rows){
  if(pos||!ready()||min_rows<8||min_rows>256||(enabled&&(!avx||blas_prefill||residual_prefill||!panels.empty())))return false;
  if(enabled){
#ifdef GTC_NEOX_AVX
   const S count=S(threads)*16*std::max(d,m);
   if(count>2097152)return false; // <= 4 MiB, no persistent model expansion
   std::vector<int16_t> scratch(count);stream_panels.swap(scratch);stream_min_rows=min_rows;
   return true;
#else
   return false;
#endif
  }
  std::vector<int16_t>().swap(stream_panels);return true;
 }
 bool set_blas(bool enabled,S tile=128){
  if(pos||!ready()||(enabled&&(residual_prefill||!panels.empty()||!stream_panels.empty()))||tile<32||tile>1024||tile*std::max(d,m)>2097152)return false;
#ifdef GTC_NEOX_BLAS
  if(enabled){
   if(openblas_get_num_threads()!=threads)return false;
   // Allocate before changing the active policy; replacement is bounded.
   std::vector<float> scratch(tile*std::max(d,m));
   // Long causal attention reuses one head of up to 64 queries, at most
   // 8 MiB beyond the bounded projection workspace.
   std::vector<float> scores(cap>2048?64*cap:0);
   long_scores.swap(scores);blas_workspace.swap(scratch);blas_rows=tile;blas_prefill=true;
  }else{std::vector<float>().swap(long_scores);blas_prefill=false;blas_rows=128;std::vector<float>().swap(blas_workspace);}
  return true;
#else
  (void)tile;return !enabled;
#endif
 }
 void mat_batch(const Matrix&a,const float*in,float*out,S rows){
#ifdef GTC_NEOX_AVX
  if(rows>=stream_min_rows&&!stream_panels.empty()&&!a.grouped64&&a.bits!=32&&a.o%16==0&&a.o*a.n>=65536){
#ifdef GTC_NEOX_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads>1 && a.o*a.n*rows>=262144)
#endif
   for(S j=0;j<a.o;j+=16){
    S worker=0;
#ifdef GTC_NEOX_OPENMP
    worker=S(omp_get_thread_num());
#endif
    int16_t*w=stream_panels.data()+worker*16*std::max(d,m);
    // Pack by output lane; all reads use the original exact quantized
    // coefficients. FP32 rows remain on their existing row-dot path.
    for(S k=0;k<16;++k){
     const S row=j+k,u=a.bits==1?a.offset[row]:row;
     const int bits=a.bits==1?a.kind[row]:a.bits;
     if(bits==16){const auto*p=a.q16.data()+u*a.n;for(S i=0;i<a.n;++i)w[i*16+k]=p[i];}
     else if(bits==8){const auto*p=a.q.data()+u*a.n;for(S i=0;i<a.n;++i)w[i*16+k]=p[i];}
     else if(bits==4){const auto*p=a.q4.data()+u*((a.n+1)/2);for(S i=0;i<a.n;++i)w[i*16+k]=int16_t(nibble(p[i/2],i));}
     else for(S i=0;i<a.n;++i)w[i*16+k]=0;
    }
    const float*b=a.b.empty()?nullptr:a.b.data()+j;
    S r=0;
    for(;r+6<=rows;r+=6)panel16_stream<6>(w,in+r*a.n,out+r*a.o+j,a.n,a.o,a.s.data()+j,b);
    if(r+4<=rows){panel16_stream<4>(w,in+r*a.n,out+r*a.o+j,a.n,a.o,a.s.data()+j,b);r+=4;}
    if(r+2<=rows){panel16_stream<2>(w,in+r*a.n,out+r*a.o+j,a.n,a.o,a.s.data()+j,b);r+=2;}
    for(;r<rows;++r)panel16_stream<1>(w,in+r*a.n,out+r*a.o+j,a.n,a.o,a.s.data()+j,b);
    if(a.bits==1)for(S k=j;k<j+16;++k)if(a.kind[k]==32)
     for(S t=0;t<rows;++t)out[t*a.o+k]=rowdot(a,k,in+t*a.n)+(a.b.empty()?0.f:a.b[k]);
   }
   return;
  }
  if(rows>=4&&!panels.empty()&&!panels[&a-matrices.data()].empty()){
   const auto&p=panels[&a-matrices.data()];
#ifdef GTC_NEOX_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads>1 && a.o*a.n*rows>=262144)
#endif
   for(S j=0;j<a.o;j+=32){
    const auto*w=p.data()+j*a.n;
    const float*b=a.b.empty()?nullptr:a.b.data()+j;
    S r=0;
    for(;r+12<=rows;r+=12)panel32<12>(w,in+r*a.n,out+r*a.o+j,a.n,a.o,a.s.data()+j,b);
    if(r+8<=rows){
     panel32<8>(w,in+r*a.n,out+r*a.o+j,a.n,a.o,a.s.data()+j,b);
     r+=8;
    }
    for(;r+4<=rows;r+=4)panel32<4>(w,in+r*a.n,out+r*a.o+j,a.n,a.o,a.s.data()+j,b);
    for(;r<rows;++r)panel32<1>(w,in+r*a.n,out+r*a.o+j,a.n,a.o,a.s.data()+j,b);
    if(a.bits==1)for(S k=j;k<j+32;++k)if(a.kind[k]==32)
     for(S t=0;t<rows;++t)out[t*a.o+k]=rowdot(a,k,in+t*a.n)+(a.b.empty()?0.f:a.b[k]);
   }
   return;
  }
#endif
#ifdef GTC_NEOX_BLAS
  if(blas_prefill&&rows>=4&&a.o*a.n>=65536){
   if(a.bits==32){
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,int(rows),int(a.o),int(a.n),1.f,in,int(a.n),a.f.data(),int(a.n),0.f,out,int(a.o));
    if(!a.b.empty())for(S r=0;r<rows;++r)for(S k=0;k<a.o;++k)out[r*a.o+k]+=a.b[k];
    return;
   }
   for(S j=0;j<a.o;j+=blas_rows){
    const S count=std::min(blas_rows,a.o-j);
#ifdef GTC_NEOX_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads>1 && count*a.n>=262144)
#endif
    for(S k=0;k<count;++k)a.lookup_fast(j+k,blas_workspace.data()+k*a.n,avx);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,int(rows),int(count),int(a.n),1.f,in,int(a.n),blas_workspace.data(),int(a.n),0.f,out+j,int(a.o));
    if(!a.b.empty())for(S r=0;r<rows;++r)for(S k=0;k<count;++k)out[r*a.o+j+k]+=a.b[j+k];
   }
   return;
  }
#endif
  if(residual_prefill&&avx&&residual_atol>0&&!a.l1.empty()){
   bool valid[256]={};for(S r=0;r<rows;++r)valid[r]=batch_prepared[r].prepare(in+r*a.n,a.n);
#ifndef GTC_NEOX_AVX
   (void)valid;
#endif
   uint64_t used=0,skipped=0;
#ifdef GTC_NEOX_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads>1 && a.o*a.n*rows>=262144) reduction(+:used,skipped)
#endif
   for(S j=0;j<a.o;++j){
    const int bits=a.bits==1?a.kind[j]:a.bits;
    const float bias=a.b.empty()?0.f:a.b[j];
    for(S r0=0;r0<rows;r0+=4){
     const S count=std::min(tile_max,rows-r0);bool ok[tile_max]={};float tmp[tile_max]={};
#ifdef GTC_NEOX_AVX
     if(bits==32||bits==16){
      const S k=a.bits==1?a.offset[j]:j;
      if(bits==32)tile_float(a.f.data()+k*a.n,in+r0*a.n,a.n,count,tmp);
      else{tile_quant(a.q16.data()+k*a.n,in+r0*a.n,a.n,count,tmp);for(S t=0;t<count;++t)tmp[t]*=a.s[j];}
      for(S t=0;t<count;++t)out[(r0+t)*a.o+j]=tmp[t]+bias;
      continue;
     }
     if(bits==4||bits==8){
      const S k=a.bits==1?a.offset[j]:j;const uint8_t*w=bits==4?a.q4.data()+k*((a.n+1)/2):reinterpret_cast<const uint8_t*>(a.q.data()+k*a.n);
      const int8_t*pa[tile_max];const int8_t*pb[tile_max];S idx[tile_max],n0=0;
      for(S t=0;t<count;++t){
       const auto&p=batch_prepared[r0+t];
       if(valid[r0+t]&&std::nextafter(p.error*a.l1[j],std::numeric_limits<double>::infinity())<=residual_atol){idx[n0]=t;pa[n0]=p.q0.data();pb[n0]=p.q1.data();++n0;}
      }
      if(n0){
       int32_t z0[tile_max],z1[tile_max];
#ifdef GTC_NEOX_VNNI
       if(vnni)pair_tile_vnni(pa,pb,w,a.n,bits,n0,z0,z1,a.shift_sums[j]);else
#endif
       pair_tile_avx2(pa,pb,w,a.n,bits,n0,z0,z1);
       for(S i=0;i<n0;++i){const S t=idx[i];const auto&p=batch_prepared[r0+t];tmp[t]=float((double(z0[i])*p.s0+double(z1[i])*p.s1)*double(a.s[j]));ok[t]=std::isfinite(tmp[t]);}
      }else{
       // When every activation fails admission, preserve the efficient float tile.
       if(bits==4)tile4(w,in+r0*a.n,a.n,count,tmp);
       else tile_quant(reinterpret_cast<const int8_t*>(w),in+r0*a.n,a.n,count,tmp);
       for(S t=0;t<count;++t)out[(r0+t)*a.o+j]=tmp[t]*a.s[j]+bias;
       skipped+=count;continue;
      }
     }
#endif
     for(S t=0;t<count;++t){
      if(ok[t])++used;else{if(bits==4||bits==8)++skipped;tmp[t]=rowdot(a,j,in+(r0+t)*a.n);}
      out[(r0+t)*a.o+j]=tmp[t]+bias;
     }
    }
   }
   residual_rows+=used;fallback_rows+=skipped;return;
  }
#ifdef GTC_NEOX_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads>1 && a.o*a.n*rows>=262144)
#endif
  for(S j=0;j<a.o;++j){
   const float bias=a.b.empty()?0.f:a.b[j];
   for(S r0=0;r0<rows;r0+=4){
    const S count=std::min(tile_max,rows-r0);float tmp[tile_max];
#ifdef GTC_NEOX_AVX
    if(avx&&(a.bits==32||(a.bits==1&&a.kind[j]==32))){
     const S k=a.bits==1?a.offset[j]:j;tile_float(a.f.data()+k*a.n,in+r0*a.n,a.n,count,tmp);
    }else if(avx&&a.bits==1&&a.kind[j]!=32){
     const S k=a.offset[j];
     if(a.kind[j]==4)tile4(a.q4.data()+k*((a.n+1)/2),in+r0*a.n,a.n,count,tmp);
     else if(a.kind[j]==16)tile_quant(a.q16.data()+k*a.n,in+r0*a.n,a.n,count,tmp);
     else tile_quant(a.q.data()+k*a.n,in+r0*a.n,a.n,count,tmp);
     for(S t=0;t<count;++t)tmp[t]*=a.s[j];
    }else if(avx&&!a.grouped64&&(a.bits==8||a.bits==16)){
     if(a.bits==8)tile_quant(a.q.data()+j*a.n,in+r0*a.n,a.n,count,tmp);
     else tile_quant(a.q16.data()+j*a.n,in+r0*a.n,a.n,count,tmp);
     for(S t=0;t<count;++t)tmp[t]*=a.s[j];
    }else
#endif
    for(S t=0;t<count;++t){
     const float*x0=in+(r0+t)*a.n;
     tmp[t]=rowdot(a,j,x0);
    }
    for(S t=0;t<count;++t)out[(r0+t)*a.o+j]=tmp[t]+bias;
   }
  }
 }
 bool batch(const int64_t*ids,S rows,float*out,S emit_begin,S emit_count,bool single,S window=0){
  for(S row=0;row<rows;++row)matrices[0].lookup(S(ids[row]),bx.data()+row*d);
  const float scale=1/std::sqrt(float(hd));
  for(S layer=0;layer<l;++layer){
   const auto&n=norms[layer];const S slot=2+layer*4;
#ifdef GTC_NEOX_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads>1 && rows*d>=32768)
#endif
   for(S row=0;row<rows;++row)norm(n.data(),n.data()+d,bx.data()+row*d,bu.data()+row*d);
   mat_batch(matrices[slot],bu.data(),bqkv.data(),rows);
   float*kc=keys.data()+layer*cap*d;float*vc=values.data()+layer*cap*d;
   for(S row=0;row<rows;++row)for(S j=0;j<h;++j){
    float*q0=bqkv.data()+row*3*d+j*3*hd;float*k0=q0+hd;float*v0=k0+hd;
    const S position=window ? row%window : pos+row;
    rope(q0,position);rope(k0,position);
    std::copy(k0,k0+hd,kc+(pos+row)*d+j*hd);std::copy(v0,v0+hd,vc+(pos+row)*d+j*hd);
   }
   // The final layer's K/V is required for every row, but only emitted
   // positions need its post-QKV computation. Earlier layers remain full.
   const bool prune=prune_final&&layer+1==l&&emit_count<rows;
   const S per=window ? emit_count/(rows/window) : emit_count;
   const S first=prune&&!window?emit_begin:0,active=prune?emit_count:rows;
   if(prune){
    if(!finite_batch(bqkv.data(),rows*3*d))return false;
    pruned_final_rows+=rows-active;
    if(!active)continue;
    if(window){
     // QKV is complete. Compact only the residual stream in increasing
     // source order so that no later window can be overwritten.
     for(S w=0;w<rows/window;++w)
      std::memmove(bx.data()+w*per*d,bx.data()+(w*window+emit_begin)*d,per*d*sizeof(float));
    }
   }
#ifdef GTC_NEOX_BLAS
   if(!window&&active>=16&&active<=64&&pos>=256&&!long_scores.empty()){
    const S n=pos+first+active;
    for(S j=0;j<h;++j){
     float* weights=long_scores.data();
     cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,int(active),int(n),int(hd),
                 scale,bqkv.data()+first*3*d+j*3*hd,int(3*d),kc+j*hd,int(d),
                 0.f,weights,int(n));
#ifdef GTC_NEOX_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads>1 && active*n>=65536)
#endif
     for(S r=0;r<active;++r){
      float* q=weights+r*n;
      const S valid=pos+first+r+1;
      const float mx=*std::max_element(q,q+valid);
      double den=0;
      for(S t=0;t<valid;++t){q[t]=std::exp(q[t]-mx);den+=q[t];}
      const float inv=float(1./den);
      for(S t=0;t<valid;++t)q[t]*=inv;
      std::fill(q+valid,q+n,0.f);
     }
     cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,int(active),int(hd),int(n),
                 1.f,weights,int(n),vc+j*hd,int(d),0.f,batt.data()+j*hd,int(d));
    }
   }else
#endif
   {
#ifdef GTC_NEOX_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads>1 && active*d*(pos+rows)>=262144)
#endif
   for(S work=0;work<active*h;++work){
    const S local=work/h,j=work%h;
    const S row=prune&&window ? local/per*window+emit_begin+local%per : first+local;
    S worker=0;
#ifdef GTC_NEOX_OPENMP
    worker=S(omp_get_thread_num());
#endif
    float*scratch=batch_scores.data()+worker*cap;
    // Independent teacher-forced windows share projections, never attention.
    const S begin=window ? row-row%window : 0;
    const S end=pos+row;const float*q0=bqkv.data()+row*3*d+j*3*hd;float mx=-std::numeric_limits<float>::infinity();
    for(S t=begin;t<=end;++t){scratch[t]=fd(q0,kc+t*d+j*hd,hd)*scale;mx=std::max(mx,scratch[t]);}
    double den=0;for(S t=begin;t<=end;++t){scratch[t]=std::exp(scratch[t]-mx);den+=scratch[t];}
    float*z=batt.data()+local*d+j*hd;std::fill(z,z+hd,0.f);
    for(S t=begin;t<=end;++t){const float p=float(scratch[t]/den);for(S i=0;i<hd;++i)z[i]+=p*vc[t*d+j*hd+i];}
   }

   }
   mat_batch(matrices[slot+1],batt.data(),battout.data(),active);
   float*selected=bx.data()+first*d;
   if(!parallel){for(S i=0;i<active*d;++i)selected[i]+=battout[i];}
#ifdef GTC_NEOX_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads>1 && active*d>=32768)
#endif
   for(S row=0;row<active;++row)norm(n.data()+2*d,n.data()+3*d,selected+row*d,bu.data()+row*d);
   mat_batch(matrices[slot+2],bu.data(),bhidden.data(),active);
#ifdef GTC_NEOX_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads>1 && active*m>=16384)
#endif
   for(S i=0;i<active*m;++i){float&a=bhidden[i];a=.5f*a*(1+std::erf(a*.7071067811865475f));}
   mat_batch(matrices[slot+3],bhidden.data(),bmlp.data(),active);
   for(S i=0;i<active*d;++i)selected[i]+=parallel?battout[i]+bmlp[i]:bmlp[i];
  }
  if(!finite_batch(bx.data(),rows*d))return false;
  const auto&n=norms[l];const Matrix&head=matrices[tied?0:1];
  if(emit_count){
   if(single){
    norm(n.data(),n.data()+d,bx.data()+emit_begin*d,u.data());mat(head,u.data(),out);
   }else{
    const S per=window ? emit_count/(rows/window) : emit_count;
    for(S row=0;row<emit_count;++row){
     const S source=window&&prune_final ? row : emit_begin+(window ? row/per*window+row%per : row);
     norm(n.data(),n.data()+d,bx.data()+source*d,bu.data()+row*d);
    }
    mat_batch(head,bu.data(),out,emit_count);
   }
   if(!finite_batch(out,emit_count*v))return false;
  }
  pos+=rows;return true;
 }
};
bool finite(const float*p,S n){return p&&std::all_of(p,p+n,[](float a){return std::isfinite(a);});}
}
extern "C" void* gtc_neox_create_budget(S v,S d,S h,S l,S m,S rot,S cap,float eps,float theta,int parallel,int tied,S kv_budget){
 if(v<2||v>65536||d<4||d>4096||!h||h>d||d%h||!l||l>40||m<d||m>16384||rot<2||rot>d/h||rot%2||!cap||cap>32768||!std::isfinite(eps)||eps<=0||!std::isfinite(theta)||theta<=1||(parallel!=0&&parallel!=1)||(tied!=0&&tied!=1))return nullptr;
 if(kv_budget>1073741824||l*cap*d>kv_budget/(2*sizeof(float))||(2-S(tied))*v*d+l*(4*d*d+2*d*m)>8000000000ULL)return nullptr;
 try{return new Engine(v,d,h,l,m,rot,cap,eps,theta,parallel!=0,tied!=0);}catch(...){return nullptr;}
}
extern "C" void* gtc_neox_create(S v,S d,S h,S l,S m,S rot,S cap,float eps,float theta,int parallel,int tied){
 return gtc_neox_create_budget(v,d,h,l,m,rot,cap,eps,theta,parallel,tied,120000000);
}
extern "C" void gtc_neox_destroy(void*h){delete static_cast<Engine*>(h);}
extern "C" int gtc_neox_matrix(void*h,S slot,const float*w,S wn,const float*b,S bn,int bits){
 if(!h||(bits!=8&&bits!=16&&bits!=32))return 1;
 auto&e=*static_cast<Engine*>(h);if(e.pos||slot>=e.matrices.size()||e.matrices[slot].bits||(slot==1&&e.tied))return 1;
 S o=e.v,n=e.d;
 if(slot>=2){switch((slot-2)%4){case 0:o=3*e.d;break;case 1:o=e.d;break;case 2:o=e.m;break;default:o=e.d;n=e.m;break;}}
 if(wn!=o*n||!finite(w,wn)||(b?(bn!=o||slot<2||!finite(b,bn)):bn!=0))return 1;
 try{Matrix a;a.init(w,b,o,n,bits);e.matrices[slot]=std::move(a);return 0;}catch(...){return 2;}
}
extern "C" int gtc_neox_packed_begin(void*h,S slot,const float*b,S bn){
 if(!h)return 1;
 auto&e=*static_cast<Engine*>(h);
 if(e.pos||slot>=e.matrices.size()||e.matrices[slot].bits||(slot==1&&e.tied))return 1;
 S o=e.v,n=e.d;
 if(slot>=2){switch((slot-2)%4){case 0:o=3*e.d;break;case 1:o=e.d;break;case 2:o=e.m;break;default:o=e.d;n=e.m;break;}}
 if(b?(bn!=o||slot<2||!finite(b,bn)):bn!=0)return 1;
 try{Matrix a;a.o=o;a.n=n;a.bits=1;a.kind.resize(o);a.offset.resize(o);a.s.resize(o,1.f);if(b)a.b.assign(b,b+o);e.matrices[slot]=std::move(a);return 0;}catch(...){return 2;}
}
// One positive scale per 64 contiguous input features, body only. Begin
// supplies the validated bias and dimensions. Never mix with row uploads.
extern "C" int gtc_neox_grouped64(void*h,S slot,const int8_t*q,S count,const float*scales,S sn){
 if(!h||!q||!scales||slot<2)return 1;
 auto&e=*static_cast<Engine*>(h);
 if(e.pos||slot>=e.matrices.size())return 1;
 auto&a=e.matrices[slot];
 if(a.bits!=1||a.filled||a.n%64||count!=a.o*a.n||sn!=count/64)return 1;
 for(S i=0;i<sn;++i)
  if(!(scales[i]>0&&scales[i]<=std::numeric_limits<float>::max()/128.f))return 1;
 try{
  std::vector<int8_t> weights(q,q+count);
  std::vector<float> steps(scales,scales+sn);
  a.s.swap(steps);a.q.swap(weights);a.grouped64=true;a.bits=8;
  return 0;
 }catch(...){return 2;}
}
extern "C" int gtc_neox_packed_rows(void*h,S slot,const int64_t*ids,S count,const void*w,S wn,const float*s,S sn,int bits){
 if(!h||!ids||!w||!count||(bits!=4&&bits!=8&&bits!=16&&bits!=32))return 1;
 auto&e=*static_cast<Engine*>(h);if(e.pos||slot>=e.matrices.size())return 1;
 auto&a=e.matrices[slot];if(a.bits!=1||count>a.o-a.filled)return 1;
 const S stride=bits==4?(a.n+1)/2:a.n;
 if(wn!=count*stride||(bits==32?(s||sn||!finite(static_cast<const float*>(w),wn)):(!s||sn!=count||!finite(s,sn))))return 1;
 for(S i=0;i<count;++i){
  if(ids[i]<0||S(ids[i])>=a.o||a.kind[S(ids[i])]||(i&&ids[i]<=ids[i-1]))return 1;
  if(bits!=32&&(s[i]<=0||s[i]>std::numeric_limits<float>::max()/(bits==16?32768.f:128.f)))return 1;
 }
 try{
  const S base=bits==4?a.q4.size()/stride:bits==8?a.q.size()/stride:bits==16?a.q16.size()/stride:a.f.size()/stride;
  if(bits==4){const auto*p=static_cast<const uint8_t*>(w);a.q4.insert(a.q4.end(),p,p+wn);}
  else if(bits==8){const auto*p=static_cast<const int8_t*>(w);a.q.insert(a.q.end(),p,p+wn);}
  else if(bits==16){const auto*p=static_cast<const int16_t*>(w);a.q16.insert(a.q16.end(),p,p+wn);}
  else{const auto*p=static_cast<const float*>(w);a.f.insert(a.f.end(),p,p+wn);}
  for(S i=0;i<count;++i){const S j=S(ids[i]);a.kind[j]=uint8_t(bits);a.offset[j]=base+i;if(bits!=32)a.s[j]=s[i];}
  a.filled+=count;return 0;
 }catch(...){return 2;}
}
extern "C" int gtc_neox_norm(void*h,S layer,const float*x,S count){
 if(!h)return 1;
 auto&e=*static_cast<Engine*>(h);if(e.pos||layer>e.l||!e.norms[layer].empty()||count!=(layer==e.l?2:4)*e.d||!finite(x,count))return 1;
 try{e.norms[layer].assign(x,x+count);return 0;}catch(...){return 2;}
}
extern "C" size_t gtc_neox_weight_bytes(void*h){
 if(!h)return 0;
 auto&e=*static_cast<Engine*>(h);S n=0;
 for(const auto&m:e.matrices)n+=m.bytes();
 for(const auto&a:e.norms)n+=a.size()*sizeof(float);
 return n;
}
extern "C" int gtc_neox_buffer_capacity(void*h,uint64_t*out,S count){
 if(!h||!out||count!=5)return 1;
 const auto&e=*static_cast<Engine*>(h);
 uint64_t weights=0;for(const auto&a:e.matrices)weights+=a.capacity_bytes();
 for(const auto&p:e.panels)weights+=p.capacity()*sizeof(int16_t);
 for(const auto&a:e.norms)weights+=a.capacity()*sizeof(float);
 const uint64_t kv=(e.keys.capacity()+e.values.capacity())*sizeof(float);
 const uint64_t scratch=(e.long_scores.capacity()+e.cosine.capacity()+e.sine.capacity()+e.x.capacity()+e.u.capacity()+e.qkv.capacity()+e.query.capacity()+e.att.capacity()+e.attout.capacity()+e.hidden.capacity()+e.mlp.capacity()+e.score.capacity()+e.output.capacity()+e.bx.capacity()+e.bu.capacity()+e.bqkv.capacity()+e.batt.capacity()+e.battout.capacity()+e.bhidden.capacity()+e.bmlp.capacity()+e.batch_scores.capacity())*sizeof(float);
 uint64_t residual=e.prepared.q0.capacity()+e.prepared.q1.capacity();for(const auto&p:e.batch_prepared)residual+=p.q0.capacity()+p.q1.capacity();
 out[0]=weights;out[1]=kv;out[2]=scratch+e.stream_panels.capacity()*sizeof(int16_t);out[3]=residual;out[4]=e.blas_workspace.capacity()*sizeof(float);return 0;
}
extern "C" int gtc_neox_threads(void*h,int requested){
 if(!h||requested<1||requested>8)return 0;
 auto&e=*static_cast<Engine*>(h);
 if(!e.stream_panels.empty()&&requested!=e.threads)return 0;
#ifdef GTC_NEOX_OPENMP
 e.threads=requested;
#else
 e.threads=1;
#endif
 return e.threads;
}
extern "C" size_t gtc_neox_panels(void*h){
 if(!h)return 0;
 auto&e=*static_cast<Engine*>(h);
 try{
  if(!e.prepare_panels())return 0;
  S bytes=0;for(const auto&p:e.panels)bytes+=p.size()*sizeof(int16_t);
  return bytes;
 }catch(...){return 0;}
}
extern "C" int gtc_neox_stream_panels(void*h,int enabled,S min_rows){
 if(!h||(enabled!=0&&enabled!=1))return 1;
 try{return static_cast<Engine*>(h)->set_stream_panels(enabled!=0,min_rows)?0:1;}catch(...){return 2;}
}
extern "C" size_t gtc_neox_stream_panel_bytes(void*h){
 return h?static_cast<Engine*>(h)->stream_panels.capacity()*sizeof(int16_t):0;
}
extern "C" int gtc_neox_blas_available(void*h){
 if(!h)return 0;
#ifdef GTC_NEOX_BLAS
 return openblas_get_num_threads()==static_cast<Engine*>(h)->threads?1:0;
#else
 return 0;
#endif
}
extern "C" int gtc_neox_blas_prefill(void*h,int enabled){
 if(!h||(enabled!=0&&enabled!=1))return 1;
 try{return static_cast<Engine*>(h)->set_blas(enabled!=0)?0:1;}catch(...){return 2;}
}
extern "C" int gtc_neox_blas_config(void*h,int enabled,S tile){
 if(!h||(enabled!=0&&enabled!=1))return 1;
 try{return static_cast<Engine*>(h)->set_blas(enabled!=0,tile)?0:1;}catch(...){return 2;}
}
extern "C" S gtc_neox_blas_workspace_bytes(void*h){
 return h?static_cast<Engine*>(h)->blas_workspace.size()*sizeof(float):0;
}
extern "C" int gtc_neox_prune_final(void*h,int enabled){
 if(!h||(enabled!=0&&enabled!=1))return 1;
 auto&e=*static_cast<Engine*>(h);if(e.pos||!e.ready())return 1;
 e.prune_final=enabled!=0;e.pruned_final_rows=0;return 0;
}
extern "C" uint64_t gtc_neox_pruned_final_rows(void*h){
 return h?static_cast<Engine*>(h)->pruned_final_rows:0;
}
extern "C" int gtc_neox_residual(void*h,double atol,int prefill){
 if(!h||(prefill!=0&&prefill!=1))return 1;
 try{return static_cast<Engine*>(h)->set_residual(atol,prefill!=0)?0:1;}catch(...){return 2;}
}
extern "C" int gtc_neox_residual_stats(void*h,uint64_t*out,S n){
 if(!h||!out||n!=3)return 1;
 auto&e=*static_cast<Engine*>(h);out[0]=e.vnni?2:(e.avx?1:0);out[1]=e.residual_rows;out[2]=e.fallback_rows;return 0;
}
// Retain the first keep KV rows. Later rows are unreachable and overwritten
// before attention can read them. Usage counters include discarded work.
extern "C" int gtc_neox_rewind(void* h, S keep) {
 if (!h) return 1;
 auto& e = *static_cast<Engine*>(h);
 if (keep > e.pos) return 1;
 e.pos = keep;
 return 0;
}
extern "C" int gtc_neox_reset(void*h){if(!h)return 1;static_cast<Engine*>(h)->pos=0;return 0;}
namespace {
int run_range(void*h,const int64_t*ids,S count,float*out,S out_n,S first,S emit_count,bool single){
 if(!h||!ids||!out||!count||first>=count||!emit_count||emit_count>count-first)return 1;
 auto&e=*static_cast<Engine*>(h);
 if(!e.ready()||count>e.cap-e.pos||emit_count>20000000/e.v||out_n!=emit_count*e.v)return 1;
 for(S i=0;i<count;++i)if(ids[i]<0||S(ids[i])>=e.v)return 1;
 const S before=e.pos,end=first+emit_count;S written=0;
 const uint64_t prior_residual=e.residual_rows,prior_fallback=e.fallback_rows,prior_pruned=e.pruned_final_rows;
 const auto rollback=[&](){e.pos=before;e.residual_rows=prior_residual;e.fallback_rows=prior_fallback;e.pruned_final_rows=prior_pruned;return 2;};
 try{
 for(S i=0;i<count;){
  // Reuse each packed weight panel for the complete short prompt.
  const S rows=std::min(e.panels.empty()?S(64):e.block_rows,count-i);
  if(rows>=4){
   const S lo=std::max(i,first),hi=std::min(i+rows,end),take=hi>lo?hi-lo:0;
   if(!e.batch(ids+i,rows,out+written*e.v,take?lo-i:0,take,single)){return rollback();}
   written+=take;i+=rows;
  }else{
   const bool emit=i>=first&&i<end;
   if(!e.token(S(ids[i]),emit)){return rollback();}
   if(emit){std::copy(e.output.begin(),e.output.end(),out+written*e.v);++written;}
   ++i;
  }
 }
 if(written!=emit_count){return rollback();}
 return 0;
 }catch(...){return rollback();}
}
}
// Stateless, equal-length independent windows. The handle must be reset.
// No padding or cross-window keys. Output is [batch, count, vocab].
extern "C" int gtc_neox_windows(void*h,const int64_t*ids,S batch,S width,S first,S count,float*out,S out_n){
 if(!h||!ids||!out||!batch||!width||first>=width||!count||count>width-first)return 1;
 auto&e=*static_cast<Engine*>(h);
 if(!e.ready()||e.pos||batch>e.block_rows/width||out_n!=batch*count*e.v)return 1;
 for(S i=0;i<batch*width;++i)if(ids[i]<0||S(ids[i])>=e.v)return 1;
 const auto used=e.residual_rows,skipped=e.fallback_rows,pruned=e.pruned_final_rows;
 try{
  const bool ok=e.batch(ids,batch*width,out,first,batch*count,false,width);
  e.pos=0;
  if(ok)return 0;
 }catch(...){e.pos=0;}
 e.residual_rows=used;e.fallback_rows=skipped;e.pruned_final_rows=pruned;return 2;
}
extern "C" int gtc_neox_run(void*h,const int64_t*ids,S count,float*out,S out_n,int last){
 if(!count||(last!=0&&last!=1))return 1;
 return run_range(h,ids,count,out,out_n,last?count-1:0,last?1:count,last!=0);
}
extern "C" int gtc_neox_run_range(void*h,const int64_t*ids,S count,float*out,S out_n,S first,S emit_count){
 return run_range(h,ids,count,out,out_n,first,emit_count,false);
}

extern "C" int gtc_neox_test_integer_tile(const int8_t*x0,const int8_t*x1,const uint8_t*w,S n,S rows,int bits,int32_t*z0,int32_t*z1,int isa){
 if(!x0||!x1||!w||!z0||!z1||!n||n>16384||!rows||rows>tile_max||(bits!=4&&bits!=8)||(isa!=1&&isa!=2))return 1;
#ifdef GTC_NEOX_AVX
 if(!__builtin_cpu_supports("avx2"))return 3;
 const int8_t*a[tile_max],*b[tile_max];for(S i=0;i<rows;++i){a[i]=x0+i*n;b[i]=x1+i*n;}
 if(isa==1){pair_tile_avx2(a,b,w,n,bits,rows,z0,z1);return 0;}
#ifdef GTC_NEOX_VNNI
 if(__builtin_cpu_supports("avx512vnni")&&__builtin_cpu_supports("avx512vl")&&__builtin_cpu_supports("avx512bw")){int32_t shift_sum=0;for(S i=0;i<n/32*32;++i){const int v=bits==4?nibble(w[i/2],i):int(w[i])-((w[i]&128)?256:0);shift_sum+=128*v;}pair_tile_vnni(a,b,w,n,bits,rows,z0,z1,shift_sum);return 0;}
#endif
#endif
 return 3;
}

extern "C" int gtc_neox_test_float_dot(const float*x,const float*w,S n,float*out,int isa){
 if(!x||!w||!out||!n||n>16384||(isa!=0&&isa!=1)||!finite(x,n)||!finite(w,n))return 1;
 if(isa==0){*out=dot_f(w,x,n);return std::isfinite(*out)?0:2;}
#ifdef GTC_NEOX_AVX
 if(__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma")){*out=dot_f_avx(w,x,n);return std::isfinite(*out)?0:2;}
#endif
 return 3;
}

// Test hook: quantized weight dot products, as selected by the engine.
// bits 16/8 read int16/int8 weights; bits 4 reads (n+1)/2 packed nibbles.
// isa 0 is the scalar kernel, 1 the AVX2+FMA kernel (status 3 if absent).
extern "C" int gtc_neox_test_quant_dot(const void*w,int bits,const float*x,S n,float*out,int isa){
 if(!w||!x||!out||!n||n>16384||(bits!=4&&bits!=8&&bits!=16)||(isa!=0&&isa!=1)||!finite(x,n))return 1;
 if(isa==0){
  *out=bits==16?dot_q(static_cast<const int16_t*>(w),x,n):bits==8?dot_q(static_cast<const int8_t*>(w),x,n):dot4(static_cast<const uint8_t*>(w),x,n);
  return std::isfinite(*out)?0:2;
 }
#ifdef GTC_NEOX_AVX
 if(__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma")){
  *out=bits==16?dot_q_avx(static_cast<const int16_t*>(w),x,n):bits==8?dot_q_avx(static_cast<const int8_t*>(w),x,n):dot4_avx(static_cast<const uint8_t*>(w),x,n);
  return std::isfinite(*out)?0:2;
 }
#endif
 return 3;
}

// Test hook: one weight row against `rows` activation rows (row-major
// rows x n) through the register-tile kernels, for any row count. bits 32
// reads float weights, 16/8 integer weights, 4 packed nibbles. Status 3 when
// AVX2+FMA is unavailable (the tiles exist only on that path).
extern "C" int gtc_neox_test_tile(const void*w,int bits,const float*x,S n,S rows,float*out){
 if(!w||!x||!out||!n||n>16384||!rows||rows>64||(bits!=4&&bits!=8&&bits!=16&&bits!=32)||!finite(x,n*rows))return 1;
 if(bits==32&&!finite(static_cast<const float*>(w),n))return 1;
#ifdef GTC_NEOX_AVX
 if(__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma")){
  if(bits==32)tile_float(static_cast<const float*>(w),x,n,rows,out);
  else if(bits==16)tile_quant(static_cast<const int16_t*>(w),x,n,rows,out);
  else if(bits==8)tile_quant(static_cast<const int8_t*>(w),x,n,rows,out);
  else tile4(static_cast<const uint8_t*>(w),x,n,rows,out);
  return finite(out,rows)?0:2;
 }
#endif
 return 3;
}
