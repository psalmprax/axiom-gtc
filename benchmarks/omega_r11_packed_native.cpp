// Experimental CPU-only packed GF(2) tensor execution. No default dispatch.
#include <cstdint>
#include <cstddef>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif
extern "C" int omega_r11_avx512_available(){
#if defined(__x86_64__) && defined(__GNUC__)
 return __builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512vpopcntdq");
#else
 return 0;
#endif
}
extern "C" void omega_r11_scalar(const uint32_t* terms,size_t rank,const uint32_t* a,const uint32_t* b,size_t count,uint32_t* out){
 for(size_t i=0;i<count;++i){
  uint32_t z=0;
  for(size_t j=0;j<rank;++j) if((__builtin_popcount(terms[3*j]&a[i])&1)&&(__builtin_popcount(terms[3*j+1]&b[i])&1)) z^=terms[3*j+2];
  out[i]=z;
 }
}
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx512f,avx512vpopcntdq")))
static void vec(const uint32_t* terms,size_t rank,const uint32_t* a,const uint32_t* b,size_t count,uint32_t* out){
 const __m512i one=_mm512_set1_epi32(1);size_t i=0;
 for(;i+16<=count;i+=16){
  __m512i x=_mm512_loadu_si512(a+i),y=_mm512_loadu_si512(b+i),z=_mm512_setzero_si512();
  for(size_t j=0;j<rank;++j){
   __m512i l=_mm512_popcnt_epi32(_mm512_and_si512(x,_mm512_set1_epi32(terms[3*j])));
   __m512i r=_mm512_popcnt_epi32(_mm512_and_si512(y,_mm512_set1_epi32(terms[3*j+1])));
   __m512i parity=_mm512_and_si512(_mm512_and_si512(l,r),one);
   __mmask16 m=_mm512_cmpeq_epi32_mask(parity,one);
   z=_mm512_mask_xor_epi32(z,m,z,_mm512_set1_epi32(terms[3*j+2]));
  }
  _mm512_storeu_si512(out+i,z);
 }
 omega_r11_scalar(terms,rank,a+i,b+i,count-i,out+i);
}
#endif
extern "C" int omega_r11_dispatch(const uint32_t* terms,size_t rank,const uint32_t* a,const uint32_t* b,size_t count,uint32_t* out){
#if defined(__x86_64__) && defined(__GNUC__)
 if(omega_r11_avx512_available()){vec(terms,rank,a,b,count,out);return 1;}
#endif
 omega_r11_scalar(terms,rank,a,b,count,out);return 0;
}
