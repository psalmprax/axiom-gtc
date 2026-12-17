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

namespace {
#ifdef GTC_X86_SIMD
__attribute__((target("avx2,fma")))
void tiled4(const float*x,const uint8_t*w,float s,size_t n,size_t rows,float*out){
 __m256 accum[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
 // This helper is for INT4 only; INT8 has a separate path below.
 size_t i=0;const __m256 scale=_mm256_set1_ps(s);
 for(;i+8<=n;i+=8){
  uint32_t raw;std::memcpy(&raw,w+i/2,4);auto q=_mm_cvtsi32_si128(static_cast<int32_t>(raw));
  const auto mask=_mm_set1_epi8(15),sign=_mm_set1_epi8(8);
  q=_mm_unpacklo_epi8(_mm_and_si128(q,mask),_mm_and_si128(_mm_srli_epi16(q,4),mask));
  q=_mm_sub_epi8(_mm_xor_si128(q,sign),sign);
  const auto weights=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)),scale);
  for(size_t r=0;r<rows;++r)accum[r]=_mm256_fmadd_ps(_mm256_loadu_ps(x+r*n+i),weights,accum[r]);
 }
 for(size_t r=0;r<rows;++r){
  alignas(32) float lanes[8];_mm256_store_ps(lanes,accum[r]);float v=0;for(float z:lanes)v+=z;
  for(size_t t=i;t<n;++t)v+=x[r*n+t]*(float(decode4(w[t/2],t))*s);
  out[r]=v;
 }
}
__attribute__((target("avx2,fma")))
void tiled8(const float*x,const uint8_t*w,float s,size_t n,size_t rows,float*out){
 __m256 accum[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
 size_t i=0;const __m256 scale=_mm256_set1_ps(s);
 for(;i+8<=n;i+=8){
  uint64_t raw;std::memcpy(&raw,w+i,8);const auto q=_mm_cvtsi64_si128(static_cast<int64_t>(raw));
  const auto weights=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)),scale);
  for(size_t r=0;r<rows;++r)accum[r]=_mm256_fmadd_ps(_mm256_loadu_ps(x+r*n+i),weights,accum[r]);
 }
 for(size_t r=0;r<rows;++r){
  alignas(32) float lanes[8];_mm256_store_ps(lanes,accum[r]);float v=0;for(float z:lanes)v+=z;
  for(size_t t=i;t<n;++t)v+=x[r*n+t]*(float(int(w[t])-((w[t]&128)?256:0))*s);
  out[r]=v;
 }
}
#endif
}
extern "C" int gtc_mixed_tiled_f32(const float*x,const uint8_t*w,const float*s,const int64_t*ids,const float*bias,float*y,size_t rows,size_t n,size_t k,size_t o,size_t xn,size_t wn,size_t sn,size_t idn,size_t bn,size_t yn,int bits,int relu){
 if(!x||!w||!s||!ids||!y||!rows||!n||!k||!o||k>o||n>4000000/o||(bits!=4&&bits!=8)||(relu!=0&&relu!=1)||rows>200000000/(n*o))return 1;
 const size_t stride=bits==4?(n+1)/2:n;
 if(xn!=rows*n||wn!=k*stride||sn!=k||idn!=k||yn!=rows*o||(bias?bn!=o:bn!=0))return 1;
 for(size_t j=0;j<k;++j)if(ids[j]<0||size_t(ids[j])>=o||(j&&ids[j]<=ids[j-1])||!std::isfinite(s[j])||s[j]<=0)return 1;
 bool use_simd=false;
#ifdef GTC_X86_SIMD
 use_simd=__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma");
#endif
 for(size_t j=0;j<k;++j){
  const size_t col=size_t(ids[j]);const float b=bias?bias[col]:0;
  for(size_t r=0;r<rows;r+=4){
   const size_t count=rows-r<4?rows-r:4;float v[4];
#ifdef GTC_X86_SIMD
   if(use_simd){if(count==1)v[0]=simd(x+r*n,w+j*stride,s[j],n,bits);else if(bits==4)tiled4(x+r*n,w+j*stride,s[j],n,count,v);else tiled8(x+r*n,w+j*stride,s[j],n,count,v);}
   else
#else
   (void)use_simd;
#endif
   for(size_t t=0;t<count;++t)v[t]=scalar(x+(r+t)*n,w+j*stride,s[j],n,bits);
   for(size_t t=0;t<count;++t){float z=v[t]+b;y[(r+t)*o+col]=relu&&z<0?0:z;}
  }
 }
 return 0;
}

extern "C" int gtc_unpack_scaled_f32(const uint8_t*w,const float*s,float*y,size_t n,size_t o,size_t wn,size_t sn,size_t yn,int bits){
 if(!w||!s||!y||!n||!o||n>4000000/o||(bits!=4&&bits!=8))return 1;
 const size_t stride=bits==4?(n+1)/2:n;
 if(wn!=o*stride||sn!=o||yn!=o*n)return 1;
 for(size_t j=0;j<o;++j)if(!std::isfinite(s[j])||s[j]<=0||s[j]>3.402823466e38f/128)return 1;
 for(size_t j=0;j<o;++j){
  const uint8_t*row=w+j*stride;float*out=y+j*n;const float scale=s[j];size_t i=0;
#ifdef GTC_X86_SIMD
  // Scalar body below is also auto-vectorizable by the compiler.
#endif
  if(bits==4){for(;i+1<n;i+=2){const auto b=row[i/2];out[i]=float(decode4(b,0))*scale;out[i+1]=float(decode4(b,1))*scale;}if(i<n)out[i]=float(decode4(row[i/2],0))*scale;}
  else{for(;i<n;++i)out[i]=float(int(row[i])-((row[i]&128)?256:0))*scale;}
 }
 return 0;
}

namespace {
int32_t signed_dot(const int8_t*x,const uint8_t*w,size_t n,int bits){
 int32_t a=0;
 for(size_t i=0;i<n;++i){const int v=bits==4?decode4(w[i/2],i):int(w[i])-((w[i]&128)?256:0);a+=int32_t(x[i])*v;}
 return a;
}
#ifdef GTC_X86_SIMD
__attribute__((target("avx2")))
void residual_tile(const int8_t*q,const uint8_t*w,size_t n,size_t rows,size_t r,size_t count,int bits,int32_t*out0,int32_t*out1){
 __m256i a[4],b[4];for(size_t t=0;t<count;++t){a[t]=_mm256_setzero_si256();b[t]=a[t];}
 size_t i=0;
 for(;i+16<=n;i+=16){
  __m128i v;
  if(bits==4){
   uint64_t raw;std::memcpy(&raw,w+i/2,8);v=_mm_cvtsi64_si128(static_cast<int64_t>(raw));
   const auto mask=_mm_set1_epi8(15),sign=_mm_set1_epi8(8);
   v=_mm_unpacklo_epi8(_mm_and_si128(v,mask),_mm_and_si128(_mm_srli_epi16(v,4),mask));
   v=_mm_sub_epi8(_mm_xor_si128(v,sign),sign);
  }else{v=_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+i));}
  const auto ww=_mm256_cvtepi8_epi16(v);
  for(size_t t=0;t<count;++t){
   const auto x0=_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q+(r+t)*n+i)));
   const auto x1=_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q+(rows+r+t)*n+i)));
   a[t]=_mm256_add_epi32(a[t],_mm256_madd_epi16(x0,ww));
   b[t]=_mm256_add_epi32(b[t],_mm256_madd_epi16(x1,ww));
  }
 }
 for(size_t t=0;t<count;++t){
  alignas(32) int32_t aa[8],bb[8];_mm256_store_si256(reinterpret_cast<__m256i*>(aa),a[t]);_mm256_store_si256(reinterpret_cast<__m256i*>(bb),b[t]);
  int32_t z0=0,z1=0;for(size_t j=0;j<8;++j){z0+=aa[j];z1+=bb[j];}
  for(size_t j=i;j<n;++j){const int v=bits==4?decode4(w[j/2],j):int(w[j])-((w[j]&128)?256:0);z0+=int32_t(q[(r+t)*n+j])*v;z1+=int32_t(q[(rows+r+t)*n+j])*v;}
  out0[t]=z0;out1[t]=z1;
 }
}
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11 || defined(__clang__) && __clang_major__ >= 14
#define GTC_VNNI 1
__attribute__((target("avx512vnni,avx512vl,avx512bw,avx2")))
void residual_vnni(const int8_t*q,const uint8_t*w,size_t n,size_t rows,size_t r,size_t count,int bits,int32_t*out0,int32_t*out1){
 __m256i a[4],b[4];for(size_t t=0;t<count;++t){a[t]=_mm256_setzero_si256();b[t]=a[t];}
 __m256i correction=_mm256_setzero_si256();const auto shift=_mm256_set1_epi8(static_cast<char>(128));size_t i=0;
 for(;i+32<=n;i+=32){
  __m256i ww;
  if(bits==4){
   const auto packed=_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+i/2));
   const auto mask=_mm_set1_epi8(15),sign=_mm_set1_epi8(8);
   const auto lo=_mm_and_si128(packed,mask),hi=_mm_and_si128(_mm_srli_epi16(packed,4),mask);
   const auto a0=_mm_sub_epi8(_mm_xor_si128(_mm_unpacklo_epi8(lo,hi),sign),sign);
   const auto a1=_mm_sub_epi8(_mm_xor_si128(_mm_unpackhi_epi8(lo,hi),sign),sign);
   ww=_mm256_set_m128i(a1,a0);
  }else ww=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+i));
  correction=_mm256_dpbusd_epi32(correction,shift,ww);
  for(size_t t=0;t<count;++t){
   auto x0=_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q+(r+t)*n+i)),shift);
   auto x1=_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q+(rows+r+t)*n+i)),shift);
   a[t]=_mm256_dpbusd_epi32(a[t],x0,ww);b[t]=_mm256_dpbusd_epi32(b[t],x1,ww);
  }
 }
 for(size_t t=0;t<count;++t){
  alignas(32) int32_t aa[8],bb[8];_mm256_store_si256(reinterpret_cast<__m256i*>(aa),_mm256_sub_epi32(a[t],correction));_mm256_store_si256(reinterpret_cast<__m256i*>(bb),_mm256_sub_epi32(b[t],correction));
  int32_t z0=0,z1=0;for(size_t j=0;j<8;++j){z0+=aa[j];z1+=bb[j];}
  for(size_t j=i;j<n;++j){const int v=bits==4?decode4(w[j/2],j):int(w[j])-((w[j]&128)?256:0);z0+=int32_t(q[(r+t)*n+j])*v;z1+=int32_t(q[(rows+r+t)*n+j])*v;}
  out0[t]=z0;out1[t]=z1;
 }
}
#endif
#endif
}
extern "C" int gtc_integer_dispatch(){
#ifdef GTC_VNNI
 if(__builtin_cpu_supports("avx512vnni")&&__builtin_cpu_supports("avx512vl")&&__builtin_cpu_supports("avx512bw")&&__builtin_cpu_supports("avx2"))return 2;
#endif
#ifdef GTC_X86_SIMD
 if(__builtin_cpu_supports("avx2"))return 1;
#endif
 return 0;
}
extern "C" int gtc_residual_int8_f32(const int8_t*q,const float*s0,const float*s1,const uint8_t*w,const float*scales,const int64_t*ids,float*y,size_t rows,size_t n,size_t k,size_t o,size_t qn,size_t s0n,size_t s1n,size_t wn,size_t sn,size_t idn,size_t yn,int bits){
 if(!q||!s0||!s1||!w||!scales||!ids||!y||!rows||!n||!k||!o||n>65536||k>o||n>4000000/o||(bits!=4&&bits!=8)||rows>200000000/(n*o))return 1;
 const size_t stride=bits==4?(n+1)/2:n;
 if(qn!=2*rows*n||s0n!=rows||s1n!=rows||wn!=k*stride||sn!=k||idn!=k||yn!=rows*o)return 1;
 for(size_t r=0;r<rows;++r)if(!std::isfinite(s0[r])||!std::isfinite(s1[r])||s0[r]<=0||s1[r]<=0)return 1;
 for(size_t j=0;j<k;++j)if(ids[j]<0||size_t(ids[j])>=o||(j&&ids[j]<=ids[j-1])||!std::isfinite(scales[j])||scales[j]<=0)return 1;
 bool use_simd=false;
#ifdef GTC_X86_SIMD
 use_simd=__builtin_cpu_supports("avx2");
#else
 (void)use_simd;
#endif
 const int dispatch=gtc_integer_dispatch();(void)dispatch;
 // Signed int8 products use widened int16 multiply and int32 pair sums:
 // no saturated unsigned-byte dot product. Worst sum <=65536*128*128.
 for(size_t j=0;j<k;++j){
  const uint8_t*weight=w+j*stride;const size_t col=size_t(ids[j]);
  for(size_t r=0;r<rows;r+=4){
   const size_t count=rows-r<4?rows-r:4;int32_t a[4],b[4];
#ifdef GTC_X86_SIMD
#ifdef GTC_VNNI
   if(dispatch==2)residual_vnni(q,weight,n,rows,r,count,bits,a,b);
   else
#endif
   if(use_simd)residual_tile(q,weight,n,rows,r,count,bits,a,b);
   else
#endif
   for(size_t t=0;t<count;++t){a[t]=signed_dot(q+(r+t)*n,weight,n,bits);b[t]=signed_dot(q+(rows+r+t)*n,weight,n,bits);}
   for(size_t t=0;t<count;++t)y[(r+t)*o+col]=(float(a[t])*s0[r+t]+float(b[t])*s1[r+t])*scales[j];
  }
 }
 return 0;
}

#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
#include <unistd.h>
#include <sys/syscall.h>
#define GTC_AMX 1
namespace {
bool amx_permission(){
 // Linux XTILEDATA permission is per thread group, checked on calling thread.
 // No tile instruction is issued before CPUID and kernel permission succeed.
 return __builtin_cpu_supports("amx-tile")&&__builtin_cpu_supports("amx-int8")&&syscall(SYS_arch_prctl,0x1023,18UL)==0;
}
struct alignas(64) TileConfig {
 uint8_t palette,start,reserved[14];uint16_t colsb[16];uint8_t rows[16];
};
static_assert(sizeof(TileConfig)==64,"AMX tile configuration ABI");
__attribute__((target("amx-tile,amx-int8")))
void amx_residual(const int8_t*q,const float*s0,const float*s1,const uint8_t*w,const float*scales,const int64_t*ids,float*y,size_t rows,size_t n,size_t k,size_t o,int bits){
 TileConfig cfg{};cfg.palette=1;for(int t=0;t<5;++t){cfg.colsb[t]=64;cfg.rows[t]=16;}
 _tile_loadconfig(&cfg);
 alignas(64) uint8_t x0[16][64],x1[16][64];
 alignas(64) int8_t ww[16][64];
 alignas(64) int32_t a[16][16],b[16][16];
 const size_t stride=bits==4?(n+1)/2:n;
 for(size_t col=0;col<k;col+=16){
  const size_t nc=k-col<16?k-col:16;int32_t correction[16]={};
  for(size_t c=0;c<nc;++c){
   const uint8_t*row=w+(col+c)*stride;
   for(size_t z=0;z<n;++z)correction[c]+=128*(bits==4?decode4(row[z/2],z):int(row[z])-((row[z]&128)?256:0));
  }
  for(size_t row=0;row<rows;row+=16){
   const size_t nr=rows-row<16?rows-row:16;_tile_zero(0);_tile_zero(1);
   for(size_t base=0;base<n;base+=64){
    const size_t nk=n-base<64?n-base:64;
    std::memset(x0,128,sizeof(x0));std::memset(x1,128,sizeof(x1));std::memset(ww,0,sizeof(ww));
    for(size_t r=0;r<nr;++r)for(size_t z=0;z<nk;++z){
     x0[r][z]=static_cast<uint8_t>(int(q[(row+r)*n+base+z])+128);
     x1[r][z]=static_cast<uint8_t>(int(q[(rows+row+r)*n+base+z])+128);
    }
    for(size_t c=0;c<nc;++c){
     const uint8_t*weight=w+(col+c)*stride;
     for(size_t z=0;z<nk;++z){const size_t j=base+z;ww[z/4][4*c+z%4]=static_cast<int8_t>(bits==4?decode4(weight[j/2],j):int(weight[j])-((weight[j]&128)?256:0));}
    }
    _tile_loadd(2,x0,64);_tile_loadd(3,x1,64);_tile_loadd(4,ww,64);
    _tile_dpbusd(0,2,4);_tile_dpbusd(1,3,4);
   }
   _tile_stored(0,a,64);_tile_stored(1,b,64);
   for(size_t r=0;r<nr;++r)for(size_t c=0;c<nc;++c)y[(row+r)*o+size_t(ids[col+c])]=(float(a[r][c]-correction[c])*s0[row+r]+float(b[r][c]-correction[c])*s1[row+r])*scales[col+c];
  }
 }
 _tile_release();
}
}
#endif
extern "C" int gtc_amx_available(){
#ifdef GTC_AMX
 return amx_permission()?1:0;
#else
 return 0;
#endif
}
extern "C" int gtc_amx_residual_int8_f32(const int8_t*q,const float*s0,const float*s1,const uint8_t*w,const float*scales,const int64_t*ids,float*y,size_t rows,size_t n,size_t k,size_t o,size_t qn,size_t s0n,size_t s1n,size_t wn,size_t sn,size_t idn,size_t yn,int bits){
 if(!q||!s0||!s1||!w||!scales||!ids||!y||!rows||!n||!k||!o||n>65536||k>o||n>4000000/o||(bits!=4&&bits!=8)||rows>200000000/(n*o))return 1;
 const size_t stride=bits==4?(n+1)/2:n;
 if(qn!=2*rows*n||s0n!=rows||s1n!=rows||wn!=k*stride||sn!=k||idn!=k||yn!=rows*o)return 1;
 for(size_t r=0;r<rows;++r)if(!std::isfinite(s0[r])||!std::isfinite(s1[r])||s0[r]<=0||s1[r]<=0)return 1;
 for(size_t j=0;j<k;++j)if(ids[j]<0||size_t(ids[j])>=o||(j&&ids[j]<=ids[j-1])||!std::isfinite(scales[j])||scales[j]<=0)return 1;
#ifdef GTC_AMX
 if(amx_permission()){amx_residual(q,s0,s1,w,scales,ids,y,rows,n,k,o,bits);return 0;}
#endif
 return 2;
}
