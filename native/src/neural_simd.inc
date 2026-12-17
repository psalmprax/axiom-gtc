#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(GTC_NEURAL_PORTABLE)
#include <immintrin.h>
#define GTC_NEURAL_X86 1
#endif
namespace {
using Dot=int64_t(*)(const int8_t*,const int8_t*,size_t);
int64_t dot_scalar(const int8_t* a,const int8_t* b,size_t n){int64_t z=0;for(size_t i=0;i<n;++i)z+=int(a[i])*int(b[i]);return z;}
#ifdef GTC_NEURAL_X86
__attribute__((target("avx2"))) int64_t dot_avx2(const int8_t* a,const int8_t* b,size_t n){
    __m256i acc=_mm256_setzero_si256();size_t i=0;
    for(;i+16<=n;i+=16){auto x=_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a+i)));auto y=_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b+i)));acc=_mm256_add_epi32(acc,_mm256_madd_epi16(x,y));}
    alignas(32) int32_t lanes[8];_mm256_store_si256(reinterpret_cast<__m256i*>(lanes),acc);int64_t z=0;for(int32_t v:lanes)z+=v;return z+dot_scalar(a+i,b+i,n-i);
}
// Bound per lane for n<=1M: 255*128*ceil(n/64)*4 < INT32_MAX.
__attribute__((target("avx512f,avx512bw,avx512vnni"))) int64_t dot_vnni(const int8_t* a,const int8_t* b,size_t n){
    __m512i acc=_mm512_setzero_si512(),sums=_mm512_setzero_si512();const auto bias=_mm512_set1_epi8(static_cast<char>(-128)),ones=_mm512_set1_epi8(1);size_t i=0;
    for(;i+64<=n;i+=64){auto x=_mm512_xor_si512(_mm512_loadu_si512(a+i),bias);auto y=_mm512_loadu_si512(b+i);acc=_mm512_dpbusd_epi32(acc,x,y);sums=_mm512_dpbusd_epi32(sums,ones,y);}
    alignas(64) int32_t lanes[16],ws[16];_mm512_store_si512(lanes,acc);_mm512_store_si512(ws,sums);int64_t z=0;for(size_t j=0;j<16;++j)z+=int64_t(lanes[j])-128*int64_t(ws[j]);return z+dot_scalar(a+i,b+i,n-i);
}
#endif
Dot choose_dot(){
#ifdef GTC_NEURAL_X86
    if(__builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512bw")&&__builtin_cpu_supports("avx512vnni"))return dot_vnni;
    if(__builtin_cpu_supports("avx2"))return dot_avx2;
#endif
    return dot_scalar;
}
}
extern "C" int gtc_neural_linear_i8(const int8_t* x,const int8_t* w,int64_t* y,size_t rows,size_t in,size_t out,size_t xn,size_t wn,size_t yn,int zero){
    if(!x||!w||!y||!rows||!in||!out||zero< -128||zero>127||in>1000000||out>1000000||rows>1000000)return 1;
    if(rows>10000000/in||out>10000000/in||rows>10000000/out||rows*out>200000000/in||xn!=rows*in||wn!=out*in||yn!=rows*out)return 1;
    const Dot dot=choose_dot();
    for(size_t j=0;j<out;++j){int64_t sum=0;const auto* weight=w+j*in;for(size_t i=0;i<in;++i)sum+=weight[i];for(size_t r=0;r<rows;++r)y[r*out+j]=dot(x+r*in,weight,in)-int64_t(zero)*sum;}
    return 0;
}
