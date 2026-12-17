#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(GTC_NEURAL_PORTABLE)
#include <immintrin.h>
#define PARITY_X86 1
#endif
namespace {
struct Packed {size_t n,o,b,c;std::vector<uint8_t>w;std::vector<int32_t>s;Packed(size_t n_,size_t o_):n(n_),o(o_),b((o+15)/16),c((n+3)/4),w(b*c*32),s(b*16){} };
int nib(unsigned v){return int(v&7)-int(v&8);}
void scalar(const Packed&p,const int8_t*x,int64_t*y,size_t rows,int zero){
 for(size_t r=0;r<rows;++r)for(size_t j=0;j<p.o;++j){int64_t a=0;for(size_t i=0;i<p.n;++i){auto v=p.w[((j/16)*p.c+i/4)*32+(j%16)*2+(i%4)/2];a+=int(x[r*p.n+i])*nib(v>>(4*(i%2)));}y[r*p.o+j]=a-int64_t(zero)*p.s[j];}
}
#ifdef PARITY_X86
template<size_t R> __attribute__((target("avx512f,avx512bw,avx512vnni,avx512dq"))) void packed_tile(const Packed&p,const int8_t*x,int64_t*y,size_t b,size_t r,int zero){
 __m512i acc[R];for(auto&a:acc)a=_mm512_setzero_si512();const auto mask=_mm512_set1_epi16(15),sign=_mm512_set1_epi8(8);const auto* w=p.w.data()+b*p.c*32;
 const size_t full=p.n/4;
 for(size_t q=0;q<full;++q){auto t=_mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+q*32)));auto lo=_mm512_and_si512(t,mask);auto hi=_mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(t,4),mask),8);auto v=_mm512_sub_epi8(_mm512_xor_si512(_mm512_or_si512(lo,hi),sign),sign);
  for(size_t a=0;a<R;++a){int32_t u;std::memcpy(&u,x+(r+a)*p.n+q*4,4);u^=static_cast<int32_t>(0x80808080U);acc[a]=_mm512_dpbusd_epi32(acc[a],_mm512_set1_epi32(u),v);}}
 if(p.n%4){auto t=_mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+full*32)));auto lo=_mm512_and_si512(t,mask);auto hi=_mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(t,4),mask),8);auto v=_mm512_sub_epi8(_mm512_xor_si512(_mm512_or_si512(lo,hi),sign),sign);for(size_t a=0;a<R;++a){int32_t u=0;std::memcpy(&u,x+(r+a)*p.n+full*4,p.n%4);u^=static_cast<int32_t>(0x80808080U);acc[a]=_mm512_dpbusd_epi32(acc[a],_mm512_set1_epi32(u),v);}}
 const auto corr=_mm512_mullo_epi32(_mm512_loadu_si512(p.s.data()+b*16),_mm512_set1_epi32(128+zero));const size_t count=std::min(size_t(16),p.o-b*16);
 for(size_t a=0;a<R;++a){auto z=_mm512_sub_epi32(acc[a],corr);auto*dst=y+(r+a)*p.o+b*16;if(count==16){_mm512_storeu_si512(dst,_mm512_maskz_cvtepi32_epi64(255,_mm512_castsi512_si256(z)));_mm512_storeu_si512(dst+8,_mm512_maskz_cvtepi32_epi64(255,_mm512_extracti64x4_epi64(z,1)));}else{alignas(64) int32_t t[16];_mm512_store_si512(t,z);for(size_t j=0;j<count;++j)dst[j]=t[j];}}
}
__attribute__((target("avx512f,avx512bw,avx512vnni,avx512dq"))) void packed_vnni(const Packed&p,const int8_t*x,int64_t*y,size_t rows,int zero){for(size_t b=0;b<p.b;++b){size_t r=0;if(p.n<=1024){for(;r+16<=rows;r+=16)packed_tile<16>(p,x,y,b,r,zero);for(;r+8<=rows;r+=8)packed_tile<8>(p,x,y,b,r,zero);}for(;r+4<=rows;r+=4)packed_tile<4>(p,x,y,b,r,zero);for(;r<rows;++r)packed_tile<1>(p,x,y,b,r,zero);}}
#endif
bool shape(size_t b,size_t m,size_t n,size_t d,size_t v,bool causal){return b&&m&&n&&d&&v&&b<=10000000/m&&b*m<=10000000/d&&b<=10000000/n&&b*n<=10000000/d&&b*n<=10000000/v&&b*m<=10000000/v&&b*m<=100000000/n&&b*m*n<=100000000/std::max(d,v)&&(!causal||m==n);}
double dot_scalar(const double*a,const double*b,size_t n){double z=0;for(size_t i=0;i<n;++i)z+=a[i]*b[i];return z;}
#ifdef PARITY_X86
__attribute__((target("avx2,fma"))) double dot_fast(const double*a,const double*b,size_t n){__m256d z=_mm256_setzero_pd();size_t i=0;for(;i+4<=n;i+=4)z=_mm256_fmadd_pd(_mm256_loadu_pd(a+i),_mm256_loadu_pd(b+i),z);alignas(32) double t[4];_mm256_store_pd(t,z);return t[0]+t[1]+t[2]+t[3]+dot_scalar(a+i,b+i,n-i);}
#endif
using FD=double(*)(const double*,const double*,size_t);
FD select_dot(){
#ifdef PARITY_X86
 if(__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma"))return dot_fast;
#endif
 return dot_scalar;
}
double dot(const double*a,const double*b,size_t n){static const FD f=select_dot();return f(a,b,n);}
bool finite(const double*x,size_t n){for(size_t i=0;i<n;++i)if(!std::isfinite(x[i]))return false;return true;}
void softmax(const double*q,const double*k,size_t count,size_t d,double scale,std::vector<double>&p){double hi=-INFINITY;for(size_t j=0;j<count;++j){p[j]=dot(q,k+j*d,d)*scale;hi=std::max(hi,p[j]);}double sum=0;for(size_t j=0;j<count;++j){p[j]=std::exp(p[j]-hi);sum+=p[j];}for(size_t j=0;j<count;++j)p[j]/=sum;}
}
extern "C" int gtc_packed4_create(const uint8_t*w,size_t n,size_t o,size_t wn,void**out){if(!out)return 1;*out=nullptr;if(!w||!n||n>65536||!o||o>1000000||o>10000000/((n+1)/2)||wn!=o*((n+1)/2)||((o+15)/16)>10000000/(((n+3)/4)*32))return 1;size_t pitch=(n+1)/2;if(n%2)for(size_t j=0;j<o;++j)if(w[j*pitch+pitch-1]&240)return 1;try{auto p=std::make_unique<Packed>(n,o);for(size_t j=0;j<o;++j)for(size_t i=0;i<n;++i){auto v=(w[j*pitch+i/2]>>(4*(i%2)))&15;p->w[((j/16)*p->c+i/4)*32+(j%16)*2+(i%4)/2]|=v<<(4*(i%2));p->s[j]+=nib(v);}*out=p.release();return 0;}catch(...){return 2;}}
extern "C" void gtc_packed4_free(void*p){delete static_cast<Packed*>(p);}
extern "C" size_t gtc_packed4_storage(const void*h){if(!h)return 0;const auto&p=*static_cast<const Packed*>(h);return p.w.size()+p.s.size()*sizeof(int32_t);}
extern "C" int gtc_packed4_run(const void*h,const int8_t*x,int64_t*y,size_t rows,size_t xn,size_t yn,int zero){if(!h||!x||!y||!rows||zero< -128||zero>127)return 1;const auto&p=*static_cast<const Packed*>(h);if(rows>10000000/p.n||rows>10000000/p.o||rows*p.o>200000000/p.n||xn!=rows*p.n||yn!=rows*p.o)return 1;
#ifdef PARITY_X86
 if(__builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512bw")&&__builtin_cpu_supports("avx512vnni")&&__builtin_cpu_supports("avx512dq")){packed_vnni(p,x,y,rows,zero);return 0;}
#endif
 scalar(p,x,y,rows,zero);return 0;}
extern "C" int gtc_attention64(const double*q,const double*k,const double*v,double*y,size_t b,size_t m,size_t n,size_t d,size_t e,int causal){if(!q||!k||!v||!y||(causal!=0&&causal!=1)||!shape(b,m,n,d,e,causal)||!finite(q,b*m*d)||!finite(k,b*n*d)||!finite(v,b*n*e))return 1;try{std::vector<double>p(n);double scale=1/std::sqrt(double(d));for(size_t h=0;h<b;++h)for(size_t i=0;i<m;++i){size_t count=causal?i+1:n;softmax(q+(h*m+i)*d,k+h*n*d,count,d,scale,p);auto*out=y+(h*m+i)*e;std::fill(out,out+e,0);for(size_t j=0;j<count;++j)for(size_t t=0;t<e;++t)out[t]+=p[j]*v[(h*n+j)*e+t];}return 0;}catch(...){return 2;}}
extern "C" int gtc_attention64_backward(const double*q,const double*k,const double*v,const double*dy,double*dq,double*dk,double*dv,size_t b,size_t m,size_t n,size_t d,size_t e,int causal){if(!q||!k||!v||!dy||!dq||!dk||!dv||(causal!=0&&causal!=1)||!shape(b,m,n,d,e,causal)||!finite(q,b*m*d)||!finite(k,b*n*d)||!finite(v,b*n*e)||!finite(dy,b*m*e))return 1;try{std::vector<double>p(n),g(n);std::fill(dq,dq+b*m*d,0);std::fill(dk,dk+b*n*d,0);std::fill(dv,dv+b*n*e,0);double scale=1/std::sqrt(double(d));for(size_t h=0;h<b;++h)for(size_t i=0;i<m;++i){size_t count=causal?i+1:n;const auto*a=q+(h*m+i)*d;const auto*dyi=dy+(h*m+i)*e;softmax(a,k+h*n*d,count,d,scale,p);double avg=0;for(size_t j=0;j<count;++j){g[j]=dot(dyi,v+(h*n+j)*e,e);avg+=p[j]*g[j];}for(size_t j=0;j<count;++j){double z=p[j]*(g[j]-avg)*scale;for(size_t t=0;t<d;++t){dq[(h*m+i)*d+t]+=z*k[(h*n+j)*d+t];dk[(h*n+j)*d+t]+=z*a[t];}for(size_t t=0;t<e;++t)dv[(h*n+j)*e+t]+=p[j]*dyi[t];}}return 0;}catch(...){return 2;}}
extern "C" int gtc_packed4_requant(const void*h,const int8_t*x,const int32_t*bias,int8_t*y,size_t rows,size_t xn,size_t yn,size_t bn,int zero,int output_zero,unsigned shift,int relu){
 if(!h||!x||!bias||!y||!rows||zero< -128||zero>127||output_zero< -128||output_zero>127||shift>31||(relu!=0&&relu!=1))return 1;
 const auto&p=*static_cast<const Packed*>(h);if(rows>10000000/p.n||rows>10000000/p.o||rows*p.o>200000000/p.n||xn!=rows*p.n||yn!=rows*p.o||bn!=p.o)return 1;
 try{const size_t tile=std::min({rows,size_t(32),size_t(1000000)/p.o});std::vector<int64_t>t(tile*p.o);const int64_t div=int64_t(1)<<shift;
 for(size_t r=0;r<rows;r+=tile){size_t m=std::min(tile,rows-r);if(gtc_packed4_run(h,x+r*p.n,t.data(),m,m*p.n,m*p.o,zero))return 1;for(size_t rr=0;rr<m;++rr)for(size_t j=0;j<p.o;++j){const size_t i=rr*p.o+j;int64_t a=t[i]+bias[j];if(relu&&a<0)a=0;int64_t mag=a<0?-a:a,q=mag>>shift,rem=mag&(div-1);if(2*rem>div||(2*rem==div&&(q&1)))++q;if(a<0)q=-q;y[r*p.o+i]=static_cast<int8_t>(std::clamp(q+output_zero,int64_t(-128),int64_t(127)));}}return 0;}catch(...){return 2;}
}
