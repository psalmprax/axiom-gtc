// Bounded persistent GPT-NeoX decoder; direct INT8 or FP32 row storage.
// Fixed default RoPE, standard GELU, LayerNorm, no padding mask or batching.
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>
#include <cstring>
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <immintrin.h>
#define GTC_NEOX_AVX 1
#endif
namespace {
using S=std::size_t;
float dot_f(const float*a,const float*b,S n){
 float s=0;for(S i=0;i<n;++i)s+=a[i]*b[i];return s;
}
float dot_q(const int8_t*a,const float*b,S n){
 float s=0;for(S i=0;i<n;++i)s+=float(a[i])*b[i];return s;
}
#ifdef GTC_NEOX_AVX
__attribute__((target("avx2,fma")))
float dot_f_avx(const float*a,const float*b,S n){
 __m256 x=_mm256_setzero_ps(),y=x;S i=0;
 for(;i+16<=n;i+=16){x=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),x);y=_mm256_fmadd_ps(_mm256_loadu_ps(a+i+8),_mm256_loadu_ps(b+i+8),y);}
 alignas(32) float z[8];_mm256_store_ps(z,_mm256_add_ps(x,y));float s=0;for(float v:z)s+=v;for(;i<n;++i)s+=a[i]*b[i];return s;
}
__attribute__((target("avx2,fma")))
float dot_q_avx(const int8_t*a,const float*b,S n){
 __m256 x=_mm256_setzero_ps();S i=0;
 for(;i+8<=n;i+=8){
  uint64_t raw;std::memcpy(&raw,a+i,8);
  const auto q=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<int64_t>(raw))));
  x=_mm256_fmadd_ps(q,_mm256_loadu_ps(b+i),x);
 }
 alignas(32) float z[8];_mm256_store_ps(z,x);float s=0;for(float v:z)s+=v;for(;i<n;++i)s+=float(a[i])*b[i];return s;
}
#endif
struct Matrix{
 S o=0,n=0;int bits=0;std::vector<float> f,s,b;std::vector<int8_t> q;
 bool init(const float*w,const float*bias,S out,S in,int precision){
  o=out;n=in;bits=precision;if(bias)b.assign(bias,bias+o);
  if(bits==32)f.assign(w,w+o*n);
  else{
   q.resize(o*n);s.resize(o);
   for(S j=0;j<o;++j){
    float a=0;for(S i=0;i<n;++i)a=std::max(a,std::abs(w[j*n+i]));
    s[j]=std::max(a/127.f,1e-30f);
    for(S i=0;i<n;++i)q[j*n+i]=static_cast<int8_t>(std::max(-127.f,std::min(127.f,std::round(w[j*n+i]/s[j]))));
   }
  }
  return true;
 }
 void lookup(S row,float*out)const{
  for(S i=0;i<n;++i)out[i]=bits==32?f[row*n+i]:float(q[row*n+i])*s[row];
 }
 size_t bytes()const{return sizeof(float)*(f.size()+s.size()+b.size())+q.size();}
};
struct Engine{
 S v,d,h,l,m,rot,cap,hd,pos=0;float eps;bool parallel,tied;
 std::vector<Matrix> matrices;std::vector<std::vector<float>> norms;
 std::vector<float> keys,values,cosine,sine,x,u,qkv,query,att,attout,hidden,mlp,score,output;
 using FD=float(*)(const float*,const float*,S);using QD=float(*)(const int8_t*,const float*,S);
 FD fd=dot_f;QD qd=dot_q;
 Engine(S V,S D,S H,S L,S M,S R,S C,float E,float theta,bool P,bool T):
 v(V),d(D),h(H),l(L),m(M),rot(R),cap(C),hd(D/H),eps(E),parallel(P),tied(T),
 matrices(2+4*L),norms(L+1),keys(L*C*D),values(L*C*D),cosine(C*(R/2)),sine(C*(R/2)),
 x(D),u(D),qkv(3*D),query(D),att(D),attout(D),hidden(M),mlp(D),score(C),output(V){
#ifdef GTC_NEOX_AVX
 if(__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma")){fd=dot_f_avx;qd=dot_q_avx;}
#endif
 for(S j=0;j<rot/2;++j){const float freq=static_cast<float>(std::pow(double(theta),-2.*double(j)/double(rot)));
  for(S p=0;p<cap;++p){const float t=float(p)*freq;cosine[p*(rot/2)+j]=std::cos(t);sine[p*(rot/2)+j]=std::sin(t);}
 }
 }
 bool ready()const{
  for(S j=0;j<matrices.size();++j){if(j==1&&tied)continue;if(!matrices[j].bits)return false;}
  return std::all_of(norms.begin(),norms.end(),[](const auto& a){return !a.empty();});
 }
 void mat(const Matrix&a,const float*in,float*out)const{
  for(S j=0;j<a.o;++j){const float z=a.bits==32?fd(a.f.data()+j*a.n,in,a.n):qd(a.q.data()+j*a.n,in,a.n)*a.s[j];out[j]=z+(a.b.empty()?0.f:a.b[j]);}
 }
 void norm(const float*g,const float*b,const float*in,float*out)const{
  double mean=0,var=0;for(S i=0;i<d;++i)mean+=in[i];mean/=double(d);
  for(S i=0;i<d;++i){const double z=double(in[i])-mean;var+=z*z;}
  const double inv=1/std::sqrt(var/double(d)+double(eps));
  for(S i=0;i<d;++i)out[i]=float((double(in[i])-mean)*inv)*g[i]+b[i];
 }
 void rope(float*a)const{
  for(S j=0;j<rot/2;++j){const float c=cosine[pos*(rot/2)+j],s=sine[pos*(rot/2)+j],x0=a[j],x1=a[j+rot/2];a[j]=x0*c-x1*s;a[j+rot/2]=x1*c+x0*s;}
 }
 bool token(S id,bool emit){
  matrices[0].lookup(id,x.data());const float scale=1/std::sqrt(float(hd));
  for(S layer=0;layer<l;++layer){
   const auto&n=norms[layer];const S slot=2+layer*4;
   norm(n.data(),n.data()+d,x.data(),u.data());mat(matrices[slot],u.data(),qkv.data());
   float*kc=keys.data()+layer*cap*d;float*vc=values.data()+layer*cap*d;
   for(S j=0;j<h;++j){
    float*q0=qkv.data()+j*3*hd;float*k0=q0+hd;float*v0=k0+hd;
    rope(q0);rope(k0);
    std::copy(q0,q0+hd,query.data()+j*hd);
    std::copy(k0,k0+hd,kc+pos*d+j*hd);std::copy(v0,v0+hd,vc+pos*d+j*hd);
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
};
bool finite(const float*p,S n){return p&&std::all_of(p,p+n,[](float a){return std::isfinite(a);});}
}
extern "C" void* gtc_neox_create(S v,S d,S h,S l,S m,S rot,S cap,float eps,float theta,int parallel,int tied){
 if(v<2||v>65536||d<4||d>1024||!h||h>d||d%h||!l||l>24||m<d||m>4096||rot<2||rot>d/h||rot%2||!cap||cap>4096||!std::isfinite(eps)||eps<=0||!std::isfinite(theta)||theta<=1||(parallel!=0&&parallel!=1)||(tied!=0&&tied!=1))return nullptr;
 if(l*cap*d>15000000||(2-S(tied))*v*d+l*(4*d*d+2*d*m)>160000000)return nullptr;
 try{return new Engine(v,d,h,l,m,rot,cap,eps,theta,parallel!=0,tied!=0);}catch(...){return nullptr;}
}
extern "C" void gtc_neox_destroy(void*h){delete static_cast<Engine*>(h);}
extern "C" int gtc_neox_matrix(void*h,S slot,const float*w,S wn,const float*b,S bn,int bits){
 if(!h||(bits!=8&&bits!=32))return 1;
 auto&e=*static_cast<Engine*>(h);if(e.pos||slot>=e.matrices.size()||e.matrices[slot].bits||(slot==1&&e.tied))return 1;
 S o=e.v,n=e.d;
 if(slot>=2){switch((slot-2)%4){case 0:o=3*e.d;break;case 1:o=e.d;break;case 2:o=e.m;break;default:o=e.d;n=e.m;break;}}
 if(wn!=o*n||!finite(w,wn)||(b?(bn!=o||slot<2||!finite(b,bn)):bn!=0))return 1;
 try{Matrix a;a.init(w,b,o,n,bits);e.matrices[slot]=std::move(a);return 0;}catch(...){return 2;}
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
extern "C" int gtc_neox_reset(void*h){if(!h)return 1;static_cast<Engine*>(h)->pos=0;return 0;}
extern "C" int gtc_neox_run(void*h,const int64_t*ids,S count,float*out,S out_n,int last){
 if(!h||!ids||!out||!count||(last!=0&&last!=1))return 1;
 auto&e=*static_cast<Engine*>(h);
 if(!e.ready()||count>e.cap-e.pos||out_n!=(last?e.v:count*e.v)||out_n>20000000)return 1;
 for(S i=0;i<count;++i)if(ids[i]<0||S(ids[i])>=e.v)return 1;
 const S before=e.pos;
 for(S i=0;i<count;++i){if(!e.token(S(ids[i]),!last||i+1==count)){e.pos=before;return 2;}if(!last||i+1==count)std::copy(e.output.begin(),e.output.end(),out+(last?0:i*e.v));}
 return 0;
}
