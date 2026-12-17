// Persistent, bounded single-sequence latent transformer. No framework calls.
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <memory>
#include <limits>
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <immintrin.h>
#define GTC_LATENT_SIMD 1
#endif
namespace {
using S=std::size_t;
float scalar_dot(const float*w,const float*x,S n){
 float a=0,b=0,c=0,d=0;S i=0;
 for(;i+4<=n;i+=4){a+=w[i]*x[i];b+=w[i+1]*x[i+1];c+=w[i+2]*x[i+2];d+=w[i+3]*x[i+3];}
 float z=(a+b)+(c+d);for(;i<n;++i)z+=w[i]*x[i];return z;
}
#ifdef GTC_LATENT_SIMD
__attribute__((target("avx2,fma")))
float avx_dot(const float*w,const float*x,S n){
 __m256 a=_mm256_setzero_ps(),b=a;S i=0;
 for(;i+16<=n;i+=16){a=_mm256_fmadd_ps(_mm256_loadu_ps(w+i),_mm256_loadu_ps(x+i),a);b=_mm256_fmadd_ps(_mm256_loadu_ps(w+i+8),_mm256_loadu_ps(x+i+8),b);}
 alignas(32) float s[8];_mm256_store_ps(s,_mm256_add_ps(a,b));float z=0;for(float v:s)z+=v;for(;i<n;++i)z+=w[i]*x[i];return z;
}
#endif
using Dot=float(*)(const float*,const float*,S);
Dot dispatch(){
#ifdef GTC_LATENT_SIMD
 if(__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma"))return avx_dot;
#endif
 return scalar_dot;
}
struct Engine {
 S v,d,l,r,m,cap,pos=0,block_rows;
 Dot dot=dispatch();
 std::vector<float> weights,keys,values,x,u,q,ql,k,val,z,t,h,a,score,output;
 std::vector<float> bx,bu,bq,bk,bv,bz,bh,ba;
 Engine(S V,S D,S L,S R,S M,S C,const float*w,S n):v(V),d(D),l(L),r(R),m(M),cap(C),
 block_rows(std::min(S(64),C)),
 keys(L*C*R),values(L*C*R),x(D),u(D),q(D),ql(R),k(R),val(R),z(R),t(D),h(4*D),a(M),score(C),output(V),
 bx(block_rows*D),bu(block_rows*D),bq(block_rows*R),bk(block_rows*R),bv(block_rows*R),bz(block_rows*R),bh(block_rows*4*D),ba(block_rows*M){
  // Compose Q with key expansion, and value expansion with O.
  // Remove two dense D x D matrices per layer from persistent storage.
  weights.reserve(n-2*D*D*L);
  const float*p=w;auto append=[&](S count){weights.insert(weights.end(),p,p+count);p+=count;};
  append((V+C)*D);
  for(S layer=0;layer<L;++layer){
   append(2*D);
   const float*qw=p;const float*kw=qw+D*D;const float*vw=kw+R*D;
   const float*ko=vw+R*D;const float*vo=ko+D*R;const float*ow=vo+D*R;
   for(S j=0;j<R;++j)for(S i=0;i<D;++i){double s=0;for(S z0=0;z0<D;++z0)s+=double(ko[z0*R+j])*qw[z0*D+i];weights.push_back(float(s));}
   weights.insert(weights.end(),kw,kw+R*D);weights.insert(weights.end(),vw,vw+R*D);
   for(S j=0;j<D;++j)for(S i=0;i<R;++i){double s=0;for(S z0=0;z0<D;++z0)s+=double(ow[j*D+z0])*vo[z0*R+i];weights.push_back(float(s));}
   p=ow+D*D;append(2*D+10*D*M+5*D);
  }
  append(2*D);
 }
 void linear(const float*w,const float*x,float*y,S o,S n,const float*b=nullptr){
  for(S j=0;j<o;++j){float z=dot(w+j*n,x,n);y[j]=z+(b?b[j]:0);}
 }
 void norm(const float*g,const float*b,const float*in,float*out)const{
  double mean=0,var=0;for(S i=0;i<d;++i)mean+=in[i];mean/=double(d);
  for(S i=0;i<d;++i){double z=double(in[i])-mean;var+=z*z;}
  const double inv=1/std::sqrt(var/double(d)+1e-5);
  for(S i=0;i<d;++i)out[i]=float((double(in[i])-mean)*inv)*g[i]+b[i];
 }
 bool token(int64_t id,bool emit=true){
  const float*e=weights.data();const float*p=e+v*d;
  for(S i=0;i<d;++i)x[i]=e[S(id)*d+i]+p[pos*d+i];
  const float*w=p+cap*d;
  for(S layer=0;layer<l;++layer){
   const float*g=w;const float*b=g+d;w=b+d;norm(g,b,x.data(),u.data());
   linear(w,u.data(),ql.data(),r,d);w+=r*d;
   linear(w,u.data(),k.data(),r,d);w+=r*d;
   linear(w,u.data(),val.data(),r,d);w+=r*d;
   float*kc=keys.data()+layer*cap*r;float*vc=values.data()+layer*cap*r;
   std::copy(k.begin(),k.end(),kc+pos*r);std::copy(val.begin(),val.end(),vc+pos*r);
   float mx=-std::numeric_limits<float>::infinity();
   for(S j=0;j<=pos;++j){float sum=dot(ql.data(),kc+j*r,r);score[j]=sum/std::sqrt(float(d));mx=std::max(mx,score[j]);}
   double den=0;for(S j=0;j<=pos;++j){score[j]=std::exp(score[j]-mx);den+=score[j];}
   std::fill(z.begin(),z.end(),0);for(S j=0;j<=pos;++j)for(S i=0;i<r;++i)z[i]+=float(score[j]/den)*vc[j*r+i];
   linear(w,z.data(),u.data(),d,r);w+=d*r;
   for(S i=0;i<d;++i)x[i]+=u[i];
   g=w;b=g+d;w=b+d;norm(g,b,x.data(),u.data());
   linear(w,u.data(),a.data(),m,d);w+=m*d;
   linear(w,a.data(),h.data(),4*d,m,w+4*d*m);w+=4*d*m+4*d;
   for(float& z0:h)z0=0.5f*z0*(1+std::erf(z0*0.7071067811865475f));
   linear(w,h.data(),a.data(),m,4*d);w+=4*d*m;
   linear(w,a.data(),u.data(),d,m,w+d*m);w+=d*m+d;
   for(S i=0;i<d;++i)x[i]+=u[i];
  }
  if(!std::all_of(x.begin(),x.end(),[](float z0){return std::isfinite(z0);}))return false;
  if(emit){norm(w,w+d,x.data(),u.data());linear(e,u.data(),output.data(),v,d);
   if(!std::all_of(output.begin(),output.end(),[](float z0){return std::isfinite(z0);}))return false;}
  ++pos;return true;
 }

 void batch_linear(const float*w,const float*in,float*out,S rows,S o,S n,const float*b=nullptr){
  // Weight-major: reuse hot weight rows across activation rows.
  for(S j=0;j<o;++j){const float*wr=w+j*n;const float bias=b?b[j]:0;
   for(S row=0;row<rows;++row)out[row*o+j]=dot(wr,in+row*n,n)+bias;
  }
 }
 bool batch(const int64_t*ids,S rows,float*out,bool all,bool emit_last){
  const float*e=weights.data();const float*p=e+v*d;
  for(S row=0;row<rows;++row)for(S i=0;i<d;++i)bx[row*d+i]=e[S(ids[row])*d+i]+p[(pos+row)*d+i];
  const float*w=p+cap*d;const float scale=1/std::sqrt(float(d));
  for(S layer=0;layer<l;++layer){
   const float*g=w;const float*b=g+d;w=b+d;
   for(S row=0;row<rows;++row)norm(g,b,bx.data()+row*d,bu.data()+row*d);
   batch_linear(w,bu.data(),bq.data(),rows,r,d);w+=r*d;
   batch_linear(w,bu.data(),bk.data(),rows,r,d);w+=r*d;
   batch_linear(w,bu.data(),bv.data(),rows,r,d);w+=r*d;
   float*kc=keys.data()+layer*cap*r;float*vc=values.data()+layer*cap*r;
   std::copy(bk.begin(),bk.begin()+rows*r,kc+pos*r);std::copy(bv.begin(),bv.begin()+rows*r,vc+pos*r);
   for(S row=0;row<rows;++row){
    const S end=pos+row;float mx=-std::numeric_limits<float>::infinity();
    for(S j=0;j<=end;++j){score[j]=dot(bq.data()+row*r,kc+j*r,r)*scale;mx=std::max(mx,score[j]);}
    double den=0;for(S j=0;j<=end;++j){score[j]=std::exp(score[j]-mx);den+=score[j];}
    float*z0=bz.data()+row*r;std::fill(z0,z0+r,0.f);
    for(S j=0;j<=end;++j){const float a0=float(score[j]/den);for(S i=0;i<r;++i)z0[i]+=a0*vc[j*r+i];}
   }
   batch_linear(w,bz.data(),bu.data(),rows,d,r);w+=d*r;
   for(S i=0;i<rows*d;++i)bx[i]+=bu[i];
   g=w;b=g+d;w=b+d;for(S row=0;row<rows;++row)norm(g,b,bx.data()+row*d,bu.data()+row*d);
   batch_linear(w,bu.data(),ba.data(),rows,m,d);w+=m*d;
   batch_linear(w,ba.data(),bh.data(),rows,4*d,m,w+4*d*m);w+=4*d*m+4*d;
   for(S i=0;i<rows*4*d;++i){float&z0=bh[i];z0=.5f*z0*(1+std::erf(z0*.7071067811865475f));}
   batch_linear(w,bh.data(),ba.data(),rows,m,4*d);w+=4*d*m;
   batch_linear(w,ba.data(),bu.data(),rows,d,m,w+d*m);w+=d*m+d;
   for(S i=0;i<rows*d;++i)bx[i]+=bu[i];
  }
  if(!std::all_of(bx.begin(),bx.begin()+rows*d,[](float a0){return std::isfinite(a0);}))return false;
  if(all){
   for(S row=0;row<rows;++row)norm(w,w+d,bx.data()+row*d,bu.data()+row*d);
   batch_linear(e,bu.data(),out,rows,v,d);
   if(!std::all_of(out,out+rows*v,[](float a0){return std::isfinite(a0);}))return false;
  }else if(emit_last){
   norm(w,w+d,bx.data()+(rows-1)*d,u.data());linear(e,u.data(),out,v,d);
   if(!std::all_of(out,out+v,[](float a0){return std::isfinite(a0);}))return false;
  }
  pos+=rows;return true;
 }
};
}
extern "C" void* gtc_latent_create(const float*w,S n,S v,S d,S l,S r,S m,S cap){
 if(!w||v<2||v>65536||d<2||d>512||!l||l>16||!r||r>d||!m||m>d||!cap||cap>4096)return nullptr;
 const S expected=v*d+cap*d+l*(2*d*d+4*d*r+10*d*m+9*d)+2*d;
 if(n!=expected||n>50000000||l*cap*r>10000000)return nullptr;
 for(S i=0;i<n;++i)if(!std::isfinite(w[i]))return nullptr;
 try{return new Engine(v,d,l,r,m,cap,w,n);}catch(...){return nullptr;}
}
extern "C" void gtc_latent_destroy(void*h){delete static_cast<Engine*>(h);}
extern "C" size_t gtc_latent_weight_bytes(void*h){return h?static_cast<Engine*>(h)->weights.size()*sizeof(float):0;}
extern "C" int gtc_latent_reset(void*h){if(!h)return 1;static_cast<Engine*>(h)->pos=0;return 0;}
extern "C" int gtc_latent_run(void*h,const int64_t*ids,S count,float*out,S out_n,int last_only){
 if(!h||!ids||!out||!count||(last_only!=0&&last_only!=1))return 1;
 auto&e=*static_cast<Engine*>(h);
 if(count>e.cap-e.pos||out_n!=(last_only?e.v:count*e.v)||out_n>20000000)return 1;
 for(S i=0;i<count;++i)if(ids[i]<0||S(ids[i])>=e.v)return 1;
 const S before=e.pos;
 for(S i=0;i<count;){
  const S rows=std::min(e.block_rows,count-i);
  if(rows>=4){if(!e.batch(ids+i,rows,out+(last_only?0:i*e.v),!last_only,i+rows==count)){e.pos=before;return 2;}i+=rows;}
  else{const bool emit=!last_only||i+1==count;if(!e.token(ids[i],emit)){e.pos=before;return 2;}
   if(emit)std::copy(e.output.begin(),e.output.end(),out+(last_only?0:i*e.v));
   ++i;
  }
 }
 return 0;
}
