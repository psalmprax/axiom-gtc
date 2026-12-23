// Allocation-free per-row top-1 and stable cross entropy for contiguous logits.
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <limits>
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <immintrin.h>
#define SCORE_AVX2 1
#endif

namespace {
using S=std::size_t;
using Reduce=double(*)(const float*,S,float,std::int64_t*);
double scalar(const float*x,S n,float peak,std::int64_t*best){
 double sum=0;
 *best=-1;
 for(S i=0;i<n;++i){
  if(x[i]==peak&&*best<0)*best=std::int64_t(i);
  sum+=std::exp(double(x[i])-peak);
 }
 return sum;
}
#ifdef SCORE_AVX2
__attribute__((target("avx2,fma")))
double vector_sum(const float*x,S n,float peak,std::int64_t*best){
 // exp(t)=2^k exp(t-k log(2)). Nearest k gives a small residual.
 // Clamp the far tail at -87. Per row the added mass is below 1.1e-33.
 const auto m=_mm256_set1_ps(peak);
 double total=0;
 *best=-1;
 S i=0;
 for(;i+8<=n;){
  auto acc=_mm256_setzero_ps();
  const S end=i+std::min(S(1024),(n-i)/8*8);
  for(;i<end;i+=8){
   const auto a=_mm256_loadu_ps(x+i);
   const unsigned eq=_mm256_movemask_ps(_mm256_cmp_ps(a,m,_CMP_EQ_OQ));
   if(eq&&*best<0)*best=std::int64_t(i+__builtin_ctz(eq));
   const auto t=_mm256_max_ps(_mm256_set1_ps(-87.f),_mm256_sub_ps(a,m));
   const auto k=_mm256_round_ps(_mm256_mul_ps(t,_mm256_set1_ps(1.4426950408889634f)),
                                 _MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
   const auto r=_mm256_fnmadd_ps(k,_mm256_set1_ps(.6931471805599453f),t);
   auto p=_mm256_set1_ps(1.f/40320.f);
   for(float c:{1.f/5040.f,1.f/720.f,1.f/120.f,1.f/24.f,1.f/6.f,.5f,1.f,1.f})
    p=_mm256_fmadd_ps(p,r,_mm256_set1_ps(c));
   const auto power=_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(k),_mm256_set1_epi32(127)),23);
   acc=_mm256_fmadd_ps(p,_mm256_castsi256_ps(power),acc);
  }
  alignas(32) float sums[8];_mm256_store_ps(sums,acc);
  for(float v:sums)total+=v;
 }
 for(;i<n;++i){
  if(x[i]==peak&&*best<0)*best=std::int64_t(i);
  total+=std::exp(double(x[i])-peak);
 }
 return total;
}
__attribute__((target("avx2")))
float maximum(const float*x,S n){
 auto v=_mm256_set1_ps(-std::numeric_limits<float>::max());
 auto bad=_mm256_setzero_ps();
 S i=0;
 for(;i+8<=n;i+=8){
  const auto t=_mm256_loadu_ps(x+i);
  bad=_mm256_or_ps(bad,_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f),t),
                       _mm256_set1_ps(std::numeric_limits<float>::max()),_CMP_NLE_UQ));
  v=_mm256_max_ps(t,v);
 }
 if(_mm256_movemask_ps(bad))return NAN;
 alignas(32) float z[8];_mm256_store_ps(z,v);
 float peak=*std::max_element(z,z+8);
 for(;i<n;++i){if(!std::isfinite(x[i]))return NAN;peak=std::max(peak,x[i]);}
 return peak;
}
#endif
float checked_max(const float*x,S n){
 float peak=x[0];
 for(S i=0;i<n;++i){if(!std::isfinite(x[i]))return NAN;peak=std::max(peak,x[i]);}
 return peak;
}
}
extern "C" int gtc_corpus_score(const float*x,S rows,S vocab,const int64_t*targets,
                                int64_t*best,double*loss,int threads){
 if(!x||!targets||!best||!loss||!rows||vocab<2||vocab>65536||
    rows>20000000/vocab||threads<1||threads>8)return 1;
 for(S i=0;i<rows;++i)if(targets[i]<0||S(targets[i])>=vocab)return 1;
 auto max_fn=checked_max;
 Reduce reduce=scalar;
#ifdef SCORE_AVX2
 if(__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma")){
  max_fn=maximum;reduce=vector_sum;
 }
#endif
 int invalid=0;
#ifdef GTC_NEOX_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) reduction(|:invalid) if(threads>1 && rows*vocab>=65536)
#endif
 for(S i=0;i<rows;++i){
  const float*row=x+i*vocab;
  float peak=max_fn(row,vocab);
  if(!std::isfinite(peak)){invalid=1;continue;}
  double sum=reduce(row,vocab,peak,best+i);
  loss[i]=std::log(sum)+(double(peak)-row[targets[i]]);
  if(!std::isfinite(loss[i])||best[i]<0)invalid=1;
 }
 return invalid;
}
