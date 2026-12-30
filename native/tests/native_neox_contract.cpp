// Dependency-free native contract test, also executed by ASan/UBSan CTest.
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <random>
#include <limits>
#include <algorithm>
#include <iostream>
#include <memory>
#include <vector>
extern "C" {
int gtc_corpus_score(const float*,size_t,size_t,const int64_t*,int64_t*,double*,int);
void* gtc_neox_create_budget(size_t,size_t,size_t,size_t,size_t,size_t,size_t,float,float,int,int,size_t);
void* gtc_neox_create(size_t,size_t,size_t,size_t,size_t,size_t,size_t,float,float,int,int);
void gtc_neox_destroy(void*);
int gtc_neox_packed_begin(void*,size_t,const float*,size_t);
int gtc_neox_grouped64(void*,size_t,const int8_t*,size_t,const float*,size_t);
int gtc_neox_matrix(void*,size_t,const float*,size_t,const float*,size_t,int);
int gtc_neox_norm(void*,size_t,const float*,size_t);
int gtc_neox_run(void*,const int64_t*,size_t,float*,size_t,int);
int gtc_neox_run_range(void*,const int64_t*,size_t,float*,size_t,size_t,size_t);
int gtc_neox_prune_final(void*,int);
uint64_t gtc_neox_pruned_final_rows(void*);
int gtc_neox_reset(void*);
int gtc_neox_rewind(void*,size_t);
int gtc_neox_windows(void*,const int64_t*,size_t,size_t,size_t,size_t,float*,size_t);
int gtc_neox_residual(void*,double,int);
int gtc_neox_buffer_capacity(void*,uint64_t*,size_t);
}
#define CHECK(x) do {if(!(x)){std::cerr<<"NeoX contract failure line "<<__LINE__<<'\n';return 1;}}while(0)
using Handle=std::unique_ptr<void,decltype(&gtc_neox_destroy)>;
Handle model(int parallel,int bits){
 Handle h(gtc_neox_create(17,8,2,2,16,2,80,1e-5f,10000.f,parallel,0),gtc_neox_destroy);
 if(!h)return h;
 const size_t widths[]={17*8,17*8,24*8,8*8,16*8,8*16,24*8,8*8,16*8,8*16};
 for(size_t j=0;j<10;++j){
  std::vector<float>w(widths[j]);
  for(size_t i=0;i<w.size();++i)w[i]=float(int((i*17+j*7)%29)-14)*.007f;
  if(gtc_neox_matrix(h.get(),j,w.data(),w.size(),nullptr,0,bits))return Handle(nullptr,gtc_neox_destroy);
 }
 for(size_t j=0;j<3;++j){
  std::vector<float>n(j==2?16:32);
  for(size_t i=0;i<n.size();++i)n[i]=i%16<8?1.f:0.f;
  if(gtc_neox_norm(h.get(),j,n.data(),n.size()))return Handle(nullptr,gtc_neox_destroy);
 }
 return h;
}
bool close(const std::vector<float>&a,const std::vector<float>&b){
 if(a.size()!=b.size())return false;
 for(size_t i=0;i<a.size();++i)if(!std::isfinite(a[i])||!std::isfinite(b[i])||std::abs(a[i]-b[i])>5e-5f)return false;
 return true;
}
int main(){
 CHECK(!gtc_neox_create_budget(17,8,2,2,16,2,80,1e-5f,10000.f,1,0,10239));
 CHECK(!gtc_neox_create_budget(17,8,2,2,16,2,80,1e-5f,10000.f,1,0,1073741825));
 {
  Handle h(gtc_neox_create(17,128,2,1,128,8,32,1.e-5f,10000.f,1,0),gtc_neox_destroy);
  CHECK(h);
  std::vector<int8_t> weights(128*128,7);
  std::vector<float> scales(256,.002f);
  auto upload=[&](){return gtc_neox_grouped64(h.get(),3,weights.data(),weights.size(),scales.data(),scales.size());};
  CHECK(upload()!=0);
  CHECK(!gtc_neox_packed_begin(h.get(),3,nullptr,0));
  scales[6]=std::numeric_limits<float>::quiet_NaN();
  CHECK(upload()!=0);
  scales[6]=.001f;
  scales.pop_back();CHECK(upload()!=0);
  scales.push_back(.002f);CHECK(!upload());CHECK(upload()!=0);
 }
 std::mt19937 gen(8021);
 for(unsigned trial=0;trial<256;++trial){
  const size_t n=2+gen()%3072;
  std::vector<float> logits(n);
  for(auto&v:logits)v=(int(gen()%2001)-1000)*.05f;
  if(trial%3==0)logits.front()=logits.back()=51;
  const auto peak=std::max_element(logits.begin(),logits.end());
  double sum=0,loss=0;
  for(float v:logits)sum+=std::exp(double(v)-*peak);
  int64_t label=gen()%n,best=-1;
  CHECK(!gtc_corpus_score(logits.data(),1,n,&label,&best,&loss,1));
  CHECK(best==peak-logits.begin());
  CHECK(std::abs(loss-(std::log(sum)+double(*peak)-logits[label]))<2e-6);
  logits[gen()%n]=std::numeric_limits<float>::quiet_NaN();
  CHECK(gtc_corpus_score(logits.data(),1,n,&label,&best,&loss,1));
  label=n;
  CHECK(gtc_corpus_score(logits.data(),1,n,&label,&best,&loss,1));
 }

 for(int parallel:{0,1})for(int bits:{8,16,32}){
  auto a=model(parallel,bits),b=model(parallel,bits);CHECK(a&&b);
  CHECK(gtc_neox_prune_final(b.get(),1)==0);
  uint64_t caps[5]={};CHECK(gtc_neox_buffer_capacity(b.get(),caps,5)==0);
  CHECK(caps[0]>0&&caps[1]==2*2*80*8*sizeof(float)&&caps[2]>0);
  CHECK(gtc_neox_residual(b.get(),.02,1)==0);
  CHECK(gtc_neox_residual(b.get(),-.01,1)!=0);
  CHECK(gtc_neox_residual(b.get(),0,0)==0);
  CHECK(gtc_neox_buffer_capacity(b.get(),caps,5)==0&&caps[3]==0);
  std::vector<int64_t> inputs(75);
  for(size_t i=0;i<inputs.size();++i)inputs[i]=(i*5)%17;
  std::vector<float> batched(3*7*17),isolated(batched.size());
  CHECK(gtc_neox_windows(b.get(),inputs.data(),3,25,17,7,batched.data(),batched.size())==0);
  for(size_t i=0;i<3;++i){
   CHECK(gtc_neox_reset(a.get())==0);
   CHECK(gtc_neox_run_range(a.get(),inputs.data()+i*25,25,isolated.data()+i*7*17,7*17,17,7)==0);
  }
  CHECK(close(batched,isolated));
  CHECK(gtc_neox_windows(a.get(),inputs.data(),3,25,17,7,batched.data(),batched.size())!=0);
  CHECK(gtc_neox_windows(b.get(),inputs.data(),3,25,19,7,batched.data(),batched.size())!=0);
  // Reproducible differential fuzzing. Interleave valid windows with
  // invalid tokens and output sizes, checking that the handle stays usable.
  std::mt19937 rng(4253);
  for(unsigned trial=0;trial<100;++trial){
   const size_t width=1+rng()%25,batch=1+rng()%3,first=rng()%width,n=1+rng()%(width-first);
   for(auto&id:inputs)id=rng()%17;
   batched.resize(batch*n*17);isolated.resize(batched.size());
   CHECK(gtc_neox_windows(b.get(),inputs.data(),batch,width,first,n,batched.data(),batched.size()-1)!=0);
   const auto token=inputs[0];inputs[0]=-1;
   CHECK(gtc_neox_windows(b.get(),inputs.data(),batch,width,first,n,batched.data(),batched.size())!=0);
   inputs[0]=token;
   CHECK(gtc_neox_windows(b.get(),inputs.data(),batch,width,first,n,batched.data(),batched.size())==0);
   for(size_t j=0;j<batch;++j){
    CHECK(gtc_neox_reset(a.get())==0);
    CHECK(gtc_neox_run_range(a.get(),inputs.data()+j*width,width,isolated.data()+j*n*17,n*17,first,n)==0);
   }
   CHECK(close(batched,isolated));
  }
  for(size_t count:{65,66,67,70}){
   CHECK(gtc_neox_reset(a.get())==0&&gtc_neox_reset(b.get())==0);
   std::vector<int64_t> ids(count);for(size_t i=0;i<count;++i)ids[i]=int64_t(i%17);
   std::vector<float>x(17*3),y(17*3),u(17),v(17);
   const uint64_t before=gtc_neox_pruned_final_rows(b.get());
   CHECK(gtc_neox_run_range(a.get(),ids.data(),count,x.data(),x.size(),62,3)==0);
   CHECK(gtc_neox_run_range(b.get(),ids.data(),count,y.data(),y.size(),62,3)==0);
   CHECK(close(x,y));CHECK(gtc_neox_pruned_final_rows(b.get())-before==count-3);
   int64_t bad=17,good=2;
   CHECK(gtc_neox_run(b.get(),&bad,1,v.data(),v.size(),1)!=0);
   CHECK(gtc_neox_prune_final(b.get(),0)!=0);
   CHECK(gtc_neox_run(a.get(),&good,1,u.data(),u.size(),1)==0);
   CHECK(gtc_neox_run(b.get(),&good,1,v.data(),v.size(),1)==0);
   CHECK(close(u,v));
   CHECK(gtc_neox_rewind(nullptr,0)!=0);
   CHECK(gtc_neox_rewind(b.get(),count+2)!=0);
   CHECK(gtc_neox_rewind(b.get(),count+1)==0);
   CHECK(gtc_neox_rewind(b.get(),63)==0);
   CHECK(gtc_neox_rewind(b.get(),64)!=0);
   ids[63]=13;
   ids[64]=12;
   CHECK(gtc_neox_reset(a.get())==0);
   CHECK(gtc_neox_run(a.get(),ids.data(),65,u.data(),u.size(),1)==0);
   CHECK(gtc_neox_run(b.get(),ids.data()+63,2,v.data(),v.size(),1)==0);
   CHECK(close(u,v));
   CHECK(gtc_neox_rewind(b.get(),0)==0);
   CHECK(gtc_neox_run(b.get(),ids.data(),65,v.data(),v.size(),1)==0);
   CHECK(close(u,v));
  }
 }
 return 0;
}
