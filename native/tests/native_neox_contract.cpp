// Dependency-free native contract test, also executed by ASan/UBSan CTest.
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>
extern "C" {
void* gtc_neox_create(size_t,size_t,size_t,size_t,size_t,size_t,size_t,float,float,int,int);
void gtc_neox_destroy(void*);
int gtc_neox_matrix(void*,size_t,const float*,size_t,const float*,size_t,int);
int gtc_neox_norm(void*,size_t,const float*,size_t);
int gtc_neox_run(void*,const int64_t*,size_t,float*,size_t,int);
int gtc_neox_run_range(void*,const int64_t*,size_t,float*,size_t,size_t,size_t);
int gtc_neox_prune_final(void*,int);
uint64_t gtc_neox_pruned_final_rows(void*);
int gtc_neox_reset(void*);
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
 for(int parallel:{0,1})for(int bits:{8,16,32}){
  auto a=model(parallel,bits),b=model(parallel,bits);CHECK(a&&b);
  CHECK(gtc_neox_prune_final(b.get(),1)==0);
  uint64_t caps[5]={};CHECK(gtc_neox_buffer_capacity(b.get(),caps,5)==0);
  CHECK(caps[0]>0&&caps[1]==2*2*80*8*sizeof(float)&&caps[2]>0);
  CHECK(gtc_neox_residual(b.get(),.02,1)==0);
  CHECK(gtc_neox_residual(b.get(),-.01,1)!=0);
  CHECK(gtc_neox_residual(b.get(),0,0)==0);
  CHECK(gtc_neox_buffer_capacity(b.get(),caps,5)==0&&caps[3]==0);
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
  }
 }
 return 0;
}
