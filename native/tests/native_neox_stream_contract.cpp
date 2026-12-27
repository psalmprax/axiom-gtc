// AVX2 transient panel contract: all supported row types and policy transitions.
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <vector>
#include <iostream>
#include <memory>
#include <algorithm>
extern "C" {
void* gtc_neox_create(size_t,size_t,size_t,size_t,size_t,size_t,size_t,float,float,int,int);
void gtc_neox_destroy(void*);
int gtc_neox_threads(void*,int);
int gtc_neox_packed_begin(void*,size_t,const float*,size_t);
int gtc_neox_packed_rows(void*,size_t,const int64_t*,size_t,const void*,size_t,const float*,size_t,int);
int gtc_neox_norm(void*,size_t,const float*,size_t);
int gtc_neox_run(void*,const int64_t*,size_t,float*,size_t,int);
int gtc_neox_reset(void*);
int gtc_neox_stream_panels(void*,int,size_t);
size_t gtc_neox_stream_panel_bytes(void*);
int gtc_neox_buffer_capacity(void*,uint64_t*,size_t);
int gtc_neox_residual(void*,double,int);
int gtc_neox_prune_final(void*,int);
}
#define CHECK(x) do{if(!(x)){std::cerr<<"stream contract failure line "<<__LINE__<<'\n';return 1;}}while(0)
using H=std::unique_ptr<void,decltype(&gtc_neox_destroy)>;
H model(){
 constexpr size_t d=256,m=512,v=512;
 H e(gtc_neox_create(v,d,4,1,m,16,96,1e-5f,10000.f,1,0),gtc_neox_destroy);
 if(!e)return e;
 if(!gtc_neox_threads(e.get(),2))return H(nullptr,gtc_neox_destroy);
 const size_t os[]={v,v,3*d,d,m,d},ns[]={d,d,d,d,d,m};
 for(size_t j=0;j<6;++j){
  std::vector<float> bias(os[j],.001f);
  if(gtc_neox_packed_begin(e.get(),j,j<2?nullptr:bias.data(),j<2?0:bias.size()))return H(nullptr,gtc_neox_destroy);
  for(int bits:{4,8,16,32}){
   std::vector<int64_t> ids;for(size_t row=0;row<os[j];++row)if(row%4==size_t(bits==4?0:bits==8?1:bits==16?2:3))ids.push_back(row);
   std::vector<float> scales(ids.size(),.002f);
   const size_t n=ns[j],count=ids.size();
   int status=1;
   if(bits==4){std::vector<uint8_t>w(count*n/2);for(size_t i=0;i<w.size();++i)w[i]=uint8_t((i*17+j*7)%256);status=gtc_neox_packed_rows(e.get(),j,ids.data(),count,w.data(),w.size(),scales.data(),count,bits);}
   if(bits==8){std::vector<int8_t>w(count*n);for(size_t i=0;i<w.size();++i)w[i]=int8_t(int((i*11+j*5)%31)-15);status=gtc_neox_packed_rows(e.get(),j,ids.data(),count,w.data(),w.size(),scales.data(),count,bits);}
   if(bits==16){std::vector<int16_t>w(count*n);for(size_t i=0;i<w.size();++i)w[i]=int16_t(int((i*13+j*3)%37)-18);status=gtc_neox_packed_rows(e.get(),j,ids.data(),count,w.data(),w.size(),scales.data(),count,bits);}
   if(bits==32){std::vector<float>w(count*n);for(size_t i=0;i<w.size();++i)w[i]=float(int((i*7+j)%29)-14)*.002f;status=gtc_neox_packed_rows(e.get(),j,ids.data(),count,w.data(),w.size(),nullptr,0,bits);}
   if(status)return H(nullptr,gtc_neox_destroy);
  }
 }
 for(size_t l=0;l<2;++l){std::vector<float> norm((l?2:4)*d);for(size_t i=0;i<norm.size();++i)norm[i]=i%(2*d)<d?1.f:0.f;if(gtc_neox_norm(e.get(),l,norm.data(),norm.size()))return H(nullptr,gtc_neox_destroy);}
 return e;
}
int main(){
 CHECK(gtc_neox_stream_panels(nullptr,1,32)!=0);
 auto a=model(),b=model();CHECK(a&&b);CHECK(gtc_neox_stream_panels(b.get(),1,7)!=0);CHECK(gtc_neox_stream_panels(b.get(),1,257)!=0);
 if(gtc_neox_stream_panels(b.get(),1,32)){std::cout<<"SKIP: AVX2+FMA unavailable\n";return 0;}
 uint64_t before[5],after[5];CHECK(!gtc_neox_buffer_capacity(a.get(),before,5));CHECK(!gtc_neox_buffer_capacity(b.get(),after,5));
 CHECK(after[0]==before[0]&&after[1]==before[1]);CHECK(gtc_neox_stream_panel_bytes(b.get())>0&&gtc_neox_stream_panel_bytes(b.get())<=4194304);CHECK(after[2]-before[2]==gtc_neox_stream_panel_bytes(b.get()));
 CHECK(gtc_neox_threads(b.get(),1)==0);CHECK(gtc_neox_residual(b.get(),.01,1)!=0);
 CHECK(!gtc_neox_prune_final(a.get(),1));CHECK(!gtc_neox_prune_final(b.get(),1));
 std::vector<int64_t> ids(96);for(size_t i=0;i<ids.size();++i)ids[i]=int64_t(i*17%512);
 double maxerr=0;
 for(size_t rows:{8u,31u,32u,33u,64u,65u})for(int last:{0,1}){
  CHECK(!gtc_neox_reset(a.get()));CHECK(!gtc_neox_reset(b.get()));
  std::vector<float>x((last?1:rows)*512),y(x.size());CHECK(!gtc_neox_run(a.get(),ids.data(),rows,x.data(),x.size(),last));CHECK(!gtc_neox_run(b.get(),ids.data(),rows,y.data(),y.size(),last));
  for(size_t i=0;i<x.size();++i){const double e=std::abs(double(x[i])-y[i]);maxerr=std::max(maxerr,e);CHECK(std::isfinite(y[i])&&e<.0005);if(rows<32)CHECK(x[i]==y[i]);}
  CHECK(gtc_neox_stream_panels(b.get(),0,32)!=0); // no mutation midstream
  const int64_t id=5;std::vector<float>dx(512),dy(512);CHECK(!gtc_neox_run(a.get(),&id,1,dx.data(),512,1));CHECK(!gtc_neox_run(b.get(),&id,1,dy.data(),512,1));
  for(size_t i=0;i<dx.size();++i)CHECK(std::abs(dx[i]-dy[i])<.0005);
 }
 CHECK(!gtc_neox_reset(b.get()));CHECK(!gtc_neox_stream_panels(b.get(),0,32));CHECK(gtc_neox_stream_panel_bytes(b.get())==0);
 CHECK(!gtc_neox_buffer_capacity(b.get(),after,5));CHECK(after[2]==before[2]);
 std::cout<<"PASS mixed INT4/8/16/FP32, 12 prefill+decode cases, exact fallback and capacity; max abs error "<<maxerr<<'\n';return 0;
}
