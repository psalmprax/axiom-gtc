// Matched native ABI A/B. Build both libraries with identical flags, then:
// g++ -O3 -std=c++17 benchmarks/scalar_native_limb_ab.cpp -ldl -o /tmp/scalar-ab
// /tmp/scalar-ab /path/old.so /path/new.so
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using Fn=int(*)(const uint8_t*,size_t,const uint8_t*,size_t,size_t,uint8_t*,size_t,size_t*);
using Clock=std::chrono::steady_clock;
using Bytes=std::vector<uint8_t>;
int main(int argc,char** argv){
 if(argc!=3)return 1;
 void* h[2]={dlopen(argv[1],RTLD_NOW|RTLD_LOCAL),dlopen(argv[2],RTLD_NOW|RTLD_LOCAL)};
 if(!h[0]||!h[1])throw std::runtime_error(dlerror());
 Fn f[2]={reinterpret_cast<Fn>(dlsym(h[0],"gtc_mul_integer")),reinterpret_cast<Fn>(dlsym(h[1],"gtc_mul_integer"))};
 if(!f[0]||!f[1])return 2;
 std::mt19937_64 rng(485797);
 auto make=[&](size_t bits){Bytes p(1+(bits+7)/8);p[0]=rng()&1;for(size_t i=1;i<p.size();i++)p[i]=rng()&255;p.back()&=(1u<<((bits-1)%8+1))-1;p.back()|=1u<<((bits-1)%8);return p;};
 std::cout<<"family,bits_a,bits_b,baseline_ns,candidate_ns,speedup,iterations\n";
 for(auto family:{"random","square","unbalanced"})for(size_t w:{64,128,256,512,1024,1900,2048,2049,4096,16384,65536,262144,1048576}){
  const size_t bw=std::string(family)=="unbalanced"?64:w;
  std::vector<Bytes> a,b;for(int i=0;i<8;i++){a.push_back(make(w));b.push_back(std::string(family)=="square"?a.back():make(bw));}
  size_t cap=1+(w+bw+7)/8;Bytes out[2]={Bytes(cap),Bytes(cap)};size_t written[2];
  for(int i=0;i<8;i++){for(int k=0;k<2;k++)if(f[k](a[i].data(),a[i].size(),b[i].data(),b[i].size(),w+bw,out[k].data(),cap,&written[k]))return 3;if(written[0]!=written[1]||out[0]!=out[1])return 4;}
  auto run=[&](int k,size_t n){auto t=Clock::now();for(size_t i=0;i<n;i++){auto j=i%8;if(f[k](a[j].data(),a[j].size(),b[j].data(),b[j].size(),w+bw,out[k].data(),cap,&written[k]))std::abort();}return std::chrono::duration<double,std::nano>(Clock::now()-t).count();};
  size_t n=1;while(n<262144&&run(0,n)<2000000)n*=2;
  std::vector<double> samples[2];for(int r=0;r<9;r++){int k=rng()&1;samples[k].push_back(run(k,n)/n);samples[1-k].push_back(run(1-k,n)/n);}
  for(auto& s:samples)std::sort(s.begin(),s.end());double x=samples[0][4],y=samples[1][4];
  std::cout<<family<<','<<w<<','<<bw<<','<<x<<','<<y<<','<<x/y<<','<<n<<'\n';
 }
 for(auto x:h)dlclose(x);
}
