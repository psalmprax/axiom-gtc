// Actual binary-field linear-form benchmark, not an LLM/GPU benchmark.
// Fixture: little-endian uint32 matrix count, dimension, row bit masks.
// Output layout is matrix / row / batch. Identical packed inputs and outputs.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using U=uint32_t;
using F=void(*)(const U*,const U*,U*,size_t,size_t,size_t);
__attribute__((target("popcnt"),optimize("no-tree-vectorize")))
void scalar(const U*M,const U*X,U*Y,size_t N,size_t n,size_t b){
 for(size_t m=0;m<N;m++)for(size_t r=0;r<n;r++)for(size_t j=0;j<b;j++)
  Y[(m*n+r)*b+j]=__builtin_popcount(M[m*n+r]&X[m*b+j])&1;
}
__attribute__((target("avx512f,avx512vpopcntdq")))
void vectorized(const U*M,const U*X,U*Y,size_t N,size_t n,size_t b){
 for(size_t m=0;m<N;m++)for(size_t r=0;r<n;r++){
  const auto mask=_mm512_set1_epi32(M[m*n+r]);const auto one=_mm512_set1_epi32(1);
  size_t j=0;for(;j+16<=b;j+=16){
    auto x=_mm512_loadu_si512(X+m*b+j);
    _mm512_storeu_si512(Y+(m*n+r)*b+j,_mm512_and_si512(_mm512_popcnt_epi32(_mm512_and_si512(x,mask)),one));
  }
  for(;j<b;j++)Y[(m*n+r)*b+j]=__builtin_popcount(M[m*n+r]&X[m*b+j])&1;
 }
}
double median(std::vector<double> t){std::sort(t.begin(),t.end());return t[t.size()/2];}
int main(int argc,char**argv){
 if(argc!=2)return 1;
 if(!__builtin_cpu_supports("popcnt")||!__builtin_cpu_supports("avx512f")||!__builtin_cpu_supports("avx512vpopcntdq")){
  std::cout<<"{\"status\":\"UNSUPPORTED_ISA\"}\n";return 2;
 }
 std::ifstream f(argv[1],std::ios::binary);U N=0,n=0;f.read((char*)&N,4);f.read((char*)&n,4);
 if(!f||N<1||N>10000||n<1||n>32)return 3;
 std::vector<U>M(N*n),X(N*269),A(N*n*269),B(A.size());
 f.read((char*)M.data(),M.size()*4);if(!f||f.peek()!=EOF)return 3;
 std::mt19937 rng(9026);for(auto& x:X)x=rng()& (n==32?UINT32_MAX:((1u<<n)-1));
 // Nonmultiple of 16 deliberately exercises the tail.
 const size_t batch=269;
 scalar(M.data(),X.data(),A.data(),N,n,batch);vectorized(M.data(),X.data(),B.data(),N,n,batch);
 if(A!=B)return 4;
 // Independent direct parity calculation, including every tail element.
 for(size_t m=0;m<N;m++)for(size_t r=0;r<n;r++)for(size_t j=0;j<batch;j++){
   U y=0;for(U k=0;k<n;k++)y^=(M[m*n+r]>>k&1)&(X[m*batch+j]>>k&1);
   if(y!=A[(m*n+r)*batch+j])return 4;
 }
 std::vector<double> ts,tv;
 auto time=[&](F op,std::vector<U>&Y){auto start=std::chrono::steady_clock::now();op(M.data(),X.data(),Y.data(),N,n,batch);return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();};
 // Alternate order; matched inputs, preallocated output, CPU only.
 for(int i=0;i<31;i++){if(i&1){tv.push_back(time(vectorized,B));ts.push_back(time(scalar,A));}else{ts.push_back(time(scalar,A));tv.push_back(time(vectorized,B));}}
 if(A!=B)return 4;
 auto s=median(ts),v=median(tv);std::cout<<"{\"status\":\"EXACT_CPU_ISA_BENCHMARK\",\"matrices\":"<<N<<",\"degree\":"<<n<<",\"batch\":"<<batch<<",\"outputs\":"<<A.size()<<",\"scalar_ms\":"<<s<<",\"avx512_ms\":"<<v<<",\"speedup\":"<<s/v<<",\"repetitions\":31}\n";
}
