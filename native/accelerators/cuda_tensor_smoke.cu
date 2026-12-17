#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
#include <vector>
extern "C" int gtc_cuda_tensor_packed4(const int8_t*,const uint8_t*,int64_t*,size_t,size_t,size_t,size_t,size_t,size_t,int,cudaStream_t);
int main(){
 for(size_t n:{size_t(19),size_t(8192)}){
  const size_t rows=17,o=23,pitch=(n+1)/2;std::vector<int8_t>x(rows*n);std::vector<uint8_t>w(o*pitch);std::vector<int64_t>y(rows*o);
  for(size_t i=0;i<x.size();++i)x[i]=static_cast<int8_t>(int(i%256)-128);
  for(size_t i=0;i<o*n;++i){int v=int(i%16)-8;w[(i/n)*pitch+(i%n)/2]|=(v&15)<<(4*((i%n)%2));}
  int8_t*dx=nullptr;uint8_t*dw=nullptr;int64_t*dy=nullptr;
  bool bad=cudaMalloc(&dx,x.size())!=cudaSuccess||cudaMalloc(&dw,w.size())!=cudaSuccess||cudaMalloc(&dy,y.size()*sizeof(int64_t))!=cudaSuccess;
  if(!bad)bad=cudaMemcpy(dx,x.data(),x.size(),cudaMemcpyHostToDevice)!=cudaSuccess||cudaMemcpy(dw,w.data(),w.size(),cudaMemcpyHostToDevice)!=cudaSuccess;
  for(int zero:{-128,0,127}){
   if(bad)break;
   bad=gtc_cuda_tensor_packed4(dx,dw,dy,rows,n,o,x.size(),w.size(),y.size(),zero,nullptr)!=0||cudaDeviceSynchronize()!=cudaSuccess||cudaMemcpy(y.data(),dy,y.size()*sizeof(int64_t),cudaMemcpyDeviceToHost)!=cudaSuccess;
   if(!bad)for(size_t r=0;r<rows;++r)for(size_t c=0;c<o;++c){int64_t ref=0;for(size_t k=0;k<n;++k)ref+=int64_t(int(x[r*n+k])-zero)*(int((c*n+k)%16)-8);if(y[r*o+c]!=ref)bad=true;}
  }
  cudaFree(dx);cudaFree(dw);cudaFree(dy);if(bad)return 1;
 }return 0;
}
