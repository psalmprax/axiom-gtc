#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
#include <vector>
extern "C" int gtc_cuda_tensor_packed4(const int8_t*,const uint8_t*,int64_t*,size_t,size_t,size_t,size_t,size_t,size_t,int,cudaStream_t);
extern "C" int gtc_cuda_tensor_packed4_bias_relu(const int8_t*,const uint8_t*,const int32_t*,int64_t*,size_t,size_t,size_t,size_t,size_t,size_t,size_t,int,int,cudaStream_t);
extern "C" int gtc_cuda_tensor_int8(const int8_t*,const int8_t*,int64_t*,size_t,size_t,size_t,size_t,size_t,size_t,int,cudaStream_t);
int test8(){
 for(size_t n:{size_t(19),size_t(257),size_t(8193)}){
  const size_t r=17,o=23;std::vector<int8_t>x(r*n),w(o*n);std::vector<int64_t>y(r*o);
  for(size_t i=0;i<x.size();++i)x[i]=int8_t(i%256-128);
  for(size_t i=0;i<w.size();++i)w[i]=int8_t(127-int(i%256));
  int8_t*dx=nullptr;int8_t*dw=nullptr;int64_t*dy=nullptr;
  bool bad=cudaMalloc(&dx,x.size())!=cudaSuccess||cudaMalloc(&dw,w.size())!=cudaSuccess||cudaMalloc(&dy,y.size()*sizeof(int64_t))!=cudaSuccess;
  if(!bad)bad=cudaMemcpy(dx,x.data(),x.size(),cudaMemcpyHostToDevice)!=cudaSuccess||cudaMemcpy(dw,w.data(),w.size(),cudaMemcpyHostToDevice)!=cudaSuccess;
  for(int zero:{-128,0,127}){
   if(bad)break;
   bad=gtc_cuda_tensor_int8(dx,dw,dy,r,n,o,x.size(),w.size(),y.size(),zero,nullptr)!=0||cudaDeviceSynchronize()!=cudaSuccess||cudaMemcpy(y.data(),dy,y.size()*sizeof(int64_t),cudaMemcpyDeviceToHost)!=cudaSuccess;
   if(!bad)for(size_t i=0;i<r;++i)for(size_t j=0;j<o;++j){int64_t ref=0;for(size_t k=0;k<n;++k)ref+=int64_t(int(x[i*n+k])-zero)*int(w[j*n+k]);if(ref!=y[i*o+j])bad=true;}
  }
  cudaFree(dx);cudaFree(dw);cudaFree(dy);if(bad)return 1;
 }return 0;
}
int main(){
 if(test8())return 1;
 for(size_t n:{size_t(19),size_t(8192)}){
  const size_t rows=17,o=23,pitch=(n+1)/2;std::vector<int8_t>x(rows*n);std::vector<uint8_t>w(o*pitch);std::vector<int64_t>y(rows*o);
  for(size_t i=0;i<x.size();++i)x[i]=static_cast<int8_t>(int(i%256)-128);
  for(size_t i=0;i<o*n;++i){int v=int(i%16)-8;w[(i/n)*pitch+(i%n)/2]|=(v&15)<<(4*((i%n)%2));}
  int8_t*dx=nullptr;uint8_t*dw=nullptr;int64_t*dy=nullptr;int32_t*db=nullptr;std::vector<int32_t>bias(o);for(size_t c=0;c<o;++c)bias[c]=int32_t(c)-12;
  bool bad=cudaMalloc(&dx,x.size())!=cudaSuccess||cudaMalloc(&dw,w.size())!=cudaSuccess||cudaMalloc(&dy,y.size()*sizeof(int64_t))!=cudaSuccess||cudaMalloc(&db,bias.size()*sizeof(int32_t))!=cudaSuccess;
  if(!bad)bad=cudaMemcpy(dx,x.data(),x.size(),cudaMemcpyHostToDevice)!=cudaSuccess||cudaMemcpy(dw,w.data(),w.size(),cudaMemcpyHostToDevice)!=cudaSuccess||cudaMemcpy(db,bias.data(),bias.size()*sizeof(int32_t),cudaMemcpyHostToDevice)!=cudaSuccess;
  for(int zero:{-128,0,127}){
   if(bad)break;
   bad=gtc_cuda_tensor_packed4(dx,dw,dy,rows,n,o,x.size(),w.size(),y.size(),zero,nullptr)!=0||cudaDeviceSynchronize()!=cudaSuccess||cudaMemcpy(y.data(),dy,y.size()*sizeof(int64_t),cudaMemcpyDeviceToHost)!=cudaSuccess;
   if(!bad)for(size_t r=0;r<rows;++r)for(size_t c=0;c<o;++c){int64_t ref=0;for(size_t k=0;k<n;++k)ref+=int64_t(int(x[r*n+k])-zero)*(int((c*n+k)%16)-8);if(y[r*o+c]!=ref)bad=true;}
   if(!bad)bad=gtc_cuda_tensor_packed4_bias_relu(dx,dw,db,dy,rows,n,o,x.size(),w.size(),bias.size(),y.size(),zero,1,nullptr)!=0||cudaDeviceSynchronize()!=cudaSuccess||cudaMemcpy(y.data(),dy,y.size()*sizeof(int64_t),cudaMemcpyDeviceToHost)!=cudaSuccess;
   if(!bad)for(size_t r=0;r<rows;++r)for(size_t c=0;c<o;++c){int64_t ref=bias[c];for(size_t k=0;k<n;++k)ref+=int64_t(int(x[r*n+k])-zero)*(int((c*n+k)%16)-8);if(y[r*o+c]!=(ref<0?0:ref))bad=true;}
  }
  cudaFree(db);cudaFree(dx);cudaFree(dw);cudaFree(dy);if(bad)return 1;
 }return 0;
}
