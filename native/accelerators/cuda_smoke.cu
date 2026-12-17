#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
extern "C" int gtc_cuda_packed4(const int8_t*,const uint8_t*,int64_t*,size_t,size_t,size_t,size_t,size_t,size_t,int,cudaStream_t);
int main(){
 int8_t x[3]={-128,2,127};uint8_t w[2]={0x78,0x0f};int64_t result=0;
 int8_t*dx=nullptr;uint8_t*dw=nullptr;int64_t*dy=nullptr;
 int bad=1;
 if(cudaMalloc(&dx,3)==cudaSuccess&&cudaMalloc(&dw,2)==cudaSuccess&&cudaMalloc(&dy,sizeof(int64_t))==cudaSuccess&&cudaMemcpy(dx,x,3,cudaMemcpyHostToDevice)==cudaSuccess&&cudaMemcpy(dw,w,2,cudaMemcpyHostToDevice)==cudaSuccess&&gtc_cuda_packed4(dx,dw,dy,1,3,1,3,2,1,0,nullptr)==0&&cudaDeviceSynchronize()==cudaSuccess&&cudaMemcpy(&result,dy,sizeof(result),cudaMemcpyDeviceToHost)==cudaSuccess&&result==911)bad=0;
 cudaFree(dx);cudaFree(dw);cudaFree(dy);return bad;
}
