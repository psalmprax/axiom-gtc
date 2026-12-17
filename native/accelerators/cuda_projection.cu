#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
__global__ void project(const int8_t*x,const uint8_t*w,int64_t*y,size_t rows,size_t n,size_t o,int zero){
 size_t j=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(j>=rows*o)return;
 size_t row=j/o,col=j%o,pitch=(n+1)/2;int64_t acc=0;
 for(size_t i=0;i<n;++i){unsigned v=(w[col*pitch+i/2]>>(4*(i%2)))&15;int weight=int(v&7)-int(v&8);acc+=int64_t(int(x[row*n+i])-zero)*weight;}
 y[j]=acc;
}
// Device buffers only, caller owns stream and synchronization. Ignore the
// unused high nibble for odd n. Launch error status, not execution completion.
extern "C" int gtc_cuda_packed4(const int8_t*x,const uint8_t*w,int64_t*y,size_t rows,size_t n,size_t o,size_t xn,size_t wn,size_t yn,int zero,cudaStream_t stream){
 if(!x||!w||!y||!rows||!n||!o||n>65536||zero< -128||zero>127||rows>10000000/n||o>10000000/((n+1)/2)||rows>10000000/o||rows*o>200000000/n||xn!=rows*n||wn!=o*((n+1)/2)||yn!=rows*o)return 1;
 project<<<static_cast<unsigned>((yn+127)/128),128,0,stream>>>(x,w,y,rows,n,o,zero);
 return cudaPeekAtLastError()==cudaSuccess?0:2;
}
