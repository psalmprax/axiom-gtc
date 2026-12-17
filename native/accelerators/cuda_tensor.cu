// Experimental Ampere+ WMMA packed-INT4 projection. Device test required.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstddef>
#include <cstdint>
namespace wmma=nvcuda::wmma;
__global__ void tensor_project(const int8_t*x,const uint8_t*w,int64_t*y,size_t rows,size_t n,size_t o,int zero){
#if __CUDA_ARCH__ >= 800
 __shared__ __align__(32) half a[256],b[256];
 __shared__ __align__(32) float result[256];
 const size_t row0=size_t(blockIdx.y)*16,col0=size_t(blockIdx.x)*16,pitch=(n+1)/2;
 wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> fa;
 wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> fb;
 wmma::fragment<wmma::accumulator,16,16,16,float> acc;
 wmma::fill_fragment(acc,0.0f);
 for(size_t base=0;base<n;base+=16){
  for(unsigned i=threadIdx.x;i<256;i+=32){size_t r=row0+i/16,c=col0+i/16,k=base+i%16;
   a[i]=__int2half_rn(r<rows&&k<n?int(x[r*n+k])-zero:0);
   int v=0;if(c<o&&k<n){unsigned u=(w[c*pitch+k/2]>>(4*(k%2)))&15;v=int(u&7)-int(u&8);}b[i]=__int2half_rn(v);
  }
  __syncwarp();wmma::load_matrix_sync(fa,a,16);wmma::load_matrix_sync(fb,b,16);wmma::mma_sync(acc,fa,fb,acc);__syncwarp();
 }
 wmma::store_matrix_sync(result,acc,16,wmma::mem_row_major);__syncwarp();
 for(unsigned i=threadIdx.x;i<256;i+=32){size_t r=row0+i/16,c=col0+i%16;if(r<rows&&c<o)y[r*o+c]=static_cast<int64_t>(result[i]);}
#endif
}
extern "C" int gtc_cuda_tensor_packed4(const int8_t*x,const uint8_t*w,int64_t*y,size_t rows,size_t n,size_t o,size_t xn,size_t wn,size_t yn,int zero,cudaStream_t stream){
 // 255*8*n < 2^24, so all integer partial sums fit FP32 under
 // exact integer accumulation semantics; device verification required.
 if(!x||!w||!y||!rows||!n||!o||n>8192||rows>1048560||zero< -128||zero>127||rows>10000000/n||o>10000000/((n+1)/2)||rows>10000000/o||rows*o>200000000/n||xn!=rows*n||wn!=o*((n+1)/2)||yn!=rows*o)return 1;
 int device=0;cudaDeviceProp prop{};
 if(cudaGetDevice(&device)!=cudaSuccess||cudaGetDeviceProperties(&prop,device)!=cudaSuccess||prop.major<8)return 1;
 tensor_project<<<dim3(static_cast<unsigned>((o+15)/16),static_cast<unsigned>((rows+15)/16)),32,0,stream>>>(x,w,y,rows,n,o,zero);
 return cudaPeekAtLastError()==cudaSuccess?0:2;
}
