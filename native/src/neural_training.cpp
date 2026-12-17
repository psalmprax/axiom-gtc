#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>
// Contiguous NCDHW, O(C/groups)KDHW. Optional gradients. Valid disjoint arrays.
extern "C" int gtc_conv64(const double*x,const double*w,const double*dy,double*y,double*dx,double*dw,const size_t*shape,const size_t*kernel,const size_t*stride,const size_t*pad,const size_t*dilation,size_t batch,size_t ci,size_t co,size_t groups,size_t xn,size_t wn,size_t yn,int backward){
 if(!x||!w||!shape||!kernel||!stride||!pad||!dilation||!batch||!ci||!co||!groups||ci%groups||co%groups||batch>1024||ci>4096||co>4096||(backward!=0&&backward!=1)||(backward?(!dy||!dx||!dw):!y))return 1;
 size_t s=1,k=1,o=1,os[3];for(size_t d=0;d<3;++d){if(!shape[d]||!kernel[d]||!stride[d]||!dilation[d]||shape[d]>4096||kernel[d]>4096||stride[d]>4096||pad[d]>4096||dilation[d]>4096)return 1;size_t extent=1+(kernel[d]-1)*dilation[d];if(shape[d]+2*pad[d]<extent)return 1;os[d]=(shape[d]+2*pad[d]-extent)/stride[d]+1;if(s>1000000/shape[d]||k>1000000/kernel[d]||o>1000000/os[d])return 1;s*=shape[d];k*=kernel[d];o*=os[d];}
 size_t cg=ci/groups,og=co/groups;if(batch>10000000/ci||batch*ci>10000000/s||co>10000000/cg||co*cg>10000000/k||batch>10000000/co||batch*co>10000000/o||xn!=batch*ci*s||wn!=co*cg*k||yn!=batch*co*o||batch*o>100000000/wn)return 1;
 if(backward){std::fill(dx,dx+xn,0);std::fill(dw,dw+wn,0);}else std::fill(y,y+yn,0);
 for(size_t n=0;n<batch;++n)for(size_t j=0;j<co;++j)for(size_t c=0;c<cg;++c)for(size_t q=0;q<k;++q){
  size_t off[3]={q/(kernel[1]*kernel[2])*dilation[0],q/kernel[2]%kernel[1]*dilation[1],q%kernel[2]*dilation[2]},lo[3],hi[3];bool empty=false;
  for(size_t d=0;d<3;++d){lo[d]=pad[d]>off[d]?(pad[d]-off[d]+stride[d]-1)/stride[d]:0;hi[d]=shape[d]+pad[d]>off[d]?std::min(os[d],(shape[d]+pad[d]-off[d]+stride[d]-1)/stride[d]):0;if(lo[d]>=hi[d])empty=true;}if(empty)continue;
  size_t wi=(j*cg+c)*k+q,xc=(n*ci+j/og*cg+c)*s,yc=(n*co+j)*o;double weight=w[wi],sum=0;
  for(size_t a=lo[0];a<hi[0];++a)for(size_t b=lo[1];b<hi[1];++b){size_t ia=a*stride[0]+off[0]-pad[0],ib=b*stride[1]+off[1]-pad[1],ix=xc+(ia*shape[1]+ib)*shape[2]+lo[2]*stride[2]+off[2]-pad[2],iy=yc+(a*os[1]+b)*os[2]+lo[2];
   for(size_t t=0;t<hi[2]-lo[2];++t){size_t u=ix+t*stride[2],v=iy+t;if(backward){dx[u]+=weight*dy[v];sum+=x[u]*dy[v];}else y[v]+=weight*x[u];}}
  if(backward)dw[wi]+=sum;
 }return 0;
}
