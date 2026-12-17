#include <cstddef>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <memory>
#include "neural_simd.inc"
extern "C" int gtc_neural_conv_i8(const int8_t* x,const int8_t* w,int64_t* y,const size_t* shape,const size_t* kernel,const size_t* stride,const size_t* pad,const size_t* dilation,size_t batch,size_t ci,size_t co,size_t groups,size_t xn,size_t wn,size_t yn,int zero) {
    if(!x||!w||!y||!shape||!kernel||!stride||!pad||!dilation||!batch||!ci||!co||!groups||ci%groups||co%groups||zero< -128||zero>127||batch>1024||ci>4096||co>4096)return 1;
    size_t s=1,k=1,o=1,os[3];
    for(size_t d=0;d<3;++d){if(!shape[d]||!kernel[d]||!stride[d]||!dilation[d]||shape[d]>4096||kernel[d]>4096||pad[d]>4096||stride[d]>4096||dilation[d]>4096)return 1;
        size_t extent=1+(kernel[d]-1)*dilation[d];if(shape[d]+2*pad[d]<extent)return 1;
        os[d]=(shape[d]+2*pad[d]-extent)/stride[d]+1;
        if(s>1000000/shape[d]||k>1000000/kernel[d]||o>1000000/os[d])return 1;
        s*=shape[d];k*=kernel[d];o*=os[d];}
    size_t cg=ci/groups,og=co/groups;
    if(batch>10000000/ci||batch*ci>10000000/s||co>10000000/cg||co*cg>10000000/k||batch>10000000/co||batch*co>10000000/o)return 1;
    if(xn!=batch*ci*s||wn!=co*cg*k||yn!=batch*co*o)return 1;
    size_t total=0;
    for(size_t i=0;i<wn;++i)total+=w[i]!=0;
    if(total&&batch*o>200000000/total)return 1;
    std::fill(y,y+yn,0);
    for(size_t j=0;j<co;++j)for(size_t channel=0;channel<cg;++channel)for(size_t kidx=0;kidx<k;++kidx){
        const int weight=w[(j*cg+channel)*k+kidx];if(!weight)continue;
            const size_t offsets[3]={(kidx/(kernel[1]*kernel[2]))*dilation[0],(kidx/kernel[2]%kernel[1])*dilation[1],(kidx%kernel[2])*dilation[2]};
            size_t lo[3],hi[3];bool empty=false;
            for(size_t q=0;q<3;++q){
                lo[q]=pad[q]>offsets[q]?(pad[q]-offsets[q]+stride[q]-1)/stride[q]:0;
                hi[q]=shape[q]+pad[q]>offsets[q]?std::min(os[q],(shape[q]+pad[q]-offsets[q]+stride[q]-1)/stride[q]):0;
                if(lo[q]>=hi[q])empty=true;
            }
            if(empty)continue;
            size_t c=j/og*cg+channel;
            for(size_t n=0;n<batch;++n)for(size_t a=lo[0];a<hi[0];++a)for(size_t b=lo[1];b<hi[1];++b){
                const size_t i0=a*stride[0]+offsets[0]-pad[0],i1=b*stride[1]+offsets[1]-pad[1],i2=lo[2]*stride[2]+offsets[2]-pad[2];
                const int8_t* src=x+(n*ci+c)*s+(i0*shape[1]+i1)*shape[2]+i2;
                int64_t* dst=y+(n*co+j)*o+(a*os[1]+b)*os[2]+lo[2];
                const size_t count=hi[2]-lo[2];const int v=weight;
                if(stride[2]==1){for(size_t d=0;d<count;++d)dst[d]+=static_cast<int64_t>(int(src[d])-zero)*v;}
                else for(size_t d=0;d<count;++d)dst[d]+=static_cast<int64_t>(int(src[d*stride[2]])-zero)*v;
            }
        }
    return 0;
}
extern "C" int gtc_neural_linear_i4(const int8_t* x,const uint8_t* w,int64_t* y,size_t rows,size_t in,size_t out,size_t xn,size_t wn,size_t yn,int zero){
    if(!x||!w||!y||!rows||!in||!out||zero< -128||zero>127||in>1000000||out>1000000||rows>1000000)return 1;
    size_t pitch=(in+1)/2;
    if(rows>10000000/in||out>10000000/pitch||rows>10000000/out||rows*out>200000000/in||xn!=rows*in||wn!=out*pitch||yn!=rows*out)return 1;
    if(in%2)for(size_t j=0;j<out;++j)if(w[j*pitch+pitch-1]&240)return 1;
    try{
        std::vector<int8_t> decoded(in);const Dot dot=choose_dot();
        for(size_t j=0;j<out;++j){
            int32_t sum=0;
            for(size_t i=0;i<in;++i){int v=(w[j*pitch+i/2]>>(4*(i%2)))&15;if(v>=8)v-=16;decoded[i]=static_cast<int8_t>(v);sum+=v;}
            for(size_t r=0;r<rows;++r){const int64_t acc=dot(x+r*in,decoded.data(),in);y[r*out+j]=static_cast<int64_t>(acc)-static_cast<int64_t>(zero)*sum;}
        }
    }catch(...){return 2;}
    return 0;
}

namespace {
bool tied_shape(size_t rows,size_t in,size_t unique,size_t out,size_t xn,size_t wn,size_t mn,size_t yn,const uint32_t* map){
    if(!rows||!in||!unique||!out||unique>out||rows>1000000||in>1000000||out>1000000||!map)return false;
    if(rows>10000000/in||unique>10000000/in||rows>10000000/out||rows*unique>200000000/in||xn!=rows*in||wn!=unique*in||mn!=out||yn!=rows*out)return false;
    for(size_t j=0;j<out;++j)if(map[j]>=unique)return false;
    return true;
}
}
#include "neural_tied_simd.inc"
extern "C" int gtc_neural_tied_forward_f64(const double* x,const double* w,const uint32_t* map,double* y,size_t rows,size_t in,size_t unique,size_t out,size_t xn,size_t wn,size_t mn,size_t yn){
    if(!x||!w||!y||!tied_shape(rows,in,unique,out,xn,wn,mn,yn,map))return 1;
    try{
        std::vector<double> tmp(unique);const FloatDot dot=choose_float_dot();
        for(size_t r=0;r<rows;++r){
            for(size_t j=0;j<unique;++j)tmp[j]=dot(x+r*in,w+j*in,in);
            for(size_t j=0;j<out;++j)y[r*out+j]=tmp[map[j]];
        }
        return 0;
    }catch(...){return 2;}
}
extern "C" int gtc_neural_tied_backward_f64(const double* x,const double* w,const uint32_t* map,const double* dy,double* dx,double* dw,size_t rows,size_t in,size_t unique,size_t out,size_t xn,size_t wn,size_t mn,size_t yn,size_t dxn,size_t dwn){
    if(!x||!w||!dy||!dx||!dw||dxn!=xn||dwn!=wn||!tied_shape(rows,in,unique,out,xn,wn,mn,yn,map))return 1;
    try{
        std::vector<double> tmp(unique);const FloatGrad grad=choose_float_grad();std::fill(dx,dx+dxn,0);std::fill(dw,dw+dwn,0);
        for(size_t r=0;r<rows;++r){
            std::fill(tmp.begin(),tmp.end(),0);
            for(size_t j=0;j<out;++j)tmp[map[j]]+=dy[r*out+j];
            for(size_t j=0;j<unique;++j)grad(dx+r*in,dw+j*in,x+r*in,w+j*in,in,tmp[j]);
        }
        return 0;
    }catch(...){return 2;}
}

#include "neural_plan.inc"
