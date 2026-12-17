#include <cstddef>
#include <cstdint>
#include <vector>
#include <algorithm>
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
    struct Tap{size_t c,a,b,d;int v;};
    try {
        std::vector<std::vector<Tap>> taps(co);size_t total=0;
        for(size_t j=0;j<co;++j)for(size_t c=0;c<cg;++c)for(size_t q=0;q<k;++q){int v=w[(j*cg+c)*k+q];if(v){taps[j].push_back({c,q/(kernel[1]*kernel[2]),q/kernel[2]%kernel[1],q%kernel[2],v});++total;}}
        if(total&&batch*o>200000000/total)return 1;
        std::fill(y,y+yn,0);
        for(size_t j=0;j<co;++j)for(const auto& t:taps[j]){
            const size_t offsets[3]={t.a*dilation[0],t.b*dilation[1],t.d*dilation[2]};
            size_t lo[3],hi[3];bool empty=false;
            for(size_t q=0;q<3;++q){
                lo[q]=pad[q]>offsets[q]?(pad[q]-offsets[q]+stride[q]-1)/stride[q]:0;
                hi[q]=shape[q]+pad[q]>offsets[q]?std::min(os[q],(shape[q]+pad[q]-offsets[q]+stride[q]-1)/stride[q]):0;
                if(lo[q]>=hi[q])empty=true;
            }
            if(empty)continue;
            size_t c=j/og*cg+t.c;
            for(size_t n=0;n<batch;++n)for(size_t a=lo[0];a<hi[0];++a)for(size_t b=lo[1];b<hi[1];++b){
                const size_t i0=a*stride[0]+offsets[0]-pad[0],i1=b*stride[1]+offsets[1]-pad[1],i2=lo[2]*stride[2]+offsets[2]-pad[2];
                const int8_t* src=x+(n*ci+c)*s+(i0*shape[1]+i1)*shape[2]+i2;
                int64_t* dst=y+(n*co+j)*o+(a*os[1]+b)*os[2]+lo[2];
                const size_t count=hi[2]-lo[2];const int v=t.v;
                if(stride[2]==1){for(size_t d=0;d<count;++d)dst[d]+=static_cast<int64_t>(int(src[d])-zero)*v;}
                else for(size_t d=0;d<count;++d)dst[d]+=static_cast<int64_t>(int(src[d*stride[2]])-zero)*v;
            }
        }
        return 0;
    }catch(...){return 2;}
}
extern "C" int gtc_neural_linear_i4(const int8_t* x,const uint8_t* w,int64_t* y,size_t rows,size_t in,size_t out,size_t xn,size_t wn,size_t yn,int zero){
    if(!x||!w||!y||!rows||!in||!out||zero< -128||zero>127||in>1000000||out>1000000||rows>1000000)return 1;
    size_t pitch=(in+1)/2;
    if(rows>10000000/in||out>10000000/pitch||rows>10000000/out||rows*out>200000000/in||xn!=rows*in||wn!=out*pitch||yn!=rows*out)return 1;
    if(in%2)for(size_t j=0;j<out;++j)if(w[j*pitch+pitch-1]&240)return 1;
    try{
        std::vector<int8_t> decoded(in);
        for(size_t j=0;j<out;++j){
            int32_t sum=0;
            for(size_t i=0;i<in;++i){int v=(w[j*pitch+i/2]>>(4*(i%2)))&15;if(v>=8)v-=16;decoded[i]=static_cast<int8_t>(v);sum+=v;}
            for(size_t r=0;r<rows;++r){int32_t acc=0;const int8_t* src=x+r*in;for(size_t i=0;i<in;++i)acc+=int(src[i])*int(decoded[i]);y[r*out+j]=static_cast<int64_t>(acc)-static_cast<int64_t>(zero)*sum;}
        }
    }catch(...){return 2;}
    return 0;
}
