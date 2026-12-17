namespace {
struct NeuralPlan {
    size_t in,out,blocks,chunks;
    std::vector<int8_t> weights;
    std::vector<int32_t> sums;
    NeuralPlan(size_t n,size_t o):in(n),out(o),blocks((o+15)/16),chunks((n+3)/4),weights(blocks*chunks*64),sums(blocks*16){}
};
void tile_scalar(const NeuralPlan& p,const int8_t* x,int64_t* y,size_t rows,int zero){
    for(size_t r=0;r<rows;++r)for(size_t b=0;b<p.blocks;++b){int64_t acc[16]{};for(size_t q=0;q<p.chunks;++q){const auto* w=p.weights.data()+(b*p.chunks+q)*64;for(size_t j=0;j<16;++j)for(size_t i=0;i<4 && q*4+i<p.in;++i)acc[j]+=int(x[r*p.in+q*4+i])*int(w[j*4+i]);}for(size_t j=0;j<16&&b*16+j<p.out;++j)y[r*p.out+b*16+j]=acc[j]-int64_t(zero)*p.sums[b*16+j];}
}
#ifdef GTC_NEURAL_X86
template<size_t R>
__attribute__((target("avx512f,avx512bw,avx512vnni,avx512dq"))) void tile_rows(const NeuralPlan& p,const int8_t* x,int64_t* y,size_t b,size_t r,int zero){
    const auto* weights=p.weights.data()+b*p.chunks*64;const size_t count=std::min(size_t(16),p.out-b*16);
    __m512i acc[R];for(auto& a:acc)a=_mm512_setzero_si512();
    const size_t full=p.in/4;
    for(size_t q=0;q<full;++q){const auto w=_mm512_loadu_si512(weights+q*64);
        for(size_t a=0;a<R;++a){int32_t v;std::memcpy(&v,x+(r+a)*p.in+q*4,4);v^=static_cast<int32_t>(0x80808080U);acc[a]=_mm512_dpbusd_epi32(acc[a],_mm512_set1_epi32(v),w);}
    }
    if(p.in%4){const auto w=_mm512_loadu_si512(weights+full*64);for(size_t a=0;a<R;++a){int32_t v=0;std::memcpy(&v,x+(r+a)*p.in+full*4,p.in%4);v^=static_cast<int32_t>(0x80808080U);acc[a]=_mm512_dpbusd_epi32(acc[a],_mm512_set1_epi32(v),w);}}
    const auto correction=_mm512_mullo_epi32(_mm512_loadu_si512(p.sums.data()+b*16),_mm512_set1_epi32(128+zero));
    for(size_t a=0;a<R;++a){const auto corrected=_mm512_sub_epi32(acc[a],correction);auto* dst=y+(r+a)*p.out+b*16;
        if(count==16){_mm512_storeu_si512(dst,_mm512_maskz_cvtepi32_epi64(255,_mm512_castsi512_si256(corrected)));_mm512_storeu_si512(dst+8,_mm512_maskz_cvtepi32_epi64(255,_mm512_extracti64x4_epi64(corrected,1)));}
        else{alignas(64) int32_t values[16];_mm512_store_si512(values,corrected);for(size_t j=0;j<count;++j)dst[j]=values[j];}
    }
}
__attribute__((target("avx512f,avx512bw,avx512vnni,avx512dq"))) void tile_vnni(const NeuralPlan& p,const int8_t* x,int64_t* y,size_t rows,int zero){
    for(size_t b=0;b<p.blocks;++b){size_t r=0;for(;r+4<=rows;r+=4)tile_rows<4>(p,x,y,b,r,zero);for(;r<rows;++r)tile_rows<1>(p,x,y,b,r,zero);}
}
#endif
}
extern "C" int gtc_neural_plan_create(const uint8_t* w,size_t n,size_t o,size_t wn,int bits,void** handle){
    if(!handle)return 1;
    *handle=nullptr;
    if(!w||!n||n>65536||!o||o>1000000||(bits!=4&&bits!=8))return 1;
    size_t pitch=bits==4?(n+1)/2:n;
    if(o>10000000/pitch||wn!=o*pitch||((o+15)/16)>10000000/(((n+3)/4)*64))return 1;
    if(bits==4&&n%2)for(size_t j=0;j<o;++j)if(w[j*pitch+pitch-1]&240)return 1;
    try{auto p=std::make_unique<NeuralPlan>(n,o);for(size_t j=0;j<o;++j)for(size_t i=0;i<n;++i){int v;if(bits==4){v=(w[j*pitch+i/2]>>(4*(i%2)))&15;if(v>=8)v-=16;}else {v=w[j*pitch+i];if(v>=128)v-=256;}p->weights[((j/16)*p->chunks+i/4)*64+(j%16)*4+i%4]=static_cast<int8_t>(v);p->sums[j]+=v;}*handle=p.release();return 0;}catch(...){return 2;}
}
extern "C" void gtc_neural_plan_free(void* handle){delete static_cast<NeuralPlan*>(handle);}
extern "C" int gtc_neural_plan_execute(const void* handle,const int8_t* x,int64_t* y,size_t rows,size_t xn,size_t yn,int zero){
    if(!handle||!x||!y||!rows||zero< -128||zero>127)return 1;
    const auto& p=*static_cast<const NeuralPlan*>(handle);
    if(rows>10000000/p.in||rows>10000000/p.out||rows*p.out>200000000/p.in||xn!=rows*p.in||yn!=rows*p.out)return 1;
#ifdef GTC_NEURAL_X86
    if(__builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512bw")&&__builtin_cpu_supports("avx512vnni")&&__builtin_cpu_supports("avx512dq")){tile_vnni(p,x,y,rows,zero);return 0;}
#endif
    tile_scalar(p,x,y,rows,zero);return 0;
}
extern "C" int gtc_neural_plan_conv(const void* handle,const int8_t* x,int64_t* y,const size_t* shape,const size_t* kernel,const size_t* stride,const size_t* pad,const size_t* dilation,size_t batch,size_t ci,size_t xn,size_t yn,int zero){
    if(!handle||!x||!y||!shape||!kernel||!stride||!pad||!dilation||!batch||!ci||batch>1024||ci>4096||zero< -128||zero>127)return 1;
    const auto& p=*static_cast<const NeuralPlan*>(handle);size_t s=1,k=1,o=1,os[3];
    for(size_t d=0;d<3;++d){if(!shape[d]||!kernel[d]||!stride[d]||!dilation[d]||shape[d]>4096||kernel[d]>4096||stride[d]>4096||pad[d]>4096||dilation[d]>4096)return 1;
        size_t extent=1+(kernel[d]-1)*dilation[d];if(shape[d]+2*pad[d]<extent)return 1;os[d]=(shape[d]+2*pad[d]-extent)/stride[d]+1;
        if(s>1000000/shape[d]||k>65536/kernel[d]||o>1000000/os[d])return 1;
        s*=shape[d];k*=kernel[d];o*=os[d];}
    if(ci>65536/k||ci*k!=p.in||batch>10000000/ci||batch*ci>10000000/s||batch>10000000/p.out||batch*p.out>10000000/o||batch*o>200000000/p.in/p.out||xn!=batch*ci*s||yn!=batch*p.out*o)return 1;
    try{
        const size_t tile=std::min({size_t(64),o,size_t(10000000)/p.in,size_t(10000000)/p.out});
        std::vector<int8_t> patch(tile*p.in);std::vector<int64_t> tmp(tile*p.out);
        for(size_t n=0;n<batch;++n)for(size_t first=0;first<o;first+=tile){size_t rows=std::min(tile,o-first);
            for(size_t r=0;r<rows;++r){size_t q=first+r,a=q/(os[1]*os[2]),b=q/os[2]%os[1],d=q%os[2];auto* dst=patch.data()+r*p.in;
                for(size_t c=0;c<ci;++c)for(size_t ka=0;ka<kernel[0];++ka)for(size_t kb=0;kb<kernel[1];++kb){
                    const size_t ia=a*stride[0]+ka*dilation[0],ib=b*stride[1]+kb*dilation[1];
                    if(ia<pad[0]||ia-pad[0]>=shape[0]||ib<pad[1]||ib-pad[1]>=shape[1]){std::fill(dst,dst+kernel[2],static_cast<int8_t>(zero));dst+=kernel[2];continue;}
                    const auto* src=x+(n*ci+c)*s+((ia-pad[0])*shape[1]+ib-pad[1])*shape[2];const size_t base=d*stride[2];
                    if(dilation[2]==1&&base>=pad[2]&&base-pad[2]<shape[2]&&kernel[2]<=shape[2]-(base-pad[2])){std::memcpy(dst,src+base-pad[2],kernel[2]);dst+=kernel[2];}
                    else for(size_t kd=0;kd<kernel[2];++kd){size_t id=base+kd*dilation[2];*dst++=id>=pad[2]&&id-pad[2]<shape[2]?src[id-pad[2]]:static_cast<int8_t>(zero);}
                }
            }
            int status=gtc_neural_plan_execute(handle,patch.data(),tmp.data(),rows,rows*p.in,rows*p.out,zero);if(status)return status;
            for(size_t j=0;j<p.out;++j)for(size_t r=0;r<rows;++r)y[(n*p.out+j)*o+first+r]=tmp[r*p.out+j];
        }
        return 0;
    }catch(...){return 2;}
}
