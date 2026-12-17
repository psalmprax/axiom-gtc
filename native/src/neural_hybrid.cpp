#include <cstddef>
#include <cstdint>
#include <limits>
// Valid contiguous disjoint buffers; validate all indices and negation
// overflow before writing. Null signs means all positive.
extern "C" int gtc_neural_signed_gather_i64(const int64_t* x,const int64_t* ids,const int64_t* signs,int64_t* y,size_t rows,size_t unique,size_t out,size_t xn,size_t yn){
    if(!x||!ids||!y||!rows||!unique||!out||unique>out||rows>10000000/unique||rows>10000000/out||xn!=rows*unique||yn!=rows*out)return 1;
    bool negative=false;
    for(size_t j=0;j<out;++j){if(ids[j]<0||uint64_t(ids[j])>=unique||(signs&&signs[j]!=1&&signs[j]!=-1))return 1;if(signs&&signs[j]<0)negative=true;}
    if(negative)for(size_t i=0;i<xn;++i)if(x[i]==std::numeric_limits<int64_t>::min())return 1;
    for(size_t r=0;r<rows;++r){const auto* src=x+r*unique;auto* dst=y+r*out;
        if(negative)for(size_t j=0;j<out;++j){const auto v=src[ids[j]];dst[j]=signs[j]<0?-v:v;}
        else for(size_t j=0;j<out;++j)dst[j]=src[ids[j]];
    }
    return 0;
}
