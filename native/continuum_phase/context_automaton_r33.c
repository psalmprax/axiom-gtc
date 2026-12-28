/* Exact packed 24-bit weighted continuation automaton, no expanded tables. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#define V 27
static inline uint32_t get24(const uint8_t *p,size_t i){p+=3*i;return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16);}
static inline uint32_t occurrence(const uint8_t *occ,const uint32_t *sk,const uint32_t *sv,size_t sn,uint32_t v){
    if(occ[v]!=255)return occ[v];size_t lo=0,hi=sn;
    while(lo<hi){size_t m=lo+(hi-lo)/2;if(sk[m]<v)lo=m+1;else hi=m;}
    return lo<sn&&sk[lo]==v?sv[lo]:UINT32_MAX;
}
static inline uint32_t step(const uint8_t *off,const uint8_t*sym,const uint8_t*dest,uint32_t v,uint8_t ch){
    if(v==UINT32_MAX)return v;uint32_t a=get24(off,v),b=get24(off,v+1);
    for(uint32_t j=a;j<b;j++)if(sym[j]==ch)return get24(dest,j);return UINT32_MAX;
}
static inline int row(const uint8_t *off,const uint8_t*sym,const uint8_t*dest,const uint8_t*occ,const uint32_t*sk,const uint32_t*sv,size_t sn,uint32_t v,uint16_t*out){
    if(v==UINT32_MAX)return 0;uint32_t a=get24(off,v),b=get24(off,v+1);
    for(uint32_t j=a;j<b;j++){uint32_t n=occurrence(occ,sk,sv,sn,get24(dest,j));if(n>65535)return 2;out[sym[j]]=(uint16_t)n;}return 0;
}
int axiom_context_counts(size_t batch,size_t ctx,size_t order,size_t states,size_t trans,size_t overflow,size_t root,
 const uint8_t *off,const uint8_t*sym,const uint8_t*dest,const uint8_t*occ,const uint32_t*sk,const uint32_t*sv,const uint8_t*toks,uint16_t*out){
    if(!batch||batch>4096||!ctx||ctx>128||!order||order>12||!states||states>=1u<<24||trans>=1u<<24||root>=states||!off||!sym||!dest||!occ||!toks||!out||(overflow&&(!sk||!sv)))return 1;
    if(get24(off,0)!=0||get24(off,states)!=trans)return 1;
    for(size_t i=0;i<states;i++)if(get24(off,i)>get24(off,i+1)||get24(off,i+1)>trans)return 1;
    for(size_t i=0;i<trans;i++)if(sym[i]>=V||get24(dest,i)>=states)return 1;
    for(size_t i=0;i<overflow;i++)if(sk[i]>=states||occ[sk[i]]!=255||sv[i]<255||sv[i]>65535||(i&&sk[i-1]>=sk[i]))return 1;
    memset(out,0,batch*ctx*(order+1)*V*sizeof(uint16_t));
    for(size_t b=0;b<batch;b++){
        uint32_t st[13];for(size_t k=0;k<=order;k++)st[k]=UINT32_MAX;
        for(size_t t=0;t<ctx;t++){
            uint8_t ch=toks[b*ctx+t];if(ch>=V)return 1;
            size_t kmax=t+1<order?t+1:order;uint16_t *d=out+(b*ctx+t)*(order+1)*V;
            for(size_t k=kmax;k>1;k--)st[k]=step(off,sym,dest,st[k-1],ch);
            st[1]=step(off,sym,dest,(uint32_t)root,ch);
            if(row(off,sym,dest,occ,sk,sv,overflow,(uint32_t)root,d))return 2;
            for(size_t k=1;k<=kmax;k++)if(row(off,sym,dest,occ,sk,sv,overflow,st[k],d+k*V))return 2;
        }
    }
    return 0;
}

/* Exact reverse FM-index: uint16 rank checkpoint and byte BWT. */
#include <limits.h>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
__attribute__((target("avx2"))) static uint32_t avx_count(const uint8_t*p,size_t n,uint8_t ch){
    __m256i needle=_mm256_set1_epi8((char)ch);uint32_t count=0;size_t j=0;
    for(;j+32<=n;j+=32){__m256i x=_mm256_loadu_si256((const __m256i*)(p+j));count+=__builtin_popcount((unsigned)_mm256_movemask_epi8(_mm256_cmpeq_epi8(x,needle)));}
    for(;j<n;j++)count+=(p[j]==ch);return count;
}
#endif
static inline uint32_t count_char(const uint8_t *p,size_t n,uint8_t ch,int simd){
#if defined(__x86_64__) && defined(__GNUC__)
    if(simd)return avx_count(p,n,ch);
#endif
    uint32_t c=0;for(size_t i=0;i<n;i++)c+=(p[i]==ch);return c;
}
static inline uint32_t rank_char(const uint8_t*bwt,const uint16_t*cp,size_t block,uint8_t ch,uint32_t pos,int simd){
    size_t b=pos/block;return (uint32_t)cp[b*28+ch]+count_char(bwt+b*block,pos-b*block,ch,simd);
}
static inline int fm_row(const uint8_t*bwt,const uint16_t*cp,size_t block,uint32_t lo,uint32_t hi,uint16_t*out){
    if(lo==hi)return 0;if(hi-lo<block/2){for(size_t j=lo;j<hi;j++){uint8_t c=bwt[j];if(c)out[c-1]++;}return 0;}size_t a=lo/block,b=hi/block;int32_t v[28];
    for(size_t c=0;c<28;c++)v[c]=(int32_t)cp[b*28+c]-(int32_t)cp[a*28+c];
    for(size_t j=b*block;j<hi;j++)v[bwt[j]]++;
    for(size_t j=a*block;j<lo;j++)v[bwt[j]]--;
    for(size_t c=1;c<28;c++){if(v[c]<0||v[c]>65535)return 2;out[c-1]=(uint16_t)v[c];}
    return 0;
}
int axiom_fm_context_counts(size_t batch,size_t ctx,size_t order,size_t n,size_t block,size_t rows,
 const uint8_t*bwt,const uint16_t*cp,const uint32_t*cumulative,const uint8_t*toks,uint16_t*out){
    if(!batch||batch>4096||!ctx||ctx>128||!order||order>24||!n||n>UINT32_MAX||!(block==64||block==128||block==256)||rows!=n/block+1||!bwt||!cp||!cumulative||!toks||!out)return 1;
    for(size_t i=0;i<n;i++)if(bwt[i]>=28)return 1;
    for(size_t i=0;i<28;i++)if(cumulative[i]>n||(i&&cumulative[i-1]>cumulative[i]))return 1;
    int simd=0;
#if defined(__x86_64__) && defined(__GNUC__)
    simd=__builtin_cpu_supports("avx2");
#endif
    memset(out,0,batch*ctx*(order+1)*V*sizeof(uint16_t));
    for(size_t b=0;b<batch;b++){
        uint32_t lo[25]={0},hi[25]={0};hi[0]=(uint32_t)n;
        for(size_t t=0;t<ctx;t++){
            uint8_t ch=toks[b*ctx+t]+1;if(ch>=28||!ch)return 1;
            size_t kmax=t+1<order?t+1:order;uint16_t*d=out+(b*ctx+t)*(order+1)*V;
            for(size_t k=kmax;k>0;k--){
                if(lo[k-1]==hi[k-1]){lo[k]=hi[k]=0;continue;}
                lo[k]=cumulative[ch]+rank_char(bwt,cp,block,ch,lo[k-1],simd);hi[k]=(hi[k-1]-lo[k-1]<block/2)?lo[k]+count_char(bwt+lo[k-1],hi[k-1]-lo[k-1],ch,simd):cumulative[ch]+rank_char(bwt,cp,block,ch,hi[k-1],simd);
                if(lo[k]>hi[k]||hi[k]>n)return 2;
            }
            if(fm_row(bwt,cp,block,0,(uint32_t)n,d))return 2;
            for(size_t k=1;k<=kmax;k++)if(fm_row(bwt,cp,block,lo[k],hi[k],d+k*V))return 2;
        }
    }
    return 0;
}

/* Exact five-bit Boolean rank. Every symbol equality is a five-plane mask;
 * popcount replaces scanning 64 individual symbols. */
static inline uint64_t eq_mask(const uint64_t*p,uint8_t ch){
    uint64_t v=UINT64_MAX;for(unsigned i=0;i<5;i++)v&=(ch>>i&1)?p[i]:~p[i];return v;
}
static inline uint64_t lowmask(unsigned n){return n==64?UINT64_MAX:((UINT64_C(1)<<n)-1);}
static inline uint32_t bitrank(const uint64_t*p,const uint16_t*cp,size_t block,uint8_t ch,uint32_t pos){
    size_t b=pos/block,start=b*block/64,g=pos/64;uint32_t count=cp[b*28+ch];
    for(size_t j=start;j<g;j++)count+=__builtin_popcountll(eq_mask(p+j*5,ch));
    if(pos%64)count+=__builtin_popcountll(eq_mask(p+g*5,ch)&lowmask(pos%64));return count;
}
static inline uint8_t bitdecode(const uint64_t*p,uint32_t pos){
    const uint64_t*q=p+(pos/64)*5;unsigned r=pos%64;uint8_t ch=0;
    for(unsigned i=0;i<5;i++)ch|=(uint8_t)((q[i]>>r&1)<<i);return ch;
}
static inline uint32_t bitcount_range(const uint64_t*p,uint8_t ch,uint32_t lo,uint32_t hi){
    uint32_t count=0;if(lo==hi)return 0;size_t a=lo/64,b=(hi-1)/64;
    if(a==b)return __builtin_popcountll(eq_mask(p+a*5,ch)&lowmask((hi-1)%64+1)&~lowmask(lo%64));
    count+=__builtin_popcountll(eq_mask(p+a*5,ch)&~lowmask(lo%64));
    for(size_t j=a+1;j<b;j++)count+=__builtin_popcountll(eq_mask(p+j*5,ch));
    count+=__builtin_popcountll(eq_mask(p+b*5,ch)&lowmask((hi-1)%64+1));return count;
}
static inline int bitrow(const uint64_t*p,const uint16_t*cp,size_t block,uint32_t lo,uint32_t hi,uint16_t*out){
    if(lo==hi)return 0;
    if(hi-lo<=96){for(uint32_t j=lo;j<hi;j++){uint8_t ch=bitdecode(p,j);if(ch>=28)return 1;if(ch)out[ch-1]++;}return 0;}
    for(uint8_t c=1;c<28;c++){
        uint32_t a=bitrank(p,cp,block,c,lo),b=bitrank(p,cp,block,c,hi);
        if(b<a||b-a>65535)return 2;out[c-1]=(uint16_t)(b-a);
    }
    return 0;
}
int axiom_bitplane_context_counts(size_t batch,size_t ctx,size_t order,size_t n,size_t block,size_t rows,
 const uint64_t*p,const uint16_t*cp,const uint32_t*cumulative,const uint8_t*toks,uint16_t*out){
    if(!batch||batch>4096||!ctx||ctx>128||!order||order>24||!n||n>UINT32_MAX||!(block==128||block==256||block==512||block==1024)||rows!=n/block+1||!p||!cp||!cumulative||!toks||!out)return 1;
    for(size_t i=0;i<28;i++)if(cumulative[i]>n||(i&&cumulative[i-1]>cumulative[i]))return 1;
    memset(out,0,batch*ctx*(order+1)*V*sizeof(uint16_t));uint16_t unigram[27]={0};
    if(bitrow(p,cp,block,0,(uint32_t)n,unigram))return 2;
    for(size_t b=0;b<batch;b++){
        uint32_t lo[25]={0},hi[25]={0};hi[0]=(uint32_t)n;
        for(size_t t=0;t<ctx;t++){
            uint8_t ch=toks[b*ctx+t]+1;if(ch>=28||!ch)return 1;size_t kmax=t+1<order?t+1:order;uint16_t*d=out+(b*ctx+t)*(order+1)*V;
            for(size_t k=kmax;k>0;k--){
                if(lo[k-1]==hi[k-1]){lo[k]=hi[k]=0;continue;}
                lo[k]=cumulative[ch]+bitrank(p,cp,block,ch,lo[k-1]);
                hi[k]=(hi[k-1]-lo[k-1]<=block)?lo[k]+bitcount_range(p,ch,lo[k-1],hi[k-1]):cumulative[ch]+bitrank(p,cp,block,ch,hi[k-1]);
                if(lo[k]>hi[k]||hi[k]>n)return 2;
            }
            memcpy(d,unigram,sizeof(unigram));
            for(size_t k=1;k<=kmax;k++)if(bitrow(p,cp,block,lo[k],hi[k],d+k*V))return 2;
        }
    }
    return 0;
}

/* Independent exact replay on persisted training-context keys. Key order:
 * oldest character is highest group of five bits. */
int axiom_bitplane_query_keys(size_t count,size_t k,size_t n,size_t block,size_t rows,
 const uint64_t*p,const uint16_t*cp,const uint32_t*cumulative,const uint64_t*keys,uint16_t*out){
    if(!count||count>1000000||k>12||!n||n>UINT32_MAX||!(block==128||block==256||block==512||block==1024)||rows!=n/block+1||!p||!cp||!cumulative||!keys||!out)return 1;
    memset(out,0,count*V*sizeof(uint16_t));
    for(size_t i=0;i<count;i++){
        uint32_t lo=0,hi=(uint32_t)n;
        for(size_t j=k;j>0;j--){
            uint8_t c=(uint8_t)((keys[i]>>(5*(j-1)))&31)+1;
            if(c>=28)return 1;lo=cumulative[c]+bitrank(p,cp,block,c,lo);hi=cumulative[c]+bitrank(p,cp,block,c,hi);
            if(lo>hi||hi>n)return 2;if(lo==hi)break;
        }
        if(bitrow(p,cp,block,lo,hi,out+i*V))return 2;
    }
    return 0;
}
