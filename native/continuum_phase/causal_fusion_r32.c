/* Double precision two-pass layer norm and triangular attention, 4x8 heads.
 * No softmax approximation, no fast-math, no persistent T*T tensor.
 * Same q/k/v ordering as FrozenCausalModel.attention.
 */
#include <stddef.h>
#include <math.h>

int axiom_norm32(size_t rows,const double*x,const double*w,const double*b,double*out){
    if(!rows||rows>32768||!x||!w||!b||!out)return 1;
    for(size_t r=0;r<rows;r++){
        const double *v=x+32*r;double mean=0,var=0;
        for(int j=0;j<32;j++)mean+=v[j];
        mean/=32.;
        for(int j=0;j<32;j++){double d=v[j]-mean;var+=d*d;}
        double std=sqrt(var/32.+1.e-5);
        for(int j=0;j<32;j++)out[32*r+j]=((v[j]-mean)/std)*w[j]+b[j];
    }
    return 0;
}
static inline double dot8(const double *a,const double*b) {
    double s=0;for(int j=0;j<8;j++)s+=a[j]*b[j];return s;
}
int axiom_causal_attention(size_t batch,size_t ctx,const double*qkv,double*out){
    if(!batch||batch>1024||!ctx||ctx>128||!qkv||!out)return 1;
    const double scale=sqrt(8.);
    for(size_t b=0;b<batch;b++){
        const double *base=qkv+b*ctx*96;
        for(size_t t=0;t<ctx;t++)for(size_t h=0;h<4;h++){
            const double *q=base+t*96+h*8;
            double score[128],maximum=-INFINITY;
            for(size_t k=0;k<=t;k++){
                double v=dot8(q,base+k*96+32+h*8)/scale;
                score[k]=v;if(v>maximum)maximum=v;
            }
            double sum=0;
            for(size_t k=0;k<=t;k++){score[k]=exp(score[k]-maximum);sum+=score[k];}
            double v[8]={0};
            for(size_t k=0;k<=t;k++){
                const double *val=base+k*96+64+h*8; double w=score[k]/sum;
                for(int j=0;j<8;j++)v[j]+=w*val[j];
            }
            double *dst=out+(b*ctx+t)*32+h*8;
            for(int j=0;j<8;j++)dst[j]=v[j];
        }
    }
    return 0;
}

/* Keep the first attention's exact historical FP32 QK product (computed by
 * NumPy); replace only the double-precision triangular softmax / value mix.
 * Layout: scores [B,4,T,T], values [B,4,T,8]. */
int axiom_causal_softmax_values(size_t batch,size_t ctx,const double*scores,const double*values,double*out){
    if(!batch||batch>1024||!ctx||ctx>128||!scores||!values||!out)return 1;
    for(size_t b=0;b<batch;b++)for(size_t h=0;h<4;h++){
        const double *sbase=scores+(b*4+h)*ctx*ctx;
        const double *vbase=values+(b*4+h)*ctx*8;
        for(size_t t=0;t<ctx;t++){
            double sc[128],maximum=-INFINITY;
            const double *s=sbase+t*ctx;
            for(size_t k=0;k<=t;k++)if(s[k]>maximum)maximum=s[k];
            double sum=0;
            for(size_t k=0;k<=t;k++){sc[k]=exp(s[k]-maximum);sum+=sc[k];}
            double v[8]={0};
            for(size_t k=0;k<=t;k++){
                const double *val=vbase+k*8;double w=sc[k]/sum;
                for(int j=0;j<8;j++)v[j]+=w*val[j];
            }
            double *dst=out+(b*ctx+t)*32+h*8;
            for(int j=0;j<8;j++)dst[j]=v[j];
        }
    }
    return 0;
}

/* Optional AVX512 value-vector and vector-libm softmax. The outer API retains
 * a scalar fallback on unsupported CPUs, and the same mathematical operator. */
#if defined(AXIOM_LIBMVEC) && defined(__x86_64__)
#include <immintrin.h>
typedef double axiom_v8 __attribute__((vector_size(64)));
extern axiom_v8 _ZGVeN8v_exp(axiom_v8) __attribute__((target("avx512f")));
__attribute__((target("avx512f"))) static double weights_v(size_t n,double *sc,double m){
    double sum=0;size_t k=0;
    for(;k+8<=n;k+=8){
        __m512d v=_mm512_sub_pd(_mm512_loadu_pd(sc+k),_mm512_set1_pd(m));
        v=(__m512d)_ZGVeN8v_exp((axiom_v8)v);_mm512_storeu_pd(sc+k,v);sum+=_mm512_reduce_add_pd(v);
    }
    for(;k<n;k++){sc[k]=exp(sc[k]-m);sum+=sc[k];}
    return sum;
}
__attribute__((target("avx512f"))) static int norm_v(size_t rows,const double*x,const double*w,const double*b,double*out){
    for(size_t r=0;r<rows;r++){
        const double *v=x+32*r;
        __m512d s=_mm512_setzero_pd();
        for(int j=0;j<32;j+=8)s=_mm512_add_pd(s,_mm512_loadu_pd(v+j));
        __m512d mean=_mm512_set1_pd(_mm512_reduce_add_pd(s)/32.);
        s=_mm512_setzero_pd();
        for(int j=0;j<32;j+=8){__m512d d=_mm512_sub_pd(_mm512_loadu_pd(v+j),mean);s=_mm512_add_pd(s,_mm512_mul_pd(d,d));}
        __m512d std=_mm512_set1_pd(sqrt(_mm512_reduce_add_pd(s)/32.+1.e-5));
        for(int j=0;j<32;j+=8){
            __m512d d=_mm512_div_pd(_mm512_sub_pd(_mm512_loadu_pd(v+j),mean),std);
            _mm512_storeu_pd(out+32*r+j,_mm512_add_pd(_mm512_mul_pd(d,_mm512_loadu_pd(w+j)),_mm512_loadu_pd(b+j)));
        }
    }
    return 0;
}
__attribute__((target("avx512f"))) static int attention_v(size_t batch,size_t ctx,const double*qkv,double*out){
    const double scale=sqrt(8.);
    for(size_t b=0;b<batch;b++){
        const double *base=qkv+b*ctx*96;
        for(size_t t=0;t<ctx;t++)for(size_t h=0;h<4;h++){
            __m512d q=_mm512_loadu_pd(base+t*96+h*8);
            double sc[128],maximum=-INFINITY;
            for(size_t k=0;k<=t;k++){
                double v=_mm512_reduce_add_pd(_mm512_mul_pd(q,_mm512_loadu_pd(base+k*96+32+h*8)))/scale;
                sc[k]=v;if(v>maximum)maximum=v;
            }
            double sum=weights_v(t+1,sc,maximum);__m512d v=_mm512_setzero_pd();
            for(size_t k=0;k<=t;k++){
                __m512d val=_mm512_loadu_pd(base+k*96+64+h*8);
                v=_mm512_add_pd(v,_mm512_mul_pd(_mm512_set1_pd(sc[k]/sum),val));
            }
            _mm512_storeu_pd(out+(b*ctx+t)*32+h*8,v);
        }
    }
    return 0;
}
__attribute__((target("avx512f"))) static int softmax_v(size_t batch,size_t ctx,const double*scores,const double*values,double*out){
    for(size_t b=0;b<batch;b++)for(size_t h=0;h<4;h++){
        const double *sbase=scores+(b*4+h)*ctx*ctx;const double *vbase=values+(b*4+h)*ctx*8;
        for(size_t t=0;t<ctx;t++){
            double sc[128],maximum=-INFINITY;
            const double *s=sbase+t*ctx;
            for(size_t k=0;k<=t;k++){sc[k]=s[k];if(s[k]>maximum)maximum=s[k];}
            double sum=weights_v(t+1,sc,maximum);__m512d v=_mm512_setzero_pd();
            for(size_t k=0;k<=t;k++)v=_mm512_add_pd(v,_mm512_mul_pd(_mm512_set1_pd(sc[k]/sum),_mm512_loadu_pd(vbase+k*8)));
            _mm512_storeu_pd(out+(b*ctx+t)*32+h*8,v);
        }
    }
    return 0;
}
#endif
int axiom_norm32_v(size_t rows,const double*x,const double*w,const double*b,double*out){
    if(!rows||rows>32768||!x||!w||!b||!out)return 1;
#if defined(AXIOM_LIBMVEC) && defined(__x86_64__)
    if(__builtin_cpu_supports("avx512f"))return norm_v(rows,x,w,b,out);
#endif
    return axiom_norm32(rows,x,w,b,out);
}
int axiom_causal_attention_v(size_t batch,size_t ctx,const double*qkv,double*out){
    if(!batch||batch>1024||!ctx||ctx>128||!qkv||!out)return 1;
#if defined(AXIOM_LIBMVEC) && defined(__x86_64__)
    if(__builtin_cpu_supports("avx512f"))return attention_v(batch,ctx,qkv,out);
#endif
    return axiom_causal_attention(batch,ctx,qkv,out);
}
int axiom_causal_softmax_values_v(size_t batch,size_t ctx,const double*scores,const double*values,double*out){
    if(!batch||batch>1024||!ctx||ctx>128||!scores||!values||!out)return 1;
#if defined(AXIOM_LIBMVEC) && defined(__x86_64__)
    if(__builtin_cpu_supports("avx512f"))return softmax_v(batch,ctx,scores,values,out);
#endif
    return axiom_causal_softmax_values(batch,ctx,scores,values,out);
}
