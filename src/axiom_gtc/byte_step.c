/* One call per token. Supports AVX-512F and AVX2+FMA+F16C via runtime dispatch.
   Formats: 0=FP32 row, 1=FP16 row, 2=FP32 blocked, 3=FP16 blocked, 4=INT8 blocked. */
#include "half_decode.c"
#include <math.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define SIMD512 __attribute__((target("avx512f,fma,f16c")))
#define SIMD256 __attribute__((target("avx2,fma,f16c")))

static SIMD512 void blocked_512(const void *restrict w,int fmt,const float *restrict x,float *restrict y,int m,int n){
    for(int r=0;r<m;r+=64){
        __m512 s0=_mm512_setzero_ps(),s1=s0,s2=s0,s3=s0;
        if(fmt==4 || fmt==5){
            const size_t stride=(size_t)n*64+256;
            const uint8_t *blk=(const uint8_t*)w+(size_t)(r/64)*stride;
            const float *sc=(const float*)blk;
            const int8_t *p=(const int8_t*)(blk+256);
            for(int j=0;j<n;j++,p+=64){
                __m512 t=_mm512_set1_ps(x[j]);
#define READ_I8_512(off) _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(p+(off)))))
                s0=_mm512_fmadd_ps(t,READ_I8_512(0),s0);
                s1=_mm512_fmadd_ps(t,READ_I8_512(16),s1);
                s2=_mm512_fmadd_ps(t,READ_I8_512(32),s2);
                s3=_mm512_fmadd_ps(t,READ_I8_512(48),s3);
#undef READ_I8_512
            }
            s0=_mm512_mul_ps(s0,_mm512_loadu_ps(sc));
            s1=_mm512_mul_ps(s1,_mm512_loadu_ps(sc+16));
            s2=_mm512_mul_ps(s2,_mm512_loadu_ps(sc+32));
            s3=_mm512_mul_ps(s3,_mm512_loadu_ps(sc+48));
        }else if(fmt==3){
            const uint16_t *p=(const uint16_t*)w+r*n;
            for(int j=0;j<n;j++,p+=64){
                __m512 t=_mm512_set1_ps(x[j]);
#define READ16(offset) _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(p+offset)))
                s0=_mm512_fmadd_ps(t,READ16(0),s0);
                s1=_mm512_fmadd_ps(t,READ16(16),s1);
                s2=_mm512_fmadd_ps(t,READ16(32),s2);
                s3=_mm512_fmadd_ps(t,READ16(48),s3);
#undef READ16
            }
        }else{
            const float *p=(const float*)w+r*n;
            for(int j=0;j<n;j++,p+=64){
                __m512 t=_mm512_set1_ps(x[j]);
                s0=_mm512_fmadd_ps(t,_mm512_loadu_ps(p),s0);
                s1=_mm512_fmadd_ps(t,_mm512_loadu_ps(p+16),s1);
                s2=_mm512_fmadd_ps(t,_mm512_loadu_ps(p+32),s2);
                s3=_mm512_fmadd_ps(t,_mm512_loadu_ps(p+48),s3);
            }
        }
        _mm512_storeu_ps(y+r,s0);
        _mm512_storeu_ps(y+r+16,s1);
        _mm512_storeu_ps(y+r+32,s2);
        _mm512_storeu_ps(y+r+48,s3);
    }
}

static SIMD256 void blocked_256(const void *restrict w,int fmt,const float *restrict x,float *restrict y,int m,int n){
    for(int r=0;r<m;r+=64){
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0,s4=s0,s5=s0,s6=s0,s7=s0;
        if(fmt==4 || fmt==5){
            const size_t stride=(size_t)n*64+256;
            const uint8_t *blk=(const uint8_t*)w+(size_t)(r/64)*stride;
            const float *sc=(const float*)blk;
            const int8_t *p=(const int8_t*)(blk+256);
            for(int j=0;j<n;j++,p+=64){
                __m256 t=_mm256_set1_ps(x[j]);
#define READ_I8_256(off) _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(p+(off)))))
                s0=_mm256_fmadd_ps(t,READ_I8_256(0),s0);
                s1=_mm256_fmadd_ps(t,READ_I8_256(8),s1);
                s2=_mm256_fmadd_ps(t,READ_I8_256(16),s2);
                s3=_mm256_fmadd_ps(t,READ_I8_256(24),s3);
                s4=_mm256_fmadd_ps(t,READ_I8_256(32),s4);
                s5=_mm256_fmadd_ps(t,READ_I8_256(40),s5);
                s6=_mm256_fmadd_ps(t,READ_I8_256(48),s6);
                s7=_mm256_fmadd_ps(t,READ_I8_256(56),s7);
#undef READ_I8_256
            }
            s0=_mm256_mul_ps(s0,_mm256_loadu_ps(sc));
            s1=_mm256_mul_ps(s1,_mm256_loadu_ps(sc+8));
            s2=_mm256_mul_ps(s2,_mm256_loadu_ps(sc+16));
            s3=_mm256_mul_ps(s3,_mm256_loadu_ps(sc+24));
            s4=_mm256_mul_ps(s4,_mm256_loadu_ps(sc+32));
            s5=_mm256_mul_ps(s5,_mm256_loadu_ps(sc+40));
            s6=_mm256_mul_ps(s6,_mm256_loadu_ps(sc+48));
            s7=_mm256_mul_ps(s7,_mm256_loadu_ps(sc+56));
        }else if(fmt==3){
            const uint16_t *p=(const uint16_t*)w+r*n;
            for(int j=0;j<n;j++,p+=64){
                __m256 t=_mm256_set1_ps(x[j]);
#define READ8(off) _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(p+(off))))
                s0=_mm256_fmadd_ps(t,READ8(0),s0);
                s1=_mm256_fmadd_ps(t,READ8(8),s1);
                s2=_mm256_fmadd_ps(t,READ8(16),s2);
                s3=_mm256_fmadd_ps(t,READ8(24),s3);
                s4=_mm256_fmadd_ps(t,READ8(32),s4);
                s5=_mm256_fmadd_ps(t,READ8(40),s5);
                s6=_mm256_fmadd_ps(t,READ8(48),s6);
                s7=_mm256_fmadd_ps(t,READ8(56),s7);
#undef READ8
            }
        }else{
            const float *p=(const float*)w+r*n;
            for(int j=0;j<n;j++,p+=64){
                __m256 t=_mm256_set1_ps(x[j]);
                s0=_mm256_fmadd_ps(t,_mm256_loadu_ps(p),s0);
                s1=_mm256_fmadd_ps(t,_mm256_loadu_ps(p+8),s1);
                s2=_mm256_fmadd_ps(t,_mm256_loadu_ps(p+16),s2);
                s3=_mm256_fmadd_ps(t,_mm256_loadu_ps(p+24),s3);
                s4=_mm256_fmadd_ps(t,_mm256_loadu_ps(p+32),s4);
                s5=_mm256_fmadd_ps(t,_mm256_loadu_ps(p+40),s5);
                s6=_mm256_fmadd_ps(t,_mm256_loadu_ps(p+48),s6);
                s7=_mm256_fmadd_ps(t,_mm256_loadu_ps(p+56),s7);
            }
        }
        _mm256_storeu_ps(y+r,s0);
        _mm256_storeu_ps(y+r+8,s1);
        _mm256_storeu_ps(y+r+16,s2);
        _mm256_storeu_ps(y+r+24,s3);
        _mm256_storeu_ps(y+r+32,s4);
        _mm256_storeu_ps(y+r+40,s5);
        _mm256_storeu_ps(y+r+48,s6);
        _mm256_storeu_ps(y+r+56,s7);
    }
}

static SIMD512 void linear_512(const void *restrict w,int fmt,const float *restrict x,float *restrict y,int m,int n) {
    if (fmt>=2) {blocked_512(w,fmt,x,y,m,n);return;}
    if (fmt==1) {kernel_avx512((const uint16_t*)w,x,y,m,n);return;}
    const float *v=(const float*)w;
    for(int i=0;i<m;i++,v+=n) {
        __m512 s=_mm512_setzero_ps();
        int j=0;
        for(;j+16<=n;j+=16)
            s=_mm512_fmadd_ps(_mm512_loadu_ps(v+j),_mm512_loadu_ps(x+j),s);
        float a=_mm512_reduce_add_ps(s);
        for(;j<n;j++)a+=v[j]*x[j];
        y[i]=a;
    }
}

static SIMD256 void linear_256(const void *restrict w,int fmt,const float *restrict x,float *restrict y,int m,int n) {
    if (fmt>=2) {blocked_256(w,fmt,x,y,m,n);return;}
    if (fmt==1) {kernel_avx2((const uint16_t*)w,x,y,m,n);return;}
    const float *v=(const float*)w;
    for(int i=0;i<m;i++,v+=n) {
        __m256 s=_mm256_setzero_ps();
        int j=0;
        for(;j+8<=n;j+=8)
            s=_mm256_fmadd_ps(_mm256_loadu_ps(v+j),_mm256_loadu_ps(x+j),s);
        float a=hsum256(s);
        for(;j<n;j++)a+=v[j]*x[j];
        y[i]=a;
    }
}

static SIMD256 void rms(const float *restrict x,float *restrict y,int d){
    __m256 vs=_mm256_setzero_ps();
    int j=0;
    for(;j+8<=d;j+=8){
        __m256 v=_mm256_loadu_ps(x+j);
        vs=_mm256_fmadd_ps(v,v,vs);
    }
    float s=hsum256(vs);
    for(;j<d;j++)s+=x[j]*x[j];
    float scale=1.f/sqrtf(s/d+1e-5f);
    __m256 vsc=_mm256_set1_ps(scale);
    j=0;
    for(;j+8<=d;j+=8) _mm256_storeu_ps(y+j,_mm256_mul_ps(vsc,_mm256_loadu_ps(x+j)));
    for(;j<d;j++)y[j]=scale*x[j];
}

static SIMD256 float read_weight(const void *w,int fmt,int index){
    return ((fmt&1) || fmt==4 || fmt==5)?_cvtsh_ss(((const uint16_t*)w)[index]):((const float*)w)[index];
}

static SIMD256 void forward(const void *const *w,int fmt,int d,int n,int layers,
                            int pos,int token,float *restrict kv,float *restrict output,float *restrict work,int use512){
    float *x=work,*z=x+d,*q=z+d,*a=q+3*d,*u=a+d,*p=u+2*d;
    for(int j=0;j<d;j++)
        x[j]=read_weight(w[0],fmt,token*d+j)+read_weight(w[1],fmt,pos*d+j);
    const int size=d/4;
    const float inv_sqrt=1.f/sqrtf((float)size);
    for(int layer=0;layer<layers;layer++){
        const void *const *block=w+3+4*layer;
        rms(x,z,d);
        if(use512) linear_512(block[0],fmt,z,q,3*d,d); else linear_256(block[0],fmt,z,q,3*d,d);
        float *keys=kv+2*layer*n*d,*values=keys+n*d;
        for(int j=0;j<d;j++){
            keys[pos*d+j]=q[d+j];
            values[pos*d+j]=q[2*d+j];
            a[j]=0;
        }
        for(int head=0;head<4;head++){
            const int start=head*size;
            float peak=-INFINITY,total=0;
            for(int t=0;t<=pos;t++){
                const float *kt=keys+t*d+start;
                const float *qh=q+start;
                float dot=0;
                for(int j=0;j<size;j++)dot+=qh[j]*kt[j];
                p[t]=dot*inv_sqrt;
                if(p[t]>peak)peak=p[t];
            }
            for(int t=0;t<=pos;t++){p[t]=expf(p[t]-peak);total+=p[t];}
            const float inv_total=1.f/total;
            for(int t=0;t<=pos;t++){
                const float wt=p[t]*inv_total;
                const float *vt=values+t*d+start;
                float *ah=a+start;
                for(int j=0;j<size;j++)ah[j]+=wt*vt[j];
            }
        }
        if(use512) linear_512(block[1],fmt,a,z,d,d); else linear_256(block[1],fmt,a,z,d,d);
        for(int j=0;j<d;j++)x[j]+=z[j];
        rms(x,z,d);
        if(use512) linear_512(block[2],fmt,z,u,2*d,d); else linear_256(block[2],fmt,z,u,2*d,d);
        for(int j=0;j<2*d;j++)u[j]=tanhf(u[j]);
        if(use512) linear_512(block[3],fmt,u,z,d,2*d); else linear_256(block[3],fmt,u,z,d,2*d);
        for(int j=0;j<d;j++)x[j]+=z[j];
    }
    rms(x,z,d);
    const int head_fmt = (fmt==5) ? 3 : fmt;
    if(use512) linear_512(w[2],head_fmt,z,output,256,d); else linear_256(w[2],head_fmt,z,output,256,d);
}
#endif

int step_token(const void *const *w,int half,int d,int n,int layers,
               int pos,int token,float *kv,float *output,float *work){
    if(!supported()||!w||!kv||!output||!work||d<4||d>2048||d%4||
       n<2||n>4096||layers<1||layers>24||pos<0||pos>=n||token<0||token>255||
       (half<0||half>5||(half>=2&&d%64)))return -1;
    const int nweights=3+4*layers;
    for(int i=0;i<nweights;i++) if(!w[i]) return -1;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    forward(w,half,d,n,layers,pos,token,kv,output,work,has_avx512());
    return 0;
#else
    return -1;
#endif
}
