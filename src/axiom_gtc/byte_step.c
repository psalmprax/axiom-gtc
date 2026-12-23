/* One call per token. All dimensions, tensor layouts and offsets come from
   NativeDecoder, which owns both the weight and session buffers. */
#include "half_decode.c"
#include <math.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define SIMD __attribute__((target("avx512f,fma,f16c")))
// GEMV without horizontal reductions. Store all 64 outputs for input j
// consecutively and keep four independent vectors live across columns.
static SIMD void blocked(const void *w,int half,const float *x,float *y,int m,int n){
    for(int r=0;r<m;r+=64){
        __m512 s0=_mm512_setzero_ps(),s1=s0,s2=s0,s3=s0;
        if(half){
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
static SIMD void linear(const void *w,int half,const float *x,float *y,int m,int n) {
    if (half>=2) {blocked(w,half-2,x,y,m,n);return;}
    if (half) {
        kernel((const uint16_t*)w,x,y,m,n);
        return;
    }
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
static void rms(const float *x,float *y,int d){
    float s=0;
    for(int j=0;j<d;j++)s+=x[j]*x[j];
    float scale=1.f/sqrtf(s/d+1e-5f);
    for(int j=0;j<d;j++)y[j]=scale*x[j];
}
static SIMD float read_weight(const void *w,int half,int index){
    return (half&1)?_cvtsh_ss(((const uint16_t*)w)[index]):((const float*)w)[index];
}
static SIMD void forward(const void *const *w,int half,int d,int n,int layers,
                        int pos,int token,float *kv,float *output,float *work){
    float *x=work,*z=x+d,*q=z+d,*a=q+3*d,*u=a+d,*p=u+2*d;
    for(int j=0;j<d;j++)
        x[j]=read_weight(w[0],half,token*d+j)+read_weight(w[1],half,pos*d+j);
    const int size=d/4;
    for(int layer=0;layer<layers;layer++){
        const void *const *block=w+3+4*layer;
        rms(x,z,d);
        linear(block[0],half,z,q,3*d,d);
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
                float dot=0;
                for(int j=start;j<start+size;j++)dot+=q[j]*keys[t*d+j];
                p[t]=dot/sqrtf((float)size);
                if(p[t]>peak)peak=p[t];
            }
            for(int t=0;t<=pos;t++){p[t]=expf(p[t]-peak);total+=p[t];}
            for(int t=0;t<=pos;t++)
                for(int j=start;j<start+size;j++)a[j]+=(p[t]/total)*values[t*d+j];
        }
        linear(block[1],half,a,z,d,d);
        for(int j=0;j<d;j++)x[j]+=z[j];
        rms(x,z,d);
        linear(block[2],half,z,u,2*d,d);
        for(int j=0;j<2*d;j++)u[j]=tanhf(u[j]);
        linear(block[3],half,u,z,d,2*d);
        for(int j=0;j<d;j++)x[j]+=z[j];
    }
    rms(x,z,d);
    linear(w[2],half,z,output,256,d);
}
#endif
int step_token(const void *const *w,int half,int d,int n,int layers,
               int pos,int token,float *kv,float *output,float *work){
    if(!supported()||!w||!kv||!output||!work||d<4||d>2048||d%4||
       n<2||n>4096||layers<1||layers>24||pos<0||pos>=n||token<0||token>255||
       (half<0||half>3||(half>=2&&d%64)))return -1;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    forward(w,half,d,n,layers,pos,token,kv,output,work);
    return 0;
#else
    return -1;
#endif
}
