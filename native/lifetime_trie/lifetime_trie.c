/* Exact-symbolic, numerically evaluated compact monomial schedule. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
int lifetime_trie(size_t rows,const double*x,const double*theta,size_t n,const int16_t*ops,size_t slots,size_t terms,int root,double*out){
    if(!rows||rows>1024||n>1024||!slots||slots>16||!terms||terms>1024||root< -1||root>=(int)terms)return 1;
    unsigned seen=0;unsigned char emitted[1024]={0};if(root>=0)emitted[root]=1;
    for(size_t j=0;j<n;j++){int s=ops[4*j],d=ops[4*j+1],f=ops[4*j+2],o=ops[4*j+3];if(s< -1||s>=(int)slots||d<0||d>=(int)slots||f<0||f>=16||o< -1||o>=(int)terms||(s>=0&&!(seen&(1u<<s))))return 2;seen|=1u<<d;if(o>=0){if(emitted[o])return 3;emitted[o]=1;}}
    for(size_t i=0;i<terms;i++)if(!emitted[i])return 3;
    for(size_t r=0;r<rows;r++){
        double f[16],v[16];double*dst=out+r*terms;
        for(size_t q=0;q<8;q++){double a=1.57079632679489661923*x[r*8+q]+theta[q];f[2*q]=sin(a);f[2*q+1]=cos(a);}
        if(root>=0)dst[root]=1;
        for(size_t j=0;j<n;j++){int s=ops[4*j],d=ops[4*j+1],i=ops[4*j+2],o=ops[4*j+3];v[d]=(s<0?1.:v[s])*f[i];if(o>=0)dst[o]=v[d];}
    }
    return 0;
}
/* DAG inputs 0..15 are trig factors; other operands are live physical slots. */
int dag_lifetime(size_t rows,const double*x,const double*theta,size_t n,const int16_t*ops,size_t slots,size_t terms,int root,const int16_t*initial,double*out){
    if(!rows||rows>1024||n>1024||slots>64||!terms||terms>1024||root< -1||root>=(int)terms)return 1;
    uint64_t seen=0;unsigned char emitted[1024]={0};if(root>=0)emitted[root]=1;
    for(size_t i=0;i<16;i++){int t=initial[i];if(t< -1||t>=(int)terms)return 2;if(t>=0){if(emitted[t])return 3;emitted[t]=1;}}
    for(size_t j=0;j<n;j++){int a=ops[4*j],b=ops[4*j+1],d=ops[4*j+2],o=ops[4*j+3];if(a<0||b<0||a>=16+(int)slots||b>=16+(int)slots||d<0||d>=(int)slots||o< -1||o>=(int)terms||(a>=16&&!(seen&(UINT64_C(1)<<(a-16))))||(b>=16&&!(seen&(UINT64_C(1)<<(b-16)))))return 2;seen|=UINT64_C(1)<<d;if(o>=0){if(emitted[o])return 3;emitted[o]=1;}}
    for(size_t i=0;i<terms;i++)if(!emitted[i])return 3;
    for(size_t r=0;r<rows;r++){
        double f[16],v[64];double*dst=out+r*terms;
        for(size_t q=0;q<8;q++){double a=1.57079632679489661923*x[r*8+q]+theta[q];f[2*q]=sin(a);f[2*q+1]=cos(a);}
        if(root>=0)dst[root]=1;for(int i=0;i<16;i++)if(initial[i]>=0)dst[initial[i]]=f[i];
        for(size_t j=0;j<n;j++){int a=ops[4*j],b=ops[4*j+1],d=ops[4*j+2],o=ops[4*j+3];v[d]=(a<16?f[a]:v[a-16])*(b<16?f[b]:v[b-16]);if(o>=0)dst[o]=v[d];}
    }
    return 0;
}
/* Same frozen FP32 dense body as the existing proof ranker; DAG readout only.
   The final scalar summation preserves original polynomial term order. */
static float rank_gelu(float x){return (float)(.5*x*(1.+erf(x*.7071067811865475244)));}
static float rank_linear(const float*x,const float*w,int n,float b){float s=0;for(int i=0;i<n;i++)s+=x[i]*w[i];return s+b;}
int proof_rank_dag(size_t rows,int dim,const float*x,const float*w1,const float*b1,const float*w2,const float*b2,const float*theta,size_t n,const int16_t*ops,size_t slots,size_t terms,int root,const int16_t*initial,const double*coef,float bias,float*out){
    if(!rows||rows>4096||dim<1||dim>256||n>1024||slots>64||!terms||terms>1024||root< -1||root>=(int)terms)return 1;
    uint64_t seen=0;unsigned char emitted[1024]={0};if(root>=0)emitted[root]=1;
    for(size_t i=0;i<16;i++){int t=initial[i];if(t< -1||t>=(int)terms)return 2;if(t>=0){if(emitted[t])return 3;emitted[t]=1;}}
    for(size_t j=0;j<n;j++){int a=ops[4*j],b=ops[4*j+1],d=ops[4*j+2],o=ops[4*j+3];if(a<0||b<0||a>=16+(int)slots||b>=16+(int)slots||d<0||d>=(int)slots||o< -1||o>=(int)terms||(a>=16&&!(seen&(UINT64_C(1)<<(a-16))))||(b>=16&&!(seen&(UINT64_C(1)<<(b-16)))))return 2;seen|=UINT64_C(1)<<d;if(o>=0){if(emitted[o])return 3;emitted[o]=1;}}
    for(size_t i=0;i<terms;i++)if(!emitted[i])return 3;
    for(size_t r=0;r<rows;r++){
        float h[32],u[8];for(int i=0;i<32;i++)h[i]=rank_gelu(rank_linear(x+r*dim,w1+i*dim,dim,b1[i]));
        for(int i=0;i<8;i++)u[i]=tanhf(rank_linear(h,w2+i*32,32,b2[i]));
        double f[16],v[64],term[1024];
        for(size_t q=0;q<8;q++){double a=1.57079632679489661923*u[q]+theta[q];f[2*q]=sin(a);f[2*q+1]=cos(a);}
        if(root>=0)term[root]=1;for(int i=0;i<16;i++)if(initial[i]>=0)term[initial[i]]=f[i];
        for(size_t j=0;j<n;j++){int a=ops[4*j],b=ops[4*j+1],d=ops[4*j+2],o=ops[4*j+3];v[d]=(a<16?f[a]:v[a-16])*(b<16?f[b]:v[b-16]);if(o>=0)term[o]=v[d];}
        double total=bias;for(size_t j=0;j<terms;j++)total+=coef[j]*term[j];out[r]=(float)total;
    }
    return 0;
}
