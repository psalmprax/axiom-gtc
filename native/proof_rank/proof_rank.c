/* CPU evaluation of the learned proof-action ranker. Sparse Pauli polynomial
   represents the same ideal quantum circuit, not a physical quantum execution. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
unsigned proof_rank_abi(void){return 1;}
static float gelu(float x){return (float)(.5*x*(1.+erf(x*.7071067811865475244)));}
static float linear(const float *x,const float*w,int n,float b){
    float s=0;for(int i=0;i<n;i++)s+=x[i]*w[i];return s+b;
}
int proof_rank_forward(size_t rows,int n,const float*x,const float*w1,const float*b1,
 const float*w2,const float*b2,const float*theta,const uint16_t*mx,const uint16_t*mz,
 const double*coef,size_t terms,const float*w3,const float*b3,const float*head,float bias,float*out){
    if(n<1||n>256||!rows||rows>4096||terms>6561)return -1;
    for(size_t k=0;k<rows;k++){
        float h[32],u[8];for(int i=0;i<32;i++)h[i]=gelu(linear(x+k*n,w1+i*n,n,b1[i]));
        for(int i=0;i<8;i++)u[i]=tanhf(linear(h,w2+i*32,32,b2[i]));
        if(terms){
            double s[8],c[8];for(int i=0;i<8;i++){double a=1.57079632679489661923*u[i]+theta[i];s[i]=sin(a);c[i]=cos(a);}
            double total=bias;
            for(size_t j=0;j<terms;j++){
                double v=coef[j];unsigned a=mx[j],b=mz[j];
                while(a){unsigned bit=__builtin_ctz(a);v*=s[bit];a&=a-1;}
                while(b){unsigned bit=__builtin_ctz(b);v*=c[bit];b&=b-1;}
                total+=v;
            }
            out[k]=(float)total;
        }else{
            float v[4];for(int i=0;i<4;i++)v[i]=gelu(linear(u,w3+i*8,8,b3[i]));
            out[k]=linear(v,head,4,bias);
        }
    }
    return 0;
}
