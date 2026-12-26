/* Classical CPU packed weight inference, no persistent dense weight matrix. */
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#define MAX_WIDTH 4096
#define MAX_ROWS 1048576
unsigned gpl_abi(void){return 1;}
static void basis(float *v,const float *x,const float *signs,int n){
    for(int i=0;i<n;i++)v[i]=x[i]*signs[i];
    int start=0;
    while(start<n){
        int w=1;while(w<=((n-start)>>1))w*=2;
        for(int h=1;h<w;h*=2)for(int base=start;base<start+w;base+=2*h)for(int j=0;j<h;j++){
            float a=v[base+j],b=v[base+j+h];v[base+j]=a+b;v[base+j+h]=a-b;
        }
        float scale=1.f/sqrtf((float)w);
        for(int i=start;i<start+w;i++)v[i]*=scale;
        start+=w;
    }
}
int gpl_forward(const float*x,size_t rows,int in,int out,int bits,int group,
                const uint8_t*packed,const float*scales,const float*bias,
                const float*signs,float*y){
    if(!x||!packed||!scales||!y||!rows||rows>MAX_ROWS||in<1||in>MAX_WIDTH||out<1||out>MAX_WIDTH||
       (bits!=2&&bits!=4&&bits!=8)||group<1||group>128)return -1;
    const unsigned per=8u/(unsigned)bits,mask=(1u<<bits)-1,qmax=(1u<<(bits-1))-1;
    const int groups=(in+group-1)/group;
    /* Decode once into signed 8-bit temporary storage, not dense FP32. */
    int8_t *decoded=malloc((size_t)in*out);if(!decoded)return -2;
    for(size_t j=0;j<(size_t)in*out;j++){
        unsigned q=(packed[j/per]>>((j%per)*bits))&mask;
        if(q>2*qmax){free(decoded);return -1;}
        decoded[j]=(int8_t)((int)q-(int)qmax);
    }
    for(size_t r=0;r<rows;r++){
        float scratch[MAX_WIDTH];const float*v=x+r*in;
        if(signs){basis(scratch,v,signs,in);v=scratch;}
        for(int o=0;o<out;o++){
            float acc=bias?bias[o]:0.f;
            size_t start=(size_t)o*in;
            for(int g=0;g<groups;g++){
                int a=g*group,b=a+group;if(b>in)b=in;
                float s0=0.f,s1=0.f,s2=0.f,s3=0.f;int j=a;
                for(;j+3<b;j+=4){s0+=v[j]*(float)decoded[start+j];s1+=v[j+1]*(float)decoded[start+j+1];s2+=v[j+2]*(float)decoded[start+j+2];s3+=v[j+3]*(float)decoded[start+j+3];}
                for(;j<b;j++)s0+=v[j]*(float)decoded[start+j];
                acc+=(s0+s1+s2+s3)*scales[o*groups+g];
            }
            y[r*out+o]=acc;
        }
    }
    free(decoded);return 0;
}
