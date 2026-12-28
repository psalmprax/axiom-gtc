/* Bounded exact character polynomial evaluation and VJP, no statevector. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
int phase_polynomial(size_t rows,size_t na,size_t no,const double *angles,
    size_t nn,const uint16_t *parent,const uint16_t *var,size_t nt,
    const uint16_t *ends,const uint16_t *output,const int16_t *sign,
    const double *up,double *out,double *da) {
    if(!angles||!out||!rows||rows>1024||!na||na>64||!no||no>256||
       nn>1024||nt>4096||(up&&!da)||(!up&&da))return 1;
    for(size_t j=0;j<nn;j++)if(parent[j]>j||var[j]>=2*na)return 2;
    for(size_t j=0;j<nt;j++)if(ends[j]>nn||output[j]>=no)return 3;
    for(size_t r=0;r<rows;r++) {
        double f[128],df[128],v[1025],adj[1025];
        for(size_t j=0;j<na;j++){double a=angles[r*na+j];if(!isfinite(a))return 4;
            f[2*j]=sin(a);f[2*j+1]=cos(a);}
        v[0]=1;
        for(size_t j=0;j<nn;j++)v[j+1]=v[parent[j]]*f[var[j]];
        double *y=out+r*no;memset(y,0,no*sizeof(double));
        for(size_t j=0;j<nt;j++)y[output[j]]+=sign[j]*v[ends[j]];
        if(up){
            memset(df,0,2*na*sizeof(double));memset(adj,0,(nn+1)*sizeof(double));
            for(size_t j=0;j<nt;j++)adj[ends[j]]+=sign[j]*up[r*no+output[j]];
            for(size_t j=nn;j>0;j--){size_t p=parent[j-1],k=var[j-1];
                df[k]+=adj[j]*v[p];adj[p]+=adj[j]*f[k];}
            for(size_t j=0;j<na;j++)da[r*na+j]=df[2*j]*f[2*j+1]-df[2*j+1]*f[2*j];
        }
    }
    return 0;
}

/* Arbitrary shared-product DAG. Values 1..2*na are sin/cos; 0 is 1. */
int phase_dag(size_t rows,size_t na,size_t no,const double *angles,
    size_t nn,const uint16_t *left,const uint16_t *right,size_t nt,
    const uint16_t *ends,const uint16_t *output,const int16_t *sign,
    const double *up,double *out,double *da) {
    if(!angles||!out||!rows||rows>1024||!na||na>64||!no||no>256||
       nn>1024||nt>4096||(up&&!da)||(!up&&da))return 1;
    size_t base=2*na+1;
    for(size_t j=0;j<nn;j++)if(left[j]>=base+j||right[j]>=base+j)return 2;
    for(size_t j=0;j<nt;j++)if(ends[j]>=base+nn||output[j]>=no)return 3;
    for(size_t r=0;r<rows;r++) {
        double v[1153],adj[1153];v[0]=1;
        for(size_t j=0;j<na;j++){double a=angles[r*na+j];if(!isfinite(a))return 4;
            v[2*j+1]=sin(a);v[2*j+2]=cos(a);}
        for(size_t j=0;j<nn;j++)v[base+j]=v[left[j]]*v[right[j]];
        double *y=out+r*no;memset(y,0,no*sizeof(double));
        for(size_t j=0;j<nt;j++)y[output[j]]+=sign[j]*v[ends[j]];
        if(up){
            memset(adj,0,(base+nn)*sizeof(double));
            for(size_t j=0;j<nt;j++)adj[ends[j]]+=sign[j]*up[r*no+output[j]];
            for(size_t j=nn;j>0;j--){
                size_t k=base+j-1,l=left[j-1],r=right[j-1];
                adj[l]+=adj[k]*v[r];adj[r]+=adj[k]*v[l];
            }
            for(size_t j=0;j<na;j++)da[r*na+j]=adj[2*j+1]*v[2*j+2]-adj[2*j+2]*v[2*j+1];
        }
    }
    return 0;
}
