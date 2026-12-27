/* Exact polynomial circuit Jacobian-vector product via reverse trie traversal. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
int analytic_trie(size_t rows,const double*x,const double*theta,size_t nodes,const uint16_t*parents,const uint16_t*variables,size_t terms,const uint16_t*ends,const uint16_t*outputs,const int16_t*signs,const double*up,double*out,double*dx,double*dt){
    if(!rows||rows>1024||!nodes||nodes>1024||!terms||terms>1024||((up!=NULL)!=(dx!=NULL))||((up!=NULL)!=(dt!=NULL)))return 1;
    for(size_t j=0;j<nodes;j++)if(parents[j]>j||variables[j]>=32)return 2;
    for(size_t j=0;j<terms;j++)if(ends[j]>nodes||outputs[j]>=23)return 3;
    double f[32];for(size_t q=8;q<16;q++){f[2*q]=sin(theta[q]);f[2*q+1]=cos(theta[q]);}
    if(up)memset(dt,0,16*sizeof(double));
    for(size_t r=0;r<rows;r++){
        double v[1025];v[0]=1;
        for(size_t q=0;q<8;q++){double a=1.57079632679489661923*x[r*8+q]+theta[q];f[2*q]=sin(a);f[2*q+1]=cos(a);}
        for(size_t j=0;j<nodes;j++)v[j+1]=v[parents[j]]*f[variables[j]];
        double*y=out+23*r;memset(y,0,23*sizeof(double));
        for(size_t j=0;j<terms;j++)y[outputs[j]]+=signs[j]*v[ends[j]];
        if(up){
            double a[1025],df[32]={0};memset(a,0,(nodes+1)*sizeof(double));
            for(size_t j=0;j<terms;j++)a[ends[j]]+=signs[j]*up[23*r+outputs[j]];
            for(size_t j=nodes;j>0;j--){uint16_t p=parents[j-1],k=variables[j-1];df[k]+=a[j]*v[p];a[p]+=a[j]*f[k];}
            for(size_t q=0;q<16;q++){double g=df[2*q]*f[2*q+1]-df[2*q+1]*f[2*q];dt[q]+=g;if(q<8)dx[r*8+q]=1.57079632679489661923*g;}
        }
    }
    return 0;
}
