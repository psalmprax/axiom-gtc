/* Portable C99 numerical executor for the exact compiled Pauli monomial trie. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
int monomial_trie(size_t rows,const double*x,const double*theta,size_t nodes,const uint16_t*parents,const uint16_t*variables,size_t terms,const uint16_t*ends,double*out){
    if(!rows||rows>1024||!nodes||nodes>1024||!terms||terms>1024)return 1;
    for(size_t j=0;j<nodes;j++)if(parents[j]>j||variables[j]>=16)return 2;
    for(size_t j=0;j<terms;j++)if(ends[j]>nodes)return 3;
    for(size_t r=0;r<rows;r++){
        double f[16],v[1025];v[0]=1;
        for(size_t q=0;q<8;q++){double a=1.57079632679489661923*x[r*8+q]+theta[q];f[2*q]=sin(a);f[2*q+1]=cos(a);}
        for(size_t j=0;j<nodes;j++)v[j+1]=v[parents[j]]*f[variables[j]];
        for(size_t j=0;j<terms;j++)out[r*terms+j]=v[ends[j]];
    }
    return 0;
}
