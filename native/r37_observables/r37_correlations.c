/* Certified affine chart local Pauli correlations. No fast-math/FMA.
 * Caller owns disjoint arrays and bounds; masks validated before output.
 */
#include <stdint.h>
#include <stddef.h>
int gtc_r37_correlations(size_t n,size_t m,const double *r,const double *im,
                         const uint64_t *u,const uint64_t *v,
                         const int8_t *phase,const int8_t *sign,double *out) {
    if(!r||!im||!u||!v||!phase||!sign||!out||!n||n>(1U<<20)||
       (n&(n-1))||m>1000000||m>100000000/n) return 1;
    for(size_t k=0;k<m;k++) if(u[k]>=n||v[k]>=n||phase[k]<0||phase[k]>3||
       (sign[k]!=1&&sign[k]!=-1)) return 2;
    for(size_t k=0;k<m;k++) {
        double s=0.0;
        if(phase[k]&1) {
            for(size_t j=0;j<n;j++) {
                size_t t=j^u[k];
                double a=r[t]*im[j]-im[t]*r[j];
                if(__builtin_parityll(j&v[k])) a=-a;
                s+=a;
            }
        } else {
            for(size_t j=0;j<n;j++) {
                size_t t=j^u[k];
                double a=r[t]*r[j]+im[t]*im[j];
                if(__builtin_parityll(j&v[k])) a=-a;
                s+=a;
            }
        }
        if(phase[k]==1||phase[k]==2) s=-s;
        out[k]=sign[k]*s;
    }
    return 0;
}
