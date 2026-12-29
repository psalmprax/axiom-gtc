/* Streamed coefficient contraction. IEEE binary64, gradual underflow,
 * compile with -ffp-contract=off -fno-fast-math. No dynamic allocation.
 * The caller owns contiguous output and intermediate arrays.
 */
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <float.h>
#include <fenv.h>
#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif
static int env_ok(void){
#if defined(__x86_64__) || defined(__i386__)
    if(_mm_getcsr()&0x8040U)return 0;
#endif
    return fegetround()==FE_TONEAREST;
}

typedef struct { double r,i,e; } Triple;
typedef struct {
    int kind,width,phase,classes;
    uint64_t masks[3];
    double coeff[4];  /* cos,cos-error,sin,sin-error */
    const double *table;
    uint8_t proj[32];
} Desc;
static const double U=0x1p-53;
static const double ETA=0x0.0000000000001p-1022;
static double upadd(double a,double b){return nextafter(a+b,INFINITY);}
static double upmul(double a,double b){return nextafter(a*b,INFINITY);}
static double norm(Triple a){return upadd(fabs(a.r),fabs(a.i));}
static Triple phase(double x,int k,double e){
    switch(k&3){
        case 0:return (Triple){x,0.,e};
        case 1:return (Triple){0.,x,e};
        case 2:return (Triple){-x,0.,e};
        default:return (Triple){0.,-x,e};
    }
}
static int monomial(Triple a){
    return a.e==0. && (a.r==0.||fabs(a.r)==1.)
        && (a.i==0.||fabs(a.i)==1.) && fabs(a.r)+fabs(a.i)<=1.;
}
static Triple mul(Triple a,Triple b){
    Triple v={a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r,0.};
    if(monomial(b)){v.e=a.e*(fabs(b.r)+fabs(b.i));return v;}
    if(monomial(a)){v.e=b.e*(fabs(a.r)+fabs(a.i));return v;}
    double A=norm(a),B=norm(b);
    v.e=upadd(upadd(upadd(upmul(A,b.e),upmul(B,a.e)),upmul(a.e,b.e)),
        upadd(upmul(16.*U,upmul(A,B)),128.*ETA));
    return v;
}
static Triple add(Triple a,Triple b){
    return (Triple){a.r+b.r,a.i+b.i,
        upadd(upadd(a.e,b.e),upadd(upmul(4.*U,upadd(norm(a),norm(b))),8.*ETA))};
}
static int ok(Triple a){return isfinite(a.r)&&isfinite(a.i)&&isfinite(a.e)&&a.e>=0.;}
static int bit(uint64_t a,uint64_t m,int off){return __builtin_parityll(a&m)^off;}
static Triple value(const Desc *d,uint64_t word,uint16_t cls,uint8_t off){
    if(d->kind==0){
        size_t local=0;
        for(int k=0;k<d->width;k++)local=(local<<1)|((word>>d->proj[k])&1);
        size_t j=(((size_t)cls<<d->width)+local)*3;
        return (Triple){d->table[j],d->table[j+1],d->table[j+2]};
    }
    if(d->kind==1)return (Triple){1.,0.,0.};
    if(d->kind==2)return phase(1.,off,0.);
    int a=bit(word,d->masks[0],off&1);
    if(d->kind==3)return phase(1.,a*d->phase,0.);
    if(d->kind==5)return (Triple){1.-a,0.,0.};
    int b=bit(word,d->masks[1],(off>>1)&1);
    if(d->kind==4)return (Triple){1.-2.*a*b,0.,0.};
    if(d->kind==6){
        if(!a)return (Triple){b?d->coeff[0]:1.,0.,b?d->coeff[1]:0.};
        if(!b)return (Triple){0.,0.,0.};
        int s=bit(word,d->masks[2],(off>>2)&1);
        return phase((s?-1.:1.)*d->coeff[2],d->phase,d->coeff[3]);
    }
    return (Triple){NAN,NAN,NAN};
}
int gtc_r40_bucket(size_t nf,size_t classes,int width,int pivot,
    const Desc *desc,const uint16_t *cls,const uint8_t *offset,double *out){
    if(!out||(!desc&&nf)||(!cls&&nf)||(!offset&&nf)||!classes||classes>16||
       width<0||width>30||pivot<-1||pivot>=width||nf>20000||
       (pivot<0&&width!=0)||!env_ok())return 1;
    for(size_t k=0;k<nf;k++){
        if(desc[k].kind<0||desc[k].kind>6||desc[k].width<0||desc[k].width>width)return 2;
        if(desc[k].kind==0){
            if(!desc[k].table||desc[k].classes<1||desc[k].classes>16)return 2;
            for(size_t c=0;c<classes;c++)if(cls[k*classes+c]>=desc[k].classes)return 2;
            for(int j=0;j<desc[k].width;j++)if(desc[k].proj[j]>=width)return 2;
        }
    }
    size_t N=(size_t)1<<(width-(pivot>=0));
    int shift=pivot<0?0:width-1-pivot;
    uint64_t low=((uint64_t)1<<shift)-1;
    for(size_t c=0;c<classes;c++)for(size_t j=0;j<N;j++){
        uint64_t word=pivot<0?0:(((j&~low)<<1)|(j&low));
        Triple a={1.,0.,0.},b={1.,0.,0.};
        for(size_t k=0;k<nf;k++){
            a=mul(a,value(desc+k,word,cls[k*classes+c],offset[k*classes+c]));
            if(pivot>=0)b=mul(b,value(desc+k,word|((uint64_t)1<<shift),cls[k*classes+c],offset[k*classes+c]));
        }
        Triple s=pivot<0?a:add(a,b);
        if(!ok(s))return 3;
        size_t k=(c*N+j)*3;out[k]=s.r;out[k+1]=s.i;out[k+2]=s.e;
    }
    return 0;
}
/* Two-component state update: each XOR pair is read once and updated in
 * place. The explicit two multiply/add expression is the same as the
 * certified affine norm ledger. */
static void rotated(double r,double i,int p,int sign,double *a,double *b){
    double x=sign*r,y=sign*i;
    switch(p&3){case 0:*a=x;*b=y;break;case 1:*a=-y;*b=x;break;case 2:*a=-x;*b=-y;break;default:*a=y;*b=-x;}
}
int gtc_r40_rotate(size_t n,double *state,size_t u,size_t v,int phase,double c,double s){
    if(!state||!n||(n&(n-1))||n>(1U<<20)||u>=n||v>=n||phase<0||phase>3||
       !isfinite(c)||!isfinite(s)||!env_ok())return 1;
    for(size_t j=0;j<n;j++){
        size_t k=j^u;
        if(k<j)continue;
        double jr=state[2*j],ji=state[2*j+1],kr=state[2*k],ki=state[2*k+1],a,b,d,e;
        rotated(kr,ki,phase-1,__builtin_parityll(k&v)?-1:1,&a,&b);
        rotated(jr,ji,phase-1,__builtin_parityll(j&v)?-1:1,&d,&e);
        state[2*j]=c*jr+s*a;state[2*j+1]=c*ji+s*b;
        if(k!=j){state[2*k]=c*kr+s*d;state[2*k+1]=c*ki+s*e;}
        if(!isfinite(state[2*j])||!isfinite(state[2*j+1])||!isfinite(state[2*k])||!isfinite(state[2*k+1]))return 2;
    }
    return 0;
}
int gtc_r40_observable(size_t n,const double *state,size_t u,size_t v,int phase,int sign,double *out){
    if(!state||!out||!n||(n&(n-1))||n>(1U<<20)||u>=n||v>=n||phase<0||phase>3||
       (sign!=1&&sign!=-1)||!env_ok())return 1;
    double sum=0.;
    for(size_t j=0;j<n;j++){
        size_t k=j^u;double a,b;
        rotated(state[2*k],state[2*k+1],phase,__builtin_parityll(k&v)?-1:1,&a,&b);
        sum+=state[2*j]*a+state[2*j+1]*b;
    }
    *out=sign*sum;return !isfinite(*out);
}
