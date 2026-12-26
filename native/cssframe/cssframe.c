/* Exact signed affine CSS frame processing for <=64 physical data sites. */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#define MAX_ROWS 1024
typedef struct { uint64_t table[2][8][256], mask, amask; unsigned ns[2], k, active; uint64_t smask[2]; } frame;
unsigned cssframe_abi(void){return 2;}
static uint64_t width(unsigned n){return n==64?UINT64_MAX:(UINT64_C(1)<<n)-1;}
static unsigned parity(uint64_t a){return (unsigned)__builtin_parityll(a);}
static uint64_t sig(const frame *f,unsigned axis,uint64_t v){
    uint64_t out=0; for(unsigned b=0;b<8;b++){out^=f->table[axis][b][v&255];v>>=8;} return out;
}
static uint64_t pack(uint64_t v,uint64_t m){uint64_t out=0, bit=1;while(m){uint64_t low=m&(~m+1);if(v&low)out|=bit;m^=low;bit<<=1;}return out;}
void *cssframe_create(const uint64_t *sx,unsigned nx,const uint64_t *sz,unsigned nz,const uint64_t *lx,const uint64_t *lz,unsigned k,unsigned n,uint64_t amask){
    if(n<1||n>64||k<1||k>16||nx>63||nz>63||nx+nz+k!=n||amask>width(k)||(!sx&&nx)||(!sz&&nz)||!lx||!lz)return NULL;
    const uint64_t *check[2]={sz,sx}, *logical[2]={lz,lx};
    frame *f=calloc(1,sizeof *f);if(!f)return NULL;f->mask=width(n);f->amask=amask;f->active=(unsigned)__builtin_popcountll(amask);f->k=k;
    f->ns[0]=nz;f->ns[1]=nx;
    for(unsigned a=0;a<2;a++){
        unsigned ns=f->ns[a];f->smask[a]=width(ns);
        uint64_t cols[64]={0};
        for(unsigned j=0;j<ns+k;j++){
            uint64_t r=j<ns?check[a][j]:logical[a][j-ns];
            if(!r||(r&~f->mask)){free(f);return NULL;}
            while(r){unsigned b=(unsigned)__builtin_ctzll(r);cols[b]|=UINT64_C(1)<<j;r&=r-1;}
        }
        for(unsigned b=0;b<8;b++)for(unsigned v=1;v<256;v++)f->table[a][b][v]=f->table[a][b][v&(v-1)]^cols[8*b+(unsigned)__builtin_ctz(v)];
    }
    return f;
}
void cssframe_free(void *p){free(p);}
size_t cssframe_bytes(void){return sizeof(frame);}
static int valid(const frame *f,const uint64_t *x,const uint64_t *z,size_t n){
    if(!f||!x||!z||n<1||n>MAX_ROWS)return 0;
    for(size_t i=0;i<n;i++)if((x[i]|z[i])&~f->mask)return 0;
    return 1;
}
int cssframe_syndrome(const frame *f,const uint64_t *x,const uint64_t *z,uint64_t *sx,uint64_t *sz,size_t n){
    if(!valid(f,x,z,n)||!sx||!sz)return -1;
    for(size_t i=0;i<n;i++){sx[i]=sig(f,0,x[i])&f->smask[0];sz[i]=sig(f,1,z[i])&f->smask[1];}
    return 0;
}
int cssframe_pauli(const frame *f,uint64_t *x,uint64_t *z,int8_t *sign,const uint64_t *ax,const uint64_t *az,size_t n){
    if(!valid(f,x,z,n)||!valid(f,ax,az,n)||!sign)return -1;
    for(size_t i=0;i<n;i++)if(sign[i]!=1&&sign[i]!=-1)return -1;
    for(size_t i=0;i<n;i++){if(parity(az[i]&x[i]))sign[i]=-sign[i];x[i]^=ax[i];z[i]^=az[i];}return 0;
}
/* Atomic validation pass; no state mutation on any bad residual or domain. */
static int canonical(const frame *f,uint64_t *x,uint64_t *z,int8_t *sign,uint64_t *fixed,double *state,const uint64_t *cx,const uint64_t *cz,size_t n,size_t dim,unsigned stride){
    if(!valid(f,x,z,n)||!valid(f,cx,cz,n)||!sign||!fixed||!state||dim!=(size_t)1<<f->active)return -1;
    for(size_t i=0;i<n;i++){
        if((sign[i]!=1&&sign[i]!=-1)||(fixed[i]&~(width(f->k)^f->amask)))return -1;
        if((sig(f,0,x[i]^cx[i])&f->smask[0])||(sig(f,1,z[i]^cz[i])&f->smask[1]))return -2;
    }
    for(size_t i=0;i<n;i++){
        uint64_t lx=sig(f,0,x[i]^cx[i])>>f->ns[0],lz=sig(f,1,z[i]^cz[i])>>f->ns[1];
        uint64_t a=pack(lx,f->amask),b=pack(lz,f->amask);
        int s=sign[i];if(parity(cz[i]&x[i])^parity(lz&fixed[i]))s=-s;
        double *p=state+stride*i*dim;
        if(a){
            for(size_t j=0;j<dim;j++){size_t h=j^a;if(j<h){
                int sj=parity(j&b)?-s:s,sh=parity(h&b)?-s:s;
                for(unsigned c=0;c<stride;c++){double r=p[stride*j+c];p[stride*j+c]=sh*p[stride*h+c];p[stride*h+c]=sj*r;}
            }}
        }else if(b||s<0){for(size_t j=0;j<dim;j++)if((parity(j&b)?-s:s)<0){for(unsigned c=0;c<stride;c++)p[stride*j+c]=-p[stride*j+c];}}
        fixed[i]^=lx&~f->amask;x[i]=z[i]=0;sign[i]=1;
    }
    return 0;
}

int cssframe_canonical(const frame *f,uint64_t *x,uint64_t *z,int8_t *sign,uint64_t *fixed,double *state,const uint64_t *cx,const uint64_t *cz,size_t n,size_t dim){return canonical(f,x,z,sign,fixed,state,cx,cz,n,dim,2);}
int cssframe_canonical_real(const frame *f,uint64_t *x,uint64_t *z,int8_t *sign,uint64_t *fixed,double *state,const uint64_t *cx,const uint64_t *cz,size_t n,size_t dim){return canonical(f,x,z,sign,fixed,state,cx,cz,n,dim,1);}
