/* Generated from native/css64/css64.c; root-family normalization and INFO. */
/* Native, fixed one-logical cyclic CSS affine-code virtual simulator.
 * Numerical complex amplitudes; exact signed binary Pauli frame. See README.
 */
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "geometry.h"

#define NX (sizeof sx / sizeof sx[0])
#define NZ (sizeof sz / sizeof sz[0])
#define TABLE_CAP (1u<<17)

typedef struct { double r,i; } C;
typedef struct { C a,b; uint64_t x,z; int sign; } State;
typedef struct { uint64_t x,z; } Syndrome;
typedef struct { uint64_t key,mask; unsigned char status; } Entry;
static uint64_t xcols[64],zcols[64],xtabs[8][256],ztabs[8][256];
static Entry *xt,*zt;
static const double tol=1e-12;
static unsigned parity(uint64_t a,uint64_t b){return (unsigned)__builtin_parityll(a&b);}
static C add(C a,C b){return (C){a.r+b.r,a.i+b.i};}
static C mul(C a,C b){return (C){a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r};}
static C conjc(C a){return (C){a.r,-a.i};}
static C scale(C a,double q){return (C){a.r*q,a.i*q};}
static double abs2(C a){return a.r*a.r+a.i*a.i;}
static int finitec(C a){return isfinite(a.r)&&isfinite(a.i);}
static void build_cols(void){
    for(unsigned q=0;q<64;q++){
        uint64_t bit=UINT64_C(1)<<q;
        for(unsigned j=0;j<NZ;j++)if(sz[j]&bit)xcols[q]|=UINT64_C(1)<<j;
        for(unsigned j=0;j<NX;j++)if(sx[j]&bit)zcols[q]|=UINT64_C(1)<<j;
    }
    for(unsigned byte=0;byte<8;byte++)for(unsigned v=1;v<256;v++){
        unsigned bit=(unsigned)__builtin_ctz(v),prev=v&(v-1);
        xtabs[byte][v]=xtabs[byte][prev]^xcols[byte*8+bit];
        ztabs[byte][v]=ztabs[byte][prev]^zcols[byte*8+bit];
    }
}
static uint64_t sig(uint64_t mask,const uint64_t cols[64],uint64_t tabs[8][256]){
    uint64_t value=0;
    if(__builtin_popcountll(mask)<8){while(mask){unsigned p=(unsigned)__builtin_ctzll(mask);value^=cols[p];mask&=mask-1;}}
    else{for(unsigned i=0;i<8;i++){value^=tabs[i][mask&255];mask>>=8;}}
    return value;
}
static Syndrome syndrome(const State *s){return (Syndrome){sig(s->x,xcols,xtabs),sig(s->z,zcols,ztabs)};}
static void pauli(State *s,uint64_t x,uint64_t z){if(parity(z,s->x))s->sign=-s->sign;s->x^=x;s->z^=z;}
static int canon(State *s){
    Syndrome syn=syndrome(s);if(syn.x||syn.z)return 0;
    if(parity(s->z,lx))s->b=scale(s->b,-1);
    if(parity(s->x,lz)){C a=s->a;s->a=s->b;s->b=a;}
    s->a=scale(s->a,s->sign);s->b=scale(s->b,s->sign);s->x=s->z=0;s->sign=1;return 1;
}
static C amplitude(const State *s,uint64_t index){
    uint64_t v=index^s->x;
    if(parity(v,sz[0])||sig(v,xcols,xtabs))return (C){0,0};
    C a=parity(v,lz)?s->b:s->a;
    return scale(a,s->sign*(parity(v,s->z)?-1:1)*0x1.6a09e667f3bcdp-12);
}
static int logical(State *s,const C u[4]){
    for(unsigned i=0;i<4;i++)if(!finitec(u[i]))return 0;
    double n0=abs2(u[0])+abs2(u[2]),n1=abs2(u[1])+abs2(u[3]);C cross=add(mul(conjc(u[0]),u[1]),mul(conjc(u[2]),u[3]));
    if(!isfinite(n0)||!isfinite(n1)||!finitec(cross)||fabs(n0-1)>tol||fabs(n1-1)>tol||hypot(cross.r,cross.i)>tol)return 0;
    if(!canon(s))return 0;
    C a=add(mul(u[0],s->a),mul(u[1],s->b)),b=add(mul(u[2],s->a),mul(u[3],s->b));s->a=a;s->b=b;return 1;
}
static uint64_t hash(uint64_t x){x^=x>>30;x*=UINT64_C(0xbf58476d1ce4e5b9);x^=x>>27;x*=UINT64_C(0x94d049bb133111eb);return x^(x>>31);}
static void put(Entry *t,uint64_t key,uint64_t mask,uint64_t witness){
    size_t i=(size_t)(hash(key)&(TABLE_CAP-1));while(t[i].status&&t[i].key!=key)i=(i+1)&(TABLE_CAP-1);
    if(!t[i].status){t[i]=(Entry){key,mask,1};}
    else if(t[i].status==1&&parity(t[i].mask^mask,witness))t[i].status=2;
}
static const Entry *lookup(const Entry *t,uint64_t key){
    size_t i=(size_t)(hash(key)&(TABLE_CAP-1));while(t[i].status&&t[i].key!=key)i=(i+1)&(TABLE_CAP-1);
    return t[i].status==1?&t[i]:NULL;
}
static void build_table(Entry *t,const uint64_t cols[64],uint64_t witness){
    put(t,0,0,witness);
    for(unsigned a=0;a<64;a++)put(t,cols[a],UINT64_C(1)<<a,witness);
    for(unsigned a=0;a<64;a++)for(unsigned b=a+1;b<64;b++)put(t,cols[a]^cols[b],(UINT64_C(1)<<a)|(UINT64_C(1)<<b),witness);
    for(unsigned a=0;a<64;a++)for(unsigned b=a+1;b<64;b++)for(unsigned c=b+1;c<64;c++)put(t,cols[a]^cols[b]^cols[c],(UINT64_C(1)<<a)|(UINT64_C(1)<<b)|(UINT64_C(1)<<c),witness);
}
static int ensure_decoder(void){
    if(xt&&zt)return 1;
    xt=calloc(TABLE_CAP,sizeof(*xt));zt=calloc(TABLE_CAP,sizeof(*zt));
    if(!xt||!zt){free(xt);free(zt);xt=zt=NULL;return 0;}
    build_table(xt,xcols,lz);build_table(zt,zcols,lx);return 1;
}
/* Strict unsigned decimal or 0x hexadecimal, no sign, overflow or octal ambiguity. */
static int u64(const char *p,uint64_t *v){
    unsigned base=10;uint64_t out=0;if(!p||!*p)return 0;
    if(p[0]=='0'&&(p[1]=='x'||p[1]=='X')){base=16;p+=2;if(!*p)return 0;}
    for(;*p;p++){
        unsigned d;if(*p>='0'&&*p<='9')d=(unsigned)(*p-'0');else if(*p>='a'&&*p<='f')d=(unsigned)(*p-'a'+10);else if(*p>='A'&&*p<='F')d=(unsigned)(*p-'A'+10);else return 0;
        if(d>=base||out>(UINT64_MAX-d)/base)return 0;
        out=out*base+d;
    }
    *v=out;return 1;
}
static int real(const char *p,double *v){char *end=NULL;if(!p||!*p)return 0;errno=0;double x=strtod(p,&end);if(errno==ERANGE||!end||*end||end==p||!isfinite(x))return 0;*v=x;return 1;}
static int parse_complex(char **a,C *v,unsigned n){for(unsigned i=0;i<n;i++)if(!real(a[2*i],&v[i].r)||!real(a[2*i+1],&v[i].i))return 0;return 1;}
static void print_syn(Syndrome v){printf("SYN %" PRIu64 " %" PRIu64 "\n",v.x,v.z);}
static int dispatch(State *s,char **a,unsigned n){
    uint64_t x=0,z=0;C u[4];const char *op=a[0];
    if(n==1&&!strcmp(op,"INFO")){printf("INFO root-css64-v1 64 63 1 %zu %zu 8388608 1000000 %s %s %s %s\n",NX,NZ,CSS64_PY_SHA,CSS64_APEDP_SHA,CSS64_RECEIPT_SHA,CSS64_TIGHTENING_SHA);return 1;}
    if(n==1&&!strcmp(op,"GET")){printf("STATE %.17g %.17g %.17g %.17g %" PRIu64 " %" PRIu64 " %d\n",s->a.r,s->a.i,s->b.r,s->b.i,s->x,s->z,s->sign);return 1;}
    if(n==5&&!strcmp(op,"STATE")){
        if(!parse_complex(a+1,u,2)||fabs(abs2(u[0])+abs2(u[1])-1)>tol)return 0;
        *s=(State){u[0],u[1],0,0,1};puts("OK");return 1;
    }
    if(n==3&&!strcmp(op,"PAULI")){if(!u64(a[1],&x)||!u64(a[2],&z))return 0;pauli(s,x,z);puts("OK");return 1;}
    if(n==1&&!strcmp(op,"SYNDROME")){print_syn(syndrome(s));return 1;}
    if(n==2&&!strcmp(op,"AMP")){if(!u64(a[1],&x))return 0;C v=amplitude(s,x);printf("AMP %.17g %.17g\n",v.r,v.i);return 1;}
    if(n==1&&!strcmp(op,"CANON")){if(!canon(s))return 0;puts("OK");return 1;}
    if(n==1&&!strcmp(op,"CORRECT")){
        if(!ensure_decoder())return 0;
        Syndrome v=syndrome(s);const Entry *p=lookup(xt,v.x),*q=lookup(zt,v.z);
        if(!p||!q){puts("ABSTAIN");return 1;}
        State next=*s;pauli(&next,p->mask,q->mask);if(!canon(&next))return 0;*s=next;print_syn(v);return 1;
    }
    if(n==9&&!strcmp(op,"UNITARY")){if(!parse_complex(a+1,u,4)||!logical(s,u))return 0;puts("OK");return 1;}
    if(n==2&&!strcmp(op,"LOGICAL")){
        memset(u,0,sizeof u);const double h=0x1.6a09e667f3bcdp-1;
        if(!strcmp(a[1],"H")){u[0].r=u[1].r=u[2].r=h;u[3].r=-h;}
        else if(!strcmp(a[1],"X")){u[1].r=u[2].r=1;}
        else if(!strcmp(a[1],"Z")){u[0].r=1;u[3].r=-1;}
        else if(!strcmp(a[1],"S")){u[0].r=1;u[3].i=1;}
        else if(!strcmp(a[1],"T")){u[0].r=1;u[3]=(C){h,h};}
        else return 0;
        if(!logical(s,u))return 0;
        puts("OK");return 1;
    }
    return 0;
}
int main(int argc,char **argv){
    if(argc!=1){fprintf(stderr,"usage: %s < commands.txt\n",argv[0]);return 2;}
    build_cols();State s={{1,0},{0,0},0,0,1};char line[1024];int failed=0;
    while(fgets(line,sizeof line,stdin)){
        if(!strchr(line,'\n')&&!feof(stdin)){int c;while((c=getchar())!='\n'&&c!=EOF){}puts("ERR line");failed=1;continue;}
        char *a[10];unsigned n=0;char *p=strtok(line," \t\r\n");
        while(p&&n<10){a[n++]=p;p=strtok(NULL," \t\r\n");}
        if(!n)continue;
        if(p||!dispatch(&s,a,n)){puts("ERR domain");failed=1;}
        if(fflush(stdout)==EOF){failed=1;break;}
    }
    free(xt);free(zt);return failed||ferror(stdin)||ferror(stdout)?1:0;
}
