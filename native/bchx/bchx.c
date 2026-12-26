/* Native syndrome-only BCH X decoder for certified 63+1 CSS geometry.
 * C ABI is used by the opt-in Python wrapper; no physical error masks supplied.
 */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define SPECTATOR (UINT64_C(1)<<63)
#define MAX_ROOTS 14
#define MAX_MAPS (MAX_ROOTS*6)
#define MAX_BATCH 1000000u
#define ABI 1u

typedef struct {uint64_t key,mask; unsigned char used;} Entry;
typedef struct {
    uint64_t rows[64],maps[MAX_MAPS],graph,spectator_map,spector_syn;
    unsigned nchecks,start,radius,mode,cache_radius;
    unsigned char exp[63],log[64],mul[64][64],chien[63][7];
    size_t cache_capacity,cache_count; Entry *cache;
} Ctx;

static unsigned parity(uint64_t a,uint64_t b){return (unsigned)__builtin_parityll(a&b);}
static unsigned weight(uint64_t a){return (unsigned)__builtin_popcountll(a);}
static int range(uint64_t x,unsigned n){return n==64u||!(x>>n);}
static unsigned gf_mul(unsigned a,unsigned b){unsigned out=0;while(b){if(b&1u)out^=a;b>>=1;a<<=1;if(a&64u)a^=0x43u;}return out;}
static int init_field(Ctx *c){unsigned p=1;memset(c->log,255,sizeof c->log);for(unsigned i=0;i<63;i++){if(c->log[p]!=255)return 0;c->exp[i]=(unsigned char)p;c->log[p]=(unsigned char)i;p=gf_mul(p,2);}if(p!=1)return 0;
    for(unsigned a=0;a<64;a++)for(unsigned b=0;b<64;b++)c->mul[a][b]=(unsigned char)gf_mul(a,b);
    for(unsigned q=0;q<63;q++)for(unsigned i=1;i<=7;i++)c->chien[q][i-1]=c->exp[(63u-(i*q)%63u)%63u];
    return 1;
}
static uint64_t syndrome(const Ctx *c,uint64_t mask){uint64_t out=0;for(unsigned i=0;i<c->nchecks;i++)out|=(uint64_t)parity(mask,c->rows[i])<<i;return out;}
static uint64_t replay(const uint64_t *rows,uint64_t mask){uint64_t v=0;while(mask){unsigned p=(unsigned)__builtin_ctzll(mask);v^=rows[p];mask&=mask-1;}return v;}
static int basis(uint64_t piv[64],const uint64_t *rows,unsigned n){memset(piv,0,64*sizeof(*piv));for(unsigned i=0;i<n;i++){uint64_t v=rows[i];while(v){unsigned p=63u-(unsigned)__builtin_clzll(v);if(!piv[p]){piv[p]=v;break;}v^=piv[p];}if(!v)return 0;}return 1;}
static int span(const uint64_t piv[64],uint64_t v){while(v){unsigned p=63u-(unsigned)__builtin_clzll(v);if(!piv[p])return 0;v^=piv[p];}return 1;}
static int verify_maps(const Ctx *c){
    for(unsigned i=0;i<2*c->radius;i++)for(unsigned b=0;b<6;b++){
        uint64_t target=0;
        for(unsigned q=0;q<63;q++)target|=(uint64_t)((c->exp[((c->start+i)*q)%63u]>>b)&1u)<<q;
        if(c->mode && parity(target,c->graph))target|=SPECTATOR;
        uint64_t m=c->maps[6*i+b];if(!range(m,c->nchecks)||replay(c->rows,m)!=target)return 0;
    }
    if(!range(c->spectator_map,c->nchecks))return 0;
    if(c->mode==0)return replay(c->rows,c->spectator_map)==SPECTATOR;
    return c->spectator_map==0;
}
static uint64_t hash64(uint64_t x){x^=x>>30;x*=UINT64_C(0xbf58476d1ce4e5b9);x^=x>>27;x*=UINT64_C(0x94d049bb133111eb);return x^(x>>31);}
static int put(Ctx *c,uint64_t key,uint64_t mask){size_t i=(size_t)(hash64(key)&(c->cache_capacity-1));while(c->cache[i].used&&c->cache[i].key!=key)i=(i+1)&(c->cache_capacity-1);if(c->cache[i].used)return c->cache[i].mask==mask;
    if(syndrome(c,mask)!=key)return 0; /* Replay full original measured checks for cache admission. */
    c->cache[i]=(Entry){key,mask,1};c->cache_count++;return 1;
}
static int get(const Ctx *c,uint64_t key,uint64_t *mask){if(!c->cache_capacity)return 0;size_t i=(size_t)(hash64(key)&(c->cache_capacity-1));while(c->cache[i].used&&c->cache[i].key!=key)i=(i+1)&(c->cache_capacity-1);if(!c->cache[i].used)return 0;*mask=c->cache[i].mask;return 1;}
static int add_pattern(Ctx *c,uint64_t mask){uint64_t key=syndrome(c,mask);if(!put(c,key,mask))return 0;if(c->mode==0&&!put(c,key^c->spector_syn,mask|SPECTATOR))return 0;return 1;}
static int init_cache(Ctx *c){if(!c->cache_radius)return 1;size_t n=64u;if(c->cache_radius==2)n+=63u*62u/2u;if(c->mode==0)n*=2u;size_t capacity=1;while(capacity<2*n)capacity*=2;
    c->cache=calloc(capacity,sizeof(Entry));if(!c->cache)return 0;c->cache_capacity=capacity;
    if(!add_pattern(c,0))return 0;
    for(unsigned a=0;a<63;a++)if(!add_pattern(c,UINT64_C(1)<<a))return 0;
    if(c->cache_radius==2)for(unsigned a=0;a<63;a++)for(unsigned b=a+1;b<63;b++)if(!add_pattern(c,(UINT64_C(1)<<a)|(UINT64_C(1)<<b)))return 0;
    return 1;
}
unsigned bchx_abi(void){return ABI;}
void bchx_free(Ctx *c){if(c){free(c->cache);free(c);}}
size_t bchx_context_bytes(const Ctx *c){return c?sizeof(*c)+c->cache_capacity*sizeof(Entry):0;}
size_t bchx_cache_entries(const Ctx *c){return c?c->cache_count:0;}
/* mode 0 fixed-Z spectator; 1 effective graph X; 2 minimum physical graph X. */
Ctx *bchx_create(const uint64_t *rows,unsigned nchecks,const uint64_t *maps,unsigned map_count,unsigned start,unsigned radius,unsigned mode,uint64_t graph,uint64_t spectator_map,const uint64_t *sx,unsigned nsx,unsigned cache_radius){
    if(!rows||!maps||(!sx&&nsx)||!nchecks||nchecks>64||nsx>64||start>=63||radius<1||radius>7||map_count!=12*radius||mode>2||graph&SPECTATOR||(!mode&&graph)||cache_radius>2||cache_radius>radius)return NULL;
    uint64_t piv[64];if(!basis(piv,rows,nchecks)||!basis(piv,sx,nsx))return NULL;
    for(unsigned i=0;i<nsx;i++)for(unsigned j=0;j<nchecks;j++)if(parity(sx[i],rows[j]))return NULL;
    if(mode&&!span(piv,SPECTATOR|graph))return NULL;
    Ctx *c=calloc(1,sizeof(Ctx));if(!c)return NULL;
    memcpy(c->rows,rows,nchecks*sizeof(uint64_t));memcpy(c->maps,maps,map_count*sizeof(uint64_t));c->nchecks=nchecks;c->start=start;c->radius=radius;c->mode=mode;c->graph=graph;c->spectator_map=spectator_map;c->cache_radius=cache_radius;c->spector_syn=syndrome(c,SPECTATOR);
    if(!init_field(c)||!verify_maps(c)||!init_cache(c)){bchx_free(c);return NULL;}return c;
}
static int bm(const Ctx *c,const unsigned char *s,unsigned char *poly){
    unsigned n=2*c->radius,L=0,shift=1,old=1;unsigned char a[MAX_ROOTS+1]={1},b[MAX_ROOTS+1]={1},prev[MAX_ROOTS+1];
    for(unsigned i=0;i<n;i++){
        unsigned delta=s[i];for(unsigned j=1;j<=L;j++)delta^=c->mul[a[j]][s[i-j]];
        if(!delta){shift++;continue;}
        memcpy(prev,a,sizeof a);unsigned coef=c->exp[(63u+c->log[delta]-c->log[old])%63u];
        for(unsigned j=0;j+shift<=n;j++)a[j+shift]^=c->mul[coef][b[j]];
        if(2*L<=i){L=i+1-L;memcpy(b,prev,sizeof b);old=delta;shift=1;}else shift++;
    }
    if(L>c->radius||!a[L])return -1;
    memcpy(poly,a,L+1);return (int)L;
}
static int chien(const Ctx *c,const unsigned char *p,unsigned n,uint64_t *out){
    if(!n){*out=0;return 1;}
    if(n==1){if(!p[1])return 0;*out=UINT64_C(1)<<c->log[p[1]];return 1;}
    if(!p[n])return 0;
    uint64_t mask=0;const unsigned char *m[7];for(unsigned i=0;i<n;i++)m[i]=c->mul[p[i+1]];
    for(unsigned q=0;q<63;q++){unsigned v=1;for(unsigned i=0;i<n;i++)v^=m[i][c->chien[q][i]];if(!v)mask|=UINT64_C(1)<<q;}
    if(weight(mask)!=n)return 0;
    *out=mask;return 1;
}
static int axis_decode(const Ctx *c,uint64_t syn,uint64_t *out){
    if(!syn){*out=0;return 1;}if(get(c,syn,out))return 1;
    unsigned char s[MAX_ROOTS]={0},p[MAX_ROOTS+1];
    for(unsigned i=0;i<2*c->radius;i++)for(unsigned b=0;b<6;b++)s[i]|=(unsigned char)(parity(syn,c->maps[6*i+b])<<b);
    int n=bm(c,s,p);uint64_t mask;if(n<0||!chien(c,p,(unsigned)n,&mask)||weight(mask)>c->radius)return 0;
    if(c->mode==0&&parity(syn,c->spectator_map))mask|=SPECTATOR;
    if(syndrome(c,mask)!=syn)return 0;
    *out=mask;return 1;
}
static int decode(const Ctx *c,uint64_t syn,uint64_t *out){
    if(c->mode!=2)return axis_decode(c,syn,out);
    uint64_t best=0;unsigned bestw=c->radius+1;
    for(unsigned bit=0;bit<2;bit++){
        uint64_t active=0,shift=bit?c->spector_syn:0;
        if(!axis_decode(c,syn^shift,&active)||(active&SPECTATOR))continue;
        uint64_t full=active|(bit?SPECTATOR:0);unsigned w=weight(full);
        if(w<=c->radius&&syndrome(c,full)==syn&&(w<bestw||(w==bestw&&full<best))){best=full;bestw=w;}
        /* An active zero/one-weight candidate cannot be improved or lose a tie
         * to a spectator-containing candidate. */
        if(!bit&&bestw<=1)break;
    }
    if(bestw>c->radius)return 0;
    *out=best;return 1;
}
int bchx_decode(const Ctx *c,uint64_t syn,uint64_t *out){if(!c||!out||!range(syn,c->nchecks))return -1;*out=0;return decode(c,syn,out);}
int bchx_decode_many(const Ctx *c,const uint64_t *syn,uint64_t *out,unsigned char *valid,size_t n){
    if(!c||(!syn&&n)||(!out&&n)||(!valid&&n)||n>MAX_BATCH)return -1;
    for(size_t i=0;i<n;i++)if(!range(syn[i],c->nchecks))return -1;
    for(size_t i=0;i<n;i++){out[i]=0;valid[i]=(unsigned char)decode(c,syn[i],&out[i]);}
    return 0;
}
