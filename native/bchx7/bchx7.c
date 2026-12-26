/* Compile the unchanged ABI1 reference into this separate binary. Its verified
 * root-map setup and ordinary radius-six path remain the independent anchor.
 * Fallback projects each original measured syndrome to GF(64) only once. */
#include "../bchx/bchx.c"

#define MAX_PENDING 16384u
typedef struct {
    Ctx *base;
    uint64_t columns[64];
    unsigned char roots[64][MAX_ROOTS];
} Fused;
unsigned bchx7_abi(void){return 1;}
static void to_roots(const Ctx *c,uint64_t syn,unsigned char *s){
    for(unsigned i=0;i<2*c->radius;i++){
        unsigned v=0;for(unsigned b=0;b<6;b++)v|=parity(syn,c->maps[6*i+b])<<b;
        s[i]=(unsigned char)v;
    }
}
Fused *bchx7_create(const uint64_t *rows,unsigned nchecks,const uint64_t *maps,unsigned map_count,unsigned start,uint64_t graph,const uint64_t *sx,unsigned nsx,unsigned cache_radius){
    Ctx *base=bchx_create(rows,nchecks,maps,map_count,start,6,2,graph,0,sx,nsx,cache_radius);
    if(!base)return NULL;
    Fused *f=calloc(1,sizeof *f);if(!f){bchx_free(base);return NULL;}
    f->base=base;
    for(unsigned i=0;i<64;i++){f->columns[i]=syndrome(base,UINT64_C(1)<<i);to_roots(base,f->columns[i],f->roots[i]);}
    return f;
}
void bchx7_free(Fused *f){if(f){bchx_free(f->base);free(f);}}
size_t bchx7_context_bytes(const Fused *f){return f?sizeof *f+bchx_context_bytes(f->base):0;}
size_t bchx7_cache_entries(const Fused *f){return f?bchx_cache_entries(f->base):0;}
/* Once the exact radius-six route has abstained, no valid shifted
 * representative of physical weight <6 can exist. A recovered active
 * candidate needs degree 6 without spectator or degree 5 with spectator.
 * Verify full measured syndrome, not just projected roots. */
static int fallback(const Fused *f,uint64_t syn,uint64_t *out){
    const Ctx *c=f->base;unsigned char orig[MAX_ROOTS]={0};to_roots(c,syn,orig);
    uint64_t best=0;int found=0;
    for(unsigned q=0;q<64;q++){
        unsigned char shifted[MAX_ROOTS]={0},p[MAX_ROOTS+1];
        for(unsigned j=0;j<12;j++)shifted[j]=orig[j]^f->roots[q][j];
        uint64_t target=syn^f->columns[q],chosen=0;int got=0;
        for(unsigned spectator=0;spectator<2;spectator++){
            if(spectator){for(unsigned j=0;j<12;j++)shifted[j]^=f->roots[63][j];}
            int d=bm(c,shifted,p);
            if(d<0||d>(int)(6-spectator))continue;
            uint64_t active=0;
            if(!chien(c,p,(unsigned)d,&active))continue;
            uint64_t physical=active|(spectator?SPECTATOR:0);
            if(replay(f->columns,physical)!=target)continue;
            /* A valid smaller result contradicts the preceding abstention;
             * do not silently assume it impossible if the contract breaks. */
            if(weight(physical)!=6)return -2;
            if(!got||physical<chosen){chosen=physical;got=1;}
        }
        if(got){
            uint64_t candidate=chosen^(UINT64_C(1)<<q);
            if(replay(f->columns,candidate)!=syn||weight(candidate)!=7)return -2;
            if(!found||candidate<best){best=candidate;found=1;}
        }
    }
    if(found)*out=best;
    return found;
}
int bchx7_decode(const Fused *f,uint64_t syn,uint64_t *out){
    if(!f||!out||!range(syn,f->base->nchecks))return -1;
    *out=0;if(decode(f->base,syn,out))return 1;return fallback(f,syn,out);
}
int bchx7_decode_many(const Fused *f,const uint64_t *syn,uint64_t *out,unsigned char *valid,size_t n){
    if(!f||(!syn&&n)||(!out&&n)||(!valid&&n)||n>MAX_BATCH)return -1;
    for(size_t i=0;i<n;i++)if(!range(syn[i],f->base->nchecks))return -1;
    size_t pending=0;
    for(size_t i=0;i<n;i++){out[i]=0;valid[i]=(unsigned char)decode(f->base,syn[i],&out[i]);if(!valid[i])pending++;}
    if(pending>MAX_PENDING)return -3;
    for(size_t i=0;i<n;i++)if(!valid[i]){
        int r=fallback(f,syn[i],&out[i]);if(r<0)return r;valid[i]=(unsigned char)r;
    }
    return 0;
}
