/* Exact truncated independent-Z ML construction for a 64-qubit CSS geometry.
 * Weight <=4, mass units 9999^(4-w); full logical character in key.
 * Stable radix sort preserves first lexicographic representative per class.
 */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define PATTERNS 679121u
#define MISSING UINT32_MAX
#define MAX_BATCH 1000000u
#define RADIX_BITS 11u
#define RADIX (1u<<RADIX_BITS)
#define RADIX_MASK (RADIX-1u)
#define ABI 1u

typedef struct {uint64_t key; uint32_t packed;} Entry;
typedef struct {
    unsigned nchecks,k;
    size_t entries,syndromes,classes;
    uint64_t failure_units,total_units;
    uint32_t *table;
} Ctx;

static unsigned parity(uint64_t a,uint64_t b){return (unsigned)__builtin_parityll(a&b);}
static int basis(uint64_t piv[64],const uint64_t *rows,unsigned n){
    for(unsigned i=0;i<n;i++){
        uint64_t v=rows[i];
        while(v){unsigned p=63u-(unsigned)__builtin_clzll(v);if(!piv[p]){piv[p]=v;break;}v^=piv[p];}
        if(!v)return 0;
    }
    return 1;
}
static uint32_t packed(unsigned w,unsigned a,unsigned b,unsigned c,unsigned d){return (w<<24)|a|(b<<6)|(c<<12)|(d<<18);}
static uint64_t unpack(uint32_t p){uint64_t out=0;unsigned w=p>>24;for(unsigned i=0;i<w;i++)out|=UINT64_C(1)<<((p>>(6*i))&63u);return out;}
static void insert(Entry *a,size_t *n,uint64_t key,uint32_t p){a[*n]=(Entry){key,p};(*n)++;}
static size_t generate(Entry *a,const uint64_t col[64]){
    size_t n=0;insert(a,&n,0,packed(0,0,0,0,0));
    for(unsigned i=0;i<64;i++)insert(a,&n,col[i],packed(1,i,0,0,0));
    for(unsigned i=0;i<64;i++)for(unsigned j=i+1;j<64;j++)insert(a,&n,col[i]^col[j],packed(2,i,j,0,0));
    for(unsigned i=0;i<64;i++)for(unsigned j=i+1;j<64;j++)for(unsigned k=j+1;k<64;k++)insert(a,&n,col[i]^col[j]^col[k],packed(3,i,j,k,0));
    for(unsigned i=0;i<64;i++)for(unsigned j=i+1;j<64;j++)for(unsigned k=j+1;k<64;k++)for(unsigned l=k+1;l<64;l++)insert(a,&n,col[i]^col[j]^col[k]^col[l],packed(4,i,j,k,l));
    return n;
}
static Entry *stable_sort(Entry *a,Entry *b,size_t n,unsigned bits){
    size_t offsets[RADIX];
    for(unsigned shift=0;shift<bits;shift+=RADIX_BITS){
        memset(offsets,0,sizeof offsets);for(size_t i=0;i<n;i++)offsets[(a[i].key>>shift)&RADIX_MASK]++;
        size_t prev=0;for(unsigned j=0;j<RADIX;j++){size_t count=offsets[j];offsets[j]=prev;prev+=count;}
        for(size_t i=0;i<n;i++){unsigned digit=(unsigned)((a[i].key>>shift)&RADIX_MASK);b[offsets[digit]++]=a[i];}
        Entry *tmp=a;a=b;b=tmp;
    }
    return a;
}
unsigned zml32_abi(void){return ABI;}
void zml32_free(Ctx *c){if(c){free(c->table);free(c);}}
size_t zml32_retained_table_bytes(const Ctx *c){return c?c->entries*sizeof(uint32_t):0;}
size_t zml32_context_bytes(const Ctx *c){return c?sizeof(*c)+c->entries*sizeof(uint32_t):0;}
size_t zml32_patterns(const Ctx *c){return c?PATTERNS:0;}
size_t zml32_syndromes(const Ctx *c){return c?c->syndromes:0;}
size_t zml32_classes(const Ctx *c){return c?c->classes:0;}
uint64_t zml32_failure_units(const Ctx *c){return c?c->failure_units:0;}
uint64_t zml32_total_units(const Ctx *c){return c?c->total_units:0;}
/* Retained table + both temporary stable-radix buffers, excludes allocator/stack. */
size_t zml32_setup_heap_payload_bytes(const Ctx *c){return c?sizeof(*c)+c->entries*sizeof(uint32_t)+2*PATTERNS*sizeof(Entry):0;}
Ctx *zml32_create(const uint64_t *sx,unsigned nchecks,const uint64_t *lx,unsigned k){
    if(!sx||!lx||nchecks<1||nchecks>20||k<1||k>16)return NULL;
    uint64_t piv[64]={0};if(!basis(piv,sx,nchecks)||!basis(piv,lx,k))return NULL;
    Ctx *ctx=calloc(1,sizeof(Ctx));if(!ctx)return NULL;ctx->nchecks=nchecks;ctx->k=k;ctx->entries=(size_t)1u<<nchecks;
    ctx->table=malloc(ctx->entries*sizeof(uint32_t));Entry *a=malloc(PATTERNS*sizeof(Entry)),*b=malloc(PATTERNS*sizeof(Entry));
    if(!ctx->table||!a||!b){free(a);free(b);zml32_free(ctx);return NULL;}
    for(size_t i=0;i<ctx->entries;i++)ctx->table[i]=MISSING;
    uint64_t cols[64]={0};for(unsigned q=0;q<64;q++){
        uint64_t bit=UINT64_C(1)<<q;for(unsigned j=0;j<k;j++)cols[q]|=(uint64_t)parity(lx[j],bit)<<j;
        for(unsigned j=0;j<nchecks;j++)cols[q]|=(uint64_t)parity(sx[j],bit)<<(k+j);
    }
    size_t n=generate(a,cols);if(n!=PATTERNS){free(a);free(b);zml32_free(ctx);return NULL;}
    Entry *entries=stable_sort(a,b,n,k+nchecks);uint64_t weights[5];weights[4]=1;for(int w=3;w>=0;w--)weights[w]=9999u*weights[w+1];
    size_t i=0;uint64_t winning=0;
    while(i<n){
        uint64_t syn=entries[i].key>>k,best=0;uint32_t rep=MISSING;
        do{
            uint64_t key=entries[i].key,mass=0;uint32_t first=entries[i].packed;
            do{mass+=weights[entries[i].packed>>24];i++;}while(i<n&&entries[i].key==key);
            ctx->classes++;ctx->total_units+=mass;
            /* Sorted keys give lowest logical character on equal mass. Stable
             * sort preserves first physical representative of that character. */
            if(mass>best){best=mass;rep=first;}
        }while(i<n&&(entries[i].key>>k)==syn);
        if(syn>=ctx->entries||rep==MISSING){free(a);free(b);zml32_free(ctx);return NULL;}
        /* Independently replay the full measured syndrome of each winner. */
        uint64_t mask=unpack(rep),check=0;for(unsigned j=0;j<nchecks;j++)check|=(uint64_t)parity(mask,sx[j])<<j;
        if(check!=syn){free(a);free(b);zml32_free(ctx);return NULL;}
        ctx->table[syn]=rep;ctx->syndromes++;winning+=best;
    }
    ctx->failure_units=ctx->total_units-winning;free(a);free(b);return ctx;
}
int zml32_query(const Ctx *c,uint64_t syn,uint64_t *out){
    if(!c||!out||syn>=c->entries)return -1;
    uint32_t p=c->table[syn];*out=p==MISSING?0:unpack(p);return p==MISSING?0:1;
}
int zml32_query_many(const Ctx *c,const uint64_t *syn,uint64_t *out,unsigned char *valid,size_t n){
    if(!c||(!syn&&n)||(!out&&n)||(!valid&&n)||n>MAX_BATCH)return -1;
    for(size_t i=0;i<n;i++)if(syn[i]>=c->entries)return -1;
    for(size_t i=0;i<n;i++){uint32_t p=c->table[syn[i]];valid[i]=(unsigned char)(p!=MISSING);out[i]=p==MISSING?0:unpack(p);}return 0;
}
int zml32_copy_table(const Ctx *c,uint64_t *out,size_t n){if(!c||!out||n!=c->entries)return -1;for(size_t i=0;i<n;i++)out[i]=c->table[i]==MISSING?UINT64_MAX:unpack(c->table[i]);return 0;}
