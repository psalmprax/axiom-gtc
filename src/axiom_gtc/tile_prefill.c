/* Included only by the optional generator in tile_prefill.py. */
#include "byte_step.c"
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))

/* GENERATED_PROJECTIONS */
typedef void (*project_tile)(const void *,const float *,float *,int,int);

static SIMD256 void attend(const float *query,float *a,const float *keys,
                            const float *values,float *p,int pos,int d) {
    const int size=d/4;
    const float scale=1.f/sqrtf((float)size);
    for(int h=0;h<d;h+=size) {
        float peak=-INFINITY,total=0;
        for(int t=0;t<=pos;++t) {
            float dot=0;
            for(int j=0;j<size;++j) dot+=query[h+j]*keys[t*d+h+j];
            p[t]=dot*scale;
            if(p[t]>peak) peak=p[t];
        }
        for(int t=0;t<=pos;++t) {p[t]=expf(p[t]-peak);total+=p[t];}
        const float inv=1.f/total;
        for(int j=0;j<size;++j) a[h+j]=0.f;
        for(int t=0;t<=pos;++t) {
            const float wt=p[t]*inv;
            for(int j=0;j<size;++j) a[h+j]+=wt*values[t*d+h+j];
        }
    }
}

static SIMD256 void tile(const void *const *w,int d,int n,int layers,
                         int pos,int b,const uint8_t *tokens,float *kv,float *out,
                         float *work,project_tile mat,project_tile add) {
    float *x=work,*z=x+b*d,*q=z+b*d,*a=q+3*b*d,*u=a+b*d,*p=u+2*b*d;
    for(int t=0;t<b;t++) for(int j=0;j<d;j++)
        x[t*d+j]=read_weight(w[0],4,tokens[t]*d+j)+read_weight(w[1],4,(pos+t)*d+j);
    for(int layer=0;layer<layers;++layer) {
        const void *const *block=w+3+4*layer;
        float *keys=kv+2*layer*n*d,*values=keys+n*d;
        for(int t=0;t<b;++t) rms(x+t*d,z+t*d,d);
        mat(block[0],z,q,3*d,d);
        for(int t=0;t<b;++t) {
            const float *qt=q+3*t*d;
            for(int j=0;j<d;++j) {
                keys[(pos+t)*d+j]=qt[d+j];
                values[(pos+t)*d+j]=qt[2*d+j];
            }
            /* Never expose a position beyond the current token. */
            attend(qt,a+t*d,keys,values,p,pos+t,d);
        }
        if (add) add(block[1],a,x,d,d);
        else {
            mat(block[1],a,z,d,d);
            for(int j=0;j<b*d;++j) x[j]+=z[j];
        }
        for(int t=0;t<b;++t) rms(x+t*d,z+t*d,d);
        mat(block[2],z,u,2*d,d);
        for(int j=0;j<2*b*d;++j) u[j]=tanhf(u[j]);
        if (add) add(block[3],u,x,d,2*d);
        else {
            mat(block[3],u,z,d,2*d);
            for(int j=0;j<b*d;++j) x[j]+=z[j];
        }
    }
    for(int t=0;t<b;++t) rms(x+t*d,z+t*d,d);
    mat(w[2],z,out,256,d);
}

int prefill_caps(void) {
    return has_avx2() ? (has_avx512() ? 512 : 256) : 0;
}

/* Validate all indices and tile widths before mutating a session. The Python
   owner supplies arrays matching the validated decoder and an 8*peak*d+n
   workspace. All slices start at the caller's current decode position. */
static int execute_tiles(const void *const *w,int d,int n,int layers,int pos,
            const uint8_t *tokens,int len,const uint8_t *sizes,int count,
            int bits,float *kv,float *out,float *work,int capacity,
            const void *const *packed,project_tile *mat,project_tile *add) {
    if(!w||!tokens||!sizes||!kv||!out||!work||d<64||d>2048||d%64||
       n<2||n>4096||layers<1||layers>24||pos<0||pos>=n||len<1||len>n-pos||
       count<1||count>len||(bits!=256&&bits!=512)||bits>prefill_caps()) return -1;
    for(int j=0;j<3+4*layers;j++) if(!w[j]||!packed[j]) return -1;
    int total=0;
    for(int i=0;i<count;i++) {
        int b=sizes[i];
        if(b<1||b>12||capacity<8*b*d+n) return -1;
        total+=b;
    }
    if(total!=len) return -1;
    int offset=0;
    for(int i=0;i<count;i++) {
        int b=sizes[i];
        if(b==1)
            forward(w,4,d,n,layers,pos+offset,tokens[offset],kv,out+256*offset,work,has_avx512());
        else
            tile(packed,d,n,layers,pos+offset,b,tokens+offset,kv,out+256*offset,
                 work,mat[b],add ? add[b] : NULL);
        offset+=b;
    }
    return 0;
}

int prefill(const void *const *w,int d,int n,int layers,int pos,
            const uint8_t *tokens,int len,const uint8_t *sizes,int count,
            int bits,float *kv,float *out,float *work,int capacity) {
    project_tile narrow[]={NULL,NULL,p256_2,p256_3,p256_4,p256_5,p256_6,p256_7,p256_8,p256_9,p256_10,p256_11,p256_12};
    project_tile wide[]={NULL,NULL,p512_2,p512_3,p512_4,p512_5,p512_6,p512_7,p512_8,p512_9,p512_10,p512_11,p512_12};
    project_tile *ops=bits==512 ? wide : narrow;
    return execute_tiles(w,d,n,layers,pos,tokens,len,sizes,count,bits,kv,out,work,capacity,w,ops,NULL);
}
#else
int prefill_caps(void) { return 0; }
#endif
