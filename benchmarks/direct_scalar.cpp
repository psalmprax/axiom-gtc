// Independent GMP/FLINT dense-output baselines, not production ABI.
#include <gmpxx.h>
#include <cstddef>
#include <cstdint>
#ifdef WITH_FLINT
#include <flint/fmpz.h>
#endif
namespace {
#ifdef WITH_FLINT
struct Flint { fmpz_t x;Flint(){fmpz_init(x);}~Flint(){fmpz_clear(x);} };
#endif
void load(mpz_class& v,const uint8_t* p,size_t n){
    mpz_import(v.get_mpz_t(),n-1,-1,1,0,0,p+1);
    if(p[0])mpz_neg(v.get_mpz_t(),v.get_mpz_t());
}
}
extern "C" int baseline_mul(const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    int backend,uint8_t* out,size_t cap,size_t* written){
    if(!a||!b||!an||!bn||!out||!written)return 1;
    *written=0;
    try{
        mpz_class x,y,z;load(x,a,an);load(y,b,bn);
        if(backend==0)mpz_mul(z.get_mpz_t(),x.get_mpz_t(),y.get_mpz_t());
#ifdef WITH_FLINT
        else if(backend==1){
            Flint u,v,w;
            fmpz_set_mpz(u.x,x.get_mpz_t());fmpz_set_mpz(v.x,y.get_mpz_t());
            fmpz_mul(w.x,u.x,v.x);fmpz_get_mpz(z.get_mpz_t(),w.x);
        }
#endif
        else return 2;
        size_t bytes=z==0?0:(mpz_sizeinbase(z.get_mpz_t(),2)+7)/8;
        if(bytes+1>cap)return 1;
        out[0]=z<0;
        if(bytes)mpz_export(out+1,nullptr,-1,1,0,0,z.get_mpz_t());
        *written=bytes+1;return 0;
    }catch(...){return 1;}
}
extern "C" int baseline_has_flint(){
#ifdef WITH_FLINT
    return 1;
#else
    return 0;
#endif
}
