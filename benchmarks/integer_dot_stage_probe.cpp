// Diagnostic only: a GMP integer loop with decimal parsing but no tensor
// layer, used to explain the main benchmark. Never load untrusted inputs.
// This does not reproduce the API's admission/canonical checks.
#include <cstddef>
#include <gmpxx.h>

extern "C" int probe_decimal_mpz_dot(const char* const* a,const char* const* b,
                                     size_t n,char* out,size_t cap) {
    if(!a || !b || !out || !n || n>100000 || !cap) return 1;
    try {
        mpz_class x,y,sum;
        for(size_t i=0;i<n;++i) {
            if(!a[i] || !b[i] || mpz_set_str(x.get_mpz_t(),a[i],10) ||
               mpz_set_str(y.get_mpz_t(),b[i],10)) return 1;
            mpz_addmul(sum.get_mpz_t(),x.get_mpz_t(),y.get_mpz_t());
        }
        // GMP may overestimate sizeinbase by one for base ten.
        if(mpz_sizeinbase(sum.get_mpz_t(),10)+2>cap) return 1;
        mpz_get_str(out,10,sum.get_mpz_t());
        return 0;
    } catch(...) {
        return 1;
    }
}
