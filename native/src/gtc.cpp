#include "gtc.h"
#include <gmpxx.h>
#include <algorithm>
#include <cassert>
#include <array>
#include <cstdlib>
#include <limits>
#include <map>
#include <functional>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <type_traits>
#include <memory>
#include <future>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <exception>
#include <utility>
namespace {
constexpr size_t entries=100000, rank_limit=16, bits=4096, token_limit=2500;
constexpr uint64_t work_limit=10000000;
constexpr size_t candidate_ceiling=2000000,state_ceiling=100000;
// Largest prepared CSR chain batch. Every fixed-size batch kernel array is
// either sized from this constant (scalar and masked-tail kernels) or its
// lane count is static_asserted against it (fixed-width and int32 kernels),
// so raising it cannot silently overrun a stack array.
constexpr size_t max_batch_lanes=128;
thread_local size_t candidate_limit=candidate_ceiling,state_limit=state_ceiling;
constexpr size_t output_ceiling=64U*1024U*1024U;
thread_local size_t output_limit=output_ceiling;
constexpr size_t input_ceiling=64U*1024U*1024U;
thread_local size_t input_limit=input_ceiling;
thread_local size_t input_remaining=input_ceiling;
struct InputBudgetExceeded {};
struct InputScope {
    size_t previous=input_remaining;
    InputScope() { input_remaining=input_limit; }
    ~InputScope() { input_remaining=previous; }
};
struct OutputBudgetExceeded {};
void check_output(size_t current,size_t additional) {
    if(current>output_limit || additional>output_limit-current) throw OutputBudgetExceeded{};
}
void append_output(std::string& target,const std::string& part) {
    check_output(target.size(),part.size()); target+=part;
}
void append_output(std::string& target,char part) {
    check_output(target.size(),1); target+=part;
}
using Shape=std::vector<size_t>;
using Rational=mpq_class;
void require(bool ok) { if (!ok) throw std::invalid_argument("invalid input or budget"); }
Shape copy_shape(const size_t* p, size_t n) {
    require(n<=rank_limit && (n==0 || p));
    return n ? Shape(p,p+n) : Shape{};
}
size_t size_of(const Shape& s) {
    require(s.size()<=rank_limit);
    size_t n=1;
    for (auto d:s) { require(d>0 && d<=entries && n<=entries/d); n*=d; }
    return n;
}
void bound(const Rational& x) {
    require(mpz_sizeinbase(x.get_num_mpz_t(),2)<=bits && mpz_sizeinbase(x.get_den_mpz_t(),2)<=bits);
}
bool decimal(const std::string& s, bool negative) {
    size_t i=negative && !s.empty() && s[0]=='-' ? 1:0;
    if (i==s.size()) return false;
    for (;i<s.size();++i) if(s[i]<'0'||s[i]>'9') return false;
    return true;
}
size_t coefficient_length(const char* p) {
    require(p!=nullptr);
    const size_t n=strnlen(p,token_limit+1);
    require(n>0 && n<=token_limit);
    if(n+1>input_remaining) throw InputBudgetExceeded{};
    input_remaining-=n+1;
    return n;
}
Rational parse(const char* p) {
    const size_t n=coefficient_length(p);
    std::string s(p,n); auto sep=s.find('/');
    auto ns=s.substr(0,sep); auto ds=sep==std::string::npos ? std::string("1"):s.substr(sep+1);
    require(decimal(ns,true)&&decimal(ds,false));
    mpz_class a(ns,10),b(ds,10);
    require(b>0 && mpz_sizeinbase(a.get_mpz_t(),2)<=bits && mpz_sizeinbase(b.get_mpz_t(),2)<=bits);
    Rational q(a,b); q.canonicalize(); bound(q); return q;
}
mpz_class parse_integer(const char* p) {
    const size_t n=coefficient_length(p);
    std::string s(p,n); require(decimal(s,true));
    mpz_class z(s,10); require(mpz_sizeinbase(z.get_mpz_t(),2)<=bits); return z;
}
void publish(const std::string& value,char** out) {
    check_output(0,value.size());
    auto* p=static_cast<char*>(std::malloc(value.size()+1));
    if(!p) throw std::bad_alloc();
    std::memcpy(p,value.c_str(),value.size()+1); *out=p;
}
struct PlannerBudgetExceeded {};
template<class F> int guard(F f) {
    InputScope scope;
    try { f(); return 0; } catch(const std::invalid_argument&) {return 1;} catch(const PlannerBudgetExceeded&) {return 3;} catch(const OutputBudgetExceeded&) {return 4;} catch(const InputBudgetExceeded&) {return 5;} catch(...) {return 2;}
}
template<class F> int string_result(char** out,F f) {
    if(!out) return 1;
    *out=nullptr; return guard([&]{publish(f(),out);});
}
void prime(uint32_t p) {
    require(p>=2 && p<=2147483647U);
    if(p==2) return;
    require(p%2!=0);
    for(uint32_t i=3;i<=p/i;i+=2) require(p%i!=0);
}
int64_t valuation_of(const Rational& q,uint32_t p) {
    require(q!=0);
    mpz_class factor(p),rest;
    const auto a=mpz_remove(rest.get_mpz_t(),q.get_num_mpz_t(),factor.get_mpz_t());
    const auto b=mpz_remove(rest.get_mpz_t(),q.get_den_mpz_t(),factor.get_mpz_t());
    return static_cast<int64_t>(a)-static_cast<int64_t>(b);
}
std::pair<mpz_class,mpz_class> crt_values(const char*const* av,const char*const* pv,size_t n) {
    require(n>0&&n<=128&&av&&pv);
    mpz_class x=0,m=1;
    for(size_t i=0;i<n;++i) {
        auto a=parse_integer(av[i]),p=parse_integer(pv[i]); mpz_class inv,t;
        require(p>1&&mpz_invert(inv.get_mpz_t(),m.get_mpz_t(),p.get_mpz_t())!=0);
        t=(a-x)*inv; mpz_mod(t.get_mpz_t(),t.get_mpz_t(),p.get_mpz_t());
        x+=m*t; m*=p; require(mpz_sizeinbase(m.get_mpz_t(),2)<=bits);
    }
    return {x,m};
}
uint64_t mod_power(uint64_t a,uint32_t n,uint32_t p) {
    uint64_t r=1;
    for(;n;n>>=1,a=a*a%p) if(n&1U) r=r*a%p;
    return r;
}
Shape free_axes(const Shape& s,const Shape& ax) {
    Shape f; std::vector<bool> used(s.size());
    for (auto a:ax) { require(a<s.size()&&!used[a]); used[a]=true; }
    for(size_t i=0;i<s.size();++i) if(!used[i]) f.push_back(i);
    return f;
}
Shape decode(size_t n,const Shape& s) {
    Shape r(s.size()); for(size_t i=s.size();i>0;--i) {r[i-1]=n%s[i-1];n/=s[i-1];} return r;
}
size_t offset(const Shape& ix,const Shape& s) {
    size_t n=0; for(size_t i=0;i<s.size();++i) n=n*s[i]+ix[i]; return n;
}
}
extern "C" uint32_t gtc_abi_version(void) {return 10;}
extern "C" size_t gtc_exchange_candidate_limit(size_t limit) {
    if(limit==0 || limit>candidate_ceiling) return 0;
    const size_t previous=candidate_limit; candidate_limit=limit; return previous;
}
extern "C" size_t gtc_exchange_state_limit(size_t limit) {
    if(limit==0 || limit>state_ceiling) return 0;
    const size_t previous=state_limit; state_limit=limit; return previous;
}
extern "C" size_t gtc_exchange_input_limit(size_t limit) {
    if(limit==0 || limit>input_ceiling) return 0;
    const size_t previous=input_limit; input_limit=limit; return previous;
}
extern "C" size_t gtc_exchange_output_limit(size_t limit) {
    if(limit==0 || limit>output_ceiling) return 0;
    const size_t previous=output_limit; output_limit=limit; return previous;
}
extern "C" void gtc_free(char* p) {std::free(p);}
namespace {
uint32_t projected_index(const uint8_t* p, bool narrow) {
    uint32_t v=uint32_t(p[0]) | (uint32_t(p[1]) << 8);
    if(!narrow) v |= (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    return v;
}
template<bool Compact>
int projected_terms(const uint8_t* p,size_t bytes,const int64_t* a,size_t an,
                    const int64_t* b,size_t bn,int64_t* out,size_t n) {
    constexpr size_t width=Compact?2:4, stride=2*width+4;
    for(size_t offset=0;offset<bytes;offset+=stride) {
        const auto i=projected_index(p+offset,Compact);
        const auto j=projected_index(p+offset+width,Compact);
        const auto k=projected_index(p+offset+2*width,false);
        if(i>=an || j>=bn || k>=n) return 1;
        int64_t product, sum;
        if(__builtin_mul_overflow(a[i],b[j],&product) ||
           __builtin_add_overflow(out[k],product,&sum)) return 6;
        out[k]=sum;
    }
    return 0;
}
}
extern "C" int gtc_projected_terms_i64(const uint8_t* p,size_t bytes,int compact,
                                       const int64_t* a,size_t an,const int64_t* b,size_t bn,
                                       int64_t* out,size_t n) {
    if((compact!=0 && compact!=1) || bytes>16000000 || bytes%(compact?8:12) ||
       an>entries || bn>entries || n>entries ||
       (bytes && (!p || !an || !bn || !n)) || (an && !a) || (bn && !b) || (n && !out))
        return 1;
    if((an+bn)*sizeof(int64_t)>input_limit) return 5;
    if(n*sizeof(int64_t)>output_limit) return 4;
    if(n) std::fill_n(out,n,0);
    return compact?projected_terms<true>(p,bytes,a,an,b,bn,out,n)
                  :projected_terms<false>(p,bytes,a,an,b,bn,out,n);
}
namespace {
void import_dot_magnitude(mpz_class& v,const uint8_t* p,size_t width) {
#if !defined(GTC_PORTABLE_DOT_IMPORT) && defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && GMP_NAIL_BITS == 0 && __GNU_MP_VERSION >= 6
            // GMP limbs and the payload have the same least-significant-first
            // byte layout. Only the partial high limb needs zero filling.
            const size_t limb_bytes=sizeof(mp_limb_t);
            size_t count=(width+limb_bytes-1)/limb_bytes;
            mp_limb_t* limbs=mpz_limbs_write(v.get_mpz_t(),static_cast<mp_size_t>(count));
            limbs[count-1]=0;
            std::memcpy(limbs,p,width);
            while(count && limbs[count-1]==0) --count;
            mpz_limbs_finish(v.get_mpz_t(),static_cast<mp_size_t>(count));
#else
            const size_t word=width%sizeof(mp_limb_t)==0 ? sizeof(mp_limb_t) : 1;
            mpz_import(v.get_mpz_t(),width/word,-1,word,-1,0,p);
#endif
}
void prove_dot_bound(const mpz_class& a,const mpz_class& b,size_t n) {
    // Exact admission is unchanged. The cheap sufficient bound avoids a
    // redundant big multiplication away from the boundary.
    if(a==0 || b==0) return;
    size_t extra=0;
    for(size_t k=n-1;k;k>>=1) ++extra;
    if(mpz_sizeinbase(a.get_mpz_t(),2)+mpz_sizeinbase(b.get_mpz_t(),2)+extra<=bits) return;
    mpz_class sum;
    mpz_mul(sum.get_mpz_t(),a.get_mpz_t(),b.get_mpz_t());
    mpz_mul_ui(sum.get_mpz_t(),sum.get_mpz_t(),static_cast<unsigned long>(n));
    require(mpz_sizeinbase(sum.get_mpz_t(),2)<=bits);
}
void publish_dot(const mpz_class& result,uint8_t* out,size_t cap,size_t* written) {
    const size_t size=1+(result==0?0:(mpz_sizeinbase(result.get_mpz_t(),2)+7)/8);
    check_output(0,size);
    if(size>cap) throw OutputBudgetExceeded{};
    out[0]=result<0 ? 1 : 0;
    if(size>1) {
#if !defined(GTC_PORTABLE_DOT_IMPORT) && defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && GMP_NAIL_BITS == 0 && __GNU_MP_VERSION >= 6
        std::memcpy(out+1,mpz_limbs_read(result.get_mpz_t()),size-1);
#else
        mpz_export(out+1,nullptr,-1,1,0,0,result.get_mpz_t());
#endif
    }
    *written=size;
}
void dot_term(mpz_class& result,const mpz_class& x,const mpz_class& y,bool negative) {
    if(negative)
        mpz_submul(result.get_mpz_t(),x.get_mpz_t(),y.get_mpz_t());
    else
        mpz_addmul(result.get_mpz_t(),x.get_mpz_t(),y.get_mpz_t());
}

struct CompactDotCursor {
    const uint8_t* data;
    size_t size,width,n,nz,offset,seen=0,index=0,len=0;
    const uint8_t* value=nullptr;
    bool negative=false, maximum_seen=false;

    CompactDotCursor(const uint8_t* p,size_t bytes,size_t w,size_t count,size_t nz_count)
        :data(p),size(bytes),width(w),n(count),nz(nz_count),offset(w) {
        require(data && width && width<=(bits+7)/8 && size>=width && nz<=n);
        if(nz==0) {
            require(width==1 && data[0]==0);
            maximum_seen=true;
        } else {
            require(data[width-1]!=0);
        }
    }

    void advance() {
        if(seen==nz) {
            require(offset==size && maximum_seen);
            index=n;
            return;
        }
        const bool dense=nz==n;
        const size_t header=dense?2:6;
        require(size-offset>=header);
        const uint8_t* p=data+offset;
        const size_t next=dense?seen:projected_index(p,false);
        require(next<n && (seen==0 || next>index));
        const uint32_t tag=projected_index(p+header-2,true);
        len=tag&32767;
        negative=(tag&32768)!=0;
        offset+=header;
        require(len && len<=width && len<=size-offset);
        value=data+offset;
        require(value[len-1]!=0);
        if(len==width) {
            size_t k=len;
            // Both are unsigned little-endian magnitudes of equal byte width.
            while(k && value[k-1]==data[k-1]) --k;
            if(k) require(value[k-1]<data[k-1]);
            else maximum_seen=true;
        }
        offset+=len;
        index=next;
        ++seen;
    }
};
}
extern "C" int gtc_dot_binary(const uint8_t* a,size_t an,size_t aw,
                             const uint8_t* b,size_t bn,size_t bw,size_t n,
                             uint64_t work,uint8_t* out,size_t cap,size_t* written) {
    if(!written) return 1;
    *written=0;
    return guard([&]{
        require(a && b && out && n && n<=entries && n<=work && work<=work_limit &&
                aw && aw<=(bits+7)/8 && bw && bw<=(bits+7)/8);
        require(an==aw+n*(aw+1) && bn==bw+n*(bw+1));
        if(an+bn>input_remaining) throw InputBudgetExceeded{};
        // A singleton's validated maxima are its operands. Multiply once,
        // then check the exact product bound before publishing anything.
        if(n==1) {
            require(a[2*aw]<=1 && b[2*bw]<=1 &&
                    std::memcmp(a,a+aw,aw)==0 && std::memcmp(b,b+bw,bw)==0);
            mpz_class x,y,result;
            import_dot_magnitude(x,a,aw);
            import_dot_magnitude(y,b,bw);
            require((x!=0 || a[2*aw]==0) && (y!=0 || b[2*bw]==0));
            mpz_mul(result.get_mpz_t(),x.get_mpz_t(),y.get_mpz_t());
            require(mpz_sizeinbase(result.get_mpz_t(),2)<=bits);
            if(a[2*aw]!=b[2*bw]) mpz_neg(result.get_mpz_t(),result.get_mpz_t());
            publish_dot(result,out,cap,written);
            return;
        }
        mpz_class max_a,max_b,x,y,result;

        import_dot_magnitude(max_a,a,aw);
        import_dot_magnitude(max_b,b,bw);
        prove_dot_bound(max_a,max_b,n);
        const uint8_t* ap=a+aw;
        const uint8_t* bp=b+bw;
        const uint8_t* sign_a=ap+n*aw;
        const uint8_t* sign_b=bp+n*bw;
        bool maximum_a_seen=false, maximum_b_seen=false;
        for(size_t i=0;i<n;++i,ap+=aw,bp+=bw) {
            require(sign_a[i]<=1 && sign_b[i]<=1);
            import_dot_magnitude(x,ap,aw);
            import_dot_magnitude(y,bp,bw);
            const int ca=mpz_cmp(x.get_mpz_t(),max_a.get_mpz_t());
            const int cb=mpz_cmp(y.get_mpz_t(),max_b.get_mpz_t());
            require(ca<=0 && cb<=0 && (x!=0 || sign_a[i]==0) && (y!=0 || sign_b[i]==0));
            maximum_a_seen |= ca==0;
            maximum_b_seen |= cb==0;
            dot_term(result,x,y,sign_a[i]!=sign_b[i]);
        }
        require(maximum_a_seen && maximum_b_seen);
        publish_dot(result,out,cap,written);
    });
}
extern "C" int gtc_dot_compact(const uint8_t* a,size_t an,size_t aw,size_t anz,
                              const uint8_t* b,size_t bn,size_t bw,size_t bnz,size_t n,
                              uint64_t work,uint8_t* out,size_t cap,size_t* written) {
    if(!written) return 1;
    *written=0;
    return guard([&]{
        require(out && n && n<=entries && n<=work && work<=work_limit);
        if(an>input_remaining || bn>input_remaining-an) throw InputBudgetExceeded{};
        CompactDotCursor l(a,an,aw,n,anz),r(b,bn,bw,n,bnz);
        mpz_class x,y,result;
        if(n!=1) {
            import_dot_magnitude(x,a,aw);
            import_dot_magnitude(y,b,bw);
            prove_dot_bound(x,y,n);
        }
        l.advance();
        r.advance();
        while(l.index<n || r.index<n) {
            if(l.index<r.index) l.advance();
            else if(r.index<l.index) r.advance();
            else {
                import_dot_magnitude(x,l.value,l.len);
                import_dot_magnitude(y,r.value,r.len);
                dot_term(result,x,y,l.negative!=r.negative);
                l.advance();
                r.advance();
            }
        }
        if(n==1) require(mpz_sizeinbase(result.get_mpz_t(),2)<=bits);
        publish_dot(result,out,cap,written);
    });
}
// Independent, opt-in scalar API. Sign byte + minimal LE magnitude (zero
// is a single zero byte). Caller-provided bit and transport budgets apply.
// GMP selects its multiplication algorithm; no new asymptotic claim.
template<bool Sparse,bool Signed=false,bool Convolution=false>
static int scalar_mul_impl(const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
                                size_t max_bits,uint8_t* out,size_t cap,size_t* written) {
    if(!written) return 1;
    *written=0;
    return guard([&]{
        constexpr size_t ceiling=16777216;
        require(a && b && out && an && bn && max_bits && max_bits<=ceiling);
        const size_t max_bytes=(max_bits+7)/8;
        require(an-1<=max_bytes && bn-1<=max_bytes);
        if(an>input_remaining || bn>input_remaining-an) throw InputBudgetExceeded{};
        auto valid=[](const uint8_t* p,size_t size) {
            return p[0]<=1 && (size==1 ? p[0]==0 : p[size-1]!=0);
        };
        require(valid(a,an) && valid(b,bn));
        auto magnitude_bits=[](const uint8_t* p,size_t size) {
            if(size==1) return size_t(0);
            const size_t top=sizeof(unsigned)*8-__builtin_clz(static_cast<unsigned>(p[size-1]));
            return (size-2)*8+top;
        };
        const size_t ab=magnitude_bits(a,an),bb=magnitude_bits(b,bn);
        require(ab<=max_bits && bb<=max_bits);
        if(!ab || !bb) {
            check_output(0,1);
            if(!cap) throw OutputBudgetExceeded{};
            out[0]=0; *written=1; return;
        }
        // A nonzero product has ab+bb-1 or ab+bb bits. Reject only
        // definitely excessive sizes before allocating GMP objects.
        require(ab+bb-1<=max_bits);
        const size_t min_output=1+(ab+bb-1+7)/8;
        check_output(0,min_output);
        if(min_output>cap) throw OutputBudgetExceeded{};
#if defined(__SIZEOF_INT128__)
        if(ab<=64 && bb<=64) {
            auto load=[](const uint8_t* p,size_t size) {
                uint64_t value=0;
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
                std::memcpy(&value,p+1,size-1);
#else
                for(size_t i=size;i>1;--i) value=(value<<8)|p[i-1];
#endif
                return value;
            };
            const __uint128_t product=__uint128_t(load(a,an))*load(b,bn);
            const uint64_t high=static_cast<uint64_t>(product>>64),low=static_cast<uint64_t>(product);
            // Nonzero inputs guarantee that either high or low is nonzero.
            const size_t actual_bits=high ? 128-__builtin_clzll(high) : 64-__builtin_clzll(low);
            const size_t bytes=(actual_bits+7)/8;
            require(actual_bits<=max_bits);
            check_output(0,bytes+1);
            if(bytes+1>cap) throw OutputBudgetExceeded{};
            out[0]=a[0]!=b[0];
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            std::memcpy(out+1,&product,bytes);
#else
            auto v=product;
            for(size_t i=0;i<bytes;++i,v>>=8) out[i+1]=static_cast<uint8_t>(v);
#endif
            *written=bytes+1; return;
        }
#endif
#if !defined(GTC_PORTABLE_DOT_IMPORT) && defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && GMP_NAIL_BITS == 0
        // Fixed-size aligned scratch: canonical, nonzero inputs guarantee
        // nonzero top limbs. GMP's mpn API selects its tuned algorithms.
        constexpr size_t stack_limbs=8;
        constexpr size_t limb_bytes=sizeof(mp_limb_t);
        const size_t na=(an-1+limb_bytes-1)/limb_bytes;
        const size_t nb=(bn-1+limb_bytes-1)/limb_bytes;
        if(na<=stack_limbs && nb<=stack_limbs) {
            mp_limb_t x[stack_limbs],y[stack_limbs],z[2*stack_limbs];
            x[na-1]=0; y[nb-1]=0;
            std::memcpy(x,a+1,an-1); std::memcpy(y,b+1,bn-1);
            if(na==nb && an==bn && std::memcmp(a+1,b+1,an-1)==0)
                mpn_sqr(z,x,static_cast<mp_size_t>(na));
            else if(na>=nb)
                mpn_mul(z,x,static_cast<mp_size_t>(na),y,static_cast<mp_size_t>(nb));
            else
                mpn_mul(z,y,static_cast<mp_size_t>(nb),x,static_cast<mp_size_t>(na));
            const size_t nz=na+nb-(z[na+nb-1]==0);
            const size_t top=sizeof(unsigned long long)*8-__builtin_clzll(static_cast<unsigned long long>(z[nz-1]));
            const size_t actual_bits=(nz-1)*GMP_NUMB_BITS+top;
            require(actual_bits<=max_bits);
            const size_t bytes=(actual_bits+7)/8;
            check_output(0,bytes+1);
            if(bytes+1>cap) throw OutputBudgetExceeded{};
            out[0]=a[0]!=b[0];
            std::memcpy(out+1,z,bytes);
            *written=bytes+1; return;
        }
#endif
        mpz_class x,y,result;
        import_dot_magnitude(x,a+1,an-1);
        if constexpr(Sparse) {
            if(std::min(ab,bb)>=4096) {
                import_dot_magnitude(y,b+1,bn-1);
                std::array<mp_bitcnt_t,16> positions{};
                const size_t limit=std::min(ab,bb)>=65536?16:std::min(ab,bb)>=16384?8:4;
                auto scan=[&](const mpz_class& v) {
                    size_t n=0;
                    mp_bitcnt_t i=mpz_scan1(v.get_mpz_t(),0);
                    while(i!=std::numeric_limits<mp_bitcnt_t>::max()) {
                        if(n==limit) return size_t(0);
                        positions[n++]=i;
                        i=mpz_scan1(v.get_mpz_t(),i+1);
                    }
                    return n;
                };
                if constexpr(Signed) {
                    struct Term {mp_bitcnt_t bit;bool subtract;};
                    std::array<Term,16> terms{},other{};
                    auto runs=[&](const mpz_class& v,auto& t,size_t bound) {
                        size_t n=0;
                        mp_bitcnt_t i=mpz_scan1(v.get_mpz_t(),0);
                        if constexpr(Convolution) {
                            // NAF: at each effective odd bit, choose -1 when
                            // the next bit is one, otherwise +1. A carry skips
                            // the remaining run of ones; +1 skips the zero gap.
                            while(i!=std::numeric_limits<mp_bitcnt_t>::max()) {
                                if(n==bound)return size_t(0);
                                const bool minus=mpz_tstbit(v.get_mpz_t(),i+1)!=0;
                                t[n++]={i,minus};
                                i=minus?mpz_scan0(v.get_mpz_t(),i+1):mpz_scan1(v.get_mpz_t(),i+2);
                            }
                            return n;
                        }
                        while(i!=std::numeric_limits<mp_bitcnt_t>::max()) {
                            const mp_bitcnt_t end=mpz_scan0(v.get_mpz_t(),i);
                            if(end-i==1) {
                                if(n==bound)return size_t(0);
                                t[n++]={i,false};
                            } else {
                                if(bound-n<2)return size_t(0);
                                t[n++]={i,true};t[n++]={end,false};
                            }
                            i=mpz_scan1(v.get_mpz_t(),end);
                        }
                        return n;
                    };
                    size_t n=runs(x,terms,limit);
                    const mpz_class* dense=&y;
                    if constexpr(Convolution) {
                        const bool consider=std::min(ab,bb)>=16384 && n>=4;
                        const size_t nx=n;
                        const size_t ny=n==1?0:runs(y,other,consider||!n?limit:n-1);
                        if(consider && ny>=4 && nx*ny<=128) {
                            // Accumulate positive and negative binary coefficients
                            // separately. Carry on a duplicate exponent is exact.
                            mpz_class positive,negative;
                            auto add_bit=[](mpz_class& v,mp_bitcnt_t bit) {
                                while(mpz_tstbit(v.get_mpz_t(),bit)) {
                                    mpz_clrbit(v.get_mpz_t(),bit++);
                                }
                                mpz_setbit(v.get_mpz_t(),bit);
                            };
                            // Reserve once: each signed sum has at most 128 terms.
                            mpz_realloc2(positive.get_mpz_t(),ab+bb+8);
                            mpz_realloc2(negative.get_mpz_t(),ab+bb+8);
                            for(size_t i=0;i<nx;++i) for(size_t j=0;j<ny;++j) {
                                auto& target=terms[i].subtract!=other[j].subtract?negative:positive;
                                add_bit(target,terms[i].bit+other[j].bit);
                            }
                            mpz_sub(result.get_mpz_t(),positive.get_mpz_t(),negative.get_mpz_t());
                            require(mpz_sizeinbase(result.get_mpz_t(),2)<=max_bits);
                            if(a[0]!=b[0]) mpz_neg(result.get_mpz_t(),result.get_mpz_t());
                            publish_dot(result,out,cap,written);
                            return;
                        }
                        if(ny && (!n || ny<n)){n=ny;terms=other;dense=&x;}
                    } else if(n!=1) {
                        const size_t m=runs(y,other,n?n-1:limit);
                        if(m){n=m;terms=other;dense=&x;}
                    }
                    if(n) {
                        // Descending signed-digit Horner evaluation. Highest term
                        // is always positive. Runs may introduce one extra high bit.
                        if(n==1) mpz_mul_2exp(result.get_mpz_t(),dense->get_mpz_t(),terms[0].bit);
                        else {
                            for(size_t j=n-1;j>0;--j) {
                                mpz_mul_2exp(result.get_mpz_t(),j==n-1?dense->get_mpz_t():result.get_mpz_t(),terms[j].bit-terms[j-1].bit);
                                if(terms[j-1].subtract)mpz_sub(result.get_mpz_t(),result.get_mpz_t(),dense->get_mpz_t());
                                else mpz_add(result.get_mpz_t(),result.get_mpz_t(),dense->get_mpz_t());
                            }
                            if(terms[0].bit)mpz_mul_2exp(result.get_mpz_t(),result.get_mpz_t(),terms[0].bit);
                        }
                    } else if(an==bn && std::memcmp(a+1,b+1,an-1)==0)
                        mpz_mul(result.get_mpz_t(),x.get_mpz_t(),x.get_mpz_t());
                    else mpz_mul(result.get_mpz_t(),x.get_mpz_t(),y.get_mpz_t());
                    require(mpz_sizeinbase(result.get_mpz_t(),2)<=max_bits);
                    if(a[0]!=b[0]) mpz_neg(result.get_mpz_t(),result.get_mpz_t());
                    publish_dot(result,out,cap,written);
                    return;
                }
                const mpz_class* dense=&y;
                size_t n=scan(x);
                if(!n){n=scan(y);dense=&x;}
                if(n) {
                    mpz_mul_2exp(result.get_mpz_t(),dense->get_mpz_t(),positions[0]);
                    mpz_class tmp;
                    for(size_t i=1;i<n;++i) {
                        mpz_mul_2exp(tmp.get_mpz_t(),dense->get_mpz_t(),positions[i]);
                        mpz_add(result.get_mpz_t(),result.get_mpz_t(),tmp.get_mpz_t());
                    }
                } else if(an==bn && std::memcmp(a+1,b+1,an-1)==0)
                    mpz_mul(result.get_mpz_t(),x.get_mpz_t(),x.get_mpz_t());
                else mpz_mul(result.get_mpz_t(),x.get_mpz_t(),y.get_mpz_t());
                require(mpz_sizeinbase(result.get_mpz_t(),2)<=max_bits);
                if(a[0]!=b[0]) mpz_neg(result.get_mpz_t(),result.get_mpz_t());
                publish_dot(result,out,cap,written);
                return;
            }
        }
        if(an==bn && std::memcmp(a+1,b+1,an-1)==0)
            mpz_mul(result.get_mpz_t(),x.get_mpz_t(),x.get_mpz_t());
        else {
            import_dot_magnitude(y,b+1,bn-1);
            mpz_mul(result.get_mpz_t(),x.get_mpz_t(),y.get_mpz_t());
        }
        require(mpz_sizeinbase(result.get_mpz_t(),2)<=max_bits);
        if(a[0]!=b[0]) mpz_neg(result.get_mpz_t(),result.get_mpz_t());
        publish_dot(result,out,cap,written);
    });
}
extern "C" int gtc_mul_integer(const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,uint8_t* out,size_t cap,size_t* written) {
    return scalar_mul_impl<false>(a,an,b,bn,max_bits,out,cap,written);
}
namespace {
struct PreparedInteger {
    mpz_class value;
    size_t bits=0,bytes=0;
};
}
extern "C" int gtc_integer_prepare(const uint8_t* data,size_t n,size_t max_bits,void** out) {
    if(!out) return 1;
    *out=nullptr;
    return guard([&]{
        require(data && n && max_bits && max_bits<=16777216 && n-1<=(max_bits+7)/8);
        if(n>input_remaining) throw InputBudgetExceeded{};
        require(data[0]<=1 && (n==1 ? data[0]==0 : data[n-1]!=0));
        auto value=std::make_unique<PreparedInteger>();
        if(n>1) {
            size_t top=0;
            for(unsigned v=data[n-1];v;v>>=1) ++top;
            value->bits=(n-2)*8+top;
            require(value->bits<=max_bits);
            import_dot_magnitude(value->value,data+1,n-1);
            if(data[0]) mpz_neg(value->value.get_mpz_t(),value->value.get_mpz_t());
        }
        value->bytes=n;
        *out=value.release();
    });
}
extern "C" void gtc_integer_free(void* value) {
    delete static_cast<PreparedInteger*>(value);
}
extern "C" int gtc_mul_prepared_integer(const void* a,const void* b,size_t max_bits,
                                         uint8_t* out,size_t cap,size_t* written) {
    if(!written) return 1;
    *written=0;
    return guard([&]{
        require(a && b && out && max_bits && max_bits<=16777216);
        const auto& x=*static_cast<const PreparedInteger*>(a);
        const auto& y=*static_cast<const PreparedInteger*>(b);
        if(x.bytes>input_remaining || y.bytes>input_remaining-x.bytes) throw InputBudgetExceeded{};
        require(x.bits<=max_bits && y.bits<=max_bits);
        if(!x.bits || !y.bits) {
            check_output(0,1);
            if(!cap) throw OutputBudgetExceeded{};
            out[0]=0; *written=1; return;
        }
        require(x.bits+y.bits-1<=max_bits);
        const size_t min_output=1+(x.bits+y.bits-1+7)/8;
        check_output(0,min_output);
        if(min_output>cap) throw OutputBudgetExceeded{};
        mpz_class result;
        mpz_mul(result.get_mpz_t(),x.value.get_mpz_t(),y.value.get_mpz_t());
        require(mpz_sizeinbase(result.get_mpz_t(),2)<=max_bits);
        publish_dot(result,out,cap,written);
    });
}
namespace {
struct ScalarTransportScope {
    size_t previous_input=input_limit,previous_output=output_limit;
    ScalarTransportScope(size_t in,size_t out) {input_limit=in;output_limit=out;}
    ~ScalarTransportScope(){input_limit=previous_input;output_limit=previous_output;}
};
bool scalar_limits_valid(size_t in,size_t out) {
    return in && in<=input_ceiling && out && out<=output_ceiling;
}
}
extern "C" int gtc_mul_integer_limited(const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written) {
    if(!written) return 1;
    *written=0;
    if(!scalar_limits_valid(max_input,max_output)) return 1;
    ScalarTransportScope scope(max_input,max_output);
    return gtc_mul_integer(a,an,b,bn,max_bits,out,cap,written);
}
extern "C" int gtc_mul_integer_sparse_limited(const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written) {
    if(!written) return 1;
    *written=0;
    if(!scalar_limits_valid(max_input,max_output)) return 1;
    ScalarTransportScope scope(max_input,max_output);
    return scalar_mul_impl<true>(a,an,b,bn,max_bits,out,cap,written);
}
extern "C" int gtc_mul_integer_signed_sparse_limited(const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written) {
    if(!written) return 1;
    *written=0;
    if(!scalar_limits_valid(max_input,max_output)) return 1;
    ScalarTransportScope scope(max_input,max_output);
    return scalar_mul_impl<true,true>(a,an,b,bn,max_bits,out,cap,written);
}
extern "C" int gtc_mul_integer_convolution_limited(const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written) {
    if(!written) return 1;
    *written=0;
    if(!scalar_limits_valid(max_input,max_output)) return 1;
    ScalarTransportScope scope(max_input,max_output);
    return scalar_mul_impl<true,true,true>(a,an,b,bn,max_bits,out,cap,written);
}
namespace {
struct PackedSignedTerm {mp_bitcnt_t bit;bool subtract;};
struct PackedSignedMagnitude {
    std::array<PackedSignedTerm,16> terms{};
    size_t count=0,width=0;
    bool negative=false;
};
PackedSignedMagnitude decode_signed_magnitude(const uint8_t* p,size_t bytes,size_t max_bits) {
    require(p && bytes>=1 && bytes<=81 && (bytes-1)%5==0 && p[0]<=1);
    PackedSignedMagnitude v;
    v.count=(bytes-1)/5;v.negative=p[0]!=0;
    if(!v.count){require(!v.negative);return v;}
    for(size_t i=0;i<v.count;++i) {
        const auto* t=p+1+5*i;
        const size_t bit=uint32_t(t[0])|(uint32_t(t[1])<<8)|(uint32_t(t[2])<<16)|(uint32_t(t[3])<<24);
        require(bit<=max_bits && t[4]<=1 && (!i || bit>=v.terms[i-1].bit+2));
        v.terms[i]={static_cast<mp_bitcnt_t>(bit),t[4]!=0};
    }
    require(!v.terms[v.count-1].subtract);
    // Non-adjacency ensures the sign of the second highest term determines
    // whether the magnitude lies above or below the leading power of two.
    v.width=v.terms[v.count-1].bit+1-(v.count>1 && v.terms[v.count-2].subtract);
    require(v.width<=max_bits);
    return v;
}
void accumulate_signed_bit(mpz_class& v,mp_bitcnt_t bit) {
    while(mpz_tstbit(v.get_mpz_t(),bit))mpz_clrbit(v.get_mpz_t(),bit++);
    mpz_setbit(v.get_mpz_t(),bit);
}
}
extern "C" int gtc_mul_signed_packed_limited(const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written) {
    if(!written)return 1;
    *written=0;
    if(!scalar_limits_valid(max_input,max_output))return 1;
    ScalarTransportScope scope(max_input,max_output);
    return guard([&]{
        require(out && max_bits && max_bits<=16777216);
        if(an>input_remaining || bn>input_remaining-an)throw InputBudgetExceeded{};
        const auto x=decode_signed_magnitude(a,an,max_bits),y=decode_signed_magnitude(b,bn,max_bits);
        if(!x.count || !y.count){check_output(0,1);if(!cap)throw OutputBudgetExceeded{};out[0]=0;*written=1;return;}
        require(x.width+y.width-1<=max_bits);
        const size_t min_output=1+(x.width+y.width-1+7)/8;
        check_output(0,min_output);if(min_output>cap)throw OutputBudgetExceeded{};
        mpz_class positive,negative;
        // Accumulators grow only to the highest used bit. Reserve positive
        // storage once; negative storage is not allocated for positive-only terms.
        mpz_realloc2(positive.get_mpz_t(),x.width+y.width+9);
        for(size_t i=0;i<x.count;++i)for(size_t j=0;j<y.count;++j) {
            auto& target=x.terms[i].subtract!=y.terms[j].subtract?negative:positive;
            accumulate_signed_bit(target,x.terms[i].bit+y.terms[j].bit);
        }
        if(negative!=0)mpz_sub(positive.get_mpz_t(),positive.get_mpz_t(),negative.get_mpz_t());
        require(mpz_sizeinbase(positive.get_mpz_t(),2)<=max_bits);
        if(x.negative!=y.negative)mpz_neg(positive.get_mpz_t(),positive.get_mpz_t());
        publish_dot(positive,out,cap,written);
    });
}
extern "C" int gtc_integer_prepare_limited(const uint8_t* data,size_t n,size_t max_bits,
    size_t max_input,void** out) {
    if(!out) return 1;
    *out=nullptr;
    if(!scalar_limits_valid(max_input,output_limit)) return 1;
    ScalarTransportScope scope(max_input,output_limit);
    return gtc_integer_prepare(data,n,max_bits,out);
}
extern "C" int gtc_mul_prepared_integer_limited(const void* a,const void* b,size_t max_bits,
    size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written) {
    if(!written) return 1;
    *written=0;
    if(!scalar_limits_valid(max_input,max_output)) return 1;
    ScalarTransportScope scope(max_input,max_output);
    return gtc_mul_prepared_integer(a,b,max_bits,out,cap,written);
}
namespace {
// Product of nonzero canonical magnitudes, balanced by input count.
void scalar_product_range(mpz_class& result,const uint8_t* const* data,
                          const size_t* sizes,size_t first,size_t last) {
#ifndef GTC_PRODUCT_SEQUENTIAL
    if(last-first>8) {
        const size_t mid=first+(last-first)/2;
        mpz_class right;
        scalar_product_range(result,data,sizes,first,mid);
        scalar_product_range(right,data,sizes,mid,last);
        mpz_mul(result.get_mpz_t(),result.get_mpz_t(),right.get_mpz_t());
        return;
    }
#endif
    mpz_class operand;
    result=1;
    for(size_t i=first;i<last;++i) {
        const auto* p=data[i];const size_t width=sizes[i]-1;
        if(width<=sizeof(unsigned long)) {
            unsigned long word=0;
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            std::memcpy(&word,p+1,width);
#else
            for(size_t j=width;j;j--) word=(word<<8)|p[j];
#endif
            if(word!=1) mpz_mul_ui(result.get_mpz_t(),result.get_mpz_t(),word);
        } else {
            import_dot_magnitude(operand,p+1,width);
            mpz_mul(result.get_mpz_t(),result.get_mpz_t(),operand.get_mpz_t());
        }
    }
}
}
namespace {
struct ProductFactor {const uint8_t* p; size_t width;};
// Weight by encoded magnitude size, retaining a count split when comparable.
void weighted_product_range(mpz_class& result,const ProductFactor* data,
                            const size_t* prefix,size_t first,size_t last,size_t workers) {
    if(last-first>8) {
        size_t mid=first+(last-first)/2;
        const size_t total=prefix[last]-prefix[first];
        const size_t left=prefix[mid]-prefix[first];
        if(left<total/4 || total-left<total/4) {
            const size_t target=prefix[first]+total/2;
            auto it=std::lower_bound(prefix+first+1,prefix+last,target);
            mid=static_cast<size_t>(it-prefix);
            if(mid==last) --mid;
            else if(mid>first+1 && target-prefix[mid-1]<prefix[mid]-target) --mid;
        }
        mpz_class right;
        const size_t a_bytes=prefix[mid]-prefix[first],b_bytes=prefix[last]-prefix[mid];
        if(workers>1 && std::min(a_bytes,b_bytes)>=16384) {
            const size_t lw=workers/2,rw=workers-lw;
            // Each subtree owns its GMP objects and only reads the inputs.
            // The future joins even during unwinding of a failed left branch.
            auto job=std::async(std::launch::async,[&]{
                weighted_product_range(right,data,prefix,mid,last,rw);
            });
            weighted_product_range(result,data,prefix,first,mid,lw);
            job.get();
        } else {
            weighted_product_range(result,data,prefix,first,mid,a_bytes>=b_bytes?workers:1);
            weighted_product_range(right,data,prefix,mid,last,a_bytes>=b_bytes?1:workers);
        }
        mpz_mul(result.get_mpz_t(),result.get_mpz_t(),right.get_mpz_t());
        return;
    }
    mpz_class operand;
    unsigned long pending=1;
    result=1;
    for(size_t i=first;i<last;++i) {
        const auto* p=data[i].p; const size_t width=data[i].width;
        if(width<=sizeof(unsigned long)) {
            unsigned long word=0,combined;
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            std::memcpy(&word,p+1,width);
#else
            for(size_t j=width;j;j--) word=(word<<8)|p[j];
#endif
            if(__builtin_mul_overflow(pending,word,&combined)) {
                mpz_mul_ui(result.get_mpz_t(),result.get_mpz_t(),pending);
                pending=word;
            } else pending=combined;
        } else {
            import_dot_magnitude(operand,p+1,width);
            mpz_mul(result.get_mpz_t(),result.get_mpz_t(),operand.get_mpz_t());
        }
    }
    if(pending!=1) mpz_mul_ui(result.get_mpz_t(),result.get_mpz_t(),pending);
}
}
static int product_integers_impl(const uint8_t* const* data,const size_t* sizes,
    size_t count,size_t max_bits,size_t max_input,size_t max_output,size_t workers,
    uint8_t* out,size_t cap,size_t* written) {
    if(!written) return 1;
    *written=0;
    if(!scalar_limits_valid(max_input,max_output) || !workers || workers>4) return 1;
    ScalarTransportScope scope(max_input,max_output);
    return guard([&]{
        require(out && count<=entries && (!count || (data && sizes)) && max_bits && max_bits<=16777216);
        size_t remaining=input_remaining, lower=1;
        size_t units=0, left_bytes=0,right_bytes=0,largest=0;
        bool zero=false,negative=false;
        // Validate every input (even after a zero) before any publication.
        for(size_t i=0;i<count;++i) {
            const size_t n=sizes[i];const auto* p=data[i];
            require(p && n && n-1<=(max_bits+7)/8);
            if(n>remaining) throw InputBudgetExceeded{};
            remaining-=n;
            require(p[0]<=1 && (n==1 ? p[0]==0 : p[n-1]!=0));
            if(n==1){zero=true;continue;}
            size_t top=0;
            for(unsigned v=p[n-1];v;v>>=1) ++top;
            const size_t width=(n-2)*8+top;
            require(width<=max_bits);
            negative^=p[0]!=0;
            if(n==2 && p[1]==1) ++units;
            else {
                largest=std::max(largest,n-1);
                (i<count/2?left_bytes:right_bytes)+=n-1;
            }
            // Saturate at max_bits+1: no overflow for the 100k-factor cap.
            if(lower<=max_bits) lower=(width-1>max_bits-lower)?max_bits+1:lower+width-1;
        }
        if(zero) {
            check_output(0,1);
            if(!cap) throw OutputBudgetExceeded{};
            out[0]=0;*written=1;return;
        }
        require(lower<=max_bits);
        const size_t min_output=1+(lower+7)/8;
        check_output(0,min_output);
        if(min_output>cap) throw OutputBudgetExceeded{};
        mpz_class result;
        // Avoid planning overhead for small or count-balanced inputs.
        const size_t total_bytes=left_bytes+right_bytes;
#ifdef GTC_PRODUCT_SEQUENTIAL
        constexpr bool force_sequential=true;
#else
        constexpr bool force_sequential=false;
#endif
        if(force_sequential || count<=8 ||
           ((workers==1 || total_bytes<32768) && units<count/4 && largest<=total_bytes/4 &&
            left_bytes>=total_bytes/4 && right_bytes>=total_bytes/4)) {
            scalar_product_range(result,data,sizes,0,count);
        } else {
            std::vector<ProductFactor> factors;
            std::vector<size_t> prefix;
            factors.reserve(count); prefix.reserve(count+1); prefix.push_back(0);
            for(size_t i=0;i<count;++i) {
                if(sizes[i]==2 && data[i][1]==1) continue;
                factors.push_back({data[i],sizes[i]-1});
                prefix.push_back(prefix.back()+sizes[i]-1);
            }
            weighted_product_range(result,factors.data(),prefix.data(),0,factors.size(),workers);
        }
        require(mpz_sizeinbase(result.get_mpz_t(),2)<=max_bits);
        if(negative) mpz_neg(result.get_mpz_t(),result.get_mpz_t());
        publish_dot(result,out,cap,written);
    });
}
extern "C" int gtc_product_integers_limited(const uint8_t* const* data,const size_t* sizes,
    size_t count,size_t max_bits,size_t max_input,size_t max_output,
    uint8_t* out,size_t cap,size_t* written) {
    return product_integers_impl(data,sizes,count,max_bits,max_input,max_output,1,out,cap,written);
}
extern "C" int gtc_product_integers_parallel_limited(const uint8_t* const* data,const size_t* sizes,
    size_t count,size_t max_bits,size_t max_input,size_t max_output,size_t workers,
    uint8_t* out,size_t cap,size_t* written) {
    return product_integers_impl(data,sizes,count,max_bits,max_input,max_output,workers,out,cap,written);
}
namespace {
// Fixed LE two's-complement input. memcpy is alignment-safe.
uint64_t load_product_word(const uint8_t* p) {
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    uint64_t word; std::memcpy(&word,p,8); return word;
#else
    uint64_t word=0; for(size_t j=8;j;j--) word=(word<<8)|p[j-1]; return word;
#endif
}
void product_word_range(mpz_class& result,const uint64_t* words,size_t first,size_t last) {
    if(last-first>16) {
        const size_t mid=first+(last-first)/2;
        mpz_class right;
        product_word_range(result,words,first,mid);
        product_word_range(right,words,mid,last);
        mpz_mul(result.get_mpz_t(),result.get_mpz_t(),right.get_mpz_t());
        return;
    }
    result=1;
    for(size_t i=first;i<last;++i) {
        if(words[i]<=std::numeric_limits<unsigned long>::max())
            mpz_mul_ui(result.get_mpz_t(),result.get_mpz_t(),static_cast<unsigned long>(words[i]));
        else {
            mpz_class operand;
            mpz_import(operand.get_mpz_t(),1,1,sizeof(uint64_t),0,0,words+i);
            mpz_mul(result.get_mpz_t(),result.get_mpz_t(),operand.get_mpz_t());
        }
    }
}
}
extern "C" int gtc_product_i64_le_limited(const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written) {
    if(!written) return 1;
    *written=0;
    if(!scalar_limits_valid(max_input,max_output)) return 1;
    ScalarTransportScope scope(max_input,max_output);
    return guard([&]{
        require(out && count<=entries && bytes==count*8 && (!count || data) && max_bits && max_bits<=16777216);
        if(bytes>input_remaining) throw InputBudgetExceeded{};
        size_t lower=1;
        bool zero=false,negative=false;
        std::vector<uint64_t> words;
        words.reserve(count);
        uint64_t pending=1;
        for(size_t i=0;i<count;++i) {
            const uint64_t raw=load_product_word(data+8*i);
            const bool sign=(raw>>63)!=0;
            const uint64_t mag=sign?uint64_t(0)-raw:raw;
            if(!mag) {zero=true;continue;}
            const size_t width=64-__builtin_clzll(static_cast<unsigned long long>(mag));
            require(width<=max_bits);
            negative^=sign;
            if(lower<=max_bits) lower=(width-1>max_bits-lower)?max_bits+1:lower+width-1;
            if(zero || mag==1) continue;
            uint64_t combined;
            if(__builtin_mul_overflow(pending,mag,&combined)) {
                words.push_back(pending); pending=mag;
            } else pending=combined;
        }
        if(zero) {
            check_output(0,1);if(!cap) throw OutputBudgetExceeded{};
            out[0]=0;*written=1;return;
        }
        require(lower<=max_bits);
        const size_t min_output=1+(lower+7)/8;
        check_output(0,min_output);if(min_output>cap) throw OutputBudgetExceeded{};
        if(pending!=1) words.push_back(pending);
        mpz_class result;
        product_word_range(result,words.data(),0,words.size());
        require(mpz_sizeinbase(result.get_mpz_t(),2)<=max_bits);
        if(negative) mpz_neg(result.get_mpz_t(),result.get_mpz_t());
        publish_dot(result,out,cap,written);
    });
}
// Contiguous length-prefixed canonical scalar records. The header bytes
// count against the transport budget; the existing tree validates values.
extern "C" int gtc_product_packed_limited(const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,size_t workers,
    uint8_t* out,size_t cap,size_t* written) {
    if(!written) return 1;
    *written=0;
    if(!scalar_limits_valid(max_input,max_output) || !workers || workers>4 ||
       !out || count>entries || (bytes && !data) || !max_bits || max_bits>16777216) return 1;
    if(bytes>max_input) return 5;
    if(count>bytes/5) return 1;
    int status=0;
    const int parsed=guard([&]{
        std::vector<const uint8_t*> factors;
        std::vector<size_t> sizes;
        factors.reserve(count); sizes.reserve(count);
        size_t offset=0;
        for(size_t i=0;i<count;++i) {
            require(bytes-offset>=4);
            const auto* p=data+offset;
            const size_t n=uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
            offset+=4;
            require(n && n<=bytes-offset && n-1<=(max_bits+7)/8);
            factors.push_back(data+offset); sizes.push_back(n);
            offset+=n;
        }
        require(offset==bytes);
        status=product_integers_impl(factors.data(),sizes.data(),count,max_bits,
                                      max_input,max_output,workers,out,cap,written);
    });
    return parsed?parsed:status;
}
namespace {
// A single caller owns this mutable workspace. No retained input pointers.
struct WordProductWorkspace {
    size_t max_count,max_bits;
    std::vector<uint64_t> words;
    mpz_class result,operand;
    // Depth is bounded by ceil(log2(100000)), even before leaf grouping.
    std::array<mpz_class,18> right,merge;
    WordProductWorkspace(size_t count,size_t bits):max_count(count),max_bits(bits) {}
};
void workspace_word_range(mpz_class& result,WordProductWorkspace& ws,size_t first,size_t last,size_t depth) {
    if(last-first>16) {
        const size_t mid=first+(last-first)/2;
        auto& right=ws.right[depth];
        workspace_word_range(result,ws,first,mid,depth+1);
        workspace_word_range(right,ws,mid,last,depth+1);
        auto& merged=ws.merge[depth];
        mpz_mul(merged.get_mpz_t(),result.get_mpz_t(),right.get_mpz_t());
        mpz_swap(result.get_mpz_t(),merged.get_mpz_t());
        return;
    }
    result=1;
    for(size_t i=first;i<last;++i) {
        if(ws.words[i]<=std::numeric_limits<unsigned long>::max())
            mpz_mul_ui(result.get_mpz_t(),result.get_mpz_t(),static_cast<unsigned long>(ws.words[i]));
        else {
            mpz_import(ws.operand.get_mpz_t(),1,1,sizeof(uint64_t),0,0,ws.words.data()+i);
            mpz_mul(result.get_mpz_t(),result.get_mpz_t(),ws.operand.get_mpz_t());
        }
    }
}
}
extern "C" int gtc_product_i64_workspace_create(size_t max_count,size_t max_bits,void** out) {
    if(!out) return 1;
    *out=nullptr;
    return guard([&]{
        require(max_count<=entries && max_bits && max_bits<=16777216);
        *out=new WordProductWorkspace(max_count,max_bits);
    });
}
extern "C" void gtc_product_i64_workspace_free(void* handle) {
    delete static_cast<WordProductWorkspace*>(handle);
}
extern "C" int gtc_product_i64_workspace_execute(void* handle,const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written) {
    if(!written) return 1;
    *written=0;
    if(!scalar_limits_valid(max_input,max_output)) return 1;
    ScalarTransportScope scope(max_input,max_output);
    return guard([&]{
        require(handle && out && count<=entries && bytes==count*8 && (!count || data) && max_bits && max_bits<=16777216);
        auto& ws=*static_cast<WordProductWorkspace*>(handle);
        require(count<=ws.max_count && max_bits<=ws.max_bits);
        if(bytes>input_remaining) throw InputBudgetExceeded{};
        size_t lower=1,shift=0;
        bool zero=false,negative=false;
        ws.words.clear();
        ws.words.reserve(count);
        uint64_t pending=1;
        for(size_t i=0;i<count;++i) {
            const uint64_t raw=load_product_word(data+8*i);
            const bool sign=(raw>>63)!=0;
            const uint64_t mag=sign?uint64_t(0)-raw:raw;
            if(!mag) {zero=true;continue;}
            const size_t width=64-__builtin_clzll(static_cast<unsigned long long>(mag));
            require(width<=max_bits);
            negative^=sign;
            if(lower<=max_bits) lower=(width-1>max_bits-lower)?max_bits+1:lower+width-1;
            if(zero || mag==1) continue;
            const unsigned trailing=__builtin_ctzll(static_cast<unsigned long long>(mag));
            shift+=trailing; // <= 63 * entries
            const uint64_t odd=mag>>trailing;
            if(odd==1) continue;
            uint64_t combined;
            if(__builtin_mul_overflow(pending,odd,&combined)) {
                ws.words.push_back(pending); pending=odd;
            } else pending=combined;
        }
        if(zero) {
            check_output(0,1);if(!cap) throw OutputBudgetExceeded{};
            out[0]=0;*written=1;return;
        }
        require(lower<=max_bits);
        const size_t min_output=1+(lower+7)/8;
        check_output(0,min_output);if(min_output>cap) throw OutputBudgetExceeded{};
        if(pending!=1) ws.words.push_back(pending);
        workspace_word_range(ws.result,ws,0,ws.words.size(),0);
        require(mpz_sizeinbase(ws.result.get_mpz_t(),2)+shift<=max_bits);
        if(shift) mpz_mul_2exp(ws.result.get_mpz_t(),ws.result.get_mpz_t(),shift);
        if(negative) mpz_neg(ws.result.get_mpz_t(),ws.result.get_mpz_t());
        publish_dot(ws.result,out,cap,written);
    });
}
namespace {
// A workspace owns these lanes; callers serialize run and destruction.
// A run always drains every lane before returning or rethrowing.
class PersistentLanes {
    std::mutex mutex_;
    std::condition_variable ready_,done_;
    std::array<std::thread,3> threads_;
    std::array<bool,3> queued_{};
    std::array<std::exception_ptr,4> errors_{};
    std::function<void(size_t)> job_;
    size_t pending_=0;
    bool stop_=false;
    void worker(size_t i) {
        std::unique_lock<std::mutex> lock(mutex_);
        for(;;) {
            ready_.wait(lock,[&]{return stop_||queued_[i];});
            if(stop_)return;
            queued_[i]=false;
            lock.unlock();
            try{job_(i+1);}catch(...){errors_[i+1]=std::current_exception();}
            lock.lock();
            if(--pending_==0)done_.notify_one();
        }
    }
public:
    ~PersistentLanes() {
        {std::lock_guard<std::mutex> lock(mutex_);stop_=true;}
        ready_.notify_all();
        for(auto& t:threads_)if(t.joinable())t.join();
    }
    template<class F> void run(size_t n,F&& f) {
        if(n==1){f(0);return;}
        {
            std::lock_guard<std::mutex> lock(mutex_);
            // Start idle threads before publishing borrowed references.
            // If construction fails, no task has been dispatched.
            for(size_t i=0;i<n-1;++i)if(!threads_[i].joinable())threads_[i]=std::thread([this,i]{worker(i);});
            job_=std::forward<F>(f);
            errors_.fill(nullptr);pending_=n-1;
            for(size_t i=0;i<n-1;++i)queued_[i]=true;
        }
        ready_.notify_all();
        try{job_(0);}catch(...){errors_[0]=std::current_exception();}
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock,[&]{return pending_==0;});
        job_=nullptr;
        for(size_t i=0;i<n;++i)if(errors_[i])std::rethrow_exception(errors_[i]);
    }
};
struct WideProductFactor {size_t offset,width; unsigned shift,repetitions;};
struct WideProductScratch {
    mpz_class result,operand;
    // At most 16 weighted splits, then at most 17 count splits.
    std::array<mpz_class,34> right,merge;
};
struct WideProductWorkspace:WideProductScratch {
    size_t max_count,max_bits;
    std::vector<WideProductFactor> factors;
    std::vector<size_t> weights;
    std::array<std::unique_ptr<WideProductScratch>,3> lanes;
    PersistentLanes pool;
    WideProductWorkspace(size_t count,size_t limit):max_count(count),max_bits(limit) {}
};
template<bool Grouped>
void wide_product_range(mpz_class& result,WideProductWorkspace& ws,WideProductScratch& scratch,const uint8_t* data,
                        size_t first,size_t last,size_t depth) {
    if(last-first>(Grouped?1U:8U)) {
        size_t mid=first+(last-first)/2;
        if constexpr(Grouped) {
            if(depth<16) {
                const size_t target=ws.weights[first]+(ws.weights[last]-ws.weights[first])/2;
                auto it=std::lower_bound(ws.weights.begin()+first+1,ws.weights.begin()+last,target);
                mid=static_cast<size_t>(it-ws.weights.begin());
                if(mid==last) --mid;
                else if(mid>first+1 && target-ws.weights[mid-1]<ws.weights[mid]-target) --mid;
            }
        }
        auto& right=scratch.right[depth];
        wide_product_range<Grouped>(result,ws,scratch,data,first,mid,depth+1);
        wide_product_range<Grouped>(right,ws,scratch,data,mid,last,depth+1);
        auto& merged=scratch.merge[depth];
        mpz_mul(merged.get_mpz_t(),result.get_mpz_t(),right.get_mpz_t());
        mpz_swap(result.get_mpz_t(),merged.get_mpz_t());
        return;
    }
    result=1;
    unsigned long pending=1;
    for(size_t i=first;i<last;++i) {
        const auto& f=ws.factors[i];const auto* p=data+f.offset;
        if constexpr(Grouped) {
            // Grouped leaves contain exactly one distinct magnitude.
            import_dot_magnitude(result,p,f.width);
            if(f.shift) mpz_fdiv_q_2exp(result.get_mpz_t(),result.get_mpz_t(),f.shift);
            if(f.repetitions>1) mpz_pow_ui(result.get_mpz_t(),result.get_mpz_t(),f.repetitions);
            return;
        }
        if(f.width<=sizeof(unsigned long)) {
            unsigned long word=0,combined;
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            std::memcpy(&word,p,f.width);
#else
            for(size_t j=f.width;j;j--) word=(word<<8)|p[j-1];
#endif
            word>>=f.shift;
            if(__builtin_mul_overflow(pending,word,&combined)) {
                mpz_mul_ui(result.get_mpz_t(),result.get_mpz_t(),pending);pending=word;
            } else pending=combined;
        } else {
            import_dot_magnitude(scratch.operand,p,f.width);
            if(f.shift) mpz_fdiv_q_2exp(scratch.operand.get_mpz_t(),scratch.operand.get_mpz_t(),f.shift);
            mpz_mul(result.get_mpz_t(),result.get_mpz_t(),scratch.operand.get_mpz_t());
        }
    }
    if(pending!=1) mpz_mul_ui(result.get_mpz_t(),result.get_mpz_t(),pending);
}
template<bool Grouped>
void wide_product_dispatch(WideProductWorkspace& ws,const uint8_t* data,size_t workers) {
    const size_t n=ws.factors.size();
    if(workers==1 || n<32){wide_product_range<Grouped>(ws.result,ws,ws,data,0,n,0);return;}
    if constexpr(!Grouped){
        ws.weights.clear();ws.weights.push_back(0);
        for(const auto& f:ws.factors)ws.weights.push_back(ws.weights.back()+f.width);
    }
    const size_t total=ws.weights.back();
    if(total<65536){wide_product_range<Grouped>(ws.result,ws,ws,data,0,n,0);return;}
    std::array<size_t,5> ends{};ends[workers]=n;
    for(size_t j=1;j<workers;++j){
        const size_t target=total*j/workers;
        auto it=std::lower_bound(ws.weights.begin()+ends[j-1]+1,ws.weights.begin()+n-(workers-j)+1,target);
        ends[j]=std::min(n-(workers-j),static_cast<size_t>(it-ws.weights.begin()));
    }
    // Avoid spawning when one heavily skewed factor dominates a partition.
    for(size_t j=0;j<workers;++j)if(ws.weights[ends[j+1]]-ws.weights[ends[j]]<16384){
        wide_product_range<Grouped>(ws.result,ws,ws,data,0,n,0);return;
    }
    for(size_t j=1;j<workers;++j)if(!ws.lanes[j-1])ws.lanes[j-1]=std::make_unique<WideProductScratch>();
    ws.pool.run(workers,[&](size_t j){
        auto& lane=j?*ws.lanes[j-1]:static_cast<WideProductScratch&>(ws);
        wide_product_range<Grouped>(lane.result,ws,lane,data,ends[j],ends[j+1],0);
    });
    // Pairwise merge (4 workers) to avoid a serial unbalanced fold.
    if(workers==4){auto& a=ws.lanes[1]->result;auto& b=ws.lanes[2]->result;mpz_mul(a.get_mpz_t(),a.get_mpz_t(),b.get_mpz_t());}
    mpz_mul(ws.result.get_mpz_t(),ws.result.get_mpz_t(),ws.lanes[0]->result.get_mpz_t());
    if(workers>=3)mpz_mul(ws.result.get_mpz_t(),ws.result.get_mpz_t(),ws.lanes[1]->result.get_mpz_t());
}
}
extern "C" int gtc_product_wide_workspace_create(size_t max_count,size_t max_bits,void** out) {
    if(!out) return 1;
    *out=nullptr;
    return guard([&]{
        require(max_count<=entries && max_bits && max_bits<=16777216);
        *out=new WideProductWorkspace(max_count,max_bits);
    });
}
extern "C" void gtc_product_wide_workspace_free(void* handle) {
    delete static_cast<WideProductWorkspace*>(handle);
}
template<bool Grouped,bool Adaptive=false>
static int wide_workspace_execute(void* handle,const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written,size_t workers=1) {
    if(!written) return 1;
    *written=0;
    if(!scalar_limits_valid(max_input,max_output)||!workers||workers>4) return 1;
    ScalarTransportScope scope(max_input,max_output);
    return guard([&]{
        require(handle && out && count<=entries && (!bytes || data) && max_bits && max_bits<=16777216);
        auto& ws=*static_cast<WideProductWorkspace*>(handle);
        require(count<=ws.max_count && max_bits<=ws.max_bits);
        if(bytes>input_remaining) throw InputBudgetExceeded{};
        require(count<=bytes/5);
        size_t offset=0,lower=1,shift=0;
        bool zero=false,negative=false;
        ws.factors.clear();
        for(size_t i=0;i<count;++i) {
            require(bytes-offset>=4);
            const auto* p=data+offset;
            const size_t n=uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
            offset+=4;
            require(n && n<=bytes-offset && n-1<=(max_bits+7)/8);
            p=data+offset;const size_t start=offset+1;
            offset+=n;
            require(p[0]<=1 && (n==1?p[0]==0:p[n-1]!=0));
            if(n==1){zero=true;continue;}
            const size_t top=sizeof(unsigned)*8-__builtin_clz(static_cast<unsigned>(p[n-1]));
            const size_t width=(n-2)*8+top;
            require(width<=max_bits);
            negative^=p[0]!=0;
            if(lower<=max_bits) lower=(width-1>max_bits-lower)?max_bits+1:lower+width-1;
            if(zero || lower>max_bits) continue;
            size_t skip=0;
            while(p[1+skip]==0) ++skip; // canonical nonzero high byte bounds scan
            const unsigned trailing=__builtin_ctz(static_cast<unsigned>(p[1+skip]));
            shift+=8*skip+trailing;
            const size_t trimmed=n-1-skip;
            if(trimmed==1 && (p[1+skip]>>trailing)==1) continue;
            if constexpr(Grouped) {
                if(!ws.factors.empty()) {
                    auto& prev=ws.factors.back();
                    if(prev.width==trimmed && prev.shift==trailing &&
                       std::memcmp(data+prev.offset,p+1+skip,trimmed)==0) {
                        ++prev.repetitions;
                        continue;
                    }
                }
            }
            ws.factors.push_back({start+skip,trimmed,trailing,1});
        }
        require(offset==bytes);
        if(zero) {
            check_output(0,1);if(!cap) throw OutputBudgetExceeded{};
            out[0]=0;*written=1;return;
        }
        require(lower<=max_bits);
        const size_t min_output=1+(lower+7)/8;
        check_output(0,min_output);if(min_output>cap) throw OutputBudgetExceeded{};
        bool grouped=Grouped;
        if constexpr(Adaptive) {
            // Four stratified blocks of eight adjacent descriptors. Fingerprints
            // are only a routing heuristic; exact grouping still uses memcmp.
            const size_t n=ws.factors.size();
            if(n>=64 && (n>=256 || lower-shift>=n*64)) {
                std::array<uint64_t,32> sample{};
                size_t k=0;
                for(size_t block=0;block<4;++block) {
                    const size_t base=block*(n-8)/3;
                    for(size_t j=0;j<8;++j) {
                        const auto& f=ws.factors[base+j];
                        const auto* p=data+f.offset;
                        uint64_t x=0,y=0;
                        const size_t take=std::min(size_t(8),f.width);
                        std::memcpy(&x,p,take);
                        std::memcpy(&y,p+f.width-take,take);
                        sample[k++]=x^(y*UINT64_C(0x9e3779b97f4a7c15))^(uint64_t(f.width)*UINT64_C(0xbf58476d1ce4e5b9))^f.shift;
                    }
                }
                std::sort(sample.begin(),sample.end());
                size_t duplicates=0;
                for(size_t i=1;i<sample.size();++i) duplicates+=sample[i]==sample[i-1];
                grouped=duplicates>=(lower-shift<n*64?24U:8U);
            }
        }
        if(grouped) {
            auto less=[&](const WideProductFactor& a,const WideProductFactor& b) {
                if(a.width!=b.width) return a.width<b.width;
                if(a.shift!=b.shift) return a.shift<b.shift;
                return std::memcmp(data+a.offset,data+b.offset,a.width)<0;
            };
            if constexpr(Adaptive) {
                size_t unique=0;
                for(const auto f:ws.factors) {
                    if(unique && f.width==ws.factors[unique-1].width && f.shift==ws.factors[unique-1].shift &&
                       std::memcmp(data+f.offset,data+ws.factors[unique-1].offset,f.width)==0)
                        ws.factors[unique-1].repetitions+=f.repetitions;
                    else ws.factors[unique++]=f;
                }
                ws.factors.resize(unique);
            }
            std::sort(ws.factors.begin(),ws.factors.end(),less);
            size_t unique=0;
            for(const auto f:ws.factors) {
                if(unique && !less(ws.factors[unique-1],f)) ws.factors[unique-1].repetitions+=f.repetitions;
                else ws.factors[unique++]=f;
            }
            ws.factors.resize(unique);
            ws.weights.clear();ws.weights.push_back(0);
            for(const auto& f:ws.factors) ws.weights.push_back(ws.weights.back()+f.width*f.repetitions);
            wide_product_dispatch<true>(ws,data,workers);
        } else wide_product_dispatch<false>(ws,data,workers);
        require(mpz_sizeinbase(ws.result.get_mpz_t(),2)+shift<=max_bits);
        if(shift) mpz_mul_2exp(ws.result.get_mpz_t(),ws.result.get_mpz_t(),shift);
        if(negative) mpz_neg(ws.result.get_mpz_t(),ws.result.get_mpz_t());
        publish_dot(ws.result,out,cap,written);
    });
}
extern "C" int gtc_product_wide_workspace_execute(void* handle,const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written) {
    return wide_workspace_execute<false>(handle,data,bytes,count,max_bits,max_input,max_output,out,cap,written);
}
extern "C" int gtc_product_wide_workspace_execute_grouped(void* handle,const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written) {
    return wide_workspace_execute<true>(handle,data,bytes,count,max_bits,max_input,max_output,out,cap,written);
}
extern "C" int gtc_product_wide_workspace_execute_adaptive(void* handle,const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written) {
    return wide_workspace_execute<false,true>(handle,data,bytes,count,max_bits,max_input,max_output,out,cap,written);
}
// Each record: LE32 scalar payload length, LE32 positive multiplicity,
// followed by canonical signed-magnitude scalar payload.
extern "C" int gtc_product_wide_workspace_execute_powers(void* handle,const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written) {
    if(!written) return 1;
    *written=0;
    if(!scalar_limits_valid(max_input,max_output)) return 1;
    ScalarTransportScope scope(max_input,max_output);
    return guard([&]{
        require(handle && out && count<=entries && (!bytes || data) && max_bits && max_bits<=16777216);
        auto& ws=*static_cast<WideProductWorkspace*>(handle);
        require(count<=ws.max_count && max_bits<=ws.max_bits);
        if(bytes>input_remaining) throw InputBudgetExceeded{};
        require(count<=bytes/9);
        size_t offset=0,expanded=0,lower=1,shift=0;
        bool zero=false,negative=false;
        ws.factors.clear();ws.weights.clear();ws.weights.push_back(0);
        auto read32=[](const uint8_t* p) {
            return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
        };
        for(size_t i=0;i<count;++i) {
            require(bytes-offset>=8);
            const size_t n=read32(data+offset),rep=read32(data+offset+4);
            offset+=8;
            require(rep && rep<=ws.max_count-expanded && n && n<=bytes-offset && n-1<=(max_bits+7)/8);
            expanded+=rep;
            const auto* p=data+offset;const size_t start=offset+1;
            offset+=n;
            require(p[0]<=1 && (n==1?p[0]==0:p[n-1]!=0));
            if(n==1){zero=true;continue;}
            const size_t top=sizeof(unsigned)*8-__builtin_clz(static_cast<unsigned>(p[n-1]));
            const size_t width=(n-2)*8+top;
            require(width<=max_bits);
            negative^=(p[0]!=0 && (rep&1));
            if(lower<=max_bits) lower=(width-1>(max_bits-lower)/rep)?max_bits+1:lower+(width-1)*rep;
            if(zero || lower>max_bits) continue;
            size_t skip=0;
            while(p[1+skip]==0) ++skip;
            const unsigned trailing=__builtin_ctz(static_cast<unsigned>(p[1+skip]));
            shift+=(8*skip+trailing)*rep;
            const size_t trimmed=n-1-skip;
            if(trimmed==1 && (p[1+skip]>>trailing)==1) continue;
            ws.factors.push_back({start+skip,trimmed,trailing,static_cast<unsigned>(rep)});
            ws.weights.push_back(ws.weights.back()+trimmed*rep);
        }
        require(offset==bytes);
        if(zero) {
            check_output(0,1);if(!cap) throw OutputBudgetExceeded{};
            out[0]=0;*written=1;return;
        }
        require(lower<=max_bits);
        const size_t min_output=1+(lower+7)/8;
        check_output(0,min_output);if(min_output>cap) throw OutputBudgetExceeded{};
        // Multiplicities are already explicit. No sorting or expansion.
        wide_product_dispatch<true>(ws,data,1);
        require(mpz_sizeinbase(ws.result.get_mpz_t(),2)+shift<=max_bits);
        if(shift) mpz_mul_2exp(ws.result.get_mpz_t(),ws.result.get_mpz_t(),shift);
        if(negative) mpz_neg(ws.result.get_mpz_t(),ws.result.get_mpz_t());
        publish_dot(ws.result,out,cap,written);
    });
}
extern "C" int gtc_contract(const size_t* as,size_t ar,const char*const* av,size_t an,
 const size_t* bs,size_t br,const char*const* bv,size_t bn,const size_t* aa,const size_t* ba,
 size_t k,uint64_t work,char** out) {
    if(!out) return 1;
    *out=nullptr;
    InputScope scope;
    try {
        auto a=copy_shape(as,ar),b=copy_shape(bs,br),ax=copy_shape(aa,k),bx=copy_shape(ba,k);
        require(an==size_of(a)&&bn==size_of(b)&&av&&bv&&work<=work_limit);
        auto af=free_axes(a,ax),bf=free_axes(b,bx); Shape shared,os;
        for(size_t i=0;i<k;++i) {require(a[ax[i]]==b[bx[i]]);shared.push_back(a[ax[i]]);}
        for(auto i:af) os.push_back(a[i]);
        for(auto i:bf) os.push_back(b[i]);
        auto on=size_of(os),sn=size_of(shared); require(on<=work/sn);
        std::vector<Rational> A,B; A.reserve(an);B.reserve(bn);
        for(size_t i=0;i<an;++i) A.push_back(parse(av[i]));
        for(size_t i=0;i<bn;++i) B.push_back(parse(bv[i]));
        std::string result;
        for(size_t i=0;i<on;++i) {
            auto oi=decode(i,os); Shape ai(ar),bi(br);
            for(size_t j=0;j<af.size();++j) ai[af[j]]=oi[j];
            for(size_t j=0;j<bf.size();++j) bi[bf[j]]=oi[af.size()+j];
            Rational sum=0;
            for(size_t j=0;j<sn;++j) {
                auto si=decode(j,shared);
                for(size_t l=0;l<k;++l) {ai[ax[l]]=si[l];bi[bx[l]]=si[l];}
                Rational term=A[offset(ai,a)]*B[offset(bi,b)]; bound(term);sum+=term;bound(sum);
            }
            append_output(result,sum.get_str());append_output(result,'\n');
        }
        publish(result,out);return 0;
    } catch(const std::invalid_argument&) {return 1;} catch(const PlannerBudgetExceeded&) {return 3;} catch(const OutputBudgetExceeded&) {return 4;} catch(const InputBudgetExceeded&) {return 5;} catch(...) {return 2;}
}

extern "C" int gtc_valuation(const char* x,uint32_t p,int64_t* out) {
    if(!out) return 1;
    return guard([&]{prime(p); auto v=valuation_of(parse(x),p); *out=v;});
}
extern "C" int gtc_padic_abs(const char* x,uint32_t p,char** out) {
    return string_result(out,[&]{
        prime(p); auto q=parse(x); if(q==0) return std::string("0\n");
        auto v=valuation_of(q,p); mpz_class power;
        mpz_ui_pow_ui(power.get_mpz_t(),p,static_cast<unsigned long>(v<0?-v:v));
        Rational norm=v>0?Rational(1,power):Rational(power); bound(norm);
        return norm.get_str()+"\n";
    });
}
extern "C" int gtc_crt(const char*const* av,const char*const* pv,size_t n,char** out) {
    return string_result(out,[&]{auto [x,m]=crt_values(av,pv,n); return x.get_str()+"\n"+m.get_str()+"\n";});
}
extern "C" int gtc_crt_recover(const char*const* av,const char*const* pv,size_t n,
 const char* lower,const char* upper,char** out) {
    return string_result(out,[&]{
        auto lo=parse_integer(lower),hi=parse_integer(upper);require(lo<=hi);
        auto [x,m]=crt_values(av,pv,n); mpz_class first=x-lo;
        mpz_mod(first.get_mpz_t(),first.get_mpz_t(),m.get_mpz_t()); first+=lo;
        require(first<=hi && first+m>hi); return first.get_str()+"\n";
    });
}
extern "C" int gtc_rational_reconstruct(const char* residue,const char* modulus,
 const char* numerator_bound,const char* denominator_bound,char** out){
    return string_result(out,[&]{
        mpz_class x=parse_integer(residue),m=parse_integer(modulus),A=parse_integer(numerator_bound),B=parse_integer(denominator_bound);
        require(m>1&&A>=0&&B>=1&&B<m&&2*A*B<m);
        mpz_mod(x.get_mpz_t(),x.get_mpz_t(),m.get_mpz_t());
        mpz_class r0=m,r1=x,t0=0,t1=1;
        while(r1>A){
            mpz_class q=r0/r1,r=r0%r1,t=t0-q*t1;
            r0=r1;r1=r;t0=t1;t1=t;
        }
        if(t1<0){t1=-t1;r1=-r1;}
        mpz_class g1,g2;
        mpz_gcd(g1.get_mpz_t(),r1.get_mpz_t(),t1.get_mpz_t());
        mpz_gcd(g2.get_mpz_t(),t1.get_mpz_t(),m.get_mpz_t());
        require(t1>=1&&t1<=B&&abs(r1)<=A&&g1==1&&g2==1&&(r1-x*t1)%m==0);
        Rational result(r1,t1);result.canonicalize();bound(result);
        return result.get_str()+"\n";
    });
}
extern "C" int gtc_finite_field_rank(const char*const* values,size_t count,size_t m,size_t n,
 uint32_t p,uint64_t work,size_t* out) {
    if(!out) return 1;
    return guard([&]{
        prime(p); require(values&&count==size_of({m,n})&&work<=work_limit);
        require(2*static_cast<uint64_t>(std::min(m,n))*count<=work);
        std::vector<uint64_t> a; a.reserve(count);
        for(size_t i=0;i<count;++i) {auto z=parse_integer(values[i]);a.push_back(mpz_fdiv_ui(z.get_mpz_t(),p));}
        size_t r=0;
        for(size_t j=0;j<n && r<m;++j) {
            size_t k=r; while(k<m && a[k*n+j]==0) ++k;
            if(k==m) continue;
            for(size_t c=0;c<n;++c) std::swap(a[r*n+c],a[k*n+c]);
            auto inv=mod_power(a[r*n+j],p-2,p);
            for(size_t c=j;c<n;++c) a[r*n+c]=a[r*n+c]*inv%p;
            for(size_t i=r+1;i<m;++i) {
                auto coeff=a[i*n+j]; if(!coeff) continue;
                for(size_t c=j;c<n;++c) a[i*n+c]=(a[i*n+c]+p-coeff*a[r*n+c]%p)%p;
            }
            ++r;
        }
        *out=r;
    });
}
extern "C" int gtc_chain_plan(const size_t* dims,size_t count,int constrained,size_t cap,char** out) {
    return string_result(out,[&]{
        require(dims&&count>=2&&count<=129&&(constrained==0||constrained==1));
        require(!constrained||cap<=entries);
        for(size_t i=0;i<count;++i) require(dims[i]>0&&dims[i]<=entries);
        const size_t n=count-1;
        const auto inf=std::numeric_limits<uint64_t>::max();
        std::vector<uint64_t> cost(n*n,inf); std::vector<size_t> split(n*n,0);
        auto fits=[&](size_t i,size_t j){return !constrained||static_cast<uint64_t>(dims[i])*dims[j+1]<=cap;};
        for(size_t i=0;i<n;++i) {require(fits(i,i));cost[i*n+i]=0;}
        for(size_t len=2;len<=n;++len) for(size_t i=0;i+len<=n;++i) {
            const size_t j=i+len-1; if(!fits(i,j)) continue;
            for(size_t k=i;k<j;++k) {
                auto a=cost[i*n+k],b=cost[(k+1)*n+j];if(a==inf||b==inf)continue;
                // Max 127 products of three dimensions <= 100000: fits uint64_t.
                auto c=a+b+static_cast<uint64_t>(dims[i])*dims[k+1]*dims[j+1];
                if(c<cost[i*n+j]) {cost[i*n+j]=c;split[i*n+j]=k;}
            }
        }
        require(cost[n-1]!=inf);
        std::function<std::string(size_t,size_t)> tree=[&](size_t i,size_t j){
            if(i==j) return std::to_string(i);
            auto k=split[i*n+j];return "("+tree(i,k)+","+tree(k+1,j)+")";
        };
        return std::to_string(cost[n-1])+"\n"+tree(0,n-1)+"\n";
    });
}

namespace {
using Z=mpz_class;
using Point=std::pair<Rational,Rational>;
uint64_t choose(size_t n,size_t k) {
    uint64_t c=1;for(size_t i=1;i<=k;++i)c=c*(n-i+1)/i;return c;
}
std::vector<Shape> subsets(size_t n,size_t k) {
    std::vector<Shape> out;Shape ix;
    std::function<void(size_t)> add=[&](size_t start){
        if(ix.size()==k){out.push_back(ix);return;}
        for(size_t i=start;i+(k-ix.size())<=n;++i){ix.push_back(i);add(i+1);ix.pop_back();}
    };add(0);return out;
}
Z determinant(std::vector<Z> a,size_t n) {
    Z prev=1;int sign=1;
    for(size_t j=0;j+1<n;++j) {
        size_t k=j;while(k<n&&a[k*n+j]==0)++k;if(k==n)return 0;
        if(k!=j){for(size_t c=0;c<n;++c)std::swap(a[k*n+c],a[j*n+c]);sign=-sign;}
        Z pivot=a[j*n+j];
        for(size_t i=j+1;i<n;++i){
            for(size_t c=j+1;c<n;++c){
                Z num=a[i*n+c]*pivot-a[i*n+j]*a[j*n+c];
                if(!mpz_divisible_p(num.get_mpz_t(),prev.get_mpz_t()))throw std::logic_error("nonexact Bareiss division");
                mpz_divexact(a[i*n+c].get_mpz_t(),num.get_mpz_t(),prev.get_mpz_t());
                require(mpz_sizeinbase(a[i*n+c].get_mpz_t(),2)<=bits);
            }a[i*n+j]=0;
        }prev=pivot;
    }
    return sign*a.back();
}
Rational cross(const Point& o,const Point& a,const Point& b) {
    return (a.first-o.first)*(b.second-o.second)-(a.second-o.second)*(b.first-o.first);
}
std::vector<Point> hull(std::vector<Point> pts) {
    std::sort(pts.begin(),pts.end());pts.erase(std::unique(pts.begin(),pts.end()),pts.end());
    if(pts.size()==1)return pts;
    auto half=[](const std::vector<Point>& points){
        std::vector<Point> h;
        for(const auto& p:points){while(h.size()>=2&&cross(h[h.size()-2],h.back(),p)<=0)h.pop_back();h.push_back(p);}
        h.pop_back();return h;
    };
    auto lo=half(pts);std::reverse(pts.begin(),pts.end());auto hi=half(pts);
    lo.insert(lo.end(),hi.begin(),hi.end());return lo;
}
std::pair<Rational,Rational> log_interval(const Rational& x,uint32_t terms) {
    Rational t=(x-1)/(x+1),t2=t*t,power=t,total=0;
    for(uint32_t k=0;k<terms;++k){total+=power/(2*k+1);power*=t2;}
    Rational upper=2*(total+power/((2*terms+1)*(1-t2)));
    return {2*total,upper};
}
std::string hex_q(const Rational& q){return q.get_num().get_str(16)+"/"+q.get_den().get_str(16);}
}
extern "C" int gtc_smith_invariants(const char*const* values,size_t count,size_t m,size_t n,uint64_t work,char** out) {
    return string_result(out,[&]{
        require(values&&m>0&&n>0&&m<=8&&n<=8&&count==m*n&&work<=work_limit);
        uint64_t estimate=0;size_t l=std::min(m,n);
        for(size_t k=1;k<=l;++k)estimate+=choose(m,k)*choose(n,k)*k*k*k;
        require(estimate<=work);
        std::vector<Z> a;for(size_t i=0;i<count;++i)a.push_back(parse_integer(values[i]));
        Z last=1;std::string result;
        for(size_t k=1;k<=l;++k){
            Z g=0;auto rows=subsets(m,k),cols=subsets(n,k);
            for(const auto& rr:rows){
                for(const auto& cc:cols){
                    std::vector<Z> sub;for(auto i:rr)for(auto j:cc)sub.push_back(a[i*n+j]);
                    auto det=determinant(std::move(sub),k);mpz_gcd(g.get_mpz_t(),g.get_mpz_t(),det.get_mpz_t());
                    if(g==last)break;
                }if(g==last)break;
            }
            if(g==0){for(size_t j=k;j<=l;++j)append_output(result,"0\n");break;}
            if(!mpz_divisible_p(g.get_mpz_t(),last.get_mpz_t()))throw std::logic_error("nonexact divisor");
            Z d=g/last;append_output(result,d.get_str()+"\n");last=g;
        }return result;
    });
}
extern "C" int gtc_planar_cost_interval(const char*const* coordinates,size_t sites,uint64_t dimension,uint32_t precision,char** out) {
    return string_result(out,[&]{
        require(coordinates&&sites>0&&sites<=4096&&dimension>0&&precision>0&&precision<=128);
        std::vector<Point> pts;pts.reserve(sites);
        for(size_t i=0;i<sites;++i)pts.emplace_back(parse(coordinates[2*i]),parse(coordinates[2*i+1]));
        auto h=hull(std::move(pts));if(h.size()==1||dimension==1)return std::string("0/1\n0/1\n");
        Z scale=Z(1)<<precision,lo=0,hi=0;
        for(size_t i=0;i<h.size();++i){
            const auto& a=h[i];const auto& b=h[(i+1)%h.size()];
            Rational dx=a.first-b.first,dy=a.second-b.second,sq=(dx*dx+dy*dy)*scale*scale;
            Z floor=sq.get_num()/sq.get_den(),r;
            mpz_sqrt(r.get_mpz_t(),floor.get_mpz_t());lo+=r;hi+=r;
            if(Rational(r*r)!=sq)++hi;
        }
        // Import all 64 bits, independent of unsigned long width.
        Z d;mpz_import(d.get_mpz_t(),1,1,sizeof(dimension),0,0,&dimension);
        size_t e=mpz_sizeinbase(d.get_mpz_t(),2)-1;Z power=Z(1)<<e;
        Rational ll(static_cast<unsigned long>(e)),lh(ll);
        if(d!=power){Rational normalized(d,power);normalized.canonicalize();auto [al,ah]=log_interval(normalized,precision+4);auto [bl,bh]=log_interval(Rational(2),precision+4);ll+=al/bh;lh+=ah/bl;}
        Rational low(lo,2*scale),high(hi,2*scale);low.canonicalize();high.canonicalize();low*=ll;high*=lh;
        return hex_q(low)+"\n"+hex_q(high)+"\n";
    });
}

namespace {
// Model: original matrices remain resident, leaf references do not copy them.
// A parent allocates its whole output while both child results are live.
// Entry counts exclude allocator overhead, scalar scratch and ABI serialization.
struct LiveNode {
    uint64_t work=0;
    size_t peak=0, split=0;
    bool valid=false, right_first=false;
};
struct LivePlan {
    Shape dims;
    size_t n, input=0;
    std::vector<LiveNode> nodes;
    const LiveNode& at(size_t i,size_t j) const {return nodes[i*n+j];}
    size_t output(size_t i,size_t j) const {return dims[i]*dims[j+1];}
    size_t temporary(size_t i,size_t j) const {return i==j?0:output(i,j);}
    std::string schedule(size_t i,size_t j) const {
        if(i==j) return std::to_string(i);
        const auto& p=at(i,j);
        return "("+schedule(i,p.split)+","+schedule(p.split+1,j)+","+(p.right_first?"1":"0")+")";
    }
    std::string header() const {
        const auto& p=at(0,n-1);
        return std::to_string(p.work)+"\n"+std::to_string(input+p.peak)+"\n"+schedule(0,n-1)+"\n";
    }
};
// All alternatives for a subchain have the same output size. A state
// dominated in work and peak can never improve an enclosing schedule.
struct Choice {
    LiveNode node;
    size_t left=0, right=0;
};
void joint_plan(LivePlan& p,size_t cap) {
    const size_t max_candidates=candidate_limit,max_states=state_limit;
    const size_t n=p.n, remaining=cap-p.input;
    if(n>max_states)throw PlannerBudgetExceeded{};
    std::vector<std::vector<Choice>> frontiers(n*n);
    size_t trials=0,retained=n;
    for(size_t i=0;i<n;++i)frontiers[i*n+i].push_back({LiveNode{0,0,0,true,false},0,0});
    for(size_t len=2;len<=n;++len)for(size_t i=0;i+len<=n;++i){
        const size_t j=i+len-1;
        if(p.dims[i]>entries/p.dims[j+1])continue;
        const size_t os=p.output(i,j);
        if(os>remaining)continue;
        std::map<size_t,Choice> by_peak;
        for(size_t k=i;k<j;++k){
            const auto& left=frontiers[i*n+k];const auto& right=frontiers[(k+1)*n+j];
            if(left.empty()||right.empty())continue;
            const size_t ls=p.temporary(i,k),rs=p.temporary(k+1,j),combine=ls+rs+os;
            if(combine>remaining)continue;
            for(size_t li=0;li<left.size();++li)for(size_t ri=0;ri<right.size();++ri){
                if(++trials>max_candidates)throw PlannerBudgetExceeded{};
                const auto& l=left[li].node;const auto& r=right[ri].node;
                const size_t lp=std::max({l.peak,ls+r.peak,combine}),rp=std::max({r.peak,rs+l.peak,combine});
                const size_t peak=std::min(lp,rp);
                if(peak>remaining)continue;
                const uint64_t work=l.work+r.work+static_cast<uint64_t>(p.dims[i])*p.dims[k+1]*p.dims[j+1];
                const auto it=by_peak.find(peak);
                if(it==by_peak.end()||work<it->second.node.work){
                    by_peak[peak]={{work,peak,k,true,rp<lp},li,ri};
                    if(by_peak.size()>max_states)throw PlannerBudgetExceeded{};
                }
            }
        }
        auto& frontier=frontiers[i*n+j];
        for(const auto& item:by_peak){
            const auto& c=item.second;
            if(frontier.empty()||c.node.work<frontier.back().node.work){
                if(++retained>max_states)throw PlannerBudgetExceeded{};
                frontier.push_back(c);
            }
        }
    }
    const auto& root=frontiers[n-1];require(!root.empty());
    // Sorted by increasing peak, strictly decreasing work; last is best work.
    std::function<void(size_t,size_t,size_t)> materialize=[&](size_t i,size_t j,size_t index){
        const auto& c=frontiers[i*n+j][index];p.nodes[i*n+j]=c.node;
        if(i==j)return;
        materialize(i,c.node.split,c.left);materialize(c.node.split+1,j,c.right);
    };
    materialize(0,n-1,root.size()-1);
}
LivePlan live_plan(const size_t* dims,size_t count,int objective,size_t cap) {
    require(dims&&count>=2&&count<=129&&(objective>=0&&objective<=2)&&cap<=129*entries);
    for(size_t i=0;i<count;++i)require(dims[i]>0&&dims[i]<=entries);
    LivePlan p{Shape(dims,dims+count),count-1,0,std::vector<LiveNode>((count-1)*(count-1))};
    const size_t n=p.n;
    for(size_t i=0;i<n;++i){
        require(dims[i]<=entries/dims[i+1]);
        size_t size=dims[i]*dims[i+1];require(size<=entries-p.input);p.input+=size;
        p.nodes[i*n+i].valid=true;
    }
    require(p.input<=cap);
    if(objective==2){joint_plan(p,cap);return p;}
    for(size_t len=2;len<=n;++len)for(size_t i=0;i+len<=n;++i){
        size_t j=i+len-1;
        if(dims[i]>entries/dims[j+1])continue;
        auto& best=p.nodes[i*n+j];
        for(size_t k=i;k<j;++k){
            const auto& l=p.at(i,k);const auto& r=p.at(k+1,j);
            if(!l.valid||!r.valid)continue;
            const size_t ls=p.temporary(i,k),rs=p.temporary(k+1,j),os=p.output(i,j);
            const size_t combine=ls+rs+os;
            const size_t lp=std::max({l.peak,ls+r.peak,combine});
            const size_t rp=std::max({r.peak,rs+l.peak,combine});
            const size_t peak=std::min(lp,rp);
            const uint64_t work=l.work+r.work+static_cast<uint64_t>(dims[i])*dims[k+1]*dims[j+1];
            if(!best.valid||(objective==0?work<best.work:peak<best.peak))
                best={work,peak,k,true,rp<lp};
        }
    }
    const auto& root=p.at(0,n-1);require(root.valid&&p.input+root.peak<=cap);
    return p;
}
struct MatrixResult {
    const std::vector<Rational>* original=nullptr;
    std::vector<Rational> temporary;
    const std::vector<Rational>& data() const {return original?*original:temporary;}
};
MatrixResult eval_chain(const LivePlan& p,const std::vector<std::vector<Rational>>& originals,
                        size_t i,size_t j,size_t& live,size_t& peak){
    if(i==j)return {&originals[i],{}};
    const auto& node=p.at(i,j);const size_t k=node.split;
    MatrixResult left,right;
    if(node.right_first){right=eval_chain(p,originals,k+1,j,live,peak);left=eval_chain(p,originals,i,k,live,peak);}
    else{left=eval_chain(p,originals,i,k,live,peak);right=eval_chain(p,originals,k+1,j,live,peak);}
    const auto& a=left.data();const auto& b=right.data();
    const size_t rows=p.dims[i],inner=p.dims[k+1],cols=p.dims[j+1];
    MatrixResult result;result.temporary.resize(rows*cols);
    live+=result.temporary.size();peak=std::max(peak,live);
    for(size_t x=0;x<rows;++x)for(size_t y=0;y<cols;++y){
        Rational& sum=result.temporary[x*cols+y];
        for(size_t z=0;z<inner;++z){Rational term=a[x*inner+z]*b[z*cols+y];bound(term);sum+=term;bound(sum);}
    }
    live-=left.temporary.size()+right.temporary.size();
    return result;
}
}
extern "C" int gtc_chain_live_plan(const size_t* dims,size_t count,int objective,size_t cap,char** out){
    return string_result(out,[&]{return live_plan(dims,count,objective,cap).header();});
}
extern "C" int gtc_chain_execute(const size_t* dims,size_t count,const char*const* values,
 size_t value_count,int objective,size_t cap,uint64_t work,char** out){
    return string_result(out,[&]{
        const auto p=live_plan(dims,count,objective,cap);
        require(values&&value_count==p.input&&work<=work_limit&&p.at(0,p.n-1).work<=work);
        std::vector<std::vector<Rational>> originals(p.n);size_t pos=0;
        for(size_t i=0;i<p.n;++i){auto& a=originals[i];a.reserve(p.output(i,i));
            for(size_t j=0;j<p.output(i,i);++j)a.push_back(parse(values[pos++]));}
        size_t live=p.input,peak=live;
        auto result=eval_chain(p,originals,0,p.n-1,live,peak);
        if(peak!=p.input+p.at(0,p.n-1).peak||live!=p.input+result.temporary.size())
            throw std::logic_error("live entry accounting mismatch");
        std::string output=p.header();
        for(const auto& q:result.data()){append_output(output,q.get_str());append_output(output,'\n');}
        return output;
    });
}
// Elementary integer row/column operations. Each operation is mirrored in
// U or V, so D = U*A*V with unimodular transforms by construction.
extern "C" int gtc_smith_form(const char*const* values,size_t count,size_t m,size_t n,uint64_t work,char** out) {
    return string_result(out,[&]{
        require(values&&m>0&&n>0&&m<=32&&n<=32&&count==m*n&&work<=work_limit);
        std::vector<Z> a,u(m*m),v(n*n);
        for(size_t i=0;i<count;++i)a.push_back(parse_integer(values[i]));
        for(size_t i=0;i<m;++i)u[i*m+i]=1;
        for(size_t j=0;j<n;++j)v[j*n+j]=1;
        auto charge=[&](size_t k){require(k<=work);work-=k;};
        auto check=[](const Z& z){require(mpz_sizeinbase(z.get_mpz_t(),2)<=bits);};
        auto rowswap=[&](size_t i,size_t j){
            if(i==j)return;
            charge(n+m);
            for(size_t c=0;c<n;++c)std::swap(a[i*n+c],a[j*n+c]);
            for(size_t c=0;c<m;++c)std::swap(u[i*m+c],u[j*m+c]);
        };
        auto colswap=[&](size_t i,size_t j){
            if(i==j)return;
            charge(m+n);
            for(size_t r=0;r<m;++r)std::swap(a[r*n+i],a[r*n+j]);
            for(size_t r=0;r<n;++r)std::swap(v[r*n+i],v[r*n+j]);
        };
        auto rowadd=[&](size_t i,size_t j,const Z& q){
            charge(n+m);check(q);
            for(size_t c=0;c<n;++c){a[i*n+c]+=q*a[j*n+c];check(a[i*n+c]);}
            for(size_t c=0;c<m;++c){u[i*m+c]+=q*u[j*m+c];check(u[i*m+c]);}
        };
        auto coladd=[&](size_t i,size_t j,const Z& q){
            charge(m+n);check(q);
            for(size_t r=0;r<m;++r){a[r*n+i]+=q*a[r*n+j];check(a[r*n+i]);}
            for(size_t r=0;r<n;++r){v[r*n+i]+=q*v[r*n+j];check(v[r*n+i]);}
        };
        for(size_t k=0;k<std::min(m,n);++k){
            size_t pi=m,pj=n;
            for(size_t i=k;i<m&&pi==m;++i)for(size_t j=k;j<n;++j){
                charge(1);if(a[i*n+j]!=0){pi=i;pj=j;break;}
            }
            if(pi==m)break;
            rowswap(k,pi);colswap(k,pj);
            for(;;){
                bool restart=false;
                for(size_t i=k+1;i<m;++i){
                    charge(1);if(a[i*n+k]==0)continue;
                    Z q=-(a[i*n+k]/a[k*n+k]);rowadd(i,k,q);
                    if(a[i*n+k]!=0){rowswap(i,k);restart=true;break;}
                }
                if(restart)continue;
                for(size_t j=k+1;j<n;++j){
                    charge(1);if(a[k*n+j]==0)continue;
                    Z q=-(a[k*n+j]/a[k*n+k]);coladd(j,k,q);
                    if(a[k*n+j]!=0){colswap(j,k);restart=true;break;}
                }
                if(restart)continue;
                // Row and column are clear. A nondivisible trailing entry
                // produces a smaller nonzero Euclidean remainder next round.
                for(size_t i=k+1;i<m&&!restart;++i)for(size_t j=k+1;j<n;++j){
                    charge(1);
                    if(!mpz_divisible_p(a[i*n+j].get_mpz_t(),a[k*n+k].get_mpz_t())){
                        rowadd(k,i,Z(1));restart=true;break;
                    }
                }
                if(!restart)break;
            }
            if(a[k*n+k]<0){
                charge(n+m);
                for(size_t j=0;j<n;++j)a[k*n+j]=-a[k*n+j];
                for(size_t j=0;j<m;++j)u[k*m+j]=-u[k*m+j];
            }
        }
        // Defensive shape, positivity, and divisibility validation before publishing.
        for(size_t i=0;i<m;++i)for(size_t j=0;j<n;++j){
            charge(1);
            if(i!=j){if(a[i*n+j]!=0)throw std::logic_error("non-diagonal Smith result");}
            else if(a[i*n+j]<0||(i&&((a[(i-1)*n+i-1]==0&&a[i*n+j]!=0)||
                (a[(i-1)*n+i-1]!=0&&!mpz_divisible_p(a[i*n+j].get_mpz_t(),a[(i-1)*n+i-1].get_mpz_t())))))
                throw std::logic_error("invalid Smith divisibility");
        }
        std::string result;
        for(const auto* arr:{&a,&u,&v})for(const auto& z:*arr){append_output(result,z.get_str());append_output(result,'\n');}
        return result;
    });
}

// Fixed absolute precision Z/p^N Z, not arbitrary Q_p ball arithmetic.
extern "C" int gtc_padic_ring(const char* x,const char* y,uint32_t p,uint32_t precision,int operation,char** out) {
    return string_result(out,[&]{
        prime(p);require(precision>0&&precision<4096&&operation>=0&&operation<=5);
        require((operation==0||operation==4)?y==nullptr:y!=nullptr);
        Z modulus;mpz_ui_pow_ui(modulus.get_mpz_t(),p,precision);
        require(mpz_sizeinbase(modulus.get_mpz_t(),2)<=bits);
        auto residue=[&](const char* s){
            auto q=parse(s);Z inv,r;
            require(mpz_invert(inv.get_mpz_t(),q.get_den_mpz_t(),modulus.get_mpz_t())!=0);
            r=q.get_num()*inv;mpz_mod(r.get_mpz_t(),r.get_mpz_t(),modulus.get_mpz_t());return r;
        };
        Z a=residue(x),r=a;
        if(operation==4){require(mpz_invert(r.get_mpz_t(),a.get_mpz_t(),modulus.get_mpz_t())!=0);}
        else if(operation!=0){
            Z b=residue(y);
            switch(operation){
                case 1:r=a+b;break;
                case 2:r=a-b;break;
                case 3:r=a*b;break;
                case 5:{Z inv;require(mpz_invert(inv.get_mpz_t(),b.get_mpz_t(),modulus.get_mpz_t())!=0);r=a*inv;break;}
                default:throw std::logic_error("unknown p-adic operation");
            }
        }
        mpz_mod(r.get_mpz_t(),r.get_mpz_t(),modulus.get_mpz_t());return r.get_str()+"\n";
    });
}

// Coordinate sparse join, without computing the dense shape product.
extern "C" int gtc_contract_sparse(const size_t* as,size_t ar,const size_t* ai,const char*const* av,size_t an,
 const size_t* bs,size_t br,const size_t* bi,const char*const* bv,size_t bn,const size_t* aa,const size_t* ba,
 size_t k,uint64_t work,size_t cap,char** out) {
    return string_result(out,[&]{
        auto a=copy_shape(as,ar),b=copy_shape(bs,br),ax=copy_shape(aa,k),bx=copy_shape(ba,k);
        for(const auto* sh:{&a,&b})for(auto d:*sh)require(d>0&&d<=entries);
        require(an<=entries&&bn<=entries&&work<=work_limit&&cap<=entries);
        auto af=free_axes(a,ax),bf=free_axes(b,bx);
        require(af.size()+bf.size()<=rank_limit);
        for(size_t i=0;i<k;++i)require(a[ax[i]]==b[bx[i]]);
        using Entry=std::pair<Shape,Rational>;
        auto load=[](const Shape& s,const size_t* ix,const char*const* val,size_t count){
            require(!count||(val&&(s.empty()||ix)));
            std::vector<Entry> result;result.reserve(count);
            for(size_t i=0;i<count;++i){
                Shape key;
                for(size_t j=0;j<s.size();++j){size_t v=ix[i*s.size()+j];require(v<s[j]);key.push_back(v);}
                require(result.empty()||result.back().first<key);
                auto q=parse(val[i]);require(q!=0);
                result.emplace_back(std::move(key),std::move(q));
            }return result;
        };
        // Precompute the right-hand free coordinates once, and the left-hand
        // free coordinates once per input entry. Preserve canonical traversal
        // and the transient output cap, including exact cancellation.
        struct Match {
            const Entry* entry;
            Shape free;
        };
        auto A = load(a, ai, av, an);
        auto B = load(b, bi, bv, bn);
        // Rank-two A*B: use machine integers only when a conservative
        // absolute bound proves every product and partial sum fits int64.
        // Otherwise preserve the generic rational path and its budgets.
        if (ar == 2 && br == 2 && ax == Shape{1} && bx == Shape{0}) {
            constexpr uint64_t limit = std::numeric_limits<int64_t>::max();
            uint64_t max_a = 0, max_b = 0;
            auto integers = [&](const std::vector<Entry>& input,
                                std::vector<int64_t>& values, uint64_t& maximum) {
                values.reserve(input.size());
                for (const auto& item : input) {
                    const auto& q = item.second;
                    if (q.get_den() != 1 || !mpz_fits_slong_p(q.get_num_mpz_t())) return false;
                    const long v = mpz_get_si(q.get_num_mpz_t());
                    if (v == std::numeric_limits<long>::min()) return false;
                    const uint64_t magnitude = static_cast<uint64_t>(v < 0 ? -v : v);
                    if (magnitude > limit) return false;
                    maximum = std::max(maximum, magnitude);
                    values.push_back(static_cast<int64_t>(v));
                }
                return true;
            };
            std::vector<int64_t> av64, bv64;
            if (integers(A, av64, max_a) && integers(B, bv64, max_b) &&
                (!max_a || !max_b || (max_a <= limit / max_b &&
                                      max_a * max_b <= limit / a[1]))) {
                // Canonical COO input is already row-major; construct B's
                // compressed row offsets, with a reusable dense row workspace.
                std::vector<size_t> rows(b[0] + 1, 0);
                for (const auto& item : B) ++rows[item.first[0] + 1];
                for (size_t i = 1; i < rows.size(); ++i) rows[i] += rows[i-1];
                std::vector<int64_t> sums(b[1], 0);
                std::vector<unsigned char> seen(b[1], 0);
                std::vector<size_t> touched;
                size_t live = 0, pos = 0;
                std::string text;
                while (pos < A.size()) {
                    const size_t row = A[pos].first[0];
                    while (pos < A.size() && A[pos].first[0] == row) {
                        const size_t k = A[pos].first[1];
                        for (size_t j = rows[k]; j < rows[k+1]; ++j) {
                            require(work > 0);
                            --work;
                            const size_t col = B[j].first[1];
                            if (!seen[col]) { seen[col] = 1; touched.push_back(col); }
                            const int64_t old = sums[col];
                            const int64_t next = old + av64[pos] * bv64[j];
                            if (old == 0 && next != 0) { require(live < cap); ++live; }
                            else if (old != 0 && next == 0) --live;
                            sums[col] = next;
                        }
                        ++pos;
                    }
                    std::sort(touched.begin(), touched.end());
                    for (auto col : touched) {
                        if (sums[col]) {
                            append_output(text, std::to_string(row));
                            append_output(text, ',');
                            append_output(text, std::to_string(col));
                            append_output(text, '\n');
                            append_output(text, std::to_string(sums[col]));
                            append_output(text, '\n');
                        }
                        sums[col] = 0;
                        seen[col] = 0;
                    }
                    touched.clear();
                }
                return text;
            }
        }
        auto project = [](const Shape& ix, const Shape& axes) {
            Shape key;
            key.reserve(axes.size());
            for (auto i : axes) key.push_back(ix[i]);
            return key;
        };
        std::map<Shape, std::vector<Match>> grouped;
        for (const auto& item : B) {
            grouped[project(item.first, bx)].push_back({&item, project(item.first, bf)});
        }
        std::map<Shape, Rational> result;
        for (const auto& x : A) {
            auto it = grouped.find(project(x.first, ax));
            if (it == grouped.end()) continue;
            const auto prefix = project(x.first, af);
            for (const auto& match : it->second) {
                require(work > 0);
                --work;
                Shape key;
                key.reserve(prefix.size() + match.free.size());
                key.insert(key.end(), prefix.begin(), prefix.end());
                key.insert(key.end(), match.free.begin(), match.free.end());
                auto prev = result.lower_bound(key);
                Rational term = x.second * match.entry->second;
                bound(term);
                if (prev != result.end() && prev->first == key) {
                    prev->second += term;
                    bound(prev->second);
                    if (prev->second == 0) result.erase(prev);
                } else {
                    require(result.size() < cap);
                    result.emplace_hint(prev, std::move(key), std::move(term));
                }
            }
        }
        std::string text;
        for(const auto& item:result){
            for(size_t j=0;j<item.first.size();++j){if(j)append_output(text,',');append_output(text,std::to_string(item.first[j]));}
            append_output(text,'\n');append_output(text,item.second.get_str());append_output(text,'\n');
        }
        return text;
    });
}

namespace {
struct PadicBall { int64_t v,n; Z u; };
void ball_exp(int64_t n) { require(n>=-4095&&n<=4095); }
Z ball_mod(uint32_t p,int64_t k) {
    require(k>=0&&k<=4095);
    // Avoid constructing an oversized modulus even temporarily.
    unsigned int log_floor=0; for(uint32_t q=p;q>1;q>>=1) ++log_floor;
    require(k*log_floor<4096);
    Z m;mpz_ui_pow_ui(m.get_mpz_t(),p,static_cast<unsigned long>(k));
    require(mpz_sizeinbase(m.get_mpz_t(),2)<=bits);return m;
}
Z ball_residue(Z x,const Z& m){mpz_mod(x.get_mpz_t(),x.get_mpz_t(),m.get_mpz_t());return x;}
Z ball_inverse(const Z& x,const Z& m){Z r;require(mpz_invert(r.get_mpz_t(),x.get_mpz_t(),m.get_mpz_t())!=0);return r;}
PadicBall ball_read(uint32_t p,int64_t v,int64_t n,const char* u){
    ball_exp(v);ball_exp(n);require(v<=n);Z z=parse_integer(u);
    if(v==n)require(z==0);
    else require(z>0&&z<ball_mod(p,n-v)&&!mpz_divisible_ui_p(z.get_mpz_t(),p));
    return {v,n,z};
}
PadicBall ball_normal(uint32_t p,int64_t v,int64_t n,Z u){
    ball_exp(v);ball_exp(n);
    if(v>=n)return {n,n,0};
    u=ball_residue(u,ball_mod(p,n-v));
    if(u==0)return {n,n,0};
    Z prime_z(p),unit;
    auto removed=mpz_remove(unit.get_mpz_t(),u.get_mpz_t(),prime_z.get_mpz_t());
    return {v+static_cast<int64_t>(removed),n,unit};
}
std::string ball_string(const PadicBall& a){return std::to_string(a.v)+"\n"+std::to_string(a.n)+"\n"+a.u.get_str()+"\n";}
}
extern "C" int gtc_padic_ball(const char* x,uint32_t p,int32_t n,char** out){
    return string_result(out,[&]{
        prime(p);ball_exp(n);auto q=parse(x);
        if(q==0)return ball_string({n,n,0});
        Z a,b,pp(p);
        auto va=mpz_remove(a.get_mpz_t(),q.get_num_mpz_t(),pp.get_mpz_t());
        auto vb=mpz_remove(b.get_mpz_t(),q.get_den_mpz_t(),pp.get_mpz_t());
        auto v=static_cast<int64_t>(va)-static_cast<int64_t>(vb);
        if(v>=n)return ball_string({n,n,0});
        ball_exp(v);Z m=ball_mod(p,n-v);
        return ball_string({v,n,ball_residue(a*ball_inverse(b,m),m)});
    });
}
extern "C" int gtc_padic_ball_op(uint32_t p,int32_t av,int32_t an,const char* au,
                                  int32_t bv,int32_t bn,const char* bu,int operation,char** out){
    return string_result(out,[&]{
        prime(p);require(operation>=0&&operation<=4);require((operation==3)==(bu==nullptr));
        auto a=ball_read(p,av,an,au);
        if(operation==3){require(a.u!=0);return ball_string(ball_normal(p,-a.v,a.n-2*a.v,ball_inverse(a.u,ball_mod(p,a.n-a.v))));}
        auto b=ball_read(p,bv,bn,bu);
        if(operation<=1){
            auto n=std::min(a.n,b.n),v=std::min({a.v,b.v,n});
            if(v==n)return ball_string({n,n,0});
            Z mod=ball_mod(p,n-v),x=0,y=0;
            if(a.v<n)x=ball_residue(a.u*ball_mod(p,a.v-v),mod);
            if(b.v<n)y=ball_residue(b.u*ball_mod(p,b.v-v),mod);
            if(operation==0)x+=y;else x-=y;
            return ball_string(ball_normal(p,v,n,x));
        }
        if(operation==2)return ball_string(ball_normal(p,a.v+b.v,std::min(a.n+b.v,b.n+a.v),a.u*b.u));
        require(b.u!=0);
        auto v=a.v-b.v,n=std::min(a.n-b.v,b.n+a.v-2*b.v);
        if(a.u==0)return ball_string(ball_normal(p,v,n,0));
        return ball_string(ball_normal(p,v,n,a.u*ball_inverse(b.u,ball_mod(p,n-v))));
    });
}

extern "C" int gtc_mean_width_bounds(const char*const* coords,size_t sites,size_t dim,char** out) {
    return string_result(out,[&]{
        require(coords&&sites>0&&sites<=4096&&dim>0&&dim<=rank_limit);
        std::vector<Rational> lo(dim),hi(dim);
        for(size_t i=0;i<sites;++i)for(size_t j=0;j<dim;++j){
            auto x=parse(coords[i*dim+j]);
            if(i==0){lo[j]=x;hi[j]=x;}
            else {lo[j]=std::min(lo[j],x);hi[j]=std::max(hi[j],x);}
        }
        Rational largest=0,total=0;
        for(size_t j=0;j<dim;++j){
            Rational r=hi[j]-lo[j];bound(r);largest=std::max(largest,r);total+=r;
        }
        Rational a=dim%2?Rational(1):Rational(7,11), b=dim%2?Rational(1):Rational(2,3);
        for(size_t k=dim%2?1:2;k<dim;k+=2){a*=Rational(k,k+1);b*=Rational(k,k+1);}
        return hex_q(a*largest)+"\n"+hex_q(b*total)+"\n";
    });
}

extern "C" int gtc_dot_i64_batch(const int64_t* a,const int64_t* b,size_t count,size_t width,uint64_t work,char** out) {
    return string_result(out,[&]{
        require(a&&b&&count>0&&width>0&&count<=entries/width&&work<=work_limit);
        require(reinterpret_cast<uintptr_t>(a)%alignof(int64_t)==0&&reinterpret_cast<uintptr_t>(b)%alignof(int64_t)==0);
        const size_t n=count*width;
        require(n<=work);
        const size_t bytes=n*2*sizeof(int64_t);
        if(bytes>input_remaining)throw InputBudgetExceeded{};
        input_remaining-=bytes;
        // Import all 64 bits, including INT64_MIN, without signed overflow.
        auto integer=[](int64_t x){
            uint64_t magnitude=x<0?uint64_t(0)-static_cast<uint64_t>(x):static_cast<uint64_t>(x);
            Z z;mpz_import(z.get_mpz_t(),1,1,sizeof(magnitude),0,0,&magnitude);
            if(x<0)z=-z;
            return z;
        };
        std::string result;
        for(size_t i=0;i<count;++i){
            Z sum=0;
            for(size_t j=0;j<width;++j)sum+=integer(a[i*width+j])*integer(b[i*width+j]);
            append_output(result,sum.get_str());append_output(result,'\n');
        }
        return result;
    });
}

// Optional ABI 10 extension. Caller owns buffers; publish only on success.
extern "C" int gtc_csr_matmul_i64(size_t m,size_t k,size_t n,
    const uint32_t* ar,const uint32_t* ac,const int64_t* av,size_t an,
    const uint32_t* br,const uint32_t* bc,const int64_t* bv,size_t bn,
    uint64_t work,size_t cap,uint32_t* cr,uint32_t* cc,int64_t* cv,
    size_t capacity,size_t* count) {
    return guard([&]{
        require(m>0&&m<=entries&&k>0&&k<=entries&&n>0&&n<=entries);
        require(an<=entries&&bn<=entries&&work<=work_limit&&cap<=entries&&capacity<=cap);
        require(ar&&br&&cr&&count&&(!an||(ac&&av))&&(!bn||(bc&&bv))&&(!capacity||(cc&&cv)));
        auto aligned=[](const void* p,size_t a){return reinterpret_cast<uintptr_t>(p)%a==0;};
        require(aligned(ar,alignof(uint32_t))&&aligned(ac,alignof(uint32_t))&&aligned(av,alignof(int64_t))&&
                aligned(br,alignof(uint32_t))&&aligned(bc,alignof(uint32_t))&&aligned(bv,alignof(int64_t))&&
                aligned(cr,alignof(uint32_t))&&aligned(cc,alignof(uint32_t))&&aligned(cv,alignof(int64_t))&&aligned(count,alignof(size_t)));
        const size_t bytes=(m+k+2)*sizeof(uint32_t)+(an+bn)*(sizeof(uint32_t)+sizeof(int64_t));
        if(bytes>input_remaining)throw InputBudgetExceeded{};
        input_remaining-=bytes;
        constexpr uint64_t limit=std::numeric_limits<int64_t>::max();
        auto validate=[&](size_t rows,size_t cols,const uint32_t* rp,const uint32_t* ci,const int64_t* val,size_t nnz){
            require(rp[0]==0&&rp[rows]==nnz);
            if(!nnz){
                require(std::all_of(rp,rp+rows+1,[](uint32_t x){return x==0;}));
                return uint64_t(0);
            }
            uint64_t largest=0;
            for(size_t i=0;i<rows;++i){
                require(rp[i]<=rp[i+1]&&rp[i+1]<=nnz);
                for(size_t j=rp[i];j<rp[i+1];++j){
                    require(ci[j]<cols&&(j==rp[i]||ci[j-1]<ci[j])&&val[j]!=0);
                    require(val[j]!=std::numeric_limits<int64_t>::min());
                    largest=std::max(largest,static_cast<uint64_t>(val[j]<0?-val[j]:val[j]));
                }
            }
            return largest;
        };
        const auto ma=validate(m,k,ar,ac,av,an),mb=validate(k,n,br,bc,bv,bn);
        require(!ma||!mb||(ma<=limit/mb&&ma*mb<=limit/k));
        const size_t row_bytes=(m+1)*sizeof(uint32_t),entry_bytes=sizeof(uint32_t)+sizeof(int64_t);
        check_output(0,row_bytes);
        if(!an||!bn){
            std::fill(cr,cr+m+1,0);*count=0;return;
        }
        // A structural work preflight also gives an upper bound on the
        // number of live nonzeros. When that bound fits the entry budget,
        // the accumulator need not maintain a live counter per product.
        std::vector<uint32_t> row_work(m,0);
        uint64_t total=0;
        size_t structural_cap=0;
        size_t max_row=0;
        for(size_t i=0;i<m;++i){
            uint64_t products=0;
            for(size_t x=ar[i];x<ar[i+1];++x)
                products+=br[ac[x]+1]-br[ac[x]];
            require(products<=work-total);
            total+=products;row_work[i]=static_cast<uint32_t>(products);
            const auto row_cap=static_cast<size_t>(std::min<uint64_t>(products,n));
            structural_cap+=row_cap;max_row=std::max(max_row,row_cap);
        }
        if(!total){
            std::fill(cr,cr+m+1,0);*count=0;return;
        }
        const bool track_live=structural_cap>cap;
        const size_t publish_limit=std::min(capacity,(output_limit-row_bytes)/entry_bytes);
        const bool direct=structural_cap<=publish_limit;
        std::vector<uint32_t> row,col,touched;
        const size_t words=(n+63)/64;
        std::vector<uint64_t> masks(words,0);
        std::vector<int64_t> val,sums(n,0);
        std::vector<unsigned char> seen(n,0);
        // All allocations precede direct publication. The structural bound
        // certifies both transient entries and output capacity; no rejection
        // remains possible in the direct loop. Otherwise use staged outputs.
        if(!direct){row.resize(m+1,0);col.reserve(publish_limit<structural_cap?publish_limit:structural_cap);val.reserve(col.capacity());}
        touched.reserve(max_row);
        size_t live=0;
        auto execute=[&](auto direct_mode){
        size_t written=0;
        auto emit=[&](uint32_t j){
            if(sums[j]){
                if constexpr(decltype(direct_mode)::value){cc[written]=j;cv[written++]=sums[j];}
                else {if(col.size()>=publish_limit)throw OutputBudgetExceeded{};col.push_back(j);val.push_back(sums[j]);}
            }
            sums[j]=0;seen[j]=0;
        };
        // Specialize outside the inner product loop. Dense-row mode avoids
        // touched-index bookkeeping; scan cost is bounded by four times the
        // structural product count. Sparse-row mode sorts touched columns.
        auto accumulate=[&](auto track,auto mode,size_t i){
            for(size_t x=ar[i];x<ar[i+1];++x){
                const size_t first=br[ac[x]],last=br[ac[x]+1];
                const int64_t coefficient=av[x];
                for(size_t y=first;y<last;++y){
                    const auto j=bc[y];
                    if constexpr(decltype(mode)::value==0){
                        if(!seen[j]){seen[j]=1;touched.push_back(j);}
                    } else if constexpr(decltype(mode)::value==2){
                        masks[j/64] |= uint64_t(1) << (j%64);
                    }
                    const int64_t old=sums[j],next=old+coefficient*bv[y];
                    if constexpr(!decltype(direct_mode)::value && decltype(track)::value){
                        if(!old&&next){require(live<cap);++live;}
                        else if(old&&!next)--live;
                    }
                    sums[j]=next;
                }
            }
        };
        if constexpr(decltype(direct_mode)::value)cr[0]=0;
        for(size_t i=0;i<m;++i){
            if(row_work[i]>=(n+3)/4){
                if(track_live)accumulate(std::true_type{},std::integral_constant<int,1>{},i);
                else accumulate(std::false_type{},std::integral_constant<int,1>{},i);
                for(uint32_t j=0;j<n;++j)if(sums[j])emit(j);
            }else if(row_work[i]>=words){
                // A bounded scan of 64-column masks emits sorted columns
                // without sorting touched indices. No scan for empty rows.
                if(track_live)accumulate(std::true_type{},std::integral_constant<int,2>{},i);
                else accumulate(std::false_type{},std::integral_constant<int,2>{},i);
                for(size_t w=0;w<words;++w){
                    auto mask=masks[w];
                    while(mask){
                        const auto j=static_cast<uint32_t>(w*64+__builtin_ctzll(mask));
                        emit(j);mask&=mask-1;
                    }
                    masks[w]=0;
                }
            }else if(row_work[i]){
                if(track_live)accumulate(std::true_type{},std::integral_constant<int,0>{},i);
                else accumulate(std::false_type{},std::integral_constant<int,0>{},i);
                std::sort(touched.begin(),touched.end());
                for(auto j:touched)emit(j);
                touched.clear();
            }
            if constexpr(decltype(direct_mode)::value)cr[i+1]=static_cast<uint32_t>(written);
            else row[i+1]=static_cast<uint32_t>(col.size());
        }
        if constexpr(decltype(direct_mode)::value)*count=written;
        else{
            std::copy(row.begin(),row.end(),cr);
            if(!col.empty()){std::copy(col.begin(),col.end(),cc);std::copy(val.begin(),val.end(),cv);}
            *count=col.size();
        }
        };
        if(direct)execute(std::true_type{});else execute(std::false_type{});
    });
}

namespace {
// Immutable schedule for a fixed canonical CSR pattern. Numeric values are
// supplied separately and independently checked on every execution.
struct CsrSymbolicPlan {
    size_t m,k,n,an,bn;
    std::vector<uint32_t> rows,cols,offsets;
    struct Term { uint32_t b,slot; };
    std::vector<Term> terms;
};
constexpr size_t symbolic_work_limit=1000000;
void plan_input_bytes(size_t bytes){
    if(bytes>input_remaining)throw InputBudgetExceeded{};
    input_remaining-=bytes;
}
bool plan_aligned(const void* p,size_t alignment){
    return reinterpret_cast<uintptr_t>(p)%alignment==0;
}
void plan_pattern(size_t rows,size_t cols,const uint32_t* rp,const uint32_t* ci,size_t nnz){
    require(rp&&(!nnz||ci)&&plan_aligned(rp,alignof(uint32_t))&&plan_aligned(ci,alignof(uint32_t)));
    require(rp[0]==0&&rp[rows]==nnz);
    for(size_t i=0;i<rows;++i){
        require(rp[i]<=rp[i+1]&&rp[i+1]<=nnz);
        for(size_t j=rp[i];j<rp[i+1];++j)
            require(ci[j]<cols&&(j==rp[i]||ci[j-1]<ci[j]));
    }
}
}
extern "C" int gtc_csr_plan_create(size_t m,size_t k,size_t n,
    const uint32_t* ar,const uint32_t* ac,size_t an,
    const uint32_t* br,const uint32_t* bc,size_t bn,
    uint64_t work,size_t cap,void** out,size_t* symbolic_nnz,size_t* products){
    return guard([&]{
        require(out&&symbolic_nnz&&products&&plan_aligned(out,alignof(void*))&&
                plan_aligned(symbolic_nnz,alignof(size_t))&&plan_aligned(products,alignof(size_t)));
        require(m>0&&m<=entries&&k>0&&k<=entries&&n>0&&n<=entries);
        require(an<=entries&&bn<=entries&&work<=work_limit&&cap<=entries);
        plan_input_bytes((m+k+2+an+bn)*sizeof(uint32_t));
        plan_pattern(m,k,ar,ac,an);plan_pattern(k,n,br,bc,bn);
        size_t total=0,structural=0,max_row=0;
        const size_t limit=std::min<uint64_t>(work,symbolic_work_limit);
        std::vector<uint32_t> row_work(m,0);
        for(size_t i=0;i<m;++i){
            size_t products=0;
            for(size_t x=ar[i];x<ar[i+1];++x){
                const size_t count=br[ac[x]+1]-br[ac[x]];
                require(count<=limit-total);total+=count;products+=count;
            }
            row_work[i]=static_cast<uint32_t>(products);
            const size_t row_cap=std::min(products,n);
            structural+=row_cap;max_row=std::max(max_row,row_cap);
        }
        CsrSymbolicPlan plan{m,k,n,an,bn,{},{},{},{}};
        plan.rows.resize(m+1,0);plan.offsets.resize(an+1,0);
        plan.terms.reserve(total);plan.cols.reserve(std::min(cap,structural));
        if(total){
        std::vector<uint32_t> slots(n,0),touched;
        touched.reserve(max_row);
        std::vector<unsigned char> seen(n,0);
        const size_t words=(n+63)/64;
        std::vector<uint64_t> masks(words,0);
        for(size_t i=0;i<m;++i){
            const auto products=row_work[i];
            if(products>=words){
                for(size_t x=ar[i];x<ar[i+1];++x)
                    for(size_t y=br[ac[x]];y<br[ac[x]+1];++y){
                        const auto j=bc[y];masks[j/64]|=uint64_t(1)<<(j%64);
                    }
                for(size_t w=0;w<words;++w){
                    auto mask=masks[w];
                    while(mask){touched.push_back(static_cast<uint32_t>(w*64+__builtin_ctzll(mask)));mask&=mask-1;}
                    masks[w]=0;
                }
            }else{
                for(size_t x=ar[i];x<ar[i+1];++x)
                    for(size_t y=br[ac[x]];y<br[ac[x]+1];++y){
                        const auto j=bc[y];
                        if(!seen[j]){seen[j]=1;touched.push_back(j);}
                    }
                std::sort(touched.begin(),touched.end());
            }
            require(touched.size()<=cap-plan.cols.size());
            for(auto j:touched){slots[j]=static_cast<uint32_t>(plan.cols.size());plan.cols.push_back(j);seen[j]=0;}
            touched.clear();
            for(size_t x=ar[i];x<ar[i+1];++x){
                for(size_t y=br[ac[x]];y<br[ac[x]+1];++y)
                    plan.terms.push_back({static_cast<uint32_t>(y),slots[bc[y]]});
                plan.offsets[x+1]=static_cast<uint32_t>(plan.terms.size());
            }
            plan.rows[i+1]=static_cast<uint32_t>(plan.cols.size());
        }
        }
        auto* result=new CsrSymbolicPlan(std::move(plan));
        *symbolic_nnz=result->cols.size();*products=result->terms.size();*out=result;
    });
}
extern "C" void gtc_csr_plan_free(void* handle){delete static_cast<CsrSymbolicPlan*>(handle);}
extern "C" int gtc_csr_plan_execute(const void* handle,
    const int64_t* av,size_t an,const int64_t* bv,size_t bn,
    uint64_t work,size_t cap,uint32_t* cr,uint32_t* cc,int64_t* cv,
    size_t capacity,size_t* count){
    return guard([&]{
        require(handle&&plan_aligned(handle,alignof(CsrSymbolicPlan)));
        const auto& p=*static_cast<const CsrSymbolicPlan*>(handle);
        require(an==p.an&&bn==p.bn&&work<=work_limit&&cap<=entries&&capacity<=cap);
        require(cr&&count&&(!an||av)&&(!bn||bv)&&(!capacity||(cc&&cv)));
        require(plan_aligned(av,alignof(int64_t))&&plan_aligned(bv,alignof(int64_t))&&
                plan_aligned(cr,alignof(uint32_t))&&plan_aligned(cc,alignof(uint32_t))&&
                plan_aligned(cv,alignof(int64_t))&&plan_aligned(count,alignof(size_t)));
        plan_input_bytes((an+bn)*sizeof(int64_t));
        require(p.terms.size()<=work&&p.cols.size()<=cap);
        if(p.cols.size()>capacity)throw OutputBudgetExceeded{};
        check_output((p.m+1)*sizeof(uint32_t),p.cols.size()*(sizeof(uint32_t)+sizeof(int64_t)));
        auto bound_values=[](const int64_t* v,size_t count){
            uint64_t largest=0;
            bool invalid=false;
            for(size_t i=0;i<count;++i){
                const auto x=v[i];
                invalid |= x==0;
                const auto u=static_cast<uint64_t>(x);
                largest=std::max(largest,x<0?uint64_t(0)-u:u);
            }
            require(!invalid&&largest<=static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
            return largest;
        };
        constexpr uint64_t limit=std::numeric_limits<int64_t>::max();
        const auto ma=bound_values(av,an),mb=bound_values(bv,bn);
        require(!ma||!mb||(ma<=limit/mb&&ma*mb<=limit/p.k));
        std::vector<int64_t> sums(p.cols.size(),0);
        for(size_t x=0;x<an;++x){
            const int64_t coefficient=av[x];
            for(size_t j=p.offsets[x];j<p.offsets[x+1];++j){
                const auto t=p.terms[j];sums[t.slot]+=coefficient*bv[t.b];
            }
        }
        // All potential errors and allocations precede publication.
        size_t written=0;cr[0]=0;
        for(size_t i=0;i<p.m;++i){
            for(size_t j=p.rows[i];j<p.rows[i+1];++j)
                if(sums[j]){cc[written]=p.cols[j];cv[written++]=sums[j];}
            cr[i+1]=static_cast<uint32_t>(written);
        }
        *count=written;
    });
}

// Optional ABI 10 extension: apply a right-associated CSR matrix chain to
// a dense vector without materializing intermediate CSR matrices.
extern "C" int gtc_csr_chain_apply_i64(size_t length,const size_t* dims,
    const uint32_t* const* rows,const uint32_t* const* cols,
    const int64_t* const* values,const size_t* counts,
    const int64_t* vector,size_t vector_length,uint64_t work,
    int64_t* out,size_t out_length){
    return guard([&]{
        require(length>0&&length<=128&&work<=work_limit);
        require(dims&&rows&&cols&&values&&counts&&vector&&out);
        require(plan_aligned(dims,alignof(size_t))&&plan_aligned(counts,alignof(size_t))&&
                plan_aligned(rows,alignof(const uint32_t*))&&plan_aligned(cols,alignof(const uint32_t*))&&
                plan_aligned(values,alignof(const int64_t*))&&plan_aligned(vector,alignof(int64_t))&&
                plan_aligned(out,alignof(int64_t)));
        size_t width=0;
        for(size_t i=0;i<=length;++i){require(dims[i]>0&&dims[i]<=entries);width=std::max(width,dims[i]);}
        require(vector_length==dims[length]&&out_length==dims[0]);
        plan_input_bytes(vector_length*sizeof(int64_t));
        check_output(0,width*sizeof(int64_t));
        constexpr uint64_t limit=std::numeric_limits<int64_t>::max();
        auto magnitude=[](int64_t x){const auto u=static_cast<uint64_t>(x);return x<0?uint64_t(0)-u:u;};
        // Preflight all original inputs and the cumulative structural work.
        uint64_t remaining=work;
        uint64_t maxima[128]={},row_width[128]={};
        for(size_t i=0;i<length;++i){
            const size_t nnz=counts[i];
            require(nnz<=entries&&nnz<=remaining);remaining-=nnz;
            require((!nnz||values[i])&&plan_aligned(values[i],alignof(int64_t)));
            plan_input_bytes((dims[i]+1)*sizeof(uint32_t)+nnz*(sizeof(uint32_t)+sizeof(int64_t)));
            const auto* rp=rows[i];const auto* ci=cols[i];
            require(rp&&(!nnz||ci)&&plan_aligned(rp,alignof(uint32_t))&&plan_aligned(ci,alignof(uint32_t)));
            require(rp[0]==0&&rp[dims[i]]==nnz);
            bool invalid=false;
            if(!nnz){
                require(std::all_of(rp,rp+dims[i]+1,[](uint32_t x){return x==0;}));
            }else if(nnz<=dims[i]/4){
                uint32_t widest=0;
                for(size_t j=0;j<dims[i];++j){
                    const auto first=rp[j],last=rp[j+1];
                    invalid |= first>last;
                    widest=std::max(widest,last-first);
                }
                require(!invalid);
                row_width[i]=widest;
                // Monotone endpoints certify every row offset before access.
                for(size_t x=0;x<nnz;++x)invalid |= ci[x]>=dims[i+1];
                if(widest>1){
                    for(size_t j=0;j<dims[i];++j){
                        const size_t first=rp[j],last=rp[j+1];
                        for(size_t x=first+1;x<last;++x)invalid |= ci[x-1]>=ci[x];
                    }
                }
                require(!invalid);
            }else{
                for(size_t j=0;j<dims[i];++j){
                    const size_t first=rp[j],last=rp[j+1];
                    require(first<=last&&last<=nnz);
                    row_width[i]=std::max<uint64_t>(row_width[i],last-first);
                    if(first==last)continue;
                    invalid |= ci[last-1]>=dims[i+1];
                    for(size_t x=first+1;x<last;++x)invalid |= ci[x-1]>=ci[x];
                }
                require(!invalid);
            }
            bool zero=false;
            for(size_t j=0;j<nnz;++j){zero|=values[i][j]==0;maxima[i]=std::max(maxima[i],magnitude(values[i][j]));}
            require(!zero&&maxima[i]<=limit);
        }
        uint64_t current_max=0;
        for(size_t j=0;j<vector_length;++j)current_max=std::max(current_max,magnitude(vector[j]));
        require(current_max<=limit);
        // Original vector is borrowed. All inputs have been validated; a zero
        // intermediate stays zero through every remaining stage.
        if(!current_max){std::fill_n(out,out_length,int64_t(0));return;}
        std::unique_ptr<int64_t[]> scratch(length>1?new int64_t[2*width]:nullptr);
        const int64_t* current=vector;
        int64_t* next=scratch.get();
        for(size_t i=length;i-->0;){
            const auto ma=maxima[i],mb=current_max,rw=row_width[i];
            require(!ma||!mb||(!rw||(ma<=limit/mb&&ma*mb<=limit/rw)));
            if(!ma||!mb){std::fill_n(out,out_length,int64_t(0));return;}
            // Final stage has no remaining failure path. Its arithmetic is
            // certified before publication; only intermediate stages use scratch.
            if(i==0)next=out;
            current_max=0;
            const auto* rp=rows[i];const auto* ci=cols[i];const auto* v=values[i];
            for(size_t row=0;row<dims[i];++row){
                int64_t sum=0;
                for(size_t j=rp[row];j<rp[row+1];++j)sum+=v[j]*current[ci[j]];
                next[row]=sum;
                if(i)current_max=std::max(current_max,magnitude(sum));
            }
            if(!i)return;
            if(!current_max){std::fill_n(out,out_length,int64_t(0));return;}
            current=next;next=(next==scratch.get()?scratch.get()+width:scratch.get());
        }
    });
}

namespace {
// Owned numeric chain: original matrices can be released or changed after
// preparation. No cached caller pointers or shared mutable work buffers.
struct PreparedChainStage {
    size_t m,n;
    uint64_t max_coefficient=0,max_row_width=0,max_input=0;
    bool compact=false,skip_zero_rows=false;
    std::vector<uint32_t> offsets,columns,active,live_rows;
    std::vector<int64_t> coefficients;
};
struct PreparedChain {
    size_t width=0,work=0,payload=0,scratch_width=0;
    std::vector<PreparedChainStage> stages;
    bool projected=false;
    std::vector<uint32_t> input_coordinates;
};
uint64_t chain_magnitude(int64_t x){
    const auto u=static_cast<uint64_t>(x);
    return x<0?uint64_t(0)-u:u;
}
}
static int chain_plan_create_impl(size_t length,const size_t* dims,
    const uint32_t* const* rows,const uint32_t* const* cols,
    const int64_t* const* values,const size_t* counts,uint64_t work,
    void** handle,size_t* retained_payload,bool projected){
    return guard([&]{
        require(length>0&&length<=128&&work<=work_limit);
        require(dims&&rows&&cols&&values&&counts&&handle&&retained_payload);
        require(plan_aligned(dims,alignof(size_t))&&plan_aligned(counts,alignof(size_t))&&
                plan_aligned(rows,alignof(const uint32_t*))&&plan_aligned(cols,alignof(const uint32_t*))&&
                plan_aligned(values,alignof(const int64_t*))&&plan_aligned(handle,alignof(void*))&&
                plan_aligned(retained_payload,alignof(size_t)));
        auto p=std::make_unique<PreparedChain>();
        for(size_t i=0;i<=length;++i){
            require(dims[i]>0&&dims[i]<=entries);
            p->width=std::max(p->width,dims[i]);
        }
        p->stages.reserve(length);
        for(size_t i=0;i<length;++i){
            const size_t m=dims[i],n=dims[i+1],nnz=counts[i];
            require(nnz<=entries&&nnz<=work-p->work);
            p->work+=nnz;
            plan_input_bytes((m+1)*sizeof(uint32_t)+nnz*(sizeof(uint32_t)+sizeof(int64_t)));
            require((!nnz||values[i])&&plan_aligned(values[i],alignof(int64_t)));
            const auto* rp=rows[i];const auto* ci=cols[i];
            require(rp&&(!nnz||ci)&&plan_aligned(rp,alignof(uint32_t))&&plan_aligned(ci,alignof(uint32_t)));
            require(rp[0]==0&&rp[m]==nnz);
            PreparedChainStage s{};s.m=m;s.n=n;
            size_t active=0;
            bool invalid=false;
            if(!nnz){require(std::all_of(rp,rp+m+1,[](uint32_t x){return x==0;}));}
            else if(nnz<=m/4){
                for(size_t j=0;j<m;++j){
                    const auto a=rp[j],b=rp[j+1];invalid|=a>b;
                    active+=a!=b;s.max_row_width=std::max<uint64_t>(s.max_row_width,b-a);
                }
                require(!invalid);
                for(size_t j=0;j<nnz;++j)invalid|=ci[j]>=n;
                if(s.max_row_width>1)for(size_t row=0;row<m;++row)
                    for(size_t j=static_cast<size_t>(rp[row])+1;j<rp[row+1];++j)invalid|=ci[j-1]>=ci[j];
            }else{
                for(size_t row=0;row<m;++row){
                    const size_t a=rp[row],b=rp[row+1];require(a<=b&&b<=nnz);
                    active+=a!=b;s.max_row_width=std::max<uint64_t>(s.max_row_width,b-a);
                    if(a!=b){invalid|=ci[b-1]>=n;for(size_t j=a+1;j<b;++j)invalid|=ci[j-1]>=ci[j];}
                }
            }
            for(size_t j=0;j<nnz;++j){
                invalid|=values[i][j]==0;
                s.max_coefficient=std::max(s.max_coefficient,chain_magnitude(values[i][j]));
            }
            require(!invalid&&s.max_coefficient<=static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
            if(nnz){
                s.max_input=(static_cast<uint64_t>(std::numeric_limits<int64_t>::max())/s.max_row_width)/s.max_coefficient;
                s.columns.assign(cols[i],cols[i]+nnz);
                s.coefficients.assign(values[i],values[i]+nnz);
                s.compact=active<=m/4;
                if(s.compact){
                    s.active.reserve(active);s.offsets.reserve(active+1);s.offsets.push_back(0);
                    for(size_t j=0;j<m;++j)if(rows[i][j]!=rows[i][j+1]){
                        s.active.push_back(static_cast<uint32_t>(j));s.offsets.push_back(rows[i][j+1]);
                    }
                }else s.offsets.assign(rows[i],rows[i]+m+1);
            }
            p->payload+=(s.offsets.size()+s.columns.size()+s.active.size())*sizeof(uint32_t)
                        +s.coefficients.size()*sizeof(int64_t);
            p->stages.push_back(std::move(s));
        }
        // For intermediate compact stages, store one slot per active row
        // and one shared zero slot for all structurally absent rows. Remap
        // the consuming stage's columns once; original work and bounds stay.
        if(!projected)for(size_t i=1;i<length;++i){
            const auto& producer=p->stages[i];
            auto& consumer=p->stages[i-1];
            if(!producer.max_coefficient)continue;
            const size_t slots=producer.compact?producer.active.size()+1:producer.m;
            p->scratch_width=std::max(p->scratch_width,slots);
            if(producer.compact&&!consumer.columns.empty()){
                std::vector<uint32_t> map(producer.m,static_cast<uint32_t>(producer.active.size()));
                for(size_t j=0;j<producer.active.size();++j)map[producer.active[j]]=static_cast<uint32_t>(j);
                for(auto& col:consumer.columns)col=map[col];
            }
        }
        p->projected=projected;
        if(projected){
            // Right-to-left support propagation. Discard only provably zero
            // products and intermediate rows. Keep original arithmetic bounds,
            // structural work, and final coordinate layout unchanged.
            const size_t original_payload=p->payload;
            p->scratch_width=0;
            for(size_t i=length;i-->1;){
                auto& producer=p->stages[i];
                auto& consumer=p->stages[i-1];
                if(!producer.max_coefficient)continue;
                const size_t nr=producer.compact?producer.active.size():producer.m;
                size_t live_count=0;
                for(size_t row=0;row<nr;++row)live_count+=producer.offsets[row]!=producer.offsets[row+1];
                const bool compact=producer.compact||live_count<=producer.m/4;
                const bool shrink=compact&&live_count<nr;
                if(!shrink&&!producer.compact&&live_count==nr){
                    p->scratch_width=std::max(p->scratch_width,nr);continue;
                }
                if(i==1&&!compact&&live_count>=nr-nr/8){
                    p->scratch_width=std::max(p->scratch_width,nr);continue;
                }
                const auto absent=std::numeric_limits<uint32_t>::max();
                std::vector<uint32_t> map(producer.m,absent);
                size_t pos=0;
                for(size_t row=0;row<nr;++row)if(producer.offsets[row]!=producer.offsets[row+1]){
                    map[producer.compact?producer.active[row]:row]=static_cast<uint32_t>(shrink?pos:row);
                    if(shrink){
                        const auto original=producer.compact?producer.active[row]:static_cast<uint32_t>(row);
                        if(producer.compact)producer.active[pos]=original;
                        else producer.active.push_back(original);
                        producer.offsets[pos+1]=producer.offsets[row+1];
                    }
                    ++pos;
                }
                if(shrink){
                    producer.compact=true;
                    producer.active.resize(live_count);producer.offsets.resize(live_count+1);
                }
                p->scratch_width=std::max(p->scratch_width,producer.compact?producer.active.size()+1:producer.m);
                if(consumer.columns.empty())continue;
                size_t write=0,first=0;
                for(size_t row=0;row+1<consumer.offsets.size();++row){
                    const size_t end=consumer.offsets[row+1];
                    for(size_t j=first;j<end;++j){
                        const auto slot=map[consumer.columns[j]];
                        if(slot!=absent){consumer.columns[write]=slot;consumer.coefficients[write++]=consumer.coefficients[j];}
                    }
                    consumer.offsets[row+1]=static_cast<uint32_t>(write);
                    first=end;
                }
                consumer.columns.resize(write);consumer.coefficients.resize(write);
            }
            // Logical payload excludes spare vector capacity, as before.
            p->payload=0;
            for(const auto& s:p->stages)p->payload+=(s.offsets.size()+s.columns.size()+s.active.size())*sizeof(uint32_t)
                    +s.coefficients.size()*sizeof(int64_t);
            // Preserve original projected output coordinates. Add a live-row
            // index only when its logical payload fits within the savings.
            auto& first=p->stages.front();
            if(first.max_coefficient){
                const size_t nr=first.compact?first.active.size():first.m;
                size_t live=0;
                for(size_t row=0;row<nr;++row)live+=first.offsets[row]!=first.offsets[row+1];
                if(live<=nr/2&&p->payload<=original_payload&&live<=(original_payload-p->payload)/sizeof(uint32_t)){
                    first.skip_zero_rows=true;first.live_rows.reserve(live);
                    for(size_t row=0;row<nr;++row)if(first.offsets[row]!=first.offsets[row+1])
                        first.live_rows.push_back(static_cast<uint32_t>(row));
                    p->payload+=first.live_rows.size()*sizeof(uint32_t);
                }
            }
            // Fixed input projection: all omitted original coordinates are zero.
            auto& last=p->stages.back();
            if(!last.columns.empty()){
                std::vector<uint32_t> map(last.n,0);
                if(last.n<=last.columns.size()*8){
                    for(auto col:last.columns)map[col]=1;
                    p->input_coordinates.reserve(std::min(last.n,last.columns.size()));
                    for(size_t j=0;j<last.n;++j)if(map[j]){
                        map[j]=static_cast<uint32_t>(p->input_coordinates.size());
                        p->input_coordinates.push_back(static_cast<uint32_t>(j));
                    }
                }else{
                    p->input_coordinates=last.columns;
                    std::sort(p->input_coordinates.begin(),p->input_coordinates.end());
                    p->input_coordinates.erase(std::unique(p->input_coordinates.begin(),p->input_coordinates.end()),p->input_coordinates.end());
                    for(size_t j=0;j<p->input_coordinates.size();++j)map[p->input_coordinates[j]]=static_cast<uint32_t>(j);
                }
                for(auto& col:last.columns)col=map[col];
            }
            p->payload+=p->input_coordinates.size()*sizeof(uint32_t);
        }
        *retained_payload=p->payload;
        *handle=p.release();
    });
}
extern "C" int gtc_csr_chain_plan_create(size_t length,const size_t* dims,
    const uint32_t* const* rows,const uint32_t* const* cols,const int64_t* const* values,
    const size_t* counts,uint64_t work,void** handle,size_t* retained_payload){
    return chain_plan_create_impl(length,dims,rows,cols,values,counts,work,handle,retained_payload,false);
}
extern "C" int gtc_csr_chain_projected_create(size_t length,const size_t* dims,
    const uint32_t* const* rows,const uint32_t* const* cols,const int64_t* const* values,
    const size_t* counts,uint64_t work,void** handle,size_t* retained_payload){
    return chain_plan_create_impl(length,dims,rows,cols,values,counts,work,handle,retained_payload,true);
}
namespace {
size_t projected_output_count(const PreparedChain& p){
    const auto& s=p.stages.front();
    return !s.max_coefficient?0:s.compact?s.active.size():s.m;
}
// The single definition of which rows a chain stage computes, where each
// result goes, and what must be zeroed first. Every stage implementation
// (single vector, scalar batch, each AVX-512 int64 width, int32 and the int32
// prefix) uses it, so the layout contract with plan creation lives here once.
//  - Intermediate stage: computed row q writes slot q. A compact intermediate
//    also owns one shared zero slot at active.size(), which the next stage
//    reads for every structurally absent row (see scratch_width).
//  - Final stage of a full chain: a compact stage scatters row q to its
//    original row active[q] over a zeroed output; a full stage writes row q.
//  - Final stage of a projected chain: writes every projected row, or only
//    live rows over a zeroed output when skip_zero_rows is set.
// Slots are `width` elements wide (one per batch vector).
struct StageRows {
    size_t count;             // rows to compute
    const uint32_t* live;     // row ids to compute, or nullptr for 0..count-1
    const uint32_t* scatter;  // destination per computed row, or nullptr
    size_t row(size_t q) const { return live?live[q]:q; }
    size_t destination(size_t row) const { return scatter?scatter[row]:row; }
};
// Always inlined: as an out-of-line call its 24-byte result lives in memory,
// and the AVX-512 kernels' may_alias stores force reloads of it on every row
// (measured 7.5% slower on the 32-vector int32 path).
template<class T>
inline __attribute__((always_inline))
StageRows stage_rows(const PreparedChainStage& s,T* next,size_t width,bool final_stage,bool projected){
    const size_t full=s.compact?s.active.size():s.m;
    if(!final_stage){
        if(s.compact)std::fill_n(next+s.active.size()*width,width,T(0));
        return {full,nullptr,nullptr};
    }
    if(!projected){
        if(!s.compact)return {full,nullptr,nullptr};
        std::fill_n(next,s.m*width,T(0));
        return {full,nullptr,s.active.data()};
    }
    if(!s.skip_zero_rows)return {full,nullptr,nullptr};
    std::fill_n(next,full*width,T(0));
    return {s.live_rows.size(),s.live_rows.data(),nullptr};
}
}
// Caller supplies either both null coordinate buffers for a size query, or
// both appropriately sized buffers (null is valid for an empty coordinate set).
extern "C" int gtc_csr_chain_projected_coordinates(const void* handle,
    uint32_t* in,size_t in_capacity,uint32_t* out,size_t out_capacity,
    size_t* in_count,size_t* out_count){
    return guard([&]{
        require(handle&&plan_aligned(handle,alignof(PreparedChain))&&in_count&&out_count);
        require(plan_aligned(in_count,alignof(size_t))&&plan_aligned(out_count,alignof(size_t)));
        const auto& p=*static_cast<const PreparedChain*>(handle);require(p.projected);
        const size_t ni=p.input_coordinates.size(),no=projected_output_count(p);
        if(in||out||in_capacity||out_capacity){
            require((!ni||in)&&(!no||out)&&plan_aligned(in,alignof(uint32_t))&&plan_aligned(out,alignof(uint32_t)));
            if(in_capacity<ni||out_capacity<no)throw OutputBudgetExceeded{};
            check_output(0,(ni+no)*sizeof(uint32_t));
            if(ni)std::copy(p.input_coordinates.begin(),p.input_coordinates.end(),in);
            const auto& s=p.stages.front();
            if(no){if(s.compact)std::copy(s.active.begin(),s.active.end(),out);
                else for(size_t i=0;i<no;++i)out[i]=static_cast<uint32_t>(i);}
        }
        *in_count=ni;*out_count=no;
    });
}
extern "C" void gtc_csr_chain_plan_free(void* handle){delete static_cast<PreparedChain*>(handle);}
extern "C" int gtc_csr_chain_plan_execute(const void* handle,const int64_t* vector,
    size_t vector_length,uint64_t work,int64_t* out,size_t out_length){
    return guard([&]{
        require(handle&&plan_aligned(handle,alignof(PreparedChain))&&vector&&out);
        require(plan_aligned(vector,alignof(int64_t))&&plan_aligned(out,alignof(int64_t)));
        const auto& p=*static_cast<const PreparedChain*>(handle);
        require(!p.projected);
        const size_t length=p.stages.size(),width=p.width;
        require(vector_length==p.stages.back().n&&out_length==p.stages.front().m);
        require(work<=work_limit&&p.work<=work);
        plan_input_bytes(vector_length*sizeof(int64_t));
        check_output(0,width*sizeof(int64_t));
        constexpr uint64_t limit=std::numeric_limits<int64_t>::max();
        uint64_t current_max=0;
        for(size_t j=0;j<vector_length;++j)current_max=std::max(current_max,chain_magnitude(vector[j]));
        require(current_max<=limit);
        if(!current_max){std::fill_n(out,out_length,int64_t(0));return;}
        std::unique_ptr<int64_t[]> scratch(length>1?new int64_t[2*p.scratch_width]:nullptr);
        const int64_t* current=vector;
        int64_t* next=scratch.get();
        for(size_t i=length;i-->0;){
            const auto& s=p.stages[i];
            const auto ma=s.max_coefficient,mb=current_max;
            require(!ma||mb<=s.max_input);
            if(!ma||!mb){std::fill_n(out,out_length,int64_t(0));return;}
            if(!i)next=out;
            current_max=0;
            const auto* rp=s.offsets.data();const auto* ci=s.columns.data();
            const auto* v=s.coefficients.data();
            // Compact rows need only a contiguous zero fill and nonempty row
            // products; canonical full CSR stays preferable for denser rows.
            const auto rows=stage_rows(s,next,1,i==0,false);
            for(size_t q=0;q<rows.count;++q){
                const size_t row=rows.row(q);
                int64_t sum=0;
                for(size_t j=rp[row];j<rp[row+1];++j)sum+=v[j]*current[ci[j]];
                next[rows.destination(row)]=sum;
                if(i)current_max=std::max(current_max,chain_magnitude(sum));
            }
            if(!i)return;
            if(!current_max){std::fill_n(out,out_length,int64_t(0));return;}
            current=next;next=(next==scratch.get()?scratch.get()+p.scratch_width:scratch.get());
        }
    });
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(GTC_DISABLE_BATCH_SIMD)
#include <immintrin.h>
namespace {
bool batch_simd_available(){
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq");
}
__attribute__((target("avx512f,avx512dq")))
uint64_t batch_magnitude_max(const int64_t* x,size_t count){
    auto maximum=_mm512_setzero_si512();
    size_t i=0;
    for(;i+8<=count;i+=8){
        const auto v=_mm512_loadu_si512(x+i);
        const auto abs=_mm512_abs_epi64(v);
        maximum=_mm512_max_epu64(maximum,abs);
    }
    alignas(64) uint64_t lanes[8];_mm512_storeu_si512(lanes,maximum);
    uint64_t result=*std::max_element(lanes,lanes+8);
    for(;i<count;++i)result=std::max(result,chain_magnitude(x[i]));
    return result;
}
template<size_t Lanes>
__attribute__((target("avx512f,avx512dq")))
uint64_t batch_stage_simd(const PreparedChainStage& s,const int64_t* current,int64_t* next,bool need_max,bool projected_final){
    static_assert(Lanes>=8&&Lanes%8==0&&Lanes<=max_batch_lanes,"whole 8-lane int64 groups within the batch cap");
    const auto* rp=s.offsets.data();const auto* ci=s.columns.data();const auto* v=s.coefficients.data();
    const auto rows=stage_rows(s,next,Lanes,!need_max,projected_final);
    auto maximum=_mm512_setzero_si512();
    for(size_t q=0;q<rows.count;++q){
        const size_t row=rows.row(q);
        __m512i sums[Lanes/8];
        for(auto& sum:sums)sum=_mm512_setzero_si512();
        for(size_t j=rp[row];j<rp[row+1];++j){
            const auto* x=current+ci[j]*Lanes;
            const auto a=_mm512_set1_epi64(v[j]);
            for(size_t t=0;t<Lanes/8;++t)sums[t]=_mm512_add_epi64(sums[t],_mm512_mullo_epi64(a,_mm512_loadu_si512(x+8*t)));
        }
        auto* dst=next+rows.destination(row)*Lanes;
        for(size_t t=0;t<Lanes/8;++t){
            _mm512_storeu_si512(dst+8*t,sums[t]);
            if(need_max){
                const auto abs=_mm512_abs_epi64(sums[t]);
                maximum=_mm512_max_epu64(maximum,abs);
            }
        }
    }
    alignas(64) uint64_t lanes[8];_mm512_storeu_si512(lanes,maximum);
    return *std::max_element(lanes,lanes+8);
}
// Vectorize arbitrary lane counts with full 8-lane groups and a masked tail.
// A tail load/store never accesses elements past the logical block row.
__attribute__((target("avx512f,avx512dq")))
uint64_t batch_stage_simd_dynamic(const PreparedChainStage& s,const int64_t* current,int64_t* next,
                                  size_t stride,bool need_max,bool projected_final){
    // sums[] holds one register per 8-lane group plus a masked tail group and
    // is sized from the batch cap, so raising the cap grows it. The only
    // caller rejects vector_count>max_batch_lanes before dispatch. This is a
    // debug/sanitizer assertion on purpose: a throwing check here made GCC 13
    // compile the kernel 1.2-1.45x slower at 17 and 33 vectors.
    constexpr size_t max_groups=(max_batch_lanes+7)/8;
    assert(stride>=1&&stride<=max_batch_lanes);
    const auto* rp=s.offsets.data();const auto* ci=s.columns.data();const auto* v=s.coefficients.data();
    const auto rows=stage_rows(s,next,stride,!need_max,projected_final);
    const size_t groups=stride/8,tail=stride%8;
    const auto mask=static_cast<__mmask8>((1u<<tail)-1u);
    auto maximum=_mm512_setzero_si512();
    for(size_t q=0;q<rows.count;++q){
        const size_t row=rows.row(q);
        auto* dst=next+rows.destination(row)*stride;
        __m512i sums[max_groups];
        for(size_t t=0;t<groups+size_t(tail!=0);++t)sums[t]=_mm512_setzero_si512();
        for(size_t j=rp[row];j<rp[row+1];++j){
            const auto* x=current+ci[j]*stride;
            const auto a=_mm512_set1_epi64(v[j]);
            for(size_t t=0;t<groups;++t)sums[t]=_mm512_add_epi64(sums[t],_mm512_mullo_epi64(a,_mm512_loadu_si512(x+8*t)));
            if(tail)sums[groups]=_mm512_add_epi64(sums[groups],_mm512_mullo_epi64(a,_mm512_maskz_loadu_epi64(mask,x+8*groups)));
        }
        for(size_t t=0;t<groups;++t){
            _mm512_storeu_si512(dst+8*t,sums[t]);
            if(need_max)maximum=_mm512_max_epu64(maximum,_mm512_abs_epi64(sums[t]));
        }
        if(tail){
            _mm512_mask_storeu_epi64(dst+8*groups,mask,sums[groups]);
            if(need_max)maximum=_mm512_max_epu64(maximum,_mm512_abs_epi64(sums[groups]));
        }
    }
    alignas(64) uint64_t lanes[8];_mm512_storeu_si512(lanes,maximum);
    return *std::max_element(lanes,lanes+8);
}
// Four int64 lanes fit a 256-bit register; AVX-512VL+DQ provides
// exact low-half 64-bit multiplication without a masked 512-bit load.
__attribute__((target("avx512f,avx512dq,avx512vl")))
uint64_t batch_stage_simd4(const PreparedChainStage& s,const int64_t* current,int64_t* next,bool need_max,bool projected_final){
    const auto* rp=s.offsets.data();const auto* ci=s.columns.data();const auto* v=s.coefficients.data();
    const auto rows=stage_rows(s,next,4,!need_max,projected_final);
    auto maximum=_mm256_setzero_si256();
    for(size_t q=0;q<rows.count;++q){
        const size_t row=rows.row(q);
        auto sum=_mm256_setzero_si256();
        for(size_t j=rp[row];j<rp[row+1];++j){
            const auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(current+ci[j]*4));
            sum=_mm256_add_epi64(sum,_mm256_mullo_epi64(_mm256_set1_epi64x(v[j]),x));
        }
        auto* dst=next+rows.destination(row)*4;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),sum);
        if(need_max)maximum=_mm256_max_epu64(maximum,_mm256_abs_epi64(sum));
    }
    alignas(32) uint64_t lanes[4];_mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes),maximum);
    return *std::max_element(lanes,lanes+4);
}

// AVX2 supports packed 32-bit exact products and additions. A checked whole-
// chain certificate below ensures every signed product and partial sum fits
// int32. The wide checked scalar route remains available otherwise.
__attribute__((target("avx2")))
uint64_t batch_magnitude_max_avx2(const int64_t* x,size_t count){
    const auto zero=_mm256_setzero_si256();
    const auto signbit=_mm256_set1_epi64x(std::numeric_limits<int64_t>::min());
    auto maximum=zero;
    size_t i=0;
    for(;i+4<=count;i+=4){
        const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+i));
        const auto sign=_mm256_cmpgt_epi64(zero,v);
        const auto mag=_mm256_sub_epi64(_mm256_xor_si256(v,sign),sign);
        const auto take=_mm256_cmpgt_epi64(_mm256_xor_si256(mag,signbit),_mm256_xor_si256(maximum,signbit));
        maximum=_mm256_blendv_epi8(maximum,mag,take);
    }
    alignas(32) uint64_t lanes[4];_mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes),maximum);
    uint64_t result=*std::max_element(lanes,lanes+4);
    for(;i<count;++i)result=std::max(result,chain_magnitude(x[i]));
    return result;
}
// AVX2 has no native 64x64 -> low64 multiply. Split each unsigned word
// into 32-bit halves, form low-low and two cross products, and discard the
// high-high term modulo 2^64. The already checked signed partial-sum bound
// makes modular low-half computation exactly equal to signed integer math.
__attribute__((target("avx2"),always_inline))
inline __m256i mullo_epi64_avx2(__m256i a,__m256i b){
    const auto lo=_mm256_mul_epu32(a,b);
    const auto cross=_mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(a,32),b),
                                     _mm256_mul_epu32(a,_mm256_srli_epi64(b,32)));
    return _mm256_add_epi64(lo,_mm256_slli_epi64(cross,32));
}
__attribute__((target("avx2")))
uint64_t batch_stage_i64_avx2(const PreparedChainStage& s,const int64_t* current,int64_t* next,
                             size_t stride,bool need_max,bool projected_final){
    constexpr size_t max_groups=(max_batch_lanes+3)/4;
    assert(stride>=8&&stride<=max_batch_lanes);
    const auto* rp=s.offsets.data();const auto* ci=s.columns.data();const auto* v=s.coefficients.data();
    const auto rows=stage_rows(s,next,stride,!need_max,projected_final);
    const size_t groups=stride/4,tail=stride%4;
    const auto mask=_mm256_setr_epi64x(tail>0?-1:0,tail>1?-1:0,tail>2?-1:0,0);
    const auto zero=_mm256_setzero_si256();
    const auto signbit=_mm256_set1_epi64x(std::numeric_limits<int64_t>::min());
    auto maximum=zero;
    for(size_t q=0;q<rows.count;++q){
        const size_t row=rows.row(q);
        __m256i sums[max_groups];for(size_t t=0;t<groups+size_t(tail!=0);++t)sums[t]=zero;
        for(size_t j=rp[row];j<rp[row+1];++j){
            const auto* x=current+ci[j]*stride;
            const auto a=_mm256_set1_epi64x(v[j]);
            for(size_t t=0;t<groups;++t)sums[t]=_mm256_add_epi64(sums[t],mullo_epi64_avx2(a,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+4*t))));
            if(tail)sums[groups]=_mm256_add_epi64(sums[groups],mullo_epi64_avx2(a,_mm256_maskload_epi64(reinterpret_cast<const long long*>(x+4*groups),mask)));
        }
        auto* dst=next+rows.destination(row)*stride;
        for(size_t t=0;t<groups;++t)_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+4*t),sums[t]);
        if(tail)_mm256_maskstore_epi64(reinterpret_cast<long long*>(dst+4*groups),mask,sums[groups]);
        if(need_max)for(size_t t=0;t<groups+size_t(tail!=0);++t){
            const auto sign=_mm256_cmpgt_epi64(zero,sums[t]);
            const auto mag=_mm256_sub_epi64(_mm256_xor_si256(sums[t],sign),sign);
            const auto take=_mm256_cmpgt_epi64(_mm256_xor_si256(mag,signbit),_mm256_xor_si256(maximum,signbit));
            maximum=_mm256_blendv_epi8(maximum,mag,take);
        }
    }
    alignas(32) uint64_t lanes[4];_mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes),maximum);
    return *std::max_element(lanes,lanes+4);
}
// A whole-chain certificate permits compact int32 working storage without
// changing any original stage rejection. The original int64 path remains
// available whenever the propagated conservative bound is insufficient.
bool chain_fits_i32(const PreparedChain& p,uint64_t bound){
    constexpr uint64_t limit=INT32_MAX;
    if(bound>limit)return false;
    for(size_t i=p.stages.size();i-->0;){
        const auto& s=p.stages[i];
        if(!s.max_coefficient||!bound)return true;
        if(bound>limit/s.max_row_width/s.max_coefficient)return false;
        bound*=s.max_row_width*s.max_coefficient;
    }
    return true;
}
template<size_t Lanes>
__attribute__((target("avx2")))
void chain_execute_i32_avx2(const PreparedChain& p,const int64_t* vectors,size_t input_length,
                           int64_t* out,size_t output_length,bool projected){
    static_assert((Lanes==4||(Lanes>=8&&Lanes%8==0))&&Lanes<=max_batch_lanes,"AVX2 fixed narrow lanes");
    // Allocate before any output publication and use the exact same stage
    // layout rules as scalar/AVX512. All original bounds have been certified.
    std::unique_ptr<int32_t[]> storage(new int32_t[input_length+2*p.scratch_width*Lanes]);
    auto* first=storage.get();
    for(size_t j=0;j<input_length;++j)first[j]=static_cast<int32_t>(vectors[j]);
    auto* scratch=first+input_length;
    const int32_t* current=first;int32_t* next=scratch;
    for(size_t i=p.stages.size();i-->0;){
        const auto& s=p.stages[i];
        if(!s.max_coefficient){if(output_length)std::fill_n(out,output_length,int64_t(0));return;}
        const auto* rp=s.offsets.data();const auto* ci=s.columns.data();const auto* v=s.coefficients.data();
        const auto rows=i?stage_rows(s,next,Lanes,false,projected):stage_rows(s,out,Lanes,true,projected);
        assert(!i||!rows.scatter);
        for(size_t q=0;q<rows.count;++q){
            const size_t row=rows.row(q);
            if constexpr(Lanes==4){
                auto sum=_mm_setzero_si128();
                for(size_t j=rp[row];j<rp[row+1];++j){
                    const auto a=_mm_set1_epi32(static_cast<int32_t>(v[j]));
                    const auto x=_mm_loadu_si128(reinterpret_cast<const __m128i*>(current+ci[j]*4));
                    sum=_mm_add_epi32(sum,_mm_mullo_epi32(a,x));
                }
                if(i)_mm_storeu_si128(reinterpret_cast<__m128i*>(next+row*4),sum);
                else _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+rows.destination(row)*4),_mm256_cvtepi32_epi64(sum));
            }else{
                __m256i sums[Lanes/8];for(auto& sum:sums)sum=_mm256_setzero_si256();
                for(size_t j=rp[row];j<rp[row+1];++j){
                    const auto* x=current+ci[j]*Lanes;
                    const auto a=_mm256_set1_epi32(static_cast<int32_t>(v[j]));
                    for(size_t t=0;t<Lanes/8;++t)sums[t]=_mm256_add_epi32(sums[t],_mm256_mullo_epi32(a,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+8*t))));
                }
                if(i){auto* dst=next+row*Lanes;for(size_t t=0;t<Lanes/8;++t)_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+8*t),sums[t]);}
                else{
                    auto* dst=out+rows.destination(row)*Lanes;
                    for(size_t t=0;t<Lanes/8;++t){
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+8*t),_mm256_cvtepi32_epi64(_mm256_castsi256_si128(sums[t])));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+8*t+4),_mm256_cvtepi32_epi64(_mm256_extracti128_si256(sums[t],1)));
                    }
                }
            }
        }
        if(!i)return;
        current=next;next=(next==scratch?scratch+p.scratch_width*Lanes:scratch);
    }
}
template<size_t Lanes>
__attribute__((target("avx512f,avx512dq")))
void chain_execute_i32(const PreparedChain& p,const int64_t* vectors,size_t input_length,
                      int64_t* out,size_t output_length,bool projected){
    // Lanes%16==0 gives whole 16-lane int32 groups and makes input_length a
    // multiple of 8, which the unmasked narrowing loop below relies on.
    static_assert(Lanes>=16&&Lanes%16==0&&Lanes<=max_batch_lanes,"whole 16-lane int32 groups within the batch cap");
    // All allocations precede publication; the certificate removes any
    // later arithmetic rejection path. A zero stage ends evaluation.
    std::unique_ptr<int32_t[]> storage(new int32_t[input_length+2*p.scratch_width*Lanes]);
    auto* first=storage.get();
    for(size_t j=0;j<input_length;j+=8){
        const auto v=_mm512_loadu_si512(vectors+j);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(first+j),_mm512_cvtepi64_epi32(v));
    }
    auto* scratch=first+input_length;
    const int32_t* current=first;int32_t* next=scratch;
    for(size_t i=p.stages.size();i-->0;){
        const auto& s=p.stages[i];
        if(!s.max_coefficient){if(output_length)std::fill_n(out,output_length,int64_t(0));return;}
        const auto* rp=s.offsets.data();const auto* ci=s.columns.data();const auto* v=s.coefficients.data();
        // Intermediate stages write int32 scratch; the final stage writes the
        // int64 output. Both follow the one stage layout definition.
        const auto rows=i?stage_rows(s,next,Lanes,false,projected):stage_rows(s,out,Lanes,true,projected);
        assert(!i||!rows.scatter);
        for(size_t q=0;q<rows.count;++q){
            const size_t row=rows.row(q);
            __m512i sums[Lanes/16];
            for(auto& sum:sums)sum=_mm512_setzero_si512();
            for(size_t j=rp[row];j<rp[row+1];++j){
                const auto* x=current+ci[j]*Lanes;
                const auto a=_mm512_set1_epi32(static_cast<int32_t>(v[j]));
                for(size_t t=0;t<Lanes/16;++t)sums[t]=_mm512_add_epi32(sums[t],_mm512_mullo_epi32(a,_mm512_loadu_si512(x+16*t)));
            }
            if(i){
                // Intermediate slot is the row itself (stage_rows contract);
                // no per-row scatter test on this narrow, hot path.
                auto* dst=next+row*Lanes;
                for(size_t t=0;t<Lanes/16;++t)_mm512_storeu_si512(dst+16*t,sums[t]);
            }else{
                auto* dst=out+rows.destination(row)*Lanes;
                for(size_t t=0;t<Lanes/16;++t){
                    _mm512_storeu_si512(dst+16*t,_mm512_cvtepi32_epi64(_mm512_castsi512_si256(sums[t])));
                    _mm512_storeu_si512(dst+16*t+8,_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(sums[t],1)));
                }
            }
        }
        if(!i)return;
        current=next;next=(next==scratch?scratch+p.scratch_width*Lanes:scratch);
    }
}

template<size_t Lanes>
__attribute__((target("avx512f,avx512dq")))
bool chain_execute_i32_prefix(const PreparedChain& p,const int64_t* vectors,size_t input_length,
                      int64_t* out,size_t output_length,bool projected,
                      size_t& remaining,uint64_t& current_max,std::unique_ptr<int64_t[]>& wide){
    // Same lane constraints as chain_execute_i32 (whole int32 groups, 8-aligned
    // narrowing and widening loops).
    static_assert(Lanes>=16&&Lanes%16==0&&Lanes<=max_batch_lanes,"whole 16-lane int32 groups within the batch cap");
    // Compute a certified narrow prefix, then widen once if necessary.
    // Only the final stage can publish; all preceding values remain private.
    std::unique_ptr<int32_t[]> storage(new int32_t[input_length+2*p.scratch_width*Lanes]);
    auto* first=storage.get();
    for(size_t j=0;j<input_length;j+=8){
        const auto v=_mm512_loadu_si512(vectors+j);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(first+j),_mm512_cvtepi64_epi32(v));
    }
    auto* scratch=first+input_length;
    const int32_t* current=first;int32_t* next=scratch;
    for(size_t i=p.stages.size();i-->0;){
        const auto& s=p.stages[i];
        if(!s.max_coefficient||!current_max){if(output_length)std::fill_n(out,output_length,int64_t(0));return true;}
        require(current_max<=s.max_input);
        if(current_max>static_cast<uint64_t>(INT32_MAX)/s.max_row_width/s.max_coefficient){
            // Caller only enters if the first stage can be narrowed.
            // The previous compact or full producer wrote exactly these slots.
            const auto& producer=p.stages[i+1];
            const size_t count=(producer.compact?producer.active.size()+1:producer.m)*Lanes;
            wide.reset(new int64_t[2*p.scratch_width*Lanes]);
            for(size_t j=0;j<count;j+=8){
                const auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(current+j));
                _mm512_storeu_si512(wide.get()+j,_mm512_cvtepi32_epi64(x));
            }
            remaining=i+1;
            return false;
        }
        auto maximum=_mm512_setzero_si512();
        const auto* rp=s.offsets.data();const auto* ci=s.columns.data();const auto* v=s.coefficients.data();
        // Intermediate stages write int32 scratch; the final stage writes the
        // int64 output. Both follow the one stage layout definition.
        const auto rows=i?stage_rows(s,next,Lanes,false,projected):stage_rows(s,out,Lanes,true,projected);
        assert(!i||!rows.scatter);
        for(size_t q=0;q<rows.count;++q){
            const size_t row=rows.row(q);
            __m512i sums[Lanes/16];
            for(auto& sum:sums)sum=_mm512_setzero_si512();
            for(size_t j=rp[row];j<rp[row+1];++j){
                const auto* x=current+ci[j]*Lanes;
                const auto a=_mm512_set1_epi32(static_cast<int32_t>(v[j]));
                for(size_t t=0;t<Lanes/16;++t)sums[t]=_mm512_add_epi32(sums[t],_mm512_mullo_epi32(a,_mm512_loadu_si512(x+16*t)));
            }
            if(i){
                // Intermediate slot is the row itself (stage_rows contract);
                // no per-row scatter test on this narrow, hot path.
                auto* dst=next+row*Lanes;
                for(size_t t=0;t<Lanes/16;++t){
                    _mm512_storeu_si512(dst+16*t,sums[t]);
                    maximum=_mm512_max_epu32(maximum,_mm512_abs_epi32(sums[t]));
                }
            }else{
                auto* dst=out+rows.destination(row)*Lanes;
                for(size_t t=0;t<Lanes/16;++t){
                    _mm512_storeu_si512(dst+16*t,_mm512_cvtepi32_epi64(_mm512_castsi512_si256(sums[t])));
                    _mm512_storeu_si512(dst+16*t+8,_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(sums[t],1)));
                }
            }
        }
        if(!i)return true;
        alignas(64) uint32_t maxima[16];_mm512_storeu_si512(maxima,maximum);
        current_max=*std::max_element(maxima,maxima+16);
        current=next;next=(next==scratch?scratch+p.scratch_width*Lanes:scratch);
    }
    return true;
}

}
#endif

// Optional ABI 10: apply an immutable chain to a row-major block of vectors.
// A batch is transactional: any uncertified lane rejects the whole block.
static int chain_execute_batch_impl(const void* handle,
    const int64_t* vectors,size_t vector_count,size_t input_length,
    uint64_t work,int64_t* out,size_t output_length,bool projected){
    return guard([&]{
        require(handle&&plan_aligned(handle,alignof(PreparedChain))&&(!input_length||vectors)&&(!output_length||out));
        require(plan_aligned(vectors,alignof(int64_t))&&plan_aligned(out,alignof(int64_t)));
        const auto& p=*static_cast<const PreparedChain*>(handle);
        require(vector_count>0&&vector_count<=max_batch_lanes&&work<=work_limit);
        require(p.work<=work/vector_count);
        require(p.projected==projected);
        const size_t lanes=vector_count,length=p.stages.size();
        const size_t ni=projected?p.input_coordinates.size():p.stages.back().n;
        const size_t no=projected?projected_output_count(p):p.stages.front().m;
        const size_t width=projected?std::max(no,p.scratch_width):p.width;
        require(input_length==ni*lanes&&output_length==no*lanes);
        const size_t block=width*lanes;
        plan_input_bytes(input_length*sizeof(int64_t));
        check_output(0,block*sizeof(int64_t));
        constexpr uint64_t limit=std::numeric_limits<int64_t>::max();
        uint64_t current_max=0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(GTC_DISABLE_BATCH_SIMD)
        const bool simd=batch_simd_available();
        const bool simd4=simd&&__builtin_cpu_supports("avx512vl");
        const bool avx2=__builtin_cpu_supports("avx2");
        if(simd&&input_length)current_max=batch_magnitude_max(vectors,input_length);
        else if(avx2&&input_length>=16)current_max=batch_magnitude_max_avx2(vectors,input_length);
        else
#endif
        for(size_t j=0;j<input_length;++j)current_max=std::max(current_max,chain_magnitude(vectors[j]));
        require(current_max<=limit);
        if(!current_max){if(output_length)std::fill_n(out,output_length,int64_t(0));return;}
        std::unique_ptr<int64_t[]> scratch;
        size_t remaining=length;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(GTC_DISABLE_BATCH_SIMD)
        if(simd&&(lanes==32||lanes==48||lanes==64||lanes==96||lanes==128)&&p.work>=512&&p.work>=3*ni&&chain_fits_i32(p,current_max)){
            if(lanes==32)chain_execute_i32<32>(p,vectors,input_length,out,output_length,projected);
            else if(lanes==48)chain_execute_i32<48>(p,vectors,input_length,out,output_length,projected);
            else if(lanes==96)chain_execute_i32<96>(p,vectors,input_length,out,output_length,projected);
            else if(lanes==64)chain_execute_i32<64>(p,vectors,input_length,out,output_length,projected);
            else chain_execute_i32<128>(p,vectors,input_length,out,output_length,projected);
            return;
        }
        // A whole-chain narrow certificate is the same proof already used
        // for AVX512. Prefer AVX2 on hosts lacking AVX512, or on its formerly
        // scalar 4-lane route when AVX512VL is not available. No wider-domain
        // arithmetic or failure behavior is weakened.
        if(avx2&&(!simd||(lanes==4&&!simd4))&&p.work>=128&&p.work>=ni/2&&chain_fits_i32(p,current_max)){
            switch(lanes){
                case 4:chain_execute_i32_avx2<4>(p,vectors,input_length,out,output_length,projected);return;
                case 8:chain_execute_i32_avx2<8>(p,vectors,input_length,out,output_length,projected);return;
                case 16:chain_execute_i32_avx2<16>(p,vectors,input_length,out,output_length,projected);return;
                case 24:chain_execute_i32_avx2<24>(p,vectors,input_length,out,output_length,projected);return;
                case 32:chain_execute_i32_avx2<32>(p,vectors,input_length,out,output_length,projected);return;
                case 48:chain_execute_i32_avx2<48>(p,vectors,input_length,out,output_length,projected);return;
                case 64:chain_execute_i32_avx2<64>(p,vectors,input_length,out,output_length,projected);return;
                case 96:chain_execute_i32_avx2<96>(p,vectors,input_length,out,output_length,projected);return;
                case 128:chain_execute_i32_avx2<128>(p,vectors,input_length,out,output_length,projected);return;
                default:break;
            }
        }
        const auto& first_stage=p.stages.back();
        if(simd&&(lanes==32||lanes==48||lanes==64||lanes==96||lanes==128)&&p.work>=512&&p.work>=3*ni&&length>1&&
                first_stage.max_coefficient&&current_max<=static_cast<uint64_t>(INT32_MAX)/first_stage.max_row_width/first_stage.max_coefficient){
            bool done;
            if(lanes==32)done=chain_execute_i32_prefix<32>(p,vectors,input_length,out,output_length,projected,remaining,current_max,scratch);
            else if(lanes==48)done=chain_execute_i32_prefix<48>(p,vectors,input_length,out,output_length,projected,remaining,current_max,scratch);
            else if(lanes==96)done=chain_execute_i32_prefix<96>(p,vectors,input_length,out,output_length,projected,remaining,current_max,scratch);
            else if(lanes==64)done=chain_execute_i32_prefix<64>(p,vectors,input_length,out,output_length,projected,remaining,current_max,scratch);
            else done=chain_execute_i32_prefix<128>(p,vectors,input_length,out,output_length,projected,remaining,current_max,scratch);
            if(done)return;
        }
#endif
        if(!scratch&&length>1)scratch.reset(new int64_t[2*p.scratch_width*lanes]);
        auto execute=[&](auto fixed){
            const size_t stride=decltype(fixed)::value?decltype(fixed)::value:lanes;
            const int64_t* current=remaining==length?vectors:scratch.get();
            int64_t* next=remaining==length?scratch.get():scratch.get()+p.scratch_width*lanes;
            for(size_t i=remaining;i-->0;){
                const auto& s=p.stages[i];
                const auto ma=s.max_coefficient,mb=current_max;
                require(!ma||mb<=s.max_input);
                if(!ma||!mb){if(output_length)std::fill_n(out,output_length,int64_t(0));return;}
                if(!i)next=out;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(GTC_DISABLE_BATCH_SIMD)
                if(simd4&&stride==4)current_max=batch_stage_simd4(s,current,next,i!=0,projected&&!i);
                else if(simd&&stride==8)current_max=batch_stage_simd<8>(s,current,next,i!=0,projected&&!i);
                else if(simd&&stride==16)current_max=batch_stage_simd<16>(s,current,next,i!=0,projected&&!i);
                else if(simd&&stride==32)current_max=batch_stage_simd<32>(s,current,next,i!=0,projected&&!i);
                else if(simd&&stride==64)current_max=batch_stage_simd<64>(s,current,next,i!=0,projected&&!i);
                else if(simd&&stride==128)current_max=batch_stage_simd<128>(s,current,next,i!=0,projected&&!i);
                else if(simd&&stride==24)current_max=batch_stage_simd<24>(s,current,next,i!=0,projected&&!i);
                else if(simd&&stride==48)current_max=batch_stage_simd<48>(s,current,next,i!=0,projected&&!i);
                else if(simd&&stride==96)current_max=batch_stage_simd<96>(s,current,next,i!=0,projected&&!i);
                else if(simd&&stride>=5)current_max=batch_stage_simd_dynamic(s,current,next,stride,i!=0,projected&&!i);
                else if(avx2&&stride>=8&&p.work>=128)current_max=batch_stage_i64_avx2(s,current,next,stride,i!=0,projected&&!i);
                else
#endif
                {
                const auto* rp=s.offsets.data();const auto* ci=s.columns.data();
                const auto* v=s.coefficients.data();
                const auto rows=stage_rows(s,next,stride,i==0,projected);
                current_max=0;
                for(size_t q=0;q<rows.count;++q){
                    const size_t row=rows.row(q);
                    const size_t target=rows.destination(row);
                    // Each lane accumulates in the original coefficient order.
                    // Fixed-width specializations permit compiler unrolling.
                    int64_t sums[max_batch_lanes];
                    std::fill_n(sums,stride,int64_t(0));
                    for(size_t j=rp[row];j<rp[row+1];++j){
                        const auto* x=current+ci[j]*stride;
                        const auto a=v[j];
                        for(size_t lane=0;lane<stride;++lane)sums[lane]+=a*x[lane];
                    }
                    std::copy_n(sums,stride,next+target*stride);
                    if(i)for(size_t lane=0;lane<stride;++lane)current_max=std::max(current_max,chain_magnitude(sums[lane]));
                }
                }
                if(!i)return;
                if(!current_max){if(output_length)std::fill_n(out,output_length,int64_t(0));return;}
                current=next;next=(next==scratch.get()?scratch.get()+p.scratch_width*lanes:scratch.get());
            }
        };
        switch(lanes){
            case 1:execute(std::integral_constant<size_t,1>{});break;
            case 2:execute(std::integral_constant<size_t,2>{});break;
            case 3:execute(std::integral_constant<size_t,3>{});break;
            case 4:execute(std::integral_constant<size_t,4>{});break;
            case 8:execute(std::integral_constant<size_t,8>{});break;
            case 16:execute(std::integral_constant<size_t,16>{});break;
            default:execute(std::integral_constant<size_t,0>{});break;
        }
    });
}

// Atomically scope the two relevant logical byte budgets without the generic
// planner's unrelated candidate/state limit exchanges. This optional ABI-10
// entry keeps existing create/execute and failure semantics.
extern "C" int gtc_csr_chain_execute_batch_bounded(const void* handle,
    const int64_t* vectors,size_t vector_count,size_t input_length,
    uint64_t work,int64_t* out,size_t output_length,int projected,
    size_t in_cap,size_t out_cap){
    if((projected!=0&&projected!=1)||!in_cap||in_cap>input_ceiling||!out_cap||out_cap>output_ceiling)return 1;
    struct Restore{size_t in=input_limit,out=output_limit;~Restore(){input_limit=in;output_limit=out;}} restore;
    input_limit=in_cap;output_limit=out_cap;
    return chain_execute_batch_impl(handle,vectors,vector_count,input_length,work,out,output_length,projected==1);
}
extern "C" int gtc_csr_chain_plan_execute_batch(const void* handle,
    const int64_t* vectors,size_t vector_count,size_t input_length,
    uint64_t work,int64_t* out,size_t output_length){
    return chain_execute_batch_impl(handle,vectors,vector_count,input_length,work,out,output_length,false);
}
extern "C" int gtc_csr_chain_projected_execute(const void* handle,
    const int64_t* vectors,size_t vector_count,size_t input_length,
    uint64_t work,int64_t* out,size_t output_length){
    return chain_execute_batch_impl(handle,vectors,vector_count,input_length,work,out,output_length,true);
}

extern "C" int gtc_product_wide_workspace_execute_parallel(void* handle,const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t max_input,size_t max_output,size_t workers,uint8_t* out,size_t cap,size_t* written) {
    return wide_workspace_execute<false,true>(handle,data,bytes,count,max_bits,max_input,max_output,out,cap,written,workers);
}
namespace {
struct SparseEvent { uint32_t bit; int64_t coefficient; };
using SparseEvents=std::vector<SparseEvent>;
struct SparseArithmeticScratch {
    std::array<SparseEvents,4> lanes;
    SparseEvents merged,x,y,result;
    PersistentLanes pool;
};
constexpr size_t sparse_terms=256,sparse_pairs=65536;
uint32_t sparse_read32(const uint8_t* p) {
    return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
}
void sparse_write(uint8_t* p,uint64_t v,size_t n) {
    for(size_t i=0;i<n;++i){p[i]=static_cast<uint8_t>(v);v>>=8;}
}
size_t sparse_width(const SparseEvents& v) {
    if(v.empty())return 0;
    return size_t(v.back().bit)+1-(v.size()>1 && v[v.size()-2].coefficient<0);
}
bool sparse_decode(const uint8_t* p,size_t bytes,size_t max_bits,SparseEvents& v,size_t term_cap=sparse_terms) {
    require(p && bytes>=1 && (bytes-1)%5==0 && (bytes-1)/5<=term_cap && p[0]<=1);
    v.clear();
    for(size_t i=1;i<bytes;i+=5) {
        uint32_t bit=sparse_read32(p+i);
        require(bit<=max_bits && p[i+4]<=1 && (v.empty() || bit>=v.back().bit+2));
        v.push_back({bit,p[i+4]?-1:1});
    }
    require(v.empty()?!p[0]:v.back().coefficient==1);
    require(sparse_width(v)<=max_bits);
    return p[0]!=0;
}
void sparse_poly_decode(const uint8_t* p,size_t bytes,SparseEvents& v) {
    require(bytes%6==0 && bytes/6<=sparse_terms && (!bytes || p));
    v.clear();
    for(size_t i=0;i<bytes;i+=6) {
        uint32_t degree=sparse_read32(p+i);
        int64_t c=uint32_t(p[i+4])|(uint32_t(p[i+5])<<8);
        if(c>=32768)c-=65536;
        require(degree<=16777216 && c && (v.empty()||degree>v.back().bit));
        v.push_back({degree,c});
    }
}
void sparse_convolve(SparseArithmeticScratch& ws,const SparseEvents& a,const SparseEvents& b,size_t workers,size_t pair_cap=sparse_pairs) {
    const size_t pairs=a.size()*b.size();require(pairs<=pair_cap);
    ws.merged.clear();
    if(!pairs)return;
    workers=pairs<16384?1:std::min(workers,a.size());
    auto fill=[&](size_t lane){
        auto& v=ws.lanes[lane];v.clear();
        const size_t first=a.size()*lane/workers,last=a.size()*(lane+1)/workers;
        v.reserve((last-first)*b.size());
        for(size_t i=first;i<last;++i)for(const auto& y:b)
            v.push_back({a[i].bit+y.bit,a[i].coefficient*y.coefficient});
        std::sort(v.begin(),v.end(),[](const SparseEvent& x,const SparseEvent& y){return x.bit<y.bit;});
        size_t used=0;
        for(auto e:v){if(used && v[used-1].bit==e.bit)v[used-1].coefficient+=e.coefficient;else v[used++]=e;}
        v.resize(used);
    };
    ws.pool.run(workers,fill);
    if(workers==1){ws.merged.swap(ws.lanes[0]);return;}
    std::array<size_t,4> idx{};
    ws.merged.reserve(pairs);
    while(true){
        uint32_t next=UINT32_MAX;
        for(size_t j=0;j<workers;++j)if(idx[j]<ws.lanes[j].size())next=std::min(next,ws.lanes[j][idx[j]].bit);
        if(next==UINT32_MAX)break;
        int64_t c=0;
        for(size_t j=0;j<workers;++j)if(idx[j]<ws.lanes[j].size() && ws.lanes[j][idx[j]].bit==next)c+=ws.lanes[j][idx[j]++].coefficient;
        if(c)ws.merged.push_back({next,c});
    }
}
bool sparse_normalize(SparseArithmeticScratch& ws,size_t max_bits,size_t term_cap=sparse_terms) {
    const auto& v=ws.merged;auto& out=ws.result;out.clear();
    size_t i=0;uint32_t bit=0;int64_t carry=0;
    while(i<v.size() || carry) {
        if(!carry && i<v.size())bit=v[i].bit;
        int64_t c=carry;
        if(i<v.size() && v[i].bit==bit)c+=v[i++].coefficient;
        int64_t digit=0;
        if(c%2){
            // Look at the next coefficient modulo two: choose +/-1 so the
            // effective next bit is even. Negative carry is also exact.
            const int64_t next=i<v.size() && v[i].bit==bit+1?v[i].coefficient:0;
            digit=((uint64_t(c)+2*uint64_t(next))&3)==1?1:-1;
            if(out.size()==term_cap)return false;
            require(bit<=max_bits);
            out.push_back({bit,digit});
        }
        carry=(c-digit)/2;++bit;
    }
    require(out.empty()||out.back().coefficient==1);
    require(sparse_width(out)<=max_bits);return true;
}
void sparse_multiply(SparseArithmeticScratch& ws,size_t max_bits,size_t workers) {
    if(ws.x.empty()||ws.y.empty()){ws.result.clear();return;}
    require(sparse_width(ws.x)+sparse_width(ws.y)-1<=max_bits);
    sparse_convolve(ws,ws.x,ws.y,workers);require(sparse_normalize(ws,max_bits));
}
void sparse_publish(const SparseEvents& v,bool sign,uint8_t* out,size_t cap,size_t* written) {
    const size_t n=1+5*v.size();check_output(0,n);if(n>cap)throw OutputBudgetExceeded{};
    out[0]=!v.empty()&&sign;
    for(size_t i=0;i<v.size();++i){sparse_write(out+1+5*i,v[i].bit,4);out[5+5*i]=v[i].coefficient<0;}
    *written=n;
}
}
extern "C" int gtc_sparse_arithmetic_create(void** out) {
    if(!out)return 1;
    *out=nullptr;return guard([&]{*out=new SparseArithmeticScratch;});
}
extern "C" void gtc_sparse_arithmetic_free(void* handle){delete static_cast<SparseArithmeticScratch*>(handle);}
extern "C" int gtc_sparse_arithmetic_execute(void* handle,const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t mode,size_t max_bits,size_t workers,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written) {
    if(!written)return 1;
    *written=0;
    if(!scalar_limits_valid(max_input,max_output))return 1;
    ScalarTransportScope scope(max_input,max_output);
    return guard([&]{
        require(handle && out && mode<=1 && max_bits && max_bits<=16777216 && workers && workers<=4);
        if(an>input_remaining||bn>input_remaining-an)throw InputBudgetExceeded{};
        auto& ws=*static_cast<SparseArithmeticScratch*>(handle);
        if(mode==0){
            const bool x=sparse_decode(a,an,max_bits,ws.x),y=sparse_decode(b,bn,max_bits,ws.y);
            sparse_multiply(ws,max_bits,workers);sparse_publish(ws.result,x!=y,out,cap,written);
        }else{
            sparse_poly_decode(a,an,ws.x);sparse_poly_decode(b,bn,ws.y);
            sparse_convolve(ws,ws.x,ws.y,workers);
            size_t n=0;for(auto e:ws.merged)n+=e.coefficient!=0;
            check_output(0,n*12);if(n*12>cap)throw OutputBudgetExceeded{};
            size_t i=0;for(auto e:ws.merged)if(e.coefficient){sparse_write(out+i,e.bit,4);sparse_write(out+i+4,uint64_t(e.coefficient),8);i+=12;}
            *written=i;
        }
    });
}
extern "C" int gtc_sparse_arithmetic_chain(void* handle,const uint8_t* data,size_t bytes,size_t count,
    size_t max_bits,size_t workers,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written) {
    if(!written)return 1;
    *written=0;
    if(!scalar_limits_valid(max_input,max_output))return 1;
    ScalarTransportScope scope(max_input,max_output);
    return guard([&]{
        require(handle&&out&&count<=entries&&(!bytes||data)&&max_bits&&max_bits<=16777216&&workers&&workers<=4);
        if(bytes>input_remaining)throw InputBudgetExceeded{};
        auto& ws=*static_cast<SparseArithmeticScratch*>(handle);
        // Validate the entire input before execution, including factors after zero.
        size_t offset=0;bool sign=false,zero=false;
        auto next=[&](){require(bytes-offset>=4);size_t n=sparse_read32(data+offset);offset+=4;require(n<=bytes-offset);const auto* p=data+offset;offset+=n;return std::pair<const uint8_t*,size_t>{p,n};};
        for(size_t i=0;i<count;++i){auto f=next();sign^=sparse_decode(f.first,f.second,max_bits,ws.y);zero|=ws.y.empty();}
        require(offset==bytes);
        ws.x.clear();ws.x.push_back({0,1});
        if(zero)ws.x.clear();
        else{
            offset=0;size_t work=0;
            for(size_t i=0;i<count;++i){auto f=next();sparse_decode(f.first,f.second,max_bits,ws.y);const size_t pairs=ws.x.size()*ws.y.size();require(pairs<=1000000-work);work+=pairs;sparse_multiply(ws,max_bits,workers);ws.x.swap(ws.result);}
        }
        sparse_publish(ws.x,sign,out,cap,written);
    });
}

namespace {
constexpr size_t hybrid_terms=4096,hybrid_pairs=1000000;
struct HybridOperand {bool dense,negative;size_t width;};
HybridOperand hybrid_decode(const uint8_t* p,size_t n,size_t max_bits,SparseEvents& terms) {
    require(p && n>=2 && p[0]<=1);
    if(p[0]==0){const bool sign=sparse_decode(p+1,n-1,max_bits,terms,hybrid_terms);return {false,sign,sparse_width(terms)};}
    terms.clear();require(p[1]<=1 && (n==2?!p[1]:p[n-1]!=0));
    require(n-2<=(max_bits+7)/8);
    size_t width=n==2?0:(n-3)*8+sizeof(unsigned)*8-__builtin_clz(static_cast<unsigned>(p[n-1]));
    require(width<=max_bits);return {true,p[1]!=0,width};
}
void hybrid_materialize(mpz_class& v,const uint8_t* p,size_t n,const SparseEvents& terms,HybridOperand a) {
    if(a.dense){v=0;if(n>2)import_dot_magnitude(v,p+2,n-2);return;}
    mpz_class neg;v=0;
    for(auto e:terms)mpz_setbit(e.coefficient<0?neg.get_mpz_t():v.get_mpz_t(),e.bit);
    if(neg!=0)mpz_sub(v.get_mpz_t(),v.get_mpz_t(),neg.get_mpz_t());
}
// Bounded probe: collect NAF directly from an already imported magnitude.
// Stop when the candidate cannot beat the dense byte size or 64 terms.
bool hybrid_probe(const mpz_class& v,size_t width,SparseEvents& terms) {
    terms.clear();
    const size_t limit=std::min(size_t(64),(width+7)/40);
    if(!limit)return false;
    mp_bitcnt_t bit=mpz_scan1(v.get_mpz_t(),0);
    while(bit!=std::numeric_limits<mp_bitcnt_t>::max()) {
        if(terms.size()==limit){terms.clear();return false;}
        const bool minus=mpz_tstbit(v.get_mpz_t(),bit+1)!=0;
        terms.push_back({static_cast<uint32_t>(bit),minus?-1:1});
        bit=minus?mpz_scan0(v.get_mpz_t(),bit+1):mpz_scan1(v.get_mpz_t(),bit+2);
    }
    return true;
}
void hybrid_horner(mpz_class& z,const mpz_class& v,const SparseEvents& terms) {
    z=v;
    for(size_t j=terms.size()-1;j>0;--j) {
        mpz_mul_2exp(z.get_mpz_t(),z.get_mpz_t(),terms[j].bit-terms[j-1].bit);
        if(terms[j-1].coefficient<0)mpz_sub(z.get_mpz_t(),z.get_mpz_t(),v.get_mpz_t());
        else mpz_add(z.get_mpz_t(),z.get_mpz_t(),v.get_mpz_t());
    }
    if(terms[0].bit)mpz_mul_2exp(z.get_mpz_t(),z.get_mpz_t(),terms[0].bit);
}
void hybrid_publish_dense(mpz_class& z,bool sign,uint8_t* out,size_t cap,size_t* written) {
    const size_t n=2+(z==0?0:(mpz_sizeinbase(z.get_mpz_t(),2)+7)/8);
    check_output(0,n);if(n>cap)throw OutputBudgetExceeded{};
    if(sign && z!=0)mpz_neg(z.get_mpz_t(),z.get_mpz_t());
    size_t used=0;publish_dot(z,out+1,cap-1,&used);out[0]=1;*written=used+1;
}
}
template<bool Recompress>
static int sparse_arithmetic_hybrid_impl(void* handle,const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t workers,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written,uint8_t** owned=nullptr) {
    if(owned)*owned=nullptr;
    if(!written)return 1;
    *written=0;
    if(!scalar_limits_valid(max_input,max_output))return 1;
    ScalarTransportScope scope(max_input,max_output);
    std::unique_ptr<uint8_t,decltype(&std::free)> allocation(nullptr,&std::free);
    const int status=guard([&]{
        auto reserve=[&](size_t n){
            check_output(0,n);
            if(owned){allocation.reset(static_cast<uint8_t*>(std::malloc(n)));if(!allocation)throw std::bad_alloc();out=allocation.get();cap=n;}
            else if(n>cap)throw OutputBudgetExceeded{};
        };
        require(handle&&(out||owned)&&max_bits&&max_bits<=16777216&&workers&&workers<=4);
        if(an>input_remaining||bn>input_remaining-an)throw InputBudgetExceeded{};
        auto& ws=*static_cast<SparseArithmeticScratch*>(handle);
        auto x=hybrid_decode(a,an,max_bits,ws.x),y=hybrid_decode(b,bn,max_bits,ws.y);
        const bool sign=x.negative!=y.negative;
        if(!x.width||!y.width){reserve(2);out[0]=out[1]=0;*written=2;return;}
        require(x.width+y.width-1<=max_bits);
        mpz_class u,v,z;
        const bool imported_x=Recompress&&x.dense,imported_y=Recompress&&y.dense;
        if constexpr(Recompress){
            if(imported_x){hybrid_materialize(u,a,an,ws.x,x);if(hybrid_probe(u,x.width,ws.x))x.dense=false;}
            if(imported_y){hybrid_materialize(v,b,bn,ws.y,y);if(hybrid_probe(v,y.width,ws.y))y.dense=false;}
        }
        if(!x.dense&&!y.dense&&ws.x.size()*ws.y.size()<=hybrid_pairs){
            sparse_convolve(ws,ws.x,ws.y,workers,hybrid_pairs);
            if(sparse_normalize(ws,max_bits,hybrid_terms)){
                const size_t n=2+5*ws.result.size(),dense=2+(sparse_width(ws.result)+7)/8;
                if(n<=dense){reserve(n);size_t used=0;sparse_publish(ws.result,sign,out+1,cap-1,&used);out[0]=0;*written=used+1;return;}
            }
        }
        // Only representation/work crossover selects dense; invalid input,
        // bit or transport failures never silently retry.
        if constexpr(Recompress){
            const bool hx=!x.dense && ws.x.size()<=16 && (ws.x.size()==1 || std::min(x.width,y.width)>=16384);
            const bool hy=!y.dense && ws.y.size()<=16 && (ws.y.size()==1 || std::min(x.width,y.width)>=16384);
            if(hx && (!hy || ws.x.size()<=ws.y.size())){
                if(!imported_y)hybrid_materialize(v,b,bn,ws.y,y);
                hybrid_horner(z,v,ws.x);
            }else if(hy){
                if(!imported_x)hybrid_materialize(u,a,an,ws.x,x);
                hybrid_horner(z,u,ws.y);
            }else{
                if(!imported_x)hybrid_materialize(u,a,an,ws.x,x);
                if(!imported_y)hybrid_materialize(v,b,bn,ws.y,y);
                mpz_mul(z.get_mpz_t(),u.get_mpz_t(),v.get_mpz_t());
            }
            const size_t width=mpz_sizeinbase(z.get_mpz_t(),2);require(width<=max_bits);
            if(hybrid_probe(z,width,ws.result)){
                const size_t n=2+5*ws.result.size();reserve(n);
                size_t used=0;sparse_publish(ws.result,sign,out+1,cap-1,&used);out[0]=0;*written=used+1;return;
            }
        }else{
            hybrid_materialize(u,a,an,ws.x,x);hybrid_materialize(v,b,bn,ws.y,y);
            mpz_mul(z.get_mpz_t(),u.get_mpz_t(),v.get_mpz_t());require(mpz_sizeinbase(z.get_mpz_t(),2)<=max_bits);
        }
        reserve(2+(mpz_sizeinbase(z.get_mpz_t(),2)+7)/8);
        hybrid_publish_dense(z,sign,out,cap,written);
    });
    if(status==0 && owned)*owned=allocation.release();
    return status;
}

extern "C" int gtc_sparse_arithmetic_hybrid(void* handle,const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t workers,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written) {
    return sparse_arithmetic_hybrid_impl<false>(handle,a,an,b,bn,max_bits,workers,max_input,max_output,out,cap,written);
}

extern "C" int gtc_sparse_arithmetic_recompress(void* handle,const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t workers,size_t max_input,size_t max_output,uint8_t* out,size_t cap,size_t* written) {
    return sparse_arithmetic_hybrid_impl<true>(handle,a,an,b,bn,max_bits,workers,max_input,max_output,out,cap,written);
}

extern "C" int gtc_sparse_arithmetic_owned(void* handle,const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t max_bits,size_t workers,size_t max_input,size_t max_output,int recompress,uint8_t** out,size_t* written) {
    if(out)*out=nullptr;
    if(written)*written=0;
    if(!out||!written||(recompress!=0&&recompress!=1))return 1;
    if(recompress)return sparse_arithmetic_hybrid_impl<true>(handle,a,an,b,bn,max_bits,workers,max_input,max_output,nullptr,0,written,out);
    return sparse_arithmetic_hybrid_impl<false>(handle,a,an,b,bn,max_bits,workers,max_input,max_output,nullptr,0,written,out);
}
extern "C" void gtc_arithmetic_buffer_free(void* out){std::free(out);}
namespace {
using PolyKey=std::array<uint32_t,16>;
struct PolyTerm {PolyKey key{};mpz_class value;};
struct PolyInput {std::vector<PolyTerm> terms;PolyKey maxima{};size_t width=0;};
PolyInput read_poly(const uint8_t* p,size_t bytes,size_t dim,size_t max_bits) {
    require(p&&bytes>=4);
    const size_t count=sparse_read32(p),header=4*dim+4;
    require(count<=entries&&count<=(bytes-4)/(header+2));
    PolyInput v;v.terms.reserve(count);size_t pos=4,total=0;
    for(size_t i=0;i<count;++i){
        require(bytes-pos>=header);
        PolyTerm t;
        for(size_t j=0;j<dim;++j){t.key[j]=sparse_read32(p+pos+4*j);require(t.key[j]<=2147483647U);v.maxima[j]=std::max(v.maxima[j],t.key[j]);}
        require(v.terms.empty()||v.terms.back().key<t.key);
        const size_t n=sparse_read32(p+pos+4*dim);pos+=header;
        require(n>=2&&n<=bytes-pos&&p[pos]<=1&&p[pos+n-1]!=0&&n-1<=(max_bits+7)/8);
        const size_t width=(n-2)*8+sizeof(unsigned)*8-__builtin_clz(static_cast<unsigned>(p[pos+n-1]));
        require(width<=max_bits&&width<=134217728-total);total+=width;v.width=std::max(v.width,width);
        import_dot_magnitude(t.value,p+pos+1,n-1);if(p[pos])mpz_neg(t.value.get_mpz_t(),t.value.get_mpz_t());
        pos+=n;v.terms.push_back(std::move(t));
    }
    require(pos==bytes);return v;
}
}
extern "C" int gtc_polynomial_exact_owned(const uint8_t* a,size_t an,const uint8_t* b,size_t bn,
    size_t dim,size_t max_terms,size_t max_pairs,size_t max_bits,size_t max_input,size_t max_output,uint8_t** out,size_t* written) {
    if(out)*out=nullptr;
    if(written)*written=0;
    if(!out||!written||!scalar_limits_valid(max_input,max_output))return 1;
    ScalarTransportScope scope(max_input,max_output);
    std::unique_ptr<uint8_t,decltype(&std::free)> allocation(nullptr,&std::free);
    const int status=guard([&]{
        require(dim&&dim<=16&&max_terms&&max_terms<=entries&&max_pairs&&max_pairs<=1000000&&max_bits&&max_bits<=16777216);
        if(an>input_remaining||bn>input_remaining-an)throw InputBudgetExceeded{};
        const auto x=read_poly(a,an,dim,max_bits),y=read_poly(b,bn,dim,max_bits);
        std::map<PolyKey,mpz_class> result;
        if(!x.terms.empty()&&!y.terms.empty()){
            for(size_t j=0;j<dim;++j)require(x.maxima[j]<=2147483647U-y.maxima[j]);
            require(x.terms.size()<=max_pairs/y.terms.size());
            const size_t pairs=x.terms.size()*y.terms.size();
            require(x.width+y.width<=536870912/pairs);
            for(const auto& u:x.terms)for(const auto& v:y.terms){
                PolyKey key{};for(size_t j=0;j<dim;++j)key[j]=u.key[j]+v.key[j];
                auto it=result.try_emplace(key).first;
                require(result.size()<=entries);
                mpz_addmul(it->second.get_mpz_t(),u.value.get_mpz_t(),v.value.get_mpz_t());
                if(it->second==0)result.erase(it);
            }
        }
        require(result.size()<=max_terms);
        size_t bytes=4,total=0;
        for(const auto& e:result){const size_t width=mpz_sizeinbase(e.second.get_mpz_t(),2);require(width<=max_bits&&width<=134217728-total);total+=width;const size_t n=4*dim+5+(width+7)/8;check_output(bytes,n);bytes+=n;}
        check_output(0,bytes);allocation.reset(static_cast<uint8_t*>(std::malloc(bytes)));if(!allocation)throw std::bad_alloc();
        auto* p=allocation.get();sparse_write(p,result.size(),4);size_t pos=4;
        for(const auto& e:result){
            for(size_t j=0;j<dim;++j)sparse_write(p+pos+4*j,e.first[j],4);
            const size_t n=1+(mpz_sizeinbase(e.second.get_mpz_t(),2)+7)/8;
            sparse_write(p+pos+4*dim,n,4);pos+=4*dim+4;
            size_t used=0;publish_dot(e.second,p+pos,n,&used);pos+=used;
        }
        *written=bytes;
    });
    if(status==0)*out=allocation.release();
    return status;
}
