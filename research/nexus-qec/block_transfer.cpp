#include <gmpxx.h>
#include <cstdint>
#include <vector>
#include <cstring>
#include <stdexcept>
#include <string>
#include <limits>
#include <iostream>
#include <unordered_map>
using I=mpz_class;
using U=uint64_t;
struct Term {U i,j,f;};
struct Tri {U i,j,k,f,last,wrap;};
struct Quad {U i,l,f,g;};
extern "C" int transfer(U n,U m,const U* uv,const U* w,const U* a,const U* z,const U* co,U nc,const U* triangles,U nt,const U* quads,U nq,U K,char* out,U cap){
 try {
 constexpr U S=1000000000ULL,D=S*S;
 const I A=I("10000000000000000000000000000000000000000");
 if(K<2||K%2||m%2)throw std::runtime_error("domain");
 std::vector<I> mass(m),start(m),mass2(m),mw(m),num(m),sums(n);
 struct Group {U i,f;std::vector<std::pair<U,U>> sinks;};
 std::vector<Group> groups;
 std::vector<std::unordered_map<U,U>> lookup(m);
 for(U t=0;t<nq;t++){
  const U*p=quads+4*t;auto &lm=lookup[p[0]];auto it=lm.find(p[2]);U j;
  if(it==lm.end()){j=groups.size();lm[p[2]]=j;groups.push_back({p[0],p[2],{}});}else j=it->second;
  groups[j].sinks.emplace_back(p[1],p[3]);
 }
 lookup.clear();lookup.shrink_to_fit();
 U uncached=nq,aggregated=0;
 for(auto &g:groups){
  std::sort(g.sinks.begin(),g.sinks.end());U k=0;
  for(auto p:g.sinks){if(k&&g.sinks[k-1].first==p.first){if(g.sinks[k-1].second>std::numeric_limits<U>::max()-p.second)throw std::runtime_error("quad weight overflow");g.sinks[k-1].second+=p.second;}else g.sinks[k++]=p;}
  aggregated+=k;g.sinks.resize(k);
 }
 I paths=0;
 for(U i=0;i<m;i++){if(uv[i]>=n||w[i]>=S)throw std::runtime_error("edge"); if(a[uv[i]])mass[i]=A;if(z[uv[i^1]])paths+=(mass[i]*w[i]+S-1)/S;}
 start=mass;
 for(U k=2;k<=K;k++){
  std::fill(sums.begin(),sums.end(),I(0));
  if(k%2==0){
   for(U i=0;i<m;i++){mw[i]=mass[i]*w[i];sums[uv[i^1]]+=mw[i];}
   for(U j=0;j<m;j++)num[j]=(sums[uv[j]]-mw[j^1])*w[j];
   for(U t=0;t<nc;t++){
    const U *p=co+3*t;
    num[p[1]]-=mass[p[0]]*p[2];
   }
   if(k%4==0){
    for(U t=0;t<nt;t++){
     const U *p=triangles+6*t;
     I overlap=start[p[2]]*p[5]/D;
     I sec=mass2[p[0]]-overlap;if(sec<0)throw std::runtime_error("negative overlap");
     num[p[2]]-=sec*p[4];
    }
    for(auto &g:groups){
     I scaled=start[g.i]*g.f/D;
     for(auto q:g.sinks)mpz_submul_ui(num[q.first].get_mpz_t(),scaled.get_mpz_t(),q.second);
    }
   }
   for(U j=0;j<m;j++){if(num[j]<0)throw std::runtime_error("negative even mass");mass[j]=(num[j]+D-1)/D;if(z[uv[j^1]])paths+=mass[j];}
   if(k%4==2)mass2=mass;
  }else{
   for(U i=0;i<m;i++)sums[uv[i^1]]+=mass[i];
   for(U j=0;j<m;j++)num[j]=sums[uv[j]]-mass[j^1];
   if(k%4==3){
    for(U t=0;t<nt;t++){
     const U *p=triangles+6*t;
     num[p[2]]-=start[p[0]]*p[3]/D;
    }
   }
   for(auto &x:num)if(x<0)throw std::runtime_error("negative odd mass");mass.swap(num);if(k%4==1)start=mass;
   for(U j=0;j<m;j++)if(z[uv[j^1]])paths+=(mass[j]*w[j]+S-1)/S;
  }
 }
 I frontier=0;for(auto &x:mass)frontier+=x;
 // Backward continuation to TERMINAL only, for the actual frontier.
 // All factors are dominating single occupancy factors. Rounding up.
 constexpr U L=128;
 std::vector<I> back(m),acc(m),next(m);
 for(U i=0;i<m;i++)if(z[uv[i^1]])back[i]=A;
 for(U k=0;k<L;k++){
   std::fill(sums.begin(),sums.end(),I(0));
   for(U j=0;j<m;j++){mw[j]=back[j]*w[j];sums[uv[j]]+=mw[j];}
   for(U i=0;i<m;i++){next[i]=(sums[uv[i^1]]-mw[i^1]+S-1)/S;acc[i]+=next[i];}
   back.swap(next);
 }
 I dot=0,backmax=0;for(U i=0;i<m;i++){dot+=mass[i]*acc[i];if(back[i]>backmax)backmax=back[i];}
 std::string result=paths.get_str()+" "+frontier.get_str()+" "+dot.get_str()+" "+backmax.get_str()+" "+std::to_string(L)+" "+std::to_string(groups.size())+" "+std::to_string(aggregated);
 if(result.size()+1>cap)throw std::runtime_error("out cap");
 std::memcpy(out,result.c_str(),result.size()+1);return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
