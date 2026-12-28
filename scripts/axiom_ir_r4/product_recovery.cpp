#include <bits/stdc++.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
using namespace std;using W=uint64_t;using R=bitset<1024>;
uint32_t u32(const char*p){uint32_t v;memcpy(&v,p,4);return v;}
uint64_t u64(const char*p){uint64_t v;memcpy(&v,p,8);return v;}
static W seed=0x5EED28A904ULL;
W randword(){W x=(seed+=0x9e3779b97f4a7c15ull);x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;x=(x^(x>>27))*0x94d049bb133111ebull;return x^(x>>31);}
R randrow(){R x;array<W,16> words;for(auto& u:words)u=randword(); static_assert(sizeof(R)==sizeof(words));memcpy(&x,words.data(),sizeof(R));return x;}
int main(int argc,char**argv){
 if(argc!=2)return 1;int fd=open(argv[1],O_RDONLY);struct stat st{};if(fd<0||fstat(fd,&st))return 2;
 const char*p=(const char*)mmap(0,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);if(p==MAP_FAILED)return 3;
 int nq=u32(p+20),nb=u32(p+24),nr=u32(p+28);size_t pos=104;
 vector<bool> fixed(nq,false);for(int i=0;i<nr;i++){if(u64(p+pos)!=0)return 4;auto n=u64(p+pos+8);pos+=16;unsigned sl=u32(p+pos),nv=u32(p+pos+4);if(n!=8+sl+4*W(nv))return 4;for(unsigned j=0;j<nv;j++){uint32_t w=u32(p+pos+8+sl+4*j);if(w&0x80000000u)fixed.at(w&0x7fffffffu)=true;}pos+=n;}
 array<const char*,12>sec{};array<W,12>n{};while(pos<(size_t)st.st_size){int k=u64(p+pos);n.at(k)=u64(p+pos+8);sec.at(k)=p+pos+16;pos+=16+n.at(k);}
 vector<R> v(nq),bits(nb),guards{R{}.set()}; for(int i=0;i<nq;i++)if(fixed[i])v[i]=randrow();
 const vector<int> targets{881,877,867,898,866,852,863,873,899,884,857,886}; const vector<W> checkpoints{123063890,147752384}; size_t cp=0;
 const W birth=121861129,cut=123063890;array<W,900> pmask{};vector<pair<R,R>> operands;vector<array<int,3>> source_wires;vector<W> srcpos;set<int>T(targets.begin(),targets.end());
 auto report=[&](W i){array<R,1024>piv{};int rank=0;auto add=[&](R x){while(x.any()){auto a=x._Find_first();if(piv[a].none()){piv[a]=x;rank++;return 1;}x^=piv[a];}return 0;};add(R{}.set());for(int w=0;w<nq;w++)if(find(targets.begin(),targets.end(),w)==targets.end())add(v[w]);int base=rank;int independent=0;for(int w:targets){int d=add(v[w]); independent+=d;cout<<"branch-rank "<<i<<" "<<w<<" "<<d<<"\n";}cout<<"branch-rank "<<i<<" rest_rank="<<base<<" all_rank="<<rank<<" increase="<<independent<<" guard_depth="<<guards.size()-1<<" guard_one="<<guards.back().all()<<endl;
  // Rebuild exactly the rest basis, without any of the twelve target rows.
  piv={};rank=0;add(R{}.set());for(int w=0;w<nq;w++)if(!T.count(w))add(v[w]);
  auto in_span=[&](R x){while(x.any()){auto a=x._Find_first();if(piv[a].none())return false;x^=piv[a];}return true;};
  int nops=0,both=0,prods=0;W unionmask=0;for(int w:targets)unionmask|=pmask[w];
  for(int j=0;j<(int)operands.size();j++)if(unionmask>>j&1){bool a=in_span(operands[j].first),b=in_span(operands[j].second);nops+=a+b;both+=a&&b;bool prod=in_span(operands[j].first&operands[j].second);prods+=prod;cout<<"product "<<i<<" index="<<j<<" source_pos="<<srcpos[j]<<" wires="<<source_wires[j][0]<<","<<source_wires[j][1]<<","<<source_wires[j][2]<<" operands_affine="<<a<<b<<" product_affine="<<prod<<"\n";}
  int residuals=0;for(int w:targets){R residual=v[w];for(int j=0;j<(int)operands.size();j++)if(pmask[w]>>j&1)residual^=operands[j].first&operands[j].second;bool cand=in_span(residual);residuals+=cand;cout<<"residual "<<i<<" wire="<<w<<" terms="<<__builtin_popcountll(pmask[w])<<" affine="<<cand<<"\n";}
  cout<<"poly-summary "<<i<<" captured_products="<<operands.size()<<" active_products="<<__builtin_popcountll(unionmask)<<" recoverable_operands="<<nops<<" recoverable_both="<<both<<" affine_products="<<prods<<" affine_residuals="<<residuals<<endl;
 };
 W c3=0,c2=0,c1=0,cbit=0,ccond=0,hmr=0;
 for(W i=0;i<n[1];i++){
  if(cp<checkpoints.size()&&i==checkpoints[cp]){report(i);if(++cp==checkpoints.size()){cerr<<"sample HMR events="<<hmr<<endl;return 0;}}
  unsigned o=(unsigned char)sec[1][i],base=o&127;
  int k=(base&48)/16,q[3]={};if(k==3){for(int j=0;j<3;j++)q[j]=u32(sec[j+2]+4*c3);c3++;}else if(k==2){q[0]=u32(sec[5]+4*c2);q[1]=u32(sec[6]+4*c2);c2++;}else if(k==1){q[0]=u32(sec[7]+4*c1);c1++;}
  int bit=base&64?u32(sec[8]+4*cbit++):-1;int cond=o&128?u32(sec[9]+4*ccond++):-1;
  if(base==0||base==16||base==32||base==48)continue;
  R guard=guards.back();if(cond>=0)guard&=bits.at(cond);
  if(o==129){guards.push_back(guard);continue;}if(o==1){if(guards.size()==1)return 5;guards.pop_back();continue;}
  if(i>=birth&&i<cut){
   if(base==49&&T.count(q[2])){if(o!=49||guards.size()!=1||T.count(q[0])||T.count(q[1])||operands.size()>=64)return 8;pmask[q[2]]^=W(1)<<operands.size();operands.push_back({v[q[0]],v[q[1]]});source_wires.push_back({q[0],q[1],q[2]});srcpos.push_back(i);}
   else if(base==33&&T.count(q[1])){if(o!=33||guards.size()!=1)return 9;if(T.count(q[0]))pmask[q[1]]^=pmask[q[0]];}
   else if(base==34&&(T.count(q[0])||T.count(q[1]))){if(o!=34||guards.size()!=1||!T.count(q[0])||!T.count(q[1]))return 10;swap(pmask[q[0]],pmask[q[1]]);}
   else if((base==17||base==80)&&T.count(q[0])||(base==50&&(T.count(q[1])||T.count(q[2]))))return 11;
  }
  auto tog=[&](int a,const R&x){v[a]^=guard&x;};
  switch(base){
   case 17:v[q[0]]^=guard;break;
   case 33:tog(q[1],v[q[0]]);break;
   case 49:tog(q[2],v[q[0]]&v[q[1]]);break;
   case 34:{R d=guard&(v[q[0]]^v[q[1]]);v[q[0]]^=d;v[q[1]]^=d;break;}
   case 50:{R d=guard&v[q[0]]&(v[q[1]]^v[q[2]]);v[q[1]]^=d;v[q[2]]^=d;break;}
   case 80:{v[q[0]]&=~guard;R fresh;if(randword()&1)fresh.set();bits[bit]^=guard&(bits[bit]^fresh);hmr++;break;}
   case 64:bits[bit]&=~guard;break;case 65:bits[bit]|=guard;break;case 66:bits[bit]^=guard;break;
   default:cerr<<"unsupported "<<o<<" at "<<i<<endl;return 6;
  }
 }
 return 7;
}
