// Independent fixed-precision exact terminal and all-ones continuation bounds.
// Input: n vertices, m undirected edges, L, boundary count; boundaries; edge u v upper w.
#include <gmpxx.h>
#include <vector>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <cassert>
#include <algorithm>
using Q=mpz_class;
using U=uint64_t;
struct Arc{U u,v,w;};
int main(int argc,char**argv){
 assert(argc==2);std::ifstream f(argv[1]);U n,m,L,nb;f>>n>>m>>L>>nb;assert(f&&L);
 const Q A("10000000000000000000000000000000000000000");const U S=1000000000;
 std::vector<uint8_t> boundary(n);for(U j=0;j<nb;j++){U i;f>>i;assert(i<n&&!boundary[i]);boundary[i]=1;}
 std::vector<Arc> arcs;arcs.reserve(2*m);
 for(U j=0;j<m;j++){U u,v,w;f>>u>>v>>w;assert(f&&u<n&&v<n&&u!=v&&w<S);arcs.push_back({u,v,w});arcs.push_back({v,u,w});}
 std::vector<Q> back(2*m),next(2*m),acc(2*m),sum(n),weighted(2*m);
 auto step=[&](){
   std::fill(sum.begin(),sum.end(),Q(0));
   for(U j=0;j<arcs.size();j++){weighted[j]=back[j]*arcs[j].w;sum[arcs[j].u]+=weighted[j];}
   for(U i=0;i<arcs.size();i++){assert(sum[arcs[i].v]>=weighted[i^1]);next[i]=(sum[arcs[i].v]-weighted[i^1]+S-1)/S;}
   back.swap(next);
 };
 for(U i=0;i<arcs.size();i++)if(boundary[arcs[i].v])back[i]=A;
 for(U l=0;l<L;l++){step();for(U i=0;i<arcs.size();i++)acc[i]+=back[i];}
 std::cout<<*std::max_element(acc.begin(),acc.end())<<" "<<*std::max_element(back.begin(),back.end())<<"\n";
 std::fill(back.begin(),back.end(),A);
 for(U l=0;l<16;l++){step();std::cout<<*std::max_element(back.begin(),back.end())<<(l==15?'\n':' ');}
}
