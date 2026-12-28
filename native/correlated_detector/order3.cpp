// Exact categorical projected-fault likelihood, restricted to <=3 locations.
// For nonzero detector histories, anchor at a least-populated violated bit.
#include <array>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
using Mask=std::array<uint64_t,8>;
struct Hash {
 size_t operator()(const Mask& a) const noexcept {
   uint64_t h=0x9e3779b97f4a7c15ULL;
   for(auto w:a){w^=w>>30;w*=0xbf58476d1ce4e5b9ULL;w^=w>>27;w*=0x94d049bb133111ebULL;w^=w>>31;h^=w+0x9e3779b97f4a7c15ULL+(h<<6)+(h>>2);}
   return h;
 }
};
static Mask xo(const Mask&a,const Mask&b){Mask r;for(unsigned i=0;i<8;i++)r[i]=a[i]^b[i];return r;}
static bool bit(const Mask&a,unsigned q){return (a[q/64]>>(q%64))&1;}
using Entry=std::pair<uint32_t,double>;
struct Group {Mask d;uint16_t l;double sum=0,sq=0,cube=0;std::vector<Entry> v;};
struct Solver{
 unsigned width,k;std::vector<Group> g;
 std::unordered_map<Mask,std::vector<unsigned>,Hash> index;
 std::vector<std::vector<unsigned>> adjacency;
 Solver(unsigned width_,unsigned k_):width(width_),k(k_),adjacency(width_){}
 void build(){
  for(unsigned i=0;i<g.size();i++){
    index[g[i].d].push_back(i);
    for(unsigned q=0;q<width;q++)if(bit(g[i].d,q))adjacency[q].push_back(i);
  }
 }
 static double cross(const Group&a,const Group&b){
   size_t i=0,j=0;double v=0;
   while(i<a.v.size()&&j<b.v.size()){
     if(a.v[i].first<b.v[j].first)i++;
     else if(a.v[i].first>b.v[j].first)j++;
     else{v+=a.v[i].second*b.v[j].second;i++;j++;}
   }return v;
 }
 static double triple_overlap(const Group&a,const Group&b,const Group&c){
   size_t i=0,j=0,k=0;double v=0;
   while(i<a.v.size()&&j<b.v.size()&&k<c.v.size()){
     auto mx=std::max({a.v[i].first,b.v[j].first,c.v[k].first});
     if(a.v[i].first<mx){i++;continue;}
     if(b.v[j].first<mx){j++;continue;}
     if(c.v[k].first<mx){k++;continue;}
     v+=a.v[i].second*b.v[j].second*c.v[k].second;i++;j++;k++;
   }return v;
 }
 static double pair_mass(const Group&a,const Group&b){return std::max(0.,a.sum*b.sum-cross(a,b));}
 static double triple_mass(const Group&a,const Group&b,const Group&c){
   return std::max(0.,a.sum*b.sum*c.sum-cross(a,b)*c.sum-cross(a,c)*b.sum-cross(b,c)*a.sum+2*triple_overlap(a,b,c));
 }
 // Sum three-location paths h,g,g (g != h) with identical signature g
 // cancelling detector + logical. For g == h, count unordered triples.
 double repeat(const Group&h)const{
   double out=0;
   for(const auto&b:g){
     double v=h.sum*(b.sum*b.sum-b.sq)/2;
     v-=b.sum*cross(h,b)-triple_overlap(h,b,b);
     if(&h==&b)v/=3;
     out+=std::max(0.,v);
   }return out;
 }
 int solve(const Mask&d,unsigned order,uint64_t cap,uint16_t&logical,double&confidence,uint64_t&paths,uint64_t&checks)const{
   unsigned anchor=width;size_t few=std::numeric_limits<size_t>::max();
   for(unsigned q=0;q<width;q++)if(bit(d,q)&&adjacency[q].size()<few){anchor=q;few=adjacency[q].size();}
   if(anchor==width){logical=0;confidence=1;paths=0;checks=0;return 0;}
   std::vector<double> mass(1u<<k,0.);
   auto add=[&](uint16_t l,double p){if(p>1e-25){mass[l]+=p;paths++;}};
   auto single=index.find(d);
   if(single!=index.end())for(auto i:single->second){add(g[i].l,g[i].sum);if(order>=3)add(g[i].l,repeat(g[i]));}
   if(order>=2)for(auto i:adjacency[anchor]){
     auto target=xo(d,g[i].d);auto it=index.find(target);
     if(it!=index.end())for(auto j:it->second){
       if(j==i||(j<i&&bit(g[j].d,anchor)))continue;
       add(g[i].l^g[j].l,pair_mass(g[i],g[j]));
     }
     if(order>=3){
       unsigned second=width;size_t few2=std::numeric_limits<size_t>::max();
       for(unsigned q=0;q<width;q++)if(bit(target,q)&&adjacency[q].size()<few2){second=q;few2=adjacency[q].size();}
       auto visit=[&](unsigned j)->bool{
         if(j==i||(j<i&&bit(g[j].d,anchor)))return true;
         checks++;if(checks>cap)return false;
         auto it2=index.find(xo(target,g[j].d));if(it2==index.end())return true;
         for(auto z:it2->second){
           if(z==j||z==i||(z<i&&bit(g[z].d,anchor)))continue;
           if(second==width ? z<j : (z<j&&bit(g[z].d,second)))continue;
           add(g[i].l^g[j].l^g[z].l,triple_mass(g[i],g[j],g[z]));
         }
         return true;
       };
       if(second==width){for(unsigned j=0;j<g.size();j++)if(!visit(j))return 2;}
       else for(auto j:adjacency[second])if(!visit(j))return 2;
     }
   }
   double total=0,best=0;logical=0;
   for(unsigned j=0;j<mass.size();j++){total+=mass[j];if(mass[j]>best){best=mass[j];logical=j;}}
   confidence=total?best/total:0;
   return total?0:1;
 }
 double injective_mass(const std::vector<unsigned>& path)const{
   // For a small path, decompose disjoint-location factors. Usually each
   // mechanism has only a handful of physical locations.
   bool overlap=false;double independent=1.;
   for(unsigned i=0;i<path.size();i++){
     independent*=g[path[i]].sum;
     for(unsigned j=0;j<i;j++)if(cross(g[path[i]],g[path[j]])>0)overlap=true;
   }
   if(!overlap)return independent;
   std::vector<unsigned> order=path;
   std::sort(order.begin(),order.end(),[&](auto a,auto b){return g[a].v.size()<g[b].v.size();});
   std::vector<uint32_t> used;
   auto f=[&](auto&& self,unsigned i)->double{
     if(i==order.size())return 1.;
     double m=0.;
     for(auto [loc,w]:g[order[i]].v)if(std::find(used.begin(),used.end(),loc)==used.end()){
       used.push_back(loc);m+=w*self(self,i+1);used.pop_back();
     }return m;
   };
   return f(f,0);
 }
 int deep(const Mask&d,unsigned order,uint64_t cap,uint16_t&logical,double&confidence,uint64_t&paths,uint64_t&checks)const{
   std::vector<double> mass(1u<<k,0.);
   std::vector<unsigned> path;std::vector<std::pair<unsigned,unsigned>> anchors;
   bool capped=false;
   auto admissible=[&](unsigned j){
     if(std::find(path.begin(),path.end(),j)!=path.end())return false;
     for(auto [q,i]:anchors)if(j<i&&bit(g[j].d,q))return false;
     return true;
   };
   auto rec=[&](auto&& self,const Mask&res,uint16_t lg,unsigned depth)->void{
     if(capped)return;
     unsigned q=width;size_t few=std::numeric_limits<size_t>::max();
     for(unsigned j=0;j<width;j++)if(bit(res,j)&&adjacency[j].size()<few){q=j;few=adjacency[j].size();}
     if(q==width){double w=injective_mass(path);if(w>1e-25){mass[lg]+=w;paths++;}return;}
     if(depth==order)return;
     if(depth+1==order){
       auto it=index.find(res);if(it==index.end())return;
       for(unsigned j:it->second)if(admissible(j)){
         checks++;if(checks>cap){capped=true;return;}
         path.push_back(j);double w=injective_mass(path);path.pop_back();
         if(w>1e-25){mass[lg^g[j].l]+=w;paths++;}
       }return;
     }
     for(unsigned j:adjacency[q])if(admissible(j)){
       checks++;if(checks>cap){capped=true;return;}
       path.push_back(j);anchors.emplace_back(q,j);
       self(self,xo(res,g[j].d),lg^g[j].l,depth+1);
       anchors.pop_back();path.pop_back();
       if(capped)return;
     }
   };
   rec(rec,d,0,0);if(capped)return 2;
   double total=0,best=0;logical=0;
   for(unsigned j=0;j<mass.size();j++){total+=mass[j];if(mass[j]>best){best=mass[j];logical=j;}}
   confidence=total?best/total:0;return total?0:1;
 }
};
extern "C" {
void* r18_create(unsigned width,unsigned k,unsigned n,const uint64_t* masks,const uint16_t* logical,const uint32_t* ptr,const uint32_t* loc,const double* weight){
 try{
   if(width<1||width>512||k<1||k>16||!n)return nullptr;
   auto s=std::make_unique<Solver>(width,k);s->g.resize(n);
   for(unsigned i=0;i<n;i++){
     auto &v=s->g[i];for(unsigned j=0;j<8;j++)v.d[j]=masks[i*8+j];
     v.l=logical[i];if(v.l>=(1u<<k)||ptr[i]>=ptr[i+1])return nullptr;
     for(unsigned j=ptr[i];j<ptr[i+1];j++){
       double w=weight[j];if(!(w>0)||(!v.v.empty()&&loc[j]<=v.v.back().first))return nullptr;
       v.v.emplace_back(loc[j],w);v.sum+=w;v.sq+=w*w;v.cube+=w*w*w;
     }
   }
   s->build();return s.release();
 }catch(...){return nullptr;}
}
void r18_free(void*p){delete static_cast<Solver*>(p);}
int r18_decode(void*p,const uint64_t*d,unsigned order,uint64_t cap,uint16_t*logical,double*confidence,uint64_t*paths,uint64_t*checks){
 if(!p||order<1||order>5)return -1;
 Mask m;for(unsigned i=0;i<8;i++)m[i]=d[i];*paths=0;*checks=0;
 try{auto*s=static_cast<Solver*>(p);return order<=3?s->solve(m,order,cap,*logical,*confidence,*paths,*checks):s->deep(m,order,cap,*logical,*confidence,*paths,*checks);}catch(...){return -1;}
}
}
