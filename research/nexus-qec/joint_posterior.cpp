#include <bits/stdc++.h>
using namespace std;using U=unsigned __int128;using I=__int128_t;
struct Hash{size_t operator()(U k)const{uint64_t x=k,y=k>>64;x^=y+0x9e3779b97f4a7c15ull+(x<<6)+(x>>2);x^=x>>30;x*=0xbf58476d1ce4e5b9ull;x^=x>>27;x*=0x94d049bb133111ebull;return x^(x>>31);}};
using Poly=unordered_map<U,I,Hash>;using List=vector<pair<U,I>>;
I get(const Poly&p,U k){auto it=p.find(k);return it==p.end()?0:it->second;}
Poly product(const Poly&a,const Poly&b){Poly r;for(auto [x,v]:a)for(auto [y,w]:b)r[x^y]+=v*w;return r;}
Poly list_square(const List&a){Poly r; for(size_t i=0;i<a.size();i++){auto[x,v]=a[i];r[0]+=v*v;for(size_t j=0;j<i;j++){auto[y,w]=a[j];r[x^y]+=2*v*w;}}return r;}
void add(Poly&a,const Poly&b,I sign=1){for(auto [x,v]:b)a[x]+=sign*v;}
// Immutable sparse table: explicit occupancy, exact 128-bit keys/values.
struct Flat {
 vector<U> keys; vector<I> vals; vector<unsigned char> used; size_t mask;
 Flat():keys(2),vals(2),used(2),mask(1){}
 explicit Flat(size_t cap){size_t n=2;while(n<cap*2)n*=2;keys.resize(n);vals.resize(n);used.resize(n);mask=n-1;}
 void inc(U k,I v){size_t j=Hash{}(k)&mask;while(used[j]&&keys[j]!=k)j=(j+1)&mask;if(!used[j]){used[j]=1;keys[j]=k;}vals[j]+=v;}
 explicit Flat(const Poly&p){size_t n=2;while(n<p.size()*2)n*=2;keys.resize(n);vals.resize(n);used.resize(n);mask=n-1;
 for(auto[k,v]:p)if(v){size_t j=Hash{}(k)&mask;while(used[j])j=(j+1)&mask;used[j]=1;keys[j]=k;vals[j]=v;}}
 I get(U k)const{size_t j=Hash{}(k)&mask;while(used[j]){if(keys[j]==k)return vals[j];j=(j+1)&mask;}return 0;}
};
Flat flat_square(const List&a){Flat r(a.size()*(a.size()-1)/2+1);for(size_t i=0;i<a.size();i++){auto[x,v]=a[i];r.inc(0,v*v);for(size_t j=0;j<i;j++){auto[y,w]=a[j];r.inc(x^y,2*v*w);}}return r;}
string str(I x){if(!x)return "0";bool neg=x<0;if(neg)x=-x;string s;while(x){s.push_back('0'+x%10);x/=10;}if(neg)s+='-';reverse(s.begin(),s.end());return s;}
U readkey(){uint64_t a,b;cin>>a>>b;return U(a)|(U(b)<<64);}
unsigned pop(U k){return __builtin_popcountll((uint64_t)k)+__builtin_popcountll((uint64_t)(k>>64));}
int main(){
 ios::sync_with_stdio(false);cin.tie(nullptr);
 int N,L,Q,M;long long D;cin>>N>>L>>Q>>D>>M;if(N<1||M<1||M>2||N+M>127||D<=0||D>1000000||L<1||L>10000||Q<1||Q>1000000)return 2;
 Poly A,B,C;I sum=0,square=0,cubic=0;
 for(int i=0;i<L;i++){int k;cin>>k;if(k<1||k>15)return 3;Poly f;I mass=0;for(int j=0;j<k;j++){U key=readkey();long long w;cin>>w;if(w<1||w>1000||key>>(N+M))return 3;f[key]+=w;mass+=w;}
 auto f2=product(f,f);auto f3=product(f2,f);add(A,f);add(B,f2);add(C,f3);sum+=mass;square+=mass*mass;cubic+=mass*mass*mass;}
 if(sum>100000000000LL||D>1000000)return 9; List avec(A.begin(),A.end());if(avec.size()>2000)return 9;
 Flat fF=flat_square(avec);I check=0;size_t a2size=0;
 for(auto[k,v]:B)fF.inc(k,-v);
 for(size_t j=0;j<fF.keys.size();j++)if(fF.used[j]){I v=fF.vals[j];if(v<0||v%2)return 4;check+=v/2;fF.vals[j]*=3;a2size++;}
 if(check!=(sum*sum-square)/2)return 5;
 vector<List>AL(N+M),BL(N+M);unsigned maxpop=0;
 for(auto [k,v]:A){maxpop=max(maxpop,pop(k));for(int i=0;i<N+M;i++)if(k>>i&1)AL[i].push_back({k,v});}
 for(auto [k,v]:B)for(int i=0;i<N+M;i++)if(k>>i&1)BL[i].push_back({k,v});
 Flat fA(A),fC(C);vector<Flat> fAS;for(auto&p:AL)fAS.emplace_back(flat_square(p));
 int K=1<<M;I d=D;unsigned long long lookups=0,queries=0,ordinary_lookups=0,zero_skips=0;
 for(int i=0;i<Q;i++){U key=readkey();if(key>>N)return 6;I m2[4],m3[4];for(int l=0;l<K;l++){
 U q=key|(U(l)<<N);I e3=0;
 if(pop(q)<=3*maxpop){
  ordinary_lookups+=A.size();queries++;
  if(!q){I aaa=0,ab=0;for(auto [a,v]:A){aaa+=v*(fF.get(q^a)/3-2*get(B,q^a));lookups+=2;}e3=aaa-3*ab+2*fC.get(q);}
  else{
   int bit=-1;size_t best=SIZE_MAX;
   for(int j=0;j<N+M;j++)if(q>>j&1){size_t cost=2*AL[j].size()+BL[j].size();if(cost<best){best=cost;bit=j;}}
   I aaa=0,ab=0;
   for(auto[a,v]:AL[bit]){aaa+=v*(fF.get(q^a)-2*fAS[bit].get(q^a));lookups+=2;}
   for(auto[b,v]:BL[bit]){ab+=v*fA.get(q^b);lookups++;}
   e3=aaa-3*ab+2*fC.get(q);
  }
  if(e3<0||e3%6)return 7;e3/=6;
 }else zero_skips++;
 I e2=fF.get(q)/3;if(e2<0||e2%2)return 8;
 m2[l]=(q==0?d*d:0)+d*fA.get(q)+e2/2;m3[l]=d*m2[l]+e3;}
 for(int l=0;l<K;l++)cout<<(l?" ":"")<<str(m2[l]);for(int l=0;l<K;l++)cout<<" "<<str(m3[l]);cout<<"\n";}
 cerr<<"A "<<A.size()<<" A2 "<<a2size<<" order3_queries "<<queries<<" zero_skips "<<zero_skips<<" sparse_probe_lookups "<<lookups<<" old_signature_iterations "<<ordinary_lookups<<"\n";
}
