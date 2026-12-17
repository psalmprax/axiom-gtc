#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
extern "C" int gtc_packed4_requant(const void*,const int8_t*,const int32_t*,int8_t*,size_t,size_t,size_t,size_t,int,int,unsigned,int);
extern "C" int gtc_int4_graph(const void* const* plans,const int32_t* const* biases,const size_t* widths,const int* zeros,const unsigned* shifts,const int* relus,size_t layers,const int8_t*x,int8_t*y,size_t rows,size_t xn,size_t yn){
 if(!plans||!biases||!widths||!zeros||!shifts||!relus||!x||!y||!layers||layers>64||!rows)return 1;
 size_t cap=0;
 for(size_t j=0;j<=layers;++j){if(!widths[j]||rows>10000000/widths[j]||zeros[j]<-128||zeros[j]>127)return 1;cap=std::max(cap,rows*widths[j]);}
 if(xn!=rows*widths[0]||yn!=rows*widths[layers])return 1;
 for(size_t j=0;j<layers;++j)if(!plans[j]||!biases[j]||shifts[j]>31||(relus[j]!=0&&relus[j]!=1))return 1;
 try{std::vector<int8_t>a(cap),b(cap);const int8_t* src=x;for(size_t j=0;j<layers;++j){auto* dst=j%2?b.data():a.data();int status=gtc_packed4_requant(plans[j],src,biases[j],dst,rows,rows*widths[j],rows*widths[j+1],widths[j+1],zeros[j],zeros[j+1],shifts[j],relus[j]);if(status)return status;src=dst;}std::copy(src,src+yn,y);return 0;}catch(...){return 2;}
}
#include <cmath>
#include <string>
#include <unordered_map>
extern "C" int gtc_causal_group64(const double*q,const double*k,const double*v,double*y,size_t n,size_t d,size_t e,size_t*unique){
 if(unique)*unique=0;
 if(!q||!k||!v||!y||!unique||!n||!d||!e||n>16384||d>4096||e>4096||n>10000000/d||n>10000000/e||n>200000000/n||n*n>200000000/std::max(d,e))return 1;
 for(size_t i=0;i<n*d;++i)if(!std::isfinite(q[i])||!std::isfinite(k[i]))return 1;
 for(size_t i=0;i<n*e;++i)if(!std::isfinite(v[i]))return 1;
 try{
  std::unordered_map<std::string,size_t> ids;std::vector<double> keys,sums,counts,scores,result(n*e);double scale=1/std::sqrt(double(d));
  for(size_t i=0;i<n;++i){std::string key(reinterpret_cast<const char*>(k+i*d),d*sizeof(double));auto it=ids.find(key);size_t j;
   if(it==ids.end()){j=counts.size();ids.emplace(std::move(key),j);keys.insert(keys.end(),k+i*d,k+(i+1)*d);sums.resize((j+1)*e);counts.push_back(0);scores.push_back(0);}else j=it->second;
   ++counts[j];for(size_t t=0;t<e;++t){sums[j*e+t]+=v[i*e+t];if(!std::isfinite(sums[j*e+t]))return 1;}
   double hi=-INFINITY;for(size_t a=0;a<counts.size();++a){double z=0;for(size_t t=0;t<d;++t)z+=q[i*d+t]*keys[a*d+t];scores[a]=z*scale;if(!std::isfinite(scores[a]))return 1;hi=std::max(hi,scores[a]);}
   double total=0;auto*out=result.data()+i*e;for(size_t a=0;a<counts.size();++a){double p=std::exp(scores[a]-hi);total+=p*counts[a];for(size_t t=0;t<e;++t)out[t]+=p*sums[a*e+t];}for(size_t t=0;t<e;++t){out[t]/=total;if(!std::isfinite(out[t]))return 1;}
  }*unique=counts.size();std::copy(result.begin(),result.end(),y);return 0;
 }catch(...){return 2;}
}

extern "C" int gtc_kv_group_step64(const double*q,const double*k,const double*v,double*keys,double*sums,double*counts,double*scores,double*y,size_t d,size_t e,size_t capacity,size_t used,size_t index){
 if(!q||!k||!v||!keys||!sums||!counts||!scores||!y||!d||!e||!capacity||capacity>16384||d>4096||e>4096||capacity>10000000/(d+e)||used>capacity||index>used||(index==used&&used==capacity))return 1;
 const bool fresh=index==used;const size_t u=used+(fresh?1:0);
 for(size_t t=0;t<d;++t)if(!std::isfinite(q[t])||!std::isfinite(k[t])||(!fresh&&k[t]!=keys[index*d+t]))return 1;
 for(size_t t=0;t<e;++t)if(!std::isfinite(v[t])||!std::isfinite((fresh?0:sums[index*e+t])+v[t]))return 1;
 double hi=-INFINITY;const double scale=1/std::sqrt(double(d));
 for(size_t a=0;a<u;++a){
  if(a<used&&(!std::isfinite(counts[a])||counts[a]<1||counts[a]>double(capacity)))return 1;
  const double* key=(fresh&&a==index)?k:keys+a*d;double z=0;
  for(size_t t=0;t<d;++t)z+=q[t]*key[t];
  scores[a]=z*scale;if(!std::isfinite(scores[a]))return 1;hi=std::max(hi,scores[a]);
 }
 std::fill(y,y+e,0);double denom=0;
 for(size_t a=0;a<u;++a){
  const double p=std::exp(scores[a]-hi);const double count=(fresh&&a==index?0:counts[a])+(a==index?1:0);
  denom+=p*count;
  for(size_t t=0;t<e;++t){double s=(fresh&&a==index?0:sums[a*e+t])+(a==index?v[t]:0);y[t]+=p*s;}
 }
 for(size_t t=0;t<e;++t){y[t]/=denom;if(!std::isfinite(y[t]))return 1;}
 // Commit cache only after all numerical checks pass.
 if(fresh){std::copy(k,k+d,keys+index*d);std::copy(v,v+e,sums+index*e);counts[index]=1;}
 else{for(size_t t=0;t<e;++t)sums[index*e+t]+=v[t];counts[index]+=1;}
 return 0;
}
