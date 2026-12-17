#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
namespace {
bool add_checked(int64_t a,int64_t b,int64_t&out){
 if((b>0&&a>std::numeric_limits<int64_t>::max()-b)||(b<0&&a<std::numeric_limits<int64_t>::min()-b))return false;
 out=a+b;return true;
}
bool scale_checked(int64_t a,int64_t b,int64_t&out){
 if(!a||!b){out=0;return true;}
 const auto hi=std::numeric_limits<int64_t>::max(),lo=std::numeric_limits<int64_t>::min();
 if(b>0){if(a>hi/b||a<lo/b)return false;}
 else{if(a>0&&b<lo/a)return false;if(a<0&&b<hi/a)return false;}
 out=a*b;return true;
}
}
extern "C" int gtc_linear_circuit_i64(const int64_t*x,const int64_t*nodes,const int64_t*outputs,int64_t*y,size_t rows,size_t n,size_t o,size_t m,size_t xn,size_t nn,size_t on,size_t yn){
 if(!x||!outputs||!y||(m&&!nodes)||!rows||!n||!o||n>128||o>128||rows>4096||m>16384||rows>20000000/(n+o+m)||xn!=rows*n||nn!=3*m||on!=o||yn!=rows*o)return 1;
 for(size_t j=0;j<m;++j){const auto op=nodes[3*j],a=nodes[3*j+1],b=nodes[3*j+2];const size_t end=n+1+j;
  if(a<0||size_t(a)>=end||(op==0?(b< -128||b>127):op==1?(b<0||size_t(b)>=end):true))return 1;
 }
 for(size_t j=0;j<o;++j)if(outputs[j]<0||size_t(outputs[j])>=n+1+m)return 1;
 try{
  std::vector<int64_t>v(n+1+m),result(rows*o);
  for(size_t r=0;r<rows;++r){
   std::copy(x+r*n,x+(r+1)*n,v.begin());v[n]=0;
   for(size_t j=0;j<m;++j){const auto op=nodes[3*j],a=nodes[3*j+1],b=nodes[3*j+2];auto&z=v[n+1+j];
    if(!(op==0?scale_checked(v[size_t(a)],b,z):add_checked(v[size_t(a)],v[size_t(b)],z)))return 2;
   }
   for(size_t j=0;j<o;++j)result[r*o+j]=v[size_t(outputs[j])];
  }
  std::copy(result.begin(),result.end(),y);return 0;
 }catch(...){return 3;}
}
