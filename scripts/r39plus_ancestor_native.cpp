#define main archived_main
#include "axiom_r37_commuting_pairs.cpp"
#undef main
#include <random>
int main(int argc,char**argv){try{
 require(argc==3,"SOURCE INPUT");Source s(argv[1]);ifstream in(argv[2],ios::binary);
 vector<W>v(s.nq),bits(s.nb);W expect;in.read((char*)v.data(),8*v.size());in.read((char*)bits.data(),8*bits.size());in.read((char*)&expect,8);require(bool(in),"input");auto initial=v;
 mt19937_64 rng(454501);W all=~W(0),phase=0,count=0,static_t=0;vector<W>guards{all};
 for(I i=0;i<s.ops;i++){W bo=s.ofs[8],co=s.ofs[9];auto e=s.next(i);int cl=e.base&64?u32(s.sec[8]+bo):-1,c=e.op&128?u32(s.sec[9]+co):-1;W g=guards.back();if(c>=0)g&=bits[c];
  if(e.op==129){guards.push_back(g);continue;}if(e.op==1){guards.pop_back();continue;}
  auto a=e.q[0],b=e.q[1],t=e.q[2];W x=v[a],y=v[b],z=v[t];
  if(e.k==3){static_t++;count+=__builtin_popcountll(g);}
  switch(e.base){
   case 0:break;case 16:phase^=g&x;break;case 32:phase^=g&x&y;break;case 48:phase^=g&x&y&z;break;
   case 17:v[a]^=g;break;case 33:v[b]^=g&x;break;case 49:v[t]^=g&x&y;break;
   case 34:{W d=(x^y)&g;v[a]^=d;v[b]^=d;break;}case 50:{W d=(y^z)&g&x;v[b]^=d;v[t]^=d;break;}
   case 80:{W mask=rng();phase^=mask&x&g;v[a]&=~g;bits[cl]=(bits[cl]&~g)|(mask&g);break;}
   case 64:bits[cl]&=~g;break;case 65:bits[cl]|=g;break;case 66:bits[cl]^=g;break;
   default:throw runtime_error("opcode");
  }
 }
 s.finish();W diff=0;for(int i=0;i<s.nq;i++)diff|=v[i]^initial[i];
 cout<<"{\"static_T_like\":"<<static_t<<",\"active_T_like_mean\":"<<(double)count/64<<",\"restoration_errors\":"<<__builtin_popcountll(diff)<<",\"diff_bits\":"<<diff<<",\"phase_errors\":"<<__builtin_popcountll(phase^expect)<<",\"phase_bits\":"<<phase<<"}\n";
 }catch(exception&e){cerr<<e.what()<<"\n";return 1;}return 0;}
