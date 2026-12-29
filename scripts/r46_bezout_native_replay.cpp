// Independent bit-sliced signed-branch replay of emitted R45 IR, no Python simulator.
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include <stdexcept>
using U=uint64_t;
template<class T>T read(std::istream &f){T v;f.read((char*)&v,sizeof(T));if(!f)throw std::runtime_error("truncated");return v;}
int main(int argc,char**argv){try{
 if(argc!=5)throw std::runtime_error("gates input output seed");
 std::ifstream g(argv[1],std::ios::binary),in(argv[2],std::ios::binary);std::ofstream out(argv[3],std::ios::binary);
 uint16_t n=read<uint16_t>(in),lanes=read<uint16_t>(in);if(!n||!lanes||lanes>64)throw std::runtime_error("width/lanes");U all=lanes==64?~U(0):(U(1)<<lanes)-1;
 std::vector<U>q(n),cb;for(auto&v:q)v=read<U>(in);if(in.peek()!=EOF)throw std::runtime_error("input trailing");
 std::mt19937_64 rng(std::stoull(argv[4]));U phase=0;std::array<U,8>counts{};
 while(g.peek()!=EOF){
  uint8_t op=read<uint8_t>(g),nq=read<uint8_t>(g);uint16_t nc=read<uint16_t>(g);if(op>=counts.size()||nq<1||nq>3)throw std::runtime_error("opcode/arity");counts[op]++;
  std::array<uint16_t,3>w{};for(int i=0;i<nq;i++){w[i]=read<uint16_t>(g);if(w[i]>=n)throw std::runtime_error("wire");for(int j=0;j<i;j++)if(w[i]==w[j])throw std::runtime_error("alias");}
  U mask=0;uint32_t hmr=0;for(int i=0;i<nc;i++){uint32_t b=read<uint32_t>(g);if(op==4)hmr=b;else{if(b>=cb.size())throw std::runtime_error("classical use before definition");mask^=cb[b];}}
  if(op==0&&nq==1&&!nc)q[w[0]]^=all;
  else if(op==1&&nq==2&&!nc)q[w[1]]^=q[w[0]];
  else if(op==2&&nq==3&&!nc)q[w[2]]^=q[w[0]]&q[w[1]];
  else if(op==3&&nq==2&&!nc)std::swap(q[w[0]],q[w[1]]);
  else if(op==4&&nq==1&&nc==1){if(hmr!=cb.size())throw std::runtime_error("nonsequential HMR");U m=rng()&all;cb.push_back(m);phase^=m&q[w[0]];q[w[0]]=0;}
  else if(op==5&&nq==2)phase^=mask&q[w[0]]&q[w[1]];
  else if(op==6&&nq==1)phase^=mask&q[w[0]];
  else if(op==7&&nq==2&&!nc)phase^=q[w[0]]&q[w[1]];
  else throw std::runtime_error("unsupported gate shape");
 }
 for(auto v:q)out.write((char*)&v,8);out.write((char*)&phase,8);if(!out)throw std::runtime_error("output");
 std::cout<<"{\"phase_mask\":"<<phase<<",\"counts\":[";for(int i=0;i<8;i++){if(i)std::cout<<",";std::cout<<counts[i];}std::cout<<"]}\n";
}catch(std::exception&e){std::cerr<<e.what()<<"\n";return 1;}return 0;}
