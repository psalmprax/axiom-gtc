#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <string>
using U=uint64_t;
struct Record { uint8_t op,len; const uint8_t* v; };
static uint16_t wire(const Record &g,int j){return uint16_t(g.v[2*j])|uint16_t(g.v[2*j+1])<<8;}
static std::vector<uint8_t> read(const std::string &p){
  std::ifstream f(p,std::ios::binary|std::ios::ate);if(!f)throw std::runtime_error("open "+p);
  auto len=f.tellg();std::vector<uint8_t> s(static_cast<size_t>(len));f.seekg(0);f.read(reinterpret_cast<char*>(s.data()),len);if(!f)throw std::runtime_error("read "+p);return s;
}
static std::vector<Record> parse(const std::vector<uint8_t>& b){
  std::vector<Record> r;size_t i=0;
  while(i<b.size()){if(i+2>b.size())throw std::runtime_error("truncated");uint8_t op=b[i],len=b[i+1];i+=2;
    if(i+2*len>b.size())throw std::runtime_error("truncated wires");
    if((op<5 && len!=std::array<uint8_t,5>{1,2,3,2,2}[op])||(op==5&&len!=36)||(op==6&&len!=38)||op>6)throw std::runtime_error("opcode/arity");
    r.push_back({op,len,b.data()+i});i+=2*len;
  }return r;
}
struct Sim{
  std::vector<U> v;U phase=0;std::array<U,5> counts{};int peak=-1;const std::vector<Record>& tpl;
  Sim(int width,const std::vector<Record>& t):v(width),tpl(t){}
  inline void gate(uint8_t op,int a,int b=0,int c=0){
    if(a>=int(v.size()) || (op!=0&&b>=int(v.size())) || (op==2&&c>=int(v.size())))throw std::runtime_error("address");
    peak=std::max(peak,a);if(op!=0)peak=std::max(peak,b);if(op==2)peak=std::max(peak,c);
    counts[op]++;
    switch(op){case 0:v[a]^=~U(0);break;case 1:v[b]^=v[a];break;case 2:v[c]^=v[a]&v[b];break;case 3:std::swap(v[a],v[b]);break;case 4:phase^=v[a]&v[b];break;default:throw std::runtime_error("not primitive");}
  }
  inline void rec(const Record& g,bool reverse){
    if(g.op<5){gate(g.op,wire(g,0),g.len>1?wire(g,1):0,g.len>2?wire(g,2):0);return;}
    // Macro expands to exactly the exported 12-bit rank-product gate
    // template. Reversing the macro reverses the primitive expansion.
    int ws[38];for(int i=0;i<g.len;i++)ws[i]=wire(g,i);
    auto apply=[&](const Record& t){
      int a=ws[wire(t,0)],b=t.len>1?ws[wire(t,1)]:0,c=t.len>2?ws[wire(t,2)]:0;
      if(g.op==6&&t.op==2){gate(2,ws[36],a,ws[37]);gate(2,ws[37],b,c);gate(2,ws[36],a,ws[37]);}
      else gate(t.op,a,b,c);
    };
    if(reverse){for(auto i=tpl.rbegin();i!=tpl.rend();++i)apply(*i);}else{for(auto&t:tpl)apply(t);}
  }
};
int main(int argc,char**argv){
  if(argc!=6&&argc!=7){std::cerr<<"usage: replay width input template forward scan [forward_state]\n";return 2;}
  int width=std::stoi(argv[1]);auto in=read(argv[2]),tb=read(argv[3]),fb=read(argv[4]),sb=read(argv[5]);auto templ=parse(tb),f=parse(fb),s=parse(sb);
  for(auto&g:templ){if(g.op>=5)throw std::runtime_error("recursive template");for(int i=0;i<g.len;i++)if(wire(g,i)>=36)throw std::runtime_error("template address");}
  if(in.size()!=size_t(width+1)*8)throw std::runtime_error("input size");
  auto get=[&](int i){U x=0;for(int j=0;j<8;j++)x|=U(in[8*i+j])<<(8*j);return x;};
  Sim a(width,templ);for(int i=0;i<width;i++)a.v[i]=get(i);auto initial=a.v;U want=get(width);
  for(auto&g:f)a.rec(g,false);
  if(argc==7){std::ofstream dump(argv[6],std::ios::binary);for(U x:a.v){for(int j=0;j<8;j++)dump.put(char((x>>(8*j))&255));}if(!dump)throw std::runtime_error("dump");}
  for(auto&g:s)a.rec(g,false);for(auto i=f.rbegin();i!=f.rend();++i)a.rec(*i,true);
  U restoration=0;for(int i=0;i<width;i++)restoration|=a.v[i]^initial[i];
  U wrong=a.phase^want;
  std::cout<<"{\"max_wire\":"<<a.peak<<",\"expanded_X\":"<<a.counts[0]<<",\"expanded_CX\":"<<a.counts[1]<<",\"expanded_CCX\":"<<a.counts[2]<<",\"expanded_SWAP\":"<<a.counts[3]<<",\"expanded_CZ\":"<<a.counts[4]<<",\"restoration_errors\":"<<__builtin_popcountll(restoration)<<",\"phase_errors\":"<<__builtin_popcountll(wrong)<<",\"forward_records\":"<<f.size()<<",\"scan_records\":"<<s.size()<<"}\n";
  return restoration||wrong?1:0;
}
