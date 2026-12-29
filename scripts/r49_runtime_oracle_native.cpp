// Independent signed bit-slice runtime-mask execution. All macros expand
// the literal provided gate templates, never a field arithmetic shortcut.
#define main archived_main
#ifdef R49_OPT
#include "r44_native_optimized_replay.cpp"
#else
#include "r43_native_macro_replay.cpp"
#endif
#undef main
#include <random>
#include <limits>
struct RRec {int op;std::vector<int> q,c;};
std::vector<RRec> parse_runtime(const std::vector<uint8_t>& b){
  std::vector<RRec> out;size_t i=0;
  auto get=[&](){if(i+2>b.size())throw std::runtime_error("runtime truncated");int x=b[i]|int(b[i+1])<<8;i+=2;return x;};
  while(i<b.size()){
    if(i+3>b.size())throw std::runtime_error("runtime header");int op=b[i++],n=b[i++],m=b[i++];
    if(op<0||op>9||op==5||op==6||n!=std::array<int,10>{1,2,3,2,2,0,0,1,2,2}[op])throw std::runtime_error("runtime opcode/arity");
    if((op<5&&m)||(op==7&&m!=1)||((op==8||op==9)&&!m))throw std::runtime_error("runtime classical control");
    RRec r{op,{},{}};for(int j=0;j<n;j++)r.q.push_back(get());for(int j=0;j<m;j++)r.c.push_back(get());out.push_back(std::move(r));
  }return out;
}
static U read64(const std::vector<uint8_t>& b,size_t j){U x=0;for(int k=0;k<8;k++)x|=U(b[8*j+k])<<(8*k);return x;}
int main(int argc,char**argv){
 try{
  if(argc!=11)throw std::runtime_error("usage WIDTH INPUT TEMPLATE FORWARD CHART ADVANCE PHASE SITE STATE SEED");
  int width=std::stoi(argv[1]);auto in=read(argv[2]),tb=read(argv[3]),fb=read(argv[4]),cb=read(argv[5]),ab=read(argv[6]),pb=read(argv[7]),sites=read(argv[8]);
  auto t=parse(tb),f=parse(fb),chart=parse(cb),advance=parse(ab);auto p=parse_runtime(pb);
  if(sites.size()!=4095*2||in.size()!=size_t(width+49140+1)*8)throw std::runtime_error("input or site size");
  for(auto &g:t){if(g.op>=5)throw std::runtime_error("recursive template");for(int i=0;i<g.len;i++)if(wire(g,i)>=36)throw std::runtime_error("template wire");}
  Sim a(width,t);std::vector<U> masks(49140);for(int i=0;i<width;i++)a.v[i]=read64(in,i);for(int i=0;i<49140;i++)masks[i]=read64(in,width+i);
  auto initial=a.v;U want=read64(in,width+49140);std::mt19937_64 rng(std::stoull(argv[10]));
  #ifdef R49_OPT
  U removed=0;f=cancel(f,removed);a.stream(f,false);
#else
  for(auto&g:f)a.rec(g,false);
#endif
  std::ofstream dump(argv[9],std::ios::binary);for(U x:a.v){for(int j=0;j<8;j++)dump.put(char((x>>(8*j))&255));}if(!dump)throw std::runtime_error("dump");dump.close();
  U hmr=0,pcz=0,pcx=0;int qbase=420,dbase=432;
  // Each emitted site word is the monic x^35 constant contribution.
  // The repeated chart and advance templates are literal gates.
  for(int j=0;j<4095;j++){
    const int monic=sites[2*j]|int(sites[2*j+1])<<8;if(monic<=0||monic>=4096)throw std::runtime_error("site constant");
    for(auto&g:chart)a.rec(g,false);
    for(int k=0;k<12;k++)if((monic>>k)&1){a.gate(0,qbase+k);a.gate(0,dbase+k);}
    std::vector<U> local(256);std::vector<bool> known(256);for(int k=0;k<12;k++){local[k]=masks[j*12+k];known[k]=true;}
    for(auto &g:p){
      for(int q:g.q)if(q<0||q>=width)throw std::runtime_error("phase address");
      if(g.op<5){a.gate(g.op,g.q[0],g.q.size()>1?g.q[1]:0,g.q.size()>2?g.q[2]:0);continue;}
      if(g.op==7){int c=g.c[0],q=g.q[0];if(c<12||c>=256||known[c])throw std::runtime_error("invalid HMR id");U v=rng();a.phase^=v&a.v[q];a.v[q]=0;local[c]=v;known[c]=true;++hmr;a.peak=std::max(a.peak,q);}
      else{U x=0;for(int c:g.c){if(c<0||c>=256||!known[c])throw std::runtime_error("undefined classical control");x^=local[c];}if(g.op==8){a.phase^=x&a.v[g.q[0]]&a.v[g.q[1]];++pcz;}else{a.v[g.q[1]]^=x&a.v[g.q[0]];++pcx;}}
    }
    for(int k=0;k<12;k++)if((monic>>k)&1){a.gate(0,qbase+k);a.gate(0,dbase+k);}
    for(auto i=chart.rbegin();i!=chart.rend();++i)a.rec(*i,true);
    for(auto&g:advance)a.rec(g,false);
  }
  #ifdef R49_OPT
  a.stream(f,true);
#else
  for(auto i=f.rbegin();i!=f.rend();++i)a.rec(*i,true);
#endif
  U restoration=0;for(int i=0;i<width;i++)restoration|=a.v[i]^initial[i];U wrong=a.phase^want;
  std::cout<<"{\"max_wire\":"<<a.peak<<",\"expanded_X\":"<<a.counts[0]<<",\"expanded_CX\":"<<a.counts[1]<<",\"expanded_CCX\":"<<a.counts[2]<<",\"expanded_SWAP\":"<<a.counts[3]<<",\"expanded_CZ\":"<<a.counts[4]<<",\"HMR\":"<<hmr<<",\"PCZ\":"<<pcz<<",\"PCX\":"<<pcx<<",\"restoration_errors\":"<<__builtin_popcountll(restoration)<<",\"phase_errors\":"<<__builtin_popcountll(wrong)<<",\"phase_bits\":"<<a.phase<<"}\n";
  return restoration||wrong?1:0;
 }catch(std::exception&e){std::cerr<<e.what()<<"\n";return 2;}
}
