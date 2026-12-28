"""Exact full stabilizer-weight census for the R16 distance-8 geometry."""
from pathlib import Path
import tempfile,subprocess,json,time
from collections import Counter
from axiom_gtc.sparse_geometry_qec import R16_RECIPES,bicycle_code
from axiom_gtc.external_bicycle_qec import SHEAR_RECIPES
C=r'''
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc,char **argv){
  unsigned r=(unsigned)(argc-1); if(r<1 || r>26)return 2;
  uint64_t b[26],hist[65]={0},other[65]={0},word=0;
  for(unsigned i=0;i<r;i++){char *end; b[i]=strtoull(argv[i+1],&end,16);if(*end || !b[i])return 3;}
  for(uint64_t j=1;j<((uint64_t)1<<r);j++){
    word^=b[__builtin_ctzll(j)];
    hist[__builtin_popcountll(word)]++;
  }
  /* Independent half-subset product enumeration of the same span. */
  unsigned left=r/2,right=r-left;uint64_t lo[8192]={0},hi[8192]={0};
  for(unsigned j=1;j<(1u<<left);j++)lo[j]=lo[j&(j-1)]^b[__builtin_ctz(j)];
  for(unsigned j=1;j<(1u<<right);j++)hi[j]=hi[j&(j-1)]^b[left+__builtin_ctz(j)];
  for(unsigned i=0;i<(1u<<left);i++)for(unsigned j=0;j<(1u<<right);j++)
    if(i||j)other[__builtin_popcountll(lo[i]^hi[j])]++;
  for(unsigned w=0;w<=64;w++)if(hist[w]!=other[w])return 4;
  for(unsigned w=0;w<=64;w++)if(hist[w])printf("%u %" PRIu64 "\n",w,hist[w]);
  return 0;
}'''
def main():
    root=Path(__file__).resolve().parents[1]
    result={}
    with tempfile.TemporaryDirectory() as t:
        p=Path(t);(p/'audit.c').write_text(C)
        subprocess.run(['cc','-O3','-march=native',str(p/'audit.c'),'-o',str(p/'audit')],check=True)
        for recipe in ('distance','risk','shear10','shear8'):
            r=SHEAR_RECIPES[recipe] if recipe in SHEAR_RECIPES else R16_RECIPES[recipe];c=bicycle_code(*r['group'],r['a'],r['b']);result[recipe]={}
            for axis,rows in [('X',c.sx),('Z',c.sz)]:
                if len(rows)>26:
                    # For risk, factor explicit independent Z spectators
                    # from active translate checks (disjoint supports).
                    active=tuple(v for v in rows if v.bit_length()<=62)
                    spectators=len(rows)-len(active);assert all(v.bit_count()==1 for v in rows if v.bit_length()>62)
                else:active=rows;spectators=0
                t0=time.monotonic();raw=subprocess.check_output([str(p/'audit'),*[format(v,'x') for v in active]],text=True)
                hist={int(k):int(v) for k,v in (line.split() for line in raw.splitlines())}
                assert 0 not in hist and sum(hist.values())==(1<<len(active))-1
                hist[0]=1
                if spectators:
                    import math
                    old=hist;hist={}
                    for w,v in old.items():
                        for j in range(spectators+1):hist[w+j]=hist.get(w+j,0)+v*math.comb(spectators,j)
                assert hist[0]==1 and sum(hist.values())==1<<len(rows)
                minimum=min(w for w,v in hist.items() if w and v)
                result[recipe][axis]={'rank':len(rows),'count':sum(hist.values()),'histogram':hist,'minimum_nonzero_weight':minimum,
                    'minimum_active_weight':min(int(line.split()[0]) for line in raw.splitlines()),'base_check_weight_sum':sum(v.bit_count() for v in rows),
                    'independent_half_subset_histogram_equal':True,'wall_seconds':time.monotonic()-t0}
                print(recipe,axis,result[recipe][axis],flush=True)
    (root/'docs/evidence/axiom-r17-external-qec/stabilizer-weight-census.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
