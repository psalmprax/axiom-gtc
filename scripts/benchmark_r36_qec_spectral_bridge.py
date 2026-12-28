"""Cross-track DQI objective and actual CSS syndrome algebra, no noise claim."""
import argparse,json,random
from pathlib import Path
import numpy as np
from axiom_gtc.r36_hidden_fourier import HiddenFourierChart
from axiom_gtc.r36_spectral_quotient import SpectralQuotient
from axiom_gtc.r36_certified_spectral_search import solve,coherent_check
from axiom_gtc.r36_dqi import columns
from axiom_gtc.root_css64 import ROOT64_X,ROOT64_Z
from axiom_gtc.css_code_sector import CYCLIC64_X,CYCLIC64_Z
def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);a=q.parse_args()
    root=Path(__file__).resolve().parents[1];r=json.loads((root/'docs/evidence/r36-dqi/benchmark.json').read_text());dqi=[]
    for row in r['rows']:
        n=row['n'];cols=columns(row['r']);m=len(cols);weights=[1-2*((row['rhs']>>i)&1) for i in range(m)]
        modes=np.array([[(v>>i)&1 for i in range(n)] for v in cols],int)
        f=SpectralQuotient(2,n,modes,weights);c,z=solve(f)
        satisfied=(2*m+c.optimum_twice)//4;assert satisfied==row['exact_classical_optimum']
        dqi.append(dict(seed=row['seed'],n=n,m=m,global_optimal_satisfied=satisfied,quotient_classes=c.class_count,dqi_probability=row['dqi_exact_optimal_probability'],
                        grover_check=coherent_check(z)))
    css=[]
    for family,checks in [('root-X',ROOT64_X),('root-Z',ROOT64_Z),('cyclic-X',CYCLIC64_X),('cyclic-Z',CYCLIC64_Z)]:
        matrix=np.array([[(v>>i)&1 for i in range(64)] for v in checks],int)
        f=HiddenFourierChart(2,64,matrix,[(np.zeros(64,int),1)]);rng=np.random.default_rng(36900);rr=random.Random(36900)
        for i in range(64):
            e=rng.integers(0,2,64);b=matrix@e%2;x,obstruction=f.affine_sample(b,rr)
            assert obstruction is None and np.array_equal(matrix@x%2,b)
        # Duplicate a syndrome equation and flip its RHS; exact contradiction.
        dup=np.concatenate((matrix,matrix[:1]));h=HiddenFourierChart(2,64,dup,[(np.zeros(64,int),1)])
        b=np.zeros(len(dup),int);b[-1]=1;x,obstruction=h.affine_solution(b);assert x is None and obstruction['rhs']%obstruction['divisor']
        css.append(dict(family=family,check_count=len(matrix),consistent_samples=64,kernel_size=f.support_size,contradiction=obstruction))
    a.out.write_text(json.dumps(dict(dqi=dqi,css=css,scope="exact known DQI objective and existing CSS syndrome feasibility; not decoding or recovery performance"),indent=2)+"\n")
    print("DQI certified optima",len(dqi),"CSS affine samples",sum(x['consistent_samples'] for x in css))
if __name__=="__main__":main()
