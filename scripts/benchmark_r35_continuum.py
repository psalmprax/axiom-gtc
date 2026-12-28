import argparse,json
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from axiom_gtc.rational_gaussian_chart import RationalGaussianChart,squeezed_fock_tail

def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);a=q.parse_args()
    rows=[]
    for seed in range(35600,35616):
        rng=np.random.default_rng(seed);n=2+seed%3;g=RationalGaussianChart(n)
        S=np.eye(2*n,dtype=object);S[:]=[[F(v) for v in row] for row in S];mu=np.array([F(0)]*(2*n),object)
        for k in range(12):
            i=int(rng.integers(n));m=F(int(rng.integers(1,6)),int(rng.integers(1,6)))
            if k%3==0:sites=(i,);local=[[m,0],[0,1/m]]
            elif k%3==1:sites=(i,);local=[[1,m],[0,1]]
            else:
                j=(i+1)%n;sites=(i,j);c,s=F(3,5),F(4,5);local=[[c,0,s,0],[0,c,0,s],[-s,0,c,0],[0,-s,0,c]]
            delta=[m/7]*len(local);g.transform(sites,local,delta)
            ids=[j for i in sites for j in (2*i,2*i+1)];M=np.eye(2*n,dtype=object);M[:]=[[F(v) for v in row] for row in M];M[np.ix_(ids,ids)]=np.array(local,object)
            e=np.array([F(0)]*(2*n),object);e[ids]=delta
            S=M@S;mu=M@mu+e
        assert np.array_equal(S@S.T*F(1,2),np.array(g.cov,object)) and np.array_equal(mu,g.mean)
        assert g.pure_certificate()
        rows.append(dict(seed=seed,modes=n,maps=g.certified_maps,pure=True,exact_covariance=True))
    tails=[]
    for s in (2,10,30):
        g=RationalGaussianChart(1);g.transform((0,),[[s,0],[0,F(1,s)]])
        expected=(F(s*s)+F(1,s*s)-2)/4
        assert expected==g.photon_number(0) and g.pure_certificate()
        cutoff,bound=squeezed_fock_tail(s)
        # Exact recurrence up to 60 coefficients, independently compare binomial expression.
        from math import comb
        p=F(2)/(s+F(1,s));q=((F(s*s)-1)/(F(s*s)+1))**2
        for k in range(60):
            assert p==F(comb(2*k,k),4**k)*F(2)/(s+F(1,s))*q**k
            p*=q*F(2*k+1,2*k+2)
        assert bound<F(1,10**8)
        tails.append(dict(squeeze=s,mean_photon=str(expected),cutoff_even_photon=cutoff,tail_upper=float(bound),stored_mean_cov_entries=6))
    g=RationalGaussianChart(1)
    for m in ([[2,0],[0,2]],[[1,0],[0,0]],[[1.0,0],[0,1]]):
        try:g.transform((0,),m);raise AssertionError
        except ValueError:assert g.certified_maps==0
    a.out.write_text(json.dumps(dict(synthetic=rows,squeeze=tails,invalid_rejected=3,scope="Gaussian pure rational covariance only, no global phase/non-Gaussian superposition"),indent=2)+"\n")
    print(tails,flush=True)
if __name__=="__main__":main()
