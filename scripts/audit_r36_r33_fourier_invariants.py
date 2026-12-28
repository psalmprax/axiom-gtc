"""Exact Fourier frequency lattice of actual R33 selected features."""
import argparse,gzip,json,hashlib,random
from pathlib import Path
from fractions import Fraction
from collections import defaultdict
import numpy as np
from axiom_gtc.r36_hidden_fourier import HiddenFourierChart
from axiom_gtc.coherent_amplitude_phase_r33 import pauli_poly,compile_coherent,CoherentAmplitudeFeatures
from axiom_gtc.analytic_transformer_r33 import AnalyticTransformer
from benchmark_r33_adaptive_dictionary import make_engine
from benchmark_r4_hybrid_lifetime import data,blocks,ROOT

def expand(poly):
    degree=max(map(len,poly),default=0);scale=2**degree;out=defaultdict(lambda:[0,0])
    zero=(0,)*16
    for path,c in poly.items():
        terms={zero:(c*2**(degree-len(path)),0)}
        for factor in path:
            k=factor//2;cosine=factor%2;new=defaultdict(lambda:[0,0])
            for v,(r,i) in terms.items():
                for sign in (-1,1):
                    w=list(v);w[k]+=sign;w=tuple(w)
                    # sin t=(e^it-e^-it)/(2i); cosine coefficients both +1.
                    a,b=(r,i) if cosine else (sign*i,-sign*r)
                    new[w][0]+=a;new[w][1]+=b
            terms=new
        for v,(r,i) in terms.items():out[v][0]+=r;out[v][1]+=i
    return {k:tuple(v) for k,v in out.items() if any(v)},scale

def rank_exact(rows):
    basis={}
    for r in rows:
        v=list(map(Fraction,r))
        for p,w in sorted(basis.items()):
            if v[p]:
                q=v[p];v=[a-q*b for a,b in zip(v,w)]
        p=next((i for i,x in enumerate(v) if x),None)
        if p is not None:
            c=v[p];basis[p]=[x/c for x in v]
            if len(basis)==16:return 16
    return len(basis)

def period_certificate(rows,m):
    # All selected generators are literal source modes, membership proved by
    # modular coset label. Redundant rows therefore do not change the module.
    rows=sorted({tuple(x%m for x in r) for r in rows})
    zero=np.zeros(16,dtype=np.int64);basis=[]
    state=HiddenFourierChart(m,16,[],[(zero,1)])
    for r in rows:
        if state.coset_label(r)!=state.coset_label(zero):
            basis.append(r);state=HiddenFourierChart(m,16,basis,[(zero,1)])
    assert all(state.coset_label(r)==state.coset_label(zero) for r in rows)
    return state

def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);a=q.parse_args();rows=[]
    base=ROOT/'benchmarks/coherent_residual_r33';master=json.load(gzip.open(base/'adaptive.json.gz'));ds=blocks(data()[0][1]);rr=random.Random(36700)
    for panel in master['rows']:
        r=next(r for r in panel['arms'] if r['arm']=='quantum');keys=tuple(map(tuple,r['keys']));edges=tuple(map(tuple,r['edges']))
        p=base/'checkpoints/adaptive'/r['weights_file'];sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha==r['weight_sha256']
        w=dict(np.load(p,allow_pickle=False));model=AnalyticTransformer(w,make_engine('quantum',keys,edges))
        _,cache=model.forward(ds[0][:1],training=True);hidden=cache[1][-1][-1][2]
        feature=CoherentAmplitudeFeatures(keys,edges=edges);actual=feature.angles(hidden,w['block2.ffn.circuit.theta'])
        synthetic=np.random.default_rng(36700).normal(size=(8,16));angles=np.concatenate((actual,synthetic))
        baseline=compile_coherent(keys,edges).evaluate(angles)
        allfreq=set();readouts=[];max_error=0
        for j,key in enumerate(keys):
            pol,scale=expand(pauli_poly(key,edges));freq=np.array(list(pol),np.int64).reshape(-1,16);allfreq.update(pol)
            coeff=np.array([complex(a,b)/scale for a,b in pol.values()]);pred=np.exp(1j*angles@freq.T)@coeff
            err=float(np.max(abs(pred-baseline[:,j])));assert err<1e-10;max_error=max(max_error,err)
            single=compile_coherent((key,),edges);mods=[]
            for m in (2,3,4,6):
                cert=period_certificate(pol,m);periods=cert.support_size
                for _ in range(3):
                    shift=cert.sample_character(rr)
                    assert not np.any(freq@shift%m)
                    p2=single.evaluate(angles+2*np.pi*shift/m)[:,0]
                    er=float(np.max(abs(p2-baseline[:,j])));assert er<1e-10
                mods.append(dict(m=m,exact_periods=periods,source_basis_size=len(cert.generators)))
            readouts.append(dict(key=key,nonzero_frequencies=len(pol),denominator=scale,continuous_frequency_rank=rank_exact(pol),periods=mods))
        mods=[]
        for m in (2,3,4,6):
            cert=period_certificate(allfreq,m);errors=[]
            for _ in range(8):
                shift=cert.sample_character(rr)
                # Full mode verification independent from the sampled generator certificate.
                assert not np.any(np.asarray(list(allfreq))@shift%m)
                er=float(np.max(abs(compile_coherent(keys,edges).evaluate(angles+2*np.pi*shift/m)-baseline)))
                assert er<1e-10;errors.append(er)
            mods.append(dict(m=m,exact_periods=cert.support_size,source_basis_size=len(cert.generators),max_error=max(errors)))
        row=dict(folder=panel['folder'],checkpoint_sha256=sha,actual_positions=len(actual),synthetic_positions=len(synthetic),
                 union_modes=len(allfreq),joint_continuous_rank=rank_exact(allfreq),joint_periods=mods,
                 readouts=readouts,max_fourier_reconstruction_error=max_error)
        rows.append(row);print(row['folder'],row['union_modes'],row['joint_continuous_rank'],mods,'individual ranks',[x['continuous_frequency_rank'] for x in readouts],flush=True)
    a.out.write_text(json.dumps(dict(rows=rows,scope="actual frozen R33 readouts; no new model or speed claim"),indent=2)+"\n")
if __name__=="__main__":main()
