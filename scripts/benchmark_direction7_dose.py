"""Fixed-weight coherence dose response and residual density diagnostics."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from axiom_gtc.causal_residual_intervention import ZZCoherenceDose,density_reference,density_readout,MODES
from axiom_gtc.r37_split_chart import SplitChartFeatures
from axiom_gtc.continuum_causal_head import frozen_trunk
from axiom_gtc.frozen_hybrid_inference import FrozenCausalModel
from benchmark_direction7_causal_stem import make_model,evaluate
from benchmark_r37_stem_composition import ROOT,sha,arrays
from benchmark_r37_stem_learned_composition import primitive_inputs,primitive_rows
from benchmark_r39_proof_training import generate,dh

def entropy(r):
    s=np.linalg.eigvalsh(r);assert min(s)>-1e-10
    s=s[s>1e-15];return float(-np.sum(s*np.log2(s)))
def information(r):
    a=r.reshape(16,16,16,16)
    ra=np.einsum('ijkj->ik',a);rb=np.einsum('ijil->jl',a)
    S,S1,S2=entropy(r),entropy(ra),entropy(rb)
    pt=a.transpose(2,1,0,3).reshape(256,256);neg=float(np.log2(np.sum(np.abs(np.linalg.eigvalsh(pt)))))
    return {'entropy_total':S,'entropy_A':S1,'entropy_B':S2,'purity_total':float(np.sum(abs(r)**2)),'purity_A':float(np.sum(abs(ra)**2)),
      'mutual_information':S1+S2-S,'logarithmic_negativity':neg,'min_partial_transpose_eigenvalue':float(np.min(np.linalg.eigvalsh(pt)))}
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);a=q.parse_args();master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'));out={'panels':[]}
    inputs=primitive_inputs();labels=arrays(primitive_rows())[1][:,-1]
    for i in range(2):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';r=json.loads((source/'receipt.json').read_text())['rows'][0]
        prior=json.loads((ROOT/'benchmarks/r40_stem'/f'training-{i}.json').read_text())['panels'][0];row=next(x for x in prior['arms'] if x['arm']=='common-quantum-split');ref=next(m for m in row['modes'] if m['mode']=='primitive')
        weight_path=ROOT/'benchmarks/r40_stem'/ref['weights_file'];assert sha(weight_path)==ref['weights_sha256'];hold=generate(41007+i,True)
        panel={'panel':i,'weight_sha256':sha(weight_path),'holdout_sha256':dh(hold),'dose':[],'info':{}};out['panels'].append(panel)
        m,cfg=make_model(master['rows'][i],r,'zz','E');m.w=dict(np.load(weight_path,allow_pickle=False));old_engine=m.engine;coherent=old_engine.residual
        for eta in (1.,.9,.75,.5,.25,0.):
            res=ZZCoherenceDose(coherent,eta);m.engine=SplitChartFeatures(old_engine.base,res)
            rr,_,t,k=evaluate(m,hold);panel['dose'].append({'eta':eta,'metrics':rr})
        m.engine=old_engine
        rng=np.random.default_rng(41400+i);idx=rng.choice(len(inputs),16,replace=False);panel['primitive_prompt_indices']=idx.tolist()
        # Actual residual chart inputs at the answer token.
        z=FrozenCausalModel.__new__(FrozenCausalModel);z.w=m.w
        _,h=frozen_trunk(z,inputs[idx]);h=h[:,-1];hidden=np.tanh(h@m.w['block2.ffn.input.weight'].T+m.w['block2.ffn.input.bias'])
        A,b,theta=old_engine.unpack(m.w['block2.ffn.coherence']);hidden=hidden@A.T+b;ang=coherent.angles(hidden,theta)
        allprob={}
        for mode in MODES:
            mm,c=make_model(master['rows'][i],r,'zz',mode);mm.w=dict(np.load(weight_path,allow_pickle=False));log=mm.forward(inputs[idx])[:,-1,1:3];p=np.exp(log-log.max(1,keepdims=True));p/=p.sum(1,keepdims=True);allprob[mode]=p[np.arange(len(idx)),labels[idx]-1]
            rr=[]
            for j,ang0 in enumerate(ang):
                rho=density_reference(ang0,coherent.edges,'zz',mode);v=information(rho);v['correct_bit_probability']=float(allprob[mode][j]);rr.append(v)
            panel['info'][mode]=rr
        p=np.array([v['entropy_A'] for v in panel['info']['E']]);delta=allprob['E']-allprob['C']
        panel['descriptive_entropy_vs_probability_delta_correlation']=float(np.corrcoef(p,delta)[0,1]) if np.std(p)>0 and np.std(delta)>0 else None
        print(i,'dose',[(r['eta'],r['metrics']['word_accuracy'],r['metrics']['nll']) for r in panel['dose']],'entropy corr',panel['descriptive_entropy_vs_probability_delta_correlation'],flush=True)
        a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
