"""Frozen external compiler panel for the independently implemented bitset move."""
import argparse,json
from pathlib import Path
import numpy as np
from benchmark_external_tcount_review import PINS,tensor,key,check,matrix,columns,sha,bounded
from axiom_gtc.verified_tensor_pair_elimination import pair_eliminate,restore_phase
from axiom_gtc.intrinsic_phase_rank import Coordinates,_basis,phase_moments,stream_phase_signature,_coefficients
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
def candidate(M,target,project):
    n=M.shape[0];masks=columns(M);original=tuple(('R',0,m,A.pi(1,4)) for m in masks if m)
    if project:
        c=_coefficients(stream_phase_signature(n,original).phases);mom=phase_moments(n,c);coords=Coordinates(_basis(v for i,j,v in mom.cubic));r=len(coords.vectors)
        if r==0:out={'masks':(), 'original_t':len(masks),'t':0,'moves':[],'attempted_differences':0,'budget_hit':False}
        else:out=pair_eliminate(r,[coords.project(v) for v in masks],max_pairs=1500,max_rounds=12,witness_cap=8,lookahead=2)
        lift=tuple(coords.lift(v) for v in out['masks'])
    else:r=n;out=pair_eliminate(n,masks,max_pairs=1500,max_rounds=12,witness_cap=8,lookahead=2);lift=out['masks']
    count=check(matrix(lift,n),target);restore_phase(n,original,lift)
    return {**out,'masks':lift,'t':count,'status':'verified','latent_wires':r,'full_phase_certificate':True}
def main():
    q=argparse.ArgumentParser();q.add_argument('--external',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--start',type=int,default=0);q.add_argument('--limit',type=int,default=48);a=q.parse_args()
    roots={k:(a.external/k).resolve() for k in PINS}
    at=np.load(roots['alphatensor']/'decompositions/benchmarks_no_gadgets.npz',allow_pickle=False);names=sorted(at.files);source={}
    for p in (roots['circuit-to-tensor']/'benchmarks/arithmetic').rglob('*.tensor.npy'):source.setdefault(key(np.load(p,allow_pickle=False)),[]).append(p)
    rows=[]
    for i,name in enumerate(names[a.start:a.start+a.limit],a.start):
        target=tensor(at[name][0].T);matches=source[key(target)]
        if len(matches)>1:
            same=[p for p in matches if p.name==name+'.tensor.npy']
            if len(same)==1:matches=same
        assert len(matches)==1;tp=matches[0];target=np.load(tp,allow_pickle=False).astype(np.uint8);mp=tp.with_name(tp.name.replace('.tensor.npy','.matrix.npy'));M=np.load(mp,allow_pickle=False).astype(np.uint8)
        input_t=check(M,target);at_t=min(check(v.T,target) for v in at[name])
        u=bounded(lambda:candidate(M,target,False),seconds=15);p=bounded(lambda:candidate(M,target,True),seconds=15)
        best=min([input_t]+[v['t'] for v in (u,p) if 't'in v])
        row=dict(index=i,name=name,wires=M.shape[0],input_t=input_t,alpha_no_gadget_t=at_t,raw=u,projected=p,best_t=best,pilot=name in ('mod_5_4','mod_adder_1024_block1','qcla_adder_10_block1'),tensor_sha256=key(target)[1],matrix_sha256=sha(mp))
        rows.append(row);a.out.write_text(json.dumps({'scope':'exact external input matrix; independent bounded TODD-style move; original and projected candidate; all full phase corrections checked','pins':PINS,'panel_names':names,'rows':rows},indent=2,allow_nan=False)+'\n');print(i,name,input_t,at_t,u.get('t',u['status']),p.get('t',p['status']),best,flush=True)
if __name__=='__main__':main()
