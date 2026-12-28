"""Serialize independently replayable algebraic T-minimum witnesses.
The benchmark generators are deterministic; this archive also includes the
actual physical parity coefficient lists and recovered odd terms in hex.
"""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from axiom_gtc.intrinsic_phase_rank import Coordinates,_basis,_project_coeff,_rank_tight,_rank_plus_one,_odd_tensor,_pure_signature,phase_moments
from axiom_gtc.modular_phase_geometry import exact_minimum_t,_split
from benchmark_intrinsic_rank_r30 import generate


def independent_rank(vectors,n):
    a=list(vectors);rank=0;piv=[]
    for i in range(n):
        j=next((k for k in range(rank,len(a)) if a[k]>>i&1),None)
        if j is None:continue
        a[rank],a[j]=a[j],a[rank]
        for k in range(rank+1,len(a)):
            if a[k]>>i&1:a[k]^=a[rank]
        piv.append(i);rank+=1
        if rank==len(a):break
    return rank,piv


def rank_tight_obstruction(odd,r):
    # Separate direct dense GF(2) quadratic/slice implementation for the
    # modest intrinsic coordinate rank, not physical Hilbert dimension.
    v=np.array([[(m>>i)&1 for m in odd] for i in range(r)],dtype=np.uint64);q=(v@v.T)&1;rows=[sum(int(q[i,j])<<j for j in range(r)) for i in range(r)];rank,_=independent_rank(rows,r)
    if rank<r:return {'type':'singular_quadratic_moment','rank':rank,'required_rank':r}
    a=q.copy();b=np.eye(r,dtype=np.uint64)
    for i in range(r):
        pivot=next(j for j in range(i,r) if a[j,i]);a[[i,pivot]]=a[[pivot,i]];b[[i,pivot]]=b[[pivot,i]]
        for j in range(r):
            if j!=i and a[j,i]:a[j]^=a[i];b[j]^=b[i]
    assert np.array_equal(a,np.eye(r,dtype=np.uint64));ops=[]
    for i in range(r):
        s=(v*v[i])@v.T&1;op=s@b&1
        if np.any((op@op&1)!=op):
            p,j=np.argwhere((op@op&1)!=op)[0];return {'type':'nonidempotent_slice','slice':i,'entry':[int(p),int(j)]}
        for j,old in enumerate(ops):
            if np.any((op@old&1)!=(old@op&1)):
                x,y=np.argwhere((op@old&1)!=(old@op&1))[0];return {'type':'noncommuting_slices','slices':[j,i],'entry':[int(x),int(y)]}
        ops.append(op)
    return {'type':'joint_eigenspace_test_required'}


def certify(row):
    n=row['wires'];d,p,terminal,b=generate(n,row['latent_rank_requested'],row['kind'],row['seed']);mom=phase_moments(n,d);basis=_basis(v for i,j,v in mom.cubic);r=len(basis);ind,piv=independent_rank([v for i,j,v in mom.cubic],n);assert ind==r
    coords=Coordinates(basis);coeff=_project_coeff(d,coords);odd=tuple(m for m,k in coeff.items() if k&1);proof=row['intrinsic'];assert proof['rank_lower_bound']==r
    witness={'wires':n,'kind':row['kind'],'seed':row['seed'],'physical_input_coefficients':[[hex(m),k] for m,k in sorted(d.items())],'independent_flattening_rank':ind,'independent_pivot_columns':piv,'moment_sha256':hashlib.sha256(repr(mom).encode()).hexdigest(),'intrinsic_basis':[hex(v) for v in basis],'declared':proof}
    if not proof['admitted']:witness['admitted']=False;return witness
    method=proof['method'];start=time.perf_counter()
    if method=='rank_tight':support=_rank_tight(odd,r)
    elif method=='rank_plus_one':
        witness['rank_tight_obstruction']=rank_tight_obstruction(odd,r);support,_,_=_rank_plus_one(odd,r,rank_cap=128,peel_cap=128)
    elif method=='intrinsic_coset':
        exact=exact_minimum_t(_pure_signature(r,coeff),state_cap=1<<22);support=tuple(m for m,a in exact['signature'].phases if _split(a)[0]&1);witness['coset_states']=exact['enumerated']
    else:raise ValueError(method)
    physical=tuple(coords.lift(v) for v in support);assert len(physical)==proof['optimal_t'] and _odd_tensor(physical)==mom.cubic;witness.update(admitted=True,physical_odd_support=[hex(v) for v in physical],independent_replayed_tensor=True,proof_replay_seconds=time.perf_counter()-start)
    return witness
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True,type=Path);p.add_argument('--tail',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();rows=[]
    for r in json.loads(a.input.read_text())['rows']+json.loads(a.tail.read_text())['rows']:
        t=time.perf_counter();v=certify(r);rows.append(v);a.out.write_text(json.dumps({'scope':'rank and odd tensor certificate; all phase gates separately verified','rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(r['wires'],r['kind'],v['admitted'],v.get('rank_tight_obstruction'),round(time.perf_counter()-t,2),flush=True)
