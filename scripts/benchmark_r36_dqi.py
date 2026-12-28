"""Frozen R36 DQI coherent experiments with independently verified controls."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from axiom_gtc.r36_dqi import (columns,verify_decoder,decoder_table,field_decode,coherent_dqi,
                               independent_polynomial,dense_dqi,dense_register_dqi,dictionary_gates,
                               anf_dictionary_cost,weights,objective,prefix_rotations,field_decoder_gates,gate_resource)


def classical_greedy(cols,n,v,seed,restarts=32):
    rng=np.random.default_rng(seed);m=len(cols);calls=0
    def score(x):
        nonlocal calls;calls+=1
        return m-sum(((x&col).bit_count()^(v>>i))&1 for i,col in enumerate(cols))
    best=-1
    for _ in range(restarts):
        x=int(rng.integers(1<<n));cur=score(x)
        while True:
            neighbor=[(score(x^(1<<j)),j) for j in range(n)]
            score_next,j=max(neighbor,key=lambda pair:(pair[0],-pair[1]))
            if score_next<=cur:break
            x^=1<<j;cur=score_next
        best=max(best,cur)
    return best,calls


def independent_exhaustive(cols,n,v):
    # Explicit independently assembled GF(2) matrix and row parity, rather
    # than syndrome routines or Krawtchouk objective helper.
    b=np.array([[(col>>j)&1 for j in range(n)] for col in cols],dtype=np.int16)
    rhs=np.array([(v>>i)&1 for i in range(len(cols))],dtype=np.int16)
    xs=((np.arange(1<<n,dtype=np.int64)[:,None]>>np.arange(n))&1).astype(np.int16)
    return np.count_nonzero(((xs@b.T)&1)==rhs,axis=1)


def run_fixture(r,seed):
    cols=columns(r);m=len(cols);n=2*r;ell=2
    v=int(np.random.default_rng(seed).integers(0,1<<m,dtype=np.uint64))
    start=time.perf_counter();amplitude,chance,collisions,branches=coherent_dqi(cols,n,v,ell,lambda s:field_decode(s,r));elapsed=time.perf_counter()-start
    target=independent_polynomial(cols,n,v,ell);err=float(np.max(abs(amplitude-target)))
    assert err<1e-10 and abs(chance-1)<1e-10 and collisions==0 and set(branches)=={0}
    dense_err=None
    if r==3:
        dense_err=float(np.max(abs(amplitude-dense_dqi(r,v))));assert dense_err<1e-10
    start=time.perf_counter();scores=independent_exhaustive(cols,n,v);exact_time=time.perf_counter()-start
    assert np.array_equal(scores,m-objective(cols,n,v))
    p=amplitude**2;assert abs(p.sum()-1.)<1e-10
    optimal=int(scores.max());uniform=float(scores.mean());expect=float(scores@p)
    p_opt=float(p[scores==optimal].sum());u_opt=float(np.mean(scores==optimal))
    chosen=np.random.default_rng(seed+10000).choice(len(p),4096,p=p)
    random=np.random.default_rng(seed+20000).integers(len(p),size=4096)
    classical,calls=classical_greedy(cols,n,v,seed+30000)
    assert classical<=optimal
    return {'r':r,'m':m,'n':n,'seed':seed,'rhs':v,'ell':ell,'dicke_weights':weights(m,ell)[0].tolist(),
            'sparse_initial_terms':sum(len(a) for a in branches.values()),'postselect_success':chance,'polynomial_amplitude_linf':err,'dense_amplitude_linf':dense_err,
            'dqi_expected_satisfied':expect,'uniform_expected_satisfied':uniform,'incoherent_expected_satisfied':uniform,
            'exact_classical_optimum':optimal,'dqi_exact_optimal_probability':p_opt,'uniform_optimal_probability':u_opt,
            'optimal_hit_probability_by_draw_budget':{str(k):{'coherent':1-(1-p_opt)**k,'uniform':1-(1-u_opt)**k} for k in (1,4,16,64,256)},
            'dqi_4096_best':int(scores[chosen].max()),'uniform_4096_best':int(scores[random].max()),
            'dqi_4096_optimal_hits':int(np.count_nonzero(scores[chosen]==optimal)),'uniform_4096_optimal_hits':int(np.count_nonzero(scores[random]==optimal)),
            'greedy32_best':classical,'greedy_objective_evaluations':calls,'classical_exact_assignments':len(scores),
            'sparse_simulator_seconds':elapsed,'classical_exhaustive_seconds':exact_time,
            'phase_Z_count':v.bit_count(),'syndrome_CX_count':sum(c.bit_count() for c in cols),'final_H_count':n,
            'reference_prefix_ry_count':m*(m+1)//2,'reference_prefix_ry_max_controls':m-1,'prefix_preparation_dense_validated':r==3,'arbitrary_angle_gate_decomposition_not_claimed':True,'signed_amplitudes_sha256':hashlib.sha256(amplitude.astype('<f8').tobytes()).hexdigest()}


def collision_control():
    cols=(1,1,2);n=2;ell=2;v=2;table,c=decoder_table(cols,ell)
    assert c>0
    a,prob,_,branches=coherent_dqi(cols,n,v,ell)
    da,dp,_=dense_register_dqi(cols,n,v,ell,dictionary_gates(table,n,len(cols)),False)
    err=float(np.max(abs(a-da)));assert err<1e-10 and abs(prob-dp)<1e-10 and 0<prob<1
    ideal=independent_polynomial(cols,n,v,ell)
    # Degenerate code collisions prevent the original clean polynomial map.
    ideal_diff=float(np.max(abs(a-ideal)));assert ideal_diff>1e-3
    return {'columns':cols,'rhs':v,'ell':ell,'collisions':c,'surviving_residual_sectors':len(branches),
            'postselect_success':prob,'dense_accept_amplitude_linf':err,'unrealizable_clean_polynomial_linf':ideal_diff}


def main(path):
    manifest=json.loads((path/'preregistered.json').read_text());result={'numpy_version':np.__version__,'resources':[],'rows':[],'collision_control':collision_control()}
    for fixture in manifest['fixtures']:
        r=fixture['r'];start=time.perf_counter();res=verify_decoder(r)
        table,_=decoder_table(columns(r),2);res['dictionary_anf_exploratory']=anf_dictionary_cost(table,2*r,len(columns(r)))
        res['field_binary_order_exploratory']=gate_resource(field_decoder_gates(r,gray=False),2*r+len(columns(r)),True)
        assert len(prefix_rotations(len(columns(r)),2))==len(columns(r))*(len(columns(r))+1)//2
        res['verification_seconds']=time.perf_counter()-start
        result['resources'].append(res);print('resources',r,res,flush=True)
        for seed in fixture['rhs_seeds']:
            row=run_fixture(r,seed);result['rows'].append(row);print('fixture',r,seed,row['dqi_expected_satisfied'],row['exact_classical_optimum'],row['dqi_4096_best'],row['greedy32_best'],flush=True)
        (path/'benchmark.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',required=True,type=Path);args=p.parse_args();main(args.dir)
