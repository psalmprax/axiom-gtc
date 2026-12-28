"""Frozen coherent walk/constraint benchmark; no hosted or hardware claim."""
import argparse,hashlib,json,math,time
from pathlib import Path
import numpy as np
from axiom_gtc.r36_walk import BlockOracle,DenseWalk,OrbitWalk,structured_backtrack
ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'docs/evidence/r36_walk/protocol.json'


def grover(N,M):
    if not M:return {'iterations':None,'probability':0.,'expected_query_plus_verification':None}
    theta=math.asin(math.sqrt(M/N));k=max(0,round(math.pi/(4*theta)-.5));p=math.sin((2*k+1)*theta)**2
    return {'iterations':k,'probability':p,'expected_query_plus_verification':(k+1)/p}


def mapping(orbit):
    oracle=orbit.oracle;indices=np.empty((oracle.vertices,oracle.n),dtype=np.intp)
    groups=[j for j,g in enumerate(oracle.groups) for _ in range(g)]
    for v in range(oracle.vertices):
        c=oracle.cell(v);x=v^oracle.anchor
        for d,j in enumerate(groups):indices[v,d]=orbit.arc_index[c,j,(x>>d)&1]
    denom=np.sqrt(np.array(orbit.degeneracy,float))[indices]
    return indices,denom


def run_case(case,dense_limit=14):
    oracle=BlockOracle(tuple(case['groups']),case['anchor'],frozenset(map(tuple,case['marked'])));N=oracle.vertices;M=oracle.marked_vertices
    count=round(math.pi/(2*math.sqrt(2))*math.sqrt(N/M)) if M and M<N else (0 if M else 24)
    stop=math.ceil(1.6*math.sqrt(N/M)) if M and M<N else count
    t=time.perf_counter();q=OrbitWalk(oracle);setup=time.perf_counter()-t
    s=q.initial();norm=q.norm_error(s);initial=q.success(s);best=(initial,0);chosen=s.copy() if count==0 else None
    t=time.perf_counter()
    for i in range(1,stop+1):
        s=q.step(s);p=q.success(s);norm=max(norm,q.norm_error(s))
        if p>best[0]:best=(p,i)
        if i==count:chosen=s.copy()
    elapsed=time.perf_counter()-t
    assert chosen is not None
    ps=q.success(chosen);rng=np.random.default_rng(20261228+oracle.n);samples=[q.sample(chosen,rng) for _ in range(128)];sample_hits=sum(oracle.contains(v) for v in samples)
    t=time.perf_counter();cb=structured_backtrack(oracle);bt_time=time.perf_counter()-t;cb['seconds']=bt_time
    assert (cb['vertex'] is not None)==bool(M)
    row={'id':case['id'],'groups':case['groups'],'anchor':case['anchor'],'marked_cells':case['marked'],
         'data_bits':oracle.n,'coin_bits_minimum':math.ceil(math.log2(oracle.n)) if oracle.n>1 else 0,
         'vertices':N,'marked_vertices':M,'initial_success':initial,
         'full_arc_dimension':N*oracle.n,'full_state_complex128_bytes':N*oracle.n*16,
         'orbit_cells':len(q.cells),'orbit_arc_dimension':q.dimension,'orbit_state_complex128_bytes':q.state_bytes,
         'orbit_operator_explicit_array_bytes':q.operator_array_bytes,'dimension_compression':N*oracle.n/q.dimension,
         'orbit_setup_seconds':setup,'orbit_step_total_seconds':elapsed,'orbit_steps':stop,
         'fixed_walk':{'iterations':count,'success':ps,'expected_query_plus_verification':None if not ps else (count+1)/ps,
                       'measurement_samples':len(samples),'membership_hits':sample_hits},
         'diagnostic_peak':{'success':best[0],'iteration':best[1],'query_plus_verification':None if not best[0] else (best[1]+1)/best[0]},
         'max_norm_error':norm,
         'opaque_classical_random_order_expected_membership_calls':(N+1)/(M+1) if M else None,
         'classical_explicit_backtracking':cb,'grover':grover(N,M),
         'dense_validation':None}
    if oracle.n<=dense_limit:
        t=time.perf_counter();d=DenseWalk(oracle,max_n=dense_limit);idx,den=mapping(q);ds=d.initial();ss=q.initial();mapsetup=time.perf_counter()-t
        err=float(np.max(abs(ds-ss[idx]/den)));perr=abs(d.success(ds)-q.success(ss));nd=0.;classp=np.abs(ds)**2
        dense_seconds=orbit_seconds=0.;dense_chosen=ds.copy() if count==0 else None
        for i in range(1,stop+1):
            t=time.perf_counter();ds=d.step(ds);dense_seconds+=time.perf_counter()-t
            t=time.perf_counter();ss=q.step(ss);orbit_seconds+=time.perf_counter()-t
            err=max(err,float(np.max(abs(ds-ss[idx]/den))));perr=max(perr,abs(d.success(ds)-q.success(ss)));nd=max(nd,abs(float(np.vdot(ds,ds).real)-1))
            if i==count:dense_chosen=ds.copy()
            if i<=min(stop,4):classp=d.incoherent_step(classp)
        pclass=float(classp[d.marked].sum());assert dense_chosen is not None
        prob=np.square(abs(dense_chosen)).sum(1);prob/=prob.sum();draw=np.random.default_rng(20261230+oracle.n).choice(oracle.vertices,128,p=prob)
        dense_hits=sum(oracle.contains(int(v)) for v in draw)
        row['dense_validation']={'steps':stop,'max_micro_amplitude_error':err,'max_success_error':perr,'max_norm_error':nd,
                                 'dense_setup_lift_seconds':mapsetup,'dense_step_seconds':dense_seconds,'orbit_step_seconds':orbit_seconds,
                                 'paired_step_speedup':dense_seconds/orbit_seconds if orbit_seconds else None,
                                 'dense_setup_membership_evaluations':oracle.vertices,'measurement_samples':128,'membership_hits':dense_hits,
                                 'incoherent_steps_checked':min(stop,4),'incoherent_success':pclass,'incoherent_error':abs(pclass-M/N)}
        if max(err,perr,nd,abs(pclass-M/N))>1e-10:raise AssertionError('dense or incoherent mismatch')
    if norm>1e-9:raise AssertionError('orbit norm error')
    return row


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--protocol',type=Path,default=DEFAULT);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();raw=a.protocol.read_bytes();p=json.loads(raw);rows=[]
    result={'protocol_sha256':hashlib.sha256(raw).hexdigest(),'implementation_sha256':hashlib.sha256((ROOT/'src/axiom_gtc/r36_walk.py').read_bytes()).hexdigest(),
            'benchmark_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':p['scope'],'oracle_accounting':p['oracle_accounting'],
            'numpy_version':np.__version__,'rows':rows}
    for c in p['cases']:
        r=run_case(c,p['dense_limit']);rows.append(r);a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(r['id'],'n',r['data_bits'],'M',r['marked_vertices'],'q',r['fixed_walk']['iterations'],'p',r['fixed_walk']['success'],'dim',r['orbit_arc_dimension'],'peak',r['diagnostic_peak']['success'],'dense',None if r['dense_validation'] is None else r['dense_validation']['max_micro_amplitude_error'],flush=True)
if __name__=='__main__':main()
