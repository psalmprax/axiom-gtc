"""External real compiler targets: raw tensor, raw matrix, TODD, published AT-Q.

Run with three independently acquired pinned public repositories. No gadget
credit, no AlphaTensor retraining claim, no planted identities. Every result
is verified at the common symmetric GF(2) tensor interface.
"""
import argparse,hashlib,json,re,subprocess,signal,time,collections,random
from pathlib import Path
import numpy as np
from axiom_gtc.intrinsic_phase_rank import intrinsic_phase_synthesis,stream_phase_signature,fast_phase_certificate
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.modular_phase_geometry import optimize_coefficients,phase_congruence,_split
from axiom_gtc.affine_phase_network import phase_signature

PINS={'alphatensor':'3def81a2a42666416a4a8041eea6e1bc98bc8e9f','circuit-to-tensor':'4d6f1f9bc2f3cbad674cb8ebef7544af6853545d','topt':'60a65dfcd6e3bfce182dca55802abfc94bb9544a'}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def tensor(M):
    M=np.asarray(M,dtype=np.uint8)
    if M.ndim!=2 or np.any(M>1):raise ValueError('binary matrix')
    return np.einsum('ir,jr,kr->ijk',M,M,M,optimize=True)&1
def key(T):
    T=np.ascontiguousarray(T,dtype=np.uint8);return (T.shape,hashlib.sha256(T.tobytes()).hexdigest())
def columns(M):
    return [sum(int(v)<<i for i,v in enumerate(col)) for col in np.asarray(M).T]
def matrix(masks,n):
    if not masks:return np.empty((n,0),dtype=np.uint8)
    return np.array([[(v>>i)&1 for v in masks] for i in range(n)],dtype=np.uint8)
def t_count(M):return int(np.count_nonzero(np.any(M,axis=0)))
def check(M,target):
    if M.shape[0]!=target.shape[0] or not np.array_equal(tensor(M),target):raise ArithmeticError('output tensor mismatch')
    return t_count(M)
def alarm(_sig,_frame):raise TimeoutError('route budget')
def bounded(fn,seconds=15):
    signal.signal(signal.SIGALRM,alarm);signal.alarm(seconds);t=time.perf_counter()
    try:
        v=fn();v['seconds']=time.perf_counter()-t;return v
    except (TimeoutError,subprocess.TimeoutExpired):return {'status':'timeout','seconds':time.perf_counter()-t}
    except Exception as e:return {'status':'refused','reason':f'{type(e).__name__}: {e}','seconds':time.perf_counter()-t}
    finally:signal.alarm(0)
def axiom30(n,program,target):
    x=intrinsic_phase_synthesis(n,program,peel_cap=64)
    r={'status':'exact-admitted' if x['admitted'] else 'refused','rank_lower_bound':x['rank_lower_bound'],'proved_lower_bound':x['proved_lower_bound'],'optimal_t':x['optimal_t']}
    if x['admitted']:
        physical=x['physical_support'];r['t']=check(matrix(physical,n),target);r['masks']=list(physical)
        sig=fast_phase_certificate(stream_phase_signature(n,program))
        for p in x['options'].values():assert fast_phase_certificate(stream_phase_signature(n,p))==sig
    else:r['reason']=x['reason']
    return r
def axiom29(n,program,target):
    sig=phase_signature(n,program)
    if len(sig.phases)>256 or n>64:return {'status':'refused','reason':'original R29 scope cap'}
    x=optimize_coefficients(sig,n,objective='t',rounds=6,move_cap=20000)
    assert phase_congruence(x['signature'])==phase_congruence(sig)
    masks=[m for m,a in x['signature'].phases if _split(a)[0]&1]
    return {'status':'verified','t':check(matrix(masks,n),target),'masks':masks,'moves':len(x['moves']),'attempts':x['attempts']}
def todd_original(exe,M,target,directory):
    p=directory/'input.csv';o=directory/'output.csv';np.savetxt(p,M,fmt='%d',delimiter=',')
    v=subprocess.run([str(exe),'gsm',str(p),'-a','todd'],capture_output=True,text=True,timeout=14)
    if v.returncode:raise RuntimeError('TODD return '+str(v.returncode)+': '+v.stderr[-500:])
    if o.exists():
        A0=np.loadtxt(o,dtype=np.uint8,delimiter=',',ndmin=2)
    else:
        matches=list(re.finditer(r'Gate string:\s+(\d+) x (\d+)\s*\n',v.stdout))
        if not matches:raise RuntimeError('no output matrix')
        m=matches[-1];n=int(m.group(1));width=int(m.group(2));lines=v.stdout[m.end():].splitlines()[:n]
        if len(lines)!=n or any(len(x.strip())!=width for x in lines):raise RuntimeError('TODD output format')
        A0=np.array([[int(c) for c in x.strip()] for x in lines],np.uint8)
    return {'status':'verified','t':check(A0,target),'masks':columns(A0)}
def pyzx_route(M,target):
    from pyzx.todd import todd_iter
    # PyZX's raw matrix TODD API, not an installed competing model.
    from pyzx.linalg import Mat2
    from pyzx.utils import settings
    settings.topt_command=None;random.seed(31731);v=todd_iter(Mat2(M.astype(int).tolist()),quiet=True)
    v=np.asarray(v.data,dtype=np.uint8)
    return {'status':'verified','t':check(v,target),'masks':columns(v)}
def projected_todd(M,target,program):
    from axiom_gtc.intrinsic_phase_rank import Coordinates,_basis,phase_moments,_coefficients,_even_parity_residual
    from pyzx.todd import todd_iter
    from pyzx.linalg import Mat2
    from pyzx.utils import settings
    n=M.shape[0];sig=stream_phase_signature(n,program);original=_coefficients(sig.phases);mom=phase_moments(n,original);coords=Coordinates(_basis(v for i,j,v in mom.cubic));r=len(coords.vectors)
    if not r:return {'status':'verified','t':0,'masks':[],'latent_wires':0}
    projected=matrix([coords.project(v) for v in columns(M)],r)
    assert np.array_equal(tensor(matrix([coords.lift(v) for v in columns(projected)],n)),target)
    settings.topt_command=None;random.seed(31731);v=todd_iter(Mat2(projected.astype(int).tolist()),quiet=True);v=np.asarray(v.data,dtype=np.uint8)
    masks=[coords.lift(m) for m in columns(v) if m];count=check(matrix(masks,n),target)
    # Lift the optimized tensor to an exact full pi/4 phase polynomial by
    # constructing the even Clifford residual; independently verify its
    # compact full phase certificate, not just the Boolean syndrome.
    coeff=collections.Counter(masks);even,_=_even_parity_residual(n,original,dict(coeff));joined={m:k%8 for m,k in coeff.items()}
    for m,k in even.items():joined[m]=(joined.get(m,0)+k)%8
    restored=tuple(('R',0,m,A.pi(k,4)) for m,k in sorted(joined.items()) if k)
    assert fast_phase_certificate(stream_phase_signature(n,restored))==fast_phase_certificate(sig)
    return {'status':'verified','t':count,'masks':masks,'latent_wires':r,'projected_input_t':t_count(projected),'exact_clifford_correction_verified':True}
def main():
    q=argparse.ArgumentParser();q.add_argument('--external',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--start',type=int,default=0);q.add_argument('--limit',type=int,default=48);a=q.parse_args()
    roots={k:(a.external/k).resolve() for k in PINS}
    for k,p in roots.items():
        actual=subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip();assert actual==PINS[k],(k,actual)
    packed=roots['alphatensor']/'decompositions/benchmarks_no_gadgets.npz';at=np.load(packed,allow_pickle=False);names=sorted(at.files);assert len(names)==48
    source={}
    for p in (roots['circuit-to-tensor']/'benchmarks/arithmetic').rglob('*.tensor.npy'):
        x=np.load(p,allow_pickle=False);source.setdefault(key(x),[]).append(p)
    rows=[]
    for i,name in enumerate(names[a.start:a.start+a.limit],a.start):
        a0=at[name];target=tensor(a0[0].T);matches=source[key(target)]
        # Choose only by independently matching tensor; prefer expected name.
        if len(matches)>1:
            same=[p for p in matches if p.name==name+'.tensor.npy']
            if len(same)==1:matches=same
        assert len(matches)==1,(name,matches);tp=matches[0];target=np.load(tp,allow_pickle=False).astype(np.uint8)
        at_counts=[check(v.T,target) for v in a0];mp=tp.with_name(tp.name.replace('.tensor.npy','.matrix.npy'));M=np.load(mp,allow_pickle=False).astype(np.uint8)
        initial=check(M,target);n=M.shape[0];program=tuple(('R',0,m,A.pi(1,4)) for m in columns(M) if m)
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            try:to=bounded(lambda:todd_original(roots['topt']/'bin/TOpt',M,target,Path(d)))
            except subprocess.TimeoutExpired:to={'status':'timeout','seconds':14.}
        # Explicit independent methods, retain their separate statuses.
        px=bounded(lambda:pyzx_route(M,target))
        r30=bounded(lambda:axiom30(n,program,target));r29=bounded(lambda:axiom29(n,program,target));proj=bounded(lambda:projected_todd(M,target,program))
        best=min([initial]+[r['t'] for r in (r30,r29) if 't'in r]);row=dict(index=i,name=name,wires=n,input_t=initial,source_tensor=str(tp.relative_to(roots['circuit-to-tensor'])),source_tensor_sha256=sha(tp),source_matrix_sha256=sha(mp),tensor_sha256=key(target)[1],alpha_no_gadget_t=min(at_counts),alpha_decompositions=len(at_counts),alpha_t_counts=at_counts,todd=to,pyzx_todd=px,axiom_r30=r30,axiom_r29=r29,axiom_portfolio_t=best,projected_pyzx_todd=proj)
        rows.append(row);a.out.write_text(json.dumps({'pins':PINS,'alpha_archive_sha256':sha(packed),'panel_names':names,'scope':'external raw no-gadget signature tensors; bounded routes, no full-unitary/hardware score','rows':rows},indent=2,allow_nan=False)+'\n')
        print(i,name,n,initial,min(at_counts),to.get('t',to['status']),px.get('t',px['status']),best,r30['status'],flush=True)
if __name__=='__main__':main()
