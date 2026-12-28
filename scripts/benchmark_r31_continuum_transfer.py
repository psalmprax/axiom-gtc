"""Actual-weight R31 transfer to the frozen R6 character-model feature layer.

No model training or default changes. Two fixed commuting measurement groups;
parameter tags are exact rationals, independently replayed into the final
linear coordinate frame before constructing the reusable polynomial DAG.
"""
from pathlib import Path
from fractions import Fraction
from collections import Counter
import argparse,hashlib,json,random,time,statistics
import numpy as np
from axiom_gtc.open_symplectic_frames import open_frame_compile
from axiom_gtc.continuum_phase_features import ContinuumPhaseFeatures,WideContinuumPhaseFeatures,PhasePolynomial
from axiom_gtc.continuum_phase_dag import PhaseProductDAG
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.exact_frame_simulator import Pauli
from axiom_gtc.rolling_pauli_frame import _apply,_canonical
from axiom_gtc.joint_observable_compiler import commuting_readout
from axiom_gtc.reconciled_full_unitary import _proxy
from axiom_gtc.frozen_hybrid_inference import FrozenCausalModel
from axiom_gtc.continuum_causal_head import frozen_trunk,final_logits
from benchmark_r4_hybrid_lifetime import data,blocks,metrics
ROOT=Path(__file__).resolve().parents[1]
GROUPS=(tuple(range(8))+tuple(range(16,23)),tuple(range(8,16)))
TAG={A.radians(Fraction(512**k,512**16)):k for k in range(16)}
TAGS=tuple(TAG)
def native_counts(n,program):
    """Compile the two arms identically as parameterized, all-to-all circuits."""
    from qiskit import QuantumCircuit,transpile
    from qiskit.circuit import ParameterVector
    from axiom_gtc.native_pauli_emission import native_pauli_rows
    q=QuantumCircuit(n);q.h(range(n));params=ParameterVector('a',16)
    for op,*w in native_pauli_rows(n,program):
        if op.startswith('R') or op=='CP':
            angle=w[-1]
            if angle in TAG:v=-params[TAG[angle]]
            elif -angle in TAG:v=params[TAG[-angle]]
            else:raise ArithmeticError('not a single tagged gate parameter')
            getattr(q,op.lower())(v,*w[:-1])
        else:getattr(q,op.lower())(*w)
    final=transpile(q,basis_gates=['rz','sx','x','cx'],optimization_level=3,qubits_initially_zero=False,seed_transpiler=3131)
    return dict(cx=int(final.count_ops().get('cx',0)),total=int(final.size()),depth=int(final.depth()),width=final.num_qubits)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def err(a,b):return float(np.max(np.abs(a-b)))
def hand_expectation(a,masks,ids,observables,n,upstream=None):
    """Independent explicit amplitude evaluation and shared-angle derivative."""
    N=1<<n;basis=np.arange(N);c=np.array([[(-1)**((int(i)&m).bit_count()%2) for i in basis] for m in masks],float)
    C=np.zeros((16,N))
    for k,j in enumerate(ids):C[j]+=c[k]
    psi=np.exp(.5j*a@C)/np.sqrt(N);f=[];grad=np.zeros_like(a) if upstream is not None else None
    for j,(x,z) in enumerate(observables):
        p=basis^x;sg=(1j)**((x&z).bit_count()%4)*np.array([(-1)**((int(i)&z).bit_count()%2) for i in basis])
        v=np.conj(psi[:,p])*psi*sg;f.append(v.sum(1).real)
        if upstream is not None:grad+=upstream[:,j,None]*(v@(.5j*(C-C[:,p])).T).real
    v=np.stack(f,axis=1);return v if grad is None else (v,grad)

class Transported:
    def __init__(self,source,library,groups=GROUPS,*,beam=1,width=8,mode='cx'):
        self.plans=[];self.info=[];n=source.n
        for g in groups:
            obs=tuple(source.observables[j] for j in g)
            active=[(m,k) for m,k in zip(source.masks,source.angle_ids) if any((m&x).bit_count()%2 for x,z in obs)]
            rotations=tuple(((0,m),TAGS[k]) for m,k in active);rd=tuple((p,1) for p in obs)
            t=time.perf_counter();r=open_frame_compile(n,rotations,rd,beam_width=beam,max_block=width,mode=mode);assert r['admitted']
            setup=time.perf_counter()-t;prog=r['program'];suffix=();emitted=[]
            # Validate an independent complete signed gate-to-final-frame ledger.
            for op,*w in reversed(prog):
                if op=='R':
                    x,z,a=w;assert a in TAG
                    (u,v),sg=_canonical(_apply(Pauli(x,z,(x&z).bit_count()),suffix))
                    assert u==0 and sg==1;emitted.append((v,TAG[a]))
                else:
                    if op not in ('CX','SWAP'):raise ArithmeticError('not an invertible linear output chart')
                    suffix=((op,*w),)+suffix
            def signed(p):return _canonical(_apply(Pauli(p[0],p[1],(p[0]&p[1]).bit_count()),suffix))
            assert tuple(signed(p) for p in obs)==r['readouts']
            for i in range(n):
                for x,z in ((1<<i,0),(0,1<<i)):
                    q=Pauli(x,z,(x&z).bit_count());assert _apply(q,suffix)==_apply(q,r['frame'])
            expected=[]
            for m,k in active:
                (u,v),sg=signed((0,m));assert u==0 and sg==1;expected.append((v,k))
            assert Counter(emitted)==Counter(expected)
            newobs=tuple(p for p,s in r['readouts']);sign=np.array([s for p,s in r['readouts']]);assert len(newobs)==len(g)
            masks,ids=map(tuple,zip(*emitted));poly=PhasePolynomial(n,masks,newobs,angle_ids=ids)
            dag=PhaseProductDAG(poly,library)
            # Angle count can be smaller if the last parameter isn't used.
            self.plans.append((np.array(g),dag,sign))
            before=tuple(('R',0,m,TAGS[k]) for m,k in active)+tuple(commuting_readout(n,rd).gates)
            after=prog+tuple(commuting_readout(n,r['readouts']).gates)
            self.info.append(dict(group=list(g),active=len(active),setup_seconds=setup,baseline_proxy=_proxy(before,'cx'),r31_proxy=_proxy(after,'cx'),dag_multiplications=len(dag.nodes),phase_frame_gates=len(suffix),proof='all signed Pauli images and all tagged phase multisets equal',readouts=[list(p)+[int(s)] for p,s in r['readouts']],baseline_native=native_counts(n,before),r31_native=native_counts(n,after)))
            if n==8:
                # Actual native circuit verification performed later on real angles.
                self.info[-1]['program_rows']=len(prog)
            self.plans[-1]=(*self.plans[-1],prog,r['readouts'])
    def evaluate(self,a,upstream=None):
        out=np.zeros((len(a),23));grad=np.zeros_like(a) if upstream is not None else None
        for idx,dag,sign,_,_ in self.plans:
            if upstream is None:out[:,idx]=dag.evaluate(a[:,:dag.angle_count])*sign
            else:
                v,d=dag.evaluate(a[:,:dag.angle_count],upstream[:,idx]*sign);out[:,idx]=v*sign;grad[:,:dag.angle_count]+=d
        return out if upstream is None else (out,grad)
    def native_check(self,a):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector,Pauli as QP
        from axiom_gtc.native_pauli_emission import native_pauli_rows
        out=np.zeros((len(a),23))
        for idx,dag,sign,p,rd in self.plans:
            n=dag.plan.n
            for j,row in enumerate(a):
                q=QuantumCircuit(n);q.h(range(n))
                program=tuple(('R',x,z,A.radians(-float(row[TAG[v]]))) if op=='R' else (op,*w) for op,*w in p for x,z,v in ([tuple(w)] if op=='R' else [(None,None,None)]))
                for op,*w in native_pauli_rows(n,program):
                    if op.startswith('R') or op=='CP':getattr(q,op.lower())(w[-1].as_float() if isinstance(w[-1],A) else w[-1],*w[:-1])
                    else:getattr(q,op.lower())(*w)
                state=Statevector.from_instruction(q)
                for k,((x,z),s) in enumerate(rd):
                    label=''.join('IXZY'[((x>>i)&1)+2*((z>>i)&1)] for i in reversed(range(n)))
                    out[j,idx[k]]=s*state.expectation_value(QP(label)).real
        return out

def partitions(obs):
    adj=[set() for _ in obs];color={};components=[]
    for i,(x,z) in enumerate(obs):
        for j,(u,v) in enumerate(obs[:i]):
            if ((x&v).bit_count()+(z&u).bit_count())%2:adj[i].add(j);adj[j].add(i)
    for i in range(len(obs)):
        if i in color:continue
        color[i]=0;stack=[i];comp=[]
        while stack:
            j=stack.pop();comp.append(j)
            for k in adj[j]:
                if k in color:assert color[k]!=color[j]
                else:color[k]=1-color[j];stack.append(k)
        components.append(comp)
    assert len(components)<=12
    for flip in range(1<<(len(components)-1)):
        groups=[[],[]]
        for j,comp in enumerate(components):
            for i in comp:groups[color[i]^((flip>>(j-1))&1 if j else 0)].append(i)
        if all(groups):yield tuple(tuple(sorted(g)) for g in groups)

def choose_portfolio(p,library):
    rows=[];choices=[]
    for groups in partitions(p.observables):
        for beam,width in [(1,8),(2,12)]:
            plan=Transported(p,library,groups,beam=beam,width=width)
            old=[r['baseline_native'] for r in plan.info];new=[r['r31_native'] for r in plan.info]
            def score(v):return (sum(x['cx'] for x in v),max(x['depth'] for x in v),sum(x['total'] for x in v))
            record=dict(groups=groups,beam=beam,width=width,baseline=score(old),r31=score(new),routes=plan.info);rows.append(record);choices.append((score(new),plan,record))
    best=min(choices,key=lambda v:v[0]);baseline=min(r['baseline'] for r in rows)
    # Independent stronger conventional optimum at same two-setting budget.
    maxdepth=min(r['baseline'][1] for r in rows)
    balanced=[v for v in choices if v[0][1]<=maxdepth]
    return best[1],dict(partitions=len(rows)//2,baseline_best=baseline,baseline_min_maxdepth=maxdepth,r31_cx_best=best[0],r31_balanced=min((v[0] for v in balanced),default=None),rows=rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    library=ROOT/'native/continuum_phase/bin/linux-x86_64/libphase_polynomial.so';source=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'
    parts,_=data();tokens,labels,mask=blocks(parts[2]);rng=np.random.default_rng(81575);order=random.Random(2741)
    records=[]
    for mode,ctor in [('phase',ContinuumPhaseFeatures),('wide-phase',WideContinuumPhaseFeatures)]:
        engine=ctor(library=library);p=engine.plan;prior=PhaseProductDAG(p,library);new,portfolio=choose_portfolio(p,library)
        for folder in ('qtransformer-checkpoints','qtransformer-sparse-second'):
            path=source/f'{folder}-{mode}.npz';m=FrozenCausalModel.__new__(FrozenCausalModel);m.w=dict(np.load(path,allow_pickle=False));theta=m.w['block2.ffn.circuit.theta']
            def forwards(plan,tok):
                x,z=frozen_trunk(m,tok);h=np.tanh(m.lin(z,'block2.ffn.input')).reshape(-1,8)
                aa=engine.angles(h,theta);f=plan.evaluate(aa);v=m.lin(f,'block2.ffn.output').reshape(x.shape)
                return final_logits(m,x+v),aa
            z,aa=forwards(prior,tokens[:16]);u=rng.normal(size=(len(aa),23));ref,g=prior.evaluate(aa,u);r31,h=new.evaluate(aa,u);replay,rg=p.evaluate(aa,u)
            fe=max(err(ref,r31),err(replay,r31));ge=max(err(g,h),err(rg,h));assert fe<1e-10 and ge<1e-10
            dense=None;native=None;neg=None
            if p.n==8:
                d,dg=hand_expectation(aa,p.masks,p.angle_ids,p.observables,8,u)
                dense=max(err(d,r31),err(dg,h));assert dense<1e-10
                native=err(new.native_check(aa[:4]),ref[:4]);assert native<1e-10
                # Intentionally invert the sign of a measurable output.
                j=int(np.argmax(np.max(np.abs(ref),axis=0)));bad=r31.copy();bad[:,j]*=-1;neg=err(bad,ref);assert neg>1e-2
            # Also check shared-angle derivative by simultaneous offset perturbation.
            delta=rng.normal(size=16);eps=1e-5
            fd=np.sum((new.evaluate(aa+eps*delta)-new.evaluate(aa-eps*delta))*u,axis=1)/(2*eps)
            fderr=err(fd,h@delta);assert fderr<1e-6
            kt={'DAG':[],'R31':[]};mt={'DAG':[],'R31':[]};logits={};allruns={'DAG':prior,'R31':new}
            for _ in range(21):
                keys=list(allruns);order.shuffle(keys)
                for k in keys:
                    t=time.perf_counter();allruns[k].evaluate(aa,u);kt[k].append(time.perf_counter()-t)
            for _ in range(5):
                keys=list(allruns);order.shuffle(keys)
                for k in keys:
                    t=time.perf_counter();l=np.concatenate([forwards(allruns[k],tokens[i:i+32])[0] for i in range(0,len(tokens),32)]);mt[k].append(time.perf_counter()-t);logits[k]=l
            le=err(logits['DAG'],logits['R31']);arg=int(np.count_nonzero(logits['DAG'].argmax(-1)[mask]!=logits['R31'].argmax(-1)[mask]));assert le<1e-9 and arg==0
            km={k:statistics.median(v) for k,v in kt.items()};mm={k:statistics.median(v) for k,v in mt.items()}
            row=dict(mode=mode,folder=folder,weights_sha256=sha(path),feature_max_error=fe,shared_angle_vjp_max_error=ge,dense_max_error=dense,native_r31_max_error=native,negative_control_max_error=neg,shared_angle_finite_difference_error=fderr,full_logit_max_error=le,full_argmax_differences=arg,targets=int(mask.sum()),heldout_metrics=metrics(logits['DAG'],labels,mask),old_dag_multiplications=len(prior.nodes),new_dag_multiplications=sum(len(d.nodes) for _,d,_,_,_ in new.plans),groups=new.info,portfolio=portfolio,kernel_median_seconds=km,full_model_median_seconds=mm,kernel_speedup=km['DAG']/km['R31'],full_model_speedup=mm['DAG']/mm['R31'],kernel_times=kt,full_model_times=mt)
            records.append(row);a.out.write_text(json.dumps({'scope':'actual R6 weights; same ideal feature semantics; independent dense 8-wire and exact 64-wire final signed-coordinate replay; NumPy whole-model inference, not PyTorch training or hardware','rows':records},indent=2,allow_nan=False)+'\n');print(mode,folder,fe,ge,le,km,mm,sum(g['baseline_proxy'][0] for g in new.info),sum(g['r31_proxy'][0] for g in new.info),flush=True)
if __name__=='__main__':main()
