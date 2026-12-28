#!/usr/bin/env python3
"""Frozen R36 coherent Hamiltonian/QPE precision and geometry benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply

from axiom_gtc.parity_hamiltonian import ParitySectorHamiltonian
from axiom_gtc.qubitized_hamiltonian_r36 import QubitizedHamiltonian, verify_certificate

ROOT=Path(__file__).resolve().parents[1]
SEED=360741


def fixtures():
    out=[('single_xyz',1,[(.7,1,0),(-.4,1,1),(.2,0,1)]),
         ('mixed_pair_y',3,[(.6,3,1),(-.7,6,6),(.2,0,7),(.1,0,0)]),
         ('commuting_pairs',5,[(.75,3,0),(-.4,12,0),(.5,0,15),(.1,0,16)]),
         ('open_chain_even',6,[(.3+.04*i,3<<i,0) for i in range(5)]+[(.21,0,1<<i) for i in range(6)]),
         ('open_chain_full',6,[(.3+.04*i,3<<i,0) for i in range(5)]+[(.21,0,1<<i) for i in range(6)]+[(.11,1,0)])]
    for n,r in ((10,4),(64,6),(128,6)):
        f=[(1<<j)|(1<<(n-1-j)) for j in range(r)]
        terms=[(.25+.05*j,x,x if j%2 else 1<<j) for j,x in enumerate(f)]
        terms += [(-.19, f[0]^f[-1],1<<(n-1)),(.3,0,(1<<n)-1),(.13,0,1<<(n-2))]
        out.append((f'embedded_rank{r}_{n}',n,terms))
    return out


def words(e):
    out=[e.cert.initial]
    for b in e.cert.basis:out.extend([w^b for w in out.copy()])
    return out


def independent_matrix(n,terms,sector):
    """Independent original-mask action, without compressed phase maps."""
    idx={w:i for i,w in enumerate(sector)}
    rows=[];cols=[];data=[]
    for j,w in enumerate(sector):
        for a,x,z in terms:
            rows.append(idx[w^x]);cols.append(j)
            data.append(a*(1j)**((x&z).bit_count()%4)*(-1 if (w&z).bit_count()%2 else 1))
    return coo_matrix((data,(rows,cols)),shape=(len(sector),len(sector))).tocsr()


def dense_original(n,terms):
    I=np.eye(2);X=np.array([[0,1],[1,0]]);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1,-1]);P={(0,0):I,(1,0):X,(1,1):Y,(0,1):Z}
    h=np.zeros((1<<n,1<<n),complex)
    for a,x,z in terms:
        p=np.array([[1]],complex)
        for i in reversed(range(n)):p=np.kron(p,P[(x>>i&1,z>>i&1)])
        h+=a*p
    return h


def timed(fn,reps=3):
    samples=[];value=None
    for _ in range(reps):
        start=time.perf_counter();value=fn();samples.append(time.perf_counter()-start)
    return value,float(np.median(samples))


def phase_reference(eig,vec,v,alpha,m):
    phase=np.arccos(np.clip(eig/alpha,-1,1))/(2*np.pi)
    weight=abs(vec.conj().T@v)**2
    k=np.arange(m);d=phase[:,None]-k[None,:]/m
    # Normalized Dirichlet formula from independently diagonalized H, with
    # integer-distance handling; ± aliases carry half the spectral weight.
    def prob(d):
        d=(d+.5)%1-.5
        return (np.sinc(m*d)/np.sinc(d))**2
    return np.sum(weight[:,None]*(prob(d)+prob(-phase[:,None]-k[None,:]/m))*.5,axis=0)


def quantum_cases(e,v,h):
    eig,vec=np.linalg.eigh(h.toarray());out=[]
    for m in (3,5,7):
        joint,elapsed=timed(lambda:e.qpe(v,m))
        p=np.sum(abs(joint)**2,axis=(1,2));p0,reference_time=timed(lambda:phase_reference(eig,vec,v,e.alpha,1<<m))
        row={**e.resource(m),'l_inf_probability_error':float(np.max(abs(p-p0))), 'probability_norm_error':float(abs(1-p.sum())), 'qpe_cpu_s':elapsed,'spectral_probability_cpu_s_excluding_eigensolve':reference_time,'energy_grid_step_bound':2*np.pi*e.alpha/(1<<m)}
        if e.labels*e.dim<=256:
            # Independently construct dense SELECT using original-mask action.
            sel=np.eye(e.labels*e.dim,dtype=complex);w=words(e)
            for j,(a,x,z) in enumerate(e.cert.original):
                sl=slice(j*e.dim,(j+1)*e.dim);sel[sl,sl]=independent_matrix(e.cert.n,[(math.copysign(1,a),x,z)],w).toarray()
            W=np.kron(2*np.outer(e.signal,e.signal)-np.eye(e.labels),np.eye(e.dim))@sel
            M=1<<m;psi=e.lift(v).ravel();states=[psi]
            for _ in range(1,M):states.append(W@states[-1])
            Fourier=np.exp(-2j*np.pi*np.outer(np.arange(M),np.arange(M))/M)/M
            row['dense_walk_joint_state_error']=float(np.max(abs(Fourier@np.stack(states)-joint.reshape(M,-1))))
            row['dense_walk_unitarity_error']=float(np.max(abs(W.conj().T@W-np.eye(len(W)))))
        out.append(row)
    return out


def run():
    rng=np.random.default_rng(SEED);rows=[]
    for name,n,terms in fixtures():
        initial=int.from_bytes(rng.bytes((n+7)//8),'little')&((1<<n)-1)
        e,build=timed(lambda:QubitizedHamiltonian(n,terms,initial))
        w=words(e);h,ref_build=timed(lambda:independent_matrix(n,terms,w))
        v=rng.normal(size=e.dim)+1j*rng.normal(size=e.dim);v/=np.linalg.norm(v)
        row={'name':name,'width':n,'initial':initial,'terms':terms,'rank':len(e.cert.basis),'sector_dim':e.dim,'ambient_dim':1<<n,'exact_certificate':verify_certificate(e.cert,n,terms,initial),'geometry_build_cpu_s':build,'independent_sparse_build_cpu_s':ref_build,'matrix_error':float(np.max(abs((e.sparse()-h).toarray()))),'sparse_matrix_bytes':h.data.nbytes+h.indices.nbytes+h.indptr.nbytes,'geometry_lookup_bytes':e._dest.nbytes+e._phase.nbytes,'qpe':quantum_cases(e,v,h),'evolution':[]}
        if n<=6:
            full=dense_original(n,terms)
            row['dense_original_matrix_error']=float(np.max(abs(full[np.ix_(w,w)]-h.toarray())))
            mask=np.ones(len(full),bool);mask[w]=False
            row['dense_leakage_max']=float(np.max(abs(full[np.ix_(mask,w)]))) if mask.any() else 0.
        eig_start=time.perf_counter();eig,vec=np.linalg.eigh(h.toarray());row['spectral_decomposition_cpu_s']=time.perf_counter()-eig_start
        old=ParitySectorHamiltonian(n,terms,initial,max_dimension=4096)
        # Coordinate ordering may differ; compare identical physical state and include
        # the permutation overhead in the old path. Initial receipt retained.
        index={word:i for i,word in enumerate(w)}
        old_to_new=np.array([index[word] for word in old.words])
        def old_apply_in_new_coordinates():
            value=np.empty_like(v);value[old_to_new]=old.apply(v[old_to_new]);return value
        _,old_t=timed(old_apply_in_new_coordinates);_,new_t=timed(lambda:e.h_apply(v));row['old_apply_cpu_s']=old_t;row['new_apply_cpu_s']=new_t
        row['old_apply_error']=float(np.max(abs(old_apply_in_new_coordinates()-e.h_apply(v))))
        for t in (.2,1.3,4.0):
            inc,inc_t=timed(lambda:expm_multiply(-1j*t*h,v));spectral,spec_t=timed(lambda:vec@(np.exp(-1j*t*eig)*(vec.conj().T@v)))
            for tol in (1e-8,1e-12):
                (out,meta),runtime=timed(lambda:e.chebyshev(v,t,tol))
                row['evolution'].append({'time':t,'tolerance':tol,**meta,'state_error_vs_scipy':float(np.linalg.norm(out-inc)),'state_error_vs_spectral':float(np.linalg.norm(out-spectral)), 'norm_error':float(abs(np.linalg.norm(out)-1)), 'chebyshev_cpu_s':runtime,'scipy_expm_multiply_cpu_s':inc_t,'spectral_per_state_cpu_s_excluding_decomposition':spec_t})
        rows.append(row)
    # Scale stress and critical alias control.
    e=QubitizedHamiltonian(2,[(100,0,1),(-100,0,2),(.2,3,0)],0);c,mapping=e.contracted_lcu();v=np.array([1.,1.])/np.sqrt(2)
    control={'old_alpha':e.alpha,'new_alpha':c.alpha,'alpha_ratio':e.alpha/c.alpha,'old_label_qubits':e.label_qubits,'new_label_qubits':c.label_qubits,'sector_matrix_error':float(np.max(abs(e.sparse().toarray()[np.ix_(mapping,mapping)]-c.sparse().toarray()))),'odd_sector_counterexample_error':float(np.max(abs(e.sparse().toarray()-QubitizedHamiltonian(2,[(100,0,1),(-100,0,2),(.2,3,0)],1).sparse().toarray()))),'energy_truth':.2}
    for k,obj,vec in (('old',e,v),('new',c,v[mapping])):
        probs=np.sum(abs(obj.qpe(vec,7))**2,axis=(1,2));grid=obj.energy_grid(7);control[k+'_energy_mean_abs_error']=float(np.sum(probs*abs(grid-.2)));control[k+'_mass_within_1e-2']=float(np.sum(probs[abs(grid-.2)<=.01]));control[k+'_qpe']=obj.resource(7)
        _,meta=obj.chebyshev(vec,1.3,1e-12);control[k+'_chebyshev_degree']=meta['degree']
    refusals={}
    cases={'full_rank_cap':lambda:QubitizedHamiltonian(64,[(1,1<<i,0) for i in range(64)]),'invalid_mask':lambda:QubitizedHamiltonian(2,[(1,4,0)]),'nonfinite_weight':lambda:QubitizedHamiltonian(2,[(float('nan'),1,0)]),'zero_lcu':lambda:QubitizedHamiltonian(2,[(1,1,0),(-1,1,0)]),'degree_cap':lambda:e.chebyshev(v,1000,1e-12,10),'qpe_allocation_cap':lambda:QubitizedHamiltonian(2,[(1,1,0)],element_cap=1024).qpe(np.array([1.,0.]),16)}
    for k,fn in cases.items():
        try:fn();refusals[k]='NOT_REFUSED'
        except ValueError as ex:refusals[k]=str(ex)
    return {'status':'audit_only','base':'d6e0701739f656cbf6621bc8d2aef46f31ce4aa4','plan_sha256':hashlib.sha256((ROOT/'docs/R36_HAMILTONIAN_PLAN.md').read_bytes()).hexdigest(),'seed':SEED,'versions':{'numpy':np.__version__,'scipy':scipy.__version__},'rows':rows,'scale_control':control,'direct_evolution_alias_error':float(abs(np.exp(-1j*.2)-np.exp(-1j*(.2+2*np.pi)))),'refusals':refusals}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args();res=run();args.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    print('fixtures',len(res['rows']),'max probability error',max(r['l_inf_probability_error'] for x in res['rows'] for r in x['qpe']),'max state error',max(r['state_error_vs_scipy'] for x in res['rows'] for r in x['evolution']))
    print('scale control',json.dumps(res['scale_control'],indent=2))
