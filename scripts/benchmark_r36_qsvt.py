"""Run preregistered R36 QSP/QSVT comparison with explicit coherent blocks."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import time
import numpy as np
from numpy.polynomial import chebyshev as cheb
import scipy
from axiom_gtc.r36_qsvt import (
    SingularChart, chebyshev_action, coherent_extraction_matrix, dilation,
    polynomial_from_phases, ridge_coefficients, ridge_function, scalar_unitary,
    signal_oracle, synthesize, validate_polynomial,
)
ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'benchmarks/r36_qsvt/protocol.json'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def elapsed(func):
    t=time.perf_counter();v=func();return v,time.perf_counter()-t
def medtime(func,repeat=5):
    rows=[elapsed(func)[1] for _ in range(repeat)]
    return dict(median=float(statistics.median(rows)),all=rows)
def err(a,b):return float(np.max(np.abs(a-b)))
def colnorm(v):return np.linalg.norm(v,axis=0)
def pad(v,n):return np.pad(v,[(0,n-v.shape[0])]+[(0,0)]*(v.ndim-1))
def power2(n):return 1<<(int(n)-1).bit_length()

def make_fixtures(protocol):
    f=protocol['fixtures'];out=[]
    for name in ('structured','unstructured'):
        spec=f[name];rng=np.random.default_rng(spec['seed']);a,b=spec['matrix_shape']
        if name=='structured':
            sv=np.asarray(spec['singular_values']);r=len(sv)
            U=np.linalg.qr(rng.normal(size=(a,r)))[0];V=np.linalg.qr(rng.normal(size=(b,r)))[0]
            M=(U*sv)@V.T
        else:
            M=rng.normal(size=(a,b));r=min(a,b)
        rhs=rng.normal(size=(a,spec['right_hand_sides']))
        out.append((name,M,rhs,r,{}))
    for spec in f['checkpoint_cases']:
        path=ROOT/spec['path']
        with np.load(path) as a:
            M=a[spec['matrix']].astype(float)
            # A bounded geometric inversion of actual checkpoint tokens,
            # not a new end-to-end inference or accuracy claim.
            rhs=(M@a['token.weight'][:8].T)/np.linalg.norm(M,ord=2)
        out.append((path.stem,M,rhs,min(M.shape),dict(path=spec['path'],sha256=sha(path),matrix=spec['matrix'])))
    return out

def matrix_case(fixture,coeff,phases,lam):
    name,M,rhs,r,source=fixture
    chart,chart_seconds=elapsed(lambda: SingularChart.from_matrix(M,rank=r))
    A=M/chart.scale
    a,b=A.shape;n=power2(a+b);n_chart=power2(2*r)
    H=np.pad(dilation(A),((0,n-a-b),(0,n-a-b)))
    rhs=rhs/colnorm(rhs)
    v=pad(np.vstack([rhs,np.zeros((b,rhs.shape[1]))]),n)
    U,qsp_setup_seconds=elapsed(lambda: coherent_extraction_matrix(H,phases))
    Uerror=err(U.conj().T@U,np.eye(4*n))
    full=U[:n,:n]@v
    exact_poly,cheb_seconds=elapsed(lambda: chebyshev_action(H,coeff,v))
    reduced,chart_eval_seconds=elapsed(lambda:chart.ridge_action(rhs,phases))
    svd_out,svd_eval_seconds=elapsed(lambda:chart.right@(ridge_function(chart.singular,lam)[:,None]*(chart.left.T@rhs)))
    exact_reg,normal_eq_seconds=elapsed(lambda:1.6*math.sqrt(lam)*np.linalg.solve(A.T@A+lam*np.eye(b),A.T@rhs))
    other=np.r_[0:a,a+b:n]
    qsp_error=err(full,exact_poly)
    chart_error=err(full[a:a+b],reduced)
    true_error=float(np.max(colnorm(full[a:a+b]-exact_reg)))
    unitary_tol=1e-10
    assert Uerror<unitary_tol and qsp_error<1e-8 and chart_error<1e-8
    assert err(svd_out,exact_reg)<1e-10
    assert err(full[other],0)<1e-8
    # Compare only the same output vector on CPU; setup excluded from repeated timings.
    timings={
        'explicit_block_apply_5':medtime(lambda:U[:n,:n]@v),
        'same_chebyshev_apply_5':medtime(lambda:chebyshev_action(H,coeff,v)),
        'chart_phase_apply_5':medtime(lambda:chart.ridge_action(rhs,phases)),
        'svd_filter_apply_5':medtime(lambda:chart.right@(ridge_function(chart.singular,lam)[:,None]*(chart.left.T@rhs))),
        'normal_equation_solve_5':medtime(lambda:1.6*math.sqrt(lam)*np.linalg.solve(A.T@A+lam*np.eye(b),A.T@rhs))
    }
    success=colnorm(full)**2
    resources=dict(
        full_padded_system_dimension=n,chart_padded_system_dimension=n_chart,
        full_system_qubits=int(math.log2(n)),chart_system_qubits=int(math.log2(n_chart)),
        extra_ancillas=2,total_full_qubits=int(math.log2(n))+2,total_chart_qubits=int(math.log2(n_chart))+2,
        phase_rotations_per_branch=len(phases),signal_queries_per_branch=len(phases)-1,
        full_state_complex_coefficients=4*n,chart_state_complex_coefficients=4*n_chart,
        explicit_coherent_unitary_complex_coefficients=(4*n)**2,
        chart_isometry_real_coefficients=a*r+b*r,
        stored_singular_values=r,
        oracle_preparation_scope='Dense oracle built by eigensqrt of padded dilation: O(N^3) setup, O(N^2) explicit operator storage. Thin SVD chart and basis isometries are classical preprocessing, not free physical gates.',
        controlled_branch_scope='One coherent branch multiplexes W and W* plus signed phase rotations. Query model assumes controlled signal oracle; a native hardware decomposition/gate count is not supplied.')
    return dict(name=name,source=source,shape=list(A.shape),rank_used=r,
                singular_values=chart.singular.tolist(),omitted_spectral_norm_normalized=chart.residual_norm,
                spectrum_scale=chart.scale,unitarity_max_abs=Uerror,
                coherent_vs_classical_same_poly_max_abs=qsp_error,chart_vs_coherent_max_abs=chart_error,
                direct_svd_vs_normal_equations_max_abs=err(svd_out,exact_reg),
                coherent_vs_exact_ridge_max_l2=true_error,
                wrong_sector_max_abs=err(full[other],0),success_probability_min=float(np.min(success)),
                success_probability_mean=float(np.mean(success)),success_probability_max=float(np.max(success)),
                setup_seconds=dict(chart=chart_seconds,coherent_unitary=qsp_setup_seconds,
                                   first_classical_poly=cheb_seconds,first_chart_eval=chart_eval_seconds,
                                   first_svd_eval=svd_eval_seconds,first_normal_eq=normal_eq_seconds),
                timed_cpu_seconds=timings,resources=resources)

def negative_controls(coeff,phases):
    rejected={}
    for name,c in [('wrong_parity',coeff+np.eye(1,len(coeff),0).ravel()*.01),('oversized',coeff*3)]:
        try:validate_polynomial(c)
        except ValueError:rejected[name]=True
        else:raise AssertionError(name)
    for name,H in [('nonhermitian',[[0,1],[0,0]]),('outside_norm',[[1.1,0],[0,0]]),('invalid_shape',[[0,1,2]])]:
        try:signal_oracle(np.asarray(H))
        except ValueError:rejected[name]=True
        else:raise AssertionError(name)
    try:SingularChart.from_matrix(np.diag([1,.3]),rank=1)
    except ValueError:rejected['nonzero_omitted_singular_subspace']=True
    else:raise AssertionError('unsafe truncation')
    x=np.linspace(-1,1,32769)
    bad=phases.copy();bad[0]+=.025
    perturbed=err(scalar_unitary(x,bad)[...,0,0].real,cheb.chebval(x,coeff))
    unextracted=err(scalar_unitary(x,phases)[...,0,0],cheb.chebval(x,coeff))
    assert perturbed>1e-3 and unextracted>1e-3
    return dict(rejected=rejected,phase_perturbation_max_error=perturbed,omitted_real_part_branch_max_error=unextracted)

def run():
    protocol=json.loads(PROTOCOL.read_text());lam=0.1
    fixtures=make_fixtures(protocol);results=[]
    grid=np.linspace(-1,1,protocol['independent_validation']['dense_scalar_grid_points'])
    for degree in protocol['degrees']:
        coeff=ridge_coefficients(degree,lam)
        try:
            ans,seconds=elapsed(lambda:synthesize(coeff,seed=protocol['synthesis']['seed'],
                    restarts=protocol['synthesis']['maximum_restarts'],max_nfev=protocol['synthesis']['maximum_function_evaluations']))
        except ValueError as exc:
            results.append(dict(degree=degree,status='refused',reason=str(exc)));continue
        scal=scalar_unitary(grid,ans.phases)
        unit_err=err(scal@np.swapaxes(scal.conj(),-1,-2),np.eye(2))
        approx_error=err(cheb.chebval(grid,coeff),ridge_function(grid,lam))
        assert unit_err<1e-10
        result=dict(degree=degree,status='verified',coefficients=coeff.tolist(),phases=ans.phases.tolist(),
                    norm_upper_grid_derivative=ans.norm_upper,
                    independent_coefficient_l1_error=ans.coefficient_l1_error,
                    scalar_grid_phase_poly_max_error=ans.grid_error,scalar_unitarity_max_error=unit_err,
                    target_approximation_grid_max_error=approx_error,
                    target_goal_pass=approx_error<=protocol['independent_validation']['target_approximation_error_goal'],
                    synthesis_seconds=seconds,synthesis_evaluations=ans.evaluations,attempts=ans.attempts,
                    matrix_cases=[matrix_case(f,coeff,ans.phases,lam) for f in fixtures],
                    negative_controls=negative_controls(coeff,ans.phases))
        results.append(result)
        print(degree,ans.grid_error,approx_error,'cases',len(result['matrix_cases']),flush=True)
    return dict(schema='axiom-gtc.r36-qsvt-receipt.v1',protocol_sha256=sha(PROTOCOL),
                source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                source_tree=subprocess.check_output(['git','rev-parse','HEAD^{tree}'],cwd=ROOT,text=True).strip(),
                source_sha256={p:sha(ROOT/p) for p in ['src/axiom_gtc/r36_qsvt.py','scripts/benchmark_r36_qsvt.py','benchmarks/r36_qsvt/protocol.json','tests/test_r36_qsvt.py']},
                runtime=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
                results=results,scope='Actual phase oracle unitary and coherent postselection simulator. Dense spectral preprocessing/encoding and chart isometries not free; no hardware speedup or model quality claim.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error('choose new receipt path; no overwrite')
    data=run()
    with a.out.open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')
