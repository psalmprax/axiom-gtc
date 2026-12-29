"""Reproducible, bounded qudit-QEC comparison. No threshold inference."""
import argparse
import json
from math import comb, sqrt, log2, ceil
import platform
from pathlib import Path
import time
import numpy as np
from axiom_gtc.prime_qudit_qec_r46 import (
    MHC2Decoder, mhc2, validate_code, entropy_q, inverse_entropy_q, verify_sum)


def wilson(x: int, n: int) -> list[float]:
    z=1.959963984540054; p=x/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    width=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.,center-width),min(1.,center+width)]


def report_trials(fail: np.ndarray, expected: np.ndarray) -> dict:
    n=len(fail); count=int(fail.sum())
    return {'shots':n,'failure_count':count,'failure_probability':count/n,
            'wilson_95':wilson(count,n),'tie_averaged_failure_probability':float(expected.mean())}


def data_trial(d: MHC2Decoder, p: float, n: int, seed: int) -> dict:
    q=d.code.q; rng=np.random.default_rng(seed)
    # Shared random uniforms and support masks for same p across q.
    raw=(rng.random((n,36)) < p)*(np.floor(rng.random((n,36))*(q-1)).astype(np.int64)+1)
    choices=rng.random(n)
    expected=np.empty(n); before=d.fallback_calls; start=time.perf_counter()
    for i,err in enumerate(raw):
        expected[i]=1-d.success_probability(err)
    failures=choices < expected
    out=report_trials(failures,expected)
    w=np.count_nonzero(raw,axis=1)
    out.update({'p':p,'normalized_entropy':entropy_q(p,q),'entropy_bits_per_carrier':entropy_q(p,q)*log2(q),
                'mean_weight':float(w.mean()),'typical_weight_over_half_distance':36*p/2,
                'fallback_calls':d.fallback_calls-before,'seconds':time.perf_counter()-start,'seed':seed})
    # Rigorous full iid lower/upper interval given complete w<=2 catalogue:
    known=comb(36,2)*p*p*(1-p)**34*d.audit_x['conditional_by_weight'][2]['failure_probability']
    tail=1-sum(comb(36,j)*(p**j)*((1-p)**(36-j)) for j in range(3))
    out['exact_failure_probability_bounds_from_weight_le_2']=[known,min(1.,known+max(0.,tail))]
    return out


def gate_trial(d: MHC2Decoder, p: float, n: int, seed: int) -> dict:
    """One transversal SUM, random nonidentity two-qudit Pauli per faulty gate.

    This is circuit-gate fault stress with ideal encoding/extraction/recovery,
    not full circuit-level QEC; sample outcome in both axes of both blocks.
    """
    q=d.code.q; rng=np.random.default_rng(seed)
    active=rng.random((n,36)) < p
    index=(np.floor(rng.random((n,36))*(q**4-1)).astype(np.int64)+1)*active
    fields=[(index//q**i)%q for i in range(4)]
    choices=rng.random(n); expected=np.empty(n); before=d.fallback_calls; start=time.perf_counter()
    for i in range(n):
        probs=[d.success_probability(fields[j][i],z_axis=bool(j%2)) for j in range(4)]
        expected[i]=1-np.prod(probs)
    out=report_trials(choices<expected,expected)
    out.update({'gate_fault_probability':p,'mean_faulty_gates':float(active.sum(axis=1).mean()),
                'fallback_calls':d.fallback_calls-before,'seconds':time.perf_counter()-start,'seed':seed,
                'noise':'independent post-gate two-carrier Pauli uniformly sampled excluding identity; ideal separate-axis recovery and independently sampled decoder ties'})
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('out');p.add_argument('--shots',type=int,default=10000)
    a=p.parse_args(); n=a.shots
    if n<=0:raise ValueError('shots must be positive')
    rows=[]
    for q in (2,3,5,7,11,13):
        start=time.perf_counter(); d=MHC2Decoder(q)
        rec={'q':q,'validation':validate_code(d.code),'exact_x_audit':d.audit_x,'exact_z_audit':d.audit_z,
             'single_SUM_audit':verify_sum(d.code,d),'logical_information_bits_equivalent':16*log2(q),
             'physical_hilbert_dimension_log2':36*log2(q),'qubit_emulation_upper_bits':36*ceil(log2(q)),
             'physical_carriers':36,'logical_carriers':16,'data_only_rate':16/36,
             'exact_setup_seconds':time.perf_counter()-start,'same_physical_p':[],'same_normalized_entropy':[],
             'same_entropy_bits_per_carrier':[],'transversal_SUM_gate_stress':[]}
        if q in (2,3,5,13):
            for i,pp in enumerate((.02,.05,.08)):
                rec['same_physical_p'].append(data_trial(d,pp,n,460100+i))
            for i,basep in enumerate((.02,.05)):
                h=entropy_q(basep,2)
                result=data_trial(d,inverse_entropy_q(h,q),n,460200+i)
                result['qubit_reference_p']=basep
                rec['same_normalized_entropy'].append(result)
                # Absolute channel-entropy control: equal binary information lost
                # per physical carrier, unlike equal dimension-normalized entropy.
                result=data_trial(d,inverse_entropy_q(h/log2(q),q),n,460300+i)
                result['qubit_reference_p']=basep
                rec['same_entropy_bits_per_carrier'].append(result)
            for i,pp in enumerate((.005,.02)):
                rec['transversal_SUM_gate_stress'].append(gate_trial(d,pp,n,460400+i))
        rows.append(rec)
        print('q',q,'done',round(time.perf_counter()-start,3),flush=True)
    result={'method':'bounded L2 [[36,16,4]] prime-qudit MHC, exact minimum-distance catalogue w<=2; uncapped L2 level-wise fallback and uniform ties over distinct labels',
            'paper':'https://arxiv.org/abs/2610.11225','environment':{'python':platform.python_version(),'numpy':np.__version__},
            'per_condition_shots':n,'rows':rows,
            'axiom_r16_distance_selected_reference':{'data_qubits':64,'logical_qubits':12,'distance_x':8,'distance_z':8,'rate':12/64,
               'note':'Code parameters only from docs/AXIOM_R16_SPARSE_GEOMETRY_QEC.md. No direct error-rate comparison: its circuit/noise and k,n,d differ. No benchmark or production defaults changed.'},
            'limitations':['No level-3 LLMD or level-2/3 crossing; no threshold estimate.',
                'X-only memory model uses perfect preparation and readout; gate stress tests a single transversal SUM and ideal recovery.',
                'No measured hardware cost, leakage, amplitude damping, coherent gate/control errors, or noisy syndrome extraction.',
                'Higher local dimension changes information per carrier and noise entropy; equal p and equal entropy are different comparisons.',
                'No end-to-end logical gate verification under physical hardware noise. Not a replacement for existing 64-data-qubit code.']}
    target=Path(a.out);target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
