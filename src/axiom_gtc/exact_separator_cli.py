"""Public JSON runner for exact connected-circuit separator contraction."""
import argparse
import json
from pathlib import Path
from .exact_separator_tensor import SeparatorTensorSimulator
from .exact_parity_quotient_tensor import ParityQuotientTensorSimulator
from .exact_frame_simulator import _parse_mask,_pauli_query


def simulate_json(spec):
    if not isinstance(spec,dict) or set(spec)-{'n','gates','circuit','queries','backend','limits'}:raise ValueError('circuit document')
    n=spec['n'];gates=spec.get('circuit',spec.get('gates'))
    if 'circuit' in spec and 'gates' in spec and spec['gates']!=spec['circuit']:raise ValueError('conflicting circuits')
    if not isinstance(gates,list) or len(gates)>100000:raise ValueError('circuit list')
    backend=spec.get('backend','separator')
    classes={'separator':SeparatorTensorSimulator,'parity-quotient':ParityQuotientTensorSimulator}
    if backend not in classes:raise ValueError('backend')
    valid={'max_table_entries','max_live_entries','max_work','max_coefficient_bits','max_steps','max_variables','max_plans','max_sample_queries'}
    if backend=='parity-quotient':valid.add('max_quotient_work')
    limits=spec.get('limits',{})
    if not isinstance(limits,dict) or set(limits)-valid:raise ValueError('resource fields')
    s=classes[backend](n,**limits)
    for gate in gates:
        if not isinstance(gate,list) or not gate:raise ValueError('gate row')
        if gate[0]=='RZ8':
            if len(gate)!=3 or type(gate[2]) is not int or not -4096<=gate[2]<=4096:raise ValueError('RZ8 phase')
            q=gate[1];k=gate[2]%8
            if type(q) is not int or not 0<=q<n:raise ValueError('RZ8 wire')
            for _ in range(8-k if k>4 else k):s.gate('TDG' if k>4 else 'T',q)
        else:s.gate(*gate)
    queries=spec.get('queries',{})
    allowed={'basis_probabilities','amplitudes','paulis','marginals','samples','seed'}
    if not isinstance(queries,dict) or set(queries)-allowed:raise ValueError('unknown query fields')
    probs=queries.get('basis_probabilities',[]);amps=queries.get('amplitudes',[]);paulis=queries.get('paulis',[]);marginals=queries.get('marginals',[])
    if any(not isinstance(q,list) or len(q)>4096 for q in (probs,amps,paulis,marginals)):raise ValueError('query budget')
    indexes=[_parse_mask(v) for v in probs]
    values=s.basis_probabilities(indexes)
    result={'schema':'axiom.vqc.separator/v1','backend':backend,'n':n,
            'semantics':'exact cyclotomic computational amplitudes, probabilities and Hermitian observables; RZ8 is projective phase P(k*pi/4)',
            'norm_squared_unitary_invariant':s.norm_squared().json(),
            'basis_probabilities':[{'index':y,'value':v.json()} for y,v in zip(indexes,values)],
            'amplitudes':[{'index':_parse_mask(y),'value':s.basis_amplitude(_parse_mask(y)).json()} for y in amps],
            'pauli_expectations':[],'marginal_probabilities':[]}
    for q in paulis:
        x,z,p=_pauli_query(q,n);result['pauli_expectations'].append({'x':x,'z':z,'p':(x&z).bit_count()&3 if p is None else p,
            'value':s.pauli_expectation(x,z,p).json()})
    for q in marginals:
        if not isinstance(q,dict) or set(q)!={'wires','bits'}:raise ValueError('marginal document')
        result['marginal_probabilities'].append({**q,'value':s.marginal_probability(q['wires'],_parse_mask(q['bits'])).json()})
    if 'samples' in queries:
        result['samples']=s.sample_z(queries['samples'],seed=queries.get('seed',0))
        result['sampling_semantics']='seeded pseudorandom draws; exact algebraic probability boundaries, finite frequency is statistical'
    result['metrics']=s.metrics();result['last_plan_certificate']=s.plan_certificate()
    if backend=='parity-quotient':result['last_quotient_certificate']=s.quotient_certificate()
    return result


def main():
    p=argparse.ArgumentParser(description='Bounded exact separator tensor simulator')
    p.add_argument('circuit',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args();out=json.dumps(simulate_json(json.loads(a.circuit.read_text())),indent=2)+'\n'
    if a.output:a.output.write_text(out)
    else:print(out,end='')


if __name__=='__main__':main()
