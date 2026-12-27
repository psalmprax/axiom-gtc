"""Public exact conserved-symmetry circuit queries with lazy fallback."""
import argparse,json
from pathlib import Path
from .exact_symmetry_gate_filter import ConservedSymmetrySimulator
from .exact_frame_simulator import _parse_mask,_pauli_query


def simulate_json(spec):
    if not isinstance(spec,dict) or set(spec)-{'n','gates','circuit','queries','backend','limits'}:raise ValueError('symmetry document')
    g=spec.get('gates',spec.get('circuit'))
    if 'gates' in spec and 'circuit' in spec and spec['gates']!=spec['circuit']:raise ValueError('conflicting circuits')
    s=ConservedSymmetrySimulator(spec['n'],backend=spec.get('backend','parity-quotient'),**spec.get('limits',{})).run(g)
    q=spec.get('queries',{});allowed={'basis_probabilities','amplitudes','paulis','marginals','samples','seed'}
    if not isinstance(q,dict) or set(q)-allowed:raise ValueError('query fields')
    for k in ('basis_probabilities','amplitudes','paulis','marginals'):
        if not isinstance(q.get(k,[]),list) or len(q.get(k,[]))>4096:raise ValueError('query budget')
    indexes=[_parse_mask(v) for v in q.get('basis_probabilities',[])]
    result={'schema':'axiom.vqc.conserved-symmetry/v1',
        'basis_probabilities':[{'index':y,'value':v.json()} for y,v in zip(indexes,s.basis_probabilities(indexes))],
        'amplitudes':[{'index':_parse_mask(y),'value':s.basis_amplitude(_parse_mask(y)).json()} for y in q.get('amplitudes',[])],
        'pauli_expectations':[],'marginal_probabilities':[]}
    for v in q.get('paulis',[]):
        x,z,p=_pauli_query(v,s.n);result['pauli_expectations'].append({'x':x,'z':z,'value':s.pauli_expectation(x,z,p).json()})
    for v in q.get('marginals',[]):
        if not isinstance(v,dict) or set(v)!={'wires','bits'}:raise ValueError('marginal query')
        result['marginal_probabilities'].append({**v,'value':s.marginal_probability(v['wires'],_parse_mask(v['bits'])).json()})
    if 'samples' in q:result['samples']=s.sample_z(q['samples'],seed=q.get('seed',0))
    result['certificate']=s.certificate();result['metrics']=s.metrics()
    return result

def main():
    p=argparse.ArgumentParser(description='Exact conserved Pauli symmetry and phase power queries')
    p.add_argument('document',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    out=json.dumps(simulate_json(json.loads(a.document.read_text())),indent=2)+'\n'
    if a.output:a.output.write_text(out)
    else:print(out,end='')
if __name__=='__main__':main()
