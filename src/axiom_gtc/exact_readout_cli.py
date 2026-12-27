"""Public JSON runner for the opt-in R4 exact readout family."""
import argparse
import json
from pathlib import Path
from .exact_batch_readout import BatchFrameSimulator
from .exact_factored_batch_readout import FactoredBatchFrameSimulator
from .exact_affine_sampling import AffineSampleFrameSimulator
from .exact_frame_simulator import _parse_mask,_pauli_query


def simulate_json(spec):
    if not isinstance(spec,dict) or set(spec)-{'n','gates','circuit','queries','backend','limits'}:raise ValueError('circuit document')
    n=spec['n'];gates=spec.get('circuit',spec.get('gates'))
    if 'circuit' in spec and 'gates' in spec and spec['gates']!=spec['circuit']:raise ValueError('conflicting circuits')
    if not isinstance(gates,list) or len(gates)>100000:raise ValueError('circuit list')
    backend=spec.get('backend','batch')
    backends={'batch':(BatchFrameSimulator,set()),'factored-batch':(FactoredBatchFrameSimulator,
        {'max_total_support','max_chart_terms','max_readout_component','max_readout_table'}),
        'affine-sample':(AffineSampleFrameSimulator,{'max_sample_entries','max_sample_rows'})}
    if backend not in backends:raise ValueError('backend')
    cls,extra=backends[backend];limits=spec.get('limits',{})
    if not isinstance(limits,dict) or set(limits)-({'max_support','max_steps','max_coefficient_bits'}|extra):raise ValueError('resource fields')
    s=cls(n,**limits)
    for gate in gates:
        if not isinstance(gate,list) or not gate:raise ValueError('gate row')
        if gate[0]=='RZ8':
            if len(gate)!=3 or type(gate[2]) is not int or not -4096<=gate[2]<=4096:raise ValueError('RZ8 phase')
            q=gate[1];k=gate[2]%8
            if type(q) is not int or not 0<=q<n:raise ValueError('RZ8 wire')
            for _ in range(8-k if k>4 else k):s.gate('TDG' if k>4 else 'T',q)
        else:s.gate(*gate)
    queries=spec.get('queries',{})
    if not isinstance(queries,dict) or set(queries)-{'basis_probabilities','paulis','samples','seed'}:raise ValueError('unknown query fields')
    probs=queries.get('basis_probabilities',[]);paulis=queries.get('paulis',[])
    if not isinstance(probs,list) or len(probs)>4096 or not isinstance(paulis,list) or len(paulis)>4096:raise ValueError('query budget')
    indexes=[_parse_mask(v) for v in probs]
    values=s.basis_probabilities(indexes)
    result={'schema':'axiom.vqc.readout-family/v1','backend':backend,'n':n,
            'semantics':'exact projective state observables; absolute amplitudes/global phase not exposed',
            'norm_squared':s.norm_squared().json(),'metrics':s.metrics(),
            'readout':s.batch_readout_metrics() if backend=='factored-batch' else s.readout_metrics(),
            'basis_probabilities':[{'index':y,'value':v.json()} for y,v in zip(indexes,values)],
            'pauli_expectations':[]}
    for q in paulis:
        x,z,p=_pauli_query(q,n);result['pauli_expectations'].append({'x':x,'z':z,'p':(x&z).bit_count()&3 if p is None else p,
            'value':s.pauli_expectation(x,z,p).json()})
    if 'samples' in queries:
        result['samples']=s.sample_z(queries['samples'],seed=queries.get('seed',0))
        result['sampling_semantics']='seeded pseudorandom draws; exact algebraic probability boundaries, finite frequency is statistical'
        if backend=='affine-sample':result['sampling_chart']=s.sampling_metrics()
    return result


def main():
    p=argparse.ArgumentParser(description='Bounded exact R4 quantum readout family')
    p.add_argument('circuit',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args();out=json.dumps(simulate_json(json.loads(a.circuit.read_text())),indent=2)+'\n'
    if a.output:a.output.write_text(out)
    else:print(out,end='')


if __name__=='__main__':main()
