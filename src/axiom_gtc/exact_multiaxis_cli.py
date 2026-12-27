"""Public bounded JSON runner for the R5 discoverable-coordinate backends."""
import argparse
import json
from pathlib import Path
from .exact_dormant_chart import DormantChartSimulator
from .exact_multiaxis_chart import MultiaxisChartSimulator
from .exact_nonlinear_chart import NonlinearChartSimulator
from .exact_frame_simulator import _parse_mask,_pauli_query


def simulate_json(spec):
    if not isinstance(spec,dict) or set(spec)-{'n','gates','circuit','queries','backend','limits'}:raise ValueError('circuit document')
    n=spec['n'];gates=spec.get('circuit',spec.get('gates'))
    if 'circuit' in spec and 'gates' in spec and spec['gates']!=spec['circuit']:raise ValueError('conflicting circuits')
    if not isinstance(gates,list) or len(gates)>100000:raise ValueError('circuit list')
    backend=spec.get('backend','multiaxis')
    classes={'dormant':DormantChartSimulator,'multiaxis':MultiaxisChartSimulator,'nonlinear':NonlinearChartSimulator}
    if backend not in classes:raise ValueError('backend')
    valid={'max_support','max_steps','max_coefficient_bits','max_total_support','max_chart_terms','max_readout_component','max_readout_table'}
    if backend in ('multiaxis','nonlinear'):valid|={'max_localization_rows','max_localized_sample_entries'}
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
    if not isinstance(queries,dict) or set(queries)-{'basis_probabilities','paulis','samples','seed'}:raise ValueError('unknown query fields')
    probs=queries.get('basis_probabilities',[]);paulis=queries.get('paulis',[])
    if not isinstance(probs,list) or len(probs)>4096 or not isinstance(paulis,list) or len(paulis)>4096:raise ValueError('query budget')
    indexes=[_parse_mask(v) for v in probs]
    values=s.basis_probabilities(indexes)
    result={'schema':'axiom.vqc.multiaxis/v1','backend':backend,'n':n,
            'semantics':'exact projective state observables; absolute amplitudes/global phase not exposed',
            'norm_squared':s.norm_squared().json(),'metrics':s.metrics(),
            'dormant_certificates':s.chart_certificates(),
            'basis_probabilities':[{'index':y,'value':v.json()} for y,v in zip(indexes,values)],
            'pauli_expectations':[]}
    if backend in ('multiaxis','nonlinear'):
        result['localization']=s.localization_metrics()
        result['localization_certificate']=s.localization_certificate()
    else:result['readout']=s.batch_readout_metrics()
    if backend=='nonlinear':result['nonlinear_certificates']=s.nonlinear_certificates()
    for q in paulis:
        x,z,p=_pauli_query(q,n);result['pauli_expectations'].append({'x':x,'z':z,'p':(x&z).bit_count()&3 if p is None else p,
            'value':s.pauli_expectation(x,z,p).json()})
    if 'samples' in queries:
        result['samples']=s.sample_z(queries['samples'],seed=queries.get('seed',0))
        result['sampling_semantics']='seeded pseudorandom draws; exact algebraic probability boundaries, finite frequency is statistical'
    return result


def main():
    p=argparse.ArgumentParser(description='Bounded exact R5 discoverable-coordinate simulator')
    p.add_argument('circuit',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args();out=json.dumps(simulate_json(json.loads(a.circuit.read_text())),indent=2)+'\n'
    if a.output:a.output.write_text(out)
    else:print(out,end='')


if __name__=='__main__':main()
