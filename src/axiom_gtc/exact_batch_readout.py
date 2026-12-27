"""Exact sparse affine readout: reuse one Clifford measurement chart.

No dense statevector, simulation of projection branches, or approximate
coefficient arithmetic. The chart retains only one term per active word.
The frame is projective, so outputs are probabilities, not absolute amplitudes.
"""
from pathlib import Path
import json
from .exact_frame_simulator import (
    ExactFrameSimulator, Pauli, Cyclo, CZERO, _ZERO, _add, _iphase, _mul,
    _conj, _parse_mask, _pauli_query,
)


class BatchFrameSimulator(ExactFrameSimulator):
    """Sparse Walsh-character probabilities, grouped by diagonal syndrome."""

    def __init__(self,n,**limits):
        super().__init__(n,**limits)
        self._chart=None
        self._chart_step=-1

    def _readout_chart(self):
        if self._chart_step==self.steps:return self._chart
        rows={}
        diagonals=[]
        for q,p in enumerate(self._z):
            mask=1<<q
            for k,(r,c) in sorted(rows.items(),reverse=True):
                if p.x>>k&1:p=p@r;mask^=c
            if p.x:rows[p.x.bit_length()-1]=(p,mask)
            else:
                if p.p%2:raise AssertionError('non-Hermitian diagonal')
                diagonals.append((p,mask))
        ordered=tuple(v for _,v in sorted(rows.items(),reverse=True))
        groups={}
        for b,a in self._state.items():
            syndrome=sum((p.phase_on(b)//2)<<j for j,(p,_) in enumerate(diagonals))
            w=b;phase=0;character=0
            for p,m in ordered:
                # The leading X coordinate vanishes after this reduction.
                if w>>(p.x.bit_length()-1)&1:
                    phase+=p.phase_on(w)
                    w^=p.x
                    character^=m
            if syndrome not in groups:groups[syndrome]=(w,[])
            canonical,terms=groups[syndrome]
            if canonical!=w:raise AssertionError('syndrome does not label X coset')
            terms.append((character,_iphase(a,phase)))
        self._chart=(tuple(m for _,m in diagonals),len(ordered),groups,2*self._exp)
        self._chart_step=self.steps
        return self._chart

    def readout_metrics(self):
        d,r,g,e=self._readout_chart()
        return {'translation_rank':r,'diagonal_constraints':len(d),
                'active_cosets':len(g),'stored_terms':sum(len(v[1]) for v in g.values()),
                'max_coset_terms':max((len(v[1]) for v in g.values()),default=0),
                'denominator_exponent_before_normalization':e+r}

    def basis_probabilities(self,indices):
        # Validate before building a chart; cap both allocation and work.
        if not isinstance(indices,(tuple,list)) or len(indices)>4096:
            raise ValueError('basis query budget')
        if any(type(y) is not int or not 0<=y<1<<self.n for y in indices):
            raise ValueError('basis index')
        d,r,g,e=self._readout_chart()
        out=[];memo={}
        for y in indices:
            if y not in memo:
                syndrome=sum(((m&y).bit_count()&1)<<j for j,m in enumerate(d))
                terms=g.get(syndrome)
                if terms is None:memo[y]=CZERO
                else:
                    a=b=c=f=0
                    for m,(x,z,t,u) in terms[1]:
                        if (m&y).bit_count()&1:a-=x;b-=z;c-=t;f-=u
                        else:a+=x;b+=z;c+=t;f+=u
                    v=(a,b,c,f)
                    memo[y]=Cyclo(_mul(_conj(v),v),e+r)
            out.append(memo[y])
        return out

    def basis_probability(self,index):
        return self.basis_probabilities([index])[0]


def simulate_json(spec):
    """JSON query format compatible with earlier projective-frame CLIs."""
    if not isinstance(spec,dict) or set(spec)-{'n','gates','circuit','queries','backend','limits'}:raise ValueError('circuit document')
    n=spec['n'];gates=spec.get('circuit',spec.get('gates'))
    if 'circuit' in spec and 'gates' in spec and spec['gates']!=spec['circuit']:raise ValueError('conflicting circuits')
    if not isinstance(gates,list) or len(gates)>100000:raise ValueError('circuit list')
    if spec.get('backend','batch')!='batch':raise ValueError('batch backend')
    limits=spec.get('limits',{})
    if not isinstance(limits,dict) or set(limits)-{'max_support','max_steps','max_coefficient_bits'}:raise ValueError('resource fields')
    s=BatchFrameSimulator(n,**limits)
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
    result={'schema':'axiom.vqc.batch-frame/v1','backend':'batch','n':n,
            'semantics':'exact projective state observables; absolute amplitudes/global phase not exposed',
            'norm_squared':s.norm_squared().json(),'metrics':s.metrics(),'readout':s.readout_metrics(),
            'basis_probabilities':[{'index':y,'value':v.json()} for y,v in zip(indexes,s.basis_probabilities(indexes))],
            'pauli_expectations':[]}
    for q in paulis:
        x,z,p=_pauli_query(q,n);result['pauli_expectations'].append({'x':x,'z':z,'p':(x&z).bit_count()&3 if p is None else p,
            'value':s.pauli_expectation(x,z,p).json()})
    if 'samples' in queries:
        result['samples']=s.sample_z(queries['samples'],seed=queries.get('seed',0))
        result['sampling_semantics']='seeded pseudorandom draws; exact algebraic probability boundaries, finite frequency is statistical'
    return result


def main():
    import argparse
    p=argparse.ArgumentParser(description='Bounded exact sparse affine quantum probability queries')
    p.add_argument('circuit',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args();result=simulate_json(json.loads(a.circuit.read_text()))
    out=json.dumps(result,indent=2)+'\n'
    if a.output:a.output.write_text(out)
    else:print(out,end='')


if __name__=='__main__':main()
