"""Exact bounded connected-component readout for factored Clifford frames.

The bipartite graph of inverse-Z observables versus frame-factor masks splits
a complete computational measurement into independent components. On small
components (explicit width/table caps), a Walsh transform of all commuting
Pauli-product expectations yields the exact joint outcome table. No numerical
threshold, ignored weak interaction, or approximate truncation enters. Large
connected components fall back to the existing exact sequential projection.
"""
import json
from pathlib import Path
from random import Random

from .exact_frame_simulator import (
    FactoredFrameSimulator,Pauli,Cyclo,CONE,CZERO,_norm,_pauli_inner,_iphase,
    _parse_mask,_pauli_query,
)


class ComponentFrameSimulator(FactoredFrameSimulator):
    """Adds exact connected measurement components; same circuit semantics."""
    def __init__(self,n,*,max_readout_component=8,max_readout_table=4096,**kwargs):
        super().__init__(n,**kwargs)
        if type(max_readout_component) is not int or not 1<=max_readout_component<=12 or type(max_readout_table) is not int or not 2<=max_readout_table<=65536:
            raise ValueError('readout table budget')
        self.max_readout_component=max_readout_component;self.max_readout_table=max_readout_table
        self._cached_readout=None;self._cached_readout_step=-1

    def _local_components(self):
        masks=tuple(self._factors);parent=list(range(len(masks)))
        def root(i):
            while parent[i]!=i:
                parent[i]=parent[parent[i]];i=parent[i]
            return i
        support=[]
        for p in self._z:
            factors=[i for i,m in enumerate(masks) if (p.x|p.z)&m]
            if not factors:raise AssertionError('identity inverse Z')
            a=root(factors[0])
            for i in factors[1:]:
                b=root(i);parent[b]=a
            support.append(factors)
        groups={}
        for q,ids in enumerate(support):
            groups.setdefault(root(ids[0]),{'rows':[],'masks':[]})['rows'].append(q)
        for i,m in enumerate(masks):
            groups.setdefault(root(i),{'rows':[],'masks':[]})['masks'].append(m)
        parts=tuple((tuple(p['rows']),tuple(p['masks'])) for p in groups.values())
        if sum(len(r) for r,_ in parts)!=self.n:raise AssertionError('readout graph partition')
        return parts

    def _component_expect(self,p,masks):
        phase=p.p;v=CONE
        for mask in masks:
            a,e=self._factors[mask];x,z=p.x&mask,p.z&mask
            if x|z:
                k=(x&z).bit_count()&3
                v=v*_pauli_inner(a,e,Pauli(x,z,k));phase-=k
            else:v=v*_norm(a,e)
            if v==CZERO:return CZERO
        return Cyclo(_iphase(v.coeffs,phase),v.exp)

    def component_tables(self):
        """Return exact immutable (physical rows, probabilities) or None cap.

        Cached for the exact gate step. Gate mutations increment steps only
        after successful execution, so rejected circuits do not stale cache.
        """
        if self._cached_readout_step==self.steps:return self._cached_readout
        parts=self._local_components()
        widths=[len(rows) for rows,_ in parts]
        if max(widths,default=0)>self.max_readout_component or sum(1<<k for k in widths)>self.max_readout_table:
            self._cached_readout=None;self._cached_readout_step=self.steps;return None
        tables=[]
        for rows,masks in parts:
            k=len(rows);product=[Pauli(0,0)];values=[self._component_expect(product[0],masks)]
            for j in range(1,1<<k):
                bit=j&-j;q=rows[bit.bit_length()-1]
                p=product[j^bit]@self._z[q]
                product.append(p);values.append(self._component_expect(p,masks))
            # Walsh-Hadamard on sign characters (-1)^(b·s).
            stride=1
            while stride<len(values):
                for i in range(0,len(values),2*stride):
                    for j in range(i,i+stride):
                        a,b=values[j],values[j+stride];values[j],values[j+stride]=a+b,a-b
                stride*=2
            table=tuple(v.dyadic(k) for v in values)
            norm=self._component_expect(Pauli(0,0),masks)
            if any(v.real_sign()<0 for v in table) or sum(table,CZERO)!=norm:
                raise ArithmeticError('component probabilities do not sum exactly')
            if norm!=CONE:raise ArithmeticError('public component norm')
            tables.append((rows,table))
        self._cached_readout=tuple(tables);self._cached_readout_step=self.steps
        return self._cached_readout

    def readout_metrics(self):
        # No table computation needed just to report decomposition.
        parts=self._local_components();widths=[len(rows) for rows,_ in parts]
        return {'component_count':len(widths),'max_measurement_component':max(widths,default=0),
                'admission':max(widths,default=0)<=self.max_readout_component and sum(1<<k for k in widths)<=self.max_readout_table,
                'predicted_table_entries':sum(1<<k for k in widths)}

    def basis_probability(self,index):
        if type(index) is not int or not 0<=index<1<<self.n:raise ValueError('basis index')
        p=self._pure_probability(index)
        if p is not None:return p
        tables=self.component_tables()
        if tables is None:return super().basis_probability(index)
        v=CONE
        for rows,table in tables:
            b=sum(((index>>q)&1)<<i for i,q in enumerate(rows));v=v*table[b]
            if v==CZERO:break
        return v

    def _distribution_sampler(self,table):
        # Uniform dyadic branches: all support words equal and count a power
        # of two. This includes GHZ/Bell local parity; choose packed bits.
        supported=[i for i,v in enumerate(table) if v!=CZERO]
        if not supported:raise ArithmeticError('zero-probability component')
        if (len(supported)&(len(supported)-1))==0 and all(table[i]==table[supported[0]] for i in supported):
            bits=(len(supported)-1).bit_length()
            return lambda rng:supported[rng.getrandbits(bits)]
        # Binary tree of exact prefix probabilities. Shared cache amortizes
        # repeated shots without stochastic approximation.
        tree={};n=len(table)
        def walk(a,b):
            if b-a==1:return table[a]
            m=(a+b)//2;l,r=walk(a,m),walk(m,b);tree[(a,b)]=(l,l+r)
            return l+r
        walk(0,n)
        def choose(rng):
            a,b=0,n
            while b-a>1:
                l,t=tree[(a,b)];m=(a+b)//2
                if self._choose_plus(l,t,rng):b=m
                else:a=m
            return a
        return choose

    def sample_z(self,count,*,seed=0):
        if type(count) is not int or not 1<=count<=10000 or type(seed) is not int or seed<0:raise ValueError('sampling domain')
        rng=Random(seed);pure=self._pure_samples(count,rng)
        if pure is not None:return pure
        tables=self.component_tables()
        if tables is None:return super().sample_z(count,seed=seed)
        # Preserve faster singletons direct branch including packed fair bits.
        if all(len(q)==1 for q,_ in tables):return super().sample_z(count,seed=seed)
        plans=[(rows,self._distribution_sampler(table)) for rows,table in tables]
        out=[]
        for _ in range(count):
            v=0
            for rows,draw in plans:
                local=draw(rng)
                while local:
                    b=local&-local;v|=1<<rows[b.bit_length()-1];local^=b
            out.append(v)
        return out


def simulate_json(spec):
    """User-facing exact component backend, same query semantics as frame."""
    if not isinstance(spec,dict) or set(spec)-{'n','gates','circuit','queries','backend','limits'}:raise ValueError('circuit document')
    n=spec['n'];gates=spec.get('circuit',spec.get('gates'))
    if 'circuit' in spec and 'gates' in spec and spec['circuit']!=spec['gates']:raise ValueError('conflicting circuits')
    if not isinstance(gates,list) or len(gates)>100000:raise ValueError('circuit list')
    if spec.get('backend','components')!='components':raise ValueError('component backend')
    limits=spec.get('limits',{})
    valid={'max_support','max_steps','max_coefficient_bits','max_total_support','max_readout_component','max_readout_table'}
    if not isinstance(limits,dict) or set(limits)-valid:raise ValueError('resource fields')
    s=ComponentFrameSimulator(n,**limits)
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
    result={'schema':'axiom.vqc.component-frame/v1','backend':'components','n':n,'semantics':'exact projective state observables; absolute amplitudes/global phase not exposed',
            'norm_squared':s.norm_squared().json(),'metrics':s.metrics(),'readout':s.readout_metrics(),
            'basis_probabilities':[],'pauli_expectations':[]}
    for v in probs:
        i=_parse_mask(v);result['basis_probabilities'].append({'index':i,'value':s.basis_probability(i).json()})
    for q in paulis:
        x,z,p=_pauli_query(q,n);result['pauli_expectations'].append({'x':x,'z':z,'p':(x&z).bit_count()&3 if p is None else p,
            'value':s.pauli_expectation(x,z,p).json()})
    if 'samples' in queries:
        result['samples']=s.sample_z(queries['samples'],seed=queries.get('seed',0))
        result['sampling_semantics']='seeded pseudorandom draws; exact algebraic probability boundaries, finite frequency is statistical'
    return result


def main():
    import argparse
    p=argparse.ArgumentParser(description='Bounded exact connected-component quantum readout')
    p.add_argument('input',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.input.stat().st_size>16_000_000:p.error('input byte budget')
    try:r=simulate_json(json.loads(args.input.read_text()))
    except (ValueError,TypeError,KeyError,ArithmeticError,RuntimeError) as e:
        p.exit(2,f'Rejected exact simulation: {e}\n')
    payload=json.dumps(r,indent=2)+'\n'
    if args.output is None:print(payload,end='')
    else:args.output.write_text(payload)


if __name__=='__main__':main()
