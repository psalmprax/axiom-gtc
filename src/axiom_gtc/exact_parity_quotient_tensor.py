"""Discover exact weighted parity constraints from local interference.

A two-bit tensor supported only on b=a XOR k fixes b uniquely. Substitute
it throughout the network, retaining the exact unary weight. Such a tensor
can be present initially or be discovered by contracting a small local
separator. In particular destructive interference may collapse a doubled
quantum path network to a much smaller exact quotient. No phase gate or
circuit family is recognized by name; admission uses exact coefficients.
"""
from collections import defaultdict
from hashlib import sha256
import json
from .exact_separator_tensor import (
    SeparatorTensorSimulator,Factor,SeparatorLimit,_truth,_restrict,_project,_product,
)
from .exact_frame_simulator import _ZERO,_ONE,_add


def _digest(factors):
    return sha256(json.dumps([[list(f.scope),f.values] for f in factors],
                             separators=(',',':')).encode()).hexdigest()


def _relation(f):
    if len(f.scope)!=2:return None
    v=f.values
    if v[1]==v[2]==_ZERO and (v[0]!=_ZERO or v[3]!=_ZERO):
        return 0,(v[0],v[3])
    if v[0]==v[3]==_ZERO and (v[2]!=_ZERO or v[1]!=_ZERO):
        return 1,(v[2],v[1])
    return None


def _local_sum(q,bucket,max_bits):
    union=tuple(sorted(set().union(*(f.scope for f in bucket))))
    if len(union)!=3 or q not in union:return None
    out=tuple(v for v in union if v!=q);pos={v:i for i,v in enumerate(union)}
    projections=[tuple(pos[v] for v in f.scope) for f in bucket]
    pivot=pos[q];low=(1<<pivot)-1;table=[]
    for a in range(4):
        word=(a&low)|((a&~low)<<1);total=_ZERO
        for b in (word,word|(1<<pivot)):
            val=_ONE
            for f,projection in zip(bucket,projections):
                val=_product(val,f.values[_project(b,projection)])
                if any(abs(x).bit_length()>max_bits for x in val):
                    return None
            total=_add(total,val)
        if any(abs(x).bit_length()>max_bits for x in total):return None
        table.append(total)
    return Factor(out,tuple(table))


class ParityQuotientTensorSimulator(SeparatorTensorSimulator):
    """Query-local exact interference quotient before bounded contraction."""
    def __init__(self,n,*,max_quotient_work=1_000_000,**limits):
        super().__init__(n,**limits)
        if type(max_quotient_work) is not int or not 1<=max_quotient_work<=100000000:
            raise ValueError('quotient work budget')
        self.max_quotient_work=max_quotient_work
        self._quotient_last=None

    def gate(self,op,*wires):
        super().gate(op,*wires);self._quotient_last=None
        return self

    def _evaluate(self,factors,fixed):
        active=list(_restrict(f,fixed) for f in factors)
        start_digest=_digest(active);start_vars=len(set().union(*(f.scope for f in active))) if active else 0
        history=[];work=0;reason='fixed point';failed=set()
        while active:
            by_var=defaultdict(list)
            for i,f in enumerate(active):
                for v in f.scope:by_var[v].append(i)
            chosen=None
            # First exploit explicit exact weighted parity tensors.
            for i,f in enumerate(active):
                rel=_relation(f)
                if rel is not None:chosen=(None,(i,),f,rel);break
            if chosen is None:
                # Discover a local interference identity at any 3-bit
                # separator, irrespective of how its factors originated.
                for q,ids in sorted(by_var.items()):
                    bucket=tuple(active[i] for i in ids)
                    if len(set().union(*(f.scope for f in bucket)))!=3:continue
                    key=(q,bucket)
                    if key in failed:continue
                    cost=8*len(bucket)
                    if work+cost>self.max_quotient_work:reason='work cap';break
                    work+=cost
                    f=_local_sum(q,bucket,self.max_coefficient_bits)
                    rel=None if f is None else _relation(f)
                    if rel is not None:chosen=(q,tuple(ids),f,rel);break
                    failed.add(key)
            if chosen is None:break
            q,ids,f,(flip,weights)=chosen;a,b=f.scope;remove=set(ids)
            affected=[i for i in by_var[b] if i not in remove]
            cost=sum(len(active[i].values) for i in affected)+2
            live=sum(len(x.values) for x in active)
            if work+cost>self.max_quotient_work:reason='work cap';break
            if live+cost>self.max_live_entries:reason='live cap';break
            work+=cost
            event={'contracted_var':q,'source_factor_indices':list(ids),
                   'source_bucket_sha256':_digest([active[i] for i in ids]),
                   'relation_scope':[a,b],'relation_table':f.values,
                   'keep_var':a,'substituted_var':b,'xor':flip,'unary_weights':weights,
                   'factors_before':len(active)}
            out=[]
            for i,x in enumerate(active):
                if i in remove:continue
                if b not in x.scope:out.append(x);continue
                lits=[(a,flip) if v==b else (v,0) for v in x.scope]
                out.append(_truth(lits,lambda *bits:x.values[sum(v<<j for j,v in enumerate(bits))]))
            out.append(Factor((a,),weights))
            event['factors_after']=len(out);history.append(event);active=out
            # Cache of failed local buckets is bounded by the work budget;
            # unchanged exact factor tuples safely retain failure information.
        value=super()._evaluate(active,{})
        end_vars=len(set().union(*(f.scope for f in active))) if active else 0
        cert={'restricted_input_sha256':start_digest,'fixed_variables':sorted(fixed.items()),
              'initial_variables':start_vars,'remaining_variables':end_vars,'quotient_events':history,
              'discovery_work':work,'stop_reason':reason,'residual_factor_sha256':_digest(active)}
        cert['sha256']=sha256(json.dumps(cert,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self._quotient_last=cert
        return value

    def quotient_certificate(self):
        return None if self._quotient_last is None else json.loads(json.dumps(self._quotient_last))

    def metrics(self):
        d=super().metrics()
        if self._quotient_last is not None:
            c=self._quotient_last
            d['quotient']={'initial_variables':c['initial_variables'],'remaining_variables':c['remaining_variables'],
                'events':len(c['quotient_events']),'discovery_work':c['discovery_work'],'stop_reason':c['stop_reason']}
        else:d['quotient']=None
        return d
