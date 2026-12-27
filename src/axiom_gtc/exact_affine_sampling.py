"""Exact bounded sampler on sparse Clifford-frame affine measurement fibers.

A diagonal syndrome fixes an output affine subspace. Only the independent
relative Walsh characters within its active sparse coset need enumeration.
All remaining output directions are exactly uniform, so can be sampled as
packed pseudorandom free bits. Resource refusals fall back to the original
exact sequential sampler; no state approximation or ignored phase.
"""
from random import Random
from .exact_batch_readout import BatchFrameSimulator
from .exact_component_readout import ComponentFrameSimulator
from .exact_frame_simulator import Cyclo,CZERO,CONE,_ZERO,_add,_neg,_mul,_conj


def _insert_or_express(mask,basis,next_index):
    """Echelon row reduction tracking original input-row coefficients."""
    v=mask;combo=0
    for q,(r,c) in sorted(basis.items(),reverse=True):
        if v>>q&1:v^=r;combo^=c
    if not v:return combo,False
    combo^=1<<next_index
    basis[v.bit_length()-1]=(v,combo)
    return 1<<next_index,True


class AffineSampleFrameSimulator(BatchFrameSimulator):
    def __init__(self,n,*,max_sample_entries=65536,max_sample_rows=65536,**limits):
        super().__init__(n,**limits)
        if any(type(x) is not int or not 1<=x<=1000000 for x in (max_sample_entries,max_sample_rows)):
            raise ValueError('sample chart budget')
        self.max_sample_entries=max_sample_entries;self.max_sample_rows=max_sample_rows
        self._sample_chart=None;self._sample_chart_step=-1;self._sample_metrics=None

    def _prepare_sampler(self):
        if self._sample_chart_step==self.steps:return self._sample_chart
        d,r,groups,e=self._readout_chart()
        basis={}
        for i,m in enumerate(d):
            _,added=_insert_or_express(m,basis,i)
            if not added:raise AssertionError('dependent diagonal constraint')
        count=total_rows=0;plans=[];n_diag=len(d)
        # Preflight all local rank/entry bounds before allocating any table.
        for syndrome,(_,terms) in groups.items():
            b=basis.copy();n_extra=0;encoded=[];anchor=terms[0][0]
            for m,coeff in terms:
                comb,added=_insert_or_express(m^anchor,b,n_diag+n_extra)
                if added:n_extra+=1
                sign=(comb&syndrome).bit_count()&1
                encoded.append((comb>>n_diag,_neg(coeff) if sign else coeff))
            count+=1<<n_extra;total_rows+=len(b)
            if count>self.max_sample_entries or total_rows>self.max_sample_rows:
                self._sample_chart=None;self._sample_metrics={'admission':False,'reason':'affine chart cap',
                    'predicted_entries_lower_bound':count,'predicted_rows_lower_bound':total_rows}
                self._sample_chart_step=self.steps;return None
            plans.append((syndrome,n_extra,b,encoded))
        samplers=[];weights=[]
        for syndrome,n_extra,b,encoded in plans:
            v=[_ZERO]*(1<<n_extra)
            for i,a in encoded:v[i]=_add(v[i],a)
            stride=1
            while stride<len(v):
                for i in range(0,len(v),2*stride):
                    for j in range(i,i+stride):
                        a,c=v[j],v[j+stride];v[j],v[j+stride]=_add(a,c),_add(a,_neg(c))
                stride*=2
            table=tuple(Cyclo(_mul(_conj(a),a),e+n_extra) for a in v)
            w=sum(table,CZERO)
            # Distinct sparse input words have orthogonal characters within
            # each coset, so Parseval yields the original exact sector mass.
            expected=sum((Cyclo(_mul(_conj(a),a),e) for _,a in encoded),CZERO)
            if w!=expected or any(p.real_sign()<0 for p in table):raise ArithmeticError('affine chart mass')
            weights.append(w)
            free=((1<<self.n)-1)^sum(1<<q for q in b)
            samplers.append((syndrome,tuple(sorted(b.items())),free,ComponentFrameSimulator._distribution_sampler(self,table)))
        if sum(weights,CZERO)!=CONE:raise ArithmeticError('affine total mass')
        # General syndrome count need not be a power of two: pad zero leaves
        # for the exact balanced-tree chooser.
        weights+= [CZERO]*((1<<(len(weights)-1).bit_length())-len(weights))
        choose=ComponentFrameSimulator._distribution_sampler(self,tuple(weights))
        self._sample_chart=(n_diag,choose,tuple(samplers))
        self._sample_metrics={'admission':True,'syndrome_count':len(plans),'table_entries':count,
            'constraint_rows':total_rows,'max_relative_character_rank':max((p[1] for p in plans),default=0)}
        self._sample_chart_step=self.steps
        return self._sample_chart

    def sampling_metrics(self):
        self._prepare_sampler()
        return dict(self._sample_metrics)

    def sample_z(self,count,*,seed=0):
        if type(count) is not int or not 1<=count<=10000 or type(seed) is not int or seed<0:
            raise ValueError('sampling domain')
        prepared=self._prepare_sampler()
        if prepared is None:return super().sample_z(count,seed=seed)
        nd,choose,groups=prepared;rng=Random(seed);out=[]
        for _ in range(count):
            syndrome,rows,free,draw=groups[choose(rng)]
            rhs=syndrome|(draw(rng)<<nd)
            word=rng.getrandbits(self.n)&free
            for q,(m,c) in rows:
                bit=((c&rhs).bit_count()+(m&word).bit_count())&1
                word|=bit<<q
            out.append(word)
        return out
