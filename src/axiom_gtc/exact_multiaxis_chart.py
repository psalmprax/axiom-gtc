"""Discover equivalent local generators of a complete commuting measurement.

A connected graph of displayed inverse-Z rows can hide a separable
measurement algebra. For each existing state factor, compute the local
symplectic orthogonal nullspace to those rows; maximal isotropy implies
every resulting Pauli is in their span. Independently recover the original
generator combination using inverse-X dual rows and bind its exact sign.
If the localized generators span all n measurement directions, a reversible
output parity chart turns independent factor measurements into physical
basis labels. Otherwise the previous exact backend remains in force.
"""
from random import Random
from .exact_dormant_chart import DormantChartSimulator
from .exact_affine_sampling import AffineSampleFrameSimulator
from .exact_frame_simulator import Pauli,CONE,CZERO


def _local_nullspace(rows,mask,n):
    """Kernel in local X/Z coordinates; columns retain global bit position."""
    pivots={}
    for p in rows:
        v=(p.z&mask)|((p.x&mask)<<n)
        for k,r in sorted(pivots.items(),reverse=True):
            if v>>k&1:v^=r
        if v:pivots[v.bit_length()-1]=v
    free=(mask|(mask<<n))^sum(1<<k for k in pivots)
    ordered=tuple(sorted(pivots.items()))
    out=[]
    while free:
        bit=free&-free;free^=bit;v=bit
        for k,r in ordered:
            if (r&v).bit_count()&1:v|=1<<k
        out.append(Pauli(v&mask,(v>>n)&mask))
    return out


def _echelon(masks):
    basis={}
    for i,mask in enumerate(masks):
        v=mask;track=1<<i
        for k,(r,c) in sorted(basis.items(),reverse=True):
            if v>>k&1:v^=r;track^=c
        if not v:raise AssertionError('dependent measurement combinations')
        basis[v.bit_length()-1]=(v,track)
    return tuple(sorted(basis.items()))


def _decode(rhs,rows):
    word=0
    for q,(m,c) in rows:
        word|=(((c&rhs).bit_count()+(m&word).bit_count())&1)<<q
    return word


class MultiaxisChartSimulator(DormantChartSimulator):
    """Adaptive state chart plus independently certified readout parity chart."""
    def __init__(self,n,*,max_localization_rows=65536,max_localized_sample_entries=65536,**limits):
        super().__init__(n,**limits)
        if any(type(v) is not int or not 1<=v<=1000000 for v in (max_localization_rows,max_localized_sample_entries)):
            raise ValueError('localization row budget')
        self.max_localization_rows=max_localization_rows
        self.max_localized_sample_entries=max_localized_sample_entries
        self._localized_step=-1;self._localized=None
        self._localization_metrics=None;self._localization_cert=None

    def _prepare_localized(self):
        if self._localized_step==self.steps:return self._localized
        # Work preflight: one restricted linear system per state factor.
        # If the chart exceeds this cap, leave the prior exact route intact.
        count=len(self._factors)*self.n
        ranks=[];groups=[];all_combs=[]
        metrics={'factor_count':len(self._factors),'restricted_rows':count}
        if count>self.max_localization_rows:
            metrics.update(admission=False,reason='row cap',localized_rank=None)
            self._localized=None;self._localization_metrics=metrics
            self._localization_cert=None;self._localized_step=self.steps
            return None
        for mask,(state,e) in self._factors.items():
            local=[];combos=[]
            vectors=_local_nullspace(self._z,mask,self.n)
            if len(vectors)>mask.bit_count():raise AssertionError('nonisotropic local span')
            for v in vectors:
                comb=sum(v.anticommutes(x)<<j for j,x in enumerate(self._x))
                p=self.inverse_pauli(0,comb)
                if (p.x,p.z)!=(v.x,v.z) or not p.hermitian() or (p.x|p.z)&~mask:
                    raise AssertionError('localized generator certificate')
                local.append(p);combos.append(comb)
            ranks.append(len(local));groups.append((mask,state,e,local,combos));all_combs.extend(combos)
        rank=len(all_combs)
        # Each local basis is independent, and support masks disjoint.
        rows=_echelon(all_combs)
        metrics.update(localized_rank=rank,required_rank=self.n,admission=rank==self.n,
                       reason='complete' if rank==self.n else 'incomplete',local_ranks=ranks)
        self._localization_metrics=metrics;self._localized_step=self.steps
        if rank!=self.n:
            self._localized=None;self._localization_cert=None
            return None
        charts=[];cert=[]
        for mask,state,e,local,combos in groups:
            k=mask.bit_count()
            if len(local)!=k:raise AssertionError('incomplete local factor')
            # Each original factor is already bounded, no Cartesian merge.
            kernel=AffineSampleFrameSimulator(k,max_support=self.max_support,
                max_coefficient_bits=self.max_coefficient_bits,
                max_sample_entries=max(1,self.max_localized_sample_entries//len(groups)),
                max_sample_rows=max(1,self.max_localization_rows//len(groups)))
            kernel._state=state;kernel._exp=e;kernel._z=local
            kernel._readout_chart()
            charts.append((tuple(combos),kernel))
            cert.append({'factor_mask':mask,'measurement_combinations':combos,
                         'localized_paulis':[[p.x,p.z,p.p] for p in local]})
        self._localized=(tuple(charts),rows)
        self._localization_cert=tuple(cert)
        return self._localized

    def localization_metrics(self):
        self._prepare_localized()
        return {**self._localization_metrics,
                **({"local_ranks":list(self._localization_metrics["local_ranks"])} if "local_ranks" in self._localization_metrics else {})}

    def localization_certificate(self):
        import json
        self._prepare_localized()
        return json.loads(json.dumps(self._localization_cert))

    def basis_probabilities(self,indices):
        if not isinstance(indices,(tuple,list)) or len(indices)>4096:raise ValueError('basis query budget')
        if any(type(y) is not int or not 0<=y<1<<self.n for y in indices):raise ValueError('basis index')
        if not indices:return []
        prepared=self._prepare_localized()
        if prepared is None:return super().basis_probabilities(indices)
        charts,_=prepared;values=[CONE]*len(indices)
        for combos,kernel in charts:
            local=[sum(((m&y).bit_count()&1)<<j for j,m in enumerate(combos)) for y in indices]
            for i,v in enumerate(kernel.basis_probabilities(local)):
                if values[i]!=CZERO:values[i]=values[i]*v
        return values

    def sample_z(self,count,*,seed=0):
        if type(count) is not int or not 1<=count<=10000 or type(seed) is not int or seed<0:raise ValueError('sampling domain')
        prepared=self._prepare_localized()
        if prepared is None:return super().sample_z(count,seed=seed)
        charts,rows=prepared
        # Local kernel frame bit positions are global; only use affine
        # sampler when admitted. Its original sequential fallback would
        # assume local frame bit numbering and is not applicable here.
        if len(charts)>self.max_localized_sample_entries or any(k._prepare_sampler() is None for _,k in charts):
            return super().sample_z(count,seed=seed)
        rng=Random(seed);labels=[0]*count;shift=0
        for combos,kernel in charts:
            local=kernel.sample_z(count,seed=rng.getrandbits(128))
            for i,value in enumerate(local):labels[i]|=value<<shift
            shift+=len(combos)
        return [_decode(v,rows) for v in labels]
