"""Exact adaptive Clifford coordinate discovery for non-Clifford rotations.

A controlled Hermitian Pauli on the dormant q axis fixes any input state
whose q factor is |0>, but maps X_q to a desired multi-axis Pauli.
Changing the inverse frame with this Clifford can turn a costly sparse
tensor merge into a local rotation; all physical observables are preserved.
No measured probabilities or numerical rank are used to choose the chart.
"""
from hashlib import sha256
import json
from .exact_frame_simulator import Pauli
from .exact_factored_batch_readout import FactoredBatchFrameSimulator


def _controlled_conjugate(v,axis,a):
    """C_a v C_a; C_a is controlled Hermitian Pauli a on other axes."""
    if (a.x|a.z)&axis or not a.hermitian():raise ValueError('controlled Pauli domain')
    rest=Pauli(v.x&~axis,v.z&~axis,v.p)
    out=Pauli(axis,0)@a if v.x&axis else Pauli(0,0)
    if v.z&axis:out=out@Pauli(0,axis)
    out=out@rest
    if a.anticommutes(rest):out=out@Pauli(0,axis)
    return out


def _inverse_reframe(v,axis,a,phase,sign):
    # V=Z_q^sign S_q^phase C_a. Each component fixes |0> on q.
    if v.x&axis:
        if sign:v=v.neg()
        if phase:v=Pauli(v.x,v.z^axis,v.p+3)
    return _controlled_conjugate(v,axis,a)


def _triple(p):
    return [p.x,p.z,p.p]


def _digest(x,z):
    return sha256(json.dumps([[_triple(p) for p in x],[_triple(p) for p in z]],
        separators=(',',':')).encode()).hexdigest()


class DormantChartSimulator(FactoredBatchFrameSimulator):
    """Discovers state-preserving fresh tensor coordinates for T/TDG gates."""
    def __init__(self,n,**limits):
        super().__init__(n,**limits)
        self._dormant_certificates=()
        self._dormant_misses=0

    def _t(self,q,dagger):
        p=self._z[q]
        # Fixed |0> singleton factor: coefficient may contain global phase,
        # which does not affect the invariant. Exclude every nonzero word.
        axes=[m for m,(a,_) in self._factors.items()
            if m.bit_count()==1 and p.x&m and tuple(a)==(0,)]
        if not axes:
            super()._t(q,dagger);self._dormant_misses+=1
            return
        axis=min(axes)
        # No rebase necessary for a Pauli already acting on a single factor.
        # It is already cheap, and a negative/complex phase is still exact.
        if (p.x|p.z)==axis:
            super()._t(q,dagger)
            return
        rest=Pauli(p.x&~axis,p.z&~axis,((p.x&p.z)&~axis).bit_count()&3)
        phase=int(bool(p.z&axis));delta=(p.p-rest.p-phase)&3
        if delta not in (0,2):raise AssertionError('Hermitian source phase')
        sign=delta//2
        if _inverse_reframe(p,axis,rest,phase,sign)!=Pauli(axis,0):
            raise AssertionError('dormant Clifford certificate')
        candidate=self._clone()
        candidate._x=[_inverse_reframe(v,axis,rest,phase,sign) for v in self._x]
        candidate._z=[_inverse_reframe(v,axis,rest,phase,sign) for v in self._z]
        # The candidate is atomic: failed resource cap cannot mutate either
        # frame, factor partition, certificate history or the gate step.
        super(DormantChartSimulator,candidate)._t(q,dagger)
        cert={'step_before':self.steps,'physical_wire':q,'dagger':bool(dagger),
              'dormant_axis':axis.bit_length()-1,'dormant_word':0,
              'source_pauli':_triple(p),'controlled_pauli':_triple(rest),
              's_phase':phase,'z_sign':sign,
              'frame_before_sha256':_digest(self._x,self._z),
              'frame_after_sha256':_digest(candidate._x,candidate._z)}
        candidate._dormant_certificates=self._dormant_certificates+(cert,)
        self.__dict__=candidate.__dict__

    def chart_certificates(self):
        # Return copies, not mutable history aliases.
        return json.loads(json.dumps(self._dormant_certificates))

    def metrics(self):
        return {**super().metrics(),'dormant_rebases':len(self._dormant_certificates),
                'dormant_misses':self._dormant_misses}
