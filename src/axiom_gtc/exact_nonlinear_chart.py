"""Extend dormant-axis synthesis to commuting nonlinear rotation generators.

CCZ is the exact sign change on the joint -1 eigenspace of its three
commuting generator Paulis. Localize available dormant axes one by one,
without acting on the current state; reserved localized X axes remain
fixed by subsequent rebasings because their source observables commute.
Any unlocalized generators retain their exact transformed Pauli rows.
The existing bounded CCZ expansion then acts on those generators.
"""
from .exact_dormant_chart import _inverse_reframe,_digest,_triple
from .exact_multiaxis_chart import MultiaxisChartSimulator
from .exact_frame_simulator import Pauli


class NonlinearChartSimulator(MultiaxisChartSimulator):
    """State-preserving coordinate discovery for T/TDG and CCZ/CCX."""
    def __init__(self,n,**limits):
        super().__init__(n,**limits)
        self._nonlinear_certificates=()

    def _ccz(self,q,t,u):
        candidate=self._clone();reserved=[];certs=[]
        for wire in (q,t,u):
            p=candidate._z[wire]
            used=sum(axis for _,axis in reserved)
            axes=[m for m,(a,_) in candidate._factors.items()
                if m.bit_count()==1 and p.x&m and not used&m and tuple(a)==(0,)]
            if not axes:continue
            axis=min(axes)
            rest=Pauli(p.x&~axis,p.z&~axis,((p.x&p.z)&~axis).bit_count()&3)
            phase=int(bool(p.z&axis));delta=(p.p-rest.p-phase)&3
            if delta not in (0,2):raise AssertionError('Hermitian nonlinear source')
            sign=delta//2
            if _inverse_reframe(p,axis,rest,phase,sign)!=Pauli(axis,0):
                raise AssertionError('nonlinear local chart')
            before=_digest(candidate._x,candidate._z)
            candidate._x=[_inverse_reframe(v,axis,rest,phase,sign) for v in candidate._x]
            candidate._z=[_inverse_reframe(v,axis,rest,phase,sign) for v in candidate._z]
            if any(candidate._z[w]!=Pauli(a,0) for w,a in reserved):
                raise AssertionError('reserved commuting generator changed')
            reserved.append((wire,axis))
            certs.append({'physical_wire':wire,'dormant_axis':axis.bit_length()-1,
                'dormant_word':0,'source_pauli':_triple(p),'controlled_pauli':_triple(rest),
                's_phase':phase,'z_sign':sign,'frame_before_sha256':before,
                'frame_after_sha256':_digest(candidate._x,candidate._z)})
        super(NonlinearChartSimulator,candidate)._ccz(q,t,u)
        if certs:
            candidate._nonlinear_certificates=self._nonlinear_certificates+({
                'step_before':self.steps,'physical_wires':[q,t,u],
                'localizations':certs,'localized_generator_count':len(reserved)},)
        self.__dict__=candidate.__dict__

    def nonlinear_certificates(self):
        import json
        return json.loads(json.dumps(self._nonlinear_certificates))

    def metrics(self):
        return {**super().metrics(),'nonlinear_chart_gates':len(self._nonlinear_certificates),
          'nonlinear_localized_generators':sum(c['localized_generator_count'] for c in self._nonlinear_certificates)}
