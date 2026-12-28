"""Infinite-dimensional coherent oscillator / qubit interferometer.

Exact rational phase-space displacements and quarter-turn rotations keep
each branch coherent. Analytic overlaps retain the relative geometric phase.
Certified final Fock projection tails; not arbitrary oscillator simulation
or a physical quantum computer. The oscillator has infinite Fock support.
"""
from dataclasses import dataclass
from fractions import Fraction as F
import math
from .continuous_heisenberg import PhaseAngle,certified_trig,_outward,_mul,_sqrt_upper,_down,_up

def _f(x):
    if type(x) not in (int,float,F) or (type(x) is float and not math.isfinite(x)):
        raise ValueError("finite rational phase-space coordinate")
    v=F(x)
    if max(v.numerator.bit_length(),v.denominator.bit_length())>4096:
        raise ValueError("rational coordinate budget")
    return v

def exp_negative_bound(x):
    """Enclose e^-x using alternating rational Taylor then repeated squaring."""
    x=_f(x)
    if x<0 or x>1_000_000:raise ValueError("attenuation domain")
    if not x:return (1.,1.)
    k=0
    while x>F(1,2):x/=2;k+=1
    s=F(1);term=F(1)
    for j in range(1,36):
        term=-term*x/j;s+=term
    nxt=-term*x/36
    r=_outward(min(s,s+nxt),max(s,s+nxt))
    for _ in range(k):
        a,b=_mul(r,r);r=max(0.,a),min(1.,b)
    return r

@dataclass(frozen=True)
class Branch:
    real:F=F(0)
    imag:F=F(0)
    phase:F=F(0)
    def __post_init__(self):
        for key in ("real","imag","phase"):object.__setattr__(self,key,_f(getattr(self,key)))
        if self.mean_photons>100_000 or abs(self.phase)>1_000_000:
            raise ValueError("bounded coherent branch domain")
    @property
    def mean_photons(self):return self.real*self.real+self.imag*self.imag
    def displace(self,r,i):
        r,i=_f(r),_f(i)
        # D(delta)|alpha> = exp(i Im(delta*conj(alpha))) |alpha+delta>.
        return Branch(self.real+r,self.imag+i,self.phase+i*self.real-r*self.imag)
    def rotate_quarter(self,k):
        if type(k) is not int:raise ValueError("integer quarter turn")
        r,i=self.real,self.imag
        a,b=((r,i),(i,-r),(-r,-i),(-i,r))[k%4]
        return Branch(a,b,self.phase)

def poisson_tail_upper(lam,cutoff):
    """Rational upper bound for P(Poisson(lam)>=cutoff), no exp underflow.

    e^lam >= lam^m/m! for m=floor(lam); terms above cutoff
    decay geometrically with ratio <= lam/(cutoff+1).
    """
    lam=_f(lam)
    if lam<0 or lam>100_000 or type(cutoff) is not int or not 1<=cutoff<=200_000:
        raise ValueError("tail domain")
    if not lam:return F(0)
    m=int(lam)
    if cutoff<=m:return F(1)
    # A smaller threshold gives a valid, looser tail bound. This caps
    # rational recurrence work even when the two branches have very
    # different mean photon counts.
    cutoff=min(cutoff,m+8192)
    p=F(1)
    for j in range(m+1,cutoff+1):p*=lam/j
    return min(F(1),p/(1-lam/F(cutoff+1)))

@dataclass(frozen=True)
class CoherentInterferometer:
    zero:Branch=Branch()
    one:Branch=Branch()
    def apply(self,operations):
        """('D', branch 0/1/2 for both, real, imag), ('Q',branch,quarter turns)."""
        states=[self.zero,self.one]
        for j,row in enumerate(operations):
            if j>=100_000 or not isinstance(row,(tuple,list)) or len(row)<2:
                raise ValueError("operation budget or shape")
            op,which,*w=row
            if type(which) is not int or which not in (0,1,2):
                raise ValueError("branch selector")
            for k in (range(2) if which==2 else (which,)):
                if op=="D" and len(w)==2:states[k]=states[k].displace(*w)
                elif op=="Q" and len(w)==1:states[k]=states[k].rotate_quarter(*w)
                else:raise ValueError("unsupported operation")
        return CoherentInterferometer(*states)
    def fringe(self):
        a,b=self.zero,self.one
        dr,di=b.real-a.real,b.imag-a.imag
        attenuation=exp_negative_bound((dr*dr+di*di)/2)
        angle=b.phase-a.phase+a.real*b.imag-a.imag*b.real
        c,s=certified_trig(PhaseAngle.radians(angle))
        return {"X":_mul(attenuation,c),"Y":_mul(attenuation,s),"Z":(0.,0.),
                "phase_radians":angle,"squared_phase_space_separation":dr*dr+di*di,
                "mean_photons":(a.mean_photons,b.mean_photons)}
    def fock_cutoff(self,tolerance=1e-8,*,max_cutoff=200_000):
        """Certify normalized final Fock projection; no path-truncation claim.

        Trace distance sqrt(tail) for a pure state and its normalized
        projection; any observable of operator norm <=1 differs by <=2sqrt(tail).
        """
        tol=_f(tolerance)
        if not 0<tol<=1 or type(max_cutoff) is not int or not 1<=max_cutoff<=200_000:
            raise ValueError("cutoff budget")
        target=tol*tol/4
        def bound(k):
            return (poisson_tail_upper(self.zero.mean_photons,k)+poisson_tail_upper(self.one.mean_photons,k))/2
        lo=max(1,int(max(self.zero.mean_photons,self.one.mean_photons))+1)
        if lo>max_cutoff:return {"admitted":False,"reason":"cutoff below mean"}
        hi=lo
        try:
            while bound(hi)>target and hi<max_cutoff:hi=min(max_cutoff,hi+max(8,(hi-lo+1)*2))
            if bound(hi)>target:return {"admitted":False,"reason":"cutoff budget"}
        except ValueError:
            return {"admitted":False,"reason":"tail work cap"}
        l=lo
        while l<hi:
            mid=(l+hi)//2
            if bound(mid)<=target:hi=mid
            else:l=mid+1
        tail=_outward(bound(l),bound(l))[1]
        radius=_sqrt_upper(tail)
        obs_error=_up(2*radius) if radius else 0.
        return {"admitted":obs_error<=float(tol),"cutoff":l,"tail_probability_upper":tail,
                "trace_distance_upper":radius,"observable_error_upper":obs_error,
                "dense_complex_coefficients":2*l,"branch_coordinate_reals":6}
