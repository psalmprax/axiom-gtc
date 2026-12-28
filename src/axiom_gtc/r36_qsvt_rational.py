"""Exact rational uniform approximation certificate for the R36 target.

Analytic Chebyshev expansion of f(x)=alpha*x/(x²+a²):
c_k = K*(-1)^((k-1)/2)*t^k for odd k, zero for even k,
a=sqrt(1/10), b=sqrt(11/10), t=b-a, K=2*alpha/b.
This follows from the geometric series for each simple pole +/-ia.
All numeric bounds below use integers/Fraction, not floating evaluation.
"""
from fractions import Fraction
from math import isqrt, isfinite


def sqrt_bounds(numerator,denominator,*,scale=10**40):
    lo=Fraction(isqrt(numerator*scale*scale//denominator),scale)
    hi=lo+Fraction(1,scale)
    exact=Fraction(numerator,denominator)
    if not lo*lo<=exact<hi*hi:
        raise ArithmeticError("invalid root bracket")
    return lo,hi


def _analytic_bounds(coefficients):
    a0,a1=sqrt_bounds(1,10);b0,b1=sqrt_bounds(11,10)
    t0,t1=b0-a1,b1-a0
    K0,K1=Fraction(16,5)*a0/b1,Fraction(16,5)*a1/b0
    if not 0<t0<=t1<1:raise ArithmeticError("invalid Chebyshev tail")
    delta=Fraction(0)
    for k,c in enumerate(coefficients):
        if k%2==0:
            lo=hi=Fraction(0)
        else:
            lo,hi=K0*t0**k,K1*t1**k
            if (k-1)//2%2:lo,hi=-hi,-lo
        delta+=k*k*max(abs(c-lo),abs(c-hi))
    first=len(coefficients) # d+1, an even number
    if first%2==0:first+=1
    # |T'_k|<=k²; sum k² K t^k over k=first+2j exactly bounded.
    q=t1*t1
    tail=K1*t1**first*(Fraction(first*first,1)/(1-q)+
                4*first*q/(1-q)**2+4*q*(1+q)/(1-q)**3)
    return Fraction(8,5)*a0,Fraction(8,5)*a1,delta,tail


def prove_ridge_uniform(coefficients,*,denominator=32768,grid_bound=Fraction(37,12500),
                        goal=Fraction(3,1000)):
    """Prove the frozen polynomial target bound by exact integer grid + derivative.

    A cubic or even-degree parameter is not silently admitted as degree 19.
    The input coefficients' exact binary64 rationals are used, not rounded
    decimal copies. Return an exact-rational proof receipt, or fail closed.
    """
    if len(coefficients)!=20 or any(not isfinite(float(c)) for c in coefficients):
        raise ValueError("fixed degree-19 finite coefficients required")
    c=tuple(Fraction.from_float(float(v)) for v in coefficients)
    if any(c[::2]):raise ValueError("odd parity required")
    if type(denominator) is not int or denominator<2 or denominator&(denominator-1):
        raise ValueError("dyadic denominator required")
    if not isinstance(grid_bound,Fraction) or not isinstance(goal,Fraction) or not 0<grid_bound<goal:
        raise ValueError("invalid rational goal")
    alo,ahi,delta,tail=_analytic_bounds(c)
    D=denominator;d=19
    scale=max(x.denominator for x in c) # all powers of 2
    if any(scale%x.denominator for x in c):raise ArithmeticError("not dyadic coefficients")
    ci=[int(x*scale)*D**(d-k) for k,x in enumerate(c)]
    poly_den=scale*D**d
    D2=D*D
    for m in range(D+1):
        # T_k(m/D) = n_k/D^k by exact integer recurrence.
        n0=1;n1=m;psum=ci[0]+ci[1]*m
        for k in range(2,d+1):
            n0,n1=n1,2*m*n1-D2*n0
            psum+=ci[k]*n1
        target_den=10*m*m+D2
        for alpha in (alo,ahi):
            den=alpha.denominator*target_den
            num=alpha.numerator*10*m*D
            if abs(psum*den-num*poly_den)*grid_bound.denominator>grid_bound.numerator*poly_den*den:
                raise ValueError(f"grid bound failed at m={m}")
    derivative=delta+tail
    uniform=grid_bound+derivative/(2*D)
    if uniform>goal:raise ValueError("uniform target goal not proved")
    return dict(positive_dyadic_grid_points=D+1,grid_denominator=D,
                grid_bound=str(grid_bound),derivative_analytic_tail_bound=str(tail),
                derivative_coefficient_discrepancy_bound=str(delta),
                maximum_uniform_error_upper=str(uniform),
                maximum_uniform_error_upper_decimal=float(uniform),
                target_goal=str(goal),proved=True,
                proof_scope="Exact rationals for binary64 polynomial coefficients and analytic target; phase circuit realization numerical.")
