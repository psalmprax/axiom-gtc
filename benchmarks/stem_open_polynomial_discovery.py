"""Exact observation-driven polynomial discovery beyond the finite equation grammar."""
import argparse,itertools,json,random
from fractions import Fraction as Q
from pathlib import Path
import sympy as sp

MONOMIALS=tuple(p for degree in range(4) for p in itertools.product(range(degree+1),repeat=3) if sum(p)==degree)
GRID=tuple(itertools.product(range(4),repeat=3))
N=len(MONOMIALS)

def features(x):return tuple(x[0]**a*x[1]**b*x[2]**c for a,b,c in MONOMIALS)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def rank_add(row,basis):
    v=list(map(Q,row))
    for j,u in basis:
        if v[j]:
            d=v[j];v=[x-d*y for x,y in zip(v,u)]
    pivot=next((j for j,x in enumerate(v) if x),None)
    if pivot is None:return False
    d=v[pivot];basis.append((pivot,[x/d for x in v]));basis.sort(key=lambda t:t[0])
    return True
def design(pool):
    basis=[];selected=[]
    for x in pool:
        if rank_add(features(x),basis):selected.append(x)
        if len(selected)==N:break
    return selected
def solve(points,values):
    if len(points)!=N or len(values)!=N:return None
    rows=[list(map(Q,features(x)))+[Q(y)] for x,y in zip(points,values)]
    for j in range(N):
        pivot=next((i for i in range(j,N) if rows[i][j]),None)
        if pivot is None:return None
        rows[j],rows[pivot]=rows[pivot],rows[j];d=rows[j][j];rows[j]=[x/d for x in rows[j]]
        for i in range(N):
            if i==j:continue
            d=rows[i][j]
            if d:rows[i]=[x-d*y for x,y in zip(rows[i],rows[j])]
    return tuple(r[-1] for r in rows)

def independent(points,values):
    a=sp.Matrix([features(x) for x in points]);b=sp.Matrix([sp.Rational(v.numerator,v.denominator) for v in values])
    return tuple(Q(int(v.p),int(v.q)) for v in a.inv()*b)

def recover(pool,oracle,holdouts):
    chosen=design(pool)
    if len(chosen)<N:return {"status":"rank_deficient","rank":len(chosen),"queries":0}
    y=[oracle(x) for x in chosen];coeff=solve(chosen,y)
    assert coeff==independent(chosen,y)
    if any(dot(features(x),coeff)!=oracle(x) for x in holdouts):
        return {"status":"holdout_rejected","rank":N,"queries":N,"coefficients":[str(x) for x in coeff]}
    return {"status":"verified_on_holdout","rank":N,"queries":N,"coefficients":[str(x) for x in coeff]}

def run():
    rng=random.Random(261239)
    nominal=[];negative=[];deficient=[];passive=[];records=[]
    holdouts=[(-3,1,2),(4,1,2),(5,0,1),(-2,4,0),(2,-3,4),(1,5,2),(5,5,5),(-4,-2,3),(6,2,-1),(0,4,5),(3,3,6),(-1,-1,-1)]
    for i in range(40):
        pool=rng.sample(GRID,48);coeff=tuple(Q(rng.randrange(-7,8),rng.randrange(1,6)) for _ in range(N))
        oracle=lambda x:dot(features(x),coeff)
        r=recover(pool,oracle,holdouts);nominal.append(r["status"]=="verified_on_holdout" and r["coefficients"]==[str(x) for x in coeff])
        basis=[];count=0
        for x in pool:
            count+=1;rank_add(features(x),basis)
            if len(basis)==N:break
        passive.append(count)
        records.append({"scenario":i,"active_queries":r["queries"],"passive_queries":count,"rank":r["rank"],"exact":nominal[-1]})
        if i<20:
            # Degree-four law aliases on the four x coordinates of the candidate grid;
            # out-of-grid validation must reject this model family.
            bad=lambda x:oracle(x)+x[0]**4
            negative.append(recover(pool,bad,holdouts)["status"]=="holdout_rejected")
        if i<12:
            badpool=[x for x in GRID if x[0]==x[2]]
            deficient.append(recover(badpool,oracle,holdouts)["status"]=="rank_deficient")
    simplex=[x for x in GRID if sum(x)<=3]
    assert len(simplex)==N and len(design(simplex))==N
    return {"scope":"Exact rational degree<=3 polynomial equation discovery from observations across 3 variables. 20-dimensional monomial tensor basis; rank-increasing design, independent SymPy exact solve, external holdout. This is symbolic interpolation, not a learned quantum model or theorem that any scientific law is polynomial.","basis":MONOMIALS,"nominal_exact":sum(nominal),"nominal_cases":len(nominal),"active_queries":sum(r["active_queries"] for r in records),"passive_queries":sum(passive),"fixed_full_rank_if_available_queries_per_case":len(simplex),"holdouts":holdouts,"quartic_rejected":sum(negative),"quartic_cases":len(negative),"rank_deficient_abstained":sum(deficient),"rank_deficient_cases":len(deficient),"records":records}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(),indent=2)+"\n")
