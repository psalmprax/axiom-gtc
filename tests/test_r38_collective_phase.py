from random import Random
from axiom_gtc.r38_collective_phase import _projection_basis,_maximum,optimize_collective
from axiom_gtc.verified_tensor_pair_elimination import _constraints,_odd_masks,restore_phase
from axiom_gtc.intrinsic_phase_rank import _odd_tensor
from axiom_gtc.continuous_heisenberg import PhaseAngle as A

def test_direction_maximum_exhaustive():
    rng=Random(38301)
    for _ in range(100):
        n=4;cols=rng.sample(range(1,16),rng.randrange(4,10))+[0];m=len(cols)
        z=rng.randrange(1,16);pairs=[(i,j) for i in range(m) for j in range(i+1,m) if cols[i]^cols[j]==z]
        rows=[sum(1<<j for j,x in enumerate(cols) if x>>i&1) for i in range(n)]
        piv=_constraints(rows,z,m)
        if not any(m-1 in p for p in pairs):pairs.append((m-1,m))
        b=_projection_basis(piv,pairs,m)
        score,s,v,exact=_maximum(b,pairs,m-1,16)
        ref=max(len(cols)-1-len(_odd_masks(c^(z if x>>k&1 else 0) for k,c in enumerate(cols))) for x in range(1<<m) if all((x&p).bit_count()%2==0 for p in piv.values()))
        assert exact and score==ref
        assert _odd_tensor(_odd_masks(c^(z if v>>k&1 else 0) for k,c in enumerate(cols)))==_odd_tensor(tuple(cols[:-1]))

def test_collective_correction():
    n=6; cols=list(range(1,16))+[32,33,34]
    r=optimize_collective(n,cols)
    assert r['t']<=3
    assert _odd_tensor(r['masks'])==_odd_tensor(cols)
    restore_phase(n,tuple(('R',0,m,A.pi(1,4)) for m in cols),r['masks'])

def test_invalid():
    import pytest
    with pytest.raises(ValueError): optimize_collective(4,[16])
    with pytest.raises(ValueError): optimize_collective(4,[1],exact_rank=30)

def test_affine_flat_complements_and_quotient():
    from axiom_gtc.r38_affine_flat import optimize_flats,_face
    from itertools import combinations
    rng=Random(38302)
    # For every fixed plane direction, compare against exhaustive ambient
    # 4-flat enumeration in dimension 5.
    for _ in range(50):
        points=rng.sample(range(1,32),rng.randrange(10,25))
        got=_face(points,1,2)
        keys=list(range(0,32,4))
        ref=set()
        for a,b,c in combinations(keys,3):
            d=a^b^c
            ref.add(tuple(sorted(x^p for x in (a,b,c,d) for p in range(4))))
        score=max(2*len(set(points)&set(f))-len(set(f)-{0}) for f in ref)
        assert (got[0] if got else 0)==max(0,score)
    # Non-origin 4-flat in five dimensions, 12/16 occupied.
    points=list(range(16,28))
    r=optimize_flats(5,points)
    assert r['t']<=4
    assert _odd_tensor(r['masks'])==_odd_tensor(points)

def test_neutral_equal_tensor_and_count():
    from axiom_gtc.r38_neutral_geometry import neutral_candidates,escape_neutral
    rng=Random(38303)
    for _ in range(12):
        points=rng.sample(range(1,64),rng.randrange(16,35))
        c,_=neutral_candidates(6,points)
        for v in c:
            assert len(v['masks'])==len(points)
            assert _odd_tensor(v['masks'])==_odd_tensor(points)
        r=escape_neutral(6,points)
        assert r['t']<=len(points) and _odd_tensor(r['masks'])==_odd_tensor(points)

def test_intrinsic_projection_exact_exhaustive():
    from axiom_gtc.r38_intrinsic_projection import best_projection
    from axiom_gtc.intrinsic_phase_rank import Coordinates
    from itertools import product
    rng=Random(38304)
    count=0
    for _ in range(100):
        # Construct null tensor 4-flat in random shift and mix sparse terms.
        points=_odd_masks(list(range(1,16))+[rng.randrange(1,32) for i in range(4)])
        r=best_projection(5,points)
        if not r['exact'] or not r['defect']:continue
        d=r['defect'];rank=r['rank'];c=Coordinates(r['extension']);low=(1<<rank)-1
        parts=[(u&low,u>>rank) for u in (c.project(x,require_member=True) for x in points)]
        ans=min(len(_odd_masks(a^([0,ims[0]] if d==1 else [0,ims[0],ims[1],ims[0]^ims[1]])[q] for a,q in parts)) for ims in product(range(1<<rank),repeat=d))
        assert r['t']==ans
        assert _odd_tensor(r['masks'])==_odd_tensor(points)
        count+=1
    assert count>20

def test_resource_frontier_and_caps():
    from axiom_gtc.r38_phase_portfolio import compile_phase_law,phase_frontier
    import pytest
    p=tuple(('R',0,m,A.pi(1,4)) for m in range(1,16))+ (('R',0,17,A.pi(1,4)),)
    r=compile_phase_law(5,p)
    assert r['admitted'] and r['options'][r['selected_route']]['cost'][0]==1
    assert not compile_phase_law(5,p,t_cap=0)['admitted']
    with pytest.raises(ValueError):phase_frontier(5,p,{'malformed':(2,)})

def test_independent_basis_phase_replay():
    from axiom_gtc.r38_phase_portfolio import compile_phase_law
    rng=Random(38305)
    for _ in range(10):
        p=tuple(('R',0,m,A.pi(rng.randrange(1,8),4)) for m in rng.sample(range(1,32),18))
        result=compile_phase_law(5,p)
        assert result['admitted']
        for x in range(32):
            # Independently execute classical basis and phase exponent modulo 8.
            # Rotation global phases cancel when referenced to all-zero input.
            want=sum(int(4*a.p)*((m&x).bit_count()%2) for _,_,m,a in p)%8
            y=x;k=0
            for op,*w in result['circuit']:
                if op=='CX':c,t=w;y^=((y>>c)&1)<<t
                else:_,m,a=w;k+=int(4*a.p)*((m&y).bit_count()%2)
            assert y==x and k%8==want
