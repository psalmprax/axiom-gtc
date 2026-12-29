from random import Random
from itertools import combinations
from axiom_gtc.r39_joint_flat import joint_search,optimize_joint_flats,_gain,_faces
from axiom_gtc.intrinsic_phase_rank import _odd_tensor

def test_joint_gain_exhaustive_library():
    rng=Random(3901)
    # All affine 4-flats in dimension five are hyperplanes.
    flats=[tuple(x for x in range(1,32) if (x&a).bit_count()%2==b) for a in range(1,32) for b in (0,1)]
    for _ in range(50):
        s=set(rng.sample(range(1,32),rng.randrange(6,25)))
        pool=rng.sample(flats,12)
        want=max([0]+[_gain(s,set(f)) for f in pool]+[_gain(s,set(f)^set(g)) for f,g in combinations(pool,2)])
        gain,ids,move,checked=joint_search(s,pool)
        assert gain==want and checked==66 and _gain(s,move)==gain
        assert _odd_tensor(tuple(move))==()

def test_faces_law():
    rng=Random(3902)
    for _ in range(30):
        s=set(rng.sample(range(1,64),rng.randrange(15,35)))
        for f,g in _faces(s,1,2):
            assert not _odd_tensor(f) and _gain(s,set(f))==g

def test_joint_optimizer_no_regression_and_certificate():
    rng=Random(3903)
    for _ in range(12):
        s=rng.sample(range(1,64),rng.randrange(20,40))
        r=optimize_joint_flats(6,s)
        assert r['t']<=len(s) and _odd_tensor(r['masks'])==_odd_tensor(s)

def test_joint_escape_exists():
    # fixed independent simple flat pair, each individual unchanged or worse,
    # their XOR removes 16 occupied parities.
    f=set(range(1,16));g={x^16 for x in range(0,16)} # disjoint, not escape
    # Two four-dimensional hyperplanes intersect at eight points.
    f={x for x in range(1,32) if x&16==0}
    g={x for x in range(1,32) if x&8==0}
    s=f^g
    score,ids,move,_=joint_search(s,[tuple(f),tuple(g)])
    assert score==len(s) and len(ids)==2 and not _odd_tensor(tuple(move))
