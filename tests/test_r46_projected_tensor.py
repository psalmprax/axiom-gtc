from random import Random
from axiom_gtc import r45_projective as R
from axiom_gtc.r46_projected_tensor import certify_projection, projected_product84
from axiom_gtc.r42_syndrome_character import dual_tables


def test_exact_projection_basis():
    assert certify_projection()==13824


def test_native_projection_arbitrary_target_and_runtime_masks():
    rng=Random(464699); a=tuple(range(24)); b=tuple(range(24,48)); target=tuple(range(48,60)); mask=tuple(range(24)); helper=60
    xs=[rng.randrange(1<<60) for _ in range(128)]; ms=[rng.randrange(1<<24) for _ in xs]; ms[:3]=[0,1,(1<<24)-1]
    cb={j:sum(((m>>j)&1)<<i for i,m in enumerate(ms)) for j in mask}
    out,phase,cnt=R.simulate_lanes(xs,61,projected_product84(R.Emitter(),a,b,target,mask,helper),initial_classical=cb)
    _,rv=dual_tables(12); expected=[]
    for x,m in zip(xs,ms):
        prod=R.kmul(x&((1<<24)-1),(x>>24)&((1<<24)-1))
        y=R.F.mul(rv[m&4095],prod&4095)^R.F.mul(rv[m>>12],prod>>12)
        expected.append(x^(y<<48))
    assert out==expected and phase==0 and cnt['CCX']==84 and 'HMR' not in cnt
    ref=R.Emitter();ref.cbit=24
    old,p,ct=R.simulate_lanes(xs,61,R.projected_product(ref,a,b,target,mask,helper),initial_classical=cb)
    assert old==out and p==0 and ct['CCX']==99


def test_explicit_opt_in_and_small_extraction():
    try:
        list(R.extract_gates(1,R.Emitter(),projector=projected_product84))
    except ValueError:
        pass
    else: raise AssertionError("must reject non-fast custom projector")
    # Word-level random full weight syndromes; unit tests exercise the real
    # forward and reverse generator with independent measurement streams.
    from scripts.benchmark_r45_projective import synd
    vals=[synd({R.F.anti[i]:i+1},1) for i in range(1,8)]
    xs=[v[0]|(v[1]<<12) for v in vals]
    y,p,_=R.simulate_lanes(xs,73,R.extract_gates(1,R.Emitter(),fast=True,projector=projected_product84),seed=46501)
    z,q,_=R.simulate_lanes(y,73,R.extract_gates(1,R.Emitter(),True,fast=True,projector=projected_product84),seed=46502)
    assert z==xs and p==q==0
