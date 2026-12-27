import itertools
import numpy as np
from unittest import TestCase
from axiom_gtc.signed_walsh_trellis import SignedWalshHamiltonian
from axiom_gtc.walsh_portfolio import compile_walsh_portfolio
from axiom_gtc.walsh_cli import run


def reference(n,terms,initial,t,imag=False):
    # Independent state update by Pauli action over the full basis.
    v=np.zeros(1<<n,complex);v[initial]=1
    for w,x,z in terms:
        u=np.zeros_like(v);phase=1j**((x&z).bit_count()%4)
        for i,k in enumerate(v):u[i^x]=phase*(-1)**((i&z).bit_count()%2)*k
        a,b=(np.cosh(t*w),-np.sinh(t*w)) if imag else (np.cos(t*w),-1j*np.sin(t*w));v=a*v+b*u
    return v


def exact_reference(terms,initial,k):
    values={initial:(1,0)};phases=((1,0),(0,1),(-1,0),(0,-1))
    for _ in range(k):
        out={}
        for i,(a,b) in values.items():
            for w,x,z in terms:
                phase=phases[((x&z).bit_count()+2*(i&z).bit_count())%4];c,d=phase;u,v=out.get(i^x,(0,0));out[i^x]=(u+w*(a*c-b*d),v+w*(a*d+b*c))
        values=out
    return values


def twist(pairs,terms):
    out=[]
    for w,x,z0 in terms:
        z=z0
        for a,b in pairs:z^=((1<<a) if x>>b&1 else 0)^((1<<b) if x>>a&1 else 0)
        shift=((x&z0).bit_count()+2*sum(bool(x>>a&1 and x>>b&1) for a,b in pairs)-(x&z).bit_count())%4
        assert shift%2==0;out.append((w*(-1 if shift==2 else 1),x,z))
    return out


def chain(n):return [(1+(i%3),1<<i,0) for i in range(n)]+[(1+(i%2),(3<<i),0) for i in range(n-1)]


def test_fresh_mixed_commuting_full_state():
    rng=np.random.default_rng(13226)
    for n in (3,4,5,6):
        for _ in range(5):
            ys=int(rng.integers(1<<n));base=[]
            for x in range(1,1<<n):
                if rng.random()<.30 and not x in [1<<i for i in range(n)]:continue
                if rng.random()>.70:base.append((int(rng.choice([-3,-2,-1,1,2,3])),x,x&ys))
            # Always include independent Y/X generators, plus cancellation, constant.
            base.extend((1,1<<i,(1<<i)&ys) for i in range(n));base.extend([(2,0,0),(-2,0,0),(1,0,0)])
            cz=list(itertools.combinations(range(n),2));cz=[p for p in cz if rng.random()<.4];terms=twist(cz,base);initial=int(rng.integers(1<<n));h=SignedWalshHamiltonian(n,terms,initial,max_width=12)
            for t,imag in [(.21,False),(-.07,True),(0,False)]:np.testing.assert_allclose(h.amplitudes(range(1<<n),t,imag),reference(n,terms,initial,t,imag),rtol=3e-13,atol=2e-13)
            for k in (0,1,4,7):
                ref=exact_reference(terms,initial,k)
                for i in range(1<<n):assert h.power_amplitude(i,k)==ref.get(i,(0,0))


def test_zero_x_stabilizer_sign_and_no_reach():
    # Z on a spectator, and X*Z_spectator = signed X in the chosen initial orbit.
    for initial in (0,2):
        terms=[(3,1,0),(4,1,2),(2,0,2),(3,0,0)];h=SignedWalshHamiltonian(2,terms,initial)
        np.testing.assert_allclose(h.amplitudes(range(4),.37),reference(2,terms,initial,.37),atol=1e-14)
        for k in range(8):
            r=exact_reference(terms,initial,k)
            assert all(h.power_amplitude(i,k)==r.get(i,(0,0)) for i in range(4))


def test_resource_refusal_and_legacy_fallback():
    with TestCase().assertRaisesRegex(ValueError,'noncommuting'):SignedWalshHamiltonian(2,[(1,1,0),(1,0,1)])
    with TestCase().assertRaisesRegex(ValueError,'width'):SignedWalshHamiltonian(8,[(1,x,0) for x in range(1,256)],max_width=3)
    with TestCase().assertRaisesRegex(ValueError,'cap'):SignedWalshHamiltonian(8,chain(8),table_cap=1)
    h,d=compile_walsh_portfolio(2,[(1,1,0),(1,0,1)]);assert d['route']!='R13-signed-Walsh'
    assert np.isclose(h.amplitude(0,.1),np.cos(np.sqrt(2)*.1)-1j*np.sin(np.sqrt(2)*.1)/np.sqrt(2))


def test_connected_high_rank_high_nullity_and_cli():
    h,d=compile_walsh_portfolio(64,chain(64));assert d['route']=='R13-signed-Walsh';c=h.certificate();assert c['max_live_variables']==2;assert c['global_x_rank']==64 and c['nullity']==63
    np.testing.assert_array_equal(h.amplitudes([0,1,1<<63],0),[1,0,0]);assert h.power_amplitude(1,1)==(1,0);assert h.power_amplitude(3,1)==(1,0);assert h.power_amplitude(7,1)==(0,0)
    r=run({'qubits':16,'terms':chain(16),'times':[.32],'indices':[0,1,3],'powers':[2]});assert r['route']['route']=='R13-signed-Walsh';assert r['powers'][0]['amplitudes'][0][1]==str(sum(w*w for w,_,_ in chain(16)))


def test_empty_and_cancelled_coordinate():
    for terms in [[],[(1,1,0),(-1,1,0)],[(1,1,0),(-1,1,2)]]:
        h=SignedWalshHamiltonian(3,terms);np.testing.assert_array_equal(h.amplitudes(range(8),.54),[1]+[0]*7);assert h.power_amplitude(0,0)==(1,0);assert h.power_amplitude(0,4)==(0,0)


def test_independent_certificate_checker_and_corruption():
    import copy
    from axiom_gtc.walsh_certificate import verify_walsh_certificate
    terms=twist([(0,3),(1,5),(2,6)],chain(8)+[(2,0,0)]);initial=23;h=SignedWalshHamiltonian(8,terms,initial);c=h.certificate()
    assert verify_walsh_certificate(8,terms,initial,c)
    for key in ('basis','signed_coordinate_terms','effective_factors','max_live_variables','contraction_work_per_query','elimination_order'):
        b=copy.deepcopy(c)
        if key=='basis':b[key][0][0]^=1
        elif key=='signed_coordinate_terms':b[key][0][-1]*=-1
        elif key=='effective_factors':b[key][0][-1]+=1
        elif key=='elimination_order':b[key][-1]=b[key][0]
        else:b[key]+=1
        assert not verify_walsh_certificate(8,terms,initial,b),key


def test_portfolio_respects_user_work_cap():
    with TestCase().assertRaisesRegex(ValueError,'cap'):
        compile_walsh_portfolio(64,chain(64),work_cap=1)
    with TestCase().assertRaisesRegex(ValueError,'cap'):
        compile_walsh_portfolio(64,chain(64),max_dimension=0)
