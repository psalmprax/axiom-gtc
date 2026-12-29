"""Exact bridge controls; independent original Kickmix if available."""
from axiom_gtc.r46_kickmix_bridge import Bridge,parity,quadratic,write_kmx,export_kmb
import numpy as np

def test_forms_and_rejections():
    assert parity((4,1,1,3))==(3,4)
    assert quadratic(((0,1),(1,0),(2,2),(4,3)))==((2,2),(3,4))
    for gates in ([("POP_CONDITION",(),())],[("PUSH_CONDITION",(),(1,))],[("PCX",(0,0),(1,))],[("NOPE",(),())]):
        try:list(Bridge(2).lower(gates))
        except ValueError:pass
        else:raise AssertionError("malformed input admitted")

def test_signed_phase_runtime_guard_and_versioned_cache(tmp_path):
    try:import kickmix as km
    except ImportError:
        import pytest
        pytest.skip("official Kickmix unavailable")
    gates=[
      ("CCX",(0,1,3),()),("HMR",(3,),(3,)),("PCZ",(0,1),(3,)),
      ("PZ",(0,),(0,1,0)),("PCX",(0,2),(0,1,2)),("PCZ",(1,2),(0,1,2)),
      ("PCZB",(0,1),((0,1),(2,1),(1,0),(2,2))),
      ("PUSH_CONDITION",(),(0,)),("PCX",(1,2),(1,2)),("BIT_INVERT",(),(1,2)),
      ("PCZ",(1,2),(1,2)),("POP_CONDITION",(),()),("PCX",(1,2),(0,1,2)),("NEG",(),(2,)),
      # Preserve the first HMR outcome, overwrite its source, then repeat
      # identical parity forms. Versioned cache must not reuse stale value.
      ("HMR",(3,),(3,)),("BIT_STORE0",(),(4,)),("BIT_INVERT",(),(4,3)),
      ("PCX",(0,2),(0,3)),("PCX",(0,2),(0,3)),
      ("HMR",(3,),(3,)),("PCX",(0,2),(0,3)),
    ]
    n=64;qvals=[];bvals=[]
    for i in range(n):
        qvals.append(i&7);bvals.append(i>>3)
    input_q=np.array([[(v>>i)&1 for v in qvals] for i in range(4)],dtype=bool)
    input_b=np.array([[(v>>i)&1 for v in bvals] for i in range(3)],dtype=bool)
    for mode in ("direct","accumulate","memo","memo_delta"):
        k=tmp_path/(mode+".kmb");p=tmp_path/(mode+".kmx")
        r=write_kmx(p,gates,4,mode,4);c,actual=export_kmb(p,k)
        assert r["native_instructions"]==actual["native_instructions"]
        off=r["classical_offset"];sim=km.Simulator(batch_size=n,seed=464900)
        sim.use_same_registers_as(c)
        qq=km.array([km.q(i) for i in range(4)]);bb=km.array([km.b(i+off) for i in range(3)])
        sim.write_across_shots(qq,input_q);sim.write_across_shots(bb,input_b);sim.do(c)
        out=sim.read_across_shots(qq);phase=sim.read_phase_flipped_across_shots()
        bc=sim.read_across_shots(bb);last=sim.read_across_shots(km.array([km.b(3+off)]))[0]
        for j,(x,m) in enumerate(zip(qvals,bvals)):
            a,b,z=x&1,(x>>1)&1,(x>>2)&1;u,v,w=m&1,(m>>1)&1,(m>>2)&1
            s=a&v;z^=a&(u^v^w);s^=b&z&(u^v^w);s^=a&b&(v&w^w)
            if u:z^=b&(v^w);v^=w;s^=b&z&(v^w)
            z^=b&(u^v^w);s^=w
            z^=a&(u^int(last[j]))
            assert list(out[:,j])==[a,b,z,0]
            assert bool(phase[j])==bool(s) and list(bc[:,j])==[u,v,w]
        if off:assert not sim.read_across_shots(km.array([km.b(i) for i in range(off)])).any()
