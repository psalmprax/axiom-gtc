import math,random,unittest
from dataclasses import replace
import numpy as np
from axiom_gtc.continuous_heisenberg import compile_continuous
from axiom_gtc.r37_external_factored import prepare_factored_affine,discover_factor_plan,verify_factor_plan,certified_query_slice,expectation_query_factored
from axiom_gtc.certified_affine_state import prepare_affine
from axiom_gtc.exact_frame_simulator import Pauli
from axiom_gtc.exact_symmetry_gate_filter import conjugate_forward

def _apply(v,x,z):
    out=np.zeros_like(v)
    for k,a in enumerate(v):out[k^x]+=a*(1j**((x&z).bit_count()%4))*(-1 if (k&z).bit_count()%2 else 1)
    return out

def _direct(n,rot,basis=0):
    v=np.zeros(1<<n,complex);v[basis]=1
    for _,x,z,a in rot:v=math.cos(a/2)*v-1j*math.sin(a/2)*_apply(v,x,z)
    return v

def _dense_expect(v,x,z):return float(np.vdot(v,_apply(v,x,z)).real)

class FactoredTests(unittest.TestCase):
    def test_hidden_coordinate_and_cut(self):
        n=6
        latent=[("R",1<<q,0,.2+q*.07) for q in range(n)]
        latent.extend([("R",3,2,.61),("R",2,3,-.17),("R",12,4,.78),("R",16,32,.32),("R",48,16,-.44),
                       ("R",5,0,.318),("R",2,1,-.731),("R",16,8,.417)])
        frame=[("CX",0,3),("CX",4,1),("CX",2,0),("CX",5,4),("CX",1,2),("CX",3,5)]
        rot=[]
        for _,x,z,a in latent:
            p=Pauli(x,z,(x&z).bit_count())
            for op,*w in frame:p=conjugate_forward(p,op,*w)
            sg=-1 if (p.p-(p.x&p.z).bit_count())&3==2 else 1
            rot.append(("R",p.x,p.z,sg*a))
        program=compile_continuous(n,rot);state=prepare_factored_affine(program,max_factor_rank=2,max_branches=16)
        self.assertIsNone(state.refusal);self.assertTrue(verify_factor_plan(program,state.plan))
        self.assertGreater(state.plan.cuts,0)
        ref=_direct(n,rot)
        # Compare all Pauli expectations, including complex cross histories.
        rng=random.Random(44)
        for _ in range(120):
            x,z=rng.randrange(1<<n),rng.randrange(1<<n);r=state.expectation(x,z);e=_dense_expect(ref,x,z)
            self.assertTrue(r["admitted"]);self.assertLess(abs(r["estimate"]-e),1e-10)
            self.assertLessEqual(r["lower"]-1e-12,e);self.assertGreaterEqual(r["upper"]+1e-12,e)

    def test_nonzero_basis_and_clifford_frame(self):
        n=5;ops=[("H",1),("RX",2,.78),("CX",2,4),("RY",1,.53),("R",3,19,.49),("RZ",4,-.81),("S",2)]
        program=compile_continuous(n,ops);basis=21
        state=prepare_factored_affine(program,basis=basis,max_factor_rank=4)
        ref=prepare_affine(program,basis=basis)
        for x,z in [(0,1),(3,2),(4,16),(15,19),(31,31),(0,0)]:
            v=state.expectation(x,z);w=ref.expectation(x,z)
            self.assertLess(abs(v["estimate"]-w["estimate"]),1e-10)

    def test_certificate_tamper(self):
        p=compile_continuous(3,[("RX",q,.31) for q in range(3)]+[("R",7,1,.4)])
        plan=discover_factor_plan(p,max_factor_rank=2)
        self.assertTrue(verify_factor_plan(p,plan))
        self.assertFalse(verify_factor_plan(p,replace(plan,groups=((0,1),(1,2)))))
        r=list(plan.rotations);u,v,s,a,k=r[0];r[0]=(u,v,s*-1,a,k)
        self.assertFalse(verify_factor_plan(p,replace(plan,rotations=tuple(r))))
        self.assertFalse(verify_factor_plan(p,replace(plan,cuts=plan.cuts+1)))
        self.assertFalse(verify_factor_plan(p,replace(plan,generators=(1,1,4))))

    def test_explicit_refusal_and_exact_support_zero(self):
        p=compile_continuous(4,[("RX",q,.37) for q in range(4)]+[("R",15,0,.51)])
        s=prepare_factored_affine(p,max_factor_rank=1,max_branches=1)
        self.assertIsNotNone(s.refusal);self.assertFalse(s.expectation(0,1)["admitted"])
        q=compile_continuous(128,[("RX",127,.4),("RY",40,.7)])
        s=prepare_factored_affine(q)
        self.assertTrue(s.expectation(1,0)["exact_support_zero"])
        self.assertTrue(s.expectation(0,0)["admitted"])
        with self.assertRaises(ValueError):prepare_factored_affine(q,max_factor_rank=0)

    def test_query_cone_and_native_frame(self):
        ops=[("RY",j,.37+j*.013) for j in range(8)]
        for k in range(2):
            for j in range(k,7,2):ops.append(("CX",j,j+1))
            for j in range(8):ops.append(("RX",j,.22+j*.03))
        p=compile_continuous(8,ops);ref=prepare_affine(p)
        for q in ((0,1),(3,4),(1,0),(0,128)):
            sliced,stats=certified_query_slice(p,*q)
            self.assertGreater(stats["skipped"],0)
            a=expectation_query_factored(p,*q);b=ref.expectation(*q)
            self.assertTrue(a["admitted"]);self.assertLess(abs(a["estimate"]-b["estimate"]),1e-10)

    def test_scalar_chart(self):
        p=compile_continuous(64,[("RZ",9,.6),("RZ",11,-.7)])
        s=prepare_factored_affine(p)
        self.assertEqual(s.expectation(0,1)["estimate"],1)
        self.assertEqual(s.expectation(1,0)["estimate"],0)

if __name__=="__main__":unittest.main()
