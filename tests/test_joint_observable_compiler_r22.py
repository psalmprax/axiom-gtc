import random,unittest
import numpy as np
from axiom_gtc.joint_observable_compiler import (
    commuting_readout,group_observables,joint_observable_slice,primitive_operator_cone,symplectic,plan_score,select_resource_plan,
)
from axiom_gtc.continuous_heisenberg import compile_continuous
from axiom_gtc.exact_frame_simulator import Pauli
from axiom_gtc.exact_symmetry_gate_filter import conjugate_forward
from test_continuous_heisenberg_r21 import dense_reference,dense_expect

class JointObservableTest(unittest.TestCase):
    def matrix(self,n,ops):
        return np.stack([dense_reference(n,ops,i) for i in range(1<<n)],axis=1)
    def pauli(self,n,x,z):
        out=np.zeros((1<<n,1<<n),complex)
        for k in range(1<<n):out[k^x,k]=(1j)**((x&z).bit_count()%4)*(-1 if (k&z).bit_count()&1 else 1)
        return out
    def test_commuting_nonlocal_readout(self):
        for labels in ((((3,0),1),((0,3),-1),((3,3),1)),
                       (((3,3),1),((1,1),1),((2,2),1)),
                       (((0,0),-1),((1,0),1),((2,0),-1))):
            c=commuting_readout(2,labels)
            u=self.matrix(2,c.gates)
            for ((x,z),s),mask,sign in zip(labels,c.z_masks,c.signs):
                self.assertLess(float(np.max(abs(u@(s*self.pauli(2,x,z))@u.conj().T-sign*self.pauli(2,0,mask)))),1e-12)

    def test_random_commuting_groups(self):
        r=random.Random(222)
        for n in (3,5,8):
            for _ in range(10):
                ps=[Pauli(0,1<<i) for i in range(n)]
                for j in range(15):
                    op=r.choice(("H","S","CX"));w=r.sample(range(n),2 if op=="CX" else 1)
                    ps=[conjugate_forward(p,op,*w) for p in ps]
                labels=[((v.x,v.z),-1 if (v.p-(v.x&v.z).bit_count())&2 else 1) for v in ps]
                chart=commuting_readout(n,labels)
                for v,m,s in zip(ps,chart.z_masks,chart.signs):
                    for op,*w in chart.gates:v=conjugate_forward(v,op,*w)
                    self.assertEqual((v.x,v.z,v.p),(0,m,2 if s<0 else 0))

    def test_joint_operator_identity_and_conventional_cone(self):
        n=4;ops=[("H",0),("CX",0,1),("R",2,2,.37),("R",4,0,.33),("R",0,3,.43),
                  ("S",3),("R",1,4,.27),("CX",1,2),("R",0,8,.13)]
        obs=((0,1),(0,3),(4,0))
        c=compile_continuous(n,ops)
        s=joint_observable_slice(c,obs)
        V=self.matrix(n,[("R",x,z,a) for (x,z),a in s["rotations"]])
        U=self.matrix(n,ops)
        primitive=primitive_operator_cone(n,ops,obs)
        W=self.matrix(n,primitive["program"])
        for (x,z),((a,b),sign) in zip(obs,s["readouts"]):
            goal=U.conj().T@self.pauli(n,x,z)@U
            self.assertLess(float(np.max(abs(goal-sign*V.conj().T@self.pauli(n,a,b)@V))),1e-12)
            self.assertLess(float(np.max(abs(goal-W.conj().T@self.pauli(n,x,z)@W))),1e-12)

    def test_grouping_and_reject(self):
        obs=((3,0),(0,3),(1,0),(0,1))
        for mode in (False,True):
            groups=group_observables(obs,commuting=mode)
            self.assertEqual(sorted(i for g in groups for i in g),list(range(len(obs))))
            for g in groups:
                self.assertTrue(all(not symplectic(obs[i],obs[j]) for i in g for j in g))
        with self.assertRaises(ValueError):commuting_readout(2,[((1,0),1),((0,1),1)])

    def test_score_prefers_depth_when_requested(self):
        one={"cx":2,"total_gates":4,"max_depth":8,"settings":1}
        two={"cx":6,"total_gates":9,"max_depth":3,"settings":1}
        self.assertLess(plan_score(one,"cx"),plan_score(two,"cx"))
        self.assertLess(plan_score(two,"depth"),plan_score(one,"depth"))
    def test_bad_primitive_rejected_even_when_irrelevant(self):
        for row in (("R",0,1,float("nan")),("R",0,0,"bad"),("MEASURE",1)):
            with self.assertRaises(ValueError):
                primitive_operator_cone(2,[row],((0,0),))
    def test_matched_settings_and_strict_pareto(self):
        conventional={"cx":12,"total_gates":20,"max_depth":8,"depth_sum":16,"settings":2}
        cheaper_more_settings={"cx":2,"total_gates":7,"max_depth":3,"depth_sum":9,"settings":3}
        cheaper_deeper={"cx":8,"total_gates":18,"max_depth":10,"depth_sum":20,"settings":2}
        self.assertIs(select_resource_plan(conventional,[cheaper_more_settings,cheaper_deeper]),cheaper_deeper)
        self.assertIs(select_resource_plan(conventional,[cheaper_more_settings,cheaper_deeper],strict_pareto=True),conventional)

if __name__=="__main__":unittest.main()
