import unittest,random
import numpy as np
from axiom_gtc.rolling_pauli_frame import rolling_frame,rotation_charts,_apply,rolling_full_unitary_candidates
from axiom_gtc.exact_frame_simulator import Pauli
from axiom_gtc.continuous_heisenberg import compile_continuous,PhaseAngle
from axiom_gtc.joint_observable_compiler import commuting_readout

def pauli(n,x,z):
    m=np.zeros((1<<n,1<<n),complex)
    for i in range(1<<n):m[i^x,i]=(1j)**((x&z).bit_count()+2*((z&i).bit_count()&1))
    return m

def unitary(n,ops):
    f=np.eye(1<<n,dtype=complex)
    for op,*w in ops:
        if op=="R":
            x,z,a=w;a=a.as_float() if isinstance(a,PhaseAngle) else a
            g=np.cos(a/2)*np.eye(1<<n)-1j*np.sin(a/2)*pauli(n,x,z)
        elif op=="H":g=(pauli(n,1<<w[0],0)+pauli(n,0,1<<w[0]))/np.sqrt(2)
        elif op in ("S","SDG"):
            g=np.diag([(1j if op=="S" else -1j) if i>>w[0]&1 else 1 for i in range(1<<n)])
        elif op=="CX":
            g=np.zeros_like(f)
            for i in range(1<<n):g[i^((1<<w[1]) if i>>w[0]&1 else 0),i]=1
        else:raise ValueError(op)
        f=g@f
    return f

class TestRolling(unittest.TestCase):
    def test_all_charts(self):
        for x in range(16):
            for z in range(16):
                if not x|z:continue
                for pivot,gates,_ in rotation_charts(x,z):
                    self.assertEqual(_apply(Pauli(x,z,(x&z).bit_count()),gates),Pauli(0,1<<pivot))
    def test_operator_and_full_restore(self):
        r=random.Random(921)
        for n in (2,3,4):
            for _ in range(12):
                rots=tuple(((r.randrange(1<<n),r.randrange(1<<n)),r.uniform(-2,2)) for j in range(12))
                rots=tuple((p,a) for p,a in rots if p!=(0,0))
                obs=(((0,1),-1),((0,2),1))
                u=unitary(n,[("R",*p,a) for p,a in rots])
                for mode in ("cx","depth"):
                    plan=rolling_frame(n,rots,obs,mode=mode)
                    self.assertTrue(plan["admitted"])
                    v=unitary(n,plan["program"])
                    for (p,s),(q,t) in zip(obs,plan["readouts"]):
                        np.testing.assert_allclose(s*u.conj().T@pauli(n,*p)@u,t*v.conj().T@pauli(n,*q)@v,atol=2e-13)
                    full=rolling_frame(n,rots,obs,mode=mode,restore_final=True)
                    np.testing.assert_allclose(unitary(n,full["program"]),u,atol=2e-13)
    def test_window_restore(self):
        ops=(("H",0),("CX",0,1),("R",3,1,.43),("R",2,3,-.25),("S",1),("R",1,0,.7),("CX",1,2),("R",7,3,.1))
        target=unitary(3,ops)
        for p in rolling_full_unitary_candidates(3,ops,windows=(2,4,8)).values():
            got=unitary(3,p["program"]); phase=np.vdot(target,got);np.testing.assert_allclose(got,target*phase/abs(phase),atol=2e-13)
    def test_refusal(self):
        self.assertFalse(rolling_frame(4,(((7,3),.4),),(((0,1),1),),max_checks=1)["admitted"])
        self.assertFalse(rolling_frame(4,(((7,3),.4),),(((0,1),1),),max_gate_conjugations=1)["admitted"])
