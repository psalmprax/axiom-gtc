import math,random,unittest
import numpy as np
from axiom_gtc.continuous_heisenberg import (
    PhaseAngle,certified_trig,compile_continuous,expectation,_discard_bound,
)

def dense_reference(n,ops,basis=0):
    # Independent statevector gate replay, physical qubit 0 = low bit.
    v=np.zeros(1<<n,complex);v[basis]=1
    idx=np.arange(len(v),dtype=np.int64)
    def pauli(x,z):
        phase=np.array([(-1)**((int(i)&z).bit_count()&1) for i in idx],complex)
        out=np.empty_like(v);out[idx^x]=(1j)**((x&z).bit_count()%4)*phase*v
        return out
    for op,*w in ops:
        if op in ("R","RX","RY","RZ","T","TDG"):
            if op=="R":x,z,theta=w
            else:
                q=w[0];x=(1<<q) if op in ("RX","RY") else 0
                z=(1<<q) if op in ("RY","RZ","T","TDG") else 0
                theta=PhaseAngle.pi(1 if op=="T" else -1,4) if op in ("T","TDG") else w[1]
            ang=theta.as_float() if isinstance(theta,PhaseAngle) else theta
            v=math.cos(ang/2)*v-1j*math.sin(ang/2)*pauli(x,z)
        elif op=="H":
            bit=1<<w[0];l=idx[(idx&bit)==0];r=l|bit
            a,b=v[l].copy(),v[r].copy();v[l]=(a+b)/np.sqrt(2);v[r]=(a-b)/np.sqrt(2)
        elif op in ("S","SDG"):
            v[(idx&(1<<w[0]))!=0]*=1j if op=="S" else -1j
        elif op in ("X","Y","Z"):
            v=pauli((1<<w[0]) if op!="Z" else 0,(1<<w[0]) if op!="X" else 0)
        elif op in ("CX","CNOT"):
            bit=1<<w[1];l=idx[((idx&(1<<w[0]))!=0)&((idx&bit)==0)];r=l|bit
            v[l],v[r]=v[r].copy(),v[l].copy()
        elif op=="CZ":v[((idx&(1<<w[0]))!=0)&((idx&(1<<w[1]))!=0)]*=-1
        elif op=="SWAP":
            a,b=1<<w[0],1<<w[1];l=idx[((idx&a)!=0)&((idx&b)==0)];r=l^a^b
            v[l],v[r]=v[r].copy(),v[l].copy()
        else:raise ValueError(op)
    return v

def dense_expect(v,x,z):
    idx=np.arange(len(v),dtype=np.int64)
    ph=np.array([(-1)**((int(i)&z).bit_count()&1) for i in idx],complex)
    return float(np.sum(np.conjugate(v[idx^x])*ph*v*(1j)**((x&z).bit_count()%4)).real)

class ContinuousHeisenbergTest(unittest.TestCase):
    def in_bound(self,r,x,tol=2e-12):
        self.assertLessEqual(r["lower"]-tol,x);self.assertLessEqual(x,r["upper"]+tol)

    def test_exact_trig_cardinals_and_large_angles(self):
        for k in range(-8,9):
            c,s=certified_trig(PhaseAngle.pi(k,2))
            self.assertEqual(c[0],c[1]);self.assertEqual(s[0],s[1])
            self.assertAlmostEqual(c[0],math.cos(k*math.pi/2));self.assertAlmostEqual(s[0],math.sin(k*math.pi/2))
        for x in (-1000.,-3.1,-.0001,0.,.9,3.141,1000.):
            c,s=certified_trig(PhaseAngle.radians(x))
            self.assertLessEqual(c[0]-1e-14,math.cos(x));self.assertLessEqual(math.cos(x),c[1]+1e-14)
            self.assertLessEqual(s[0]-1e-14,math.sin(x));self.assertLessEqual(math.sin(x),s[1]+1e-14)

    def test_random_noncommuting_cliffords_and_phases(self):
        r=random.Random(92113)
        for n in (2,3,4):
            for _ in range(6):
                ops=[]
                for j in range(20):
                    op=r.choice(("H","S","Y","SDG","CX","CZ","SWAP","R","R","T"))
                    if op in ("CX","CZ","SWAP"):ops.append((op,*r.sample(range(n),2)))
                    elif op=="R":ops.append((op,r.randrange(1<<n),r.randrange(1<<n),r.uniform(-3.,3.)))
                    else:ops.append((op,r.randrange(n)))
                b=r.randrange(1<<n);v=dense_reference(n,ops,b)
                p=compile_continuous(n,ops)
                for j in range(5):
                    x,z=r.randrange(1<<n),r.randrange(1<<n)
                    ref=dense_expect(v,x,z)
                    for reach,quot,factor in ((False,False,False),(True,False,False),(True,True,False),(True,True,True)):
                        res=expectation(p,x,z,basis=b,reachability=reach,quotient=quot,factorize=factor)
                        self.assertTrue(res["admitted"]);self.in_bound(res,ref)

    def test_exact_alias_and_fold(self):
        ops=[("RY",1,PhaseAngle.pi(1,7)),("RZ",0,PhaseAngle.pi(1,9)),
             ("RY",1,PhaseAngle.pi(-1,7)),("RZ",0,PhaseAngle.pi(-1,9))]
        p=compile_continuous(2,ops);self.assertEqual(len(p.rotations),0)
        self.assertEqual(expectation(p,0,3)["lower"],1.)
        self.assertEqual(expectation(p,3,0)["upper"],0.)

    def test_certified_approx_and_rejection(self):
        r=random.Random(441)
        ops=[("R",r.randrange(1<<6),r.randrange(1<<6),r.uniform(-1,1)) for _ in range(30)]
        p=compile_continuous(6,ops);v=dense_reference(6,ops)
        for cap in (1,4,16):
            ref=dense_expect(v,0,1)
            q=expectation(p,0,1,max_terms=cap,tolerance=1e-12)
            self.in_bound(q,ref)
            if q["diameter"]>1e-12:self.assertFalse(q["admitted"])
        q=expectation(p,0,1,max_work=1,tolerance=1e-8)
        self.assertTrue(q["work_limit"]);self.assertFalse(q["admitted"])

    def test_anticommuting_bound(self):
        # X,Y,Z on one qubit have exact spectral norm sqrt(1+4+9).
        items=[((1,0),(1.,1.)),((1,1),(2.,2.)),((0,1),(3.,3.))]
        b,l,g=_discard_bound(items,True)
        self.assertGreaterEqual(b,math.sqrt(14));self.assertLess(b,l)
        self.assertEqual(g,1)

    def test_factorized_bell64(self):
        n=64;ops=[]
        for i in range(32):
            ops.extend([("H",i),("CX",i,i+32),("RZ",i,PhaseAngle.pi(1,11))])
        p=compile_continuous(n,ops)
        # Z_i Z_partner stays +1 for each entangled pair.
        r=expectation(p,0,(1<<64)-1)
        self.in_bound(r,1.);self.assertTrue(r["admitted"])

    def test_invalid_args(self):
        for ops in [(("BAD",0),),(("RX",2,1.),),(("R",16,1,1.),)]:
            with self.assertRaises(ValueError):compile_continuous(2,ops)
        with self.assertRaises(ValueError):expectation(compile_continuous(2,[]),1,0,quotient=True,reachability=False)


class SliceAndRefinementTest(unittest.TestCase):
    def test_operator_slice_all_basis_and_coherent_vectors(self):
        from axiom_gtc.continuous_heisenberg import observable_slice
        ops=[("H",0),("CX",0,1),("RX",2,.33),("RZ",0,.45),
             ("R",3,4,.9),("RY",1,.71),("CX",2,3),("RZ",3,.29)]
        p=compile_continuous(4,ops)
        def matrix(cols):return np.stack(cols,axis=1)
        U=matrix([dense_reference(4,ops,b) for b in range(16)])
        for x,z in ((0,1),(3,2),(4,7)):
            s=observable_slice(p,x,z)
            sliced=[("R",a,b,t) for (a,b),t in s["rotations"]]
            V=matrix([dense_reference(4,sliced,b) for b in range(16)])
            def pauli(a,b):
                M=np.zeros((16,16),complex)
                for k in range(16):M[k^a,k]=(1j)**((a&b).bit_count()%4)*(-1 if (k&b).bit_count()&1 else 1)
                return M
            got=s["sign"]*V.conj().T@pauli(*s["readout"])@V
            ref=U.conj().T@pauli(x,z)@U
            self.assertLess(float(np.max(np.abs(got-ref))),1e-12)

    def test_refinement_monotone(self):
        from axiom_gtc.continuous_heisenberg import adaptive_expectation
        r=random.Random(44)
        ops=[("R",r.randrange(32),r.randrange(32),r.uniform(-.6,.6)) for _ in range(20)]
        p=compile_continuous(5,ops);v=dense_reference(5,ops)
        a=adaptive_expectation(p,0,1,initial_terms=4,max_terms=256,tolerance=1e-8)
        self.assertLessEqual(a["lower"]-2e-12,dense_expect(v,0,1))
        self.assertGreaterEqual(a["upper"]+2e-12,dense_expect(v,0,1))
        widths=[q["diameter"] for q in a["attempts"]]
        self.assertEqual(widths,sorted(widths,reverse=True))

if __name__=="__main__":unittest.main()
