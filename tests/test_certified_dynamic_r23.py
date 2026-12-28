import random,unittest,math
import numpy as np
from axiom_gtc.certified_dynamic_circuit import replay_dynamic,dynamic_observable_cone
from test_continuous_heisenberg_r21 import dense_reference

def pauli(n,x,z):
    out=np.zeros((1<<n,1<<n),complex)
    for k in range(1<<n):
        out[k^x,k]=(1j)**((x&z).bit_count()%4)*(-1 if (k&z).bit_count()&1 else 1)
    return out

def density_reference(n,clbits,ops,basis=0):
    # Independent density-channel propagation; merges classical histories
    # incoherently and uses explicit Kraus projectors.
    m=1<<n;v=np.zeros(m);v[basis]=1.;branches={0:np.outer(v,v).astype(complex)}
    matrix_cache={}
    def U(row):
        row=tuple(row)
        if row not in matrix_cache:
            matrix_cache[row]=np.stack([dense_reference(n,[row],i) for i in range(m)],axis=1)
        return matrix_cache[row]
    for op,*w in ops:
        if op in ("M","RESET"):
            q=w[0];out={}
            for bits,rho in branches.items():
                for v in (0,1):
                    mask=np.array([i>>q&1==v for i in range(m)],float)
                    rr=mask[:,None]*rho*mask[None,:]
                    bb=bits
                    if op=="M":bb=(bits&~(1<<w[1]))|(v<<w[1])
                    if op=="RESET" and v:
                        x=pauli(n,1<<q,0);rr=x@rr@x
                    out[bb]=out.get(bb,0)+rr
            branches=out
        elif op in ("IF","IF_MASK"):
            c,v,row=w;u=U(row)
            mask,value=(1<<c,v<<c) if op=="IF" else (c,v)
            branches={b:(u@rho@u.conj().T if b&mask==value else rho) for b,rho in branches.items()}
        else:
            u=U((op,*w));branches={b:u@rho@u.conj().T for b,rho in branches.items()}
    return branches

def density_expectation(branches,n,x,z,c):
    P=pauli(n,x,z)
    return sum((-1 if (b&c).bit_count()&1 else 1)*np.trace(rho@P).real for b,rho in branches.items())

class CertifiedDynamicTest(unittest.TestCase):
    def assert_bound(self,r,a):
        self.assertLessEqual(r["lower"]-2e-12,a);self.assertGreaterEqual(r["upper"]+2e-12,a)

    def test_exact_teleportation_and_reset(self):
        ops=[("RY",0,.73),("RZ",0,.31),("H",1),("CX",1,2),("CX",0,1),("H",0),
             ("M",0,0),("M",1,1),("IF",1,1,("X",2)),("IF",0,1,("Z",2)),("RESET",0),("RESET",1)]
        q=replay_dynamic(3,2,ops);self.assertIsNone(q.refusal)
        rho=density_reference(3,2,ops)
        for x,z in [(4,0),(0,4),(4,4)]:
            v=density_expectation(rho,3,x,z,0);self.assert_bound(q.expectation(x,z),v)
        for m in range(4):self.assert_bound(q.probability(3,m),.25)
        c=dynamic_observable_cone(3,2,ops,[(4,0),(0,4),(4,4)],classical_mask=3)
        self.assertGreaterEqual(c["removed"],2)
        r=replay_dynamic(3,2,c["program"])
        for x,z in [(4,0),(0,4),(4,4)]:
            self.assert_bound(r.expectation(x,z),density_expectation(rho,3,x,z,0))

    def test_random_conditional_channel_and_cone(self):
        rng=random.Random(310)
        for j in range(12):
            n=3;ops=[]
            for i in range(20):
                k=rng.randrange(7)
                if k==0:ops.append(("H",rng.randrange(n)))
                elif k==1:ops.append(("CX",*rng.sample(range(n),2)))
                elif k==2:ops.append(("M",rng.randrange(n),rng.randrange(2)))
                elif k==3:ops.append(("RESET",rng.randrange(n)))
                elif k==4:ops.append(("IF",rng.randrange(2),rng.randrange(2),("RY",rng.randrange(n),rng.uniform(-1.,1.))))
                elif k==5:ops.append(("R",rng.randrange(8),rng.randrange(8),rng.uniform(-1.,1.)))
                else:ops.append(("S",rng.randrange(n)))
            basis=rng.randrange(8);raw=replay_dynamic(n,2,ops,basis=basis,max_coefficients=16384)
            ref=density_reference(n,2,ops,basis)
            for _ in range(4):
                x,z,c=rng.randrange(8),rng.randrange(8),rng.randrange(4)
                cone=dynamic_observable_cone(n,2,ops,[(x,z)],classical_mask=c)
                opt=replay_dynamic(n,2,cone["program"],basis=basis,max_coefficients=16384)
                want=density_expectation(ref,n,x,z,c)
                self.assert_bound(raw.expectation(x,z,classical_mask=c),want)
                self.assert_bound(opt.expectation(x,z,classical_mask=c),want)

    def test_multi_bit_classical_condition(self):
        ops=[("X",0),("X",1),("M",0,0),("M",1,1),
             ("IF_MASK",3,3,("X",2)),("IF_MASK",3,1,("X",2))]
        ref=density_reference(3,2,ops);raw=replay_dynamic(3,2,ops)
        self.assert_bound(raw.expectation(0,4),-1.)
        cone=dynamic_observable_cone(3,2,ops,[(0,4)])
        opt=replay_dynamic(3,2,cone["program"])
        self.assert_bound(opt.expectation(0,4),density_expectation(ref,3,0,4,0))
    def test_resource_rejection(self):
        r=replay_dynamic(2,1,[("H",0),("M",0,0)],max_coefficients=4)
        self.assertEqual(r.refusal,"branch cap")
        self.assertFalse(r.expectation(0,1)["admitted"])
        with self.assertRaises(ValueError):dynamic_observable_cone(2,1,[("M",3,0)],[(0,1)])

if __name__=="__main__":unittest.main()
