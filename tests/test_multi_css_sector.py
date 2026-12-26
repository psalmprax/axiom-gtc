import unittest
import numpy as np
from axiom_gtc.multi_css_sector import MultiCSSCode,MultiCSSDecoder,MultiCSSSector


class MultiCSSSectorTests(unittest.TestCase):
    def test_dense_physical_signed_frame_and_logical_gate(self):
        c=MultiCSSCode(6,(3,),(3,16,32),(4,8),(4,8))
        rng=np.random.default_rng(433)
        a=rng.normal(size=4)+1j*rng.normal(size=4);a/=np.linalg.norm(a)
        sector=MultiCSSSector(c,a)
        ref=np.zeros(64,complex)
        for j in range(4):
            ref[j*4]=ref[(j*4)^3]=a[j]/np.sqrt(2)
        for _ in range(30):
            x,z=(int(rng.integers(64)) for _ in range(2))
            v=np.zeros_like(ref)
            for i,b in enumerate(ref):
                v[i^x]=(-1)**((i&z).bit_count())*b
            sector.pauli(x,z);ref=v
            np.testing.assert_allclose([sector.amplitude(i) for i in range(64)],ref,atol=1e-12)
            np.testing.assert_allclose([sector.materialize().get(i,0) for i in range(64)],ref,atol=1e-12)
        q=MultiCSSSector(c,a).pauli(4^8,4)
        before=[q.amplitude(i) for i in range(64)];q.canonicalize()
        np.testing.assert_allclose([q.amplitude(i) for i in range(64)],before)
        h=np.array([[1,1],[1,-1]])/np.sqrt(2)
        q=MultiCSSSector(c,a).logical(h,(1,))
        np.testing.assert_allclose(q.state,np.kron(h,np.eye(2))@a)
        cx=np.eye(4)[[0,3,2,1]]
        q=MultiCSSSector(c,a).logical(cx,(1,0))
        np.testing.assert_allclose(q.state,a[[0,1,3,2]])

    def test_two_steane_blocks_recovery(self):
        h=(0b1010101,0b1100110,0b1111000)
        rows=h+tuple(v<<7 for v in h)
        c=MultiCSSCode(14,rows,rows,(127,127<<7),(127,127<<7))
        d=MultiCSSDecoder(c,1,1)
        rng=np.random.default_rng(434);a=rng.normal(size=4)+1j*rng.normal(size=4);a/=np.linalg.norm(a)
        for i in range(14):
            for x,z in [(1<<i,0),(0,1<<i),(1<<i,1<<i)]:
                q=MultiCSSSector(c,a).pauli(x,z);self.assertIsNotNone(q.correct(d));np.testing.assert_allclose(q.state,a*(-1 if x&z else 1))
        q=MultiCSSSector(c,a).pauli(c.lx[1],0)
        self.assertEqual(q.syndrome(),(0,0));q.correct(d)
        np.testing.assert_allclose(q.state,a[[2,3,0,1]])
        # Logical action survives zero syndrome.
        self.assertFalse(np.allclose(q.state,a))

    def test_guards_and_abstention(self):
        with self.assertRaises(ValueError):MultiCSSCode(2,(),(),(1,2),(1,1))
        c=MultiCSSCode(3,(),(3,),(3,4),(1,4))
        d=MultiCSSDecoder(c,1,1)
        q=MultiCSSSector(c).pauli(z=1);self.assertIsNone(q.correct(d));self.assertEqual(q.z,1)
        q=MultiCSSSector(c).pauli(x=1)
        with self.assertRaises(ValueError):q.logical(np.eye(2),(0,))
        with self.assertRaises(ValueError):MultiCSSDecoder(c,1,1,max_patterns=1)
        # 64 physical, 8 logical, dense support vastly above cap.
        c=MultiCSSCode(64,tuple(1<<i for i in range(56)),(),tuple(1<<i for i in range(56,64)),tuple(1<<i for i in range(56,64)))
        q=MultiCSSSector(c)
        self.assertEqual(q.support,1<<56)
        with self.assertRaises(ValueError):q.materialize()
        self.assertEqual(q.amplitude(0),2.**-28)
        self.assertEqual(q.amplitude(1<<63),0j)

    def test_selected_high_rate_12_logical_circuit(self):
        from axiom_gtc.highrate_css64 import highrate_css64
        c=highrate_css64();self.assertEqual((c.n,c.k,len(c.sx),len(c.sz)),(64,12,18,34))
        d=MultiCSSDecoder(c,3,3)
        rng=np.random.default_rng(435)
        a=rng.normal(size=4096)+1j*rng.normal(size=4096);a/=np.linalg.norm(a)
        q=MultiCSSSector(c,a);ref=a.copy()
        for step in range(24):
            sites=tuple(map(int,rng.choice(12,1+step%2,replace=False)))
            dim=1<<len(sites)
            raw=rng.normal(size=(dim,dim))+1j*rng.normal(size=(dim,dim))
            u,_=np.linalg.qr(raw)
            out=np.zeros_like(ref)
            # independent scalar bit permutation applies local gate.
            for i,b in enumerate(ref):
                col=sum(((i>>site)&1)<<j for j,site in enumerate(sites))
                for row in range(dim):
                    dest=i
                    for j,site in enumerate(sites):
                        if (row^col)>>j&1:dest ^= 1<<site
                    out[dest]+=u[row,col]*b
            q.logical(u,sites);ref=out
            np.testing.assert_allclose(q.state,ref,rtol=0,atol=2e-15)
        self.assertEqual(q.support,1<<30)
        with self.assertRaises(ValueError):q.materialize()
        # Explicit encoded index via independent xor of generator coefficients.
        for _ in range(128):
            branch=int(rng.integers(4096));coeff=int(rng.integers(1<<18))
            word=0
            for i,m in enumerate(c.lx):
                if branch>>i&1:word^=m
            for i,m in enumerate(c.sx):
                if coeff>>i&1:word^=m
            self.assertAlmostEqual(q.amplitude(word),ref[branch]*2.**-9,places=14)
        # Exact low-weight X and Z sectors; scalar independent signature and
        # logical character check on every chosen recovery.
        panel=[(1<<i,0) for i in range(64)]+[(0,1<<i) for i in range(64)]+[(1<<i,1<<i) for i in range(64)]
        for _ in range(100):
            panel.append(tuple(sum(1<<int(i) for i in rng.choice(64,3,replace=False)) for _ in range(2)))
        for x,z in panel:
            t=MultiCSSSector(c,ref).pauli(x,z)
            syn=tuple(sum(((mask&r).bit_count()&1)<<i for i,r in enumerate(rows)) for mask,rows in ((x,c.sz),(z,c.sx)))
            self.assertEqual(t.syndrome(),syn)
            rep=d.representative(syn);self.assertIsNotNone(rep)
            for mask,rows in ((x^rep[0],c.lz),(z^rep[1],c.lx)):
                self.assertTrue(all((mask&r).bit_count()%2==0 for r in rows))
            t.correct(d)
            np.testing.assert_allclose(t.state,ref*(-1 if ((x&rep[1]).bit_count()&1) else 1),rtol=0,atol=2e-15)
        # Inject each logical X/Z in isolation, all remain undetected by syndrome.
        for j in range(12):
            t=MultiCSSSector(c,ref).pauli(c.lx[j],0)
            self.assertEqual(t.syndrome(),(0,0));t.correct(d)
            np.testing.assert_allclose(t.state,ref[np.arange(4096)^(1<<j)])
            t=MultiCSSSector(c,ref).pauli(0,c.lz[j])
            self.assertEqual(t.syndrome(),(0,0));t.correct(d)
            np.testing.assert_allclose(t.state,ref*np.where(np.arange(4096)&(1<<j),-1,1))
