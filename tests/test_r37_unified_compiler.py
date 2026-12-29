import json,unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
from axiom_gtc.continuous_heisenberg import PhaseAngle as A,compile_continuous,expectation
from axiom_gtc.certified_affine_state import prepare_affine
from axiom_gtc.r37_bidirectional import plan,verify_plan,execute,unified_expectations,correlation_batch
from axiom_gtc.r37_qubitized_qsp import filtered_sector
from axiom_gtc.r37_unified_compiler import compile_task

ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/'native/r37_observables/bin/linux-x86_64/libr37_correlations.so'
class UnifiedTests(unittest.TestCase):
    def test_native_phase_and_walsh(self):
        p=compile_continuous(4,[('H',0),('R',3,7,A.pi(1,7)),('CX',0,2),('R',5,9,A.pi(2,11)),('R',8,3,A.pi(1,5)),('S',1)])
        obs=[(x,z) for x in range(16) for z in range(16)]
        s=prepare_affine(p,basis=5,max_coefficients=64)
        d,_=correlation_batch(s,obs,force_direct=True)
        for lib in (None,LIB):
            if lib is not None and not lib.exists():continue
            w,r=correlation_batch(s,obs,library=lib)
            for k in d:self.assertLessEqual(max(d[k][0],w[k][0]),min(d[k][1],w[k][1])+1e-12)

    def test_cut_certificate_and_budget(self):
        p=compile_continuous(5,[('R',1<<i,1<<((i+1)%5),A.pi(1,7)) for i in range(5)])
        obs=[(0,1),(3,3),(7,1)]
        x,err=plan(p,obs,max_coefficients=8);self.assertIsNotNone(x);self.assertTrue(verify_plan(p,obs,x))
        self.assertFalse(verify_plan(p,obs,replace(x,cut=x.cut+1)))
        y=execute(x,max_coefficients=8);self.assertTrue(y['admitted'])
        q,err=plan(p,obs,max_coefficients=1,max_batch_terms=1,max_plan_work=1);self.assertIsNone(q)
        self.assertTrue(err['reason'])

    def test_lcu_qsp_complex(self):
        r=json.loads((ROOT/'benchmarks/r36_qsvt/receipt.json').read_text())
        s=next(x for x in r['results'] if x['degree']==19);p=np.array(s['phases']);c=np.array(s['coefficients'])
        terms=[(1.,1,1),(.5,2,0),(.25,0,3),(10.,0,4),(-10.,0,12)]
        v=np.array([1.,2j,3j,4.],complex);v/=np.linalg.norm(v)
        y,info=filtered_sector(4,terms,0,v,p,c)
        self.assertTrue(np.all(np.isfinite(y)));self.assertLess(info['alpha'],info['original_alpha'])
        self.assertAlmostEqual(info['coherence_branch_norm'],1.,places=9)
        with self.assertRaises(ValueError):filtered_sector(4,terms,0,v,p+1,c)

    def test_typed_routes(self):
        o=compile_task("observables",payload=dict(n=2,gates=[('H',0),('CX',0,1)],observables=[(0,3),(3,0)]))
        self.assertTrue(o['admitted']);self.assertAlmostEqual(o['results'][0]['estimate'],1.)
        f=compile_task("coset-fourier",payload=dict(m=2,n=2,generators=[[1,0]],cosets=[((0,0),1)],frequencies=[(1,0),(0,0)]))
        self.assertEqual(f['polynomials'][0],(0,))
        q=compile_task("spectral-search",payload=dict(m=2,n=3,modes=[[1,0,0],[0,1,0]],weights=[1,-1]))
        self.assertEqual(q['certificate'].optimum_twice,4)
        g=compile_task("amplification",payload=dict(initial=np.full(4,.5),marked=np.array([True,False,False,False]),iterations=1))
        self.assertAlmostEqual(g['marked_probability'],1.)
        walk=compile_task("walk",payload=dict(groups=(3,),anchor=0,marked=frozenset({(0,)}),steps=3))
        self.assertTrue(0<=walk['marked_probability']<=1)
        with self.assertRaises(ValueError):compile_task("magic_universal",payload={})
        for kind in ("hamiltonian","phase-estimation"):
            base=dict(n=2,terms=[(1.,1,0)],vector=[1,0])
            base.update(t=.3) if kind=="hamiltonian" else base.update(phase_qubits=3)
            self.assertTrue(compile_task(kind,payload=base)['admitted'])

if __name__=="__main__":unittest.main()
