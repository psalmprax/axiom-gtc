import json
from pathlib import Path
import unittest
from axiom_gtc.axiom_ir_ff import multiply_xor, phase_consumer

FIXTURE=json.loads((Path(__file__).parent/'fixtures/axiom_ir/field_interfaces.json').read_text())


def replay_anf(cert):
    # Independent exact Boolean ANF execution over arbitrary input banks.
    n=cert['field']['degree']; width=cert['resources']['width']
    wires=[{1<<i} for i in range(width)]; phase=set()
    def product(a,b):
        out=set()
        for x in a:
            for y in b:
                out.symmetric_difference_update((x|y,))
        return out
    for op,*q in cert['gates']:
        if op=='CX': wires[q[1]] ^= wires[q[0]]
        elif op=='CCX': wires[q[2]] ^= product(wires[q[0]],wires[q[1]])
        elif op=='CZ': phase ^= product(wires[q[0]],wires[q[1]])
        else: raise AssertionError(op)
    expected=[{1<<i} for i in range(width)]; ph=set()
    for i,row in enumerate(cert['source_tensor']):
        for j,v in enumerate(row):
            term=(1<<i)|(1<<(n+j))
            if width==3*n:
                for k in range(n):
                    if v>>k&1: expected[2*n+k].add(term)
            elif (v&cert['projection']).bit_count()&1:
                ph.add(term)
    assert wires==expected and phase==ph


def check_exact_mul_and_phase(name):
    x=FIXTURE[name]; field=x['field']; tensor=x['source_tensor']; n=field['degree']
    r=multiply_xor(field,tensor); replay_anf(r)
    assert r['resources']['width']==3*n and r['resources']['scratch']==0
    assert r['resources']['ccx']=={12:42,24:99}[n]
    for mask in (1,(1<<n)-1,1<<(n-1)):
        r=phase_consumer(field,tensor,mask);replay_anf(r)
        assert r['resources']['width']==2*n and r['resources']['ccx']==0
        assert r['resources']['cz']==n and r['interface']['requires_phase_only_consumer_proof']


class TestAxiomIRFF(unittest.TestCase):
    def test_exact_mul_and_phase(self):
        for name in FIXTURE:
            with self.subTest(name=name):
                check_exact_mul_and_phase(name)

    def test_reject_invalid_bindings(self):
        x=FIXTURE['actual24']; field=x['field']; tensor=x['source_tensor']
        bad=[r[:] for r in tensor];bad[0][0]^=1
        with self.assertRaisesRegex(ValueError,'source tensor mismatch'):multiply_xor(field,bad)
        with self.assertRaisesRegex(ValueError,'invalid modulus'):multiply_xor({**field,'polynomial':(1<<24)|1},tensor)
        with self.assertRaises(ValueError):multiply_xor({**field,'left_to_poly':[1]*24},tensor)
        with self.assertRaisesRegex(ValueError,'tower tensor mismatch'):multiply_xor(field,tensor,terms=[(1,1,1)])
        with self.assertRaises(ValueError):phase_consumer(field,tensor,0)

    def test_committed_receipts(self):
        folder=Path(__file__).parents[1]/'docs/evidence/axiom-ir-r1'
        for name in FIXTURE:
            for kind in ('mul','phase'):
                r=json.loads((folder/f'{name}-{kind}.json').read_text())
                with self.subTest(name=name,kind=kind):
                    self.assertEqual(r['source_tensor'],FIXTURE[name]['source_tensor'])
                    replay_anf(r)

    def test_scientia_transfer(self):
        path=Path(__file__).parents[1]/'docs/evidence/axiom-ir-r1/reference12-scientia-mul.json'
        r=json.loads(path.read_text()); replay_anf(r)
        fresh=multiply_xor(r['field'],r['source_tensor'],policy=r['proposal_source']['policy'],
                           seed=r['proposal_source']['seed'],terms=r['terms'])
        self.assertEqual([list(g) for g in fresh['gates']],r['gates'])
        self.assertEqual(fresh['resources'],{'width':36,'scratch':0,'cx':449,'ccx':42,'cz':0})

    def test_published_consumer_audit_does_not_admit(self):
        r=json.loads((Path(__file__).parents[1]/'docs/evidence/axiom-ir-r1/consumer-audit.json').read_text())
        self.assertEqual(sum(r['proposed_projection_scratch_wire_histogram'].values()),156)
        candidates=r['width_relevant_prioritized_candidates']
        self.assertEqual(len(candidates),2)
        self.assertEqual({tuple(c['source_range']) for c in candidates},{(112466808,112471440)})
        self.assertTrue(all(len(c['omitted_scratch_wires'])==12 for c in candidates))
        self.assertEqual(r['actual24_fixture_target_scratch_count'],0)
        self.assertEqual(r['admitted_consumer_substitutions'],0)
        self.assertFalse(r['offset_mapping_available'])
        self.assertFalse(r['whole_decoder_width_reduction'])

    def test_external_crt_independent_transfer(self):
        from axiom_gtc.axiom_ir_crt import crt42
        r=json.loads((Path(__file__).parents[1]/'docs/evidence/axiom-ir-r1/reference12-crt-mul.json').read_text())
        p=r['proposal_source']; terms=crt42(r['field']['polynomial'],p['root'],p['generator'],p['quadratics'])
        fresh=multiply_xor(r['field'],r['source_tensor'],policy=p['policy'],seed=p['seed'],terms=terms)
        replay_anf(r)
        self.assertEqual([list(g) for g in fresh['gates']],r['gates'])
        self.assertEqual(fresh['resources'],{'width':36,'scratch':0,'cx':437,'ccx':42,'cz':0})
        with self.assertRaises(ValueError):crt42(r['field']['polynomial'],p['root'],p['generator'],(0,0,1))

    def test_linear_resynthesis_matrix_controls(self):
        from axiom_gtc.axiom_ir_linear_network import resynthesize,matrix,commute_cancel
        from random import Random
        rng=Random(1701)
        for n in (3,6,12):
            ops=[('CX',*rng.sample(range(n),2)) for _ in range(40)]
            out=resynthesize(ops,n,seed=n,trials=4)
            self.assertEqual(matrix(out,n),matrix(ops,n))
            self.assertLessEqual(len(out),len(ops))
        # Same-target controlled-X operations commute; shared target as a
        # later control blocks cancellation.
        self.assertEqual(commute_cancel([('CX',0,2),('CCX',1,3,2),('CX',0,2)]),((('CCX',1,3,2),),2))
        self.assertEqual(commute_cancel([('CX',0,1),('CX',1,2),('CX',0,1)])[1],0)

    def test_linear_resynthesis_receipts(self):
        from axiom_gtc.axiom_ir_linear_network import optimize
        from axiom_gtc.axiom_ir_ff import canonical_hash,gate_resources
        folder=Path(__file__).parents[1]/'docs/evidence/axiom-ir-r1'
        for family in ('crt','scientia'):
            r=json.loads((folder/f'reference12-{family}-linear-mul.json').read_text());m=r['linear_resynthesis'];old=json.loads((folder/m['original_payload']).read_text())
            self.assertEqual(m['original_sha256'],canonical_hash(old))
            replay_anf(r)
            gates,stats=optimize(old['gates'],12,seed=m['search_seed'],trials=m['trials_per_region'])
            self.assertEqual([list(g) for g in gates],r['gates'])
            self.assertEqual(gate_resources(gates,36),r['resources'])
            self.assertEqual(stats,m['stats'])
            self.assertLess(r['resources']['cx'],old['resources']['cx'])
            self.assertEqual(r['resources']['ccx'],42)

    def test_gf24_packed_linear_exact(self):
        from axiom_gtc.axiom_ir_linear_network import pack_nonlinear,optimize
        from axiom_gtc.axiom_ir_ff import canonical_hash,gate_resources
        folder=Path(__file__).parents[1]/'docs/evidence/axiom-ir-r1'
        old=json.loads((folder/'actual24-mul.json').read_text())
        # Certify both raw migration directions and final selected whole gate list.
        for direction in ('left','right'):
            gates,s=pack_nonlinear(old['gates'],direction)
            replay_anf({**old,'gates':gates})
            self.assertEqual(len(gates),len(old['gates']))
        for family in ('linear','packed-linear','second-linear'):
            r=json.loads((folder/f'actual24-{family}-mul.json').read_text());m=r['linear_resynthesis']
            source=json.loads((folder/m['original_payload']).read_text())
            self.assertEqual(m['original_sha256'],canonical_hash(source))
            replay_anf(r)
            g=source['gates']
            if 'packing' in m and m['packing']['direction']!='none':
                g,s=pack_nonlinear(g,m['packing']['direction']);self.assertEqual(s,m['packing'])
            gates,s=optimize(g,24,seed=m['search_seed'],trials=m['trials_per_region'])
            self.assertEqual([list(g) for g in gates],r['gates']);self.assertEqual(s,m['stats'])
            self.assertEqual(gate_resources(gates,72),r['resources'])
            self.assertEqual(r['resources']['ccx'],99);self.assertEqual(r['resources']['scratch'],0)
        # Target-control dependency prevents a CX crossing CCX.
        h=(('CX',0,1),('CCX',1,2,3));self.assertEqual(pack_nonlinear(h,'right')[0],h)
        with self.assertRaises(ValueError):pack_nonlinear([('CX',0,0)],'right')
        with self.assertRaises(ValueError):pack_nonlinear([('CZ',0,1)],'right')

    def test_gf12_packed_final_exact(self):
        from axiom_gtc.axiom_ir_linear_network import pack_nonlinear,optimize
        from axiom_gtc.axiom_ir_ff import canonical_hash,gate_resources
        folder=Path(__file__).parents[1]/'docs/evidence/axiom-ir-r1'
        for family in ('packed-linear','second-packed'):
            r=json.loads((folder/f'reference12-{family}-mul.json').read_text());m=r['linear_resynthesis']
            source=json.loads((folder/m['original_payload']).read_text())
            self.assertEqual(m['original_sha256'],canonical_hash(source));replay_anf(r)
            g=source['gates']
            for direction in ('left','right'):
                packed,s=pack_nonlinear(g,direction);replay_anf({**source,'gates':packed})
            if m['packing']['direction']!='none':
                g,s=pack_nonlinear(g,m['packing']['direction']);self.assertEqual(s,m['packing'])
            gates,s=optimize(g,12,seed=m['search_seed'],trials=m['trials_per_region'])
            self.assertEqual([list(g) for g in gates],r['gates']);self.assertEqual(s,m['stats'])
            self.assertEqual(gate_resources(gates,36),r['resources'])
            self.assertEqual(r['resources']['ccx'],42);self.assertEqual(r['resources']['scratch'],0)
        self.assertEqual(r['resources']['cx'],384)

    def test_isolated_portfolio_frozen_binding(self):
        from axiom_gtc.axiom_ir_ff import canonical_hash
        folder=Path(__file__).parents[1]/'docs/evidence/axiom-ir-r1'
        d=json.loads((folder/'frozen-isolated-portfolio.json').read_text())
        for name in ('archived_pair','previous_pair','frozen_pair'):
            r=d[name];entries=r['kernels']
            for x in entries:
                payload=json.loads((folder/x['file']).read_text())
                self.assertEqual(canonical_hash(payload),x['canonical_sha256'])
                self.assertEqual(payload['resources'],x['resources'])
            self.assertEqual(r['ccx'],141)
            self.assertEqual(r['cx']+r['ccx'],r['gates'])
            self.assertEqual(sum(x['resources']['cx']for x in entries),r['cx'])
        self.assertEqual(d['frozen_pair']['gates'],2431)
