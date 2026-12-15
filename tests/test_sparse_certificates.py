import json
import unittest
from fractions import Fraction as F
from itertools import product
from axiom_gtc.finite_certificates import verify_restriction
from axiom_gtc.sparse_certificates import verify_sparse_restriction, verify_sparse_json, discover_coordinate_subrank, verify_sparse_decomposition
from axiom_gtc.sparse_certificates import discover_matrix_subrank, encode_sparse_restriction_json


def entries(shape, values):
    return [(ix,v) for ix,v in zip(product(*(range(d) for d in shape)),values) if v]


class SparseCertificates(unittest.TestCase):

    def test_restriction_json_export_replays_discovered_matrix(self):
        shape = (2, 2)
        target = [((0, 0), 1), ((1, 1), 1)]
        for prime, source in (
            (None, [((0, 0), 2), ((0, 1), F(1, 3)), ((1, 1), 1)]),
            (5, [((0, 0), 2), ((0, 1), 3), ((1, 1), 1)]),
        ):
            maps = discover_matrix_subrank(shape, source, 2, prime=prime)['maps']
            payload = encode_sparse_restriction_json(shape, source, shape, target, maps, prime=prime)
            self.assertIs(verify_sparse_json(payload), True)
            self.assertEqual(payload, encode_sparse_restriction_json(
                list(shape), tuple(source), list(shape), tuple(target), list(maps), prime=prime))
            obj = json.loads(payload)
            self.assertEqual(obj['source'][1][1], [1, 3] if prime is None else 3)
            obj['target'][0][1] = 2
            self.assertIs(verify_sparse_json(json.dumps(obj).encode('ascii')), False)
            with self.assertRaisesRegex(ValueError, 'false sparse restriction witness'):
                encode_sparse_restriction_json(shape, source, shape, [((0, 0), 2), target[1]],
                                               maps, prime=prime)

    def test_restriction_json_export_admits_only_bounded_wire_data(self):
        with self.assertRaisesRegex(ValueError, 'aggregate input entry budget exceeded'):
            encode_sparse_restriction_json((1,), [((0,), 1)] * 4097, (1,), [], ([],))
        with self.assertRaises(ValueError):
            encode_sparse_restriction_json((1,), [((0,), True)], (1,), [], ([],))
        coeff = 2**255 - 1
        src = [((i,), coeff) for i in range(1600)]
        with self.assertRaisesRegex(ValueError, 'JSON byte budget'):
            encode_sparse_restriction_json((1600,), src, (1,), [], ([],))

    def test_huge_logical_shape(self):
        n=10**9
        source=[((n-1,n-1,n-1),F(2,3))]
        maps=([((0,n-1),3)], [((0,n-1),1)], [((0,n-1),1)])
        self.assertTrue(verify_sparse_restriction((n,n,n),source,(1,1,1),[((0,0,0),2)],maps))
        self.assertFalse(verify_sparse_restriction((n,n,n),source,(1,1,1),[],maps))

    def test_cancellation_and_unexpected_output(self):
        a=[((0,),1),((1,),1)]
        m=([((0,0),1),((0,1),1)],)
        self.assertTrue(verify_sparse_restriction((2,),a,(1,),[],m,prime=2))
        self.assertFalse(verify_sparse_restriction((2,),a,(1,),[],m))
        self.assertTrue(verify_sparse_restriction((2,),a,(1,),[],([],)))

    def test_dense_differential(self):
        for a in product(range(2),repeat=4):
            for m in product(range(2),repeat=4):
                eye=(1,0,0,1)
                for p in (None,2,3):
                    y=tuple(sum(m[2*i+k]*a[2*k+j] for k in range(2)) for i,j in product(range(2),repeat=2))
                    if p is not None:
                        y=tuple(v%p for v in y)
                    for target in (y,((y[0]+1) if p is None else (y[0]+1)%p,*y[1:])):
                        dense=verify_restriction((2,2),a,(2,2),target,(m,eye),prime=p)
                        sparse=verify_sparse_restriction((2,2),entries((2,2),a),(2,2),entries((2,2),target),(entries((2,2),m),entries((2,2),eye)),prime=p)
                        self.assertEqual(dense,sparse)

    def test_malformed_and_budgets(self):
        for bad in ([((0,),0)],[((0,),1),((0,),2)],[((1,),1),((0,),1)],[((True,),1)],[((2,),1)]):
            with self.assertRaises(ValueError):
                verify_sparse_restriction((2,),bad,(1,),[],([],))
        with self.assertRaises(ValueError):
            verify_sparse_restriction((1,1),[((0,0),1)],(256,256),[],([((i,0),1) for i in range(256)],)*2)
        with self.assertRaises(ValueError):
            verify_sparse_restriction((1,1),[((0,0),1)],(65,65),[],([((i,0),1) for i in range(65)],)*2)
        with self.assertRaises(ValueError):
            verify_sparse_restriction((5000,),[((i,),1) for i in range(4097)],(1,),[],([],))

    def test_wire(self):
        obj={'version':1,'kind':'sparse_restriction','prime':None,'source_shape':[2],
             'source':[[[0],[1,2]]],'target_shape':[1],'target':[[[0],1]],
             'maps':[[[[0,0],2]]]}
        raw=json.dumps(obj).encode('ascii')
        self.assertTrue(verify_sparse_json(raw))
        for bad in (raw.replace(b'"version": 1',b'"version": 1, "version": 1'),
                    raw.replace(b'"version": 1',b'"version": true'),
                    raw.replace(b'[1, 2]',b'[2, 4]'),
                    raw.replace(b'[1, 2]',b'0.5'),
                    raw.replace(b'[1, 2]',b'NaN'),
                    b'['*13+b']'*13,b' '*131073,
                    raw.replace(b'[1, 2]',b'1'+b'0'*79),
                    raw.replace(b'"prime": null',b'"prime": null, "extra": 0')):
            with self.assertRaises(ValueError):
                verify_sparse_json(bad)
        obj['target']=[]
        self.assertFalse(verify_sparse_json(json.dumps(obj).encode('ascii')))


    def test_coordinate_discovery(self):
        n=10**9
        source=[((0,0,0),F(2,3)),((n-1,n-1,n-1),F(-4,5))]
        result=discover_coordinate_subrank((n,n,n),source,2)
        self.assertEqual(result['status'],'found')
        self.assertEqual(result['dimension'],2)
        self.assertTrue(verify_sparse_restriction((n,n,n),source,(2,2,2),
                        [((0,0,0),1),((1,1,1),1)],result['maps']))
        self.assertEqual(discover_coordinate_subrank((n,n,n),source,2,candidate_budget=0)['status'],'exhausted')
        self.assertEqual(discover_coordinate_subrank((n,n,n),source,2,work_budget=0)['status'],'exhausted')
        w=[((0,0,1),1),((0,1,0),1),((1,0,0),1)]
        self.assertEqual(discover_coordinate_subrank((2,2,2),w,2)['status'],'no_coordinate_witness')
        self.assertEqual(discover_coordinate_subrank((2,2,2),w,2,candidate_budget=1)['status'],'exhausted')
        full=[((0,0),1),((0,1),1),((1,0),1),((1,1),2)]
        self.assertEqual(discover_coordinate_subrank((2,2),full,2)['status'],'no_coordinate_witness')
        gf=[((0,0),2),((1,1),1)]
        self.assertEqual(discover_coordinate_subrank((2,2),gf,2,prime=3)['status'],'found')

    def test_sparse_decomposition(self):
        n=10**9
        term=([((n-1,),F(2,3))],[((n-1,),3)])
        self.assertTrue(verify_sparse_decomposition((n,n),[((n-1,n-1),2)],(term,)))
        self.assertFalse(verify_sparse_decomposition((n,n),[],(term,)))
        binary=([((0,),1)],[((0,),1)])
        self.assertTrue(verify_sparse_decomposition((1,1),[],(binary,binary),prime=2))
        self.assertTrue(verify_sparse_decomposition((1,1),[],()))
        with self.assertRaises(ValueError):
            verify_sparse_decomposition((2,2),[],(([((0,),1)],),))
        with self.assertRaises(ValueError):
            verify_sparse_decomposition((256,256),[],(([((i,),1) for i in range(256)],)*2,))


    def test_wire_decomposition(self):
        obj={'version':1,'kind':'sparse_decomposition','prime':None,'shape':[2,2],
             'target':[[[0,1],1]],'terms':[[[[[0],[1,2]]],[[[1],2]]]]}
        self.assertTrue(verify_sparse_json(json.dumps(obj).encode('ascii')))
        obj['target']=[]
        self.assertFalse(verify_sparse_json(json.dumps(obj).encode('ascii')))
        obj['unknown']=0
        with self.assertRaises(ValueError):
            verify_sparse_json(json.dumps(obj).encode('ascii'))

    def test_exhaustive_coordinate_witness_oracle(self):
        # For a binary 2x2x2 support, every full coordinate box contains
        # all eight positions. A dimension-two coordinate diagonal exists
        # precisely when there are two complementary nonzero positions.
        for vals in product(range(2),repeat=8):
            support=[i for i,v in enumerate(vals) if v]
            expected=(len(support)==2 and support[0]^support[1]==7)
            source=entries((2,2,2),vals)
            actual=discover_coordinate_subrank((2,2,2),source,2,prime=2)
            self.assertEqual(actual['status'],'found' if expected else 'no_coordinate_witness')


if __name__ == '__main__':
    unittest.main()
