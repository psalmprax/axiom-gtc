import json
import unittest

from axiom_gtc import (
    ProjectionRouteProfile, SparseTensor, coordinate_projection_profile_scope,
    decode_projection_profiles, encode_projection_profiles, select_projection_route,
)
from axiom_gtc.projection_profile_bundle import MAX_PROJECTION_PROFILE_BYTES


class ProfileBundleTests(unittest.TestCase):
    def setUp(self):
        self.a=SparseTensor((2,2),[((0,0),1),((1,1),2)])
        self.b=SparseTensor((2,2),[((0,0),3),((1,1),4)])
        self.ctx=dict(implementation_sha256='a'*64,environment_sha256='b'*64,
                      assumptions_sha256='c'*64)

    def scope(self,a=None,b=None,axes=((1,),(0,)),queries=((0,0),),**kwargs):
        return coordinate_projection_profile_scope(self.a if a is None else a,self.b if b is None else b,
            *axes,queries,**dict(self.ctx,**kwargs))

    def test_scope_ignores_values_but_detects_all_pattern_and_context_changes(self):
        s=self.scope()
        self.assertEqual(self.scope(a=SparseTensor((2,2),[((0,0),77),((1,1),-13)])),s)
        for kw in (dict(a=SparseTensor((2,2),[((0,0),1)])),
                   dict(a=SparseTensor((3,2),[((0,0),1),((1,1),2)])),
                   dict(b=SparseTensor((2,2),[((0,1),1),((1,0),1)])),
                   dict(axes=((0,),(1,))),dict(queries=((0,0),(1,1))),dict(queries=()),
                   dict(implementation_sha256='d'*64),dict(environment_sha256='e'*64),
                   dict(assumptions_sha256='f'*64)):
            self.assertNotEqual(self.scope(**kw),s)
        self.assertEqual(self.scope(queries=iter(((0,0),))),s)

    def test_scope_validates_axes_and_sorted_projection_including_scalar(self):
        for kwargs in (dict(axes=((5,),(0,))),dict(queries=((0,0),(0,0))),
                       dict(queries=((1,1),(0,1))),dict(queries=((True,0),)),
                       dict(queries=((0,2),)),dict(implementation_sha256='A'*64)):
            with self.assertRaises((ValueError,TypeError)):
                self.scope(**kwargs)
        scalar=SparseTensor((),[((),4)])
        self.assertNotEqual(self.scope(a=scalar,b=scalar,axes=((),()),queries=((),)),
                            self.scope(a=scalar,b=scalar,axes=((),()),queries=()))

    def profiles(self):
        s=self.scope()
        return [ProjectionRouteProfile('native',s,'cpu',(25,30),(5,7),None,550),
                ProjectionRouteProfile('indexed',s,'cpu',(0,1),(15,18),900,None)]

    def test_deterministic_roundtrip_retains_policy_decision_and_clocks(self):
        p=self.profiles()
        data=encode_projection_profiles(p)
        self.assertEqual(data,encode_projection_profiles(reversed(p)))
        r=decode_projection_profiles(data,expected_scope=self.scope(),expected_clock='cpu')
        self.assertEqual(list(r), list(reversed(p)))
        self.assertEqual(encode_projection_profiles(r),data)
        for count in (1,5,20,1_000_000):
            for caps in ({},{'max_observed_peak_rss_bytes':900},{'max_resident_plan_bytes':550}):
                self.assertEqual(select_projection_route(p,expected_calls=count,**caps),
                                 select_projection_route(r,expected_calls=count,**caps))
        for kw in (dict(expected_scope=self.scope(queries=()),expected_clock='cpu'),
                   dict(expected_scope=self.scope(),expected_clock='wall')):
            with self.assertRaisesRegex(ValueError,'mismatch'):
                decode_projection_profiles(data,**kw)

    def test_bounded_strict_ingress_rejects_malformed_bundles(self):
        data=encode_projection_profiles(self.profiles())
        def decode(blob):
            return decode_projection_profiles(blob,expected_scope=self.scope(),expected_clock='cpu')
        for bad in (b'',b' '* (MAX_PROJECTION_PROFILE_BYTES+1),b'\xff',b'{}',b'['*2000+b']'*2000,
                    data.replace(b'"schema":1',b'"schema":true'),
                    data.replace(b'"schema":1',b'"schema":2'),
                    data.replace(b'"schema":1',b'"schema":1,"schema":1'),
                    data.replace(b'"schema":1',b'"schema":1,"extra":null'),
                    data.replace(b'[25,30]',b'[25,NaN]'),
                    data.replace(b'[25,30]',b'[25,30.0]'),
                    data.replace(b'[25,30]',b'[25,9223372036854775808]'),
                    data.replace(b'[25,30]',b'[25,10000000000000000000]'),
                    data.replace(b'[25,30]',b'[25,24]'),
                    data.replace(b'"native"',b'"indexed"')):
            with self.subTest(bad=bad[:100]), self.assertRaises((TypeError,ValueError)):
                decode(bad)
        obj=json.loads(data)
        obj['routes']=obj['routes']*5
        with self.assertRaises(ValueError):
            decode(json.dumps(obj).encode('ascii'))
        with self.assertRaises(TypeError):
            decode(bytearray(data))
