from random import Random
from unittest import TestCase
from axiom_gtc import prepare_unit_support_intersection as prep

class UnitSupport(TestCase):
    def test_seeded_rectangular_exact(self):
        r=Random(62049)
        for rep in range(600):
            inner,n,k=r.randrange(40),r.randrange(1,8),r.randrange(1,8)
            row=lambda:tuple(j for j in range(inner) if r.randrange(4)==0)
            a,b=tuple(row() for _ in range(n)),tuple(row() for _ in range(k))
            q=tuple((r.randrange(n),r.randrange(k)) for _ in range(16))
            expected=tuple(len(set(a[i])&set(b[j])) for i,j in q)
            for kwargs in ({},{"expected_calls":4,"bitset_break_even_calls":2}):
                self.assertEqual(prep(a,b,inner=inner,**kwargs).execute(q),expected)
    def test_routing(self):
        g=((0,1,16),(2,),(0,1,16))
        args=dict(inner=17,bitset_break_even_calls=3)
        self.assertEqual(prep(g,g,expected_calls=2,**args).mode,"indexed")
        self.assertEqual(prep(g,g,expected_calls=3,max_bitset_bytes=6,**args).mode,"indexed")
        p=prep(g,g,expected_calls=3,max_bitset_bytes=7,**args)
        self.assertEqual(p.mode,"bitset")
        self.assertEqual(p.logical_bitset_bytes,7)
        self.assertEqual(p.execute(((0,2),(0,2),(1,0))), (3,3,0))
        self.assertEqual(prep(g,g,inner=17,expected_calls=500).mode,"indexed")
    def test_fail_closed(self):
        for a,b,kwargs in [
            (((0,0),),((0,),),{}),(((1,0),),((0,),),{}),
            (((True,),),((0,),),{}),(((2,),),((0,),),{}),
            (((0,),),tuple([(0,)]),{"max_entries":1}),
            ([[]],tuple(),{}),(((0,),),((0,),),{"inner":True}),
        ]:
            with self.assertRaises(ValueError):prep(a,b,**({"inner":2}|kwargs))
        for kw in ({},{"expected_calls":2,"bitset_break_even_calls":2}):
            p=prep(((0,),),((0,),),inner=1,**kw)
            for qs in ([(0,0)],((1,0),),((False,0),),((0,),)):
                with self.assertRaises(ValueError):p.execute(qs)
            with self.assertRaises(ValueError):p.execute(((0,0),(0,0)),max_query_work=1)
    def test_empty(self):
        self.assertEqual(prep((),(),inner=0).execute(()),())
        self.assertEqual(prep(((),),((),),inner=0).execute(((0,0),)),(0,))
