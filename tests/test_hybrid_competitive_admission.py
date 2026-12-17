import unittest
from axiom_gtc.competitive_admission import select_competitive
class CompetitiveAdmissionTests(unittest.TestCase):
    def test_quality_before_speed(self):
        def r(a,b,d,n=64):return dict(top1_agreement=a,minimum_prompt_agreement=b,nll_delta=d,positions=n)
        times={'fast_lossy':1,'native':3,'dense':5}
        errors={'fast_lossy':r(.99,.9,.01),'native':r(.98,.96,.01),'dense':r(1,1,0)}
        q=select_competitive(times,errors)
        self.assertEqual(q['selected'],'native');self.assertIn('fast_lossy',q['rejected'])
        errors['native']=r(.98,.96,.03)
        self.assertEqual(select_competitive(times,errors)['selected'],'dense')
        errors['native']=r(.98,.96,.01,32)
        with self.assertRaises(ValueError):select_competitive(times,errors)
