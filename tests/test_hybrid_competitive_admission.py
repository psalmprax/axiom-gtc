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

    def test_no_holdout_reselection(self):
        from axiom_gtc.competitive_admission import confirm_competitive
        def r(a,d):return dict(top1_agreement=a,minimum_prompt_agreement=a,nll_delta=d,positions=32)
        times={'native':1,'dense':2}
        cal={'native':r(1,.01),'dense':r(1,0)}
        hold={'native':r(.9,.01),'dense':r(1,0)}
        q=confirm_competitive(times,cal,times,hold)
        self.assertEqual(q['calibration_selected'],'native');self.assertIsNone(q['confirmed_route'])
        hold['native']=r(1,.01)
        self.assertEqual(confirm_competitive(times,cal,times,hold)['confirmed_route'],'native')
