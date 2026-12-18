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

    def test_confirmed_latency_requires_actual_tail_and_median_improvement(self):
        from axiom_gtc.competitive_admission import compare_confirmed_latency
        q=dict(calibration_selected='native',confirmed_route='native',holdout_admitted=['native','onnx_fp32'])
        baseline=[[10,10,10],[10,10,10]]
        r=compare_confirmed_latency(q,{'native':[[4,4,50],[4,4,4]],'onnx_fp32':baseline})
        self.assertEqual(r['median_speedup'],2.5);self.assertEqual(r['p95_speedup'],.2)
        self.assertFalse(r['median_and_tail_faster']);self.assertEqual(r['prompt_wins'],2)
        self.assertTrue(compare_confirmed_latency(q,{'native':[[4]*3,[5]*3],'onnx_fp32':baseline})['median_and_tail_faster'])
        self.assertFalse(compare_confirmed_latency(dict(q,confirmed_route=None),{'native':baseline,'onnx_fp32':baseline})['median_and_tail_faster'])
        with self.assertRaises(ValueError):compare_confirmed_latency(q,{'native':[[4],[5]],'onnx_fp32':baseline})
        with self.assertRaises(ValueError):compare_confirmed_latency(dict(q,calibration_selected='other'),{'native':baseline,'onnx_fp32':baseline})

    def test_paired_prompt_gate_does_not_count_repeats_as_independent(self):
        from axiom_gtc.competitive_admission import compare_confirmed_latency
        q=dict(calibration_selected='native',confirmed_route='native',holdout_admitted=['native','onnx_fp32'])
        def compare(native, dense):
            return compare_confirmed_latency(q,{'native':native,'onnx_fp32':dense})
        r=compare([[5]*20]*2,[[10]*20]*2)
        self.assertTrue(r['median_and_tail_faster'])
        self.assertFalse(r['paired_prompt_gate_passed'])
        self.assertEqual(r['paired_prompt_sign_p_value'],.25)
        r=compare([[5]*3]*6,[[10]*3]*6)
        self.assertTrue(r['paired_prompt_gate_passed'])
        self.assertEqual(r['paired_prompt_sign_p_value'],1/64)
        self.assertEqual(r['paired_median_speedup'],2)
        r=compare([[5]*3]*5+[[10]*3],[[10]*3]*6)
        self.assertEqual(r['paired_prompt_wins'],5)
        self.assertFalse(r['paired_prompt_gate_passed'])

    def test_paired_gate_requires_practical_gain_and_quality_matched_baseline(self):
        from axiom_gtc.competitive_admission import compare_confirmed_latency
        q=dict(calibration_selected='native',confirmed_route='native',
               holdout_admitted=['native','onnx_fp32'])
        times={'native':[[99]*5]*6,'onnx_fp32':[[100]*5]*6,
               'onnx_dynamic_int8':[[120]*5]*6}
        r=compare_confirmed_latency(q,times)
        self.assertTrue(r['median_and_tail_faster'])
        self.assertEqual(r['paired_prompt_sign_p_value'],1/64)
        self.assertFalse(r['paired_prompt_gate_passed'])
        r=compare_confirmed_latency(q,times,baseline='onnx_dynamic_int8')
        self.assertFalse(r['baseline_quality_admitted'])
        self.assertFalse(r['paired_prompt_gate_passed'])
        q['holdout_admitted'].append('onnx_dynamic_int8')
        r=compare_confirmed_latency(q,times,baseline='onnx_dynamic_int8')
        self.assertTrue(r['paired_prompt_gate_passed'])
