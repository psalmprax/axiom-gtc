import unittest
from axiom_gtc.model_resource import ModelReceipt,select_model
class ModelResourceTests(unittest.TestCase):
    def test_constraints(self):
        ident=('model','revision','fixture')
        a=ModelReceipt('dense',ident,10,5,100,0,1)
        b=ModelReceipt('native',ident,8,2,30,.01,.98)
        c=ModelReceipt('lossy',ident,1,1,10,.2,.6,1.)
        p,r=select_model((a,b,c),max_nll_delta=.02,min_top1=.95,max_peak_bytes=100)
        self.assertEqual(r['selected'],'native');self.assertEqual(r['rejected'],('lossy',))
        p,r=select_model((a,b,c),max_nll_delta=.02,min_top1=.95,max_peak_bytes=100,max_joules=3)
        self.assertFalse(p);self.assertIsNone(r['selected'])
        with self.assertRaises(ValueError):select_model((a,ModelReceipt('other',('other',),1,1,10,0,1)),max_nll_delta=.02,min_top1=.95,max_peak_bytes=100)
