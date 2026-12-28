"""Small diverse subset of valid crossing-pattern orders for noisy validation."""
import json,random
from pathlib import Path
from axiom_gtc.external_bicycle_qec import SHEAR_RECIPES,R18_SHEAR_ALTERNATIVES,translation_parallel_extraction
from axiom_gtc.information_css_schedule import event_signatures
from axiom_gtc.correlated_detector_qec import detector_view,categorical_columns
from benchmark_external_qec_bposd_r17 import profile
from search_fault_circuit_r18 import order2_risk
from enumerate_translation_orders_r18 import join_orders
def main():
    rng=random.Random(180054);out={}
    for recipe,width in [('shear8',64),('shearalt5',64)]:
        r=SHEAR_RECIPES.get(recipe,R18_SHEAR_ALTERNATIVES.get(recipe));groups,fn=join_orders(r['a'],r['b'],*r['group'])
        scored=[]
        for aa,bb,v in groups:
            if aa==(0,1,6,7):continue
            order=fn(aa,bb,rng.choice(v));s,r0,_=translation_parallel_extraction(recipe,ancillas=width,redundant=True,direction_order=order)
            es=event_signatures(s);scores=[]
            for axis in ('X','Z'):
                vv=detector_view(s,r0,axis,1,False);_,cc=categorical_columns(s,vv,profile(.005),es);scores.append(order2_risk(cc)['risk'])
            transitions=sum((i in aa)!=(i+1 in aa) for i in range(7));scored.append({'recipe':recipe,'width':width,'order':order,'pattern':aa,'score':sum(scores)/2,'transitions':transitions})
        scored.sort(key=lambda x:(x['score'],-x['transitions'],x['pattern']))
        for i,v in enumerate(scored[:4]):out[f'parallel-{recipe}-{width}-full-cross{i}']=v
    root=Path(__file__).resolve().parents[1]
    (root/'docs/evidence/axiom-r18-fault-geometry/cross-order-finalists.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
