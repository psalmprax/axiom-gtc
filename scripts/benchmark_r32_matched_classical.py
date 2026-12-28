"""Fair CPU and quality comparison with matched and warm R6 classical models."""
from pathlib import Path
import argparse,hashlib,json,time,random,statistics
import numpy as np
from axiom_gtc.causal_fusion_r32 import CausalFusionR32,R32ContinuumCausalModel
from axiom_gtc.frozen_hybrid_inference import FrozenCausalModel,gelu
from axiom_gtc.continuum_causal_head import frozen_trunk,final_logits
from benchmark_r4_hybrid_lifetime import data,blocks,metrics
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--selection-receipt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    prior=json.loads(a.selection_receipt.read_text())['rows'];chosen={(r['folder'],r['mode']):r['validation_selected'] for r in prior}
    lib=ROOT/'native/continuum_phase/bin/linux-x86_64';source=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide';tx,ty,tm=blocks(data()[0][2]);rng=random.Random(92173);rows=[]
    for folder in ('qtransformer-checkpoints','qtransformer-sparse-second'):
        models={};paths={}
        for mode in ('phase','wide-phase'):
            path=source/f'{folder}-{mode}.npz';paths[mode]=path;name=chosen[folder,mode]
            assert name in ('baseline-fused-vector','factor-fused-vector')
            models[mode]=R32ContinuumCausalModel(path,mode,lib/'libphase_factored_r32.so',route=name.split('-')[0]+'_avx512',fusion='vector',fusion_library=lib/'libcausal_fusion_r32.so')
        for mode in ('gelu','gelu-warm'):
            path=source/f'{folder}-{mode}.npz';paths[mode]=path
            model=CausalFusionR32(path,lib/'libcausal_fusion_r32.so',vector=True);model.hybrid=False;model.route='classical';models[mode]=model
        times={k:[] for k in models};out={}
        for _ in range(7):
            names=list(models);rng.shuffle(names)
            for k in names:
                t=time.perf_counter();v=np.concatenate([models[k](tx[i:i+32]) for i in range(0,len(tx),32)]);times[k].append(time.perf_counter()-t);out[k]=v
        # Independently validate classical fusion against historical NumPy.
        controls={}
        for mode in ('gelu','gelu-warm'):
            m=FrozenCausalModel(paths[mode],'classical');v=np.concatenate([m(tx[i:i+32]) for i in range(0,len(tx),32)])
            error=float(np.max(abs(v-out[mode])));different=int(np.count_nonzero(v.argmax(-1)[tm]!=out[mode].argmax(-1)[tm]));assert error<1e-9 and different==0;controls[mode]={'logit_error':error,'argmax_differences':different}
        row={'folder':folder,'rows':{k:{'median_seconds':statistics.median(times[k]),'times':times[k],'metrics':metrics(out[k],ty,tm),'weights_sha256':hashlib.sha256(paths[k].read_bytes()).hexdigest(),'parameters':sum(v.size for v in (models[k].model.w if k in ('phase','wide-phase') else models[k].w).values())} for k in models},'classical_fusion_controls':controls};rows.append(row)
        a.out.write_text(json.dumps({'scope':'same archived held-out corpus and 1200-update matched R6 checkpoints, common fused CPU attention, fresh and warm classical models; warm comparisons not equal initialization','rows':rows},indent=2,allow_nan=False)+'\n')
        print(folder,[(k,round(v['median_seconds'],5),round(v['metrics']['perplexity'],5)) for k,v in row['rows'].items()],flush=True)
if __name__=='__main__':main()
