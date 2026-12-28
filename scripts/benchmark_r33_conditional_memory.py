"""Calibrated variable-order suffix memory plus matched complementary experts.

Training-only packed count tables; calibration and model-of-gate selection
use separate chronological validation halves. Expert checkpoint choice is
validation-only. The original held-out regression corpus was previously
used, so no new blind corpus claim.
"""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
from axiom_gtc.analytic_transformer_r33 import AnalyticTransformer
from axiom_gtc.conditional_information_memory_r33 import *
from benchmark_r33_coherent_residual import make_arm,ROOT,sha
from benchmark_r33_adaptive_dictionary import make_engine
from benchmark_r33_adaptive_coherence import make as make_coherence
from benchmark_r4_hybrid_lifetime import data,blocks

def prob_metrics(p,y):
    v=np.maximum(p[np.arange(len(y)),y],1e-300);return dict(nll=float(-np.log(v).mean()),perplexity=float(np.exp(-np.log(v).mean())),accuracy=float(np.mean(p.argmax(1)==y)),targets=len(y))
def load_rows(p):return {r['folder']:r for r in json.loads((p/'receipt.json').read_text())['rows']}
def logits(model,tokens,mask):
    return np.concatenate([model.forward(tokens[i:i+32]) for i in range(0,len(tokens),32)])[mask]
def main():
    q=argparse.ArgumentParser();q.add_argument('--static',type=Path,required=True);q.add_argument('--adaptive',type=Path,required=True);q.add_argument('--coherence',type=Path,required=True);q.add_argument('--warm',type=Path,required=True);q.add_argument('--out',type=Path,required=True);a=q.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    parts,bounds=data();ds=[blocks(v) for v in parts];vt,vy,vm=ds[1];tt,ty,tm=ds[2];vy=vy[vm];ty=ty[tm];fit=np.arange(len(vy)//2);sel=np.arange(len(vy)//2,len(vy))
    tables=build_counts(parts[0],12);fullbytes=sum(v.nbytes for v in tables);memc=[];memtables={}
    for budget in (65536,262144,1048576,fullbytes):
        for mode in ('information','frequency') if budget!=fullbytes else ('all',):
            t=time.perf_counter();packed=tables if mode=='all' else budget_tables(tables,budget,mode);key=f'{budget}:{mode}';memtables[key]=packed
            c=context_counts(packed,vt)[vm.ravel()];style,params,score=fit_memory(c,vy,fit,sel)
            rec=dict(id=key,budget=budget,mode=mode,bytes=sum(v.nbytes for v in packed),rows=sum(len(v.keys) for v in packed),style=style,params=params.tolist(),selection_perplexity=float(np.exp(score)),setup_seconds=time.perf_counter()-t);memc.append(rec);print('MEM',key,rec['bytes'],rec['selection_perplexity'],flush=True)
    # Choose compact <=256 KiB and unrestricted best by validation only.
    chosen=[min((r for r in memc if r['budget']<=262144),key=lambda r:r['selection_perplexity']),min(memc,key=lambda r:r['selection_perplexity'])]
    mem={}
    for r in chosen:
        packed=memtables[r['id']];c=context_counts(packed,vt)[vm.ravel()];test=context_counts(packed,tt)[tm.ravel()]
        pv=hierarchical(c,r['params'],r['style']);pt=hierarchical(test,r['params'],r['style']);mem[r['id']]={'pv':pv,'pt':pt,'sv':context_statistics(c),'st':context_statistics(test)}
        r['test_memory']=prob_metrics(pt,ty)
        path=a.out/f"memory-{r['budget']}-{r['mode']}.npz";arrays={}
        for i,t in enumerate(packed):
            for k in ('keys','offsets','symbols','counts'):arrays[f'{i}_{k}']=getattr(t,k)
        np.savez_compressed(path,**arrays);r['file']=path.name;r['file_sha256']=sha(path);r['compressed_bytes']=path.stat().st_size
    static,adaptive,coherence,warm=map(load_rows,(a.static,a.adaptive,a.coherence,a.warm));rows=[]
    for folder,s in static.items():
        w={k:v.astype(float) for k,v in np.load(ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'/f'{folder}-wide-phase.npz',allow_pickle=False).items()}
        # Validation-ranked architecture groups. The mixed arm requires at
        # least one genuine entangling readout channel.
        candidates=[]
        for source,P,path in [('static',s,a.static),('adaptive',adaptive[folder],a.adaptive),('coherence',coherence[folder],a.coherence),('warm',warm[folder],a.warm)]:
            for r in P['arms']:
                candidates.append((r['validation']['nll'],source,r,path))
        def pick(pred):return min((v for v in candidates if pred(v[1],v[2])),key=lambda x:x[0])
        def has_quantum(source,r):
            if r['arm']=='mixed':
                keys=s['discovery']['mixed']['selected'] if source=='static' else r['keys']
                return any(k=='q' for k,b in keys)
            return r['arm'] in ('quantum','adaptive-entangled')
        ent=pick(lambda source,r:r['arm'] in ('quantum','adaptive-entangled'))
        hybrid=pick(has_quantum);product=pick(lambda source,r:r['arm'] in ('product','adaptive-local'));resclass=pick(lambda source,r:r['arm']=='classical')
        cl=sorted([v for v in candidates if v[1]=='warm'],key=lambda x:x[0])
        # Include distinct models for the classical-vs-hybrid pair.
        names={'entangled':ent,'hybrid':hybrid,'product':product,'classical-residual':resclass,'classical1':cl[0],'classical2':cl[1]}
        experts={};description={}
        for name,(_,source,r,path) in names.items():
            weights=dict(np.load(path/r['weights_file'],allow_pickle=False))
            if source=='static':m=make_arm(w,r['arm'],s['discovery'],s['seed']);m.w=weights
            elif source=='adaptive':m=AnalyticTransformer(weights,make_engine(r['arm'],r['keys'],r['edges']))
            elif source=='coherence':m=make_coherence(w,s['discovery']['product'],r['arm']);m.w=weights
            else:m=AnalyticTransformer(weights)
            vl=logits(m,vt,vm);tl=logits(m,tt,tm)
            original=prob_metrics(softmax(tl),ty);assert abs(original['nll']-r['test']['nll'])<1e-10
            temp=fit_temperature(vl,vy,fit);experts[name]=(softmax(vl,temp),softmax(tl,temp));description[name]=dict(source=source,arm=r['arm'],params=r['params'],validation=r['validation'],test=r['test'],temperature=temp,calibrated_test=prob_metrics(experts[name][1],ty),weight_sha256=r['weight_sha256'])
        pairs=[('entangled',),('hybrid',),('product',),('classical-residual',),('classical1',),('classical1','classical2'),('entangled','classical1'),('hybrid','classical1'),('product','classical1')]
        results=[]
        for mrec in chosen:
            d=mem[mrec['id']]
            for pair in pairs:
                vp=[experts[k][0] for k in pair]+[d['pv']];tp=[experts[k][1] for k in pair]+[d['pt']]
                model,constant=gate_fit(vp,d['sv'],vy,fit,sel);pred,g=gate_predict(tp,d['st'],model);base,_=gate_predict(tp,d['st'],constant)
                rec=dict(memory_id=mrec['id'],experts=pair,gate=model,constant_gate=constant,constant_test=prob_metrics(base,ty),adaptive_test=prob_metrics(pred,ty),mean_weights=g.mean(0).tolist(),params=sum(description[k]['params'] for k in pair));results.append(rec)
                print(folder,mrec['id'],'+'.join(pair),round(rec['constant_test']['perplexity'],5),round(rec['adaptive_test']['perplexity'],5),flush=True)
        row=dict(folder=folder,experts=description,results=results);rows.append(row)
        (a.out/'receipt.json').write_text(json.dumps({'scope':'train-only packed suffix counts; chronological two-fold validation calibrates smoothing, temperature and expert gate; validation-only expert choice; same heldout regression corpus; same memory table and expert count for comparisons','memory_candidates':memc,'selected_memory':chosen,'full_table_bytes':fullbytes,'rows':rows},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
