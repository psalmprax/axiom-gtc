"""Fresh-process matched CPU generation timing, routing counts and RSS."""
import argparse,hashlib,json,os,resource,statistics,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RECEIPT=ROOT/'benchmarks/stem-geometric-adaptive-receipt.json'

def worker(name):
    import torch
    import stem_advanced_curriculum as c
    import stem_advanced_canonical as canonical
    from stem_geometric_adaptive import fresh_rows,evaluate
    from axiom_gtc.stem_geometric_adaptive import load_plan_model
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=json.loads(RECEIPT.read_bytes());arm=r['arms'][name]
    t=time.perf_counter();m=load_plan_model(ROOT/arm['checkpoint'],arm['config_inline']);load=time.perf_counter()-t
    parts=canonical.parts();panels={'test':parts['test'],'fresh':fresh_rows(parts)}
    records={}
    for panel,rows in panels.items():
        durations=[];counters=[];counts={'fixed_anchors':0,'nonpadding_anchors':0,'actual_circuit_rows':0}
        def pre(module,args):
            x=args[0][:,::4];counts['fixed_anchors']+=x.numel();counts['nonpadding_anchors']+=int((x!=c.PAD).sum())
        def circuit(module,args):counts['actual_circuit_rows']+=len(args[0])
        h=m.register_forward_pre_hook(pre)
        h2=m.block2.ffn.circuit.register_forward_pre_hook(circuit) if m.mode=='hybrid' else None
        try:
            for _ in range(3):
                counts.update(fixed_anchors=0,nonpadding_anchors=0,actual_circuit_rows=0)
                t=time.perf_counter();pred=c.predict(m,rows);durations.append(time.perf_counter()-t);counters.append(counts.copy())
                want=hashlib.sha256()
                for v in pred:want.update(json.dumps(v).encode())
                assert want.hexdigest()==arm[panel]['prediction_sha256']
        finally:
            h.remove()
            if h2 is not None:h2.remove()
        assert counters[0]==counters[1]==counters[2]
        records[panel]={'generation_seconds':durations,'generation_median':statistics.median(durations),'counts':counters[0],'output_sha256':want.hexdigest()}
    return {'load_seconds':load,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'panels':records}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--out',type=Path);a=p.parse_args()
    if a.worker:print(json.dumps(worker(a.worker)))
    else:
        if a.out is None:raise ValueError('output path')
        r=json.loads(RECEIPT.read_bytes());out={}
        for name in r['arms']:
            raw=subprocess.check_output([sys.executable,__file__,'--worker',name],text=True)
            out[name]=json.loads(raw)
            print(name,out[name]['panels']['test']['generation_median'],out[name]['peak_rss_kib'],flush=True)
        a.out.write_text(json.dumps({'receipt_sha256':hashlib.sha256(RECEIPT.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                   'scope':'Separate fresh CPU process per arm, three greedy plan generations per panel with exact prediction hash. Peak RSS includes PyTorch runtime, model and allocator; process startup excluded from generation. Nonpadding anchor counter distinguishes adaptive novelty from PAD removal. Local timings variable.','arms':out},indent=2)+'\n')
