"""Matched no-weight-change execution layout comparison on selected compressed models."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import subprocess
import sys
import torch
from axiom_gtc.geometric_attention_padding import enable_padded_geometry

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('geometric_compress_benchmark',ROOT/'benchmarks/geometric_transformer_compression.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)


def arm(mode,cp,padded):
    parts,_=b.b.data();model=b.load_model(mode,cp)
    if padded:enable_padded_geometry(model)
    m=b.b.evaluate(model,parts[-1]);lat,trials=b.b.inference_time(model,parts[-1]);return {'test':m,'parameter_count':sum(p.numel() for p in model.parameters()),'parameter_bytes':sum(p.numel()*p.element_size() for p in model.parameters()),'inference_seconds':lat,'inference_trials_seconds':trials,'whole_process_peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def run():
    p=ROOT/'benchmarks/geometric-transformer-compression-receipt.json';r=json.loads(p.read_text());parts,_=b.b.data();out={}
    for mode in ('classical','hybrid'):
        cp=r['results'][mode]['methods']['geometry']['selected_checkpoint'];a=b.load_model(mode,cp).eval();z=enable_padded_geometry(copy.deepcopy(a)).eval();x,_,mask=b.b.blocks(parts[-1]);err=prob_err=0.;matches=count=0
        with torch.no_grad():
            for i in range(0,len(x),16):
                t=torch.from_numpy(x[i:i+16]);v=torch.from_numpy(mask[i:i+16]);l=a(t);q=z(t);err=max(err,float((l[v]-q[v]).abs().max()));prob_err=max(prob_err,float((l.softmax(-1)[v]-q.softmax(-1)[v]).abs().max()));matches+=int(((l.argmax(-1)==q.argmax(-1))&v).sum());count+=int(v.sum())
        results={}
        for padded in (False,True):
            args=[sys.executable,str(Path(__file__).resolve()),'--arm',mode,'--checkpoint-json',json.dumps(cp)]
            if padded:args+=['--pad']
            results['padded' if padded else 'direct']=json.loads(subprocess.run(args,cwd=ROOT,text=True,capture_output=True,check=True).stdout)
        out[mode]={'checkpoint_sha256':cp['sha256'],'max_logit_error':err,'max_probability_error':prob_err,'argmax_matches':matches,'targets':count,'results':results,'speedup':results['direct']['inference_seconds']/results['padded']['inference_seconds']}
    return {'initial_receipt_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ('benchmarks/geometric_attention_padding_benchmark.py','src/axiom_gtc/geometric_attention_padding.py','src/axiom_gtc/geometric_transformer_compression.py')},'results':out,'scope':'Same frozen compressed geometry checkpoints, no weights changed; zero-pad Q/K to original value width, same scaled scores and causal mask; isolated full test-block inference and RSS; only execution route changes.'}

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--arm',choices=('classical','hybrid'));p.add_argument('--checkpoint-json');p.add_argument('--pad',action='store_true');a=p.parse_args()
    if a.arm:print(json.dumps(arm(a.arm,json.loads(a.checkpoint_json),a.pad)))
    elif a.out:a.out.write_text(json.dumps(run(),indent=2)+'\n')
    else:p.error('output or arm required')
