"""Lightweight parent replays all frozen checkpoints in fresh measurement processes.

Avoid importing Torch in the launcher so child resource high-watermarks do not
inherit the large training orchestration process footprint before exec.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def run():
    p=ROOT/'benchmarks/geometric-transformer-compression-receipt.json';r=json.loads(p.read_text());out={}
    for mode,x in r['results'].items():
        checkpoints={'original':x['original_checkpoint'],'dense_continued':x['dense_continued']['checkpoint'],**{k:v['selected_checkpoint'] for k,v in x['methods'].items()}}
        results={}
        for name,cp in checkpoints.items():
            args=[sys.executable,str(ROOT/'benchmarks/geometric_transformer_compression.py'),'--evaluate',mode,'--checkpoint-json',json.dumps(cp)]
            v=json.loads(subprocess.run(args,cwd=ROOT,text=True,capture_output=True,check=True).stdout)
            if name=='original':old=x['original_evaluation']
            elif name=='dense_continued':old=x['dense_continued']['evaluation']
            else:old=x['methods'][name]['evaluation']
            if abs(v['test']['nll']-old['test']['nll'])>1e-6 or v['test']['accuracy']!=old['test']['accuracy']:raise ValueError('checkpoint replay metrics changed')
            results[name]=v
        out[mode]=results
    return {'initial_receipt_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ('benchmarks/geometric_compression_inference_replay.py','benchmarks/geometric_transformer_compression.py','src/axiom_gtc/geometric_transformer_compression.py')},'results':out,'scope':'Same saved checkpoints and held-out metrics in fresh evaluation subprocesses launched from lightweight standard-library-only parent; five matched test-block forward times, whole-process peak RSS includes Torch/import/model/validation/inference. No RSS reduction if measured equal or larger; no physical claim.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2)+'\n')
