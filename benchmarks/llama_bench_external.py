"""Run caller-installed llama-bench on a caller-supplied GGUF.

No download or build is implicit. Record executable and model digests,
engine build metadata, command, repetitions, CPU threads and raw JSON.
Only compare equivalent model/revision/tokenization/precision policies.
"""
import argparse,hashlib,json,subprocess
from pathlib import Path
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--binary',required=True);p.add_argument('--gguf',required=True);p.add_argument('--threads',type=int,default=2);p.add_argument('--prompt-tokens',type=int,default=128);p.add_argument('--generation-tokens',type=int,default=32);p.add_argument('--repetitions',type=int,default=5);a=p.parse_args()
    if not 1<=a.threads<=64 or not 1<=a.prompt_tokens<=4096 or not 1<=a.generation_tokens<=512 or not 2<=a.repetitions<=31:raise ValueError('llama benchmark budget')
    binary=Path(a.binary).resolve(strict=True);model=Path(a.gguf).resolve(strict=True)
    cmd=[str(binary),'-m',str(model),'-t',str(a.threads),'-p',str(a.prompt_tokens),'-n',str(a.generation_tokens),'-r',str(a.repetitions),'-ngl','0','-o','json']
    r=subprocess.run(cmd,check=True,capture_output=True,text=True,timeout=3600)
    data=json.loads(r.stdout)
    if type(data) is not list or not data:raise ValueError('llama-bench JSON')
    print(json.dumps(dict(engine='llama.cpp',binary_sha256=sha(binary),gguf_sha256=sha(model),command=cmd,records=data,comparable_quality_verified=False)),flush=True)
if __name__=='__main__':main()
