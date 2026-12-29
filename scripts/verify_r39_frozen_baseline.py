"""Verify immutable R38 source snapshots and current copies in local clones."""
import argparse,hashlib,json,subprocess
from pathlib import Path
DEFAULT=Path(__file__).resolve().parents[1]
def verify(manifest,gtc,loop):
    m=json.loads(Path(manifest).read_text());count=0
    for name,p in [('axiom-gtc',gtc),('axiom-loop',loop)]:
        r=m['repositories'][name]
        def git(*args):return subprocess.check_output(['git','-C',str(p),*args])
        if git('rev-parse',r['head']+'^{tree}').decode().strip()!=r['tree']:raise RuntimeError('tree mismatch')
        for path,info in r['paths'].items():
            b=git('show',r['head']+':'+path)
            if len(b)!=info['size'] or hashlib.sha256(b).hexdigest()!=info['sha256']:raise RuntimeError('frozen object mismatch: '+path)
            if (Path(p)/path).read_bytes()!=b:raise RuntimeError('working benchmark changed: '+path)
            count+=1
    return count
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--gtc',type=Path,default=DEFAULT);a.add_argument('--loop',type=Path,required=True);a.add_argument('--manifest',type=Path,default=DEFAULT/'benchmarks/r39/R38_BENCHMARK.json');p=a.parse_args()
    print('Verified immutable R38 source and working paths:',verify(p.manifest,p.gtc,p.loop))
