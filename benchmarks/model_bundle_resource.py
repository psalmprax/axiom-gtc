"""Fresh-process matched sequential checkpoint restore; CPU only, synthetic."""
import argparse,json,os,time
from pathlib import Path
import torch
from axiom_gtc.model_bundle import save_bundle,load_bundle
from axiom_gtc.mixed_precision import MixedLinear

def factory(device,n):
    return torch.nn.Sequential(torch.nn.Linear(n,n,device=device),torch.nn.ReLU(),torch.nn.Linear(n,n,device=device),torch.nn.ReLU(),torch.nn.Linear(n,n,device=device))
def rss():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):return int(line.split()[1])
    return None
def main():
    from safetensors.torch import save_file,load_file
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=('prepare','dense','packed'),required=True);p.add_argument('--path',required=True);p.add_argument('--n',type=int,default=1024);args=p.parse_args()
    if not 64<=args.n<=1024:raise ValueError('size budget')
    torch.manual_seed(912);torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');d=Path(args.path);n=args.n
    if args.arm=='prepare':
        d.mkdir(parents=True,exist_ok=True);m=factory('cpu',n).eval().requires_grad_(False)
        for l in m:
            if type(l) is torch.nn.Linear:l.weight.copy_(torch.randint(-7,8,l.weight.shape).float()/8)
        a,b=torch.randn(8,n),torch.randn(9,n);plans={}
        for i,l in enumerate(m):
            if type(l) is torch.nn.Linear:plans[str(i)]=MixedLinear(l.weight,a,b,atol=.001,rtol=.001)
            a,b=l(a),l(b)
        save_bundle(m,plans,d/'packed');save_file(m.state_dict(),str(d/'dense.safetensors'))
        x=torch.randn(1,n);save_file({'x':x,'y':m(x)},str(d/'fixture.safetensors'));return
    start=rss();t=time.perf_counter_ns()
    if args.arm=='packed':m=load_bundle(lambda:factory('meta',n),d/'packed',os.environ['GTC_NATIVE_LIBRARY'],max_rows=8)
    else:
        m=factory('meta',n).eval();m.load_state_dict(load_file(str(d/'dense.safetensors')),assign=True);m.requires_grad_(False)
    ms=(time.perf_counter_ns()-t)/1e6;after=rss();fixture=load_file(str(d/'fixture.safetensors'))
    with torch.inference_mode():
        y=m(fixture['x']);torch.testing.assert_close(y,fixture['y'],rtol=.002,atol=.05)
        for _ in range(5):m(fixture['x'])
        ts=[]
        for _ in range(25):
            t=time.perf_counter_ns();m(fixture['x']);ts.append(time.perf_counter_ns()-t)
    import statistics
    files=list((d/'packed').glob('*')) if args.arm=='packed' else [d/'dense.safetensors']
    print(json.dumps(dict(arm=args.arm,n=n,checkpoint_bytes=sum(p.stat().st_size for p in files),load_ms=ms,rss_before_kib=start,rss_after_load_kib=after,rss_after_inference_kib=rss(),median_inference_ns=statistics.median(ts),max_error=float((y-fixture['y']).abs().max()),synthetic=True)),flush=True)
if __name__=='__main__':main()
