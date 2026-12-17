"""Actual Ampere+ CUDA validation, never reports a GPU result without execution."""
import argparse,json,statistics,time
import torch
from axiom_gtc.hybrid_ops import CudaPacked4

def main():
    p=argparse.ArgumentParser();p.add_argument('--scalar',required=True);p.add_argument('--tensor',required=True);args=p.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0]<8:raise RuntimeError('Ampere+ CUDA GPU required')
    torch.manual_seed(2026);device=torch.device('cuda:0');records=[]
    for r,n,o in ((1,31,17),(17,128,65),(32,1024,512),(64,8192,128)):
        x=torch.randint(-128,128,(r,n),dtype=torch.int8);w=torch.randint(-8,8,(o,n),dtype=torch.int8)
        cpu=(x.long()-127)@w.long().T;x=x.to(device);w=w.to(device)
        rec=dict(rows=r,n=n,o=o)
        for name,lib,tc in (('scalar',args.scalar,False),('tensor',args.tensor,True)):
            op=CudaPacked4(lib,w,tensor_core=tc)
            torch.testing.assert_close(op.apply(x,zero_point=127).cpu(),cpu,rtol=0,atol=0)
            for _ in range(5):op.apply(x,zero_point=127)
            times=[]
            for _ in range(20):
                t=time.perf_counter_ns();op.apply(x,zero_point=127);times.append(time.perf_counter_ns()-t)
            rec[name+'_ns']=statistics.median(times)
        rec['speedup']=rec['scalar_ns']/rec['tensor_ns'];records.append(rec)
    print(json.dumps(dict(device=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),torch=torch.__version__,cuda=torch.version.cuda,records=records)),flush=True)
if __name__=='__main__':main()
