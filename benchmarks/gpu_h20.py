"""Actual Ampere+ CUDA validation, never reports a GPU result without execution."""
import argparse,json,statistics,time,hashlib
from pathlib import Path
import torch
from axiom_gtc.hybrid_ops import CudaPacked4,CudaInt8

def main():
    p=argparse.ArgumentParser();p.add_argument('--scalar',required=True);p.add_argument('--tensor',required=True);args=p.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0]<8:raise RuntimeError('Ampere+ CUDA GPU required')
    torch.manual_seed(2026);device=torch.device('cuda:0');records=[]
    for r,n,o in ((1,31,17),(17,128,65),(32,1024,512),(64,8192,128)):
        x=torch.randint(-128,128,(r,n),dtype=torch.int8);w=torch.randint(-8,8,(o,n),dtype=torch.int8)
        cpu=(x.long()-127)@w.long().T;x=x.to(device);w=w.to(device)
        rec=dict(rows=r,n=n,o=o,exact_cpu_parity=True)
        ops={'scalar':CudaPacked4(args.scalar,w,tensor_core=False),
             'tensor':CudaPacked4(args.tensor,w,tensor_core=True)}
        times={name:[] for name in ops}
        for op in ops.values():
            torch.testing.assert_close(op.apply(x,zero_point=127).cpu(),cpu,rtol=0,atol=0)
            for _ in range(5):op.apply(x,zero_point=127)
        for i in range(20):
            for name in (('tensor','scalar') if i%2 else ('scalar','tensor')):
                torch.cuda.synchronize(device)
                t=time.perf_counter_ns()
                result=ops[name].apply(x,zero_point=127)
                torch.cuda.synchronize(device)
                times[name].append(time.perf_counter_ns()-t)
                torch.testing.assert_close(result.cpu(),cpu,rtol=0,atol=0)
                del result
        for name,values in times.items():
            rec[name+'_ns']=statistics.median(values)
            rec[name+'_p95_ns']=sorted(values)[18]
        rec['paired_speedup']=statistics.median(a/b for a,b in zip(times['scalar'],times['tensor']))
        rec['speedup']=rec['scalar_ns']/rec['tensor_ns'];records.append(rec)
    int8=[]
    for r,n,o in ((17,257,65),(32,1024,512),(16,8193,128)):
        x=torch.randint(-128,128,(r,n),dtype=torch.int8);w=torch.randint(-128,128,(o,n),dtype=torch.int8)
        ref=(x.long()-127)@w.long().T;x=x.to(device);op=CudaInt8(args.tensor,w.to(device))
        torch.testing.assert_close(op.apply(x,zero_point=127).cpu(),ref,rtol=0,atol=0)
        for _ in range(5):op.apply(x,zero_point=127)
        t=[]
        for _ in range(20):
            torch.cuda.synchronize()
            start=time.perf_counter_ns()
            result=op.apply(x,zero_point=127)
            torch.cuda.synchronize()
            t.append(time.perf_counter_ns()-start)
            torch.testing.assert_close(result.cpu(),ref,rtol=0,atol=0)
            del result
        int8.append(dict(shape=[r,n,o],median_ns=statistics.median(t),p95_ns=sorted(t)[18],exact_cpu_parity=True))
    binaries={k:hashlib.sha256(Path(v).read_bytes()).hexdigest() for k,v in vars(args).items()}
    print(json.dumps(dict(int8=int8,binary_sha256=binaries,verified_samples_per_route=20,
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),timing='synchronised wall clock',device=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),torch=torch.__version__,cuda=torch.version.cuda,records=records)),flush=True)
if __name__=='__main__':main()
