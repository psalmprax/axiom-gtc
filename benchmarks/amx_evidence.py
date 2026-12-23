"""AMX-capable host only: matched packed INT8/INT4 parity and timing."""
import os,json,statistics,time,hashlib
from pathlib import Path
import torch
from axiom_gtc.mixed_precision import MixedLinear
from axiom_gtc.residual_int8 import ResidualInt8
from axiom_gtc.packed_prefill import PackedPrefill
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.manual_seed(77)
    lib=os.environ['GTC_NATIVE_LIBRARY']
    binary = hashlib.sha256(Path(lib).read_bytes()).hexdigest()
    for n,o in ((256,256),(1024,1024),(2048,1024)):
        w=torch.randn(o,n)*.02;a,b=torch.randn(8,n),torch.randn(9,n);p=MixedLinear(w,a,b,atol=.03,rtol=.03)
        amx=ResidualInt8(p,lib,activation_atol=.02,min_rows=1,backend='amx')
        if not amx._amx():raise RuntimeError('AMX CPU capability or OS tile permission unavailable; no AMX result')
        vnni=ResidualInt8(p,lib,activation_atol=.02,min_rows=1);prefill=PackedPrefill(p,lib)
        for rows in (1,16,32,63):
            if rows*n*o>200000000:continue
            x=torch.randn(rows,n);y,info=amx.apply_with_report(x)
            if info.get('isa')!='amx_int8':raise RuntimeError('AMX was not executed: '+str(info))
            ref=vnni.apply(x);torch.testing.assert_close(y,ref,atol=5e-5,rtol=5e-5)
            routes={'amx':amx.apply_with_report,'native':vnni.apply_with_report,'prefill':prefill.apply};ts={k:[] for k in routes};keys=list(routes)
            for fn in routes.values():
                for _ in range(3):fn(x)
            for i in range(31):
                for k in keys[i%len(keys):]+keys[:i%len(keys)]:
                    t=time.perf_counter_ns()
                    result=routes[k](x)
                    ts[k].append(time.perf_counter_ns()-t)
                    if k!='prefill':
                        actual,route=result
                        expected='amx_int8' if k=='amx' else vnni.native_isa
                        if route.get('isa')!=expected:
                            raise RuntimeError('timed fallback: '+str(route))
                        torch.testing.assert_close(actual,ref,atol=5e-5,rtol=5e-5)
                    del result
            print(json.dumps(dict(kind='amx_actual',library_sha256=binary,verified_samples_per_integer_route=31,shape=[rows,n,o],native_isa=vnni.native_isa,amx_route=info,median_ns={k:statistics.median(v) for k,v in ts.items()},p95_ns={k:sorted(v)[29] for k,v in ts.items()},speedup_vs_native=statistics.median(ts["native"])/statistics.median(ts["amx"]),max_abs_error=float((y-ref).abs().max()),logical_weight_bytes=p.storage_bytes)),flush=True)
if __name__=='__main__':main()
