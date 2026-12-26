"""Device comparison for the extracted *scientific binary-field* workload.
Uses ordinary CuPy primitives if an actual CUDA device is present. No simulated
GPU result, no fallback timing labeled GPU, no requirement to install CuPy.
"""
import json,struct,sys,time
import numpy as np
def benchmark(path):
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount()<1:return {"status":"NO_CUDA_DEVICE"}
        device=cp.cuda.Device()
    except Exception as exc:return {"status":"CUDA_UNAVAILABLE","reason":type(exc).__name__+": "+str(exc)}
    with open(path,'rb') as f:
        n,d=struct.unpack('<II',f.read(8));m=np.frombuffer(f.read(),dtype='<u4').reshape(n,d).copy()
    if not 1<=d<=32:raise ValueError("degree")
    b=269;rng=np.random.default_rng(9026);x=rng.integers(0,1<<d,size=(n,b),dtype=np.uint32)
    reference=np.bitwise_count(m[:,:,None]&x[:,None,:])&1
    # Match row-major matrix/row/batch layout and include transfer measurement.
    def operation(M,X):
        z=M[:,:,None]&X[:,None,:]
        for shift in (16,8,4,2,1):z=z^(z>>shift)
        return (z&1).astype(cp.uint8)
    M=cp.asarray(m);X=cp.asarray(x)
    if not np.array_equal(cp.asnumpy(operation(M,X)),reference):raise ValueError("device mismatch")
    kernel=[];total=[]
    for _ in range(21):
        a,bend=cp.cuda.Event(),cp.cuda.Event();a.record();Y=operation(M,X);bend.record();bend.synchronize()
        kernel.append(float(cp.cuda.get_elapsed_time(a,bend)))
        t=time.perf_counter();Y=cp.asnumpy(operation(cp.asarray(m),cp.asarray(x)));device.synchronize()
        total.append((time.perf_counter()-t)*1000)
        if not np.array_equal(Y,reference):raise ValueError("device mismatch")
    props=cp.cuda.runtime.getDeviceProperties(device.id)
    name=props["name"];name=name.decode() if isinstance(name,bytes) else str(name)
    return {"status":"EXACT_CUDA_DEVICE_BENCHMARK","device":name,"matrices":n,"degree":d,"outputs":reference.size,"device_ms":float(np.median(kernel)),"transfer_inclusive_ms":float(np.median(total))}
if __name__=="__main__":print(json.dumps(benchmark(sys.argv[1]),indent=2))
