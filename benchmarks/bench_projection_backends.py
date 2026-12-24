"""Resident INT8 projection vs Triton and vendor-backed preexpanded FP32 GEMM.

No GPU simulation or CPU speed substitution. Both generated paths receive
the same number of configurations and timed invocations. Latency excludes
packing. The vendor path keeps an extra FP32 matrix to avoid repeated casts.
"""
from hashlib import sha256
from itertools import product
import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path
import json
from statistics import median
from time import perf_counter_ns
import numpy as np
from axiom_gtc.tile_cuda import fixture, projection

try:
    import torch
    import cupy as cp
    import triton
    import triton.language as tl
except ImportError as exc:
    MISSING = str(exc)
else:
    MISSING = None

    @triton.jit
    def _project(X, W, Scale, Y, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        r = tl.program_id(0)*BM+tl.arange(0, BM)
        c = tl.program_id(1)*BN+tl.arange(0, BN)
        acc = tl.zeros((BM, BN), tl.float32)
        for block in range(tl.cdiv(K, BK)):
            j = block*BK+tl.arange(0, BK)
            x = tl.load(X+r[:, None]*K+j[None, :],
                        mask=(r[:, None]<M) & (j[None, :]<K), other=0.)
            w = tl.load(W+j[:, None]*N+c[None, :],
                        mask=(j[:, None]<K) & (c[None, :]<N), other=0)
            acc = tl.dot(x, w.to(tl.float32), acc, input_precision="ieee")
        s = tl.load(Scale+c, mask=c<N, other=0.)
        tl.store(Y+r[:, None]*N+c[None, :], acc*s[None, :],
                 mask=(r[:, None]<M) & (c[None, :]<N))


def configurations():
    return dict(raw=list(product((1, 2, 4, 6), (64, 128, 256))),
                triton=list(product((16, 32, 64), (32, 64), (16, 32))))


def case(shape, replica=0):
    from metrology.paired_latency import design, digest, decide
    m, k, n = shape
    choices = configurations()
    kernels = {tile:cp.RawKernel(projection(tile), "apply") for tile, _ in set(choices["raw"])}
    stream = torch.cuda.current_stream()
    external = cp.cuda.ExternalStream(stream.cuda_stream, device_id=torch.cuda.current_device())
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def prepare(seed):
        w, s, x, expected = fixture(seed, m, k, n)
        x, w, s = [torch.as_tensor(z, device="cuda") for z in (x, w, s)]
        y = torch.empty((m,n), device="cuda", dtype=torch.float32)
        # Exact dyadic scales make these small test products representable.
        expanded = w.float()*s
        with external:
            args = tuple(cp.from_dlpack(z) for z in (w,s,x,y))+(np.int32(m), np.int32(k), np.int32(n))

        def time_one(backend, config):
            if backend == "raw":
                tile, threads = config
                grid = ((n+threads-1)//threads, (m+tile-1)//tile)
                def launch():
                    kernels[tile](grid, (threads,), args, stream=external)
            elif backend == "triton":
                bm, bn, bk = config
                grid = (triton.cdiv(m,bm), triton.cdiv(n,bn))
                def launch():
                    _project[grid](x,w,s,y,m,k,n,bm,bn,bk,num_warps=4)
            else:
                def launch():
                    torch.mm(x,expanded,out=y)
            y.fill_(float("nan"))
            launch()
            if not np.array_equal(y.cpu().numpy(), expected):
                raise ArithmeticError("incorrect projection during warmup")
            start.record(stream)
            for _ in range(20):
                launch()
            stop.record(stream)
            stop.synchronize()
            elapsed = round(start.elapsed_time(stop)*1e6/20)
            out = y.cpu().numpy()
            if elapsed <= 0 or not np.array_equal(out, expected):
                raise ArithmeticError("incorrect projection or timing")
            return elapsed, sha256(out).hexdigest()
        return time_one

    rng = np.random.default_rng(814+replica)
    times = {(family, spec):[] for family in choices for spec in choices[family]}
    keys = list(times)
    tick = perf_counter_ns()
    for i in range(8):
        time_one = prepare(i+1000*replica)
        rng.shuffle(keys)
        for key in keys:
            times[key].append(time_one(*key)[0])
    tune_ns = perf_counter_ns()-tick
    picks = {f:min(choices[f], key=lambda c:median(times[f,c])) for f in choices}
    arms = dict(base=("torch_mm", ()), fixed=("triton", picks["triton"]), trial=("raw", picks["raw"]))
    plan = design([str(i+1000*replica) for i in range(100,124)], [str(m) for m in arms.values()], 814+replica)
    lock = digest(plan)
    rows = []
    for key, order in zip(plan["inputs"], plan["orders"]):
        time_one = prepare(int(key))
        results = {m:time_one(*arms[m]) for m in order}
        rows.append(dict(input=key, order=order, ns={m:v[0] for m,v in results.items()},
                         output={m:v[1] for m,v in results.items()}))
    return dict(shape=shape, expanded_bytes=4*k*n, tuning_ns=tune_ns,
                calibration={str(key):v for key,v in times.items()}, plan=plan,
                commitment=lock, rows=rows, result=decide(plan,lock,rows))


def run(replica=0):
    if MISSING or not torch.cuda.is_available():
        runtime=globals().get("torch")
        return dict(status="unavailable", reason=MISSING or "CUDA required", speedup=None,
                    architecture=platform.machine(),
                    torch_version=str(runtime.__version__) if runtime is not None else None,
                    cuda_devices=runtime.cuda.device_count() if runtime is not None else None)
    if cp.cuda.runtime.is_hip or torch.version.hip or torch.cuda.get_device_capability()[0]<8:
        return dict(status="unavailable", reason="NVIDIA compute capability >= 8 required", speedup=None)
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with cp.cuda.Device(torch.cuda.current_device()):
            source = sha256(Path(__file__).read_bytes()+b"".join(
                projection(tile).encode() for tile in (1,2,4,6))).hexdigest()
            return dict(status="measured", replica=replica, source=source, protocol=2,
                        pid=os.getpid(), host=platform.node(), pci_bus=cp.cuda.Device().pci_bus_id,
                        
                        driver=cp.cuda.runtime.driverGetVersion(),
                        runtime=cp.cuda.runtime.runtimeGetVersion(),
                        capability=list(torch.cuda.get_device_capability()), torch=str(torch.__version__), triton=triton.__version__,
                        cupy=cp.__version__, gpu=torch.cuda.get_device_name(),
                        cases=[case(shape,replica) for shape in ((47,256,768),(32,512,256),(65,257,513))])
    finally:
        torch.set_float32_matmul_precision(old)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certify", action="store_true")
    parser.add_argument("--replica",type=int,choices=(0,1),default=0)
    args = parser.parse_args()
    if args.certify:
        from metrology.device_certificate import certify
        reports=[]
        for replica in range(2):
            process=subprocess.run([sys.executable,str(Path(__file__).resolve()),
                                    "--replica",str(replica)],capture_output=True,text=True)
            if process.returncode not in (0,2):
                raise RuntimeError(process.stderr[-3000:])
            report=json.loads(process.stdout)
            if report["status"]=="unavailable":
                break
            reports.append(report)
        if len(reports)==2:
            verdict=certify(reports)
            report=dict(status="passed" if verdict["passed"] else "below_target",
                        reports=reports,verdict=verdict)
    else:
        report=run(args.replica)
    print(json.dumps(report,indent=2,allow_nan=False))
    raise SystemExit(2 if report["status"]=="unavailable" else int(report["status"]=="below_target"))
