"""R27 opt-in reused caller output comparison, separate from fresh-output panel.

One fresh process per case/method/round; compare exact common mathematical
output. Dense FP64 and PyTorch CSR FP64 are admitted only when a conservative
absolute partial-sum bound is <= 2**53. No tuning or promotion from this panel.
"""
from __future__ import annotations
import argparse, array, gc, hashlib, json, os, platform, random, resource, statistics, subprocess, sys, tempfile, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SEED=72820261228
CASES=(
    ('tiny', (64,64,64,64), .02,1,None),
    ('medium_sparse', (256,256,256,256), .02,16,None),
    ('rectangular', (96,512,256,192), .05,4,None),
    ('wide_sparse',(1024,1024,1024,1024),.002,16,None),
    ('wide_structural',(1024,1024,1024,1024),.18,16,32),
    ('dense_row',(128,128,128,128),.50,64,None),
    ('empty',(512,512,512),0.,16,None),
    ('holdout_rect',(192,320,512,96),.025,8,None),
    ('holdout_wider',(1536,1536,1536),.0015,32,None),
    ('holdout_dense',(192,192,192),.35,32,None),
    ('holdout_wide_i64',(256,256,256,256),.015,3,None),
)
METHODS=('gtc_bound_plan','gtc_direct_plan','scipy_csr_i64','numpy_dense_f64')
THREAD_ENV={k:'1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS')}

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def make_fixture(case, out):
    import numpy as np
    name,dims,density,lanes,structural=case; rng=np.random.default_rng(SEED+CASES.index(case)); mats=[]; payload={}
    active=[np.sort(rng.choice(n,structural,replace=False)) if structural else np.arange(n) for n in dims]
    for i,(m,n) in enumerate(zip(dims,dims[1:])):
        left,right=active[i:i+2];k=int(len(left)*len(right)*density)
        z=np.sort(rng.choice(len(left)*len(right),k,replace=False));rows=left[z//len(right)];cols=right[z%len(right)]
        val=rng.choice(np.array([-3,-2,-1,1,2,3],dtype=np.int64),k)
        if name=='holdout_wide_i64':val*=1000
        offsets=np.r_[0,np.cumsum(np.bincount(rows,minlength=m))].astype(np.int32)
        payload.update({f'rp{i}':offsets,f'ci{i}':cols.astype(np.int32),f'v{i}':val});mats.append((rows.tolist(),cols.tolist(),val.tolist()))
    xs=rng.integers(-2,3,(4,dims[-1],lanes),dtype=np.int64)
    # Independent Python arbitrary-integer row accumulation, no NumPy/SciPy matmul.
    expected=[]; bounds=[int(np.max(np.abs(xs)))]
    for i in reversed(range(len(mats))):
        rp=payload[f'rp{i}'];vals=payload[f'v{i}'];max_row=sum_abs=0
        for l,h in zip(rp[:-1],rp[1:]):max_row=max(max_row,sum(abs(int(v)) for v in vals[l:h]))
        bounds.append(bounds[-1]*max_row)
    if max(bounds)>2**53:raise ValueError('FP64 exact partial-sum preflight failed')
    if sum(len(x[2]) for x in mats)*lanes>10_000_000:raise ValueError('GTC work cap')
    for x in xs:
        y=x.tolist()
        for i in reversed(range(len(mats))):
            z=[[0]*lanes for _ in range(dims[i])]
            for r,c,v in zip(*mats[i]):
                for j in range(lanes):z[r][j]+=v*y[c][j]
            y=z
        expected.append(y)
    payload.update(xs=xs,expected=np.array(expected,dtype=np.int64),dims=np.array(dims,dtype=np.int64),max_abs_partial_bound=np.array(bounds,dtype=np.int64))
    np.savez(out,**payload)
    return dict(case=name,dims=dims,lanes=lanes,stage_nnz=[len(x[2]) for x in mats],density=density,active=structural,max_abs_partial_bound=bounds,expected_sha256=hashlib.sha256(payload['expected'].tobytes()).hexdigest(),fixture_sha256=sha(out))

def rss():
    d={}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:','VmHWM:')):d[line.split(':')[0]]=int(line.split()[1])
    return d

def percentile(values,p):
    v=sorted(values);return v[min(len(v)-1,int((len(v)-1)*p+.999999))]

def worker(a):
    # Set affinity and thread env before numerical imports. CPU pinned externally too.
    for k,v in THREAD_ENV.items():os.environ[k]=v
    if a.cpu is not None:os.sched_setaffinity(0,{a.cpu})
    t0=time.perf_counter_ns();import numpy as np
    method=a.method
    if method.startswith('gtc'):
        sys.path.insert(0,a.base_python if method.startswith('gtc_base') else str(ROOT/'src'));from axiom_gtc import NativeEngine,CSRMatrixI64,SparseTensor
        backend_version=a.base if method.startswith('gtc_base') else 'R27 direct native typed+AVX2 wide candidate'
    elif method=='scipy_csr_i64':
        import scipy;from scipy.sparse import csr_matrix
        backend_version=scipy.__version__
    elif method=='numpy_dense_f64':backend_version=np.__version__
    elif method.startswith('torch'):
        import torch;torch.set_num_threads(1);torch.set_num_interop_threads(1)
        backend_version=torch.__version__
    else:raise ValueError('unknown method')
    from threadpoolctl import threadpool_info
    native_threads=threadpool_info()
    for t in native_threads:
        if 'filepath' in t:t['library_basename']=Path(t.pop('filepath')).name
    import_ns=time.perf_counter_ns()-t0
    print(json.dumps(dict(ready=True,import_ns=import_ns)),flush=True)
    z=np.load(a.fixture,allow_pickle=False); dims=tuple(map(int,z['dims']));xs=z['xs'];expected=z['expected'];lanes=xs.shape[-1]
    bufs=[(z[f'rp{i}'],z[f'ci{i}'],z[f'v{i}']) for i in range(len(dims)-1)];z.close()
    gc.collect();before=rss();t=time.perf_counter_ns();close=lambda:None
    if method.startswith('gtc'):
        te=time.perf_counter_ns();engine=NativeEngine(a.library);engine_init_ns=time.perf_counter_ns()-te
        tm=time.perf_counter_ns();projected=method.endswith('projected');work=sum(len(v) for _,_,v in bufs)*lanes
        if method.startswith('gtc_direct') or method.startswith('gtc_bound'):
            descriptors=[((m,n),rp,ci,v) for m,n,(rp,ci,v) in zip(dims,dims[1:],bufs)]
            plan=engine.prepare_csr_chain_buffers_i64(descriptors,max_multiplications=10_000_000,projected=projected)
        else:
            mats=[CSRMatrixI64.from_csr_buffers((m,n),rp,ci,v) for m,n,(rp,ci,v) in zip(dims,dims[1:],bufs)]
            fn=engine.prepare_projected_csr_chain_i64 if projected else engine.prepare_csr_chain_i64
            plan=fn(mats,max_multiplications=10_000_000);del mats
        plan_prepare_ns=time.perf_counter_ns()-tm;close=plan.close
        incoord=np.asarray(plan.input_coordinates,dtype=np.intp) if projected else None
        outcoord=np.asarray(plan.output_coordinates,dtype=np.intp) if projected else None
        payload=plan.retained_payload_bytes;coords_bytes=(incoord.nbytes+outcoord.nbytes) if projected else 0
        if method=='gtc_bound_plan':
            bound_input=np.empty((dims[-1],lanes),dtype=np.int64);bound_output=np.empty((dims[0],lanes),dtype=np.int64)
            call=plan.bind_batch_buffers(bound_input,lanes,bound_output,max_multiplications=10_000_000)
            workspace_bytes=bound_input.nbytes+bound_output.nbytes
            def apply(x):
                np.copyto(bound_input,x);return call()
        else:
            workspace_bytes=0
            def apply(x):
                raw=plan.execute_batch_buffer(x,lanes,max_multiplications=10_000_000)
                return np.frombuffer(raw,dtype=np.int64).reshape(dims[0],lanes)
    elif method=='scipy_csr_i64':
        mats=[csr_matrix((v,ci,rp),shape=(m,n),copy=True) for m,n,(rp,ci,v) in zip(dims,dims[1:],bufs)]
        payload=sum(m.data.nbytes+m.indices.nbytes+m.indptr.nbytes for m in mats);coords_bytes=0
        reused=np.empty((dims[0],lanes),dtype=np.int64);workspace_bytes=reused.nbytes
        def apply(x):
            y=x
            for m in reversed(mats):y=m@y
            np.copyto(reused,y);return reused
    elif method=='numpy_dense_f64':
        mats=[]
        for m,n,(rp,ci,v) in zip(dims,dims[1:],bufs):
            dense=np.zeros((m,n),np.float64)
            for r in range(m):dense[r,ci[rp[r]:rp[r+1]]]=v[rp[r]:rp[r+1]]
            mats.append(dense)
        payload=sum(m.nbytes for m in mats);coords_bytes=0
        buf=np.empty((dims[-1],lanes),dtype=np.float64)
        temps=[np.empty((dims[i],lanes),dtype=np.float64) for i in range(len(dims)-1)]
        reused=np.empty((dims[0],lanes),dtype=np.int64)
        workspace_bytes=buf.nbytes+sum(t.nbytes for t in temps)+reused.nbytes
        def apply(x):
            np.copyto(buf,x);y=buf
            for i in reversed(range(len(mats))):np.matmul(mats[i],y,out=temps[i]);y=temps[i]
            np.copyto(reused,y,casting='unsafe');return reused
    else:
        mats=[]
        for m,n,(rp,ci,v) in zip(dims,dims[1:],bufs):
            crow=torch.from_numpy(rp.copy());cols=torch.from_numpy(ci.copy());values=torch.from_numpy(v.astype(np.float64))
            sparse=torch.sparse_csr_tensor(crow,cols,values,size=(m,n));mats.append(sparse if method=='torch_csr_f64' else sparse.to_dense())
        if method=='torch_csr_f64':payload=sum(sum(v.numel()*v.element_size() for v in (m.crow_indices(),m.col_indices(),m.values())) for m in mats)
        else:payload=sum(m.numel()*m.element_size() for m in mats)
        coords_bytes=0
        def apply(x):
            y=torch.from_numpy(x.astype(np.float64))
            for m in reversed(mats):y=m@y
            return y.to(dtype=torch.int64).numpy()
    setup_ns=time.perf_counter_ns()-t;gc.collect();prepared=rss()
    errors=0;max_abs_error=0
    def verify(y,k):
        nonlocal errors,max_abs_error
        if y.shape!=expected[k].shape or y.dtype!=np.int64:raise AssertionError(('shape or dtype',method,y.shape,y.dtype))
        delta=np.abs(y-expected[k]);errors+=int(np.count_nonzero(delta));max_abs_error=max(max_abs_error,int(delta.max(initial=0)))
        if np.any(delta):raise AssertionError((method,k,max_abs_error))
    try:
        t=time.perf_counter_ns();y=apply(xs[0]);first_ns=time.perf_counter_ns()-t;verify(y,0);first_rss=rss()
        for i in range(4):verify(apply(xs[i]),i)
        samples=[];cpu_samples=[];block_samples=[];logical_vectors=0
        # Individual calls timed (packing, execution, dense int64 reconstruction); every output checked outside the timer.
        for block in range(a.blocks):
            block_times=[]
            for j in range(12):
                k=(block*12+j)%len(xs);cpu_t=time.process_time_ns();t=time.perf_counter_ns();y=apply(xs[k]);elapsed=time.perf_counter_ns()-t;cpu_elapsed=time.process_time_ns()-cpu_t
                samples.append(elapsed);cpu_samples.append(cpu_elapsed);block_times.append(elapsed);logical_vectors+=lanes;verify(y,k)
            block_samples.append(sum(block_times))
        after=rss()
        out=dict(method=method,version=backend_version,numpy=np.__version__,threads=native_threads,affinity=sorted(os.sched_getaffinity(0)),import_ns=import_ns,setup_ns=setup_ns,engine_init_ns=engine_init_ns if method.startswith('gtc') else None,plan_prepare_ns=plan_prepare_ns if method.startswith('gtc') else None,first_ns=first_ns,warm_samples_ns=samples,warm_cpu_samples_ns=cpu_samples,block_ns=block_samples,warm_median_ns=statistics.median(samples),warm_p95_ns=percentile(samples,.95),throughput_vectors_s=logical_vectors*1e9/sum(samples),retained_payload_bytes=int(payload),coordinate_bytes=int(coords_bytes),persistent_workspace_bytes=int(workspace_bytes),rss_before_kib=before,rss_prepared_kib=prepared,rss_first_kib=first_rss,rss_end_kib=after,process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,verified_calls=1+4+len(samples),max_abs_error=max_abs_error,num_mismatches=errors)
        print(json.dumps(out),flush=True)
    finally:close()

def negatives(library):
    import numpy as np
    from scipy.sparse import csr_matrix
    sys.path.insert(0,str(ROOT/'src'));from axiom_gtc import NativeEngine,CSRMatrixI64,SparseTensor
    e=NativeEngine(library);rows=[]
    for name,val,x in [('int64_overflow',2**62,4),('float64_precision',2**53+1,1),('safe_boundary',2**53-1,1)]:
        expected=int(val)*int(x);mat=CSRMatrixI64.from_sparse(SparseTensor((1,1),[((0,0),val)]))
        with e.prepare_csr_chain_i64([mat]) as plan:
            try:r=int(plan.execute_batch(array.array('q',[x]),1)[0]);gtc={'status':'accepted','value':r}
            except Exception as exc:gtc={'status':'rejected','error_type':type(exc).__name__}
        with np.errstate(over='ignore',invalid='ignore'):
            nq=int((np.array([[val]],dtype=np.int64)@np.array([[x]],dtype=np.int64))[0,0]);sc=int((csr_matrix(np.array([[val]],dtype=np.int64))@np.array([[x]],dtype=np.int64))[0,0]);f=int((np.array([[val]],dtype=np.float64)@np.array([[x]],dtype=np.float64))[0,0])
        rows.append(dict(case=name,expected=str(expected),gtc=gtc,numpy_i64=str(nq),scipy_i64=str(sc),float64_result=str(f),float64_admitted=abs(val)*abs(x)<=2**53))
    if rows[0]['gtc']['status']!='rejected' or rows[1]['gtc'].get('value')!=2**53+1 or rows[2]['gtc'].get('value')!=2**53-1:raise AssertionError(rows)
    return rows

def main(a):
    for k,v in THREAD_ENV.items():os.environ[k]=v
    if a.cpu is not None:os.sched_setaffinity(0,{a.cpu})
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    base=a.base or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip();library=str(Path(a.library).resolve());base_library=str(Path(a.base_library).resolve());base_python=str(Path(a.base_python).resolve())
    metadata=dict(base=base,baseline_library_sha256=sha(base_library),library_sha256=sha(library),candidate_csr_py_sha256=sha(ROOT/'src/axiom_gtc/csr.py'),candidate_chain_py_sha256=sha(ROOT/'src/axiom_gtc/csr_chain_plan.py'),native_source_sha256=sha(ROOT/'native/src/gtc.cpp'),platform=platform.platform(),python=sys.version,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],cpu_model=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown'),thread_env=THREAD_ENV,affinity=sorted(os.sched_getaffinity(0)),seed=SEED,rounds=a.rounds,blocks=a.blocks,energy='UNAVAILABLE: no permissioned physical energy meter; process CPU time is not energy',cold_definition='fresh process per case/method/round; OS page cache not flushed, startup=spawn+imports; first call measured separately; no hardware cache flush',scope='Reusable caller-owned output comparison: GTC bound input copy+native output reuse, SciPy output copy, NumPy preallocated stage arrays and cast; direct GTC fresh-output reference separate. All outputs verified immediately before next call; reused output is mutable.',fixtures=[],results=[],negative_controls=[])
    cases=[x for x in CASES if not a.cases or x[0] in a.cases];methods=[m for m in METHODS if not a.methods or m in a.methods]
    with tempfile.TemporaryDirectory() as td:
        for case in cases:
            fixture=str(Path(td)/(case[0]+'.npz'));info=make_fixture(case,fixture);metadata['fixtures'].append(info)
            for rep in range(a.rounds):
                order=list(methods);random.Random(SEED+CASES.index(case)*11+rep).shuffle(order)
                for method in order:
                    cmd=[sys.executable,str(Path(__file__).resolve()),'--worker','--fixture',fixture,'--method',method,'--library',base_library if method.startswith('gtc_base') else library,'--base',base,'--base-python',base_python,'--blocks',str(a.blocks)]
                    if a.cpu is not None:cmd+=['--cpu',str(a.cpu)]
                    t=time.perf_counter_ns();p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env={**os.environ,**THREAD_ENV})
                    ready=p.stdout.readline();startup_ns=time.perf_counter_ns()-t
                    stdout,stderr=p.communicate(timeout=180)
                    if p.returncode!=0:raise RuntimeError((case[0],method,ready,stdout,stderr[-2000:]))
                    if not json.loads(ready)['ready']:raise RuntimeError('missing ready')
                    result=json.loads(stdout);result.update(case=case[0],round=rep,startup_ns=startup_ns,whole_process_ns=time.perf_counter_ns()-t);metadata['results'].append(result)
                    print(case[0],method,rep,'warm us',round(result['warm_median_ns']/1e3,2),'setup ms',round(result['setup_ns']/1e6,2),'mem KiB',result['process_peak_rss_kib'],flush=True)
                    (out/'results.json').write_text(json.dumps(metadata,indent=2)+'\n')
    metadata['negative_controls']=negatives(library);(out/'results.json').write_text(json.dumps(metadata,indent=2)+'\n')

def cli():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--library',required=True);ap.add_argument('--output');ap.add_argument('--cpu',type=int);ap.add_argument('--rounds',type=int,default=2);ap.add_argument('--blocks',type=int,default=5);ap.add_argument('--cases',nargs='*');ap.add_argument('--methods',nargs='*');ap.add_argument('--worker',action='store_true');ap.add_argument('--fixture');ap.add_argument('--method');ap.add_argument('--base');ap.add_argument('--base-python');ap.add_argument('--base-library')
    a=ap.parse_args();worker(a) if a.worker else main(a)
if __name__=='__main__':cli()
