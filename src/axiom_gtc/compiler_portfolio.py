"""Shared checked integer SSA and compiler-independent execution portfolio.

Only independently verified LinearCircuit objects are lowered. Bounds on
every intermediate justify signed int64 arithmetic on admitted inputs.
No compiler candidate is accepted based on timing alone.
"""
from dataclasses import dataclass
from functools import lru_cache
import ctypes as C
import hashlib,json,platform,shutil,statistics,subprocess,tempfile,time
from pathlib import Path
import numpy as np
from .linear_circuit import LinearCircuit
from .compiled_circuit import emit_source
@dataclass(frozen=True)
class IntegerIR:
    n:int
    nodes:tuple
    outputs:tuple
    limit:int
    max_rows:int
    @classmethod
    def from_certificate(cls,w,c):
        if type(c) is not LinearCircuit or not c.verify(w):raise ValueError('independent certificate rejected')
        _,limit=emit_source(w,c)
        return cls(c.n,c.nodes,c.outputs,limit,min(4096,20000000//(c.n+len(c.outputs)+len(c.nodes))))
    @property
    def digest(self):return hashlib.sha256(json.dumps([1,self.n,self.nodes,self.outputs,self.limit,self.max_rows],separators=(',',':')).encode()).hexdigest()
    def rust(self):
        n=self.n;o=len(self.outputs)
        s=['#[no_mangle] pub unsafe extern "C" fn gtc_aot(x:*const i64,y:*mut i64,rows:usize)->i32 {',
           f'if x.is_null() || y.is_null() || rows==0 || rows>{self.max_rows} {{return 1;}}',
           f'let x=std::slice::from_raw_parts(x,rows*{n});let y=std::slice::from_raw_parts_mut(y,rows*{o});',
           f'if x.iter().any(|&a| a>{self.limit}i64 || a< -{self.limit}i64) {{return 2;}}',
           'for r in 0..rows {']
        s += [f'let v{i}=x[r*{n}+{i}];' for i in range(n)]
        s += [f'let v{n}=0i64;']
        for j,(op,a,b) in enumerate(self.nodes,n+1):s.append(f'let v{j}=v{a}'+(f'*({b}i64);' if op=='scale' else f'+v{b};'))
        s += [f'y[r*{o}+{i}]=v{j};' for i,j in enumerate(self.outputs)]
        return '\n'.join(s+['} 0 }'])+'\n'
    def llvm(self):
        n=self.n;o=len(self.outputs)
        s=['define i32 @gtc_aot(ptr %x, ptr %y, i64 %rows) {','entry:',
           '%nx = icmp eq ptr %x, null','%ny = icmp eq ptr %y, null','%null = or i1 %nx, %ny',
           '%zero = icmp eq i64 %rows, 0',f'%big = icmp ugt i64 %rows, {self.max_rows}',
           '%badrows = or i1 %zero, %big','%bad = or i1 %null, %badrows','br i1 %bad, label %reject, label %checkstart',
           'reject:','ret i32 1','checkstart:',f'%size = mul i64 %rows, {n}','br label %check',
           'check:','%i = phi i64 [0, %checkstart], [%next, %checkok]',
           '%p = getelementptr i64, ptr %x, i64 %i','%val = load i64, ptr %p, align 8',
           f'%hi = icmp sgt i64 %val, {self.limit}',f'%lo = icmp slt i64 %val, {-self.limit}',
           '%overflow = or i1 %hi, %lo','br i1 %overflow, label %over, label %checkok','over:','ret i32 2',
           'checkok:','%next = add i64 %i, 1','%done = icmp eq i64 %next, %size','br i1 %done, label %start, label %check',
           'start:','br label %body','body:','%r = phi i64 [0, %start], [%rnext, %body]',f'%xb = mul i64 %r, {n}',f'%yb = mul i64 %r, {o}']
        for i in range(n):s += [f'%xi{i} = add i64 %xb, {i}',f'%xp{i} = getelementptr i64, ptr %x, i64 %xi{i}',f'%v{i} = load i64, ptr %xp{i}, align 8']
        s += [f'%v{n} = add i64 0, 0']
        for j,(op,a,b) in enumerate(self.nodes,n+1):s.append(f'%v{j} = '+(f'mul i64 %v{a}, {b}' if op=='scale' else f'add i64 %v{a}, %v{b}'))
        for i,j in enumerate(self.outputs):s += [f'%yi{i} = add i64 %yb, {i}',f'%yp{i} = getelementptr i64, ptr %y, i64 %yi{i}',f'store i64 %v{j}, ptr %yp{i}, align 8']
        return '\n'.join(s+['%rnext = add i64 %r, 1','%finish = icmp eq i64 %rnext, %rows','br i1 %finish, label %exit, label %body','exit:','ret i32 0','}'])+'\n'
    def mlir(self):
        # Portable scalar-row MLIR, intentionally not exposed as a raw C ABI.
        # An eventual MLIR driver must supply the same range guard.
        n=self.n;o=len(self.outputs)
        args=', '.join(f'%v{i}: i64' for i in range(n))
        ret='i64' if o==1 else '('+', '.join(['i64']*o)+')'
        s=[f'module {{ func.func @gtc_row({args}) -> {ret} {{',f'%v{n} = arith.constant 0 : i64']
        for j,(op,a,b) in enumerate(self.nodes,n+1):
            if op=='scale':s += [f'%k{j} = arith.constant {b} : i64',f'%v{j} = arith.muli %v{a}, %k{j} : i64']
            else:s.append(f'%v{j} = arith.addi %v{a}, %v{b} : i64')
        s+=['return '+', '.join(f'%v{i}' for i in self.outputs)+' : '+', '.join(['i64']*o),'} }']
        return '\n'.join(s)+'\n'

    def mlir_aot(self):
        # MLIR arith + cf + func with LLVM pointer operations. Lower through
        # MLIR passes, then translate to LLVM IR and compile the same C ABI.
        n=self.n;o=len(self.outputs)
        s=['module { func.func @gtc_aot(%x: !llvm.ptr, %y: !llvm.ptr, %rows: i64) -> i32 {',
           '%zero = arith.constant 0 : i64','%one = arith.constant 1 : i64','%ok = arith.constant 0 : i32','%reject = arith.constant 1 : i32','%overflow = arith.constant 2 : i32',
           f'%maxrows = arith.constant {self.max_rows} : i64',f'%lim = arith.constant {self.limit} : i64',f'%neg = arith.constant {-self.limit} : i64',f'%n = arith.constant {n} : i64',f'%o = arith.constant {o} : i64',
           '%xi = llvm.ptrtoint %x : !llvm.ptr to i64','%yi = llvm.ptrtoint %y : !llvm.ptr to i64',
           '%nx = arith.cmpi eq, %xi, %zero : i64','%ny = arith.cmpi eq, %yi, %zero : i64','%null = arith.ori %nx, %ny : i1',
           '%empty = arith.cmpi eq, %rows, %zero : i64','%big = arith.cmpi ugt, %rows, %maxrows : i64','%badrows = arith.ori %empty, %big : i1','%bad = arith.ori %null, %badrows : i1','cf.cond_br %bad, ^bad, ^start',
           '^bad:','func.return %reject : i32','^start:','%size = arith.muli %rows, %n : i64','cf.br ^check(%zero : i64)',
           '^check(%i: i64):','%p = llvm.getelementptr %x[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64','%val = llvm.load %p : !llvm.ptr -> i64',
           '%hi = arith.cmpi sgt, %val, %lim : i64','%lo = arith.cmpi slt, %val, %neg : i64','%over = arith.ori %hi, %lo : i1','cf.cond_br %over, ^over, ^checkok',
           '^over:','func.return %overflow : i32','^checkok:','%next = arith.addi %i, %one : i64','%done = arith.cmpi eq, %next, %size : i64','cf.cond_br %done, ^begin, ^check(%next : i64)',
           '^begin:','cf.br ^body(%zero : i64)','^body(%r: i64):','%xb = arith.muli %r, %n : i64','%yb = arith.muli %r, %o : i64']
        for i in range(n):s += [f'%ic{i} = arith.constant {i} : i64',f'%ix{i} = arith.addi %xb, %ic{i} : i64',f'%xp{i} = llvm.getelementptr %x[%ix{i}] : (!llvm.ptr, i64) -> !llvm.ptr, i64',f'%v{i} = llvm.load %xp{i} : !llvm.ptr -> i64']
        s += [f'%v{n} = arith.constant 0 : i64']
        for j,(op,a,b) in enumerate(self.nodes,n+1):
            if op=='scale':s += [f'%k{j} = arith.constant {b} : i64',f'%v{j} = arith.muli %v{a}, %k{j} : i64']
            else:s.append(f'%v{j} = arith.addi %v{a}, %v{b} : i64')
        for i,j in enumerate(self.outputs):s += [f'%oc{i} = arith.constant {i} : i64',f'%iy{i} = arith.addi %yb, %oc{i} : i64',f'%yp{i} = llvm.getelementptr %y[%iy{i}] : (!llvm.ptr, i64) -> !llvm.ptr, i64',f'llvm.store %v{j}, %yp{i} : i64, !llvm.ptr']
        return '\n'.join(s+['%rnext = arith.addi %r, %one : i64','%finish = arith.cmpi eq, %rnext, %rows : i64','cf.cond_br %finish, ^exit, ^body(%rnext : i64)','^exit:','func.return %ok : i32','} }'])+'\n'

BACKENDS={'gcc':'g++','clang':'clang++','rust':'rustc','llvm':'clang','mlir':'clang'}
def mlir_tools():
    for suffix in ('','-22','-21','-20','-19','-18'):
        opt=shutil.which('mlir-opt'+suffix);translate=shutil.which('mlir-translate'+suffix)
        if opt and translate:return opt,translate
    return ()
def available_backends():
    return tuple(k for k,v in BACKENDS.items() if shutil.which(v) and (k!='mlir' or mlir_tools()))

@lru_cache(maxsize=16)
def _version(exe):
    # Hosted runners occasionally stall during process startup. Retry only
    # a timeout, not a bad exit or compiler error; never bypass verification.
    for timeout in (30,60):
        try:return subprocess.run([exe,'--version'],check=True,capture_output=True,timeout=timeout).stdout.decode(errors='replace').strip()
        except subprocess.TimeoutExpired:
            if timeout==60:raise
@lru_cache(maxsize=32)
def _build(backend,source,exe,version,machine,tuned,mlir=()):
    tmp=tempfile.TemporaryDirectory(prefix='gtc-compiler-');p=Path(tmp.name)
    src=p/('input.rs' if backend=='rust' else 'input.ll' if backend=='llvm' else 'input.mlir' if backend=='mlir' else 'input.cpp');src.write_text(source)
    lib=p/'compiled.so'
    if backend=='rust':cmd=[exe,'--crate-type=cdylib','--edition=2021','-C','opt-level=3','-C','panic=abort']+(['-C','target-cpu=native'] if tuned else [])+[str(src),'-o',str(lib)]
    else:cmd=[exe,'-O3','-shared','-fPIC']+(['-march=native'] if tuned else [])+(['-std=c++17'] if backend not in ('llvm','mlir') else [])+[str(src if backend!='mlir' else p/'lowered.ll'),'-o',str(lib)]
    try:
        if backend=='mlir':
            opt,translate=mlir
            subprocess.run([opt,str(src),'--convert-arith-to-llvm','--convert-cf-to-llvm','--convert-func-to-llvm','--reconcile-unrealized-casts','-o',str(p/'lowered.mlir')],check=True,capture_output=True,timeout=90)
            subprocess.run([translate,'--mlir-to-llvmir',str(p/'lowered.mlir'),'-o',str(p/'lowered.ll')],check=True,capture_output=True,timeout=90)
        subprocess.run(cmd,check=True,capture_output=True,timeout=90)
        return tmp,C.CDLL(str(lib)),lib.stat().st_size
    except BaseException:tmp.cleanup();raise
class NativeCandidate:
    def __init__(self,w,cert,backend,*,host_tuned=False):
        if backend not in BACKENDS or type(host_tuned) is not bool:raise ValueError('compiler policy')
        self.ir=IntegerIR.from_certificate(w,cert);self.backend=backend
        exe=shutil.which(BACKENDS[backend])
        mlir=mlir_tools() if backend=='mlir' else ()
        if not exe or backend=='mlir' and not mlir:raise RuntimeError('compiler unavailable: '+backend)
        self.version=_version(exe)
        if mlir:self.version+='\n'+'\n'.join(_version(t) for t in mlir)
        source=self.ir.rust() if backend=='rust' else self.ir.llvm() if backend=='llvm' else self.ir.mlir_aot() if backend=='mlir' else emit_source(w,cert)[0]
        self.cache_key=hashlib.sha256(json.dumps([backend,self.ir.digest,exe,self.version,platform.machine(),host_tuned,source,mlir]).encode()).hexdigest()
        self._tmp,self._lib,self.binary_bytes=_build(backend,source,exe,self.version,platform.machine(),host_tuned,mlir)
        self.fn=self._lib.gtc_aot;self.fn.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t];self.fn.restype=C.c_int
    def apply_into(self,x,y):
        ir=self.ir
        if type(x) is not np.ndarray or x.dtype!=np.int64 or x.ndim!=2 or x.shape[1]!=ir.n or not 1<=len(x)<=ir.max_rows or not x.flags.c_contiguous or not x.flags.aligned:raise ValueError('contiguous aligned input required')
        if type(y) is not np.ndarray or y.dtype!=np.int64 or y.shape!=(len(x),len(ir.outputs)) or not y.flags.c_contiguous or not y.flags.aligned or not y.flags.writeable or np.shares_memory(x,y):raise ValueError('disjoint writable output required')
        rc=self.fn(x.ctypes.data,y.ctypes.data,len(x))
        if rc==2:raise OverflowError('input bound')
        if rc:raise ValueError('native rejected')
        return y
    def apply(self,x):
        if type(x) is not np.ndarray or x.ndim!=2:raise ValueError('input')
        return self.apply_into(x,np.empty((len(x),len(self.ir.outputs)),np.int64))
def exact_oracle(w,x):
    z=x.astype(object)@w.astype(object).T
    if any(not -(2**63)<=v<2**63 for v in z.flat):raise OverflowError('oracle output')
    return np.asarray(z,dtype=np.int64)
def select_compiler(w,cert,calibration,holdout,*,backends=tuple(BACKENDS),repeats=31,host_tuned=False):
    ir=IntegerIR.from_certificate(w,cert)
    if type(repeats) is not int or not 5<=repeats<=101 or not isinstance(backends,(tuple,list)) or not 1<=len(backends)<=5 or len(set(backends))!=len(backends) or any(b not in BACKENDS for b in backends):raise ValueError('portfolio budget')
    if np.array_equal(calibration,holdout):raise ValueError('distinct admission data')
    candidates={};reports={};buffers={}
    for b in backends:
        try:
            t=time.perf_counter_ns();p=NativeCandidate(w,cert,b,host_tuned=host_tuned);setup=time.perf_counter_ns()-t
            for x in (calibration,holdout):np.testing.assert_array_equal(p.apply(x),exact_oracle(w,x))
            candidates[b]=p;buffers[b]=np.empty((len(holdout),len(ir.outputs)),np.int64)
            reports[b]={'verified':True,'setup_ns':setup,'binary_bytes':p.binary_bytes,'version':p.version,'cache_key':p.cache_key}
        except (RuntimeError,subprocess.SubprocessError,OSError,AssertionError) as e:reports[b]={'verified':False,'reason':str(e)[:300]}
    if not candidates:raise RuntimeError('no independently validated compiler')
    keys=list(candidates);times={k:[] for k in keys}
    for _ in range(3):
        for k in keys:candidates[k].apply_into(holdout,buffers[k])
    for i in range(repeats):
        for k in keys[i%len(keys):]+keys[:i%len(keys)]:
            t=time.perf_counter_ns();candidates[k].apply_into(holdout,buffers[k]);times[k].append(time.perf_counter_ns()-t)
    for k in keys:reports[k]['median_ns']=statistics.median(times[k])
    winner=min(keys,key=lambda k:(reports[k]['median_ns'],reports[k]['binary_bytes'],k))
    return candidates[winner],{'selected':winner,'ir_digest':ir.digest,'candidates':reports,'zero_copy_contiguous_io':True,'energy_measured':False}

def superoptimise(w,calibration,admission,test,*,pair_budgets=(0,16,64,128),backends=('gcc','clang','rust','llvm'),repeats=15):
    """Bounded search across arithmetic factorizations and compiler backends.

    Every admitted circuit is independently certified; choose using admission
    timing, then verify and time the winner on untouched test data.
    """
    from .linear_circuit import synthesize_linear
    if type(pair_budgets) is not tuple or not 1<=len(pair_budgets)<=4 or any(type(b) is not int or not 0<=b<=128 for b in pair_budgets) or any(np.array_equal(a,b) for a,b in ((calibration,admission),(calibration,test),(admission,test))):raise ValueError('superoptimisation budget')
    records=[];seen=set();winner=None;best=None
    for budget in pair_budgets:
        c=synthesize_linear(w,pair_budget=budget);ir=IntegerIR.from_certificate(w,c)
        if ir.digest in seen:continue
        seen.add(ir.digest)
        p,rep=select_compiler(w,c,calibration,admission,backends=backends,repeats=repeats,host_tuned=True)
        record={'pair_budget':budget,'operations':c.operations,**rep};records.append(record)
        key=(rep['candidates'][rep['selected']]['median_ns'],c.operations,rep['selected'])
        if best is None or key<best:best=key;winner=p
    np.testing.assert_array_equal(winner.apply(test),exact_oracle(w,test))
    out=np.empty((len(test),len(winner.ir.outputs)),np.int64);ts=[]
    for _ in range(repeats):
        t=time.perf_counter_ns();winner.apply_into(test,out);ts.append(time.perf_counter_ns()-t)
    return winner,{'circuit_candidates':records,'selected':winner.backend,'ir_digest':winner.ir.digest,'test_median_ns':statistics.median(ts),'test_exact':True}
