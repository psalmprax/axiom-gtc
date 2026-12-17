"""Fresh-process dense-output comparison, full API and independent libraries.

Run after building the repository and benchmarks/direct_scalar.cpp.
Optional --energy-path is a readable RAPL energy_uj counter with adjacent
max_energy_range_uj; energy is whole-domain, not per-process attribution.
No unavailable metric is estimated. Local/GitHub shared-host timing is
not an independent dedicated-hardware performance certification.
"""
import argparse,ctypes as C,json,os,platform,random,resource,statistics,subprocess,sys,time
from pathlib import Path

S=C.c_size_t
BACKENDS=('python','gmp','flint','native','convolution')
CASES=((128,'dense'),(4096,'dense'),(65536,'dense'),(65536,'ones'),(262144,'sparse8'),(1048576,'dense'))

def operands(width,family):
    rng=random.Random(58291+width)
    a=(1<<(width-1))|rng.getrandbits(width-1)
    b=(1<<(width-1))|rng.getrandbits(width-1)
    if family=='ones':a=(1<<width)-1
    elif family=='sparse8':a=(1<<(width-1))|sum(1<<p for p in rng.sample(range(width-1),7))
    return -a,b

def pack(x):
    return bytes([x<0])+abs(x).to_bytes((x.bit_length()+7)//8,'little')

def reader(path):
    if not path:return None
    try:
        p=Path(path);maximum=int((p.parent/'max_energy_range_uj').read_text())
        int(p.read_text())
        if maximum<=0:return None
        return lambda:(int(p.read_text()),maximum)
    except (OSError,ValueError):return None

def child(args):
    a,b=operands(args.width,args.family);expected=a*b;bits=2*args.width
    if args.backend=='python':
        call=lambda:a*b
    elif args.backend in ('gmp','flint'):
        lib=C.CDLL(str(Path(args.adapter).resolve()))
        if args.backend=='flint' and not lib.baseline_has_flint():
            return {'backend':'flint','width':args.width,'family':args.family,'status':'unavailable'}
        fn=lib.baseline_mul;fn.argtypes=[C.c_char_p,S,C.c_char_p,S,C.c_int,C.c_void_p,S,C.POINTER(S)];fn.restype=C.c_int
        def call():
            pa,pb=pack(a),pack(b);cap=1+(bits+7)//8
            out=C.create_string_buffer(cap);written=S()
            if fn(pa,len(pa),pb,len(pb),int(args.backend=='flint'),out,cap,C.byref(written)):
                raise RuntimeError('baseline adapter failed')
            raw=C.string_at(out,written.value);z=int.from_bytes(raw[1:],'little')
            return -z if raw[0] else z
    else:
        from axiom_gtc import NativeEngine
        engine=NativeEngine(args.library)
        call=lambda:engine.multiply_integer(a,b,max_bits=bits,convolution=args.backend=='convolution')
    if call()!=expected:raise AssertionError('warmup result mismatch')
    start=time.perf_counter_ns();call()
    reps=max(3,min(4000,int(15e6/max(time.perf_counter_ns()-start,1))))
    rss_before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    energy=reader(args.energy_path)
    walls=[];cpus=[];energies=[]
    for _ in range(7):
        try:e0=energy() if energy else None
        except (OSError,ValueError):e0=None
        c0=time.process_time_ns();t0=time.perf_counter_ns()
        for i in range(reps):z=call()
        walls.append((time.perf_counter_ns()-t0)/reps/1000)
        cpus.append((time.process_time_ns()-c0)/reps/1000)
        try:e1=energy() if energy else None
        except (OSError,ValueError):e1=None
        if e0 and e1 and e0[1]==e1[1]:
            energies.append(((e1[0]-e0[0])%e0[1])/reps)
        if z!=expected:raise AssertionError('timed result mismatch')
    return {'backend':args.backend,'width':args.width,'family':args.family,'status':'ok',
            'wall_us':round(statistics.median(walls),3),'cpu_us':round(statistics.median(cpus),3),
            'peak_rss_before_kib':rss_before,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'energy_domain_uj_per_call':round(statistics.median(energies),3) if len(energies)==7 else None,
            'repetitions_per_round':reps,'rounds':7}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--library',required=True);p.add_argument('--adapter',required=True)
    p.add_argument('--energy-path',default='')
    p.add_argument('--child',action='store_true');p.add_argument('--backend',choices=BACKENDS)
    p.add_argument('--width',type=int);p.add_argument('--family')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.child:
        print(json.dumps(child(args),sort_keys=True));return
    print(json.dumps({'metadata':{'python':sys.version,'platform':platform.platform(),
        'cpu_count':os.cpu_count(),'git_sha':os.environ.get('GITHUB_SHA'),
        'energy_counter':args.energy_path or None,
        'memory':'Linux ru_maxrss in KiB, process peak including inputs and oracle',
        'timing':'fresh child per backend and case, full encode/execute/decode for native libraries'}}),flush=True)
    cases=CASES[:4] if args.smoke else CASES
    rng=random.Random(58291)
    for width,family in cases:
        order=list(BACKENDS);rng.shuffle(order)
        for backend in order:
            cmd=[sys.executable,__file__,'--child','--library',args.library,'--adapter',args.adapter,
                 '--backend',backend,'--width',str(width),'--family',family,'--energy-path',args.energy_path]
            print(subprocess.check_output(cmd,text=True).strip(),flush=True)
if __name__=='__main__':main()
