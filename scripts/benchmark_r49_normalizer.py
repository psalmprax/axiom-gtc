"""Actual syndrome/synthesis-derived normalization, independent native gate replay."""
import argparse,itertools,json,random,subprocess,tempfile,time
from pathlib import Path
from axiom_gtc.r49_normalizer import *
from axiom_gtc.r45_projective import direct_error_values,peval,node_chart
from axiom_gtc.r46_synthesis import promised_reference
from axiom_gtc.r48_joint_normalization import baseline,joint
from scripts.benchmark_r45_projective import synd
from scripts.benchmark_r46_half_bezout import stream,native,OP
ROOT=Path(__file__).resolve().parents[1]

def cases(count,seed,m=35):
    rng=random.Random(seed);inputs=[];expected=[];attempts=0;refused={};rows=[];U,_=node_chart(m)
    while len(inputs)<count:
        attempts+=1;err={F.anti[i]:rng.randrange(1,4096) for i in rng.sample(range(4095),m)}
        try:out,h,c,*_=direct_error_values(synd(err,m),False);assert out==err;N,D=promised_reference(h,c)
        except (ValueError,AssertionError):refused['extract_synthesis']=refused.get('extract_synthesis',0)+1;continue
        try:generic_profile(D)
        except ValueError:refused['normalizer_degree']=refused.get('normalizer_degree',0)+1;continue
        R,_=baseline(N,D);J,_=joint(N,D);assert R==J and len(D)==m+1
        for x,e in err.items():assert F.mul(peval(R,x),F.inv(F.mul(x,peval(U,x))))==e
        N=N+[0]*(m-len(N));R=R+[0]*(m-len(R))
        inputs.append(sum(v<<(12*i) for i,v in enumerate(D+N)));expected.append(sum(v<<(12*i) for i,v in enumerate(D+R)))
        rows.append(dict(roots=list(err),amplitudes=list(err.values()),leading=D[-1]))
    return inputs,expected,dict(attempts=attempts,refused=refused,seed=seed,reference_root_values_checked=count*m,rows=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--cases',type=int,default=64);p.add_argument('--series-only',action='store_true');args=p.parse_args();assert 1<=args.cases<=64
    now=time.perf_counter();m=35;inputs,expected,meta=cases(args.cases,490127);print({k:v for k,v in meta.items() if k!='rows'},flush=True)
    results=[]
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d);exe=tmp/'native';subprocess.run(['g++','-O3','-std=c++17',str(ROOT/'scripts/r46_bezout_native_replay.cpp'),'-o',str(exe)],check=True)
        routes=(dict(interpolated=True,series=True),dict(interpolated=True,series=True,direct_series=True)) if args.series_only else (dict(interpolated=False),dict(interpolated=True))
        for opts in routes:
            L=Workspace(m,interpolated=opts['interpolated']);path=tmp/'gates';t=time.perf_counter()
            cnt,digest=stream(path,gates(m,Emitter(),**opts));y,replay=native(exe,path,inputs,L.width,49,tmp)
            assert y==expected and not replay['phase_mask'] and replay['counts']==[cnt.get(o,0) for o in OP]
            cnt2,digest2=stream(path,gates(m,Emitter(),True,**opts));z,replay2=native(exe,path,y,L.width,50,tmp)
            assert z==inputs and not replay2['phase_mask'] and replay2['counts']==[cnt2.get(o,0) for o in OP]
            row=dict(**opts,width=L.width,forward=cnt,reverse=cnt2,total_CCX=cnt['CCX']+cnt2['CCX'],forward_sha256=digest,reverse_sha256=digest2,phase_errors=0,restoration_errors=0,elapsed_s=time.perf_counter()-t)
            results.append(row);print(row,flush=True)
        if args.series_only:
            opts=dict(interpolated=True,series=True,direct_series=True,defer_cleanup=True);L=Workspace(m);builder=Emitter();path=tmp/'gates'
            p=12*(m+1);q=p+13;want=sum((((v>>p)&1)&((v>>q)&1))<<i for i,v in enumerate(expected));t=time.perf_counter()
            cnt,digest=stream(path,itertools.chain(gates(m,builder,**opts),[('CZ',(p,q),())],gates(m,builder,True,**opts)))
            z,replay=native(exe,path,inputs,L.width,51,tmp)
            assert z==inputs and replay['phase_mask']==want and replay['counts']==[cnt.get(o,0) for o in OP] and not builder.bezout_debts
            row=dict(**opts,width=L.width,combined=cnt,total_CCX=cnt['CCX'],combined_sha256=digest,phase_errors=0,restoration_errors=0,marker_expected=want,standalone_forward_phase=False,elapsed_s=time.perf_counter()-t)
            results.append(row);print(row,flush=True)
    r=dict(scope='full generic coherent projective D,N→D,R and inverse; exact native gate-IR replay, no complete integrated KMB or exceptional degree support',valid_cases=args.cases,**meta,results=results,elapsed_s=time.perf_counter()-now,complete_decoder=False)
    out=ROOT/'benchmarks/r49';out.mkdir(exist_ok=True);(out/('normalizer-series-native.json' if args.series_only else 'normalizer-native.json')).write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
