"""Reproducible actual R46 extraction-derived locator chart stage and signed replay."""
import argparse,hashlib,itertools,json,random,struct,subprocess,tempfile,time
from pathlib import Path
from collections import Counter
from axiom_gtc.r46_half_bezout import *
from axiom_gtc.r45_projective import direct_error_values,peval,pmod,pinv,node_chart,simulate_lanes

OP=('X','CX','CCX','SWAP','HMR','PCZ','PZ','CZ')
ROOT=Path(__file__).resolve().parents[1]

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def stream(path,g):
    c=Counter()
    with path.open('wb') as f:
        for op,q,b in g:
            c[op]+=1;f.write(struct.pack('<BBH',OP.index(op),len(q),len(b)))
            f.write(struct.pack('<'+'H'*len(q),*q));f.write(struct.pack('<'+'I'*len(b),*b))
    return dict(c),sha(path)

def native(exe,path,inputs,width,seed,tmp):
    inp=tmp/'in';out=tmp/'out';bits=[sum(((v>>i)&1)<<j for j,v in enumerate(inputs)) for i in range(width)]
    inp.write_bytes(struct.pack('<HH'+'Q'*width,width,len(inputs),*bits))
    r=json.loads(subprocess.check_output([str(exe),str(path),str(inp),str(out),str(seed)]));v=struct.unpack('<'+'Q'*(width+1),out.read_bytes());assert v[-1]==r['phase_mask']
    return [sum(((v[i]>>j)&1)<<i for i in range(width)) for j in range(len(inputs))],r

def cases(n,seed,m=35):
    rng=random.Random(seed);inputs=[];refs=[];attempts=0;refused={}
    while len(inputs)<n:
        attempts+=1;err={F.anti[i]:rng.randrange(1,4096) for i in rng.sample(range(4095),m)}
        S=[0]*(2*m)
        for x,e in err.items():
            for i in range(2*m):S[i]^=F.mul(e,F.power(x,i+1))
        try:out,heads,c,flags,N,D=direct_error_values(S,False)
        except (ValueError,AssertionError):refused['extract']=refused.get('extract',0)+1;continue
        assert out==err and len(D)==m+1
        lead=F.inv(D[-1]);D=[F.mul(v,lead) for v in D];N=[F.mul(v,lead) for v in N]
        try:p,q,profile=bezout_reference(D)
        except ValueError:refused['bezout']=refused.get('bezout',0)+1;continue
        a,b=split_locator(D);assert trim(padd(pmul(a,p),pmul(b,q)))==[1]
        C=[0]*(2*max(len(p),len(q))+1)
        for i,v in enumerate(q):C[2*i]^=F.square(v)
        for i,v in enumerate(p):C[2*i+1]^=F.square(v)
        der=[D[j] if j&1 else 0 for j in range(1,len(D))]
        assert pmod(pmul(der,C),D)==[1] and pmod(C,D)==pinv(der,D)
        U,_=node_chart(m)
        for x,e in err.items():assert F.mul(F.mul(peval(N,x),peval(C,x)),F.inv(F.mul(x,peval(U,x))))==e
        N=N+[0]*(m-len(N));inputs.append(sum(v<<(12*i) for i,v in enumerate(D[:-1]+N)));refs.append((p,q))
    return inputs,refs,{'attempts':attempts,'refused':refused,'reference_root_values_checked':m*n,'seed':seed}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cases',type=int,default=64);args=parser.parse_args();assert 1<=args.cases<=64
    now=time.perf_counter();inputs,refs,meta=cases(args.cases,460126);print('actual cases',meta,flush=True)
    results=[]
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d);exe=tmp/'native';subprocess.run(['g++','-O3','-std=c++17',str(ROOT/'scripts/r46_bezout_native_replay.cpp'),'-o',str(exe)],check=True)
        for name,opts in [('naive_scalar',dict(shared_inverse=False)),('shared_inverse',{}),('interpolated_compact',dict(interpolated=True,compact=True))]:
            L=layout(35,opts.get('shared_inverse',True),opts.get('interpolated',False),opts.get('compact',False));path=tmp/'gates'
            t=time.perf_counter();cnt,digest=stream(path,gates(35,Emitter(),**opts));y,replay=native(exe,path,inputs,L.width,46,tmp)
            assert not replay['phase_mask'] and replay['counts']==[cnt.get(o,0) for o in OP]
            for original,v,(p,q) in zip(inputs,y,refs):
                assert trim(read_words(v,L.p))==p and trim(read_words(v,L.q))==q
                assert read_words(v,range(35,70))==read_words(original,range(35,70))
                assert not any(read_words(v,(L.ci,L.temp)))
            cnt2,digest2=stream(path,gates(35,Emitter(),True,**opts));z,replay2=native(exe,path,y,L.width,47,tmp)
            assert z==inputs and not replay2['phase_mask'] and replay2['counts']==[cnt2.get(o,0) for o in OP]
            row=dict(name=name,width=L.width,forward=cnt,reverse=cnt2,total_CCX=cnt['CCX']+cnt2['CCX'],forward_sha256=digest,reverse_sha256=digest2,phase_errors=0,restoration_errors=0,elapsed_s=time.perf_counter()-t)
            results.append(row);print(row,flush=True)
        # Combined forward/reverse uses identical HMR identities and a
        # deferred phase ledger. It cannot be treated as standalone forward.
        opts=dict(interpolated=True,compact=True,defer_cleanup=True);L=layout(35,True,True,True);b=Emitter()
        t=time.perf_counter();cnt,digest=stream(path,itertools.chain(gates(35,b,**opts),gates(35,b,True,**opts)))
        z,replay=native(exe,path,inputs,L.width,49,tmp)
        assert z==inputs and not replay['phase_mask'] and replay['counts']==[cnt.get(o,0) for o in OP] and not b.bezout_debts
        row=dict(name='interpolated_compact_deferred',width=L.width,combined=cnt,total_CCX=cnt['CCX'],combined_sha256=digest,phase_errors=0,restoration_errors=0,standalone_forward_phase=False,elapsed_s=time.perf_counter()-t)
        results.append(row);print(row,flush=True)
    r=dict(scope='generic in-place half-degree Bezout locator chart, untouched evaluator bank; not full normalization/root stage',valid_cases=args.cases,**meta,results=results,elapsed_s=time.perf_counter()-now,complete_decoder=False)
    path=ROOT/'benchmarks/r46/half-bezout-native.json';path.write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
