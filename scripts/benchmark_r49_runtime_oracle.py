"""Complete 887Q dynamic research oracle, literal native expansion, runtime masks.
No official KMB export; intentionally expensive correctness fallback.
"""
import argparse,hashlib,json,random,struct,subprocess,time
from pathlib import Path
from axiom_gtc.r41_series_transcript import Field
from axiom_gtc.r41_series_gates import product_template,_word
import axiom_gtc.r42_packed_bank as pb
import axiom_gtc.r43_bidirectional_bank as b
from axiom_gtc.r41_generic_oracle import _constxor
from axiom_gtc.r39plus_runtime_root import phase
from axiom_gtc.r49_runtime_oracle import dual_root_phase
from axiom_gtc.r44_rolling_tensor import selected_template
from axiom_gtc.r45_projective import Emitter
from benchmark_r43_full_native import macro,cmacro,emit,forward,verify_forward
from benchmark_r46_zerochart import panel
def multiply(a,b):
    v=0
    while b:
        if b&1:v^=a
        a<<=1
        if a&4096:a^=0x1053
        b>>=1
    return v
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def desc(p):return dict(bytes=p.stat().st_size,sha256=sha(p))
def prepare(root,opt=False):
    p=root/'product.bin';t=emit(p,((o,q) for o,q,*_ in (selected_template(12) if opt else product_template(12))))
    pb._mul=macro;b._mul=macro;b._controlled_product=cmacro
    F=emit(root/'forward.bin',forward(70,12));print('forward',F,flush=True)
    f=Field(12);chart=[];P=_word(12,0);Q=_word(12,35);D=_word(12,36)
    for i in range(1,35):
        chart.extend(_constxor(12,_word(12,i),P,1));chart.extend(_constxor(12,_word(12,35+i),Q,1))
    for i in range(3,35,2):chart.extend(_constxor(12,_word(12,35+i),D,1))
    C=emit(root/'chart.bin',chart);A=emit(root/'advance.bin',pb._advance(70,12,35))
    E=Emitter();E.cbit=12;op={'X':0,'CX':1,'CCX':2,'SWAP':3,'CZ':4,'HMR':7,'PCZ':8,'PCX':9};count=0
    p=root/'phase.bin'
    with p.open('wb') as out:
        for o,q,c in (dual_root_phase if opt else phase)(70,12,35,E,tuple(range(12))):
            out.write(struct.pack('<BBB'+'H'*(len(q)+len(c)),op[o],len(q),len(c),*q,*c));count+=1
    M=desc(p)|dict(records=count,local_classical_ids=E.cbit)
    p=root/'sites.bin';p.write_bytes(struct.pack('<'+'H'*4095,*(f.power(f.anti[j],35) for j in range(4095))))
    S=desc(p)|dict(sites=4095)
    print('templates',C,A,M,S,flush=True)
    return dict(product=t,forward=F,chart=C,advance=A,phase=M,sites=S)
def cases():
    r=panel(seed=464671);assert len(r)==90
    frozen=json.loads(Path('benchmarks/r46-zerochart/measured-selector-receipt.json').read_text())
    assert len(frozen['rows'])==90 and all(
        list(e)==q['locations'] and list(e.values())==q['magnitudes'] and k==q['forced_initial_zero_nodes']
        for (e,k),q in zip(r,frozen['rows']))
    rng=random.Random(494901)
    # 36 extra stratified cases plus two single-symbol masks and
    # zero/error edge conditions. Frozen 90 retained verbatim.
    for w in range(36):r.append((dict(zip(rng.sample(range(1,4096),w),[rng.randrange(1,4096) for _ in range(w)])),0))
    r.extend([({1:13},0),({4095:4095},0)])
    return r
def initial(rows,seed,path):
    f=Field(12);rng=random.Random(seed);width=b.layout(70,12)[-1];data=[0]*width;cb=[0]*49140;expected=0;meta=[]
    for lane,(e,k) in enumerate(rows):
        if lane==0:masks=[0]*4095;kind='zero'
        elif lane==1 and e:
            masks=[0]*4095;j=f.logs[next(iter(e))];masks[j]=rng.randrange(1,4096);kind='one-site'
        else:masks=[rng.randrange(4096) for _ in range(4095)];kind='random'
        for i in range(70):
            v=0
            for x,a in e.items():v^=multiply(a,f.anti[(f.logs[x]*(i+1))%4095])
            for j in range(12):data[12*i+j]|=((v>>j)&1)<<lane
        for i,v in enumerate(masks):
            for j in range(12):cb[12*i+j]|=((v>>j)&1)<<lane
        expected|=(sum((a&masks[f.logs[x]]).bit_count() for x,a in e.items())&1)<<lane
        meta.append(dict(weight=len(e),forced_initial_zero_nodes=k,locations=[f.logs[x] for x in e],values=list(e.values()),mask_kind=kind))
    path.write_bytes(struct.pack('<'+'Q'*(len(data)+len(cb)+1),*data,*cb,expected))
    return meta,expected
def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--receipt',type=Path,required=True);a.add_argument('--optimized',action='store_true');args=a.parse_args();root=args.out;root.mkdir(exist_ok=True,parents=True);t=time.monotonic();resource=prepare(root,args.optimized);rows=cases();f=Field(12);width=b.layout(70,12)[-1];exe=root/'native'
    cpp=Path(__file__).with_name('r49_runtime_oracle_native.cpp');subprocess.run(['g++','-O3','-std=c++17']+(['-DR49_OPT'] if args.optimized else [])+[str(cpp),'-o',str(exe)],check=True);results=[]
    for batch in range(2):
        part=rows[batch*64:(batch+1)*64];meta,expected=initial(part,494910+batch,root/f'input-{batch}.bin')
        run=[str(exe),str(width),str(root/f'input-{batch}.bin')]+[str(root/(s+'.bin')) for s in ('product','forward','chart','advance','phase','sites')]+[str(root/f'state-{batch}.bin'),str(494920+batch)]
        r=json.loads(subprocess.check_output(run,text=True));r['independent_forward_polynomial_checks']=verify_forward(root/f'state-{batch}.bin',meta,f,width)
        assert r['restoration_errors']==r['phase_errors']==0 and r['phase_bits']==expected
        r.update(input=desc(root/f'input-{batch}.bin'),expected_phase=expected,rows=meta);results.append(r);print('batch',batch,{k:v for k,v in r.items() if k!='rows'},flush=True)
    # Tamper the expected sign on lane 0 and insist that native replay fails
    # with exactly one phase mismatch; this guards against disconnected marker.
    p=root/'input-0.bin';q=root/'tamper.bin';data=bytearray(p.read_bytes());data[-8]^=1;q.write_bytes(data)
    run=[str(exe),str(width),str(q)]+[str(root/(s+'.bin')) for s in ('product','forward','chart','advance','phase','sites')]+[str(root/'tamper-state.bin'),str(494920)]
    z=subprocess.run(run,text=True,capture_output=True);neg=json.loads(z.stdout);assert z.returncode==1 and neg['phase_errors']==1 and neg['restoration_errors']==0
    # Disconnected-phase mutation: remove the first intended CZ (dual)
    # or first desired mask-PCZ (rank), keeping all cleanup. Native must fail.
    p=root/'phase.bin';raw=p.read_bytes();off=0;bad=None
    while off<len(raw):
        op,n,c=raw[off:off+3];end=off+3+2*(n+c)
        if (args.optimized and op==4) or (not args.optimized and op==8):
            bad=raw[:off]+raw[end:];break
        off=end
    if bad is None:raise AssertionError('no phase to tamper')
    q=root/'tamper-phase.bin';q.write_bytes(bad)
    run=[str(exe),str(width),str(root/'input-0.bin')]+[str(root/(s+'.bin')) for s in ('product','forward','chart','advance')]+[str(q),str(root/'sites.bin'),str(root/'tamper-state.bin'),str(494920)]
    z=subprocess.run(run,text=True,capture_output=True);mut=json.loads(z.stdout)
    assert z.returncode==1 and mut['phase_errors']>0 and mut['restoration_errors']==0
    receipt=dict(scope='complete dynamic signed research oracle with runtime masks, actual literal primitive macro expansion, NOT KMB or official score',width=width,optimized=args.optimized,resource=resource,all_cases=len(rows),batches=results,negative_control=neg,gate_mutation_control=mut,elapsed_s=time.monotonic()-t)
    args.receipt.write_text(json.dumps(receipt,indent=2)+'\n');print({k:v for k,v in receipt.items() if k!='batches'},flush=True)
if __name__=='__main__':main()
