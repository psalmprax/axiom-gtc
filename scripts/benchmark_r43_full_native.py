"""Full GF4096 gate-family macro emission and independent native bit-slice replay.
Macro records are compact immutable encodings of the exact primitive
rank-product template; C++ expands every primitive, no arithmetic shortcuts.
This is NOT official KMB or an official runtime mask interface.
"""
import argparse,hashlib,json,random,struct,subprocess,time
from pathlib import Path
from axiom_gtc.r41_series_transcript import Field
from axiom_gtc.r41_series_gates import product_template,_word
import axiom_gtc.r42_packed_bank as pb
import axiom_gtc.r43_bidirectional_bank as b
from axiom_gtc.r41_inplace_field import _linear
from axiom_gtc.r41_generic_oracle import _constant,_constxor
OP={'X':0,'CX':1,'CCX':2,'SWAP':3,'CZ':4,'MUL':5,'CMUL':6}

def macro(a,bb,c,d):
    assert d==12 and len(set(tuple(a)+tuple(bb)+tuple(c)))==36
    yield 'MUL',tuple(a)+tuple(bb)+tuple(c)
def cmacro(a,bb,c,d,flag,h):
    assert d==12 and len(set(tuple(a)+tuple(bb)+tuple(c)+(flag,h)))==38
    yield 'CMUL',tuple(a)+tuple(bb)+tuple(c)+(flag,h)

def emit(path,gates):
    h=hashlib.sha256();buf=bytearray();count=0
    with path.open('wb') as out:
        for op,q in gates:
            buf.extend(struct.pack('<BB'+'H'*len(q),OP[op],len(q),*q));count+=1
            if len(buf)>=1<<20:out.write(buf);h.update(buf);buf.clear()
        if buf:out.write(buf);h.update(buf)
    return dict(records=count,bytes=path.stat().st_size,sha256=h.hexdigest())

def initial(f,n,masks,adversarial=False):
    rng=random.Random(4341 if adversarial else 4340);cases=[];synd=[];phase=0
    for lane in range(64):
        w=35 if adversarial and lane>=29 else (0,1,2,5,10,20,30,35)[lane%8];js=rng.sample(range(4095),w);xs=[f.anti[j] for j in js]
        es=[rng.randrange(1,4096) for _ in js];gap=None
        if w and lane>=24:
            gap=(lane-28 if adversarial and lane>=29 else 1+(lane*7)%w);k=w-gap;es=[]
            for i,x in enumerate(xs):
                der=1
                for j,y in enumerate(xs):
                    if i!=j:der=f.mul(der,x^y)
                es.append(f.mul(f.power(x,k),f.inv(f.mul(x,der))))
        a=[0]*n
        for x,e in zip(xs,es):
            for i in range(n):a[i]^=f.mul(e,f.power(x,i+1))
        if gap is not None:assert not any(a[:gap-1]) and a[gap-1]==1
        phase|=(sum((e&masks[j]).bit_count() for j,e in zip(js,es))&1)<<lane
        synd.append(a);cases.append(dict(weight=w,forced_gap=gap,locations=js,values=es))
    width=b.layout(n,12)[-1];data=[0]*width
    for lane,a in enumerate(synd):
        for i,v in enumerate(a):
            for j in range(12):data[12*i+j]|=((v>>j)&1)<<lane
    return cases,data+[phase]

def _factor(poly,x,f):
    out=[0]*(len(poly)+1)
    for i,c in enumerate(poly):out[i]^=f.mul(c,x);out[i+1]^=c
    return out

def verify_forward(path,cases,f,width):
    """Independent polynomial construction, no R41/R42 transcript code."""
    values=struct.unpack('<'+'Q'*width,path.read_bytes());n=70
    _,_,treg,_,_,_,_=b.layout(n,12);checked=0
    for lane,c in enumerate(cases):
        xs=[f.anti[j] for j in c['locations']];es=c['values'];t=c['weight'];Q=[1];P=[0]*t
        for x in xs:Q=_factor(Q,x,f)
        for i,(x,e) in enumerate(zip(xs,es)):
            prod=[1]
            for j,y in enumerate(xs):
                if j!=i:prod=_factor(prod,y,f)
            for k,v in enumerate(prod):P[k]^=f.mul(f.mul(e,x),v)
        assert Q[-1]==1
        wanted=[0]*(35-t)+P+[0]*(35-t)+Q[:-1]
        actual=[sum(((values[12*i+j]>>lane)&1)<<j for j in range(12)) for i in range(n)]
        assert actual==wanted,(lane,t,actual,wanted)
        for i in range(n*12,width):
            expect=((t>>treg.index(i))&1) if i in treg else 0
            assert ((values[i]>>lane)&1)==expect,(lane,i)
        checked+=1
    return checked

def scan(f,n,t,masks):
    # Same incremental chart as R42, but reuse the field lookup table and
    # do not cache all 4095 full root circuits in memory.
    from axiom_gtc.r42_packed_bank import _phase,_advance,_addconst
    d=f.d
    basechart=[]
    p=_word(d,0);q=_word(d,t);D=_word(d,t+1)
    for i in range(1,t):
        basechart.extend(_constxor(d,_word(d,i),p,1));basechart.extend(_constxor(d,_word(d,t+i),q,1))
    odd=[]
    for i in range(3,t,2):odd.extend(_constxor(d,_word(d,t+i),D,1))
    advance=tuple(_advance(n,d,t))
    for j,mask in enumerate(masks):
        if mask:
            x=f.anti[j];xt=f.power(x,t)
            chart=tuple(basechart)+tuple(_addconst(q,xt))+tuple(odd)+ (tuple(_addconst(D,xt)) if t&1 else ())
            yield from chart;yield from _phase(n,d,t,x,mask);yield from chart[::-1]
        yield from advance

def forward(n,d):
    yield from b.transcript(n,d);yield from b.packed(n,d);yield from b.pad(n,d)

def main():
    arg=argparse.ArgumentParser();arg.add_argument('--out',required=True,type=Path);arg.add_argument('--reuse',action='store_true');arg.add_argument('--adversarial',action='store_true');args=arg.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    f=Field(12);n=70;rng=random.Random(4343);masks=[rng.randrange(1,4096) for _ in range(4095)];t0=time.monotonic()
    expected=b.counts(n,12,masks)
    cases,data=initial(f,n,masks,args.adversarial);(out/'input.bin').write_bytes(struct.pack('<'+'Q'*len(data),*data))
    if args.reuse:
        prior=json.loads(Path('benchmarks/r43/native_receipt.json').read_text())
        def check(name,p):
            r=prior[name]
            with p.open('rb') as f0:assert hashlib.file_digest(f0,'sha256').hexdigest()==r['sha256']
            assert p.stat().st_size==r['bytes'];return r
        template=check('template',out/'product.bin');F=check('forward',out/'forward.bin');S=check('scan',out/'scan.bin')
    else:
        template=emit(out/'product.bin',((o,qs) for o,qs,*_ in product_template(12)))
        # Macro only substitutes exact product/controlled-product templates.
        pb._mul=macro;b._mul=macro;b._controlled_product=cmacro
        F=emit(out/'forward.bin',forward(n,12));print('forward',F,flush=True)
        S=emit(out/'scan.bin',scan(f,n,35,masks));print('scan',S,flush=True)
    cpp=Path(__file__).with_name('r43_native_macro_replay.cpp');exe=out/'replay'
    subprocess.run(['g++','-O3','-std=c++17',str(cpp),'-o',str(exe)],check=True)
    raw=subprocess.check_output([str(exe),str(expected['width']),str(out/'input.bin'),str(out/'product.bin'),str(out/'forward.bin'),str(out/'scan.bin'),str(out/'state.bin')],text=True)
    actual=json.loads(raw);actual['independent_forward_polynomial_checks']=verify_forward(out/'state.bin',cases,f,expected['width']);assert actual['expanded_CCX']==expected['total_CCX'];assert actual['restoration_errors']==actual['phase_errors']==0
    r=dict(scope='full emitted macro stream and native primitive replay; 64 simultaneous synthetic lanes, fixed nonzero masks; NOT official KMB or acceptance',width=expected['width'],expected_count=expected,actual=actual,forward=F,scan=S,template=template,cases=cases,elapsed=time.monotonic()-t0)
    print(json.dumps({k:v for k,v in r.items() if k!='cases'},indent=2),flush=True)
    Path('benchmarks/r43/native_adversarial_receipt.json' if args.adversarial else 'benchmarks/r43/native_receipt.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
