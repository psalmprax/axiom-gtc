"""Full-size comparison on one structured degree-120 phase mask.
Same R43 bidirectional decoder and 887 addresses; compare local root scan
to global residue coefficient route, with identical rolling product macro.
"""
import json,struct,hashlib,time,subprocess
from pathlib import Path
from random import Random
from axiom_gtc.r41_series_transcript import Field
from axiom_gtc.r44_residue_duality import polynomial_masks,mask_polynomial,regularized_pad,phase_gates,phase_counts
from axiom_gtc.r44_rolling_tensor import selected_template
import axiom_gtc.r44_residue_duality as rd
import axiom_gtc.r42_packed_bank as pb
import axiom_gtc.r43_bidirectional_bank as b
from benchmark_r43_full_native import emit,initial,verify_forward,macro,cmacro,scan,_factor

def verify_regularized(path,cases,f,width):
    arr=struct.unpack('<'+'Q'*width,path.read_bytes());n=70;_,_,treg,_,_,_,_=b.layout(n,12)
    for lane,c in enumerate(cases):
        xs=[f.anti[j] for j in c['locations']];es=c['values'];t=c['weight'];Q=[1];P=[0]*t
        for x in xs:Q=_factor(Q,x,f)
        for i,(x,e) in enumerate(zip(xs,es)):
            prod=[1]
            for j,y in enumerate(xs):
                if j!=i:prod=_factor(prod,y,f)
            for k,v in enumerate(prod):P[k]^=f.mul(f.mul(e,x),v)
        for _ in range(35-t):P=_factor(P,1,f);Q=_factor(Q,1,f)
        assert Q[-1]==1 and Q[0]!=0
        actual=[sum(((arr[12*i+j]>>lane)&1)<<j for j in range(12)) for i in range(n)]
        assert actual==P+Q[:-1],(lane,t,actual,P,Q)
        for i in range(n*12,width):
            expect=((t>>treg.index(i))&1) if i in treg else 0
            assert ((arr[i]>>lane)&1)==expect
    return len(cases)

def macro_forward():
    yield from b.transcript(70,12);yield from b.packed(70,12);yield from regularized_pad(70,12)

def residue_scan(coeff):
    *_,h,w=b.layout(70,12);yield 'X',(h,)
    for op,q in phase_gates(70,12,coeff):
        if op=='Z':yield 'CZ',(h,q[0])
        else:yield op,q
    yield 'X',(h,)

def main():
    f=Field(12);rng=Random(44120);coeff=tuple(rng.randrange(1,4096) for _ in range(121));masks=polynomial_masks(coeff,12);assert mask_polynomial(masks,12)==coeff
    temp=Path('../r44-residue');temp.mkdir(exist_ok=True);source=Path('../r43-native');prior=json.load(open('benchmarks/r43/native_receipt.json'))
    with (source/'forward.bin').open('rb') as f0:assert hashlib.file_digest(f0,'sha256').hexdigest()==prior['forward']['sha256']
    template=emit(temp/'product.bin',((o,q) for o,q,*_ in selected_template(12)));cases,data=initial(f,70,masks,True);(temp/'input.bin').write_bytes(struct.pack('<'+'Q'*len(data),*data))
    cpp=Path(__file__).with_name('r43_native_macro_replay.cpp');exe=temp/'replay'
    subprocess.run(['g++','-O3','-std=c++17',str(cpp),'-o',str(exe)],check=True)
    t0=time.monotonic();L=emit(temp/'local.bin',scan(f,70,35,masks));print('local stream',L,flush=True)
    def run(forward,phase,regularized=False):
        actual=json.loads(subprocess.check_output([str(exe),'887',str(temp/'input.bin'),str(temp/'product.bin'),str(forward),str(phase),str(temp/'state.bin')],text=True))
        assert actual['phase_errors']==actual['restoration_errors']==0
        actual['independent_forward_polynomial_checks']=(verify_regularized if regularized else verify_forward)(temp/'state.bin',cases,f,887)
        return actual
    local=run(source/'forward.bin',temp/'local.bin');print('local',local,flush=True)
    pb._mul=macro;b._mul=macro;b._controlled_product=cmacro;rd._mul=macro
    F=emit(temp/'forward.bin',macro_forward());S=emit(temp/'residue.bin',residue_scan(coeff));print('global streams',F,S,flush=True)
    glob=run(temp/'forward.bin',temp/'residue.bin',True);print('global',glob,flush=True)
    expected=b.counts(70,12,masks)
    assert local['expanded_CCX']==expected['total_CCX']
    assert glob['expanded_CCX']==local['expanded_CCX']-expected['padding']-expected['scan']+phase_counts(70,12,coeff)['combined']['CCX']
    r=dict(scope='same 64 max-gap synthetic inputs and fixed degree-120 polynomial mask; full emitted local vs global residue macro streams on native primitive simulator; not official KMB or random mask advantage',degree=120,nonzero_masks=sum(bool(x) for x in masks),template=template,local_stream=L,global_forward=F,global_phase=S,local=local,global_residue=glob,elapsed=time.monotonic()-t0)
    Path('benchmarks/r44/residue_native_receipt.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
