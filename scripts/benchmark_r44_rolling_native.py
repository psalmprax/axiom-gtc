"""Re-encode the exact same R43 macro stream with a certified rolling tensor.
The native engine expands every gate; compare identical synthetic panels
and all intermediate polynomial coordinates. No official KMB or hardware.
"""
import json,struct,hashlib,time,subprocess
from pathlib import Path
from random import Random
from axiom_gtc.r44_rolling_tensor import selected_template,product_template
from axiom_gtc.r41_series_gates import product_template as old,simulate_basis
from axiom_gtc.r41_series_transcript import Field
from axiom_gtc.omega_tower_field import mul
from benchmark_r43_full_native import emit,initial,verify_forward
from collections import Counter

def main():
    f=Field(12);rng=Random(4444);temp=Path('../r44-native');temp.mkdir(exist_ok=True)
    source=Path('../r43-native');prior=json.load(open('benchmarks/r43/native_receipt.json'))
    for key,name in (('forward','forward.bin'),('scan','scan.bin')):
        with (source/name).open('rb') as f0:assert hashlib.file_digest(f0,'sha256').hexdigest()==prior[key]['sha256']
    g=tuple((o,q) for o,q,*_ in selected_template(12));normal=tuple((o,q) for o,q,*_ in product_template(12))
    for a,b in [(1<<i,1<<j) for i in range(12) for j in range(12)]+[(rng.randrange(4096),rng.randrange(4096)) for _ in range(4096)]:
        c=rng.randrange(4096);x=a|(b<<12)|(c<<24);y=a|(b<<12)|((c^mul(a,b,12))<<24)
        assert simulate_basis(x,g)==simulate_basis(x,normal)==y and simulate_basis(y,g[::-1])==x
        # Every linear frame returns identity when all rank gates disabled.
        assert simulate_basis(x,tuple((o,q) for o,q in g if o!='CCX'))==x
    template=emit(temp/'product.bin',g)
    cpp=Path(__file__).with_name('r43_native_macro_replay.cpp');exe=temp/'replay'
    subprocess.run(['g++','-O3','-std=c++17',str(cpp),'-o',str(exe)],check=True)
    rng=Random(4343);masks=[rng.randrange(1,4096) for _ in range(4095)];results=[]
    for adv in (False,True):
        cases,data=initial(f,70,masks,adv);(temp/'input.bin').write_bytes(struct.pack('<'+'Q'*len(data),*data))
        now=time.monotonic();raw=subprocess.check_output([str(exe),str(prior['width']),str(temp/'input.bin'),str(temp/'product.bin'),str(source/'forward.bin'),str(source/'scan.bin'),str(temp/'state.bin')],text=True)
        a=json.loads(raw);a['independent_forward_polynomial_checks']=verify_forward(temp/'state.bin',cases,f,prior['width']);a['elapsed']=time.monotonic()-now
        assert a['expanded_CCX']==prior['actual']['expanded_CCX'] and a['phase_errors']==a['restoration_errors']==0
        results.append(a);print(a,flush=True)
    r=dict(scope='same R43 full emitted research phase-oracle streams, only product macro expanded with certified exact optimized rolling parity frames; no official KMB',template=template,original_template=dict(Counter(o for o,*_ in old(12))),selected_template=dict(Counter(o for o,*_ in selected_template(12))),basis_and_random_checks=4240,prior_full=prior['actual'],panels=results)
    Path('benchmarks/r44/rolling_native_receipt.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
