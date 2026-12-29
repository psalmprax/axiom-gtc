"""Exact native adjacent involution cancellation and shared-input rank batching."""
import json,struct,subprocess,time
from pathlib import Path
from random import Random
from axiom_gtc.r41_series_transcript import Field
from benchmark_r43_full_native import initial,verify_forward

def main():
    source=Path('../r43-native');temp=Path('../r44-native');prior=json.load(open('benchmarks/r44/rolling_native_receipt.json'))
    cpp=Path(__file__).with_name('r44_native_optimized_replay.cpp');exe=temp/'replay_opt'
    subprocess.run(['g++','-O3','-std=c++17',str(cpp),'-o',str(exe)],check=True)
    rng=Random(4343);masks=[rng.randrange(1,4096) for _ in range(4095)];results=[];f=Field(12)
    for adv in (False,True):
        cases,data=initial(f,70,masks,adv);(temp/'input.bin').write_bytes(struct.pack('<'+'Q'*len(data),*data));now=time.monotonic()
        raw=subprocess.check_output([str(exe),'887',str(temp/'input.bin'),str(temp/'product.bin'),str(source/'forward.bin'),str(source/'scan.bin'),str(temp/'state.bin')],text=True)
        a=json.loads(raw);a['independent_forward_polynomial_checks']=verify_forward(temp/'state.bin',cases,f,887);a['elapsed']=time.monotonic()-now
        assert a['phase_errors']==a['restoration_errors']==0
        assert a['expanded_CCX']<=prior['panels'][0]['expanded_CCX'] and a['expanded_CX']<prior['panels'][0]['expanded_CX']
        results.append(a);print(a,flush=True)
    Path('benchmarks/r44/optimized_native_receipt.json').write_text(json.dumps(dict(scope='same immutable R43 macro streams with exact adjacent involution cancellation and disjoint shared-input template batching; full synthetic native replay, not official KMB',prior=prior['panels'][0],panels=results),indent=2)+'\n')
if __name__=='__main__':main()
