"""Bounded parity-sector e^-itH/e^-betaH and exact CSS integer powers."""
import argparse,json
from pathlib import Path
from .parity_hamiltonian import ParitySectorHamiltonian,CommutingCSSExponential
from .rank_exchange_css64 import rank_exchange_css64
from .exact_frame_simulator import _parse_mask


def simulate_json(spec):
    if not isinstance(spec,dict) or set(spec)-{'mode','n','terms','initial','indices','times','imaginary_times','powers','max_dimension'}:
        raise ValueError('Hamiltonian document')
    mode=spec.get('mode','sector')
    if mode=='rank-exchange-css64':
        c=rank_exchange_css64();n=c.n;terms=[(-1,x,0) for x in c.sx]+[(-1,0,z) for z in c.sz];product=True
    elif mode in ('sector','css-product'):
        n=spec['n'];terms=[(a,_parse_mask(x),_parse_mask(z)) for a,x,z in spec['terms']];product=mode=='css-product'
    else:raise ValueError('Hamiltonian mode')
    initial=_parse_mask(spec.get('initial',0));indices=[_parse_mask(q) for q in spec.get('indices',[])]
    if len(indices)>4096 or any(not 0<=q<1<<n for q in indices):raise ValueError('query budget')
    for k in ('times','imaginary_times','powers'):
        if not isinstance(spec.get(k,[]),list) or len(spec.get(k,[]))>32:raise ValueError('parameter budget')
    s=CommutingCSSExponential(n,terms,initial) if product else ParitySectorHamiltonian(n,terms,initial,max_dimension=spec.get('max_dimension',4096))
    result={'schema':'axiom.parity-hamiltonian/v1','mode':mode,'certificate':s.certificate(),
        'exponential_semantics':'numeric complex128 amplitude of e^(-i t H) / e^(-beta H); exact parity/commutation structural admission',
        'times':[],'imaginary_times':[],'powers':[]}
    for key,imag in [('times',False),('imaginary_times',True)]:
        for t in spec.get(key,[]):
            values=([s.exponential_amplitude(q,t,imaginary=imag) for q in indices] if product
                    else [s.amplitude(v,q) for v in [s.exponential(t,imaginary=imag)] for q in indices])
            result[key].append({'parameter':t,'amplitudes':[{'index':q,'value':[float(v.real),float(v.imag)]} for q,v in zip(indices,values)]})
    for k in spec.get('powers',[]):
        if product:values=[str(s.power_amplitude(q,k)) for q in indices];semantics='exact integer decimal'
        else:
            v=s.power(k);values=[[float(s.amplitude(v,q).real),float(s.amplitude(v,q).imag)] for q in indices];semantics='numeric complex128'
        result['powers'].append({'power':k,'semantics':semantics,'amplitudes':[{'index':q,'value':v} for q,v in zip(indices,values)]})
    return result

def main():
    p=argparse.ArgumentParser(description='Exact parity-sector structural evolution')
    p.add_argument('document',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    out=json.dumps(simulate_json(json.loads(a.document.read_text())),indent=2)+'\n'
    if a.output:a.output.write_text(out)
    else:print(out,end='')
if __name__=='__main__':main()
