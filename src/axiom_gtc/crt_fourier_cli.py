"""Structured CRT Fourier query CLI; exact phase identities, numerical amplitudes."""
import argparse,json
from pathlib import Path
import numpy as np
from .crt_fourier import CRTPlan,CRTExecutor,CRTProductState


def _complex_rows(rows):
    if not isinstance(rows,list):raise ValueError('complex vector')
    return np.array([complex(*x) if isinstance(x,list) and len(x)==2 else complex(x) for x in rows],np.complex128)


def simulate_json(spec):
    if not isinstance(spec,dict) or set(spec)-{'n','mode','basis_factors','factors','data','queries','compare_crt'}:
        raise ValueError('CRT document')
    p=CRTPlan.build(spec['n']);mode=spec.get('mode','basis-product');queries=spec.get('queries',[])
    if not isinstance(queries,list) or len(queries)>4096 or any(type(x) is not int or not 0<=x<p.n for x in queries):
        raise ValueError('query budget')
    result={'schema':'axiom.crt-fourier/v1','n':p.n,'prime_power_factors':p.factors,'inverse_weights':p.inverses,
            'crt_idempotents':p.idempotents,'exact_certificate':{
                'pairwise_coprime':True,'orthogonal_idempotents_mod_n':True,
                'phase_identity':'xy mod n = sum((n/m)*inverse*(x mod m)*(y mod m)) mod n',
                'quadratic_phase_identity':'same identity with x=y'},
            'semantics':'exact modular phase certificate; numerical complex128 transform; known CRT identity, not physical QFT resource claim',
            'cost':p.cost(),'amplitudes':[]}
    if mode=='basis-product':
        indices=spec.get('basis_factors',[0]*len(p.factors))
        if not isinstance(indices,list) or len(indices)!=len(p.factors) or any(type(i) is not int or not 0<=i<m for i,m in zip(indices,p.factors)):
            raise ValueError('factor basis indices')
        factors=[]
        for i,m in zip(indices,p.factors):
            a=np.zeros(m,complex);a[i]=1;factors.append(a)
        state=CRTProductState(p,factors).transform()
    elif mode=='product':
        factors=spec.get('factors')
        if not isinstance(factors,list) or len(factors)!=len(p.factors):raise ValueError('product factors')
        state=CRTProductState(p,[_complex_rows(v) for v in factors]).transform()
    elif mode=='full':
        if p.n>1_000_000:raise ValueError('full transform allocation cap')
        a=_complex_rows(spec['data'])
        if a.shape!=(p.n,) or not np.isfinite(a).all():raise ValueError('full input vector')
        # Native FFT is the stronger measured arbitrary-vector route.
        v=np.fft.fft(a,norm='ortho')
        result['backend']='native-fft';result['stored_coefficients']=p.n
        if spec.get('compare_crt',False):
            crt=CRTExecutor(p).transform(a);result['crt_comparison_max_error']=float(np.max(np.abs(v-crt)))
        result['amplitudes']=[{'index':y,'value':[float(v[y].real),float(v[y].imag)]} for y in queries]
        return result
    else:raise ValueError('CRT input mode')
    result['backend']='explicit-crt-product';result['stored_coefficients']=state.stored_coefficients
    result['dense_to_factor_coefficient_ratio']=p.n/state.stored_coefficients
    for y in queries:
        v=state.amplitude(y);result['amplitudes'].append({'index':y,'value':[v.real,v.imag]})
    return result


def main():
    a=argparse.ArgumentParser(description='Structured CRT Fourier queries')
    a.add_argument('document',type=Path);a.add_argument('--output',type=Path);q=a.parse_args()
    result=json.dumps(simulate_json(json.loads(q.document.read_text())),indent=2)+'\n'
    if q.output:q.output.write_text(result)
    else:print(result,end='')


if __name__=='__main__':main()
