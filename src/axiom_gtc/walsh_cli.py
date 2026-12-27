"""CLI with batched amplitude contraction and exact integer powers."""
import argparse,json
from .walsh_portfolio import compile_walsh_portfolio


def run(d):
    indices=d.get('indices',[]);times=d.get('times',[]);heat=d.get('imaginary_times',[]);powers=d.get('powers',[])
    if len(indices)>4096 or any(len(x)>16 for x in (times,heat,powers)):raise ValueError('query cap')
    h,decision=compile_walsh_portfolio(d['qubits'],d['terms'],d.get('initial',0),d.get('max_dimension',4096),d.get('max_nullity',12),d.get('work_cap',5_000_000),d.get('max_width',12))
    res={'route':decision,'certificate':h.certificate(),'times':[],'imaginary_times':[],'powers':[]}
    for key,tt,imag in [('times',times,False),('imaginary_times',heat,True)]:
        for t in tt:
            vv=h.amplitudes(indices,t,imag) if hasattr(h,'amplitudes') else [h.amplitude(i,t,imag) for i in indices]
            res[key].append({'parameter':t,'amplitudes':[[i,float(z.real),float(z.imag)] for i,z in zip(indices,vv)]})
    for k in powers:res['powers'].append({'power':k,'amplitudes':[[i,str(a),str(b)] for i in indices for a,b in [h.power_amplitude(i,k)]]})
    return res


def main():
    p=argparse.ArgumentParser(description='Bounded-width signed Walsh/legacy Hamiltonian portfolio');p.add_argument('document');a=p.parse_args()
    try:
        with open(a.document) as f:d=json.load(f)
        print(json.dumps(run(d),indent=2,allow_nan=False));return 0
    except (ValueError,TypeError,KeyError,OverflowError) as e:print(json.dumps({'status':'refused','reason':str(e)}));return 2
if __name__=='__main__':raise SystemExit(main())
