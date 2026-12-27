import json,argparse,sys
from .nullspace_portfolio import compile_portfolio

def run(d):
    n=d['qubits'];terms=d['terms'];indices=d.get('indices',[]);times=d.get('times',[]);heat=d.get('imaginary_times',[]);pow=d.get('powers',[])
    if len(indices)>4096 or any(len(x)>16 for x in (times,heat,pow)):raise ValueError('query cap')
    h,decision=compile_portfolio(n,terms,d.get('initial',0),d.get('max_dimension',4096),d.get('max_nullity',12),d.get('work_cap',5_000_000));res={'route':decision,'certificate':h.certificate(),'times':[],'imaginary_times':[],'powers':[]}
    for key,tt,imag in [('times',times,False),('imaginary_times',heat,True)]:
        for t in tt:
            vals=[h.amplitude(i,t,imag) for i in indices];res[key].append({'parameter':t,'amplitudes':[[i,z.real,z.imag] for i,z in zip(indices,vals)]})
    for k in pow:
        vals=[h.power_amplitude(i,k) for i in indices];res['powers'].append({'power':k,'amplitudes':[[i,str(a),str(b)] for i,(a,b) in zip(indices,vals)]})
    return res

def main():
    p=argparse.ArgumentParser(description='Exact parity/nullspace Hamiltonian portfolio');p.add_argument('document');a=p.parse_args()
    try:
        with open(a.document) as f:d=json.load(f)
        print(json.dumps(run(d),indent=2,allow_nan=False));return 0
    except (ValueError,TypeError,KeyError,OverflowError) as e:print(json.dumps({'status':'refused','reason':str(e)}));return 2
if __name__=='__main__':sys.exit(main())
