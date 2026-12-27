"""Compile/query the mixed Pauli Hamiltonian from a bounded JSON document."""
import argparse,json,sys
from .hybrid_hamiltonian import HybridHamiltonian

def run(d):
    n=d['qubits'];terms=d['terms'];initial=d.get('initial',0);indices=d.get('indices',[]);times=d.get('times',[]);heat=d.get('imaginary_times',[]);powers=d.get('powers',[])
    if len(indices)>4096 or any(len(x)>16 for x in (times,heat,powers)):raise ValueError('query cap')
    h=HybridHamiltonian(n,terms,initial,max_dimension=d.get('max_dimension',4096));r={'status':'admitted','certificate':h.certificate(),'times':[],'imaginary_times':[],'powers':[]}
    for key,tt,imag in [('times',times,False),('imaginary_times',heat,True)]:
        for t in tt:
            vals=[h.amplitude(i,t,imag) for i in indices];r[key].append({'parameter':t,'amplitudes':[[i,z.real,z.imag] for i,z in zip(indices,vals)]})
    for k in powers:
        vals=[h.power_amplitude(i,k) for i in indices];r['powers'].append({'power':k,'amplitudes':[[i,str(a),str(b)] for i,(a,b) in zip(indices,vals)]})
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('document');a=p.parse_args()
    try:
        with open(a.document) as f:d=json.load(f)
        print(json.dumps(run(d),indent=2,allow_nan=False));return 0
    except (ValueError,TypeError,KeyError,OverflowError) as e:print(json.dumps({'status':'refused','reason':str(e)}));return 2
if __name__=='__main__':sys.exit(main())
