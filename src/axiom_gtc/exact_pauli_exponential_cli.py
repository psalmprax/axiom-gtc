"""CLI input with bounded integer masks, exact structural admission and sparse evolution."""
import argparse,json,math,sys
try:
    from .exact_pauli_exponential import Pauli,compile_operator,verify_certificate,rotation_plan,evaluate_sparse,entangling_gate_count
except ImportError:
    from exponential import Pauli,compile_operator,verify_certificate,rotation_plan,evaluate_sparse,entangling_gate_count

def run(request):
    n=request['qubits'];t=request['time'];rows=request['terms'];cap=request.get('max_support',65536)
    if type(n)!=int or not 1<=n<=64 or type(t) not in (int,float) or not math.isfinite(t):raise ValueError('width/time domain')
    if type(rows)!=list or len(rows)>512 or type(cap)!=int or not 1<=cap<=1_000_000:raise ValueError('operator/support cap')
    terms=[]
    for w,x,z in rows:
        if type(w)!=int or abs(w)>2**53 or any(type(v)!=int or not 0<=v<1<<n for v in (x,z)):raise ValueError('term domain')
        terms.append((Pauli(x,z),w))
    c=compile_operator(terms)
    if not verify_certificate(terms,c):raise RuntimeError('independent certificate mismatch')
    result={'status':'admitted','scalar_offset':c[0],'components':[{'radius_squared':r2,'terms':[[w,p.x,p.z] for p,w in d.items()]} for d,r2 in c[1]]}
    try:
        rotations=rotation_plan(terms,t);result['rotation_plan']={'rotations':[[p.x,p.z,a] for p,a in rotations[1]],'cx_cost_all_to_all':entangling_gate_count(rotations)}
    except ValueError:result['rotation_plan']=None
    if 'state' in request or 'basis_index' in request:
        raw=request.get('state',[[request.get('basis_index',0),1.,0.]]);state={}
        if len(raw)>cap:raise ValueError('state/support cap')
        for i,a,b in raw:
            if type(i)!=int or not 0<=i<1<<n or i in state or type(a) not in (float,int) or type(b) not in (float,int) or not math.isfinite(a) or not math.isfinite(b):raise ValueError('state domain')
            state[i]=complex(a,b)
        if abs(sum(abs(v)**2 for v in state.values())-1)>1e-10:raise ValueError('state not normalized')
        out,counts=evaluate_sparse(c,state,t,cap);result['sparse_result']={'state':[[i,v.real,v.imag] for i,v in sorted(out.items())],'support_after_components':counts}
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('request');args=p.parse_args()
    try:
        with open(args.request) as f:d=json.load(f)
        print(json.dumps(run(d),indent=2,allow_nan=False))
    except (ValueError,TypeError,KeyError,OverflowError) as e:
        print(json.dumps({'status':'refused','reason':str(e)}));return 2
    return 0
if __name__=='__main__':sys.exit(main())
