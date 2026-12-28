"""Optional independent Qiskit statevector replay of literal R36 DQI gates."""
import argparse
import json
from pathlib import Path
import numpy as np
import qiskit
from qiskit import QuantumCircuit
from qiskit.circuit.library import RYGate
from qiskit.quantum_info import Statevector
from axiom_gtc.r36_dqi import (columns,prefix_rotations,decompose_ladder,field_decoder_gates,
    gate_resource,coherent_dqi,field_decode)


def audit(manifest):
    # Fixed independent replay of original small panel, not selected outcomes.
    r=3;cols=columns(r);m=len(cols);n=2*r;gates=field_decoder_gates(r)
    width=gate_resource(gates,n+m,True)['total_width_model'];ladder=decompose_ladder(gates,n+m+1)
    rows=[]
    for seed in manifest['fixtures'][0]['rhs_seeds']:
        v=int(np.random.default_rng(seed).integers(0,1<<m,dtype=np.uint64));c=QuantumCircuit(width)
        for j,prefix,theta in prefix_rotations(m,2):
            if j:c.append(RYGate(theta).control(j,ctrl_state=prefix),list(range(n,n+j))+[n+j])
            else:c.ry(theta,n+j)
        for i,col in enumerate(cols):
            if v>>i&1:c.z(n+i)
            for j in range(n):
                if col>>j&1:c.cx(n+i,j)
        for g in ladder:
            if not g.controls:c.x(g.target)
            elif len(g.controls)==1:c.cx(g.controls[0],g.target)
            elif len(g.controls)==2:c.ccx(*g.controls,g.target)
            else:raise AssertionError('not primitive')
        c.h(list(range(n)))
        native=Statevector.from_instruction(c).data
        expected,_,_,_=coherent_dqi(cols,n,v,2,lambda s:field_decode(s,r))
        error=float(np.max(abs(native[:1<<n]-expected)))
        leaked=float(np.vdot(native[1<<n:],native[1<<n:]).real)
        if error>1e-10 or leaked>1e-10:raise AssertionError((seed,error,leaked))
        rows.append({'seed':seed,'rhs':v,'qubits':width,'full_register_basis_states':len(native),'complex_amplitude_linf':error,'nonzero_residual_or_scratch_probability':leaked,'circuit_ops':dict(c.count_ops())})
    return {'scope':'exploratory independent Qiskit full circuit replay of original r=3 fixtures, actual X/CX/CCX decoder ladder and controlled RY state preparation; not transpiled hardware','qiskit_version':qiskit.__version__,'rows':rows}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',required=True,type=Path);args=p.parse_args()
    result=audit(json.loads((args.dir/'preregistered.json').read_text()));(args.dir/'qiskit-audit.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
