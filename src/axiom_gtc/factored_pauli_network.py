"""Opt-in exact rank-two Pauli branch tensors in a signed Clifford frame."""
from .certified_sliced_network import native_network, plan_network, execute_network
from .continuous_heisenberg import compile_continuous
from .joint_observable_compiler import joint_observable_slice


def factored_network(n, program, obs, *, basis=0):
    """Return branch network, observable sign, and exact rotation count."""
    # The frame compiler validates all primitive rows and computes C† O C.
    # Do not approximate or fuse the noncommuting angles.
    if type(n) is not int or not 1<=n<=256:raise ValueError("scope")
    if type(basis) is not int or not 0<=basis<1<<n:raise ValueError("basis")
    if len(program)>10000:raise ValueError("gate cap")
    normalized=[('CX',*row[1:]) if isinstance(row,(tuple,list)) and row and row[0]=='CNOT' else row for row in program]
    compiled=compile_continuous(n,normalized,fold=False)
    cone=joint_observable_slice(compiled,[obs])
    readout,sign=cone['readouts'][0]
    rows=[('R',*p,a) for p,a in cone['rotations']]
    leaves=native_network(n,rows,readout,basis=basis,wire_aliases=True,pauli_factors=True)
    return leaves,sign,len(rows)


def signed_interval(result, sign):
    if sign==1:return result
    v=dict(result)
    v['lower'],v['upper']=-v['upper'],-v['lower']
    if 'estimate' in v:v['estimate']=-v['estimate']
    if 'imaginary_interval' in v:
        a,b=v['imaginary_interval'];v['imaginary_interval']=(-b,-a)
    return v


def certified_factored_expectation(n, program, obs, *, basis=0,
        coefficient_cap=512, max_flops=100000000, tolerance=1e-6,
        optimizer_seed=None):
    if type(coefficient_cap) is not int or not 1<=coefficient_cap<=1<<20:raise ValueError('coefficient cap')
    leaves,sign,count=factored_network(n,program,obs,basis=basis)
    if leaves is None or not leaves:
        v=0 if leaves is None else sign
        return {'admitted':True,'lower':v,'upper':v,'estimate':v,'diameter':0.,
                'peak_coefficient_slots':0,'slices':0,'estimated_flops':0,
                'retained_rotations':count}
    plan=plan_network(leaves,coefficient_cap=coefficient_cap,max_flops=max_flops,optimizer_seed=optimizer_seed)
    v=signed_interval(execute_network(leaves,plan,tolerance=tolerance),sign)
    return {**v,'retained_rotations':count,'observable_sign':sign}
