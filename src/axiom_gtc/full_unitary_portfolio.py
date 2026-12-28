"""Full-unitary (up to global phase) chart-window alternatives.

Unlike observable slicing, these routes preserve the entire unitary.
A bounded window moves its Cliffords to the right of transported
Pauli rotations, then materializes every Clifford. Shared Pauli
subalgebras and diagonal walks are compacted within each window.
"""
from .continuous_heisenberg import compile_continuous
from .pauli_subspace_compiler import compact_pauli_blocks,resource_proxy

_CLIFFORD={"H","S","SDG","X","Y","Z","CX","CNOT","CZ","SWAP"}


def full_unitary_candidates(n,primitive,*,windows=(8,16,32,128),max_block=8):
    if any(type(w) is not int or not 1<=w<=4096 for w in windows):raise ValueError("window cap")
    ops=tuple(primitive)
    if len(ops)>100_000 or any(not row or row[0] not in (_CLIFFORD|{"R"}) for row in ops):
        raise ValueError("unitary primitive language")
    # Validation of all angles/wires, even if a candidate is not used.
    compile_continuous(n,ops,fold=False)
    direct=compact_pauli_blocks(n,ops,max_block=max_block,max_candidate_checks=4096)
    out={"native_compaction":{"program":direct["program"],"proxy":direct["optimized_proxy"],
                               "blocks":direct["blocks"],"transported_windows":0}}
    for w in tuple(dict.fromkeys(windows)):
        emitted=[];blocks=[];transported=0
        for start in range(0,len(ops),w):
            segment=ops[start:start+w]
            old=compact_pauli_blocks(n,segment,max_block=max_block,max_candidate_checks=1024)
            p=compile_continuous(n,segment)
            rs=tuple(("R",x,z,a) for (x,z),a in p.rotations)
            localized=compact_pauli_blocks(n,rs,max_block=max_block,max_candidate_checks=1024)
            suffix=tuple(row for row in segment if row[0] in _CLIFFORD)
            candidate=localized["program"]+suffix
            # A local decision never discards the original final Clifford.
            if resource_proxy(candidate)<old["optimized_proxy"]:
                emitted+=candidate;blocks+=localized["blocks"];transported+=1
            else:
                emitted+=old["program"];blocks+=old["blocks"]
        out[f"window_{w}"]={"program":tuple(emitted),"proxy":resource_proxy(emitted),
                            "blocks":blocks,"transported_windows":transported}
    return out
