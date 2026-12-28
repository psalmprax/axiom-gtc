"""Partial Clifford-frame transport with exact prefix pullback constraints.

For U = suffix * prefix, slice the suffix for all requested observables.
Preserve the prefix pullback of a basis of the suffix's reachable Pauli
operator span, which preserves every word in that span. The suffix's
remaining rotations are emitted in its input frame, so no chart conversion
is hidden. Not a full-unitary compiler; no hardware fault-tolerance claim.
"""
from .continuous_heisenberg import compile_continuous
from .joint_observable_compiler import joint_observable_slice,primitive_operator_cone,_insert,_pair


def segmented_slice(n,primitive,obs,cut):
    ops=tuple(primitive);obs=tuple(obs)
    if type(n) is not int or not 1<=n<=4096 or type(cut) is not int or not 0<=cut<len(ops):
        raise ValueError("invalid partial-frame cut")
    # Validate primitive language, with the original prefix transported
    # only in its own local frame. The suffix starts at the same physical
    # coordinate boundary as the prefix output.
    suffix=compile_continuous(n,ops[cut:])
    plan=joint_observable_slice(suffix,obs)
    span={}
    for p,s in plan["readouts"]:_insert(span,p,n)
    for p,a in plan["rotations"]:_insert(span,p,n)
    # A basis of the possible Pauli word labels is sufficient: unitary
    # conjugation preserves products and their scalar phases exactly.
    targets=tuple(_pair(v,n) for v in span.values())
    if not targets:
        prefix=()
        fallback=False
    elif len(targets)>256:
        # Keep the entire prefix if the conventional cone interface cap
        # would be exceeded. This is equivalent, never an approximate drop.
        prefix=ops[:cut];fallback=True
    else:
        filtered=primitive_operator_cone(n,ops[:cut],targets)
        prefix=filtered["program"];fallback=filtered["budget_fallback"]
    rotations=tuple(("R",p[0],p[1],a) for p,a in plan["rotations"])
    return {"program":tuple(prefix)+rotations,"readouts":plan["readouts"],
            "cut":cut,"prefix_retained":len(prefix),"suffix_rotations":len(rotations),
            "prefix_word_span_rank":len(targets),"prefix_fallback":fallback,
            "suffix_skipped":plan["skipped"]}


def candidate_cuts(primitive):
    """Fixed, predeclared quartile cuts; never use end=cut (pure fallback)."""
    length=len(primitive)
    return tuple(sorted({length//4,length//2,3*length//4}-{0,length}))
