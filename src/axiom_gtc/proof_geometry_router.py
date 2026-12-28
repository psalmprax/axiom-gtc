"""Typed exact-structure routes. No inferred equivalence across physical encodings."""
from .proof_guided_geometry import ProofGeometry,verify_split_certificate
from .rational_gaussian_chart import RationalGaussianChart

def execute_geometry(kind,sites,operations,*,local_dimension=None,max_entries=2_000_000,max_matrix_entries=2_000_000):
    if kind=="finite-exchangeable":
        if local_dimension is None:raise ValueError("finite local dimension must be explicit")
        g=ProofGeometry(sites,local_dimension,max_entries=max_entries,max_matrix_entries=max_matrix_entries,backend="auto")
        for op in operations:g.apply(op)
        if not all(verify_split_certificate(c) for c in g.split_certificates):
            raise ArithmeticError("independent split certificate rejected")
        return g
    if kind=="rational-gaussian":
        if local_dimension is not None:raise ValueError("infinite-dimensional Gaussian modes have no finite local dimension")
        g=RationalGaussianChart(sites)
        for op in operations:
            if op[0]!="symplectic":raise ValueError("unsupported non-Gaussian operation")
            g.transform(*op[1:])
        return g
    raise ValueError("unsupported geometry; no certificate, no automatic approximation")
