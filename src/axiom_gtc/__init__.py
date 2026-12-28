"""Experimental exact reference kernels, not a general tensor spectrum evaluator."""
from .core import matmul, chain_plan, execute_chain, valuation, padic_abs, crt, crt_recover, planar_shared_bit_cost, planar_cost_interval
from .tensor import Tensor, contract

__all__ = ['matmul','chain_plan','execute_chain','valuation','padic_abs','crt','crt_recover','planar_shared_bit_cost','planar_cost_interval','Tensor','contract']
from .modular import finite_field_rank, smith_invariants, rational_reconstruct
__all__ += ['finite_field_rank','smith_invariants','rational_reconstruct']
from .native import NativeEngine, NativeOutputLimit, NativeInputLimit
__all__ += ['NativeEngine','NativeOutputLimit','NativeInputLimit']
from .isolated import IsolatedNativeEngine, NativeWorkerError
__all__ += ['IsolatedNativeEngine','NativeWorkerError']

from .live import PlannerSearchLimit, LiveChainPlan, live_chain_plan, execute_live_chain
__all__ += ['PlannerSearchLimit','LiveChainPlan','live_chain_plan','execute_live_chain']

from .padic import padic_ring
__all__ += ['padic_ring']

from .sparse import SparseTensor, contract_sparse
__all__ += ['SparseTensor','contract_sparse']

from .padic_ball import padic_ball, padic_ball_op
__all__ += ['padic_ball','padic_ball_op']

from .foundation import (RepresentationPlan, as_sparse, as_dense, representation_plan,
                         adaptive_contract, verify_smith, refine_padic, mean_width_bounds,
                         rational_product_formula)
__all__ += ['RepresentationPlan','as_sparse','as_dense','representation_plan','adaptive_contract',
            'verify_smith','refine_padic','mean_width_bounds','rational_product_formula']

from .foundation import ArithmeticPlan, integer_dot
__all__ += ['ArithmeticPlan','integer_dot']

from .csr import CSRMatrixI64
__all__ += ['CSRMatrixI64']

from .csr_plan import CSRPlanI64
__all__ += ['CSRPlanI64']

from .csr_chain_plan import CSRChainPlanI64
__all__ += ['CSRChainPlanI64']

from .euclidean_width import NormalizedWidth, normalized_mean_width, shared_index_price_bounds
__all__ += ['NormalizedWidth','normalized_mean_width','shared_index_price_bounds']

from .arithmetic_certificates import RationalDotCertificate, certify_rational_dot, verify_rational_dot
__all__ += ['RationalDotCertificate','certify_rational_dot','verify_rational_dot']

from .geometric_layout import LayoutPrice, LayoutComparison, compare_shared_index_layouts
__all__ += ['LayoutPrice','LayoutComparison','compare_shared_index_layouts']

from .coordinate_sparse_plan import (ProjectedContraction, prepare_coordinate_contraction,
                                     prepare_coordinate_selected_values)
__all__ += ['ProjectedContraction','prepare_coordinate_contraction']
__all__ += ['prepare_coordinate_selected_values']

from .projection_selection import ProjectionRouteDecision, ProjectionRouteProfile, select_projection_route
__all__ += ['ProjectionRouteDecision', 'ProjectionRouteProfile', 'select_projection_route']

from .binary_dot import (BinaryDotOperand, CompactDotOperand, prepare_binary_dot_operand,
                         prepare_compact_dot_operand, prepare_sparse_dot_operand)
__all__ += ['BinaryDotOperand','CompactDotOperand','prepare_binary_dot_operand',
            'prepare_compact_dot_operand','prepare_sparse_dot_operand']

from .projection_profile_bundle import (
    coordinate_projection_profile_scope, decode_projection_profiles, encode_projection_profiles,
)
__all__ += ['coordinate_projection_profile_scope','decode_projection_profiles','encode_projection_profiles']

from .coordinate_sparse_plan import prepare_canonical_coordinate_matmul
__all__ += ['prepare_canonical_coordinate_matmul']

from .unit_support import prepare_unit_support_intersection
__all__ += ["prepare_unit_support_intersection"]

from .rank2_skeleton import (Rank2SkeletonCertificate, discover_rank2_skeleton,
                             verify_rank2_skeleton, prepare_rank2_skeleton)
__all__ += ["Rank2SkeletonCertificate", "discover_rank2_skeleton",
            "verify_rank2_skeleton", "prepare_rank2_skeleton"]

from .scalar import PreparedInteger
__all__ += ['PreparedInteger']

from .scalar import PackedIntegerProduct
__all__ += ['PackedIntegerProduct']

from .scalar import IntegerProductWorkspace
__all__ += ['IntegerProductWorkspace']

from .scalar import WideIntegerProductWorkspace
__all__ += ['WideIntegerProductWorkspace']

from .scalar import PackedPowerProduct
__all__ += ['PackedPowerProduct']

from .sparse_arithmetic import SparseArithmeticWorkspace, signed_to_int, hybrid_to_int
__all__ += ['SparseArithmeticWorkspace','signed_to_int','hybrid_to_int']

from .polynomial import SparsePolynomial
__all__ += ['SparsePolynomial']

from .worker_calibration import SparseWorkerProfile, calibrate_sparse_workers
__all__ += ['SparseWorkerProfile','calibrate_sparse_workers']

from .wide_calibration import WideWorkerProfile, calibrate_wide_workers
__all__ += ['WideWorkerProfile','calibrate_wide_workers']

# Opt-in R28 exact projective circuit portfolio; earlier interfaces unchanged.
from .full_unitary_r28 import full_unitary_r28_candidates
__all__ += ['full_unitary_r28_candidates']

# Opt-in R29 projective full-unitary and explicit-layout topology portfolios.
from .full_unitary_r29 import full_unitary_r29_candidates, topology_r29_candidates
from .terminal_parity_readout import trim_terminal_readouts
__all__ += ['full_unitary_r29_candidates', 'topology_r29_candidates', 'trim_terminal_readouts']

# Opt-in R30 intrinsic rank proof and exact phase-grammar synthesis.
from .intrinsic_phase_rank import intrinsic_phase_synthesis, intrinsic_hybrid_synthesis, fast_phase_certificate, stream_phase_signature, hybrid_fast_certificate
from .full_unitary_r30 import full_unitary_r30_candidates
__all__ += ['intrinsic_phase_synthesis', 'intrinsic_hybrid_synthesis', 'fast_phase_certificate', 'stream_phase_signature', 'hybrid_fast_certificate', 'full_unitary_r30_candidates']

# Opt-in R31 observable-only noncommuting chart and bounded contraction.
from .open_symplectic_frames import localize_general, open_frame_compile
def certified_sliced_expectation(*args, **kwargs):
    from .certified_sliced_network import certified_sliced_expectation as run
    return run(*args, **kwargs)
__all__ += ['localize_general', 'open_frame_compile', 'certified_sliced_expectation']
