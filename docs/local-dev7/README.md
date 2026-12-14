# AXIOM-GTC

Arithmetic and Geometric Tensor Compiler — independent experimental research infrastructure for classical computation.

## Objective

Investigate whether Euclidean and arithmetic tensor geometry can guide representation selection, tensor execution and compiler optimisation beyond established methods. Target optional, independently versioned integration with SCIENTIA-X and APEDP. Neither downstream project is a dependency.

## Milestone 0.1.0.dev7

The hardened Python reference package contains exact dense tensor contraction, matrix multiplication and entry-constrained chain planning, rational p-adic valuations, bounded Chinese remainder recovery, certified bounded rational reconstruction, certified planar shared-index cost intervals, finite-field rank, small Smith invariant factors, fixed-precision integral p-adic arithmetic and sparse tensor contraction. Logical budgets are enforced but this is not an untrusted-workload sandbox. These are established mathematical primitives and a narrowly scoped geometric reference, not a general implementation of the arithmetic tensor geometry manuscripts. No claims of novel acceleration, quantum advantage or general AI superiority are made.

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m axiom_gtc.demo
```

Optional editable install: `python3 -m pip install -e .` (reference package and binding only; does not build the native library).

## Native C++ engine (Linux prototype)

Python is an interface and independent reference. The C++17/GMP native engine implements all existing mathematical reference kernels: exact dense contraction/matrix multiplication, chain planning, prime-adic valuations and norms, CRT, bounded integer recovery and rational reconstruction, finite-field rank, bounded Smith diagonal invariants and certified planar shared-index cost intervals, plus full bounded Smith transformation certificates, fixed-precision integral p-adic ring arithmetic and coordinate sparse contraction. Python marshals values and provides an independent reference oracle. Matrix-chain planning and execution now run within a single native call, with joint work/live-entry planning by default. ABI v6 is required by this release; rebuild old shared libraries. No performance advantage is claimed.

```sh
sudo apt-get install cmake g++ libgmp-dev
cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native
bash verify-local.sh
```

```python
from axiom_gtc import NativeEngine, Tensor
engine = NativeEngine("build/native/libaxiom_gtc_native.so")
assert engine.contract(Tensor((2,), [1,2]), Tensor((2,), [3,4]), [0], [0]).data == (11,)
```

The library path must be trusted. The binding never silently falls back to Python computation. The C ABI uses decimal rational strings (hexadecimal rational endpoints for geometric intervals), not zero-copy buffers. The default engine has logical caps only. The optional Linux `IsolatedNativeEngine` covers all current native mathematical operation families and limits worker address space, CPU, wall time and file transfers. This is containment for trusted native code, not a security sandbox. Worker requests accept plain scalar/list/tuple data (bounded outer iterables are consumed for supported APIs); conservative transfer accounting may reject some otherwise valid inputs. The existing top-level `contract` and `matmul` functions remain reference oracles; use `NativeEngine` explicitly for native execution.

```python
assert engine.finite_field_rank([[1, 0], [0, 8]], 2) == 1
assert engine.smith_invariants([[1, 0], [0, 8]]) == (1, 8)
assert engine.planar_cost_interval([(0, 0), (3, 0), (0, 4)]) == (6, 6)
assert engine.chain_plan([1024, 8, 1024, 8]).multiplications == 131072

# Joint optimum under a logical entry cap (default):
plan = engine.live_chain_plan([1, 1, 1, 2, 2], max_live_entries=12)
assert (plan.multiplications, plan.peak_live_entries) == (7, 12)
matrices = [[[2]], [[3]], [[1, 2]], [[1, 0], [0, 1]]]
result, plan = engine.execute_live_chain(matrices, max_live_entries=12, max_multiplications=7)
assert result == [[6, 12]]

# Recover the unique reduced rational with the prescribed bounds:
from fractions import Fraction
assert engine.rational_reconstruct(41, 101, 5, 10) == Fraction(3, 5)

# Smith normal form certificate: D = U*A*V, U and V unimodular
D, U, V = engine.smith_form([[6, 0], [0, 10]])
assert D == ((2, 0), (0, 30))

# Integral 2-adic arithmetic at absolute precision 2**4
assert engine.padic_ring(Fraction(1, 3), 2, 4) == 11
assert engine.padic_ring(3, 2, 4, operation='div', b=5) == 7

# Sparse contraction: no allocation proportional to logical shape
from axiom_gtc import SparseTensor
A = SparseTensor((100000, 100000), [((1, 7), 3)])
B = SparseTensor((100000, 100000), [((7, 8), 5)])
assert engine.contract_sparse(A, B, [1], [0]).entries == (((1, 8), 15),)

# Optional Linux process-limited native contraction:
from axiom_gtc import IsolatedNativeEngine
isolated = IsolatedNativeEngine("build/native/libaxiom_gtc_native.so")
assert isolated.contract(Tensor((2,), [1,2]), Tensor((2,), [3,4]), [0], [0]).data == (11,)
```

`objective="joint"` is now the default for `live_chain_plan` and `execute_live_chain` (changed from dev4). It minimises arithmetic work under the logical live-entry cap, then peak among work-optimal schedules. Execution also checks the work budget; a completed joint search cannot reject a feasible pair of entry/work budgets solely because of split selection. The bounded Pareto search may reject with `PlannerSearchLimit` rather than claim infeasibility or return an unproven optimum. Explicit `objective="work"` and `objective="peak"` preserve the legacy split choices and cap-after-selection behaviour, and `execute_chain` preserves its legacy tree. The new rational reconstruction requires caller-supplied bounds `2*A*B < m`, `0 <= A`, `1 <= B < m`; it verifies congruence, coprimality and bounds before returning. It does not infer a domain or coefficient bound. The reported logical count excludes scalar scratch, GMP limb bytes, marshalling and allocator overhead. Original inputs remain resident throughout the calculation. It is not a measurement of RAM.

Dev6 adds native `smith_form` for integer matrices up to 32×32, subject to logical scan/update and 4096-bit coefficient budgets; it returns (D,U,V), not a claim of polynomial complexity. The separate minor-based `smith_invariants` remains the small independent oracle. `padic_ring` returns a canonical residue modulo p**N; rational inputs must be p-integral and inversion/division require a unit. The integral ring API remains distinct from the new bounded precision-propagating ball API. `SparseTensor` uses sorted unique nonzero coordinate entries (rank at most 16, each dimension at most 100,000, at most 100,000 stored entries); `contract_sparse` charges matching products and caps transient nonzero output entries. The logical shape may be much larger than the dense limit. Exact accumulation order is deterministic but different from dense traversal; bounded rejection can therefore differ. No physical byte or speed claim. All three native additions support the trusted Linux worker.

See [architecture](docs/ARCHITECTURE.md), [roadmap](TODO.md), [limitations](LIMITATIONS.md) and [progress](PROGRESS.md). Research code is not yet a production API. No distribution license has been selected; keep repository private pending that decision.

## Exact reference examples

```python
from axiom_gtc import Tensor, contract, planar_cost_interval, smith_invariants
assert contract(Tensor((2,), [1, 2]), Tensor((2,), [3, 4]), [0], [0]).data == (11,)
assert planar_cost_interval([(0, 0), (3, 0), (0, 4)]) == (6, 6)
assert smith_invariants([[2, 4], [6, 8]]) == (2, 4)
```

## GitHub publication

From the extracted directory, with `git`, GitHub CLI (`gh`), CMake, GCC, GMP development headers, a configured Git identity and authenticated `psalmprax` account:

```sh
bash publish-github.sh
```

This creates a private repository and pushes a minimal `main`, `stage` and one feature branch, then opens a draft PR targeting `stage`. It refuses to modify an existing repository or Git worktree. If publication stops after a remote is created, inspect the output and resume manually rather than recreating the repository. Ensure the ChatGPT GitHub integration has access to the new repository before further connector work. Review CI and branch protection before merging. See `docs/PUBLISHING.md`.

## Dev7: bounded p-adic field balls

`padic_ball(x,p,N)` encloses an exact rational in `(p,v,N,u)` representing `p**v*u + p**N Z_p`; `padic_ball_op` implements addition, subtraction, multiplication, inversion and division of independent balls. Negative valuations and signed absolute precision are supported. A zero-containing ball is not an exact zero; inversion and division reject zero-containing denominators. Exponents are bounded to ±4095, and unit modulus bit length to 4096. Correlated errors, general number fields and unbounded precision are not implemented. Both native and isolated interfaces support the operations. See `docs/ARCHITECTURE.md` for semantics and `docs/validation-dev7.txt` for local verification.

```python
from fractions import Fraction
a = engine.padic_ball(Fraction(1,2), 2, 3)
assert a == (2,-1,3,1)
assert engine.padic_ball_op(a, 'inv') == (2,1,5,1)
```

The repository now exists on GitHub with stable `master`, integration `stage`, and `feature/reference-foundation`. Use `bash publish-github.sh` from the extracted archive to import the source into the existing branch without replacing the consolidated remote backlog. See `docs/PUBLISHING.md`.
