# QEC-aware virtual quantum execution

Research-only opt-in implementation inspired by the selected APEDP 64-data/one-logical unequal-block candidate (source [QEC64 virtual discovery](https://github.com/psalmprax/science/blob/c81af34a702ba97c4336537f7873c98cae6c11cc/benchmarks/qec_duel/geometry/QEC64_VIRTUAL_DISCOVERY.md)). The matched baseline is the existing AXIOM-GTC routed matrix-product-state implementation at `a52430383baaf447fddb3c5de8d7a8bf6d11657c`. Neither the frozen QEC extraction benchmark nor general-purpose simulator execution defaults are changed.

## Representation

The selected blocks are (9,9,9,9,9,9,10), not 64 independent logical qubits. An arbitrary protected one-logical-qubit state is encoded in the product-cat basis. For a physical computational basis bitstring that is constant within each block, its amplitude is

```
(alpha + (-1)^(parity of occupied blocks) * beta) / sqrt(2^7)
```

All other basis amplitudes are zero. The compact route stores complex alpha/beta plus the two 64-bit Pauli masks and product sign. Pauli multiplication accumulates the signed symplectic parity. Syndrome is exactly determined by the mask and 63 stabilizers. Ideal maximum-likelihood correction uses the fixed biased-data channel; any remaining zero-syndrome logical Pauli is absorbed into the logical amplitude pair instead of being silently erased. Abstract logical 2×2 unitaries act on that pair and refuse unresolved nonzero syndromes. This is a deliberately constrained syndrome-sector representation, not a simulator of arbitrary state, noise, syndrome superpositions or physical operations.

When an actual physical MPS output is wanted, direct tensor construction uses parity and current block bit as virtual indices, yielding at most bond four. The first and last blocks only need bond two internally. The materialization does not run or approximate a series of physical gate operations. It constructs the same amplitude tensor analytically, and the existing generic MPS backend can resume general permitted operations on that tensor. There is no implicit recompaction after an arbitrary physical gate.

## Reproducible matched comparison

For preparation, compare the previously used star-routed encoder to a stronger chain-routed encoder (same output) and direct construction. Nine distinct normalized complex inputs are checked by phase-sensitive MPS overlap, not just output probabilities. Star and chain encode with actual one/two-qubit gates and routed SWAPs. We compare time to **materialized 64-qubit MPS output**, not compact-state setup against an unrelated full output.

For a separate trajectory, use identical 24 rounds of seeded Pauli injection, ideal syndrome and recovery. The independently implemented reference applies actual physical Pauli operators, computes all 63 product-observable syndromes from MPS tensors, reconstructs the correction independently with exact rational parity probabilities, and applies correction gates. The code-aware path uses masks and logical amplitude updates. Two inserted syndrome-invisible logical witnesses must affect the state in both paths. After each round the complete MPS overlaps agree; comparison/diagnostic materialization is excluded from both timing arms. End-to-end timing includes preparation and final physical MPS materialization in each arm. The same deterministic panel is repeated three times to estimate run-to-run CPU timing variation (not independent scientific cases).

A separate 256-abstract-logical-gate H/S/T/X/Z trajectory is checked against an independent explicit complex two-amplitude reference and final separately routed physical-state preparation. No timing advantage for native logical hardware gates is claimed.

**Measured CPU timing (ratio of medians over three repeated runs, same single-thread environment):**

| Matched operation | Chain-routed generic MPS | Code-aware route | Speedup |
|---|---:|---:|---:|
| Materialized 64-qubit encoding | 315.686 ms | 0.351 ms | 898.17× |
| 24 ideal QEC rounds, setup and final physical MPS included | 11.716 s | 3.364 ms | 3,482.28× |

Preparation speedup per repeated trial ranged from 823.61× to 1,001.32×; trajectory speedup ranged from 3,353.06× to 3,529.41×. Max phase-sensitive overlap error in the preparation and recovery comparisons was 5.05e-14 against the chain MPS reference. Compare these numbers only within the tested restricted workload. Per-round diagnostics were not counted as production operations.

**Coefficient storage** (phase-bearing state): previous star 1,744 complex coefficients (27,904 bytes); chain 1,584 (25,344 bytes); direct MPS 1,424 (22,784 bytes). During ideal code-sector evolution there are two complex amplitudes (32 bytes), two packed 64-bit masks (16 bytes), and sign (one byte if packed), plus code definition and Python objects. This is **792× fewer complex state coefficients than the chain reference**, not a 792× process RSS measurement. Generic physical output remains available. The dense-output budget remains unchanged and prevents a 64-qubit statevector allocation.

## Reproduction and limitations

Run with the same Python/NumPy, CPU threads, and existing MPS backend:

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python benchmarks/qec_code_sector_benchmark.py --out /tmp/qec-code-sector-benchmark.json --repeats 3
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_qec_code_sector.py
```

The [numerical receipt](../benchmarks/qec-code-sector-benchmark.json) records every matched timing, error, and resource count. Speedup is relative to the tested existing generic MPS route, not other optimized stabilizer/QEC engines. In particular, mask-level ideal error correction is a classical algorithm. This benchmark is no evidence of physical quantum acceleration, arbitrary 64-qubit simulation, noisy fault-tolerant logical gadget speed, or an optimized hardware extraction schedule.
