# Lockstep batched recovery with native X and Z decoders

Research-only extension of the six-site 64-data/12-logical simulator. The
selected eight-site attachment mask 137441055771 (sites 0,1,3,4,10,12,21,37)
has a certified ideal independent data-channel upper bound
3.3956913923568654e-11, strictly below the six-site lower bound
3.4033872655009414e-11 (about 0.226% lower). The search is a **bounded
adaptive search**, not exhaustive over all higher-order attachments.
Physical X distance is 11, and weight-five errors can be recovered; explicit
weight-five/weight-six indistinguishable errors are checked. The selected
code's exact Z weight≤4 full logical quotient losing mass is 334,540 units.
No real noisy syndrome extraction or hardware threshold claim.

## Exact batch execution

`BatchedCSSSector` represents up to 1,024 independent states in lockstep.
The eight active logical sites in the trained character model cost 256
complex128 coefficients per row (4 KiB rather than 64 KiB for 12 dense
logical sites). Inactive logical factors are explicit computational basis
bits; physical and logical Pauli signs and parity checks are packed. The
method validates unitary batches and measured syndrome vectors, performs
both native representative lookups in batch, checks returned syndromes,
and updates the correct active logical phase/permutation and fixed logical
bits. A gate touching an inactive site is rejected rather than silently
truncated; use the existing scalar factorized simulator for promotion.
An invalid recovery row makes the entire batch abstain with no partial state
mutation. No result from another row can leak into an independent state.

The native ZML32 shared library encodes a representative of weight≤4 by
four six-bit physical indices and length in uint32. All 524,288 entries
(including missing-syndrome flags) match the previous Python uint64 table
on both the six- and eight-site masks. Exact weights aggregate by full
logical character and retain the same deterministic tie/representative.
This reduces retained Z table from 4,194,304 to 2,097,152 bytes. Native
setup on the selected mask is about 32.76 ms versus 508.04 ms in the
local integration run (~15.5x); these numbers vary. The independent
six-site benchmark separately reports ~13.95x setup, and discloses
that the already-vectorized Python table is faster for warm Z-only
queries. Native Z is a setup and storage gain, not a blanket warm-query win.

## Actual trained-model workload

Four arms use the same trained checkpoint, fixed test contexts, same
physical X/Z faults, same checked representatives, and ideal syndrome
recovery. Shared setup and gate plan construction excluded; per-state
setup, operations and returned arrays included. Each arm ran three
cyclic-order trials on 32 held-out contexts, 38 abstract gates/context.
The dense scalar Python arm uses the original exact packed Python decoder,
the factorized scalar native arm uses both native decoders, and two
batched arms use native X with either native Z or the original vectorized
Python Z table.

| Eight-site workload | Native batch vs dense/Python | Native batch vs native scalar |
|---|---:|---:|
| Clean | 18.71x | 13.00x |
| X weight1 and Z weight3 | 8.97x | 3.98x |
| X weight5 and Z weight3 | 14.59x | 4.42x |

Every matched final logical state agrees exactly in retained runs, and
argmax predictions match 32/32 contexts in each panel. Maximum probability
error vs independent unencoded statevector inference is 2.22e-16.
The two native decoders' representatives agree with the Python reference
on every planned measured syndrome. Native Z versus strong Python vector
Z in the batch has small negative timing effects on these retained trials
(heavy native/Python-vector ratio ~0.895x), so callers can choose the larger
Python table for latency or native Z's lower setup/retained storage.
No whole-process RSS reduction is claimed. The 16x logical coefficient
storage reduction is per state; batches store multiple independent states.

Results are model-specific local CPU times, not arbitrary 64-qubit
speedup, not LLM-quality superiority, not physical gate noise or actual
fault-tolerant logical gadget execution. Both new components are opt-in;
prior binaries, default simulator behavior and frozen receipts are unchanged.

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -p test_batched_css_sector.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python benchmarks/batched_native_css_model.py --target-mask 137441055771 --out /tmp/extended-batch.json
```

Exact selected upstream receipt: [APEDP b4b9979](https://github.com/psalmprax/science/blob/b4b99799807ca950e9ec8c6dc0346f1228f1fecb/benchmarks/qec_duel/geometry/qec64-parity-next.json), SHA-256 `65f8909d137e18f525466bb109cb188823531cab1f7c594638ac5d4e77c539ad`, retained as identical bytes in `benchmarks/data/qec64-parity-next.json`.
