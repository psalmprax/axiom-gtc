# Shared prefixes and layout transfer

These experiments extend the [six-token INT8 prefill control](learning_prefill.md). They are opt-in. The existing single-token decoder remains the reference for correctness.

## What to use

For a batch of known prompts with a common beginning, call the batch API with the automatic switch. It first estimates the number of distinct causal token positions. When at least 25% of positions can be avoided, it sorts the prompts, reuses the preceding prompt's common prefix and computes only the suffix. Otherwise it processes the prompts individually. This threshold is an engineering choice. Sorting and planning still have a cost when little can be shared.

```python
from axiom_gtc.native_byte import NativeDecoder
from axiom_gtc.tile_prefill import Prefill
from axiom_gtc.layout_prefill import batch

# weights is a validated GTC byte-transformer checkpoint.
decoder = NativeDecoder(weights, packed=True, blocked=True, int8=True)
session = Prefill(decoder, maximum=6)
outputs, evaluated_positions = batch(session, prompts, share="auto")
```

Use a dedicated empty session and nonempty byte strings within its context. The API returns independent FP32 logits arrays in the original order, including for duplicate and nested prompts. It clears the cache after the call. Use a single request's Prefill interface when continuation state is needed. The output list costs 1024 bytes per original position plus array overhead. Keep batch sizes within the caller's memory budget. The search interface accepts up to 4096 prompts and 1,048,576 positions. The exact prefix optimization assumes deterministic causal evaluation under a single fixed model, position convention and initial state.

Each distinct prefix needs one evaluation under this computational model. Lexicographic order places all descendants next to one another. Each transition can therefore rewind the cache to the longest common prefix. SCIENTIA-X validates the count with a separate trie and replays every rewind. This minimizes evaluated positions. Latency can favor recomputation, especially for short overlaps.

## Compiler experiments

The additional microkernel family varies packed INT8, preconverted FP16 and FP32 coefficient storage, two register blocking choices, and optional fusion of the residual addition into the output and down projections. The generator keeps raw integer coefficients exact until row scaling. The residual sees the rounded product in the original order. Existing attention and normalization code is reused. A singleton still calls the standard decoder's native forward operation.

LayoutPrefill accepts a tuple of coefficient bytes, full-stripe flag and residual-fusion flag. The last two coordinates are integer 0 or 1. Its optional budget argument limits extra retained weight bytes per instance and defaults to zero. The decoder keeps its source weights. The largest measured expanded copy was 8,680,448 bytes. This cap excludes compiler memory, temporary arrays, workspace and additional candidate instances during calibration. Retaining several candidates simultaneously increases total memory. Changing the native library also changes its binary fingerprint, so the previous study's cache is intentionally ineligible for this build.

## Reproduce

Use the CPU prerequisites in the [prefill guide](learning_prefill.md). The transfer experiment compares AVX2 and AVX-512 on one machine and requires both. Install the sibling checkouts at the following revisions.

| Repository | Revision | Contribution |
| --- | --- | --- |
| [SCIENTIA-X](https://github.com/psalmprax/non-neural-program-search/commit/57c7610353a3b5ea2966941afa3fc4a48286317c) | 57c7610 | Prefix planning and independent minimum-count check |
| [AXIOM-LOOP](https://github.com/psalmprax/axiom-loop/commit/a7e1dbf8bb99b49dfcf9137e8442cd4564b97dae) | a7e1dbf | Neural layout ranking using a disjoint source profile |
| [MAG-GRAV](https://github.com/psalmprax/mag-grav/commit/6d2b4d01215a821ed5eb69b63f47e27464f067d2) | 6d2b4d0 | Four-way comparison and replay of the five planned contrasts |

From the AXIOM-GTC checkout, use a fresh experiment directory.

```bash
export PYTHONPATH="$PWD/src:$PWD/../non-neural-program-search/src:$PWD/../axiom-loop:$PWD/../mag-grav"
mkdir layout-run
python -m unittest discover -s tests -p 'test_layout_prefill.py'
python benchmarks/bench_layout_transfer.py layout-run/study.json
python benchmarks/validate_prefix_switch.py layout-run/validation.json
python benchmarks/replay_layout_transfer.py layout-run
python benchmarks/bench_projection_backends.py
```

The replay command can run on the supplied study and validation JSON files. It retrains the ranker on recorded measurements, recomputes shortlists, verifies fixture identities and position counts, and recomputes the timing decisions. It does not rerun native arithmetic. Use fresh native runs to check numerical agreement on another host.

## Results and limitations

Measured on one AMD EPYC 9V74 CPU with GCC 14.2, Python 3.12.16 and NumPy 2.3.5. Compilation of the two libraries took 7.89 seconds in this run. Training, packing and compilation are excluded from steady-state measurements.

**Transfer.** Seed 816 was used to train three small models for 240 steps. For each of 24 combinations of width, length and vector mode, we measured all 12 layouts. A one-hidden-layer regressor trained on the opposite mode's timing profile nominated three alternatives from the 11 noncontrol layouts. The shortlist contained the fastest alternative in 21 cases. The median ratio of expected random three-probe cost to shortlist cost was 1.082. A simpler shortlist ranked by mean source-relative cost tied the neural shortlist in 18 cases, with a median cost ratio of 1.0. This is a retrospective shortlist comparison. All target layouts were measured to score regret. There is no demonstrated training-cost advantage or transfer between physical machines.

**Attribution.** Four arms isolate storage and fusion changes, prefix reuse, both together, and the original six-token prefill. Every arm must match the original step API. All 24 method orders are used once per study. A gain requires a median ratio of at least 1.03, no increase in nearest-rank p95 and a one-sided sign-test tail at most 0.05/5 within that study. The combined arm must also beat both separate changes. On four studies with shared prefixes, reuse alone passed. In the four unrelated-prompt studies the original schedule was retained. These experimental choices are recorded separately from deployment.

**Fresh validation.** Seed 817, another document and AVX-512 were used to measure the automatic switch against the six-token baseline. Each batch contains four 48-byte prompts with the specified common beginning. Twelve matched batches per row and model were measured with balanced call order. Both models saw the same batches. Timing includes planning, copying, cache management and all logits. All outputs matched the step reference.

| Common bytes | Positions evaluated out of 192 | Width 64 | Width 256 |
| ---: | ---: | ---: | ---: |
| 0 | 192 | 1.042× | 1.026× |
| 8 | 192 | 0.944× | 0.971× |
| 16 | 144 | 1.130× | 1.275× |
| 24 | 120 | 1.335× | 1.486× |
| 32 | 96 | 1.629× | 1.681× |
| 40 | 72 | 2.091× | 2.369× |

These are medians of paired reference time divided by candidate time. The overlap distribution was constructed. No speed claim is made for unknown future tokens, arbitrary deployment workloads or large language models.

**GPU.** The optional benchmark compares GTC's CuPy RawKernel with Triton and a vendor-backed PyTorch FP32 matrix multiplication. It uses 12 configurations per generated family, eight calibration inputs, 24 held-out inputs and 20 launches per event interval. The preexpanded vendor path requires additional storage. Fixture inputs use exactly representable coefficients and scales. This is a resident projection comparison with no transfer or expansion cost in the timed interval. Exit code 2 reports missing dependencies or hardware. Device compilation and performance were unavailable in this run.
