# Learning INT8 prefill schedules

This is an opt-in experiment for the GTC byte transformer. The normal decoder is unchanged. For a known prompt the compiler shares one conversion of each packed weight vector across adjacent positions. Causal attention still sees only the prefix through that position. The decoder can continue with ordinary single-token steps.

## Run locally

Use Linux x86-64, Python 3.10 or later with NumPy, GCC, G++ and AVX2 with F16C and FMA. AVX-512F is optional. The CUDA projection experiment additionally needs CuPy and a CUDA device. Use trusted checkouts of these revisions alongside this repository.

| Project | Revision | Contribution |
| --- | --- | --- |
| [SCIENTIA-X](https://github.com/psalmprax/non-neural-program-search/commit/4539ea5cbd2de29eedd9c10f3b6b61b78512d01c) | 4539ea5 | Exact top-k partitions under additive integer prices |
| [AXIOM-LOOP](https://github.com/psalmprax/axiom-loop/commit/b379832b59e53e41f59c9b85a91dc5874d5d3dba) | b379832 | Online latency estimates, uncertainty and exploration |
| [MAG-GRAV](https://github.com/psalmprax/mag-grav/commit/3295ef7ddce2f7d397110b4a2f6b4ddd8bb93bc2) | 3295ef7 | Three-way counterbalancing and decision replay |

From the AXIOM-GTC checkout, use an empty results directory for each independent run.

```bash
export PYTHONPATH="$PWD/src:$PWD/../non-neural-program-search/src:$PWD/../axiom-loop:$PWD/../mag-grav"
python -m unittest discover -s tests -p 'test_*tile*.py'
python benchmarks/bench_tile_study.py ./study
python benchmarks/replay_tile_study.py ./study
python benchmarks/validate_tile_dispatch.py ./study > frozen.json
python benchmarks/audit_tile_dispatch.py ./study frozen.json --withdraw
python benchmarks/bench_tile_cuda.py
```

The timing replay needs the four source checkouts and NumPy. Native validation additionally requires the same hardware identity, compiled library and packed weights as the study. A CUDA exit code of 2 means the device or dependency is unavailable. A failed correctness check is an error.

## Use the runtime

```python
from axiom_gtc.native_byte import NativeDecoder
from axiom_gtc.tile_prefill import Prefill
from axiom_gtc.tile_study import dispatch, study

# weights is a validated GTC byte-decoder checkpoint.
decoder = NativeDecoder(weights, packed=True, blocked=True, int8=True)
session = Prefill(decoder)
# Supply 8 distinct calibration byte strings and 24 separate validation byte
# strings of the same length. Each new generation needs fresh examples.
report = study(session, calibration, validation, "measurements")
run = dispatch(session, len(calibration[0]), "measurements")
logits = run(prompt)
# If there is context remaining, decoder.step(next_byte) continues normally.
```

Only format 4 is supported. Tuning accepts lengths 8 through 256 within the model context. One session owns one mutable cache. Use an empty, dedicated session to tune, and a single writer per workload. The raw Prefill object accepts a tuple of tile sizes that must exactly cover a byte string. It also supports nonzero starting positions. The learned dispatcher uses the singleton schedule for a prefix already in cache, a different length or a missing measurement. Invalid history raises before dispatch. Recreate a dispatcher after new measurements or a withdrawal. The running callable keeps its original decision.

## Search and evaluation

* GTC generates 22 projection functions for tile sizes 2 through 12 on AVX2 and AVX-512. A singleton uses the original native forward function with the host's default ISA. Both the reference and the candidate have one Python-to-C call. The same attention order and packed model are used throughout. The scratch buffer contains 8 × maximum tile × width + context FP32 elements in addition to the decoder's existing buffers.
* The learner observes log time relative to the singleton path. It explores different dominant tile sizes and asks the discrete planner for up to 24 cheap alternatives under its current cost estimates. Search covers a bounded subset of nonincreasing partitions. The additive surrogate has no guarantee about real hardware performance.
* Each generation tests eight schedules, including the fixed six-token control. A seven-token suffix in the control becomes 4+3. Every measurement must match both logits and the complete cache from independent calls to NativeDecoder.step. The challenger is nominated on eight calibration prompts before the 24 evaluation prompts are measured.
* Each block of six evaluation prompts uses all six method orders. A win requires a median paired ratio of at least 1.03, no increase in nearest-rank p95 and a one-sided sign-test tail at most 0.05/3. These are engineering thresholds. Noise, dependence between trials and multiple workloads limit statistical interpretation. The challenger must clear both comparisons twice consecutively on fresh inputs. Otherwise a passing fixed control can be selected. If neither qualifies, the reference is retained.
* Cache lookup binds the machine, software environment, binary, packed model, dimensions, vector width, maximum tile and prompt length. Eight generations are retained. The most recent two contribute reduced-weight priors. Timings are local observations. Checksums guard against accidental changes and provide no external authentication. Stored schedules are data and cannot supply compiler source.
* Independent post-selection measurements compare the frozen callable with the original schedule on 24 further prompts. A slow median or worse p95 can withdraw a nontrivial schedule for that history. Withdrawals leave the original evidence intact. This is a batch audit rather than continuous production monitoring.

## Measured scope on 24 December 2026

One AMD EPYC 9V74 CPU, GCC 14.2, Python 3.12.16 and NumPy 2.3.5. Both vector widths ran on this same machine. Models were trained for 400 steps with seed 815 and a 48-byte context. The two benchmark repeats reuse the same data and weights. Some local tests overlapped part of the first repeat. The second repeat ran separately and supplied the frozen routes. Each repeat covers two widths, two vector widths, three lengths and two generations. Across 48 decisions the fixed schedule passed 37 times and the reference was retained 11 times. No learned challenger qualified. The evidence supports weight reuse and conditional routing. The learner did not establish superiority over the six-token control.

| Frozen second-run dispatch | Paired measurements | Median reference time / dispatch time | Faster |
| --- | ---: | ---: | ---: |
| Width 64, two layers | 144 | 1.149× | 107 |
| Width 256, four layers | 144 | 1.631× | 142 |

Each group includes fallbacks. These measurements include Python dispatch and native execution but exclude training, compilation, packing and tuning. The same 24 prompts per length are reused across widths and vector modes. The audit flagged the width-64 AVX2 48-byte route. Its nearest-rank p95 rose from 455,369 to 485,235 ns. The reported numbers precede withdrawal. The second repeat spent about 84 ms and 653 ms respectively on median candidate search per workload, excluding validation. Library compilation took about 2.1 s. The work is useful only when amortized over enough similar requests.

The CUDA benchmark is a separate resident INT8 projection using transposed weights, FP32 inputs and per-output scales. It compares 15 tile and block configurations using CUDA events and exactly representable numerical fixtures. The host test checks the scalar index and accumulation body. Device compilation, performance, data transfer, integrated GPU prefill and comparisons to optimized vendor libraries remain unverified. These experiments imply no acceleration for unknown future tokens, large language models or other machines.
