# Recursive mathematical discovery: December 24, 2026

## Scope and separation of evidence

An opt-in four-repository research route combines finite symbolic search
(SCIENTIA-X), execution (AXIOM-GTC), bounded cost learning (AXIOM-LOOP),
and structurally separate verification (MAG-GRAV). It is not a new
general-purpose theorem prover, not autonomous unrestricted compiler
self-modification, and not a production replacement for the existing runtime.
All timing numbers below are local measurements or explicitly archival records.

## Ramanujan-inspired series pilot

Infer support and periodic coefficients of the reciprocal of an input series.
The input is 129 exact partition counts, from degree 0 through degree 128.
Search one to four interleaved quadratic support sequences with bounded
coefficient periods. Inferred sequences start at 1 and 2, initial spacings
4 and 5, with a second difference of 3 and alternating coefficients -1, +1.
This rediscovers the Euler pentagonal-number recurrence. A separate integer
polynomial multiplication checks the actual Euler product through degree
4096: all 4097 terms agree. Three matched timing pairs give a median
674.08 ms baseline and 23.74 ms recurrence evaluation (28.40x). Proof
cost 670.06 ms is separate, as is initial discovery. This speedup is on
partition computation only, not a projection/kernel benchmark. The observed
congruences p(5n+4), p(7n+5), p(11n+6) modulo 5, 7, 11 respectively were
found by scanning candidate residues and checked for 819, 585, 372 terms.
These are known identities and bounded checks, not novel theorems.

## Causal whole-model compiler

Four stages: reference per-prompt path, prefix hash-consing, final-layer
query liveness, finite signed bilinear circuit synthesis. Synthesis finds a
known three-product complex rotation, within the searched grammar, which
is exact over real/rational arithmetic but can change floating point rounding.
The checker reconstructs causal paths, verifies leaf/readout liveness and
checks the four basis coefficients of the bilinear identity independently.
A separate small dense batch oracle covers all four execution routes with
duplicate prompts and different prefix patterns.

The generated full-MHA transformer has 32 layers, width 4096, 32 heads,
MLP width 11008, vocab 32000, and 6,738,415,616 parameters. Fixed-seed
dense synthetic matrices are materialized one layer at a time (FP32),
not trained or downloaded. All layers and vocabulary projection execute;
only last-token logits are observable. CPU AMD EPYC 9V74, NumPy with
three BLAS threads, no GPU. Three batches of four length-16 prompts share
12 tokens (64 -> 28 distinct causal positions).

| Batch | Dense compute s | Common compute s | Speedup | Byte-exact logits |
|---|---:|---:|---:|---|
| 0 | 10.110 | 6.533 | 1.548x | yes |
| 1 | 9.807 | 6.197 | 1.583x | yes |
| 2 | 9.244 | 5.831 | 1.585x | yes |
| No-overlap negative control | 9.639 | 9.543 | 1.010x | yes |

These layer/head compute times exclude weight generation, graph setup and
other overhead. In two separate complete executions (AB/BA order) with
two additional fixed batches, baseline wall time 29.582 / 29.602 seconds
versus common 25.444 / 26.449 seconds, median paired wall speedup 1.141x,
including weight generation and execution. Both matched byte-for-byte.
These timings are local and not a general LLM throughput figure.
Peak report RSS for the four-variant run was about 879 MiB; this does not
represent normal checkpoint loading or deployment memory.

The recursive admission policy requires byte equality to reference and
at least 3% faster than the currently selected route on **every** one of
three distinct matched batches. Only common-prefix compilation is
promoted. Final liveness is mathematically valid but fails latency
consistency; synthesized rotation also fails byte-exactness (max errors
1.45e-6 to 1.79e-6). No-overlap control is deliberately not promoted.
A local standard Llama Safetensors adapter exists, but real pretrained
checkpoint loading, GQA, long contexts and generation-quality tests are
not established by this generated experiment.

## Transfer across runner capabilities

Replayed archived jobs from five distinct GitHub worker IDs with the same
benchmark blob, two AMX-enabled and three not enabled; twelve shapes
per worker. Source-only ranking nominates two incorrect INT8 routes on
one target (max errors .2641, .2714, limit .03); target replay vetoes both.
The amended comparison gives both deterministic source lookup and learned
width-dependent residual correction the identical three target calibration
shapes (m=4); nine other shapes per target remain held out from fitting.
All five target evaluations meet the numerical limit, with aggregate
learned-vs-lookup ratios 1.000, 1.204, 1.000, 1.050, 1.000. Two win and
three tie. This is retrospective, with target-calibration cost unamortized,
not proof of consistent learned superiority or physical cross-architecture
transfer. Distinct worker IDs and AMX capability do not establish device
identity. Benchmark archive provenance is in cpu_profiles.json.

An older real Pythia-2.8B benchmark, job 155234247787, run 50324078410,
is included separately in prior_pretrained.json; it did not test this
new compiler. In that older test, dense prefill and decode beat the
INT8 route and the latter preserved only 91.67% top-1 predictions.

## Independent GPU certification

The existing resident INT8 projection comparison now has two disjoint
24-input counterbalanced held-out replicas (each preceded by equally
budgeted raw/Triton calibration). Separate verifier recomputes integer
matrix products with power-of-two scales, compares output hashes and
replays timing decisions. Both replicas must select the same raw route per
shape and beat both fixed baselines under the paired criteria. Device
identity/clock attestation is not provided. The current environment
cannot execute CUDA, and the actual GPU receipt is unavailable (missing
torch); no GPU speedup is claimed. No evidence of a physical levitation
effect arises from using MAG-GRAV's verification infrastructure.

## Reproduce

From sibling repository checkouts at the recorded revisions:
```bash
export PYTHONPATH="$PWD/non-neural-program-search/src:$PWD/axiom-loop:$PWD/mag-grav:$PWD/axiom-gtc/src"
python axiom-gtc/benchmarks/bench_series_discovery.py evidence/series.json
python axiom-gtc/benchmarks/bench_recursive_graph.py evidence --suite
python axiom-gtc/benchmarks/bench_graph_end_to_end.py evidence/end_to_end.json
python axiom-gtc/benchmarks/bench_projection_backends.py --certify > evidence/gpu.json
python axiom-gtc/benchmarks/replay_frontier.py evidence --output evidence/replay.json
```
Create evidence/ before running these commands. The last command also requires
the archived CPU profiles and recorded transfer analysis supplied in the
evidence pack. For a compatible local checkpoint use --checkpoint DIRECTORY
and --token-batch FILE with the recursive graph benchmark. Full checkpoint
experiments require safetensors and torch. No automatic network fetch.

## Next gates

- Extend exact synthesis beyond signed two-input bilinear and sparse series
  grammars, with independently checkable proof artifacts and negative cases.
- Prospectively replicate cost learning vs matched deterministic baselines,
  accounting for calibration and rejected routes, on separately identified devices.
- Validate a real pretrained full-MHA checkpoint against independent framework
  logits, NLL and throughput, then broaden model and workload coverage.
- Run the GPU test on supported physical hardware; do not certify from CPU.
- Establish explicit out-of-sample promotion suites for recursive compiler
  candidates; retain deterministic fallback and rejection receipts.

## Dependency pin and validation

This experiment uses the following companion revisions:

- `psalmprax/non-neural-program-search`: `37ca09b612af57d0da3ce90b28758e8bbae96e7d`
- `psalmprax/axiom-loop`: `03f27c13f338cc91bf069b1d73e6ebb9a69ce872`
- `psalmprax/mag-grav`: `8eaea0fb2dc2bd384165b5b573c3fa7797ec48d1`

Local validation: 60 GTC tests (57 passed, 3 GPU skips); 23 targeted
cross-repository tests passed; all changed Python modules compile. Receipt
replay passed. This is not a claim that remote CI passed.

