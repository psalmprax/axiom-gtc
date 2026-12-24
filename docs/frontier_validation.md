# Cold-start routing, exact integer dynamics and pretrained model validation

## Mathematical coverage

SCIENTIA-X fits integer-valued polynomial coordinates to observed states using forward differences. MAG-GRAV evaluates the proposed coordinates independently with rational arithmetic. For transition F and fitted trajectory P, the checker computes the degree bound of each coordinate of P(n+1)-F(P(n)), verifies a sufficient number of exact rational evaluations and checks P(0). Induction then certifies the specified trajectory for every nonnegative integer index. Six fixtures cover two nonlinear polynomial maps and three initial states. Each matched 1,000 explicit transitions. An altered transition was rejected. Coverage is confined to trajectories in the fitted polynomial family and to the specified initial conditions.

## Setup and routing

The finite-field verifier has an int64 implementation with a checked field and dimension bound. For dimension up to 128, the maximum unreduced dot product is 128*(1000003-1)^2. The pure Python oracle is retained. The complete receipts matched for both numerical implementations.

| Verification fixture | Python median | NumPy median |
|---|---:|---:|
| 120 states, order 9 | 137.92 ms | 3.57 ms |
| 100 states, full order | 168.52 ms | 3.95 ms |

A 32-observation probe proposes an order before cache construction. A failed proof selects the dense cache. Five alternating comparisons on the earlier 120-state fixture measured the whole workload, including the probe, verification, cache preparation and execution of distinct distant indices.

| Queries | Dense cache | Certified compact cache |
|---:|---:|---:|
| 1 | 59.62 ms | 5.41 ms |
| 3 | 62.83 ms | 5.54 ms |
| 32 | 67.76 ms | 6.77 ms |
| 473 | 138.71 ms | 17.59 ms |

The setup-aware learned router used six calibration and six separate evaluation systems. Each system received 1, 16 and 256 queries in separate cold workloads. Each route ran three times per workload in shuffled order. Calibration consumed 21.25 seconds of cumulative timed work. The ratio of dense-cache to learned total held-out latency was 1.501. The heuristic-to-learned ratio was 0.974 and the certified-route-to-learned ratio was 0.954. The learned route missed the 3% per-system promotion criterion. Training time is reported separately. Timings are local observations on one AMD EPYC 9V74 CPU.

## Pretrained checkpoint integration

The legacy llama2.c FP32 loader supports tied embeddings and grouped KV heads, converting adjacent rotary pairs to the existing half-split convention. The Safetensors adapter also supports grouped KV and tied embeddings. The TinyStories checkpoint contains 260,032 trainable parameters. For its group of prose prompts the upstream tokenizer and C inference program produced all reference logits. There were 64 scored target occurrences, including shared prefixes, so these occurrences are correlated. Maximum shared-prefix logit difference was 0.00002212 and maximum next-token loss difference was 0.00000628. All top predictions matched. The aggregate dense-to-shared wall-time ratio within GTC was 1.61, with the checkpoint already loaded. A converted Safetensors copy also passed comparison with Hugging Face Llama on two token batches.

A second implementation packs the verified prefix graph into a four-dimensional additive attention mask and supplies explicit position IDs to Transformers eager attention. The benchmark compares packed with conventional batched inference using the same Pythia-70M weights. It includes mask creation in packed time, uses three CPU threads, four timed observations following one warmup, and checks 48 next-token occurrences across 12 batches. Both precisions matched all top predictions. The preset 0.001 logit and per-token loss thresholds admitted all FP64 batches (worst logit difference 0.00099957). FP32 passed six batches and reached a worst logit difference of 0.005005. Neither checkpoint trial establishes corpus-wide quality, long-context performance or billion-parameter throughput.

## Processor transfer and physical GPU evidence

The architecture-transfer workflow loads the recorded x86 calibration rows, refits the source model, measures its chosen routes directly on ARM64, and checks source fingerprints and exact query output hashes. Results go to the arm64-transfer workflow artifact when the runner completes. The CUDA job uses a provisioned runner selected by the repository variable AXIOM_GPU_RUNNER. The projection benchmark uses two independent processes, disjoint fixtures, a matching host and PCI device, and a separate verifier for projections, schedules and latency statistics. Old protocol receipts remain replayable. This workspace reported zero CUDA devices. The raw local probe records the CPU Torch build and missing CuPy dependency.

## Reproduction

Use the GTC checkout and companion stages at these revisions:

- SCIENTIA-X 6b7d599667beb1ba03810b80f17701fba910a253
- MAG-GRAV 64188319240c679483e9e867f97016e9786573a6
- AXIOM-LOOP 646aab6ddba55db8b5d8f35886c7477fbc414ec1

Set PYTHONPATH to the GTC and SCIENTIA-X src directories and the MAG-GRAV and AXIOM-LOOP roots. Use NumPy 2.3.5. The Hugging Face measurements used CPU Torch 2.10.0 and Transformers 4.57.1. Use a fresh output directory for each run.

```bash
python benchmarks/bench_integer_trajectory.py /tmp/integer.json
OPENBLAS_NUM_THREADS=1 python benchmarks/bench_cold_routes.py /tmp/cold.json
OPENBLAS_NUM_THREADS=1 python benchmarks/bench_stage_amortization.py /tmp/setup.json
python benchmarks/bench_stories_reference.py stories260K.bin tok512.bin run.c /tmp/stories.json
python benchmarks/validate_stories_hf.py stories260K.bin /tmp/stories-hf.json
python benchmarks/bench_hf_prefix.py /path/to/pythia-70m /tmp/pythia.json --precision float64
python benchmarks/validate_local_llama.py /path/to/checkpoint batches.json /tmp/llama.json
python benchmarks/bench_projection_backends.py --certify > /tmp/gpu.json
```

The generic Llama input is a JSON list of rectangular batches, each row containing context IDs followed by a target token. The C benchmark requires a C compiler and checks all three input hashes before compilation. The pinned source is [karpathy/llama2.c run.c](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c). Weights and tokenizer were read from [the TinyStories mirror](https://github.com/Circuit-Digest/ESP32-Tiny-LLM/tree/2d909c6fc5567824efef6dae21ecf9770ec0c450). Pythia used revision a39f36b100fe8a5377810d56c3f4789b9c53ac42. Checkpoint hashes, timings, controls and route choices are recorded under benchmarks/results. Weights and third-party runtimes stay outside Git.
