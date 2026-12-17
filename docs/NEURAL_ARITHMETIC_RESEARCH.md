# Neural arithmetic research roadmap

Initial milestone, not a neural network framework. Exact mathematical
integer convolution and neural network cross-correlation have related
sum-of-products structure, but input domains, overflow, numerical
precision, batching, memory layout, GPU and training constraints differ.

## Finite CPU pilot

Optional NumPy sparse-tap prototype, one-dimensional full linear
convolution, dense int64 input/output and <=256 nonzero kernel taps,
strict bound max|x|*sum|w| <= 2^63-1. It skips zero kernel taps with
vectorized shifts; this is a conventional sparse algorithm, not an
AXIOM-GTC native neural kernel or novel convolution theorem. It
provides a simple correctness and performance baseline for future
mathematical representation discovery. 100 seeded small tests matched
NumPy direct convolution, plus six benchmark cases verified.

Local shared CPU, NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.10.0+cpu,
single requested library thread, seven rotated median calls per case,
same prepared int64 inputs, output allocation/validation included.
SciPy direct exact int64 on these bounded inputs; SciPy FFT is rounded
floating-point output, checked for these instances only. PyTorch uses
float64 CPU conv1d with reversed kernel and full padding to match
linear convolution, includes conversions; not optimized quantized
inference or GPU. [Raw timing](neural-convolution-isolated.csv).
4096 signal/255 kernel/8 taps: 72.587 us vs SciPy direct 700.163 us
and rounded FFT 298.350 us (4.11x vs fastest tested baseline).
65536/1023/16: 708.035 us vs rounded FFT 2248.589 us (3.176x).
Dense 4096/255: 826.380 us vs 224.141 us fastest baseline (0.271x).
Do not claim universal convolution superiority. No real model,
CNN layer or end-to-end inference measurements.

## Acceptance gates

1. Native exact structured and dense baselines for batched 1D/2D/3D
   cross-correlation with stride, padding, dilation, groups and layouts.
   Compare optimized SciPy/NumPy, PyTorch/TensorFlow and vendor kernels.
2. Quantized INT8/INT4, accumulator/scale/zero-point semantics, exact
   weight structure detection, sparse and factorized alternatives,
   transformer linear layers and attention. Use representative real
   trained weights; include discovery/preprocessing and storage cost.
3. Distinguish lossless representation from approximate compression,
   check reference outputs and task accuracy, use holdout models.
4. CPU/GPU inference latency/throughput and model bytes, peak memory,
   energy with dedicated hardware; matched dtype and output semantics,
   optimized baselines and warm/cold timing. Training/backpropagation
   is a separate workstream; no claim of faster learning.

## Native CPU neural pilot (2026-12-17)

Native optional C ABI supports exact int8 cross-correlation in one, two
or three spatial dimensions (NCHW-style, groups, stride, symmetric
padding, dilation; padding denotes activation zero point), sparse
nonzero tap loops with clipped ranges, int64 outputs. Linear INT4
uses signed packed nibbles, one decoded weight row per output neuron,
int32 raw dot and int64 zero-point correction. INT8 linear uses
singleton spatial convolution. Logical 10M element and 200M
multiply-add limits; native C ABI expects disjoint buffers.
No native GPU, biases/scales or gradients in the C kernels.

Local strict C++17 isolated source build, NumPy/Torch single-thread
pilot: 120 randomized CNN cases, 80 packed INT4 cases, 24 attention
output/gradient checks, one trained model exact quantized comparison
(225 checks). Torch query-blocked attention is a separate differentiable
floating-point experiment; it does not accelerate the optimized SDPA
baseline and does not guarantee training memory savings since autograd
may retain all block intermediates. Torch CUDA unavailable locally.

The trained model is a 64-64-10 MLP on sklearn's digits dataset,
stratified 1347/450 train/test, seed 631, 40 epochs Adam. Float correct
437/450; quantized INT8 activations and INT4 weights correct 434/450,
442/450 prediction agreement. Native quantized outputs exactly match
NumPy integer reference with identical activation scales and biases.
Float32 weights 18944 B, zlib lossless 17707 B, INT4 weights 2368 B
(lossless relative to quantized values only); bias 296 B plus two
8-byte scales. No checkpoint format or model-size claim including
runtime overhead. Native full quantized batch 387.523 us vs NumPy
1694.115 us, not comparison to optimized quantized inference libraries.
Sparse native CNN timings vs Torch float64 including conversions:
1D 253.965 vs 666.456 us; 2D 147.688 vs 323.638; 3D 133.598 vs 345.561.
Dense controls: 3198.650 vs 652.885; 2323.656 vs 421.714;
2156.219 vs 382.486 us. Nine rotated medians, one sample per case.
Attention 1024 tokens 10352.588 vs 3426.697 us optimized SDPA.
Do not enable these experimental paths as general defaults.
No TensorFlow/GPU or real pretrained transformer result; no energy
counter. Full model throughput on controlled hardware remains open.

### Streaming tap refinement and stronger model comparison

The native convolution now validates the nonzero count and work limit
in a first scan, then streams nonzero weights directly into clipped
output regions. This removes the per-nonzero Tap vector. Six matched
old/new isolated cases, 13 randomized paired rounds, exact equality:
1D dense 2937.958 to 887.270 us (3.31x); 2D sparse 93.929 to 44.666
us; 3D cases near parity. No allocated tap metadata; not a measured
peak RSS reduction. [Raw timing](neural-native-streaming-isolated.csv).

[Reproduced final pilot](neural-trained-digits-isolated.jsonl) used
225 correctness checks, NumPy 2.3.5, sklearn 1.8.0, Torch 2.10.0+cpu.
Nine rotated full calls including allocation, validation and conversions.
Sparse CNN: 107.899/78.115/127.438 us vs Torch float64
652.103/414.602/374.132 us; dense native still slower. Digit model
accuracy unchanged from preceding pilot. Full quantized inference:
398.798 us for 450 inputs vs NumPy quantized reference 1669.004 us
(4.19x), but float32 Torch model 99.116 us (native quantized 4.02x
slower). Different precision/accuracy, no optimized quantized baseline.
Weight payload only: INT4 8x smaller than float32, zlib exact float
weight bytes 1.07x smaller. Float accuracy 97.11%, INT4/INT8 96.44%.
Batch throughput inferred from timed batch, not online serving.
Process peak RSS 384984 KiB includes training, PyTorch, NumPy and
inputs; not attributable to inference. Attention tiled 1024 token
11728.361 us vs SDPA 3266.922 us; peak tile scores 16x fewer than
naive dense scores but no proof of memory savings over fused SDPA.
The C++ neural backend has no backward kernel, native CUDA, SIMD
specialization or general framework graph integration.

Reproduce with GTC_NATIVE_LIBRARY set, PYTHONPATH=src:
python benchmarks/neural_trained_digits.py. Optional TensorFlow CPU
comparison and CUDA Torch attention harness in neural_frameworks.py;
CI job installs TensorFlow CPU 2.20.0 and verifies six grouped cases.
CUDA is not available on the local host; optional GPU harness uses
Torch CUDA, not a native AXIOM-GTC GPU backend. No energy estimate.

### TensorFlow CPU evidence

CI run [50012560220](https://github.com/psalmprax/axiom-gtc/actions/runs/50012560220),
feature head 2efc2eb, all seven jobs passed. Six grouped (groups=2)
float64 TensorFlow 2.20.0 vs native INT8 exact output cases matched.
Sparse native 1D/2D/3D medians 89.24/82.33/89.904 us vs
1563.272/1241.351/2304.188 us; dense also matched. The TF baseline
includes eager calls, dtype/layout conversions, two group calls,
concatenation and output conversion. It is not a compiled graph,
prepared-input or optimized quantized baseline. Peak RSS includes
the whole process and both frameworks. [Raw CI records](neural-tensorflow-ci.jsonl).
The first neural CI run failed Python 3.10 due to NumPy 2.3.5;
matrix now pins compatible NumPy 2.2.6. No GPU measurements.

### Exact repeated-row projections and native tied training

Int4Projection.prepare discovers exact duplicate quantized weight rows
and stores unique packed rows plus a uint32 gather map only if this
is smaller than the original packed payload. It accepts batched token
arrays and computes unique row outputs once, then gathers. Preparation
is excluded from warmed timings; no claim that real weights have ties.
The digits trained-model control had 64/64 and 10/10 unique rows:
no extra structural compression, retaining 2048 and 320 bytes.
This negative result is essential; INT4 quantization is the only major
weight payload reduction measured on that model.

TiedCPU computes FP64 forward and first-order backward directly in
native C++, summing output derivatives by the row map, then computing
input and shared-weight gradients. Optional Torch autograd bridge,
CPU only, no double backward. The alternative Torch device-native
linear+gather is GPU-capable when Torch CUDA is available. Training
tied weights is NOT equivalent to training independently parameterized
dense rows. Bias, optimizer and loss remain external. Standard
floating-point rounding applies.

320 local tests: 80 exact integer projection comparisons, 80
FP64 forward and 160 input/shared-weight gradient comparisons
against expanded Torch. [Five paired/triple-arm cases](tied-linear-isolated.jsonl),
nine randomized medians, prepared INT4 weights, full inference wrapper
or forward+backward including outputs, CPU only. Synthetic 128x512
input and 1024 outputs with 16 unique rows: packed weights 262144
to 8192 B including row IDs (32x), native ordinary INT4 7664.501
to 284.981 us (26.894x). Expanded tied-reference Torch FP64 training
18011.190 us, native tied 3058.724 us, factored Torch 1157.188 us.
Native is faster than expanding ties, but slower than the stronger
Torch factorization. Unknown/untied real weights are not assumed
compressible; the no-repetition control keeps the original payload.
No general transformer model, native GPU or end-to-end accelerated
training claim. Reproduce with benchmarks/tied_linear.py.

## Strong PyTorch comparator gate

Baseline 183692aee57754c7e39e4359a9be679fcd3e2b2c. Runtime CPU
dispatch for signed integer dot: scalar, AVX2 widening+madd, AVX512
VNNI with 128 bias and exact correction; per-lane accumulator bound
under 2^31 for up to 1M features. Existing INT4 uses selected dot;
INT8 linear uses native dot rather than singleton convolution.
PreparedLinear copies weights into 16-output/4-input tiles and
precomputes sums; VNNI computes up to four input rows and 16 output
channels together with vector correction and int64 publication.
Input width <=65536 ensures the raw biased and corrected accumulators
fit signed int32. Portable scalar tile fallback. Prepared INT4 expands
nibbles to int8 runtime weights; the runtime plan is NOT 4-bit storage
and setup time/memory must be charged for cold workloads. PreparedConv
lowers only <=64 patches at a time, ungrouped 1D/2D/3D, old grouped
sparse path remains. FP64 tied training AVX2/FMA with rounding changes
within tested tolerances; no general gradient implementation.
PreparedAttention groups identical keys and computes their mean values
and log multiplicity as additive attention bias. Mathematically exact
in real arithmetic for noncausal inference with no masks/dropout;
floating roundoff tolerance, no native CUDA or backward. Torch SDPA
still executes the compressed operator. Discovery can be expensive
and unique keys do not benefit. Use only on reusable eligible K/V.

[Raw local evidence](neural-pytorch-gate.jsonl), isolated strict GCC
C++17 builds normal and GTC_NEURAL_PORTABLE, one requested CPU thread,
nine randomized median calls per case, same output semantics per
comparison. 384 integer-dot checks, 480 prepared projection checks,
150 prepared CNN checks (old exact native reference), 180 tied FP64
comparisons and 64 attention SDPA comparisons = 1258 local executions.
Full repository CI separate. Local AMD EPYC 9V74, Torch 2.10.0+cpu.
No dedicated host/energy/GPU. Prepared projection comparison uses
packed INT4 source weights, expanded int8 runtime plan, vs PyTorch
prepared signed INT8 _int_mm with identical weight values and int64
output conversion. Single token 4096x1024: prior 4170.294 us, plan
157.542 us, Torch 714.094 us (4.53x vs Torch); plan preparation
9209.68 us, so cold calls lose. 32x4096x512: 565.694 vs 653.535 us.
Other four projection cases lose (including 128x512x1024:
558.334 vs 520.589 us). Dense CNN compares prepared FP32 Torch
with exact small integer results converted to int64. 1D 273.273
vs 648.166 us in final pilot, but preceding 238.371 vs 222.899 us:
not a robust win. Largest 2D direct 9499.668 to 848.582 us (11.19x),
Torch 699.803 us. Tied training 64x1024 with 64 unique rows:
5736.985 to 2202.139 us, stronger factored Torch 1059.073 us.
Grouped attention 512 queries, 4096 keys, 16 unique: 8887.209
to 293.804 us (30.25x), preparation 21472.175 us, all unique
9157.013 vs 9518.756 us. No claim of faster general SDPA.

Fresh 40-epoch digits MLP rerun (same split/architecture, different
RNG state than prior model): 436/450 FP32, 434/450 quantized, 444/450
agreement. Same quantized activations/weights/scales/bias in matched
NumPy, old native, prepared native, Torch _int_mm paths, exact output.
450 sample median batch: 1615.214/306.402/195.608/225.503 us, prepared
native 1.15x vs Torch INT8 comparator; original FP32 Torch 132.135 us
(faster, different precision and accuracy). Preparation excluded.
Do not claim universal PyTorch superiority, trained transformer
speedup, native GPU, or physical runtime model memory reduction.

## Runtime packed INT4, native attention and static quantized graph

Baseline 90d5aca (seven CI jobs passed). New neural_parity.cpp
and neural_parity.py implement separate optional routes. Packed4
retains nibbles in 16-output/4-input tiles plus int32 correction
sums, rather than storing expanded int8 weights. VNNI widens only
the tile in registers; portable scalar path. Padding overhead
for narrow shapes, logical weight payload only (not RSS).
For 4096x1024 weights: 2101248 vs 4198400 bytes including sums.
The packed plan is usually slower than the expanded native plan.
Single-token prepared INT4 140.658 us vs expanded 118.054 us and
Torch prepared signed INT8 265.663 us (1.89x vs Torch).
Four larger batch controls lose to Torch. No universal speed claim.

Native FP64 attention supports unique keys, full noncausal rectangular
attention and aligned causal m=n. Stable max-subtracted softmax,
one score row (backward two rows), no full score matrix. AVX2/FMA
dot when available, scalar fallback. First-order native Q/K/V
gradients via recomputed probabilities. No arbitrary masks,
dropout, KV-cache offsets, higher derivatives or general native
training. Finite inputs checked; extreme FP overflow may still
propagate as in ordinary floating-point kernels. Local comparison
to Torch SDPA: 512 tokens, two heads, 32 features, native 8632.432
vs 3289.075 us noncausal; 4540.842 vs 3446.587 us causal. Small
32-token causal near parity. No SDPA superiority or physical
memory reduction claim.

CompiledInt4Graph is a bounded static sequential operator plan,
not a general graph compiler. Integer bias, ReLU, ties-to-even
power-of-two requantization and saturation inside one native call
per layer, no full int64 intermediate, at most 32 rows and 1M
scratch accumulators. Caller supplies fixed activation zero points
and shifts; no general affine scale or training. Graph validates
shape and zero-point edges. Single-token requantization 142.931
to 125.084 us, larger batches slower, explicit opt-in.

554 local oracle executions (240 packed, 192 attention output/
gradient, 122 requantization/graph) across strict native and
GTC_NEURAL_PORTABLE builds. Raw [pilot](neural-parity-pilot.jsonl)
uses prepared operands, same dense output, 11 rotated median rounds
for linear/attention, 13 for requantization, single requested Torch
thread. Local isolated libraries, not whole repository CI or
dedicated-host results. No native CUDA, general graph lowering,
distributed training or pretrained model completion in this commit.

## Deployment parity extension

Native ConvTrainingCPU implements bounded grouped FP64 1D/2D/3D
convolution, first-order input and independent weight gradients,
stride/padding/dilation. 180 local comparisons with Torch autograd
(60 forward +120 gradients) passed on isolated strict C++17 build.
No bias, general optimizer, native autograd graph or throughput claim.
calibrate_int4 prepares identical packed/expanded weights, verifies
two distinct matched inputs, takes randomized medians, retains
only the chosen plan. Packed chosen for a >=10% gain in both
samples or explicit memory preference; default expanded otherwise.
No general backend/device selector, or automatic fallback on error.

Optional accelerator project native/accelerators adds a native
MPI_COMM_WORLD weighted gradient reduction (local gradients are sums,
global sample count normalization), collective shape preflight and
two-rank test. MPI initialization and failure policy external; not a
distributed optimizer, NCCL or multi-host scaling result. CI builds
and exercises MPI separately. CUDA packed INT4 projection is a
simple native device-buffer kernel with explicit stream and length
checks, scalar dot per output, not tensor-core optimized. Optional
CMake CUDA build and one smoke test; no CUDA compiler or device was
available locally. Neither CUDA compile nor runtime correctness
or speed is asserted without external results.

On a CUDA host:
  cmake -S native/accelerators -B build/cuda -DGTC_CUDA=ON
  cmake --build build/cuda
  ctest --test-dir build/cuda --output-on-failure
On an MPI host use -DGTC_MPI=ON instead. All ranks must invoke
collectives in matching order. Do not mix host and device pointers.

The local-only pretrained_transformer.py harness loads a safe local
checkpoint without remote code or download, preserves the output
embedding and all ineligible layers, and replaces eligible CPU FP32
linear layers with dynamic INT8 activations and packed INT4 weights.
Reports same-token NLL, perplexity, top1 agreement, logits error,
timing, replaced/skipped projections and process peak RSS. No actual
checkpoint available on this host; no pretrained result. It is an
experimental partial-model inference path, not a fully quantized
Transformer backend, generation/serving benchmark or task evaluation.
Dedicated host and energy gate remains open; use existing dedicated
validation protocol, never infer energy from latency.

### Narrower dense batch refinement and MPI evidence

[Matched batch timings](neural-dense-batch-pilot.jsonl): 13 randomized
rounds, five arms, same prepared operands and exact output. Extend
packed VNNI to 8/16 input rows per weight tile when n<=1024.
64x1024x1024: packed 916.794 to 647.606 us (1.416x), Torch
529.021 us. 64x256x512: 126.837 to 85.907 us (1.476x).
The unrestricted candidate regressed at n=4096, so larger widths
retain the four-row tile. Expanded plan changes mixed; not adopted.
Same-policy differences are noise. Requantization loop now indexes
bias by output column directly, no runtime modulo. 52 new row-tail
checks and 554 repeated prior native/portable checks passed.
General dense performance parity still not established.

Native MPI two-rank build and smoke passed in CI run
[50026064189](https://github.com/psalmprax/axiom-gtc/actions/runs/50026064189)
(job 154211477778), including sample-weighted reduction and
collective shape rejection. This is a local two-process collective
test, not multi-host distributed training or scaling evidence.
CUDA compile/device validation remains unavailable.

## Hybrid Torch/native foundation

Baseline 2983d84 (full CI green). The optional hybrid_neural module
calibrates CPU signed INT4 value matrices (int8 input storage) using
prepared Torch _int_mm (public int32 matrix multiplication fallback
when symbol absent), native packed and expanded plans, and the same
routes on exact sign-equivalent row representatives. Weight snapshot
is copied; signed reconstruction checked independently; -8 rows are
never negated during discovery, so 8 is not introduced. A new native
fused signed gather reads/writes contiguous CPU tensors directly,
validates indices/signs and possible INT64_MIN negation before output;
Torch gather is available without the native library. Each candidate
is checked against NumPy int64 arithmetic on distinct train and
holdout inputs, warmed rotated medians; latency selection requires
>=10% improvement on both, otherwise Torch retained. Storage objective
chooses smallest logical plan payload. Only selected route retained;
no online benchmarking, no silent fallback on execution rejection.
Fixed batch size and Torch thread count; recalibrate on change.
Up to 10M elements, 200M dense terms, width <=65536. Native library
optional, no Torch import at module import time. CPU contiguous
Tensor/NumPy storage sharing; noncontiguous inputs can copy.
Private _int_mm is version-specific; runtime unsupported errors
propagate. No GPU integer dispatch claim.

compile_frozen_sequential copies explicitly frozen eval Linear/ReLU/
GELU/Identity models, replaces repeated rows only if unique weight
plus index payload is smaller, preserves individual bias and input
gradients; ordinary floating rounding differences. No graph tracing,
arbitrary module hooks, serializable custom graph artifact or exact
general low-rank discovery claim. Training independent rows must not
be silently tied. hybrid_attention defaults to fused Torch SDPA and
offers explicit native CPU FP64 first-order autograd bridge (aligned
causal/noncausal only, no arbitrary masks or higher derivatives).

[Raw final pilot](hybrid-neural-isolated.jsonl): Torch 2.10.0+cpu,
NumPy 2.3.5, one requested CPU thread; strict C++17 isolated source
builds normal and GTC_NEURAL_PORTABLE. Five unit test methods per
build passed, including 48 calibrated cases each (96 total), native
and Torch-only branches, third distinct input, extreme zero points,
shape/closed-plan checks, frozen graph outputs and input gradients,
attention outputs/QKV gradients, atomic invalid gather. Benchmark
five integer shapes on third unseen inputs, 11 rotated rounds
each; preparation/calibration excluded from hot calls but recorded.
1x4096x1024: Torch 609.479 us, hybrid packed 145.725 us (4.18x),
native expanded 130.973 us (faster than selected route); cold
calibration 393.59 ms. 128x512x1024 with 16 signed representatives:
Torch 513.448 us, ordinary native packed 714.340 us, expanded
589.460 us, hybrid 142.740 us (3.60x vs Torch); payload 532480
to 24640 B including maps and correction sums. Smaller 8-row
case 66.368 to 51.166 us. Dense 64x256x512 and 450x64x64
selected Torch but incur wrapper overhead, 63.974 to 72.317 us
and 22.423 to 26.069 us. Signed gather prototype before native
fusion lost on the repeated cases; retain negative controls.
Frozen synthetic FP32 512->1024->32 with 16 unique first-layer
rows: 2013.242 to 302.747 us, first weight+map payload 2097152
to 40960 B, compile 15.405 ms; random no-sharing control
1793.688 to 1801.159 us. These are synthetic inputs, not pretrained
model, physical peak memory, GPU, training speed or energy evidence.
Calibration can choose suboptimal routes due to timing variation;
do not generalize to other host or workload shapes.

## Extended hybrid rank discovery and deployment

Baseline ab40aaf full CI passed. discover_integer_factors proposes
pivot rows/columns over the prime field 65521, inverts the small
pivot matrix over rationals, and checks C B = denominator W over
int64 on every entry. Rank <=16, <=4M INT4 elements, each axis
<=4096, coefficient/denominator bound 32768. Failure to find a
candidate is not a rank proof. FP64 factor execution bounds every
integer sum below 2^53 and divides by the certified denominator
before int64 publication; exact output under IEEE FP64 arithmetic.
No arbitrary floating or tensor factorization claim.
ReusableProjection supports varying leading batch shapes, explicit
Torch/packed/expanded/factor routes and an auto storage/work-count
heuristic without timing or calibration samples. It can select a
slower route; use opt-in include_factor=True in latency calibration
when measured selection is needed. Native direct CPU tensor buffers
remove NumPy conversion and output wrapping, retain shape/type/size
and lifetime checks. Frozen FX tracing rewrites repeated Linear
rows in trusted frozen eval modules with other operators left in
Torch; no data-dependent control-flow tracing or general compiler.
HybridOperators unifies linear/CNN/attention; explicit native CPU
FP64 convolution autograd with bias gradient computed by Torch.
GPU adapter passes Torch device pointers and current CUDA stream to
the existing native packed kernel, synchronizes before return; setup
copies weights through CPU. No GPU toolchain/device locally.
Distributed weighted_gradient_mean uses initialized Gloo CPU or NCCL
device group, fixed metadata preflight and sample-weighted reduction.
Two local Gloo ranks passed shape rejection and one real model
update matching centralized gradient/update with unequal counts;
no NCCL/multi-host performance evidence.

[Local factor pilot](hybrid-extended-isolated.jsonl): 13 randomized
rounds, same exact integer output; Torch 2.10.0+cpu, NumPy 2.3.5,
single thread, isolated prior native libraries. 32x512x1024 with
rank 8: Torch 155.199 us, factor 107.418 us (1.44x), logical
payload 532480 -> 98304 B. 128-row factor 517.714 vs Torch
460.720 us, random control 69.593 vs 59.127 us. One-row factor
20.480 us vs Torch 27.360 us but expanded native 14.672 us.
Setup 10–47 ms, not directly matched to earlier calibration
cost; no guarantee of reduced latency. Prior division candidate
slower on larger batches; reduce common denominator and divide
in FP64 before conversion. Local normal and portable isolated
runs: eight test methods passed in each, one CUDA skip each;
new optional factor-calibration coverage runs in CI. Native
conv bridge used separately compiled existing convolution source.
No dedicated host/energy or pretrained model result at this point.

### Pretrained model and resource validation gate

benchmarks/pretrained_hybrid.py accepts a local safe checkpoint or
explicit --download-public for SmolLM2-135M, revision
4e53f736cbb20a9a0f56b4c4bf378d9f306ff915 (public safetensors,
no remote code). A dedicated CI job attempts a 32-token four-linear
partial-projection smoke. Original FP32 vs identical dynamic INT8
activation/INT4-value Torch and calibrated hybrid paths, same model
and input, seven randomized warmed full model calls. Require exact
matched quantized logits, record NLL, perplexity, top1 agreement,
error, logical projection payload, route, calibration and peak RSS.
Generated fixed smoke text is not an independent pretrained held-out
corpus. The model's other layers remain FP32; no full quantization
or general pretrained/LLM superiority claim. Local HF DNS and
transformers dependency unavailable, so no local real model result.
Report CI success only after actual run evidence. Resource probe
records child peak RSS/CPU/wall time including startup and setup,
optional whole-domain energy with single-wrap assumption; no
attribution to individual route and no dedicated-host claim.

### Registered native operator and direct-pointer comparison

register_native_attention() registers native CPU FP64 attention and
backward through torch.library.custom_op, fake shape implementations
and first-order autograd. Local eager and torch.compile(backend='eager',
fullgraph=True) forward/gradient comparisons against SDPA passed for
causal/noncausal native cases and a rectangular portable case. This
tests graph capture, not Inductor optimization, higher derivatives,
general operator fusion or GPU execution. PyTorch remains optional.

Direct dispatch paired pilot compares old ab40aaf NumPy wrapper
against direct Torch tensor buffer calls, same isolated native lib,
15 randomized paired rounds, single thread, prepared weights, exact
INT64 results including zero point 7. [Eight raw cases](hybrid-direct-dispatch-isolated.jsonl).
Packed 1x64x10 24.687 -> 15.773 us (1.565x); expanded
8x128x64 14.872 -> 12.057 us (1.233x); expanded single-token
4096x1024 110.723 -> 104.725 us (1.057x). All eight measured
medians improved, but still include Python validation and dispatch.
No universal latency claim. Reproduce with direct_dispatch.py and
the trusted ab40aaf hybrid_neural.py source.

### Retrieved pretrained checkpoint evidence

All ten CI jobs passed on 95425c2cb8aedb6594ba545ba74fee1f3a24e77f
(run [50034653343](https://github.com/psalmprax/axiom-gtc/actions/runs/50034653343)).
The actual [artifact](https://github.com/psalmprax/axiom-gtc/actions/runs/50034653343/artifacts/17106117353)
was downloaded and both JSONL records inspected. Preserved:
[model evidence](pretrained-hybrid-ci.jsonl),
[resource evidence](pretrained-resource-ci.jsonl).
134515008 parameters, 32 tokens, first-layer Q/K/V/O projections,
all other layers unchanged. FP32 148.097606 ms, matched quantized
Torch 145.106919 ms, hybrid 145.556190 ms (0.31% slower).
All four hybrid choices were Torch, no further runtime weight
payload compression. Identical quantized logits between routes;
FP32 NLL 3.00106049, quantized 3.12061357; perplexity 20.10685
vs 22.66028, top1 agreement 24/31, max logit error 14.22127.
Total selected-layer calibration 178.114176 ms. This is a genuine
pretrained partial-projection smoke, a negative latency/compression
control, not a held-out corpus or full-model quantization benchmark.
Do not conflate weight payload with total memory. Peak child RSS
1242948 KiB includes checkpoint load and all three arms; CPU
9.011885 s, wall 11.352352342 s. Energy null, shared Azure runner.

## H12-H25 mathematical discovery compiler, bounded CPU extension

Baseline 2ae9c6f full ten-job CI passed. Kronecker search checks up to
32 shape candidates (configurable to 64) via rearrangement rank-one
integer gcd, certifies full reconstruction with np.kron, rejects
tampered certificate. Up to 4M INT4 elements and bounded factors.
Two matrix multiplications on reshaped tensor, FP32 CPU only under
highest precision, integer absolute-sum bound <2^24, autocast disabled;
FP64 otherwise. BlockProjection applies separately certified rank
factors to row blocks, leaves other blocks dense. StructureProjection
chooses smallest logical tensor payload among global Kronecker,
rank, blocks and dense; not a latency oracle. General tensor train
and unrestricted factorization not implemented. Reported factor
payload excludes the retained Python tuple certificate, tensor
headers, and temporary arrays. Not total plan RSS.

MixedLinear admits each output row to INT4 then INT8 using per-row
scales and elementwise output tolerance on two separate calibration/
validation inputs; otherwise FP32. Retains packed nibble storage,
decodes per call, falls back to original dense if metadata makes
the payload larger. Approximate, no out-of-sample guarantee.
Pilot had 32 exactly representable rows and 96 FP32, 103552 vs
131072 B including row IDs and scales, third-input max error zero.
No arbitrary-model quality or runtime speed claim.

compile_shared_graph traces trusted explicitly frozen pure-op graphs,
shares exactly equal linear weights AND biases and eliminates
identical calls on the same FX input. It rejects unsupported or
mutating operators and hooks; input gradient matched, no trainable
parameter tying. NativeInt4Graph executes up to 64 sequential
requantized layers in one C++ call with two int8 scratch buffers;
plans locked in stable order, output published only on success.
No general compiler/activation algebra. kron_linear trains
explicit Kronecker factors, native Torch differentiation, one SGD
step validated against dense mathematical reference gradients.

CausalKeyCache grows tensors by unique key count; exact byte keys
(can distinguish signed zeros), per-group value sum and multiplicity.
Native full-prefix C++ implementation updates groups incrementally,
normalizes stable exponentials, validates finite inputs/results and
publishes atomically. Single head and sequence, FP64, no masks,
dropout or gradients, worst-case work bound. No claim of streaming
native persistent KV, per-device GPU cache, or real model repeated keys.
Python cache tensor bytes exclude key dictionary copies and metadata.
Native full-prefix output scratch and full inputs not included in that
cache measure. Unique-key control intentionally retained.

[Local isolated results](h25-isolated.jsonl), Torch 2.10.0+cpu,
NumPy 2.3.5, one requested CPU thread, strict GCC native and portable
parity+graph builds. Seven test methods passed each, including 60
Kronecker integer comparisons per build, 20 tamper checks, portfolio/
block and autocast checks, 93 incremental prefix checks and 3 native
sequence checks, mixed precision, frozen graph and training gradients,
four multi-layer native graph batch shapes. Two actual local Gloo
ranks passed bucketed gradient and collective shape rejection,
using ordered shape hash and one coalesced data collective; caller
owns parameter order. No lossy compression or speed claim.
Nine rotated medians for projection/graph, five for causal cases.
Kron 1x1024x1024 66.088 ->44.896 us, factor tensor bytes 1048576
->8192, setup 32.2 ms; 32x512x1024 157.232 ->130.352 us;
128x512x1024 446.199 ->454.351 us. Old graph 64.135 ->23.705 us
single token, 32 rows 111.996 ->62.803 us, 128 rows
385.629 ->335.716 us. Native grouped causal 1024 tokens/8 keys
1108.085 us vs full fused Torch SDPA 11078.971 us (10.0x);
unique-key 36031.656 vs 7813.081 us (slower). Python incremental
cache slower than Torch decode; its allocated tensors 8256 vs
1048576 B with eight keys, unique-key tensor overhead 1056768 B.
Do not compare native full-sequence timing to one-token decoding
as equivalent online latency. All outputs verified within numerical
tolerance, no model speed or dedicated-memory/energy conclusion.

### H20, H24, H25 deployment gates

Optional CUDA build now has Ampere+ WMMA 16x16x16 tile prototype
using packed INT4 source weights, converted into shared FP16 tiles,
FP32 accumulation, INT64 output. Input width <=8192 and bound
255*8*n <2^24; this is a proposed exact-integer execution domain,
not a device-verified result. Tail dimensions, extreme zero points
and width 8192 tested by a new device smoke source, not executed.
CudaPacked4(...,tensor_core=True) opts in. CMake targets SM80,
current stream and device buffers, no full expanded weight array.
No compiler or GPU present locally; actual compile, exactness and
speed remain gates, scalar CUDA prototype remains available.
No general accelerator training, native GPU CNN/attention or
tensor core superiority claim.

Two-architecture CI matrix benchmarks pinned SmolLM2-135M and
Pythia-70M (revision a39f36b100fe8a5377810d56c3f4789b9c53ac42).
First four eligible linear projections only; FP32 activations
and per-output-row uniform INT4 weight-only versus adaptive mixed
INT4/INT8/FP32. Different fixed texts for calibration, admission
and evaluation (2/2/3 sequences), compare same-token NLL,
perplexity, next-token agreement, logit errors, layer payload,
setup and median full-model execution. These are small smoke texts,
not an independent corpus or comparable optimized quantized kernels.
New results pending actual CI; no local transformers or checkpoint
available. Per-arm resource script launches fresh processes with
optional hardware domain counter, records startup/model load/setup
and child peak RSS; no fabricated energy. Timing per arm within
the process, separate process-level resource record. Dedicated
hardware and repeated independent host measurements remain open.

### Retrieved actual mixed-precision pretrained evidence

Both pretrained matrix jobs passed on cc178eb7c672d723aec21e7d2b7371325a987154,
[run 50041524369](https://github.com/psalmprax/axiom-gtc/actions/runs/50041524369).
Artifacts downloaded and inspected:
[Pythia](https://github.com/psalmprax/axiom-gtc/actions/runs/50041524369/artifacts/17108488309),
[SmolLM2](https://github.com/psalmprax/axiom-gtc/actions/runs/50041524369/artifacts/17107789699).
Each artifact has compare.jsonl plus three individual arm and resource
records. Summary in [h25-pretrained-ci.jsonl](h25-pretrained-ci.jsonl).
Four selected projections per model, FP32 activation, uniform INT4
versus adaptive row-wise INT4/INT8/FP32. Pythia: FP32/uniform/mixed
perplexity 61.718641/66.274219/61.492533, agreement uniform 54/59
and mixed 59/59. Selected-layer FP32/uniform/mixed payload
12582912/1628160/3198712 B. Median full three-sequence latency
146.440599/187.729712/153.067563 ms. SmolLM2: perplexity
27.298006/27.942199/27.494561, agreement uniform 53/58 and mixed
57/58, payload 3538944/460800/696384 B, latency
362.237736/372.751815/366.438665 ms. This is a positive quality
and selected-layer storage result, negative latency control versus
FP32. Not full-model quantization, exact inference, independent
standardized corpus, optimized integer runtime or serving benchmark.
Per-arm fresh-process RSS (KiB) Pythia 839108/838792/839348,
SmolLM2 1208836/1208860/1208712: no meaningful total memory gain.
All six energy counters null; shared Azure runners and peak includes
model initialization. Results must not be interpreted as physical
weight allocation or energy reduction.

CUDA compatibility correction: GTC_CUDA=ON retains original scalar
target without forcing SM80. GTC_CUDA_TENSOR=ON additionally builds
libgtc_cuda_tensor.so and its device smoke with SM80 target. Pass that
library to CudaPacked4(...,tensor_core=True). No compile/device claim.
