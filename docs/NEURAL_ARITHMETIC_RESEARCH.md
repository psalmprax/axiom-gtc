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
