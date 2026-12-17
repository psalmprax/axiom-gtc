#!/usr/bin/env bash
# Run only on a trusted dedicated Ampere+ host with CUDA toolkit and CUDA torch.
set -euo pipefail
nvidia-smi
cmake -S native/accelerators -B build/cuda -DCMAKE_BUILD_TYPE=Release -DGTC_CUDA=ON -DGTC_CUDA_TENSOR=ON
cmake --build build/cuda --parallel 2
ctest --test-dir build/cuda --output-on-failure
PYTHONPATH=src python benchmarks/gpu_h20.py --scalar build/cuda/libgtc_cuda.so --tensor build/cuda/libgtc_cuda_tensor.so
