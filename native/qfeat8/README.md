# Native differentiable eight-qubit feature block

Reproducibly compiled Linux x86_64 ELF shared library, loaded only by the
opt-in `axiom_gtc.native_qfeat8` CPU simulator and optional PyTorch bridge.
This computes the actual real-amplitude RY/CNOT state evolution and 23
Pauli expectation features, plus the exact first-order input and gate-angle
adjoint derivatives. No physical QPU, threshold, arbitrary-state or general
LLM advantage is claimed.

```bash
./native/qfeat8/build.sh --check
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -p test_native_qfeat8.py -v
```

The Python and Torch simulator paths remain available, including on platforms
without the Linux shared library. Checkpoint values and model architecture
are unchanged by the opt-in native feature replacement.
