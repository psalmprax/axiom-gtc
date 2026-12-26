# Generic native graph-X BCH decoder (opt-in)

This is a new bounded CPU native backend for the existing verified [`BCHMultiCSSDecoder.decode_x`](QEC64_HIGH_RATE_BCH_DECODER.md), based on GTC `5b08c3b78c4671a0a1ac918f090cc4f2beff0beb`. It works with actual 64-coordinate CSS codes and certified consecutive-root geometry, including the selected high-rate 64/12 graph code T=5123 and other valid graph targets. It is not a new code family, physical extraction circuit, fault-tolerant logical gate, or evidence of hardware quantum advantage. The existing Python decoder, frozen V1, and both prior native executables remain unchanged.

## Exact interface and certificate

The Python `NativeBCHX` wrapper compiles the existing measured-check-to-root masks using `BCHAxis` (no actual error mask used). Native context setup independently replays each XOR root-row certificate against the actual supplied integer check masks, verifies independent check bases and their mutual commutation, verifies the graph X stabilizer is in the actual supplied X-check span, and verifies the fixed spectator row when applicable. It constructs its GF(64) primitive element/polynomial arithmetic internally, runs Berlekamp–Massey and Chien search on only measured syndromes, and replay-checks full measured syndrome on decoded representatives. Optional immutable radius-one/two native cache entries are independently checked against full measured syndrome once at setup.

Physical minimum-weight graph mode tries both spectator values in the same manner as the Python decoder, lifts the candidates, discards physical weights >radius and deterministically picks minimum `(weight, integer mask)`. It avoids the second hypothesis only when an active weight-zero/one candidate cannot be beaten or lose the integer tie to a spectator-containing candidate. Arbitrary graph targets and consecutive root starts are admitted only when the certificate holds. Malformed syndrome input is rejected; no bounded representative returns `None`. Physical X correction for the selected T5123 graph is guaranteed only within its certified logical distance (dX11 gives all physical weight≤5); weight6 may alias weight5, and valid above-radius syndromes cannot establish actual error weight. The native decoder has no Z or logical state update; callers use their existing Z decoder and affine-sector Pauli/canonical operations.

```python
import numpy as np
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
from axiom_gtc.native_bchx import NativeBCHX

code = parity_highrate_css64(5123)
with NativeBCHX(code, spectator_x_mask=5123, hybrid_radius=2,
                physical_min_weight=True) as decoder:
    x_rep = decoder.decode_x(0)  # 0
    masks, valid = decoder.decode_x_batch(np.array([0, 2909136036], np.uint64))
    # valid[i] must be checked; abstentions produce zero mask with valid=False.
```

The strict array API takes a one-dimensional uint64 vector up to one million syndrome queries, returns uint64 representatives and boolean validity. The native batch validates all syndrome ranges before decoding and runs the same native scalar implementation across the batch without per-item Python FFI calls. Non-native platforms must explicitly use the verified Python decoder; no implicit backend fallback or changed production default.

## Matched performance and resource evidence

[Receipt](../benchmarks/qec64-native-bchx-receipt.json) uses the actual selected T5123 geometry, identical measured X syndromes, physical-minimum-weight semantics, output arrays and validity masks in all arms. Both scalar routes include conversion to the same uint64/bool array shape; native batch includes native output allocation and bool conversion. Five repeated trial orders vary; reported median CPU seconds are a matched query-only measurement, not full CSS correction or noisy logical-circuit execution.

| 4,096 X syndrome queries | Python hybrid2 | Native hybrid2 scalar | Native hybrid2 batch |
|---|---:|---:|---:|
| Dominant physical weight 0–2 | 327.192 ms | 8.964 ms (**36.50×**) | 1.208 ms (**270.83×**) |
| Mixed physical weight 0–10 | 416.775 ms | 11.065 ms (**37.66×**) | 2.774 ms (**150.25×**) |

All results (including abstentions and deterministic ties) identical: dominant panel 4,096 admissions; mixed panel 2,629 admissions and 1,467 abstentions. Native pure batch, with no low cache, measured 1.478 ms / 2.746 ms respectively; the cache helps the dominant panel but not uniformly. On exhaustive physical weight≤3 (43,745 masks) independent direct-check parity and logical-class verification agree exactly; Python hybrid 6.711 s vs native batch 68.796 ms (**97.55×**). Additional five target-mask controls (1,3,7,63,5123) each 512 matched outputs. The selected code negative control errors 20401356804 and 9944247181835763712 share syndrome 2909136036 and differ by a weight11 logical operator. Native and Python choose 20401356804; residual logical masks [0,178]. So this speed result does not remove higher-weight ambiguity.

| Per-decoder setup (shared code geometry already created) | Python X-axis only | Native X wrapper | Native allocated C context |
|---|---:|---:|---:|
| Pure | 3.531 ms | 4.156 ms | 5,920 B |
| Hybrid radius2 | 27.468 ms | 4.015 ms | 104,224 B (2,017 entries) |

Native verified library initial load is reported separately. Hybrid radius2 retained Python+exact C allocation was 110,300 B (6,076 incremental Python traced +104,224 allocated C context), compared with 254,316 B traced Python X-only axis setup. Pure native retained 21,056 B (15,136 Python +5,920 C) vs Python X-axis 53,404 B. The larger previous full Python X+Z setup (690,672 B hybrid) is separately recorded, not used as the X-only memory comparison. `tracemalloc` captures only incremental Python-traced memory; native context bytes count struct plus allocated hash capacity (excludes allocator overhead), and all values exclude shared geometry/library, Python process, other decoders and logical state. **No whole-process RSS measured**. These are isolated setup/query resource measurements, not general speedup guarantees or quantum hardware claims. Actual logical-circuit performance must be measured independently with X and Z correction and state representation together.

## Native artifact and replay

The actual committed [native shared library](../native/bchx/bin/linux-x86_64/libbchx.so) is a real stripped x86_64 ELF (18,192 B, Git executable mode 100755), dynamically linked glibc >=2.14; SHA-256 `232e310365111d258b1df43455ee8f4176d00d96bd2003f4763db0650a7047b7`. It is not a Python launcher. It was built with GCC14.2.0 and verified byte-identical across fresh builds; the [manifest](../native/bchx/binary-manifest.json) pins C source, build recipe, binary and Python certificate/wrapper source hashes. The wrapper verifies binary SHA-256 and ABI before loading. Native Windows binary and Kaggle run were not tested. No previous executable or frozen benchmark is altered.

```sh
native/bchx/build.sh --check
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_native_bchx.py -v
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python benchmarks/native_bchx_benchmark.py --out /tmp/native-bchx-replay.json
```

Four new tests and seven existing BCH tests pass, covering binary/source identity, independent C certificate corruption rejection, fixed/graph variants with pure and low-weight caches, both effective and physical minimum modes, scalar/batch output equality, logical ambiguity, invalid inputs and lifecycle. All three native build checks and frozen V1 identity verification pass. No branch or production changes.
