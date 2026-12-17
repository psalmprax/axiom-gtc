# Dedicated hardware validation protocol

CI already has a full public API GMP/FLINT comparison with CPU time
and process peak RSS; a shared runner is not dedicated hardware.
The current execution environment has not provided a readable
hardware energy counter. No energy figures are inferred from time.

On a dedicated Linux machine, install the compiler, CMake, GMP and
FLINT development libraries and use a clean checkout of the desired
commit. Set CPU affinity/governor externally if permitted; keep
identical settings and no competing workloads for every backend.
Run:

```bash
bash benchmarks/dedicated_scalar.sh build/dedicated-evidence
# If an accessible RAPL domain counter and its wrap range are present:
bash benchmarks/dedicated_scalar.sh build/dedicated-evidence /sys/class/powercap/intel-rapl:0/energy_uj
```

The script records revision and dirty status, host CPU/affinity,
toolchain, governors and available library versions, full scalar
JSONL and local sparse-worker calibration. It does not change host
privileges or settings. The energy path is only an example and
must exist/read correctly on the actual host. Missing energy stays
null. Energy is whole-domain rather than process-attributed; a
single-wrap assumption applies. For independent validation repeat
on at least two controlled hosts, run multiple sessions, record
thermal/frequency state, include idle counter and sufficiently long
rounds, confidence intervals, peak RSS and allocation-level
profiling, and preserve raw records. Current script supplies a
reproducible starting harness, not all of those measurements.
Prepared-operand GMP/FLINT and polynomial comparisons are separate
fairness requirements. Hardware validation remains OPEN until
real dedicated-host records are reviewed.

Neural dedicated-host pilot: set GTC_NATIVE_LIBRARY to the clean built
library and PYTHONPATH=src; run benchmarks/neural_trained_digits.py
with NumPy, sklearn and CPU Torch; run benchmarks/neural_frameworks.py
with --library and --require-tensorflow. Use --cuda on a compatible
Torch CUDA host; timings synchronize the GPU and report allocated
device peak, but no native CUDA kernels are present. On this host
no CUDA device or readable hardware energy counter was available.
For meaningful energy comparison, measure dedicated-domain idle and
load with long repeated runs, same batch and precision, do not
infer energy from elapsed time. Neural benchmark currently records
process peak RSS only; dedicated measurement remains uncompleted.

Wide product worker calibration is exposed through
calibrate_wide_workers(ws,training,holdout). Separate matched samples,
no online timing; one lane fallback on unknown shapes. Local three
class pilot (isolated native ABI with dense decode): 1024 random
1024-bit factors selected four workers, held-out 1.599x; 512 random
and repeated 1024-factor classes retained one. Count/byte bucket
does not characterize all distributions; retain profile only for
the workload family and host used to calibrate it.

Hybrid resource measurement:
  PYTHONPATH=src GTC_NATIVE_LIBRARY=/path/to/libaxiom_gtc_native.so python benchmarks/hybrid_resource_probe.py --output hybrid.jsonl -- python benchmarks/hybrid_extended.py
Add --energy-path /path/to/energy_uj before --output only when the
counter and its max_energy_range_uj are readable; missing energy
is null, not inferred. Run one fresh process per workload when
comparing resources, use controlled hosts, repeat idle/load, and
ensure at most one counter wrap. Child peak RSS includes libraries,
initialization and all operators in that command. The new public
pretrained smoke CI is a shared-host functional comparison, not
dedicated memory or energy evidence.

Retrieved shared-host pretrained CI resource record: [pretrained-resource-ci.jsonl](pretrained-resource-ci.jsonl), 1,242,948 KiB peak child RSS, 9.011885 CPU seconds, energy null. These include startup and model loading; no separate per-backend or dedicated-hardware claims.

H25 fresh-process pretrained mixed-precision probe:
  bash benchmarks/mixed_resource.sh smol build/mixed
  bash benchmarks/mixed_resource.sh pythia build/mixed
Optional third argument is a readable energy_uj path with sibling
max_energy_range_uj; idle/load repetition and wrap bounds remain
caller responsibility. Each arm reloads checkpoint; peak child RSS
includes model load, calibration and temporary tensors. Shared CI
is not dedicated hardware, energy is null without a real counter.
The compare harness uses separate fixed admission and evaluation
texts, not an independent standardized evaluation dataset.

Retrieved fresh-process Pythia and SmolLM2 resource records from the H25 CI artifacts above: near-identical RSS for partial quantization, null energy on all six arms, no dedicated-hardware claim. Summary: [h25-pretrained-ci.jsonl](h25-pretrained-ci.jsonl).
