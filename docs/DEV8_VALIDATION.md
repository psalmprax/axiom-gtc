# Dev8 — native serialized output budget

Date: 2026-12-15. Source commit: f68075c127602f8806580b56ec38cfa18d6c0e73.

## Implementation and evidence

- Native ABI v7 introduces gtc_exchange_output_limit: thread-local output content byte limit, valid 1..64 MiB, default 64 MiB. It returns the previous limit; invalid requests return zero without changing it.
- Large dense/sparse result, chain, and Smith serialization paths check each append. All string-returning native operations check the final byte count before publishing. ABI status 4 denotes output-budget exhaustion, distinct from invalid input and planner search exhaustion; no partial buffer is returned.
- NativeEngine exposes max_output_bytes and NativeOutputLimit; it restores the prior thread-local limit even on rejection. Linux isolated worker applies its transfer cap to native serialization and maps native output exhaustion to the existing worker output-limit error. This cap is intentionally conservative: native decimal bytes and JSON/hex transport bytes differ.
- The eight source/test changes were validated locally with GCC 14.2.0 and the complete verify-local.sh suite: 88/88 unittest methods passed (four new methods); release standalone CTest and standalone ASan/UBSan CTest passed. New tests include exact-boundary acceptance, rejection and recovery, dense/sparse/chain/Smith/arithmetic output rejection, 128 mixed-limit calls across eight threads, invalid limits, and isolated worker rejection. Standalone native tests exercise limit exchange, restoration and status 4 with a null output.
- All eight source/test Git blob hashes matched the locally tested files before an atomic non-forced branch update.
- Dev7 remote CI on 67eebbbc66b9a9f55e1b018b3c95183367935245 completed successfully (run 49421418720). Dev8 remote CI was not yet registered at recording. Exact-head confirmation remains required.

## Usage

```python
from axiom_gtc import NativeEngine, NativeOutputLimit
engine = NativeEngine("build/native/libaxiom_gtc_native.so", max_output_bytes=1024**2)
```

Rebuild the library for ABI 7; ABI 6 is intentionally rejected by the new Python binding.

## Boundaries and promotion

This limits serialized content bytes, not total resident memory, allocator capacity, GMP scratch, single-token conversion, small-result construction before final publication, Python input/output copies, computation or result accumulator memory. Some native requests previously accepted above 64 MiB now reject; direct callers may set a smaller cap. No measured memory or latency advantage is claimed. N01/N03/N04/N05 remain open in broader scope; no compiler/ISA/hardware promotion. The deferred performance roadmap is preserved.
