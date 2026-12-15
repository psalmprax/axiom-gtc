# Dev10 — native coefficient input accounting

Date: 2026-12-15. Source commit: 4c5090b653d2ff372133bd5df89457d74a51bec5.

## Implemented
- C ABI v8 adds gtc_exchange_input_limit: configurable thread-local per-operation coefficient input budget from 1 byte to 64 MiB (default 64 MiB), including one NUL for each parsed coefficient string.
- Both integer and rational parsers charge before constructing strings or GMP values. A scope resets the budget on each guarded operation, including the separately implemented dense contraction path; a destructor restores the previous accounting state.
- ABI status 5 distinguishes aggregate coefficient input exhaustion from malformed inputs, planner exhaustion and output exhaustion. String output stays null on rejection; scalar result is not updated.
- NativeEngine applies its configured max_input_bytes to native calls, including valuation and rank; restores previous settings in finally; maps status 5 to NativeInputLimit. The existing Python-side bulk preflight and output cap remain. The isolated worker inherits the native limit through its existing configuration.

## Evidence
- bash verify-local.sh completed successfully using GCC 14.2.0: 96/96 unittest methods, release CTest 1/1, standalone ASan/UBSan CTest 1/1, and reference demo.
- Four new Python test methods cover scalar exact boundary and recovery, CRT scalar/bulk aggregation and rational reconstruction, direct ABI rejection with unchanged result and restoration, and 128 mixed-budget concurrent calls. Expanded native smoke checks cover dense, rank, valuation and ring calls.
- All six changed source/test/package blobs matched locally tested files before atomic publication.
- Dev9 implementation CI (49423932698) and exact-head CI (49423994958) both completed successfully. Dev10 remote CI is separate and must be confirmed on the exact head.

## Boundaries
This counts parsed coefficient content plus NUL per occurrence; it does not count raw pointer/index arrays, shape metadata, existing caller/Python allocations, vector capacity, intermediate results, GMP limbs/scratch, allocator overhead or RSS. Rejection can occur after earlier coefficients were parsed; not a full preflight of every native argument. Invalid tokens can reject before budget accounting. Raw pointers must be readable and trusted. Bulk encoding still has Python-side early limits; scalar encoding occurs before native parsing. No zero-copy, security sandbox, measured performance gain or total-memory guarantee. N01, N03, N04 and N05 remain open in broader scope. Rust and wider mathematical limitations remain; no promotion.
