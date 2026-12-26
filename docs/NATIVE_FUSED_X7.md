# Native fused physical minimum-weight X radius-seven fallback

Opt-in sidecar based on AXIOM-GTC `0dfb14fe847f94d8e83e3d916a67e7f916d93d7f`.
`NativeFusedPhysicalX7(code, spectator_x_mask, hybrid_radius=2)` retains the
`NativeBCHX` interface and can be used in NativeBatchParityDecoder. It accepts
only an independently admitted 63+1 graph CSS geometry with the certified
twelve consecutive roots used by the existing radius-six decoder. No existing
source, binary, default or frozen benchmark has been modified.

The current exact NativePhysicalX7 reference, after a physical-radius-six
abstention, computes 64 one-site reduced syndromes; each is decoded using the
verified radius-six route, then the removed site is restored, the complete
original syndrome is checked, and the least physical weight/mask selected.
The fused C library embeds the unchanged, hash-pinned `native/bchx/bchx.c`
source in a **separate** shared binary. It independently verifies the same
root-map certificates at setup. Normal radius-six decoding is unchanged.
For an abstention it projects the measured syndrome once to the field roots,
precomputes each one-site shift and both spectator hypotheses in those roots,
runs Berlekamp–Massey/Chien, and replays complete measured syndrome columns.
It preserves per-shift physical mask tie-breaking and the final minimum mask.
If any valid shifted representative is lighter than physical weight six, or
if restoration yields a weight other than seven or an inconsistent syndrome,
the route raises rather than silently accepting a contract inconsistency.
This is **not** a claim of a seven-error BCH root certificate. Actual physical
errors are never supplied to the decoder; only measured syndromes are inputs.

Search is bounded by the existing 1,000,000-query and 16,384-pending-fallback
budgets. Batch domain validation precedes queries; the pending count is checked
before fallback work. No candidate returns zero with valid=False; callers
must preserve the validity flag. A valid representative need not recover the
original logical state if the syndrome is ambiguous.

## Build and reproduction

```sh
native/bchx7/build.sh
PYTHONPATH=src OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_native_fused_x7.py
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/native_fused_x7_benchmark.py --out /tmp/native-fused-x7-replay.json
```

Actual Linux x86_64 ELF shared object `native/bchx7/bin/linux-x86_64/libbchx7.so`,
22,312 bytes, mode 755, ABI 1, SHA-256
`9bde5a8298a8dc155f5791e02d7d3d3f5db4197359b7774206878eb780e1d45e`.
Byte-identical rebuild using the same local toolchain. The wrapper verifies
SHA and ABI before loading; other systems should use the existing independent
reference. No Windows native/hardware result is claimed.

## Matched T10 CPU evidence

Receipt `benchmarks/native-fused-x7-receipt.json` pins exact masks, seed,
sources, binary, three alternating-order wall timings, exact representative
and validity comparisons and logical residual checks. Both arms receive
identical precomputed measured syndromes. Decoder setup is measured separately.

| Panel | Rows | Reference median ms | Fused median ms | Speedup |
|---|---:|---:|---:|---:|
|Physical X weight 7|512|38.375|13.328|2.879×|
|Mixed mostly low weights|4096|19.531|8.870|2.202×|
|Mixed mostly high weights|4096|180.149|83.892|2.147×|

Weight 8 and 12 controls were 1.98× and 2.90× respectively. Ordinary ≤6
panels varied from 0.83× to 1.19×, so no always-faster claim. Median setup
2.746ms reference vs 2.661ms fused. Retained native context plus reference
shift arrays 105,248 bytes vs fused context 105,640 bytes (+392 bytes);
these are payload counts, not RSS.

In the 512 weight-seven cases the original radius-six route admitted 4;
both exact X7 routes admitted all 512 and returned identical masks, but
13 still had a nontrivial logical residual. On weight-eight, only 25/512
admitted, all 25 with nonzero residual; on weight-twelve, 35/512 admitted,
all with nonzero logical residual. These negative controls must not be
presented as success. All 43,745 weight≤3 physical patterns returned the
same representative and correct logical class. Seeded generic T2/T8/T10
checks cover weights 0–12, explicit spectator errors, an existing ambiguous
weight-five/six witness, malformed domains, budget exhaustion and scalar
versus batch equality. Four new tests and three previous physical-X7 tests
pass, frozen benchmark identity remains unchanged. This is ideal measured
syndrome software; no logical-gate noise, hardware, or universal weight-six/
seven correction claim.
