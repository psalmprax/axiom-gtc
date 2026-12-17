# Order-three restriction: end-to-end software pilot

Run from the root with full Git history: `python benchmarks/order3_end_to_end.py`.

This compares the exact prefilter ancestor `9ece84f885be34d18bfbe42e7a3158c8a2a181fb` to the sparse certificate source from `7213fd6d111512aa65a46e4f1efc5143b081e29e`. Only search differs between arms: both use the same release encoder, JSON replayer, and independent coordinate-first exact oracle. Timing includes discovery, certificate verification and encoding, wire decoding and exact sparse replay, and the extra oracle contraction. Fixtures, module loads, I/O, and warmup stay outside timing. Both arms must return the same certificate bytes. Each arm ran 13 times per case with alternating order.

| Synthetic case | Baseline median ms | Candidate median ms | Speedup |
|---|---:|---:|---:|
| q-619 | 4.897 | 2.377 | 2.06× |
| q-797 | 4.756 | 2.173 | 2.19× |
| q-1087 | 4.861 | 2.270 | 2.14× |
| 31-619 | 2.717 | 0.478 | 5.68× |
| 31-797 | 2.133 | 0.462 | 4.61× |
| 31-1087 | 2.172 | 0.495 | 4.39× |

Six fresh development fixtures, not a held-out test: three rational and three F31 rank-two blocks with unrelated slices. The rank-two structure is deliberately seeded by fixture construction. Host Python 3.12.16 on Linux x86-64; the exact modules were loaded into one process. See [raw phase timings](order3-end-to-end.jsonl). This comparison tests a search improvement with full Python certificate overhead; it is not an external-library comparison, a native throughput result, or evidence that general tensor discovery is faster. A sealed independently generated workload set and an independently implemented optimizer baseline are still needed.
