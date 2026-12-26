# OMEGA corrective audit (2026-12-26)

- Fixed-lifetime coloring rejects malformed, negative, fractional or overlapping same-wire lifetimes before sorting. Output declares `axiom.interval-allocation/v1`; independent APEDP checks all input coordinates, overlap and the clique witness.
- Actual tensor binary CPU benchmarking supports a single degree and rejects malformed field entries; no phantom timing row for an absent class.
- Renamed the native CSS helper so pytest does not collect it as a fixture-dependent test.
- Regression scope: exact CPU tests, malformed-input tests and native fixture collection; no hardware speed or decoder-width claim.
