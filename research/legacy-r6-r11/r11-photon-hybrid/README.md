# R11: integrated exact photonic hybrid portfolio

This standalone compiler joins the previous bounded photonic methods into one practical compile/query interface. It retains each source implementation byte-for-byte and adds a routing layer. It is not a quantum-hardware implementation or a claim that arbitrary photonic circuits can be simulated efficiently.

## Public interface and exact routes

```python
plan = compile_plan(spec, requests=256)
value = plan.coefficient(output_occupation)
print(plan.stats())
```

A spec declares a domain and input occupation:

* `gaussian`: R6 real/Gaussian-integer complete pair-matching layers.
* `cyclotomic`: R10 exact order-20 root-ring layers, including five-mode blocks and golden/rational mixers.
* `fourier`: R8 unnormalized Fourier interferometer indexed by input occupation length; exact cyclotomic root ring for that mode count.

The returned value is a canonical exact **unnormalized creation-polynomial coefficient**. For Fourier amplitudes this standardizes the R8 permanent numerator by dividing repeated output-slot factorials; divisibility is asserted. `plan.denominator` retains the exact input factorial and transfer normalization scale. This preserves amplitudes, including negative and complex coherent phases. Probability calculation is obtained by multiplying squared coefficient modulus by output factorial and dividing by the stored normalization scale; cyclotomic denominators remain ring elements rather than silently converted floats.

Routes:

1. **Structural factorization (R5):** union of the modes in all gates gives safe disconnected components. Map each component to local layers and orbit occupations. Identical local circuits and input occupations share one exact plan and bounded query cache. Multiply coefficients across disjoint components; incompatible component photon counts yield exact zero.
2. **Gaussian permanent or R6 frontier:** small photon numbers use exact labelled subset permanent, larger ones use bounded sparse occupation contraction. If automatic frontier exceeds its cap and photon count fits the exact subset implementation, fall back to exact permanent; otherwise propagate the explicit refusal. Forced frontier does not hide a cap failure.
3. **R9/R10 symmetry filter:** derive candidate input permutations from actual gate structure, then admit only exact monomial intertwining and occupation invariance. Proven zeros bypass contraction/permanent, all others follow the exact chosen route. Non-invariant/perturbed cases may obtain no filter benefit.
4. **R8 Fourier/CRT:** detect coprime prime-power partition where available, build CRT exponent table, independently check every table entry equals direct i*j mod N. Exploit exact input translation character suppression; prime-power mode counts without nontrivial coprime partition still support translation filtering. Raw Fourier fallback remains.
5. Exact output and per-component query caches are bounded to 8,192 coefficients per local plan; resource bounds do not silently produce approximate results.

The selection heuristic is intentionally transparent and frozen before benchmark execution: split structural components first. Gaussian components use permanent at <=7 photons, frontier above that; try symmetry for at least 96 estimated requests, 3–8 photons, <=32 modes and a candidate input invariance. Cyclotomic tries symmetry for at least 64 requests and >=3 photons with candidate invariance. Fourier uses verified CRT table when coprime factors, nontrivial input period and >=32 requests are present, otherwise ordinary period filtering or raw as appropriate. These are engineering heuristics, not optimality theorems. Exact fallback was added before execution; no route choices were tuned from benchmark outcomes.

## Fixed mixed workload study

`fixtures.json` contains 15 predeclared mixed workload specs, input occupations, deterministic mode relabelings/seeds, output query panels and spec hashes. The route heuristic was written before fixture freeze and not changed after observing results. This is a fixed held-out mixed panel, not a fully external blinded evaluation. The receipt pins the fixture SHA and actual source SHA values.

Each route is timed independently three times from setup to complete panel execution, resetting the computational kernel caches. All available forced candidate routes are compared against the automatic selection with the same exact query caches allowed. The explicit direct subset route is not attempted above its photon cap. Independent reference: labelled permutation of composed transfer for small photon numbers; explicit sequential sparse propagation for the 10-photon ring; known independent fixture components individually checked then multiplied for the large factored example. For Fourier/cyclotomic, a fixed prefix is independently enumerated due factorial cost; all queries are additionally compared across available direct/filtered exact implementations.

Across **2,736 queries and 1,456 independent checks**, all available exact forced route coefficients agreed. No automatic or forced cap refusal occurred in the fixed panel (separate cap/fallback regression is present). The automatic route selected the empirically fastest forced arm on 12 of 15 workloads; 13 of 15 were within 20% of the fastest separately measured arm. Total automatic median panel time was about 1.134 s versus 1.081 s for the sum of per-case best forced medians (1.05×). These are small, local timings and independent reruns can vary; ratios below 1.0 versus the same chosen forced route reflect timing variation, not defeating an oracle.

| Fixture | Modes/photons | Auto route | Automatic time / measured best | Direct comparison speed ratio |
|---|---:|---|---:|---:|
| A01 repeated pairs | 64/64 | factor | 0.87 | 2.03× vs full frontier |
| A02 mixed blocks | 18/9 | factor | 0.70 | 11.69× |
| B01 ring | 8/4 | sym-permanent | 1.04 | 0.96× |
| B02 ring | 10/10 | frontier | 1.07 | 2.81× |
| C01 periodic cube | 16/4 | sym-permanent | 0.57 | 2.55× |
| C02 shuffled cube | 16/4 | permanent | 1.55 | 0.71× |
| C03 perturbed cube | 16/4 | sym-permanent | 0.86 | 1.37× |
| C04 small-panel large cube | 64/4 | permanent | 0.91 | 1.10× |
| D01 periodic golden | 20/5 | sym-permanent | 0.89 | 2.21× |
| D02 perturbed golden | 20/5 | sym-permanent | 1.07 | 0.94× |
| D03 periodic rational | 20/5 | sym-permanent | 0.83 | 1.99× |
| E01 periodic Fourier | 35/7 | Fourier CRT | 0.91 | 4.94× |
| E02 shuffled Fourier | 35/7 | Fourier raw | 1.05 | 0.97× |
| E03 prime Fourier | 37/7 | Fourier raw | 1.25 | 0.80× |
| E04 power-of-two Fourier | 16/4 | Fourier symmetry | 1.07 | 2.15× |

The direct comparison is the same-cache forced permanent/raw Fourier except A01 (global permanent is outside its cap), where the full frontier is the comparator. C03 has zero certified symmetry zeros even though observed timings differ; no symmetry acceleration is attributed to that control. B01 and D02 likewise spend effort on rejected or unused symmetry search. The strongest gains come from safe component reuse or exact suppression, and the negative controls demonstrate no blanket benefit. A01 reused a single local plan for 32 independent pairs and had 4,653 cache hits; A02 reused one local plan for three blocks. E01 certified 216 exact zero queries by translation and the CRT table was independently checked. D01 and D03 certified exact phase zeros, and the golden/rational comparison remains a structure effect rather than a special constant claim.

Remaining limitations: the routing heuristic is not guaranteed optimal, general interacting/lossy circuits unsupported, exact ring types finite and declared, arbitrary high-occupation/entanglement cases can hit caps or take exponential work. No memory speedup, physical hardware performance, threshold, or new physical law is inferred. A fully independent downstream blind benchmark is still valuable.

## Reproduce

```bash
python fixtures.py  # regenerates exactly the frozen mixed input/output panel
python -m unittest -v
python benchmark.py receipt.json
```

Seven tests pass, including structural cache reuse, exact frontier cap fallback, CRT factorial normalization, cyclotomic route and invalid output handling. All source is standard-library Python. The receipt provides exact timings, route counters, source hashes and output digest for each panel. Prior R6/R8/R9/R10 source files are preserved unchanged.
