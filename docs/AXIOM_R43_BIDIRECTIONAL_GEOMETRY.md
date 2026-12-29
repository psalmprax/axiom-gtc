# R43 — bidirectionally self-delimiting rational geometry

**Disposition: full-size emitted and native-replayed research phase oracle, not the official decoder.** R43 retains R42's 887-address layout while cutting its modeled general static CCX count 30.86× (96.76%). For the first time in this architectural line we emitted the complete 70-word GF(4096) **research phase-oracle** macro stream and independently expanded and executed every primitive on full-size synthetic lanes. The fixed classical phase mask interface, no official KMB, far higher cost than R39 and lack of official distribution verification remain explicit. Do not promote to competition or claim physical advantage. R39 stays preferred and frozen.

## 1. Bidirectional delimiter eliminates prefix parsing

A Laurent quotient of degree d has in-place representation [0^(d-1), c, A_desc], c≠0. After the scaled reciprocal, reverse that entire block to [A_asc,c,0^(d-1)]. If the forward half-boundary cursor is i and leading index j, the next boundary is e=j+1−i. The nonzero leading coefficient c moves to index j+1; this is the rightmost nonzero in the processed prefix. A fixed scan can set a selector iff its current boundary is reached and word j is nonzero, reversibly advance the cursor and erase the selector from the new end and right delimiter. No B-prefix bit vector, repeated prefix search or branch history is required. After forward scan the cursor is exactly total degree t.

Reverse packing retains end cursor r, examines the right delimiter and tests candidate block start m. The delimiter position is r+m/2. For the monic update, new numerator degree k=t−old_r gives enough information to update r -> r+k−(t−m/2)=m/2, then erase k from the highest nonzero numerator. After this step r==m/2 AND t>m/2 iff active (initial r=t is excluded). Clear active directly. Every predicate is coherent and every borrowed bit is restored. This removes both prefix parsers and total-degree reconstruction.

Earlier R43 routed-binary-search and chunked-cursor candidates remain in the repository as research comparators; they independently passed the small valid domains, but the bidirectional route is selected.

## 2. Shared triangular arithmetic and factorized routing

For suffix capacity M=(70−m)/2, total suffix degree L=t−m/2, d0=local quotient degree, k=L−d0. Route to two fixed size M banks: first [c,Q_old[k−1],...,Q_old[0],zeros], second [P_old,A_lower_ascending,zeros]. Normalize the second bank. An A source at index s=k+a contributes via reversed Q coefficient r to **target s−r**, with r≤k. The target is strictly lower than its source; ascending source order preserves every A coefficient until its last use. Mask each valid source once, perform its entire unconditional multiply-XOR row, then clear the mask. Insert the monic leading coefficient by linear XOR; scale Q_old by c; reverse the first k+1 words; erase k from the highest nonzero numerator and merge the banks. Arithmetic is shared across all degree shapes rather than recompiled for each.

A signed seven-segment pancake factorization converts bidirectional input segments [A,c,Z,P,Q,T1,T2] into [c,rev Q,T1,Z,P,A,T2] through seven prefix flips with lengths d, 2L, 2L−d−1, 2L, M+L, M−1, M+L−d. Zero groups are interchangeable. Compute each length reversibly from degree registers; select the cheaper of enumerated shape permutations and factored flips at compile time. All 7,770 possible (M,L,d) permutations independently checked on labeled coefficient words. The full-size native replay exercises the factorized route on actual field values.

## 3. Exact resource census

| General dynamic fixed-mask research phase oracle | R42 fast | R43 bidirectional |
|---|---:|---:|
| Addressed qubits | 887 | **887** |
| Transcript selector CCX | 92,710,832 | 1,502,002 |
| Transcript routing CCX | included | 236,880 |
| Transcript arithmetic CCX | 5,443,548 | 5,443,548 |
| Total degree CCX | 2,853,012 | 0 |
| Packed selector CCX | 87,066,968 | 2,245,610 |
| Packed routing CCX | included | 2,184,532 |
| Packed arithmetic CCX | 240,785,088 | 1,446,900 |
| Padding CCX | 55,360 | 55,360 |
| Scan CCX | 810,810 | 810,810 |
| **Total CCX** | **429,725,618** | **13,925,642** |

Intermediate shared/parsed route: 64,825,906 CCX at 889 allocated addresses. Final native census exactly matches analytic count: 2,246,152 X; 230,487,406 CX; 13,925,642 CCX; 1,691,368 SWAP; 49,140 CZ; 248,399,708 expanded operations; max wire 886. Static count remains expensive: R39's complete official 900-qubit decoder has 317,271 static T-like gates and 168,219,242 instructions. Different measurement-aware accounting and interface; do not infer a better official score.

## 4. Actual full-size research replay

The forward stream has 6,550,874 records (48,886,764 bytes, SHA-256 ff6002b3c633239d70a13801970750a221531a3671d74efb71dcbaf441e1f6c9); scan stream has 33,189,620 records (200,162,380 bytes, SHA-256 30f797b4fbc0e990f8237dbf7dfb6601f361483fc715c63c8adb8cf28898fb5d). The rank-product macro template has its actual 1,364 literal records. Every macro is expanded by independent C++ into its individual CX/CCX/SWAP/etc gates; no field-operation shortcut. Replay forward, scan, inverse-forward. Exact counts match the static construction.

Two independent 64-lane synthetic validation panels (128 total) with varied correctable weights, including a separate panel covering every possible degree-one through degree-35 first-quotient gap. In addition to zero phase and restoration errors, compare all intermediate forward coefficient words with independently constructed P=sum e_i*x_i*product_(j!=i)(x+x_j) and Q=product_i(x+x_i), padded by x^(35-t); check total degree metadata and every other scratch bit zero. All 128 independent polynomial bank comparisons pass. The native simulator is classical bit-sliced exact signed basis replay, not a 887-qubit arbitrary dense state simulation or physical hardware experiment. This finite sample does not establish universal correctness on GF4096 or official acceptance. Full-size actual stream is reproducible with scripts/benchmark_r43_full_native.py and scripts/r43_native_macro_replay.cpp.

Small actual coherent circuits: 1,079, 13,084, 97,119 valid weighted syndromes at 4/6/8 words respectively. All phases and restorations exact (111,282 basis cases total). All 7,770 routing shapes checked; 17 focused R41/R42/R43 tests pass. R39 and historical R38 415 pinned paths and both compressed/decompressed R39 binary bytes reverified.

## 5. Remaining practical obstacle

Width is now *actually addressed* for the modeled emitted research phase-oracle stream, with margin of two addresses below 889. Official mapping/verification and competitive cost are not. Dominant remaining blocks are repeated scalar-reciprocal transcript arithmetic (5.44M CCX), packed routing/selector (4.43M), and transcript selector/routing (1.74M). The root scan is now comparatively small. Next rational step: replace repeated full suffix inversions with a quadratic-time reversible syndrome-to-rational-pair transform and integrate measurement-aware cleanup with exact branch-phase verification. Continue to require actual official-interface emission and matched verifier scores before promotion.
