# R40 preregistration: resident-budget streamed coherent elimination

Base 878dd88802321120ae9b073b5e16820869df1c22; R39 frozen.
Hypothesis: R39's peak logical entries grow because original recipe tables
and class-expanded products are materialized. Exact bucket elimination
can instead evaluate original recipes symbolically, multiply per-assignment
inside a scalar streamed kernel, and allocate only the final output table.
An independently audited liveness schedule counts all retained intermediate
coefficient entries, newly allocated output and bounded scalar registers.
No query or history is mixed or truncated.

A fixed absolute resident logical budget governs a group. "Logical entry"
means one complex-center/error factor coefficient (three binary64 scalars)
or a complex state coefficient when explicitly indicated. Numeric recipe
metadata/indices, Python objects and runtime RSS are separate. A native
streaming kernel must expose a checked portable fallback and explicit refusal.
Choose query partition chunks/slices by structural liveness/work preflight,
never by observed answer. Restrict exact query offsets and partition maps,
reuse chart and plan, sum every cut assignment with bounded accumulators.
Do not claim actual process memory from logical entries alone.

Primary frozen panel: all 42 R39 cases, 540 requested readouts, gate streams
unchanged. Equal configured caps for R38, R39-B, R40:
- tight: 8,192 resident logical entries and max table <=8,192;
- moderate: 65,536 resident entries and max table <=65,536;
- old loose reference: 524,288 resident entries and max table <=65,536.
Fixed work allowance 12M per scalar query (aggregate group allowance <=100M).
Report earlier route cap accounting differences (R38 excluded temporary union
product; R39 included product but eagerly stored recipe tables; affine counted
state coefficients). Compare only explicit logical accounting and measure
child-process maximum RSS where practical, including all route overhead.
Do not hide lower admission under tight cap, compare common admitted cases.

Fresh hard panel: seeds 40000..40005 from the unchanged R39 non-tree/dense
generator, plus 40006..40011 wide local generator (24–128 wires). Same
query counts, distinct seeds. Independent strongest available Aer dense/MPS
(physical and DFS layouts) and native gate tensor benchmark; all refusals
and timeouts retained. Check frozen cases against existing independent
Aer/tree/gate receipts. Holdout seeds 40100..40105 untouched until policy
fixed. Verify every admitted overlapping readout within 1e-8 and retained
certified enclosure. Detect cap tampering and partition/slice errors.
Report timing including planning and per-query/group execution; distinguish
native acceleration, actual proof-preserving memory reduction and any
tradeoffs. No universal superiority claim.

Diagnostic budget ladder (post tight replay, separate from primary equal-cap
comparison): all three original 64-wire trees and all three existing
64/96/128-wide local circuits, caps 4,096 and 2,048. Use the same frozen
algorithm without fitting. Report all outcomes and increased compute when
additional query chunks/slices are required.
