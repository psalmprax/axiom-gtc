# Supplemental strong classical witness baseline

This supplementary comparison is fixed before execution: use all 16 primary
cases, including both scale cases and empty/all-marked controls. Split each
word at floor(L/2); enumerate the suffix half backward from the target using
CNOT involutions, retaining the first suffix for each midpoint. Enumerate
prefixes in lexicographic order from the identity until a midpoint joins.
Return one exact independently verified witness, or an exact no-solution
result after exhausting both half searches. No gate-order tuning. Charge
both halves, report enumerated words, distinct midpoints and measured time.
This is a direct witness baseline (not a weighted count). Compare with the
already measured full count-table direct sampler and lexicographic first
baseline. No quantum timing or new speed claim.
