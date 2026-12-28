# R36 supplemental fixed-query-budget control

This protocol is separate from the already frozen primary panel, whose realized
Grover stopping time supplies a variable classical comparator budget. That
comparison is informative but cannot alone establish equal-budget superiority.

Before generating the supplemental cases, fix independent reachable target
seeds 38001–38012 with the same width/length/prior design as the primary panel
(3x4 uniform, 3x6 skewed, 4x4 parity-mixed). Use actual dense coherent simulation
for both amplitude preservation and randomized measurement. For each of the
12 cases, run 24 trials at each total conceptual phase-oracle + verification
query budget 16, 64, 256. Trial seed = 39000 + 1000*budget_index + 100*case + trial.
The scheduler uses no marked count/mass. Its next uniformly random number of
iterations is capped so an independent final verifier call fits within the
remaining budget; it stops after 24 rounds or budget exhaustion. Classical iid
search receives the same fixed budget. Count all successes and failures, actual
queries, and end-to-end dense/DP construction. This control does not alter the
primary panel or imply oracle construction/quantum hardware is free.
