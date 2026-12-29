# R40.1 counterexample-gradient conflict projection and dual-domain guard

Primary R40 direct proof gradient improves some arms but still permits
unseen word-accuracy regressions despite one-domain validation (notably
product seed1). Preserve every result. Start again from the same
six R39 guarded-uniform checkpoints. Train-only seed40004: 36 trace
DAGs, 12 disjoint simpler validation DAGs. A second 12-expression
validation fold uses the deeper family generator seed40005, first two
of each family; no validation gradients. Fresh untouched deeper heldout
seed40006, 48 expression DAGs, distinct identities.

Both arms attempt 12 full-model updates, four 3-update blocks, all
1,152 primitive prompts per attempt; same 6 sampled training DAGs ×8
assignments. Compute separate full parameter gradients of primitive
binary loss and direct graph likelihood on exact counterexamples
(wrong-word assignments weight1, correct ones weight0.1).
Primitive control uses g_primitive. Proof route removes the component
of g_proof opposing g_primitive whenever dot(g_proof,g_primitive)<0,
then adds 0.25*g_primitive. This mathematically guarantees a
nonnegative directional derivative for primitive loss before stepping.
Normalize chosen gradient to norm ≤1; plain SGD LR0.0005 avoids Adam
preconditioner violating that projection. Both arms compute both
gradients (equal throughput budget). Optional rollback after each block
requires word hits nondecrease AND NLL nonincrease on both validation
folds, strict improvement on at least one fold; restore exact starting
weights otherwise. No heldout evaluation before selection.
Report actual accepted updates, gradient conflicts and dot-product
certificate, heldout metrics including regressions, actual binary
checkpoints and replay. No claim that training-domain trust guarantees
unseen performance.
