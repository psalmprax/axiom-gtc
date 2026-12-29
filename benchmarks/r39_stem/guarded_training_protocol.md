# R39.1 guard destructive learning with independent proof validation

R39 primary high-LR feedback and uniform replay damaged several heldout
arms. Preserve every result. Evaluate a separate low-LR proof-guarded
experiment from the same six immutable R37 starting checkpoints.
Generate training curriculum with seed39006 and split each family
6/2 into 36 trace-training expressions and 12 validation-only expressions.
No validation traces enter gradient sampling. New untouched heldout
panel seed39005, 48 combined topology DAGs, distinct expression identities.

Matched two modes (uniform and trace-feedback) each attempt 300
full-model AdamW updates (12 blocks of25 × batch32), LR0.00015; same
diagnostic curriculum and sample budget. Feedback uses the existing
failed-trace weighted mixture. The independent exact validation evaluator
is consulted after each block: admit weights only when exact-word
accuracy does not decrease and word-distribution NLL strictly improves.
On rejection restore both model and optimizer moments/step. Every block
consumes the same attempt budget regardless of acceptance. Starting
checkpoint is eligible. No heldout evaluation before the final
checkpoint is selected. Save accepted checkpoint binary and record
every rejected block, validation metrics, sample SHA, accepted-update
count. Compare all six models, same architecture/parameter count.
This guards the training objective, not universal OOD performance,
and cannot claim an improvement if heldout results regress.
