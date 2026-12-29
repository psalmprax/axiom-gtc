# R37 fresh depth-three transfer challenge
Frozen after the first learned-composition runs show improvement; this is a
new, entirely untrained expression depth but not independently blind to model
developers. No retraining, checkpoint selection or tuning on this panel.
Use all 6^3 ordered primitive operator triples, 24 random distinct
(a,b,c,d,query-bit) tuples per triple from the 8^4*3 possibilities, seed 37370.
No depth-three expression exists in training or validation. Prefix
"aba x bba a abb n baa c " has exactly 24 characters, within the archived model
context. Exact independent bit-level parser tests labels. The frozen
primitive-trained model's predicted 8-state distribution after its first
operator is multiplied by a row-stochastic 8x8 transition kernel for the
second operator and queried using the third operator's bit probabilities.
No symbolic labels in inference, no intermediate argmax. Compare each frozen
matched arm to direct binary-conditioned 24-token inference on same prompts,
with macro triple accuracy/NLL and per-triple scores. Reuse weights selected
solely on prior depth-two validation; all receipts preserve checkpoints.
This tests depth generalization under explicit known grammar, not unseen atomic
primitive values or open-ended STEM. The exact table solver remains separate.
