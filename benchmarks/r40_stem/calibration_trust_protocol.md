# R40.2 non-destructive proof-gradient calibration trust region

Separate fast constrained learning experiment; preserve primary and
the separately attempted full-model trust protocol. Frozen six R39
guarded-uniform model weights. Add 24 real calibration parameters
(6 operator log scales, 18 operator-bit biases) initialized to zero;
no base weights changed. Exact derivative of graph word likelihood
backpropagated through these parameters, counterexample weights 1
wrong-word / 0.1 correct-word. Matched primitive-only and projected
proof+primitive directions, identical 24 attempted updates in six
blocks of four, all primitive rows and 6 sampled DAGs ×8 exact proof
assignments/update. Project proof gradient opposing primitive
gradient as R40.1, then add 0.25 primitive gradient; assert dot
certificate. Normalized SGD LR0.025, hard scale/bias cap ±0.5.
Train seed40009: 36 trace DAGs; 12 disjoint validation from same
generator, plus 12 deeper validation expressions seed40010.
Fresh untouched heldout 48 deeper expressions seed40008.
Accept a block only if both validation word counts nondecrease and
both NLL nonincrease, at least one improves; restore parameters
otherwise. Equal parameters/attempts and diagnostic evaluations;
no heldout selection; actual binary calibration checkpoint for
every arm. Explicitly compare against starting and primitive route.
No proof of OOD guarantee or quantum-specific advantage.
