# AXIOM-IR R3 finite-field proposals

The experimental `axiom_ir_orbit` module generates the simultaneous Frobenius
orbit of the two operands and applies the inverse to the output in the original
coordinate maps. These operations preserve the term count. A second diagnostic
selects a full row minor by binary elimination and computes its integer
determinant by fraction-free elimination.

On the R2 GF12 and GF24 tensors, every flattening has a minor of determinant
+1 or -1. Integral lifts agreeing entrywise modulo two therefore have full
matrix row rank in these coordinates. This says nothing stronger about the
minimum number of bilinear products. The LOOP panel independently certifies
all 36 lowered cases and retains both incumbents.

Run `PYTHONPATH=src python -m unittest discover -s tests -p test_axiom_ir_orbit.py`.
