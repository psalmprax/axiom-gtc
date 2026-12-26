set_option autoImplicit false
set_option linter.unusedVariables false
set_option warningAsError true

-- General algebraic cancellation from explicit axioms, no finite enumeration.
theorem left_cancellation (G : Type) (op : G → G → G) (e : G) (inv : G → G)
    (assoc : ∀ a b c, op (op a b) c = op a (op b c))
    (left_id : ∀ a, op e a = a) (left_inv : ∀ a, op (inv a) a = e)
    (a b c : G) (h : op a b = op a c) : b = c := by
  calc
    b = op e b := Eq.symm (left_id b)
    _ = op (op (inv a) a) b := congrArg (fun z => op z b) (Eq.symm (left_inv a))
    _ = op (inv a) (op a b) := assoc (inv a) a b
    _ = op (inv a) (op a c) := congrArg (fun z => op (inv a) z) h
    _ = op (op (inv a) a) c := Eq.symm (assoc (inv a) a c)
    _ = op e c := congrArg (fun z => op z c) (left_inv a)
    _ = c := left_id c

-- Composition of arbitrary multiplication-preserving maps.
theorem homomorphism_composition
    (A B C : Type) (opA : A → A → A) (opB : B → B → B) (opC : C → C → C)
    (f : A → B) (g : B → C)
    (hf : ∀ x y, f (opA x y) = opB (f x) (f y))
    (hg : ∀ x y, g (opB x y) = opC (g x) (g y))
    (x y : A) : g (f (opA x y)) = opC (g (f x)) (g (f y)) :=
  Eq.trans (congrArg g (hf x y)) (hg (f x) (f y))

-- Continuity as inverse-image preservation of opens, arbitrary underlying sets.
theorem continuity_composition (A B C : Type)
    (openA : (A → Prop) → Prop) (openB : (B → Prop) → Prop) (openC : (C → Prop) → Prop)
    (f : A → B) (g : B → C)
    (hf : ∀ U, openB U → openA (fun x => U (f x)))
    (hg : ∀ U, openC U → openB (fun x => U (g x)))
    (U : C → Prop) (hU : openC U) : openA (fun x => U (g (f x))) :=
  hf (fun y => U (g y)) (hg U hU)

-- Exact cross-multiplied tail bounds; these are natural-number lemmas,
-- not a full real-analysis formalization of convergence.
theorem reciprocal_tail (c q p N d n : Nat)
    (hn : N ≤ n) (h : c*q < p*(N+d)) : c*q < p*(n+d) :=
  Nat.lt_of_lt_of_le h (Nat.mul_le_mul_left p (Nat.add_le_add_right hn d))

theorem square_tail (c q p N d n : Nat)
    (hn : N ≤ n) (h : c*q < p*((N+d)*(N+d))) : c*q < p*((n+d)*(n+d)) :=
  Nat.lt_of_lt_of_le h (Nat.mul_le_mul_left p (Nat.mul_le_mul (Nat.add_le_add_right hn d) (Nat.add_le_add_right hn d)))

theorem geometric_tail (c q p N n : Nat)
    (hn : N ≤ n) (h : c*q < p*(2^N)) : c*q < p*(2^n) :=
  Nat.lt_of_lt_of_le h (Nat.mul_le_mul_left p (Nat.pow_le_pow_right (by decide : 2 > 0) hn))
