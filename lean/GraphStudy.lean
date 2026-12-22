import Std

namespace GraphStudy

def average (total count : Rat) : Option Rat :=
  if count = 0 then none else some (total / count)

def paired (treated control count : Rat) : Option Rat :=
  if count = 0 then none else some ((treated - control) / count)

theorem self_zero (t n : Rat) (hn : n ≠ 0) : paired t t n = some 0 := by
  simp [paired, hn, Rat.sub_self, Rat.div_def, Rat.zero_mul]

theorem constant_mean (t n : Rat) (hn : n ≠ 0) : average (t * n) n = some t := by
  simp [average, hn, Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel]

theorem undefined_panel (a b : Rat) : paired a b 0 = none := by simp [paired]

def eligible (hidden : List Nat) (root donor : Nat) : Bool :=
  donor != root && !(hidden.contains donor)

theorem no_self (h : List Nat) (r : Nat) : eligible h r r = false := by simp [eligible]

theorem no_hidden (h : List Nat) (r d : Nat) (hd : d ∈ h) :
    eligible h r d = false := by simp [eligible, hd]

def inBin (num den q : Nat) : Prop :=
  0 < den ∧ q*q*den ≤ num ∧ num < (q+1)*(q+1)*den

theorem bin_unique (num den a b : Nat) (ha : inBin num den a) (hb : inBin num den b) :
    a = b := by
  have bound (u v : Nat) (hu : inBin num den u) (hv : inBin num den v) : v ≤ u := by
    apply Nat.le_of_not_lt
    intro h
    have m := Nat.mul_le_mul_right den (Nat.mul_le_mul h h)
    exact (Nat.not_lt_of_ge (Nat.le_trans m hv.2.1)) hu.2.2
  exact Nat.le_antisymm (bound b a hb ha) (bound a b ha hb)

end GraphStudy
