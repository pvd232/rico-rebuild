import Std

namespace Neighborhood

-- Candidate IDs, response donors and evaluation outcomes have different domains.
abbrev Fit := Fin 1703
def readDonor {α : Type} (hidden : Fit → Bool) (root : Fit)
    (values : Fit → α) (j : Fit) : Option α :=
  if hidden j || j == root then none else some (values j)

theorem noSelf {α : Type} (h : Fit → Bool) (i : Fit) (x : Fit → α) :
    readDonor h i x i = none := by simp [readDonor]

theorem noHidden {α : Type} (h : Fit → Bool) (r j : Fit) (x : Fit → α)
    (hj : h j = true) : readDonor h r x j = none := by simp [readDonor, hj]

-- Composition covers both hops only if all response reads go through readDonor.
theorem invariant {α β : Type} (h : Fit → Bool) (r : Fit) (x y : Fit → α)
    (agree : ∀ j, h j = false → j ≠ r → x j = y j)
    (encode : (Fit → Option α) → β) :
    encode (readDonor h r x) = encode (readDonor h r y) := by
  apply congrArg encode
  funext j
  by_cases eq : j = r
  · subst j; simp [readDonor]
  · cases hj : h j with
    | true => simp [readDonor, hj]
    | false => simp [readDonor, hj, agree j hj eq]

def hitCount (truth prediction : List Nat) : Nat :=
  (prediction.filter fun j => truth.contains j).length

theorem bounded (truth prediction : List Nat) :
    hitCount truth prediction ≤ prediction.length := by
  exact List.length_filter_le _ _

-- Exact metrics. Zero denominators have no value.
def fraction (hits total : Rat) : Option Rat :=
  if total = 0 then none else some (hits / total)

def difference (treated control : Rat) : Option Rat :=
  some (treated - control)

def slack (reference first second : Rat) : Option Rat :=
  some (reference - 4 * (first + second))

theorem undefinedRate (n : Rat) : fraction n 0 = none := by simp [fraction]
theorem quarterBudget (r a b s : Rat) (hs : slack r a b = some s)
    (nonneg : 0 ≤ s) : 4 * (a + b) ≤ r := by
  simp [slack] at hs
  grind

def pause (suppressed offered : Nat) : Bool :=
  decide (offered = 0 ∨ 2 * suppressed > offered)
theorem strictHalf (n : Nat) : pause n (2*n+1) = false := by
  simp [pause]
theorem epochFive (n : Nat) : pause n 14 = true ↔ n ≥ 8 := by
  simp [pause]; omega

theorem completeBank (i : Fit) (h : Fit → Bool) (x : Fit → Nat)
    (j : Fit) (v : Nat) (p : readDonor h i x j = some v) :
    h j = false ∧ j ≠ i ∧ x j = v := by
  simp [readDonor] at p
  grind

end Neighborhood
#print axioms Neighborhood.invariant
#print axioms Neighborhood.quarterBudget
#print axioms Neighborhood.bounded
#print axioms Neighborhood.epochFive
