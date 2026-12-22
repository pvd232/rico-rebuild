import Std

/-! Integer certificate for decimal gradient summaries. The candidate fractions
share denominator d within a batch. All operations are exact Nat arithmetic. -/
namespace Cert
def scale : Nat := 10^24
def precision : Nat := 10^9

structure Block where
  r : Nat
  g : Nat
  neg : Bool
  z : Nat
  kept : Nat

structure Batch where
  step : Nat
  c : Nat
  d : Nat
  blocks : List Block
  lower : List Nat
  loggedVeto : Bool

def ok (c d : Nat) (b : Block) : Bool :=
  let budget := b.r * scale^2 * d
  let conflict := 8 * c * b.g * b.z * b.kept
  decide (0 < b.r ∧ 0 < b.g ∧ b.z ≤ scale ∧ 4*c*b.g ≤ b.r*scale ∧
    b.kept ≤ d ∧ d ≤ 2*b.kept ∧
    (if b.neg then conflict ≤ budget ∧ (b.kept = d ∨ conflict = budget)
     else b.kept = d))

def reject (b : Block) : Bool := b.neg && decide (scale < 2*b.z)

def amplitude (p : Nat) (a : Batch) (b : Block) : Nat :=
  match p with
  | 0 => if a.loggedVeto then 0 else a.d
  | 1 => if reject b then 0 else a.d
  | 2 => if b.kept == a.d then a.d else 0
  | _ => b.kept

def bounded (a : Batch) (p k : Nat) : Bool :=
  let x := (a.c * precision)^2 * (a.blocks.map fun b => (amplitude p a b * b.g)^2).sum
  let y := (a.d * scale)^2 * (a.blocks.map fun b => b.r^2).sum
  decide (k^2*y ≤ x ∧ x < (k+1)^2*y)

def valid (a : Batch) : Bool :=
  decide (a.c > 0 ∧ a.c ≤ scale ∧ a.d > 0 ∧ a.blocks.length = 12 ∧ a.lower.length = 4) &&
  (a.blocks.all (ok a.c a.d)) && (a.blocks.any reject == a.loggedVeto) &&
  ((List.range 4).all fun p => bounded a p (a.lower[p]?.getD 0))

def total (xs : List Batch) : List Nat :=
  ((List.range 4).map fun p => (xs.map fun a => a.lower[p]?.getD 0).sum) ++
  [(xs.filter (fun a => a.loggedVeto)).length,
   (xs.flatMap (fun a => a.blocks.filter reject)).length,
   (xs.flatMap (fun a => a.blocks.filter (fun b => b.kept < a.d))).length,
   (xs.filter (fun a => a.blocks.all (fun b => b.kept = a.d))).length]

end Cert
