import Std

/- One row per step and block. The Python adapter emits unsigned binary32
   magnitude bits, the cosine sign and the exact binary64 offer as a fraction.
   Each finite binary32 magnitude is an integer multiple of 2^(-149). -/
namespace Route

def scale : Nat := 2^149

def units (bits : Nat) : Nat :=
  let e := bits / 8388608
  let m := bits % 8388608
  if e == 0 then m else (8388608 + m) <<< (e-1)

def ok (r g neg z n d t : Nat) : Prop :=
  t*d ≤ n*scale ∧ 4*t*g ≤ r*scale ∧
  (neg = 1 → 8*t*g*z ≤ r*scale^2)

instance (r g neg z n d t : Nat) : Decidable (ok r g neg z n d t) := by
  unfold ok
  infer_instance

theorem downward {r g neg z n d s t : Nat} (h : ok r g neg z n d t) (le : s ≤ t) :
    ok r g neg z n d s := by
  refine ⟨Nat.le_trans (Nat.mul_le_mul_right d le) h.1, ?_, ?_⟩
  · exact Nat.le_trans (Nat.mul_le_mul_right g (Nat.mul_le_mul_left 4 le)) h.2.1
  · intro hn
    exact Nat.le_trans (Nat.mul_le_mul_right z (Nat.mul_le_mul_right g
      (Nat.mul_le_mul_left 8 le))) (h.2.2 hn)

theorem upper {r g neg z n d next t : Nat} (h : ¬ok r g neg z n d next)
    (ht : ok r g neg z n d t) : t < next := by
  exact Nat.lt_of_not_ge fun le => h (downward ht le)

def numeric (i step b rb gb neg zb n d w : Nat) : Option (Nat × Nat × Nat × Nat) := do
  guard (step = 45 + i / 12 ∧ b = i % 12 ∧ neg ≤ 1 ∧ 0 < d ∧ n ≤ d)
  guard (rb < 2139095040 ∧ gb < 2139095040 ∧ zb ≤ 1065353216 ∧ w ≤ 1065353216)
  let r := units rb
  let g := units gb
  let z := units zb
  guard (r > 0 ∧ g > 0)
  guard (ok r g neg z n d (units w))
  guard (¬ok r g neg z n d (units (w+1)))
  let reduced := decide (r*d < 4*n*g ∨ (neg = 1 ∧ r*scale*d < 8*n*g*z))
  return (if reduced then 1 else 0, if w = 0 then 1 else 0, (units w * g)^2, (scale * r)^2)

def row (i : Nat) (line : String) : Option (Nat × Nat × Nat × Nat) := do
  let [step,b,rb,gb,neg,zb,n,d,w] ← (line.splitOn " ").mapM String.toNat?
    | none
  numeric i step b rb gb neg zb n d w

end Route

def main (args : List String) : IO Unit := do
  let [path,ratios] := args | throw (IO.userError "expected ordered coefficient records")
  let rows ← IO.FS.lines path
  unless rows.size == 2160 do throw (IO.userError "incomplete C")
  let floors ← IO.FS.lines ratios
  unless floors.size == 180 do throw (IO.userError "missing floor")
  let mut a := 0
  let mut b := 0
  let mut total := 0
  let mut fifthTotal := 0
  let mut reduced := 0
  let mut fifth := 0
  let mut zeros := 0
  for i in [:rows.size] do
    let some (k,v,x,y) := Route.row i rows[i]! | throw (IO.userError s!"invalid coefficient at {i}")
    a := a+x
    b := b+y
    if i % 12 == 11 then
      let some q := floors[i/12]!.toNat? | throw (IO.userError "invalid floor")
      unless q^2*b ≤ a*10^18 ∧ a*10^18 < (q+1)^2*b do throw (IO.userError "norm")
      total := total+q
      if 144 ≤ i && i < 312 then fifthTotal := fifthTotal+q
      a := 0
      b := 0
    reduced := reduced + k
    zeros := zeros + v
    if 144 ≤ i && i < 312 then fifth := fifth+k
  IO.println s!"{reduced} {fifth} {zeros} {total} {fifthTotal}"
