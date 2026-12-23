import Std

-- Half-open integer square brackets determine a unique scaled magnitude.
def fits (n d q : Nat) : Prop := q*q*d ≤ n ∧ n < (q+1)*(q+1)*d

theorem ordered {n d a b : Nat} (ha : fits n d a) (hb : fits n d b) : b ≤ a := by
  apply Classical.byContradiction
  intro h
  have step : a+1 ≤ b := by omega
  have comp := Nat.mul_le_mul_right d (Nat.mul_le_mul step step)
  exact Nat.not_lt_of_ge (Nat.le_trans comp hb.1) ha.2

theorem uniqueMagnitude {n d a b : Nat} (ha : fits n d a) (hb : fits n d b) :
    a = b := Nat.le_antisymm (ordered hb ha) (ordered ha hb)

theorem rejectZero (n q : Nat) : ¬ fits n 0 q := by simp [fits]

-- A strict difference larger than the sum of error bounds survives rounding.
theorem stableChoice (x y tx ty e : Int)
    (lx : tx - e ≤ x) (uy : y ≤ ty + e) (gap : ty + 2*e < tx) : y < x := by omega




-- All finite binary32 numbers share the unit 2^(-149).
def units (raw : ByteArray) (i : Nat) : Option Int := do
  let p := 4*i
  guard (p+3 < raw.size)
  let n := raw[p]!.toNat + 256 * raw[p+1]!.toNat +
    65536 * raw[p+2]!.toNat + 16777216 * raw[p+3]!.toNat
  let e := n / 8388608 % 256
  guard (e < 255)
  let m := n % 8388608
  let a := if e == 0 then m else (8388608+m) <<< (e-1)
  return if n < 2147483648 then (a : Int) else -(a : Int)

def moments (raw : ByteArray) (i : Nat) : Option (Int × Int) := do
  let mut x : Int := 0
  let mut y : Int := 0
  let mut xx : Int := 0
  let mut yy : Int := 0
  let mut xy : Int := 0
  for j in [:5000] do
    let a ← units raw (5000*i+j)
    let b ← units raw (410000+5000*i+j)
    x := x+a
    y := y+b
    xx := xx+a*a
    yy := yy+b*b
    xy := xy+a*b
  let u := 5000*xx-x*x
  let v := 5000*yy-y*y
  guard (u > 0 && v > 0)
  return (5000*xy-x*y,u*v)

-- The magnitude of the exact Pearson is in [|q|/10^12,(|q|+1)/10^12).
def validScore (c d q : Int) : Prop :=
  d > 0 ∧ (c < 0 → q ≤ 0) ∧ (c ≥ 0 → q ≥ 0) ∧
  fits ((c*1000000000000)^2).toNat d.toNat q.natAbs

instance (c d q : Int) : Decidable (validScore c d q) := by
  unfold validScore fits
  infer_instance

theorem nondegenerate (c d q : Int) (h : validScore c d q) : d > 0 := h.1

theorem sameScore (c d a b : Int) (ha : validScore c d a) (hb : validScore c d b) :
    a = b := by
  have eq := uniqueMagnitude ha.2.2.2 hb.2.2.2
  unfold validScore at ha hb
  omega

def main (args : List String) : IO Unit := do
  let [path, witness] := args | throw (IO.userError "expected two paths")
  let raw ← IO.FS.readBinFile path
  let scores := (← IO.FS.readFile witness).trimAscii.toString.splitOn "\n" |>.toArray
  unless raw.size == 3280000 && scores.size == 82 do throw (IO.userError "bad shape")
  let mut total : Int := 0
  for i in [:82] do
    let some (c,d) := moments raw i | throw (IO.userError "undefined Pearson")
    let some q := scores[i]!.toInt? | throw (IO.userError "bad witness")
    unless decide (validScore c d q) do throw (IO.userError "unverified Pearson")
    total := total + q
  IO.println total
