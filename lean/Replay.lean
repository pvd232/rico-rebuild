import GraphStudy
open GraphStudy

/-- Decode a little-endian binary32 datum exactly in units of 2^-149. -/
def read32 (b : ByteArray) (i : Nat) : Int :=
  let w := b[i]!.toNat + 256*b[i+1]!.toNat + 65536*b[i+2]!.toNat + 16777216*b[i+3]!.toNat
  let e := w / 8388608 % 256
  let f := w % 8388608
  if e == 255 then 2^300 else
  let u := if e == 0 then f else (8388608 + f) <<< (e-1)
  if w ≥ 2147483648 then -(Int.ofNat u) else Int.ofNat u

/-- Recompute all five integer sums, then check the signed Pearson bin. -/
def checkRow (b : ByteArray) (start : Nat) (q : Int) : Bool := Id.run do
  let mut x := 0
  let mut y := 0
  let mut xx := 0
  let mut yy := 0
  let mut xy := 0
  for i in [:5000] do
    let a := read32 b (start+i*4)
    let c := read32 b (start+20000+i*4)
    if a == 2^300 || c == 2^300 then return false
    x := x+a
    y := y+c
    xx := xx+a*a
    yy := yy+c*c
    xy := xy+a*c
  let u := 5000*xx-x*x
  let v := 5000*yy-y*y
  let w := 5000*xy-x*y
  let n := (w.natAbs * 1000000000000)^2
  let d := (u*v).natAbs
  let t := q.natAbs
  return u > 0 && v > 0 && q*w ≥ 0 && t ≤ 1000000000000 &&
         t*t*d ≤ n && n < (t+1)*(t+1)*d

def main (argv : List String) : IO Unit := do
  let [rows, scores] := argv | throw (IO.userError "expected records and scores")
  let b ← IO.FS.readBinFile rows
  let lines ← IO.FS.lines scores
  unless lines.size > 0 && b.size == 40000*lines.size do
    throw (IO.userError "wrong binary panel size")
  for i in [:lines.size] do
    let some q := lines[i]!.toInt? | throw (IO.userError "invalid signed bin")
    unless checkRow b (40000*i) q do
      throw (IO.userError s!"Pearson certificate rejected at row {i}")
  IO.println s!"checked {lines.size}"
