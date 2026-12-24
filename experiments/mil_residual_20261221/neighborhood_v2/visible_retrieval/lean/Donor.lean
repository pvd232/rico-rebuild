import Neighborhood
open Neighborhood

def units (bits : Nat) : Nat :=
  let e := bits / 8388608
  let m := bits % 8388608
  if e == 0 then m else (8388608 + m) <<< (e-1)

def checkRank (r : List Nat) (v : Array Nat) : Bool := Id.run do
  if r.length != 16 || r.eraseDups.length != 16 || v.size != 1703 then return false
  let mut lo := 1065353216
  for i in r do
    if i ≥ 1703 then return false
    lo := min lo v[i]!
  let mut s := 0
  for i in [:1703] do
    let b := v[i]!
    if b > 1065353216 || (b ≥ lo && !r.contains i) then return false
    s := s + units b
  return (s - 2^149 + (2^149 - s)) * 1000000 ≤ 2^149

def parse (s : String) : IO (List Nat) := do
  let some xs := (s.splitOn " ").mapM String.toNat? | throw (IO.userError "digits")
  pure xs

def main (args : List String) : IO Unit := do
  let [path] := args | throw (IO.userError "expected donor witness")
  let lines ← IO.FS.lines path
  unless lines.size == 410 do throw (IO.userError "query count")
  let mut u := 0
  let mut c := 0
  let mut shared := 0
  let mut tv := 0
  for i in [:82] do
    let t ← parse lines[5*i]!
    let a ← parse lines[5*i+1]!
    let b ← parse lines[5*i+2]!
    let x := (← parse lines[5*i+3]!).toArray
    let y := (← parse lines[5*i+4]!).toArray
    unless t.length == 96 && t.eraseDups.length == 96 && t.all (· < 1703) &&
           checkRank a x && checkRank b y do throw (IO.userError s!"invalid ranks {i}")
    u := u + hitCount t a
    c := c + hitCount t b
    shared := shared + hitCount a b
    for j in [:1703] do
      let p := units x[j]!
      let q := units y[j]!
      tv := tv + (p-q) + (q-p)
  IO.println s!"{u} {c} {shared} {tv * 10^12 / (82 * 2^150)}"
