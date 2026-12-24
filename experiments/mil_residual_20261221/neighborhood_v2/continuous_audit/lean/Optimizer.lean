import Std

/- These are checks on observed counters. Their scope excludes the CUDA kernels. -/
def clocks (n : Nat) (values : List Nat) : Bool :=
  values.length == 203 &&
  ((values.take 175).all (· == 14*n)) &&
  (values[175]? == some n) &&
  ((values.drop 176).all (· == 14*(25+n)))

theorem clockCount (n : Nat) (vs : List Nat) (h : clocks n vs = true) :
    vs.length = 203 := by
  simp [clocks] at h
  exact h.1.1.1

def main (args : List String) : IO Unit := do
  let [path] := args | throw (IO.userError "counter path")
  let lines ← IO.FS.lines path
  unless lines.size == 2 do throw (IO.userError "expected U and C")
  for line in lines do
    let some values := (line.splitOn " ").mapM String.toNat? | throw (IO.userError "clock")
    unless clocks 16 values do throw (IO.userError "optimizer schedule")
  IO.println 406
