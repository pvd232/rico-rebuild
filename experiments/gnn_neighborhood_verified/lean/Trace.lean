import Neighborhood
import Lean.Data.Json
open Lean Neighborhood

/- Read the raw JSONL so a Python summary cannot replace an epoch. -/
structure Step where
  step : Nat
  n : Nat
  rows : String
  hidden : String
  noise : String
  rng : String
  rng_end : String
  branches : Json
  lr : Json
  hidden_retrieval_max : Float
  total : Float
  delta : Json
  deriving FromJson

def schedule (r : Step) (i : Nat) : Bool :=
  r.step == i+1 && r.n == (if i%14 == 13 then 39 else 128) &&
  r.hidden_retrieval_max == 0 && [r.rows,r.hidden,r.noise,r.rng,r.rng_end].all
    (fun s => s.length == 64)

def paired (u r : Step) (i : Nat) : Bool :=
  schedule u i && schedule r i && u.rows == r.rows && u.hidden == r.hidden &&
  u.noise == r.noise && u.rng == r.rng && u.rng_end == r.rng_end && u.lr == r.lr &&
  (i >= 44 || (u.total == r.total && u.delta == r.delta))

theorem matchedHidden (u r : Step) (i : Nat) (h : paired u r i = true) :
    u.hidden = r.hidden := by
  simp [paired] at h
  grind

def readRows (p : String) : IO (Array Step) := do
  let mut rows := #[]
  for line in (← IO.FS.lines p) do
    let .ok r := Json.parse line >>= fromJson? (α := Step)
      | throw (IO.userError "bad step JSON")
    rows := rows.push r
  return rows

-- The update coefficient depends on the scheduled weight only.
-- Conflicts can change the evidence while leaving the update invariant.
def observe (scheduled : Rat) (flags : List String) : Rat × Nat :=
  (scheduled, flags.length)

theorem diagnosticOnly (scheduled : Rat) (a b : List String) :
    (observe scheduled a).1 = (observe scheduled b).1 := rfl

theorem preserved (scheduled used : Rat) (flags : List String)
    (ok : used = (observe scheduled flags).1) : used = scheduled := ok

theorem sameUpdate {α : Type} (applyStep : Rat → α)
    (scheduled : Rat) (a b : List String) :
    applyStep (observe scheduled a).1 = applyStep (observe scheduled b).1 := rfl

def main (args : List String) : IO Unit := do
  let [arm,base,path] := args | throw (IO.userError "arm U-log arm-log")
  let tags : Array String ← match arm with
    | "U" => pure #[]
    | "B" => pure #["pre"]
    | "C" => pure #["post"]
    | "D" => pure #["pre","post"]
    | _ => throw (IO.userError "unknown arm")
  let u ← readRows base
  let rows ← readRows path
  unless u.size == 224 && rows.size == 224 do
    throw (IO.userError "wrong number of steps")
  let mut counts : Array Nat := Array.replicate tags.size 0
  for i in [:rows.size] do
    let some b := u[i]? | throw (IO.userError "U row")
    let some r := rows[i]? | throw (IO.userError "arm row")
    unless paired b r i && b.branches == Json.mkObj [] do
      throw (IO.userError s!"pair mismatch at {i+1}")
    let .ok entries := r.branches.getObj? | throw (IO.userError "bad branch record")
    unless entries.size == (if i < 44 then 0 else tags.size) do
      throw (IO.userError "branch count")
    if i >= 44 then
      for j in [:tags.size] do
        let .ok branch := r.branches.getObjVal? tags[j]! | throw (IO.userError "missing branch")
        let .ok w := branch.getObjValAs? Float "weight" | throw (IO.userError "missing weight")
        unless w.isFinite && w >= 0 && w <= 1 do throw (IO.userError "invalid weight")
        let .ok used := branch.getObjVal? "weight" | throw (IO.userError "missing applied coefficient")
        let .ok scheduled := branch.getObjVal? "before" | throw (IO.userError "missing scheduled coefficient")
        unless used == scheduled do throw (IO.userError s!"coefficient changed at {i+1}")
        let .ok flags := branch.getObjValAs? (List String) "conflicts"
          | throw (IO.userError "missing diagnostics")
        if !flags.isEmpty then counts := counts.set! j (counts[j]!+1)
  IO.println (Json.mkObj [("arm",toJson arm),("steps",toJson rows.size),
    ("counts",toJson counts),("eligible",toJson (180 : Nat))]).compress
