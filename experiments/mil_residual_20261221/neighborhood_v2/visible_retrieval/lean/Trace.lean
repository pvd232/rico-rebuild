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
  unless u.size == 224 && rows.size >= 70 && rows.size <= 224 do
    throw (IO.userError "wrong number of steps")
  let raw ← IO.FS.lines path
  let mut opposed := 0
  let mut strong := 0
  let mut retained := 0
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
      let .ok row := Json.parse raw[i]! | throw (IO.userError "JSON")
      let .ok mask := row.getObjVal? "visible" | throw (IO.userError "missing mask")
      let .ok n := mask.getObjValAs? Nat "donors" | throw (IO.userError "donors")
      let .ok peak := mask.getObjValAs? Float "masked_max" | throw (IO.userError "hidden probability")
      let .ok kept := mask.getObjValAs? Nat "retained" | throw (IO.userError "retained")
      let .ok support := mask.getObjValAs? Nat "min_support" | throw (IO.userError "support")
      unless n == 1362 && peak == 0 && support > 0 && support*r.n ≤ kept && kept ≤ 96*r.n do
        throw (IO.userError "mask coverage")
      retained := retained + kept
      let .ok blocks := row.getObjVal? "blocks" | throw (IO.userError "blocks")
      let .ok head := blocks.getObjVal? "head" | throw (IO.userError "head")
      let .ok cosine := head.getObjValAs? Float "ref_post" | throw (IO.userError "cosine")
      let .ok reached := head.getObjVal? "reached" | throw (IO.userError "reach")
      let .ok k := reached.getObjValAs? Nat "post" | throw (IO.userError "count")
      unless k == 3 && cosine.isFinite && cosine.abs ≤ 1 do throw (IO.userError "head coverage")
      if cosine < 0 then opposed := opposed + 1
      if cosine < -0.5 then strong := strong + 1
      for j in [:tags.size] do
        let .ok branch := r.branches.getObjVal? tags[j]! | throw (IO.userError "missing branch")
        let .ok w := branch.getObjValAs? Float "weight" | throw (IO.userError "missing weight")
        unless w.isFinite && w >= 0 && w <= 1 do throw (IO.userError "invalid weight")
        if i >= 56 && i < 70 && w == 0 then counts := counts.set! j (counts[j]!+1)
  IO.println (Json.mkObj [("arm",toJson arm),("steps",toJson rows.size),
    ("opposed",toJson opposed),("strong",toJson strong),("retained",toJson retained),
    ("counts",toJson counts),("pause",toJson (counts.any fun n => pause n 14))]).compress
