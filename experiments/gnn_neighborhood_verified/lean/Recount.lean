import Neighborhood
import Lean.Data.Json
open Lean Neighborhood

-- The input is a pair of ordered banks of FIT IDs. Count independently in Lean.
structure Banks where
  targets : Array (Array Nat)
  proposed : Array (Array Nat)
  deriving FromJson

def valid (row : Array Nat) (size root : Nat) : Bool := Id.run do
  if row.size != size then return false
  let mut seen : Std.HashSet Nat := {}
  for j in row do
    if j >= 1703 || j == root || seen.contains j then return false
    seen := seen.insert j
  return true

def recount (b : Banks) : Option Nat := do
  guard (b.targets.size == 1703 && b.proposed.size == 1703)
  let mut total := 0
  for i in [:1703] do
    let y ← b.targets[i]?
    let z ← b.proposed[i]?
    guard (valid y 96 i && valid z 16 i)
    total := total + hitCount y.toList z.toList
  return total

def main (args : List String) : IO Unit := do
  let [path] := args | throw (IO.userError "expected ordered banks")
  let raw ← IO.FS.readFile path
  let .ok b := (Json.parse raw >>= fromJson? (α := Banks))
    | throw (IO.userError "invalid bank JSON")
  let some n := recount b | throw (IO.userError "invalid inclusion or ordering")
  IO.println n
