import GraphStudy
import Lean
open Lean in
run_cmd do
  for name in [``GraphStudy.self_zero, ``GraphStudy.constant_mean, ``GraphStudy.undefined_panel,
               ``GraphStudy.no_self, ``GraphStudy.no_hidden, ``GraphStudy.bin_unique] do
    for ax in ← collectAxioms name do
      unless [``propext, ``Quot.sound, ``Classical.choice].contains ax do
        throwError "unexpected axiom {ax}"
  logInfo "checked six theorems"
