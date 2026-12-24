import Std

namespace Mass

/-- A rate, or the lower or upper bound on a mean of certified ratios. -/
def ratio (numerator denominator : Rat) : Option Rat :=
  if denominator = 0 then none else some (numerator / denominator)

theorem defined (x y : Rat) (h : y ≠ 0) : ratio x y = some (x / y) := by
  simp [ratio, h]

theorem zero (x : Rat) : ratio x 0 = none := by simp [ratio]

end Mass
