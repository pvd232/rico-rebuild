import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! Raw, pre-optimizer gradients in one fixed minibatch.
The ceiling c is fixed BEFORE applying the conflict rule. Every allowed
auxiliary increment is a nonnegative scalar multiple of the original gradient.
No cross-block transfer, vector rotation, or base-gradient masking is allowed. -/

open scoped RealInnerProductSpace

namespace GradientMass
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Per-block first-order response guarantee and coefficient limits. -/
def Safe (r g : E) (c t : ℝ) : Prop :=
  0 ≤ t ∧ t ≤ c ∧ 7 / 8 * ‖r‖ ^ 2 ≤ ⟪r, r + t • g⟫

/-- The largest feasible coefficient. The negative branch has a positive divisor. -/
noncomputable def best (r g : E) (c : ℝ) : ℝ :=
  if ⟪r,g⟫ < 0 then min c (‖r‖ ^ 2 / (-(8 * ⟪r,g⟫))) else c

theorem safe_iff (r g : E) (c t : ℝ) :
    Safe r g c t ↔ 0 ≤ t ∧ t ≤ best r g c := by
  unfold Safe best
  rw [inner_add_right, real_inner_self_eq_norm_sq, real_inner_smul_right]
  split
  · rename_i h
    have hp : 0 < -(8 * ⟪r,g⟫) := by linarith
    rw [le_min_iff, le_div_iff₀ hp]
    constructor
    · rintro ⟨ht, htc, hfloor⟩
      exact ⟨ht, htc, by linarith⟩
    · rintro ⟨ht, htc, hmax⟩
      exact ⟨ht, htc, by linarith⟩
  · rename_i h
    constructor
    · exact fun h' => ⟨h'.1, h'.2.1⟩
    · rintro ⟨ht, htc⟩
      exact ⟨ht, htc, by linarith [sq_nonneg ‖r‖, mul_nonneg ht (le_of_not_gt h)]⟩

theorem best_safe (r g : E) {c : ℝ} (hc : 0 ≤ c) : Safe r g c (best r g c) := by
  rw [safe_iff]
  refine ⟨?_, le_rfl⟩
  unfold best
  split
  · rename_i h
    exact le_min hc (div_nonneg (sq_nonneg _) (by linarith))
  · exact hc

theorem best_capped (r g : E) {c : ℝ} (hc : 0 ≤ c) (cap : c * ‖g‖ ≤ ‖r‖ / 4) :
    ‖best r g c • g‖ ≤ ‖r‖ / 4 := by
  have h := best_safe r g hc
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg h.1]
  exact le_trans (mul_le_mul_of_nonneg_right h.2.1 (norm_nonneg _)) cap

/-- The legacy cosine cutoff is sufficient when both norms are nonzero.
The dot-product formulation handles zero norms without dividing. -/
theorem cutoff_sufficient (r g : E) {c : ℝ} (hc : 0 ≤ c)
    (cap : c * ‖g‖ ≤ ‖r‖ / 4) (angle : -(‖r‖ * ‖g‖) / 2 ≤ ⟪r,g⟫) :
    Safe r g c c := by
  refine ⟨hc, le_rfl, ?_⟩
  rw [inner_add_right, real_inner_self_eq_norm_sq, real_inner_smul_right]
  linarith [mul_le_mul_of_nonneg_left angle hc, mul_le_mul_of_nonneg_left cap (norm_nonneg r)]

/-- Any baseline derivative is preserved up to a known additive bound. -/
theorem base_bound (r g base : E) {c t : ℝ} (h : Safe r g c t) :
    ⟪r, base⟫ - ‖r‖ ^ 2 / 8 ≤ ⟪r, base + t • g⟫ := by
  have h' := h.2.2
  rw [inner_add_right, real_inner_self_eq_norm_sq] at h'
  rw [inner_add_right]
  linarith

/-- Even the most adverse direction can retain half the proposed coefficient. -/
theorem at_least_half (r g : E) {c : ℝ} (hc : 0 ≤ c) (cap : c * ‖g‖ ≤ ‖r‖ / 4) :
    c / 2 ≤ best r g c := by
  have low : -(‖r‖ * ‖g‖) ≤ ⟪r,g⟫ := neg_le_of_abs_le (abs_real_inner_le_norm r g)
  have h : Safe r g c (c / 2) := by
    refine ⟨by linarith, by linarith, ?_⟩
    rw [inner_add_right, real_inner_self_eq_norm_sq, real_inner_smul_right]
    linarith [mul_le_mul_of_nonneg_left low hc, mul_le_mul_of_nonneg_left cap (norm_nonneg r)]
  exact ((safe_iff r g c _).mp h).2

/-- A binary mask retains the full offer precisely when it satisfies the floor. -/
noncomputable def binary (r g : E) (c : ℝ) : ℝ :=
  if -(‖r‖ ^ 2) / 8 ≤ c * ⟪r,g⟫ then c else 0

theorem binary_optimal (r g : E) {c : ℝ} (hc : 0 ≤ c) :
    Safe r g c (binary r g c) ∧ (binary r g c = 0 ∨ binary r g c = c) ∧
      ∀ t, Safe r g c t → (t = 0 ∨ t = c) → t ≤ binary r g c := by
  unfold binary
  split
  · rename_i h
    refine ⟨⟨hc, le_rfl, ?_⟩, Or.inr rfl, fun _ ht _ => ht.2.1⟩
    rw [inner_add_right, real_inner_self_eq_norm_sq, real_inner_smul_right]
    linarith
  · rename_i h
    refine ⟨⟨le_rfl, hc, ?_⟩, Or.inl rfl, ?_⟩
    · rw [inner_add_right, real_inner_self_eq_norm_sq, real_inner_smul_right]
      linarith [sq_nonneg ‖r‖]
    · intro t ht ht'
      rcases ht' with hzero | heq
      · exact le_of_eq hzero
      · have hfloor := ht.2.2
        rw [heq, inner_add_right, real_inner_self_eq_norm_sq, real_inner_smul_right] at hfloor
        linarith

/-- Scalar optimality implies a global maximum for the separable, linearized
auxiliary improvement. Blocks can have different parameter dimensions. -/
theorem optimal_sum {ι : Type*} {V : ι → Type*}
    [∀ i, NormedAddCommGroup (V i)] [∀ i, InnerProductSpace ℝ (V i)]
    (s : Finset ι) (r g : ∀ i, V i) (c : ι → ℝ) (hc : ∀ i ∈ s, 0 ≤ c i) :
    (∀ i ∈ s, Safe (r i) (g i) (c i) (best (r i) (g i) (c i))) ∧
    ∀ t : ι → ℝ, (∀ i ∈ s, Safe (r i) (g i) (c i) (t i)) →
      ∑ i ∈ s, ⟪g i, t i • g i⟫ ≤
      ∑ i ∈ s, ⟪g i, best (r i) (g i) (c i) • g i⟫ := by
  refine ⟨fun i hi => best_safe _ _ (hc i hi), ?_⟩
  intro t ht
  apply Finset.sum_le_sum
  intro i hi
  rw [real_inner_smul_right, real_inner_smul_right, real_inner_self_eq_norm_sq]
  exact mul_le_mul_of_nonneg_right ((safe_iff _ _ _ _).mp (ht i hi)).2 (sq_nonneg _)

end GradientMass

#print axioms GradientMass.safe_iff
#print axioms GradientMass.best_safe
#print axioms GradientMass.best_capped
#print axioms GradientMass.cutoff_sufficient
#print axioms GradientMass.base_bound
#print axioms GradientMass.at_least_half
#print axioms GradientMass.binary_optimal
#print axioms GradientMass.optimal_sum
