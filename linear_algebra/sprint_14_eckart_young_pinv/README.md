# Sprint 14: Eckart–Young Low-Rank Approximation, Moore–Penrose Pseudo-Inverse & Conditioning

## Overview & Curriculum Context

Sprint 14 builds the visual and numerical foundation for **Low-Rank SVD Approximation (Eckart–Young–Mirsky)**, **Moore–Penrose Pseudo-Inverse ($A^+$)**, and **Conditioning / Truncated SVD Regularization**, grounded in:
- **Mathematics for Machine Learning (MML)**: §4.6 (Matrix Approximation, Eckart–Young)
- **Probabilistic Machine Learning (Murphy PML)**: §7.5.3, §7.5.5 (Low-Rank Approximation, Moore–Penrose Pseudo-Inverse)
- **Introduction to Applied Linear Algebra (VMLS)**: §11.5 (Pseudo-Inverse & Least Squares)
- **GATE DA PYQs**: Rank-$k$ error bounds, 4 Moore–Penrose axioms, $\kappa_2(A) = \sigma_{\max}/\sigma_{\min}$

---

## Directory Layout

```
linear_algebra/sprint_14_eckart_young_pinv/
├── README.md                    # Master companion guide (this file)
├── brief.md                     # Part 1: 6-section Geometric Consensus Brief
├── storyboard.md                # Part 2: 4-Act Visual Storyboard & Choreography
├── scene_eckart_young_pinv.py   # Part 3: Production ManimCE Scene Script
└── tweaks_prompts.md            # Part 4: Parameter Tweaks & Intuition Stress-Tests
```

---

## Scene Architecture

```
scene_eckart_young_pinv.py
├── BaseEckartYoungPinvScene(Scene)        # HUD factory, 16x16 heatmap builder, ghost planes, RightAngle
├── Act1Rank1OuterProducts                 # 16x16 layer-by-layer sum + live singular scree plot
├── Act2EckartYoungAndLoRA                 # Truncation A_k, exact spectral/Frobenius errors & LoRA savings
├── Act3MoorePenrosePinv                   # Color-coded A^+ morph + min-residual & min-norm geometry
├── Act4ConditioningAndRcond               # kappa=10^5 noise explosion vs Truncated SVD rcond recovery
└── EckartYoungPinvScene                   # Master combined 4-act production scene
```

---

## CLI Render Commands

```bash
# Low-quality preview (interactive -pql / headless -ql)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pql linear_algebra/sprint_14_eckart_young_pinv/scene_eckart_young_pinv.py EckartYoungPinvScene
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_14_eckart_young_pinv/scene_eckart_young_pinv.py EckartYoungPinvScene

# Individual act preview
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_14_eckart_young_pinv/scene_eckart_young_pinv.py Act1Rank1OuterProducts
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_14_eckart_young_pinv/scene_eckart_young_pinv.py Act2EckartYoungAndLoRA
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_14_eckart_young_pinv/scene_eckart_young_pinv.py Act3MoorePenrosePinv
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_14_eckart_young_pinv/scene_eckart_young_pinv.py Act4ConditioningAndRcond

# Production 1080p60 render (interactive -pqh / headless -qh)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pqh linear_algebra/sprint_14_eckart_young_pinv/scene_eckart_young_pinv.py EckartYoungPinvScene
/home/uni-kernel/dev/math_cs/.venv/bin/manim -qh --media_dir /tmp/manim_s14 linear_algebra/sprint_14_eckart_young_pinv/scene_eckart_young_pinv.py EckartYoungPinvScene
```

---

## Verification

```bash
/home/uni-kernel/dev/math_cs/.venv/bin/pytest tests/test_sprint14_invariants.py -v
```
