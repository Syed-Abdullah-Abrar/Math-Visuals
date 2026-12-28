# Sprint 15: Least Squares, Ridge Regularization & Constrained KKT Systems

## Overview & Curriculum Context

Sprint 15 builds visual and numerical mastery over **Ordinary Least Squares (OLS), Ridge Regularization, Constrained Least Squares (KKT Block Systems), and Vandermonde Conditioning / Stacked-Matrix QR**. Rather than presenting $(A^\top A)^{-1}A^\top \mathbf{y}$ as an opaque calculus formula, this module reveals least squares as **orthogonal subspace projection** ($\hat{\mathbf{y}} = P_{\mathcal{C}(A)}\mathbf{y}$, $A^\top \mathbf{r} = \mathbf{0}$), unpacks Ridge damping as an **SVD spectral filter** $\phi_i(\lambda) = \frac{\sigma_i^2}{\sigma_i^2 + \lambda}$, derives the **KKT saddle-point system** geometrically from elliptical level-set tangency against $C\mathbf{w} = \mathbf{d}$, and exposes why **normal equations fail** on ill-conditioned Vandermonde systems compared to the VMLS stacked-matrix QR trick.

Canonical literature anchors:
- **Introduction to Applied Linear Algebra (VMLS — Boyd & Vandenberghe)**: Data fitting, multi-objective Ridge trade-off, stacked QR trick, and KKT constrained least squares (Ch. 12–16).
- **Probabilistic Machine Learning (Murphy PML)**: Ridge regression, SVD spectral filtering, and MAP estimation (§7.7.3).
- **GATE DA Previous Year Questions**: Hat matrix trace/eigenvalues, normal equation orthogonality, and constrained quadratic optimality.

---

## The 4-Part Pedagogical Protocol

```
linear_algebra/sprint_15_least_squares_ridge/
├── README.md                          # Master companion guide (this document)
├── brief.md                           # Part 1: 6-section Geometric Consensus Brief
├── storyboard.md                      # Part 2: 4-Act Visual Storyboard & Choreography
├── scene_least_squares_ridge.py       # Part 3: Production ManimCE v0.18+ Animation Script
└── tweaks_prompts.md                  # Part 4: Parameter Tweaks & Intuition Stress-Test Prompts
```

---

## Scene Manifest & Architecture

```
scene_least_squares_ridge.py
├── BaseLeastSquaresRidgeScene (HUD panel factory, ghost grids, Ridge/KKT/QR solvers)
├── Act1DataFittingProjection (~24s)     [Scene]
├── Act2RidgeTradeoffSVD (~30s)          [Scene]
├── Act3ConstrainedKKT (~30s)            [Scene]
├── Act4VandermondeStackedQR (~28s)      [Scene]
└── LeastSquaresRidgeScene (~112s)       [Master Combined Scene]
```

### Act Breakdown
1. **`Act1DataFittingProjection`**: Fits degree $d = 1, 3, 9$ polynomials to 12 noisy points $(t_i, y_i)$, displaying residual drop-lines, $\|A\mathbf{w} - \mathbf{y}\|_2^2$, $\|\mathbf{w}\|_2$, Runge overfitting oscillation at $d = 9$, and the orthogonal projection geometry $\mathbf{r} \perp \mathcal{C}(A)$.
2. **`Act2RidgeTradeoffSVD`**: Animates $\log_{10}(\lambda) \in [-6, 2]$ via `ValueTracker` + `always_redraw`, linking curve smoothing, the Pareto trade-off L-curve, and SVD spectral filter bars $\phi_i(\lambda) = \frac{\sigma_i^2}{\sigma_i^2 + \lambda}$.
3. **`Act3ConstrainedKKT`**: Expands elliptical level sets of $\|A\mathbf{w} - \mathbf{y}\|_2^2$ until they kiss $C\mathbf{w} = \mathbf{d}$ with a `RightAngle` tangency marker ($\nabla f(\mathbf{w}^*) + C^\top \boldsymbol{\nu}^* = \mathbf{0}$), morphing color-coded equations into the KKT saddle-point block system.
4. **`Act4VandermondeStackedQR`**: Contrasts IEEE-754 normal-equation accuracy collapse ($\kappa(A) > 10^7 \implies \kappa(A^\top A) > 10^{14}$) on degree-10 Vandermonde matrices against the VMLS stacked-matrix QR trick.

---

## CLI Render Commands

Run from the repository root using `/home/uni-kernel/dev/math_cs/.venv/bin/manim`:

```bash
# 1. Low-Quality Preview (480p15) — Interactive (-pql) or Headless (-ql)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pql linear_algebra/sprint_15_least_squares_ridge/scene_least_squares_ridge.py LeastSquaresRidgeScene
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_15_least_squares_ridge/scene_least_squares_ridge.py LeastSquaresRidgeScene

# 2. Single-Act Headless Previews
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_15_least_squares_ridge/scene_least_squares_ridge.py Act1DataFittingProjection
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_15_least_squares_ridge/scene_least_squares_ridge.py Act2RidgeTradeoffSVD
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_15_least_squares_ridge/scene_least_squares_ridge.py Act3ConstrainedKKT
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_15_least_squares_ridge/scene_least_squares_ridge.py Act4VandermondeStackedQR

# 3. Production Render (1080p60) — Interactive (-pqh) or Headless (-qh)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pqh linear_algebra/sprint_15_least_squares_ridge/scene_least_squares_ridge.py LeastSquaresRidgeScene
/home/uni-kernel/dev/math_cs/.venv/bin/manim -qh --media_dir /tmp/manim_s15 linear_algebra/sprint_15_least_squares_ridge/scene_least_squares_ridge.py LeastSquaresRidgeScene
```

---

## Programmatic Verification

```bash
/home/uni-kernel/dev/math_cs/.venv/bin/pytest tests/test_sprint15_invariants.py -v
```
