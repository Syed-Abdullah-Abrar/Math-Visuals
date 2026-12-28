# Sprint 16: Principal Component Analysis (PCA) & Whitening

## Overview & Curriculum Context

Sprint 16 illuminates **Principal Component Analysis (PCA), 3D Dimensionality Reduction, PCA vs. ZCA Whitening, and High-Dimensional / Uncentered Pitfalls**. Rather than treating PCA as a black-box `sklearn.decomposition.PCA` call, this module establishes the exact geometric duality between **maximum projected variance** and **minimum orthogonal reconstruction error** ($\operatorname{Var}(\mathbf{u}) + \operatorname{MSE}(\mathbf{u}) \equiv \operatorname{Tr}(S)$), demonstrates 3D $\mathbb{R}^3 \to \mathbb{R}^2$ subspace collapse with live Scree / Explained Variance Ratio telemetry, contrasts **PCA vs. ZCA (Mahalanobis) whitening**, and exposes both the **uncentered SVD bug** and the **$d \gg n$ covariance blowup** solved via Thin SVD / the $n \times n$ Gram matrix.

Canonical literature anchors:
- **Mathematics for Machine Learning (MML — Deisenroth et al.)**: Maximum variance, minimum reconstruction error, latent projection, and high-dimensional PCA (§10.1–10.6).
- **Probabilistic Machine Learning (Murphy PML)**: PCA vs. ZCA whitening and covariance diagonalization (§7.4.5).
- **GATE DA Previous Year Questions**: Covariance trace invariants, explained variance ratio, reconstruction MSE, and centering pitfalls.

---

## The 4-Part Pedagogical Protocol

```
linear_algebra/sprint_16_pca_whitening/
├── README.md                    # Master companion guide (this document)
├── brief.md                     # Part 1: 6-section Geometric Consensus Brief
├── storyboard.md                # Part 2: 4-Act Visual Storyboard & Choreography
├── scene_pca_whitening.py       # Part 3: Production ManimCE v0.18+ ThreeDScene Script
└── tweaks_prompts.md            # Part 4: Parameter Tweaks & Intuition Stress-Test Prompts
```

---

## Scene Manifest & Architecture

```
scene_pca_whitening.py
├── BasePCAWhiteningScene(ThreeDScene) (Camera policy, fixed HUD pinning, exact PCA/ZCA/Gram solvers)
├── Act1DualOptimality (~26s)           [ThreeDScene, flat 2D]
├── Act2Projection3DScree (~26s)        [ThreeDScene, tilted 3D + fixed Scree HUD]
├── Act3PCAvsZCAWhitening (~26s)        [ThreeDScene, flat 2D]
├── Act4UncenteredAndHighDimTrap (~28s) [ThreeDScene, flat 2D]
└── PCAWhiteningScene (~106s)           [Master Combined ThreeDScene]
```

---

## CLI Render Commands

Run from the repository root using `/home/uni-kernel/dev/math_cs/.venv/bin/manim`:

```bash
# 1. Low-Quality Preview (480p15) — Interactive (-pql) or Headless (-ql)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pql linear_algebra/sprint_16_pca_whitening/scene_pca_whitening.py PCAWhiteningScene
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_16_pca_whitening/scene_pca_whitening.py PCAWhiteningScene

# 2. Single-Act Headless Previews
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_16_pca_whitening/scene_pca_whitening.py Act1DualOptimality
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_16_pca_whitening/scene_pca_whitening.py Act2Projection3DScree
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_16_pca_whitening/scene_pca_whitening.py Act3PCAvsZCAWhitening
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_16_pca_whitening/scene_pca_whitening.py Act4UncenteredAndHighDimTrap

# 3. Production Render (1080p60) — Interactive (-pqh) or Headless (-qh)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pqh linear_algebra/sprint_16_pca_whitening/scene_pca_whitening.py PCAWhiteningScene
/home/uni-kernel/dev/math_cs/.venv/bin/manim -qh --media_dir /tmp/manim_s16 linear_algebra/sprint_16_pca_whitening/scene_pca_whitening.py PCAWhiteningScene
```

---

## Programmatic Verification

```bash
/home/uni-kernel/dev/math_cs/.venv/bin/pytest tests/test_sprint16_invariants.py -v
```
