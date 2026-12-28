# Sprint 11: Spectral Theorem, Rayleigh Quotient & Cholesky Factorization

## Overview & Curriculum Context

Sprint 11 builds geometric, numerical, and statistical mastery of **Symmetric Matrices ($S = S^\top$)**, the **Spectral Theorem ($S = Q \Lambda Q^\top$)**, **Quadratic Forms & Definiteness**, the **Rayleigh Quotient & Courant–Fischer Min-Max Principle**, and **Cholesky Factorization ($S = L L^\top$)** with **Near-PSD Jitter Regularization**.

Key visual insights covered across the 4 acts:
1. **Skewed vs. Orthogonal Eigenvectors**: Contrasts non-symmetric $A_{\text{skew}}$ (eigenlines skewed at $59.04^\circ$) against symmetric $S = \begin{bmatrix} 2.2 & 0.9 \\ 0.9 & 1.3 \end{bmatrix}$ whose eigenvectors are strictly locked at $90^\circ$ (`RightAngle`) and decompose space as $S = Q \Lambda Q^\top = \sum_{i=1}^n \lambda_i \mathbf{q}_i \mathbf{q}_i^\top$.
2. **3D Quadratic Forms & Definiteness**: Switches to 3D (`ThreeDScene`) to morph $z = \mathbf{x}^\top S \mathbf{x}$ across **SPD** (convex bowl, $\lambda_1, \lambda_2 > 0$), **Indefinite** (hyperbolic saddle, $\lambda_1 > 0 > \lambda_2$), and **PSD** (parabolic trough, $\lambda_1 > 0, \lambda_2 = 0$).
3. **Rayleigh Quotient & Courant–Fischer Bounds**: Sweeps unit $\mathbf{u}(\theta)$ around $S^1$ with a synchronized 2D plot of $R(\mathbf{u}) = \frac{\mathbf{u}^\top S \mathbf{u}}{\mathbf{u}^\top \mathbf{u}}$, proving $\lambda_{\min} \le R(\mathbf{u}) \le \lambda_{\max}$ with exact extrema at $\pm\mathbf{q}_1, \pm\mathbf{q}_2$.
4. **Cholesky & Near-PSD Jitter**: Transforms isotropic $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, I)$ into correlated $\mathbf{x} = L\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \Sigma)$, catches `LinAlgError` on an adversarial near-singular covariance ($\lambda_{\min} = -10^{-15}$), and restores strict SPD via diagonal jitter $\Sigma + \varepsilon I$ ($\varepsilon = 10^{-6}$).

---

## Module Architecture

```
linear_algebra/sprint_11_spectral_rayleigh_cholesky/
├── README.md                              # Master companion guide (this file)
├── brief.md                               # Part 1: 6-section Geometric Consensus Brief
├── storyboard.md                          # Part 2: 4-Act Visual Storyboard & Choreography
├── scene_spectral_rayleigh_cholesky.py    # Part 3: Production ManimCE ThreeDScene Script
└── tweaks_prompts.md                      # Part 4: Parameter Tweaks & Stress-Test Prompts
```

---

## Scene Classes

```
scene_spectral_rayleigh_cholesky.py
├── BaseSpectralRayleighCholeskyScene(ThreeDScene)  # Hybrid 2D/3D camera, fixed HUD pinning, ghost grids
├── Act1SkewedVsOrthogonal                          # Standalone Act 1 (2D flat)
├── Act2QuadraticForms3D                            # Standalone Act 2 (3D camera)
├── Act3RayleighCourantFischer                      # Standalone Act 3 (2D flat)
├── Act4CholeskyAndJitter                           # Standalone Act 4 (2D flat)
└── SpectralRayleighCholeskyScene                   # Master 4-Act Scene (~110s)
```

---

## CLI Render & Test Commands

```bash
# 1. Run invariant & AST test suite
/home/uni-kernel/dev/math_cs/.venv/bin/pytest tests/test_sprint11_invariants.py -v

# 2. Preview Low-Res (480p15) — Interactive (-pql) / Headless (-ql)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pql linear_algebra/sprint_11_spectral_rayleigh_cholesky/scene_spectral_rayleigh_cholesky.py SpectralRayleighCholeskyScene
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_11_spectral_rayleigh_cholesky/scene_spectral_rayleigh_cholesky.py SpectralRayleighCholeskyScene

# 3. Production 1080p60 — Interactive (-pqh) / Headless (-qh)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pqh linear_algebra/sprint_11_spectral_rayleigh_cholesky/scene_spectral_rayleigh_cholesky.py SpectralRayleighCholeskyScene
/home/uni-kernel/dev/math_cs/.venv/bin/manim -qh linear_algebra/sprint_11_spectral_rayleigh_cholesky/scene_spectral_rayleigh_cholesky.py SpectralRayleighCholeskyScene
```
