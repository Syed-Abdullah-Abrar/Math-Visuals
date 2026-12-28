# Sprint 10: Eigenvalues, Characteristic Polynomial & Spectral Stability

## Overview & Curriculum Context

Sprint 10 delivers geometric and numerical mastery of **Eigenvalues, Eigenvectors, Characteristic Polynomials, Spectral Regimes, and Numerical Eigen-Solvers**:
1. **Act 1 — 360° Collinearity Radar**: Sweeps a unit probe $\mathbf{u}(\theta)$ around $S^1$ while tracing $A\mathbf{u}(\theta)$ and live angle $\angle(\mathbf{u}, A\mathbf{u})$, flashing gold at the exact invariant eigenlines where $A\mathbf{v} = \lambda\mathbf{v}$.
2. **Act 2 — $\det(A - \lambda I) = 0$ Grid Crush**: Synchronizes a live transforming grid $(A - \lambda I)$ with the characteristic curve $p(\lambda) = \det(A - \lambda I)$, revealing that space collapses onto a 1D line and unlocks non-trivial $\mathcal{N}(A - \lambda I)$ exclusively at $\lambda_1, \lambda_2$.
3. **Act 3 — Complex Eigenvalues, Defective Shear & GATE Shortcuts**: Contrasts distinct real eigenlines, pure rotation $R(\theta)$ ($e^{\pm i\theta} \in \mathbb{C}$), and defective shear $\begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix}$ ($\text{AM}=2, \text{GM}=1$), alongside color-coded GATE shortcuts ($\operatorname{Tr}$, $\det$, shifts, powers).
4. **Act 4 — Wilkinson Polynomial, Gershgorin Disks & QR Iteration**: Plots the degree-20 Wilkinson polynomial exploding into $\mathbb{C}$ under a $2^{-23}$ perturbation to $x^{19}$, contrasted against Gershgorin disk trapping and orthogonally stable QR iteration ($A_{k+1} = R_k Q_k$).

Canonical references: **MML §4.2** | **Murphy PML §7.4.1–7.4.2** | **ILA Ch. 9** | **Kreyszig §8.1–8.2** | **B.S. Grewal Ch. 2** | **GATE CS/DA PYQs**.

---

## The 4-Part Pedagogical Protocol

```
linear_algebra/sprint_10_eigenvalues_characteristic/
├── README.md                              # Master companion guide (this document)
├── brief.md                               # Part 1: 6-section Geometric Consensus Brief
├── storyboard.md                          # Part 2: 4-Act Visual Storyboard & Choreography
├── scene_eigenvalues_characteristic.py    # Part 3: Production ManimCE Scene Script
└── tweaks_prompts.md                      # Part 4: Parameter Tweaks & Stress-Test Prompts
```

---

## Scene Manifest & Architecture

```
scene_eigenvalues_characteristic.py
├── BaseEigenvaluesScene(Scene)           # Ghost grids, HUD factory, dynamic NumPy helpers
├── Act1CollinearityRadar                 # 360-deg u(theta) sweep & eigenline gold flares
├── Act2CharacteristicGridCrush           # Synchronized (A - lambda I) grid crush & det curve
├── Act3SpectralRegimesAndGATE            # Real vs rotation vs defective shear + GATE laws
├── Act4WilkinsonGershgorinQR             # Wilkinson 2^-23 explosion, Gershgorin & QR preview
└── EigenvaluesCharacteristicScene        # Master 4-act scene (90-150s)
```

---

## CLI Render Commands

```bash
# 1. Interactive Preview (480p15)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pql linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py EigenvaluesCharacteristicScene

# 2. Headless Preview (480p15)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py EigenvaluesCharacteristicScene

# 3. Single-Act Previews (480p15)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py Act1CollinearityRadar
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py Act2CharacteristicGridCrush
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py Act3SpectralRegimesAndGATE
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py Act4WilkinsonGershgorinQR

# 4. Production 1080p60 (Interactive -pqh and Headless -qh)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pqh linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py EigenvaluesCharacteristicScene
/home/uni-kernel/dev/math_cs/.venv/bin/manim -qh --media_dir /tmp/manim_s10 linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py EigenvaluesCharacteristicScene
```

---

## Programmatic Verification

```bash
/home/uni-kernel/dev/math_cs/.venv/bin/pytest tests/test_sprint10_invariants.py -v
```
