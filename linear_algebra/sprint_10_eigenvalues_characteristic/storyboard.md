# Part 2: 4-Act Visual Storyboard — Eigenvalues, Characteristic Polynomial & Spectral Stability

## Scene Specifications & Global Canvas Layout
- **Frame Resolution**: `1920x1080` (16:9 widescreen, world bounds `[-7.11, 7.11] x [-4.0, 4.0]`)
- **Engine**: 2D `Scene` (`EigenvaluesCharacteristicScene(BaseEigenvaluesScene)`)
- **Background Color**: `#1C1C24`
- **Semantic Color Palette**:
  - `I_HAT_COLOR = "#83C167"` ($\hat{\imath}$ / $\mathbf{v}_1$ / unperturbed roots)
  - `J_HAT_COLOR = "#FC6255"` ($\hat{\jmath}$ / defective regime)
  - `K_HAT_COLOR = "#58C4DD"` ($A\mathbf{u}(\theta)$ / $\mathbf{v}_2$ / rotation regime)
  - `VEC_COLOR = "#FFFF00"` (sweeping unit probe $\mathbf{u}(\theta)$ / gold collinear eigenline flare)
  - `SUBSPACE_COLOR = "#29ABCA"` (eigenlines / Gershgorin disks / nullspace $\mathcal{N}(A - \lambda I)$)
  - `ERROR_COLOR = "#FF862F"` (Wilkinson $2^{-23}$ root explosion / polynomial instability)
  - `AREA_COLOR = "#9A72AC"` (deforming parallelogram / area collapse)
- **HUD Panels**: Dark rounded panels (`fill_color=BLACK, fill_opacity=0.88, corner_radius=0.1, buff=0.2`) pinned to `UL`, `UR`, and `DR` with generous `min_width` to avoid wrapping or overlap.

---

## Act 1: 360° Collinearity Radar (~26s)
- **Pedagogical Objective**: Build visceral geometric intuition for $A\mathbf{v} = \lambda\mathbf{v}$ before touching determinants. Sweep $\mathbf{u}(\theta)$ across $[0, 2\pi]$ for $A = \begin{bmatrix} 2.5 & 0.75 \\ 0.5 & 1.5 \end{bmatrix}$ and watch $\angle(\mathbf{u}, A\mathbf{u})$ drop to $0^\circ$ exclusively along the two invariant eigenlines.

### Choreography & Timeline
1. **Setup (0:00–0:03)**:
   - Dimmed ghost grid (`stroke_opacity=0.22`), unit circle $S^1$, image ellipse $A(S^1)$, unit probe $\mathbf{u}(\theta)$ (`VEC_COLOR`), and output $A\mathbf{u}(\theta)$ (`BLUE_C` / `K_HAT_COLOR`).
   - `UL` HUD: Title ("Act 1: 360° Collinearity Radar").
   - `UR` HUD: Matrix $A = \begin{bmatrix} 2.5 & 0.75 \\ 0.5 & 1.5 \end{bmatrix}$ and $A\mathbf{v} = \lambda\mathbf{v}$.
   - `DR` HUD: Live $\theta$, $\angle(\mathbf{u}, A\mathbf{u})$, and $\|A\mathbf{u}\|_2$.
2. **Full 360° Radar Sweep with Eigenline Flashes (0:03–0:26)**:
   - `ValueTracker` `theta` sweeps $0 \to \theta_2 \to \theta_1 \to \theta_2 + \pi \to \theta_1 + \pi \to 2\pi$.
   - At each exact eigen-angle (computed dynamically from `np.linalg.eig(A)`), pause briefly (`0.9s`), flash the gold eigenline and display $\lambda_1 \approx 2.79$ or $\lambda_2 \approx 1.21$!

---

## Act 2: $\det(A - \lambda I) = 0$ Grid Crush (~27s)
- **Pedagogical Objective**: Connect collinearity to the characteristic equation: $(A - \lambda I)$ crushes 2D space onto a 1D line ($\operatorname{rank} = 1$, non-trivial $\mathcal{N}(A - \lambda I)$) exclusively at the roots of $p(\lambda) = \det(A - \lambda I)$.

### Choreography & Timeline
1. **Split Canvas Setup (0:26–0:30)**:
   - Left plane: Dimmed ghost grid (`stroke_opacity=0.22`), transforming grid $(A - \lambda I)$, shaded cell (`AREA_COLOR`), basis arrows, and `RightAngle` markers on standard/orthogonal axes.
   - Right `Axes`: Characteristic parabola $p(\lambda) = \det(A - \lambda I)$ over $\lambda \in [-1, 4]$ with live tracking dot $(\lambda, p(\lambda))$.
   - `DR` HUD: Live $\lambda$ and $\det(A - \lambda I)$.
2. **Sweep $\lambda \in [-1, 4]$ with Root Collapses (0:30–0:53)**:
   - Sweep $\lambda: -1.0 \to \lambda_2 \approx 1.21$ (pause 2.0s: grid crushes to 1D line, $\det = 0$, cyan nullspace line $\mathcal{N}(A - \lambda_2 I)$ + `RightAngle` normal indicator highlight).
   - Continue $\lambda: \lambda_2 \to \lambda_1 \approx 2.79$ (pause 2.0s: grid crushes along second eigenline, $\det = 0$, $\mathcal{N}(A - \lambda_1 I)$ + `RightAngle` highlight).
   - Complete sweep to $\lambda = 4.0$.

---

## Act 3: Complex Eigenvalues, Defective Shear & GATE Shortcuts (~26s)
- **Pedagogical Objective**: Classify all $2 \times 2$ spectral regimes (distinct real, complex conjugate rotation, defective shear $\text{AM}=2, \text{GM}=1$) and present color-coded GATE CS/DA spectral laws.

### Choreography & Timeline
1. **Regime 1 — Distinct Real (0:53–0:59)**:
   - Left plane displays $A = \begin{bmatrix} 2.5 & 0.75 \\ 0.5 & 1.5 \end{bmatrix}$ with two distinct eigenlines (`I_HAT_COLOR`, `K_HAT_COLOR`) and `AM = GM = 1`.
2. **Regime 2 — Pure Rotation $R(45^\circ)$ (0:59–1:06)**:
   - Sweep $\mathbf{u}(\theta)$ against $R(45^\circ)\mathbf{u}(\theta)$: angle stays locked at $45^\circ$ everywhere—no real eigenline exists ($\lambda = e^{\pm i\pi/4} \in \mathbb{C}$).
3. **Regime 3 — Defective Shear $\begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix}$ (1:06–1:13)**:
   - Grid shears horizontally; only $\operatorname{span}(\hat{\imath})$ stays invariant ($\lambda = 2$, $\text{AM}=2, \text{GM}=1$).
4. **Color-Coded GATE Shortcuts Morph (1:13–1:19)**:
   - Color-coded `MathTex` (`set_color_by_tex`) displaying $\sum \lambda_i = \operatorname{Tr}(A)$, $\prod \lambda_i = \det(A)$, $\lambda(A+kI) = \lambda+k$, $\lambda(A^k) = \lambda^k$.

---

## Act 4: Wilkinson Polynomial, Gershgorin Disks & QR Iteration (~26s)
- **Pedagogical Objective**: Demonstrate why characteristic polynomial root-finding fails catastrophically on Wilkinson's degree-20 polynomial while Gershgorin disks and QR iteration ($A_k = Q_k R_k,\; A_{k+1} = R_k Q_k$) remain rock-solid.

### Choreography & Timeline
1. **Wilkinson Degree-20 Explosion (1:19–1:33)**:
   - Complex plane `Axes(x_range=[0, 22, 5], y_range=[-4, 4, 2])`.
   - Plot exact integer roots $1..20$ (`I_HAT_COLOR`).
   - Apply $\epsilon = 2^{-23}$ perturbation to the $x^{19}$ coefficient of $W_{20}(x)$: animate perturbed roots (`ERROR_COLOR`) exploding off the real axis into complex conjugate arcs!
2. **Gershgorin Disks & QR Iteration Stability (1:33–1:45)**:
   - Right/Center complex plane draws Gershgorin disks $D(a_{ii}, R_i)$ (`SUBSPACE_COLOR`) trapping all exact eigenvalues (`VEC_COLOR`) of $A_{\text{gersh}}$.
   - Bottom/UR readout shows QR iteration ($A_k = Q_k R_k \to A_{k+1} = R_k Q_k$) driving off-diagonal norm $\|\operatorname{tril}(A_k, -1)\|_F \to 0$ across $k = 0..25$ with zero polynomial expansion.
   - Total duration: ~105 seconds (within 90–150s range).
