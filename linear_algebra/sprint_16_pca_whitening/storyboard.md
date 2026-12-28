# Part 2: 4-Act Visual Storyboard — Principal Component Analysis (PCA) & Whitening

## Scene Specifications & Global Canvas Layout
- **Scene Class**: `PCAWhiteningScene(ThreeDScene)` (hybrid 2D/3D)
- **Frame Resolution**: `1920x1080` (16:9 widescreen, world bounds `[-7.11, 7.11] x [-4.0, 4.0]`)
- **Background Color**: Dark slate (`#1C1C24`)
- **Camera Policy (`ThreeDScene` Performance Rule)**:
  - Acts 1, 3, 4: Flat 2D orientation (`phi=0, theta=-90*DEGREES`).
  - Act 2 only: Smooth `move_camera(phi=65*DEGREES, theta=-45*DEGREES, run_time=1.5)`, returning flat (`phi=0, theta=-90*DEGREES, run_time=1.2`) before Act 3.
  - All 2D HUD panels and 2D readouts registered with `self.add_fixed_in_frame_mobjects(...)` and explicitly removed via `self.remove_fixed_in_frame_mobjects(...)` between acts.
- **Dimmed Ghost Reference Grids**: `stroke_opacity=0.22` behind `NumberPlane`s.

---

## Act 1: Concrete Spatial Puzzle — Dual Optimality (Max Variance == Min Reconstruction Error)
- **Duration**: 0:00 – 0:26 (~26.0 s)
- **Pedagogical Objective**: Prove visually that rotating projection axis $\mathbf{u}(\theta)$ over a centered 2D Gaussian cloud ($N = 60$) simultaneously maximizes projected variance ($\operatorname{Var}(\mathbf{u})$) and minimizes reconstruction error ($\operatorname{MSE}(\mathbf{u})$) at $\mathbf{u}^* = \mathbf{q}_1$, while their sum $\operatorname{Var}(\mathbf{u}) + \operatorname{MSE}(\mathbf{u}) \equiv \operatorname{Tr}(S)$ remains strictly constant.

### Visual Assets & Layout
- **Left Canvas**: `NumberPlane` (`x_range=[-3, 3, 1], y_range=[-3, 3, 1]`, `x_length=5.0, y_length=5.0`, `stroke_opacity=0.22` ghost grid) shifted `LEFT * 3.1 + DOWN * 0.1`, displaying 60 centered dots (`K_HAT_COLOR`), rotating line `span(u(theta))` (`SUBSPACE_COLOR`), arrow `u(theta)` (`VEC_COLOR`), 20 orthogonal drop-lines (`ERROR_COLOR`), and a live `RightAngle` marker at the projection of a reference point.
- **Right Canvas (`add_fixed_in_frame_mobjects`)**: Live synchronized horizontal/stacked bars and `DecimalNumber` readouts for `Var(u)` (`I_HAT_COLOR`), `MSE(u)` (`ERROR_COLOR`), and `Var + MSE == Tr(S)` (`VEC_COLOR`).

### Choreography & Timeline
| Time (s) | Phase | Canvas Action | HUD Status | Mathematical Invariant |
|---|---|---|---|---|
| **0:00–0:05** | Centered Cloud Setup | Fade in HUDs, plane, 60 centered points, and initial line $\mathbf{u}(0^\circ)$. | `UL`: "Act 1: PCA Dual Optimality"<br>`UR`: $\operatorname{Var}(\mathbf{u}) + \operatorname{MSE}(\mathbf{u}) = \operatorname{Tr}(S)$ | Initial angle $\theta = 0^\circ$ |
| **0:05–0:18** | `theta` Sweep `0 -> pi` | Sweep `theta_tracker: 0 -> pi`. Watch drop-lines shrink as $\mathbf{u}(\theta)$ aligns with $\mathbf{q}_1$, then grow near $\mathbf{q}_2$, while stacked `Var + MSE` total stays locked at `Tr(S) = 1.837`. | `DR`: Live `Var`, `MSE`, `Sum = Tr(S)` | $\mathbf{u}^\top S\mathbf{u} + \operatorname{MSE}(\mathbf{u}) \equiv \operatorname{Tr}(S)$ |
| **0:18–0:26** | Lock onto $\mathbf{q}_1$ | Snap `theta_tracker` onto optimal angle $\theta(\mathbf{q}_1)$, pulse `q_1` eigenvector (`I_HAT_COLOR`), clean teardown. | `DR`: `Optimal at u* = q_1` | $\max \operatorname{Var} = \lambda_1$, $\min \operatorname{MSE} = \lambda_2$ |

---

## Act 2: Dynamic 3D Deformation — $\mathbb{R}^3 \to \mathbb{R}^2$ Projection & Scree Plot
- **Duration**: 0:26 – 0:52 (~26.0 s)
- **Pedagogical Objective**: Transition into 3D (`phi=65*DEGREES, theta=-45*DEGREES`) to project a flattened 3D ellipsoid point cloud ($N = 20$) onto $\operatorname{span}(\mathbf{q}_1, \mathbf{q}_2)$, paired with a fixed-in-frame Scree Plot showing $\operatorname{EVR}(2) = \frac{\lambda_1 + \lambda_2}{\lambda_1 + \lambda_2 + \lambda_3} \approx 98.2\%$.

### Visual Assets & Layout
- **3D Scene**: `ThreeDAxes` shifted slightly left (`LEFT * 1.4`), 20 `Dot3D(..., resolution=(6, 6))` points, translucent subspace `Surface(..., resolution=(14, 14))` spanning $\operatorname{span}(\mathbf{q}_1, \mathbf{q}_2)$ (`SUBSPACE_COLOR`), principal axis arrows ($\mathbf{q}_1, \mathbf{q}_2, \mathbf{q}_3$), and animated projection of points onto the 2D subspace plane.
- **Right Fixed-in-Frame HUD**: Scree bar chart ($\lambda_1, \lambda_2, \lambda_3$) + `EVR(k=2) = 98.2%` card.

### Choreography & Timeline
| Time (s) | Phase | Canvas Action | HUD Status | Mathematical Invariant |
|---|---|---|---|---|
| **0:26–0:32** | Camera Tilt & 3D Cloud | `move_camera(phi=65°, theta=-45°, run_time=1.5)`. Fade in 3D axes, 20 ellipsoid dots, and $\mathbf{q}_1, \mathbf{q}_2, \mathbf{q}_3$ vectors. | `UL`: "Act 2: 3D R^3 -> R^2 Projection"<br>`UR`: Scree Plot ($\lambda_1, \lambda_2, \lambda_3$) | $\lambda_1 \gg \lambda_2 \gg \lambda_3$ |
| **0:32–0:44** | Subspace Plane & Collapse | Draw lean `Surface` for $\operatorname{span}(\mathbf{q}_1, \mathbf{q}_2)$, drop points onto plane via `Transform` along $\mathbf{q}_3$, orbit gently via `move_camera(theta=-20°)`. | `DR`: `EVR = (lam1+lam2)/Tr(S) = 98.2%` | Discards only $\lambda_3$ ($1.8\%$) of total variance |
| **0:44–0:52** | Return Flat 2D | Fade out 3D scene & fixed HUDs, `remove_fixed_in_frame_mobjects`, `move_camera(phi=0°, theta=-90°)`. | Clean transition to Act 3 | Flat 2D camera restored |

---

## Act 3: Color-Coded Algebraic Morph — PCA Whitening vs. ZCA Whitening
- **Duration**: 0:52 – 1:18 (~26.0 s)
- **Pedagogical Objective**: Contrast PCA whitening ($W_{\text{PCA}} = \Lambda^{-1/2}Q^\top$) against ZCA whitening ($W_{\text{ZCA}} = Q\Lambda^{-1/2}Q^\top$), showing both achieve $\operatorname{Cov} = I_2$ while only ZCA preserves original axis orientation and minimizes $\|W X_c^\top - X_c^\top\|_F$.

### Visual Assets & Layout
- **Dual Split `NumberPlane`s**: `LEFT * 3.2 + DOWN * 0.15` (PCA) and `RIGHT * 3.2 + DOWN * 0.15` (ZCA), each with dimmed ghost grid (`stroke_opacity=0.22`) and ghost unit circle $S^1$.
- **Live Deformation**: `ValueTracker` `t in [0, 1]` morphs points, covariance ellipse, and eigen-frame $(\mathbf{q}_1, \mathbf{q}_2)$ continuously from $X_c$ to $W_{\text{PCA}} X_c$ (left, rotated to standard axes) and $W_{\text{ZCA}} X_c$ (right, unrotated orientation preserved!).
- **Top `UR` Morphing `MathTex`**: Color-coded `set_color_by_tex` equations comparing $W_{\text{PCA}}$ and $W_{\text{ZCA}}$.

### Choreography & Timeline
| Time (s) | Phase | Canvas Action | HUD Status | Mathematical Invariant |
|---|---|---|---|---|
| **0:52–0:58** | Dual Covariance Setup | Show identical tilted ellipses and $(\mathbf{q}_1, \mathbf{q}_2)$ bases on left & right planes. | `UL`: "Act 3: PCA vs. ZCA Whitening"<br>`UR`: $S = Q \Lambda Q^\top$ | Initial $\operatorname{Cov} = S$ on both |
| **0:58–1:10** | Simultaneous Whitening Morph | Sweep `t: 0 -> 1`. Left rotates $\mathbf{q}_1 \to \hat{\imath}$ and scales to circle; right scales along $(\mathbf{q}_1, \mathbf{q}_2)$ and stays aligned! Morph `UR` `MathTex` into $W_{\text{PCA}}, W_{\text{ZCA}}$. | `DL` / `DR`: `Cov = I_2` on both; `\|\|W_ZCA X - X\|\|_F = 4.16` vs `PCA = 6.98` | ZCA minimizes Frobenius distortion among all whiteners |
| **1:10–1:18** | Hold & Teardown | Highlight preserved basis orientation on ZCA side, then clean fade out. | Badge: `ZCA = unique symmetric S^{-1/2}` | $W_{\text{ZCA}}^\top = W_{\text{ZCA}}$ |

---

## Act 4: Pathology & Scaling Stress Test — Uncentered PCA Bug & $d \gg n$ Covariance Trap
- **Duration**: 1:18 – 1:46 (~28.0 s)
- **Pedagogical Objective**: Expose two lethal real-world PCA bugs: (1) forgetting to subtract $\bar{\mathbf{x}}$ tilts the top singular vector toward the mean instead of the data variance axis, and (2) forming $d \times d$ covariance at $d = 10000, n = 100$ blows up memory/compute whereas Thin SVD / $n \times n$ Gram matrix $X_c X_c^\top$ recovers exact $\lambda_i = \sigma_i^2 / n$ and $\mathbf{v}_i$ instantaneously.

### Visual Assets & Layout
- **Left Canvas**: `NumberPlane` (`x_range=[-1, 4, 1], y_range=[-1, 4, 1]`, `stroke_opacity=0.22` ghost grid) with off-center cloud at $\bar{\mathbf{x}} = [1.8, 1.4]^\top$ spread perpendicular along $[-1, 1]^\top$. Animate uncentered vector (`ERROR_COLOR`) snapping toward $\bar{\mathbf{x}}$, then slide cloud $-\bar{\mathbf{x}}$ to origin to recover true $\mathbf{q}_1$ (`I_HAT_COLOR`).
- **Right Canvas**: $d = 10000, n = 100$ Memory & Complexity Comparison Card (`X_c^T X_c` $10^4 \times 10^4$, $800\text{ MB}$ vs. Gram $X_c X_c^\top$ $100 \times 100$, $0.08\text{ MB}$ and exact recovery formula $\mathbf{v}_i = \frac{1}{\sqrt{n\lambda_i}} X_c^\top \mathbf{u}_i$).
- **Closing Master Summary Card**: Centered summary of Sprint 16's 4 pillars.

### Choreography & Timeline
| Time (s) | Phase | Canvas Action | HUD Status | Mathematical Invariant |
|---|---|---|---|---|
| **1:18–1:28** | Uncentered Bug vs. Centering | Show off-center cloud + red uncentered SVD vector pointing at $\bar{\mathbf{x}}$. Translate cloud to $\mathbf{0}$ and reveal green $\mathbf{q}_1$. | `UL`: "Act 4: Uncentered Bug & d >> n Trap"<br>`DR`: $\frac{1}{n}X^\top X = S + \bar{\mathbf{x}}\bar{\mathbf{x}}^\top$ | Must center $X_c = X - \mathbf{1}\bar{\mathbf{x}}^\top$ first |
| **1:28–1:38** | `d=10000, n=100` Gram Trick | Display $10^4 \times 10^4$ red blowup vs $100 \times 100$ green Gram matrix & $\lambda_i = \sigma_i^2 / n$ recovery. | `UR`: $\mathbf{v}_i = \frac{1}{\sqrt{n\lambda_i}} X_c^\top \mathbf{u}_i$ | $10{,}000\times$ smaller matrix, exact spectrum |
| **1:38–1:46** | Master Summary Card | Fade into centered summary card (`wait(3.5)`), then fade out. | Center HUD Card | Four pillars of PCA & whitening |
