# Part 2: 4-Act Visual Storyboard — Least Squares, Ridge Regularization & KKT Systems

## Scene Specifications & Global Canvas Layout
- **Frame Resolution**: `1920x1080` (16:9 widescreen, world bounds `[-7.11, 7.11] x [-4.0, 4.0]`)
- **Background Color**: Dark slate (`#1C1C24`)
- **Semantic Color Palette**:
  - `I_HAT_COLOR = "#83C167"` (Signal / QR stable solver / normal $C^\top\boldsymbol{\nu}^*$)
  - `J_HAT_COLOR = "#FC6255"` (Unstable Normal Equations / constraint violation)
  - `K_HAT_COLOR = "#58C4DD"` (Constraint hyperplane $C\mathbf{w}=\mathbf{d}$ / basis lines)
  - `VEC_COLOR = "#FFFF00"` (Data points / Pareto tracking dot / $\mathbf{w}^*$)
  - `SUBSPACE_COLOR = "#29ABCA"` (Fitted polynomial curve / $\mathcal{C}(A)$)
  - `ERROR_COLOR = "#FF862F"` (Residual drop-lines / $-\nabla f(\mathbf{w}^*)$ / error bars)
  - `AREA_COLOR = "#9A72AC"` (Level-set ellipses / SVD filter accents)
- **HUD Panels (`make_hud_panel`, `fill_color=BLACK, fill_opacity=0.88, corner_radius=0.1, buff=0.2`)**:
  - Pinned to `UL` (act title & subtitle), `UR` (color-coded equation / summary), `DR` (invariant readout / comparison), and `DL` (live `DecimalNumber` telemetry where needed, strictly clear of `Axes` / `NumberPlane`).
- **Dimmed Ghost Reference Grids**: `stroke_opacity=0.22` behind parameter-space `NumberPlane`s and plot planes.

---

## Act 1: Concrete Spatial Puzzle — Data Fitting as Subspace Projection (`d = 1, 3, 9`)
- **Duration**: 0:00 – 0:24 (~24.0 s)
- **Pedagogical Objective**: Connect polynomial data fitting on 12 noisy points $(t_i, y_i)$ ($t_i \in [-1, 1]$) directly to orthogonal projection $\hat{\mathbf{y}} = A\mathbf{w}^* = P_{\mathcal{C}(A)}\mathbf{y}$, showing why low degree (`d=1`) underfits, moderate degree (`d=3`) captures signal, and high degree (`d=9`) collapses residual error while exploding $\|\mathbf{w}\|_2$ via Runge boundary oscillation.

### Visual Assets & Layout
- **Left Canvas**: `Axes(x_range=[-1.15, 1.15, 0.5], y_range=[-1.2, 1.5, 0.5], x_length=6.4, y_length=4.4)` shifted `LEFT * 2.9 + DOWN * 0.25`, backed by dimmed ghost grid (`stroke_opacity=0.22`), 12 yellow data `Dot`s, animated curve `VMobject` (`SUBSPACE_COLOR`), and vertical residual drop-lines (`ERROR_COLOR`).
- **Right Canvas**: Dual live metric bar chart / readout (`||Aw - y||_2^2` in `ERROR_COLOR`, `||w||_2` in `AREA_COLOR`) + compact `RightAngle` projection schematic (`y`, `y_hat = Aw*`, `r perp C(A)`).

### Choreography & Timeline
| Time (s) | Phase | Canvas Action | HUD Status | Mathematical Invariant |
|---|---|---|---|---|
| **0:00–0:05** | Setup & `d=1` Line | Fade in HUD + 12 noisy points `(t_i, y_i)`. Fit degree `d=1` line; draw vertical residual drop-lines. | `UL`: "Act 1: Data Fitting as Projection"<br>`UR`: $\min_{\mathbf{w}}\|A\mathbf{w}-\mathbf{y}\|_2^2 \iff A^\top\mathbf{r}=\mathbf{0}$ | Underfitting: `res = 1.90`, `\|\|w\|\| = 0.10` |
| **0:05–0:13** | Cubic `d=3` Fit | Morph curve & residuals smoothly to `d=3` cubic polynomial. Right-hand bars update dynamically. | `DR`: `deg d = 3`, `res = 0.94`, `\|\|w\|\| = 0.91` | Clean signal capture without blowing up weights |
| **0:13–0:24** | Degree `d=9` Overfit | Morph to `d=9` Vandermonde fit: residual plunges (`0.11`) as curve whips near boundaries and `\|\|w\|\|` spikes to `76.6`! Highlight `r perp C(A)` right-angle schematic. | `DR`: `deg d = 9`, `res = 0.11`, `\|\|w\|\| = 76.6` (`ERROR_COLOR`) | Tiny $\sigma_9 \approx 1.9\times 10^{-3}$ amplifies noise into huge $\|\mathbf{w}\|_2$ |

---

## Act 2: Dynamic Deformation & Invariant Discovery — Ridge Trade-off & SVD Spectral Filter
- **Duration**: 0:24 – 0:54 (~30.0 s)
- **Pedagogical Objective**: Sweep $\log_{10}(\lambda) \in [-6, 2]$ via `ValueTracker` + `always_redraw` to show how Ridge damping $\mathbf{w}(\lambda) = (A^\top A + \lambda I)^{-1}A^\top \mathbf{y}$ continuously tames the `d=9` curve, traces the Pareto trade-off curve, and suppresses small singular modes via $\phi_i(\lambda) = \frac{\sigma_i^2}{\sigma_i^2 + \lambda}$.

### Visual Assets & Layout
- **Left Canvas**: Data-fitting `Axes` (`x_length=5.6, y_length=4.0`) showing live Ridge curve `p_lambda(t)` (`SUBSPACE_COLOR`) vs the 12 points (`VEC_COLOR`).
- **Right-Top Canvas**: **Pareto Trade-off Curve** (`Axes`: horizontal `||Aw - y||_2^2`, vertical `log10(||w||_2^2 + 1e-6)` or `||w||_2`) with a glowing yellow dot moving monotonically along the trade-off curve and a `RightAngle` projection inset illustrating $A^\top(\mathbf{y} - A\mathbf{w}) = \lambda\mathbf{w}$.
- **Right-Bottom Canvas**: **SVD Spectral Filter Bars** ($\phi_i(\lambda) = \sigma_i^2/(\sigma_i^2+\lambda)$ for $i=1,\dots,10$) colored smoothly from `I_HAT_COLOR` ($\phi \approx 1$) to `ERROR_COLOR` ($\phi \approx 0$).

### Choreography & Timeline
| Time (s) | Phase | Canvas Action | HUD Status | Mathematical Invariant |
|---|---|---|---|---|
| **0:24–0:30** | Ridge Setup | Transition to 3-panel Ridge dashboard at `log10(lam) = -6.0` (overfitted curve, all 10 filter bars near `1.0`). | `UL`: "Act 2: Ridge Trade-off & SVD Filter"<br>`UR`: $\phi_i(\lambda) = \frac{\sigma_i^2}{\sigma_i^2+\lambda}$ | At $\lambda = 10^{-6}$, $\phi_{10} \approx 0.78$, wild curve |
| **0:30–0:44** | Continuous `ValueTracker` Sweep | Animate `log_lam: -6 -> 2` (`run_time=10.0`). Watch boundary wiggles relax into smooth fit around `lam = 10^-2`, filter bars drop left-to-right from mode 10 inward, and Pareto dot glide smoothly down-right. | `DL` / `DR`: live `log10(lam)`, `\|\|Aw-y\|\|^2`, `\|\|w\|\|` | Residual $\uparrow$ monotonically, $\|\mathbf{w}\|_2 \downarrow$ monotonically |
| **0:44–0:54** | Sweet-Spot Pause | Sweep back slightly to optimal `log10(lam) = -2.0` (`lam = 0.01`), pulse smooth curve and active filter bars, then clean fade out. | `DR`: `Optimal balance at lam = 1e-2` | Effective degrees of freedom $\operatorname{df}(\lambda) = \sum \phi_i(\lambda)$ |

---

## Act 3: Color-Coded Algebraic Morph — Constrained Least Squares & KKT Block System
- **Duration**: 0:54 – 1:24 (~30.0 s)
- **Pedagogical Objective**: Visualize constrained least squares $\min \|A\mathbf{w} - \mathbf{y}\|_2^2$ s.t. $C\mathbf{w} = \mathbf{d}$ in $\mathbb{R}^2$ parameter space, showing elliptical level sets expanding from $\mathbf{w}_{\text{LS}}$ to kiss the constraint line tangentially ($\nabla f(\mathbf{w}^*) \perp \mathcal{H}$ with `RightAngle`), then morphing color-coded equations into the KKT saddle-point block matrix.

### Visual Assets & Layout
- **Left/Center Canvas**: Isotropic `NumberPlane` (`x_range=[-1.0, 2.5, 0.5], y_range=[-1.0, 2.5, 0.5]`, `x_length=5.6, y_length=5.6` shifted `LEFT * 2.5 + DOWN * 0.2`) with dimmed ghost grid (`stroke_opacity=0.22`).
  - Unconstrained $\mathbf{w}_{\text{LS}}$ (`VEC_COLOR` dot), constraint hyperplane $C\mathbf{w} = \mathbf{d}$ (`K_HAT_COLOR` line), expanding elliptical level-set `ParametricFunction` driven by `c_tracker`, constrained optimum $\mathbf{w}^*$ (`I_HAT_COLOR` dot), outward gradient $-\nabla f(\mathbf{w}^*)$ (`ERROR_COLOR`), constraint normal $C^\top\boldsymbol{\nu}^*$ (`I_HAT_COLOR`), and `RightAngle` marker at $\mathbf{w}^*$.
- **Right Canvas**: Color-coded `MathTex` equations (`set_color_by_tex`) morphing from geometric stationarity + feasibility into the $2\times 2$ KKT saddle block system.

### Choreography & Timeline
| Time (s) | Phase | Canvas Action | HUD Status | Mathematical Invariant |
|---|---|---|---|---|
| **0:54–1:02** | Level Sets & Hyperplane | Draw parameter plane, $\mathbf{w}_{\text{LS}}$, and hyperplane $C\mathbf{w} = \mathbf{d}$. Note $\mathbf{w}_{\text{LS}} \notin \mathcal{H}$. | `UL`: "Act 3: Constrained LS & KKT"<br>`DR`: $C\mathbf{w}_{\text{LS}} \ne \mathbf{d}$ | Unconstrained optimum violates constraint |
| **1:02–1:12** | Elliptical Kiss & `RightAngle` | Expand level-set ellipse from $\mathbf{w}_{\text{LS}}$ until it kisses $C\mathbf{w} = \mathbf{d}$ at $\mathbf{w}^*$. Draw $-\nabla f(\mathbf{w}^*)$, $C^\top\boldsymbol{\nu}^*$, and `RightAngle` marker against hyperplane. | `DR`: $\nabla f(\mathbf{w}^*) + C^\top\boldsymbol{\nu}^* = \mathbf{0}$ | Tangency $\iff$ normal alignment ($\nabla f \perp \mathcal{H}$) |
| **1:12–1:24** | Color-Coded Algebraic Morph | `TransformMatchingTex` / color-coded morph of stationarity & feasibility into $\begin{bmatrix} 2\mathbf{A}^\top\mathbf{A} & \mathbf{C}^\top \\ \mathbf{C} & \mathbf{0} \end{bmatrix}\begin{bmatrix} \mathbf{w}^* \\ \boldsymbol{\nu}^* \end{bmatrix} = \begin{bmatrix} 2\mathbf{A}^\top\mathbf{y} \\ \mathbf{d} \end{bmatrix}$. | `UR`: Color-coded KKT Saddle System | Exact primal-dual linear solve |

---

## Act 4: Numerical Stress Test — Vandermonde Conditioning & Stacked-Matrix QR Trick
- **Duration**: 1:24 – 1:52 (~28.0 s)
- **Pedagogical Objective**: Expose catastrophic squaring of condition numbers in Normal Equations on a degree-10 Vandermonde matrix ($\kappa_2(A) > 10^7 \implies \kappa_2(A^\top A) > 10^{14}$) and prove the VMLS stacked-matrix QR trick restores accuracy without forming $A^\top A$.

### Visual Assets & Layout
- **Left Canvas**: Log-scale `Axes(x_range=[4, 12, 2], y_range=[-15, 2, 3])` plotting $\log_{10}(\|\hat{\mathbf{w}} - \mathbf{w}_{\text{true}}\|_2 / \|\mathbf{w}_{\text{true}}\|_2)$ across Vandermonde degrees $d = 4 \dots 12$ on $t \in [0.5, 1.5]$:
  - Normal Equations curve (`J_HAT_COLOR` / `ERROR_COLOR`) crashing up past $10^0$ (`>100%` error) as $\kappa(A^\top A)$ crosses IEEE-754 `1/eps_mach ~ 4.5e15`!
  - Stacked-Matrix QR curve (`I_HAT_COLOR`) staying linear and clean at $\mathcal{O}(\kappa(A)\epsilon_{\text{mach}})$.
- **Right Canvas**: Color-coded VMLS Stacked QR equivalence panel + degree-10 telemetry HUD (`kappa(A) = 7.02e9`, `kappa(A^T A) = 4.93e19`, `rel_err NE = 7.89`, `rel_err QR = 9.46e-8`).

### Choreography & Timeline
| Time (s) | Phase | Canvas Action | HUD Status | Mathematical Invariant |
|---|---|---|---|---|
| **1:24–1:32** | Conditioning Blowup | Draw log-error axes and sweep degree marker `d: 4 -> 10` on Vandermonde $[0.5, 1.5]$. Watch Normal Equations curve spike off the `1e0` failure line! | `UL`: "Act 4: Conditioning & Stacked QR"<br>`DR`: $\kappa(A^\top A) = \kappa(A)^2 > 10^{16}$ | Normal equations square $\kappa(A)$ into `float64` floor |
| **1:32–1:44** | Stacked QR Rescue | Reveal Stacked QR curve staying accurate (`9.5e-8` at `d=10`). Display stacked matrix equivalence $\min\left\|\begin{bmatrix}A \\ \sqrt{\lambda}I\end{bmatrix}\mathbf{w}-\begin{bmatrix}\mathbf{y}\\ \mathbf{0}\end{bmatrix}\right\|_2^2$. | `UR`: VMLS Stacked QR Identity | Householder QR avoids forming $A^\top A$ |
| **1:44–1:52** | Master Summary Card | Fade into centered summary card linking Projection ($A^\top\mathbf{r}=0$), Ridge SVD Filter, KKT Saddle Block, and Stacked QR. | Center HUD Card | Four pillars of numerical least squares |
