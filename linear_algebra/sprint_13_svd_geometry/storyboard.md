# Part 2: 4-Act Visual Storyboard — SVD Geometry ($A = U\Sigma V^\top$) & Polar Decomposition

## Scene Specifications & Global Canvas Layout
- **Frame Resolution**: `1920x1080` (`16:9` widescreen, world bounds `[-7.11, 7.11] x [-4.0, 4.0]`)
- **Scene Engine**: `ThreeDScene` starting flat at `phi=0, theta=-90*DEGREES` for 2D Acts 1–3, smoothly transitioning via `move_camera(phi=65*DEGREES, theta=-45*DEGREES, run_time=1.5)` for Act 4 Beat 1 (3D $\mathbb{R}^3 \to \mathbb{R}^2$ collapse), and returning flat (`phi=0, theta=-90*DEGREES`) for Polar Decomposition & Master Summary.
- **Background Color**: `#1C1C24`
- **Semantic Color Palette**:
  - `I_HAT_COLOR = "#83C167"` ($\mathbf{v}_1, \mathbf{u}_1$, row/col basis 1)
  - `J_HAT_COLOR = "#FC6255"` ($\mathbf{v}_2, \mathbf{u}_2$, row/col basis 2)
  - `K_HAT_COLOR = "#58C4DD"` ($\mathbf{v}_3 \in \mathcal{N}(A)$, 3D axis / SVD factor $U$)
  - `VEC_COLOR = "#FFFF00"` (Unit circle $S^1$, $A\mathbf{v}_i$, $\Sigma$ highlight)
  - `SUBSPACE_COLOR = "#29ABCA"` (`RightAngle` markers, $\mathcal{C}(A^\top) / \mathcal{C}(A)$)
  - `ERROR_COLOR = "#FF862F"` (EVD failure / $\mathcal{N}(A) / \mathcal{N}(A^\top)$)
  - `AREA_COLOR = "#9A72AC"` (Polar SPD stretch $P$ / ellipsoid fill / $V^\top$)
- **HUD Panel Rules**:
  - Dark HUD cards (`fill_color=BLACK, fill_opacity=0.88, corner_radius=0.1, buff=0.2`) pinned via `add_fixed_in_frame_mobjects(...)` to `UL`, `UR`, `DL`, `DR`.
  - Clean `FadeOut` + `remove_fixed_in_frame_mobjects(...)` + `self.remove(...)` between every act.
  - Dimmed ghost reference grids (`stroke_opacity=0.22`) behind transforming `NumberPlane`s.

---

## Act 1: Concrete Spatial Puzzle (Universal Sphere-to-Ellipsoid vs. EVD Failure)
- **Duration**: ~22 s
- **Pedagogical Objective**: Contrast EVD failure on a defective shear $A_{\text{def}} = \begin{bmatrix} 1.4 & 1.3 \\ 0.0 & 1.4 \end{bmatrix}$ (repeated $\lambda=1.4$, only 1 eigenvector $\mathbf{e}_1$; plus non-square $m\ne n$ has no EVD) against universal SVD $A\mathbf{v}_i = \sigma_i\mathbf{u}_i$ mapping orthonormal $\{\mathbf{v}_1,\mathbf{v}_2\}$ onto orthogonal semi-axes $\{\sigma_1\mathbf{u}_1,\sigma_2\mathbf{u}_2\}$.

| Phase | Visual Action | HUD Panels | Invariant |
|---|---|---|---|
| **Setup** | Split Left/Right isotropic `NumberPlane`s (`stroke_opacity=0.22` ghost behind active plane) with unit circles $S^1$. | UL: Act 1 Title; UR: $A_{\text{def}} = \begin{bmatrix} 1.4 & 1.3 \\ 0 & 1.4 \end{bmatrix}$ | Non-square & defective matrices break EVD |
| **EVD vs SVD** | Left shows single eigenvector $\mathbf{e}_1$ (warning: defective, no $\mathbf{e}_2$!). Right shows orthonormal $\{\mathbf{v}_1,\mathbf{v}_2\}$ with `RightAngle` on $S^1$. | DL: `EVD: 1 eigenvector (FAILS)`; DR: `SVD: orthonormal V -> orthogonal Sigma*U` | $\mathbf{v}_1^\top \mathbf{v}_2 = 0$ |
| **Warp** | `t_tracker: 0 -> 1` warps both planes by $(1-t)I + tA_{\text{def}}$. Left shears space while missing a second eigen-axis; Right maps $\{\mathbf{v}_1,\mathbf{v}_2\}$ smoothly onto orthogonal ellipse semi-axes $\{\sigma_1\mathbf{u}_1,\sigma_2\mathbf{u}_2\}$ with `RightAngle`. | DR: live $\sigma_1 \approx 2.19, \sigma_2 \approx 0.89$, $\mathbf{u}_1^\top\mathbf{u}_2 = 0.00$ | $A\mathbf{v}_i = \sigma_i\mathbf{u}_i$ holds universally |

---

## Act 2: Dynamic Deformation ($V^\top \to \Sigma \to U$ Choreographed Warp)
- **Duration**: ~28 s
- **Pedagogical Objective**: Decompose $A_{\text{warp}} = \begin{bmatrix} 1.5 & 0.9 \\ 0.1 & 0.8 \end{bmatrix}$ via `ValueTracker` ($s \in [0, 3]$) and `always_redraw` into three exact geometric stages: (1) $V^\top$ rigid rotation, (2) $\Sigma$ axis-aligned stretch, (3) $U$ rigid rotation, preserving orthogonality at every stage.

| Phase | Visual Action | HUD Panels | Invariant |
|---|---|---|---|
| **Init** | Central isotropic plane + ghost grid (`stroke_opacity=0.22`) + $S^1$ + $\{\mathbf{v}_1,\mathbf{v}_2\}$ with `RightAngle`. | UL: Act 2 Title; UR: $A = U\Sigma V^\top$ | Canonical SVD ($\det U = \det V^\top = +1$) |
| **Stage 1 ($s: 0\to 1$)** | Rigid rotation $V^\top$ ($-37.09^\circ$) aligns $(\mathbf{v}_1,\mathbf{v}_2)$ onto $(\mathbf{e}_1,\mathbf{e}_2)$. | DL: live `step` & `sigma_1, sigma_2`; DR: `Stage 1: V^T (Rigid Align)` | $\|V^\top \mathbf{v}_i\|_2 = 1$, $90^\circ$ preserved |
| **Stage 2 ($s: 1\to 2$)** | Stretch $\Sigma = \operatorname{diag}(\sigma_1, \sigma_2)$ warps $S^1$ into axis-aligned ellipse ($\sigma_1 \approx 1.83, \sigma_2 \approx 0.61$). | DR: `Stage 2: Sigma (Axis Stretch)` | Orthogonal axes stay perpendicular |
| **Stage 3 ($s: 2\to 3$)** | Rigid rotation $U$ ($+17.91^\circ$) tilts ellipse onto $\{\sigma_1\mathbf{u}_1,\sigma_2\mathbf{u}_2\}$ with `RightAngle`. | DR: live $\|A\mathbf{v}_i - \sigma_i\mathbf{u}_i\|_2 = 0.000$ | $U \Sigma V^\top = A$ verified live |

---

## Act 3: Color-Coded Algebraic Morph (SVD–EVD Bridge & Four Fundamental Subspaces)
- **Duration**: ~26 s
- **Pedagogical Objective**: Derive $A^\top A = V\Sigma^2 V^\top$ and $A A^\top = U\Sigma^2 U^\top$ via color-coded `MathTex` morphs, then display the 4 Fundamental Subspaces from columns of $V$ and $U$ for rank-1 $A_{\text{sub}} = \begin{bmatrix} 1.2 & 0.9 \\ 0.8 & 0.6 \end{bmatrix}$.

| Phase | Visual Action | HUD Panels | Invariant |
|---|---|---|---|
| **Beat 1: SVD–EVD Bridge** | Center-stage color-coded `MathTex` (`set_color_by_tex`) morphs $A = U\Sigma V^\top$ into $A^\top A = V\Sigma^2 V^\top$ and $A A^\top = U\Sigma^2 U^\top$ with $U^\top U = I$, $V^\top V = I$ cancellation braces. | UL: Act 3 Title; UR: $\lambda_i(A^\top A) = \lambda_i(AA^\top) = \sigma_i^2$ | Symmetric PSD EVD recovers $V, U, \sigma_i^2$ |
| **Beat 2: 4 Fundamental Subspaces** | Split Domain $\mathbb{R}^2$ (Left: $\mathcal{C}(A^\top)=\operatorname{span}\{\mathbf{v}_1\}$ $\perp$ $\mathcal{N}(A)=\operatorname{span}\{\mathbf{v}_2\}$ with `RightAngle`) and Codomain $\mathbb{R}^2$ (Right: $\mathcal{C}(A)=\operatorname{span}\{\mathbf{u}_1\}$ $\perp$ $\mathcal{N}(A^\top)=\operatorname{span}\{\mathbf{u}_2\}$ with `RightAngle`), plus connecting arrow $A\mathbf{v}_1 = \sigma_1\mathbf{u}_1$ and $\mathcal{N}(A) \to \mathbf{0}$. | DL: Domain $\mathcal{C}(A^\top) \oplus \mathcal{N}(A) = \mathbb{R}^n$; DR: Codomain $\mathcal{C}(A) \oplus \mathcal{N}(A^\top) = \mathbb{R}^m$ | Rank-Nullity $r + (n-r) = n$ directly from $\Sigma$ |

---

## Act 4: 3D $\mathbb{R}^3 \to \mathbb{R}^2$ Collapse & Polar Decomposition ($A = Q P$)
- **Duration**: ~30 s
- **Pedagogical Objective**: Move camera to 3D (`phi=65*DEGREES, theta=-45*DEGREES`) to watch $A_{2\times 3} = \begin{bmatrix} 1.3 & 0.5 & -0.4 \\ 0.2 & 1.1 & 0.6 \end{bmatrix}$ flatten the 3D unit sphere $S^2$ (`resolution=(14,14)`) onto a 2D ellipse in the $xy$-plane while crushing $\mathbf{v}_3 \in \mathcal{N}(A)$ to $\mathbf{0}$; then return flat (`phi=0, theta=-90*DEGREES`) to animate Polar Decomposition $A_{\text{pol}} = Q_{\text{rot}} P_{\text{SPD}}$ and display the Sprint 13 Master Summary card.

| Phase | Visual Action | HUD Panels | Invariant |
|---|---|---|---|
| **Beat 1: 3D Collapse** | `move_camera(phi=65°, theta=-45°)`; lean `Surface` sphere $S^2$ (`resolution=(14,14)`), `Dot3D` (`resolution=(6,6)`), and triad $\{\mathbf{v}_1,\mathbf{v}_2,\mathbf{v}_3\}$. Interpolate $t: 0\to 1$: sphere flattens onto $z=0$ ellipse $\{\sigma_1\mathbf{u}_1,\sigma_2\mathbf{u}_2\}$ while $\mathbf{v}_3$ crushes to $\mathbf{0}$. (No ambient rotation during `wait`). | UL: Act 4 Title; UR: $A_{2\times 3}: \mathbb{R}^3 \to \mathbb{R}^2$; DR: $\sigma_3 = 0 \implies \mathbf{v}_3 \in \mathcal{N}(A)$ | $\operatorname{rank}(A_{2\times 3}) = 2,\; \dim\mathcal{N}(A) = 1$ |
| **Beat 2: Polar Decomposition** | `move_camera(phi=0, theta=-90°)`; 2D plane shows $A_{\text{pol}} = (UV^\top)(V\Sigma V^\top) = Q_{\text{rot}} P_{\text{SPD}}$: step 1 applies SPD stretch $P_{\text{SPD}}$ along fixed $\{\mathbf{v}_1,\mathbf{v}_2\}$; step 2 rotates rigidly by $Q_{\text{rot}}$. | UR: $A = Q_{\text{rot}} P_{\text{SPD}}$; DL: $Q^\top Q = I$, $P = P^\top \succeq 0$ | Separates pure strain $P$ from rigid rotation $Q$ |
| **Summary** | Centered Sprint 13 Master Summary HUD card (`wait(2.2)`). | Center Card: 4 core SVD + Polar invariants | Ready for Sprint 14 |
