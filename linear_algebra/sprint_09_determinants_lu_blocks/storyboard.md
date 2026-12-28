# Part 2: 4-Act Visual Storyboard — Determinants, $A = LU$, Block Matrices & `slogdet`

## Scene Specifications & Global Canvas Layout
- **Frame Resolution**: `1920x1080` (16:9 widescreen, world bounds `[-7.11, 7.11] x [-4.0, 4.0]`)
- **Engine**: Hybrid `ThreeDScene` (`DeterminantsLUBlocksScene(BaseDeterminantsLUBlocksScene)`)
  - **2D Acts (Acts 1, 3, 4)**: Camera locked flat at `phi = 0, theta = -90*DEGREES`.
  - **3D Act (Act 2)**: Smooth `self.move_camera(phi=65*DEGREES, theta=-45*DEGREES, run_time=1.5)`, returning flat via `move_camera(phi=0, theta=-90*DEGREES, run_time=1.2)` before Act 3.
  - **Performance**: Lean `Dot3D(..., resolution=(6, 6))`, no ambient camera rotation during static `wait(...)` holds.
- **Background Color**: `#1C1C24`
- **Semantic Color Palette**:
  - `I_HAT_COLOR = "#83C167"` ($\hat{\imath}$ / column 1)
  - `J_HAT_COLOR = "#FC6255"` ($\hat{\jmath}$ / column 2 / negative orientation flip)
  - `K_HAT_COLOR = "#58C4DD"` ($\hat{k}$ / column 3)
  - `VEC_COLOR = "#FFFF00"` (highlight / altitude / perturbation $\mathbf{u}$)
  - `SUBSPACE_COLOR = "#29ABCA"` (Schur complement / right-angle markers)
  - `ERROR_COLOR = "#FF862F"` (rank-2 singular collapse / IEEE-754 overflow & underflow)
  - `AREA_COLOR = "#9A72AC"` (unit square / parallelepiped area & volume fill)
- **HUD Panels**: Dark rounded panels (`fill_color=BLACK, fill_opacity=0.88, corner_radius=0.1, buff=0.2`) pinned to `UL`, `UR`, and `DR` via `self.add_fixed_in_frame_mobjects(...)` and cleanly unregistered via `FadeOut` + `self.remove_fixed_in_frame_mobjects(...)` between acts.

---

## Act 1: Signed Area & Orientation Flip in 2D (~28s)
- **Pedagogical Objective**: Establish determinant geometrically as signed 2D area scaling ($\det A$), proving that shear preserves `base * height` ($\det = 1$), scaling+shear multiplies area ($\det = 2.68$), and basis swapping inverts orientation ($\det = -1$, polygon turns `RED_C`).

### Choreography & Timeline
1. **Setup (0:00–0:04)**:
   - Dimmed ghost `NumberPlane` (`stroke_opacity=0.22`), live transforming `NumberPlane`, origin dot, unit square (`AREA_COLOR`, area $= 1.00$), $\hat{\imath}$ (`I_HAT_COLOR`), $\hat{\jmath}$ (`J_HAT_COLOR`), `RightAngle` marker at origin, and CCW orientation arc inside the cell.
   - `UL` HUD: Title ("Act 1: Signed Area & Orientation Flip").
   - `UR` HUD: Live $2 \times 2$ matrix & determinant formula.
   - `DR` HUD: Live `det(A)` and orientation badge (`+1 (CCW)`).
2. **Pure Shear `[[1, 1.5], [0, 1]]` (0:04–0:11)**:
   - `ValueTracker` sweeps $t: 0 \to 1$. Unit square shears into parallelogram; perpendicular altitude line + `RightAngle` at the foot on the $x$-axis appear showing height $= 1.00$ unchanged, so `det = 1.00`.
3. **Scaling + Shear `[[2, 0.8], [0.4, 1.5]]` (0:11–0:19)**:
   - Transform smoothly from identity to `A_SCALE_SHEAR`; parallelogram expands dynamically to $\det = 2.68$.
4. **Orientation Flip `[[0, 1], [1, 0]]` (0:19–0:28)**:
   - Transform across the $\det = 0$ singular diagonal line ($y = x$ collapse) into `A_REFLECT`: polygon color transitions from `AREA_COLOR` to `RED_C`, orientation arc reverses to CW, and `DR` HUD flashes `det = -1.00 (FLIPPED)`.

---

## Act 2: 3D Parallelepiped Volume & $A = LU$ (~32s)
- **Pedagogical Objective**: Elevate signed area to 3D parallelepiped volume and decompose $A = LU$ geometrically: unit lower-triangular $L$ only shears ($\det L = 1$), so all volume scaling resides on $U$'s diagonal ($\det A = \prod U_{ii}$). Collapse $U_{33} \to 0$ to reveal a rank-2 singular pancake ($\det = 0$).

### Choreography & Timeline
1. **Camera Transition & 3D Unit Cube (0:28–0:33)**:
   - `move_camera(phi=65*DEGREES, theta=-45*DEGREES, run_time=1.5)`.
   - `ThreeDAxes`, `Dot3D(..., resolution=(6, 6))` origin, unit cube wireframe + translucent faces (`AREA_COLOR`), and RGB basis triad $(\hat{\imath}, \hat{\jmath}, \hat{k})$.
   - `UL`/`UR`/`DR` fixed-in-frame HUDs show $A = L U$, `det(L) = 1.00`, `det(U) = 2.52`, `det(A) = 2.52`.
2. **Stage 1: $I \to L$ Pure Shear (0:33–0:41)**:
   - `ValueTracker` interpolates $M(t) = I + t(L - I)$ (`L_3D` with unit diagonal). Faces skew, yet `DR` readout stays locked at `Vol = det(L) = 1.00`. Brief controlled camera orbit (`begin_ambient_camera_rotation` -> `wait` avoided; we animate `move_camera` or run ambient rotation strictly *during* an animation and `stop_ambient_camera_rotation()` before `wait`).
3. **Stage 2: $L \to LU = A$ Diagonal Scaling + Upper Shear (0:41–0:50)**:
   - `ValueTracker` interpolates $L \to L U = A$; parallelepiped expands along axes by $U_{11}=1.5, U_{22}=1.2, U_{33}=1.4$, driving live volume `1.00 -> 2.52`.
4. **Stage 3: Rank-2 Singular Pancake $U_{33} \to 0$ (0:50–1:00)**:
   - `ValueTracker` drives $U_{33}: 1.4 \to 0$. The 3D box squashes flat onto the 2D plane spanned by the first two columns, turning `ERROR_COLOR` with `Vol = 0.00 (Rank 2 Pancake)`.
   - Return camera flat (`phi=0, theta=-90*DEGREES`) and clear 3D objects + fixed HUDs.

---

## Act 3: Block Determinants, Schur Complement & Matrix Determinant Lemma (~26s)
- **Pedagogical Objective**: Derive the block-determinant Schur complement identity and rank-1 Matrix Determinant Lemma visually and algebraically, grounding MVN conditionals (Murphy §7.3.5).

### Choreography & Timeline
1. **Block Elimination & Schur Complement Morph (1:00–1:14)**:
   - `UL` HUD: "Act 3: Schur Complement & Det Lemma".
   - Center/Upper stage: Color-coded `MathTex` block equation (`set_color_by_tex`) starting with $M = \begin{bmatrix} A & B \\ C & D \end{bmatrix}$.
   - Animate right-multiplication by unit block upper-triangular shear $\begin{bmatrix} I & -A^{-1}B \\ 0 & I \end{bmatrix}$ ($\det = 1$), morphing $M \to \begin{bmatrix} A & 0 \\ C & D - CA^{-1}B \end{bmatrix}$ and isolating $\det(M) = \det(A)\det(D - CA^{-1}B)$.
   - Concrete $4\times 4$ numeric check in `DR` HUD (`det(M) == det(A) * det(S)` computed via `np.linalg.det`), with `SUBSPACE_COLOR` callout to MVN conditional covariance $\Sigma_{2|1} = \Sigma_{22} - \Sigma_{21}\Sigma_{11}^{-1}\Sigma_{12}$.
2. **Matrix Determinant Lemma Geometry (1:14–1:26)**:
   - Left 2D plane shows $A$-parallelogram (`AREA_COLOR`, area $= \det A$) and rank-1 perturbation $\mathbf{u}\mathbf{v}^\top$ shifting column tips along $\mathbf{u}$ (`VEC_COLOR`), with `RightAngle` perpendicular indicator and live area morph $\det(A) \to \det(A)(1 + \mathbf{v}^\top A^{-1}\mathbf{u})$.
   - `UR` HUD displays $\det(A + \mathbf{u}\mathbf{v}^\top) = \det(A)(1 + \mathbf{v}^\top A^{-1}\mathbf{u})$ with exact dynamic values.

---

## Act 4: IEEE-754 Overflow/Underflow vs. `slogdet` & DAGMA (~26s)
- **Pedagogical Objective**: Expose why `np.linalg.det` catastrophically breaks in high-dimensional ML ($d \ge 1024$) while `np.linalg.slogdet` remains exact, connecting directly to MVN log-likelihood and DAGMA acyclicity.

### Choreography & Timeline
1. **Dual Plot Setup (1:26–1:31)**:
   - Left `Axes`: Dimension $d \in [0, 1200]$ vs raw `det` indicator (`log10` or bounded saturation visual showing the IEEE-754 overflow wall at $d = 1024 \implies \text{inf}$ and underflow floor at $d = 1075 \implies 0.0$ in `ERROR_COLOR`).
   - Right `Axes`: Dimension $d \in [0, 1200]$ vs exact `slogdet` $\log|\det| = \pm d \ln 2 \in [-850, +850]$ (`I_HAT_COLOR` for $2I_d$, `K_HAT_COLOR` for $0.5I_d$).
2. **Animated Dimension Sweep $d: 1 \to 1200$ (1:31–1:44)**:
   - `ValueTracker` sweeps $d$ from $1$ to $1200$.
   - At $d = 1024$, Left plot triggers vertical dashed red/orange cliff (`OVERFLOW -> inf`), and at $d = 1075$, triggers underflow cliff (`UNDERFLOW -> 0.0`). Meanwhile Right plot traces smooth, exact straight lines $\pm d\ln 2$.
   - `DR` HUD shows live `d`, `det(2I_d)` (`inf` after 1023!), `det(0.5I_d)` (`0.0` after 1074!), and exact `slogdet = ±d ln(2)`.
3. **ML Bridge Summary Card (1:44–1:52)**:
   - `UR` / Center-bottom HUD highlights MVN $-\frac{1}{2}\log|\Sigma|$ and DAGMA $h(W) = -\log\det(sI - W \circ W) + d\log s$ powered by `slogdet`.
   - Total runtime: ~112 seconds (within 90–150s target).
