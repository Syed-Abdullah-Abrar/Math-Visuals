# Part 2: 4-Act Visual Storyboard — Spectral Theorem, Rayleigh Quotient & Cholesky Factorization

## Scene Specifications & Global Canvas Layout
- **Frame Resolution**: `1920x1080` (`16:9`, world bounds `[-7.11, 7.11] x [-4.0, 4.0]`)
- **Scene Class Hierarchy**: `BaseSpectralRayleighCholeskyScene(ThreeDScene)` with standalone single-act classes (`Act1SkewedVsOrthogonal`, `Act2QuadraticForms3D`, `Act3RayleighCourantFischer`, `Act4CholeskyAndJitter`) and master `SpectralRayleighCholeskyScene`.
- **Hybrid 2D/3D Camera Protocol**:
  - **Acts 1, 3, 4 (2D Flat)**: Camera locked at `phi=0, theta=-90*DEGREES`.
  - **Act 2 (3D Landscape)**: Transitions smoothly via `self.move_camera(phi=65*DEGREES, theta=-45*DEGREES, run_time=1.5)`, uses lean `Surface(..., resolution=(14, 14))` and `Dot3D(..., resolution=(6, 6))`, stops ambient rotation before any `wait()`, and returns flat via `self.move_camera(phi=0, theta=-90*DEGREES, run_time=1.2)`.
- **HUD Pinning & Zero-Overlap Contract**:
  - Every HUD card uses `make_hud_panel(..., fill_color=BLACK, fill_opacity=0.88, corner_radius=0.1, buff=0.2)` pinned to `UL`, `UR`, `DL`, or `DR`.
  - Every 2D HUD card in `ThreeDScene` is registered with `self.add_fixed_in_frame_mobjects(...)` before animating, and cleaned up with `FadeOut` + `self.remove_fixed_in_frame_mobjects(...)` + `self.remove(...)` between acts.
- **Ghost Reference Grids**: Dimmed static `NumberPlane` ghost grids (`stroke_opacity=0.22`) remain underneath all transforming `NumberPlane`s.
- **Target Duration**: ~105–125 seconds total across Acts 1–4.

---

## Act 1: Skewed vs. Orthogonal Eigenvectors (Concrete Spatial Puzzle, 2D)
- **Duration**: ~26 s
- **Pedagogical Objective**: Contrast a non-symmetric matrix $A_{\text{skew}} = \begin{bmatrix} 2.0 & 1.2 \\ 0.3 & 1.1 \end{bmatrix}$ ($\lambda = 2.3, 0.8$; eigenvectors skewed at $59.04^\circ$) against symmetric $S = \begin{bmatrix} 2.2 & 0.9 \\ 0.9 & 1.3 \end{bmatrix}$ ($\lambda_1 \approx 2.756, \lambda_2 \approx 0.744$; eigenvectors locked at `RightAngle` $90.0^\circ$), revealing $S = Q \Lambda Q^\top = \lambda_1 \mathbf{q}_1 \mathbf{q}_1^\top + \lambda_2 \mathbf{q}_2 \mathbf{q}_2^\top$.

### Visual Assets & Choreography
1. **Setup (`0:00–0:05`)**: Dual side-by-side `NumberPlane`s (`LEFT * 3.15 + DOWN * 0.1`, `RIGHT * 3.15 + DOWN * 0.1`) over static dimmed ghost grids (`stroke_opacity=0.22`). Draw unit circles $S^1$, eigenlines, unit eigenvectors $\mathbf{v}_1, \mathbf{v}_2$ (left) and $\mathbf{q}_1, \mathbf{q}_2$ with `RightAngle` (right).
2. **Deformation (`0:05–0:16`)**: `t_tracker: 0 -> 1` morphs the left and right grids and unit circles via $(1-t)I + tA_{\text{skew}}$ and $(1-t)I + tS$. On the left, the ellipse's principal axes do NOT align with the skewed eigenlines ($\angle = 59.04^\circ$, highlighted in `ERROR_COLOR`). On the right, the ellipse semi-axes align **exactly** with $\mathbf{q}_1, \mathbf{q}_2$ locked by `RightAngle` ($90.00^\circ$, `I_HAT_COLOR` and `J_HAT_COLOR`).
3. **Spectral Outer-Product Breakdown (`0:16–0:26`)**: `UR` HUD morphs to $S = Q \Lambda Q^\top = \lambda_1 \mathbf{q}_1 \mathbf{q}_1^\top + \lambda_2 \mathbf{q}_2 \mathbf{q}_2^\top$ while pulsing the two orthogonal principal-axis spans $\lambda_1 \mathbf{q}_1$ and $\lambda_2 \mathbf{q}_2$.

---

## Act 2: 3D Quadratic Forms $z = \mathbf{x}^\top S \mathbf{x}$ & Definiteness (3D Camera Act)
- **Duration**: ~30 s
- **Pedagogical Objective**: Visualize how eigenvalue signs govern the 3D curvature of $z = \mathbf{x}^\top S \mathbf{x}$ as $S$ continuously morphs across **SPD** ($\lambda_1, \lambda_2 > 0$, convex bowl), **Indefinite** ($\lambda_1 > 0 > \lambda_2$, hyperbolic saddle), and **PSD** ($\lambda_1 > 0, \lambda_2 = 0$, parabolic trough).

### Visual Assets & Choreography
1. **Camera Transition (`0:26–0:29`)**: `self.move_camera(phi=65*DEGREES, theta=-45*DEGREES, run_time=1.5)` as `ThreeDAxes` and `Surface(..., resolution=(14, 14))` for SPD ($S_{\text{SPD}} = Q \operatorname{diag}(1.4, 0.7) Q^\top$) fade in. Principal directions $\mathbf{q}_1, \mathbf{q}_2$ sit on the $xy$-plane with a 3D `Dot3D(..., resolution=(6, 6))` at the origin.
2. **SPD Bowl $\to$ Indefinite Saddle (`0:29–0:41`)**: Brief `begin_ambient_camera_rotation(rate=0.22)` during surface reveal, then `stop_ambient_camera_rotation()` before holding. Morph surface cleanly via `Transform(surf, surf_indef)` while updating live $\lambda_2$ `DecimalNumber` in the pinned `DL` HUD from $+0.70 \to -0.90$. Highlight upward curvature along $\mathbf{q}_1$ vs downward plunge along $\mathbf{q}_2$.
3. **Indefinite Saddle $\to$ PSD Trough & Return Flat (`0:41–0:56`)**: `Transform(surf, surf_psd)` morphs $\lambda_2: -0.90 \to 0.00$, flattening the surface into a zero-curvature parabolic trough along the null line $\operatorname{span}(\mathbf{q}_2)$. Fade out 3D objects, unpin HUDs, and return camera flat (`phi=0, theta=-90*DEGREES`).

---

## Act 3: Rayleigh Quotient & Courant–Fischer Min-Max (2D Flat)
- **Duration**: ~28 s
- **Pedagogical Objective**: Prove $\lambda_{\min} \le R_S(\mathbf{u}) = \frac{\mathbf{u}^\top S \mathbf{u}}{\mathbf{u}^\top \mathbf{u}} \le \lambda_{\max}$ geometrically by sweeping $\mathbf{u}(\theta)$ around $S^1$ while plotting $R_S(\mathbf{u}(\theta))$ in real time on a synchronized 2D HUD plot (Murphy §7.4.8).

### Visual Assets & Choreography
1. **Color-Coded Algebraic Morph (`0:56–1:03`)**: `UR` HUD uses `MathTex` with `set_color_by_tex` to morph $\mathbf{x}^\top S \mathbf{x} \to R(\mathbf{u}) = \frac{\mathbf{u}^\top S \mathbf{u}}{\mathbf{u}^\top \mathbf{u}}$ and display the Courant–Fischer bounds $\lambda_{\min} \le R(\mathbf{u}) \le \lambda_{\max}$.
2. **Synchronized $S^1$ Sweep (`1:03–1:24`)**: Left `NumberPlane` (over ghost grid `stroke_opacity=0.22`) shows unit vector $\mathbf{u}(\theta)$ (`VEC_COLOR`), image $S\mathbf{u}(\theta)$ (`SUBSPACE_COLOR`), and orthogonal eigenbasis $\mathbf{q}_1, \mathbf{q}_2$ (`RightAngle`). Right `Axes` plots $R(\theta)$ from $0$ to $2\pi$ with dashed horizontal bounds at $\lambda_{\min} \approx 0.74$ and $\lambda_{\max} \approx 2.76$. `theta_tracker: 0 -> 2*pi` sweeps continuously, pulsing/marking the exact maxima at $\pm\mathbf{q}_1$ and minima at $\pm\mathbf{q}_2$ where $S\mathbf{u} \parallel \mathbf{u}$.

---

## Act 4: Cholesky $S = L L^\top$ & Near-PSD Jitter Injection (2D Flat)
- **Duration**: ~30 s
- **Pedagogical Objective**: Visualize Cholesky reparameterization $\mathbf{x} = L\mathbf{z}$ turning isotropic $\mathcal{N}(0, I)$ into correlated $\mathcal{N}(0, \Sigma)$, then demonstrate IEEE-754 `LinAlgError` on a near-singular covariance ($\lambda_{\min} = -10^{-15}$) and its recovery via diagonal jitter $\Sigma + \varepsilon I$ ($\varepsilon = 10^{-6}$).

### Visual Assets & Choreography
1. **Cholesky Gaussian Sampling (`1:24–1:38`)**: Side-by-side 2D `NumberPlane`s with ghost grids (`stroke_opacity=0.22`). Left plane shows 48 deterministic pseudo-random isotropic samples $\mathbf{z}_i \sim \mathcal{N}(0, I)$ inside $1\sigma/2\sigma$ circles. Applying $L = \operatorname{cholesky}(S)$ smoothly transforms the points to $\mathbf{x}_i = L\mathbf{z}_i$ on the right plane, matching the $1\sigma/2\sigma$ covariance ellipses of $\Sigma = L L^\top$.
2. **Near-PSD Pathology & Jitter Recovery (`1:38–1:54`)**: Replace HUD with empirical matrix $\Sigma_{\text{deg}}$ having $\lambda_{\min} = -10^{-15}$. Calling `np.linalg.cholesky(Sigma_deg)` raises `LinAlgError`, triggering an `ERROR_COLOR` alert card and flashing the collapsed negative-curvature axis. Injecting diagonal jitter $\Sigma_{\text{reg}} = \Sigma_{\text{deg}} + 10^{-6} I$ lifts $\lambda_{\min} \to +10^{-6}$, `np.linalg.cholesky` succeeds, and the Sprint 11 Master Summary Card closes the scene cleanly.
