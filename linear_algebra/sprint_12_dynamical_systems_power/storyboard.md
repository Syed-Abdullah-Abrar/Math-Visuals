# Part 2: 4-Act Visual Storyboard — Dynamical Systems, Power Iteration & Cayley–Hamilton

## Scene Specifications & Global Canvas Layout
- **Frame Resolution**: `1920x1080` (`16:9`, world bounds `[-7.11, 7.11] x [-4.0, 4.0]`)
- **Scene Class Hierarchy**: `BaseDynamicalSystemsPowerScene(Scene)` with standalone classes (`Act1PhasePortraitSwarm`, `Act2PowerIterationDeflation`, `Act3CayleyHamiltonPowers`, `Act4SpectralRadiusMixing`) and master `DynamicalSystemsPowerScene`.
- **HUD Pinning & Zero-Overlap Contract**: All titles, equations, and dynamic `DecimalNumber` readouts sit inside dark HUD panels (`fill_color=BLACK, fill_opacity=0.88, corner_radius=0.1, buff=0.2`) pinned to `UL`, `UR`, `DL`, or `DR`.
- **Ghost Reference Grids**: Dimmed static `NumberPlane` ghost grids (`stroke_opacity=0.22`) sit behind active `NumberPlane`s.
- **Target Duration**: ~95–115 seconds total across Acts 1–4.

---

## Act 1: Phase Portrait Swarm $\mathbf{x}_{t+1} = A \mathbf{x}_t$ (Concrete Spatial Puzzle)
- **Duration**: ~25 s
- **Pedagogical Objective**: Spawn 40 initial vectors distributed around the unit ring and step $t = 0 \dots 8$ under $A = P \Lambda P^{-1}$ ($\lambda_1 = 1.06, \lambda_2 = 0.35$), revealing every trajectory snapping onto the dominant eigenline $\operatorname{span}(\mathbf{v}_1)$.

### Visual Assets & Choreography
1. **Setup (`0:00–0:05`)**: Central `NumberPlane` over dimmed ghost grid (`stroke_opacity=0.22`), dominant eigenline $\operatorname{span}(\mathbf{v}_1)$ (`I_HAT_COLOR`) and subdominant $\operatorname{span}(\mathbf{v}_2)$ (`J_HAT_COLOR`), plus 40 initial dots/vectors around radius `0.9–1.2`.
2. **Discrete Evolution $t = 0 \dots 8$ (`0:05–0:19`)**: Animate each step $t \to t+1$ while leaving fading trajectory polylines behind each of the 40 particles and updating live `DecimalNumber` step counter $t$ in `DL`. By $t = 8$, $(0.35/1.06)^8 \approx 1.4\times 10^{-4}$, so all 40 trajectories collapse cleanly onto $\mathbf{v}_1$.
3. **Invariant Verdict (`0:19–0:25`)**: Pulse $\mathbf{v}_1$ and display $A^t \mathbf{x}_0 = P \Lambda^t P^{-1} \mathbf{x}_0 \sim c_1 \lambda_1^t \mathbf{v}_1$ in `DR` before clean `FadeOut`.

---

## Act 2: Power Iteration & Hotelling Deflation (`ValueTracker` + `RightAngle`)
- **Duration**: ~25 s
- **Pedagogical Objective**: Show unit-normalized power iteration $\mathbf{b}_{k+1} = \frac{A\mathbf{b}_k}{\|A\mathbf{b}_k\|_2}$ converging to $\mathbf{v}_1$, then apply Hotelling deflation $A_2 = A - \lambda_1 \mathbf{v}_1 \mathbf{v}_1^\top$ (symmetric $A$) to annihilate $\mathbf{v}_1$ and converge automatically onto orthogonal $\mathbf{v}_2$ (`RightAngle` locked).

### Visual Assets & Choreography
1. **Power Iteration on $A_{\text{sym}}$ (`0:25–0:38`)**: Left `NumberPlane` (with ghost grid `stroke_opacity=0.22`) shows unit circle $S^1$, target eigenbasis $\mathbf{v}_1, \mathbf{v}_2$ (`RightAngle` marker), and live `ValueTracker`-driven rotating vector $\mathbf{b}_k$ (`VEC_COLOR`) sweeping across $k = 0 \dots 8$ onto $\mathbf{v}_1$. Right side shows synced error badge $\|\mathbf{b}_k - \mathbf{v}_1\|_2 \to 0$.
2. **Hotelling Deflation $A_2 = A - \lambda_1 \mathbf{v}_1 \mathbf{v}_1^\top$ (`0:38–0:50`)**: `UR` HUD morphs to $A_2 = A - \lambda_1 \mathbf{v}_1 \mathbf{v}_1^\top$ ($A_2 \mathbf{v}_1 = \mathbf{0}$). A fresh initial vector $\mathbf{b}_0'$ iterates under $A_2$, snapping onto $\mathbf{v}_2$ locked at `RightAngle` ($90^\circ$) to $\mathbf{v}_1$!

---

## Act 3: Cayley–Hamilton $p(A) = 0$ & Matrix Powers (Color-Coded Algebraic Morph)
- **Duration**: ~24 s
- **Pedagogical Objective**: Prove visually how $A^2 - \operatorname{Tr}(A)A + \det(A)I = 0$ collapses $A^{100}$ and $A^{-1}$ into linear combinations inside the 2D subspace $\operatorname{span}\{I, A\}$ (GATE CS shortcut).

### Visual Assets & Choreography
1. **Color-Coded Algebraic Morph (`0:50–1:02`)**: `MathTex` with `set_color_by_tex` highlights $A^2$, $\operatorname{Tr}(A)$, $\det(A)$, and $I$, morphing $p(\lambda) = \lambda^2 - \operatorname{Tr}(A)\lambda + \det(A) = 0 \implies A^2 = \operatorname{Tr}(A)A - \det(A)I$.
2. **Span Collapse of $A^{100}$ & $A^{-1}$ (`1:02–1:14`)**: Center cards step through the exact polynomial reduction $A^2, A^3, \dots, A^{100} = \alpha_{100} I + \beta_{100} A$ and $A^{-1} = \frac{1}{\det A}(\operatorname{Tr}(A)I - A)$, verified dynamically to `< 1e-14` against `np.linalg.matrix_power(A, 100)` and `np.linalg.inv(A)`.

---

## Act 4: Spectral Radius, Mixing Time & RNN Gradients (Numerical Stress-Test)
- **Duration**: ~26 s
- **Pedagogical Objective**: Contrast $\rho(A) < 1$ (vanishing) vs $\rho(A) > 1$ (exploding), and plot $\log_{10}\|\mathbf{b}_k - \mathbf{v}_1\|_2$ vs $k$ comparing narrow spectral gap $|\lambda_2/\lambda_1| = 0.98$ (slow mixing) against wide gap $|\lambda_2/\lambda_1| = 0.40$ (fast mixing).

### Visual Assets & Choreography
1. **Side-by-Side Regime & Semilog Mixing Plot (`1:14–1:32`)**: Left `Axes` plots $\|A^t \mathbf{x}_0\|_2$ for $\rho(A) = 0.85 < 1$ (vanishing) vs $\rho(A) = 1.08 > 1$ (exploding). Right `Axes` plots $\log_{10} \|\mathbf{b}_k - \mathbf{v}_1\|_2$ for $k = 0 \dots 40$ comparing $|\lambda_2/\lambda_1| = 0.98$ (`ERROR_COLOR`, flat stall) vs $|\lambda_2/\lambda_1| = 0.40$ (`I_HAT_COLOR`, rapid linear drop), driven simultaneously by `k_tracker: 0 -> 40`.
2. **Master Summary Card (`1:32–1:40`)**: Centered Sprint 12 Summary Card recapping $A^t = P\Lambda^t P^{-1}$, Power Iteration & Hotelling Deflation, Cayley–Hamilton $p(A) = 0$, and Spectral Radius / Gap mixing bounds.
