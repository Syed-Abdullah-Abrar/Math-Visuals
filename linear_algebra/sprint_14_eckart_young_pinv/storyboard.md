# Part 2: 4-Act Visual Storyboard — Eckart–Young Low-Rank Approximation, Pseudo-Inverse & Conditioning

## Scene Specifications & Global Canvas Layout
- **Frame Resolution**: `1920x1080` (`16:9` widescreen, world bounds `[-7.11, 7.11] x [-4.0, 4.0]`)
- **Scene Engine**: `Scene` (`BaseEckartYoungPinvScene(Scene)`, `EckartYoungPinvScene(BaseEckartYoungPinvScene)`)
- **Background Color**: `#1C1C24`
- **Semantic Color Palette**:
  - `I_HAT_COLOR = "#83C167"` (Target / stable `rcond` recovery / $\mathcal{C}(A^\top)$)
  - `J_HAT_COLOR = "#FC6255"` (Exploding $\delta\mathbf{x}$ / residual error)
  - `K_HAT_COLOR = "#58C4DD"` (Rank-1 outer product / $\mathcal{C}(A)$ / $A^+$)
  - `VEC_COLOR = "#FFFF00"` (Singular value bars / $\mathbf{b}$ / $\mathbf{x}^+$)
  - `SUBSPACE_COLOR = "#29ABCA"` (`RightAngle` markers / LoRA savings)
  - `ERROR_COLOR = "#FF862F"` (Truncation tail $\sigma_{k+1}$ / $\kappa(A)$ noise)
  - `AREA_COLOR = "#9A72AC"` (Affine solution manifold $\mathbf{x}_0 + \mathcal{N}(A)$ / Frobenius bound)
- **HUD Cards**: Dark HUD panels (`fill_color=BLACK, fill_opacity=0.88, corner_radius=0.1, buff=0.2`) pinned to `UL`, `UR`, `DL`, `DR`. Dimmed ghost reference grids (`stroke_opacity=0.22`) behind transforming/coordinate `NumberPlane`s.

---

## Act 1: Rank-1 Outer Product Sum ($A = \sum \sigma_i \mathbf{u}_i \mathbf{v}_i^\top$)
- **Duration**: ~25 s
- **Pedagogical Objective**: Assemble a structured $16\times 16$ target matrix $A$ layer-by-layer from rank-1 outer products $\sigma_k \mathbf{u}_k \mathbf{v}_k^\top$ alongside a live singular-value scree plot.

| Phase | Visual Action | HUD Panels | Invariant |
|---|---|---|---|
| **Setup** | Left: current rank-1 outer product $\sigma_k \mathbf{u}_k \mathbf{v}_k^\top$ ($16\times 16$ colored square grid). Center: cumulative sum $A_k$ ($16\times 16$ grid). Right: live scree plot (`Axes`) of $\sigma_1 \ge \dots \ge \sigma_{16}$. | UL: Act 1 Title; UR: $A_k = \sum_{i=1}^k \sigma_i \mathbf{u}_i \mathbf{v}_i^\top$ | Rank-1 building blocks |
| **Layer Assembly ($k=1\dots 6, 16$)** | Step $k=1,2,3,4,5,6$, lighting up bar $\sigma_k$ on the scree plot, displaying layer $\sigma_k \mathbf{u}_k \mathbf{v}_k^\top$, and updating cumulative $A_k$ grid; conclude with full $k=16$ exact match. | DL: live `k`, `sigma_k`, energy captured `%`; DR: `Rank-k captures 99.x% energy` | $\sum_{i=1}^{16}\sigma_i^2 = \|A\|_F^2$ |

---

## Act 2: Eckart–Young Optimality & LoRA Compression
- **Duration**: ~26 s
- **Pedagogical Objective**: Sweep truncation rank $k = 1 \dots 8$ via `ValueTracker`, comparing compressed $A_k$ against original $A$, plotting exact bounds $\|A - A_k\|_2 = \sigma_{k+1}$ and $\|A - A_k\|_F = \sqrt{\sum_{i>k}\sigma_i^2}$, and showcasing LoRA parameter compression $k(m+n) \ll mn$.

| Phase | Visual Action | HUD Panels | Invariant |
|---|---|---|---|
| **Comparison** | Left: Target $A$ ($16\times 16$) vs Truncated $A_k$ ($16\times 16$). Right: Dual live error plot (`Axes`) showing $\|A - A_k\|_2 = \sigma_{k+1}$ (`ERROR_COLOR`) and $\|A - A_k\|_F$ (`AREA_COLOR`). | UL: Act 2 Title; UR: Eckart–Young Theorem | Global optimum over all $\operatorname{rank}(B)\le k$ |
| **LoRA Counter** | Live `ValueTracker` sweeps $k=1\dots 8$; DL reads exact `||A-A_k||_2`, `||A-A_k||_F`; DR displays LoRA bottleneck $B A$ ($k(m+n)$ vs $mn$ params + compression ratio). | DL: live error numbers; DR: `LoRA: k(m+n) << mn` | $k=3$: $96/256 = 37.5\%$ params |

---

## Act 3: Moore–Penrose Pseudo-Inverse ($A^+ = V \Sigma^+ U^\top$)
- **Duration**: ~26 s
- **Pedagogical Objective**: Animate $\sigma_i \mapsto 1/\sigma_i$ ($0 \mapsto 0$) via color-coded `MathTex` morph, then show both overdetermined min-residual and underdetermined min-norm geometry with `RightAngle` markers and dimmed ghost grids (`stroke_opacity=0.22`).

| Phase | Visual Action | HUD Panels | Invariant |
|---|---|---|---|
| **Beat 1: Reciprocal Morph** | Center color-coded `MathTex` morphs $A = U\Sigma V^\top \to A^+ = V\Sigma^+ U^\top$ highlighting $\sigma_i \mapsto \sigma_i^{-1}$ and $0 \mapsto 0$, plus the 4 Moore–Penrose axioms. | UL: Act 3 Title; UR: $A^+ = V\Sigma^+ U^\top$ | Unique 4-axiom generalized inverse |
| **Beat 2: Min-Residual & Min-Norm** | Left plane (`stroke_opacity=0.22` ghost): Overdetermined $\mathbf{b} \notin \mathcal{C}(A)$ drops orthogonally (`RightAngle`) onto $\hat{\mathbf{b}} = A\mathbf{x}^+$. Right plane (`stroke_opacity=0.22` ghost): Underdetermined affine solution line $\mathbf{x}_0 + \mathcal{N}(A)$ meets $\mathbf{x}^+ \in \mathcal{C}(A^\top)$ at `RightAngle`. | DL: $\min \|A\mathbf{x}-\mathbf{b}\|_2$; DR: $\min \|\mathbf{x}\|_2$ on $A\mathbf{x}=\mathbf{b}$ | $A A^+ = P_{\mathcal{C}(A)}$, $A^+ A = P_{\mathcal{C}(A^\top)}$ |

---

## Act 4: Conditioning $\kappa(A) = \sigma_{\max}/\sigma_{\min}$ & `rcond` Noise Explosion
- **Duration**: ~28 s
- **Pedagogical Objective**: Construct ill-conditioned $A$ with $\sigma_1 = 10, \sigma_2 = 10^{-4}$ ($\kappa_2(A) = 10^5$), inject tiny noise $\|\delta\mathbf{b}\|_2 = 10^{-3}$ along $\mathbf{u}_2$, watch naive $A^{-1}(\mathbf{b}+\delta\mathbf{b})$ explode by $10^4\times$ ($\|\delta\mathbf{x}\|_2 = 10.0$), then apply Truncated SVD `rcond=1e-2` to recover stability, ending with the Sprint 14 Master Summary Card.

| Phase | Visual Action | HUD Panels | Invariant |
|---|---|---|---|
| **Noise Explosion** | Left: $\mathbf{b} + \delta\mathbf{b}$ (tiny orange tip $10^{-3}$ along $\mathbf{u}_2$). Right: solution space comparing $\mathbf{x}_{\text{true}}$ vs naive $A^{-1}(\mathbf{b}+\delta\mathbf{b})$ shooting off to $\|\delta\mathbf{x}\|_2 = 10.0$ ($10^4\times$ amplification!) with a live `ValueTracker` amplification meter. | UL: Act 4 Title; UR: $\kappa_2(A) = \sigma_1/\sigma_2 = 10^5$ | $\|\delta\mathbf{x}\|_2 = \|\delta\mathbf{b}\|_2/\sigma_2 = 10.0$ |
| **`rcond` Recovery** | Apply Truncated SVD `rcond = 1e-2`: since $\sigma_2/\sigma_1 = 10^{-5} < 10^{-2}$, $1/\sigma_2 \to 0$ clamps the exploding mode and snaps estimate back near $\mathbf{x}_{\text{true}}$. | DL: `Naive: ||dx|| = 10.000`; DR: `pinv(rcond=1e-2): bounded!` | Bias-variance regularization |
| **Summary** | Centered Sprint 14 Master Summary HUD card (`wait(3.2)`). | Center Card: 4 core Sprint 14 invariants | Curriculum complete |
