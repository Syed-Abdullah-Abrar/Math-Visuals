# Part 4: Interactive Parameter Tweaks & Intuition Stress-Test Prompts

## 1. Interactive Parameter Tweaks Guide

`scene_eigenvalues_characteristic.py` exposes the test matrix `A_EIG`, pure rotation `R_ROT`, defective shear `A_DEFECT`, Gershgorin localization matrix `A_GERSH`, and Wilkinson degree/perturbation parameters as module-level NumPy constants with pre-flight assertions.

### Parameter Configuration Matrix

| Parameter Name | Default Value | Recommended Test Values | Pedagogical Objective |
|---|---|---|---|
| `A_EIG` | `[[2.5, 0.75], [0.5, 1.5]]` | `[[3.0, 1.0], [1.0, 3.0]]`, `[[2.0, 1.0], [-0.5, 0.5]]` | Sweep collinearity radar and watch orthogonal vs skewed eigenlines. |
| `ROT_ANGLE` | `math.pi / 4.0` | `math.pi / 6.0`, `math.pi / 2.0` | Observe complex conjugate eigenvalues $e^{\pm i\theta}$ with zero real fixed rays. |
| `A_DEFECT` | `[[2.0, 1.0], [0.0, 2.0]]` | `[[3.0, 2.0], [0.0, 3.0]]`, `[[-1.0, 1.0], [0.0, -1.0]]` | Probe $\text{AM}=2 > \text{GM}=1$ defective Jordan blocks. |
| `WILKINSON_DEG` | `20` | `12`, `16`, `20` | Measure exponential root sensitivity to $2^{-23}$ coefficient noise. |
| `WILKINSON_EPS` | `2.0 ** -23` | `1e-9`, `2.0 ** -23`, `1e-5` | Observe roots migrating into $\mathbb{C}$ well above single-precision rounding. |
| `A_GERSH` | $3 \times 3$ diagonally dominant matrix | Non-symmetric / complex-entry matrices | Verify all eigenvalues remain strictly inside $\bigcup_i D(a_{ii}, R_i)$. |

### How to Modify and Re-Render

```bash
# 1. Headless Low-Res Preview (480p15)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py EigenvaluesCharacteristicScene

# 2. Interactive Preview (-pql)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pql linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py EigenvaluesCharacteristicScene

# 3. Single-Act Previews
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py Act1CollinearityRadar
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py Act2CharacteristicGridCrush
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py Act3SpectralRegimesAndGATE
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py Act4WilkinsonGershgorinQR

# 4. Production 1080p60 Render
/home/uni-kernel/dev/math_cs/.venv/bin/manim -qh --media_dir /tmp/manim_s10 linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py EigenvaluesCharacteristicScene
```

---

## 2. Intuition Stress-Test Prompts

### Prompt 1: Why Does $\det(A - \lambda I) = 0$ Guarantee an Eigenvector?
- **Question**: Explain geometrically why finding collinear rays $A\mathbf{v} = \lambda\mathbf{v}$ ($\mathbf{v} \ne \mathbf{0}$) is identical to finding scalars $\lambda$ where $(A - \lambda I)$ crushes space onto a lower-dimensional hyperplane.
- **Mathematical Proof**:
  Rewriting $A\mathbf{v} = \lambda\mathbf{v}$ gives $(A - \lambda I)\mathbf{v} = \mathbf{0}$. A non-zero vector $\mathbf{v} \ne \mathbf{0}$ can map to $\mathbf{0}$ under the linear operator $(A - \lambda I)$ if and only if $(A - \lambda I)$ is singular ($\det(A - \lambda I) = 0$), meaning it compresses at least one spatial dimension completely to zero.

### Prompt 2: Why Is the Defective Shear $\begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix}$ Non-Diagonalizable?
- **Question**: How can a $2 \times 2$ matrix with real eigenvalue $\lambda = 2$ ($\text{AM} = 2$) fail to have two independent eigenvectors, and what happens to its eigenvector matrix condition number under tiny perturbations?
- **Mathematical Proof**:
  For $A = \begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix}$, $A - 2I = \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}$ has rank $1$, so $\text{GM}(2) = 2 - 1 = 1 < 2 = \text{AM}(2)$. Only $\operatorname{span}(\hat{\imath})$ is invariant. Perturbing $A_{10} = \epsilon > 0$ splits the eigenvalues to $2 \pm \sqrt{\epsilon}$ with eigenvectors $[1, \pm\sqrt{\epsilon}]^\top$, driving $\kappa_2(V) \sim 2/\sqrt{\epsilon} \to \infty$!

### Prompt 3: Rank-1 Outer Product Spectrum ($\mathbf{u}\mathbf{v}^\top$)
- **Question**: Without expanding a $5\times 5$ determinant, what are all five eigenvalues of $M = 3I_5 + \mathbf{u}\mathbf{v}^\top$?
- **Mathematical Proof**:
  Since $\operatorname{rank}(\mathbf{u}\mathbf{v}^\top) \le 1$, $\mathcal{N}(\mathbf{u}\mathbf{v}^\top) = \mathbf{v}^\perp$ has dimension at least $4$, yielding four eigenvalues $0$. The fifth eigenvalue equals $\operatorname{Tr}(\mathbf{u}\mathbf{v}^\top) = \mathbf{v}^\top \mathbf{u}$ (on eigenvector $\mathbf{u}$). Shifting by $3I_5$ adds $3$ to every eigenvalue: $\{3 + \mathbf{v}^\top\mathbf{u}, 3, 3, 3, 3\}$.

### Prompt 4: Why QR Iteration Beats Characteristic Polynomial Root-Finding
- **Question**: Why did Wilkinson's $2^{-23}$ perturbation to $x^{19}$ destroy roots $10..20$ of $W_{20}(x)$, whereas QR iteration on $\operatorname{diag}(1, \dots, 20)$ computes every eigenvalue to machine precision?
- **Mathematical Proof**:
  For $W_{20}(x) = \prod_{k=1}^{20}(x - k)$, the root sensitivity of $r = k$ to a perturbation $\delta a_{19}$ in $x^{19}$ is $\left|\frac{dr}{da_{19}}\right| = \frac{k^{19}}{\prod_{j\ne k}|k - j|} \approx 10^{13}$ near $k = 15, 16$. Conversely, QR iteration $A_k = Q_k R_k,\; A_{k+1} = R_k Q_k = Q_k^\top A_k Q_k$ applies only orthogonal similarity transformations ($\kappa_2(Q_k) = 1$), keeping backward error $\mathcal{O}(\epsilon_{\text{mach}}\|A\|_2)$ without ever forming polynomial coefficients.
