# Part 4: Interactive Parameter Tweaks & Intuition Stress-Test Prompts

## 1. Interactive Parameter Tweaks Guide

`scene_determinants_lu_blocks.py` exposes all 2D test transforms, 3D $A = LU$ factors, $2 \times 2$ block matrices, rank-1 perturbation vectors, and IEEE-754 dimension bounds as module-level NumPy constants with pre-flight assertions.

### Parameter Configuration Matrix

| Parameter Name | Default Value | Recommended Test Values | Pedagogical Objective |
|---|---|---|---|
| `A_SHEAR` | `[[1.0, 1.5], [0.0, 1.0]]` | `[[1.0, 3.0], [0.0, 1.0]]`, `[[1.0, 0.0], [2.0, 1.0]]` | Verify horizontal and vertical shears preserve base $\times$ altitude ($\det = 1$). |
| `A_SCALE_SHEAR` | `[[2.0, 0.8], [0.4, 1.5]]` | `[[1.5, 0.0], [0.0, 2.0]]`, `[[2.2, -0.5], [0.3, 1.2]]` | Measure exact area scaling $\det = ad - bc$. |
| `A_REFLECT` | `[[0.0, 1.0], [1.0, 0.0]]` | `[[-1.0, 0.0], [0.0, 1.0]]`, `[[0.6, 0.8], [0.8, -0.6]]` | Observe orientation inversion ($\det < 0$, CCW $\to$ CW). |
| `L_3D`, `U_3D` | Unit lower `L_3D`, upper `U_3D` (`det=2.52`) | Perturb `L_3D` subdiagonals or `U_3D` diagonal pivots | Confirm $\det(L) = 1$ always and $\det(A) = \prod U_{ii}$ (or $\to 0$ as $U_{33} \to 0$). |
| `A_BLK`, `B_BLK`, `C_BLK`, `D_BLK` | $2\times 2$ blocks ($\det M = 16$) | SPD covariance blocks $\Sigma_{11}, \Sigma_{12}, \Sigma_{21}, \Sigma_{22}$ | Probe Schur complement $\det(M) = \det(A)\det(D - CA^{-1}B)$. |
| `A_LEMMA`, `U_LEMMA`, `V_LEMMA` | $2\times 2$ matrix + $\mathbf{u}, \mathbf{v}$ | Orthogonal/ill-conditioned $A$ with colinear $\mathbf{u}, \mathbf{v}$ | Test rank-1 area jump $\det(A)(1 + \mathbf{v}^\top A^{-1}\mathbf{u})$. |
| `MAX_DIM_IEEE` | `1200` | `1024`, `1075`, `2048` | Pinpoint float64 overflow ($d=1024$) and underflow ($d=1075$) thresholds. |

### How to Modify and Re-Render

```bash
# 1. Low-resolution headless preview (480p15)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py DeterminantsLUBlocksScene

# 2. Interactive local preview (-pql)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pql linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py DeterminantsLUBlocksScene

# 3. Single-act previews
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py Act1SignedAreaOrientation
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py Act2VolumeLUParallelepiped
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py Act3BlockSchurLemma
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py Act4OverflowSlogdetDAGMA

# 4. Production 1080p60 render (headless -qh or interactive -pqh)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -qh --media_dir /tmp/manim_s09 linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py DeterminantsLUBlocksScene
```

---

## 2. Intuition Stress-Test Prompts

### Prompt 1: Why Does $A = LU$ Isolate Volume Scaling in $U$ Only?
- **Question**: Given $PA = LU$ from Gaussian elimination with partial pivoting, why do the strictly sub-diagonal multipliers in $L$ carry zero volume change ($\det L = 1$), and what happens if row permutations $P$ are ignored?
- **Mathematical Proof**:
  Every elementary row-addition operation $E_{ij}(\alpha) = I - \alpha \mathbf{e}_i \mathbf{e}_j^\top$ ($i > j$) adds $\alpha$ times row $j$ to row $i$, shearing the parallelotope parallel to its existing faces without altering any perpendicular altitude. Since $L$ is a product of such unit lower-triangular shear matrices, $L$ is lower triangular with $1$s on its diagonal, so $\det(L) = \prod_{i=1}^n 1 = 1$. By multiplicativity,
  $$\det(P)\det(A) = \det(L)\det(U) = 1 \cdot \prod_{i=1}^n U_{ii} \implies \det(A) = (-1)^s \prod_{i=1}^n U_{ii}$$
  where $s$ is the number of row swaps in $P$ ($\det P = (-1)^s$). Omitting $\det(P)$ gives the wrong sign on odd-swap permutations!
- **NumPy Verification**:
  ```python
  import numpy as np
  from scipy.linalg import lu

  rng = np.random.default_rng(901)
  A = rng.normal(size=(5, 5))
  P, L, U = lu(A)
  assert np.isclose(np.linalg.det(L), 1.0, atol=1e-13)
  det_plu = np.linalg.det(P) * np.prod(np.diag(U))
  assert np.isclose(det_plu, np.linalg.det(A), atol=1e-12)
  ```

### Prompt 2: Schur Complement Conditioning & Gaussian Marginals
- **Question**: Why does conditioning a joint Gaussian $\mathbf{x} = [\mathbf{x}_1, \mathbf{x}_2]^\top \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)$ leave the conditional covariance $\Sigma_{2|1}$ equal to the Schur complement $\Sigma_{22} - \Sigma_{21}\Sigma_{11}^{-1}\Sigma_{12}$, and why does $\det \Sigma = \det(\Sigma_{11})\det(\Sigma_{2|1})$?
- **Mathematical Proof**:
  Block-eliminating the off-diagonal covariance $\Sigma_{12}$ via the unit upper-triangular congruence $T = \begin{bmatrix} I & -\Sigma_{11}^{-1}\Sigma_{12} \\ 0 & I \end{bmatrix}$ ($\det T = 1$) yields:
  $$T^\top \Sigma T = \begin{bmatrix} \Sigma_{11} & 0 \\ 0 & \Sigma_{22} - \Sigma_{21}\Sigma_{11}^{-1}\Sigma_{12} \end{bmatrix}$$
  Taking determinants gives $\det(\Sigma) = \det(\Sigma_{11})\det(\Sigma_{2|1})$, directly explaining why total joint entropy $H(\mathbf{x}_1, \mathbf{x}_2) = H(\mathbf{x}_1) + H(\mathbf{x}_2 \mid \mathbf{x}_1)$ decomposes additively in log-determinant space!
- **NumPy Verification**:
  ```python
  import numpy as np

  G = np.array([[2.0, 0.5, 0.3], [0.5, 1.5, -0.4], [0.3, -0.4, 1.8]])
  S11, S12, S21, S22 = G[:2, :2], G[:2, 2:], G[2:, :2], G[2:, 2:]
  schur = S22 - S21 @ np.linalg.solve(S11, S12)
  assert np.isclose(np.linalg.det(G), np.linalg.det(S11) * np.linalg.det(schur), atol=1e-13)
  ```

### Prompt 3: Matrix Determinant Lemma & Rank-1 Singularity
- **Question**: When does adding a rank-1 matrix $\mathbf{u}\mathbf{v}^\top$ to an invertible matrix $A$ destroy invertibility ($\det(A + \mathbf{u}\mathbf{v}^\top) = 0$)?
- **Mathematical Proof**:
  Factoring $A$ out gives $A + \mathbf{u}\mathbf{v}^\top = A(I + (A^{-1}\mathbf{u})\mathbf{v}^\top)$. Since $\det(I + \mathbf{w}\mathbf{v}^\top) = 1 + \mathbf{v}^\top \mathbf{w}$, we get:
  $$\det(A + \mathbf{u}\mathbf{v}^\top) = \det(A)\,(1 + \mathbf{v}^\top A^{-1}\mathbf{u})$$
  Thus $A + \mathbf{u}\mathbf{v}^\top$ becomes singular if and only if $\mathbf{v}^\top A^{-1}\mathbf{u} = -1$—precisely the pole where the Sherman–Morrison inverse denominator $(1 + \mathbf{v}^\top A^{-1}\mathbf{u})$ vanishes!

### Prompt 4: IEEE-754 Overflow/Underflow Horizon in `float64`
- **Question**: At what exact dimension $d$ does `np.linalg.det(2 * np.eye(d))` overflow to `inf`, and when does `np.linalg.det(0.5 * np.eye(d))` underflow to `0.0`?
- **Mathematical Proof**:
  IEEE-754 binary64 represents normal numbers up to $(2 - 2^{-52})\cdot 2^{1023} \approx 1.79769 \times 10^{308}$ and subnormal numbers down to $2^{-1074} \approx 4.94066 \times 10^{-324}$. Therefore:
  - $2^d$ hits $+\infty$ at $d = 1024$.
  - $2^{-d}$ hits $0.0$ at $d = 1075$.
  In contrast, `np.linalg.slogdet(2 * np.eye(d))` yields `(1.0, d * np.log(2))` cleanly for $d = 1200$ and far beyond, making `slogdet` mandatory for MVN log-likelihoods and DAGMA acyclicity constraints.
