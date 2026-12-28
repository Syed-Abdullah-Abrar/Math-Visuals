# Part 4: Interactive Parameter Tweaks & Intuition Stress-Test Prompts

## 1. Interactive Parameter Tweaks Guide

`scene_spectral_rayleigh_cholesky.py` exposes all symmetric test matrices, skewed comparison matrices, quadratic-form eigenvalue schedules, and near-PSD jitter parameters as module-level NumPy constants. Edit any constant below and re-render to probe alternative geometries and floating-point limits.

### Parameter Configuration Matrix

| Parameter Name | Default Value | Recommended Test Values | Pedagogical Objective |
|---|---|---|---|
| `A_SKEW` | `[[2.0, 1.2], [0.3, 1.1]]` | `[[2.2, 1.4], [0.0, 1.0]]`, `[[1.5, 1.0], [-0.2, 1.2]]` | Vary eigenvector skewness angle relative to $90^\circ$. |
| `S_SYM` | `[[2.2, 0.9], [0.9, 1.3]]` | `[[3.0, 1.0], [1.0, 2.0]]`, `[[1.8, -0.7], [-0.7, 1.4]]` | Test spectral theorem, Rayleigh bounds, and Cholesky $L L^\top$. |
| `LAM_SPD`, `LAM_INDEF`, `LAM_PSD` | `(1.4, 0.7)`, `(1.4, -0.9)`, `(1.4, 0.0)` | `(1.6, 0.2)`, `(1.2, -1.2)`, `(0.8, 0.0)` | Explore 3D curvature steepness across SPD, saddle, and trough regimes. |
| `N_GAUSS_SAMPLES` | `48` | `24`, `80`, `120` | Adjust density of $\mathbf{z} \sim \mathcal{N}(0, I) \mapsto L\mathbf{z}$ cloud. |
| `DEG_MIN_EIG` | `-1e-15` | `-1e-12`, `-1e-8`, `0.0` | Trigger `np.linalg.cholesky` `LinAlgError` at machine epsilon. |
| `JITTER_EPS` | `1e-6` | `1e-8`, `1e-4`, `1e-2` | Observe minimum diagonal jitter required to restore strict SPD. |

### How to Modify and Re-Render

```bash
# Preview low-res (headless)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_11_spectral_rayleigh_cholesky/scene_spectral_rayleigh_cholesky.py SpectralRayleighCholeskyScene

# Production 1080p60 (headless)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -qh linear_algebra/sprint_11_spectral_rayleigh_cholesky/scene_spectral_rayleigh_cholesky.py SpectralRayleighCholeskyScene

# Individual act previews
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_11_spectral_rayleigh_cholesky/scene_spectral_rayleigh_cholesky.py Act2QuadraticForms3D
```

---

## 2. Intuition Stress-Test Prompts

### Prompt 1: Why Real Symmetric Matrices Guarantee Orthogonal Eigenvectors
- **Question**:  
  Why can a non-symmetric matrix like $A_{\text{skew}} = \begin{bmatrix} 2.0 & 1.2 \\ 0.3 & 1.1 \end{bmatrix}$ have skewed eigenvectors ($\angle \approx 59.04^\circ$) while $S = \begin{bmatrix} 2.2 & 0.9 \\ 0.9 & 1.3 \end{bmatrix}$ guarantees $\mathbf{q}_1^\top \mathbf{q}_2 = 0$ and $S = Q \Lambda Q^\top$?
- **Proof**:  
  Suppose $S = S^\top$ with eigenpairs $(\lambda_1, \mathbf{q}_1)$ and $(\lambda_2, \mathbf{q}_2)$ where $\lambda_1 \ne \lambda_2$:
  $$\lambda_1 (\mathbf{q}_1^\top \mathbf{q}_2) = (S\mathbf{q}_1)^\top \mathbf{q}_2 = \mathbf{q}_1^\top S^\top \mathbf{q}_2 = \mathbf{q}_1^\top (S\mathbf{q}_2) = \lambda_2 (\mathbf{q}_1^\top \mathbf{q}_2)$$
  Thus $(\lambda_1 - \lambda_2)(\mathbf{q}_1^\top \mathbf{q}_2) = 0 \implies \mathbf{q}_1^\top \mathbf{q}_2 = 0$.
- **NumPy Verification**:
  ```python
  import numpy as np
  S = np.array([[2.2, 0.9], [0.9, 1.3]])
  lam, Q = np.linalg.eigh(S)
  assert np.allclose(Q.T @ Q, np.eye(2), atol=1e-14)
  assert np.allclose(S, Q @ np.diag(lam) @ Q.T, atol=1e-14)
  ```

### Prompt 2: Quadratic Form Curvature vs. Eigenvalue Signs
- **Question**:  
  How does changing only $\lambda_2$ from $+0.7 \to -0.9 \to 0.0$ in $S = Q \operatorname{diag}(\lambda_1, \lambda_2) Q^\top$ transform $z = \mathbf{x}^\top S \mathbf{x}$ from a convex bowl to a saddle to a trough?
- **Proof**:  
  In eigen-coordinates $\tilde{\mathbf{x}} = Q^\top \mathbf{x}$, cross terms vanish: $z = \lambda_1 \tilde{x}_1^2 + \lambda_2 \tilde{x}_2^2$. Along $\mathbf{q}_2$ ($\tilde{x}_1 = 0$), $z = \lambda_2 \tilde{x}_2^2$ curves up ($\lambda_2 > 0$), down ($\lambda_2 < 0$), or stays identically zero ($\lambda_2 = 0$).

### Prompt 3: Rayleigh Quotient Stationarity and Courant–Fischer Bounds
- **Question**:  
  Why must the extrema of $R_S(\mathbf{u}) = \frac{\mathbf{u}^\top S \mathbf{u}}{\mathbf{u}^\top \mathbf{u}}$ on the unit circle occur precisely at the eigenvectors $\pm\mathbf{q}_1, \pm\mathbf{q}_2$?
- **Proof**:  
  Expanding $\mathbf{u} = c_1 \mathbf{q}_1 + c_2 \mathbf{q}_2$ with $c_1^2 + c_2^2 = 1$ gives $R_S(\mathbf{u}) = \lambda_1 c_1^2 + \lambda_2 c_2^2$, a convex combination of $\lambda_1$ and $\lambda_2$ strictly bounded in $[\lambda_{\min}, \lambda_{\max}]$. Moreover, $\nabla_{\mathbf{u}} R_S(\mathbf{u}) = \frac{2}{\mathbf{u}^\top\mathbf{u}}(S\mathbf{u} - R_S(\mathbf{u})\mathbf{u}) = \mathbf{0} \iff S\mathbf{u} = R_S(\mathbf{u})\mathbf{u}$.

### Prompt 4: Why $\lambda_{\min} = -10^{-15}$ Crashes Cholesky and Why $\Sigma + \varepsilon I$ Fixes It
- **Question**:  
  Why does `np.linalg.cholesky` reject a covariance matrix whose smallest eigenvalue is $-10^{-15}$, and how does diagonal jitter $\Sigma + \varepsilon I$ ($\varepsilon = 10^{-6}$) fix it without distorting eigenvectors?
- **Proof**:  
  Cholesky computes $L_{kk} = \sqrt{S_{kk} - \sum_{j<k} L_{kj}^2}$. When $\lambda_{\min} < 0$, roundoff or rank deficiency drives the Schur complement negative, triggering `LinAlgError`. Adding $\varepsilon I$ maps $S = Q \Lambda Q^\top \mapsto Q(\Lambda + \varepsilon I)Q^\top$: every eigenvalue shifts by $+\varepsilon$, turning $\lambda_{\min} = -10^{-15} \mapsto 10^{-6} > 0$, while $Q$ remains identically invariant.
