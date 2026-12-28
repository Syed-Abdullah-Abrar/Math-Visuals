# Part 4: Interactive Parameter Tweaks & Intuition Stress-Test Prompts

## 1. Interactive Parameter Tweaks Guide

The ManimCE script (`scene_pca_whitening.py`) exposes the 2D and 3D Gaussian cloud seeds, rotation tilt angles, eigenvalue aspect ratios, uncentered mean offset, and high-dimensional benchmark dimensions (`d=10000, n=100`) as module-level NumPy constants.

### Parameter Configuration Matrix

| Parameter Name | Default Value | Recommended Test Values | Pedagogical Objective |
|---|---|---|---|
| `N_ACT1` / `SEED_ACT1` | `60` / `1601` | `120` / `42`, `30` / `7` | Observe sample covariance convergence and discrete variance swings. |
| `TILT_DEG_ACT1` | `32.0` | `45.0`, `-25.0`, `0.0` | Shift principal eigenvector $\mathbf{q}_1$ and verify optimal $\theta^*$ tracks it. |
| `SCALES_ACT1` | `[1.35, 0.48]` | `[1.8, 0.15]`, `[1.0, 1.0]` (isotropic) | Test anisotropic vs. degenerate circular cloud ($\lambda_1 \approx \lambda_2$). |
| `SCALES_ACT2_3D` | `[1.45, 0.85, 0.22]` | `[1.5, 1.2, 0.05]`, `[1.1, 1.0, 0.9]` | Compare flat pancake ($>98\%$ EVR in 2D) vs. spherical cloud ($\sim 67\%$ EVR). |
| `MEAN_OFFSET_ACT4` | `[1.8, 1.4]` | `[3.0, 0.0]`, `[0.0, 0.0]` | Stress-test how strongly uncentered SVD locks onto $\bar{\mathbf{x}}$ instead of variance. |
| `D_HIGH`, `N_HIGH` | `10000`, `100` | `20000`, `50` | Scale memory/FLOP gap between $X_c^\top X_c$ ($d^2$) and Gram $X_c X_c^\top$ ($n^2$). |

### How to Modify and Re-Render

```bash
# Headless low-quality preview (480p15) — Master Scene
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_16_pca_whitening/scene_pca_whitening.py PCAWhiteningScene

# Single-act preview
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_16_pca_whitening/scene_pca_whitening.py Act2Projection3DScree

# Production 1080p60 headless render
/home/uni-kernel/dev/math_cs/.venv/bin/manim -qh linear_algebra/sprint_16_pca_whitening/scene_pca_whitening.py PCAWhiteningScene
```

---

## 2. Intuition Stress-Test Prompts

### Prompt 1: Why Is Maximizing Projected Variance Equivalent to Minimizing Reconstruction MSE?
- **Question**:  
  Prove that for any centered dataset $X_c \in \mathbb{R}^{n \times d}$ and any $k$-dimensional orthonormal basis $U_k \in \mathbb{R}^{d \times k}$ ($U_k^\top U_k = I_k$), the projected variance and reconstruction MSE always sum to $\operatorname{Tr}(S)$.
- **Intuitive & Mathematical Proof**:  
  For each point $\mathbf{x}_i$, the projection $\hat{\mathbf{x}}_i = U_k U_k^\top \mathbf{x}_i$ and residual $\mathbf{r}_i = (I_d - U_k U_k^\top)\mathbf{x}_i$ are orthogonal ($\hat{\mathbf{x}}_i^\top \mathbf{r}_i = 0$). By the Pythagorean theorem:
  $$\|\mathbf{x}_i\|_2^2 = \|U_k^\top \mathbf{x}_i\|_2^2 + \|\mathbf{x}_i - U_k U_k^\top \mathbf{x}_i\|_2^2$$
  Averaging over $i = 1, \dots, n$ yields:
  $$\operatorname{Tr}(S) = \frac{1}{n}\sum_{i=1}^n \|\mathbf{x}_i\|_2^2 = \operatorname{Tr}(U_k^\top S U_k) + \operatorname{MSE}(U_k)$$
  Because $\operatorname{Tr}(S)$ is independent of $U_k$, maximizing $\operatorname{Tr}(U_k^\top S U_k)$ is algebraically identical to minimizing $\operatorname{MSE}(U_k)$.
- **NumPy Verification**:
  ```python
  import numpy as np

  rng = np.random.default_rng(1601)
  X = rng.normal(size=(60, 4))
  Xc = X - X.mean(axis=0)
  S = (Xc.T @ Xc) / len(Xc)
  U, _ = np.linalg.qr(rng.normal(size=(4, 2)))
  proj = (Xc @ U) @ U.T
  var_u = float(np.trace(U.T @ S @ U))
  mse_u = float(np.mean(np.sum((Xc - proj) ** 2, axis=1)))
  assert np.isclose(var_u + mse_u, np.trace(S), atol=1e-13)
  print("Prompt 1 PASSED: Var + MSE == Tr(S) to 1e-13.")
  ```
- **Textbook Grounding**: MML §10.2–10.3; Murphy PML §20.1.

---

### Prompt 2: Why Does ZCA Whitening Minimize Frobenius Distortion Among All Whiteners?
- **Question**:  
  Both $W_{\text{PCA}} = \Lambda^{-1/2}Q^\top$ and $W_{\text{ZCA}} = Q\Lambda^{-1/2}Q^\top$ yield $\operatorname{Cov}(W \mathbf{x}) = I_d$. Why is $W_{\text{ZCA}}$ strictly closer to the original data in Frobenius norm $\|X_c W^\top - X_c\|_F$?
- **Intuitive & Mathematical Proof**:  
  Any whitening transformation has the form $W(R) = R \Lambda^{-1/2} Q^\top$ for some $R \in O(d)$. Expanding the squared Frobenius distortion using $\frac{1}{n} X_c^\top X_c = Q \Lambda Q^\top$:
  $$\frac{1}{n}\|X_c W(R)^\top - X_c\|_F^2 = \operatorname{Tr}(I_d) + \operatorname{Tr}(S) - 2\operatorname{Tr}\left(R \Lambda^{1/2} Q^\top\right)$$
  By von Neumann's trace inequality (or orthogonal Procrustes), $\operatorname{Tr}(R \Lambda^{1/2} Q^\top)$ is maximized over $R \in O(d)$ when $R = Q$, yielding $W(Q) = Q\Lambda^{-1/2}Q^\top = W_{\text{ZCA}}$.
- **NumPy Verification**:
  ```python
  import numpy as np

  rng = np.random.default_rng(1605)
  Xc = rng.normal(size=(80, 3)) @ np.array([[2.0, 0.8, 0.0], [0.0, 1.0, 0.4], [0.0, 0.0, 0.5]])
  Xc -= Xc.mean(axis=0)
  S = (Xc.T @ Xc) / len(Xc)
  evals, Q = np.linalg.eigh(S)
  W_pca = np.diag(evals ** -0.5) @ Q.T
  W_zca = Q @ np.diag(evals ** -0.5) @ Q.T
  assert np.linalg.norm(Xc @ W_zca.T - Xc) < np.linalg.norm(Xc @ W_pca.T - Xc)
  print("Prompt 2 PASSED: ZCA strictly beats PCA on Frobenius distortion.")
  ```
- **Textbook Grounding**: Murphy PML §7.4.5; Kessy et al. (2018).

---

### Prompt 3: How Does the $n \times n$ Gram Trick Recover Exact PCA When $d \gg n$?
- **Question**:  
  Suppose $n = 40$ samples live in $d = 500$ dimensions ($d \gg n$). How do we compute the exact top $k$ covariance eigenvalues and eigenvectors without ever forming the $d \times d$ matrix $X_c^\top X_c$?
- **Intuitive & Mathematical Proof**:  
  Suppose $(\lambda_i, \mathbf{u}_i)$ is an eigenpair of the $n \times n$ dual Gram matrix $G = \frac{1}{n}X_c X_c^\top$ with $\lambda_i > 0$. Multiply both sides on the left by $X_c^\top$:
  $$\left(\frac{1}{n} X_c^\top X_c\right)(X_c^\top \mathbf{u}_i) = \lambda_i (X_c^\top \mathbf{u}_i)$$
  Furthermore, $\|X_c^\top \mathbf{u}_i\|_2^2 = \mathbf{u}_i^\top (X_c X_c^\top)\mathbf{u}_i = n \lambda_i \|\mathbf{u}_i\|_2^2 = n \lambda_i$. Normalizing yields the unit eigenvector $\mathbf{v}_i = \frac{1}{\sqrt{n\lambda_i}} X_c^\top \mathbf{u}_i$ of $S$!
- **NumPy Verification**:
  ```python
  import numpy as np

  rng = np.random.default_rng(1604)
  X = rng.normal(size=(40, 500))
  Xc = X - X.mean(axis=0)
  G = (Xc @ Xc.T) / 40.0
  lam_g, u_g = np.linalg.eigh(G)
  idx = np.argsort(lam_g)[::-1][:10]
  lam_g, u_g = lam_g[idx], u_g[:, idx]
  V_gram = (Xc.T @ u_g) / np.sqrt(40.0 * lam_g)
  S = (Xc.T @ Xc) / 40.0
  np.testing.assert_allclose(S @ V_gram, V_gram * lam_g, atol=1e-12)
  print("Prompt 3 PASSED: Gram trick recovers exact d-dim eigenvectors.")
  ```
- **Textbook Grounding**: MML §10.6.

---

### Prompt 4: Why Does Forgetting Mean Centering Corrupt PCA?
- **Question**:  
  Suppose $n$ points cluster tightly around $\bar{\mathbf{x}} = [5, 5]^\top$ with true variance spread along $[-1, 1]^\top$. Why does running SVD on raw $X$ instead of $X_c$ produce an erroneous first principal component?
- **Intuitive & Mathematical Proof**:  
  By the parallel-axis theorem for matrices, the uncentered second-moment matrix satisfies:
  $$\frac{1}{n}X^\top X = \frac{1}{n}(X_c + \mathbf{1}\bar{\mathbf{x}}^\top)^\top(X_c + \mathbf{1}\bar{\mathbf{x}}^\top) = S + \bar{\mathbf{x}}\bar{\mathbf{x}}^\top$$
  Because $\|\bar{\mathbf{x}}\|_2^2 = 50$ dominates the covariance eigenvalues $\lambda_1 \sim 1$, the rank-1 mean outer product $\bar{\mathbf{x}}\bar{\mathbf{x}}^\top$ hijacks the top eigenvector, pulling $\mathbf{v}_1$ toward $\bar{\mathbf{x}}/\|\bar{\mathbf{x}}\|_2$ instead of the true variance axis $[-1/\sqrt{2}, 1/\sqrt{2}]^\top$.
- **NumPy Verification**:
  ```python
  import numpy as np

  rng = np.random.default_rng(1607)
  Z = rng.normal(size=(100, 2)) @ np.diag([1.5, 0.2])
  R = np.array([[-1.0, -1.0], [1.0, -1.0]]) / np.sqrt(2.0)
  X = Z @ R.T + np.array([5.0, 5.0])
  _, _, Vt_raw = np.linalg.svd(X, full_matrices=False)
  _, _, Vt_cen = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
  # Raw v1 aligns with mean [1,1]/sqrt(2); centered v1 aligns with [-1,1]/sqrt(2)
  assert abs(np.dot(Vt_raw[0], Vt_cen[0])) < 0.2
  print("Prompt 4 PASSED: Uncentered SVD hijacked by mean offset.")
  ```
- **Textbook Grounding**: MML §10.1–10.2; GATE DA Data Science Trap.
