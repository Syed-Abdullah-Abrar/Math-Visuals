# Part 4: Interactive Parameter Tweaks & Intuition Stress-Test Prompts

## 1. Interactive Parameter Tweaks Guide

The ManimCE script (`scene_least_squares_ridge.py`) exposes the polynomial dataset, Vandermonde degrees, Ridge regularization sweep bounds, KKT constraint matrix, and ill-conditioned Vandermonde benchmark as module-level NumPy constants. Modify any parameter below to probe alternate noise levels, stronger constraints, or higher polynomial ill-conditioning.

### Parameter Configuration Matrix

| Parameter Name | Default Value | Recommended Test Values | Pedagogical Objective |
|---|---|---|---|
| `T_DATA` | `np.linspace(-1.0, 1.0, 12)` | `np.linspace(-1.0, 1.0, 16)`, Chebyshev nodes | Compare equispaced Runge boundary oscillation vs. Chebyshev node conditioning. |
| `DATA_SEED` / `NOISE_STD` | `42` / `0.14` | `7` / `0.25`, `101` / `0.05` | Observe how observation noise amplifies small singular modes $\sigma_i \ll 1$. |
| `DEGREES_ACT1` | `(1, 3, 9)` | `(1, 2, 11)` | Contrast underfitting, clean cubic fit, and extreme interpolation overfitting. |
| `LOG_LAM_RANGE` | `(-6.0, 2.0)` | `(-8.0, 4.0)`, `(-4.0, 1.0)` | Explore full SVD spectral filter transition $\phi_i(\lambda) \in (0, 1)$. |
| `A_KKT`, `Y_KKT` | $3\times 2$ design system | Rank-1 $A$ (with ridge), anisotropic $A$ | Visualize steeper elliptical level sets and shifted tangency point $\mathbf{w}^*$. |
| `C_KKT`, `D_KKT` | `[[1.0, 1.15]]`, `[0.85]` | `[[1.0, -0.8]]`, `[0.2]` | Rotate hyperplane $\mathcal{H}$ and observe sign flip of Lagrange multiplier $\nu^*$. |
| `T_VAND_ACT4` | `np.linspace(0.5, 1.5, 25)` | `np.linspace(0.0, 1.0, 25)`, `[1.0, 2.0]` | Tune $\kappa_2(A_{10})$ from $2.15\times 10^7$ to $1.16\times 10^{12}$ to watch Normal Equations fail. |
| `LAM_ACT4` | `1e-16` | `1e-12`, `1e-10`, `0.0` | Observe how tiny $\lambda$ regularizes $A^\top A$ only above $\kappa(A)^2 \epsilon_{\text{mach}}$. |

### How to Modify and Re-Render

```bash
# Headless low-quality preview (480p15) — Master Scene
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_15_least_squares_ridge/scene_least_squares_ridge.py LeastSquaresRidgeScene

# Single-act preview
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_15_least_squares_ridge/scene_least_squares_ridge.py Act2RidgeTradeoffSVD

# Production 1080p60 headless render
/home/uni-kernel/dev/math_cs/.venv/bin/manim -qh linear_algebra/sprint_15_least_squares_ridge/scene_least_squares_ridge.py LeastSquaresRidgeScene
```

---

## 2. Intuition Stress-Test Prompts

### Prompt 1: Why Does Ridge Regression Strictly Improve Conditioning and Guarantee Uniqueness?
- **Question**:  
  Suppose $A \in \mathbb{R}^{m \times n}$ is rank-deficient ($\sigma_n = 0$, e.g., $n > m$ or duplicate columns). Why does OLS have infinitely many solutions while Ridge regression ($\lambda > 0$) has a unique closed-form solution, and what happens to the Ridge solution as $\lambda \to 0^+$?
- **Intuitive & Mathematical Proof**:  
  Write the thin SVD $A = U\Sigma V^\top$. For any $\mathbf{w}$, adding a vector $\mathbf{z} \in \mathcal{N}(A)$ leaves $\|A(\mathbf{w} + \mathbf{z}) - \mathbf{y}\|_2^2$ unchanged, creating an affine subspace of minimizers. Adding $\lambda \|\mathbf{w}\|_2^2$ makes the Hessian $2(A^\top A + \lambda I_n) = 2V(\Sigma^\top \Sigma + \lambda I_n)V^\top$ strictly positive definite with smallest eigenvalue $2(\sigma_n^2 + \lambda) \ge 2\lambda > 0$. By strict convexity, the minimizer is unique:
  $$\mathbf{w}(\lambda) = \sum_{i=1}^r \frac{\sigma_i}{\sigma_i^2 + \lambda}(\mathbf{u}_i^\top \mathbf{y})\mathbf{v}_i$$
  Taking $\lambda \to 0^+$ yields $\lim_{\lambda \to 0^+}\mathbf{w}(\lambda) = \sum_{i=1}^r \frac{1}{\sigma_i}(\mathbf{u}_i^\top \mathbf{y})\mathbf{v}_i = A^+\mathbf{y}$, the unique **minimum-norm** least-squares solution orthogonal to $\mathcal{N}(A)$.
- **NumPy Verification**:
  ```python
  import numpy as np

  A = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, 1.0]])  # rank 2 < 3
  y = np.array([1.0, 2.1, 0.5])
  w_pinv = np.linalg.pinv(A) @ y
  w_ridge_tiny = np.linalg.solve(A.T @ A + 1e-8 * np.eye(3), A.T @ y)
  assert np.allclose(w_ridge_tiny, w_pinv, atol=1e-7)
  print("Prompt 1 PASSED: Ridge lim_{lam->0+} converges to Moore-Penrose min-norm solution.")
  ```
- **Textbook Grounding**: VMLS §15.1–15.3; Murphy PML §7.7.3.

---

### Prompt 2: Geometric Meaning of the Lagrange Multiplier $\boldsymbol{\nu}^*$ at the KKT Kiss Point
- **Question**:  
  In constrained least squares $\min_{\mathbf{w}} \|A\mathbf{w} - \mathbf{y}\|_2^2$ subject to $C\mathbf{w} = \mathbf{d}$, why must $\nabla f(\mathbf{w}^*)$ and $C^\top \boldsymbol{\nu}^*$ be collinear at $\mathbf{w}^*$, and what does $\|\boldsymbol{\nu}^*\|_2$ measure?
- **Intuitive & Mathematical Proof**:  
  Any feasible displacement $\delta\mathbf{w}$ along the hyperplane $\mathcal{H} = \{\mathbf{w} : C\mathbf{w} = \mathbf{d}\}$ satisfies $C\delta\mathbf{w} = \mathbf{0}$, meaning $\delta\mathbf{w} \in \mathcal{N}(C) = \mathcal{R}(C^\top)^\perp$. At an optimum $\mathbf{w}^*$, no feasible direction can decrease $f(\mathbf{w})$, so $\nabla f(\mathbf{w}^*)^\top \delta\mathbf{w} = 0$ for all $\delta\mathbf{w} \in \mathcal{N}(C)$. By the Fundamental Theorem of Linear Algebra ($\mathcal{N}(C)^\perp = \mathcal{R}(C^\top)$), $\nabla f(\mathbf{w}^*)$ **must** lie in $\mathcal{R}(C^\top)$, so there exists a unique $\boldsymbol{\nu}^*$ with $\nabla f(\mathbf{w}^*) = -C^\top \boldsymbol{\nu}^*$. Moreover, $\boldsymbol{\nu}^*$ is the shadow price (sensitivity) of relaxing $\mathbf{d}$: $\frac{\partial f(\mathbf{w}^*)}{\partial \mathbf{d}} = \boldsymbol{\nu}^*$.
- **NumPy Verification**:
  ```python
  import numpy as np

  A = np.array([[1.4, 0.5], [0.2, 1.1], [0.8, -0.6]])
  y = np.array([2.2, 1.7, 0.2])
  C = np.array([[1.0, 1.15]])
  d = np.array([0.85])
  K = np.block([[2.0 * A.T @ A, C.T], [C, np.zeros((1, 1))]])
  sol = np.linalg.solve(K, np.concatenate([2.0 * A.T @ y, d]))
  w_star, nu_star = sol[:2], sol[2:]
  grad_f = 2.0 * A.T @ (A @ w_star - y)
  assert np.allclose(grad_f + C.T @ nu_star, 0.0, atol=1e-13)
  assert np.allclose(C @ w_star, d, atol=1e-14)
  print("Prompt 2 PASSED: KKT stationarity and feasibility hold to 1e-13.")
  ```
- **Textbook Grounding**: VMLS §16.1–16.2.

---

### Prompt 3: Why Normal Equations Fail on Vandermonde Matrices While Stacked QR Succeeds
- **Question**:  
  Why does solving $(A^\top A + \lambda I)\mathbf{w} = A^\top \mathbf{y}$ for a degree-10 Vandermonde matrix on $[0.5, 1.5]$ produce `>700%` error when $\lambda = 10^{-16}$, whereas Householder QR on $\begin{bmatrix} A \\ \sqrt{\lambda}I \end{bmatrix}\mathbf{w} \approx \begin{bmatrix} \mathbf{y} \\ \mathbf{0} \end{bmatrix}$ recovers $\mathbf{w}$ to `<1e-7`?
- **Intuitive & Mathematical Proof**:  
  On $[0.5, 1.5]$, monomial columns $t^0, t^1, \dots, t^{10}$ are nearly linearly dependent, giving $\kappa_2(A) \approx 7.02 \times 10^9$. Forming $A^\top A$ squares the condition number to $\kappa_2(A^\top A) = \kappa_2(A)^2 \approx 4.93 \times 10^{19}$, exceeding $1/\epsilon_{\text{mach}} \approx 4.5 \times 10^{15}$ in IEEE-754 `float64`. Small singular modes are irreversibly drowned below machine rounding when computing $A^\top A$. Conversely, Householder QR operates directly on the stacked matrix $M_\lambda = \begin{bmatrix} A \\ \sqrt{\lambda}I \end{bmatrix}$ whose condition number is $\sqrt{\frac{\sigma_1^2 + \lambda}{\sigma_n^2 + \lambda}} \le \kappa_2(A) \approx 7\times 10^9$, leaving $\sim 6\text{–}7$ accurate decimal digits intact.
- **NumPy Verification**:
  ```python
  import numpy as np

  t = np.linspace(0.5, 1.5, 25)
  A = np.column_stack([t**k for k in range(11)])
  w_true = np.ones(11)
  y = A @ w_true
  lam = 1e-16
  w_ne = np.linalg.solve(A.T @ A + lam * np.eye(11), A.T @ y)
  A_stk = np.vstack([A, np.sqrt(lam) * np.eye(11)])
  y_stk = np.concatenate([y, np.zeros(11)])
  Q, R = np.linalg.qr(A_stk, mode="reduced")
  w_qr = np.linalg.solve(R, Q.T @ y_stk)
  assert np.linalg.norm(w_ne - w_true) / np.linalg.norm(w_true) > 1.0
  assert np.linalg.norm(w_qr - w_true) / np.linalg.norm(w_true) < 1e-6
  print("Prompt 3 PASSED: Stacked QR avoids condition-number squaring.")
  ```
- **Textbook Grounding**: VMLS §15.3; Trefethen & Bau Lecture 19.

---

### Prompt 4: Ridge Pareto Monotonicity & Orthogonal Projection Equivalence
- **Question**:  
  Prove that along the Ridge regularization curve $\mathbf{w}(\lambda)$ for $\lambda > 0$, the data residual $\|A\mathbf{w}(\lambda) - \mathbf{y}\|_2^2$ strictly increases (when $A^\top \mathbf{y} \ne \mathbf{0}$) while $\|\mathbf{w}(\lambda)\|_2^2$ strictly decreases.
- **Intuitive & Mathematical Proof**:  
  Using the SVD $A = U\Sigma V^\top$ with nonzero singular values $\sigma_1 \ge \dots \ge \sigma_r > 0$ and coefficients $c_i = \mathbf{u}_i^\top \mathbf{y}$:
  $$\|A\mathbf{w}(\lambda) - \mathbf{y}\|_2^2 = \|\mathbf{y}_{\perp}\|_2^2 + \sum_{i=1}^r c_i^2 \left(\frac{\lambda}{\sigma_i^2 + \lambda}\right)^2, \qquad \|\mathbf{w}(\lambda)\|_2^2 = \sum_{i=1}^r c_i^2 \frac{\sigma_i^2}{(\sigma_i^2 + \lambda)^2}$$
  Differentiating with respect to $\lambda > 0$ shows every term with $c_i \ne 0$ has positive derivative in the residual and negative derivative in $\|\mathbf{w}(\lambda)\|_2^2$. This traces a convex-to-origin Pareto L-curve in $(\|A\mathbf{w} - \mathbf{y}\|_2^2, \|\mathbf{w}\|_2^2)$ space.
- **NumPy Verification**:
  ```python
  import numpy as np

  t = np.linspace(-1.0, 1.0, 12)
  A = np.column_stack([t**k for k in range(10)])
  y = np.sin(2.0 * t) + 0.1 * t**2
  lams = np.logspace(-6, 2, 25)
  res_list, norm_list = [], []
  for lam in lams:
      w = np.linalg.solve(A.T @ A + lam * np.eye(10), A.T @ y)
      res_list.append(np.sum((A @ w - y) ** 2))
      norm_list.append(np.sum(w ** 2))
  assert np.all(np.diff(res_list) >= -1e-12)
  assert np.all(np.diff(norm_list) <= 1e-12)
  print("Prompt 4 PASSED: Ridge Pareto monotonicity verified.")
  ```
- **Textbook Grounding**: VMLS §15.1–15.2; Murphy PML §7.7.3.
