# Part 4: Interactive Parameter Tweaks & Intuition Stress-Test Prompts — Sprint 13

## 1. Interactive Parameter Tweaks Guide

`scene_svd_geometry.py` exposes all test matrices at module top so learners can probe defective shears, anisotropic stretches, rank-deficient subspaces, wide $\mathbb{R}^3 \to \mathbb{R}^2$ projections, and Polar factorizations without modifying scene logic.

### Parameter Configuration Matrix

| Parameter Name | Default Value | Recommended Test Values | Pedagogical Objective |
|---|---|---|---|
| `A_DEFECTIVE` | `[[1.4, 1.3], [0.0, 1.4]]` | `[[1.0, 2.0], [0.0, 1.0]]`, `[[0.0, 1.5], [0.0, 0.0]]` | Test EVD failure on defective/nilpotent matrices vs universal SVD existence |
| `A_WARP` | `[[1.5, 0.9], [0.1, 0.8]]` | `[[2.0, 0.5], [-0.4, 1.1]]`, `[[1.2, -0.9], [0.7, 1.3]]` | Explore different $V^\top \to \Sigma \to U$ rotation angles and semi-axis aspect ratios |
| `A_SUBSPACE` | `[[1.2, 0.9], [0.8, 0.6]]` | `[[1.5, 0.0], [0.0, 0.0]]`, `[[-0.6, 0.8], [0.6, -0.8]]` | Shift orthogonal complements $\mathcal{C}(A^\top) \perp \mathcal{N}(A)$ and $\mathcal{C}(A) \perp \mathcal{N}(A^\top)$ |
| `A_3D_2X3` | `[[1.3, 0.5, -0.4], [0.2, 1.1, 0.6]]` | `[[1.4, 0.0, 0.0], [0.0, 0.9, 0.0]]`, `[[1.0, 1.0, 1.0], [0.0, 1.0, -1.0]]` | Tilt the 1D nullspace $\mathbf{v}_3 \in \mathcal{N}(A)$ collapsing in Act 4 |
| `A_POLAR` | `[[1.4, -0.8], [0.6, 1.0]]` | `[[1.8, 0.4], [-0.2, 0.7]]`, `[[0.6, -0.8], [0.8, 0.6]]` | Inspect pure strain $P_{\text{SPD}}$ vs pure rotation $Q_{\text{rot}}$ (for orthogonal $A$, $P = I$) |

### Render Commands

```bash
# Interactive preview (local display)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pql linear_algebra/sprint_13_svd_geometry/scene_svd_geometry.py SVDGeometryScene

# Headless preview (CI / terminal)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_13_svd_geometry/scene_svd_geometry.py SVDGeometryScene

# Production 1080p60 (interactive -pqh or headless -qh)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -qh linear_algebra/sprint_13_svd_geometry/scene_svd_geometry.py SVDGeometryScene
```

---

## 2. Intuition Stress-Test Prompts

### Prompt 1: Why Does SVD Always Map an Orthonormal Basis to an Orthogonal Frame Even When EVD Fails?
- **Question**:  
  $A_{\text{def}} = \begin{bmatrix} 1.4 & 1.3 \\ 0 & 1.4 \end{bmatrix}$ has only one linearly independent eigenvector $\mathbf{e}_1 = [1, 0]^\top$ and cannot be diagonalized. Why does SVD still produce a complete orthonormal input basis $\{\mathbf{v}_1, \mathbf{v}_2\}$ whose images $\{A\mathbf{v}_1, A\mathbf{v}_2\}$ are strictly perpendicular?
- **Proof**:  
  Although $A$ is non-symmetric and defective, the Gram matrix $A^\top A$ is always **real symmetric and positive semidefinite**. By the Spectral Theorem for symmetric matrices, $A^\top A$ always admits a complete orthonormal eigenbasis $\{\mathbf{v}_1, \dots, \mathbf{v}_n\}$ with real non-negative eigenvalues $\lambda_i = \sigma_i^2 \ge 0$. Taking the inner product of the transformed vectors gives:
  $$(A\mathbf{v}_i)^\top (A\mathbf{v}_j) = \mathbf{v}_i^\top (A^\top A \mathbf{v}_j) = \sigma_j^2 (\mathbf{v}_i^\top \mathbf{v}_j) = \sigma_j^2 \delta_{ij} = 0 \quad (i \ne j)$$
  Thus orthogonality of the output semi-axes is guaranteed by symmetry of $A^\top A$, regardless of whether $A$ is square, symmetric, or diagonalizable.
- **NumPy Check**:
  ```python
  import numpy as np
  A = np.array([[1.4, 1.3], [0.0, 1.4]])
  U, s, Vt = np.linalg.svd(A)
  v1, v2 = Vt[0], Vt[1]
  assert np.isclose(np.dot(v1, v2), 0.0, atol=1e-14)
  assert np.isclose(np.dot(A @ v1, A @ v2), 0.0, atol=1e-14)
  assert np.allclose(A @ v1, s[0] * U[:, 0], atol=1e-14)
  ```

### Prompt 2: Why Can't You Pick Eigenvectors of $A^\top A$ and $AA^\top$ Independently Without Sign Coupling?
- **Question**:  
  If $\mathbf{v}_i$ is a unit eigenvector of $A^\top A$ and $\mathbf{u}_i$ is a unit eigenvector of $AA^\top$ for $\sigma_i^2 > 0$, why can $U \Sigma V^\top$ equal the wrong matrix if you compute `eigh(A.T @ A)` and `eigh(A @ A.T)` separately?
- **Proof**:  
  Both $\pm\mathbf{u}_i$ are unit eigenvectors of $AA^\top$, and both $\pm\mathbf{v}_i$ are unit eigenvectors of $A^\top A$. The defining SVD relation $A\mathbf{v}_i = +\sigma_i \mathbf{u}_i$ locks their relative signs! Once $\mathbf{v}_i$ is chosen (for $\sigma_i > 0$), $\mathbf{u}_i$ is uniquely forced to be $\mathbf{u}_i = \frac{1}{\sigma_i} A \mathbf{v}_i$. Furthermore, if $\sigma_i = \sigma_j > 0$ (degenerate singular value), any rotation within that eigenspace of $A^\top A$ must be paired with the corresponding image rotation in $AA^\top$.

### Prompt 3: How Does SVD Partition the Four Fundamental Subspaces via $\Sigma$?
- **Question**:  
  For $A \in \mathbb{R}^{m\times n}$ with rank $r$, how do the columns of $V$ and $U$ give orthonormal bases for all four fundamental subspaces without Gaussian elimination?
- **Proof**:  
  Since $A\mathbf{x} = \sum_{i=1}^r \sigma_i (\mathbf{v}_i^\top \mathbf{x})\mathbf{u}_i$:
  - $A\mathbf{x} = \mathbf{0} \iff \mathbf{v}_i^\top \mathbf{x} = 0$ for all $i \le r \iff \mathbf{x} \in \operatorname{span}\{\mathbf{v}_{r+1}, \dots, \mathbf{v}_n\} = \mathcal{N}(A)$.
  - Its orthogonal complement in $\mathbb{R}^n$ is $\mathcal{C}(A^\top) = \operatorname{span}\{\mathbf{v}_1, \dots, \mathbf{v}_r\}$.
  - Every output $A\mathbf{x}$ is a linear combination of $\{\mathbf{u}_1, \dots, \mathbf{u}_r\}$, so $\mathcal{C}(A) = \operatorname{span}\{\mathbf{u}_1, \dots, \mathbf{u}_r\}$, and its orthogonal complement in $\mathbb{R}^m$ is $\mathcal{N}(A^\top) = \operatorname{span}\{\mathbf{u}_{r+1}, \dots, \mathbf{u}_m\}$.

### Prompt 4: Polar Decomposition ($A = Q_{\text{rot}} P_{\text{SPD}}$) as Continuum Mechanics & Procrustes Optimum
- **Question**:  
  Given $A = U \Sigma V^\top \in \mathbb{R}^{n\times n}$, verify that $P = V \Sigma V^\top$ is symmetric positive semidefinite, $Q = U V^\top$ is orthogonal, $Q P = A$, and $Q$ minimizes $\|A - R\|_F$ over all $R \in O(n)$.
- **Proof**:  
  $Q P = (U V^\top)(V \Sigma V^\top) = U (V^\top V) \Sigma V^\top = U \Sigma V^\top = A$. $Q^\top Q = V U^\top U V^\top = I_n$. $P^\top = P$ and $\mathbf{x}^\top P \mathbf{x} = (V^\top\mathbf{x})^\top \Sigma (V^\top\mathbf{x}) = \sum_i \sigma_i y_i^2 \ge 0$. Finally, by orthogonal invariance of the Frobenius norm:
  $$\|A - R\|_F^2 = \|U\Sigma V^\top - R\|_F^2 = \|\Sigma - U^\top R V\|_F^2 = \sum_i \sigma_i^2 + n - 2\operatorname{Tr}(\Sigma U^\top R V)$$
  which is minimized when the orthogonal matrix $W = U^\top R V$ equals $I_n$, i.e. $R = U V^\top = Q$.
