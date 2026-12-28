# Part 1: Geometric Consensus Brief — Singular Value Decomposition ($A = U \Sigma V^\top$) & Polar Decomposition

## 1. Geometric Action
Eigenvalue decomposition ($A = P \Lambda P^{-1}$) exists only for square matrices that possess a full basis of linearly independent eigenvectors; non-square maps $A \in \mathbb{R}^{m\times n}$ ($m \ne n$) and defective square matrices such as non-diagonalizable shears fail to admit an EVD at all. The **Singular Value Decomposition (SVD)** resolves this universally: **every** real matrix $A \in \mathbb{R}^{m\times n}$ factors as
$$A = U \Sigma V^\top, \qquad U \in O(m),\; V \in O(n),\; \Sigma \in \mathbb{R}^{m\times n}_{\ge 0}$$
Geometrically, SVD states that **every linear transformation maps the Euclidean unit hypersphere $S^{n-1} \subset \mathbb{R}^n$ onto a hyperellipsoid (possibly degenerate) in $\mathbb{R}^m$**, transforming a distinguished orthonormal input basis $\{\mathbf{v}_1, \dots, \mathbf{v}_n\}$ onto mutually orthogonal output semi-axes $\{\sigma_1\mathbf{u}_1, \dots, \sigma_r\mathbf{u}_r\}$ while annihilating any remaining null directions $\{\mathbf{v}_{r+1}, \dots, \mathbf{v}_n\}$:
$$A\mathbf{v}_i = \sigma_i \mathbf{u}_i \quad (i = 1,\dots,r), \qquad A\mathbf{v}_i = \mathbf{0} \quad (i > r)$$
Acting on any vector $\mathbf{x} \in \mathbb{R}^n$, $A\mathbf{x} = U \Sigma (V^\top \mathbf{x})$ executes a strict three-stage rigid-stretch-rigid choreography:
1. **$V^\top$ (Input Frame Alignment)**: Rigidly rotates/reflects the domain so the right singular frame $\{\mathbf{v}_1, \dots, \mathbf{v}_n\}$ aligns with the canonical coordinate axes $\{\mathbf{e}_1, \dots, \mathbf{e}_n\}$.
2. **$\Sigma$ (Axis-Aligned Scaling & Dimension Change)**: Stretches/compresses along each coordinate axis by $\sigma_i \ge 0$, embeds or projects between $\mathbb{R}^n$ and $\mathbb{R}^m$, and crushes directions with $\sigma_i = 0$ onto $\mathbf{0}$.
3. **$U$ (Output Frame Alignment)**: Rigidly rotates/reflects the stretched axes $\{\sigma_i \mathbf{e}_i\}$ onto the orthogonal semi-axes $\{\sigma_i \mathbf{u}_i\}$ of the target ellipsoid in $\mathbb{R}^m$.

Closely linked for square $A \in \mathbb{R}^{n\times n}$ is the **Polar Decomposition** $A = Q P$, obtained directly from SVD by inserting $V^\top V = I_n$:
$$A = (U V^\top)(V \Sigma V^\top) = Q_{\text{rot}} P_{\text{SPD}}$$
where $P_{\text{SPD}} = V \Sigma V^\top = (A^\top A)^{1/2}$ is symmetric positive semidefinite (pure stretch along $\{\mathbf{v}_i\}$ without rotating them) and $Q_{\text{rot}} = U V^\top \in O(n)$ is orthogonal (pure rigid rotation/reflection).

## 2. Geometric Invariant
- **Universal Orthogonality Pair Preservation**: Right singular vectors satisfy $\mathbf{v}_i^\top \mathbf{v}_j = \delta_{ij}$ ($V^\top V = I_n$), and left singular vectors satisfy $\mathbf{u}_i^\top \mathbf{u}_j = \delta_{ij}$ ($U^\top U = I_m$). Specifically, $A$ maps the orthogonal frame $\{\mathbf{v}_i\}$ to an orthogonal frame $\{\sigma_i \mathbf{u}_i\}$ whose lengths are the singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_{\min(m,n)} \ge 0$.
- **SVD–EVD Spectral Bridge**: Forming the symmetric Gram matrices cancels the opposite-space factor:
  $$A^\top A = V (\Sigma^\top \Sigma) V^\top, \qquad A A^\top = U (\Sigma \Sigma^\top) U^\top$$
  Thus $\{\mathbf{v}_i\}$ are orthonormal eigenvectors of $A^\top A$, $\{\mathbf{u}_i\}$ are orthonormal eigenvectors of $A A^\top$, and the shared non-zero eigenvalues are $\lambda_i = \sigma_i^2$.
- **Four Fundamental Subspaces Orthonormal Bases**: For $r = \operatorname{rank}(A) = \#\{\sigma_i > 0\}$:
  - Row space $\mathcal{C}(A^\top) = \operatorname{span}\{\mathbf{v}_1, \dots, \mathbf{v}_r\} \perp \mathcal{N}(A) = \operatorname{span}\{\mathbf{v}_{r+1}, \dots, \mathbf{v}_n\}$ in $\mathbb{R}^n$.
  - Column space $\mathcal{C}(A) = \operatorname{span}\{\mathbf{u}_1, \dots, \mathbf{u}_r\} \perp \mathcal{N}(A^\top) = \operatorname{span}\{\mathbf{u}_{r+1}, \dots, \mathbf{u}_m\}$ in $\mathbb{R}^m$.
- **Norm & Determinant Invariants**:
  - Spectral norm: $\|A\|_2 = \max_{\|\mathbf{x}\|_2=1} \|A\mathbf{x}\|_2 = \sigma_1$.
  - Frobenius norm: $\|A\|_F = \sqrt{\sum_{i,j} A_{ij}^2} = \sqrt{\sum_{i=1}^r \sigma_i^2}$.
  - Volume scaling (square $A$): $|\det(A)| = \prod_{i=1}^n \sigma_i$, and $\operatorname{rank}(A) = r$.
- **Polar Decomposition Uniqueness**: $P = V\Sigma V^\top$ is always unique ($\lambda_i(P) = \sigma_i \ge 0$); $Q = UV^\top$ is unique whenever $A$ is invertible ($\det A \ne 0$), solving the nearest-orthogonal-matrix (Procrustes) problem $\min_{Q\in O(n)} \|A - Q\|_F$.

## 3. Algebraic-to-Visual Dictionary
| Algebraic Concept | Visual Representation | Geometric Semantics |
|---|---|---|
| $A\mathbf{v}_i = \sigma_i\mathbf{u}_i$ | Orthonormal $\{\mathbf{v}_1,\mathbf{v}_2\}$ with `RightAngle` on $S^1$ mapping to semi-axes $\{\sigma_1\mathbf{u}_1,\sigma_2\mathbf{u}_2\}$ with `RightAngle` | Universal orthogonal-to-orthogonal semi-axis mapping (even when EVD fails) |
| $V^\top$ ($t \in [0,1]$) | Rigid rotation aligning $\{\mathbf{v}_1,\mathbf{v}_2\} \to \{\mathbf{e}_1,\mathbf{e}_2\}$ on $S^1$ | Change into principal input coordinates without distortion |
| $\Sigma$ ($t \in [1,2]$) | Axis-aligned stretch $(\mathbf{e}_1,\mathbf{e}_2) \to (\sigma_1\mathbf{e}_1,\sigma_2\mathbf{e}_2)$ | Pure singular scaling warping $S^1$ into an axis-aligned ellipse |
| $U$ ($t \in [2,3]$) | Rigid rotation tilting ellipse onto $\{\sigma_1\mathbf{u}_1,\sigma_2\mathbf{u}_2\}$ | Final alignment of ellipsoid semi-axes in codomain |
| $A^\top A = V\Sigma^2 V^\top$, $AA^\top = U\Sigma^2 U^\top$ | Color-coded `MathTex` morph pairing $V$ (domain) and $U$ (codomain) with $\sigma_i^2$ | Symmetric PSD spectral bridge extracting singular frames |
| Four Fundamental Subspaces | Split domain/codomain planes with perpendicular `RightAngle` subspaces | $\mathcal{C}(A^\top) \perp \mathcal{N}(A)$ and $\mathcal{C}(A) \perp \mathcal{N}(A^\top)$ directly from $V, U$ |
| 3D $\mathbb{R}^3 \to \mathbb{R}^2$ Collapse | 3D unit sphere $S^2$ flattening onto 2D ellipse in $z=0$ while $\mathbf{v}_3 \to \mathbf{0}$ | Wide matrix maps $S^2$ to 2D ellipse; $\sigma_3=0$ crushes $\mathcal{N}(A)$ |
| Polar Decomposition $A = Q_{\text{rot}} P_{\text{SPD}}$ | Stretch along $\{\mathbf{v}_i\}$ ($P_{\text{SPD}}$) followed by single rigid rotation $Q_{\text{rot}} = UV^\top$ |Separates intrinsic symmetric strain $P$ from rigid orientation $Q$ |

## 4. Textbook Reference Map
| Concept / Theorem | MML (Deisenroth et al.) | Murphy PML | ILA (Ström et al.) | GATE DA / Algorithmic Note |
|---|---|---|---|---|
| **SVD Existence & Theorem** | §4.5 (Theorem 4.22, pp. 122–126) | §7.5.1 (pp. 244–246) | Ch. 9.1–9.2 | Applies to any $m \times n$ matrix, real or rank-deficient |
| **Geometric Sphere-to-Ellipsoid** | §4.5.1 (Fig. 4.8–4.9) | §7.5.1 (Fig. 7.12) | Ch. 9.2 | $V^\top \to \Sigma \to U$ preserves orthogonal semi-axis pair |
| **SVD–EVD Bridge ($A^\top A, AA^\top$)** | §4.5.2 (Proof of Thm 4.22) | §7.5.2 | Ch. 9.3 | Eigenvalues of $A^\top A$ and $AA^\top$ are $\sigma_i^2 \ge 0$ |
| **Four Fundamental Subspaces** | §4.5.2, §2.7 | §7.5.2 | Ch. 9.4 | Columns of $V, U$ partition domain & codomain orthogonally |
| **Polar Decomposition $A = QP$** | §4.5 (Ex. / Matrix Factorization) | §7.5.4 | Ch. 9 | $Q = UV^\top$, $P = V\Sigma V^\top$; nearest orthogonal matrix |

## 5. Frontier ML Bridge
- **Principal Component Analysis (PCA) & Covariance Eigendecomposition**: Centering data matrix $X \in \mathbb{R}^{n\times d}$ and taking SVD $X = U \Sigma V^\top$ yields sample covariance $C = \frac{1}{n-1} X^\top X = V \frac{\Sigma^2}{n-1} V^\top$ directly without squaring the condition number $\kappa(X^\top X) = \kappa(X)^2$. Right singular vectors $\mathbf{v}_k$ are the principal directions and $\sigma_k^2 / (n-1)$ are the explained variances.
- **Spectral Normalization in GANs & Lipschitz Bounds**: Constraining layer weights via $W_{\text{SN}} = W / \sigma_1(W)$ guarantees $\|W_{\text{SN}}\|_2 = 1$, enforcing a 1-Lipschitz bound on critic/discriminator networks and stabilizing adversarial training.
- **SVD-Based Orthogonal Initialization & Procrustes Alignment**: In cross-lingual embedding alignment and 3D point-cloud registration (Orthogonal Procrustes), maximizing $\operatorname{Tr}(Q^\top Y X^\top)$ over $Q \in O(d)$ reduces to Polar/SVD $Y X^\top = U \Sigma V^\top \implies Q^* = U V^\top$.

## 6. GATE CS/DA 10-Second Invariant Shortcuts
1. **Sum of Squared Singular Values = Frobenius Norm Squared**: $\sum_{i=1}^r \sigma_i^2 = \operatorname{Tr}(A^\top A) = \sum_{i,j} A_{ij}^2$. Never compute $U, V$ if a question asks only for $\sum \sigma_i^2$!
2. **Non-Zero Eigenvalues of $A^\top A$ and $AA^\top$ Are Identical**: Even for rectangular $A \in \mathbb{R}^{m\times n}$, $A^\top A$ ($n\times n$) and $AA^\top$ ($m\times m$) share the exact same non-zero eigenvalues $\sigma_1^2, \dots, \sigma_r^2$, padded with $|m-n|$ extra zeros on the larger matrix.
3. **Rank-1 Outer Product Instant Singular Value**: For $A = \mathbf{a}\mathbf{b}^\top$, $\operatorname{rank}(A) = 1$, the single non-zero singular value is $\sigma_1 = \|\mathbf{a}\|_2 \|\mathbf{b}\|_2$, with $\mathbf{u}_1 = \mathbf{a}/\|\mathbf{a}\|_2$ and $\mathbf{v}_1 = \mathbf{b}/\|\mathbf{b}\|_2$.
4. **Orthogonal / Normal Matrix Singular Values**: If $Q \in O(n)$, all $\sigma_i(Q) = 1$. If $A$ is normal ($A^\top A = A A^\top$, e.g. symmetric), then $\sigma_i(A) = |\lambda_i(A)|$.
5. **Determinant vs Singular Values**: $|\det(A)| = \prod_{i=1}^n \sigma_i(A)$ for square $A$ (note the absolute value: signs live in $\det(U)\det(V^\top) = \pm 1$).
