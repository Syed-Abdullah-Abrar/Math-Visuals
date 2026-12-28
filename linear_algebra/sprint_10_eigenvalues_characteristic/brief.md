# Part 1: Geometric Consensus Brief — Eigenvalues, Characteristic Polynomial & Spectral Stability

## 1. Geometric Action
Most vectors rotated or stretched by a matrix $A \in \mathbb{R}^{n\times n}$ are knocked off their original ray: $A\mathbf{u}$ points in a different direction than $\mathbf{u}$. **Eigenvectors** $\mathbf{v} \ne \mathbf{0}$ are the rare invariant axes whose lines through the origin remain fixed under $A$, scaling strictly by their **eigenvalue** $\lambda$:
$$A\mathbf{v} = \lambda \mathbf{v}$$
1. **360° Collinearity Radar**: Sweeping a unit probe $\mathbf{u}(\theta) = [\cos\theta, \sin\theta]^\top$ around the unit circle $S^1$ traces the output ellipse $A(S^1)$. Whenever $\mathbf{u}(\theta)$ crosses an invariant **eigenline**, the angle $\angle(\mathbf{u}, A\mathbf{u})$ collapses to $0^\circ$ (or $180^\circ$ for $\lambda < 0$) and $A\mathbf{u}$ snaps collinearly onto $\mathbf{u}$.
2. **Grid Crush at $\det(A - \lambda I) = 0$**: Subtracting $\lambda I$ shifts every vector's output by $-\lambda\mathbf{x}$. For generic $\lambda$, $(A - \lambda I)$ maps $\mathbb{R}^2$ onto all of $\mathbb{R}^2$ ($\det \ne 0$). Precisely when $\lambda$ hits an eigenvalue $\lambda_i$, $(A - \lambda_i I)$ **crushes space** onto a lower-dimensional hyperplane ($\det(A - \lambda_i I) = 0$), releasing a non-trivial nullspace $\mathcal{N}(A - \lambda_i I)$—the exact eigenspace!
3. **Three Spectral Regimes**:
   - **Distinct Real**: Two linearly independent eigenlines diagonalize space ($A = V\Lambda V^{-1}$).
   - **Pure Rotation ($R(\theta)$, $\theta \notin \pi\mathbb{Z}$)**: No real direction stays fixed; eigenvalues escape into conjugate pairs $e^{\pm i\theta} \in \mathbb{C}$.
   - **Defective Shear ($\begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix}$)**: Algebraic multiplicity $\text{AM} = 2$ collapses to geometric multiplicity $\text{GM} = 1$, leaving only one eigenline and refusing diagonalization.

## 2. Geometric Invariant
- **Collinearity & Nullspace Equivalence**: $\lambda \in \sigma(A) \iff \det(A - \lambda I) = 0 \iff \dim\mathcal{N}(A - \lambda I) \ge 1$.
- **Trace & Determinant Conservation**: Across all eigenvalues $\lambda_1, \dots, \lambda_n$ (counted with algebraic multiplicity over $\mathbb{C}$),
  $$\sum_{i=1}^n \lambda_i = \operatorname{Tr}(A), \qquad \prod_{i=1}^n \lambda_i = \det(A)$$
- **Spectral Mapping Laws**: If $A\mathbf{v} = \lambda\mathbf{v}$, then $(A + kI)\mathbf{v} = (\lambda + k)\mathbf{v}$, $A^k\mathbf{v} = \lambda^k\mathbf{v}$ ($k \in \mathbb{Z}_{\ge 0}$), and $A^{-1}\mathbf{v} = \lambda^{-1}\mathbf{v}$ (when $\det A \ne 0$).
- **Multiplicity Inequality**: For every eigenvalue, $1 \le \text{GM}(\lambda) = \dim\mathcal{N}(A - \lambda I) \le \text{AM}(\lambda)$. A matrix is diagonalizable iff $\sum \text{GM}(\lambda_i) = n$.
- **Gershgorin Disk Localization**: Every eigenvalue of $A \in \mathbb{C}^{n\times n}$ lies inside the union of closed disks $\bigcup_{i=1}^n \{ z \in \mathbb{C} : |z - a_{ii}| \le \sum_{j \ne i} |a_{ij}| \}$, providing an $\mathcal{O}(n^2)$ localization invariant without solving $\det(A - \lambda I) = 0$.
- **Orthogonal Similarity ($A_{k+1} = R_k Q_k = Q_k^\top A_k Q_k$)**: QR iteration preserves the exact spectrum $\sigma(A_k) = \sigma(A)$ while avoiding the ill-conditioned root-finding of $p(\lambda) = 0$.

## 3. Algebraic-to-Visual Dictionary
| Algebraic Concept | Visual Representation | Geometric Semantics |
|---|---|---|
| Probe $\mathbf{u}(\theta) \in S^1$ & $A\mathbf{u}(\theta)$ | Yellow unit arrow sweeping $S^1$; cyan arrow tracing $A(S^1)$ | Tracks angular deflection $\angle(\mathbf{u}, A\mathbf{u})$ |
| Collinear Flash ($\angle = 0^\circ$) | Gold eigenline flare along $\mathbf{v}_1, \mathbf{v}_2$ | Invariant 1D subspaces ($A\mathbf{v}_i = \lambda_i \mathbf{v}_i$) |
| $(A - \lambda I)$ Grid Crush | Live `NumberPlane` collapsing to 1D line at roots of $p(\lambda)$ | $\det(A - \lambda I) = 0$ creates non-trivial $\mathcal{N}(A - \lambda I)$ |
| Complex Conjugate Pair $e^{\pm i\theta}$ | Continuous circle spin with zero real eigenlines | Rotational oscillation in $\mathbb{R}^2$ lives in $\mathbb{C}$ |
| Defective Shear $\begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix}$ | Horizontal grid tilt locking only $\operatorname{span}(\hat{\imath})$ | $\text{AM} = 2 > \text{GM} = 1$; missing second eigenvector |
| Wilkinson $2^{-23}$ Perturbation | Real integer roots $1..20$ exploding into $\mathbb{C}$ arcs | Root-finding of characteristic polynomial is catastrophically ill-conditioned |
| Gershgorin Disks & QR Iteration | Blue disks trapping gold eigenvalues; converging off-diagonals | Backward-stable spectral localization without expanding $\det(A-\lambda I)$ |

## 4. Textbook Reference Map
| Concept / Theorem | MML | Murphy PML | ILA | Kreyszig (10th Ed.) | B.S. Grewal |
|---|---|---|---|---|---|
| Eigenvalues, Eigenvectors & Characteristic Poly | §4.2 (pp. 102–109) | §7.4.1–7.4.2 | Ch. 9 (pp. 143–158) | §8.1 | Ch. 2 (§2.13) |
| Complex Eigenvalues & Defective Matrices | §4.2 | §7.4.2 | Ch. 9 | §8.2 | Ch. 2 |
| Gershgorin Circle Theorem | — | — | — | §20.7 | — |
| Wilkinson Conditioning & QR Iteration | — | §7.4.1 | — | §20.8–20.9 | — |

## 5. Frontier ML Bridge
1. **Never Solve $\det(A - \lambda I) = 0$ in Code**: Expanding the characteristic polynomial turns an $\mathcal{O}(n^3)$ well-conditioned matrix eigenvalue problem into catastrophic polynomial root-finding (exemplified by **Wilkinson's polynomial** $W_{20}(x) = \prod_{k=1}^{20}(x-k)$, where a $2^{-23}$ perturbation to $x^{19}$ shifts roots $15, 16$ by $\pm 2.8i$). Production ML libraries (`torch.linalg.eig`, `LAPACK dgeev/dsyev`) instead apply orthogonal similarity transformations (**Householder Hessenberg + QR iteration** $A_{k+1} = R_k Q_k$), preserving $\kappa_2 = 1$ at every step.
2. **Jacobian Spectrum & Gradient Stability**: In recurrent networks and Neural ODEs, eigenvalues of the state Jacobian $J$ govern stability: $|\lambda_i(J)| < 1$ contracts perturbations, $|\lambda_i(J)| > 1$ triggers exploding gradients, and unit-circle complex eigenvalues ($|\lambda_i| = 1$) sustain oscillatory memory.
3. **Graph Laplacians & Spectral Clustering**: The algebraic connectivity $\lambda_2(L)$ (Fiedler value) and nullspace multiplicity $\text{GM}(0)$ of the graph Laplacian count connected components and govern message-passing mixing in GNNs.

## 6. GATE CS/DA 10-Second Invariant Shortcuts
1. **Trace & Determinant Pair ($\text{Tr}, \det$)**: For $2\times 2$ matrices, solve $\lambda_1 + \lambda_2 = \operatorname{Tr}(A)$ and $\lambda_1\lambda_2 = \det(A)$ mentally instead of expanding $\det(A-\lambda I)$.
2. **Spectral Shift, Power & Inverse**: Given $\sigma(A) = \{\lambda_i\}$, immediately read off $\sigma(A + kI) = \{\lambda_i + k\}$, $\sigma(A^m) = \{\lambda_i^m\}$, $\sigma(A^{-1}) = \{1/\lambda_i\}$, and $\sigma(p(A)) = \{p(\lambda_i)\}$.
3. **Rank-1 Outer Product $\mathbf{u}\mathbf{v}^\top$**: An $n \times n$ matrix $\mathbf{u}\mathbf{v}^\top$ has rank $\le 1$, so it has $(n-1)$ eigenvalues equal to $0$ and a single non-zero eigenvalue equal to $\operatorname{Tr}(\mathbf{u}\mathbf{v}^\top) = \mathbf{v}^\top \mathbf{u}$! Thus $\sigma(cI + \mathbf{u}\mathbf{v}^\top) = \{c + \mathbf{v}^\top\mathbf{u}, c, \dots, c\}$.
4. **Row-Sum Shortcut**: If every row of $A$ sums to $s$, then $A\mathbf{1} = s\mathbf{1}$, so $\lambda = s$ is an immediate eigenvalue with eigenvector $\mathbf{1}$.
5. **AM vs. GM Diagonalizability Check**: Distinct eigenvalues guarantee diagonalizability. Repeated eigenvalues require checking $\text{GM}(\lambda) = n - \operatorname{rank}(A - \lambda I) = \text{AM}(\lambda)$.
