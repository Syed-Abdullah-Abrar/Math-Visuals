# Part 1: Geometric Consensus Brief — Eckart–Young Low-Rank Approximation, Moore–Penrose Pseudo-Inverse & Conditioning

## 1. Geometric Action
The Singular Value Decomposition $A = U\Sigma V^\top = \sum_{i=1}^{r} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top$ rewrites any linear map $A \in \mathbb{R}^{m\times n}$ as a ranked hierarchy of **rank-1 outer-product layers** ordered by descending geometric energy $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$. Truncating this sum after the top $k \le r$ layers produces the rank-$k$ matrix
$$A_k = \sum_{i=1}^{k} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top = U_{:,1:k}\,\Sigma_{1:k,1:k}\,V_{:,1:k}^\top$$
Geometrically, $A_k$ collapses the $(r-k)$ smallest semi-axes of the image hyperellipsoid onto $\mathbf{0}$, projecting $A$ onto the **nearest point on the non-convex manifold of matrices of rank $\le k$**. Despite rank-$k$ matrices forming a non-convex set, the **Eckart–Young–Mirsky Theorem** guarantees that $A_k$ is simultaneously the global minimizer in both the spectral norm ($\|\cdot\|_2$) and the Frobenius norm ($\|\cdot\|_F$).

Inverting the non-zero singular stretch factors $\sigma_i \mapsto \sigma_i^{-1}$ while leaving zero directions mapped to zero ($0 \mapsto 0$) produces the **Moore–Penrose Pseudo-Inverse**:
$$A^+ = V \Sigma^+ U^\top = \sum_{i=1}^{r} \frac{1}{\sigma_i} \mathbf{v}_i \mathbf{u}_i^\top$$
Geometrically, $A^+$ resolves both failure modes of $A\mathbf{x} = \mathbf{b}$:
- **Overdetermined ($m > n$, $\mathbf{b} \notin \mathcal{C}(A)$)**: $A^+\mathbf{b}$ first projects $\mathbf{b}$ orthogonally onto $\hat{\mathbf{b}} \in \mathcal{C}(A)$, then inverts $A$ along $\mathcal{C}(A^\top)$ to minimize residual $\|\mathbf{b} - A\mathbf{x}\|_2$.
- **Underdetermined ($m < n$ or rank-deficient)**: Among the entire affine subspace $\{\mathbf{x}_0 + \mathcal{N}(A)\}$ of exact solutions, $A^+\mathbf{b}$ selects the unique vector orthogonal to $\mathcal{N}(A)$ (lying purely in $\mathcal{C}(A^\top)$), minimizing Euclidean norm $\|\mathbf{x}\|_2$.

## 2. Geometric Invariant
- **Eckart–Young–Mirsky Exact Error Bounds**: For any $B \in \mathbb{R}^{m\times n}$ with $\operatorname{rank}(B) \le k < r$:
  $$\|A - B\|_2 \ge \|A - A_k\|_2 = \sigma_{k+1}, \qquad \|A - B\|_F \ge \|A - A_k\|_F = \sqrt{\sum_{i=k+1}^{r} \sigma_i^2}$$
  And the **captured energy ratio** is $\frac{\|A_k\|_F^2}{\|A\|_F^2} = \frac{\sum_{i=1}^k \sigma_i^2}{\sum_{i=1}^r \sigma_i^2}$.
- **Moore–Penrose Four Defining Axioms**: $A^+ \in \mathbb{R}^{n\times m}$ is the **unique** matrix satisfying:
  1. $A A^+ A = A$ ($A A^+$ acts as identity on $\mathcal{C}(A)$)
  2. $A^+ A A^+ = A^+$ ($A^+ A$ acts as identity on $\mathcal{C}(A^\top)$)
  3. $(A A^+)^\top = A A^+$ ($A A^+ = P_{\mathcal{C}(A)}$ is an orthogonal projector)
  4. $(A^+ A)^\top = A^+ A$ ($A^+ A = P_{\mathcal{C}(A^\top)}$ is an orthogonal projector)
- **Spectral Condition Number & Noise Amplification Bound**: For nonsingular or full-rank $A$, $\kappa_2(A) = \frac{\sigma_{\max}(A)}{\sigma_{\min}(A)} = \|A\|_2 \|A^+\|_2 \ge 1$. Under perturbation $\mathbf{b} \to \mathbf{b} + \delta\mathbf{b}$:
  $$\frac{\|\delta\mathbf{x}\|_2}{\|\mathbf{x}\|_2} \le \kappa_2(A)\frac{\|\delta\mathbf{b}\|_2}{\|\mathbf{b}\|_2}, \qquad \|\delta\mathbf{x}\|_2 \le \frac{\|\delta\mathbf{b}\|_2}{\sigma_{\min}}$$
  Tiny singular values $\sigma_i \ll \sigma_1$ act as $1/\sigma_i$ high-gain noise amplifiers; **Truncated SVD (`rcond`)** zeros $1/\sigma_i$ whenever $\sigma_i \le \text{rcond} \cdot \sigma_1$, trading small bias for massive variance stability.

## 3. Algebraic-to-Visual Dictionary
| Algebraic Concept | Visual Representation | Geometric Semantics |
|---|---|---|
| $A = \sum_{i=1}^r \sigma_i \mathbf{u}_i \mathbf{v}_i^\top$ | $16\times 16$ heatmap built layer-by-layer alongside scree plot | Low-frequency global structure captured in top layers; detail in tail |
| $A_k$ vs $\|A - A_k\|_2 = \sigma_{k+1}$ | Side-by-side heatmap $A_k$ + live spectral/Frobenius error bars | Exact optimal rank-$k$ approximation error read directly off scree tail |
| LoRA Factorization $\Delta W = B A$ | Parameter counter $k(m+n) \ll mn$ | Rank-$k$ outer-product bottleneck slashes trainable weights |
| $A^+ = V \Sigma^+ U^\top$ ($\sigma_i \mapsto \sigma_i^{-1}$, $0 \mapsto 0$) | Color-coded `MathTex` reciprocal morph | Inverts active semi-axes while suppressing null directions |
| Overdetermined $\min \|A\mathbf{x} - \mathbf{b}\|_2$ | $\mathbf{b}$ dropping orthogonally (`RightAngle`) onto $\mathcal{C}(A)$ | $A A^+ = P_{\mathcal{C}(A)}$ produces least-squares projection |
| Underdetermined $\min \|\mathbf{x}\|_2$ | $\mathbf{x}^+ \in \mathcal{C}(A^\top)$ meeting affine line $\mathbf{x}_0 + \mathcal{N}(A)$ at `RightAngle` | Shortest vector from origin to solution manifold |
| $\kappa_2(A) = \sigma_{\max}/\sigma_{\min}$ & `rcond` | $\sigma_1=10,\sigma_2=10^{-4}$ noise $\delta\mathbf{b}$ exploding $10^4\times$, then damped by `rcond=1e-2` | Regularized truncation prevents small singular values from amplifying noise |

## 4. Textbook Reference Map
| Concept / Theorem | MML (Deisenroth et al.) | Murphy PML | VMLS (Boyd & Vandenberghe) | GATE DA / Algorithmic Note |
|---|---|---|---|---|
| **Rank-1 Outer Product Sum** | §4.6 (Eq. 4.103–4.106) | §7.5.3 | §11.5 | $A = \sum_{i=1}^r \sigma_i \mathbf{u}_i \mathbf{v}_i^\top$ |
| **Eckart–Young–Mirsky Theorem** | §4.6 (Theorem 4.25, pp. 127–129) | §7.5.3 (Theorem 7.5.1) | §11.5 | Optimal rank-$k$ error in both $\|\cdot\|_2$ and $\|\cdot\|_F$ |
| **Moore–Penrose Pseudo-Inverse** | §4.5 / §2.7 | §7.5.5 (pp. 249–250) | §11.5 (pp. 214–217) | Unique 4-axiom $A^+ = V\Sigma^+ U^\top$; $\sigma_i \mapsto 1/\sigma_i, 0 \mapsto 0$ |
| **Condition Number & Truncated SVD** | §4.6 | §7.5.5 (Regularization) | §11.5 | $\kappa_2(A) = \sigma_1/\sigma_{\min}$; `pinv(..., rcond)` |

## 5. Frontier ML Bridge
- **LoRA (Low-Rank Adaptation of LLMs)**: Rather than updating full weight matrices $W_0 \in \mathbb{R}^{d\times d}$ ($d^2$ parameters), LoRA constrains updates to $\Delta W = B A$ with $B \in \mathbb{R}^{d\times k}, A \in \mathbb{R}^{k\times d}$ ($k \ll d$). By Eckart–Young, if intrinsic task updates are low-rank, $2kd$ parameters capture almost all adaptation energy while reducing optimizer state memory by $>99\%$.
- **Implicit Bias & Double Descent via `pinv`**: In overparameterized linear models ($n < d$), gradient descent from $\mathbf{x}_0 = \mathbf{0}$ converges to the exact minimum-$\ell_2$-norm interpolator $\mathbf{w}^* = X^+ \mathbf{y}$. Near the interpolation threshold ($n \approx d$), $\sigma_{\min}(X) \to 0$ drives $\kappa_2(X) \to \infty$ (the double-descent peak), which ridge/Truncated SVD (`rcond`) tames.
- **KV-Cache & Weight Compression**: SVD compression of attention projection matrices and singular-value pruning replace dense $m\times n$ GEMMs with two skinny GEMMs ($m\times k$ and $k\times n$).

## 6. GATE CS/DA 10-Second Invariant Shortcuts
1. **Instant Eckart–Young Errors**: Given singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r$, the minimum possible rank-$k$ approximation error is **immediately** $\sigma_{k+1}$ in spectral norm ($\|\cdot\|_2$) and $\sqrt{\sigma_{k+1}^2 + \dots + \sigma_r^2}$ in Frobenius norm ($\|\cdot\|_F$).
2. **Pseudo-Inverse Singular Values**: If $A$ has non-zero singular values $\sigma_1, \dots, \sigma_r$, then $A^+$ has non-zero singular values $1/\sigma_r \ge \dots \ge 1/\sigma_1$ (reversed order!) and $\operatorname{rank}(A^+) = \operatorname{rank}(A) = r$.
3. **Full-Column vs Full-Row Rank Formulas**: If $A$ has full column rank ($r = n \le m$), $A^+ = (A^\top A)^{-1} A^\top$ and $A^+ A = I_n$. If $A$ has full row rank ($r = m \le n$), $A^+ = A^\top (A A^\top)^{-1}$ and $A A^+ = I_m$.
4. **Condition Number Amplification Rule**: $\kappa_2(A) = \sigma_{\max}/\sigma_{\min}$ equals $\kappa_2(A^\top) = \kappa_2(A^+)$, while $\kappa_2(A^\top A) = \kappa_2(A)^2$ (squaring condition number is why SVD beats normal equations $A^\top A$!).
5. **Projector Idempotence**: Both $A A^+$ (orthogonal projector onto $\mathcal{C}(A)$) and $A^+ A$ (orthogonal projector onto $\mathcal{C}(A^\top)$) are symmetric idempotent matrices with eigenvalues solely in $\{0, 1\}$ and trace equal to $\operatorname{rank}(A)$.
