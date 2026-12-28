# Part 1: Geometric Consensus Brief — Dynamical Systems, Power Iteration & Cayley–Hamilton

## 1. Geometric Action
Repeatedly applying a square matrix $A \in \mathbb{R}^{n \times n}$ via the discrete linear dynamical system $\mathbf{x}_{t+1} = A \mathbf{x}_t$ ($t = 0, 1, 2, \dots$) traces trajectories $\mathbf{x}_t = A^t \mathbf{x}_0$ across state space. When $A = P \Lambda P^{-1}$ is diagonalizable with eigenvectors $\{\mathbf{v}_1, \dots, \mathbf{v}_n\}$ and eigenvalues $|\lambda_1| > |\lambda_2| \ge \dots \ge |\lambda_n|$, decomposing any initial vector $\mathbf{x}_0 = \sum_{i=1}^n c_i \mathbf{v}_i$ reveals the exact asymptotic geometry:
$$\mathbf{x}_t = A^t \mathbf{x}_0 = \lambda_1^t \left[ c_1 \mathbf{v}_1 + \sum_{i=2}^n c_i \left(\frac{\lambda_i}{\lambda_1}\right)^t \mathbf{v}_i \right]$$
Every subdominant eigen-component decays exponentially at rate $|\lambda_i / \lambda_1|^t \to 0$. Consequently:
1. **Phase Portrait Alignment**: A swarm of initial points scattered around the plane collapses onto the single dominant eigenline $\operatorname{span}(\mathbf{v}_1)$ while scaling in magnitude by $\rho(A) = |\lambda_1|$ per step.
2. **Power Iteration & Hotelling Deflation**: Projecting each iterate back onto the unit sphere $S^{n-1}$ via $\mathbf{b}_{k+1} = \frac{A\mathbf{b}_k}{\|A\mathbf{b}_k\|_2}$ isolates the direction $\mathbf{v}_1$ without overflow or collapse (Google PageRank). For symmetric $A$, subtracting the rank-1 dominant mode via **Hotelling deflation** $A_2 = A - \lambda_1 \mathbf{v}_1 \mathbf{v}_1^\top$ annihilates $\mathbf{v}_1$ ($A_2 \mathbf{v}_1 = \mathbf{0}$) while leaving all orthogonal modes untouched, forcing the next power iteration to snap automatically onto $\mathbf{v}_2 \perp \mathbf{v}_1$.
3. **Cayley–Hamilton Collapse**: Every matrix $A$ annihilates its own characteristic polynomial $p(A) = 0$. In $\mathbb{R}^{2\times 2}$, $A^2 = \operatorname{Tr}(A)A - \det(A)I$, collapsing arbitrarily high powers $A^{100}$ and inverses $A^{-1}$ into linear combinations of $\{I, A\}$.

## 2. Geometric Invariant
- **Spectral Power Conjugation Invariant**: $A^t = P \Lambda^t P^{-1}$ for all $t \ge 0$; diagonalization turns matrix multiplication into scalar exponentiation along invariant eigenlines.
- **Spectral Radius Stability Dichotomy**: $\rho(A) = \max_i |\lambda_i|$ governs global asymptotics: $\rho(A) < 1 \implies \lim_{t\to\infty} A^t = \mathbf{0}$ (contractive / vanishing), $\rho(A) > 1 \implies \|A^t\|_2 \to \infty$ (explosive), and $\rho(A) = 1$ with simple $\lambda_1 = 1$ yields a steady-state invariant manifold (Markov stationary distribution $\boldsymbol{\pi} = P\boldsymbol{\pi}$).
- **Power Iteration Mixing Rate**: Whenever $c_1 \ne 0$, the angular/L2 error obeys $\|\mathbf{b}_k - (\pm \mathbf{v}_1)\|_2 = \mathcal{O}\!\left(\left|\frac{\lambda_2}{\lambda_1}\right|^k\right)$. The **spectral gap** $1 - |\lambda_2 / \lambda_1|$ directly sets the exponential convergence slope on a semilog plot.
- **Hotelling Deflation Orthogonality**: For symmetric $A$, $A_2 = A - \lambda_1 \mathbf{v}_1 \mathbf{v}_1^\top$ satisfies $A_2 \mathbf{v}_1 = \mathbf{0}$ and $A_2 \mathbf{v}_j = \lambda_j \mathbf{v}_j$ ($j \ge 2$), preserving $\mathbf{v}_1^\top \mathbf{v}_2 = 0$.
- **Cayley–Hamilton Polynomial Invariant**: For $p(\lambda) = \det(\lambda I - A)$, $p(A) = \mathbf{0}$. Every $A^k$ ($k \ge n$) and $A^{-1}$ (when $\det A \ne 0$) belongs to $\operatorname{span}\{I, A, \dots, A^{n-1}\}$.

## 3. Algebraic-to-Visual Dictionary
| Algebraic Concept | Visual Representation | Geometric Semantics |
|---|---|---|
| Phase Portrait $\mathbf{x}_{t+1} = A\mathbf{x}_t$ | 40 trajectories stepping $t=0 \dots 8$ over ghost grid | All orbits bend onto dominant eigenline $\operatorname{span}(\mathbf{v}_1)$ |
| Power Iteration $\mathbf{b}_{k+1} = \frac{A\mathbf{b}_k}{\|A\mathbf{b}_k\|_2}$ | Unit vector gliding along $S^1$ toward $\mathbf{v}_1$ | Direction extraction invariant to magnitude growth/decay |
| Hotelling Deflation $A_2 = A - \lambda_1 \mathbf{v}_1 \mathbf{v}_1^\top$ | Rank-1 removal + second sweep locking `RightAngle` at $\mathbf{v}_2$ | Kills dominant mode so next power sweep finds orthogonal $\mathbf{v}_2$ |
| Cayley–Hamilton $p(A) = 0$ | Color-coded morph collapsing $A^{100}$ & $A^{-1}$ onto $\{I, A\}$ | Finite-dimensional Krylov subspace closure of degree $n$ |
| Spectral Radius $\rho(A) < 1$ vs $> 1$ | Shrinking orbit to $\mathbf{0}$ vs exploding spiral | Governs RNN gradient vanishing/explosion across depth $T$ |
| Spectral Gap $|\lambda_2/\lambda_1| = 0.98$ vs $0.40$ | Semilog curve $\log_{10}\|\mathbf{b}_k - \mathbf{v}_1\|_2$ vs $k$ | Narrow gap stalls mixing; wide gap decays linearly in log space |

## 4. Textbook Reference Map
| Topic / Theorem | VMLS | Murphy PML | MML / Kreyszig | Visual / Code Anchor |
|---|---|---|---|---|
| **Linear Dynamical Systems $\mathbf{x}_{t+1} = A\mathbf{x}_t$** | Ch. 9 (§9.1–9.3) | §7.4.6 | Kreyszig §8.2 | `Act1PhasePortraitSwarm` (40 trajectories, $t=0..8$) |
| **Power Iteration & PageRank** | §9.4 / Ch. 9 | §7.4.7 | §20.8 | `Act2PowerIterationDeflation` ($\mathbf{b}_{k+1}$ on $S^1$) |
| **Hotelling Deflation $A - \lambda_1 \mathbf{v}_1 \mathbf{v}_1^\top$** | — | §7.4.3, §7.4.7 | §20.8 | `Act2PowerIterationDeflation` (`RightAngle` $\mathbf{v}_1 \perp \mathbf{v}_2$) |
| **Cayley–Hamilton Theorem** | — | — | MML §4.2 / Kreyszig §8.2 | `Act3CayleyHamiltonPowers` ($A^{100}, A^{-1} \in \operatorname{span}\{I, A\}$) |
| **Markov Chains, Spectral Gap & RNNs** | §9.3 | §7.4.6 | — | `Act4SpectralRadiusMixing` ($\rho(A)$ & gap $0.98$ vs $0.40$) |

## 5. Frontier ML Bridge
- **Vanishing & Exploding Gradients in RNNs / SSMs**: Backpropagation through time over $T$ steps multiplies the Jacobian $\prod_{t=1}^T W_h = W_h^T$. If $\rho(W_h) < 1$, gradients decay as $\rho(W_h)^T \to 0$ (vanishing); if $\rho(W_h) > 1$, gradients blow up as $\rho(W_h)^T \to \infty$ (exploding). Modern State-Space Models (S4, Mamba) initialize $A$ with controlled eigenvalues $|\lambda_i| \le 1$ (e.g., HiPPO) to preserve long-range memory.
- **Google PageRank & Spectral Graph Mixing**: The PageRank stationary vector $\boldsymbol{\pi}$ is the dominant right eigenvector ($\lambda_1 = 1$) of the Google Markov matrix $G = \alpha P + \frac{1-\alpha}{n}\mathbf{1}\mathbf{1}^\top$. Teleportation $\alpha = 0.85$ guarantees a spectral gap $|\lambda_2| \le \alpha = 0.85$, ensuring $\mathcal{O}(\log(1/\epsilon)/\log(1/0.85))$ power-iteration convergence in ~50 sparse matvecs regardless of web size $n$.
- **Low-Rank Top-$k$ PCA via Deflation**: Computing only the top $k \ll d$ principal components of huge covariance operators uses iterative power/Lanczos steps plus deflation rather than full $\mathcal{O}(d^3)$ diagonalization.

## 6. GATE CS/DA 10-Second Invariant Shortcuts
1. **Cayley–Hamilton $2\times 2$ Power & Inverse Collapse**: Use $A^2 = \operatorname{Tr}(A)A - \det(A)I$ immediately. To compute $A^{-1}$ without row reduction, write $A^{-1} = \frac{\operatorname{Tr}(A)I - A}{\det(A)}$. To evaluate $A^{100}$ or high polynomials $f(A)$, divide $\lambda^{100}$ by $p(\lambda)$: $f(\lambda) = q(\lambda)p(\lambda) + (\alpha\lambda + \beta) \implies f(A) = \alpha A + \beta I$ (find $\alpha, \beta$ by plugging in eigenvalues $\lambda_1, \lambda_2$!).
2. **Instant Markov Stationary Shortcut**: Every column-stochastic matrix ($A_{ij} \ge 0, \sum_i A_{ij} = 1$) has $\lambda_1 = 1$ with $\mathbf{1}^\top A = \mathbf{1}^\top$. For $2\times 2$ column-stochastic $\begin{bmatrix} 1-a & b \\ a & 1-b \end{bmatrix}$, $\lambda_2 = 1 - a - b$ (by trace!) and stationary distribution is $\boldsymbol{\pi} = \frac{1}{a+b}[b, a]^\top$ in 5 seconds.
3. **Asymptotic Trajectory Check**: $\lim_{t\to\infty} A^t = \mathbf{0} \iff \rho(A) < 1$. For $2\times 2$, check Jury/Schur condition $|\operatorname{Tr}(A)| < 1 + \det(A) < 2$.
4. **Power Iteration Target**: Starting from a vector with nonzero component along $\mathbf{v}_1$, $\frac{A^k \mathbf{x}_0}{\|A^k \mathbf{x}_0\|}$ ALWAYS converges to the eigenvector with **largest modulus** $|\lambda_1|$, NOT largest algebraic value (e.g., $\lambda = -5$ dominates $\lambda = +3$!).
