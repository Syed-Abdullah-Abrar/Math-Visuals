# Part 4: Interactive Parameter Tweaks & Intuition Stress-Test Prompts — Sprint 14

## 1. Interactive Parameter Tweaks Guide

`scene_eckart_young_pinv.py` exposes the $16\times 16$ structured matrix generator, truncation rank sweep, overdetermined/underdetermined test systems, and ill-conditioned singular spectrum at module top.

### Parameter Configuration Matrix

| Parameter Name | Default Value | Recommended Test Values | Pedagogical Objective |
|---|---|---|---|
| `GRID_N` | `16` | `12`, `16`, `20` | Scale $16\times 16$ outer-product matrix size & LoRA parameter counts |
| `MAX_RANK_SHOW` | `8` | `4`, `6`, `12` | Control Eckart–Young truncation sweep range $k = 1\dots K$ |
| `SIGMA_ILL` | `[10.0, 1e-4]` | `[10.0, 1e-2]`, `[10.0, 1e-6]` | Adjust condition number $\kappa_2(A) = \sigma_1/\sigma_2$ from $10^3$ to $10^7$ |
| `NOISE_EPS` | `1e-3` | `1e-4`, `1e-2` | Vary adversarial perturbation $\|\delta\mathbf{b}\|_2$ along $\mathbf{u}_2$ |
| `RCOND_THRESH` | `1e-2` | `1e-3`, `1e-5` | Observe threshold where $\sigma_2/\sigma_1 < \text{rcond}$ triggers clamping |

### Render Commands

```bash
# Interactive preview (local display)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pql linear_algebra/sprint_14_eckart_young_pinv/scene_eckart_young_pinv.py EckartYoungPinvScene

# Headless preview (CI / terminal)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_14_eckart_young_pinv/scene_eckart_young_pinv.py EckartYoungPinvScene

# Production 1080p60 (interactive -pqh or headless -qh)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -qh linear_algebra/sprint_14_eckart_young_pinv/scene_eckart_young_pinv.py EckartYoungPinvScene
```

---

## 2. Intuition Stress-Test Prompts

### Prompt 1: Why Is $A_k$ Optimal in BOTH $\|\cdot\|_2$ and $\|\cdot\|_F$ Despite Rank-$\le k$ Being Non-Convex?
- **Proof**:  
  Let $B \in \mathbb{R}^{m\times n}$ satisfy $\operatorname{rank}(B) \le k$, so $\dim\mathcal{N}(B) \ge n - k$. Meanwhile, $W_{k+1} = \operatorname{span}\{\mathbf{v}_1, \dots, \mathbf{v}_{k+1}\}$ has dimension $k+1$. Since $(n - k) + (k + 1) = n + 1 > n$, the subspaces $\mathcal{N}(B)$ and $W_{k+1}$ must intersect in at least a 1D line; pick unit vector $\mathbf{w} \in \mathcal{N}(B) \cap W_{k+1}$. Then $B\mathbf{w} = \mathbf{0}$, so:
  $$\|A - B\|_2^2 \ge \|(A - B)\mathbf{w}\|_2^2 = \|A\mathbf{w}\|_2^2 = \sum_{i=1}^{k+1} \sigma_i^2 (\mathbf{v}_i^\top \mathbf{w})^2 \ge \sigma_{k+1}^2 \sum_{i=1}^{k+1} (\mathbf{v}_i^\top \mathbf{w})^2 = \sigma_{k+1}^2 = \|A - A_k\|_2^2$$
  Applying Mirsky's singular-value interlacing inequality extends the bound to every unitarily invariant norm, including $\|\cdot\|_F$.

### Prompt 2: Why Does $A^+$ Solve Both Overdetermined Least Squares and Underdetermined Min-Norm Simultaneously?
- **Proof**:  
  Decompose $\mathbf{x} = \mathbf{x}_{\mathcal{C}} + \mathbf{x}_{\mathcal{N}}$ ($\mathbf{x}_{\mathcal{C}} \in \mathcal{C}(A^\top), \mathbf{x}_{\mathcal{N}} \in \mathcal{N}(A)$) and $\mathbf{b} = \mathbf{b}_{\mathcal{C}} + \mathbf{b}_{\mathcal{N}}$ ($\mathbf{b}_{\mathcal{C}} \in \mathcal{C}(A), \mathbf{b}_{\mathcal{N}} \in \mathcal{N}(A^\top)$). Since $A\mathbf{x} \in \mathcal{C}(A)$ and $\mathcal{C}(A) \perp \mathcal{N}(A^\top)$:
  $$\|A\mathbf{x} - \mathbf{b}\|_2^2 = \|A\mathbf{x}_{\mathcal{C}} - \mathbf{b}_{\mathcal{C}}\|_2^2 + \|\mathbf{b}_{\mathcal{N}}\|_2^2$$
  This is minimized iff $A\mathbf{x}_{\mathcal{C}} = \mathbf{b}_{\mathcal{C}}$, which holds for $\mathbf{x}_{\mathcal{C}} = A^+\mathbf{b}$. Among all such $\mathbf{x} = A^+\mathbf{b} + \mathbf{x}_{\mathcal{N}}$, Pythagorean orthogonality $\|\mathbf{x}\|_2^2 = \|A^+\mathbf{b}\|_2^2 + \|\mathbf{x}_{\mathcal{N}}\|_2^2$ uniquely selects $\mathbf{x}_{\mathcal{N}} = \mathbf{0}$.

### Prompt 3: Adversarial Perturbation Along $\mathbf{u}_{\min}$ & Why Normal Equations Square Conditioning
- **Proof**:  
  If $\delta\mathbf{b} = \epsilon \mathbf{u}_n$, then $A^{-1}(\mathbf{b} + \delta\mathbf{b}) - A^{-1}\mathbf{b} = \frac{\epsilon}{\sigma_n}\mathbf{v}_n$. With $\sigma_1 = 10, \sigma_2 = 10^{-4}$ and $\epsilon = 10^{-3}$, $\|\delta\mathbf{x}\|_2 = 10^{-3}/10^{-4} = 10.0$ ($10^4\times$ amplification!). Solving via normal equations $(A^\top A)\mathbf{x} = A^\top\mathbf{b}$ squares $\kappa_2(A^\top A) = 10^{10}$, losing 10 decimal digits in `float64` before solving. Truncated SVD (`rcond=1e-2`) cuts off $\sigma_2 < 10^{-2}\sigma_1$, setting $1/\sigma_2 \to 0$ and restoring stability.

### Prompt 4: LoRA Parameter Compression Ratio on $m \times n$ Weight Matrices
- **Check**:  
  Rank-$k$ factorization $\Delta W = B A$ ($B \in \mathbb{R}^{m\times k}, A \in \mathbb{R}^{k\times n}$) uses $k(m+n)$ parameters vs $mn$ dense parameters. For $m=n=4096, k=8$: $\frac{8(8192)}{4096^2} = \frac{1}{256} \approx 0.39\%$ ($256\times$ reduction).
