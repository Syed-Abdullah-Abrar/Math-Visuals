# Part 4: Interactive Parameter Tweaks & Intuition Stress-Test Prompts

## 1. Interactive Parameter Tweaks Guide

`scene_dynamical_systems_power.py` exposes dynamical system matrices, swarm size, Hotelling deflation matrices, Cayley–Hamilton test matrices, and spectral-gap ratios as module-level NumPy constants.

### Parameter Configuration Matrix

| Parameter Name | Default Value | Recommended Test Values | Pedagogical Objective |
|---|---|---|---|
| `EIGS_DYN` | `(1.06, 0.35)` | `(0.95, 0.30)`, `(1.12, -0.50)` | Test orbit growth vs contraction and oscillating sign flips ($\lambda_2 < 0$). |
| `N_SWARM` / `N_STEPS` | `40` / `8` | `25` / `10`, `60` / `12` | Vary trajectory swarm density and convergence horizon $t$. |
| `A_SYM_DEFL` | `[[2.1, 0.8], [0.8, 1.2]]` | `[[3.0, 1.0], [1.0, 1.5]]`, `[[1.8, -0.6], [-0.6, 1.4]]` | Test power iteration + Hotelling deflation onto orthogonal $\mathbf{v}_2$. |
| `A_CH` | `[[0.8, 0.3], [0.2, 0.7]]` | `[[0.75, 0.25], [0.20, 0.65]]`, `[[1.4, 0.3], [0.2, 0.9]]` | Probe Cayley–Hamilton collapse of $A^{100}$ and $A^{-1}$ onto $\{I, A\}$. |
| `GAP_SLOW` / `GAP_FAST` | `0.98` / `0.40` | `0.99` / `0.25`, `0.90` / `0.50` | Observe semilog mixing-time slowdown as $|\lambda_2/\lambda_1| \to 1$. |

### How to Modify and Re-Render

```bash
# Preview low-res (headless)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_12_dynamical_systems_power/scene_dynamical_systems_power.py DynamicalSystemsPowerScene

# Production 1080p60 (headless)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -qh linear_algebra/sprint_12_dynamical_systems_power/scene_dynamical_systems_power.py DynamicalSystemsPowerScene

# Single act preview
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_12_dynamical_systems_power/scene_dynamical_systems_power.py Act1PhasePortraitSwarm
```

---

## 2. Intuition Stress-Test Prompts

### Prompt 1: Why Every Trajectory Collapses onto $\mathbf{v}_1$ in $\mathbf{x}_{t+1} = A\mathbf{x}_t$
- **Question**:  
  Why do 40 distinct starting vectors around the plane all align with the single dominant eigenvector $\mathbf{v}_1$ after just $t = 8$ steps when $|\lambda_1| > |\lambda_2|$?
- **Proof**:  
  Expanding $\mathbf{x}_0 = c_1 \mathbf{v}_1 + c_2 \mathbf{v}_2$ gives $\mathbf{x}_t = \lambda_1^t (c_1 \mathbf{v}_1 + c_2 (\lambda_2 / \lambda_1)^t \mathbf{v}_2)$. For $\lambda_1 = 1.06, \lambda_2 = 0.35$, the ratio decays as $(0.35/1.06)^8 \approx 1.4 \times 10^{-4}$, leaving $\mathbf{x}_8$ parallel to $\mathbf{v}_1$ whenever $c_1 \ne 0$.

### Prompt 2: Why Hotelling Deflation Requires Orthogonality (Symmetric $A$) for Clean Second Modes
- **Question**:  
  How does $A_2 = A - \lambda_1 \mathbf{v}_1 \mathbf{v}_1^\top$ annihilate $\mathbf{v}_1$ while preserving $\mathbf{v}_2$, and what happens if $A$ is non-symmetric ($\mathbf{v}_1^\top \mathbf{v}_2 \ne 0$)?
- **Proof**:  
  If $A = A^\top$ and $\|\mathbf{v}_1\|_2 = 1$, then $A_2 \mathbf{v}_1 = A\mathbf{v}_1 - \lambda_1 \mathbf{v}_1 (\mathbf{v}_1^\top \mathbf{v}_1) = \mathbf{0}$, while for $\mathbf{v}_2 \perp \mathbf{v}_1$, $A_2 \mathbf{v}_2 = A\mathbf{v}_2 - \lambda_1 \mathbf{v}_1 (\mathbf{v}_1^\top \mathbf{v}_2) = \lambda_2 \mathbf{v}_2$. If $A$ were non-symmetric so $\mathbf{v}_1^\top \mathbf{v}_2 \ne 0$, Hotelling deflation would corrupt $\mathbf{v}_2$ (requiring Wielandt deflation with left eigenvectors instead).

### Prompt 3: Cayley–Hamilton Collapse of $A^{100}$ and $A^{-1}$
- **Question**:  
  How can $A^{100}$ and $A^{-1}$ for any $2\times 2$ invertible matrix be computed without matrix exponentiation or Gaussian elimination?
- **Proof**:  
  By Cayley–Hamilton, $A^2 - \operatorname{Tr}(A)A + \det(A)I = 0$. Dividing by $\det(A) A$ gives $A^{-1} = \frac{1}{\det A}(\operatorname{Tr}(A)I - A)$. Dividing $\lambda^{100}$ by $p(\lambda) = \lambda^2 - \operatorname{Tr}(A)\lambda + \det(A)$ leaves a degree-1 remainder $\alpha_{100}\lambda + \beta_{100}$, so $A^{100} = \alpha_{100} A + \beta_{100} I$ identically.

### Prompt 4: Spectral Gap $|\lambda_2/\lambda_1| = 0.98$ vs $0.40$ and Markov Mixing Time
- **Question**:  
  Why does a Markov chain or power iteration with $|\lambda_2/\lambda_1| = 0.98$ stall for hundreds of steps while $|\lambda_2/\lambda_1| = 0.40$ converges in ~10 steps?
- **Proof**:  
  Error shrinks by a factor of $|\lambda_2/\lambda_1|$ per step. To reach error $10^{-3}$, one needs $k \ge \frac{\ln(10^{-3})}{\ln|\lambda_2/\lambda_1|}$ steps: $\approx 8$ steps for $0.40$, versus $\approx 342$ steps for $0.98$!
