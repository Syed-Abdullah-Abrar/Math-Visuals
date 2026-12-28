# Sprint 12: Dynamical Systems, Power Iteration & Cayley–Hamilton

## Overview & Curriculum Context

Sprint 12 connects **Eigenvalues and Diagonalization ($A = P\Lambda P^{-1}$)** to **Discrete Linear Dynamical Systems ($\mathbf{x}_{t+1} = A\mathbf{x}_t$)**, **Power Iteration & Hotelling Deflation**, the **Cayley–Hamilton Theorem ($p(A) = 0$)**, and **Spectral Radius / Mixing-Time Stability** in Markov chains and Recurrent Neural Networks.

Key visual insights covered across the 4 acts:
1. **Phase Portrait Swarm ($\mathbf{x}_{t+1} = A\mathbf{x}_t$)**: Spawns 40 initial vectors around the plane and steps $t = 0 \dots 8$, showing every orbit snapping onto the dominant eigenline $\operatorname{span}(\mathbf{v}_1)$ when $|\lambda_1| > |\lambda_2|$.
2. **Power Iteration & Hotelling Deflation**: Animates normalized $\mathbf{b}_{k+1} = \frac{A\mathbf{b}_k}{\|A\mathbf{b}_k\|_2}$ converging to $\mathbf{v}_1$ (PageRank), then applies deflation $A_2 = A - \lambda_1 \mathbf{v}_1 \mathbf{v}_1^\top$ on symmetric $A$ to annihilate $\mathbf{v}_1$ and automatically converge onto orthogonal $\mathbf{v}_2$ (`RightAngle`).
3. **Cayley–Hamilton & Matrix Powers**: Proves $A^2 - \operatorname{Tr}(A)A + \det(A)I = 0$ collapses $A^{100}$ and $A^{-1}$ into linear combinations of $\{I, A\}$ (GATE CS shortcut).
4. **Spectral Radius & Mixing Time**: Contrasts $\rho(A) < 1$ (vanishing) vs $\rho(A) > 1$ (exploding), and plots $\log_{10}\|\mathbf{b}_k - \mathbf{v}_1\|_2$ vs $k$ showing slow mixing for $|\lambda_2/\lambda_1| = 0.98$ vs rapid convergence for $|\lambda_2/\lambda_1| = 0.40$.

---

## Module Architecture

```
linear_algebra/sprint_12_dynamical_systems_power/
├── README.md                              # Master companion guide (this file)
├── brief.md                               # Part 1: 6-section Geometric Consensus Brief
├── storyboard.md                          # Part 2: 4-Act Visual Storyboard & Choreography
├── scene_dynamical_systems_power.py       # Part 3: Production ManimCE Scene Script
└── tweaks_prompts.md                      # Part 4: Parameter Tweaks & Stress-Test Prompts
```

---

## Scene Classes

```
scene_dynamical_systems_power.py
├── BaseDynamicalSystemsPowerScene(Scene)  # Ghost grids, HUD factory, shared helpers
├── Act1PhasePortraitSwarm                 # Standalone Act 1
├── Act2PowerIterationDeflation            # Standalone Act 2
├── Act3CayleyHamiltonPowers               # Standalone Act 3
├── Act4SpectralRadiusMixing               # Standalone Act 4
└── DynamicalSystemsPowerScene             # Master 4-Act Scene (~98s)
```

---

## CLI Render & Test Commands

```bash
# 1. Run invariant & AST test suite
/home/uni-kernel/dev/math_cs/.venv/bin/pytest tests/test_sprint12_invariants.py -v

# 2. Preview Low-Res (480p15) — Interactive (-pql) / Headless (-ql)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pql linear_algebra/sprint_12_dynamical_systems_power/scene_dynamical_systems_power.py DynamicalSystemsPowerScene
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_12_dynamical_systems_power/scene_dynamical_systems_power.py DynamicalSystemsPowerScene

# 3. Production 1080p60 — Interactive (-pqh) / Headless (-qh)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pqh linear_algebra/sprint_12_dynamical_systems_power/scene_dynamical_systems_power.py DynamicalSystemsPowerScene
/home/uni-kernel/dev/math_cs/.venv/bin/manim -qh linear_algebra/sprint_12_dynamical_systems_power/scene_dynamical_systems_power.py DynamicalSystemsPowerScene
```
