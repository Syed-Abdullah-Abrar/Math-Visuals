# Sprint 9: Determinants, $A = LU$, Block Matrices & `slogdet`

## Overview & Curriculum Context

Sprint 9 builds geometric and numerical mastery of **Determinants, $PA = LU$ Volume Decomposition, Block Schur Complements, Matrix Determinant Lemma, and `slogdet` Stability**:
1. **Act 1 — Signed Area & Orientation Flip (2D)**: Reveals $\det(A)$ as signed area scaling of the unit square: pure shears preserve `base * height` ($\det = 1$), scaling+shear expands area ($\det = 2.68$), and basis swaps invert orientation ($\det = -1$, turning coral-red).
2. **Act 2 — 3D Parallelepiped Volume & $A = LU$**: Moves into 3D (`ThreeDScene`), proving geometrically that unit lower-triangular $L$ only shears ($\det L = 1$) while $U$'s diagonal pivots supply all volume scaling ($\det A = \prod U_{ii}$), and collapsing $U_{33} \to 0$ into a rank-2 singular pancake ($\det = 0$).
3. **Act 3 — Block Determinants, Schur Complement & Matrix Determinant Lemma**: Performs color-coded block elimination on $\begin{bmatrix} A & B \\ C & D \end{bmatrix}$ to derive $\det(M) = \det(A)\det(D - CA^{-1}B)$ (powering MVN conditionals, Murphy §7.3.5) and the rank-1 Matrix Determinant Lemma $\det(A + \mathbf{u}\mathbf{v}^\top) = \det(A)(1 + \mathbf{v}^\top A^{-1}\mathbf{u})$.
4. **Act 4 — IEEE-754 Overflow/Underflow vs. `slogdet` & DAGMA**: Sweeps dimension $d \in [1, 1200]$ in `float64`, exposing `np.linalg.det` exploding to `inf` at $d = 1024$ (`2*I_d`) and collapsing to `0.0` at $d = 1075$ (`0.5*I_d`) while `np.linalg.slogdet` remains exact ($\pm d\ln 2$), powering MVN $-\frac{1}{2}\log|\Sigma|$ and DAGMA $-\log\det(sI - W \circ W) + d\log s$.

Canonical references: **MML §4.1** | **Murphy PML §7.3.2–7.3.5, §7.6.1** | **ILA Ch. 7** | **Kreyszig §7.6–7.7** | **B.S. Grewal Ch. 2**.

---

## The 4-Part Pedagogical Protocol

```
linear_algebra/sprint_09_determinants_lu_blocks/
├── README.md                          # Master companion guide (this document)
├── brief.md                           # Part 1: 6-section Geometric Consensus Brief
├── storyboard.md                      # Part 2: 4-Act Visual Storyboard & Choreography
├── scene_determinants_lu_blocks.py    # Part 3: Production ManimCE ThreeDScene Script
└── tweaks_prompts.md                  # Part 4: Parameter Tweaks & Stress-Test Prompts
```

---

## Scene Manifest & Architecture

```
scene_determinants_lu_blocks.py
├── BaseDeterminantsLUBlocksScene(ThreeDScene)  # Hybrid 2D/3D camera, fixed HUD pinning, dynamic NumPy helpers
├── Act1SignedAreaOrientation                   # 2D signed area, shear, scale+shear, reflection flip
├── Act2VolumeLUParallelepiped                  # 3D unit cube -> L shear -> LU scale -> rank-2 collapse
├── Act3BlockSchurLemma                         # Block elimination Schur complement & Matrix Det Lemma
├── Act4OverflowSlogdetDAGMA                    # float64 overflow/underflow vs slogdet & DAGMA/MVN
└── DeterminantsLUBlocksScene                   # Master 4-act scene (90-150s)
```

---

## CLI Render Commands

Run from repository root using `/home/uni-kernel/dev/math_cs/.venv/bin/manim`:

```bash
# 1. Interactive Preview (480p15)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pql linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py DeterminantsLUBlocksScene

# 2. Headless Preview (480p15)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py DeterminantsLUBlocksScene

# 3. Single-Act Previews (480p15)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py Act1SignedAreaOrientation
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py Act2VolumeLUParallelepiped
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py Act3BlockSchurLemma
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py Act4OverflowSlogdetDAGMA

# 4. Production 1080p60 (Interactive -pqh and Headless -qh)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pqh linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py DeterminantsLUBlocksScene
/home/uni-kernel/dev/math_cs/.venv/bin/manim -qh --media_dir /tmp/manim_s09 linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py DeterminantsLUBlocksScene
```

---

## Programmatic Verification

```bash
/home/uni-kernel/dev/math_cs/.venv/bin/pytest tests/test_sprint09_invariants.py -v
```
