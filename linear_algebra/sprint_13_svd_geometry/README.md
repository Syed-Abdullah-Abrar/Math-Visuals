# Sprint 13: SVD Geometry ($A = U \Sigma V^\top$) & Polar Decomposition ($A = Q P$)

## Overview & Curriculum Context

Sprint 13 delivers the geometric and spectral intuition for the **Singular Value Decomposition (SVD)** and **Polar Decomposition**, grounding concepts across:
- **Mathematics for Machine Learning (MML)**: §4.5 (Singular Value Decomposition, Theorem 4.22, Sphere-to-Ellipsoid geometry)
- **Probabilistic Machine Learning (Murphy PML)**: §7.5.1–7.5.2, §7.5.4 (SVD, Four Fundamental Subspaces, Polar Decomposition)
- **Immersive Linear Algebra (ILA)**: Ch. 9 (SVD Geometry & Ellipsoid Axes)
- **GATE DA PYQs**: Frobenius-singular identities, rank-1 singular values, $A^\top A$ / $A A^\top$ shared non-zero eigenvalues

---

## Directory Layout

```
linear_algebra/sprint_13_svd_geometry/
├── README.md               # Master companion guide (this file)
├── brief.md                # Part 1: 6-section Geometric Consensus Brief
├── storyboard.md           # Part 2: 4-Act Visual Storyboard & Choreography
├── scene_svd_geometry.py   # Part 3: Production ManimCE ThreeDScene Script
└── tweaks_prompts.md       # Part 4: Parameter Tweaks & Intuition Stress-Tests
```

---

## Scene Architecture

```
scene_svd_geometry.py
├── BaseSVDGeometryScene(ThreeDScene)       # Hybrid 2D/3D camera control, HUD pin/unpin, ghost grids
├── Act1UniversalSphereToEllipsoid          # EVD failure on defective/rectangular vs universal SVD
├── Act2ChoreographedWarp                   # ValueTracker-driven 3-step warp: V^T -> Sigma -> U
├── Act3SVDEVDBridgeAndSubspaces            # Color-coded A^T A, A A^T morph + 4 Fundamental Subspaces
├── Act4Collapse3DAndPolar                  # 3D R^3 -> R^2 collapse + Polar A = QP + Summary
└── SVDGeometryScene                        # Master combined 4-act production scene
```

---

## CLI Render Commands

```bash
# Low-quality preview (interactive -pql / headless -ql)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pql linear_algebra/sprint_13_svd_geometry/scene_svd_geometry.py SVDGeometryScene
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_13_svd_geometry/scene_svd_geometry.py SVDGeometryScene

# Individual act preview
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_13_svd_geometry/scene_svd_geometry.py Act1UniversalSphereToEllipsoid
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_13_svd_geometry/scene_svd_geometry.py Act2ChoreographedWarp
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_13_svd_geometry/scene_svd_geometry.py Act3SVDEVDBridgeAndSubspaces
/home/uni-kernel/dev/math_cs/.venv/bin/manim -ql linear_algebra/sprint_13_svd_geometry/scene_svd_geometry.py Act4Collapse3DAndPolar

# Production 1080p60 render (interactive -pqh / headless -qh)
/home/uni-kernel/dev/math_cs/.venv/bin/manim -pqh linear_algebra/sprint_13_svd_geometry/scene_svd_geometry.py SVDGeometryScene
/home/uni-kernel/dev/math_cs/.venv/bin/manim -qh --media_dir /tmp/manim_s13 linear_algebra/sprint_13_svd_geometry/scene_svd_geometry.py SVDGeometryScene
```

---

## Verification

```bash
/home/uni-kernel/dev/math_cs/.venv/bin/pytest tests/test_sprint13_invariants.py -v
```
