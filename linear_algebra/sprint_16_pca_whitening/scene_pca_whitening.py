"""
Sprint 16: Principal Component Analysis (PCA) & Whitening (ManimCE v0.18+)
Curriculum: Linear Algebra (Geometric Foundations & AI/Systems Invariants)
References: MML Ch. 10 (§10.1-10.6), Murphy PML §7.4.5, GATE DA PYQs

This production script implements the 4-act hybrid 2D/3D pedagogical narrative:
- Act 1: Dual Optimality (Max Variance == Min Reconstruction Error, Var + MSE == Tr(S))
- Act 2: 3D R^3 -> R^2 Subspace Projection & Scree Plot (ThreeDScene)
- Act 3: PCA Whitening vs. ZCA Whitening (Cov = I, ZCA Orientation & Frobenius Optimality)
- Act 4: Uncentered PCA Bug & d >> n Covariance Trap (d=10000, n=100 Gram Trick)

Render Commands:
    Preview Low-Res:   manim -pql linear_algebra/sprint_16_pca_whitening/scene_pca_whitening.py PCAWhiteningScene
    Headless Low-Res:  manim -ql linear_algebra/sprint_16_pca_whitening/scene_pca_whitening.py PCAWhiteningScene
    Production Hi-Res: manim -pqh linear_algebra/sprint_16_pca_whitening/scene_pca_whitening.py PCAWhiteningScene
    Headless Hi-Res:   manim -qh linear_algebra/sprint_16_pca_whitening/scene_pca_whitening.py PCAWhiteningScene
    Single Act Test:   manim -ql linear_algebra/sprint_16_pca_whitening/scene_pca_whitening.py Act1DualOptimality
"""

from __future__ import annotations

import math
import numpy as np
from manim import *

# -----------------------------------------------------------------------------
# Semantic Color Palette (ManimCE Contract)
# -----------------------------------------------------------------------------
I_HAT_COLOR = "#83C167"       # Green C    - Projected variance / q1 / ZCA / Gram trick
J_HAT_COLOR = "#FC6255"       # Red C      - q2 / uncentered bug / dxd blowup
K_HAT_COLOR = "#58C4DD"       # Blue C     - Data points / q2 in 3D / scree accents
VEC_COLOR = "#FFFF00"         # Yellow     - Rotating direction u(theta) / Tr(S) total
SUBSPACE_COLOR = "#29ABCA"    # Teal       - Subspace span / 2D plane
ERROR_COLOR = "#FF862F"       # Orange     - Drop-lines / MSE / q3
AREA_COLOR = "#9A72AC"        # Purple     - Covariance ellipse / PCA whitening

BG_COLOR = "#1C1C24"
PANEL_BORDER = "#414868"
TEXT_COLOR = "#ECEFF4"
MUTED_TEXT = "#7AA2F7"

# -----------------------------------------------------------------------------
# Module-Level NumPy Constants & Exact Solvers (Zero Hardcoded Decimals)
# -----------------------------------------------------------------------------
N_ACT1 = 60
SEED_ACT1 = 1601
TILT_DEG_ACT1 = 32.0
SCALES_ACT1 = np.array([1.35, 0.48], dtype=float)

_RNG1 = np.random.default_rng(SEED_ACT1)
_Z1 = _RNG1.normal(size=(N_ACT1, 2))
_Z1 -= _Z1.mean(axis=0)
_TH_TILT = math.radians(TILT_DEG_ACT1)
_R_TILT = np.array([[math.cos(_TH_TILT), -math.sin(_TH_TILT)], [math.sin(_TH_TILT), math.cos(_TH_TILT)]])
X1_CENT = _Z1 @ np.diag(SCALES_ACT1) @ _R_TILT.T
X1_CENT -= X1_CENT.mean(axis=0)

S1_COV = (X1_CENT.T @ X1_CENT) / float(N_ACT1)
_EV1, _Q1 = np.linalg.eigh(S1_COV)
_ORD1 = np.argsort(_EV1)[::-1]
EVALS_1 = _EV1[_ORD1]
EVECS_1 = _Q1[:, _ORD1]
if EVECS_1[0, 0] < 0.0:
    EVECS_1[:, 0] *= -1.0
if np.linalg.det(EVECS_1) < 0.0:
    EVECS_1[:, 1] *= -1.0
TR_S1 = float(np.trace(S1_COV))
THETA_OPT_1 = math.atan2(float(EVECS_1[1, 0]), float(EVECS_1[0, 0]))
IDX_REF_1 = int(np.argmax(np.linalg.norm(X1_CENT, axis=1)))

# Act 2: 3D Ellipsoid Cloud (N = 20 lean Dot3D cloud for crisp fast 1080p60 render)
N_ACT2 = 20
SEED_ACT2 = 1602
SCALES_ACT2_3D = np.array([1.45, 0.85, 0.22], dtype=float)
_RNG2 = np.random.default_rng(SEED_ACT2)
_Z3 = _RNG2.normal(size=(N_ACT2, 3))
_Z3 -= _Z3.mean(axis=0)
_Q3_SEED, _ = np.linalg.qr(np.array([[1.0, 0.5, -0.3], [0.4, 1.0, 0.6], [-0.2, 0.4, 1.0]]))
X3_CENT = _Z3 @ np.diag(SCALES_ACT2_3D) @ _Q3_SEED.T
X3_CENT -= X3_CENT.mean(axis=0)
S3_COV = (X3_CENT.T @ X3_CENT) / float(N_ACT2)
_EV3, _Q3 = np.linalg.eigh(S3_COV)
_ORD3 = np.argsort(_EV3)[::-1]
EVALS_3 = _EV3[_ORD3]
EVECS_3 = _Q3[:, _ORD3]
EVR_3_2D = float((EVALS_3[0] + EVALS_3[1]) / np.sum(EVALS_3))
X3_PROJ_2D = (X3_CENT @ EVECS_3[:, :2]) @ EVECS_3[:, :2].T

# Act 3: PCA vs ZCA Whitening Matrices
W_PCA_1 = np.diag(EVALS_1 ** -0.5) @ EVECS_1.T
W_ZCA_1 = EVECS_1 @ np.diag(EVALS_1 ** -0.5) @ EVECS_1.T
X1_PCA = X1_CENT @ W_PCA_1.T
X1_ZCA = X1_CENT @ W_ZCA_1.T
FROB_PCA = float(np.linalg.norm(X1_PCA - X1_CENT))
FROB_ZCA = float(np.linalg.norm(X1_ZCA - X1_CENT))

# Act 4: Uncentered PCA Bug & High-Dim Gram Trap
MEAN_OFFSET_ACT4 = np.array([1.8, 1.4], dtype=float)
_RNG4 = np.random.default_rng(1604)
_Z4 = _RNG4.normal(size=(50, 2)) @ np.diag([1.15, 0.25])
_Z4 -= _Z4.mean(axis=0)
_R45 = np.array([[-1.0, -1.0], [1.0, -1.0]], dtype=float) / math.sqrt(2.0)
X4_CENT = _Z4 @ _R45.T
X4_CENT -= X4_CENT.mean(axis=0)
X4_RAW = X4_CENT + MEAN_OFFSET_ACT4
_, _, _VT4_RAW = np.linalg.svd(X4_RAW, full_matrices=False)
_, _, _VT4_CEN = np.linalg.svd(X4_CENT, full_matrices=False)
V1_RAW_4 = _VT4_RAW[0] if np.dot(_VT4_RAW[0], MEAN_OFFSET_ACT4) >= 0 else -_VT4_RAW[0]
V1_CEN_4 = _VT4_CEN[0] if _VT4_CEN[0, 0] <= 0 else -_VT4_CEN[0]

D_HIGH = 10000
N_HIGH = 100


def pca_gram_trick(X_centered: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute top-k PCA eigenvalues and d-dim eigenvectors via n x n Gram matrix."""
    n = X_centered.shape[0]
    G = (X_centered @ X_centered.T) / float(n)
    evals, U = np.linalg.eigh(G)
    idx = np.argsort(evals)[::-1][:k]
    evals_k = np.maximum(evals[idx], 1e-15)
    U_k = U[:, idx]
    V_k = (X_centered.T @ U_k) / np.sqrt(float(n) * evals_k)
    return evals_k, V_k


# -----------------------------------------------------------------------------
# HUD Panel & Geometry Helpers
# -----------------------------------------------------------------------------
def make_hud_panel(
    content: Mobject,
    buff: float = 0.2,
    fill_color: str = BLACK,
    fill_opacity: float = 0.88,
    stroke_color: str = PANEL_BORDER,
    stroke_width: float = 1.4,
    corner_radius: float = 0.1,
) -> VGroup:
    """Wrap HUD content in a dark rounded container."""
    bg = RoundedRectangle(
        corner_radius=corner_radius,
        width=content.width + 2.0 * buff,
        height=content.height + 2.0 * buff,
        fill_color=fill_color,
        fill_opacity=fill_opacity,
        stroke_color=stroke_color,
        stroke_width=stroke_width,
    )
    bg.move_to(content.get_center())
    panel = VGroup(bg, content)
    panel.set_z_index(10)
    content.set_z_index(11)
    return panel


def safe_right_angle(
    p_origin: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    length: float = 0.18,
    color: str = SUBSPACE_COLOR,
    stroke_width: float = 2.0,
) -> VMobject:
    """Guarded RightAngle marker preventing degenerate/collinear crashes."""
    d1 = p1[:2] - p_origin[:2]
    d2 = p2[:2] - p_origin[:2]
    n1 = float(np.linalg.norm(d1))
    n2 = float(np.linalg.norm(d2))
    if n1 < 1e-4 or n2 < 1e-4:
        return VMobject()
    u1 = d1 / n1
    u2 = d2 / n2
    if abs(float(np.dot(u1, u2))) > 1e-2:
        return VMobject()
    l1 = Line(p_origin, p_origin + np.array([u1[0], u1[1], 0.0]))
    l2 = Line(p_origin, p_origin + np.array([u2[0], u2[1], 0.0]))
    return RightAngle(l1, l2, length=length, quadrant=(1, 1), color=color, stroke_width=stroke_width)


# -----------------------------------------------------------------------------
# Base Hybrid 2D/3D Scene & Modular Acts
# -----------------------------------------------------------------------------
class BasePCAWhiteningScene(ThreeDScene):
    """Base ThreeDScene enforcing flat 2D camera in Acts 1/3/4 and 3D in Act 2."""

    def setup(self):
        super().setup()
        self.camera.background_color = BG_COLOR
        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)

    def _pin_hud(self, *mobs: Mobject):
        self.add_fixed_in_frame_mobjects(*mobs)

    def _unpin_hud(self, *mobs: Mobject):
        self.remove_fixed_in_frame_mobjects(*mobs)

    def _ghost_plane(
        self,
        x_range: list[float],
        y_range: list[float],
        x_len: float,
        y_len: float,
        center: np.ndarray,
    ) -> NumberPlane:
        return NumberPlane(
            x_range=x_range,
            y_range=y_range,
            x_length=x_len,
            y_length=y_len,
            background_line_style={"stroke_color": TEAL_E, "stroke_width": 0.9, "stroke_opacity": 0.22},
            faded_line_style={"stroke_color": TEAL_E, "stroke_width": 0.5, "stroke_opacity": 0.12},
            axis_config={"color": GREY_B, "stroke_width": 1.3, "include_numbers": True, "font_size": 12},
        ).move_to(center)

    # -------------------------------------------------------------------------
    # Act 1: Dual Optimality (Max Variance == Min Reconstruction Error)
    # -------------------------------------------------------------------------
    def run_act1(self):
        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)

        title_txt = VGroup(
            Text("Act 1: PCA Dual Optimality", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("Max Projected Variance == Min Reconstruction MSE", font_size=13, color=MUTED_TEXT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        ul_panel = make_hud_panel(title_txt).to_corner(UL, buff=0.2)

        ur_eq = MathTex(
            r"\operatorname{Var}(\mathbf{u}) + \operatorname{MSE}(\mathbf{u}) = \operatorname{Tr}(\mathbf{S})",
            substrings_to_isolate=[r"\operatorname{Var}(\mathbf{u})", r"\operatorname{MSE}(\mathbf{u})", r"\operatorname{Tr}(\mathbf{S})"],
            font_size=18,
            color=TEXT_COLOR,
        )
        ur_eq.set_color_by_tex(r"\operatorname{Var}(\mathbf{u})", I_HAT_COLOR)
        ur_eq.set_color_by_tex(r"\operatorname{MSE}(\mathbf{u})", ERROR_COLOR)
        ur_eq.set_color_by_tex(r"\operatorname{Tr}(\mathbf{S})", VEC_COLOR)
        ur_panel = make_hud_panel(ur_eq).to_corner(UR, buff=0.2)

        plane = self._ghost_plane([-3, 3, 1], [-3, 3, 1], 5.0, 5.0, LEFT * 3.1 + DOWN * 0.1)
        dots = VGroup(*[
            Dot(plane.c2p(float(x[0]), float(x[1])), radius=0.045, color=K_HAT_COLOR).set_z_index(4)
            for x in X1_CENT
        ])

        theta_tracker = ValueTracker(0.0)
        x_drop_subset = X1_CENT[::3]  # 20 representative points for fast crisp drop-lines
        x_ref = X1_CENT[IDX_REF_1]

        def _u_vec() -> np.ndarray:
            th = float(theta_tracker.get_value())
            return np.array([math.cos(th), math.sin(th)], dtype=float)

        proj_line = always_redraw(lambda: (
            lambda u: Line(
                plane.c2p(-2.85 * float(u[0]), -2.85 * float(u[1])),
                plane.c2p(2.85 * float(u[0]), 2.85 * float(u[1])),
                color=SUBSPACE_COLOR,
                stroke_width=2.6,
            ).set_z_index(3)
        )(_u_vec()))

        u_arrow = always_redraw(lambda: (
            lambda u: Arrow(
                plane.c2p(0, 0),
                plane.c2p(1.4 * float(u[0]), 1.4 * float(u[1])),
                buff=0,
                color=VEC_COLOR,
                stroke_width=3.8,
                max_tip_length_to_length_ratio=0.18,
            ).set_z_index(7)
        )(_u_vec()))

        drop_lines = always_redraw(lambda: (
            lambda u: VGroup(*[
                Line(
                    plane.c2p(float(p[0]), float(p[1])),
                    plane.c2p(float(np.dot(p, u) * u[0]), float(np.dot(p, u) * u[1])),
                    color=ERROR_COLOR,
                    stroke_width=1.5,
                    stroke_opacity=0.78,
                )
                for p in x_drop_subset
            ]).set_z_index(3)
        )(_u_vec()))

        ra_marker = always_redraw(lambda: (
            lambda u: (
                lambda proj: safe_right_angle(
                    plane.c2p(float(proj[0]), float(proj[1])),
                    plane.c2p(0, 0),
                    plane.c2p(float(x_ref[0]), float(x_ref[1])),
                    length=0.18,
                    color=VEC_COLOR,
                ).set_z_index(8)
            )(np.dot(x_ref, u) * u)
        )(_u_vec()))

        # Right-side Synchronized Energy Conservation Bars (Fixed in frame)
        bar_base = RIGHT * 1.1 + UP * 0.45
        bar_scale = 2.6 / TR_S1
        bar_header = Text("Pythagorean Variance Conservation", font_size=16, color=TEXT_COLOR, weight=BOLD).move_to(RIGHT * 3.2 + UP * 1.75)

        lbl_var = Text("Var(u) =", font_size=15, color=I_HAT_COLOR).move_to(bar_base + LEFT * 0.25 + UP * 0.55, aligned_edge=LEFT)
        lbl_mse = Text("MSE(u) =", font_size=15, color=ERROR_COLOR).move_to(bar_base + LEFT * 0.25 + DOWN * 0.20, aligned_edge=LEFT)
        lbl_sum = Text("Var + MSE =", font_size=15, color=VEC_COLOR).move_to(bar_base + LEFT * 0.25 + DOWN * 0.95, aligned_edge=LEFT)

        num_var = DecimalNumber(0.0, num_decimal_places=3, font_size=16, color=I_HAT_COLOR).next_to(lbl_var, RIGHT, buff=0.12)
        num_mse = DecimalNumber(0.0, num_decimal_places=3, font_size=16, color=ERROR_COLOR).next_to(lbl_mse, RIGHT, buff=0.12)
        num_sum = DecimalNumber(TR_S1, num_decimal_places=3, font_size=16, color=VEC_COLOR).next_to(lbl_sum, RIGHT, buff=0.12)

        def _stats():
            u = _u_vec()
            var_u = float(u @ S1_COV @ u)
            mse_u = max(0.0, TR_S1 - var_u)
            return var_u, mse_u

        bar_var = always_redraw(lambda: (
            lambda v: Rectangle(
                width=max(0.04, v * bar_scale),
                height=0.28,
                fill_color=I_HAT_COLOR,
                fill_opacity=0.88,
                stroke_width=0,
            ).move_to(bar_base + UP * 0.22 + RIGHT * (max(0.04, v * bar_scale) / 2.0))
        )(_stats()[0]))

        bar_mse = always_redraw(lambda: (
            lambda m: Rectangle(
                width=max(0.04, m * bar_scale),
                height=0.28,
                fill_color=ERROR_COLOR,
                fill_opacity=0.88,
                stroke_width=0,
            ).move_to(bar_base + DOWN * 0.53 + RIGHT * (max(0.04, m * bar_scale) / 2.0))
        )(_stats()[1]))

        bar_sum = always_redraw(lambda: (
            lambda v, m: VGroup(
                Rectangle(
                    width=max(0.04, v * bar_scale),
                    height=0.28,
                    fill_color=I_HAT_COLOR,
                    fill_opacity=0.88,
                    stroke_width=0,
                ).move_to(bar_base + DOWN * 1.28 + RIGHT * (max(0.04, v * bar_scale) / 2.0)),
                Rectangle(
                    width=max(0.04, m * bar_scale),
                    height=0.28,
                    fill_color=ERROR_COLOR,
                    fill_opacity=0.88,
                    stroke_width=0,
                ).move_to(bar_base + DOWN * 1.28 + RIGHT * (v * bar_scale + max(0.04, m * bar_scale) / 2.0)),
            )
        )(*_stats()))

        dr_txt_1 = Text("u(theta) angle =", font_size=14, color=TEXT_COLOR)
        dr_num_deg = DecimalNumber(0.0, num_decimal_places=1, font_size=15, color=VEC_COLOR)
        dr_sub = Text("Optimizes both at q_1!", font_size=13, color=I_HAT_COLOR)
        dr_grid = VGroup(
            VGroup(dr_txt_1, dr_num_deg).arrange(RIGHT, buff=0.10),
            dr_sub,
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        dr_panel = make_hud_panel(dr_grid).to_corner(DR, buff=0.2)

        def _update_act1_nums(_mob):
            v, m = _stats()
            num_var.set_value(v).set_z_index(12)
            num_mse.set_value(m).set_z_index(12)
            num_sum.set_value(v + m).set_z_index(12)
            dr_num_deg.set_value(math.degrees(float(theta_tracker.get_value()))).set_z_index(12)

        num_var.add_updater(_update_act1_nums)
        _update_act1_nums(num_var)

        hud_group = (
            ul_panel, ur_panel, dr_panel, bar_header,
            lbl_var, lbl_mse, lbl_sum, num_var, num_mse, num_sum,
            bar_var, bar_mse, bar_sum,
        )
        self._pin_hud(*hud_group)

        self.play(
            FadeIn(ul_panel), FadeIn(ur_panel), FadeIn(dr_panel),
            Create(plane), FadeIn(dots),
            FadeIn(proj_line), FadeIn(u_arrow), FadeIn(drop_lines), FadeIn(ra_marker),
            FadeIn(bar_header), FadeIn(lbl_var), FadeIn(lbl_mse), FadeIn(lbl_sum),
            FadeIn(num_var), FadeIn(num_mse), FadeIn(num_sum),
            FadeIn(bar_var), FadeIn(bar_mse), FadeIn(bar_sum),
            run_time=1.5,
        )
        self.wait(3.5)

        # Sweep theta 0 -> PI
        self.play(theta_tracker.animate.set_value(math.pi), run_time=6.0, rate_func=linear)
        self.wait(3.0)
        # Lock onto optimal eigenvector q_1
        target_th = THETA_OPT_1 if THETA_OPT_1 >= 0.0 else THETA_OPT_1 + math.pi
        self.play(theta_tracker.animate.set_value(target_th), run_time=2.5, rate_func=smooth)
        self.wait(8.0)

        for mob in (proj_line, u_arrow, drop_lines, ra_marker, bar_var, bar_mse, bar_sum, num_var):
            mob.clear_updaters()

        self.play(
            FadeOut(plane), FadeOut(dots), FadeOut(proj_line), FadeOut(u_arrow), FadeOut(drop_lines), FadeOut(ra_marker),
            *[FadeOut(m) for m in hud_group],
            run_time=0.9,
        )
        self._unpin_hud(*hud_group)

    # -------------------------------------------------------------------------
    # Act 2: 3D R^3 -> R^2 Projection & Scree Plot
    # -------------------------------------------------------------------------
    def run_act2(self):
        title_txt = VGroup(
            Text("Act 2: 3D Projection & Scree Plot", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("Flattened ellipsoid R^3 -> span(q_1, q_2)", font_size=13, color=MUTED_TEXT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        ul_panel = make_hud_panel(title_txt).to_corner(UL, buff=0.2)

        # Fixed-in-frame Scree Plot on Right
        axes_scree = Axes(
            x_range=[0, 4, 1],
            y_range=[0.0, 2.6, 1.0],
            x_length=3.6,
            y_length=2.2,
            axis_config={"color": GREY_B, "stroke_width": 1.3, "include_numbers": True, "font_size": 12},
            tips=False,
        )
        scree_bars = VGroup()
        bar_cols = [I_HAT_COLOR, K_HAT_COLOR, ERROR_COLOR]
        for idx, lam_val in enumerate(EVALS_3):
            h = max(0.04, float(axes_scree.c2p(idx + 1, float(lam_val))[1] - axes_scree.c2p(idx + 1, 0.0)[1]))
            rect = Rectangle(
                width=0.48,
                height=h,
                fill_color=bar_cols[idx],
                fill_opacity=0.88,
                stroke_width=0.8,
                stroke_color=WHITE,
            ).move_to(axes_scree.c2p(idx + 1, 0.0) + UP * (h / 2.0))
            lbl = MathTex(rf"\lambda_{idx+1}", font_size=15, color=bar_cols[idx]).next_to(rect, UP, buff=0.06)
            scree_bars.add(VGroup(rect, lbl))
        scree_title = Text("Scree Eigenvalues", font_size=14, color=TEXT_COLOR, weight=BOLD).next_to(axes_scree, UP, buff=0.10)
        scree_group = VGroup(scree_title, axes_scree, scree_bars)
        scree_panel = make_hud_panel(scree_group, buff=0.18).to_corner(UR, buff=0.2)

        evr_txt = VGroup(
            Text(f"EVR(k=2) = (lam1+lam2)/Tr(S) = {100.0 * EVR_3_2D:.1f}%", font_size=14, color=I_HAT_COLOR, weight=BOLD),
            Text(f"Discarded lam_3 = {float(EVALS_3[2]):.3f} ({100.0 * float(EVALS_3[2]) / float(np.sum(EVALS_3)):.1f}%)", font_size=13, color=ERROR_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        dr_panel = make_hud_panel(evr_txt).to_corner(DR, buff=0.2)

        self._pin_hud(ul_panel, scree_panel, dr_panel)

        # Tilt camera into 3D
        self.move_camera(phi=65 * DEGREES, theta=-45 * DEGREES, run_time=1.5)

        axes_3d = ThreeDAxes(
            x_range=[-2, 2, 1],
            y_range=[-2, 2, 1],
            z_range=[-1.5, 1.5, 1],
            x_length=4.4,
            y_length=4.4,
            z_length=3.0,
            axis_config={"color": GREY_C, "stroke_width": 1.4, "include_ticks": False},
        ).shift(LEFT * 1.4)

        origin_3d = axes_3d.c2p(0, 0, 0)
        q1_end = axes_3d.c2p(*(1.8 * EVECS_3[:, 0]))
        q2_end = axes_3d.c2p(*(1.3 * EVECS_3[:, 1]))
        q3_end = axes_3d.c2p(*(0.8 * EVECS_3[:, 2]))

        arr_q1 = VGroup(
            Line(origin_3d, q1_end, color=I_HAT_COLOR, stroke_width=4.0),
            Dot3D(q1_end, radius=0.07, color=I_HAT_COLOR, resolution=(6, 6)),
        )
        arr_q2 = VGroup(
            Line(origin_3d, q2_end, color=K_HAT_COLOR, stroke_width=4.0),
            Dot3D(q2_end, radius=0.07, color=K_HAT_COLOR, resolution=(6, 6)),
        )
        arr_q3 = VGroup(
            Line(origin_3d, q3_end, color=ERROR_COLOR, stroke_width=4.0),
            Dot3D(q3_end, radius=0.07, color=ERROR_COLOR, resolution=(6, 6)),
        )

        # Lean Surface(resolution=(14, 14)) for span(q1, q2)
        plane_surf = Surface(
            lambda u, v: axes_3d.c2p(*(u * EVECS_3[:, 0] + v * EVECS_3[:, 1])),
            u_range=[-2.3, 2.3],
            v_range=[-1.9, 1.9],
            resolution=(14, 14),
            fill_color=SUBSPACE_COLOR,
            fill_opacity=0.22,
            stroke_color=SUBSPACE_COLOR,
            stroke_width=0.6,
        )

        # Lean Dot3D(resolution=(6, 6)) cloud
        dots_3d = VGroup(*[
            Dot3D(axes_3d.c2p(float(p[0]), float(p[1]), float(p[2])), radius=0.06, color=VEC_COLOR, resolution=(6, 6))
            for p in X3_CENT
        ])
        dots_proj = VGroup(*[
            Dot3D(axes_3d.c2p(float(p[0]), float(p[1]), float(p[2])), radius=0.06, color=I_HAT_COLOR, resolution=(6, 6))
            for p in X3_PROJ_2D
        ])
        drops_3d = VGroup(*[
            Line(
                axes_3d.c2p(float(p[0]), float(p[1]), float(p[2])),
                axes_3d.c2p(float(q[0]), float(q[1]), float(q[2])),
                color=ERROR_COLOR,
                stroke_width=1.6,
            )
            for p, q in zip(X3_CENT, X3_PROJ_2D)
        ])

        self.play(
            FadeIn(ul_panel), FadeIn(scree_panel), FadeIn(dr_panel),
            Create(axes_3d), FadeIn(dots_3d),
            FadeIn(arr_q1), FadeIn(arr_q2), FadeIn(arr_q3),
            run_time=1.4,
        )
        self.wait(4.0)
        self.play(Create(plane_surf), FadeIn(drops_3d), run_time=1.2)
        self.play(Transform(dots_3d, dots_proj), run_time=1.8)
        self.wait(9.5)

        # Clean teardown of 3D objects & return flat
        self.play(
            FadeOut(axes_3d), FadeOut(dots_3d), FadeOut(drops_3d),
            FadeOut(plane_surf), FadeOut(arr_q1), FadeOut(arr_q2), FadeOut(arr_q3),
            FadeOut(ul_panel), FadeOut(scree_panel), FadeOut(dr_panel),
            run_time=0.9,
        )
        self._unpin_hud(ul_panel, scree_panel, dr_panel)
        self.move_camera(phi=0 * DEGREES, theta=-90 * DEGREES, run_time=1.2)

    # -------------------------------------------------------------------------
    # Act 3: PCA Whitening vs. ZCA Whitening
    # -------------------------------------------------------------------------
    def run_act3(self):
        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)

        title_txt = VGroup(
            Text("Act 3: PCA vs. ZCA Whitening", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("Both achieve Cov = I_2; ZCA preserves orientation", font_size=13, color=MUTED_TEXT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        ul_panel = make_hud_panel(title_txt).to_corner(UL, buff=0.2)

        # Color-coded algebraic morph in UR
        eq_cov = MathTex(
            r"\mathbf{S} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^\top",
            substrings_to_isolate=[r"\mathbf{S}", r"\mathbf{Q}", r"\boldsymbol{\Lambda}"],
            font_size=19,
            color=TEXT_COLOR,
        )
        eq_cov.set_color_by_tex(r"\mathbf{S}", AREA_COLOR)
        eq_cov.set_color_by_tex(r"\mathbf{Q}", K_HAT_COLOR)
        eq_cov.set_color_by_tex(r"\boldsymbol{\Lambda}", VEC_COLOR)
        ur_panel_1 = make_hud_panel(eq_cov).to_corner(UR, buff=0.2)

        eq_white = MathTex(
            r"\mathbf{W}_{\text{PCA}} = \boldsymbol{\Lambda}^{-1/2}\mathbf{Q}^\top, \quad"
            r"\mathbf{W}_{\text{ZCA}} = \mathbf{Q}\boldsymbol{\Lambda}^{-1/2}\mathbf{Q}^\top",
            substrings_to_isolate=[r"\mathbf{W}_{\text{PCA}}", r"\mathbf{W}_{\text{ZCA}}", r"\mathbf{Q}", r"\boldsymbol{\Lambda}^{-1/2}"],
            font_size=16,
            color=TEXT_COLOR,
        )
        eq_white.set_color_by_tex(r"\mathbf{W}_{\text{PCA}}", AREA_COLOR)
        eq_white.set_color_by_tex(r"\mathbf{W}_{\text{ZCA}}", I_HAT_COLOR)
        eq_white.set_color_by_tex(r"\mathbf{Q}", K_HAT_COLOR)
        eq_white.set_color_by_tex(r"\boldsymbol{\Lambda}^{-1/2}", VEC_COLOR)
        ur_panel_2 = make_hud_panel(eq_white).to_corner(UR, buff=0.2)

        plane_l = self._ghost_plane([-3, 3, 1], [-3, 3, 1], 4.3, 4.3, LEFT * 3.1 + DOWN * 0.15)
        plane_r = self._ghost_plane([-3, 3, 1], [-3, 3, 1], 4.3, 4.3, RIGHT * 3.1 + DOWN * 0.15)
        lbl_l = Text("PCA Whitening: Lambda^(-1/2) Q^T", font_size=14, color=AREA_COLOR, weight=BOLD).next_to(plane_l, UP, buff=0.10)
        lbl_r = Text("ZCA Whitening: Q Lambda^(-1/2) Q^T", font_size=14, color=I_HAT_COLOR, weight=BOLD).next_to(plane_r, UP, buff=0.10)

        # Ghost unit circles (Cov = I_2 target)
        r_unit_l = float(np.linalg.norm(plane_l.c2p(1, 0) - plane_l.c2p(0, 0)))
        r_unit_r = float(np.linalg.norm(plane_r.c2p(1, 0) - plane_r.c2p(0, 0)))
        ghost_c_l = DashedVMobject(Circle(radius=r_unit_l, color=GREY_B, stroke_width=1.6).move_to(plane_l.c2p(0, 0)), num_dashes=32)
        ghost_c_r = DashedVMobject(Circle(radius=r_unit_r, color=GREY_B, stroke_width=1.6).move_to(plane_r.c2p(0, 0)), num_dashes=32)

        t_w = ValueTracker(0.0)
        q1_vec = EVECS_1[:, 0] * math.sqrt(float(EVALS_1[0]))
        q2_vec = EVECS_1[:, 1] * math.sqrt(float(EVALS_1[1]))

        def _mat_l() -> np.ndarray:
            t = float(t_w.get_value())
            return (1.0 - t) * np.eye(2) + t * W_PCA_1

        def _mat_r() -> np.ndarray:
            t = float(t_w.get_value())
            return (1.0 - t) * np.eye(2) + t * W_ZCA_1

        x_cloud_act3 = X1_CENT[::2]
        dots_l = always_redraw(lambda: (
            lambda M: VGroup(*[
                Dot(plane_l.c2p(float(p[0]), float(p[1])), radius=0.045, color=K_HAT_COLOR)
                for p in (x_cloud_act3 @ M.T)
            ])
        )(_mat_l()))

        dots_r = always_redraw(lambda: (
            lambda M: VGroup(*[
                Dot(plane_r.c2p(float(p[0]), float(p[1])), radius=0.045, color=K_HAT_COLOR)
                for p in (x_cloud_act3 @ M.T)
            ])
        )(_mat_r()))

        ell_l = always_redraw(lambda: (
            lambda M: ParametricFunction(
                lambda s: plane_l.c2p(*(M @ (math.cos(s) * q1_vec + math.sin(s) * q2_vec))),
                t_range=[0.0, TAU],
                color=AREA_COLOR,
                stroke_width=2.6,
            )
        )(_mat_l()))

        ell_r = always_redraw(lambda: (
            lambda M: ParametricFunction(
                lambda s: plane_r.c2p(*(M @ (math.cos(s) * q1_vec + math.sin(s) * q2_vec))),
                t_range=[0.0, TAU],
                color=I_HAT_COLOR,
                stroke_width=2.6,
            )
        )(_mat_r()))

        basis_l = always_redraw(lambda: (
            lambda M: VGroup(
                Arrow(plane_l.c2p(0, 0), plane_l.c2p(*(M @ q1_vec)), buff=0, color=I_HAT_COLOR, stroke_width=3.2, max_tip_length_to_length_ratio=0.2),
                Arrow(plane_l.c2p(0, 0), plane_l.c2p(*(M @ q2_vec)), buff=0, color=J_HAT_COLOR, stroke_width=3.2, max_tip_length_to_length_ratio=0.2),
            )
        )(_mat_l()))

        basis_r = always_redraw(lambda: (
            lambda M: VGroup(
                Arrow(plane_r.c2p(0, 0), plane_r.c2p(*(M @ q1_vec)), buff=0, color=I_HAT_COLOR, stroke_width=3.2, max_tip_length_to_length_ratio=0.2),
                Arrow(plane_r.c2p(0, 0), plane_r.c2p(*(M @ q2_vec)), buff=0, color=J_HAT_COLOR, stroke_width=3.2, max_tip_length_to_length_ratio=0.2),
            )
        )(_mat_r()))

        dl_panel = make_hud_panel(
            Text(f"PCA Distortion ||W X - X||_F = {FROB_PCA:.2f} (rotated)", font_size=13, color=AREA_COLOR)
        ).to_corner(DL, buff=0.2)
        dr_panel = make_hud_panel(
            Text(f"ZCA Distortion ||W X - X||_F = {FROB_ZCA:.2f} (minimal!)", font_size=13, color=I_HAT_COLOR)
        ).to_corner(DR, buff=0.2)

        hud_init = (ul_panel, ur_panel_1, lbl_l, lbl_r, dl_panel, dr_panel)
        self._pin_hud(*hud_init)

        self.play(
            FadeIn(ul_panel), FadeIn(ur_panel_1),
            Create(plane_l), Create(plane_r), FadeIn(lbl_l), FadeIn(lbl_r),
            Create(ghost_c_l), Create(ghost_c_r),
            FadeIn(dots_l), FadeIn(dots_r), FadeIn(ell_l), FadeIn(ell_r),
            FadeIn(basis_l), FadeIn(basis_r),
            run_time=1.4,
        )
        self.wait(3.5)

        # Morph equations + deform both clouds simultaneously into unit circles
        self._pin_hud(ur_panel_2)
        self.play(
            t_w.animate.set_value(1.0),
            ReplacementTransform(ur_panel_1, ur_panel_2),
            run_time=4.5,
            rate_func=smooth,
        )
        self._unpin_hud(ur_panel_1)
        self.play(FadeIn(dl_panel), FadeIn(dr_panel), run_time=0.9)
        self.wait(8.5)

        for mob in (dots_l, dots_r, ell_l, ell_r, basis_l, basis_r):
            mob.clear_updaters()

        self.play(
            FadeOut(plane_l), FadeOut(plane_r), FadeOut(ghost_c_l), FadeOut(ghost_c_r),
            FadeOut(dots_l), FadeOut(dots_r), FadeOut(ell_l), FadeOut(ell_r),
            FadeOut(basis_l), FadeOut(basis_r),
            FadeOut(ul_panel), FadeOut(ur_panel_2), FadeOut(lbl_l), FadeOut(lbl_r),
            FadeOut(dl_panel), FadeOut(dr_panel),
            run_time=0.9,
        )
        self._unpin_hud(ul_panel, ur_panel_2, lbl_l, lbl_r, dl_panel, dr_panel)

    # -------------------------------------------------------------------------
    # Act 4: Uncentered PCA Bug & d >> n Covariance Trap
    # -------------------------------------------------------------------------
    def run_act4(self):
        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)

        title_txt = VGroup(
            Text("Act 4: Uncentered Bug & d >> n Trap", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("Mean-centering & Thin SVD / Gram matrix rescue", font_size=13, color=MUTED_TEXT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        ul_panel = make_hud_panel(title_txt).to_corner(UL, buff=0.2)

        ur_eq = MathTex(
            r"\mathbf{v}_i = \frac{1}{\sqrt{n \lambda_i}} \mathbf{X}_c^\top \mathbf{u}_i, \quad \lambda_i = \frac{\sigma_i^2}{n}",
            substrings_to_isolate=[r"\mathbf{v}_i", r"\mathbf{X}_c^\top", r"\mathbf{u}_i", r"\lambda_i"],
            font_size=18,
            color=TEXT_COLOR,
        )
        ur_eq.set_color_by_tex(r"\mathbf{v}_i", I_HAT_COLOR)
        ur_eq.set_color_by_tex(r"\mathbf{X}_c^\top", SUBSPACE_COLOR)
        ur_eq.set_color_by_tex(r"\mathbf{u}_i", VEC_COLOR)
        ur_eq.set_color_by_tex(r"\lambda_i", AREA_COLOR)
        ur_panel = make_hud_panel(ur_eq).to_corner(UR, buff=0.2)

        plane = self._ghost_plane([-2.0, 3.5, 1], [-2.0, 3.5, 1], 4.8, 4.8, LEFT * 2.8 + DOWN * 0.15)
        dots_raw = VGroup(*[
            Dot(plane.c2p(float(p[0]), float(p[1])), radius=0.045, color=K_HAT_COLOR)
            for p in X4_RAW
        ])
        dots_cen = VGroup(*[
            Dot(plane.c2p(float(p[0]), float(p[1])), radius=0.045, color=K_HAT_COLOR)
            for p in X4_CENT
        ])

        arr_raw = Arrow(
            plane.c2p(0, 0),
            plane.c2p(*(2.3 * V1_RAW_4)),
            buff=0,
            color=J_HAT_COLOR,
            stroke_width=3.8,
            max_tip_length_to_length_ratio=0.18,
        )
        lbl_raw = Text("Uncentered v_1 (points to mean!)", font_size=13, color=J_HAT_COLOR, weight=BOLD).next_to(arr_raw.get_end(), UP, buff=0.08)

        arr_cen = Arrow(
            plane.c2p(0, 0),
            plane.c2p(*(2.1 * V1_CEN_4)),
            buff=0,
            color=I_HAT_COLOR,
            stroke_width=3.8,
            max_tip_length_to_length_ratio=0.18,
        )
        lbl_cen = Text("Centered PCA q_1 (true spread!)", font_size=13, color=I_HAT_COLOR, weight=BOLD).next_to(arr_cen.get_end(), UP, buff=0.12)

        # Right-hand d=10000, n=100 Covariance Trap Comparison Card
        trap_card = VGroup(
            Text("High-Dim Trap: d = 10,000,  n = 100", font_size=16, color=VEC_COLOR, weight=BOLD),
            Text("Naive Cov  S = (1/n) X_c^T X_c :", font_size=14, color=J_HAT_COLOR, weight=BOLD),
            Text("  Shape: 10,000 x 10,000  (800 MB, O(d^3))", font_size=13, color=TEXT_COLOR),
            Text("Gram Trick G = (1/n) X_c X_c^T :", font_size=14, color=I_HAT_COLOR, weight=BOLD),
            Text("  Shape: 100 x 100  (0.08 MB, O(n^2 d))", font_size=13, color=TEXT_COLOR),
            Text("  10,000x smaller -> exact eigenvalues & V!", font_size=13, color=I_HAT_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.11)
        trap_panel = make_hud_panel(trap_card).move_to(RIGHT * 3.15 + UP * 0.15)

        dr_panel = make_hud_panel(
            Text("1/n X^T X = S + x_bar x_bar^T  (always center first!)", font_size=13, color=ERROR_COLOR)
        ).to_corner(DR, buff=0.2)

        self._pin_hud(ul_panel, ur_panel, trap_panel, dr_panel)

        self.play(
            FadeIn(ul_panel), FadeIn(ur_panel), FadeIn(dr_panel),
            Create(plane), FadeIn(dots_raw),
            GrowArrow(arr_raw), FadeIn(lbl_raw),
            run_time=1.5,
        )
        self.wait(3.5)

        # Center the cloud by -x_bar and show true centered PCA q_1
        self.play(
            Transform(dots_raw, dots_cen),
            GrowArrow(arr_cen),
            FadeIn(lbl_cen),
            run_time=2.5,
        )
        self.wait(3.0)
        self.play(FadeIn(trap_panel), run_time=1.3)
        self.wait(8.5)

        self.play(
            FadeOut(plane), FadeOut(dots_raw), FadeOut(arr_raw), FadeOut(lbl_raw),
            FadeOut(arr_cen), FadeOut(lbl_cen),
            FadeOut(ul_panel), FadeOut(ur_panel), FadeOut(trap_panel), FadeOut(dr_panel),
            run_time=0.9,
        )
        self._unpin_hud(ul_panel, ur_panel, trap_panel, dr_panel)

        # Master Summary Card
        summary = VGroup(
            Text("Sprint 16: PCA & Whitening Invariants", font_size=22, color=VEC_COLOR, weight=BOLD),
            Text("1. Dual Optimality:  Var(u) + MSE(u) == Tr(S)  (opt at q_1)", font_size=15, color=I_HAT_COLOR),
            Text("2. 3D -> 2D PCA:  EVR(k) = sum_{i<=k} lam_i / Tr(S)", font_size=15, color=K_HAT_COLOR),
            Text("3. PCA vs ZCA:  Both Cov=I; ZCA minimizes ||W X - X||_F", font_size=15, color=AREA_COLOR),
            Text("4. High-Dim / Center:  Center X_c; use Gram X_c X_c^T for d >> n", font_size=15, color=ERROR_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        summary_panel = make_hud_panel(summary, buff=0.35).move_to(ORIGIN)
        self._pin_hud(summary_panel)
        self.play(FadeIn(summary_panel), run_time=1.2)
        self.wait(4.0)
        self.play(FadeOut(summary_panel), run_time=0.9)
        self._unpin_hud(summary_panel)


# -----------------------------------------------------------------------------
# Standalone Single-Act & Master Combined Scene Classes
# -----------------------------------------------------------------------------
class Act1DualOptimality(BasePCAWhiteningScene):
    def construct(self):
        self.run_act1()


class Act2Projection3DScree(BasePCAWhiteningScene):
    def construct(self):
        self.run_act2()


class Act3PCAvsZCAWhitening(BasePCAWhiteningScene):
    def construct(self):
        self.run_act3()


class Act4UncenteredAndHighDimTrap(BasePCAWhiteningScene):
    def construct(self):
        self.run_act4()


class PCAWhiteningScene(BasePCAWhiteningScene):
    def construct(self):
        self.run_act1()
        self.run_act2()
        self.run_act3()
        self.run_act4()
