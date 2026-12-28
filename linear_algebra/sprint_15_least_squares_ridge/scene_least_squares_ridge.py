"""
Sprint 15: Least Squares, Ridge Regularization & Constrained KKT Systems (ManimCE v0.18+)
Curriculum: Linear Algebra (Geometric Foundations & AI/Systems Invariants)
References: VMLS Ch. 12-16 (Boyd & Vandenberghe), Murphy PML §7.7.3, GATE DA PYQs

This production script implements the 4-act pedagogical narrative:
- Act 1: Data Fitting as Subspace Projection (d = 1, 3, 9 on 12 noisy points)
- Act 2: Ridge Trade-off & SVD Spectral Filter (ValueTracker log10(lambda) in [-6, 2])
- Act 3: Constrained Least Squares & KKT Block System (Elliptical kiss + RightAngle + morph)
- Act 4: Vandermonde Conditioning & Stacked-Matrix QR Trick (kappa(A) > 10^7 vs kappa(A)^2)

Render Commands:
    Preview Low-Res:   manim -pql linear_algebra/sprint_15_least_squares_ridge/scene_least_squares_ridge.py LeastSquaresRidgeScene
    Headless Low-Res:  manim -ql linear_algebra/sprint_15_least_squares_ridge/scene_least_squares_ridge.py LeastSquaresRidgeScene
    Production Hi-Res: manim -pqh linear_algebra/sprint_15_least_squares_ridge/scene_least_squares_ridge.py LeastSquaresRidgeScene
    Headless Hi-Res:   manim -qh linear_algebra/sprint_15_least_squares_ridge/scene_least_squares_ridge.py LeastSquaresRidgeScene
    Single Act Test:   manim -ql linear_algebra/sprint_15_least_squares_ridge/scene_least_squares_ridge.py Act1DataFittingProjection
"""

from __future__ import annotations

import math
import numpy as np
from manim import *

# -----------------------------------------------------------------------------
# Semantic Color Palette (ManimCE Contract)
# -----------------------------------------------------------------------------
I_HAT_COLOR = "#83C167"       # Green C    - Stable QR / filter active / constraint normal
J_HAT_COLOR = "#FC6255"       # Red C      - Condition blowup / violation
K_HAT_COLOR = "#58C4DD"       # Blue C     - Constraint hyperplane Cw = d / basis
VEC_COLOR = "#FFFF00"         # Yellow     - Data points / w_LS / Pareto tracker dot
SUBSPACE_COLOR = "#29ABCA"    # Teal       - Column space C(A) / fitted curve
ERROR_COLOR = "#FF862F"       # Orange     - Residuals / -grad f / Normal Eq failure
AREA_COLOR = "#9A72AC"        # Purple     - Level-set ellipses / weight norm

BG_COLOR = "#1C1C24"
PANEL_BORDER = "#414868"
TEXT_COLOR = "#ECEFF4"
MUTED_TEXT = "#7AA2F7"

# -----------------------------------------------------------------------------
# Module-Level NumPy Mathematical Constants & Solvers (Zero Hardcoded Decimals)
# -----------------------------------------------------------------------------
T_DATA = np.linspace(-1.0, 1.0, 12)
DATA_SEED = 42
NOISE_STD = 0.14
_RNG = np.random.default_rng(DATA_SEED)
Y_DATA = 1.5 / (1.0 + 16.0 * T_DATA**2) - 0.35 + _RNG.normal(0.0, NOISE_STD, size=len(T_DATA))

DEGREES_ACT1 = (1, 3, 9)
LOG_LAM_RANGE = (-6.0, 2.0)


def vandermonde(t: np.ndarray, degree: int) -> np.ndarray:
    """Construct Vandermonde design matrix [1, t, t^2, ..., t^degree]."""
    return np.column_stack([t**k for k in range(degree + 1)])


def solve_ols_qr(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve OLS min ||Aw - y||_2 via reduced Householder QR."""
    Q, R = np.linalg.qr(A, mode="reduced")
    return np.linalg.solve(R, Q.T @ y)


def solve_ridge_normal(A: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Solve Ridge min ||Aw - y||_2^2 + lam ||w||_2^2 via regularized normal equations."""
    n = A.shape[1]
    return np.linalg.solve(A.T @ A + lam * np.eye(n), A.T @ y)


def solve_ridge_svd(A: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Solve Ridge via thin SVD spectral filter phi_i = sigma_i^2 / (sigma_i^2 + lam)."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    coeffs = (s / (s**2 + lam)) * (U.T @ y)
    return Vt.T @ coeffs


def solve_ridge_stacked_qr(A: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Solve Ridge via VMLS stacked-matrix QR trick without squaring kappa(A)."""
    n = A.shape[1]
    A_stk = np.vstack([A, math.sqrt(max(lam, 0.0)) * np.eye(n)])
    y_stk = np.concatenate([y, np.zeros(n)])
    Q, R = np.linalg.qr(A_stk, mode="reduced")
    return np.linalg.solve(R, Q.T @ y_stk)


def solve_kkt(A: np.ndarray, y: np.ndarray, C: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve constrained LS min ||Aw - y||_2^2 s.t. Cw = d via KKT block system."""
    p = C.shape[0]
    K = np.block([[2.0 * A.T @ A, C.T], [C, np.zeros((p, p))]])
    rhs = np.concatenate([2.0 * A.T @ y, d])
    sol = np.linalg.solve(K, rhs)
    n = A.shape[1]
    return sol[:n], sol[n:]


# Precomputed Act 1 & Act 2 Vandermonde objects
A_D1 = vandermonde(T_DATA, 1)
A_D3 = vandermonde(T_DATA, 3)
A_D9 = vandermonde(T_DATA, 9)
U_D9, S_D9, VT_D9 = np.linalg.svd(A_D9, full_matrices=False)
UT_Y_D9 = U_D9.T @ Y_DATA

# Act 3 Constrained LS & KKT Problem in R^2
A_KKT = np.array([[1.4, 0.5], [0.2, 1.1], [0.8, -0.6]], dtype=float)
Y_KKT = np.array([2.2, 1.7, 0.2], dtype=float)
C_KKT = np.array([[1.0, 1.15]], dtype=float)
D_KKT = np.array([0.85], dtype=float)
W_LS_KKT = solve_ols_qr(A_KKT, Y_KKT)
W_STAR_KKT, NU_STAR_KKT = solve_kkt(A_KKT, Y_KKT, C_KKT, D_KKT)
F_MIN_KKT = float(np.sum((A_KKT @ W_LS_KKT - Y_KKT) ** 2))
F_STAR_KKT = float(np.sum((A_KKT @ W_STAR_KKT - Y_KKT) ** 2))

# Act 4 Ill-Conditioned Vandermonde Stress-Test on [0.5, 1.5]
T_VAND_ACT4 = np.linspace(0.5, 1.5, 25)
LAM_ACT4 = 1e-16
DEGREES_ACT4 = list(range(4, 13))
A_V10 = vandermonde(T_VAND_ACT4, 10)
COND_V10 = float(np.linalg.cond(A_V10))
assert COND_V10 > 1e7, "Act 4 degree-10 Vandermonde must have kappa(A) > 10^7"


# -----------------------------------------------------------------------------
# HUD Panel Factory & Geometry Helpers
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
    """Wrap any HUD mobject in a dark rounded container pinned above scene geometry."""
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
    length: float = 0.20,
    color: str = SUBSPACE_COLOR,
    stroke_width: float = 2.0,
) -> VMobject:
    """Construct a RightAngle marker with zero-length & orthogonality guards."""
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


def build_ghost_grid(axes: Axes, stroke_opacity: float = 0.22) -> NumberPlane:
    """Create a dimmed ghost reference grid aligned with the given Axes."""
    x_min, x_max, x_step = axes.x_range
    y_min, y_max, y_step = axes.y_range
    grid = NumberPlane(
        x_range=[x_min, x_max, x_step],
        y_range=[y_min, y_max, y_step],
        x_length=axes.x_length,
        y_length=axes.y_length,
        background_line_style={
            "stroke_color": TEAL_E,
            "stroke_width": 0.9,
            "stroke_opacity": stroke_opacity,
        },
        axis_config={"stroke_opacity": stroke_opacity, "include_ticks": False},
    )
    grid.move_to(axes.c2p(0, 0) - grid.c2p(0, 0) + grid.get_center())
    grid.set_z_index(1)
    return grid


# -----------------------------------------------------------------------------
# Base Scene & Modular Acts
# -----------------------------------------------------------------------------
class BaseLeastSquaresRidgeScene(Scene):
    """Shared utilities and modular 4-act methods for Sprint 15."""

    def setup(self):
        super().setup()
        self.camera.background_color = BG_COLOR

    def _poly_curve(self, axes: Axes, w: np.ndarray, t_min: float = -1.03, t_max: float = 1.03, color: str = SUBSPACE_COLOR) -> VMobject:
        ts = np.linspace(t_min, t_max, 180)
        A_eval = vandermonde(ts, len(w) - 1)
        ys = np.clip(A_eval @ w, axes.y_range[0] + 0.02, axes.y_range[1] - 0.02)
        pts = [axes.c2p(float(ti), float(yi)) for ti, yi in zip(ts, ys)]
        curve = VMobject(color=color, stroke_width=3.2)
        curve.set_points_smoothly(pts)
        curve.set_z_index(5)
        return curve

    def _residual_lines(self, axes: Axes, t_pts: np.ndarray, y_pts: np.ndarray, w: np.ndarray) -> VGroup:
        A_eval = vandermonde(t_pts, len(w) - 1)
        y_hat = A_eval @ w
        lines = VGroup()
        for ti, yi, yhi in zip(t_pts, y_pts, y_hat):
            p_data = axes.c2p(float(ti), float(yi))
            p_fit = axes.c2p(float(ti), float(np.clip(yhi, axes.y_range[0], axes.y_range[1])))
            lines.add(Line(p_data, p_fit, color=ERROR_COLOR, stroke_width=2.0, stroke_opacity=0.85))
        lines.set_z_index(4)
        return lines

    # -------------------------------------------------------------------------
    # Act 1: Data Fitting as Subspace Projection (d = 1, 3, 9)
    # -------------------------------------------------------------------------
    def run_act1(self):
        title_txt = VGroup(
            Text("Act 1: Data Fitting as Projection", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("12 noisy points: d = 1, 3, 9 Vandermonde OLS", font_size=13, color=MUTED_TEXT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        ul_panel = make_hud_panel(title_txt).to_corner(UL, buff=0.2)

        ur_eq = MathTex(
            r"\hat{\mathbf{y}} = \mathbf{A}\mathbf{w}^* = P_{\mathcal{C}(\mathbf{A})}\mathbf{y}, \quad \mathbf{A}^\top \mathbf{r} = \mathbf{0}",
            substrings_to_isolate=[r"\mathbf{A}", r"\mathbf{w}^*", r"\mathbf{y}", r"\mathbf{r}"],
            font_size=18,
            color=TEXT_COLOR,
        )
        ur_eq.set_color_by_tex(r"\mathbf{A}", SUBSPACE_COLOR)
        ur_eq.set_color_by_tex(r"\mathbf{w}^*", VEC_COLOR)
        ur_eq.set_color_by_tex(r"\mathbf{y}", I_HAT_COLOR)
        ur_eq.set_color_by_tex(r"\mathbf{r}", ERROR_COLOR)
        ur_panel = make_hud_panel(ur_eq).to_corner(UR, buff=0.2)

        axes = Axes(
            x_range=[-1.15, 1.15, 0.5],
            y_range=[-1.0, 1.4, 0.5],
            x_length=6.0,
            y_length=4.0,
            axis_config={"color": GREY_B, "stroke_width": 1.5, "include_numbers": True, "font_size": 14},
            tips=False,
        ).move_to(LEFT * 3.1 + DOWN * 0.1)
        ghost = build_ghost_grid(axes, stroke_opacity=0.22)
        ax_lbl = axes.get_axis_labels(
            MathTex("t", font_size=18, color=TEXT_COLOR),
            MathTex("y", font_size=18, color=TEXT_COLOR),
        )

        dots = VGroup(*[
            Dot(axes.c2p(float(ti), float(yi)), radius=0.055, color=VEC_COLOR).set_z_index(6)
            for ti, yi in zip(T_DATA, Y_DATA)
        ])

        # Right-hand Orthogonal Projection Schematic (C(A) + RightAngle)
        proj_origin = RIGHT * 1.4 + DOWN * 0.95
        proj_base = Line(proj_origin + LEFT * 0.4, proj_origin + RIGHT * 3.8, color=SUBSPACE_COLOR, stroke_width=3.0)
        proj_base_lbl = MathTex(r"\mathcal{C}(\mathbf{A})", font_size=17, color=SUBSPACE_COLOR).next_to(proj_base, RIGHT, buff=0.1)
        p_yhat = proj_origin + RIGHT * 2.4
        p_y = proj_origin + RIGHT * 2.4 + UP * 1.35
        vec_y = Arrow(proj_origin, p_y, buff=0, color=VEC_COLOR, stroke_width=3.0, max_tip_length_to_length_ratio=0.16)
        vec_yhat = Arrow(proj_origin, p_yhat, buff=0, color=I_HAT_COLOR, stroke_width=3.0, max_tip_length_to_length_ratio=0.16)
        vec_r = Arrow(p_yhat, p_y, buff=0, color=ERROR_COLOR, stroke_width=3.0, max_tip_length_to_length_ratio=0.18)
        ra_proj = safe_right_angle(p_yhat, proj_origin, p_y, length=0.20, color=SUBSPACE_COLOR)
        lbl_y = MathTex(r"\mathbf{y}", font_size=17, color=VEC_COLOR).next_to(vec_y.get_center(), UL, buff=0.08)
        lbl_yh = MathTex(r"\mathbf{A}\mathbf{w}^*", font_size=17, color=I_HAT_COLOR).next_to(vec_yhat, DOWN, buff=0.1)
        lbl_r = MathTex(r"\mathbf{r} \perp \mathcal{C}(\mathbf{A})", font_size=16, color=ERROR_COLOR).next_to(vec_r, RIGHT, buff=0.1)
        proj_schematic = VGroup(proj_base, proj_base_lbl, vec_y, vec_yhat, vec_r, ra_proj, lbl_y, lbl_yh, lbl_r)

        # Metric bars above projection schematic (right upper area)
        bar_anchor = RIGHT * 1.4 + UP * 1.25
        bar_title = Text("Residual vs. Weight Norm", font_size=15, color=TEXT_COLOR, weight=BOLD).move_to(RIGHT * 3.4 + UP * 2.15)

        def make_metrics_group(deg: int, w: np.ndarray, res: float, wnorm: float) -> tuple[VGroup, VGroup]:
            res_len = max(0.08, min(3.4, res * 1.6))
            wn_len = max(0.08, min(3.4, math.log10(1.0 + wnorm) * 1.75))
            b_res = Rectangle(width=res_len, height=0.28, fill_color=ERROR_COLOR, fill_opacity=0.85, stroke_width=0).move_to(bar_anchor + RIGHT * (res_len / 2.0) + UP * 0.35)
            b_wn = Rectangle(width=wn_len, height=0.28, fill_color=AREA_COLOR, fill_opacity=0.85, stroke_width=0).move_to(bar_anchor + RIGHT * (wn_len / 2.0) + DOWN * 0.20)
            t_res = Text(f"||Aw - y||^2 = {res:.3f}", font_size=13, color=ERROR_COLOR).next_to(b_res, UP, buff=0.06, aligned_edge=LEFT)
            t_wn = Text(f"||w||_2 = {wnorm:.2f}", font_size=13, color=AREA_COLOR).next_to(b_wn, DOWN, buff=0.06, aligned_edge=LEFT)
            bars = VGroup(b_res, b_wn, t_res, t_wn)

            regime = "Underfit" if deg == 1 else ("Balanced" if deg == 3 else "Runge Overfit!")
            reg_col = K_HAT_COLOR if deg == 1 else (I_HAT_COLOR if deg == 3 else ERROR_COLOR)
            dr_txt = VGroup(
                Text(f"Degree d = {deg}  [{regime}]", font_size=15, color=reg_col, weight=BOLD),
                Text(f"Residual: {res:.4f}   ||w||_2: {wnorm:.2f}", font_size=13, color=TEXT_COLOR),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
            dr_panel = make_hud_panel(dr_txt).to_corner(DR, buff=0.2)
            return bars, dr_panel

        w1 = solve_ols_qr(A_D1, Y_DATA)
        res1 = float(np.sum((A_D1 @ w1 - Y_DATA) ** 2))
        wn1 = float(np.linalg.norm(w1))
        curve = self._poly_curve(axes, w1)
        res_lines = self._residual_lines(axes, T_DATA, Y_DATA, w1)
        bars, dr_panel = make_metrics_group(1, w1, res1, wn1)

        self.play(
            FadeIn(ul_panel),
            FadeIn(ur_panel),
            FadeIn(ghost),
            Create(axes),
            FadeIn(ax_lbl),
            FadeIn(dots),
            FadeIn(proj_schematic),
            FadeIn(bar_title),
            run_time=1.5,
        )
        self.play(Create(curve), FadeIn(res_lines), FadeIn(bars), FadeIn(dr_panel), run_time=1.5)
        self.wait(4.0)

        # Morph to d=3 then d=9
        for deg, A_mat in [(3, A_D3), (9, A_D9)]:
            w_new = solve_ols_qr(A_mat, Y_DATA)
            res_new = float(np.sum((A_mat @ w_new - Y_DATA) ** 2))
            wn_new = float(np.linalg.norm(w_new))
            c_col = SUBSPACE_COLOR if deg == 3 else J_HAT_COLOR
            new_curve = self._poly_curve(axes, w_new, color=c_col)
            new_res = self._residual_lines(axes, T_DATA, Y_DATA, w_new)
            new_bars, new_dr = make_metrics_group(deg, w_new, res_new, wn_new)
            self.play(
                Transform(curve, new_curve),
                Transform(res_lines, new_res),
                Transform(bars, new_bars),
                Transform(dr_panel, new_dr),
                run_time=2.5,
            )
            self.wait(6.0 if deg == 9 else 5.0)

        self.play(
            FadeOut(ul_panel),
            FadeOut(ur_panel),
            FadeOut(dr_panel),
            FadeOut(ghost),
            FadeOut(axes),
            FadeOut(ax_lbl),
            FadeOut(dots),
            FadeOut(curve),
            FadeOut(res_lines),
            FadeOut(proj_schematic),
            FadeOut(bar_title),
            FadeOut(bars),
            run_time=1.0,
        )

    # -------------------------------------------------------------------------
    # Act 2: Ridge Trade-off & SVD Spectral Filter
    # -------------------------------------------------------------------------
    def run_act2(self):
        title_txt = VGroup(
            Text("Act 2: Ridge Trade-off & SVD Filter", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("Sweep log10(lambda) in [-6, 2] on d=9 Vandermonde", font_size=13, color=MUTED_TEXT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        ul_panel = make_hud_panel(title_txt).to_corner(UL, buff=0.2)

        ur_eq = MathTex(
            r"\mathbf{w}(\lambda) = \sum_{i=1}^{10} \phi_i(\lambda)\frac{\mathbf{u}_i^\top \mathbf{y}}{\sigma_i}\mathbf{v}_i, \quad \phi_i(\lambda) = \frac{\sigma_i^2}{\sigma_i^2 + \lambda}",
            substrings_to_isolate=[r"\mathbf{w}(\lambda)", r"\phi_i(\lambda)", r"\mathbf{y}"],
            font_size=17,
            color=TEXT_COLOR,
        )
        ur_eq.set_color_by_tex(r"\mathbf{w}(\lambda)", VEC_COLOR)
        ur_eq.set_color_by_tex(r"\phi_i(\lambda)", I_HAT_COLOR)
        ur_eq.set_color_by_tex(r"\mathbf{y}", SUBSPACE_COLOR)
        ur_panel = make_hud_panel(ur_eq).to_corner(UR, buff=0.2)

        # Left data axes
        axes_fit = Axes(
            x_range=[-1.15, 1.15, 0.5],
            y_range=[-1.0, 1.4, 0.5],
            x_length=5.4,
            y_length=3.7,
            axis_config={"color": GREY_B, "stroke_width": 1.4, "include_numbers": True, "font_size": 13},
            tips=False,
        ).move_to(LEFT * 3.3 + DOWN * 0.1)
        ghost_fit = build_ghost_grid(axes_fit, stroke_opacity=0.22)
        fit_lbl = Text("Ridge Fit p_lam(t)", font_size=14, color=SUBSPACE_COLOR, weight=BOLD).next_to(axes_fit, UP, buff=0.1)
        dots = VGroup(*[
            Dot(axes_fit.c2p(float(ti), float(yi)), radius=0.05, color=VEC_COLOR).set_z_index(6)
            for ti, yi in zip(T_DATA, Y_DATA)
        ])

        # Precompute Pareto curve across log_lam in [-6, 2]
        log_grid = np.linspace(-6.0, 2.0, 90)
        pareto_res = []
        pareto_wn = []
        for lg in log_grid:
            lam = 10.0 ** lg
            w = solve_ridge_svd(A_D9, Y_DATA, lam)
            pareto_res.append(float(np.sum((A_D9 @ w - Y_DATA) ** 2)))
            pareto_wn.append(math.log10(1.0 + float(np.sum(w**2))))

        axes_pareto = Axes(
            x_range=[0.0, 2.2, 0.5],
            y_range=[0.0, 4.2, 1.0],
            x_length=4.8,
            y_length=1.75,
            axis_config={"color": GREY_B, "stroke_width": 1.3, "include_numbers": True, "font_size": 12},
            tips=False,
        ).move_to(RIGHT * 3.3 + UP * 1.25)
        pareto_title = Text("Pareto L-Curve: Residual vs log10(1+||w||^2)", font_size=13, color=VEC_COLOR).next_to(axes_pareto, UP, buff=0.08)
        pareto_pts = [axes_pareto.c2p(r, wn) for r, wn in zip(pareto_res, pareto_wn)]
        pareto_curve = VMobject(color=AREA_COLOR, stroke_width=2.5)
        pareto_curve.set_points_smoothly(pareto_pts)

        # Right-bottom SVD Spectral Filter Bars
        axes_svd = Axes(
            x_range=[0, 11, 2],
            y_range=[0.0, 1.1, 0.5],
            x_length=4.8,
            y_length=1.75,
            axis_config={"color": GREY_B, "stroke_width": 1.3, "include_numbers": True, "font_size": 12},
            tips=False,
        ).move_to(RIGHT * 3.3 + DOWN * 1.45)
        svd_title = Text("SVD Filter phi_i(lam) = sigma_i^2 / (sigma_i^2 + lam)", font_size=13, color=I_HAT_COLOR).next_to(axes_svd, UP, buff=0.10)

        log_lam_tracker = ValueTracker(-6.0)
        ts_dense = np.linspace(-1.03, 1.03, 80)
        A_dense = vandermonde(ts_dense, 9)
        A_dense_VT = A_dense @ VT_D9.T

        def _current_state():
            lam = 10.0 ** float(log_lam_tracker.get_value())
            phis = (S_D9**2) / (S_D9**2 + lam)
            coeffs = (S_D9 / (S_D9**2 + lam)) * UT_Y_D9
            w = VT_D9.T @ coeffs
            y_pred = A_dense_VT @ coeffs
            res = float(np.sum((A_D9 @ w - Y_DATA) ** 2))
            wn2 = float(np.sum(coeffs**2))
            return lam, y_pred, res, wn2, phis

        ridge_curve = always_redraw(lambda: (
            VMobject(color=SUBSPACE_COLOR, stroke_width=3.2).set_points_smoothly(
                [axes_fit.c2p(float(ti), float(yi)) for ti, yi in zip(
                    ts_dense, np.clip(_current_state()[1], -0.98, 1.38)
                )]
            ).set_z_index(5)
        ))

        pareto_dot = always_redraw(lambda: (
            lambda st: Dot(
                axes_pareto.c2p(st[2], math.log10(1.0 + st[3])),
                radius=0.07,
                color=VEC_COLOR,
            ).set_z_index(7)
        )(_current_state()))

        filter_bars = always_redraw(lambda: VGroup(*[
            Rectangle(
                width=0.30,
                height=max(0.02, float(axes_svd.c2p(i + 1, float(phi))[1] - axes_svd.c2p(i + 1, 0.0)[1])),
                fill_color=interpolate_color(ManimColor(ERROR_COLOR), ManimColor(I_HAT_COLOR), float(phi)),
                fill_opacity=0.88,
                stroke_width=0.6,
                stroke_color=WHITE,
            ).move_to(
                axes_svd.c2p(i + 1, 0.0)
                + UP * (max(0.02, float(axes_svd.c2p(i + 1, float(phi))[1] - axes_svd.c2p(i + 1, 0.0)[1])) / 2.0)
            )
            for i, phi in enumerate(_current_state()[4])
        ]))

        # Static HUD labels + fast DecimalNumber updaters (avoids per-frame Pango rendering)
        dl_lbl_lam = Text("log10(lam) =", font_size=14, color=VEC_COLOR)
        dl_num_lam = DecimalNumber(-6.0, num_decimal_places=2, font_size=16, color=VEC_COLOR)
        dl_lbl_res = Text("||Aw-y||^2 =", font_size=14, color=TEXT_COLOR)
        dl_num_res = DecimalNumber(0.11, num_decimal_places=3, font_size=16, color=ERROR_COLOR)
        dl_lbl_wn = Text("||w||_2 =", font_size=14, color=TEXT_COLOR)
        dl_num_wn = DecimalNumber(69.8, num_decimal_places=2, font_size=16, color=AREA_COLOR)
        dl_grid = VGroup(
            VGroup(dl_lbl_lam, dl_num_lam).arrange(RIGHT, buff=0.10),
            VGroup(dl_lbl_res, dl_num_res, dl_lbl_wn, dl_num_wn).arrange(RIGHT, buff=0.12),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        dl_panel = make_hud_panel(dl_grid).to_corner(DL, buff=0.2)

        dr_lbl_dof = Text("Eff. DoF  df(lam) =", font_size=14, color=I_HAT_COLOR)
        dr_num_dof = DecimalNumber(9.5, num_decimal_places=2, font_size=16, color=I_HAT_COLOR)
        dr_lbl_phi = Text("phi_10 =", font_size=14, color=MUTED_TEXT)
        dr_num_phi = DecimalNumber(0.78, num_decimal_places=3, font_size=16, color=MUTED_TEXT)
        dr_grid = VGroup(
            VGroup(dr_lbl_dof, dr_num_dof).arrange(RIGHT, buff=0.10),
            VGroup(dr_lbl_phi, dr_num_phi).arrange(RIGHT, buff=0.10),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        dr_panel = make_hud_panel(dr_grid).to_corner(DR, buff=0.2)

        def _update_readouts(_mob):
            lg = float(log_lam_tracker.get_value())
            _, _, res, wn2, phis = _current_state()
            dl_num_lam.set_value(lg).set_z_index(12)
            dl_num_res.set_value(res).set_z_index(12)
            dl_num_wn.set_value(math.sqrt(wn2)).set_z_index(12)
            dr_num_dof.set_value(float(np.sum(phis))).set_z_index(12)
            dr_num_phi.set_value(float(phis[-1])).set_z_index(12)

        dl_num_lam.add_updater(_update_readouts)
        _update_readouts(dl_num_lam)

        self.play(
            FadeIn(ul_panel),
            FadeIn(ur_panel),
            FadeIn(ghost_fit),
            Create(axes_fit),
            FadeIn(fit_lbl),
            FadeIn(dots),
            Create(axes_pareto),
            FadeIn(pareto_title),
            Create(pareto_curve),
            Create(axes_svd),
            FadeIn(svd_title),
            FadeIn(ridge_curve),
            FadeIn(pareto_dot),
            FadeIn(filter_bars),
            FadeIn(dl_panel),
            FadeIn(dr_panel),
            run_time=1.5,
        )
        self.wait(3.0)

        # Sweep log10(lambda): -6 -> 2
        self.play(log_lam_tracker.animate.set_value(2.0), run_time=6.0, rate_func=linear)
        self.wait(3.0)
        # Dial back to optimal sweet spot log10(lambda) = -2.0
        self.play(log_lam_tracker.animate.set_value(-2.0), run_time=2.5, rate_func=smooth)
        self.wait(5.0)

        for mob in (ridge_curve, pareto_dot, filter_bars, dl_num_lam):
            mob.clear_updaters()

        self.play(
            FadeOut(ul_panel),
            FadeOut(ur_panel),
            FadeOut(dl_panel),
            FadeOut(dr_panel),
            FadeOut(ghost_fit),
            FadeOut(axes_fit),
            FadeOut(fit_lbl),
            FadeOut(dots),
            FadeOut(ridge_curve),
            FadeOut(axes_pareto),
            FadeOut(pareto_title),
            FadeOut(pareto_curve),
            FadeOut(pareto_dot),
            FadeOut(axes_svd),
            FadeOut(svd_title),
            FadeOut(filter_bars),
            run_time=0.9,
        )

    # -------------------------------------------------------------------------
    # Act 3: Constrained Least Squares & KKT Block System
    # -------------------------------------------------------------------------
    def run_act3(self):
        title_txt = VGroup(
            Text("Act 3: Constrained LS & KKT System", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("min ||Aw - y||_2^2  subject to  Cw = d", font_size=13, color=MUTED_TEXT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        ul_panel = make_hud_panel(title_txt).to_corner(UL, buff=0.2)

        ur_eq_1 = MathTex(
            r"\nabla f(\mathbf{w}^*) + \mathbf{C}^\top \boldsymbol{\nu}^* = \mathbf{0}, \quad \mathbf{C}\mathbf{w}^* = \mathbf{d}",
            substrings_to_isolate=[r"\mathbf{C}^\top", r"\mathbf{C}", r"\mathbf{w}^*", r"\boldsymbol{\nu}^*", r"\mathbf{d}"],
            font_size=18,
            color=TEXT_COLOR,
        )
        ur_eq_1.set_color_by_tex(r"\mathbf{C}", K_HAT_COLOR)
        ur_eq_1.set_color_by_tex(r"\mathbf{w}^*", VEC_COLOR)
        ur_eq_1.set_color_by_tex(r"\boldsymbol{\nu}^*", I_HAT_COLOR)
        ur_eq_1.set_color_by_tex(r"\mathbf{d}", AREA_COLOR)
        ur_panel = make_hud_panel(ur_eq_1).to_corner(UR, buff=0.2)

        plane = NumberPlane(
            x_range=[-0.8, 2.2, 0.5],
            y_range=[-0.8, 2.2, 0.5],
            x_length=4.5,
            y_length=4.5,
            background_line_style={"stroke_color": TEAL_E, "stroke_width": 0.9, "stroke_opacity": 0.22},
            faded_line_style={"stroke_color": TEAL_E, "stroke_width": 0.5, "stroke_opacity": 0.12},
            axis_config={"color": GREY_B, "stroke_width": 1.3, "include_numbers": True, "font_size": 12},
        ).move_to(LEFT * 3.2 + DOWN * 0.30)

        # Hyperplane C w = d: c0 * w0 + c1 * w1 = d0 -> w1 = (d0 - c0*w0)/c1
        c0, c1 = float(C_KKT[0, 0]), float(C_KKT[0, 1])
        d0 = float(D_KKT[0])
        w0_a, w0_b = -0.65, 1.95
        p_line_a = plane.c2p(w0_a, (d0 - c0 * w0_a) / c1)
        p_line_b = plane.c2p(w0_b, (d0 - c0 * w0_b) / c1)
        hyperplane = Line(p_line_a, p_line_b, color=K_HAT_COLOR, stroke_width=3.2).set_z_index(4)
        hp_lbl = MathTex(r"\mathbf{C}\mathbf{w} = \mathbf{d}", font_size=18, color=K_HAT_COLOR).next_to(p_line_b, DOWN, buff=0.1)

        dot_ls = Dot(plane.c2p(float(W_LS_KKT[0]), float(W_LS_KKT[1])), radius=0.07, color=VEC_COLOR).set_z_index(6)
        lbl_ls = MathTex(r"\mathbf{w}_{\text{LS}}", font_size=18, color=VEC_COLOR).next_to(dot_ls, UR, buff=0.08)

        # Elliptical level sets (w - w_ls)^T (A^T A) (w - w_ls) = delta_c
        H_mat = A_KKT.T @ A_KKT
        evals, evecs = np.linalg.eigh(H_mat)
        delta_target = F_STAR_KKT - F_MIN_KKT
        c_tracker = ValueTracker(0.08 * delta_target)

        def _level_ellipse(dc: float, color: str = AREA_COLOR, stroke_w: float = 2.6) -> ParametricFunction:
            # w = w_ls + sum_k sqrt(dc / evals[k]) * trig * evecs[:, k]
            def _fn(theta: float) -> np.ndarray:
                local = (
                    math.sqrt(dc / float(evals[0])) * math.cos(theta) * evecs[:, 0]
                    + math.sqrt(dc / float(evals[1])) * math.sin(theta) * evecs[:, 1]
                )
                w_pt = W_LS_KKT + local
                return plane.c2p(float(w_pt[0]), float(w_pt[1]))
            return ParametricFunction(_fn, t_range=[0.0, TAU], color=color, stroke_width=stroke_w).set_z_index(3)

        ellipse_live = always_redraw(lambda: _level_ellipse(float(c_tracker.get_value())))

        self.play(
            FadeIn(ul_panel),
            FadeIn(ur_panel),
            Create(plane),
            Create(hyperplane),
            FadeIn(hp_lbl),
            FadeIn(dot_ls),
            FadeIn(lbl_ls),
            FadeIn(ellipse_live),
            run_time=1.3,
        )
        self.wait(1.0)

        # Expand level set until it kisses Cw = d at w*
        self.play(c_tracker.animate.set_value(delta_target), run_time=4.0, rate_func=smooth)
        ellipse_live.clear_updaters()

        dot_star = Dot(plane.c2p(float(W_STAR_KKT[0]), float(W_STAR_KKT[1])), radius=0.075, color=I_HAT_COLOR).set_z_index(7)
        lbl_star = MathTex(r"\mathbf{w}^*", font_size=19, color=I_HAT_COLOR).next_to(dot_star, DOWN, buff=0.14)

        # Gradient & constraint normal at kiss point w*
        grad_star = 2.0 * A_KKT.T @ (A_KKT @ W_STAR_KKT - Y_KKT)
        c_nu_star = (C_KKT.T @ NU_STAR_KKT).ravel()
        # Scale visually by 0.16 so arrows fit inside plane cleanly while keeping collinearity exact
        scale_v = 0.16
        p_star = plane.c2p(float(W_STAR_KKT[0]), float(W_STAR_KKT[1]))
        p_neg_grad = plane.c2p(float(W_STAR_KKT[0] - scale_v * grad_star[0]), float(W_STAR_KKT[1] - scale_v * grad_star[1]))
        p_cnu = plane.c2p(float(W_STAR_KKT[0] + scale_v * c_nu_star[0]), float(W_STAR_KKT[1] + scale_v * c_nu_star[1]))
        # Tangential direction along Cw = d
        tang = np.array([-c1, c0], dtype=float)
        tang /= np.linalg.norm(tang)
        p_tang = plane.c2p(float(W_STAR_KKT[0] + 0.6 * tang[0]), float(W_STAR_KKT[1] + 0.6 * tang[1]))

        arr_cnu = Arrow(p_star, p_cnu, buff=0, color=I_HAT_COLOR, stroke_width=3.5, max_tip_length_to_length_ratio=0.18).set_z_index(8)
        arr_grad = Arrow(p_star, p_neg_grad, buff=0, color=ERROR_COLOR, stroke_width=2.2, max_tip_length_to_length_ratio=0.16).shift(RIGHT * 0.04).set_z_index(7)
        ra_kkt = safe_right_angle(p_star, p_cnu, p_tang, length=0.22, color=VEC_COLOR, stroke_width=2.2).set_z_index(8)
        lbl_normals = MathTex(r"-\nabla f(\mathbf{w}^*) = \mathbf{C}^\top \boldsymbol{\nu}^* \perp \mathcal{H}", font_size=16, color=I_HAT_COLOR).next_to(arr_cnu.get_end(), UR, buff=0.06)

        self.play(
            FadeIn(dot_star),
            FadeIn(lbl_star),
            GrowArrow(arr_cnu),
            GrowArrow(arr_grad),
            Create(ra_kkt),
            FadeIn(lbl_normals),
            run_time=1.8,
        )
        self.wait(1.8)

        # Color-Coded Algebraic Morph into KKT Saddle Block System (right half of canvas)
        morph_center = RIGHT * 3.15 + UP * 0.25
        eq_step1 = MathTex(
            r"2", r"\mathbf{A}^\top\mathbf{A}", r"\mathbf{w}^*", r"- 2", r"\mathbf{A}^\top\mathbf{y}",
            r"+", r"\mathbf{C}^\top", r"\boldsymbol{\nu}^*", r"= \mathbf{0}",
            font_size=22,
            color=TEXT_COLOR,
        ).move_to(morph_center + UP * 0.6)
        for m, tex, col in [
            (eq_step1, r"\mathbf{A}^\top\mathbf{A}", SUBSPACE_COLOR),
            (eq_step1, r"\mathbf{A}^\top\mathbf{y}", SUBSPACE_COLOR),
            (eq_step1, r"\mathbf{w}^*", VEC_COLOR),
            (eq_step1, r"\mathbf{C}^\top", K_HAT_COLOR),
            (eq_step1, r"\boldsymbol{\nu}^*", I_HAT_COLOR),
        ]:
            m.set_color_by_tex(tex, col)

        eq_step1b = MathTex(
            r"\mathbf{C}", r"\mathbf{w}^*", r"=", r"\mathbf{d}",
            font_size=22,
            color=TEXT_COLOR,
        ).next_to(eq_step1, DOWN, buff=0.35)
        eq_step1b.set_color_by_tex(r"\mathbf{C}", K_HAT_COLOR)
        eq_step1b.set_color_by_tex(r"\mathbf{w}^*", VEC_COLOR)
        eq_step1b.set_color_by_tex(r"\mathbf{d}", AREA_COLOR)

        kkt_block = MathTex(
            r"\begin{bmatrix} 2\mathbf{A}^\top\mathbf{A} & \mathbf{C}^\top \\ \mathbf{C} & \mathbf{0} \end{bmatrix}"
            r"\begin{bmatrix} \mathbf{w}^* \\ \boldsymbol{\nu}^* \end{bmatrix}"
            r"= \begin{bmatrix} 2\mathbf{A}^\top\mathbf{y} \\ \mathbf{d} \end{bmatrix}",
            substrings_to_isolate=[r"\mathbf{A}^\top\mathbf{A}", r"\mathbf{A}^\top\mathbf{y}", r"\mathbf{C}^\top", r"\mathbf{C}", r"\mathbf{w}^*", r"\boldsymbol{\nu}^*", r"\mathbf{d}"],
            font_size=24,
            color=TEXT_COLOR,
        ).move_to(morph_center)
        kkt_block.set_color_by_tex(r"\mathbf{A}^\top\mathbf{A}", SUBSPACE_COLOR)
        kkt_block.set_color_by_tex(r"\mathbf{A}^\top\mathbf{y}", SUBSPACE_COLOR)
        kkt_block.set_color_by_tex(r"\mathbf{C}^\top", K_HAT_COLOR)
        kkt_block.set_color_by_tex(r"\mathbf{C}", K_HAT_COLOR)
        kkt_block.set_color_by_tex(r"\mathbf{w}^*", VEC_COLOR)
        kkt_block.set_color_by_tex(r"\boldsymbol{\nu}^*", I_HAT_COLOR)
        kkt_block.set_color_by_tex(r"\mathbf{d}", AREA_COLOR)

        kkt_box = SurroundingRectangle(kkt_block, color=I_HAT_COLOR, buff=0.22, corner_radius=0.1, stroke_width=1.6)
        kkt_caption = Text("KKT Saddle-Point Block System", font_size=15, color=I_HAT_COLOR, weight=BOLD).next_to(kkt_box, UP, buff=0.14)

        stat_err = float(np.linalg.norm(grad_star + c_nu_star))
        feas_err = float(np.linalg.norm(C_KKT @ W_STAR_KKT - D_KKT))
        dr_txt = VGroup(
            Text(f"w* = [{W_STAR_KKT[0]:.3f}, {W_STAR_KKT[1]:.3f}]^T,  nu* = {float(NU_STAR_KKT[0]):.3f}", font_size=13, color=VEC_COLOR),
            Text(f"||grad f + C^T nu*|| = {stat_err:.1e},  ||Cw* - d|| = {feas_err:.1e}", font_size=12, color=I_HAT_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        dr_panel = make_hud_panel(dr_txt).to_corner(DR, buff=0.2)

        self.play(FadeIn(eq_step1), FadeIn(eq_step1b), FadeIn(dr_panel), run_time=1.5)
        self.wait(3.5)
        self.play(
            ReplacementTransform(VGroup(eq_step1, eq_step1b), kkt_block),
            run_time=2.0,
        )
        self.play(Create(kkt_box), FadeIn(kkt_caption), run_time=1.0)
        self.wait(5.5)

        self.play(
            FadeOut(ul_panel),
            FadeOut(ur_panel),
            FadeOut(dr_panel),
            FadeOut(plane),
            FadeOut(hyperplane),
            FadeOut(hp_lbl),
            FadeOut(dot_ls),
            FadeOut(lbl_ls),
            FadeOut(ellipse_live),
            FadeOut(dot_star),
            FadeOut(lbl_star),
            FadeOut(arr_cnu),
            FadeOut(arr_grad),
            FadeOut(ra_kkt),
            FadeOut(lbl_normals),
            FadeOut(kkt_block),
            FadeOut(kkt_box),
            FadeOut(kkt_caption),
            run_time=0.9,
        )

    # -------------------------------------------------------------------------
    # Act 4: Vandermonde Conditioning & Stacked-Matrix QR Trick
    # -------------------------------------------------------------------------
    def run_act4(self):
        title_txt = VGroup(
            Text("Act 4: Vandermonde Conditioning & QR", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("Degree-10 Vandermonde: kappa(A) > 10^7 vs kappa(A^T A) > 10^14", font_size=13, color=MUTED_TEXT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        ul_panel = make_hud_panel(title_txt).to_corner(UL, buff=0.2)

        ur_eq = MathTex(
            r"\min_{\mathbf{w}} \left\| \begin{bmatrix} \mathbf{A} \\ \sqrt{\lambda} I \end{bmatrix} \mathbf{w} - \begin{bmatrix} \mathbf{y} \\ \mathbf{0} \end{bmatrix} \right\|_2^2",
            substrings_to_isolate=[r"\mathbf{A}", r"\mathbf{w}", r"\mathbf{y}"],
            font_size=18,
            color=TEXT_COLOR,
        )
        ur_eq.set_color_by_tex(r"\mathbf{A}", SUBSPACE_COLOR)
        ur_eq.set_color_by_tex(r"\mathbf{w}", VEC_COLOR)
        ur_eq.set_color_by_tex(r"\mathbf{y}", I_HAT_COLOR)
        ur_panel = make_hud_panel(ur_eq).to_corner(UR, buff=0.2)

        # Compute exact error curves across polynomial degrees 4..12 on [0.5, 1.5]
        err_ne_log, err_qr_log = [], []
        cond_list = []
        for deg in DEGREES_ACT4:
            A_d = vandermonde(T_VAND_ACT4, deg)
            w_true = np.ones(deg + 1)
            y_d = A_d @ w_true
            w_ne = solve_ridge_normal(A_d, y_d, LAM_ACT4)
            w_qr = solve_ridge_stacked_qr(A_d, y_d, LAM_ACT4)
            rel_ne = max(1e-15, float(np.linalg.norm(w_ne - w_true) / np.linalg.norm(w_true)))
            rel_qr = max(1e-15, float(np.linalg.norm(w_qr - w_true) / np.linalg.norm(w_true)))
            err_ne_log.append(math.log10(rel_ne))
            err_qr_log.append(math.log10(rel_qr))
            cond_list.append(float(np.linalg.cond(A_d)))

        axes_err = Axes(
            x_range=[4, 13, 2],
            y_range=[-15.0, 3.0, 3],
            x_length=5.8,
            y_length=4.0,
            axis_config={"color": GREY_B, "stroke_width": 1.4, "include_numbers": True, "font_size": 12},
            tips=False,
        ).move_to(LEFT * 3.1 + DOWN * 0.1)
        ghost_err = build_ghost_grid(axes_err, stroke_opacity=0.22)
        ax_lbl = axes_err.get_axis_labels(
            Text("Degree d", font_size=13, color=TEXT_COLOR),
            Text("log10(rel err)", font_size=13, color=TEXT_COLOR),
        )

        thresh_line = DashedLine(
            axes_err.c2p(4.0, 0.0),
            axes_err.c2p(12.2, 0.0),
            color=J_HAT_COLOR,
            stroke_width=1.8,
        )
        thresh_lbl = Text("100% failure (1e0)", font_size=11, color=J_HAT_COLOR).move_to(axes_err.c2p(5.8, 0.7))

        pts_ne = [axes_err.c2p(float(d), float(e)) for d, e in zip(DEGREES_ACT4, err_ne_log)]
        pts_qr = [axes_err.c2p(float(d), float(e)) for d, e in zip(DEGREES_ACT4, err_qr_log)]
        curve_ne = VMobject(color=ERROR_COLOR, stroke_width=3.0).set_points_as_corners(pts_ne)
        curve_qr = VMobject(color=I_HAT_COLOR, stroke_width=3.0).set_points_as_corners(pts_qr)
        dots_ne = VGroup(*[Dot(p, radius=0.055, color=ERROR_COLOR) for p in pts_ne])
        dots_qr = VGroup(*[Dot(p, radius=0.055, color=I_HAT_COLOR) for p in pts_qr])

        # Highlight degree-10 (index 6)
        idx10 = DEGREES_ACT4.index(10)
        hl_ne = Circle(radius=0.14, color=J_HAT_COLOR, stroke_width=2.5).move_to(pts_ne[idx10])
        hl_qr = Circle(radius=0.14, color=I_HAT_COLOR, stroke_width=2.5).move_to(pts_qr[idx10])

        # Right-side comparison card at degree 10
        info_card = VGroup(
            Text("Degree d = 10 Benchmark (t in [0.5, 1.5])", font_size=15, color=VEC_COLOR, weight=BOLD),
            Text(f"kappa(A)       = {cond_list[idx10]:.2e}", font_size=14, color=SUBSPACE_COLOR),
            Text(f"kappa(A^T A)   = {cond_list[idx10]**2:.2e}  (> 1/eps_mach!)", font_size=14, color=J_HAT_COLOR),
            Text(f"Normal Eq Err  = {10.0**err_ne_log[idx10]:.2e}  (Collapsed)", font_size=14, color=ERROR_COLOR),
            Text(f"Stacked QR Err = {10.0**err_qr_log[idx10]:.2e}  (Accurate)", font_size=14, color=I_HAT_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        info_panel = make_hud_panel(info_card).move_to(RIGHT * 3.2 + UP * 0.25)

        dr_txt = Text("VMLS Stacked QR avoids squaring kappa(A)", font_size=14, color=I_HAT_COLOR, weight=BOLD)
        dr_panel = make_hud_panel(dr_txt).to_corner(DR, buff=0.2)

        self.play(
            FadeIn(ul_panel),
            FadeIn(ur_panel),
            FadeIn(ghost_err),
            Create(axes_err),
            FadeIn(ax_lbl),
            Create(thresh_line),
            FadeIn(thresh_lbl),
            FadeIn(dr_panel),
            run_time=1.5,
        )
        self.play(Create(curve_ne), FadeIn(dots_ne), run_time=2.5)
        self.play(Create(curve_qr), FadeIn(dots_qr), run_time=2.5)
        self.play(Create(hl_ne), Create(hl_qr), FadeIn(info_panel), run_time=1.5)
        self.wait(6.5)

        self.play(
            FadeOut(ul_panel),
            FadeOut(ur_panel),
            FadeOut(dr_panel),
            FadeOut(ghost_err),
            FadeOut(axes_err),
            FadeOut(ax_lbl),
            FadeOut(thresh_line),
            FadeOut(thresh_lbl),
            FadeOut(curve_ne),
            FadeOut(curve_qr),
            FadeOut(dots_ne),
            FadeOut(dots_qr),
            FadeOut(hl_ne),
            FadeOut(hl_qr),
            FadeOut(info_panel),
            run_time=1.0,
        )

        # Master Summary Card
        summary = VGroup(
            Text("Sprint 15: Least Squares, Ridge & KKT Invariants", font_size=22, color=VEC_COLOR, weight=BOLD),
            Text("1. OLS Projection:  r = y - Aw* perp C(A)  <=>  A^T r = 0", font_size=15, color=SUBSPACE_COLOR),
            Text("2. Ridge SVD Filter:  phi_i(lam) = sigma_i^2 / (sigma_i^2 + lam)", font_size=15, color=I_HAT_COLOR),
            Text("3. KKT Tangency:  grad f(w*) + C^T nu* = 0  and  Cw* = d", font_size=15, color=K_HAT_COLOR),
            Text("4. Numerical QR:  Stacked QR keeps kappa(A) instead of kappa(A)^2", font_size=15, color=ERROR_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        summary_panel = make_hud_panel(summary, buff=0.35).move_to(ORIGIN)
        self.play(FadeIn(summary_panel), run_time=1.2)
        self.wait(4.5)
        self.play(FadeOut(summary_panel), run_time=1.0)


# -----------------------------------------------------------------------------
# Standalone Single-Act & Master Combined Scene Classes
# -----------------------------------------------------------------------------
class Act1DataFittingProjection(BaseLeastSquaresRidgeScene):
    def construct(self):
        self.run_act1()


class Act2RidgeTradeoffSVD(BaseLeastSquaresRidgeScene):
    def construct(self):
        self.run_act2()


class Act3ConstrainedKKT(BaseLeastSquaresRidgeScene):
    def construct(self):
        self.run_act3()


class Act4VandermondeStackedQR(BaseLeastSquaresRidgeScene):
    def construct(self):
        self.run_act4()


class LeastSquaresRidgeScene(BaseLeastSquaresRidgeScene):
    def construct(self):
        self.run_act1()
        self.run_act2()
        self.run_act3()
        self.run_act4()
