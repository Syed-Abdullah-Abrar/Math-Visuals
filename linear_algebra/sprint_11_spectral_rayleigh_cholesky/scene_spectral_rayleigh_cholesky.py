"""
Sprint 11: Spectral Theorem, Rayleigh Quotient & Cholesky Factorization (ManimCE v0.18+)
Curriculum: Linear Algebra & Theoretical CS / Machine Learning Foundations
References: MML §4.2–4.4 | Murphy PML §7.4.3–7.4.4, §7.4.8, §7.6.3 | Kreyszig §8.4 | GATE CS/DA

This production script implements the 4-act pedagogical narrative:
- Act 1: Skewed vs Orthogonal Eigenvectors & Spectral Outer-Product Sum (2D)
- Act 2: 3D Quadratic Forms z = x^T S x across SPD, Indefinite, and PSD (3D)
- Act 3: Rayleigh Quotient & Courant-Fischer Min-Max Bounds on S^1 (2D)
- Act 4: Cholesky S = L L^T Gaussian Whitening & Near-PSD Jitter Injection (2D)

Render Commands:
    Preview Low-Res:   manim -pql linear_algebra/sprint_11_spectral_rayleigh_cholesky/scene_spectral_rayleigh_cholesky.py SpectralRayleighCholeskyScene
    Headless Low-Res:  manim -ql linear_algebra/sprint_11_spectral_rayleigh_cholesky/scene_spectral_rayleigh_cholesky.py SpectralRayleighCholeskyScene
    Production Hi-Res: manim -pqh linear_algebra/sprint_11_spectral_rayleigh_cholesky/scene_spectral_rayleigh_cholesky.py SpectralRayleighCholeskyScene
    Headless Hi-Res:   manim -qh linear_algebra/sprint_11_spectral_rayleigh_cholesky/scene_spectral_rayleigh_cholesky.py SpectralRayleighCholeskyScene
    Single Act Test:   manim -ql linear_algebra/sprint_11_spectral_rayleigh_cholesky/scene_spectral_rayleigh_cholesky.py Act1SkewedVsOrthogonal
"""

from __future__ import annotations

import math
import numpy as np
from manim import *

# -----------------------------------------------------------------------------
# Semantic Color Palette (Exact Sprint Contract)
# -----------------------------------------------------------------------------
I_HAT_COLOR = "#83C167"
J_HAT_COLOR = "#FC6255"
K_HAT_COLOR = "#58C4DD"
VEC_COLOR = "#FFFF00"
SUBSPACE_COLOR = "#29ABCA"
ERROR_COLOR = "#FF862F"
AREA_COLOR = "#9A72AC"

GHOST_COLOR = "#414868"
ORIGIN_COLOR = "#FFFFFF"
BG_COLOR = "#1C1C24"
PANEL_BORDER = "#414868"
TEXT_COLOR = "#ECEFF4"
MUTED_TEXT = "#7AA2F7"

# -----------------------------------------------------------------------------
# Dynamic NumPy Mathematical Constants & Pre-Flight Invariant Checks
# -----------------------------------------------------------------------------
# Act 1: Non-symmetric skewed matrix vs Symmetric SPD matrix
A_SKEW = np.array([[2.0, 1.2], [0.3, 1.1]], dtype=float)
S_SYM = np.array([[2.2, 0.9], [0.9, 1.3]], dtype=float)

EIGS_SKEW, VECS_SKEW = np.linalg.eig(A_SKEW)
# Sort descending for consistent ordering
_idx_skew = np.argsort(np.real(EIGS_SKEW))[::-1]
EIGS_SKEW = np.real(EIGS_SKEW[_idx_skew])
VECS_SKEW = np.real(VECS_SKEW[:, _idx_skew])
for _k in range(2):
    if VECS_SKEW[0, _k] < 0:
        VECS_SKEW[:, _k] *= -1.0

SKEW_ANGLE_DEG = math.degrees(
    math.acos(float(np.clip(np.dot(VECS_SKEW[:, 0], VECS_SKEW[:, 1]), -1.0, 1.0)))
)

EIGS_SYM, Q_SYM = np.linalg.eigh(S_SYM)  # ascending: [lam_min, lam_max]
LAM_MIN = float(EIGS_SYM[0])
LAM_MAX = float(EIGS_SYM[1])
Q_MIN = Q_SYM[:, 0].copy()
Q_MAX = Q_SYM[:, 1].copy()
if Q_MAX[0] < 0:
    Q_MAX *= -1.0
if Q_MIN[1] < 0:
    Q_MIN *= -1.0
# Rebuild orthonormal Q in (q_max, q_min) or keep ascending Q_SYM
Q_ORTH = np.column_stack([Q_MIN, Q_MAX])

# Act 2: 3D Quadratic Form Matrices sharing eigenbasis Q_ORTH
LAM_SPD = (0.90, 0.45)
LAM_INDEF = (0.90, -0.65)
LAM_PSD = (0.90, 0.00)
S_QF_SPD = Q_ORTH @ np.diag([LAM_SPD[1], LAM_SPD[0]]) @ Q_ORTH.T
S_QF_INDEF = Q_ORTH @ np.diag([LAM_INDEF[1], LAM_INDEF[0]]) @ Q_ORTH.T
S_QF_PSD = Q_ORTH @ np.diag([LAM_PSD[1], LAM_PSD[0]]) @ Q_ORTH.T

# Act 4: Cholesky & Near-PSD Jitter Stress-Test
L_CHOL = np.linalg.cholesky(S_SYM)
N_GAUSS_SAMPLES = 48
_RNG = np.random.default_rng(1104)
Z_ISO_SAMPLES = _RNG.normal(0.0, 0.68, size=(N_GAUSS_SAMPLES, 2))
# Keep samples well inside viewport
Z_ISO_SAMPLES = np.clip(Z_ISO_SAMPLES, -1.65, 1.65)
X_CORR_SAMPLES = Z_ISO_SAMPLES @ L_CHOL.T

DEG_MIN_EIG = -1e-15
JITTER_EPS = 1e-6
_Sigma_raw = Q_ORTH @ np.diag([DEG_MIN_EIG, 2.0]) @ Q_ORTH.T
SIGMA_DEG = 0.5 * (_Sigma_raw + _Sigma_raw.T)
SIGMA_JITTER = SIGMA_DEG + JITTER_EPS * np.eye(2)
L_JITTER = np.linalg.cholesky(SIGMA_JITTER)

# Pre-flight mathematical verification assertions
assert np.allclose(S_SYM, S_SYM.T, atol=1e-15)
assert np.allclose(Q_ORTH.T @ Q_ORTH, np.eye(2), atol=1e-14)
assert np.allclose(S_SYM, Q_ORTH @ np.diag([LAM_MIN, LAM_MAX]) @ Q_ORTH.T, atol=1e-14)
assert np.allclose(
    S_SYM,
    LAM_MIN * np.outer(Q_MIN, Q_MIN) + LAM_MAX * np.outer(Q_MAX, Q_MAX),
    atol=1e-14,
)
assert abs(SKEW_ANGLE_DEG - 90.0) > 20.0
assert np.allclose(L_CHOL @ L_CHOL.T, S_SYM, atol=1e-14)
assert float(np.min(np.linalg.eigvalsh(SIGMA_DEG))) <= 0.0
assert float(np.min(np.linalg.eigvalsh(SIGMA_JITTER))) > 0.0
assert np.allclose(L_JITTER @ L_JITTER.T, SIGMA_JITTER, atol=1e-14)


# -----------------------------------------------------------------------------
# Geometric & HUD Helper Functions
# -----------------------------------------------------------------------------
def rayleigh_quotient(S: np.ndarray, u: np.ndarray) -> float:
    """Compute exact Rayleigh quotient R(u) = (u^T S u) / (u^T u)."""
    denom = float(np.dot(u, u))
    if denom < 1e-15:
        return 0.0
    return float(u @ S @ u) / denom


def safe_right_angle(
    p_origin: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    length: float = 0.22,
    color: str = SUBSPACE_COLOR,
    stroke_width: float = 2.2,
) -> VMobject:
    """Guarded RightAngle marker preventing zero-length or non-orthogonal crashes."""
    d1 = p1[:2] - p_origin[:2]
    d2 = p2[:2] - p_origin[:2]
    n1 = float(np.linalg.norm(d1))
    n2 = float(np.linalg.norm(d2))
    if n1 < 1e-4 or n2 < 1e-4:
        return VMobject()
    u1 = d1 / n1
    u2 = d2 / n2
    if abs(float(np.dot(u1, u2))) > 1e-3:
        return VMobject()
    l1 = Line(p_origin, p_origin + np.array([u1[0], u1[1], 0.0]))
    l2 = Line(p_origin, p_origin + np.array([u2[0], u2[1], 0.0]))
    return RightAngle(l1, l2, length=length, quadrant=(1, 1), color=color, stroke_width=stroke_width)


def safe_angle_arc(
    p_origin: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    radius: float = 0.34,
    color: str = ERROR_COLOR,
    stroke_width: float = 2.4,
) -> VMobject:
    """Draws shortest signed angle arc in [-pi, pi]."""
    d1 = p1[:2] - p_origin[:2]
    d2 = p2[:2] - p_origin[:2]
    if np.linalg.norm(d1) < 1e-4 or np.linalg.norm(d2) < 1e-4:
        return VMobject()
    a1 = math.atan2(float(d1[1]), float(d1[0]))
    a2 = math.atan2(float(d2[1]), float(d2[0]))
    delta = (a2 - a1 + math.pi) % (2.0 * math.pi) - math.pi
    if abs(delta) < 1e-3:
        return VMobject()
    return Arc(
        radius=radius,
        start_angle=a1,
        angle=delta,
        arc_center=p_origin,
        color=color,
        stroke_width=stroke_width,
    )


def make_hud_panel(
    content: Mobject,
    buff: float = 0.2,
    fill_color: str = BLACK,
    fill_opacity: float = 0.88,
    corner_radius: float = 0.1,
    stroke_color: str = PANEL_BORDER,
    stroke_width: float = 1.5,
    min_width: float = 0.0,
    min_height: float = 0.0,
) -> VGroup:
    """Wraps any mobject in a dark rounded HUD card per Sprint contract."""
    w = max(content.width + 2.0 * buff, min_width)
    h = max(content.height + 2.0 * buff, min_height)
    bg = RoundedRectangle(
        corner_radius=corner_radius,
        width=w,
        height=h,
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


# -----------------------------------------------------------------------------
# Base Scene Class (Hybrid 2D/3D ThreeDScene)
# -----------------------------------------------------------------------------
class BaseSpectralRayleighCholeskyScene(ThreeDScene):
    """Base ThreeDScene starting flat for 2D acts and orbiting only in Act 2."""

    def setup(self):
        super().setup()
        self.camera.background_color = BG_COLOR
        self.set_camera_orientation(phi=0.0, theta=-90.0 * DEGREES)

    def pin_hud(self, panel: Mobject, corner=UL, buff: float = 0.2) -> Mobject:
        panel.to_corner(corner, buff=buff)
        self.add_fixed_in_frame_mobjects(panel)
        return panel

    def unpin_hud(self, *panels: Mobject):
        if panels:
            self.remove_fixed_in_frame_mobjects(*panels)
            self.remove(*panels)

    def create_ghost_plane(
        self,
        center: np.ndarray,
        x_range=(-2.5, 2.5, 1),
        y_range=(-2.0, 2.0, 1),
        x_length: float = 4.5,
        y_length: float = 3.6,
    ) -> NumberPlane:
        """Dimmed static ghost grid behind transforming NumberPlanes (stroke_opacity=0.22)."""
        plane = NumberPlane(
            x_range=list(x_range),
            y_range=list(y_range),
            x_length=x_length,
            y_length=y_length,
            background_line_style={
                "stroke_color": GHOST_COLOR,
                "stroke_width": 1.0,
                "stroke_opacity": 0.22,
            },
            faded_line_style={
                "stroke_color": GHOST_COLOR,
                "stroke_width": 0.5,
                "stroke_opacity": 0.12,
            },
            axis_config={"stroke_opacity": 0.28, "stroke_width": 1.0},
        ).move_to(center)
        plane.set_z_index(1)
        return plane

    def create_active_plane(
        self,
        center: np.ndarray,
        x_range=(-2.5, 2.5, 1),
        y_range=(-2.0, 2.0, 1),
        x_length: float = 4.5,
        y_length: float = 3.6,
    ) -> NumberPlane:
        """Active foreground NumberPlane for matrix deformations."""
        plane = NumberPlane(
            x_range=list(x_range),
            y_range=list(y_range),
            x_length=x_length,
            y_length=y_length,
            background_line_style={
                "stroke_color": TEAL_E,
                "stroke_width": 1.0,
                "stroke_opacity": 0.42,
            },
            faded_line_style={
                "stroke_color": TEAL_E,
                "stroke_width": 0.5,
                "stroke_opacity": 0.18,
            },
        ).move_to(center)
        plane.set_z_index(2)
        return plane

    def create_arrow_in_plane(
        self,
        plane: NumberPlane,
        coords: np.ndarray,
        color: str,
        stroke_width: float = 3.5,
    ) -> Arrow:
        return Arrow(
            plane.c2p(0.0, 0.0),
            plane.c2p(float(coords[0]), float(coords[1])),
            buff=0,
            color=color,
            stroke_width=stroke_width,
            max_tip_length_to_length_ratio=0.22,
            max_stroke_width_to_length_ratio=5.0,
        )

    # -------------------------------------------------------------------------
    # Act 1: Skewed vs Orthogonal Eigenvectors (2D Flat)
    # -------------------------------------------------------------------------
    def run_act1(self):
        self.stop_ambient_camera_rotation()
        self.set_camera_orientation(phi=0.0, theta=-90.0 * DEGREES)

        title_panel = self.pin_hud(
            make_hud_panel(
                VGroup(
                    Text("Act 1: Skewed vs. Orthogonal Eigenvectors", font_size=18, color=TEXT_COLOR, weight=BOLD),
                    Text("Spectral Theorem: Symmetric S = Q Lambda Q^T", font_size=13, color=MUTED_TEXT),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
            ),
            corner=UL,
        )
        ur_panel = self.pin_hud(
            make_hud_panel(
                MathTex(
                    r"A = \begin{bmatrix} 2.0 & 1.2 \\ 0.3 & 1.1 \end{bmatrix}"
                    r"\;\text{ vs }\;"
                    r"S = \begin{bmatrix} 2.2 & 0.9 \\ 0.9 & 1.3 \end{bmatrix}",
                    font_size=16,
                    color=TEXT_COLOR,
                )
            ),
            corner=UR,
        )

        left_center = LEFT * 3.35 + DOWN * 0.15
        right_center = RIGHT * 3.35 + DOWN * 0.15

        ghost_l = self.create_ghost_plane(
            left_center, x_range=(-2.5, 2.5, 1), y_range=(-2.0, 2.0, 1), x_length=4.25, y_length=3.4
        )
        ghost_r = self.create_ghost_plane(
            right_center, x_range=(-2.5, 2.5, 1), y_range=(-2.0, 2.0, 1), x_length=4.25, y_length=3.4
        )
        plane_l = self.create_active_plane(
            left_center, x_range=(-1.2, 1.2, 0.6), y_range=(-1.2, 1.2, 0.6), x_length=2.04, y_length=2.04
        )
        plane_r = self.create_active_plane(
            right_center, x_range=(-1.2, 1.2, 0.6), y_range=(-1.2, 1.2, 0.6), x_length=2.04, y_length=2.04
        )

        lbl_l = Text("Non-Symmetric A (Skewed Eigenlines)", font_size=14, color=ERROR_COLOR, weight=BOLD).next_to(
            ghost_l, UP, buff=0.14
        )
        lbl_r = Text("Symmetric S = S^T (Orthogonal Q)", font_size=14, color=I_HAT_COLOR, weight=BOLD).next_to(
            ghost_r, UP, buff=0.14
        )

        # Eigenlines (infinite-style segments across plane)
        v1, v2 = VECS_SKEW[:, 0], VECS_SKEW[:, 1]
        q1, q2 = Q_MAX, Q_MIN  # q1 is dominant (lam_max), q2 is minor (lam_min)

        line_v1 = DashedLine(ghost_l.c2p(*(-1.9 * v1)), ghost_l.c2p(*(1.9 * v1)), color=ERROR_COLOR, stroke_opacity=0.6)
        line_v2 = DashedLine(ghost_l.c2p(*(-1.9 * v2)), ghost_l.c2p(*(1.9 * v2)), color=VEC_COLOR, stroke_opacity=0.6)
        line_q1 = DashedLine(ghost_r.c2p(*(-1.9 * q1)), ghost_r.c2p(*(1.9 * q1)), color=I_HAT_COLOR, stroke_opacity=0.6)
        line_q2 = DashedLine(ghost_r.c2p(*(-1.9 * q2)), ghost_r.c2p(*(1.9 * q2)), color=J_HAT_COLOR, stroke_opacity=0.6)

        t_tracker = ValueTracker(0.0)

        def make_ellipse_l():
            t = t_tracker.get_value()
            M = (1.0 - t) * np.eye(2) + t * A_SKEW
            return ParametricFunction(
                lambda th: ghost_l.c2p(*(M @ np.array([math.cos(th), math.sin(th)]))),
                t_range=[0.0, TAU, 0.08],
                color=ERROR_COLOR,
                stroke_width=2.6,
            ).set_z_index(4)

        def make_ellipse_r():
            t = t_tracker.get_value()
            M = (1.0 - t) * np.eye(2) + t * S_SYM
            return ParametricFunction(
                lambda th: ghost_r.c2p(*(M @ np.array([math.cos(th), math.sin(th)]))),
                t_range=[0.0, TAU, 0.08],
                color=SUBSPACE_COLOR,
                stroke_width=2.6,
            ).set_z_index(4)

        arr_v1 = always_redraw(
            lambda: self.create_arrow_in_plane(
                ghost_l, ((1.0 - t_tracker.get_value()) + t_tracker.get_value() * EIGS_SKEW[0]) * v1, ERROR_COLOR
            ).set_z_index(6)
        )
        arr_v2 = always_redraw(
            lambda: self.create_arrow_in_plane(
                ghost_l, ((1.0 - t_tracker.get_value()) + t_tracker.get_value() * EIGS_SKEW[1]) * v2, VEC_COLOR
            ).set_z_index(6)
        )
        arr_q1 = always_redraw(
            lambda: self.create_arrow_in_plane(
                ghost_r, ((1.0 - t_tracker.get_value()) + t_tracker.get_value() * LAM_MAX) * q1, I_HAT_COLOR
            ).set_z_index(6)
        )
        arr_q2 = always_redraw(
            lambda: self.create_arrow_in_plane(
                ghost_r, ((1.0 - t_tracker.get_value()) + t_tracker.get_value() * LAM_MIN) * q2, J_HAT_COLOR
            ).set_z_index(6)
        )

        ell_l = always_redraw(make_ellipse_l)
        ell_r = always_redraw(make_ellipse_r)

        arc_skew = safe_angle_arc(ghost_l.c2p(0, 0), ghost_l.c2p(*v1), ghost_l.c2p(*v2), radius=0.45, color=ERROR_COLOR)
        ra_sym = safe_right_angle(ghost_r.c2p(0, 0), ghost_r.c2p(*q1), ghost_r.c2p(*q2), length=0.24, color=I_HAT_COLOR)

        dl_panel = self.pin_hud(
            make_hud_panel(
                MathTex(
                    rf"\angle(\mathbf{{v}}_1, \mathbf{{v}}_2) = {SKEW_ANGLE_DEG:.2f}^\circ \neq 90^\circ",
                    font_size=16,
                    color=ERROR_COLOR,
                ),
                stroke_color=ERROR_COLOR,
            ),
            corner=DL,
        )
        dr_panel = self.pin_hud(
            make_hud_panel(
                MathTex(
                    rf"\mathbf{{q}}_1^\top \mathbf{{q}}_2 = 0,\;\; \lambda_1={LAM_MAX:.2f},\; \lambda_2={LAM_MIN:.2f}",
                    font_size=16,
                    color=I_HAT_COLOR,
                ),
                stroke_color=I_HAT_COLOR,
            ),
            corner=DR,
        )

        self.play(
            FadeIn(title_panel),
            FadeIn(ur_panel),
            FadeIn(dl_panel),
            FadeIn(dr_panel),
            FadeIn(ghost_l),
            FadeIn(ghost_r),
            Create(plane_l),
            Create(plane_r),
            FadeIn(lbl_l),
            FadeIn(lbl_r),
            run_time=1.2,
        )
        self.wait(2.2)
        self.play(
            Create(line_v1),
            Create(line_v2),
            Create(line_q1),
            Create(line_q2),
            Create(arc_skew),
            Create(ra_sym),
            FadeIn(ell_l),
            FadeIn(ell_r),
            FadeIn(arr_v1),
            FadeIn(arr_v2),
            FadeIn(arr_q1),
            FadeIn(arr_q2),
            run_time=1.3,
        )
        self.wait(2.2)

        # Deform space continuously while ghost grids stay behind
        self.play(
            t_tracker.animate.set_value(1.0),
            plane_l.animate.apply_matrix(A_SKEW, about_point=ghost_l.c2p(0, 0)),
            plane_r.animate.apply_matrix(S_SYM, about_point=ghost_r.c2p(0, 0)),
            run_time=5.0,
            rate_func=smooth,
        )
        self.wait(2.8)

        # Morph UR HUD to spectral outer-product sum
        ur_spectral = make_hud_panel(
            MathTex(
                r"S = Q \Lambda Q^\top = \lambda_1 \mathbf{q}_1 \mathbf{q}_1^\top + \lambda_2 \mathbf{q}_2 \mathbf{q}_2^\top",
                font_size=16,
                color=I_HAT_COLOR,
            ),
            stroke_color=I_HAT_COLOR,
        )
        self.play(FadeOut(ur_panel), run_time=0.4)
        self.unpin_hud(ur_panel)
        ur_panel = self.pin_hud(ur_spectral, corner=UR)
        self.play(FadeIn(ur_panel), Indicate(arr_q1, color=I_HAT_COLOR), Indicate(arr_q2, color=J_HAT_COLOR), run_time=1.8)
        self.wait(3.2)

        for mob in [ell_l, ell_r, arr_v1, arr_v2, arr_q1, arr_q2]:
            mob.clear_updaters()

        act1_canvas = VGroup(
            ghost_l, ghost_r, plane_l, plane_r, lbl_l, lbl_r,
            line_v1, line_v2, line_q1, line_q2, arc_skew, ra_sym,
            ell_l, ell_r, arr_v1, arr_v2, arr_q1, arr_q2,
        )
        self.play(
            FadeOut(act1_canvas),
            FadeOut(title_panel),
            FadeOut(ur_panel),
            FadeOut(dl_panel),
            FadeOut(dr_panel),
            run_time=0.9,
        )
        self.unpin_hud(title_panel, ur_panel, dl_panel, dr_panel)

    # -------------------------------------------------------------------------
    # Act 2: 3D Quadratic Forms z = x^T S x & Definiteness (3D Camera Act)
    # -------------------------------------------------------------------------
    def run_act2(self):
        self.stop_ambient_camera_rotation()
        self.move_camera(phi=65.0 * DEGREES, theta=-45.0 * DEGREES, run_time=1.5)

        title_panel = self.pin_hud(
            make_hud_panel(
                VGroup(
                    Text("Act 2: 3D Quadratic Forms & Definiteness", font_size=18, color=TEXT_COLOR, weight=BOLD),
                    Text("Curvature of z = x^T S x follows eigenvalue signs", font_size=13, color=MUTED_TEXT),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
            ),
            corner=UL,
        )
        ur_panel = self.pin_hud(
            make_hud_panel(
                MathTex(
                    r"z = \mathbf{x}^\top S \mathbf{x} = \lambda_1 (\mathbf{q}_1^\top \mathbf{x})^2 + \lambda_2 (\mathbf{q}_2^\top \mathbf{x})^2",
                    font_size=16,
                    color=TEXT_COLOR,
                )
            ),
            corner=UR,
        )

        axes3d = ThreeDAxes(
            x_range=[-2, 2, 1],
            y_range=[-2, 2, 1],
            z_range=[-2, 2.5, 1],
            x_length=5.0,
            y_length=5.0,
            z_length=3.8,
            axis_config={"color": "#4C566A", "stroke_width": 1.4},
        ).shift(DOWN * 0.25)

        origin_dot3d = Dot3D(point=axes3d.c2p(0, 0, 0), radius=0.07, color=ORIGIN_COLOR, resolution=(6, 6))

        def make_qf_surface(S_mat: np.ndarray, colors: list[str]) -> Surface:
            return Surface(
                lambda u, v: axes3d.c2p(
                    u,
                    v,
                    float(np.array([u, v]) @ S_mat @ np.array([u, v])),
                ),
                u_range=[-1.1, 1.1],
                v_range=[-1.1, 1.1],
                resolution=(14, 14),
                fill_opacity=0.78,
                checkerboard_colors=colors,
                stroke_color=BG_COLOR,
                stroke_width=0.6,
            )

        surf = make_qf_surface(S_QF_SPD, [I_HAT_COLOR, SUBSPACE_COLOR])
        surf_indef = make_qf_surface(S_QF_INDEF, [ERROR_COLOR, AREA_COLOR])
        surf_psd = make_qf_surface(S_QF_PSD, [VEC_COLOR, SUBSPACE_COLOR])

        lam2_tracker = ValueTracker(LAM_SPD[1])
        lam2_num = DecimalNumber(LAM_SPD[1], num_decimal_places=2, include_sign=True, font_size=16, color=VEC_COLOR).set_z_index(12)
        lam2_num.add_updater(
            lambda m: (
                m.set_value(lam2_tracker.get_value()),
                m.set_z_index(12),
                self.camera.add_fixed_in_frame_mobjects(m),
            )
        )

        dl_panel = self.pin_hud(
            make_hud_panel(
                VGroup(
                    MathTex(rf"\lambda_1 = +{LAM_SPD[0]:.2f}", font_size=16, color=I_HAT_COLOR),
                    VGroup(MathTex(r"\lambda_2 =", font_size=16, color=TEXT_COLOR), lam2_num).arrange(RIGHT, buff=0.08),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
                min_width=2.6,
            ),
            corner=DL,
        )

        dr_spd = self.pin_hud(
            make_hud_panel(
                VGroup(
                    Text("SPD: Convex Bowl", font_size=15, color=I_HAT_COLOR, weight=BOLD),
                    MathTex(r"\lambda_1, \lambda_2 > 0 \implies \mathbf{x}^\top S \mathbf{x} > 0", font_size=14, color=TEXT_COLOR),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.05),
                stroke_color=I_HAT_COLOR,
            ),
            corner=DR,
        )

        self.play(
            FadeIn(title_panel),
            FadeIn(ur_panel),
            FadeIn(dl_panel),
            FadeIn(dr_spd),
            Create(axes3d),
            FadeIn(origin_dot3d),
            Create(surf),
            run_time=1.6,
        )
        # Active camera sweep without ambient rotation during static wait
        self.move_camera(phi=62.0 * DEGREES, theta=-18.0 * DEGREES, run_time=2.5)
        self.wait(3.0)

        # Morph SPD -> Indefinite Saddle
        dr_indef = make_hud_panel(
            VGroup(
                Text("Indefinite: Hyperbolic Saddle", font_size=15, color=ERROR_COLOR, weight=BOLD),
                MathTex(r"\lambda_1 > 0 > \lambda_2 \implies \text{mixed curvature}", font_size=14, color=TEXT_COLOR),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05),
            stroke_color=ERROR_COLOR,
        )
        self.play(FadeOut(dr_spd), run_time=0.4)
        self.unpin_hud(dr_spd)
        dr_panel = self.pin_hud(dr_indef, corner=DR)
        self.play(
            FadeIn(dr_panel),
            Transform(surf, surf_indef),
            lam2_tracker.animate.set_value(LAM_INDEF[1]),
            run_time=3.2,
            rate_func=smooth,
        )
        self.move_camera(phi=66.0 * DEGREES, theta=-55.0 * DEGREES, run_time=2.2)
        self.wait(3.0)

        # Morph Indefinite -> PSD Parabolic Trough
        dr_psd = make_hud_panel(
            VGroup(
                Text("PSD: Parabolic Trough", font_size=15, color=VEC_COLOR, weight=BOLD),
                MathTex(r"\lambda_1 > 0,\; \lambda_2 = 0 \implies \text{flat null line}", font_size=14, color=TEXT_COLOR),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05),
            stroke_color=VEC_COLOR,
        )
        self.play(FadeOut(dr_panel), run_time=0.4)
        self.unpin_hud(dr_panel)
        dr_panel = self.pin_hud(dr_psd, corner=DR)
        self.play(
            FadeIn(dr_panel),
            Transform(surf, surf_psd),
            lam2_tracker.animate.set_value(LAM_PSD[1]),
            run_time=3.0,
            rate_func=smooth,
        )
        self.wait(3.2)

        lam2_num.clear_updaters()
        self.play(
            FadeOut(VGroup(axes3d, origin_dot3d, surf)),
            FadeOut(title_panel),
            FadeOut(ur_panel),
            FadeOut(dl_panel),
            FadeOut(dr_panel),
            run_time=0.9,
        )
        self.unpin_hud(title_panel, ur_panel, dl_panel, dr_panel, lam2_num)
        self.move_camera(phi=0.0, theta=-90.0 * DEGREES, run_time=1.2)

    # -------------------------------------------------------------------------
    # Act 3: Rayleigh Quotient & Courant-Fischer Min-Max (2D Flat)
    # -------------------------------------------------------------------------
    def run_act3(self):
        self.stop_ambient_camera_rotation()
        self.set_camera_orientation(phi=0.0, theta=-90.0 * DEGREES)

        title_panel = self.pin_hud(
            make_hud_panel(
                VGroup(
                    Text("Act 3: Rayleigh Quotient & Courant-Fischer", font_size=18, color=TEXT_COLOR, weight=BOLD),
                    Text("Extrema on S^1 occur strictly at eigenvectors +-q_1, +-q_2", font_size=13, color=MUTED_TEXT),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
            ),
            corner=UL,
        )

        # Color-coded algebraic morph with set_color_by_tex
        ur_qf = MathTex(r"f(", r"\mathbf{x}", r") = ", r"\mathbf{x}", r"^\top ", r"S", r" ", r"\mathbf{x}", font_size=17, color=TEXT_COLOR)
        ur_qf.set_color_by_tex(r"\mathbf{x}", VEC_COLOR)
        ur_qf.set_color_by_tex("S", SUBSPACE_COLOR)

        ur_ray = MathTex(
            r"R(", r"\mathbf{u}", r") = \frac{", r"\mathbf{u}", r"^\top ", r"S", r" ", r"\mathbf{u}", r"}{", r"\mathbf{u}", r"^\top ", r"\mathbf{u}", r"} \in [",
            r"\lambda_{\min}", r", ", r"\lambda_{\max}", r"]",
            font_size=16,
            color=TEXT_COLOR,
        )
        ur_ray.set_color_by_tex(r"\mathbf{u}", VEC_COLOR)
        ur_ray.set_color_by_tex("S", SUBSPACE_COLOR)
        ur_ray.set_color_by_tex(r"\lambda_{\min}", J_HAT_COLOR)
        ur_ray.set_color_by_tex(r"\lambda_{\max}", I_HAT_COLOR)

        ur_panel = self.pin_hud(make_hud_panel(ur_qf), corner=UR)

        left_center = LEFT * 3.15 + DOWN * 0.12
        ghost_l = self.create_ghost_plane(left_center, x_range=(-3, 3, 1), y_range=(-3, 3, 1), x_length=4.4, y_length=4.4)
        plane_l = self.create_active_plane(left_center, x_range=(-3, 3, 1), y_range=(-3, 3, 1), x_length=4.4, y_length=4.4)
        r_unit = float(np.linalg.norm(ghost_l.c2p(1.0, 0.0) - ghost_l.c2p(0.0, 0.0)))
        unit_circle = DashedVMobject(Circle(radius=r_unit, color=GHOST_COLOR, stroke_width=2.0).move_to(ghost_l.c2p(0, 0)), num_dashes=32)

        eig_q1_arr = self.create_arrow_in_plane(ghost_l, Q_MAX, I_HAT_COLOR, stroke_width=2.4).set_opacity(0.65)
        eig_q2_arr = self.create_arrow_in_plane(ghost_l, Q_MIN, J_HAT_COLOR, stroke_width=2.4).set_opacity(0.65)
        ra_eig = safe_right_angle(ghost_l.c2p(0, 0), ghost_l.c2p(*Q_MAX), ghost_l.c2p(*Q_MIN), length=0.20, color=SUBSPACE_COLOR)

        # Synchronized 2D HUD plot of R(theta) on the right
        plot_axes = Axes(
            x_range=[0.0, TAU, PI / 2.0],
            y_range=[0.0, 3.3, 0.5],
            x_length=4.7,
            y_length=3.3,
            axis_config={"color": TEXT_COLOR, "stroke_width": 1.6, "include_tip": True},
        ).move_to(RIGHT * 3.15 + DOWN * 0.15)
        x_lbl = MathTex(r"\theta", font_size=16, color=TEXT_COLOR).next_to(plot_axes.x_axis, RIGHT, buff=0.1)
        y_lbl = MathTex(r"R(\mathbf{u})", font_size=16, color=VEC_COLOR).next_to(plot_axes.y_axis, UP, buff=0.1)

        max_line = DashedLine(plot_axes.c2p(0.0, LAM_MAX), plot_axes.c2p(TAU, LAM_MAX), color=I_HAT_COLOR, stroke_width=1.8)
        min_line = DashedLine(plot_axes.c2p(0.0, LAM_MIN), plot_axes.c2p(TAU, LAM_MIN), color=J_HAT_COLOR, stroke_width=1.8)
        max_lbl = MathTex(rf"\lambda_{{\max}}={LAM_MAX:.2f}", font_size=13, color=I_HAT_COLOR).next_to(max_line, UP, buff=0.05).align_to(max_line, RIGHT)
        min_lbl = MathTex(rf"\lambda_{{\min}}={LAM_MIN:.2f}", font_size=13, color=J_HAT_COLOR).next_to(min_line, DOWN, buff=0.05).align_to(min_line, RIGHT)

        theta_tracker = ValueTracker(0.0)

        def current_u():
            th = theta_tracker.get_value()
            return np.array([math.cos(th), math.sin(th)], dtype=float)

        u_arrow = always_redraw(lambda: self.create_arrow_in_plane(ghost_l, current_u(), VEC_COLOR, stroke_width=3.6).set_z_index(7))
        Su_arrow = always_redraw(lambda: self.create_arrow_in_plane(ghost_l, S_SYM @ current_u(), SUBSPACE_COLOR, stroke_width=3.2).set_z_index(6))

        ray_curve = always_redraw(
            lambda: plot_axes.plot(
                lambda th: rayleigh_quotient(S_SYM, np.array([math.cos(th), math.sin(th)])),
                x_range=[0.0, max(theta_tracker.get_value(), 0.02), 0.05],
                color=VEC_COLOR,
                stroke_width=2.8,
            )
        )
        ray_dot = always_redraw(
            lambda: Dot(
                plot_axes.c2p(theta_tracker.get_value(), rayleigh_quotient(S_SYM, current_u())),
                radius=0.075,
                color=VEC_COLOR,
            ).set_z_index(8)
        )

        r_num = DecimalNumber(rayleigh_quotient(S_SYM, np.array([1.0, 0.0])), num_decimal_places=3, font_size=16, color=VEC_COLOR).set_z_index(12)
        r_num.add_updater(
            lambda m: (
                m.set_value(rayleigh_quotient(S_SYM, current_u())),
                m.set_z_index(12),
                self.camera.add_fixed_in_frame_mobjects(m),
            )
        )
        dl_panel = self.pin_hud(
            make_hud_panel(
                VGroup(MathTex(r"R(\mathbf{u}) =", font_size=16, color=TEXT_COLOR), r_num).arrange(RIGHT, buff=0.08),
                min_width=2.8,
            ),
            corner=DL,
        )
        dr_panel = self.pin_hud(
            make_hud_panel(
                MathTex(
                    rf"{LAM_MIN:.2f} \le R(\mathbf{{u}}) \le {LAM_MAX:.2f}",
                    font_size=16,
                    color=SUBSPACE_COLOR,
                ),
                stroke_color=SUBSPACE_COLOR,
            ),
            corner=DR,
        )

        self.play(
            FadeIn(title_panel),
            FadeIn(ur_panel),
            FadeIn(dl_panel),
            FadeIn(dr_panel),
            FadeIn(ghost_l),
            Create(plane_l),
            Create(unit_circle),
            Create(eig_q1_arr),
            Create(eig_q2_arr),
            Create(ra_eig),
            Create(plot_axes),
            FadeIn(x_lbl),
            FadeIn(y_lbl),
            Create(max_line),
            Create(min_line),
            FadeIn(max_lbl),
            FadeIn(min_lbl),
            run_time=1.2,
        )
        self.wait(2.0)

        # Morph UR equation to Rayleigh quotient
        self.play(FadeOut(ur_panel), run_time=0.4)
        self.unpin_hud(ur_panel)
        ur_panel = self.pin_hud(make_hud_panel(ur_ray), corner=UR)
        self.play(FadeIn(ur_panel), FadeIn(u_arrow), FadeIn(Su_arrow), FadeIn(ray_curve), FadeIn(ray_dot), run_time=1.0)
        self.wait(1.8)

        # Sweep u(theta) around full unit circle
        self.play(theta_tracker.animate.set_value(TAU), run_time=9.0, rate_func=linear)
        extrema_dots = VGroup()
        for q_vec, val, col in [(Q_MAX, LAM_MAX, I_HAT_COLOR), (Q_MIN, LAM_MIN, J_HAT_COLOR)]:
            for sign in (1.0, -1.0):
                ang = math.atan2(float(sign * q_vec[1]), float(sign * q_vec[0])) % TAU
                extrema_dots.add(Dot(plot_axes.c2p(ang, val), radius=0.075, color=col))
        self.play(FadeIn(extrema_dots), run_time=0.8)
        self.wait(3.2)

        for mob in [u_arrow, Su_arrow, ray_curve, ray_dot, r_num]:
            mob.clear_updaters()

        act3_canvas = VGroup(
            ghost_l, plane_l, unit_circle, eig_q1_arr, eig_q2_arr, ra_eig,
            plot_axes, x_lbl, y_lbl, max_line, min_line, max_lbl, min_lbl,
            u_arrow, Su_arrow, ray_curve, ray_dot, extrema_dots,
        )
        self.play(
            FadeOut(act3_canvas),
            FadeOut(title_panel),
            FadeOut(ur_panel),
            FadeOut(dl_panel),
            FadeOut(dr_panel),
            run_time=0.9,
        )
        self.unpin_hud(title_panel, ur_panel, dl_panel, dr_panel, r_num)

    # -------------------------------------------------------------------------
    # Act 4: Cholesky S = L L^T & Near-PSD Jitter Injection (2D Flat)
    # -------------------------------------------------------------------------
    def run_act4(self):
        self.stop_ambient_camera_rotation()
        self.set_camera_orientation(phi=0.0, theta=-90.0 * DEGREES)

        title_panel = self.pin_hud(
            make_hud_panel(
                VGroup(
                    Text("Act 4: Cholesky S = L L^T & Jitter Recovery", font_size=18, color=TEXT_COLOR, weight=BOLD),
                    Text("Gaussian reparameterization & IEEE-754 near-PSD failure", font_size=13, color=MUTED_TEXT),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
            ),
            corner=UL,
        )
        ur_panel = self.pin_hud(
            make_hud_panel(
                MathTex(
                    r"\Sigma = L L^\top,\quad \mathbf{z} \sim \mathcal{N}(0, I) \implies \mathbf{x} = L\mathbf{z} \sim \mathcal{N}(0, \Sigma)",
                    font_size=15,
                    color=TEXT_COLOR,
                )
            ),
            corner=UR,
        )

        left_center = LEFT * 3.15 + DOWN * 0.15
        right_center = RIGHT * 3.15 + DOWN * 0.15

        ghost_l = self.create_ghost_plane(left_center, x_range=(-3, 3, 1), y_range=(-3, 3, 1), x_length=4.4, y_length=4.4)
        ghost_r = self.create_ghost_plane(right_center, x_range=(-3, 3, 1), y_range=(-3, 3, 1), x_length=4.4, y_length=4.4)
        plane_r = self.create_active_plane(right_center, x_range=(-3, 3, 1), y_range=(-3, 3, 1), x_length=4.4, y_length=4.4)

        lbl_l = Text("Isotropic z ~ N(0, I)", font_size=14, color=K_HAT_COLOR, weight=BOLD).next_to(ghost_l, UP, buff=0.14)
        lbl_r = Text("Correlated x = Lz ~ N(0, Sigma)", font_size=14, color=I_HAT_COLOR, weight=BOLD).next_to(ghost_r, UP, buff=0.14)

        # Circles on left, Cholesky-mapped covariance ellipses on right
        r_one = float(np.linalg.norm(ghost_l.c2p(1.0, 0.0) - ghost_l.c2p(0.0, 0.0)))
        circ_1 = Circle(radius=r_one, color=K_HAT_COLOR, stroke_width=2.0).move_to(ghost_l.c2p(0, 0))
        circ_2 = DashedVMobject(Circle(radius=2.0 * r_one, color=K_HAT_COLOR, stroke_width=1.4).move_to(ghost_l.c2p(0, 0)), num_dashes=32)

        ell_1 = ParametricFunction(
            lambda th: ghost_r.c2p(*(L_CHOL @ np.array([math.cos(th), math.sin(th)]))),
            t_range=[0.0, TAU, 0.08],
            color=I_HAT_COLOR,
            stroke_width=2.4,
        )
        ell_2 = DashedVMobject(
            ParametricFunction(
                lambda th: ghost_r.c2p(*(L_CHOL @ (2.0 * np.array([math.cos(th), math.sin(th)])))),
                t_range=[0.0, TAU, 0.08],
                color=I_HAT_COLOR,
                stroke_width=1.5,
            ),
            num_dashes=32,
        )

        dots_l = VGroup(*[Dot(ghost_l.c2p(float(z[0]), float(z[1])), radius=0.045, color=K_HAT_COLOR) for z in Z_ISO_SAMPLES])
        dots_r_start = VGroup(*[Dot(ghost_r.c2p(float(z[0]), float(z[1])), radius=0.045, color=VEC_COLOR) for z in Z_ISO_SAMPLES])
        dots_r_end = VGroup(*[Dot(ghost_r.c2p(float(x[0]), float(x[1])), radius=0.045, color=I_HAT_COLOR) for x in X_CORR_SAMPLES])

        dl_panel = self.pin_hud(
            make_hud_panel(
                MathTex(
                    rf"L = \begin{{bmatrix}} {L_CHOL[0,0]:.2f} & 0 \\ {L_CHOL[1,0]:.2f} & {L_CHOL[1,1]:.2f} \end{{bmatrix}}",
                    font_size=15,
                    color=I_HAT_COLOR,
                ),
                stroke_color=I_HAT_COLOR,
            ),
            corner=DL,
        )
        dr_panel = self.pin_hud(
            make_hud_panel(
                MathTex(r"L_{ii} > 0 \;\text{unique SPD factor}", font_size=15, color=TEXT_COLOR),
            ),
            corner=DR,
        )

        self.play(
            FadeIn(title_panel),
            FadeIn(ur_panel),
            FadeIn(dl_panel),
            FadeIn(dr_panel),
            FadeIn(ghost_l),
            FadeIn(ghost_r),
            Create(plane_r),
            FadeIn(lbl_l),
            FadeIn(lbl_r),
            Create(circ_1),
            Create(circ_2),
            FadeIn(dots_l),
            FadeIn(dots_r_start),
            run_time=1.2,
        )
        self.wait(2.2)
        self.play(
            Transform(dots_r_start, dots_r_end),
            plane_r.animate.apply_matrix(L_CHOL, about_point=ghost_r.c2p(0, 0)),
            Create(ell_1),
            Create(ell_2),
            run_time=3.8,
            rate_func=smooth,
        )
        self.wait(3.0)

        # Transition to Part B: Near-PSD LinAlgError & Jitter Recovery
        part1_canvas = VGroup(ghost_l, ghost_r, plane_r, lbl_l, lbl_r, circ_1, circ_2, ell_1, ell_2, dots_l, dots_r_start)
        self.play(FadeOut(part1_canvas), FadeOut(dl_panel), FadeOut(dr_panel), run_time=0.7)
        self.unpin_hud(dl_panel, dr_panel)

        # Dynamically verify LinAlgError
        chol_err_msg = "LinAlgError"
        try:
            np.linalg.cholesky(SIGMA_DEG)
        except np.linalg.LinAlgError as exc:
            chol_err_msg = str(exc)

        lam_deg_min = float(np.min(np.linalg.eigvalsh(SIGMA_DEG)))
        lam_jit_min = float(np.min(np.linalg.eigvalsh(SIGMA_JITTER)))

        err_card = make_hud_panel(
            VGroup(
                Text("IEEE-754 Near-PSD Failure", font_size=16, color=ERROR_COLOR, weight=BOLD),
                MathTex(rf"\lambda_{{\min}}(\Sigma_{{\text{{emp}}}}) \approx {lam_deg_min:.2e} < 0", font_size=15, color=TEXT_COLOR),
                Text(f"np.linalg.cholesky -> {chol_err_msg}", font_size=13, color=ERROR_COLOR),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.12),
            buff=0.22,
            stroke_color=ERROR_COLOR,
        ).move_to(LEFT * 3.0 + UP * 0.2)

        jit_card = make_hud_panel(
            VGroup(
                Text("Diagonal Jitter Recovery", font_size=16, color=I_HAT_COLOR, weight=BOLD),
                MathTex(r"\Sigma_{\text{reg}} = \Sigma_{\text{emp}} + 10^{-6} I", font_size=15, color=VEC_COLOR),
                MathTex(rf"\lambda_{{\min}}(\Sigma_{{\text{{reg}}}}) \approx {lam_jit_min:.2e} > 0", font_size=15, color=I_HAT_COLOR),
                Text("cholesky(Sigma_reg) SUCCEEDS (Q invariant)", font_size=13, color=I_HAT_COLOR),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.10),
            buff=0.22,
            stroke_color=I_HAT_COLOR,
        ).move_to(RIGHT * 3.0 + UP * 0.2)

        self.add_fixed_in_frame_mobjects(err_card, jit_card)
        self.play(FadeIn(err_card), run_time=1.0)
        self.wait(3.0)
        self.play(FadeIn(jit_card), run_time=1.0)
        self.wait(3.4)

        self.play(FadeOut(err_card), FadeOut(jit_card), run_time=0.7)
        self.unpin_hud(err_card, jit_card)

        summary_card = make_hud_panel(
            VGroup(
                Text("Sprint 11 Summary: Spectral, Rayleigh & Cholesky", font_size=18, color=VEC_COLOR, weight=BOLD),
                MathTex(r"1.\;\;S = S^\top \implies S = Q \Lambda Q^\top = \sum_i \lambda_i \mathbf{q}_i \mathbf{q}_i^\top,\;\; Q^\top Q = I", font_size=15, color=TEXT_COLOR),
                MathTex(r"2.\;\;\mathbf{x}^\top S \mathbf{x}:\; \text{SPD (bowl)} \to \text{Indef (saddle)} \to \text{PSD (trough)}", font_size=15, color=I_HAT_COLOR),
                MathTex(r"3.\;\;\lambda_{\min} \le R(\mathbf{u}) = \frac{\mathbf{u}^\top S \mathbf{u}}{\mathbf{u}^\top \mathbf{u}} \le \lambda_{\max}\; (\text{extrema at } \pm\mathbf{q}_i)", font_size=15, color=SUBSPACE_COLOR),
                MathTex(r"4.\;\;S = L L^\top\;(L_{ii}>0);\;\; \text{Jitter } \Sigma + \varepsilon I \text{ cures } \lambda_{\min} \approx -10^{-15}", font_size=15, color=ERROR_COLOR),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.14),
            buff=0.24,
            stroke_color=VEC_COLOR,
        ).move_to(ORIGIN)
        self.add_fixed_in_frame_mobjects(summary_card)
        self.play(FadeIn(summary_card), run_time=1.0)
        self.wait(4.0)

        self.play(FadeOut(summary_card), FadeOut(title_panel), FadeOut(ur_panel), run_time=0.8)
        self.unpin_hud(summary_card, title_panel, ur_panel)


# -----------------------------------------------------------------------------
# Standalone Single-Act & Master Scene Classes
# -----------------------------------------------------------------------------
class Act1SkewedVsOrthogonal(BaseSpectralRayleighCholeskyScene):
    def construct(self):
        self.run_act1()


class Act2QuadraticForms3D(BaseSpectralRayleighCholeskyScene):
    def construct(self):
        self.run_act2()


class Act3RayleighCourantFischer(BaseSpectralRayleighCholeskyScene):
    def construct(self):
        self.run_act3()


class Act4CholeskyAndJitter(BaseSpectralRayleighCholeskyScene):
    def construct(self):
        self.run_act4()


class SpectralRayleighCholeskyScene(BaseSpectralRayleighCholeskyScene):
    def construct(self):
        self.run_act1()
        self.run_act2()
        self.run_act3()
        self.run_act4()
