"""
Sprint 13: SVD Geometry (A = U Sigma V^T) & Polar Decomposition (ManimCE v0.18+)
Curriculum: Linear Algebra & Theoretical CS / Machine Learning Foundations
References: MML §4.5, Murphy PML §7.5.1-7.5.2 & §7.5.4, ILA Ch. 9, GATE DA PYQs

This production script implements the 4-act pedagogical narrative:
- Act 1: Universal Sphere-to-Ellipsoid Theorem (EVD Failure vs. Universal SVD A v_i = sigma_i u_i)
- Act 2: 3-Step Choreographed Warp (V^T -> Sigma -> U) via ValueTracker + always_redraw
- Act 3: Color-Coded SVD-EVD Bridge (A^T A, A A^T) & Four Fundamental Subspaces
- Act 4: 3D R^3 -> R^2 Collapse & Polar Decomposition (A = Q_rot P_SPD)

Render Commands:
    Preview Low-Res:   manim -pql linear_algebra/sprint_13_svd_geometry/scene_svd_geometry.py SVDGeometryScene
    Headless Low-Res:  manim -ql linear_algebra/sprint_13_svd_geometry/scene_svd_geometry.py SVDGeometryScene
    Production Hi-Res: manim -pqh linear_algebra/sprint_13_svd_geometry/scene_svd_geometry.py SVDGeometryScene
    Headless Hi-Res:   manim -qh linear_algebra/sprint_13_svd_geometry/scene_svd_geometry.py SVDGeometryScene
    Single Act Test:   manim -ql linear_algebra/sprint_13_svd_geometry/scene_svd_geometry.py Act1UniversalSphereToEllipsoid
"""

from __future__ import annotations

import math
import numpy as np
from manim import *

# -----------------------------------------------------------------------------
# Semantic Color Palette
# -----------------------------------------------------------------------------
I_HAT_COLOR = "#83C167"       # Green   - v1 / u1 / C(A^T) & C(A) primary axis
J_HAT_COLOR = "#FC6255"       # Red     - v2 / u2 / secondary axis
K_HAT_COLOR = "#58C4DD"       # Cyan    - v3 in N(A) / U factor / z-axis
VEC_COLOR = "#FFFF00"         # Yellow  - Unit circle S^1 / Sigma stretch / A v_i
SUBSPACE_COLOR = "#29ABCA"    # Teal    - RightAngle markers / subspace lines
ERROR_COLOR = "#FF862F"       # Orange  - EVD defective failure / N(A) & N(A^T)
AREA_COLOR = "#9A72AC"        # Purple  - V^T / Polar P_SPD / ellipsoid fill
GHOST_COLOR = "#414868"       # Slate   - Dimmed ghost reference grids & circles
ORIGIN_COLOR = "#FFFFFF"      # White   - Origin anchor
BG_COLOR = "#1C1C24"          # Dark Slate background
PANEL_BORDER = "#414868"      # Slate outline
TEXT_COLOR = "#ECEFF4"        # High-contrast off-white
MUTED_TEXT = "#A9B1D6"        # Muted subtitle text


# -----------------------------------------------------------------------------
# Dynamic NumPy SVD & Polar Decomposition Constants (Zero Hardcoded Decimals)
# -----------------------------------------------------------------------------
def canonical_svd_2x2(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute SVD A = U diag(s) Vt with det(U)=+1, det(Vt)=+1 when det(A)>0 and acute V^T."""
    U, s, Vt = np.linalg.svd(A, full_matrices=True)
    if np.linalg.det(U) < 0.0:
        U[:, 1] *= -1.0
        Vt[1, :] *= -1.0
    if np.linalg.det(A) > 0.0 and np.linalg.det(Vt) < 0.0:
        U[:, 1] *= -1.0
        Vt[1, :] *= -1.0
    if Vt[0, 0] < 0.0:
        U *= -1.0
        Vt *= -1.0
    return U, s, Vt


def rot2d(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=float)


# Act 1: Defective shear (only 1 eigenvector e1, EVD fails; SVD succeeds universally)
A_DEFECTIVE = np.array([[1.4, 1.3], [0.0, 1.4]], dtype=float)
U_DEF, S_DEF, VT_DEF = canonical_svd_2x2(A_DEFECTIVE)

# Act 2: Generic 2x2 transformation for 3-step V^T -> Sigma -> U choreography
A_WARP = np.array([[1.5, 0.9], [0.1, 0.8]], dtype=float)
U_WARP, S_WARP, VT_WARP = canonical_svd_2x2(A_WARP)
THETA_VT_WARP = math.atan2(float(VT_WARP[1, 0]), float(VT_WARP[0, 0]))
THETA_U_WARP = math.atan2(float(U_WARP[1, 0]), float(U_WARP[0, 0]))

# Act 3: Rank-1 2x2 matrix for Four Fundamental Subspaces
A_SUBSPACE = np.array([[1.2, 0.9], [0.8, 0.6]], dtype=float)
U_SUB, S_SUB, VT_SUB = np.linalg.svd(A_SUBSPACE, full_matrices=True)
if VT_SUB[0, 0] < 0.0:
    U_SUB[:, 0] *= -1.0
    VT_SUB[0, :] *= -1.0

# Act 4 Beat 1: Wide 2x3 matrix collapsing R^3 -> R^2 with 1D nullspace v3
A_3D_2X3 = np.array([[1.3, 0.5, -0.4], [0.2, 1.1, 0.6]], dtype=float)
U_3D, S_3D, VT_3D = np.linalg.svd(A_3D_2X3, full_matrices=True)
A_3D_EMBED = np.vstack([A_3D_2X3, np.zeros((1, 3), dtype=float)])

# Act 4 Beat 2: Polar Decomposition A = (U V^T)(V Sigma V^T) = Q_rot P_SPD
A_POLAR = np.array([[1.4, -0.8], [0.6, 1.0]], dtype=float)
U_POL, S_POL, VT_POL = canonical_svd_2x2(A_POLAR)
Q_POLAR = U_POL @ VT_POL
P_POLAR = VT_POL.T @ np.diag(S_POL) @ VT_POL
THETA_Q_POLAR = math.atan2(float(Q_POLAR[1, 0]), float(Q_POLAR[0, 0]))

# Pre-flight verification assertions
assert np.allclose(U_DEF @ np.diag(S_DEF) @ VT_DEF, A_DEFECTIVE, atol=1e-13)
assert np.allclose(U_WARP @ np.diag(S_WARP) @ VT_WARP, A_WARP, atol=1e-13)
assert np.allclose(rot2d(THETA_VT_WARP), VT_WARP, atol=1e-13)
assert np.allclose(rot2d(THETA_U_WARP), U_WARP, atol=1e-13)
assert np.allclose(U_SUB @ np.diag(S_SUB) @ VT_SUB, A_SUBSPACE, atol=1e-13)
assert np.isclose(S_SUB[1], 0.0, atol=1e-14)
assert np.linalg.norm(A_3D_2X3 @ VT_3D[2]) < 1e-14
assert np.allclose(Q_POLAR @ P_POLAR, A_POLAR, atol=1e-13)
assert np.allclose(Q_POLAR.T @ Q_POLAR, np.eye(2), atol=1e-14)
assert np.allclose(P_POLAR, P_POLAR.T, atol=1e-14)


# -----------------------------------------------------------------------------
# Geometric & HUD Helpers
# -----------------------------------------------------------------------------
def make_hud_panel(
    content: Mobject,
    padding: float = 0.16,
    fill_color=BLACK,
    fill_opacity: float = 0.88,
    stroke_color: str = PANEL_BORDER,
    stroke_width: float = 1.5,
    corner_radius: float = 0.1,
    min_width: float = 0.0,
) -> VGroup:
    """Wrap HUD text/math in a dark rounded panel with z_index=10."""
    w = max(content.width + 2.0 * padding, min_width)
    h = content.height + 2.0 * padding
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


def safe_arrow_2d(
    origin: np.ndarray,
    vec2: np.ndarray,
    scale: float,
    color: str,
    stroke_width: float = 4.0,
) -> VMobject:
    """Draw a 2D vector arrow anchored at origin, collapsing gracefully near zero."""
    end = origin + np.array([float(vec2[0]) * scale, float(vec2[1]) * scale, 0.0])
    if float(np.linalg.norm(end - origin)) < 0.03:
        return Dot(origin, radius=0.05, color=color)
    return Arrow(
        origin,
        end,
        buff=0.0,
        color=color,
        stroke_width=stroke_width,
        max_tip_length_to_length_ratio=0.18,
        max_stroke_width_to_length_ratio=8.0,
    )


def safe_right_angle(
    p_origin: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    length: float = 0.22,
    color: str = SUBSPACE_COLOR,
    stroke_width: float = 2.2,
) -> VMobject:
    """Guarded RightAngle marker preventing collinear/zero-length crashes."""
    d1 = p1[:2] - p_origin[:2]
    d2 = p2[:2] - p_origin[:2]
    n1 = float(np.linalg.norm(d1))
    n2 = float(np.linalg.norm(d2))
    if n1 < 1e-4 or n2 < 1e-4:
        return VMobject()
    u1 = d1 / n1
    u2 = d2 / n2
    if abs(float(np.dot(u1, u2))) > 2e-2:
        return VMobject()
    l1 = Line(p_origin, p_origin + np.array([u1[0], u1[1], 0.0]))
    l2 = Line(p_origin, p_origin + np.array([u2[0], u2[1], 0.0]))
    return RightAngle(l1, l2, length=length, quadrant=(1, 1), color=color, stroke_width=stroke_width)


def build_ghost_and_template_plane(
    x_lim: float,
    y_lim: float,
    scale: float,
    center: np.ndarray,
) -> tuple[NumberPlane, NumberPlane]:
    """Create a dimmed ghost reference grid (stroke_opacity=0.22) and an isotropic template plane."""
    x_len = 2.0 * x_lim * scale
    y_len = 2.0 * y_lim * scale
    ghost = NumberPlane(
        x_range=[-x_lim, x_lim, 1],
        y_range=[-y_lim, y_lim, 1],
        x_length=x_len,
        y_length=y_len,
        background_line_style={
            "stroke_color": GHOST_COLOR,
            "stroke_width": 1.2,
            "stroke_opacity": 0.22,
        },
        axis_config={
            "stroke_color": GHOST_COLOR,
            "stroke_width": 1.5,
            "stroke_opacity": 0.22,
            "include_ticks": False,
        },
    ).move_to(center)

    template = NumberPlane(
        x_range=[-x_lim, x_lim, 1],
        y_range=[-y_lim, y_lim, 1],
        x_length=x_len,
        y_length=y_len,
        background_line_style={
            "stroke_color": "#4C566A",
            "stroke_width": 1.3,
            "stroke_opacity": 0.55,
        },
        axis_config={
            "stroke_color": "#8892B0",
            "stroke_width": 1.8,
            "include_ticks": False,
        },
    ).move_to(center)
    return ghost, template


def apply_2d_matrix_about(mob: Mobject, M2: np.ndarray, center: np.ndarray) -> Mobject:
    """Apply a 2x2 matrix around a shifted 2D plane center."""
    M3 = np.eye(3, dtype=float)
    M3[:2, :2] = M2
    return mob.apply_matrix(M3, about_point=center)


def make_ellipse_from_mat(M2: np.ndarray, center: np.ndarray, scale: float, color: str, stroke_width: float = 3.2) -> ParametricFunction:
    """Plot exact image {M2 [cos t, sin t]^T} on the isotropic plane."""
    return ParametricFunction(
        lambda t: center + scale * np.array([
            float(M2[0, 0] * math.cos(t) + M2[0, 1] * math.sin(t)),
            float(M2[1, 0] * math.cos(t) + M2[1, 1] * math.sin(t)),
            0.0,
        ]),
        t_range=[0.0, TAU],
        color=color,
        stroke_width=stroke_width,
    )


def safe_arrow_3d(axes: ThreeDAxes, start: np.ndarray, end: np.ndarray, color: str) -> VMobject:
    """Lean 3D vector arrow (Line3D + Tip) avoiding high-poly Arrow3D overhead."""
    p0 = axes.c2p(*start)
    p1 = axes.c2p(*end)
    if float(np.linalg.norm(p1 - p0)) < 0.08:
        return Dot3D(point=p0, radius=0.055, color=color, resolution=(6, 6))
    return Line3D(start=p0, end=p1, color=color, thickness=0.028)


# -----------------------------------------------------------------------------
# Base Scene Class (ThreeDScene with Hybrid 2D/3D Camera & HUD Management)
# -----------------------------------------------------------------------------
class BaseSVDGeometryScene(ThreeDScene):
    """Master base class for Sprint 13 providing flat 2D & tilted 3D camera choreography."""

    def setup(self):
        super().setup()
        self.camera.background_color = BG_COLOR
        self.set_camera_orientation(phi=0.0, theta=-90.0 * DEGREES)

    def pin_hud(self, panel: Mobject, corner=UL, buff: float = 0.2):
        """Pin 2D HUD panel to camera viewport via add_fixed_in_frame_mobjects."""
        panel.to_corner(corner, buff=buff)
        self.add_fixed_in_frame_mobjects(panel)

    def unpin_hud(self, *panels: Mobject):
        """Remove panels from both fixed_in_frame_mobjects and scene mobjects."""
        self.remove_fixed_in_frame_mobjects(*panels)
        self.remove(*panels)

    # -------------------------------------------------------------------------
    # Act 1: Universal Sphere-to-Ellipsoid Theorem (EVD Failure vs. Universal SVD)
    # -------------------------------------------------------------------------
    def run_act1(self, is_standalone: bool = True):
        self.stop_ambient_camera_rotation()
        self.set_camera_orientation(phi=0.0, theta=-90.0 * DEGREES)

        title_content = VGroup(
            Text("Sprint 13: SVD Geometry & Polar Decomposition", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("Act 1: Universal Sphere-to-Ellipsoid Theorem", font_size=13, color=SUBSPACE_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        title_panel = make_hud_panel(title_content)
        self.pin_hud(title_panel, corner=UL, buff=0.2)

        ur_math = MathTex(
            r"A_{\mathrm{def}} = \begin{bmatrix} 1.4 & 1.3 \\ 0 & 1.4 \end{bmatrix},\;\; A\mathbf{v}_i = \sigma_i \mathbf{u}_i",
            font_size=19,
            color=TEXT_COLOR,
        )
        ur_panel = make_hud_panel(ur_math)
        self.pin_hud(ur_panel, corner=UR, buff=0.2)

        left_center = LEFT * 3.15 + DOWN * 0.12
        right_center = RIGHT * 3.15 + DOWN * 0.12
        scale = 0.86

        ghost_l, tmpl_l = build_ghost_and_template_plane(2.4, 2.1, scale, left_center)
        ghost_r, tmpl_r = build_ghost_and_template_plane(2.4, 2.1, scale, right_center)

        lbl_l = make_hud_panel(
            Text("EVD Fails: Defective Shear (Only 1 Eigenvector)", font_size=13, color=ERROR_COLOR, weight=BOLD),
            padding=0.10,
            stroke_color=ERROR_COLOR,
        ).move_to(left_center + UP * 2.12)
        lbl_r = make_hud_panel(
            Text("SVD Universal: Orthonormal V -> Orthogonal Sigma U", font_size=13, color=I_HAT_COLOR, weight=BOLD),
            padding=0.10,
            stroke_color=I_HAT_COLOR,
        ).move_to(right_center + UP * 2.12)
        self.add_fixed_in_frame_mobjects(lbl_l, lbl_r)

        t_tracker = ValueTracker(0.0)

        def mat_t() -> np.ndarray:
            t = t_tracker.get_value()
            return (1.0 - t) * np.eye(2) + t * A_DEFECTIVE

        live_plane_l = always_redraw(lambda: apply_2d_matrix_about(tmpl_l.copy(), mat_t(), left_center))
        live_plane_r = always_redraw(lambda: apply_2d_matrix_about(tmpl_r.copy(), mat_t(), right_center))

        ghost_circ_l = Circle(radius=scale, color=GHOST_COLOR, stroke_width=1.8, stroke_opacity=0.45).move_to(left_center)
        ghost_circ_r = Circle(radius=scale, color=GHOST_COLOR, stroke_width=1.8, stroke_opacity=0.45).move_to(right_center)

        live_circ_l = always_redraw(lambda: make_ellipse_from_mat(mat_t(), left_center, scale, ERROR_COLOR, 2.8))
        live_circ_r = always_redraw(lambda: make_ellipse_from_mat(mat_t(), right_center, scale, VEC_COLOR, 3.0))

        # Left: single eigenvector e1 = [1, 0]^T
        eig_arrow_l = always_redraw(
            lambda: safe_arrow_2d(left_center, mat_t() @ np.array([1.0, 0.0]), scale, ERROR_COLOR, 4.2)
        )
        # Right: orthonormal singular frame v1, v2 -> sigma1 u1, sigma2 u2
        v1_vec = VT_DEF[0]
        v2_vec = VT_DEF[1]
        sv1_arrow = always_redraw(lambda: safe_arrow_2d(right_center, mat_t() @ v1_vec, scale, I_HAT_COLOR, 4.2))
        sv2_arrow = always_redraw(lambda: safe_arrow_2d(right_center, mat_t() @ v2_vec, scale, J_HAT_COLOR, 4.2))
        sv_right_angle = always_redraw(
            lambda: safe_right_angle(
                right_center,
                right_center + np.append((mat_t() @ v1_vec) * scale, 0.0),
                right_center + np.append((mat_t() @ v2_vec) * scale, 0.0),
                length=0.20,
                color=SUBSPACE_COLOR,
            )
        )

        dl_content = VGroup(
            Text("EVD: defective (and undefined if m != n)", font_size=13, color=ERROR_COLOR, weight=BOLD),
            MathTex(r"\lambda_1=\lambda_2=1.4,\;\; \dim E_{1.4} = 1 < 2", font_size=15, color=TEXT_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)
        dl_panel = make_hud_panel(dl_content, stroke_color=ERROR_COLOR)
        self.pin_hud(dl_panel, corner=DL, buff=0.2)

        dr_content = VGroup(
            Text("SVD: ALWAYS exists for any m x n matrix A", font_size=13, color=I_HAT_COLOR, weight=BOLD),
            MathTex(
                rf"\sigma_1 = {S_DEF[0]:.2f},\; \sigma_2 = {S_DEF[1]:.2f},\; \mathbf{{u}}_1^\top\mathbf{{u}}_2 = 0",
                font_size=15,
                color=TEXT_COLOR,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)
        dr_panel = make_hud_panel(dr_content, stroke_color=I_HAT_COLOR)
        self.pin_hud(dr_panel, corner=DR, buff=0.2)

        static_scene = VGroup(ghost_l, ghost_r, ghost_circ_l, ghost_circ_r)
        live_scene = VGroup(live_plane_l, live_plane_r, live_circ_l, live_circ_r, eig_arrow_l, sv1_arrow, sv2_arrow, sv_right_angle)
        self.play(
            FadeIn(title_panel),
            FadeIn(ur_panel),
            FadeIn(lbl_l),
            FadeIn(lbl_r),
            FadeIn(dl_panel),
            FadeIn(dr_panel),
            FadeIn(static_scene),
            FadeIn(live_scene),
            run_time=1.2,
        )
        self.wait(2.0)

        # Warp unit circle S^1 into tilted ellipse
        self.play(t_tracker.animate.set_value(1.0), run_time=5.2, rate_func=smooth)
        self.wait(2.2)
        self.play(Indicate(sv_right_angle, color=VEC_COLOR, scale_factor=1.35), run_time=1.2)
        self.wait(2.2)

        for m in live_scene:
            m.clear_updaters()
        self.play(
            FadeOut(static_scene),
            FadeOut(live_scene),
            FadeOut(title_panel),
            FadeOut(ur_panel),
            FadeOut(lbl_l),
            FadeOut(lbl_r),
            FadeOut(dl_panel),
            FadeOut(dr_panel),
            run_time=0.8,
        )
        self.unpin_hud(title_panel, ur_panel, lbl_l, lbl_r, dl_panel, dr_panel)
        self.remove(static_scene, live_scene)

    # -------------------------------------------------------------------------
    # Act 2: 3-Step Choreographed Warp (V^T -> Sigma -> U)
    # -------------------------------------------------------------------------
    def run_act2(self, is_standalone: bool = True):
        self.stop_ambient_camera_rotation()
        self.set_camera_orientation(phi=0.0, theta=-90.0 * DEGREES)

        title_content = VGroup(
            Text("Act 2: Three-Step SVD Choreography", font_size=19, color=TEXT_COLOR, weight=BOLD),
            MathTex(r"A\mathbf{x} = U\,\Sigma\,(V^\top \mathbf{x}) \quad\text{(Rotate }\to\text{ Stretch }\to\text{ Rotate)}", font_size=15, color=SUBSPACE_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        title_panel = make_hud_panel(title_content)
        self.pin_hud(title_panel, corner=UL, buff=0.2)

        ur_math = MathTex(
            r"A", r"=", r"U", r"\Sigma", r"V^\top",
            r"\;=\;",
            r"\begin{bmatrix} 1.5 & 0.9 \\ 0.1 & 0.8 \end{bmatrix}",
            font_size=19,
        )
        ur_math.set_color_by_tex("U", K_HAT_COLOR)
        ur_math.set_color_by_tex(r"\Sigma", VEC_COLOR)
        ur_math.set_color_by_tex(r"V^\top", AREA_COLOR)
        ur_panel = make_hud_panel(ur_math)
        self.pin_hud(ur_panel, corner=UR, buff=0.2)

        center = DOWN * 0.12
        scale = 1.05
        ghost_plane, tmpl_plane = build_ghost_and_template_plane(3.2, 2.2, scale, center)
        ghost_circ = Circle(radius=scale, color=GHOST_COLOR, stroke_width=2.0, stroke_opacity=0.42).move_to(center)

        step_tracker = ValueTracker(0.0)

        def stage_matrix() -> np.ndarray:
            s = step_tracker.get_value()
            if s <= 1.0:
                return rot2d(s * THETA_VT_WARP)
            if s <= 2.0:
                alpha = s - 1.0
                sx = (1.0 - alpha) + alpha * float(S_WARP[0])
                sy = (1.0 - alpha) + alpha * float(S_WARP[1])
                return np.diag([sx, sy]) @ VT_WARP
            alpha = s - 2.0
            return rot2d(alpha * THETA_U_WARP) @ np.diag(S_WARP) @ VT_WARP

        v1 = VT_WARP[0]
        v2 = VT_WARP[1]

        live_plane = always_redraw(lambda: apply_2d_matrix_about(tmpl_plane.copy(), stage_matrix(), center))
        live_circ = always_redraw(lambda: make_ellipse_from_mat(stage_matrix(), center, scale, VEC_COLOR, 3.2))
        arr_1 = always_redraw(lambda: safe_arrow_2d(center, stage_matrix() @ v1, scale, I_HAT_COLOR, 4.4))
        arr_2 = always_redraw(lambda: safe_arrow_2d(center, stage_matrix() @ v2, scale, J_HAT_COLOR, 4.4))
        ra_marker = always_redraw(
            lambda: safe_right_angle(
                center,
                center + np.append((stage_matrix() @ v1) * scale, 0.0),
                center + np.append((stage_matrix() @ v2) * scale, 0.0),
                length=0.22,
                color=SUBSPACE_COLOR,
            )
        )

        # Live ValueTracker HUD (DecimalNumber updated in place + re-pinned)
        step_lbl = Text("Progress t:", font_size=14, color=MUTED_TEXT)
        step_num = DecimalNumber(0.0, num_decimal_places=2, font_size=16, color=VEC_COLOR)
        dot_lbl = MathTex(r"(\mathbf{w}_1^\top \mathbf{w}_2) =", font_size=15, color=SUBSPACE_COLOR)
        dot_num = DecimalNumber(0.0, num_decimal_places=3, font_size=15, color=I_HAT_COLOR)
        res_lbl = MathTex(r"\sigma_1,\sigma_2:", font_size=15, color=TEXT_COLOR)
        res_val = Text(f"{S_WARP[0]:.2f}, {S_WARP[1]:.2f}", font_size=14, color=VEC_COLOR)

        dl_content = VGroup(
            VGroup(step_lbl, step_num).arrange(RIGHT, buff=0.1),
            VGroup(dot_lbl, dot_num).arrange(RIGHT, buff=0.1),
            VGroup(res_lbl, res_val).arrange(RIGHT, buff=0.1),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        dl_panel = make_hud_panel(dl_content, min_width=2.9)
        self.pin_hud(dl_panel, corner=DL, buff=0.2)

        def upd_step(mob: DecimalNumber):
            mob.set_value(step_tracker.get_value())
            mob.set_z_index(12)
            self.camera.add_fixed_in_frame_mobjects(mob)

        def upd_dot(mob: DecimalNumber):
            M = stage_matrix()
            w1, w2 = M @ v1, M @ v2
            mob.set_value(abs(float(np.dot(w1, w2))))
            mob.set_z_index(12)
            self.camera.add_fixed_in_frame_mobjects(mob)

        step_num.set_z_index(12)
        dot_num.set_z_index(12)
        step_num.add_updater(upd_step)
        dot_num.add_updater(upd_dot)

        stage_badge_1 = make_hud_panel(
            Text("Step 1: V^T aligns (v1, v2) to (e1, e2)", font_size=14, color=AREA_COLOR, weight=BOLD),
            stroke_color=AREA_COLOR,
        )
        self.pin_hud(stage_badge_1, corner=DR, buff=0.2)

        live_group = VGroup(live_plane, live_circ, arr_1, arr_2, ra_marker)
        self.play(
            FadeIn(title_panel),
            FadeIn(ur_panel),
            FadeIn(dl_panel),
            FadeIn(stage_badge_1),
            FadeIn(ghost_plane),
            FadeIn(ghost_circ),
            FadeIn(live_group),
            run_time=1.2,
        )
        self.wait(1.6)

        # Stage 1: V^T rotation
        self.play(step_tracker.animate.set_value(1.0), run_time=4.0, rate_func=smooth)
        self.wait(1.6)

        # Stage 2: Sigma axis stretch
        stage_badge_2 = make_hud_panel(
            Text("Step 2: Sigma stretches along axes (sigma1, sigma2)", font_size=14, color=VEC_COLOR, weight=BOLD),
            stroke_color=VEC_COLOR,
        )
        self.pin_hud(stage_badge_2, corner=DR, buff=0.2)
        self.play(FadeOut(stage_badge_1), FadeIn(stage_badge_2), run_time=0.45)
        self.unpin_hud(stage_badge_1)
        self.play(step_tracker.animate.set_value(2.0), run_time=4.0, rate_func=smooth)
        self.wait(1.6)

        # Stage 3: U rotation
        stage_badge_3 = make_hud_panel(
            Text("Step 3: U rotates onto {sigma_i u_i}  (|Av_i - sigma_i u_i|=0)", font_size=14, color=K_HAT_COLOR, weight=BOLD),
            stroke_color=K_HAT_COLOR,
        )
        self.pin_hud(stage_badge_3, corner=DR, buff=0.2)
        self.play(FadeOut(stage_badge_2), FadeIn(stage_badge_3), run_time=0.45)
        self.unpin_hud(stage_badge_2)
        self.play(step_tracker.animate.set_value(3.0), run_time=4.0, rate_func=smooth)
        self.wait(2.6)

        step_num.clear_updaters()
        dot_num.clear_updaters()
        for m in live_group:
            m.clear_updaters()
        self.play(
            FadeOut(ghost_plane),
            FadeOut(ghost_circ),
            FadeOut(live_group),
            FadeOut(title_panel),
            FadeOut(ur_panel),
            FadeOut(dl_panel),
            FadeOut(stage_badge_3),
            run_time=0.8,
        )
        self.unpin_hud(title_panel, ur_panel, dl_panel, stage_badge_3)
        self.remove(ghost_plane, ghost_circ, live_group)

    # -------------------------------------------------------------------------
    # Act 3: SVD-EVD Bridge & Four Fundamental Subspaces
    # -------------------------------------------------------------------------
    def run_act3(self, is_standalone: bool = True):
        self.stop_ambient_camera_rotation()
        self.set_camera_orientation(phi=0.0, theta=-90.0 * DEGREES)

        title_content = VGroup(
            Text("Act 3: SVD-EVD Bridge & 4 Fundamental Subspaces", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("Gram Matrices Extract V, U & Orthogonal Subspaces", font_size=13, color=SUBSPACE_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        title_panel = make_hud_panel(title_content)
        self.pin_hud(title_panel, corner=UL, buff=0.2)

        ur_math = MathTex(
            r"\lambda_i(A^\top A) = \lambda_i(A A^\top) = \sigma_i^2",
            font_size=19,
            color=VEC_COLOR,
        )
        ur_panel = make_hud_panel(ur_math)
        self.pin_hud(ur_panel, corner=UR, buff=0.2)

        # Beat 1: Color-coded Algebraic Morph
        tex_map = {
            "A": TEXT_COLOR,
            "U": K_HAT_COLOR,
            r"\Sigma": VEC_COLOR,
            "V": AREA_COLOR,
        }
        eq_svd = MathTex("A", "=", "U", r"\Sigma", "V", r"^\top", font_size=36)
        eq_svd.set_color_by_tex_to_color_map(tex_map)
        eq_ata = MathTex(
            "A", r"^\top", "A", "=", "V", r"\Sigma^\top", "U", r"^\top", "U", r"\Sigma", "V", r"^\top",
            "=", "V", r"(\Sigma^\top \Sigma)", "V", r"^\top",
            font_size=28,
        )
        eq_ata.set_color_by_tex_to_color_map(tex_map)
        eq_aat = MathTex(
            "A", "A", r"^\top", "=", "U", r"\Sigma", "V", r"^\top", "V", r"\Sigma^\top", "U", r"^\top",
            "=", "U", r"(\Sigma \Sigma^\top)", "U", r"^\top",
            font_size=28,
        )
        eq_aat.set_color_by_tex_to_color_map(tex_map)
        morph_stack = VGroup(eq_svd, eq_ata, eq_aat).arrange(DOWN, buff=0.35).move_to(ORIGIN)
        morph_panel = make_hud_panel(morph_stack, padding=0.28, stroke_color=SUBSPACE_COLOR)
        morph_bg = morph_panel[0]
        self.add_fixed_in_frame_mobjects(morph_bg, eq_svd, eq_ata, eq_aat)

        self.play(FadeIn(title_panel), FadeIn(ur_panel), FadeIn(morph_bg), Write(eq_svd), run_time=1.3)
        self.wait(1.0)
        self.play(TransformMatchingTex(eq_svd.copy(), eq_ata), run_time=2.2)
        self.wait(1.2)
        self.play(TransformMatchingTex(eq_svd.copy(), eq_aat), run_time=2.2)
        self.wait(2.8)

        self.play(FadeOut(morph_bg), FadeOut(eq_svd), FadeOut(eq_ata), FadeOut(eq_aat), run_time=0.7)
        self.unpin_hud(morph_bg, eq_svd, eq_ata, eq_aat)
        self.remove(morph_bg, eq_svd, eq_ata, eq_aat)

        # Beat 2: Four Fundamental Subspaces on Split Domain (R^2) & Codomain (R^2)
        left_c = LEFT * 3.15 + DOWN * 0.15
        right_c = RIGHT * 3.15 + DOWN * 0.15
        sc = 0.92
        ghost_l, tmpl_l = build_ghost_and_template_plane(2.4, 2.0, sc, left_c)
        ghost_r, tmpl_r = build_ghost_and_template_plane(2.4, 2.0, sc, right_c)

        v1, v2 = VT_SUB[0], VT_SUB[1]
        u1, u2 = U_SUB[:, 0], U_SUB[:, 1]

        row_line = Line(left_c - np.array([v1[0], v1[1], 0.0]) * 1.9 * sc, left_c + np.array([v1[0], v1[1], 0.0]) * 1.9 * sc, color=I_HAT_COLOR, stroke_width=3.2)
        null_line = Line(left_c - np.array([v2[0], v2[1], 0.0]) * 1.9 * sc, left_c + np.array([v2[0], v2[1], 0.0]) * 1.9 * sc, color=ERROR_COLOR, stroke_width=3.2)
        col_line = Line(right_c - np.array([u1[0], u1[1], 0.0]) * 1.9 * sc, right_c + np.array([u1[0], u1[1], 0.0]) * 1.9 * sc, color=K_HAT_COLOR, stroke_width=3.2)
        lnull_line = Line(right_c - np.array([u2[0], u2[1], 0.0]) * 1.9 * sc, right_c + np.array([u2[0], u2[1], 0.0]) * 1.9 * sc, color=AREA_COLOR, stroke_width=3.2)

        v1_arr = safe_arrow_2d(left_c, v1, sc, I_HAT_COLOR, 4.5)
        v2_arr = safe_arrow_2d(left_c, v2, sc, ERROR_COLOR, 4.5)
        u1_arr = safe_arrow_2d(right_c, S_SUB[0] * u1, sc, K_HAT_COLOR, 4.5)
        u2_arr = safe_arrow_2d(right_c, u2, sc, AREA_COLOR, 4.5)

        ra_dom = safe_right_angle(left_c, left_c + np.append(v1 * sc, 0.0), left_c + np.append(v2 * sc, 0.0), length=0.22, color=SUBSPACE_COLOR)
        ra_cod = safe_right_angle(right_c, right_c + np.append(u1 * sc, 0.0), right_c + np.append(u2 * sc, 0.0), length=0.22, color=SUBSPACE_COLOR)

        bridge_arr = CurvedArrow(left_c + UP * 1.25, right_c + UP * 1.25, angle=-0.35, color=VEC_COLOR, stroke_width=3.0)
        bridge_lbl = make_hud_panel(
            MathTex(rf"A\mathbf{{v}}_1 = {S_SUB[0]:.2f}\mathbf{{u}}_1,\;\; A\mathbf{{v}}_2 = \mathbf{{0}}", font_size=16, color=VEC_COLOR),
            padding=0.10,
            stroke_color=VEC_COLOR,
        ).move_to(UP * 2.15)
        self.add_fixed_in_frame_mobjects(bridge_lbl)

        dl_sub = make_hud_panel(
            VGroup(
                MathTex(r"\text{Domain } \mathbb{R}^n = \mathcal{C}(A^\top) \oplus \mathcal{N}(A)", font_size=15, color=TEXT_COLOR),
                MathTex(r"\mathbf{v}_1 \in \mathcal{C}(A^\top)\;\perp\;\mathbf{v}_2 \in \mathcal{N}(A)", font_size=15, color=I_HAT_COLOR),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05),
            stroke_color=I_HAT_COLOR,
        )
        dr_sub = make_hud_panel(
            VGroup(
                MathTex(r"\text{Codomain } \mathbb{R}^m = \mathcal{C}(A) \oplus \mathcal{N}(A^\top)", font_size=15, color=TEXT_COLOR),
                MathTex(r"\mathbf{u}_1 \in \mathcal{C}(A)\;\perp\;\mathbf{u}_2 \in \mathcal{N}(A^\top)", font_size=15, color=K_HAT_COLOR),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05),
            stroke_color=K_HAT_COLOR,
        )
        self.pin_hud(dl_sub, corner=DL, buff=0.2)
        self.pin_hud(dr_sub, corner=DR, buff=0.2)

        sub_scene = VGroup(
            ghost_l, tmpl_l, ghost_r, tmpl_r,
            row_line, null_line, col_line, lnull_line,
            v1_arr, v2_arr, u1_arr, u2_arr, ra_dom, ra_cod, bridge_arr,
        )
        self.play(FadeIn(sub_scene), FadeIn(bridge_lbl), FadeIn(dl_sub), FadeIn(dr_sub), run_time=1.4)
        self.wait(3.8)
        self.play(Indicate(ra_dom, color=VEC_COLOR), Indicate(ra_cod, color=VEC_COLOR), run_time=1.2)
        self.wait(2.4)

        self.play(
            FadeOut(sub_scene),
            FadeOut(bridge_lbl),
            FadeOut(dl_sub),
            FadeOut(dr_sub),
            FadeOut(title_panel),
            FadeOut(ur_panel),
            run_time=0.8,
        )
        self.unpin_hud(bridge_lbl, dl_sub, dr_sub, title_panel, ur_panel)
        self.remove(sub_scene)

    # -------------------------------------------------------------------------
    # Act 4: 3D R^3 -> R^2 Collapse & Polar Decomposition (A = Q_rot P_SPD)
    # -------------------------------------------------------------------------
    def run_act4(self, is_standalone: bool = True):
        self.stop_ambient_camera_rotation()
        self.set_camera_orientation(phi=0.0, theta=-90.0 * DEGREES)

        title_content = VGroup(
            Text("Act 4: 3D Collapse & Polar Decomposition", font_size=19, color=TEXT_COLOR, weight=BOLD),
            MathTex(r"\mathbf{v}_3 \in \mathcal{N}(A) \to \mathbf{0},\quad A = Q_{\mathrm{rot}} P_{\mathrm{SPD}}", font_size=14, color=SUBSPACE_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        title_panel = make_hud_panel(title_content)
        self.pin_hud(title_panel, corner=UL, buff=0.2)

        ur_3d = make_hud_panel(
            MathTex(r"A_{2\times 3} = \begin{bmatrix} 1.3 & 0.5 & -0.4 \\ 0.2 & 1.1 & 0.6 \end{bmatrix}", font_size=18, color=TEXT_COLOR),
        )
        self.pin_hud(ur_3d, corner=UR, buff=0.2)

        dr_3d = make_hud_panel(
            VGroup(
                MathTex(rf"\sigma_1={S_3D[0]:.2f},\; \sigma_2={S_3D[1]:.2f},\; \sigma_3=0", font_size=15, color=VEC_COLOR),
                Text("v3 in N(A) collapses to origin; S^2 -> 2D ellipse", font_size=12, color=ERROR_COLOR),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.04),
            stroke_color=ERROR_COLOR,
        )
        self.pin_hud(dr_3d, corner=DR, buff=0.2)

        # Beat 1: Tilt into 3D for R^3 -> R^2 Collapse
        axes_3d = ThreeDAxes(
            x_range=[-2.5, 2.5, 1],
            y_range=[-2.5, 2.5, 1],
            z_range=[-2.0, 2.0, 1],
            x_length=5.0,
            y_length=5.0,
            z_length=4.0,
            axis_config={"color": "#4C566A", "stroke_width": 1.4, "include_ticks": False},
        )
        origin_dot_3d = Dot3D(point=axes_3d.c2p(0, 0, 0), radius=0.065, color=ORIGIN_COLOR, resolution=(6, 6))

        sphere = Surface(
            lambda u, v: axes_3d.c2p(
                math.sin(u) * math.cos(v),
                math.sin(u) * math.sin(v),
                math.cos(u),
            ),
            u_range=[0.0, PI],
            v_range=[0.0, TAU],
            resolution=(14, 14),
            fill_color=SUBSPACE_COLOR,
            fill_opacity=0.28,
            stroke_color=K_HAT_COLOR,
            stroke_width=0.8,
        )

        v1_3, v2_3, v3_3 = VT_3D[0], VT_3D[1], VT_3D[2]
        arr_v1_3 = safe_arrow_3d(axes_3d, np.zeros(3), v1_3, I_HAT_COLOR)
        arr_v2_3 = safe_arrow_3d(axes_3d, np.zeros(3), v2_3, J_HAT_COLOR)
        arr_v3_3 = safe_arrow_3d(axes_3d, np.zeros(3), v3_3, ERROR_COLOR)
        dot_v3 = Dot3D(point=axes_3d.c2p(*v3_3), radius=0.075, color=ERROR_COLOR, resolution=(6, 6))

        self.play(FadeIn(title_panel), FadeIn(ur_3d), FadeIn(dr_3d), FadeIn(axes_3d), FadeIn(origin_dot_3d), run_time=1.0)
        self.move_camera(phi=65.0 * DEGREES, theta=-45.0 * DEGREES, run_time=1.6)
        self.play(Create(sphere), FadeIn(arr_v1_3), FadeIn(arr_v2_3), FadeIn(arr_v3_3), FadeIn(dot_v3), run_time=1.4)
        self.wait(1.5)

        # Collapse sphere S^2 -> 2D ellipse in z=0 plane while v3 crushes to 0
        end_v1 = A_3D_EMBED @ v1_3
        end_v2 = A_3D_EMBED @ v2_3
        target_v1 = safe_arrow_3d(axes_3d, np.zeros(3), end_v1, I_HAT_COLOR)
        target_v2 = safe_arrow_3d(axes_3d, np.zeros(3), end_v2, J_HAT_COLOR)
        target_v3 = Dot3D(point=axes_3d.c2p(0, 0, 0), radius=0.06, color=ERROR_COLOR, resolution=(6, 6))

        self.play(
            sphere.animate.apply_matrix(A_3D_EMBED, about_point=axes_3d.c2p(0, 0, 0)),
            Transform(arr_v1_3, target_v1),
            Transform(arr_v2_3, target_v2),
            Transform(arr_v3_3, target_v3),
            dot_v3.animate.move_to(axes_3d.c2p(0, 0, 0)),
            run_time=4.2,
            rate_func=smooth,
        )
        self.wait(2.6)

        # Return flat to 2D for Polar Decomposition
        self.play(
            FadeOut(VGroup(axes_3d, origin_dot_3d, sphere, arr_v1_3, arr_v2_3, arr_v3_3, dot_v3, ur_3d, dr_3d)),
            run_time=0.7,
        )
        self.unpin_hud(ur_3d, dr_3d)
        self.remove(axes_3d, origin_dot_3d, sphere, arr_v1_3, arr_v2_3, arr_v3_3, dot_v3)
        self.move_camera(phi=0.0, theta=-90.0 * DEGREES, run_time=1.3)

        # Beat 2: Polar Decomposition A = Q_rot P_SPD
        ur_pol = make_hud_panel(
            MathTex(r"A = (U V^\top)(V \Sigma V^\top) = Q_{\mathrm{rot}}\, P_{\mathrm{SPD}}", font_size=19, color=TEXT_COLOR),
        )
        dl_pol = make_hud_panel(
            VGroup(
                MathTex(r"P_{\mathrm{SPD}} = P_{\mathrm{SPD}}^\top \succeq 0 \text{ (pure stretch)}", font_size=14, color=AREA_COLOR),
                MathTex(r"Q_{\mathrm{rot}}^\top Q_{\mathrm{rot}} = I \text{ (pure rotation)}", font_size=14, color=K_HAT_COLOR),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05),
            stroke_color=AREA_COLOR,
        )
        self.pin_hud(ur_pol, corner=UR, buff=0.2)
        self.pin_hud(dl_pol, corner=DL, buff=0.2)

        center_p = DOWN * 0.12
        sc_p = 1.0
        ghost_p, tmpl_p = build_ghost_and_template_plane(3.0, 2.2, sc_p, center_p)
        ghost_cp = Circle(radius=sc_p, color=GHOST_COLOR, stroke_width=1.8, stroke_opacity=0.4).move_to(center_p)

        pol_t = ValueTracker(0.0)

        def polar_mat() -> np.ndarray:
            t = pol_t.get_value()
            if t <= 1.0:
                return (1.0 - t) * np.eye(2) + t * P_POLAR
            return rot2d((t - 1.0) * THETA_Q_POLAR) @ P_POLAR

        vp1, vp2 = VT_POL[0], VT_POL[1]
        live_pl_p = always_redraw(lambda: apply_2d_matrix_about(tmpl_p.copy(), polar_mat(), center_p))
        live_circ_p = always_redraw(lambda: make_ellipse_from_mat(polar_mat(), center_p, sc_p, AREA_COLOR, 3.0))
        pa1 = always_redraw(lambda: safe_arrow_2d(center_p, polar_mat() @ vp1, sc_p, I_HAT_COLOR, 4.2))
        pa2 = always_redraw(lambda: safe_arrow_2d(center_p, polar_mat() @ vp2, sc_p, J_HAT_COLOR, 4.2))
        ra_p = always_redraw(
            lambda: safe_right_angle(
                center_p,
                center_p + np.append((polar_mat() @ vp1) * sc_p, 0.0),
                center_p + np.append((polar_mat() @ vp2) * sc_p, 0.0),
                length=0.20,
                color=SUBSPACE_COLOR,
            )
        )

        pol_badge_1 = make_hud_panel(
            Text("Step 1: P_SPD stretches along fixed {v1, v2}", font_size=14, color=AREA_COLOR, weight=BOLD),
            stroke_color=AREA_COLOR,
        )
        self.pin_hud(pol_badge_1, corner=DR, buff=0.2)

        pol_live = VGroup(live_pl_p, live_circ_p, pa1, pa2, ra_p)
        self.play(
            FadeIn(ur_pol), FadeIn(dl_pol), FadeIn(pol_badge_1),
            FadeIn(ghost_p), FadeIn(ghost_cp), FadeIn(pol_live),
            run_time=1.0,
        )
        self.wait(1.2)
        self.play(pol_t.animate.set_value(1.0), run_time=3.4, rate_func=smooth)
        self.wait(1.4)

        pol_badge_2 = make_hud_panel(
            Text("Step 2: Q_rot = U V^T rotates rigidly to A", font_size=14, color=K_HAT_COLOR, weight=BOLD),
            stroke_color=K_HAT_COLOR,
        )
        self.pin_hud(pol_badge_2, corner=DR, buff=0.2)
        self.play(FadeOut(pol_badge_1), FadeIn(pol_badge_2), run_time=0.4)
        self.unpin_hud(pol_badge_1)
        self.play(pol_t.animate.set_value(2.0), run_time=3.4, rate_func=smooth)
        self.wait(2.2)

        for m in pol_live:
            m.clear_updaters()
        self.play(
            FadeOut(VGroup(ghost_p, ghost_cp, pol_live, ur_pol, dl_pol, pol_badge_2)),
            run_time=0.7,
        )
        self.unpin_hud(ur_pol, dl_pol, pol_badge_2)
        self.remove(ghost_p, ghost_cp, pol_live)

        # Master Summary Card
        summary_content = VGroup(
            Text("Sprint 13 Summary: SVD Geometry & Polar Decomposition", font_size=18, color=VEC_COLOR, weight=BOLD),
            MathTex(r"1.\;\;A = U\Sigma V^\top \text{ exists for ALL } A \in \mathbb{R}^{m\times n},\;\; A\mathbf{v}_i = \sigma_i\mathbf{u}_i", font_size=15, color=TEXT_COLOR),
            MathTex(r"2.\;\;\text{3-Step Warp: } V^\top \text{ (align)} \to \Sigma \text{ (stretch)} \to U \text{ (rotate)}", font_size=15, color=I_HAT_COLOR),
            MathTex(r"3.\;\;A^\top A = V\Sigma^2 V^\top,\;\; AA^\top = U\Sigma^2 U^\top \implies \text{4 Subspaces}", font_size=15, color=K_HAT_COLOR),
            MathTex(r"4.\;\;\text{Polar: } A = Q_{\mathrm{rot}} P_{\mathrm{SPD}} = (UV^\top)(V\Sigma V^\top)", font_size=15, color=AREA_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        summary_panel = make_hud_panel(summary_content, padding=0.26, stroke_color=VEC_COLOR).move_to(ORIGIN)
        self.add_fixed_in_frame_mobjects(summary_panel)
        self.play(FadeIn(summary_panel), run_time=0.9)
        self.wait(3.5)

        self.play(FadeOut(summary_panel), FadeOut(title_panel), run_time=0.8)
        self.unpin_hud(summary_panel, title_panel)


# -----------------------------------------------------------------------------
# Modular Executable Scene Classes
# -----------------------------------------------------------------------------
class Act1UniversalSphereToEllipsoid(BaseSVDGeometryScene):
    """Standalone Act 1 scene."""

    def construct(self):
        self.run_act1(is_standalone=True)


class Act2ChoreographedWarp(BaseSVDGeometryScene):
    """Standalone Act 2 scene."""

    def construct(self):
        self.run_act2(is_standalone=True)


class Act3SVDEVDBridgeAndSubspaces(BaseSVDGeometryScene):
    """Standalone Act 3 scene."""

    def construct(self):
        self.run_act3(is_standalone=True)


class Act4Collapse3DAndPolar(BaseSVDGeometryScene):
    """Standalone Act 4 scene."""

    def construct(self):
        self.run_act4(is_standalone=True)


class SVDGeometryScene(BaseSVDGeometryScene):
    """Master 4-act Sprint 13 production scene."""

    def construct(self):
        self.run_act1(is_standalone=False)
        self.run_act2(is_standalone=False)
        self.run_act3(is_standalone=False)
        self.run_act4(is_standalone=False)
