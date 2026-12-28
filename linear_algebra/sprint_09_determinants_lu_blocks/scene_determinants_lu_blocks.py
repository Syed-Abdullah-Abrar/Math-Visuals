"""
Sprint 9: Determinants, A = LU, Block Matrices & slogdet (ManimCE v0.18+)
Curriculum: Linear Algebra & Theoretical CS / Machine Learning Foundations
References: MML §4.1, Murphy PML §7.3.2-7.3.5 & §7.6.1, ILA Ch. 7, Kreyszig §7.6-7.7, Grewal Ch. 2

This production script implements the 4-act pedagogical narrative:
- Act 1: Signed Area & Orientation Flip in 2D (Shear, Scale+Shear, Reflection Flip)
- Act 2: 3D Parallelepiped Volume & A = LU (L shears det=1, U scales prod U_ii, Rank-2 Pancake)
- Act 3: Block Determinants, Schur Complement & Matrix Determinant Lemma
- Act 4: IEEE-754 Overflow/Underflow vs. slogdet & DAGMA/MVN Log-Determinants

Render Commands:
    Preview Low-Res:   manim -pql linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py DeterminantsLUBlocksScene
    Headless Low-Res:  manim -ql linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py DeterminantsLUBlocksScene
    Production Hi-Res: manim -pqh linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py DeterminantsLUBlocksScene
    Headless Hi-Res:   manim -qh linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py DeterminantsLUBlocksScene
    Single Act Test:   manim -ql linear_algebra/sprint_09_determinants_lu_blocks/scene_determinants_lu_blocks.py Act1SignedAreaOrientation
"""

from __future__ import annotations

import math
import numpy as np
from scipy.linalg import lu
from manim import *

# -----------------------------------------------------------------------------
# Semantic Color Palette
# -----------------------------------------------------------------------------
I_HAT_COLOR = "#83C167"
J_HAT_COLOR = "#FC6255"
K_HAT_COLOR = "#58C4DD"
VEC_COLOR = "#FFFF00"
SUBSPACE_COLOR = "#29ABCA"
ERROR_COLOR = "#FF862F"
AREA_COLOR = "#9A72AC"

BG_COLOR = "#1C1C24"
GHOST_COLOR = "#414868"
TEXT_COLOR = "#ECEFF4"
MUTED_TEXT = "#A3BE8C"

# -----------------------------------------------------------------------------
# Module-Top NumPy Constants & Dynamic Pre-Flight Assertions
# -----------------------------------------------------------------------------
# Act 1: 2D Matrices
A_SHEAR = np.array([[1.0, 1.5], [0.0, 1.0]], dtype=float)
A_SCALE_SHEAR = np.array([[2.0, 0.8], [0.4, 1.5]], dtype=float)
A_REFLECT = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=float)

# Act 2: 3D A = LU (P = I_3, unit lower L, positive diagonal U) & Rank-2 Collapse
L_3D = np.array([
    [1.0, 0.0, 0.0],
    [0.5, 1.0, 0.0],
    [0.35, -0.4, 1.0],
], dtype=float)
U_3D = np.array([
    [1.5, 0.5, 0.25],
    [0.0, 1.2, 0.35],
    [0.0, 0.0, 1.4],
], dtype=float)
A_3D = L_3D @ U_3D
P_LU_CHECK, L_LU_CHECK, U_LU_CHECK = lu(A_3D)
U_3D_SINGULAR = U_3D.copy()
U_3D_SINGULAR[2, 2] = 0.0
A_3D_SINGULAR = L_3D @ U_3D_SINGULAR

# Act 3: 4x4 Block Matrix M = [[A, B], [C, D]] & Rank-1 Matrix Determinant Lemma
A_BLK = np.array([[2.0, 0.0], [0.0, 3.0]], dtype=float)
B_BLK = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=float)
C_BLK = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=float)
D_BLK = np.array([[3.0, 1.0], [1.0, 2.0]], dtype=float)
M_BLK = np.block([[A_BLK, B_BLK], [C_BLK, D_BLK]])
SCHUR_BLK = D_BLK - C_BLK @ np.linalg.inv(A_BLK) @ B_BLK

A_LEMMA = np.array([[1.5, 0.3], [0.2, 1.2]], dtype=float)
U_LEMMA = np.array([0.8, 0.6], dtype=float)
V_LEMMA = np.array([0.7, 0.5], dtype=float)
A_LEMMA_UPDATED = A_LEMMA + np.outer(U_LEMMA, V_LEMMA)

# Act 4: IEEE-754 Float64 Overflow / Underflow Dimensions
MAX_DIM_IEEE = 1200
IEEE_OVERFLOW_DIM = 1024
IEEE_UNDERFLOW_DIM = 1075

# Pre-flight dynamic invariants
assert np.isclose(np.linalg.det(A_SHEAR), 1.0, atol=1e-14)
assert np.isclose(np.linalg.det(A_SCALE_SHEAR), 2.68, atol=1e-14)
assert np.isclose(np.linalg.det(A_REFLECT), -1.0, atol=1e-14)
assert np.allclose(P_LU_CHECK, np.eye(3), atol=1e-14)
assert np.allclose(L_LU_CHECK, L_3D, atol=1e-14)
assert np.allclose(U_LU_CHECK, U_3D, atol=1e-14)
assert np.isclose(np.linalg.det(L_3D), 1.0, atol=1e-14)
assert np.isclose(np.linalg.det(A_3D), float(np.prod(np.diag(U_3D))), atol=1e-13)
assert np.isclose(np.linalg.det(A_3D_SINGULAR), 0.0, atol=1e-14)
assert np.isclose(
    np.linalg.det(M_BLK),
    np.linalg.det(A_BLK) * np.linalg.det(SCHUR_BLK),
    atol=1e-12,
)
assert np.isclose(
    np.linalg.det(A_LEMMA_UPDATED),
    np.linalg.det(A_LEMMA) * (1.0 + float(V_LEMMA @ np.linalg.solve(A_LEMMA, U_LEMMA))),
    atol=1e-12,
)


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def make_hud_panel(
    content: Mobject,
    buff: float = 0.2,
    corner_radius: float = 0.1,
    stroke_color: str = GHOST_COLOR,
    stroke_width: float = 1.4,
    min_width: float = 0.0,
) -> VGroup:
    """Wrap HUD content in a standardized dark panel (fill=BLACK, opacity=0.88)."""
    bg = RoundedRectangle(
        corner_radius=corner_radius,
        width=max(content.width + 2.0 * buff, min_width),
        height=content.height + 2.0 * buff,
        fill_color=BLACK,
        fill_opacity=0.88,
        stroke_color=stroke_color,
        stroke_width=stroke_width,
    )
    bg.move_to(content.get_center())
    panel = VGroup(bg, content)
    panel.set_z_index(20)
    content.set_z_index(21)
    return panel


def safe_arrow_2d(
    start: np.ndarray,
    end: np.ndarray,
    color: str = VEC_COLOR,
    stroke_width: float = 4.5,
) -> Mobject:
    """Return a clean 2D Arrow or zero-length Dot if start == end."""
    if np.linalg.norm(end[:2] - start[:2]) < 1e-3:
        return Dot(point=start, radius=0.05, color=color)
    return Arrow(
        start,
        end,
        buff=0,
        color=color,
        stroke_width=stroke_width,
        max_tip_length_to_length_ratio=0.18,
        max_stroke_width_to_length_ratio=6.0,
    )


def safe_arrow_3d(
    axes: ThreeDAxes,
    start3: np.ndarray,
    end3: np.ndarray,
    color: str = VEC_COLOR,
) -> Mobject:
    """Return a fast 3D Line + lean Dot3D tip (avoids heavy cylinder Surface overhead)."""
    p0 = axes.c2p(*start3)
    p1 = axes.c2p(*end3)
    if np.linalg.norm(p1 - p0) < 1e-3:
        return Dot3D(point=p0, radius=0.05, color=color, resolution=(6, 6))
    return VGroup(
        Line(p0, p1, color=color, stroke_width=5.5),
        Dot3D(point=p1, radius=0.06, color=color, resolution=(6, 6)),
    )


def make_transformed_grid(
    plane: NumberPlane,
    mat: np.ndarray,
    x_vals: range = range(-3, 4),
    y_vals: range = range(-3, 4),
    color: str = SUBSPACE_COLOR,
    stroke_opacity: float = 0.48,
    stroke_width: float = 1.4,
) -> VGroup:
    """Build lightweight transformed grid lines mapped by 2x2 matrix mat."""
    lines = VGroup()
    x_min, x_max = float(x_vals[0]), float(x_vals[-1])
    y_min, y_max = float(y_vals[0]), float(y_vals[-1])
    for x in x_vals:
        p0 = plane.c2p(*(mat @ np.array([float(x), y_min])))
        p1 = plane.c2p(*(mat @ np.array([float(x), y_max])))
        lines.add(Line(p0, p1, color=color, stroke_opacity=stroke_opacity, stroke_width=stroke_width))
    for y in y_vals:
        p0 = plane.c2p(*(mat @ np.array([x_min, float(y)])))
        p1 = plane.c2p(*(mat @ np.array([x_max, float(y)])))
        lines.add(Line(p0, p1, color=color, stroke_opacity=stroke_opacity, stroke_width=stroke_width))
    return lines


def make_parallelepiped_3d(
    axes: ThreeDAxes,
    mat3: np.ndarray,
    fill_color: str = AREA_COLOR,
    fill_opacity: float = 0.24,
    edge_color: str = TEXT_COLOR,
) -> VGroup:
    """Create 6 translucent faces + 12 edges for the image of [0,1]^3 under mat3."""
    c1, c2, c3 = mat3[:, 0], mat3[:, 1], mat3[:, 2]
    verts_3d = [
        np.zeros(3),
        c1,
        c2,
        c1 + c2,
        c3,
        c1 + c3,
        c2 + c3,
        c1 + c2 + c3,
    ]
    pts = [axes.c2p(*v) for v in verts_3d]
    face_indices = [
        (0, 1, 3, 2),
        (4, 5, 7, 6),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 3, 7, 5),
    ]
    edge_indices = [
        (0, 1), (0, 2), (1, 3), (2, 3),
        (4, 5), (4, 6), (5, 7), (6, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    group = VGroup()
    for f in face_indices:
        poly = Polygon(
            pts[f[0]], pts[f[1]], pts[f[2]], pts[f[3]],
            fill_color=fill_color,
            fill_opacity=fill_opacity,
            stroke_width=0.0,
        )
        group.add(poly)
    for i, j in edge_indices:
        group.add(Line(pts[i], pts[j], color=edge_color, stroke_width=2.0, stroke_opacity=0.85))
    return group


# -----------------------------------------------------------------------------
# Base Scene Class (Hybrid 2D/3D ThreeDScene)
# -----------------------------------------------------------------------------
class BaseDeterminantsLUBlocksScene(ThreeDScene):
    """Base ThreeDScene providing hybrid 2D/3D camera control, HUD pinning, and 4 acts."""

    def setup(self):
        super().setup()
        self.camera.background_color = BG_COLOR
        # Start flat for 2D Act 1 (Rule 5)
        self.set_camera_orientation(phi=0.0, theta=-90.0 * DEGREES)
        self._active_huds: list[Mobject] = []

    def pin_hud(self, panel: Mobject, corner=UL, buff: float = 0.2):
        """Pin 2D HUD panel to camera frame and track for clean teardown."""
        panel.to_corner(corner, buff=buff)
        self.add_fixed_in_frame_mobjects(panel)
        self._active_huds.append(panel)

    def clear_huds(self, run_time: float = 0.45):
        """FadeOut and remove all fixed-in-frame HUD panels cleanly."""
        if not self._active_huds:
            return
        for h in self._active_huds:
            for member in h.family_members_with_points():
                member.clear_updaters()
            h.clear_updaters()
        self.play(*[FadeOut(h) for h in self._active_huds], run_time=run_time)
        self.remove_fixed_in_frame_mobjects(*self._active_huds)
        self.camera.fixed_in_frame_mobjects.clear()
        self.remove(*self._active_huds)
        self._active_huds.clear()

    def swap_hud(self, old_panel: Mobject, new_content: Mobject, corner=UR, min_width: float = 0.0, run_time: float = 0.35) -> VGroup:
        """Cleanly replace a fixed-in-frame HUD panel without Transform glyph glitches."""
        new_panel = make_hud_panel(new_content, min_width=min_width)
        new_panel.to_corner(corner, buff=0.2)
        for m in old_panel.family_members_with_points():
            m.clear_updaters()
        self.play(FadeOut(old_panel, run_time=run_time * 0.5))
        self.remove_fixed_in_frame_mobjects(old_panel)
        self.remove(old_panel)
        if old_panel in self._active_huds:
            self._active_huds.remove(old_panel)
        self.add_fixed_in_frame_mobjects(new_panel)
        self._active_huds.append(new_panel)
        self.play(FadeIn(new_panel, run_time=run_time * 0.5))
        return new_panel

    def bind_live_number(self, num_mob: DecimalNumber | Integer, getter):
        """Update a DecimalNumber/Integer inside a fixed_in_frame HUD safely."""
        def _upd(m):
            m.set_value(getter())
            m.set_z_index(21)
            self.camera.add_fixed_in_frame_mobjects(m)
        num_mob.add_updater(_upd)

    def make_isotropic_plane(
        self,
        x_range=(-3, 3, 1),
        y_range=(-2.5, 2.5, 1),
        scale: float = 1.05,
        stroke_opacity: float = 0.22,
    ) -> NumberPlane:
        """Create dimmed ghost NumberPlane with isotropic unit scaling."""
        x_span = x_range[1] - x_range[0]
        y_span = y_range[1] - y_range[0]
        return NumberPlane(
            x_range=list(x_range),
            y_range=list(y_range),
            x_length=x_span * scale,
            y_length=y_span * scale,
            background_line_style={
                "stroke_color": GHOST_COLOR,
                "stroke_width": 1.2,
                "stroke_opacity": stroke_opacity,
            },
            axis_config={
                "stroke_color": "#5E6888",
                "stroke_width": 1.5,
                "stroke_opacity": max(stroke_opacity + 0.15, 0.35),
            },
        )

    # -------------------------------------------------------------------------
    # Act 1: Signed Area & Orientation Flip in 2D (~27s)
    # -------------------------------------------------------------------------
    def run_act1(self):
        self.stop_ambient_camera_rotation()
        self.set_camera_orientation(phi=0.0, theta=-90.0 * DEGREES)

        plane = self.make_isotropic_plane(x_range=(-3, 3, 1), y_range=(-2.5, 2.5, 1), scale=1.08, stroke_opacity=0.22)
        plane.shift(DOWN * 0.15)
        origin_pt = plane.c2p(0.0, 0.0)
        origin_dot = Dot(point=origin_pt, radius=0.06, color=WHITE).set_z_index(12)

        # HUDs (UL, UR, DR)
        title_box = VGroup(
            Text("Sprint 9: Determinants, LU & Blocks", font_size=20, color=TEXT_COLOR, weight=BOLD),
            Text("Act 1: Signed Area & Orientation Flip", font_size=14, color=SUBSPACE_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        title_hud = make_hud_panel(title_box)
        self.pin_hud(title_hud, corner=UL)

        mat_label = MathTex(
            r"A = \begin{bmatrix} 1.0 & 0.0 \\ 0.0 & 1.0 \end{bmatrix},\;\det(A)=+1.00",
            font_size=21,
            color=TEXT_COLOR,
        )
        mat_hud = make_hud_panel(mat_label, min_width=4.6)
        self.pin_hud(mat_hud, corner=UR)

        det_num = DecimalNumber(1.00, num_decimal_places=2, include_sign=True, font_size=24, color=AREA_COLOR)
        orient_txt = Text("CCW (+)", font_size=16, color=I_HAT_COLOR, weight=BOLD)
        readout_inner = VGroup(
            VGroup(Text("det(A) =", font_size=18, color=TEXT_COLOR), det_num).arrange(RIGHT, buff=0.1),
            orient_txt,
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        readout_hud = make_hud_panel(readout_inner, min_width=2.6)
        self.pin_hud(readout_hud, corner=DR)

        # Matrix blend state via ValueTrackers
        m00, m01, m10, m11 = ValueTracker(1.0), ValueTracker(0.0), ValueTracker(0.0), ValueTracker(1.0)
        show_altitude = ValueTracker(0.0)

        def current_mat() -> np.ndarray:
            return np.array([
                [m00.get_value(), m01.get_value()],
                [m10.get_value(), m11.get_value()],
            ], dtype=float)

        live_grid = always_redraw(
            lambda: make_transformed_grid(
                plane,
                current_mat(),
                x_vals=range(-3, 4),
                y_vals=range(-2, 3),
                color=SUBSPACE_COLOR,
                stroke_opacity=0.38,
            )
        )

        def make_unit_poly() -> Mobject:
            M = current_mat()
            d = float(np.linalg.det(M))
            c = AREA_COLOR if d >= 0.0 else RED_C
            p0 = plane.c2p(0.0, 0.0)
            p1 = plane.c2p(*(M @ np.array([1.0, 0.0])))
            p2 = plane.c2p(*(M @ np.array([1.0, 1.0])))
            p3 = plane.c2p(*(M @ np.array([0.0, 1.0])))
            return Polygon(p0, p1, p2, p3, fill_color=c, fill_opacity=0.45, stroke_color=c, stroke_width=2.5)

        unit_poly = always_redraw(make_unit_poly)
        vec_i = always_redraw(lambda: safe_arrow_2d(origin_pt, plane.c2p(*(current_mat() @ np.array([1.0, 0.0]))), color=I_HAT_COLOR))
        vec_j = always_redraw(lambda: safe_arrow_2d(origin_pt, plane.c2p(*(current_mat() @ np.array([0.0, 1.0]))), color=J_HAT_COLOR))

        def make_orient_arc() -> Mobject:
            M = current_mat()
            d = float(np.linalg.det(M))
            if abs(d) < 0.08:
                return VMobject()
            c1 = M @ np.array([1.0, 0.0])
            c2 = M @ np.array([0.0, 1.0])
            a1 = math.atan2(c1[1], c1[0])
            a2 = math.atan2(c2[1], c2[0])
            delta = (a2 - a1 + math.pi) % (2.0 * math.pi) - math.pi
            center = plane.c2p(*(0.45 * (c1 + c2)))
            arc_col = I_HAT_COLOR if delta > 0 else RED_C
            return CurvedArrow(
                center + np.array([0.22 * math.cos(a1), 0.22 * math.sin(a1), 0.0]),
                center + np.array([0.22 * math.cos(a1 + delta), 0.22 * math.sin(a1 + delta), 0.0]),
                angle=delta * 0.85,
                color=arc_col,
                stroke_width=3.0,
                tip_length=0.14,
            )

        orient_arc = always_redraw(make_orient_arc)

        def make_altitude_marker() -> Mobject:
            if show_altitude.get_value() < 0.5:
                return VMobject()
            M = current_mat()
            c2 = M @ np.array([0.0, 1.0])
            foot = plane.c2p(c2[0], 0.0)
            tip = plane.c2p(c2[0], c2[1])
            base_line = Line(origin_pt, foot + RIGHT * 0.4)
            alt_line = DashedLine(foot, tip, color=VEC_COLOR, stroke_width=3.0)
            ra = RightAngle(base_line, Line(foot, tip), length=0.18, quadrant=(-1, 1) if c2[0] > 0 else (1, 1), color=VEC_COLOR, stroke_width=2.2)
            h_lbl = MathTex("h=1", font_size=18, color=VEC_COLOR).next_to(alt_line, RIGHT, buff=0.08)
            return VGroup(alt_line, ra, h_lbl)

        altitude_group = always_redraw(make_altitude_marker)

        # Initial RightAngle on standard basis
        init_ra = RightAngle(
            Line(origin_pt, plane.c2p(1.0, 0.0)),
            Line(origin_pt, plane.c2p(0.0, 1.0)),
            length=0.22,
            color=SUBSPACE_COLOR,
            stroke_width=2.2,
        )

        self.bind_live_number(det_num, lambda: float(np.linalg.det(current_mat())))

        self.play(
            FadeIn(plane),
            FadeIn(live_grid),
            FadeIn(unit_poly),
            FadeIn(vec_i),
            FadeIn(vec_j),
            FadeIn(orient_arc),
            FadeIn(init_ra),
            FadeIn(origin_dot),
            FadeIn(title_hud),
            FadeIn(mat_hud),
            FadeIn(readout_hud),
            run_time=1.4,
        )
        self.add(altitude_group)
        self.wait(1.6)

        # Transition 1: Pure Shear A_SHEAR = [[1, 1.5], [0, 1]], det = 1
        new_mat_lbl1 = MathTex(
            rf"A_{{\text{{shear}}}} = \begin{{bmatrix}} 1.0 & 1.5 \\ 0.0 & 1.0 \end{{bmatrix}},\;\det={np.linalg.det(A_SHEAR):+.2f}",
            font_size=21,
            color=TEXT_COLOR,
        )
        mat_hud = self.swap_hud(mat_hud, new_mat_lbl1, corner=UR, min_width=4.6, run_time=0.4)
        self.play(FadeOut(init_ra), show_altitude.animate.set_value(1.0), run_time=0.4)
        self.play(
            m00.animate.set_value(A_SHEAR[0, 0]),
            m01.animate.set_value(A_SHEAR[0, 1]),
            m10.animate.set_value(A_SHEAR[1, 0]),
            m11.animate.set_value(A_SHEAR[1, 1]),
            run_time=3.6,
        )
        self.wait(2.4)

        # Transition 2: Scale + Shear A_SCALE_SHEAR = [[2, 0.8], [0.4, 1.5]], det = 2.68
        new_mat_lbl2 = MathTex(
            rf"A_{{\text{{scale}}}} = \begin{{bmatrix}} 2.0 & 0.8 \\ 0.4 & 1.5 \end{{bmatrix}},\;\det={np.linalg.det(A_SCALE_SHEAR):+.2f}",
            font_size=21,
            color=TEXT_COLOR,
        )
        mat_hud = self.swap_hud(mat_hud, new_mat_lbl2, corner=UR, min_width=4.6, run_time=0.4)
        self.play(show_altitude.animate.set_value(0.0), run_time=0.3)
        self.play(
            m00.animate.set_value(A_SCALE_SHEAR[0, 0]),
            m01.animate.set_value(A_SCALE_SHEAR[0, 1]),
            m10.animate.set_value(A_SCALE_SHEAR[1, 0]),
            m11.animate.set_value(A_SCALE_SHEAR[1, 1]),
            run_time=3.6,
        )
        self.wait(2.4)

        # Transition 3: Orientation Flip A_REFLECT = [[0, 1], [1, 0]], det = -1
        new_mat_lbl3 = MathTex(
            rf"A_{{\text{{flip}}}} = \begin{{bmatrix}} 0.0 & 1.0 \\ 1.0 & 0.0 \end{{bmatrix}},\;\det={np.linalg.det(A_REFLECT):+.2f}",
            font_size=21,
            color=RED_C,
        )
        mat_hud = self.swap_hud(mat_hud, new_mat_lbl3, corner=UR, min_width=4.6, run_time=0.4)
        self.play(
            m00.animate.set_value(A_REFLECT[0, 0]),
            m01.animate.set_value(A_REFLECT[0, 1]),
            m10.animate.set_value(A_REFLECT[1, 0]),
            m11.animate.set_value(A_REFLECT[1, 1]),
            run_time=3.8,
        )
        det_num_final = DecimalNumber(float(np.linalg.det(A_REFLECT)), num_decimal_places=2, include_sign=True, font_size=24, color=RED_C)
        flip_inner = VGroup(
            VGroup(Text("det(A) =", font_size=18, color=TEXT_COLOR), det_num_final).arrange(RIGHT, buff=0.1),
            Text("CW (-) FLIPPED", font_size=16, color=RED_C, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        readout_hud = self.swap_hud(readout_hud, flip_inner, corner=DR, min_width=2.6, run_time=0.4)
        self.wait(2.4)

        # Teardown Act 1
        for m in (live_grid, unit_poly, vec_i, vec_j, orient_arc, altitude_group):
            m.clear_updaters()
        self.play(
            FadeOut(plane),
            FadeOut(live_grid),
            FadeOut(unit_poly),
            FadeOut(vec_i),
            FadeOut(vec_j),
            FadeOut(orient_arc),
            FadeOut(altitude_group),
            FadeOut(origin_dot),
            run_time=0.6,
        )
        self.clear_huds(run_time=0.5)

    # -------------------------------------------------------------------------
    # Act 2: 3D Parallelepiped Volume & A = LU (~31s)
    # -------------------------------------------------------------------------
    def run_act2(self):
        self.stop_ambient_camera_rotation()
        self.move_camera(phi=65.0 * DEGREES, theta=-45.0 * DEGREES, run_time=1.5)

        axes = ThreeDAxes(
            x_range=[-1, 3, 1],
            y_range=[-1, 3, 1],
            z_range=[-1, 3, 1],
            x_length=5.0,
            y_length=5.0,
            z_length=5.0,
            axis_config={"color": GHOST_COLOR, "stroke_width": 1.5, "include_ticks": True, "tick_size": 0.05},
        )
        axes.shift(DOWN * 0.4)
        origin_dot = Dot3D(point=axes.c2p(0, 0, 0), radius=0.07, color=WHITE, resolution=(6, 6))

        title_box = VGroup(
            Text("Act 2: 3D Volume & A = LU Decomposition", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("L shears (det=1) -> U scales diagonal (prod U_ii)", font_size=13, color=SUBSPACE_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        title_hud = make_hud_panel(title_box)
        self.pin_hud(title_hud, corner=UL)

        eq_tex = MathTex(
            r"A = L U \implies \det(A) = \underbrace{\det(L)}_{=1}\prod_{i=1}^3 U_{ii}",
            font_size=20,
            color=TEXT_COLOR,
        )
        eq_hud = make_hud_panel(eq_tex)
        self.pin_hud(eq_hud, corner=UR)

        # Stage trackers: s_L in [0, 1], s_U in [0, 1], s_collapse in [0, 1]
        s_L = ValueTracker(0.0)
        s_U = ValueTracker(0.0)
        s_col = ValueTracker(0.0)

        def mat3_now() -> np.ndarray:
            Lt = np.eye(3) + s_L.get_value() * (L_3D - np.eye(3))
            Ut_target = U_3D.copy()
            Ut_target[2, 2] = U_3D[2, 2] * (1.0 - s_col.get_value())
            Ut = np.eye(3) + s_U.get_value() * (Ut_target - np.eye(3))
            return Lt @ Ut

        def make_dr_box(stage_label: str, stage_color: str, num_color: str) -> tuple[VGroup, DecimalNumber]:
            vn = DecimalNumber(float(np.linalg.det(mat3_now())), num_decimal_places=2, font_size=23, color=num_color)
            inner = VGroup(
                VGroup(Text("Vol = det =", font_size=17, color=TEXT_COLOR), vn).arrange(RIGHT, buff=0.1),
                Text(stage_label, font_size=15, color=stage_color, weight=BOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
            return inner, vn

        dr_inner, vol_num = make_dr_box("Identity Cube [0,1]^3", I_HAT_COLOR, AREA_COLOR)
        dr_hud = make_hud_panel(dr_inner, min_width=3.8)
        self.pin_hud(dr_hud, corner=DR)

        self.bind_live_number(vol_num, lambda: float(np.linalg.det(mat3_now())))

        live_box = always_redraw(
            lambda: make_parallelepiped_3d(
                axes,
                mat3_now(),
                fill_color=ERROR_COLOR if s_col.get_value() > 0.75 else AREA_COLOR,
                fill_opacity=0.28,
            )
        )
        vec_a1 = always_redraw(lambda: safe_arrow_3d(axes, np.zeros(3), mat3_now()[:, 0], color=I_HAT_COLOR))
        vec_a2 = always_redraw(lambda: safe_arrow_3d(axes, np.zeros(3), mat3_now()[:, 1], color=J_HAT_COLOR))
        vec_a3 = always_redraw(lambda: safe_arrow_3d(axes, np.zeros(3), mat3_now()[:, 2], color=K_HAT_COLOR))

        self.play(
            Create(axes),
            FadeIn(origin_dot),
            FadeIn(live_box),
            FadeIn(vec_a1),
            FadeIn(vec_a2),
            FadeIn(vec_a3),
            FadeIn(title_hud),
            FadeIn(eq_hud),
            FadeIn(dr_hud),
            run_time=1.5,
        )
        self.wait(1.5)

        # Stage 1: L shear (det(L) = 1.00 unchanged!)
        dr_inner1, vol_num1 = make_dr_box("Stage 1: L Shear (det L = 1.00)", K_HAT_COLOR, AREA_COLOR)
        self.bind_live_number(vol_num1, lambda: float(np.linalg.det(mat3_now())))
        dr_hud = self.swap_hud(dr_hud, dr_inner1, corner=DR, min_width=3.8, run_time=0.4)
        self.play(s_L.animate.set_value(1.0), run_time=3.8)
        self.wait(2.0)

        # Stage 2: U scaling + upper shear -> det(A) = prod U_ii = 2.52
        det_a_val = float(np.linalg.det(A_3D))
        dr_inner2, vol_num2 = make_dr_box(f"Stage 2: U Scales Vol -> {det_a_val:.2f}", I_HAT_COLOR, I_HAT_COLOR)
        self.bind_live_number(vol_num2, lambda: float(np.linalg.det(mat3_now())))
        dr_hud = self.swap_hud(dr_hud, dr_inner2, corner=DR, min_width=3.8, run_time=0.4)
        self.play(s_U.animate.set_value(1.0), run_time=4.0)
        self.move_camera(phi=68.0 * DEGREES, theta=-25.0 * DEGREES, run_time=2.0)
        self.wait(1.6)

        # Stage 3: Collapse U_33 -> 0 -> Rank-2 singular pancake (det = 0.00)
        dr_inner3, vol_num3 = make_dr_box("Rank-2 Pancake (U_33=0 -> det=0)", ERROR_COLOR, ERROR_COLOR)
        self.bind_live_number(vol_num3, lambda: float(np.linalg.det(mat3_now())))
        dr_hud = self.swap_hud(dr_hud, dr_inner3, corner=DR, min_width=3.8, run_time=0.4)
        self.play(s_col.animate.set_value(1.0), run_time=4.0)
        self.wait(2.2)

        # Teardown Act 2 & return flat to 2D
        for m in (live_box, vec_a1, vec_a2, vec_a3):
            m.clear_updaters()
        self.play(
            FadeOut(axes),
            FadeOut(origin_dot),
            FadeOut(live_box),
            FadeOut(vec_a1),
            FadeOut(vec_a2),
            FadeOut(vec_a3),
            run_time=0.6,
        )
        self.clear_huds(run_time=0.5)
        self.move_camera(phi=0.0, theta=-90.0 * DEGREES, run_time=1.2)

    # -------------------------------------------------------------------------
    # Act 3: Block Determinants, Schur Complement & Matrix Determinant Lemma (~26s)
    # -------------------------------------------------------------------------
    def run_act3(self):
        self.stop_ambient_camera_rotation()
        self.set_camera_orientation(phi=0.0, theta=-90.0 * DEGREES)

        title_box = VGroup(
            Text("Act 3: Block Schur Complement & Det Lemma", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("Gaussian Marginals & Rank-1 Updates (Murphy §7.3.5)", font_size=13, color=SUBSPACE_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        title_hud = make_hud_panel(title_box)
        self.pin_hud(title_hud, corner=UL)

        det_m = float(np.linalg.det(M_BLK))
        det_a = float(np.linalg.det(A_BLK))
        det_s = float(np.linalg.det(SCHUR_BLK))
        dr_box = VGroup(
            MathTex(rf"\det(M) = {det_m:.2f},\quad \det(A)={det_a:.2f}", font_size=18, color=I_HAT_COLOR),
            MathTex(rf"\det(D - CA^{{-1}}B) = {det_s:.4f} \implies {det_a*det_s:.2f}", font_size=18, color=SUBSPACE_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        dr_hud = make_hud_panel(dr_box)
        self.pin_hud(dr_hud, corner=DR)

        # Part A: Color-Coded Algebraic Morph of 2x2 Block Elimination
        block_eq1 = MathTex(
            r"M = \begin{bmatrix} A & B \\ C & D \end{bmatrix}",
            substrings_to_isolate=["A", "B", "C", "D"],
            font_size=34,
        )
        block_eq1.set_color_by_tex("A", I_HAT_COLOR)
        block_eq1.set_color_by_tex("B", J_HAT_COLOR)
        block_eq1.set_color_by_tex("C", K_HAT_COLOR)
        block_eq1.set_color_by_tex("D", VEC_COLOR)
        block_eq1.move_to(UP * 1.45)

        elim_op = MathTex(
            r"\begin{bmatrix} A & B \\ C & D \end{bmatrix}"
            r"\begin{bmatrix} I & -A^{-1}B \\ 0 & I \end{bmatrix}"
            r"= \begin{bmatrix} A & 0 \\ C & D - CA^{-1}B \end{bmatrix}",
            substrings_to_isolate=["A", "B", "C", "D"],
            font_size=28,
        )
        elim_op.set_color_by_tex("A", I_HAT_COLOR)
        elim_op.set_color_by_tex("B", J_HAT_COLOR)
        elim_op.set_color_by_tex("C", K_HAT_COLOR)
        elim_op.set_color_by_tex("D", VEC_COLOR)
        elim_op.move_to(UP * 0.25)

        schur_thm = MathTex(
            r"\det(M) = \det(A)\,\det\!\left(D - CA^{-1}B\right)",
            substrings_to_isolate=["A", "B", "C", "D"],
            font_size=30,
        )
        schur_thm.set_color_by_tex("A", I_HAT_COLOR)
        schur_thm.set_color_by_tex("B", J_HAT_COLOR)
        schur_thm.set_color_by_tex("C", K_HAT_COLOR)
        schur_thm.set_color_by_tex("D", VEC_COLOR)
        schur_thm.move_to(DOWN * 1.05)

        mvn_note = MathTex(
            r"\text{MVN Conditional: } \Sigma_{2|1} = \Sigma_{22} - \Sigma_{21}\Sigma_{11}^{-1}\Sigma_{12}",
            font_size=22,
            color=SUBSPACE_COLOR,
        ).move_to(DOWN * 2.0)

        self.play(FadeIn(title_hud), FadeIn(dr_hud), Write(block_eq1), run_time=1.6)
        self.wait(1.4)
        self.play(TransformMatchingTex(block_eq1.copy(), elim_op), run_time=2.6)
        self.wait(2.0)
        self.play(Write(schur_thm), FadeIn(mvn_note), run_time=2.0)
        self.wait(3.2)

        # Transition to Part B: Matrix Determinant Lemma geometric + algebraic view
        self.play(
            FadeOut(block_eq1),
            FadeOut(elim_op),
            FadeOut(schur_thm),
            FadeOut(mvn_note),
            run_time=0.7,
        )

        plane = self.make_isotropic_plane(x_range=(-1, 4, 1), y_range=(-1, 3, 1), scale=0.82, stroke_opacity=0.22)
        plane.shift(LEFT * 2.2 + DOWN * 0.45)

        alpha_r1 = ValueTracker(0.0)
        det_a_lem = float(np.linalg.det(A_LEMMA))
        factor_lem = 1.0 + float(V_LEMMA @ np.linalg.solve(A_LEMMA, U_LEMMA))
        det_upd = float(np.linalg.det(A_LEMMA_UPDATED))

        lemma_eq = MathTex(
            r"\det(A + \mathbf{u}\mathbf{v}^\top) = \det(A)\,(1 + \mathbf{v}^\top A^{-1}\mathbf{u})",
            font_size=21,
            color=TEXT_COLOR,
        )
        lemma_hud = make_hud_panel(lemma_eq)
        self.pin_hud(lemma_hud, corner=UR)

        ur_vals = VGroup(
            MathTex(rf"\det(A) = {det_a_lem:.3f}", font_size=22, color=AREA_COLOR),
            MathTex(rf"1 + \mathbf{{v}}^\top A^{{-1}}\mathbf{{u}} = {factor_lem:.4f}", font_size=22, color=VEC_COLOR),
            MathTex(rf"\det(A+\mathbf{{u}}\mathbf{{v}}^\top) = {det_upd:.4f}", font_size=24, color=I_HAT_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to(RIGHT * 3.35 + UP * 0.1)

        def lemma_poly_now() -> Mobject:
            t = alpha_r1.get_value()
            M_now = A_LEMMA + t * np.outer(U_LEMMA, V_LEMMA)
            p0 = plane.c2p(0.0, 0.0)
            p1 = plane.c2p(*(M_now @ np.array([1.0, 0.0])))
            p2 = plane.c2p(*(M_now @ np.array([1.0, 1.0])))
            p3 = plane.c2p(*(M_now @ np.array([0.0, 1.0])))
            return Polygon(p0, p1, p2, p3, fill_color=AREA_COLOR, fill_opacity=0.42, stroke_color=VEC_COLOR if t > 0.05 else AREA_COLOR, stroke_width=2.5)

        lem_poly = always_redraw(lemma_poly_now)
        lem_c1 = always_redraw(lambda: safe_arrow_2d(plane.c2p(0, 0), plane.c2p(*((A_LEMMA + alpha_r1.get_value() * np.outer(U_LEMMA, V_LEMMA))[:, 0])), color=I_HAT_COLOR))
        lem_c2 = always_redraw(lambda: safe_arrow_2d(plane.c2p(0, 0), plane.c2p(*((A_LEMMA + alpha_r1.get_value() * np.outer(U_LEMMA, V_LEMMA))[:, 1])), color=J_HAT_COLOR))
        u_arrow = safe_arrow_2d(plane.c2p(*A_LEMMA[:, 0]), plane.c2p(*(A_LEMMA[:, 0] + V_LEMMA[0] * U_LEMMA)), color=VEC_COLOR, stroke_width=3.5)

        self.play(
            FadeIn(plane),
            FadeIn(lem_poly),
            FadeIn(lem_c1),
            FadeIn(lem_c2),
            FadeIn(lemma_hud),
            Write(ur_vals),
            run_time=1.6,
        )
        self.play(FadeIn(u_arrow), alpha_r1.animate.set_value(1.0), run_time=3.8)
        self.wait(3.2)

        for m in (lem_poly, lem_c1, lem_c2):
            m.clear_updaters()
        self.play(
            FadeOut(plane),
            FadeOut(lem_poly),
            FadeOut(lem_c1),
            FadeOut(lem_c2),
            FadeOut(u_arrow),
            FadeOut(ur_vals),
            run_time=0.6,
        )
        self.clear_huds(run_time=0.5)

    # -------------------------------------------------------------------------
    # Act 4: IEEE-754 Overflow/Underflow vs. slogdet & DAGMA (~26s)
    # -------------------------------------------------------------------------
    def run_act4(self):
        self.stop_ambient_camera_rotation()
        self.set_camera_orientation(phi=0.0, theta=-90.0 * DEGREES)

        title_box = VGroup(
            Text("Act 4: IEEE-754 Overflow vs. slogdet & DAGMA", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("float64: det(2I_d)=inf at d=1024, det(0.5I_d)=0 at d=1075", font_size=13, color=ERROR_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        title_hud = make_hud_panel(title_box)
        self.pin_hud(title_hud, corner=UL)

        ml_eq = VGroup(
            MathTex(r"\text{MVN: } -\tfrac{1}{2}\log|\Sigma|", font_size=18, color=I_HAT_COLOR),
            MathTex(r"\text{DAGMA: } -\log\det(sI - W\circ W) + d\log s", font_size=18, color=K_HAT_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        ml_hud = make_hud_panel(ml_eq)
        self.pin_hud(ml_hud, corner=UR)

        # Dual Plots: Left = clipped log10(det) showing inf/0 cliff; Right = exact slogdet (+/- d ln 2)
        ax_left = Axes(
            x_range=[0, 1200, 300],
            y_range=[-350, 350, 150],
            x_length=5.0,
            y_length=3.4,
            axis_config={"color": "#7A84A8", "stroke_width": 1.6},
            tips=False,
        ).move_to(LEFT * 3.3 + DOWN * 0.4)
        ax_right = Axes(
            x_range=[0, 1200, 300],
            y_range=[-900, 900, 450],
            x_length=5.0,
            y_length=3.4,
            axis_config={"color": "#7A84A8", "stroke_width": 1.6},
            tips=False,
        ).move_to(RIGHT * 3.2 + DOWN * 0.4)

        lbl_l = Text("np.linalg.det (log10 scale, clipped)", font_size=15, color=ERROR_COLOR, weight=BOLD).next_to(ax_left, UP, buff=0.38)
        lbl_r = Text("np.linalg.slogdet (exact d ln 2)", font_size=15, color=I_HAT_COLOR, weight=BOLD).next_to(ax_right, UP, buff=0.38)

        # Overflow / underflow walls on left axis
        wall_ov = DashedLine(ax_left.c2p(IEEE_OVERFLOW_DIM, 0), ax_left.c2p(IEEE_OVERFLOW_DIM, 350), color=ERROR_COLOR, stroke_width=2.2)
        wall_un = DashedLine(ax_left.c2p(IEEE_UNDERFLOW_DIM, 0), ax_left.c2p(IEEE_UNDERFLOW_DIM, -350), color=RED_C, stroke_width=2.2)
        ov_tag = Text("d=1024: inf", font_size=13, color=ERROR_COLOR).next_to(wall_ov, LEFT, buff=0.12).shift(UP * 0.75)
        un_tag = Text("d=1075: 0.0", font_size=13, color=RED_C).next_to(wall_un, LEFT, buff=0.12).shift(DOWN * 0.75)

        d_tracker = ValueTracker(1.0)

        def make_act4_dr(status_str: str, status_col: str) -> tuple[VGroup, Integer, DecimalNumber]:
            d_n = Integer(int(round(d_tracker.get_value())), font_size=19, color=VEC_COLOR)
            s_n = DecimalNumber(float(d_tracker.get_value() * math.log(2.0)), num_decimal_places=1, font_size=19, color=I_HAT_COLOR)
            row1 = VGroup(Text("d =", font_size=16, color=TEXT_COLOR), d_n).arrange(RIGHT, buff=0.12)
            row2 = VGroup(Text("slogdet =", font_size=16, color=TEXT_COLOR), s_n).arrange(RIGHT, buff=0.12)
            inner = VGroup(
                row1,
                row2,
                Text(status_str, font_size=15, color=status_col, weight=BOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
            return inner, d_n, s_n

        dr_inner, d_val_num, slog_val_num = make_act4_dr("det finite (< 1.8e308)", I_HAT_COLOR)
        dr_hud = make_hud_panel(dr_inner, min_width=4.0)
        self.pin_hud(dr_hud, corner=DR)

        self.bind_live_number(d_val_num, lambda: int(round(d_tracker.get_value())))
        self.bind_live_number(slog_val_num, lambda: float(d_tracker.get_value() * math.log(2.0)))

        def build_left_curves() -> Mobject:
            d_max = max(2.0, d_tracker.get_value())
            log10_2 = math.log10(2.0)
            xs_up = np.linspace(1.0, min(d_max, 1023.0), 40)
            pts_up = [ax_left.c2p(float(x), float(x * log10_2)) for x in xs_up]
            g = VGroup()
            if len(pts_up) >= 2:
                g.add(VMobject(color=I_HAT_COLOR, stroke_width=3.0).set_points_as_corners(pts_up))
            if d_max >= IEEE_OVERFLOW_DIM:
                pts_ov = [ax_left.c2p(1023.0, 1023.0 * log10_2), ax_left.c2p(IEEE_OVERFLOW_DIM, 345.0), ax_left.c2p(d_max, 345.0)]
                g.add(VMobject(color=ERROR_COLOR, stroke_width=3.2).set_points_as_corners(pts_ov))
            xs_dn = np.linspace(1.0, min(d_max, 1074.0), 40)
            pts_dn = [ax_left.c2p(float(x), float(-x * log10_2)) for x in xs_dn]
            if len(pts_dn) >= 2:
                g.add(VMobject(color=K_HAT_COLOR, stroke_width=3.0).set_points_as_corners(pts_dn))
            if d_max >= IEEE_UNDERFLOW_DIM:
                pts_un = [ax_left.c2p(1074.0, -1074.0 * log10_2), ax_left.c2p(IEEE_UNDERFLOW_DIM, -345.0), ax_left.c2p(d_max, -345.0)]
                g.add(VMobject(color=RED_C, stroke_width=3.2).set_points_as_corners(pts_un))
            return g

        def build_right_curves() -> Mobject:
            d_max = max(2.0, d_tracker.get_value())
            ln2 = math.log(2.0)
            p_up0, p_up1 = ax_right.c2p(1.0, ln2), ax_right.c2p(d_max, d_max * ln2)
            p_dn0, p_dn1 = ax_right.c2p(1.0, -ln2), ax_right.c2p(d_max, -d_max * ln2)
            return VGroup(
                Line(p_up0, p_up1, color=I_HAT_COLOR, stroke_width=3.2),
                Line(p_dn0, p_dn1, color=K_HAT_COLOR, stroke_width=3.2),
            )

        left_curves = always_redraw(build_left_curves)
        right_curves = always_redraw(build_right_curves)

        self.play(
            Create(ax_left),
            Create(ax_right),
            FadeIn(lbl_l),
            FadeIn(lbl_r),
            FadeIn(wall_ov),
            FadeIn(wall_un),
            FadeIn(ov_tag),
            FadeIn(un_tag),
            FadeIn(title_hud),
            FadeIn(ml_hud),
            FadeIn(dr_hud),
            run_time=1.5,
        )
        self.add(left_curves, right_curves)
        self.play(d_tracker.animate.set_value(float(IEEE_OVERFLOW_DIM)), run_time=5.0, rate_func=linear)
        dr_ov, d_n1, s_n1 = make_act4_dr("2^d = inf (OVERFLOW!)", ERROR_COLOR)
        self.bind_live_number(d_n1, lambda: int(round(d_tracker.get_value())))
        self.bind_live_number(s_n1, lambda: float(d_tracker.get_value() * math.log(2.0)))
        dr_hud = self.swap_hud(dr_hud, dr_ov, corner=DR, min_width=4.0, run_time=0.4)
        self.wait(1.4)

        self.play(d_tracker.animate.set_value(float(IEEE_UNDERFLOW_DIM)), run_time=2.6, rate_func=linear)
        dr_un, d_n2, s_n2 = make_act4_dr("2^d = inf | 2^-d = 0.0", RED_C)
        self.bind_live_number(d_n2, lambda: int(round(d_tracker.get_value())))
        self.bind_live_number(s_n2, lambda: float(d_tracker.get_value() * math.log(2.0)))
        dr_hud = self.swap_hud(dr_hud, dr_un, corner=DR, min_width=4.0, run_time=0.4)
        self.wait(1.4)

        self.play(d_tracker.animate.set_value(float(MAX_DIM_IEEE)), run_time=2.4, rate_func=linear)
        self.wait(3.8)

        # Verify actual float64 IEEE overflow/underflow dynamically at the end
        assert math.isinf(float(np.linalg.det(2.0 * np.eye(1100))))
        assert float(np.linalg.det(0.5 * np.eye(1100))) == 0.0
        _, ld_exact = np.linalg.slogdet(2.0 * np.eye(1100))
        assert np.isclose(ld_exact, 1100.0 * math.log(2.0), atol=1e-10)

        for m in (left_curves, right_curves):
            m.clear_updaters()
        self.play(
            FadeOut(ax_left),
            FadeOut(ax_right),
            FadeOut(lbl_l),
            FadeOut(lbl_r),
            FadeOut(wall_ov),
            FadeOut(wall_un),
            FadeOut(ov_tag),
            FadeOut(un_tag),
            FadeOut(left_curves),
            FadeOut(right_curves),
            run_time=0.6,
        )
        self.clear_huds(run_time=0.5)


# -----------------------------------------------------------------------------
# Individual Act Classes & Master Scene
# -----------------------------------------------------------------------------
class Act1SignedAreaOrientation(BaseDeterminantsLUBlocksScene):
    def construct(self):
        self.run_act1()


class Act2VolumeLUParallelepiped(BaseDeterminantsLUBlocksScene):
    def construct(self):
        self.run_act2()


class Act3BlockSchurLemma(BaseDeterminantsLUBlocksScene):
    def construct(self):
        self.run_act3()


class Act4OverflowSlogdetDAGMA(BaseDeterminantsLUBlocksScene):
    def construct(self):
        self.run_act4()


class DeterminantsLUBlocksScene(BaseDeterminantsLUBlocksScene):
    """Master 4-Act Scene: Determinants, A = LU, Block Schur Complement & slogdet."""

    def construct(self):
        self.run_act1()
        self.run_act2()
        self.run_act3()
        self.run_act4()
