"""
Sprint 10: Eigenvalues, Characteristic Polynomial & Spectral Stability (ManimCE v0.18+)
Curriculum: Linear Algebra & Theoretical CS / Machine Learning Foundations
References: MML §4.2, Murphy PML §7.4.1-7.4.2, ILA Ch. 9, Kreyszig §8.1-8.2, Grewal Ch. 2, GATE CS/DA

This production script implements the 4-act pedagogical narrative:
- Act 1: 360-deg Collinearity Radar (u(theta) vs A u(theta), gold eigenline flares)
- Act 2: det(A - lambda I) = 0 Grid Crush (synchronized 2D crush & characteristic curve)
- Act 3: Complex Eigenvalues, Defective Shear (AM=2, GM=1) & GATE Shortcuts
- Act 4: Wilkinson Polynomial 2^-23 Explosion, Gershgorin Disks & QR Iteration Preview

Render Commands:
    Preview Low-Res:   manim -pql linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py EigenvaluesCharacteristicScene
    Headless Low-Res:  manim -ql linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py EigenvaluesCharacteristicScene
    Production Hi-Res: manim -pqh linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py EigenvaluesCharacteristicScene
    Headless Hi-Res:   manim -qh linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py EigenvaluesCharacteristicScene
    Single Act Test:   manim -ql linear_algebra/sprint_10_eigenvalues_characteristic/scene_eigenvalues_characteristic.py Act1CollinearityRadar
"""

from __future__ import annotations

import math
import numpy as np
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
GOLD_FLASH = "#F9E498"

# -----------------------------------------------------------------------------
# Module-Top NumPy Constants & Dynamic Pre-Flight Assertions
# -----------------------------------------------------------------------------
A_EIG = np.array([[2.5, 0.75], [0.5, 1.5]], dtype=float)
_eigvals_raw, _eigvecs_raw = np.linalg.eig(A_EIG)
_order = np.argsort(_eigvals_raw)[::-1]  # lambda_1 > lambda_2
EIGVALS_A = np.real(_eigvals_raw[_order])
EIGVECS_A = np.real(_eigvecs_raw[:, _order])
LAMBDA_1, LAMBDA_2 = float(EIGVALS_A[0]), float(EIGVALS_A[1])
EIG_ANGLES = sorted([
    math.atan2(float(EIGVECS_A[1, 1]), float(EIGVECS_A[0, 1])) % (2.0 * math.pi),
    math.atan2(float(EIGVECS_A[1, 0]), float(EIGVECS_A[0, 0])) % (2.0 * math.pi),
    (math.atan2(float(EIGVECS_A[1, 1]), float(EIGVECS_A[0, 1])) + math.pi) % (2.0 * math.pi),
    (math.atan2(float(EIGVECS_A[1, 0]), float(EIGVECS_A[0, 0])) + math.pi) % (2.0 * math.pi),
])

ROT_ANGLE = math.pi / 4.0
R_ROT = np.array([
    [math.cos(ROT_ANGLE), -math.sin(ROT_ANGLE)],
    [math.sin(ROT_ANGLE), math.cos(ROT_ANGLE)],
], dtype=float)

A_DEFECT = np.array([[2.0, 1.0], [0.0, 2.0]], dtype=float)

WILKINSON_DEG = 20
WILKINSON_EPS = 2.0 ** -23


def exact_wilkinson_coeffs(deg: int = WILKINSON_DEG) -> np.ndarray:
    """Compute exact integer-expanded coefficients of prod_{k=1..deg} (x - k)."""
    coeffs = [1]
    for k in range(1, deg + 1):
        nxt = [0] * (len(coeffs) + 1)
        for i, c in enumerate(coeffs):
            nxt[i] += c
            nxt[i + 1] -= k * c
        coeffs = nxt
    return np.array(coeffs, dtype=float)


WILK_COEFFS = exact_wilkinson_coeffs(WILKINSON_DEG)
WILK_COEFFS_PERT = WILK_COEFFS.copy()
WILK_COEFFS_PERT[1] += WILKINSON_EPS
WILK_ROOTS_EXACT = np.arange(1.0, float(WILKINSON_DEG + 1))
WILK_ROOTS_PERT = np.roots(WILK_COEFFS_PERT)

A_GERSH = np.array([
    [4.0, 0.6, 0.3],
    [0.5, 2.0, 0.4],
    [0.2, -0.3, -1.0],
], dtype=float)
EIGS_GERSH = np.linalg.eigvals(A_GERSH)

# Pre-flight dynamic invariants
assert np.isclose(LAMBDA_1 + LAMBDA_2, float(np.trace(A_EIG)), atol=1e-13)
assert np.isclose(LAMBDA_1 * LAMBDA_2, float(np.linalg.det(A_EIG)), atol=1e-13)
for idx in range(2):
    v = EIGVECS_A[:, idx]
    lam = EIGVALS_A[idx]
    assert np.allclose(A_EIG @ v, lam * v, atol=1e-13)
assert np.allclose(np.abs(np.linalg.eigvals(R_ROT)), 1.0, atol=1e-14)
assert np.linalg.matrix_rank(A_DEFECT - 2.0 * np.eye(2)) == 1
assert float(np.max(np.abs(np.imag(WILK_ROOTS_PERT)))) > 2.0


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
    """Wrap HUD content in standardized dark panel (fill=BLACK, opacity=0.88)."""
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
    """Return clean 2D Arrow or Dot fallback when start == end."""
    if np.linalg.norm(end[:2] - start[:2]) < 1e-3:
        return Dot(point=start, radius=0.05, color=color)
    return Arrow(
        start,
        end,
        buff=0,
        color=color,
        stroke_width=stroke_width,
        max_tip_length_to_length_ratio=0.16,
        max_stroke_width_to_length_ratio=5.5,
    )


def make_transformed_grid(
    plane: NumberPlane,
    mat: np.ndarray,
    x_vals: range = range(-3, 4),
    y_vals: range = range(-3, 4),
    color: str = SUBSPACE_COLOR,
    stroke_opacity: float = 0.45,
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


def angle_between_deg(u: np.ndarray, v: np.ndarray) -> float:
    """Compute unsigned angle in degrees between non-zero 2D vectors."""
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    cos_t = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
    return math.degrees(math.acos(cos_t))


def qr_iteration_trace(A: np.ndarray, steps: int = 25) -> tuple[list[float], np.ndarray]:
    """Run QR iteration A_k = Q_k R_k, A_{k+1} = R_k Q_k and track subdiagonal norm."""
    Ak = A.astype(float).copy()
    off_norms = [float(np.linalg.norm(np.tril(Ak, -1)))]
    for _ in range(steps):
        Q, R = np.linalg.qr(Ak)
        Ak = R @ Q
        off_norms.append(float(np.linalg.norm(np.tril(Ak, -1))))
    return off_norms, Ak


# -----------------------------------------------------------------------------
# Base Scene Class
# -----------------------------------------------------------------------------
class BaseEigenvaluesScene(Scene):
    """Base Scene providing ghost planes, HUD pinning, and 4-act methods."""

    def setup(self):
        super().setup()
        self.camera.background_color = BG_COLOR
        self._active_huds: list[Mobject] = []

    def pin_hud(self, panel: Mobject, corner=UL, buff: float = 0.2):
        panel.to_corner(corner, buff=buff)
        self.add(panel)
        self._active_huds.append(panel)

    def clear_huds(self, run_time: float = 0.45):
        if not self._active_huds:
            return
        for h in self._active_huds:
            for m in h.family_members_with_points():
                m.clear_updaters()
            h.clear_updaters()
        self.play(*[FadeOut(h) for h in self._active_huds], run_time=run_time)
        self.remove(*self._active_huds)
        self._active_huds.clear()

    def make_isotropic_plane(
        self,
        x_range=(-3, 3, 1),
        y_range=(-3, 3, 1),
        scale: float = 0.9,
        stroke_opacity: float = 0.22,
    ) -> NumberPlane:
        """Create dimmed ghost NumberPlane with exact 1:1 isotropic scaling."""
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
    # Act 1: 360-deg Collinearity Radar (~26s)
    # -------------------------------------------------------------------------
    def run_act1(self):
        plane = self.make_isotropic_plane(x_range=(-3, 3, 1), y_range=(-3, 3, 1), scale=0.92, stroke_opacity=0.22)
        plane.shift(DOWN * 0.2)
        origin_pt = plane.c2p(0.0, 0.0)
        origin_dot = Dot(point=origin_pt, radius=0.06, color=WHITE).set_z_index(12)

        title_box = VGroup(
            Text("Sprint 10: Eigenvalues & Characteristic Poly", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("Act 1: 360-deg Collinearity Radar", font_size=14, color=SUBSPACE_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        title_hud = make_hud_panel(title_box)
        self.pin_hud(title_hud, corner=UL)

        mat_tex = MathTex(
            r"A = \begin{bmatrix} 2.5 & 0.75 \\ 0.5 & 1.5 \end{bmatrix},\quad A\mathbf{v} = \lambda\mathbf{v}",
            font_size=20,
            color=TEXT_COLOR,
        )
        mat_hud = make_hud_panel(mat_tex, min_width=4.3)
        self.pin_hud(mat_hud, corner=UR)

        theta_tr = ValueTracker(0.0)

        def u_vec() -> np.ndarray:
            th = theta_tr.get_value()
            return np.array([math.cos(th), math.sin(th)], dtype=float)

        def au_vec() -> np.ndarray:
            return A_EIG @ u_vec()

        # Unit circle S^1 & image ellipse A(S^1)
        ts = np.linspace(0.0, 2.0 * math.pi, 120)
        circle_pts = [plane.c2p(math.cos(t), math.sin(t)) for t in ts]
        ellipse_pts = [plane.c2p(*(A_EIG @ np.array([math.cos(t), math.sin(t)]))) for t in ts]
        unit_circle = VMobject(color=VEC_COLOR, stroke_width=2.0, stroke_opacity=0.45).set_points_as_corners(circle_pts)
        image_ellipse = VMobject(color=BLUE_C, stroke_width=2.2, stroke_opacity=0.6).set_points_as_corners(ellipse_pts)

        # Live sweeping arrows + eigenline flare
        arrow_u = always_redraw(lambda: safe_arrow_2d(origin_pt, plane.c2p(*u_vec()), color=VEC_COLOR, stroke_width=4.5))
        arrow_au = always_redraw(lambda: safe_arrow_2d(origin_pt, plane.c2p(*au_vec()), color=BLUE_C, stroke_width=4.5))

        def build_collinear_flare() -> Mobject:
            ang = angle_between_deg(u_vec(), au_vec())
            if ang > 4.0:
                return VMobject()
            u = u_vec()
            p_neg = plane.c2p(*(-3.2 * u))
            p_pos = plane.c2p(*(3.2 * u))
            return Line(p_neg, p_pos, color=GOLD_FLASH, stroke_width=3.0, stroke_opacity=0.85)

        flare_line = always_redraw(build_collinear_flare)

        # DR Live Telemetry HUD (keep content z_index > bg z_index via updater)
        deg_num = DecimalNumber(0.0, num_decimal_places=1, font_size=19, color=VEC_COLOR)
        ang_num = DecimalNumber(angle_between_deg(u_vec(), au_vec()), num_decimal_places=1, font_size=19, color=BLUE_C)
        norm_num = DecimalNumber(float(np.linalg.norm(au_vec())), num_decimal_places=2, font_size=19, color=I_HAT_COLOR)

        dr_rows = VGroup(
            VGroup(Text("theta (deg) =", font_size=15, color=TEXT_COLOR), deg_num).arrange(RIGHT, buff=0.1),
            VGroup(Text("angle(u, Au) =", font_size=15, color=TEXT_COLOR), ang_num).arrange(RIGHT, buff=0.1),
            VGroup(Text("||Au||_2 =", font_size=15, color=TEXT_COLOR), norm_num).arrange(RIGHT, buff=0.1),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        dr_hud = make_hud_panel(dr_rows, min_width=3.3)
        self.pin_hud(dr_hud, corner=DR)

        def _upd_deg(m):
            m.set_value(math.degrees(theta_tr.get_value()) % 360.0)
            m.set_z_index(21)

        def _upd_ang(m):
            val = angle_between_deg(u_vec(), au_vec())
            m.set_value(val)
            m.set_color(GOLD_FLASH if val < 4.0 else BLUE_C)
            m.set_z_index(21)

        def _upd_norm(m):
            m.set_value(float(np.linalg.norm(au_vec())))
            m.set_z_index(21)

        deg_num.add_updater(_upd_deg)
        ang_num.add_updater(_upd_ang)
        norm_num.add_updater(_upd_norm)

        self.play(
            FadeIn(plane),
            Create(unit_circle),
            Create(image_ellipse),
            FadeIn(origin_dot),
            FadeIn(title_hud),
            FadeIn(mat_hud),
            FadeIn(dr_hud),
            run_time=1.4,
        )
        self.add(flare_line, arrow_au, arrow_u)
        self.wait(0.8)

        # Sweep 0 -> 2*pi, pausing on each collinear eigen-angle
        stops = EIG_ANGLES + [2.0 * math.pi]
        # Pair each angle in EIG_ANGLES with its eigenvalue (v1 vs v2)
        lam_tags = []
        for ang_stop in EIG_ANGLES:
            u_s = np.array([math.cos(ang_stop), math.sin(ang_stop)])
            ratio = float(np.linalg.norm(A_EIG @ u_s))
            lam_tags.append(LAMBDA_1 if abs(ratio - LAMBDA_1) < abs(ratio - LAMBDA_2) else LAMBDA_2)

        persistent_eigenlines = VGroup()
        prev = 0.0
        for idx, target_th in enumerate(stops):
            dur = max(1.6, 4.2 * (target_th - prev) / math.pi)
            self.play(theta_tr.animate.set_value(target_th), run_time=dur, rate_func=linear)
            if idx < len(EIG_ANGLES):
                u_s = u_vec()
                lam_s = lam_tags[idx]
                line_col = I_HAT_COLOR if abs(lam_s - LAMBDA_1) < 0.1 else K_HAT_COLOR
                if idx < 2:
                    eline = DashedLine(
                        plane.c2p(*(-3.1 * u_s)),
                        plane.c2p(*(3.1 * u_s)),
                        color=line_col,
                        stroke_width=2.2,
                        stroke_opacity=0.75,
                    )
                    lbl = MathTex(rf"\lambda \approx {lam_s:.2f}", font_size=20, color=GOLD_FLASH).next_to(
                        plane.c2p(*(au_vec())), UR if u_s[1] >= 0 else DR, buff=0.12
                    )
                    persistent_eigenlines.add(eline, lbl)
                    self.play(FadeIn(eline), FadeIn(lbl), run_time=0.5)
                self.wait(1.6)
            prev = target_th

        self.wait(3.0)
        for m in (flare_line, arrow_au, arrow_u):
            m.clear_updaters()
        self.play(
            FadeOut(plane),
            FadeOut(unit_circle),
            FadeOut(image_ellipse),
            FadeOut(origin_dot),
            FadeOut(flare_line),
            FadeOut(arrow_au),
            FadeOut(arrow_u),
            FadeOut(persistent_eigenlines),
            run_time=0.6,
        )
        self.clear_huds(run_time=0.5)

    # -------------------------------------------------------------------------
    # Act 2: det(A - lambda I) = 0 Grid Crush (~27s)
    # -------------------------------------------------------------------------
    def run_act2(self):
        plane = self.make_isotropic_plane(x_range=(-3, 3, 1), y_range=(-3, 3, 1), scale=0.76, stroke_opacity=0.22)
        plane.move_to(LEFT * 3.2 + DOWN * 0.25)
        origin_pt = plane.c2p(0.0, 0.0)
        origin_dot = Dot(point=origin_pt, radius=0.05, color=WHITE).set_z_index(12)

        title_box = VGroup(
            Text("Act 2: det(A - lambda I) = 0 Grid Crush", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("Space collapses to 1D ONLY at eigenvalues", font_size=14, color=SUBSPACE_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        title_hud = make_hud_panel(title_box)
        self.pin_hud(title_hud, corner=UL)

        eq_hud_tex = MathTex(
            r"p(\lambda) = \det(A - \lambda I) = \lambda^2 - 4\lambda + 3.375",
            font_size=19,
            color=TEXT_COLOR,
        )
        eq_hud = make_hud_panel(eq_hud_tex, min_width=4.8)
        self.pin_hud(eq_hud, corner=UR)

        # Right-hand Characteristic Curve Graph
        ax = Axes(
            x_range=[-1.0, 4.0, 1.0],
            y_range=[-3.0, 9.0, 3.0],
            x_length=4.9,
            y_length=3.5,
            axis_config={"color": "#7A84A8", "stroke_width": 1.8},
            tips=False,
        ).move_to(RIGHT * 3.2 + DOWN * 0.1)
        ax_lbl = Text("p(lambda) = det(A - lambda I)", font_size=15, color=SUBSPACE_COLOR, weight=BOLD).next_to(ax, UP, buff=0.16)
        ax_ra = RightAngle(
            Line(ax.c2p(0, 0), ax.c2p(1, 0)),
            Line(ax.c2p(0, 0), ax.c2p(0, 1)),
            length=0.18,
            color=SUBSPACE_COLOR,
            stroke_width=2.0,
        )

        def char_poly(lam: float) -> float:
            return float(np.linalg.det(A_EIG - lam * np.eye(2)))

        curve = ax.plot(char_poly, x_range=[-0.8, 3.95], color=SUBSPACE_COLOR, stroke_width=3.0)
        root1_dot = Dot(ax.c2p(LAMBDA_1, 0.0), radius=0.07, color=GOLD_FLASH)
        root2_dot = Dot(ax.c2p(LAMBDA_2, 0.0), radius=0.07, color=GOLD_FLASH)

        lam_tr = ValueTracker(-0.5)

        def shifted_mat() -> np.ndarray:
            return A_EIG - lam_tr.get_value() * np.eye(2)

        live_grid = always_redraw(
            lambda: make_transformed_grid(
                plane,
                shifted_mat(),
                x_vals=range(-2, 3),
                y_vals=range(-2, 3),
                color=SUBSPACE_COLOR,
                stroke_opacity=0.45,
            )
        )

        def make_crush_poly() -> Mobject:
            M = shifted_mat()
            d = abs(float(np.linalg.det(M)))
            col = GOLD_FLASH if d < 0.08 else AREA_COLOR
            p0 = plane.c2p(0.0, 0.0)
            p1 = plane.c2p(*(M @ np.array([1.0, 0.0])))
            p2 = plane.c2p(*(M @ np.array([1.0, 1.0])))
            p3 = plane.c2p(*(M @ np.array([0.0, 1.0])))
            return Polygon(p0, p1, p2, p3, fill_color=col, fill_opacity=0.4, stroke_color=col, stroke_width=2.2)

        crush_poly = always_redraw(make_crush_poly)
        vec_c1 = always_redraw(lambda: safe_arrow_2d(origin_pt, plane.c2p(*(shifted_mat() @ np.array([1.0, 0.0]))), color=I_HAT_COLOR, stroke_width=4.0))
        vec_c2 = always_redraw(lambda: safe_arrow_2d(origin_pt, plane.c2p(*(shifted_mat() @ np.array([0.0, 1.0]))), color=J_HAT_COLOR, stroke_width=4.0))
        live_graph_dot = always_redraw(
            lambda: Dot(ax.c2p(lam_tr.get_value(), char_poly(lam_tr.get_value())), radius=0.085, color=VEC_COLOR).set_z_index(15)
        )

        def make_nullspace_marker() -> Mobject:
            M = shifted_mat()
            if abs(float(np.linalg.det(M))) > 0.12:
                return VMobject()
            # Null vector of M = A - lam I and column direction
            _, _, Vt = np.linalg.svd(M)
            null_v = Vt[-1]
            col_dir = M[:, 0] if np.linalg.norm(M[:, 0]) > 1e-4 else M[:, 1]
            col_u = col_dir / max(float(np.linalg.norm(col_dir)), 1e-8)
            n_line = Line(plane.c2p(*(-2.6 * null_v)), plane.c2p(*(2.6 * null_v)), color=GOLD_FLASH, stroke_width=3.2)
            perp_u = np.array([-col_u[1], col_u[0]])
            ra = RightAngle(
                Line(origin_pt, plane.c2p(*(col_u))),
                Line(origin_pt, plane.c2p(*(perp_u))),
                length=0.2,
                color=GOLD_FLASH,
                stroke_width=2.4,
            )
            return VGroup(n_line, ra)

        null_marker = always_redraw(make_nullspace_marker)

        lam_num = DecimalNumber(-0.50, num_decimal_places=2, include_sign=True, font_size=19, color=VEC_COLOR)
        det_num = DecimalNumber(char_poly(-0.5), num_decimal_places=2, include_sign=True, font_size=19, color=AREA_COLOR)
        dr_inner = VGroup(
            VGroup(Text("lambda =", font_size=16, color=TEXT_COLOR), lam_num).arrange(RIGHT, buff=0.1),
            VGroup(Text("det(A - lam I) =", font_size=16, color=TEXT_COLOR), det_num).arrange(RIGHT, buff=0.1),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        dr_hud = make_hud_panel(dr_inner, min_width=3.4)
        self.pin_hud(dr_hud, corner=DR)

        def _upd_lam(m):
            m.set_value(lam_tr.get_value())
            m.set_z_index(21)

        def _upd_det(m):
            d = char_poly(lam_tr.get_value())
            m.set_value(d)
            m.set_color(GOLD_FLASH if abs(d) < 0.08 else AREA_COLOR)
            m.set_z_index(21)

        lam_num.add_updater(_upd_lam)
        det_num.add_updater(_upd_det)

        self.play(
            FadeIn(plane),
            FadeIn(live_grid),
            FadeIn(crush_poly),
            FadeIn(vec_c1),
            FadeIn(vec_c2),
            FadeIn(origin_dot),
            Create(ax),
            FadeIn(ax_lbl),
            FadeIn(ax_ra),
            Create(curve),
            FadeIn(root1_dot),
            FadeIn(root2_dot),
            FadeIn(title_hud),
            FadeIn(eq_hud),
            FadeIn(dr_hud),
            run_time=1.6,
        )
        self.add(live_graph_dot, null_marker)
        self.wait(1.2)

        # Sweep to root lambda_2 (~1.21) -> collapse!
        self.play(lam_tr.animate.set_value(LAMBDA_2), run_time=5.2, rate_func=smooth)
        crush_tag2 = MathTex(rf"\lambda_2 \approx {LAMBDA_2:.2f}\;(\text{{rank}}=1)", font_size=19, color=GOLD_FLASH).next_to(plane, UP, buff=0.12)
        self.play(FadeIn(crush_tag2), run_time=0.5)
        self.wait(3.2)

        # Sweep to root lambda_1 (~2.79) -> collapse!
        self.play(FadeOut(crush_tag2), run_time=0.35)
        self.play(lam_tr.animate.set_value(LAMBDA_1), run_time=5.2, rate_func=smooth)
        crush_tag1 = MathTex(rf"\lambda_1 \approx {LAMBDA_1:.2f}\;(\text{{rank}}=1)", font_size=19, color=GOLD_FLASH).next_to(plane, UP, buff=0.12)
        self.play(FadeIn(crush_tag1), run_time=0.5)
        self.wait(3.8)

        # Complete sweep to 3.8
        self.play(FadeOut(crush_tag1), lam_tr.animate.set_value(3.8), run_time=3.5)
        self.wait(2.2)

        for m in (live_grid, crush_poly, vec_c1, vec_c2, live_graph_dot, null_marker):
            m.clear_updaters()
        self.play(
            FadeOut(plane),
            FadeOut(live_grid),
            FadeOut(crush_poly),
            FadeOut(vec_c1),
            FadeOut(vec_c2),
            FadeOut(origin_dot),
            FadeOut(ax),
            FadeOut(ax_lbl),
            FadeOut(ax_ra),
            FadeOut(curve),
            FadeOut(root1_dot),
            FadeOut(root2_dot),
            FadeOut(live_graph_dot),
            FadeOut(null_marker),
            run_time=0.6,
        )
        self.clear_huds(run_time=0.5)

    # -------------------------------------------------------------------------
    # Act 3: Complex Eigenvalues, Defective Shear & GATE Shortcuts (~26s)
    # -------------------------------------------------------------------------
    def run_act3(self):
        title_box = VGroup(
            Text("Act 3: Spectral Regimes & GATE Shortcuts", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("Real Distinct vs Complex Rotation vs Defective Shear", font_size=13, color=SUBSPACE_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        title_hud = make_hud_panel(title_box)
        self.pin_hud(title_hud, corner=UL)

        # Color-coded GATE Shortcuts HUD (UR)
        gate_eqs = VGroup(
            MathTex(r"\sum \lambda_i =", r"\operatorname{Tr}(A)", r",\quad \prod \lambda_i =", r"\det(A)", font_size=18),
            MathTex(r"\lambda(", r"A + kI", r") = \lambda + k,\quad \lambda(", r"A^m", r") = \lambda^m", font_size=18),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        gate_eqs[0].set_color_by_tex("Tr", I_HAT_COLOR)
        gate_eqs[0].set_color_by_tex("det", K_HAT_COLOR)
        gate_eqs[1].set_color_by_tex("kI", VEC_COLOR)
        gate_eqs[1].set_color_by_tex("A^m", AREA_COLOR)
        gate_hud = make_hud_panel(gate_eqs, min_width=4.9)
        self.pin_hud(gate_hud, corner=UR)

        plane = self.make_isotropic_plane(x_range=(-3, 3, 1), y_range=(-3, 3, 1), scale=0.68, stroke_opacity=0.22)
        plane.move_to(LEFT * 3.35 + DOWN * 0.35)
        origin_pt = plane.c2p(0.0, 0.0)
        origin_dot = Dot(point=origin_pt, radius=0.05, color=WHITE).set_z_index(12)

        # Right-hand Regime Comparison Cards
        r1_card = VGroup(
            Text("1. Distinct Real (Diagonalizable)", font_size=17, color=I_HAT_COLOR, weight=BOLD),
            MathTex(rf"\lambda_1 \approx {LAMBDA_1:.2f},\; \lambda_2 \approx {LAMBDA_2:.2f}\; (\text{{AM}}=\text{{GM}}=1)", font_size=19, color=TEXT_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        r2_card = VGroup(
            Text("2. Pure Rotation R(45 deg) (Complex)", font_size=17, color=K_HAT_COLOR, weight=BOLD),
            MathTex(r"\lambda = e^{\pm i\pi/4} \in \mathbb{C}\; (\text{Zero real eigenlines})", font_size=19, color=TEXT_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        r3_card = VGroup(
            Text("3. Defective Shear [[2,1],[0,2]]", font_size=17, color=J_HAT_COLOR, weight=BOLD),
            MathTex(r"\lambda = 2:\; \text{AM}=2 > \text{GM}=1\; (\text{Not diag.})", font_size=19, color=TEXT_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        cards = VGroup(r1_card, r2_card, r3_card).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to(RIGHT * 3.15 + DOWN * 0.1)

        dr_hud = make_hud_panel(
            MathTex(r"\sigma(\mathbf{u}\mathbf{v}^\top) = \{\mathbf{v}^\top\mathbf{u},\, 0, \dots, 0\}", font_size=18, color=VEC_COLOR),
            min_width=3.6,
        )
        self.pin_hud(dr_hud, corner=DR)

        # Regime 1 visual: 2 real eigenlines + transformed grid A_EIG
        g1 = make_transformed_grid(plane, A_EIG, x_vals=range(-2, 3), y_vals=range(-2, 3), color=I_HAT_COLOR, stroke_opacity=0.35)
        e1_line = Line(plane.c2p(*(-2.8 * EIGVECS_A[:, 0])), plane.c2p(*(2.8 * EIGVECS_A[:, 0])), color=I_HAT_COLOR, stroke_width=3.2)
        e2_line = Line(plane.c2p(*(-2.8 * EIGVECS_A[:, 1])), plane.c2p(*(2.8 * EIGVECS_A[:, 1])), color=K_HAT_COLOR, stroke_width=3.2)

        self.play(
            FadeIn(plane),
            FadeIn(origin_dot),
            FadeIn(title_hud),
            FadeIn(gate_hud),
            FadeIn(dr_hud),
            FadeIn(g1),
            Create(e1_line),
            Create(e2_line),
            FadeIn(r1_card),
            run_time=1.8,
        )
        self.wait(3.2)

        # Regime 2 visual: R_ROT sweeping u -> R u (always 45 deg off!)
        rot_th = ValueTracker(0.0)
        rot_u = always_redraw(lambda: safe_arrow_2d(origin_pt, plane.c2p(1.5 * math.cos(rot_th.get_value()), 1.5 * math.sin(rot_th.get_value())), color=VEC_COLOR, stroke_width=4.0))
        rot_ru = always_redraw(lambda: safe_arrow_2d(origin_pt, plane.c2p(*(R_ROT @ np.array([1.5 * math.cos(rot_th.get_value()), 1.5 * math.sin(rot_th.get_value())]))), color=K_HAT_COLOR, stroke_width=4.0))

        self.play(
            FadeOut(g1),
            FadeOut(e1_line),
            FadeOut(e2_line),
            FadeIn(r2_card),
            run_time=0.7,
        )
        self.add(rot_u, rot_ru)
        self.play(rot_th.animate.set_value(2.0 * math.pi), run_time=5.4, rate_func=linear)
        self.wait(2.4)

        # Regime 3 visual: Defective Shear [[2, 1], [0, 2]]
        rot_u.clear_updaters()
        rot_ru.clear_updaters()
        s_def = ValueTracker(0.0)
        def_grid = always_redraw(
            lambda: make_transformed_grid(
                plane,
                np.eye(2) + s_def.get_value() * (A_DEFECT - np.eye(2)),
                x_vals=range(-2, 3),
                y_vals=range(-2, 3),
                color=J_HAT_COLOR,
                stroke_opacity=0.40,
            )
        )
        only_eigenline = Line(plane.c2p(-2.8, 0.0), plane.c2p(2.8, 0.0), color=GOLD_FLASH, stroke_width=3.6)

        self.play(FadeOut(rot_u), FadeOut(rot_ru), FadeIn(r3_card), run_time=0.6)
        self.add(def_grid)
        self.play(s_def.animate.set_value(1.0), Create(only_eigenline), run_time=4.2)
        self.wait(4.5)

        def_grid.clear_updaters()
        self.play(
            FadeOut(plane),
            FadeOut(origin_dot),
            FadeOut(def_grid),
            FadeOut(only_eigenline),
            FadeOut(cards),
            run_time=0.6,
        )
        self.clear_huds(run_time=0.5)

    # -------------------------------------------------------------------------
    # Act 4: Wilkinson Polynomial, Gershgorin Disks & QR Iteration (~24s)
    # -------------------------------------------------------------------------
    def run_act4(self):
        title_box = VGroup(
            Text("Act 4: Wilkinson Explosion, Gershgorin & QR", font_size=19, color=TEXT_COLOR, weight=BOLD),
            Text("Never solve det(A-lambda I)=0 numerically; use QR!", font_size=14, color=ERROR_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        title_hud = make_hud_panel(title_box)
        self.pin_hud(title_hud, corner=UL)

        qr_steps, ak_final = qr_iteration_trace(A_GERSH, steps=25)
        ur_box = VGroup(
            MathTex(r"A_k = Q_k R_k,\quad A_{k+1} = R_k Q_k", font_size=19, color=I_HAT_COLOR),
            MathTex(rf"\|\text{{tril}}(A_{{25}}, -1)\|_F = {qr_steps[-1]:.2e}", font_size=18, color=K_HAT_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        ur_hud = make_hud_panel(ur_box, min_width=4.0)
        self.pin_hud(ur_hud, corner=UR)

        # Left Complex Plane: Wilkinson Degree-20 Polynomial Roots
        ax_w = Axes(
            x_range=[0, 22, 5],
            y_range=[-4, 4, 2],
            x_length=5.4,
            y_length=3.5,
            axis_config={"color": "#7A84A8", "stroke_width": 1.6},
            tips=False,
        ).move_to(LEFT * 3.3 + DOWN * 0.35)
        lbl_w = Text("Wilkinson W_20(x): 2^-23 Perturbation", font_size=15, color=ERROR_COLOR, weight=BOLD).next_to(ax_w, UP, buff=0.18)

        exact_dots = VGroup(*[
            Dot(ax_w.c2p(float(r), 0.0), radius=0.055, color=I_HAT_COLOR)
            for r in WILK_ROOTS_EXACT
        ])
        pert_dots = VGroup(*[
            Dot(ax_w.c2p(float(np.real(r)), float(np.imag(r))), radius=0.06, color=ERROR_COLOR)
            for r in WILK_ROOTS_PERT
        ])
        pert_arrows = VGroup(*[
            Line(
                ax_w.c2p(float(np.real(r)), 0.0),
                ax_w.c2p(float(np.real(r)), float(np.imag(r))),
                color=ERROR_COLOR,
                stroke_width=1.4,
                stroke_opacity=0.55,
            )
            for r in WILK_ROOTS_PERT
            if abs(float(np.imag(r))) > 0.1
        ])

        # Right Complex Plane: Gershgorin Disks of A_GERSH (strictly isotropic 0.60 scale)
        ax_g = Axes(
            x_range=[-2.5, 5.5, 2],
            y_range=[-3.0, 3.0, 1],
            x_length=4.8,
            y_length=3.6,
            axis_config={"color": "#7A84A8", "stroke_width": 1.6},
            tips=False,
        ).move_to(RIGHT * 3.3 + DOWN * 0.35)
        lbl_g = Text("Gershgorin Disks Trap All Eigenvalues", font_size=15, color=SUBSPACE_COLOR, weight=BOLD).next_to(ax_g, UP, buff=0.18)

        disks = VGroup()
        x_scale = ax_g.x_length / (ax_g.x_range[1] - ax_g.x_range[0])
        for i in range(A_GERSH.shape[0]):
            center_x = float(A_GERSH[i, i])
            rad = float(np.sum(np.abs(A_GERSH[i, :])) - abs(A_GERSH[i, i]))
            circ = Circle(
                radius=rad * x_scale,
                color=SUBSPACE_COLOR,
                fill_color=SUBSPACE_COLOR,
                fill_opacity=0.22,
                stroke_width=2.2,
            ).move_to(ax_g.c2p(center_x, 0.0))
            disks.add(circ)

        gersh_eig_dots = VGroup(*[
            Dot(ax_g.c2p(float(np.real(ev)), float(np.imag(ev))), radius=0.075, color=VEC_COLOR)
            for ev in EIGS_GERSH
        ])

        max_im = float(np.max(np.abs(np.imag(WILK_ROOTS_PERT))))
        dr_hud = make_hud_panel(
            VGroup(
                Text(f"Wilkinson max |Im(z)| = {max_im:.2f}", font_size=15, color=ERROR_COLOR, weight=BOLD),
                Text("Gershgorin + QR: O(n^3) backward stable", font_size=14, color=I_HAT_COLOR, weight=BOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05),
            min_width=4.0,
        )
        self.pin_hud(dr_hud, corner=DR)

        self.play(
            Create(ax_w),
            Create(ax_g),
            FadeIn(lbl_w),
            FadeIn(lbl_g),
            FadeIn(title_hud),
            FadeIn(ur_hud),
            FadeIn(dr_hud),
            run_time=1.5,
        )
        self.play(FadeIn(exact_dots), Create(disks), run_time=2.2)
        self.wait(2.0)
        self.play(
            TransformFromCopy(exact_dots, pert_dots),
            Create(pert_arrows),
            FadeIn(gersh_eig_dots),
            run_time=4.2,
        )
        self.wait(7.5)

        self.play(
            FadeOut(ax_w),
            FadeOut(ax_g),
            FadeOut(lbl_w),
            FadeOut(lbl_g),
            FadeOut(exact_dots),
            FadeOut(pert_dots),
            FadeOut(pert_arrows),
            FadeOut(disks),
            FadeOut(gersh_eig_dots),
            run_time=0.6,
        )
        self.clear_huds(run_time=0.5)


# -----------------------------------------------------------------------------
# Individual Act Classes & Master Scene
# -----------------------------------------------------------------------------
class Act1CollinearityRadar(BaseEigenvaluesScene):
    def construct(self):
        self.run_act1()


class Act2CharacteristicGridCrush(BaseEigenvaluesScene):
    def construct(self):
        self.run_act2()


class Act3SpectralRegimesAndGATE(BaseEigenvaluesScene):
    def construct(self):
        self.run_act3()


class Act4WilkinsonGershgorinQR(BaseEigenvaluesScene):
    def construct(self):
        self.run_act4()


class EigenvaluesCharacteristicScene(BaseEigenvaluesScene):
    """Master 4-Act Scene: Eigenvalues, Characteristic Polynomial & Spectral Stability."""

    def construct(self):
        self.run_act1()
        self.run_act2()
        self.run_act3()
        self.run_act4()
